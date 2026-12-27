#!/usr/bin/env python3
"""graft-mtp.py <trunk.gguf> <out.gguf> <donor-url-or-path> [tensor-regex]

Replace the MTP layer (blk.40.*) of our trunk with the one in a donor GGUF (unsloth's updated UD-IQ2_XXS shard 1,
2026-12-07 "Official Qwen4 MTP update"), downloading only the donor's blk.40 byte ranges.

[tensor-regex] (re.search on the tensor name, default ^blk\\.40\\.) grafts other tensors the same way, e.g. an abliterated
build of the same unsloth quant, which differs from it only in some layers' ffn_down_exps / ffn_down_shexp / attn_output /
ssm_out. Tensors outside the pattern are never compared, so check first that the donor differs nowhere else you care about.

The output starts as an APFS clone of the trunk (cp -c: no extra disk until written) and is patched in place, so
every other byte stays identical. Each donor tensor must match ours in name, shape and type, except the MoE router
(ffn_gate_inp), which we store as BF16 and unsloth as F32: it is converted only if every F32 value is exactly
BF16-representable (low 16 bits zero), else the script refuses -- unless BF16_ROUND=1 (round to nearest even, max error
printed; for fine-tuned donors whose router is true F32).
"""
import os, re, struct, subprocess, sys, urllib.request
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
from gguf import GGUFReader

trunk, out, donor = sys.argv[1:4]
PAT = re.compile(sys.argv[4] if len(sys.argv) > 4 else r"^blk\.40\.")
SCALAR = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}


def fetch(lo, n):
    if not donor.startswith("http"):
        with open(donor, "rb") as f:
            f.seek(lo); return f.read(n)
    hdr = {"Range": f"bytes={lo}-{lo+n-1}"}
    try:
        from huggingface_hub import get_token
        if get_token(): hdr["Authorization"] = "Bearer " + get_token()
    except ImportError:
        pass
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(donor, headers=hdr)) as r:
                b = r.read()
            if len(b) == n: return b
        except OSError as e:
            print("retry", attempt, e, file=sys.stderr)
    sys.exit(f"range {lo}+{n}: failed")


def donor_tensors():
    buf = fetch(0, 64 << 20); o = 0
    def un(f):
        nonlocal o; v = struct.unpack_from(f, buf, o); o += struct.calcsize(f); return v[0]
    def st():
        nonlocal o; n = un('<Q'); s = buf[o:o+n]; o += n; return s.decode('utf-8', 'replace')
    def val(t):
        if t == 8: return st()
        if t == 9:
            et = un('<I'); n = un('<Q'); return [val(et) for _ in range(n)]
        return un(SCALAR[t])
    assert buf[:4] == b"GGUF"; o = 4; un('<I'); nt = un('<Q'); nk = un('<Q'); kv = {}
    for _ in range(nk):
        k = st(); kv[k] = val(un('<I'))
    al = kv.get("general.alignment", 32); ts = []
    for _ in range(nt):
        name = st(); nd = un('<I'); sh = [un('<Q') for _ in range(nd)]; ty = un('<I'); off = un('<Q')
        ts.append([name, sh, ty, off])
    base = (o + al - 1) // al * al
    ts.sort(key=lambda t: t[3])
    return {t[0]: (t[1], t[2], base + t[3]) for t in ts}


ours = {t.name: t for t in GGUFReader(trunk).tensors if PAT.search(t.name)}
dt = {k: v for k, v in donor_tensors().items() if PAT.search(k)}
if not ours:
    sys.exit(f"no trunk tensor matches {PAT.pattern}")
if set(ours) != set(dt):
    sys.exit(f"tensor sets differ: {sorted(set(ours) ^ set(dt))}")

if os.path.exists(out):
    sys.exit(f"{out} exists")
subprocess.run(["cp", "-c", trunk, out], check=True)
F32, BF16 = 0, 30
changed = same = 0
with open(out, "r+b") as f:
    for name in sorted(ours, key=lambda n: ours[n].data_offset):
        t = ours[name]; sh, ty, off = dt[name]
        if list(sh) != [int(x) for x in t.shape]:
            sys.exit(f"{name}: shape {sh} != {list(t.shape)}")
        n = int(t.n_bytes)
        if ty == int(t.tensor_type):
            b = fetch(off, n)
        elif ty == F32 and int(t.tensor_type) == BF16:
            raw = np.frombuffer(fetch(off, 2 * n), dtype=np.uint32)
            if np.any(raw & 0xFFFF):
                if os.environ.get("BF16_ROUND") != "1":
                    sys.exit(f"{name}: donor F32 is not BF16-exact ({int(np.count_nonzero(raw & 0xFFFF))} values); BF16_ROUND=1 rounds")
                r = ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16).astype(np.uint32)   # round to nearest even
                x = raw.view(np.float32); y = (r << 16).view(np.float32)
                print(f"  {name}: BF16_ROUND max |err| {float(np.max(np.abs(x - y))):.3g}, max rel "
                      f"{float(np.max(np.abs(x - y) / np.maximum(np.abs(x), 1e-30))):.3g}", flush=True)
                b = r.astype(np.uint16).tobytes()
            else:
                b = (raw >> 16).astype(np.uint16).tobytes()
        else:
            sys.exit(f"{name}: type {ty} vs ours {int(t.tensor_type)}")
        assert len(b) == n
        f.seek(int(t.data_offset))
        old = f.read(n)
        if old == b:
            same += 1
        else:
            f.seek(int(t.data_offset)); f.write(b); changed += 1
        print(f"{'CHANGED' if old != b else 'same   '} {name} {n} B", flush=True)
print(f"done: {changed} changed, {same} identical")
