#!/usr/bin/env python3
"""splice.py [--merge-gate-up] <base.gguf> <out.gguf> [donor.gguf ...]

Copy base (e.g. unsloth's trunk shard) to out, byte for byte, except:
  - any tensor present in a donor file is taken from the donor (its type/shape/bytes); donors are the
    llama-quantize outputs of tools/extract.py, i.e. tensors re-typed from a higher-precision source;
  - --merge-gate-up: each layer's ffn_gate_exps + ffn_up_exps become one ffn_gate_up_exps
    [n_embd, 2*n_ff, n_expert] (per expert: gate rows, then up rows -- the order build_moe_ffn splits),
    so a MoE layer issues one MUL_MAT_ID instead of two. Exact: rows are copied, never re-quantized;
    gate and up must share a type in each layer.
All metadata is kept (split.* included, so the n-gram table shard still pairs with it); split.tensors.count
is adjusted for the merge. Streams one tensor at a time.
"""
import os, re, sys
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

args = sys.argv[1:]
merge = "--merge-gate-up" in args
args = [a for a in args if a != "--merge-gate-up"]
base_path, out_path, *donor_paths = args
base = GGUFReader(base_path)
donor = {}
for p in donor_paths:
    for t in GGUFReader(p).tensors:
        donor[t.name] = t

by_name = {t.name: t for t in base.tensors}
plan = []          # (name, kind, payload)
n_merged = 0
for t in base.tensors:
    m = re.match(r"(blk\.\d+)\.ffn_(gate|up)_exps\.weight$", t.name)
    if merge and m:
        if m.group(2) == "up":
            continue                      # emitted together with gate
        g, u = t, by_name[f"{m.group(1)}.ffn_up_exps.weight"]
        if g.tensor_type != u.tensor_type or g.data.shape != u.data.shape:
            sys.exit(f"{m.group(1)}: gate {g.tensor_type.name}{g.data.shape} != up {u.tensor_type.name}{u.data.shape}")
        plan.append((f"{m.group(1)}.ffn_gate_up_exps.weight", "merge", (g, u)))
        n_merged += 1
    else:
        plan.append((t.name, "donor" if t.name in donor else "copy", donor.get(t.name, t)))

arch = base.fields["general.architecture"].contents()
w = GGUFWriter(out_path, arch=arch)
for name, f in base.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture":
        continue
    vt = f.types[0]
    sub = f.types[-1] if vt == GGUFValueType.ARRAY else None
    val = f.contents()
    if name == "split.tensors.count" and n_merged:
        val -= n_merged
    w.add_key_value(name, val, vt, sub)

def byte_shape(kind, payload):
    if kind == "merge":
        g, _ = payload
        s = list(g.data.shape); s[-2] *= 2      # (n_expert, 2*n_ff, row_bytes)
        return tuple(s), g.data.dtype, g.tensor_type, 2 * g.n_bytes
    # GGUFReader returns quantized/bf16 data as uint8 byte-shaped arrays but F32/F16 as element-shaped
    # arrays of their own dtype; the writer needs the matching dtype to recover the element shape.
    return payload.data.shape, payload.data.dtype, payload.tensor_type, payload.n_bytes

for name, kind, payload in plan:
    shape, dt, ty, nb = byte_shape(kind, payload)
    w.add_tensor_info(name, shape, dt, nb, raw_dtype=ty)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for name, kind, payload in plan:
    if kind == "merge":
        g, u = payload
        w.write_tensor_data(np.concatenate([np.asarray(g.data), np.asarray(u.data)], axis=-2))
    else:
        w.write_tensor_data(np.asarray(payload.data))
w.close()
kinds = {k: sum(1 for _, kk, _ in plan if kk == k) for k in ("copy", "donor", "merge")}
print(f"{out_path}: {len(plan)} tensors ({kinds['copy']} copied, {kinds['donor']} from donors, {kinds['merge']} gate_up merged)")
