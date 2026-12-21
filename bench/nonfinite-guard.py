#!/usr/bin/env python3
"""Patch 0041 (non-finite logits guard) on the real model, guard on and off.

Clones the trunk (APFS clone, no extra disk), sets the embedding of ONE rare token to NaN in the clone, and serves it with the
two-stage head, pins and slot swap. A prompt holding that token turns the hidden state NaN; every other prompt is unaffected.
  guard on : the request ends with an error, nothing of the slot is reused or saved, the next clean request matches a fresh one
  guard off: what happens without the patch
usage: nonfinite-guard.py [llama-server] [work dir on the trunk's APFS volume]
"""
import json, os, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE + "/llama.cpp/gguf-py")
from gguf import GGUFReader

BIN = sys.argv[1] if len(sys.argv) > 1 else HERE + "/llama.cpp/build/bin/llama-server"
M = os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B")
TRUNK = M + "/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf"
WORK = tempfile.mkdtemp(prefix="nonfinite-", dir=sys.argv[2] if len(sys.argv) > 2 else None)
PORT, BAD = 8086, 200000  # BAD: a token id the test prompts do not contain (checked below)

clone = f"{WORK}/{os.path.basename(TRUNK)}"
subprocess.run(["cp", "-c", TRUNK, clone], check=True)
t = next(t for t in GGUFReader(TRUNK).tensors if t.name == "token_embd.weight")
assert t.tensor_type.name == "IQ4_NL" and t.data.shape[1] % 18 == 0
row = t.data.shape[1]
with open(clone, "r+b") as f:
    for b in range(row // 18):  # each block starts with its half-precision scale
        f.seek(t.data_offset + BAD * row + b * 18)
        f.write(struct.pack("<H", 0x7E00))

def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return 200, json.load(urllib.request.urlopen(r, timeout=300))
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)

def gen(prompt, n=48):
    code, d = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True, "ignore_eos": True})
    if code != 200:
        return code, d["error"]["message"], None
    return code, d["content"], d["timings"]["cache_n"]

def run(guard):
    log = f"{WORK}/server-{guard}.log"
    swap = tempfile.mkdtemp(prefix="swap-", dir=WORK)
    env = dict(os.environ, LLAMA_SERVER_NONFINITE_GUARD=guard, LLAMA_CKPT_ALL_MSGS="1", LLAMA_CKPT_PIN="1", LLAMA_SLOT_SWAP=swap,
               LLAMA_HEAD_EXACT=M + "/head/Qwen4-35B-A3B-head-Q5_K.gguf", LLAMA_HEAD_N="256", LLAMA_HEAD_CACHE="16384", LLAMA_HEAD_GUARD="3.5")
    p = subprocess.Popen([BIN, "-m", clone, "--ple", M + "/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file", "-ngl", "99", "-c", "8192",
                          "-fa", "on", "-ub", "1024", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "--cache-ram", "0", "--top-k", "20",
                          "--host", "127.0.0.1", "--port", str(PORT)], env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    out = {}
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                assert p.poll() is None, "server died: " + log
                time.sleep(1)
        tok = lambda s: post("/tokenize", {"content": s})[1]["tokens"]
        clean = tok("Once upon a time, a lighthouse keeper named Mara found a brass key in the sand. She")
        body = tok("".join(f"Line {i}: the tide table for day {i} reads {i * 7 % 60} minutes past the hour.\n" for i in range(130)))
        other = tok("List three uses of a paperclip:")
        assert BAD not in clean + body + other and len(body) > 2000, len(body)
        fresh = gen(clean)
        assert fresh[0] == 200, fresh
        bad = gen(clean + [BAD] + tok(" walked on"))
        out["poisoned request"] = f"HTTP {bad[0]}: {bad[1][:70]!r}"
        again = gen(clean)
        out["clean request after it"] = f"HTTP {again[0]}, reused {again[2]} tokens, same text as fresh: {again[1] == fresh[1]}"
        long_bad = gen(body + [BAD] + tok("Summary:"))
        out[f"poisoned {len(body)}-token conversation"] = f"HTTP {long_bad[0]}: {long_bad[1][:70]!r}"
        o = gen(other)
        out["unrelated request"] = f"HTTP {o[0]}: {o[1][:50]!r}"
        back = gen(body + tok("Summary:"))
        out["conversation continued without the bad token"] = f"HTTP {back[0]}, reused {back[2]} tokens: {back[1][:50]!r}"
        out["probe"] = (fresh[1], bad, again, long_bad, o, back)
    finally:
        p.terminate(); p.wait()
    s = open(log).read()
    out["slot swap saves"] = s.count("slot swap: saved")
    out["guard warnings"] = s.count("non-finite logits (sample)")
    return out

res = {g: run(g) for g in ("1", "0")}
for g, r in res.items():
    print(f"## guard {'on' if g == '1' else 'off'}")
    for k, v in r.items():
        if k != "probe": print(f"- {k}: {v}")
on = res["1"]; fresh, bad, again, long_bad, o, back = on["probe"]
ok = (bad[0] == long_bad[0] == 500 and "non-finite" in bad[1] and again[:2] == (200, fresh) and again[2] == 0
      and o[0] == back[0] == 200 and back[2] == 0 and on["slot swap saves"] == 0 and on["guard warnings"] == 2)
print("PASS" if ok else "FAIL")
os.remove(clone)
print("logs:", WORK)
sys.exit(not ok)
