#!/bin/bash
# Small-batch cost at depth (2026-12-08): how much does processing n tokens in one pass cost vs n single steps?
# The question behind any speculative decoding (verify k drafted tokens in one pass). Served config (ub 1024, q4_0 KV,
# Q5_1 table, two-stage head), checkpoints off (pure append), fill DEPTH tokens, then append n = 1 2 4 8 16 32 tokens per
# request with n_predict 0 (the cache stays exact), ROUNDS rounds interleaved. Note: an append computes ONE logit row;
# a speculative verify needs n rows (+ the head per row, measured separately).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-batch-cost}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 \
       GGML_METAL_FA_SPARSE_MMA=1 LLAMA_ARG_CTX_CHECKPOINTS=0
"$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
  --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 32768 -fa on -ub 1024 \
  -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
SP=$!
for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
python3 - "$HERE" "${DEPTH:-16384}" "${ROUNDS:-3}" <<'PY' | tee "$R/log.md"
import json, sys, time, urllib.request, statistics
HERE, depth, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
txt = open(f"{HERE}/llama.cpp/src/llama-model.cpp").read() + open(f"{HERE}/llama.cpp/src/llama-context.cpp").read()
toks = post("/tokenize", {"content": txt})["tokens"]
prompt, pos = toks[:depth], depth
t = post("/completion", {"prompt": prompt, "n_predict": 0, "cache_prompt": True})["timings"]
print(f"# fill {t['prompt_n']} tok at {t['prompt_per_second']:.1f} t/s; cooling 60 s", flush=True)
time.sleep(60)
res = {}
for r in range(rounds):
    for n in (1, 2, 4, 8, 16, 32):
        prompt = prompt + toks[pos:pos+n]; pos += n
        t = post("/completion", {"prompt": prompt, "n_predict": 0, "cache_prompt": True})["timings"]
        if t["prompt_n"] != n: print(f"! n={n} processed {t['prompt_n']}", flush=True)
        res.setdefault(n, []).append(t["prompt_ms"])
    time.sleep(10)
one = statistics.median(res[1])
print("| n | ms per pass (median of rounds) | all rounds | x one step | ideal (one step + n-1 x ~8 ms experts) |")
print("|---|---|---|---|---|")
for n in sorted(res):
    m = statistics.median(res[n])
    print(f"| {n} | {m:.1f} | {' / '.join(f'{x:.1f}' for x in res[n])} | {m/one:.2f} | {(one + (n-1)*8)/one:.2f} |", flush=True)
PY
kill $SP; wait $SP 2>/dev/null
echo DONE >> "$R/log.md"
