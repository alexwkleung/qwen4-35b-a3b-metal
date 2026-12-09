#!/bin/bash
# NOTE: needs the temporary QWEN4_PROBE graph edit in src/models/qwen4exp.cpp (not kept; FINDINGS 2026-12-09 describes it)
# built into llama.cpp/build-probe. Result: no measurable ceiling -- closed.
# Fusion ceiling (2026-12-08, timing only): QWEN4_PROBE removes small-op chains from the 30 GDN layers (bit 1 gate prep,
# 2 q/k l2 norms, 4 gated output norm) -- output is WRONG, decode time is the ceiling of what fusing them could buy.
# Separate probe build (build-probe). Served config at depth 0, 64 greedy tokens, arms interleaved, 60 s cooldown.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=$HERE/bench/results/2026-12-08-fusion-ceiling; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
for P in 0 7 1 2 4 0 7 4 2 1 0; do
  QWEN4_PROBE=$P "$HERE/llama.cpp/build-probe/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 8192 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server-$P.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 20
  python3 - $P <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
r = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps({"prompt": "Write a long story about a lighthouse keeper.", "n_predict": 64, "temperature": 0, "ignore_eos": True, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})
t = json.load(urllib.request.urlopen(r, timeout=600))["timings"]
print(f"probe {sys.argv[1]}: {t['predicted_ms']/t['predicted_n']:.2f} ms/token ({t['predicted_n']} tok)", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null; sleep 60
done
echo ALLDONE
