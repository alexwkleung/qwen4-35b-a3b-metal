#!/bin/bash
# INVALID RESULTS: both arms ran the new kernel (FINDINGS 2026-12-09, patch 0021). Use fresh-ab.sh.
# Kapitsa-style IQ2_XXS decode, end to end (2026-12-09): llama-server decode ms/token, build-base (old kernel) vs build
# (new), served config at depth 0, 128 greedy tokens, ABBA x N_PAIRS, 60 s cooldown. Same as fusion-ceiling.sh's method.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=$HERE/bench/results/${OUTNAME:-2026-12-09-kd-ab}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
order=(); for ((i=0; i<${N_PAIRS:-3}; i++)); do order+=(build-base build build build-base); done
for B in "${order[@]}"; do
  [ "$(sysctl -n kern.memorystatus_level)" -ge 15 ] || { echo "memory level low" >&2; exit 1; }
  "$HERE/llama.cpp/$B/bin/llama-server" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 8192 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server-$B.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 20
  python3 - $B <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
r = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps({"prompt": "Write a long story about a lighthouse keeper.", "n_predict": 128, "temperature": 0, "ignore_eos": True, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})
d = json.load(urllib.request.urlopen(r, timeout=600))
t = d["timings"]
import hashlib
print(f"{sys.argv[1]:<10} {t['predicted_ms']/t['predicted_n']:.2f} ms/token ({t['predicted_n']} tok) text {hashlib.sha1(d['content'].encode()).hexdigest()[:10]}", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null; sleep 60
done
echo ALLDONE
