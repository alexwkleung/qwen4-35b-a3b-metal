#!/bin/bash
# Decode per-op profile (2026-12-08): where the ~15 ms/token outside the big matmuls goes. Served config, two-stage
# head on. GGML_METAL_PROFILE=4 (every op its own command buffer, top 160 labels per graph; serialized, so absolute
# times are inflated and big ops run at a lower clock -- read SHARES, rank big ops by the op table). Depth 0 and 16k,
# 24 decoded tokens each; the last decode-graph summary of each request is kept. A second, unprofiled server decodes
# the same requests for the real ms/token.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-08-decode-profile}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp > "$R/corpus.txt"
for pass in profile timing; do
  [ $pass = profile ] && export GGML_METAL_PROFILE=4 || unset GGML_METAL_PROFILE
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/$pass.server.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 60
  for depth in 0 16384; do
    echo "=== $pass depth $depth" >> "$R/$pass.server.log"
    python3 - "$R" $pass $depth <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
R, p, depth = sys.argv[1], sys.argv[2], int(sys.argv[3])
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:120000]})["tokens"][:max(depth, 16)]
t = post("/completion", {"prompt": toks, "n_predict": 24, "cache_prompt": False, "temperature": 0})["timings"]
print(f"- {p} depth {depth}: decode {t['predicted_n']} tok, {t['predicted_ms']/t['predicted_n']:.2f} ms/token", flush=True)
PY
    sleep 90
  done
  kill $SP; wait $SP 2>/dev/null; sleep 30
done
echo DONE | tee -a "$R/log.md"
