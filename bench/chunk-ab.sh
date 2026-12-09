#!/bin/bash
# Chunk schedule ABBA (2026-12-09): stock 256:256 vs 256:1024 (same first chunk, later chunks double to 1024 nodes ->
# fewer command buffers). Served sampler, depth 0, 128 tokens, x3 pairs, 60 s cooldown; GAPTRACE on.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=$HERE/bench/results/2026-12-09-chunk-ab; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_GAPTRACE=1 GGML_METAL_CHUNK0=256
i=0
for mx in 256 1024 1024 256 256 1024 1024 256 256 1024 1024 256; do
  i=$((i+1)); export GGML_METAL_CHUNKMAX=$mx
  [ "$(sysctl -n kern.memorystatus_level)" -ge 15 ] || { echo "memory level low" >&2; exit 1; }
  "$HERE/llama.cpp/build/bin/llama-server" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 8192 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/$i-$mx.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 20
  curl -s localhost:8080/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":128,"temperature":0,"ignore_eos":true,"cache_prompt":false}' \
    | python3 -c "import json,sys,hashlib; d=json.load(sys.stdin); t=d['timings']; print('$i max=$mx', round(t['predicted_ms']/t['predicted_n'],2),'ms/token text', hashlib.sha1(d['content'].encode()).hexdigest()[:10])"
  kill $SP; wait $SP 2>/dev/null; sleep 60
done
echo ALLDONE
