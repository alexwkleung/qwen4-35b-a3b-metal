#!/bin/bash
# Metal submit-chunk schedule (2026-12-09): GGML_METAL_CHUNK0 (first chunk, nodes) doubling to GGML_METAL_CHUNKMAX.
# Served sampler, depth 0, 128 tokens x 2 per arm; GAPTRACE gives GPU busy / span / idle per token. ARMS="c0:max ...".
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=$HERE/bench/results/${OUTNAME:-2026-12-09-chunk-sweep}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_GAPTRACE=1
i=0
for arm in ${ARMS:-256:256 32:256 16:512 64:1024 256:256}; do
  i=$((i+1)); export GGML_METAL_CHUNK0=${arm%:*} GGML_METAL_CHUNKMAX=${arm#*:}
  [ "$(sysctl -n kern.memorystatus_level)" -ge 15 ] || { echo "memory level low" >&2; exit 1; }
  "$HERE/llama.cpp/build/bin/llama-server" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 8192 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --host 127.0.0.1 --port 8080 > "$R/$i-$arm.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 20
  for rep in 1 2; do
    curl -s localhost:8080/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":128,"ignore_eos":true,"cache_prompt":false,"seed":'$rep'}' \
      | python3 -c "import json,sys; t=json.load(sys.stdin)['timings']; print('$i $arm rep $rep', round(t['predicted_ms']/t['predicted_n'],2),'ms/token')"
  done
  kill $SP; wait $SP 2>/dev/null
  python3 - "$R/$i-$arm.log" <<'PY'
import re, sys, statistics as st
g=[dict((k,float(v)) for k,v in re.findall(r'(\w+)=([-\d.]+)', l)) for l in open(sys.argv[1]) if l.startswith('GAPTRACE')]
g=[r for r in g if r['n'] >= 10][-200:]
print(f"   gpu busy {st.mean(r['busy'] for r in g):.2f}  intra-gap {st.mean(r['span']-r['busy'] for r in g):.2f}  idle_before {st.median(r['idle_before'] for r in g):.2f}  cbs {st.mean(r['n'] for r in g):.0f}")
PY
  sleep 60
done
echo ALLDONE
