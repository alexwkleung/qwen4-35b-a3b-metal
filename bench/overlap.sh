#!/bin/bash
# Decode-graph overlap (2026-12-09). Needs the bench/overlap.diff build (BIN; env GGML_METAL_OVL bits / _FWD / _DUMP).
# MODE=dump: one short request per arm with the node trace on -> <arm>.trace (structure only, untimed; read by overlap.py).
# MODE=time: N_PRED greedy tokens at depth 0 per arm, fresh server, COOL s idle; prints ms/token and a text hash.
# arm = <OVL bits>[:fwd] | noconc (GGML_METAL_CONCURRENCY_DISABLE) | noopt (GGML_METAL_GRAPH_OPTIMIZE_DISABLE)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN=${BIN:-$HOME/Git/llama.cpp-q4ovl/build/bin/llama-server}; MODE=${MODE:-time}; PORT=${PORT:-8085}; COOL=${COOL:-60}
R=${R:-$HERE/bench/results/2026-12-09-overlap}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running; stop it first" >&2; exit 1; }
i=0
for arm in ${ARMS:-0 15 15 0}; do
  i=$((i+1)); unset GGML_METAL_OVL GGML_METAL_OVL_FWD GGML_METAL_OVL_DUMP GGML_METAL_CONCURRENCY_DISABLE GGML_METAL_GRAPH_OPTIMIZE_DISABLE
  case $arm in
    noconc) export GGML_METAL_CONCURRENCY_DISABLE=1;;
    noopt) export GGML_METAL_GRAPH_OPTIMIZE_DISABLE=1;;
    *) export GGML_METAL_OVL=${arm%%:*}; [ "$arm" != "${arm#*:}" ] && export GGML_METAL_OVL_FWD=${arm#*:};;
  esac
  [ $MODE = dump ] && { export GGML_METAL_OVL_DUMP=1; L=$R/${arm/:/-}.trace; N=3; } || { L=$R/$i-${arm/:/-}.log; N=${N_PRED:-128}; }
  [ "$(sysctl -n kern.memorystatus_level)" -ge 15 ] || { echo "memory level low" >&2; exit 1; }
  "$BIN" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 8192 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$L" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ $MODE = time ] && sleep 20
  curl -s localhost:$PORT/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":'$N',"temperature":0,"ignore_eos":true,"cache_prompt":false}' \
    | python3 -c "import json,sys,hashlib; d=json.load(sys.stdin); t=d['timings']; print('$i $arm', round(t['predicted_ms']/t['predicted_n'],2),'ms/token  text', hashlib.sha1(d['content'].encode()).hexdigest()[:10], flush=True)" | tee -a "$R/$MODE.md"
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  [ $MODE = time ] && sleep $COOL || sleep 3
done
echo DONE | tee -a "$R/$MODE.md"
