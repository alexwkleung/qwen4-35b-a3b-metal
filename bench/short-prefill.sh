#!/bin/bash
# Where the GPU waits on a short agent turn (2026-12-09). Served config; BIN = a PTRACE build (bench/short-prefill.diff).
# Extra env (arms) passes straight through to the server. Usage: TAG=<arm> bench/short-prefill.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; TAG=${TAG:-base}; PORT=${PORT:-8085}; MINLEVEL=${MINLEVEL:-4}
R=${R:-$HERE/bench/results/2026-12-09-short-prefill}; mkdir -p "$R"
BIN=${BIN:-$HOME/git/llama.cpp-q4ovl/build/bin/llama-server}; D=~/llm-models/gguf/Qwen4-35B-A3B
export PTRACE=1 LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8 LLAMA_CKPT_SPREAD=1 GGML_METAL_FA_SPARSE_MMA=1
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
"$BIN" -m $D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -ngl 99 -c ${CTX:-65536} -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --presence-penalty 0 --host 127.0.0.1 --port $PORT > "$R/$TAG.server.log" 2>&1 &
SP=$!
( while kill -0 $SP 2>/dev/null; do [ "$(sysctl -n kern.memorystatus_level)" -lt $MINLEVEL ] && { echo WATCHDOG >> "$R/$TAG.server.log"; kill $SP; }; sleep 2; done ) &
for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
python3 "$HERE/bench/short-prefill.py" run $PORT "$HERE/llama.cpp" "$R/$TAG.turns.jsonl"
sysctl kern.memorystatus_level vm.swapusage
kill $SP; wait $SP 2>/dev/null
python3 "$HERE/bench/short-prefill.py" parse "$R/$TAG.turns.jsonl" "$R/$TAG.server.log" | tee "$R/$TAG.txt"
