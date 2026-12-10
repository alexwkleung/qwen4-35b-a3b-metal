#!/bin/bash
# Checkpoint eviction on reika's pattern with trailing notes (2026-12-09): one binary, LLAMA_CKPT_SPREAD = 2 (fixed), 0 (oldest first), 1 (the regression), 8 checkpoints.
# Judge by tokens, not seconds (no cooldowns). The regression counts as reproduced if note turns in arm 1 re-read several thousand tokens and in arm 0 a few hundred.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN=${BIN:-$HOME/git/llama.cpp-q4ovl/arms/server-ckpt2}; R=${R:-$HERE/bench/results/2026-12-09-note-replay}; mkdir -p "$R"; D=~/llm-models/gguf/Qwen4-35B-A3B
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=${CP:-8}
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
for a in ${ARMS:-2 0 1}; do
  LLAMA_CKPT_SPREAD=$a "$BIN" -m $D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8085 > "$R/spread$a.server.log" 2>&1 & SP=$!
  for _ in $(seq 300); do curl -sf localhost:8085/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  echo "spread=$a, ${CP:-8} checkpoints" | tee -a "$R/summary.txt"; python3 "$HERE/bench/note-replay.py" "$R/spread$a.tsv" 2>&1 | tee -a "$R/summary.txt"; kill $SP; wait $SP 2>/dev/null
done; echo ALLDONE
