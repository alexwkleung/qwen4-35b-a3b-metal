#!/bin/bash
# Slot save/restore feasibility (2026-12-10), served config. Dead if not bit-identical or if the memory level falls below 5.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN=${BIN:-$HERE/llama.cpp/build/bin/llama-server}; R=$HERE/bench/results/2026-12-10-slot-swap; mkdir -p "$R"; D=~/llm-models/gguf/Qwen4-35B-A3B; T=$(mktemp -d)
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_SPREAD=0 LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8
"$BIN" -m $D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 \
  --jinja --slot-save-path "$T" --host 127.0.0.1 --port 8085 > "$R/server.log" 2>&1 & SP=$!
for _ in $(seq 300); do curl -sf localhost:8085/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
python3 "$HERE/bench/slot-swap.py" $SP 2>&1 | tee "$R/result.txt"; ls -la "$T"; kill $SP; wait $SP 2>/dev/null; rm -f "$T"/main.bin*; rmdir "$T"
