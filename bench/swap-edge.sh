#!/bin/bash
# Slot swap edge cases, served config; see swap-edge.py.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN=${BIN:?}; R=$HERE/bench/results/2026-12-10-slot-swap/edge; mkdir -p "$R"; D=~/llm-models/gguf/Qwen4-35B-A3B; T=$(mktemp -d)
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 LLAMA_SLOT_SWAP=$T
export LLAMA_CKPT_SPREAD=0 LLAMA_CKPT_PIN=1 LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8
{ shasum "$BIN"; python3 "$HERE/bench/swap-edge.py" "$T" "$BIN" "$R/"; grep -h "slot swap" "$R"/*.server.log | sed 's/^.*slot swap/slot swap/'; } 2>&1 | tee "$R/result.txt"
rm -f "$T"/slot-swap-*; rmdir "$T"
