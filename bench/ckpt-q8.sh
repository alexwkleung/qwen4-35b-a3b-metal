#!/bin/bash
# Re-encoded checkpoint states (LLAMA_CKPT_TYPE, patch 0020) + checkpoint count (2026-12-08).
#  1. restore accuracy: ckpt-q8-kl.py over 10 points (5 Qwen4 reika sessions x 2, depth 10-35k); the f32 control arm
#     also runs the fresh prefills (FRESH=1); kl-compare.py scores every arm against the control's fresh logprobs
#  2. checkpoint count: the 42-turn session replay (session-attrib.sh, 8-token answers so prompts are identical) at
#     4 checkpoints f32 (served today) and 12 checkpoints f16 (prompt counts do not depend on the state type)
# Served config otherwise (ub 1024). A memory-level guard kills the server below level 5. 120 s cooldown between arms.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
B=$HERE/bench/results/2026-12-08-ckpt-q8; mkdir -p "$B"
SS=$(ls -S ~/.config/reika/history/projects/reika-af8f7554/2026-12-0[5-9]*.jsonl | head -5 | paste -sd, -)
D=~/llm-models/gguf/Qwen4-35B-A3B/head
guard() { ( while kill -0 $1 2>/dev/null; do l=$(sysctl -n kern.memorystatus_level); [ "$l" -lt 5 ] && { echo "GUARD level $l" >> "$2"; kill $1; exit; }; sleep 2; done ) & }
kl_arm() {   # $1 = LLAMA_CKPT_TYPE
  local R=$B/kl-$1; mkdir -p "$R"
  LLAMA_CKPT_TYPE=$1 LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 \
  LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 GGML_METAL_FA_SPARSE_MMA=1 \
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
  local SP=$!; guard $SP "$R/server.log"
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  FRESH=$([ "$1" = f32 ] && echo 1 || echo 0) python3 "$HERE/bench/ckpt-q8-kl.py" "$SS" "$R/kl.json" 2
  grep -m1 "context checkpoint.*size" "$R/server.log" | sed -E 's/.*(size = .*)/\1/'
  kill $SP; wait $SP 2>/dev/null; echo "arm $1 done"
}
if [ "${1:-all}" != replay ]; then
  kl_arm f32; sleep 120; kl_arm q8_0; sleep 120; kl_arm f16
  python3 "$HERE/bench/kl-compare.py" $B/kl-f32/kl.json $B/kl-q8_0/kl.json $B/kl-f16/kl.json | tee $B/kl-compare.txt
  [ "${1:-all}" = kl ] && { echo ALLDONE; exit; }; sleep 120
fi
export MAXTOK=8 HEAD_STATS=64 UB=1024
export SESSION=$HOME/.config/reika/history/projects/reika-af8f7554/2026-12-07T18-54-46-932Z-843d2e.jsonl
CP=4  LLAMA_CKPT_TYPE=f32 R=$B/replay-cp4-f32 "$HERE/bench/session-attrib.sh"
sleep 120
CP=12 LLAMA_CKPT_TYPE=f16 R=$B/replay-cp12-f16 "$HERE/bench/session-attrib.sh"
echo ALLDONE
