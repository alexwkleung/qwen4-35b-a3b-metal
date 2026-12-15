#!/bin/bash
# File-backed context checkpoints (LLAMA_CKPT_DIR, patch 0033), 2026-12-14. Same binary, env only, served config (64k, ub 1024,
# q4_0 KV, 8 checkpoints). ckpt-q8-kl.py over 6 points (3 Qwen4 reika sessions x 2): cache a history, edit its last message,
# restore a checkpoint; the next-token top-20 logprobs of each arm must equal the ram arm's.
#   ram    checkpoints in memory (as served)
#   file   LLAMA_CKPT_DIR
#   press  LLAMA_CKPT_DIR + keep-alive 5 s; between caching and the restore another process takes 6 GiB, so the checkpoint
#          files (and the unwired KV) are evicted first
# Per arm: footprint of the server at the end. A memory-level guard kills the server below level 5. 120 s between arms.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
B=$HERE/bench/results/2026-12-14-ckpt-file${TAG:-}; mkdir -p "$B"
SS=$(ls -S ~/.config/reika/history/projects/reika-af8f7554/2026-12-0[5-9]*.jsonl | head -${NS:-3} | paste -sd, -)
D=~/llm-models/gguf/Qwen4-35B-A3B/head
CK="$(getconf DARWIN_USER_TEMP_DIR)qwen4-ckpt-test"; mkdir -p -m 700 "$CK"
guard() { ( while kill -0 $1 2>/dev/null; do l=$(sysctl -n kern.memorystatus_level); [ "$l" -lt 5 ] && { echo "GUARD level $l" | tee -a "$2"; pkill -f keepalive-press.py; kill -9 $1; exit; }; sleep 1; done ) & }
arm() {   # $1 = name, rest = env
  local R=$B/$1; mkdir -p "$R"; local n=$1; shift
  env "$@" LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 \
  LLAMA_CKPT_ALL_MSGS=1 LLAMA_CKPT_PIN=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8 GGML_METAL_FA_SPARSE_MMA=1 \
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
  local SP=$!; guard $SP "$R/server.log"
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  python3 "$HERE/bench/ckpt-q8-kl.py" "$SS" "$R/kl.json" 2
  { echo "level $(sysctl -n kern.memorystatus_level) swap $(sysctl -n vm.swapusage)"; ps -o rss= -p $SP; footprint $SP; } > "$R/footprint.txt" 2>&1
  grep -c 'ckpt-' <(lsof -p $SP 2>/dev/null) > /dev/null; grep -i 'LLAMA_CKPT_DIR\|cannot store' "$R/server.log"
  kill $SP; wait $SP 2>/dev/null; echo "arm $n done"
}
[ -n "${SKIP_RAM:-}" ] || { arm ram; sleep 120; }
arm file LLAMA_CKPT_DIR="$CK"
sleep 120
PRESS=6 arm press LLAMA_CKPT_DIR="$CK" GGML_METAL_RESIDENCY_KEEP_ALIVE_S=5
python3 "$HERE/bench/ckpt-file-compare.py" ${RAM:-$B/ram/kl.json} $B/file/kl.json $B/press/kl.json | tee $B/kl-compare.txt
echo ALLDONE
