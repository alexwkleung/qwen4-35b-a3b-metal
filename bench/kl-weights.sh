#!/bin/bash
# Weight-quality KL: reference = unsloth Q8_0 trunk on the CPU (streamed from the SanDisk), then each arm on the
# GPU as it is served (f16 KV). Same n-gram table for every arm and the reference, via --ple, so the trunk is the
# only variable. Table = the served Q5_1 since 2026-12-06 (TABLE=q51); the 2026-12-04 runs used unsloth's IQ4_NL
# shard (since deleted), so their q8ref-{wiki,code}.kld are NOT comparable -- refs are now tagged by table. Two public corpora: wikitext-2 test (prose) and llama.cpp source (code),
# 6 x 2048 tokens each, second half of each chunk scored.
#   bench/kl-weights.sh ref                  build both reference .kld files (once; ~1 h, CPU, disk-bound)
#   bench/kl-weights.sh arm <name> <gguf> [extra llama-perplexity args]
# The reference uses -ub 2048 -b 2048: each ubatch touches every expert, so on a 35.6 GiB file that does not
# fit in RAM one ubatch per chunk = one sweep of the SanDisk per chunk (ub 512 would be four).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B
Q8="$G/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
PLE="${PLE:-$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}" TABLE="${TABLE:-q51}"
D="${KLD:-$HOME/llm-models/gguf/Qwen4-35B-A3B/kld}"
OUT="${OUT:-$HERE/bench/results/kl-weights}"
corpus() { case $1 in wiki) echo "$G/kld/wiki.test.raw" ;; code) echo "$G/kld/corpus-code.txt" ;; esac; }
mkdir -p "$D" "$OUT"
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" >&2; exit 1; }; }
summ() { grep -E 'Mean PPL\(Q\)  |Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$1"; }
case "${1:-}" in
ref)
  for c in wiki code; do
    [ -s "$D/q8ref-$TABLE-$c.kld" ] && continue
    guard
    /usr/bin/time -l "$BIN/llama-perplexity" -m "$Q8" --ple "$PLE" -f "$(corpus $c)" -c 2048 --chunks 6 \
      -b 2048 -ub 2048 -ngl 0 --no-op-offload --no-repack -t 4 --kl-divergence-base "$D/q8ref-$TABLE-$c.kld" \
      > "$OUT/ref-$TABLE-$c.log" 2>&1
    grep -E 'Final estimate|maximum resident' "$OUT/ref-$TABLE-$c.log"
  done ;;
arm)
  name=$2 m=$3; shift 3
  for c in wiki code; do
    guard; sleep 30
    "$BIN/llama-perplexity" -m "$m" --ple "$PLE" -f "$(corpus $c)" -c 2048 --chunks 6 -b 512 -ub 256 -ngl 99 -fa on \
      --kl-divergence-base "$D/q8ref-$TABLE-$c.kld" --kl-divergence "$@" > "$OUT/arm-$name-$c.log" 2>&1
    echo "== $name $c"; summ "$OUT/arm-$name-$c.log"
  done ;;
*) sed -n 2,10p "$0"; exit 1 ;;
esac
