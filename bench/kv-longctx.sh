#!/bin/bash
# Long-context KV-cache precision test (ported from inkling-2-mini-metal 2026-12-03).
# Reference = the SAME weights with f16 KV at -c $CTX, so this isolates the KV effect from the weights.
# KV here is the 10 QSA layers' K/V plus the indexer key cache (both follow -ctk/-ctv).
# Scored tokens are the LAST $SCORE_LAST of each chunk (patch 0004, PPL_SCORE_LAST): at a 248k vocab the stock
# second-half window holds ~15 GiB of logits + ~15 GiB of log-probs in RAM at -c 32768 and swapped the machine
# to a standstill (2026-12-03). 1024 x 6 chunks keeps it to ~1.5 GiB and scores positions ~31k-32k.
# A watchdog kills the run if swap use passes $SWAP_MAX_MB.
#
#   bench/kv-longctx.sh kl      f16 base logits, then arms f16 (negative control, expect ~0), q8_0, q4_0
#   bench/kv-longctx.sh speed   llama-bench tg64 at depth 0 and 16384, arms f16 q8 q4 q4 q8 f16 (ABBA), cooldowns
#   bench/kv-longctx.sh all     both
# Run with browser and other heavy apps closed and the router stopped. Results -> $OUT.
# Disk: the base .kld is ~3 GB (6 chunks x 1023 tokens x 248k vocab x 2 bytes), on INTERNAL ($KLD).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
M="${GGUF:-$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
D="${KLD:-$HOME/llm-models/gguf/Qwen4-35B-A3B/kld}"
CORPUS="${CORPUS:-/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt}"  # llama.cpp src/*.cpp concatenated
OUT="${OUT:-$HERE/bench/results/2026-12-03-kv-longctx}"
CTX="${CTX:-32768}" CHUNKS="${CHUNKS:-6}" COOL="${COOL:-120}" SWAP_MAX_MB="${SWAP_MAX_MB:-9000}"
export PPL_SCORE_LAST="${SCORE_LAST:-1024}"
mkdir -p "$OUT" "$D"
C=(-m "$M" -f "$CORPUS" -c "$CTX" --chunks "$CHUNKS" -ngl 99 -fa on -ub 256 -b 512)

guard() {  # refuse to start an arm under memory pressure (see experiments-persistent-and-memory-guarded)
  local lvl; lvl=$(sysctl -n kern.memorystatus_level)
  echo "[$(date +%T)] memorystatus_level=$lvl swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
  if [ "$lvl" -lt 25 ]; then echo "memory level $lvl < 25: close apps / reboot first" >&2; exit 1; fi
}
( while sleep 10; do   # watchdog: never let a run thrash the machine
    used=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
    if [ "$used" -gt "$SWAP_MAX_MB" ]; then echo "[$(date +%T)] WATCHDOG: swap ${used}M > ${SWAP_MAX_MB}M, killing" >&2
      pkill -f llama-perplexity; pkill -f llama-bench; kill $$; exit; fi
  done ) &
WD=$!; trap 'kill $WD 2>/dev/null' EXIT
cool() { echo "[$(date +%T)] cooldown ${COOL}s"; sleep "$COOL"; }

kl() {
  [ -f "$D/f16-base.kld" ] || { guard; "$BIN/llama-perplexity" "${C[@]}" --kl-divergence-base "$D/f16-base.kld" > "$OUT/base-f16.log" 2>&1; cool; }
  for kv in f16 q8_0 q4_0; do
    [ -f "$OUT/kl-$kv.log" ] && grep -q 'Mean    KLD' "$OUT/kl-$kv.log" && continue
    guard
    "$BIN/llama-perplexity" "${C[@]}" -ctk "$kv" -ctv "$kv" --kl-divergence-base "$D/f16-base.kld" --kl-divergence \
      > "$OUT/kl-$kv.log" 2>&1
    echo "== $kv"; grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$OUT/kl-$kv.log"
    cool
  done
}

speed() {
  local i=0
  for kv in f16 q8_0 q4_0 q4_0 q8_0 f16; do
    i=$((i+1)); guard
    "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -ub 256 -ctk "$kv" -ctv "$kv" -p 0 -n 64 -d 0,16384 -r 2 -o md \
      > "$OUT/speed-$i-$kv.md" 2>&1
    echo "== $i $kv"; grep -E '^\|' "$OUT/speed-$i-$kv.md" | tail -2
    cool
  done
}

case "${1:-}" in
  kl) kl ;; speed) speed ;; all) kl; speed ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
