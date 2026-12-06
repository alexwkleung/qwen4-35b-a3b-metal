#!/bin/bash
# n-gram table precision (2026-12-06): IQ4_NL (unsloth's default, 7.6% row RMSE vs BF16) vs Q5_1 (3.8%), on the
# served trunk (UD-IQ2_XXS, BF16 routers) on Metal. The table is the only variable:
#   ref     trunk + Q5_1 table                         -> base logits (written to the SanDisk: internal is at its floor)
#   iq4nl   trunk + IQ4_NL table          vs ref       -> the table effect
#   ctrl    trunk + Q5_1, GGML_METAL_FA_SPARSE_MMA=0   -> the rounding-noise floor (same weights, other summation order)
# Same corpora / chunking as kl-weights.sh (6 x 2048, second half scored). One corpus at a time, base deleted after.
#   bench/kl-table.sh <q5_1-table-file>
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$HERE/llama.cpp/build/bin"
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B
M=$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
IQ4=$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
Q51=$1
D=$G/kld/tmp; mkdir -p "$D"
OUT=$HERE/bench/results/2026-12-06-kl-table; mkdir -p "$OUT"
corpus() { case $1 in wiki) echo "$G/kld/wiki.test.raw" ;; code) echo "$G/kld/corpus-code.txt" ;; esac; }
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" >&2; exit 1; }; }
summ() { grep -E 'Mean PPL\(Q\)  |Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$1"; }
run() { "$BIN/llama-perplexity" -m "$M" -f "$(corpus $1)" -c 2048 --chunks 6 -b 512 -ub 256 -ngl 99 -fa on "${@:2}"; }
for c in wiki code; do
  guard; run $c --ple "$Q51" --kl-divergence-base "$D/q51-$c.kld" > "$OUT/ref-$c.log" 2>&1
  grep -E 'Final estimate' "$OUT/ref-$c.log"
  for arm in iq4nl ctrl; do
    sleep 60; guard
    if [ $arm = iq4nl ]; then run $c --ple "$IQ4" --kl-divergence-base "$D/q51-$c.kld" --kl-divergence > "$OUT/$arm-$c.log" 2>&1
    else GGML_METAL_FA_SPARSE_MMA=0 run $c --ple "$Q51" --kl-divergence-base "$D/q51-$c.kld" --kl-divergence > "$OUT/$arm-$c.log" 2>&1; fi
    echo "== $arm $c"; summ "$OUT/$arm-$c.log"
  done
  rm -f "$D/q51-$c.kld"; sleep 60
done
echo "[$(date +%T)] done"
