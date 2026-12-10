#!/bin/bash
# INVALID RESULTS: both arms ran the new kernel (FINDINGS 2026-12-09, patch 0021). Use kd-kl2.sh.
# Kapitsa-style IQ2_XXS decode (2026-12-09): next-token KL of the new kernel against the old, on the DECODE path.
# llama-perplexity at -ub 1 so every token runs the mat-vec kernels (prefill batches use mul_mm, which this does not
# touch). build-base = the tree before the change, build = with it. Served config otherwise (two-stage head, Q5_1 table).
#   bench/kd-kl.sh [out-dir-name]
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B
H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head
M=$H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
OUT=$HERE/bench/results/${1:-2026-12-09-kd-kl}; mkdir -p "$OUT"
D=$G/kld/tmp; mkdir -p "$D"
corpus() { case $1 in wiki) echo "$G/kld/wiki.test.raw" ;; code) echo "$G/kld/corpus-code.txt" ;; esac; }
run() { "$HERE/llama.cpp/$1/bin/llama-perplexity" -m "$M" --ple "$PLE" -f "$(corpus $2)" -c 512 --chunks 4 -b 512 -ub 1 \
          -ngl 99 -fa on "${@:3}"; }
for c in wiki code; do
  [ "$(sysctl -n kern.memorystatus_level)" -ge 20 ] || { echo "memory level low" >&2; exit 1; }
  run build-base $c --kl-divergence-base "$D/kd-base-$c.kld" > "$OUT/base-$c.log" 2>&1
  run build      $c --kl-divergence-base "$D/kd-base-$c.kld" --kl-divergence > "$OUT/kd-$c.log" 2>&1
  run build-base $c --kl-divergence-base "$D/kd-base-$c.kld" --kl-divergence > "$OUT/ctrl-$c.log" 2>&1
  rm -f "$D/kd-base-$c.kld"
  for a in kd ctrl; do echo "== $c $a"; grep -E 'Mean    KLD|Maximum KLD|99.0%   KLD|Same top p' "$OUT/$a-$c.log"; done
done
