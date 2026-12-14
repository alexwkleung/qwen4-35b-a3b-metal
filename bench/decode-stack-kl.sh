#!/bin/bash
# Do the decode kernel patches add up? One binary (the served build), the one-token path (-ub 1), exact Q5_K head on the GPU,
# f16 KV, each arm against the Q8_0 reference (bench/kl-weights.sh's, 6 x 2048, second half scored):
#   new = the build as served (patches 0005, 0021, 0029, 0031, 0032 on)
#   old = every decode mat-vec patch reverted by its switch
# If rounding-order changes accumulated, new would sit further from Q8_0 than old.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; M=$G/q6retype/trunk-rbf16-00001-of-00002.gguf   # = make-gguf.sh HEAD=1 trunk (sha fc461688...)
PLE=$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
OUT=$HERE/bench/results/2026-12-13-decode-stack-kl; mkdir -p "$OUT"
OLD="IQ2XXS_TABLE_DECODE=1,IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0,Q4K_INT_DECODE=1,Q6K_DECODE=0"
( while sleep 2; do l=$(sysctl -n kern.memorystatus_level); [ "$l" -lt 5 ] && { echo "[$(date +%T)] level $l: killing" >> "$OUT/guard.log"; pkill -9 llama-perplexity; }; done ) & GP=$!
trap 'kill $GP 2>/dev/null' EXIT
shasum "$B" | tee "$OUT/state.txt"; sysctl vm.swapusage kern.memorystatus_level | tee -a "$OUT/state.txt"
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  for a in new old; do
    if [ $a = old ]; then export GGML_METAL_PREP=$OLD GGML_METAL_Q4K_NOSPLIT=1; else unset GGML_METAL_PREP GGML_METAL_Q4K_NOSPLIT; fi
    "$B" -m "$M" --ple "$PLE" -f "$T" -c 2048 --chunks 6 -b 2048 -ub 1 -ngl 99 -fa on \
      --kl-divergence-base "$G/kld/q8ref-q51-$c.kld" --kl-divergence > "$OUT/$a-$c.log" 2>&1
    echo "== $c $a"; grep -E 'Mean PPL\(Q\)  |Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$OUT/$a-$c.log"
  done
done 2>&1 | tee "$OUT/log.md"
