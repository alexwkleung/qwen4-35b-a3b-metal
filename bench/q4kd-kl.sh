#!/bin/bash
# Q4_K mat-vec without int->float (subnormal halves, ~/Git/llama.cpp-q4kd) vs the same binary with GGML_METAL_PREP=Q4K_INT_DECODE=1 (old kernel).
# Designed to be bit-identical (every term scaled by exactly 2^-24): new must give KL 0 like ctl. Decode path (-ub 1), 6 x 1024, q4_0 KV, as kd2-kl.sh.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
OLD="Q4K_INT_DECODE=1"
OUT=$HERE/bench/results/2026-12-11-q4kd; D=$G/kld/tmp; mkdir -p "$OUT" "$D"
run() { "$B" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -f "$1" -c 1024 --chunks ${CHUNKS:-6} -b 1024 -ub 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "${@:2}"; }
shasum "$B"
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/q4kdb-$c.kld" > "$OUT/base-$c.log" 2>&1
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/q4kdb-$c.kld" --kl-divergence > "$OUT/ctl-$c.log" 2>&1
  run $T --kl-divergence-base "$D/q4kdb-$c.kld" --kl-divergence > "$OUT/new-$c.log" 2>&1
  for a in ctl new; do echo "== $c $a"; grep -E 'Mean    KLD|Same top|Mean ln' "$OUT/$a-$c.log"; done
  rm -f "$D/q4kdb-$c.kld"
done 2>&1 | tee "$OUT/log.md"
