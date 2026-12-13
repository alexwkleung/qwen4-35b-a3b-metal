#!/bin/bash
# Q6_K mat-vec decode variants (~/Git/llama.cpp-q6kd), one binary: GGML_METAL_PREP=Q6K_DECODE=0 stock | 1 subnormal + sum(y) bias | 2 exact half.
# v2 should be bit-identical to stock (KL 0 like ctl); v1 changes the rounding (compare with ctl and 0029/0031 rounding control). Decode path (-ub 1), 6 x 1024, q4_0 KV.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
OLD="Q6K_DECODE=0"
OUT=$HERE/bench/results/2026-12-12-q6kd/kl; D=$G/kld/tmp; mkdir -p "$OUT" "$D"
run() { "$B" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -f "$1" -c 1024 --chunks ${CHUNKS:-6} -b 1024 -ub 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "${@:2}"; }
shasum "$B"
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/q6kdb-$c.kld" > "$OUT/base-$c.log" 2>&1
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/q6kdb-$c.kld" --kl-divergence > "$OUT/ctl-$c.log" 2>&1
  GGML_METAL_PREP=Q6K_DECODE=1 run $T --kl-divergence-base "$D/q6kdb-$c.kld" --kl-divergence > "$OUT/v1-$c.log" 2>&1
  GGML_METAL_PREP=Q6K_DECODE=2 run $T --kl-divergence-base "$D/q6kdb-$c.kld" --kl-divergence > "$OUT/v2-$c.log" 2>&1
  for a in ctl v1 v2; do echo "== $c $a"; grep -E 'Mean    KLD|Same top|Mean ln' "$OUT/$a-$c.log"; done
  rm -f "$D/q6kdb-$c.kld"
done 2>&1 | tee "$OUT/log.md"
