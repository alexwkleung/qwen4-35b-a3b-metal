#!/bin/bash
# 0021's decode ported to IQ2_S + IQ3_XXS, plus the Q8_0 mat-vec nsg cap (2026-12-11; patches/0029), vs the same binary with
# GGML_METAL_PREP=IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0 (the old kernels). Method and settings = kd-kl2.sh (decode path -ub 1,
# 6 x 1024, q4_0 KV), whose reverse-sum rounding control measured wiki 0.0032 / code 0.0011: new passes if it is at that level.
# ctl = the old-kernel run repeated (must be 0).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
OLD="IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0"
OUT=$HERE/bench/results/2026-12-11-kd2; D=$G/kld/tmp; mkdir -p "$OUT" "$D"
run() { "$B" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -f "$1" -c 1024 --chunks ${CHUNKS:-6} -b 1024 -ub 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "${@:2}"; }
shasum "$B"
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/kd2b-$c.kld" > "$OUT/base-$c.log" 2>&1
  GGML_METAL_PREP=$OLD run $T --kl-divergence-base "$D/kd2b-$c.kld" --kl-divergence > "$OUT/ctl-$c.log" 2>&1
  run $T --kl-divergence-base "$D/kd2b-$c.kld" --kl-divergence > "$OUT/new-$c.log" 2>&1
  for a in ctl new; do echo "== $c $a"; grep -E 'Mean    KLD|Same top|Mean ln' "$OUT/$a-$c.log"; done
  rm -f "$D/kd2b-$c.kld"
done 2>&1 | tee "$OUT/log.md"
