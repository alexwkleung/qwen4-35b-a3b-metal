#!/bin/bash
# New 2-bit mat-vecs (IQ2_XXS + IQ2_XS) vs the old, on fixed text through the DECODE path (-ub 1), next to a rounding control:
# ctl = the old kernels with each grid entry's 8 products summed in reverse. kd passes if its KL is at ctl's level.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; W=${W:-$HOME/Git/llama.cpp-q4ovl/arms}
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
[ "$(shasum "$W"/ppl-{base,ctl,kd} | cut -d" " -f1 | sort -u | wc -l)" -eq 3 ] || { echo "arms are not three different binaries" >&2; exit 1; }
OUT=$HERE/bench/results/2026-12-09-kd-kl2; D=$G/kld/tmp; mkdir -p "$OUT" "$D"
run() { "$W/ppl-$1" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
  -f "$2" -c 1024 --chunks ${CHUNKS:-6} -b 1024 -ub 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 "${@:3}"; }
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  run base $T --kl-divergence-base "$D/kd2-$c.kld" > "$OUT/base-$c.log" 2>&1
  for a in ctl kd; do run $a $T --kl-divergence-base "$D/kd2-$c.kld" --kl-divergence > "$OUT/$a-$c.log" 2>&1
    echo "== $c $a"; grep -E 'PPL|KLD|Same top' "$OUT/$a-$c.log"; done
  rm -f "$D/kd2-$c.kld"
done | tee "$OUT/log.md"
