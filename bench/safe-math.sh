#!/bin/bash
# Metal shader math mode (2026-12-11): GGML_METAL_MATH=safe (MTLMathModeSafe) vs Metal's default fast math, same binary.
# Needs ./llama.cpp + bench/safe-math.diff (LLAMA_DIR). Three questions:
#   q8    does safe math move the GPU closer to the Q8_0 CPU reference? (kl-weights.sh method: 6 x 2048, f16 KV,
#         two-stage head with the exact Q5_K re-score, as serve.sh and the 12-10 KL runs)
#   floor does safe math shrink the summation-order floor? GDN 8-lane kernel on vs off (patches 0027/0028; 0.0034 on
#         wiki under fast math, 2026-12-10), measured under fast and under safe, with an off-vs-off control
#   deep  safe vs fast at 8k (QSA engaged), served prefill path (-ub 1024, q4_0 KV)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
R=${R:-$HERE/bench/results/2026-12-11-safe-math}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B
M=$D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=$D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
KREF=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld
K=$G/tmp; mkdir -p "$K"
export LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
corpus() { case $1 in wiki) echo "$G/wiki.test.raw" ;; code) echo "$G/corpus-code.txt" ;; esac; }
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l" >> "$R/log.md"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" | tee -a "$R/log.md"; exit 1; }; }
summ() { grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Maximum KLD|Same top p' "$1" | tee -a "$R/log.md"; }
# ppl <tag> <math> <lanes8> <corpus> <args...>
ppl() { local t=$1 m=$2 l=$3 c=$4; shift 4; guard; sleep 30
        GGML_METAL_MATH=$m GGML_METAL_GDN_LANES8=$l "$BIN/llama-perplexity" -m "$M" --ple "$PLE" -f "$(corpus $c)" -ngl 99 -fa on "$@" \
          > "$R/$t.log" 2>&1
        echo "== $t ($c, math=$m, lanes8=$l)" | tee -a "$R/log.md"; summ "$R/$t.log"; }
shasum -a 256 "$BIN/llama-perplexity" | tee -a "$R/log.md"
for step in ${STEPS:-q8 floor deep}; do case $step in
q8)
  for c in wiki code; do for m in fast safe; do
    ppl q8-$m-$c $m 1 $c -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$KREF/q8ref-q51-$c.kld" --kl-divergence
  done; done ;;
floor)
  for m in fast safe; do
    ppl floor-$m-base $m 0 wiki -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/floor-$m.kld"
    ppl floor-$m-on   $m 1 wiki -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/floor-$m.kld" --kl-divergence
    ppl floor-$m-ctrl $m 0 wiki -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/floor-$m.kld" --kl-divergence
    rm -f "$K/floor-$m.kld"
  done ;;
deep)
  for c in code wiki; do
    ppl deep-fast-$c       fast 1 $c -c 8192 --chunks 2 -b 1024 -ub 1024 -ctk q4_0 -ctv q4_0 --kl-divergence-base "$K/deep-$c.kld"
    ppl deep-safe-$c       safe 1 $c -c 8192 --chunks 2 -b 1024 -ub 1024 -ctk q4_0 -ctv q4_0 --kl-divergence-base "$K/deep-$c.kld" --kl-divergence
    ppl deep-ctrl-$c       fast 1 $c -c 8192 --chunks 2 -b 1024 -ub 1024 -ctk q4_0 -ctv q4_0 --kl-divergence-base "$K/deep-$c.kld" --kl-divergence
    rm -f "$K/deep-$c.kld"
  done ;;
esac; done
echo DONE | tee -a "$R/log.md"
