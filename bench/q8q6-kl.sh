#!/bin/bash
# Q8_0 -> Q6_K re-type of the always-on hc_{attn,ffn}_down_inject + ffn_{gate,up}_shexp (blocks 0-39; 160 tensors,
# 257.7 -> 198.9 MiB, llama-quantize --allow-requantize --pure with unsloth's imatrix, spliced with tools/splice.py).
# KL gate, exact Q5_K head in both trunks so the re-typed tensors are the only variable:
#   1. each trunk vs the Q8_0 reference (bench/kl-weights.sh arm; comparable with 2026-12-06: 0.2053 wiki / 0.1310 code)
#   2. a6 vs the served trunk directly (same settings), to set against the ~0.003 / ~0.001 rounding floor
# A watcher kills llama-perplexity below memory level 5.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=${LLAMA_DIR:-$HERE/llama.cpp}/build/bin/llama-perplexity
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B; W=$G/q6retype
CUR=$W/trunk-rbf16-00001-of-00002.gguf; A6=$W/trunk-rbf16-a6-00001-of-00002.gguf
PLE=$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
OUT=$HERE/bench/results/2026-12-13-q8-q6-retype/kl; mkdir -p "$OUT" "$G/kld/tmp"
( while sleep 2; do l=$(sysctl -n kern.memorystatus_level); [ "$l" -lt 5 ] && { echo "[$(date +%T)] level $l: killing" >> "$OUT/guard.log"; pkill -9 llama-perplexity; }; done ) & GP=$!
trap 'kill $GP 2>/dev/null' EXIT
shasum "$B" | tee "$OUT/state.txt"; sysctl vm.swapusage kern.memorystatus_level | tee -a "$OUT/state.txt"
for a in cur a6; do [ $a = cur ] && M=$CUR || M=$A6
  KLD=$G/kld OUT=$OUT "$HERE/bench/kl-weights.sh" arm $a "$M"
done 2>&1 | tee "$OUT/vs-q8.md"
run() { "$B" -m "$1" --ple "$PLE" -f "$2" -c 2048 --chunks 6 -b 512 -ub 256 -ngl 99 -fa on "${@:3}"; }
for c in wiki code; do
  [ $c = wiki ] && T=$G/kld/wiki.test.raw || T=$G/kld/corpus-code.txt
  run "$CUR" $T --kl-divergence-base "$G/kld/tmp/cur-$c.kld" > "$OUT/direct-base-$c.log" 2>&1
  run "$CUR" $T --kl-divergence-base "$G/kld/tmp/cur-$c.kld" --kl-divergence > "$OUT/direct-ctl-$c.log" 2>&1
  run "$A6"  $T --kl-divergence-base "$G/kld/tmp/cur-$c.kld" --kl-divergence > "$OUT/direct-a6-$c.log" 2>&1
  for a in ctl a6; do echo "== direct $c $a"; grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Maximum KLD|Same top' "$OUT/direct-$a-$c.log"; done
  rm -f "$G/kld/tmp/cur-$c.kld"
done 2>&1 | tee "$OUT/direct.md"
