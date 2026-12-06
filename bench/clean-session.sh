#!/bin/bash
# Clean-boot speed session (run after a reboot, browser and other heavy apps closed, router stopped):
#   1. stock baseline   llama-bench pp512 / tg64, r=3
#   2. op table         test-backend-ops perf at Qwen4's decode shapes (patch 0003, Q4_PERF=1), Metal
#   3. KV speed         bench/kv-longctx.sh speed (tg64 at depth 0 and 16384, f16/q8_0/q4_0, ABBA)
# Each step is gated on kern.memorystatus_level >= 25 and followed by a cooldown (gotcha 17: thermal).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
M="${GGUF:-$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
OUT="${OUT:-$HERE/bench/results/$(date +%F)-clean-session}"; COOL="${COOL:-150}"
mkdir -p "$OUT"
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l swap=$(sysctl -n vm.swapusage | awk '{print $6}') load=$(sysctl -n vm.loadavg | awk '{print $2}')"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" >&2; exit 1; }; }
cool() { echo "[$(date +%T)] cooldown ${COOL}s"; sleep "$COOL"; }

guard
"$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -p 512 -n 64 -r 3 -o md > "$OUT/1-baseline.md" 2>&1
grep -E '^\|' "$OUT/1-baseline.md"
cool

guard
for op in MUL_MAT MUL_MAT_ID; do
  Q4_PERF=1 "$BIN/test-backend-ops" perf -o "$op" -b MTL0 > "$OUT/2-ops-$op.txt" 2>&1
done
python3 "$HERE/tools/opstable.py" "$OUT"/2-ops-*.txt || true
cool

OUT="$OUT/3-kv" COOL="$COOL" "$HERE/bench/kv-longctx.sh" speed
