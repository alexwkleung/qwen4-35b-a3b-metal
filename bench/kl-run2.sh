#!/bin/bash
# Like kl-run.sh but each arm may splice several donors: name=d1.gguf+d2.gguf ...
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W=$HOME/llm-models/gguf/Qwen4-35B-A3B/work; BASE=$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
V=$W/v/Qwen4-35B-A3B-v-00001-of-00002.gguf
for a in "$@"; do
  n=${a%%=*}; ds=${a#*=}; IFS=+ read -ra dl <<< "$ds"
  python3 -I "$HERE/tools/splice.py" "$BASE" "$V" "${dl[@]}" || exit 1
  "$HERE/bench/kl-weights.sh" arm "$n" "$V"
  rm -f "$V"
done
echo "[$(date +%T)] kl-run2 done"
