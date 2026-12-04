#!/bin/bash
# Overnight weight-KL run: Q8_0 reference (kl-weights.sh ref), then each arm: splice unsloth's trunk with one
# donor (no gate/up merge), KL on wiki + code, delete the spliced file (internal disk is at its floor).
#   bench/kl-run.sh name=donor.gguf ...      (name=stock means unsloth's file unchanged)
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W=$HOME/llm-models/gguf/Qwen4-35B-A3B/work; BASE=$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
V=$W/v/Qwen4-35B-A3B-v-00001-of-00002.gguf
"$HERE/bench/kl-weights.sh" ref || exit 1
for a in "$@"; do
  n=${a%%=*}; d=${a#*=}
  if [ "$n" = stock ]; then m=$BASE; else python3 -I "$HERE/tools/splice.py" "$BASE" "$V" "$d" || exit 1; m=$V; fi
  "$HERE/bench/kl-weights.sh" arm "$n" "$m"
  rm -f "$V"
done
echo "[$(date +%T)] kl-run done"
