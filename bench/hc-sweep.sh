#!/bin/bash
# Quick paired PPL screen of hc_*_up quant types (re-typed from the Q8_0 trunk, spliced into unsloth's
# UD-IQ2_XXS with gate/up merged): 2 x 512 tokens of code. A screen only; the verdict is KL (kl-weights.sh).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=$HERE/llama.cpp/build/bin
W=$HOME/llm-models/gguf/Qwen4-35B-A3B/work; BASE=$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
C=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt; IMX=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/imatrix_unsloth.gguf_file
X=$W/x/Qwen4-35B-A3B-x-00001-of-00002.gguf
for cfg in "$@"; do
  ty=${cfg%:*}; im=${cfg#*:}
  extra=(); [ "$im" = imx ] && extra=(--imatrix "$IMX")
  "$B/llama-quantize" --allow-requantize ${extra[@]+"${extra[@]}"} --tensor-type "hc_attn_up\.weight=$ty" --tensor-type "hc_ffn_up\.weight=$ty" \
    "$W/q8-hc.gguf" "$W/d.gguf" Q8_0 > "$W/q.log" 2>&1 || { echo "$cfg: quantize failed"; grep -iE "error|fail" "$W/q.log"; continue; }
  python3 -I "$HERE/tools/splice.py" --merge-gate-up "$BASE" "$X" "$W/d.gguf" > /dev/null
  "$B/llama-perplexity" -m "$X" -f "$C" -c 512 --chunks 2 -ngl 99 -fa on 2>&1 | grep -E "Final estimate" | sed "s#^#hc=$cfg: #"
  sleep 5
done
