#!/bin/bash
# Unsloth Dynamic v3.5 UD-IQ2_XXS (2026-12-28, rev b068eecc) vs the served weights, KL vs the Q8_0 reference (kl-weights.sh arm).
#   old          the HEAD=1 trunk (sha fc461688...), i.e. the served weights with the Q5_K head on the GPU
#   new          unsloth's v3.5 shard unchanged
#   new-hcq4     v3.5 with hc_{attn,ffn}_up from old (Q4_K instead of Q8_0; keeps our Q4_K kernel)
#   new-samesize v3.5 with hc_*_up and ffn_up_exps from old (old types and size everywhere, v3.5 bytes in the rest)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; U=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/ud35
export OUT="${OUT:-$HERE/bench/results/2026-12-28-ud35}" KLD=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld; mkdir -p "$OUT"
( while sleep 2; do l=$(sysctl -n kern.memorystatus_level); [ "$l" -lt 5 ] && { echo "[$(date +%T)] level $l: killing" >> "$OUT/guard.log"; pkill -9 -x llama-perplexity; }; done ) & GP=$!
trap 'kill $GP 2>/dev/null' EXIT
for a in ${ARMS:-new old new-hcq4 new-samesize}; do
  m=$U/arms/$a-00001-of-00002.gguf; [ $a = new ] && m=$U/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  "$HERE/bench/kl-weights.sh" arm $a "$m"
done 2>&1 | tee -a "$OUT/kl.md"
echo "[$(date +%T)] done"
