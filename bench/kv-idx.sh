#!/bin/bash
# KV vs indexer-cache precision at depth (2026-12-15). Qwen serves Qwen4 with NVFP4 K/V (quantization-aware trained,
# per the vLLM recipe) and an FP8 QSA indexer cache; our build gives the indexer cache -ctk, so the served config runs
# it at q4_0. This splits the 12-03 KV KL (bench/kv-longctx.sh) into its K/V and indexer parts.
# Arms are "K/V type : indexer type"; the indexer type is set with LLAMA_IDX_TYPE_K (bench/kv-idx-type.diff on the served tree, unset = -ctk).
# Same method as kv-longctx.sh: f16 K/V + f16 indexer reference, -c 32768, 6 chunks of llama.cpp source, last 1024
# tokens of each chunk scored (positions ~31k-32k), served weights (hq2k trunk + exact Q5_K head + guard, Q5_1 table,
# sparse MMA). Run on a fresh boot with apps closed and the router stopped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BIN:-$HOME/Git/llama.cpp-idxtype/build/bin/llama-perplexity}"
H=$HOME/llm-models/gguf/Qwen4-35B-A3B/head; G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B
M="$H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf"
PLE=$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
D="${KLD:-$HOME/llm-models/gguf/Qwen4-35B-A3B/kld}"
OUT="${OUT:-$HERE/bench/results/2026-12-15-kv-idx}"
CTX="${CTX:-32768}" CHUNKS="${CHUNKS:-6}" COOL="${COOL:-60}" SWAP_MAX_MB="${SWAP_MAX_MB:-9000}"
ARMS="${ARMS:-f16:f16 q4_0:q4_0 q4_0:q8_0 q8_0:q4_0 q8_0:q8_0 q5_1:q8_0}"
export PPL_SCORE_LAST="${SCORE_LAST:-1024}"
export LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export GGML_METAL_FA_SPARSE_MMA=1
mkdir -p "$OUT" "$D"
C=(-m "$M" --ple "$PLE" -f "$G/kld/corpus-code.txt" -c "$CTX" --chunks "$CHUNKS" -ngl 99 -fa on -ub 256 -b 512)
shasum "$BIN" > "$OUT/binary.sha1"

guard() {
  local lvl; lvl=$(sysctl -n kern.memorystatus_level)
  echo "[$(date +%T)] memorystatus_level=$lvl swap=$(sysctl -n vm.swapusage | awk '{print $6}')"
  if [ "$lvl" -lt 25 ]; then echo "memory level $lvl < 25: close apps / reboot first" >&2; exit 1; fi
}
( while sleep 10; do
    used=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
    if [ "$used" -gt "$SWAP_MAX_MB" ]; then echo "[$(date +%T)] WATCHDOG: swap ${used}M > ${SWAP_MAX_MB}M, killing" >&2
      pkill -f llama-perplexity; kill $$; exit; fi
  done ) &
WD=$!; trap 'kill $WD 2>/dev/null' EXIT

B="$D/kvidx-f16-base.kld"
if [ ! -f "$B" ]; then
  guard; echo "== base (f16 K/V, f16 indexer)"
  LLAMA_IDX_TYPE_K=f16 "$BIN" "${C[@]}" -ctk f16 -ctv f16 --kl-divergence-base "$B" > "$OUT/base.log" 2>&1
  sleep "$COOL"
fi
for a in $ARMS; do
  kv=${a%%:*} idx=${a##*:}; L="$OUT/kl-kv_$kv-idx_$idx.log"
  [ -f "$L" ] && grep -q 'Mean    KLD' "$L" && continue
  guard; echo "== K/V $kv, indexer $idx"
  LLAMA_IDX_TYPE_K=$idx "$BIN" "${C[@]}" -ctk "$kv" -ctv "$kv" --kl-divergence-base "$B" --kl-divergence > "$L" 2>&1
  grep -E 'type_k = |Mean    KLD|Median  KLD|99.0%   KLD|Same top p' "$L" | sort -u
  sleep "$COOL"
done
echo "[$(date +%T)] done; base logits kept at $B (~3 GB, delete when finished)"
