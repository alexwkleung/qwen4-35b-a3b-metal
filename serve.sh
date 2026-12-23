#!/bin/bash
# llama-server for Qwen4-35B-A3B on the patched build. OpenAI API on 127.0.0.1:$PORT.
# Usage: ./serve.sh [ctx] [ubatch]          defaults 65536 1024
# env:
#   HEAD       2 (default): two-stage output head (patch 0010) -- the hq2k trunk's Q2_K head shortlists 256 tokens,
#              the exact Q5_K head (EXACT, mmapped, not wired) re-scores them on the CPU. Same top-20 logits as HEAD=1
#              (to rounding), +6-7% decode empty / +2-4% at 16k, ~0.17 GiB less wired (FINDINGS.md). Exact for
#              sampling only while top_k <= 20-ish: tokens outside the shortlist keep the Q2_K head's logits.
#              HEAD_CACHE = re-scored rows kept in RAM (default 16384, 22 MiB). HEAD=1: the plain trunk, Q5_K on GPU.
#              HEAD_GUARD=<margin> (patch 0011, default 3.5; 0 = off): also re-score outside tokens whose Q2_K logit is
#              within <margin> of the 20th exact one -- exact top 20 by construction, since the Q2_K head's largest error
#              near the cutoff measured 3.1. Cost ~0.1 ms/token, not measurable end to end. Logs catches every 1024 tokens.
#   GGUF       trunk (default ./gguf/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf; HEAD=1:
#              ./gguf/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf)
#   EXACT      exact head for HEAD=2 (default ./gguf/Qwen4-35B-A3B-head-Q5_K.gguf)
#   PLE        n-gram table (default ./gguf/Qwen4-35B-A3B-engram-Q5_1.gguf_file). Required: the trunk's header names a
#              second shard that is not shipped, and --ple supplies the table in its place.
#   LLAMA_BIN  llama-server (default ./llama.cpp/build/bin/llama-server)
#   KVQ        KV cache type, default q4_0: KL 0.0029 vs f16 at 32k depth, same decode speed (FINDINGS.md).
#              KVQ=q8_0 (KL 0.0009), KVQ=0 = f16. KV exists in only 10 of 40 layers, so it is small either way.
#   CKPT=1     checkpoints at tool/assistant message starts (patch 0002): fewer re-prefilled tokens when an agent
#              harness drops older tool results. CKPT_N of them (default 8, 63 MiB each: a 42-turn replay re-prefills
#              10.2% fewer prompt tokens than 4, 12 only 1.4% more). Default on.
#   SLOT_SWAP=0  do not save a long conversation to the SSD when an unrelated request (e.g. a subagent) replaces it (patch
#              0024). Up to 4 files, ~0.3-0.9 GiB each, in the macOS per-user temp folder; deleted when the server stops.
#   KEEP_ALIVE=180  keep the weights wired 180 s after the last request (ggml-metal's default) instead of 5 s. At 5 s
#              they unwire ~9 s into idle (11.76 -> 1.35 GiB wired) and the next request costs +0.2 s, 3.8 s if
#              another process used the memory in between.
#   CKPT_FILES=0  keep the checkpoint states in process memory instead of unlinked mapped files in the per-user temp
#              folder (patch 0033). In files they are written out and dropped under memory pressure, not compressed
#              or swapped; restores are identical and take ~0.2 s.
#   THINK=0    reasoning off (reasoning_effort=off) + the card's non-thinking sampler.
#   EFFORT     low|high|xhigh (template default: high). Anything else makes the template raise.
#   FA_MMA=0   QSA prefill attention on the vec kernel instead of patch 0009's simdgroup-matrix kernel.
#   VISION=1   load the vision projector (Qwen4-35B-A3B-mmproj-F16.gguf; ./make-gguf.sh with VISION=1). Off by default.
#              The encoder runs on the CPU (nothing extra wired on Metal; its ~0.9 GiB is pageable, so expect ~0.8 GiB
#              more swap on a 16 GB machine at 64k); MMPROJ_GPU=1 puts it on Metal (unmeasured). ~9-14 s per
#              ~400-token image, decode unchanged. IMG_MAX caps image tokens per image (default 1024,
#              never above the ubatch). MMPROJ = path.
#   PORT NP CACHE_RAM TEMP TOPP TOPK PRES
# Sampling defaults = the Qwen/Qwen4-35B-A3B card: thinking temp 1.0 / top_p 0.95 / top_k 20 / presence 0;
# non-thinking temp 0.7 / top_p 0.8 / top_k 20 / presence 1.5.
HERE="$(cd "$(dirname "$0")" && pwd)"
HEAD="${HEAD:-2}"
if [ "$HEAD" = 2 ]; then
  GGUF="${GGUF:-$HERE/gguf/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf}"
  EXACT="${EXACT:-$HERE/gguf/Qwen4-35B-A3B-head-Q5_K.gguf}"
  [ -s "$EXACT" ] || { echo "missing exact head $EXACT (./make-gguf.sh)" >&2; exit 1; }
  export LLAMA_HEAD_EXACT="$EXACT" LLAMA_HEAD_N="${HEAD_N:-256}" LLAMA_HEAD_CACHE="${HEAD_CACHE:-16384}"
  export LLAMA_HEAD_GUARD="${HEAD_GUARD:-3.5}"
else
  GGUF="${GGUF:-$HERE/gguf/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf}"
fi
PLE="${PLE:-$HERE/gguf/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
LLAMA_BIN="${LLAMA_BIN:-$HERE/llama.cpp/build/bin/llama-server}"
CTX="${1:-65536}"; UB="${2:-1024}"
[ -s "$GGUF" ] || { echo "missing $GGUF (./make-gguf.sh$([ "$HEAD" = 1 ] && echo ' with HEAD=1'))" >&2; exit 1; }
[ -s "$PLE" ] || { echo "missing n-gram table $PLE (./make-gguf.sh)" >&2; exit 1; }
[ -x "$LLAMA_BIN" ] || { echo "missing $LLAMA_BIN (./build.sh)" >&2; exit 1; }
KVQ="${KVQ:-q4_0}"; KV=(); case "$KVQ" in 0) ;; 1) KV=(-ctk q8_0 -ctv q8_0) ;; *) KV=(-ctk "$KVQ" -ctv "$KVQ") ;; esac
if [ "${CKPT:-1}" = 1 ]; then
  export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS="${CKPT_N:-8}"
  export LLAMA_CKPT_PIN="${LLAMA_CKPT_PIN:-1}"   # patch 0023: cheaper harness sheds; 0 = off
fi
# CKPT_FILES (patch 0033, default 1 since 2026-12-15; 0 = process memory): checkpoint states in unlinked files in the per-user temp folder instead of process memory.
if [ "${CKPT_FILES:-1}" = 1 ]; then
  CKD="$(getconf DARWIN_USER_TEMP_DIR)qwen4-ckpt"; mkdir -p -m 700 "$CKD" && export LLAMA_CKPT_DIR="$CKD"
fi
# KEEP_ALIVE=<seconds> (default 5; ggml-metal's own default is 180): how long the Metal buffers stay wired after the last request.
export GGML_METAL_RESIDENCY_KEEP_ALIVE_S="${KEEP_ALIVE:-${GGML_METAL_RESIDENCY_KEEP_ALIVE_S:-5}}"
if [ "${SLOT_SWAP:-1}" = 1 ]; then
  SWAPD="$(getconf DARWIN_USER_TEMP_DIR)qwen4-slot-swap"; mkdir -p -m 700 "$SWAPD" && export LLAMA_SLOT_SWAP="$SWAPD"
fi
if [ "${THINK:-1}" = 0 ]; then
  EFF=(--chat-template-kwargs '{"reasoning_effort":"off","enable_thinking":false}')
  TEMP="${TEMP:-0.7}"; TOPP="${TOPP:-0.8}"; TOPK="${TOPK:-20}"; PRES="${PRES:-1.5}"
else
  EFF=(); [ -n "${EFFORT:-}" ] && EFF=(--chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}")
  TEMP="${TEMP:-1.0}"; TOPP="${TOPP:-0.95}"; TOPK="${TOPK:-20}"; PRES="${PRES:-0}"
fi
[ "$HEAD" = 2 ] && { [ "$TOPK" -le 0 ] || [ "$TOPK" -gt 64 ]; } && \
  echo "warning: TOPK=$TOPK with HEAD=2 -- tokens outside the 256 shortlist keep approximate (Q2_K) logits" >&2
[ -n "${FA_MMA:-}" ] && export GGML_METAL_FA_SPARSE_MMA="$FA_MMA"
MM=()
if [ "${VISION:-0}" = 1 ]; then
  MMPROJ="${MMPROJ:-$HERE/gguf/Qwen4-35B-A3B-mmproj-F16.gguf}"
  [ -s "$MMPROJ" ] || { echo "VISION=1 but $MMPROJ is missing (VISION=1 ./make-gguf.sh)" >&2; exit 1; }
  # an image split across micro-batches gets the wrong n-gram history for its first tokens after the split (llama.cpp #33885)
  IMG_MAX="${IMG_MAX:-1024}"
  if [ "$IMG_MAX" -gt "$UB" ]; then echo "IMG_MAX $IMG_MAX is above ubatch $UB; capping images at $UB tokens" >&2; IMG_MAX="$UB"; fi
  MM=(--mmproj "$MMPROJ" --image-max-tokens "$IMG_MAX")
  [ "${MMPROJ_GPU:-0}" = 1 ] || MM+=(--no-mmproj-offload)
fi
exec "$LLAMA_BIN" -m "$GGUF" --ple "$PLE" -ngl 99 -c "$CTX" -fa on -ub "$UB" ${KV[@]+"${KV[@]}"} \
  -np "${NP:-1}" --cache-ram "${CACHE_RAM:-0}" --jinja ${EFF[@]+"${EFF[@]}"} ${MM[@]+"${MM[@]}"} \
  --temp "$TEMP" --top-p "$TOPP" --top-k "$TOPK" --min-p 0 --presence-penalty "$PRES" \
  --host 127.0.0.1 --port "${PORT:-8080}"
