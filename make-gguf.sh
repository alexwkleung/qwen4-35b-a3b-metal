#!/bin/bash
# Produce the files serve.sh loads, in ./gguf/. HEAD=2 (default, the two-stage output head, patch 0010):
#   Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf  trunk: unsloth's UD-IQ2_XXS shard 1 with the 41 MoE routers
#                                                            stored BF16 (bit-identical values) and output.weight
#                                                            re-quantized Q5_K -> Q2_K (the shortlist head; imatrix =
#                                                            data/head-imatrix-public.f32, from wikitext-2 + llama.cpp
#                                                            source hidden states)
#   Qwen4-35B-A3B-head-Q5_K.gguf                             unsloth's Q5_K output.weight, bytes unchanged, alone: the
#                                                            exact head that re-scores the shortlist (mmapped, not wired)
#   Qwen4-35B-A3B-engram-Q5_1.gguf_file                      n-gram table: unsloth's own file, unchanged
# HEAD=1: the plain trunk (Q5_K head on the GPU, no two-stage) instead of the first two:
#   Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
# VISION=1 adds the vision projector (optional; serve.sh VISION=1):
#   Qwen4-35B-A3B-mmproj-F16.gguf                            unsloth's mmproj-F16.gguf, bytes unchanged (858 MiB)
# Two ways:
#   ./make-gguf.sh fetch   download from this recipe's HF repo; verify sha256 (default)
#   ./make-gguf.sh build   rebuild from unsloth's files (tools/retype-float.py, splice.py, head-requant, head-files.py);
#                          byte-identical to the published files (same sha256)
# env: HEAD (2|1), VISION (0|1, default 0), OUT_DIR (default ./gguf), LLAMA_DIR (default ./llama.cpp, from build.sh: its gguf-py and
#      head-requant are used), HF_REPO
# Disk: HEAD=2 fetch 26.4 GiB, HEAD=1 fetch 25.3 GiB; build ~37 GiB peak. The unsloth shard is kept in $OUT_DIR/src/
# after a build; delete it yourself.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HERE/gguf}"; D="${LLAMA_DIR:-$HERE/llama.cpp}"; HEAD="${HEAD:-2}"
HF_REPO="${HF_REPO:-alexwkleung/Qwen4-35B-A3B-Metal-GGUF}"
TRUNK=Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
TRUNK_SHA=fc461688077bbb689043900883642f8a247c4b51ea1616b2fb39342a1c3003f1
HQ2K=Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
HQ2K_SHA=a8b629dcfd806495a1d44fbf8c4fd5b3f7fef45f84853a300202dbf547234fb3
EXACT=Qwen4-35B-A3B-head-Q5_K.gguf
EXACT_SHA=4df20224cfb856ca4d687fc0ce2a21fb25b8900fe877b9505689a958e47c8b61
# pinned: this revision is unsloth Dynamic v3.1. main has been Dynamic v3.5 since 2026-12-28 (different bytes, +496 MiB, higher KL)
SRC_REPO=unsloth/Qwen4-35B-A3B-GGUF; SRC_REV=85a51187d937d87d799be9a10fa30732ee31432c
SRC=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
SRC_SHA=514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295
TABLE=Qwen4-35B-A3B-engram-Q5_1.gguf_file
TABLE_SHA=00cb6246372f4365b26eeda2fbda9c73f3a4292477e856be90e61aaf5759d0ae
MMPROJ=Qwen4-35B-A3B-mmproj-F16.gguf
MMPROJ_SHA=3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6
VISION="${VISION:-0}"
check() { echo "$2  $1" | shasum -a 256 -c - ; }
case "$HEAD" in 1|2) ;; *) echo "HEAD must be 1 or 2" >&2; exit 1 ;; esac
mkdir -p "$OUT"

table() {   # the Q5_1 n-gram table: $1 = mirror (HF_REPO) or unsloth (pinned revision)
  if [ ! -s "$OUT/$TABLE" ]; then
    if [ "$1" = mirror ]; then hf download "$HF_REPO" "$TABLE" --local-dir "$OUT"
    else hf download "$SRC_REPO" "engram/$TABLE" --revision "$SRC_REV" --local-dir "$OUT/src"
         mv "$OUT/src/engram/$TABLE" "$OUT/$TABLE"; fi
  fi
  check "$OUT/$TABLE" "$TABLE_SHA"
}
fetch1() { [ -s "$OUT/$1" ] || hf download "$HF_REPO" "$1" --local-dir "$OUT"; check "$OUT/$1" "$2"; }
mmproj() {   # the vision projector, only with VISION=1: $1 = mirror (HF_REPO) or unsloth (pinned revision)
  [ "$VISION" = 1 ] || return 0
  if [ ! -s "$OUT/$MMPROJ" ]; then
    if [ "$1" = mirror ]; then hf download "$HF_REPO" "$MMPROJ" --local-dir "$OUT"
    else hf download "$SRC_REPO" mmproj-F16.gguf --revision "$SRC_REV" --local-dir "$OUT/src"
         mv "$OUT/src/mmproj-F16.gguf" "$OUT/$MMPROJ"; fi
  fi
  check "$OUT/$MMPROJ" "$MMPROJ_SHA"
}

case "${1:-fetch}" in
fetch)
  if [ "$HEAD" = 2 ]; then fetch1 "$HQ2K" "$HQ2K_SHA"; fetch1 "$EXACT" "$EXACT_SHA"
  else fetch1 "$TRUNK" "$TRUNK_SHA"; fi
  table mirror; mmproj mirror ;;
build)
  [ -d "$D/gguf-py" ] || { echo "run ./build.sh first (the tools use its gguf-py)" >&2; exit 1; }
  python3 -c 'import numpy' 2>/dev/null || { echo "needs numpy: pip install numpy" >&2; exit 1; }
  [ -s "$OUT/src/$SRC" ] || hf download "$SRC_REPO" "$SRC" --revision "$SRC_REV" --local-dir "$OUT/src"
  check "$OUT/src/$SRC" "$SRC_SHA"
  # 1. the 41 routers as BF16 (the tool reports the worst rounding error: it must be 0)
  GGUF_PY="$D/gguf-py" python3 -I "$HERE/tools/retype-float.py" "$OUT/src/$SRC" "$OUT/src/routers-bf16.gguf" bf16 \
    'ffn_gate_inp\.weight$'
  # 2. unsloth's shard byte for byte, with the routers taken from step 1
  GGUF_PY="$D/gguf-py" python3 -I "$HERE/tools/splice.py" "$OUT/src/$SRC" "$OUT/$TRUNK" "$OUT/src/routers-bf16.gguf"
  rm -f "$OUT/src/routers-bf16.gguf"
  check "$OUT/$TRUNK" "$TRUNK_SHA"
  if [ "$HEAD" = 2 ]; then
    # 3. the Q2_K shortlist head (public-text imatrix) spliced into the trunk; the Q5_K head saved on its own
    [ -x "$D/build/bin/head-requant" ] || { echo "missing $D/build/bin/head-requant (./build.sh)" >&2; exit 1; }
    RAW_OUT="$OUT/src/head-q2k.raw" "$D/build/bin/head-requant" "$OUT/$TRUNK" q2_K /dev/null "$HERE/data/head-imatrix-public.f32"
    GGUF_PY="$D/gguf-py" python3 -I "$HERE/tools/head-files.py" "$OUT/$TRUNK" "$OUT/src/head-q2k.raw" "$OUT/$EXACT" \
      "$OUT/src/head-donor.gguf"
    GGUF_PY="$D/gguf-py" python3 -I "$HERE/tools/splice.py" "$OUT/$TRUNK" "$OUT/$HQ2K" "$OUT/src/head-donor.gguf"
    rm -f "$OUT/src/head-q2k.raw" "$OUT/src/head-donor.gguf" "$OUT/$TRUNK"
    check "$OUT/$HQ2K" "$HQ2K_SHA"; check "$OUT/$EXACT" "$EXACT_SHA"
  fi
  table unsloth; mmproj unsloth ;;
*) echo "usage: [HEAD=2|1] $0 [fetch|build]" >&2; exit 1 ;;
esac
echo "ready: $([ "$VISION" = 1 ] && echo 'VISION=1 ')./serve.sh$([ "$HEAD" = 1 ] && echo ' (HEAD=1)')"
