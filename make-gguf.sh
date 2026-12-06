#!/bin/bash
# Produce the two files serve.sh loads, in ./gguf/:
#   Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf   trunk: unsloth's UD-IQ2_XXS shard 1 with the 41 MoE routers
#                                                        (ffn_gate_inp) stored BF16 instead of F32. Bit-identical
#                                                        values: every F32 router value is an exact BF16.
#   Qwen4-35B-A3B-engram-Q5_1.gguf_file                  n-gram table: unsloth's own file, unchanged (mirrored in
#                                                        HF_REPO; same sha256 as unsloth's).
# Two ways:
#   ./make-gguf.sh fetch   download both from this recipe's HF repo; verify sha256 (default)
#   ./make-gguf.sh build   rebuild the trunk from unsloth's shard 1 (tools/retype-float.py + tools/splice.py) and take
#                          the table from unsloth; the result is byte-identical to the published files (same sha256)
# env: OUT_DIR (default ./gguf), LLAMA_DIR (default ./llama.cpp, from build.sh: its gguf-py is used), HF_REPO
# Disk: fetch 25.3 GiB; build ~36.5 GiB peak (unsloth's shard 11.1 + trunk 11.0 + table 14.3), 25.3 after.
# The unsloth shard is kept in $OUT_DIR/src/ after a build; delete it yourself.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT_DIR:-$HERE/gguf}"; D="${LLAMA_DIR:-$HERE/llama.cpp}"
HF_REPO="${HF_REPO:-alexwkleung/Qwen4-35B-A3B-Metal-GGUF}"
TRUNK=Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
TRUNK_SHA=fc461688077bbb689043900883642f8a247c4b51ea1616b2fb39342a1c3003f1
SRC_REPO=unsloth/Qwen4-35B-A3B-GGUF; SRC_REV=85a51187d937d87d799be9a10fa30732ee31432c
SRC=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
SRC_SHA=514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295
TABLE=Qwen4-35B-A3B-engram-Q5_1.gguf_file
TABLE_SHA=00cb6246372f4365b26eeda2fbda9c73f3a4292477e856be90e61aaf5759d0ae
check() { echo "$2  $1" | shasum -a 256 -c - ; }
mkdir -p "$OUT"

table() {   # the Q5_1 n-gram table: $1 = mirror (HF_REPO) or unsloth (pinned revision)
  if [ ! -s "$OUT/$TABLE" ]; then
    if [ "$1" = mirror ]; then hf download "$HF_REPO" "$TABLE" --local-dir "$OUT"
    else hf download "$SRC_REPO" "engram/$TABLE" --revision "$SRC_REV" --local-dir "$OUT/src"
         mv "$OUT/src/engram/$TABLE" "$OUT/$TABLE"; fi
  fi
  check "$OUT/$TABLE" "$TABLE_SHA"
}

case "${1:-fetch}" in
fetch)
  [ -s "$OUT/$TRUNK" ] || hf download "$HF_REPO" "$TRUNK" --local-dir "$OUT"
  check "$OUT/$TRUNK" "$TRUNK_SHA"
  table mirror ;;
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
  table unsloth ;;
*) echo "usage: $0 [fetch|build]" >&2; exit 1 ;;
esac
echo "ready: ./serve.sh"
