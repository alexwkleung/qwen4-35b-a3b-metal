#!/bin/bash
# Build the patched llama.cpp: upstream master at $(cat BASE) + patches/*.patch, Metal, static.
# Usage: ./build.sh            -> ./llama.cpp (gitignored), binaries in ./llama.cpp/build/bin
# env:   LLAMA_DIR=<path>      build somewhere else
#        JOBS=<n>              parallel build jobs (default: all cores)
#        PATCHES=0             plain upstream at BASE, no patches (the stock arm of an A/B; use another LLAMA_DIR)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D="${LLAMA_DIR:-$HERE/llama.cpp}"
BASE="$(cat "$HERE/BASE")"
if [ ! -d "$D/.git" ]; then
  git init -q "$D"
  git -C "$D" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if ! git -C "$D" cat-file -e "$BASE^{commit}" 2>/dev/null; then
  git -C "$D" fetch -q --depth 1 origin "$BASE"
fi
# Re-applying is idempotent: always start from BASE on a local branch.
git -C "$D" checkout -q -B qwen4-metal "$BASE"
if [ "${PATCHES:-1}" != 0 ] && compgen -G "$HERE/patches/*.patch" >/dev/null; then
  git -C "$D" -c user.name=build -c user.email=build@localhost am -q "$HERE"/patches/*.patch
fi
cmake -S "$D" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON >/dev/null
cmake --build "$D/build" -j "${JOBS:-$(sysctl -n hw.ncpu)}" \
      --target llama-server llama-bench llama-perplexity llama-quantize llama-imatrix test-backend-ops
# head-requant: re-quantizes the output head for the two-stage head (make-gguf.sh build; tools/route-dump/)
G="$D/build/ggml/src"
clang++ -std=c++17 -O2 -I"$D/ggml/include" "$HERE/tools/route-dump/head-requant.cpp" -o "$D/build/bin/head-requant" \
  "$G/libggml-cpu.a" "$G/libggml.a" "$G/ggml-metal/libggml-metal.a" $(ls "$G"/ggml-blas/libggml-blas.a 2>/dev/null) \
  "$G/libggml-base.a" -framework Metal -framework Foundation -framework Accelerate -framework MetalKit
n=$(ls "$HERE"/patches/*.patch 2>/dev/null | wc -l | tr -d ' '); [ "${PATCHES:-1}" = 0 ] && n=0
echo "built: $D/build/bin (base $BASE + $n patches)"
