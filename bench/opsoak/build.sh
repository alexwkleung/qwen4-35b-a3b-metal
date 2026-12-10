#!/bin/bash
# build.sh <llama.cpp dir> <tool> [out]: link opsoak / headmv against that tree's ggml
L=$1; B=$L/build/ggml/src; cd "$(dirname "$0")" && clang++ -std=c++17 -O2 -I$L/ggml/include $2.cpp -o ${3:-$2} $B/libggml-cpu.a $B/libggml.a $B/ggml-metal/libggml-metal.a $(ls $B/ggml-blas/libggml-blas.a 2>/dev/null) $B/libggml-base.a -framework Metal -framework Foundation -framework Accelerate -framework MetalKit
