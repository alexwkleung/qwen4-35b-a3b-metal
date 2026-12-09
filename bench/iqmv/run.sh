#!/bin/bash
# Build and run the IQ2_XXS expert gate/up microbench. Arg: reps (0 = correctness check only).
set -e
cd "$(dirname "$0")"
clang++ -std=c++17 -O2 -fobjc-arc main.mm -framework Metal -framework Foundation -o iqmv
./iqmv "${1:-7}"
