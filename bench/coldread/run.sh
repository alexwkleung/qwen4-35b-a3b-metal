#!/bin/bash
# Build and run the dependent cold-read microbench. Arg: reps.
set -e
cd "$(dirname "$0")"
clang++ -std=c++17 -O2 -fobjc-arc main.mm -framework Metal -framework Foundation -o coldread
./coldread "${1:-9}"
