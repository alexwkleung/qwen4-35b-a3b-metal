#!/bin/bash
# Sweep IQ mat-vec rows/simdgroup x simdgroups/threadgroup for the expert MUL_MAT_ID shapes (Q4_PERF).
#   bench/mv-sweep.sh TYPE   (iq2_xxs | iq2_xs | iq2_s | iq3_xxs)
HERE="$(cd "$(dirname "$0")/.." && pwd)"; B=$HERE/llama.cpp/build/bin; t=$1; T=$(echo "$t" | tr a-z A-Z)
for sg in 1 2 4 8; do for r in 2 4 8 16; do
  P="N_SG_$T=$sg,N_R0_$T=$r,N_R0_${T}_SPLIT=$r"
  ok=$(GGML_METAL_PREP=$P "$B/test-backend-ops" test -o MUL_MAT_ID -b MTL0 -p "type_a=$t," 2>&1 | grep -E "tests passed" | awk '{print $1}')
  perf=$(GGML_METAL_PREP=$P Q4_PERF=1 Q4_PERF_TYPES=$t "$B/test-backend-ops" perf -o MUL_MAT_ID -b MTL0 2>&1 | grep -oE "k=[0-9]+.* [0-9.]+ us/run" | sed -E 's/k=([0-9]+),.* ([0-9.]+) us\/run/k\1=\2/' | tr '\n' ' ')
  echo "$t sg=$sg r0=$r  $perf ok=$ok"
done; done
