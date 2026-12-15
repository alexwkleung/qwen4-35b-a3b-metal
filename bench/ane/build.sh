#!/bin/sh
# Builds the ANE probes into $OUT (default: this directory). Private-API tools use ane_bridge.m from
# github.com/arozanov/ggml-ane at fecc9c9 (MIT, ane_bridge.LICENSE), itself from maderix/ANE.
set -e
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$D}
clang -O2 -fobjc-arc -c "$D/ane_bridge.m" -o "$OUT/ane_bridge.o"
clang++ -O2 -std=c++17 -c -x c++ "$D/gen.mm" -o "$OUT/gen.o"
for t in bench mem reload; do
  clang++ -O2 -fobjc-arc -std=c++17 -x objective-c++ -c "$D/$t.m" -o "$OUT/$t.o"
done
clang++ "$OUT/bench.o" "$OUT/ane_bridge.o" -framework Foundation -framework IOSurface -o "$OUT/anebench"
clang++ "$OUT/mem.o" "$OUT/gen.o" "$OUT/ane_bridge.o" -framework Foundation -framework IOSurface -o "$OUT/anemem"
clang++ "$OUT/reload.o" "$OUT/gen.o" "$OUT/ane_bridge.o" -framework Foundation -framework IOSurface -o "$OUT/anereload"
echo "built anebench anemem anereload in $OUT"
