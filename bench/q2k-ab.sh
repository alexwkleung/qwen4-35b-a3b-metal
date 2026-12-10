#!/bin/bash
# Q2_K head kernel (2026-12-09): arms cur (patches through 0022) and q2k (+ the new kernel), binaries in $W. 1) raw Q2_K logits through the model
# (no exact re-score), 2) cool A/B, 3) hot A/B.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; export W=${W:-$HOME/git/llama.cpp-q4ovl/arms}; D=~/llm-models/gguf/Qwen4-35B-A3B; R=$HERE/bench/results/2026-12-09-q2k; mkdir -p "$R"
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
for a in cur q2k; do
  "$W/server-$a" -m $D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 16384 -fa on -ub 512 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8080 > "$R/exact-$a.server.log" 2>&1 & SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  python3 "$HERE/bench/head-exact.py" gen "$R/exact-$a.json"; kill $SP; wait $SP 2>/dev/null; sleep 5
done
shasum "$R"/exact-{cur,q2k}.json; python3 "$HERE/bench/head-exact.py" cmp "$R/exact-cur.json" "$R/exact-q2k.json" | tee "$R/exact.txt"
sleep 120
ARMS="cur q2k q2k cur cur q2k q2k cur cur q2k q2k cur" R=$R/cool "$HERE/bench/fresh-ab.sh"
ARMS="cur q2k q2k cur cur q2k q2k cur cur q2k q2k cur" SOAKARM=cur R=$R/hot "$HERE/bench/hot-ab.sh"
echo ALLDONE
