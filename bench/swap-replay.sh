#!/bin/bash
# Automatic slot swap (LLAMA_SLOT_SWAP) against: no side conversations (reference), and side conversations without swap. Served config.
# Pass: main requests of "swap" have the reference's cache_n and bit-identical logprobs; memory level never below 5; no file left behind.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN=${BIN:?}; R=${R:-$HERE/bench/results/2026-12-10-slot-swap/auto}; mkdir -p "$R"; D=~/llm-models/gguf/Qwen4-35B-A3B; T=$(mktemp -d)
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_SPREAD=0 LLAMA_CKPT_PIN=1 LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8
shasum "$BIN" | tee "$R/summary.txt"
for arm in ${ARMS:-ref swap noswap}; do
  [ $arm = swap ] && SW=$T || SW=; [ $arm = ref ] && S=0 || S=1
  LLAMA_SLOT_SWAP=$SW "$BIN" -m $D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple $D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 \
    -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8085 > "$R/$arm.server.log" 2>&1 & SP=$!
  for _ in $(seq 300); do curl -sf localhost:8085/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  ( while kill -0 $SP 2>/dev/null; do sysctl -n kern.memorystatus_level; sleep 0.2; done > "$R/$arm.level" ) & 
  echo "== $arm" | tee -a "$R/summary.txt"; python3 "$HERE/bench/swap-replay.py" $S "$R/$arm.json" 2>&1 | tee -a "$R/summary.txt"
  [ $arm = swap ] && { echo "files while running:"; ls -l "$T"; } | tee -a "$R/summary.txt"
  kill $SP; wait $SP 2>/dev/null; echo "min memory level $(sort -n "$R/$arm.level" | sed -n 1p), $(sysctl -n vm.swapusage), files left $(ls "$T" | wc -l | tr -d ' ')" | tee -a "$R/summary.txt"
  grep "slot swap" "$R/$arm.server.log" | sed 's/^.*slot swap/slot swap/' | tee -a "$R/summary.txt"
done
python3 - "$R" ${ARMS:-ref swap noswap} <<'P' | tee -a "$R/summary.txt"
import json, sys
L = {a: {r["name"]: r for r in json.load(open(f"{sys.argv[1]}/{a}.json")) if r["name"].startswith("main")} for a in sys.argv[2:]}
for n, r in L["ref"].items():
    for a in sys.argv[3:]:
        q = L[a][n]; print(f"{n:12s} {a:7s} cache_n {q['cache_n']} vs ref {r['cache_n']}, {q['wall_s']} vs {r['wall_s']} s, steps bit-identical {sum(x == y for x, y in zip(q['lp'], r['lp']))}/{len(r['lp'])}")
P
rm -f "$T"/slot-swap-*; rmdir "$T"
