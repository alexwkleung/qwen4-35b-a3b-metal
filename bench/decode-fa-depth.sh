#!/bin/bash
# Decode per-op profile at depth (2026-12-13): how much of a decode token the sparse FA op (vec kernel + mask compaction)
# costs at 16k and 60k on the current served build -- the gate for a split-cell sparse MMA decode kernel. Same method as
# decode-profile.sh (GGML_METAL_PROFILE=4: every op its own command buffer, serialized -- read SHARES, not absolute ms),
# then an unprofiled server for the real ms/token. Memory guard kills the server if kern.memorystatus_level < 5.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-13-decode-fa-depth}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp "$HERE"/llama.cpp/tools/server/*.cpp "$HERE"/llama.cpp/ggml/src/*.c > "$R/corpus.txt"
shasum -a 256 "$HERE/llama.cpp/build/bin/llama-server" > "$R/binary.sha256"
for pass in ${PASSES:-profile timing}; do
  [ $pass = profile ] && export GGML_METAL_PROFILE=4 || unset GGML_METAL_PROFILE
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/$pass.server.log" 2>&1 &
  SP=$!
  ( while kill -0 $SP 2>/dev/null; do
      l=$(sysctl -n kern.memorystatus_level); echo "$(date +%T) $l" >> "$R/memlevel.tsv"
      [ "$l" -lt 5 ] && { echo "GUARD: level $l, killing $SP" | tee -a "$R/log.md"; kill -9 $SP; }
      sleep 2; done ) &
  GP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 60
  for depth in ${DEPTHS:-16384 61440}; do
    echo "=== $pass depth $depth" >> "$R/$pass.server.log"
    python3 - "$R" $pass $depth <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
R, p, depth = sys.argv[1], sys.argv[2], int(sys.argv[3])
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:depth*6]})["tokens"][:depth]
t = post("/completion", {"prompt": toks, "n_predict": 24, "cache_prompt": False, "temperature": 0})["timings"]
print(f"- {p} depth {t['prompt_n']}: prefill {t['prompt_ms']/1000:.1f} s, decode {t['predicted_n']} tok, "
      f"{t['predicted_ms']/t['predicted_n']:.2f} ms/token", flush=True)
PY
    sleep 90
  done
  kill $SP; wait $SP 2>/dev/null; kill $GP 2>/dev/null; sleep 30
done
echo DONE | tee -a "$R/log.md"
