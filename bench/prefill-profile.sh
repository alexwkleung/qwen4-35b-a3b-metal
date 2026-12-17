#!/bin/bash
# Prefill per-op profile (2026-12-08): served config at ub 1024, GGML_METAL_PROFILE=2 (every op its own command buffer,
# GPU time per op label; serialized, so absolute times are inflated -- read SHARES). Two-stage head off (prefill needs one
# logit row). BIN = llama-server (default the recipe build). One NTOK-token prefill (default 16384; PASSES default "profile timing"); the server log keeps a [metal-prof] summary per ubatch graph. A second unprofiled
# server times the same fill for the real rate.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-08-prefill-profile}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp "$HERE"/llama.cpp/tools/server/*.cpp "$HERE"/llama.cpp/ggml/src/*.c > "$R/corpus.txt"
for pass in ${PASSES:-profile timing}; do
  [ $pass = profile ] && export GGML_METAL_PROFILE=2 || unset GGML_METAL_PROFILE
  "${BIN:-$HERE/llama.cpp/build/bin/llama-server}" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/$pass.server.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep 60
  python3 - "$R" $pass "${NTOK:-16384}" <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
R, p = sys.argv[1:3]
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
n = int(sys.argv[3])
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:n*6]})["tokens"][:n]
t = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": False})["timings"]
print(f"- {p}: {t['prompt_n']} tok, {t['prompt_ms']/1000:.1f} s, {t['prompt_per_second']:.1f} t/s", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null; sleep 20
done
echo DONE | tee -a "$R/log.md"
