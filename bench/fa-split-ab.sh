#!/bin/bash
# Sparse-MMA K/V staging (2026-12-08): GGML_METAL_FA_SPARSE_VS=1 (original single pass, ~25.7 KB threadgroup memory) vs the
# default 8 column passes (~7.5 KB). Served config (-c 65536, ub 1024, q4_0 KV, Q5_1 table), one server per arm, ABBA
# ARMS (default new old old new), IDLE s idle before each (default 90), one NTOK-token prefill (default 32768) from the engine's own source.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-08-fa-split}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp "$HERE"/llama.cpp/tools/server/*.cpp > "$R/corpus.txt"
for arm in ${ARMS:-new old old new}; do
  [ $arm = old ] && export GGML_METAL_FA_SPARSE_VS=1 || unset GGML_METAL_FA_SPARSE_VS
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 1024 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server-$arm.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  sleep ${IDLE:-90}
  th=$(swift "$HERE/tools/thermal-state.swift" 2>/dev/null || echo ?)
  python3 - "$R" $arm "$th" "${NTOK:-32768}" <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
R, arm, th = sys.argv[1:4]
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:200000]})["tokens"][:int(sys.argv[4])]
t = post("/completion", {"prompt": toks, "n_predict": 16, "cache_prompt": False})["timings"]
print(f"- {arm}: {t['prompt_n']} tok, {t['prompt_ms']/1000:.1f} s, {t['prompt_per_second']:.1f} t/s prefill; decode {t['predicted_per_second']:.1f} t/s; thermal before {th}", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null
done
echo DONE | tee -a "$R/log.md"
