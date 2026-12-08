#!/bin/bash
# Heat vs depth (2026-12-07): served config. Fill a 45k-token prompt (~4 min of prefill heats the machine), then decode
# 128 greedy tokens on the cached prompt immediately (hot), again after 180 s idle (cooled) and after another 180 s.
# Logs macOS thermal state with each. Same depth, same cache: any decode gap is heat.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-heat-check}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
"$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 512 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
SP=$!
for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
cat "$HERE"/llama.cpp/src/*.cpp > "$R/corpus.txt"
python3 - "$R" "$HERE/tools/thermal-state" <<'PY' | tee "$R/log.md"
import json, subprocess, sys, time, urllib.request
R, TH = sys.argv[1], sys.argv[2]
def post(p, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
th = lambda: subprocess.run([TH], capture_output=True, text=True).stdout.strip()
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:200000]})["tokens"][:45000]
print(f"# heat check {time.strftime('%F %T')}, thermal before fill {th()}")
t0 = time.time(); t = post("/completion", {"prompt": toks, "n_predict": 0, "cache_prompt": True})["timings"]
print(f"- fill {len(toks)} tok in {time.time()-t0:.0f} s ({t['prompt_per_second']:.1f} t/s), thermal {th()}")
for label, wait in (("hot", 0), ("after 180 s", 180), ("after 360 s", 180)):
    time.sleep(wait)
    s = th()
    t = post("/completion", {"prompt": toks, "n_predict": 128, "cache_prompt": True, "temperature": 0})["timings"]
    print(f"- decode {label}: {t['predicted_ms']/t['predicted_n']:.1f} ms/token ({t['predicted_per_second']:.2f} t/s), thermal before {s}")
PY
kill $SP; wait $SP 2>/dev/null; echo DONE
