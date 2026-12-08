#!/bin/bash
# (2026-12-08) Served config (q4_0 KV, two-stage head, FA_MMA). Two questions:
#  1. load-only footprint at -c 65536 vs 131072 (ub 512): wired GiB + memory level after load and after a 2k prefill
#  2. prefill ub 512 vs 1024, ABBA at -c 65536: one 16k-token prefill per server (cache_prompt off), 90 s idle before
#     each, logs t/s, wired peak and memory level minimum during the fill, thermal state
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-08-ctx-ub}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp > "$R/corpus.txt"
start() { # ctx ub tag
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c $1 -fa on -ub $2 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server-$3.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
}
stop() { kill $SP; wait $SP 2>/dev/null; sleep 20; }
run() { python3 - "$R" "$HERE/tools/thermal-state" "$@" <<'PY'
import json, re, subprocess, sys, threading, time, urllib.request
R, TH, mode, tag = sys.argv[1:5]
def post(p, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
def wired():
    v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Pages wired down:\s+(\d+)", v).group(1)) * 16384 / 2**30
lvl = lambda: int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
th = lambda: subprocess.run([TH], capture_output=True, text=True).stdout.strip()
corpus = open(f"{R}/corpus.txt").read()
n = 2048 if mode == "load" else 16384
toks = post("/tokenize", {"content": corpus[:n * 6]})["tokens"][:n]
if mode == "fill": time.sleep(90)
w0, l0, s = wired(), lvl(), th()
peak = [w0, l0]; done = []
def samp():
    while not done:
        peak[0] = max(peak[0], wired()); peak[1] = min(peak[1], lvl()); time.sleep(1)
t_ = threading.Thread(target=samp); t_.start()
t = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": False})["timings"]
done.append(1); t_.join()
print(f"- {tag}: after load wired {w0:.2f} GiB level {l0}; {t['prompt_n']}-tok prefill {t['prompt_per_second']:.1f} t/s, "
      f"wired peak {peak[0]:.2f} GiB, level min {peak[1]}, thermal before {s}", flush=True)
PY
}
echo "# ctx/ub $(date '+%F %T')" | tee "$R/log.md"
for c in 65536 131072; do start $c 512 load-$c; run load c$c-ub512 | tee -a "$R/log.md"; stop; done
for ub in 512 1024 1024 512; do start 65536 $ub fill-$ub; run fill ub$ub | tee -a "$R/log.md"; stop; done
echo DONE | tee -a "$R/log.md"
