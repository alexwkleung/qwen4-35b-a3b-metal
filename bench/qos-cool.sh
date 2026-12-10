#!/bin/bash
# Thread priority, cool (2026-12-10): one binary (served series 0001-0024 + bench/qos.diff), three arms. Per server: a ~4k-token prefill, then 3 x 256 greedy tokens; COOL s idle before each.
#   def  = LLAMA_QOS=0 (logs the main thread's class, changes nothing)   qos = LLAMA_QOS=1 (main + ggml worker threads at user-interactive)   prio = --prio 2 (llama.cpp's own flag)
# Rule, set beforehand: an arm passes if its median decode is >= 0.5 ms/token below def's, its decode range does not overlap def's, and the text is the same.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; BIN=${BIN:-$HOME/git/llama.cpp-q4ovl/arms/server-qos}; PORT=8085; COOL=${COOL:-60}; R=$HERE/bench/results/2026-12-10-qos; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
shasum -a 256 "$BIN" > "$R/binary.sha256"
git -C "$HERE" show c736121:FINDINGS.md | head -c 14000 > "$R/prompt.txt"
sleep "${FIRST:-300}"
n=0
for a in def qos prio prio qos def def qos prio prio qos def; do
  n=$((n+1)); Q=0; F=""
  case $a in qos) Q=1;; prio) F="--prio 2";; esac
  LLAMA_QOS=$Q "$BIN" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 16384 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 $F --host 127.0.0.1 --port $PORT > "$R/$n-$a.server.log" 2>&1 & SP=$!
  for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  sleep "$COOL"
  python3 - $a $SP $PORT "$R/prompt.txt" <<'PY' | tee -a "$R/cool.md"
import hashlib, json, subprocess, sys, urllib.request
a, pid, port, pf = sys.argv[1:]
def cpu():
    s = 0.0
    for p in subprocess.run(["ps", "-o", "cputime=", "-p", pid], capture_output=True, text=True).stdout.strip().split(":"): s = s * 60 + float(p)
    return s
def gen(p, n):
    b = {"prompt": p, "n_predict": n, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
    c = cpu(); d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
    return d["timings"], 1000 * (cpu() - c), hashlib.sha1(d["content"].encode()).hexdigest()[:8]
S = "Write a long story about a lighthouse keeper."
gen(S, 32); t, _, h = gen(open(pf).read(), 1)
g = [gen(S, 256) for _ in range(3)]
print(f"{a:<5} prefill {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s | " + " | ".join(f"{x[0]['predicted_ms']/x[0]['predicted_n']:.2f} ms cpu {x[1]/x[0]['predicted_n']:.1f}" for x in g) + f" | text {h} {' '.join(sorted({x[2] for x in g}))}", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null
done
python3 - "$R/cool.md" <<'PY' | tee -a "$R/cool.md"
import re, statistics as st, sys
d = {}
for l in open(sys.argv[1]):
    m = re.match(r"(\w+) +prefill \d+ tok ([\d.]+)", l)
    if m: e = d.setdefault(m[1], ([], [], [])); e[0].append(float(m[2])); [(e[1].append(float(x)), e[2].append(float(c))) for x, c in re.findall(r"([\d.]+) ms cpu ([\d.]+)", l)]
for a, (p, t, c) in d.items(): print(f"# {a}: prefill {st.median(p):.1f} t/s ({min(p)}-{max(p)}), decode {st.median(t):.2f} ms ({min(t)}-{max(t)}), cpu {st.median(c):.1f} ms ({min(c)}-{max(c)})")
PY
