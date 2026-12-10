#!/bin/bash
# Sustained (hot) decode A/B (2026-12-09). Soak the machine with SOAK s of continuous decode, then alternate arms without cooling:
# each arm = fresh server (~5 s), 256 greedy tokens to get back to steady heat (not scored), then NTOK scored tokens.
# ARM_<name> = llama-server binary, ARMS = order. Logs ms/token, thermal state, the server's CPU ms/token, memory level, text hash.
# Judge by the paired medians of the hot arms; the first soak request is the fresh number.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
W=${W:-$HOME/Git/llama.cpp-q4ovl/arms}; PORT=${PORT:-8085}; SOAK=${SOAK:-480}; NTOK=${NTOK:-768}
R=${R:-$HERE/bench/results/$(date +%F)-hot-ab}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running; stop it first" >&2; exit 1; }
echo "# hot A/B $(date '+%F %T') soak ${SOAK}s ntok $NTOK lowpowermode $(pmset -g | awk '/lowpowermode/{print $2}') $(pmset -g batt | head -1)" | tee -a "$R/log.md"
run() { # tag binary soak-seconds
  "$2" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 16384 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/$1.server.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  python3 - "$1" $SP "$HERE/tools/thermal-state" $PORT "$3" "$NTOK" <<'PY' | tee -a "$R/log.md"
import hashlib, json, subprocess, sys, time, urllib.request
tag, pid, TH, port, soak, ntok = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
def cpu():
    s = 0.0
    for p in sh("ps", "-o", "cputime=", "-p", pid).split(":"): s = s * 60 + float(p)
    return s
def gen(n):
    b = {"prompt": "Write a long story about a lighthouse keeper.", "n_predict": n, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(b).encode(), {"Content-Type": "application/json"})
    c0 = cpu(); d = json.load(urllib.request.urlopen(r, timeout=3600)); c = cpu() - c0
    t = d["timings"]; n = t["predicted_n"]
    return t["predicted_ms"] / n, 1000 * c / n, hashlib.sha1(d["content"].encode()).hexdigest()[:8]
def show(label, r): print(f"- {tag}{label}: {r[0]:.2f} ms/token ({1000/r[0]:.2f} t/s), server CPU {r[1]:.1f} ms/token, thermal {sh(TH)}, level {sh('sysctl', '-n', 'kern.memorystatus_level')}, text {r[2]}", flush=True)
if soak:
    t0 = time.time()
    while time.time() - t0 < soak:
        s = time.time() - t0; show(f" t={s:.0f}s", gen(ntok))
else:
    gen(256); show("", gen(ntok))
PY
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
}
run soak "$W/server-${SOAKARM:-base}" $SOAK
i=0; for a in ${ARMS:-base kd kd base base kd kd base base kd kd base}; do i=$((i+1)); run $i-$a "$W/server-$a" 0; done
echo "DONE $(date '+%T')" | tee -a "$R/log.md"
