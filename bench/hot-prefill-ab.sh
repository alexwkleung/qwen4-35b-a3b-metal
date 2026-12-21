#!/bin/bash
# Sustained (hot) PREFILL A/B (2026-12-16). The prefill counterpart of hot-ab.sh: real sessions run at thermal Moderate/Heavy
# (12-10 powermetrics), so a prefill change is judged where it is used, not on a cool machine.
#   1. soak: SOAK s of back-to-back NTOK-token prefills on the first arm (heats the machine; each line is logged)
#   2. arms alternated with no cooling: fresh server per arm, one 2048-token warm-up prefill (not scored), then one scored
#      NTOK-token prefill. An arm differs by its environment, or by its build (BIN_<name>).
# ARM_<name> = env assignments for that arm (e.g. ARM_old="LLAMA_QWEN4_GATE_CONT=1"; an unset ARM_ means no extra env).
# BIN_<name> = llama-server for that arm, when the arms are different builds (default BIN); each arm's sha256 is logged.
# ARMS = order (default new old old new new old old new: ABBA x2). BIN = llama-server (default the recipe build).
# Each scored line: prefill t/s, thermal state before, memory level, and the first sampled token's top logprobs hash
# (greedy, n_predict 1) -- arms of an exact change must print the same hash.
# Rule (set before running): adopt only if the new arm wins at least 7 of 8 hot pairs. One run of the default ARMS gives 4
# pairs (1-2, 3-4, 5-6, 7-8), so the rule needs two runs on the same binary (R= the same dir appends to log.md).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN=${BIN:-$HERE/llama.cpp/build/bin/llama-server}; PORT=${PORT:-8085}; SOAK=${SOAK:-300}; NTOK=${NTOK:-8192}
R=${R:-$HERE/bench/results/$(date +%F)-hot-prefill-ab}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1
pgrep -x llama-server >/dev/null && { echo "another llama-server is running; stop it first" >&2; exit 1; }
[ -s "$R/corpus.txt" ] || cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp "$HERE"/llama.cpp/tools/server/*.cpp \
  "$HERE"/llama.cpp/ggml/src/*.c > "$R/corpus.txt"
echo "# hot prefill A/B $(date '+%F %T') bin $(shasum -a 256 "$BIN" | cut -c1-12) soak ${SOAK}s ntok $NTOK arms '${ARMS:-}' $(pmset -g batt | head -1)" | tee -a "$R/log.md"
for a in ${ARMS:-new old}; do v="ARM_$a"; b="BIN_$a"; b="${!b:-$BIN}"
  echo "  - arm $a: env '${!v:-}' bin $(shasum -a 256 "$b" | cut -c1-12)" | tee -a "$R/log.md"; done
run() { # tag arm soak-seconds
  local v="ARM_$2" b="BIN_$2"
  env ${!v:-} "${!b:-$BIN}" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 16384 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/$1.server.log" 2>&1 &
  SP=$!
  for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  python3 - "$1" "$HERE/tools/thermal-state" $PORT "$3" "$NTOK" "$R/corpus.txt" <<'PY' | tee -a "$R/log.md"
import hashlib, json, subprocess, sys, time, urllib.request
tag, TH, port, soak, ntok, corpus = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
def post(u, b):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{u}", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
toks = post("/tokenize", {"content": open(corpus).read()[: ntok * 8]})["tokens"]
def fill(n, off):
    th = sh(TH)
    d = post("/completion", {"prompt": toks[off:off + n], "n_predict": 1, "temperature": 0, "n_probs": 10, "cache_prompt": False})
    t = d["timings"]
    probs = json.dumps(d.get("completion_probabilities", []), sort_keys=True)
    return t["prompt_per_second"], th, hashlib.sha1(probs.encode()).hexdigest()[:8]
def show(label, r):
    print(f"- {tag}{label}: {r[0]:.1f} t/s prefill, thermal before {r[1]}, level {sh('sysctl', '-n', 'kern.memorystatus_level')}, probs {r[2]}", flush=True)
if soak:
    t0 = time.time(); i = 0
    while time.time() - t0 < soak:
        show(f" t={time.time() - t0:.0f}s", fill(ntok, (i % 3) * 1024)); i += 1
else:
    fill(2048, 4096)
    show("", fill(ntok, 0))
PY
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
}
set -- ${ARMS:-new old old new new old old new}
run soak "$1" $SOAK
i=0; for a in "$@"; do i=$((i+1)); run $i-$a $a 0; done
echo "DONE $(date '+%T')" | tee -a "$R/log.md"
