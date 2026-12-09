#!/bin/bash
# Prefill ub 1024 vs 2048 at the served config, after patches 0009 + 0018 (the 2026-12-04 "2048 is slower" predates both).
# Why it might help: routed experts see ~32 tokens each per 1024-token ubatch and run ~20-25% under the dense matmuls.
# ABBA, fresh server per arm, IDLE s idle, one NTOK-token prefill (cache off), then 16 greedy tokens with top-20 logprobs to compare
# output across arms. Logs t/s, wired after load / peak, memory level min, swap, thermal state. ~15 min. Fresh boot, apps closed.
# Refuses to start beside another llama-server; kills the arm if kern.memorystatus_level < MINLEVEL (3).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-ub2048}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head; PORT=${PORT:-8085}; MINLEVEL=${MINLEVEL:-3}
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
pgrep -x llama-server >/dev/null && { echo "another llama-server is running; stop it first" >&2; exit 1; }
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp > "$R/corpus.txt"
echo "# ub 1024 vs 2048, $(date '+%F %T'), $(uptime | sed 's/.*up/up/; s/,.*//'), level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')" | tee -a "$R/log.md"
i=0
for ub in ${ARMS:-1024 2048 2048 1024}; do
  i=$((i+1)); S=$R/$i-ub$ub.server.log
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -b 2048 -ub $ub \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$S" 2>&1 &
  SP=$!
  ( while kill -0 $SP 2>/dev/null; do [ "$(sysctl -n kern.memorystatus_level)" -lt "$MINLEVEL" ] && { echo WATCHDOG >> "$S"; kill $SP; }; sleep 2; done ) &
  for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  python3 - "$R" "$HERE/tools/thermal-state" "$i-ub$ub" "${NTOK:-16384}" "${IDLE:-120}" $PORT <<'PY' | tee -a "$R/log.md"
import json, re, subprocess, sys, threading, time, urllib.request
R, TH, tag, n, idle, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
def post(p, b):
    r = urllib.request.Request(f"http://127.0.0.1:{port}" + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout
wired = lambda: int(re.search(r"Pages wired down:\s+(\d+)", sh("vm_stat")).group(1)) * 16384 / 2**30
lvl = lambda: int(sh("sysctl", "-n", "kern.memorystatus_level"))
try:
    toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:n * 6]})["tokens"][:n]
    time.sleep(idle)
    w0, s = wired(), sh(TH).strip()
    peak, done = [w0, lvl()], []
    def samp():
        while not done: peak[0] = max(peak[0], wired()); peak[1] = min(peak[1], lvl()); time.sleep(1)
    th = threading.Thread(target=samp, daemon=True); th.start()
    r = post("/completion", {"prompt": toks, "n_predict": 16, "cache_prompt": False, "temperature": 0, "n_probs": 20})
    done.append(1); th.join()
    json.dump({"content": r["content"], "probs": r.get("completion_probabilities")}, open(f"{R}/{tag}.json", "w"))
    t = r["timings"]
    print(f"- {tag}: {t['prompt_n']}-tok prefill {t['prompt_per_second']:.1f} t/s; wired load {w0:.2f} / peak {peak[0]:.2f} GiB, level min {peak[1]}, "
          f"swap {sh('sysctl', '-n', 'vm.swapusage').split()[5]}, thermal before {s}; next: {r['content'][:40]!r}", flush=True)
except Exception as e:
    print(f"- {tag}: FAILED {e!r} (see the server log; WATCHDOG = memory)", flush=True)
PY
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 10
done
echo "DONE $(date '+%T')" | tee -a "$R/log.md"
