#!/bin/bash
# (2026-12-14) Where does 64k -> 128k memory go? Served config (q4_0 KV, two-stage head, FA_MMA, 8 checkpoints,
# ckpt-all-msgs), load-only + one 2k-token prefill per (ctx, ub). Records llama-server's own buffer lines
# (KV / indexer / RS / compute / output) and wired delta + memory level. Question behind it: would an SSD-backed KV
# tier make 128k cost what 64k does, i.e. how much of the delta is KV at all.
# Guard: kills the server (by PID) if kern.memorystatus_level drops below 5. Fresh boot, apps closed.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-14-ctxmem}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8
export LLAMA_CKPT_SPREAD=0 LLAMA_CKPT_PIN=1
cat "$HERE"/llama.cpp/src/*.cpp > "$R/corpus.txt"
wired() { vm_stat | awk '/wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}'; }
lvl() { sysctl -n kern.memorystatus_level; }
GUARD_TRIPPED=0
probe() { # ctx ub
  local tag=c$1-ub$2 log="$R/server-c$1-ub$2.log"
  local w0=$(wired) l0=$(lvl)
  "$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c $1 -fa on -ub $2 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja ${LV:+-lv $LV} --host 127.0.0.1 --port 8080 > "$log" 2>&1 &
  local sp=$! minl=$l0 peak=$w0
  ( while kill -0 $sp 2>/dev/null; do l=$(lvl); [ "$l" -lt 5 ] && { echo "GUARD level $l" >> "$R/guard.log"; kill $sp; }; sleep 1; done ) &
  local gp=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  sleep 5; local w1=$(wired) l1=$(lvl)
  local pre=$(python3 - "$R/corpus.txt" <<'PY'
import json, sys, urllib.request, subprocess, re, threading, time
def post(p, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
def wired():
    v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Pages wired down:\s+(\d+)", v).group(1)) * 16384 / 2**30
lvl = lambda: int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
toks = post("/tokenize", {"content": open(sys.argv[1]).read()[:2048 * 6]})["tokens"][:2048]
pk = [wired(), lvl()]; done = []
def s():
    while not done: pk[0] = max(pk[0], wired()); pk[1] = min(pk[1], lvl()); time.sleep(0.5)
t = threading.Thread(target=s); t.start()
tm = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": False})["timings"]
done.append(1); t.join()
print(f"prefill {tm['prompt_n']} tok {tm['prompt_per_second']:.0f} t/s, wired peak {pk[0]:.2f}, level min {pk[1]}")
PY
)
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; kill $gp 2>/dev/null; wait $gp 2>/dev/null
  {
    echo "## $tag"
    echo "- wired before $w0 -> after load $w1 (delta $(echo "$w1 - $w0" | bc)) GiB; level $l0 -> $l1; $pre"
    grep -E "buffer size|MiB" "$log" | grep -v "unused tensor" | sed 's/^/    /' | head -60
  } | tee -a "$R/log.md"
  sleep 25
}
echo "# ctxmem ${CASES:-all} LV=${LV:-} $(date '+%F %T') uptime: $(uptime)" | tee -a "$R/log.md"
for cu in ${CASES:-65536:1024 98304:1024 131072:1024 65536:512 131072:512}; do probe ${cu%:*} ${cu#*:}; done
echo DONE | tee -a "$R/log.md"
