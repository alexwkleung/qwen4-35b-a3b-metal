#!/bin/bash
# Fresh-boot speed/memory sweep of the FINAL served config (2026-12-06): the models.yaml `qwen4-35b-a3b` line verbatim
# (serve-qwen4.sh 65536 512, q4_0 KV, Q5_1 n-gram table via --ple, sparse MMA kernel on, checkpoints at all messages).
# llama-bench cannot take --ple, so this drives llama-server the way llama-bench -d does: per depth D, a fresh server,
# fill D tokens of the code corpus (timed = the real cold-fill cost), cool, then append 1024 tokens + decode 128
# (= pp1024 @ D and tg128 @ D). Depths 0 16k 32k 60k, then reversed (ABBA over depth), cooldown between arms.
# Memory level / wired / swap sampled every 2 s per arm. Run on a fresh boot, browser and other heavy apps closed, router stopped.
#   bench/sweep-final.sh            results -> bench/results/<today>-sweep/ (2026-12-06's ran ub 512; UB= overrides, default 1024)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="${OUT:-$HERE/bench/results/$(date +%F)-sweep}"; L=$R/sweep.md; mkdir -p "$R"
SERVE=/Volumes/SanDisk/llm-models/serve-qwen4.sh
CORPUS=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt
COOL="${COOL:-120}" FILLCOOL="${FILLCOOL:-90}"
log(){ echo "$*" | tee -a "$L"; }
state(){ echo "level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}'), load $(sysctl -n vm.loadavg | awk '{print $2}')"; }
# wait for boot-time indexing to settle: 1-min load < 3 (max 30 min), and refuse under memory pressure
for _ in $(seq 180); do awk '{exit !($2<3)}' <(sysctl -n vm.loadavg) && break; sleep 10; done
[ "$(sysctl -n kern.memorystatus_level)" -ge 25 ] || { log "memory level < 25, aborting"; exit 1; }
log "# final-config sweep $(date '+%F %T'), uptime $(uptime | sed 's/.*up //;s/,.*//'), $(state)"
log "| # | depth | fill s | fill t/s | pp1024 t/s | tg128 t/s | min level | max wired GiB | swap after |"
log "|---|---|---|---|---|---|---|---|---|"
i=0
for D in 0 16384 32768 61440 61440 32768 16384 0; do
  i=$((i+1))
  env LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 KVQ=q4_0 FA_MMA=1 \
    "$SERVE" 65536 "${UB:-1024}" > "$R/arm-$i-$D.server.log" 2>&1 &
  SP=$!
  ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { log "| $i | $D | SERVER FAILED |"; tail -5 "$R/arm-$i-$D.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; }
  ( while :; do echo "$(sysctl -n kern.memorystatus_level) $(vm_stat | awk '/wired down/{printf "%.2f", $4*16384/2^30}')"; sleep 2; done ) > "$R/arm-$i.mem" & MP=$!
  r=$(python3 - "$CORPUS" "$D" "$FILLCOOL" <<'EOF'
import json, sys, time, urllib.request
def post(path, body):
    req = urllib.request.Request("http://localhost:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
toks = post("/tokenize", {"content": open(sys.argv[1]).read()})["tokens"]
D, cool = int(sys.argv[2]), int(sys.argv[3])
fill = "- | -"
if D:
    t0 = time.time()
    f = post("/completion", {"prompt": toks[:D], "n_predict": 1, "cache_prompt": True, "temperature": 0})
    fill = f"{time.time()-t0:.0f} | {f['timings']['prompt_per_second']:.1f}"
    time.sleep(cool)
m = post("/completion", {"prompt": toks[:D+1024], "n_predict": 128, "cache_prompt": True, "ignore_eos": True, "temperature": 0})["timings"]
assert m["prompt_n"] <= 1100, m["prompt_n"]   # the append must reuse the fill, else this is not pp @ depth
print(f"{fill} | {m['prompt_per_second']:.1f} | {m['predicted_per_second']:.2f}")
EOF
)
  kill $MP; wait $MP 2>/dev/null
  log "| $i | $D | $r | $(awk 'NR==1||$1<l{l=$1} $2>w{w=$2} END{printf "%s | %s", l, w}' "$R/arm-$i.mem") | $(sysctl -n vm.swapusage | awk '{print $6}') |"
  kill $SP; wait $SP 2>/dev/null
  [ $i -lt 8 ] && sleep "$COOL"
done
log "DONE $(date '+%T'), $(state)"
