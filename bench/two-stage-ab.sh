#!/bin/bash
# Two-stage output head A/B (patch 0010, 2026-12-06). WARM=<n>: decode n x 256 tokens of varied prompts first (fills the row cache as a session would; every arm does it, so heat is equal). Arms (served flags: 64k, q4_0 KV, Q5_1 table, sparse MMA on):
#   base      the served trunk (Q5_K head on Metal)
#   twostage  the hq2k trunk (Q2_K head on Metal) + LLAMA_HEAD_EXACT (Q5_K head mmapped, top-N re-scored on the CPU)
#   cheap     the hq2k trunk alone: the speed ceiling (NOT exact -- reference only)
#   guard     twostage + LLAMA_HEAD_GUARD=$GUARD (default 3.5): outside tokens that could reach the exact top 20 re-scored
#             (ARMS="twostage guard guard twostage" needs no plain trunk)
# Order base twostage cheap cheap twostage base (ABBA; ARMS="base twostage twostage base" for a shorter run), fresh server per arm, cooldowns.
# Per arm: wired delta at load, min memory level, tg128 + pp1024 from empty, pp1024 + tg128 at 16k.
# Run on a fresh boot, apps closed, router stopped. ~35 min.   Results -> bench/results/<date>-two-stage/
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="${OUT:-$HERE/bench/results/$(date +%F)-two-stage}"; L=$R/log.md; mkdir -p "$R"
BIN="$HERE/llama.cpp/build/bin/llama-server"
GGUF="${GGUF:-$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf}"
CHEAP="${CHEAP:-$HOME/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf}"
EXACT="${EXACT:-$HOME/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-head-Q5_K.gguf}"
PLE="${PLE:-$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
CORPUS="${CORPUS:-/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt}"
COOL="${COOL:-120}"
case " ${ARMS:-base} " in *" base "*) ;; *) GGUF="$CHEAP" ;; esac   # the plain trunk is only needed for base arms
for f in "$BIN" "$GGUF" "$CHEAP" "$EXACT" "$PLE" "$CORPUS"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
log(){ echo "$*" | tee -a "$L"; }
wired(){ vm_stat | awk '/wired down/{printf "%.2f", $4*16384/2^30}'; }
for _ in $(seq 180); do awk '{exit !($2<3)}' <(sysctl -n vm.loadavg) && break; sleep 10; done
[ "$(sysctl -n kern.memorystatus_level)" -ge 25 ] || { log "memory level < 25, aborting"; exit 1; }
log "# two-stage $(date '+%F %T'), uptime $(uptime | sed 's/.*up //;s/,.*//'), level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')"
log "| # | arm | wired delta GiB | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k | min level |"
log "|---|---|---|---|---|---|---|---|"
i=0
ARMS="${ARMS:-base twostage cheap cheap twostage base}"; NARM=$(echo $ARMS | wc -w)
for arm in $ARMS; do
  i=$((i+1)); UB=512; X=(); M="$GGUF"; E=()
  case $arm in twostage) M="$CHEAP"; E=(LLAMA_HEAD_EXACT="$EXACT" LLAMA_HEAD_STATS=128) ;; cheap) M="$CHEAP" ;;
    guard) M="$CHEAP"; E=(LLAMA_HEAD_EXACT="$EXACT" LLAMA_HEAD_STATS=128 LLAMA_HEAD_GUARD="${GUARD:-3.5}") ;; esac
  w0=$(wired)
  env ${E[@]+"${E[@]}"} "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub $UB -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
    ${X[@]+"${X[@]}"} --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
  SP=$!
  ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { log "| $i | $arm | SERVER FAILED |"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; }
  sleep 5; dw=$(awk -v a="$(wired)" -v b="$w0" 'BEGIN{printf "%.2f", a-b}')
  ( while :; do sysctl -n kern.memorystatus_level; sleep 2; done ) > "$R/$i.mem" & MP=$!
  r=$(WARM="${WARM:-0}" python3 - "$CORPUS" <<'EOF'
import json, sys, time, urllib.request
def post(body, path="/completion"):
    req = urllib.request.Request("http://localhost:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
toks = post({"content": open(sys.argv[1]).read()}, "/tokenize")["tokens"]
import os
for w in range(int(os.environ.get("WARM", "0"))):
    post({"prompt": toks[20000 + w * 3000: 20000 + w * 3000 + 512], "n_predict": 256, "cache_prompt": False, "ignore_eos": True, "temperature": 0.7})
if int(os.environ.get("WARM", "0")): time.sleep(30)
a = post({"prompt": toks[-1024:], "n_predict": 128, "cache_prompt": False, "ignore_eos": True, "temperature": 0})["timings"]
time.sleep(30)
post({"prompt": toks[:16384], "n_predict": 1, "cache_prompt": True, "temperature": 0})
time.sleep(60)
b = post({"prompt": toks[:16384 + 1024], "n_predict": 128, "cache_prompt": True, "ignore_eos": True, "temperature": 0})["timings"]
assert b["prompt_n"] <= 1100, b["prompt_n"]
print(f"{a['prompt_per_second']:.1f} | {a['predicted_per_second']:.2f} | {b['prompt_per_second']:.1f} | {b['predicted_per_second']:.2f}")
EOF
)
  kill $MP; wait $MP 2>/dev/null
  log "| $i | $arm | $dw | $r | $(sort -n "$R/$i.mem" | head -1) |"
  case $arm in twostage|guard) log "    $(grep 'two-stage head:.*rows' "$R/$i-$arm.server.log" | tail -1 | sed 's/.*two-stage head: //')" ;; esac
  [ $arm = guard ] && log "    $(grep 'head guard' "$R/$i-$arm.server.log" | tail -1 | sed 's/.*head guard: //')"
  kill $SP; wait $SP 2>/dev/null
  [ $i -lt $NARM ] && sleep "$COOL"
done
log "DONE $(date '+%T'), swap $(sysctl -n vm.swapusage | awk '{print $6}')"
