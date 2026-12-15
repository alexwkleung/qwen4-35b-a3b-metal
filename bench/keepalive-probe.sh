#!/bin/bash
# keepalive-probe.sh: does a short GGML_METAL_RESIDENCY_KEEP_ALIVE_S release the wired weights while the server is idle,
# and what does the next request pay? Arms: KA=180 (default) and KA=5, small context, kill guard on memory level.
# In the KA=5 arm, if wired dropped, a helper then takes PRESS_GIB of anonymous memory (evicting the weights' file pages)
# and a third request measures the cold re-wire.   Usage: bench/keepalive-probe.sh [outdir]
set -u
OUT="${1:-$HOME/Git/qwen4-35b-a3b-metal/bench/results/$(date +%F)-keepalive}"; mkdir -p "$OUT"
SERVE=/Volumes/SanDisk/llm-models/serve-qwen4.sh; PORT=8099; CTX=${CTX:-8192}; IDLE=${IDLE:-40}; PRESS_GIB=${PRESS_GIB:-6}
KILL_LEVEL=${KILL_LEVEL:-4}
wired() { vm_stat | awk '/Pages wired down/ {printf "%.2f", $4*16384/2^30}'; }
level() { sysctl -n kern.memorystatus_level; }
swap()  { sysctl -n vm.swapusage | awk '{print $6}'; }
req() { # $1 tag, $2 prompt
  local t0=$(python3 -c 'import time;print(time.time())')
  curl -s --max-time 300 http://127.0.0.1:$PORT/completion -d "{\"prompt\":\"$2\",\"n_predict\":24,\"cache_prompt\":false,\"temperature\":0}" > "$OUT/$ARM-$1.json"
  python3 - "$OUT/$ARM-$1.json" "$t0" "$1" <<'PY'
import json,sys,time
d=json.load(open(sys.argv[1])); t=d.get("timings",{})
print(f"  {sys.argv[3]}: wall {time.time()-float(sys.argv[2]):.2f} s | prompt {t.get('prompt_n')} tok {t.get('prompt_ms',0)/1000:.2f} s | gen {t.get('predicted_n')} tok {t.get('predicted_ms',0)/1000:.2f} s ({t.get('predicted_per_second',0):.1f} t/s)")
PY
}
P1="Explain in detail how a hash map handles collisions, with examples of chaining and open addressing, and compare their memory behaviour."
P2="Describe the life cycle of a star from a molecular cloud to its final remnant, covering the main sequence and what decides the outcome."
P3="Write a short guide to brewing pour-over coffee, including grind size, water temperature, bloom time and common mistakes to avoid."
for ARM in ka180 ka5 ; do
  KA=${ARM#ka}; echo "== $ARM  (before load: wired $(wired) GiB, level $(level), swap $(swap))" | tee -a "$OUT/log.txt"
  GGML_METAL_RESIDENCY_KEEP_ALIVE_S=$KA KVQ=q4_0 SLOT_SWAP=0 PORT=$PORT "$SERVE" $CTX 512 > "$OUT/$ARM-server.log" 2>&1 &
  SP=$!
  ( while kill -0 $SP 2>/dev/null; do l=$(level); if [ "$l" -le "$KILL_LEVEL" ]; then echo "GUARD: level $l, killing" | tee -a "$OUT/log.txt"; pkill -f keepalive-press.py; kill -9 $SP; fi; sleep 1; done ) &
  GP=$!
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  kill -0 $SP 2>/dev/null || { echo "server died" | tee -a "$OUT/log.txt"; continue; }
  { echo "  loaded: wired $(wired) level $(level)"
    req r1 "$P1"; echo "  after r1: wired $(wired) level $(level)"
    for s in $(seq 2 2 $IDLE); do sleep 2; echo "    idle ${s}s wired $(wired) level $(level)"; done
    W=$(wired); req r2 "$P2"; echo "  after r2: wired $(wired) level $(level) swap $(swap)"
    if [ "$ARM" = ka5 ] && python3 -c "import sys; sys.exit(0 if float('$W') < 6 else 1)"; then
      sleep 12; echo "  idle again: wired $(wired) level $(level); taking ${PRESS_GIB} GiB"
      python3 "$(dirname "$0")/keepalive-press.py" $PRESS_GIB 15; echo "  after pressure: wired $(wired) level $(level) swap $(swap)"
      vm_stat | grep -E 'File-backed|Pages free'
      req r3 "$P3"; echo "  after r3 (cold re-wire): wired $(wired) level $(level) swap $(swap)"
      req r4 "$P1"; echo "  after r4 (warm again)"
    fi; } 2>&1 | tee -a "$OUT/log.txt"
  kill $SP; wait $SP 2>/dev/null; kill $GP 2>/dev/null; sleep 20
done
echo "done: $OUT/log.txt"
