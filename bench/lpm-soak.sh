#!/bin/bash
# Low Power Mode vs sustained decode (2026-12-13). Served build, hot-ab.sh's config (16k ctx, q4_0 KV, ub 1024, greedy 768-token requests).
# Arms in ORDER (default "0 1 1 0" = off on on off): each a SOAK-second continuous decode soak from a cool machine.
# Before each arm: wait for `pmset -g` lowpowermode to match (toggle it in System Settings > Battery, or `sudo pmset -a lowpowermode N`),
# then COOL seconds idle and thermal state 0, so every arm starts from the same heat. A guard kills the server if memory level < 5.
# Judge: fresh = requests ending before 150 s, plateau = requests starting at >= 285 s (the 12-09 soak shape). lpm-table.py summarises.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SOAK=${SOAK:-600}; COOL=${COOL:-600}; ORDER=${ORDER:-0 1 1 0}
R=${R:-$HERE/bench/results/$(date +%F)-lpm}; mkdir -p "$R"
W=$R/bin; mkdir -p "$W"; ln -sf "$HERE/llama.cpp/build/bin/llama-server" "$W/server-base"
shasum -a 256 "$HERE/llama.cpp/build/bin/llama-server" > "$R/binary.sha256"
TH=$HERE/tools/thermal-state
lpm() { pmset -g | awk '/lowpowermode/{print $2}'; }
i=0
for want in $ORDER; do
  i=$((i+1))
  if [ "$(lpm)" != "$want" ]; then
    echo ">>> ARM $i needs lowpowermode $want: toggle Low Power Mode now (waiting)" | tee -a "$R/progress.log"
    until [ "$(lpm)" = "$want" ]; do sleep 5; done
  fi
  echo "arm $i lpm $want: cooling ${COOL}s from $(date '+%T')" | tee -a "$R/progress.log"
  sleep "$COOL"; until [ "$($TH)" = 0 ]; do sleep 15; done
  ( while sleep 2; do l=$(sysctl -n kern.memorystatus_level); if [ "$l" -lt 5 ]; then echo "GUARD level $l $(date '+%T')" >> "$R/progress.log"; pkill -x llama-server; fi; done ) &
  G=$!
  W=$W R=$R/$i-lpm$want SOAK=$SOAK ARMS=" " "$HERE/bench/hot-ab.sh" >> "$R/progress.log" 2>&1
  kill $G 2>/dev/null; wait $G 2>/dev/null
  [ "$(lpm)" = "$want" ] || echo "WARNING arm $i: lowpowermode changed during the run" | tee -a "$R/progress.log"
done
python3 "$HERE/bench/lpm-table.py" "$R" | tee "$R/table.md"
echo "ALL DONE $(date '+%T')" | tee -a "$R/progress.log"
