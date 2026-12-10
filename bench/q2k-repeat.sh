#!/bin/bash
# Fresh-boot repeat of q2k-ab.sh (2026-12-09), ~45 min, machine otherwise idle. Rules set beforehand, the same as the first run: cool ranges do not
# overlap (6 runs per arm); hot: q2k wins at least 10 of 12 neighbouring pairs (was 5 of 6). Report together with the first run, not instead of it.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; export W=${W:-$HOME/git/llama.cpp-q4ovl/arms}; R=$HERE/bench/results/q2k-repeat-$(date +%F-%H%M); mkdir -p "$R"
uptime | tee "$R/state.txt"; sysctl vm.swapusage kern.memorystatus_level | tee -a "$R/state.txt"; shasum "$W"/server-{cur,q2k} | tee -a "$R/state.txt"
A="cur q2k q2k cur cur q2k q2k cur cur q2k q2k cur"
ARMS="$A" R=$R/cool "$HERE/bench/fresh-ab.sh"
ARMS="$A $A" SOAKARM=cur R=$R/hot "$HERE/bench/hot-ab.sh"
python3 - "$R/hot/log.md" <<'PY' | tee "$R/verdict.txt"
import re, statistics as st, sys
v = [(a, float(x)) for a, x in re.findall(r"- \d+-(\w+): ([\d.]+) ms", open(sys.argv[1]).read())]
d = [dict(v[i:i+2])["q2k"] - dict(v[i:i+2])["cur"] for i in range(0, len(v) - 1, 2)]
print(f"hot q2k - cur: mean {st.mean(d):+.2f} ms, se {st.stdev(d)/len(d)**.5:.2f}, q2k faster in {sum(x < 0 for x in d)} of {len(d)} pairs", [round(x, 2) for x in d])
PY
