#!/bin/bash
# Q6_K exact-half decode (v2) end to end (2026-12-12, ~/Git/llama.cpp-q6kd, Q6K_DECODE default 2), same rules as q2k-repeat.sh: cool ranges do not overlap (6 per arm);
# hot: q6kd faster in at least 10 of 12 neighbouring pairs. Arm cur = the served build (same source minus the kernel).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; export W=${W:-$HOME/Git/llama.cpp-q6kd/arms}; R=$HERE/bench/results/q6kd-e2e-$(date +%F-%H%M); mkdir -p "$R"
uptime | tee "$R/state.txt"; sysctl vm.swapusage kern.memorystatus_level | tee -a "$R/state.txt"; shasum "$W"/server-{cur,q6kd} | tee -a "$R/state.txt"
A="cur q6kd q6kd cur cur q6kd q6kd cur cur q6kd q6kd cur"
ARMS="$A" R=$R/cool "$HERE/bench/fresh-ab.sh"
ARMS="$A $A" SOAKARM=cur R=$R/hot "$HERE/bench/hot-ab.sh"
python3 - "$R/hot/log.md" <<'PY' | tee "$R/verdict.txt"
import re, statistics as st, sys
v = [(a, float(x)) for a, x in re.findall(r"- \d+-(\w+): ([\d.]+) ms", open(sys.argv[1]).read())]
d = [dict(v[i:i+2])["q6kd"] - dict(v[i:i+2])["cur"] for i in range(0, len(v) - 1, 2)]
print(f"hot q6kd - cur: mean {st.mean(d):+.2f} ms, se {st.stdev(d)/len(d)**.5:.2f}, q6kd faster in {sum(x < 0 for x in d)} of {len(d)} pairs", [round(x, 2) for x in d])
PY
