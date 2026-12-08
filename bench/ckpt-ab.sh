#!/bin/bash
# Checkpoint spread + resident head A/B (2026-12-07). Replays the same session twice through session-attrib.sh with
# short answers (MAXTOK 8: prompts are the recorded history, so prompt_n per turn is deterministic and compares exactly):
#   control: stock checkpoint eviction (oldest first), mmapped exact head + row cache
#   treat:   LLAMA_CKPT_SPREAD=1 + LLAMA_HEAD_RESIDENT=1
# Metrics: total prefilled tokens (checkpoint reuse) and head re-score us/row + faults/row (head residency). 120 s
# cooldown between arms.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
B=$HERE/bench/results/2026-12-07-ckpt-ab
export MAXTOK=8 HEAD_STATS=64
R=$B/control "$HERE/bench/session-attrib.sh"
sleep 120
LLAMA_CKPT_SPREAD=1 LLAMA_HEAD_RESIDENT=1 R=$B/treat "$HERE/bench/session-attrib.sh"
echo ALLDONE
