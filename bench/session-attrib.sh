#!/bin/bash
# Long-session slowdown attribution (2026-12-07): served config + head stats, replays SESSION via session-attrib.py.
# Output = numbers only (results/<date>-session-attrib/turns.tsv + head stats lines from the server log).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-session-attrib}; mkdir -p "$R"
[ -x "$HERE/tools/thermal-state" ] || swiftc -O "$HERE/tools/thermal-state.swift" -o "$HERE/tools/thermal-state"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 LLAMA_HEAD_STATS=${HEAD_STATS:-512}
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=${CP:-4} GGML_METAL_FA_SPARSE_MMA=1
"$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub ${UB:-512} \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 \
    --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
SP=$!
for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
python3 "$HERE/bench/session-attrib.py" "$SESSION" $SP "$R/turns.tsv" "${MAXT:-60}"
grep -E 'two-stage head:' "$R/server.log" | sed -E 's/^.*(two-stage)/\1/' > "$R/head-stats.txt"
kill $SP; wait $SP 2>/dev/null
echo DONE
