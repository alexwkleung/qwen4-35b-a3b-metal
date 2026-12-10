#!/bin/bash
# Where an MTP pass goes: PTRACE timeline (bench/mtp-ptrace.diff, a separate build: BIN=) at the served config.
# Arms: base, n1 (n_max 1, probabilistic), each = ~8k prefill + 300 sampled tokens; then a verbose load per arm for buffer sizes.
# Parse with bench/mtp-profile.py <server.log>.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-mtp-profile}; mkdir -p "$R"
BIN=${BIN:-$HOME/Git/llama.cpp-q4trace/build/bin/llama-server}
D=~/llm-models/gguf/Qwen4-35B-A3B/head; PORT=${PORT:-8085}; MINLEVEL=${MINLEVEL:-3}
M=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-mtp1207-00001-of-00002.gguf
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8 LLAMA_CKPT_SPREAD=1
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
for a in ${ARMS:-base n1 base-load n1-load}; do
    SPEC=(); case $a in n1*) SPEC=(--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0);; esac
    case $a in *-load) V=(-lv 5); unset PTRACE;; *) V=(); export PTRACE=1;; esac
    S=$R/$a.server.log
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c "${CTX:-65536}" -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 ${SPEC[@]+"${SPEC[@]}"} ${V[@]+"${V[@]}"} \
        --host 127.0.0.1 --port "$PORT" > "$S" 2>&1 &
    SP=$!
    ( while kill -0 $SP 2>/dev/null; do [ "$(sysctl -n kern.memorystatus_level)" -lt "$MINLEVEL" ] && { echo WATCHDOG >> "$S"; kill $SP; }; sleep 2; done ) &
    for _ in $(seq 300); do curl -sf "localhost:$PORT/health" >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
    case $a in *-load) ;; *) python3 - "$HERE/llama.cpp/tools/server/server-context.cpp" "$PORT" "$a" <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
def post(b):
    r = urllib.request.Request(f"http://localhost:{sys.argv[2]}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))["timings"]
code = open(sys.argv[1]).read()[:30000]
a = post({"messages": [{"role": "user", "content": "Summarize what this file does in one sentence.\n\n" + code}], "max_tokens": 1,
          "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}})
b = post({"messages": [{"role": "user", "content": "Explain step by step how inserting a key into a B-tree works, including node splits, then give a short Python implementation."}], "max_tokens": 300, "seed": 1})
print(f"- {sys.argv[3]}: prefill {a['prompt_per_second']:.1f} t/s, decode {b['predicted_per_second']:.2f} t/s, draft {b.get('draft_n_accepted')}/{b.get('draft_n')}")
PY
    esac
    kill $SP; wait $SP 2>/dev/null; sleep "${COOL:-45}"
done
