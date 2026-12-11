#!/bin/bash
# Patch 0025 gate: does the Metal Q4_K dequant fix change the served model's output?
# The fix touches dequantize_q4_K (prefill mul_mm / mul_mm_id, GET_ROWS), not decode's mat-vec, so the prompts must be
# long enough to prefill through mul_mm: two long prompts (source files) and one short control.
# Greedy, 256 tokens, top-5 logprobs per arm; compared by token ID like kd-diverge.sh.
# Usage: OLD=<old llama-server> NEW=<new llama-server> bench/q4k-fix-ab.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; PORT=8085
R=${R:-$HERE/bench/results/2026-12-10-q4k-fix}; mkdir -p "$R"; H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
L=$HERE/llama.cpp
python3 - "$R" "$L" <<'PY'
import json, sys
R, L = sys.argv[1:]
ps = [
  "Summarize what this file does, then list three possible bugs in it.\n\n" + open(f"{L}/tools/server/server-http.cpp").read()[:14000],
  "Explain this code to a new contributor, function by function.\n\n" + open(f"{L}/src/llama-sampler.cpp").read()[:24000],
  "Explain step by step how a hash map handles collisions, then implement one in Python.",
]
json.dump(ps, open(f"{R}/prompts.json", "w"))
PY
for a in old new; do
  BIN=$([ $a = old ] && echo "$OLD" || echo "$NEW")
  "$BIN" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 16384 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/$a.server.log" 2>&1 &
  SP=$!; for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  for i in 0 1 2; do
    python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))[int(sys.argv[2])]; print(json.dumps(dict(prompt=p,n_predict=256,temperature=0,ignore_eos=True,cache_prompt=False,n_probs=5)))' "$R/prompts.json" $i \
      | curl -s localhost:$PORT/completion -d @- > "$R/$a-$i.json"
  done
  kill $SP; wait $SP 2>/dev/null
done
python3 - "$R" <<'PY' | tee "$R/log.md"
import json, math, sys
R = sys.argv[1]
for i in (0, 1, 2):
    ja, jb = (json.load(open(f"{R}/{x}-{i}.json")) for x in ("old", "new"))
    a, b = ja["completion_probabilities"], jb["completion_probabilities"]
    k = next((k for k in range(len(a)) if a[k]["id"] != b[k]["id"]), None); n = len(a) if k is None else k + 1
    d = []
    for j in range(n):
        p, q = ({t["id"]: t["logprob"] for t in x[j]["top_logprobs"]} for x in (a, b))
        d += [abs(p[t] - q[t]) for t in p.keys() & q.keys()]
    d.sort(); m = f"prompt {ja['tokens_evaluated']} tokens; |dlogprob| over top-5, {n} positions: median {d[len(d)//2]:.6f} max {d[-1]:.6f}"
    if k is None: print(f"prompt {i}: identical {len(a)} tokens; {m}"); continue
    f = lambda x: ", ".join(f"{t['token']!r} {math.exp(t['logprob']):.4f}" for t in x[k]["top_logprobs"][:3])
    print(f"prompt {i}: split at token {k}; {m}\n   old: {f(a)}\n   new: {f(b)}")
PY
