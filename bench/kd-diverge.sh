#!/bin/bash
# Where do two builds' greedy texts split, and how close was the call there? Same prompt as hot-ab.sh, 768 tokens, top-5 logprobs.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; W=${W:-$HOME/Git/llama.cpp-q4ovl/arms}; PORT=8085
R=${R:-$HERE/bench/results/2026-12-09-kd-diverge}; mkdir -p "$R"; H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
for a in ${ARMS:-base kd}; do
  "$W/server-$a" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 16384 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/$a.server.log" 2>&1 &
  SP=$!; for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  i=0; while read -r p; do i=$((i+1)); python3 -c 'import json,sys; print(json.dumps(dict(prompt=sys.argv[1],n_predict=768,temperature=0,ignore_eos=True,cache_prompt=False,n_probs=5)))' "$p" | curl -s localhost:$PORT/completion -d @- > "$R/$a-$i.json"; done <<'P'
Write a long story about a lighthouse keeper.
Explain step by step how a hash map handles collisions, then implement one in Python.
List the causes of the First World War and discuss each one in detail.
P
  kill $SP; wait $SP 2>/dev/null
done
python3 - "$R" ${ARMS:-base kd} <<'PY' | tee "$R/log.md"
import json, math, sys
R, A, *Bs = sys.argv[1:]
for B in Bs:
  for i in (1, 2, 3):
    a, b = (json.load(open(f"{R}/{x}-{i}.json"))["completion_probabilities"] for x in (A, B))
    k = next((k for k in range(len(a)) if a[k]["id"] != b[k]["id"]), None); n = len(a) if k is None else k + 1
    d = []
    for j in range(n):
        p, q = ({t["id"]: t["logprob"] for t in x[j]["top_logprobs"]} for x in (a, b))
        d += [abs(p[t] - q[t]) for t in p.keys() & q.keys() if p[t] > -5]
    d.sort(); m = f"shared tokens {n}, |dlogprob| median {d[len(d)//2]:.4f} p99 {d[int(len(d)*.99)]:.4f} max {d[-1]:.4f}"
    if k is None: print(f"{A} vs {B}, prompt {i}: identical {len(a)} tokens; {m}"); continue
    f = lambda x: ", ".join(f"{t['token']!r} {math.exp(t['logprob']):.4f}" for t in x[k]["top_logprobs"][:3])
    print(f"{A} vs {B}, prompt {i}: split at token {k}; {m}\n   {A}: {f(a)}\n   {B}: {f(b)}")
PY
