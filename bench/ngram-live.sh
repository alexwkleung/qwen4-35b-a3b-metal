#!/bin/bash
# ngram-mod live A/B at the SERVED sampler (2026-12-07; from ngram-gate.sh), after porting the n_rs_seq fix (stack patches/0001) into common/common.h.
# Served config (64k, ub 512, q4_0 KV, checkpoints, FA_MMA, two-stage head + guard). Arms base / ngram, fresh server each:
#   gate 1: wired GiB after load + the recurrent-state buffer lines (n_rs_seq = n_max grows it to (1 + n_max)x)
#   gate 2: greedy (temp 0, top_k 1, thinking off, 300 tokens) copy + novel prompts -> output hash vs base, draft stats
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-ngram-live}; mkdir -p "$R"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
M=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 GGML_METAL_FA_SPARSE_MMA=1
NG62=(--spec-type ngram-mod --spec-ngram-mod-n-max 2 --spec-ngram-mod-n-match 6); NG84=(--spec-type ngram-mod --spec-ngram-mod-n-max 4 --spec-ngram-mod-n-match 8)
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
wired(){ vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}'; }
log "# ngram live $(date '+%F %T'), level $(sysctl -n kern.memorystatus_level), wired idle $(wired) GiB"
i=0
for arm in ${ARMS:-base ng62 ng84 ng84 ng62 base}; do
    i=$((i+1))
    SPEC=(); [ $arm = ng62 ] && SPEC=("${NG62[@]}"); [ $arm = ng84 ] && SPEC=("${NG84[@]}")
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 \
        ${SPEC[@]+"${SPEC[@]}"} --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
    SP=$!
    ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ $ok = 0 ]; then log "- $i $arm: SERVER FAILED"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; fi
    log "- $i $arm: wired after load $(wired) GiB, level $(sysctl -n kern.memorystatus_level)"
    grep -E 'RS buffer|recurrent|n_rs_seq|KV buffer size|compute buffer size' "$R/$i-$arm.server.log" | sed 's/^/    /' | tee -a "$L"
    r=$(python3 - "$R/$i-$arm" "$HERE/llama.cpp/tools/server/server-http.cpp" <<'EOF'
import hashlib, json, sys, urllib.request
code = open(sys.argv[2]).read()[:12000]
prompts = {
    "edit":  "Add a one-line comment above every function definition in this C++ code explaining what it does. Return the complete modified code, unchanged otherwise.\n\n" + code,
    "novel": "Explain step by step how inserting a key into a B-tree works, including node splits, then give a short Python implementation.",
}
out = []
for name, p in prompts.items():
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 800, "seed": 1}
    req = urllib.request.Request("http://localhost:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    txt = r["choices"][0]["message"].get("content") or ""
    open(f"{sys.argv[1]}-{name}.txt", "w").write(txt)
    t = r.get("timings", {})
    acc = f" draft {t['draft_n_accepted']}/{t['draft_n']}" if "draft_n" in t else ""
    open(f"{sys.argv[1]}-{name}.reasoning.txt", "w").write(r["choices"][0]["message"].get("reasoning_content") or "")
    out.append(f"{name} {t.get('predicted_per_second', 0):.2f} t/s ({t.get('predicted_n')} tok{acc}, sha {hashlib.sha256(txt.encode()).hexdigest()[:10]})")
print(" | ".join(out))
EOF
)
    log "    $r [wired after $(wired) GiB, level $(sysctl -n kern.memorystatus_level)]"
    kill $SP; wait $SP 2>/dev/null; sleep 45
done
log "DONE $(date '+%T')"
