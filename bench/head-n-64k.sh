#!/bin/bash
# Two-stage head shortlist size at the served config (2026-12-11; from head-cache-64k.sh): arms nN = LLAMA_HEAD_N=N (guard on), cache 16384.
# Judge by the LLAMA_HEAD_STATS lines (re-score ms/row, major faults/row, guard catches), not t/s.
# Original header:
# MTP at the served config (2026-12-07): 64k ctx, ub 512, q4_0 KV, checkpoints, two-stage head + guard, card sampling
# (thinking on, temp 1.0 / top_p 0.95 / top_k 20). Arms base / mtp / mtp / base, fresh server each, 60 s cooldowns.
# Per arm: wired GiB after load (vm_stat), an ~8k-token prompt (prefill t/s), then a sampled thinking answer
# (600 tokens, fixed seed) -> decode t/s and draft accepted/generated, wired GiB and memory level after.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-11-head-n-64k}; mkdir -p "$R"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
M=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_HEAD_STATS=${LLAMA_HEAD_STATS:-256}
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 GGML_METAL_FA_SPARSE_MMA=1
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
wired(){ vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}'; }
log "# head N 64k $(date '+%F %T'), level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}'), wired idle $(wired) GiB"
i=0
for arm in ${ARMS:-n256 n128 n128 n256 n256 n128}; do
    i=$((i+1))
    SPEC=(); export LLAMA_HEAD_N=${arm#n}
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 \
        ${SPEC[@]+"${SPEC[@]}"} --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
    SP=$!
    ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ $ok = 0 ]; then log "- $i $arm: SERVER FAILED"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; fi
    w0=$(wired)
    r=$(python3 - "$R/$i-$arm" "$HERE/llama.cpp/tools/server/server-context.cpp" <<'EOF'
import json, sys, urllib.request
def post(body):
    req = urllib.request.Request("http://localhost:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
code = open(sys.argv[2]).read()[:30000]
a = post({"messages": [{"role": "user", "content": "Summarize what this file does in one sentence.\n\n" + code}],
          "max_tokens": 1, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}})
t = a["timings"]; pre = f"prefill {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s"
b = post({"messages": [{"role": "user", "content": "Explain step by step how inserting a key into a B-tree works, including node splits, then give a short Python implementation."}],
          "max_tokens": 600, "seed": 1})
t = b["timings"]; m = b["choices"][0]["message"]
open(sys.argv[1] + "-gen.txt", "w").write((m.get("reasoning_content") or "") + "\n=====\n" + (m.get("content") or ""))
acc = f", draft {t['draft_n_accepted']}/{t['draft_n']}" if "draft_n" in t else ""
print(f"{pre} | sampled decode {t['predicted_per_second']:.2f} t/s ({t['predicted_n']} tok{acc})")
EOF
)
    log "- $i $arm: $r [wired load $w0 / after $(wired) GiB, level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')]"
    grep -E 'two-stage head(:| guard:)' "$R/$i-$arm.server.log" | tail -2 | sed -E 's/^.*(two-stage)/    \1/' | tee -a "$L"
    kill $SP; wait $SP 2>/dev/null; sleep 60
done
log "DONE $(date '+%T')"
