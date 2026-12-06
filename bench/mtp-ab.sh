#!/bin/bash
# MTP A/B for Qwen4-35B-A3B (2026-12-04): the model's own 1-layer MTP head (blk.40, already in the trunk file;
# llama.cpp skips it unless --spec-type draft-mtp). ABBA base / mtp / mtp / base, fresh server per arm, 60 s cooldowns.
# Two chat prompts per arm, greedy (temp 0, top_k 1), 300 tokens, thinking off:
#   copy  -- rewrite ~1k tokens of code with type hints (output mostly copies the prompt: MTP's best case)
#   novel -- explain an algorithm (output is new text: the common agentic case)
# Judge by decode t/s (ABBA, non-overlapping) and output hash vs base. A hash mismatch is NOT proof of a bug here:
# verifying k tokens in one batch changes the matmul path vs one-at-a-time, and QSA's top-k amplifies rounding
# (patch 0009 findings) -- so a mismatch gets read by hand (divergence point, coherence).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=~/Git/qwen4-35b-a3b-metal/bench/results/2026-12-04-mtp; mkdir -p "$R"
BIN=~/Git/qwen4-35b-a3b-metal/llama.cpp/build/bin/llama-server
M=~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
PLE=${PLE:-~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}  # the 2026-12-04 run used the bundled IQ4_NL shard
NMAX=${NMAX:-3}
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
log "# MTP A/B $(date '+%F %T'), n_max $NMAX, level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')"

i=0
for arm in base mtp mtp base; do
    i=$((i+1))
    SPEC=(); [ $arm = mtp ] && SPEC=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 16384 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
        ${SPEC[@]+"${SPEC[@]}"} --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
    SP=$!
    ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ $ok = 0 ]; then log "- $i $arm: SERVER FAILED (see $i-$arm.server.log)"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; continue; fi
    r=$(python3 - "$R/$i-$arm" "${CODE_FILE:-$HERE/llama.cpp/tools/server/server.cpp}" <<'EOF'
import hashlib, json, sys, urllib.request, urllib.error
# 2026-12-04 run: the copy prompt was a private file (outputs not published, numbers in log.md); now public source
code = open(sys.argv[2]).read()[:4000]
prompts = {
    "copy":  "Rewrite the following Python code with type hints added to every function signature. Output only the code.\n\n" + code,
    "novel": "Explain step by step how inserting a key into a B-tree works, including node splits. Be thorough.",
}
out = []
for name, p in prompts.items():
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0, "top_k": 1,
            "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
    req = urllib.request.Request("http://localhost:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1800))
    except urllib.error.HTTPError as e:
        print(f"{name} HTTP {e.code}: {e.read().decode()[:300]}"); sys.exit(0)
    txt = r["choices"][0]["message"].get("content") or ""
    open(f"{sys.argv[1]}-{name}.txt", "w").write(txt)
    t = r.get("timings", {})
    acc = f" draft {t['draft_n_accepted']}/{t['draft_n']}" if "draft_n" in t else ""
    out.append(f"{name} {t.get('predicted_per_second', 0):.2f} t/s ({t.get('predicted_n')} tok{acc}, sha {hashlib.sha256(txt.encode()).hexdigest()[:10]})")
print(" | ".join(out))
EOF
)
    log "- $i $arm: $r"
    grep -iE "draft acceptance|accept" "$R/$i-$arm.server.log" | tail -2 | sed 's/^/    /' | tee -a "$L"
    kill $SP; wait $SP 2>/dev/null; sleep 60
done
log "DONE $(date '+%T')"
