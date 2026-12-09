#!/bin/bash
# MTP n_max 1, probabilistic drafting, at the CURRENT served config (2026-12-09): 64k ctx, ub 1024, q4_0 KV,
# 8 checkpoints at all message starts (spread eviction = build default), sparse MMA FA, two-stage head + guard,
# card sampling (thinking on, temp 1.0 / top_p 0.95 / top_k 20).
#
# Why: the 12-07 MTP close-out charged a 3-token verify at ~64 ms (verify-cost.py); batch-cost.sh (12-08) showed a
# 2-token pass costs ~1 step + 0.9 ms and the 3rd token +8.4 ms. draft-mtp spends 2 + n_max GPU round trips per pass
# (verify, catch-up decode on the draft context, one call per draft token), ~10 ms each. Prediction for n_max 1:
# pass ~37.5 + 0.9 + 2 x 10 = ~58 ms for 1 + a tokens, a ~0.65-0.7 -> ~+5-10% decode. Never measured (only 2 and 3).
#
# Arms (palindrome, fresh server each, COOL s idle between):
#   base   no speculation
#   n1     --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic
#   n1kv   n1 + draft KV q4_0 (-ctkd/-ctvd; the draft cache defaults to f16 -- part of MTP's +0.9 GiB?)
#   n3     ARMS="... n3 ..." optional: n_max 3 probabilistic, the 12-07 best variant (-2.7%), as a same-boot reference
# Per arm: wired after load, the server's buffer-size lines (to account the +0.9 GiB), an ~8k-token prefill, then two
# sampled thinking answers (600 tokens each, fixed seeds) -> decode t/s and draft accepted/generated.
# Exactness: probabilistic drafting samples the target distribution exactly; text is not bit-identical to base.
#
# Run on a fresh boot with heavy apps closed and NO other llama-server (refuses otherwise; FORCE=1 overrides).
# A watchdog kills the arm's server if kern.memorystatus_level drops below MINLEVEL (default 3).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-mtp-n1}; mkdir -p "$R"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
M=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-mtp1207-00001-of-00002.gguf
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
PORT=${PORT:-8085}; COOL=${COOL:-90}; MINLEVEL=${MINLEVEL:-3}
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8 LLAMA_CKPT_SPREAD=1
export GGML_METAL_FA_SPARSE_MMA=1
for f in "$BIN" "$M" "$PLE" "$LLAMA_HEAD_EXACT"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
if pgrep -x llama-server >/dev/null && [ "${FORCE:-0}" != 1 ]; then
    echo "another llama-server is running (pgrep -lx llama-server); stop it or FORCE=1" >&2; exit 1
fi
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
wired(){ vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}'; }
lvl(){ sysctl -n kern.memorystatus_level; }
swp(){ sysctl -n vm.swapusage | awk '{print $6}'; }
log "# MTP n_max 1 $(date '+%F %T'), uptime $(uptime | sed 's/.*up \([^,]*\),.*/\1/'), level $(lvl), swap $(swp), wired idle $(wired) GiB"
log "arms: ${ARMS:-base n1 n1kv n1kv n1 base}, cooldown ${COOL}s, $(git -C "$HERE/llama.cpp" log --oneline -1)"
i=0
for arm in ${ARMS:-base n1 n1kv n1kv n1 base}; do
    i=$((i+1))
    case $arm in
        base) SPEC=() ;;
        n1)   SPEC=(--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic) ;;
        n1kv) SPEC=(--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0) ;;
        n3)   SPEC=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0) ;;
        *) log "- $i $arm: unknown arm"; continue ;;
    esac
    SL=$R/$i-$arm.server.log
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 \
        ${SPEC[@]+"${SPEC[@]}"} --host 127.0.0.1 --port "$PORT" > "$SL" 2>&1 &
    SP=$!
    ( minl=100; while kill -0 $SP 2>/dev/null; do l=$(lvl); [ "$l" -lt "$minl" ] && { minl=$l; echo "$minl" > "$R/$i-$arm.minlevel"; }
        if [ "$l" -lt "$MINLEVEL" ]; then echo "WATCHDOG: level $l < $MINLEVEL, killing server" >> "$SL"; kill $SP; fi; sleep 2; done ) &
    WD=$!
    ok=0; for _ in $(seq 300); do curl -sf "localhost:$PORT/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ $ok = 0 ]; then log "- $i $arm: SERVER FAILED"; tail -5 "$SL" | tee -a "$L"; kill $SP 2>/dev/null; wait $SP 2>/dev/null; kill $WD 2>/dev/null; sleep "$COOL"; continue; fi
    w0=$(wired)
    r=$(python3 - "$R/$i-$arm" "$HERE/llama.cpp/tools/server/server-context.cpp" "$PORT" <<'EOF'
import json, sys, time, urllib.request
port = sys.argv[3]
def post(body):
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
code = open(sys.argv[2]).read()[:30000]
a = post({"messages": [{"role": "user", "content": "Summarize what this file does in one sentence.\n\n" + code}],
          "max_tokens": 1, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}})
t = a["timings"]; out = [f"prefill {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s"]
prompts = [("btree", 1, "Explain step by step how inserting a key into a B-tree works, including node splits, then give a short Python implementation."),
           ("edit", 2, "Here is a Python function:\n\ndef merge(a, b):\n    r = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            r.append(a[i]); i += 1\n        else:\n            r.append(b[j]); j += 1\n    return r\n\nIt has a bug. Find it, explain it, and give the corrected function with type hints and a docstring, plus three pytest tests.")]
for name, seed, p in prompts:
    time.sleep(20)  # short cooldown between the two decodes
    b = post({"messages": [{"role": "user", "content": p}], "max_tokens": 600, "seed": seed})
    t = b["timings"]; m = b["choices"][0]["message"]
    open(f"{sys.argv[1]}-{name}.txt", "w").write((m.get("reasoning_content") or "") + "\n=====\n" + (m.get("content") or ""))
    acc = f", draft {t['draft_n_accepted']}/{t['draft_n']}" if "draft_n" in t else ""
    out.append(f"{name} {t['predicted_per_second']:.2f} t/s ({t['predicted_n']} tok{acc})")
print(" | ".join(out))
EOF
)
    log "- $i $arm: $r [wired load $w0 / after $(wired) GiB, level min $(cat "$R/$i-$arm.minlevel" 2>/dev/null || echo ?), swap $(swp)]"
    grep -E "KV buffer size|RS buffer size|compute buffer size|output buffer size|n_ctx *=|ctx_type|draft" "$SL" \
        | grep -viE "slot |srv  log" | sed "s/^/    [$i $arm] /" >> "$R/buffers.txt"
    kill $SP; wait $SP 2>/dev/null; kill $WD 2>/dev/null; wait $WD 2>/dev/null
    sleep "$COOL"
done
log "DONE $(date '+%T')"
