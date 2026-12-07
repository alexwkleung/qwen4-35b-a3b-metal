#!/bin/bash
# MTP re-test after Qwen's 2026-12-07 MTP weight update (unsloth: acceptance of draft 2/3 0.49/0.16 -> 0.68/0.54 on a B200).
# Same prompts/settings as bench/mtp-ab.sh (2026-12-04), on the current default serving config: two-stage head (patch 0010)
# + guard (patch 0011). Palindrome order, fresh server per arm, 60 s cooldowns:
#   base  new3  old3  new2  new2  old3  new3  base
#   base: no speculation (blk.40 is skipped, so the trunk file does not matter)
#   old3: the 12-04 MTP layer (hq2k trunk as built by make-gguf.sh), n_max 3
#   newN: the 12-07 MTP layer grafted by tools/graft-mtp.py, n_max N
# Judge by decode t/s (non-overlapping), accepted/generated, output hash vs base (a mismatch is read by hand, see mtp-ab.sh).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-mtp1207}; mkdir -p "$R"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
OLD=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
NEW=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-mtp1207-00001-of-00002.gguf
PLE=${PLE:-~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
ARMS=${ARMS:-"base new3 old3 new2 new2 old3 new3 base"}
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
log "# MTP 12-07 A/B $(date '+%F %T'), arms: $ARMS, level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')"

i=0
for arm in $ARMS; do
    i=$((i+1))
    SPEC=(); M=$NEW
    case $arm in
        old*) M=$OLD; SPEC=(--spec-type draft-mtp --spec-draft-n-max "${arm#old}") ;;
        new*) SPEC=(--spec-type draft-mtp --spec-draft-n-max "${arm#new}") ;;
    esac
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 16384 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
        ${SPEC[@]+"${SPEC[@]}"} --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
    SP=$!
    ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    if [ $ok = 0 ]; then log "- $i $arm: SERVER FAILED (see $i-$arm.server.log)"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; fi
    r=$(python3 - "$R/$i-$arm" "${CODE_FILE:-$HERE/llama.cpp/tools/server/server.cpp}" <<'EOF'
import hashlib, json, sys, urllib.request, urllib.error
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
    lvl=$(sysctl -n kern.memorystatus_level); fp=$(footprint -p $SP 2>/dev/null | awk '/phys_footprint:/{print $2,$3; exit}')
    log "- $i $arm: $r [level $lvl, footprint ${fp:-?}]"
    grep -iE "draft acceptance|accept|guard:" "$R/$i-$arm.server.log" | tail -3 | sed 's/^/    /' | tee -a "$L"
    kill $SP; wait $SP 2>/dev/null; sleep 60
done
log "DONE $(date '+%T')"
