#!/bin/bash
# DFlash2 A/B (2026-12-08). ARMS = "base dfN ..." (dfN = DFLASH=1 DFLASH_N=N). GREEDY=1 -> temp 0 / top_k 1 per request
# (parity check: text must hash identical to base); else the served sampler (temp 1.0 / top_p 0.95 / top_k 20).
# Per arm: fresh server, PROMPTS (code edit, novel reasoning), NPRED tokens each, IDLE s cooldown between arms.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-dflash-ab}; mkdir -p "$R"
ARMS=${ARMS:-"base df7 df7 base"}; CTX=${CTX:-16384}; NPRED=${NPRED:-400}; IDLE=${IDLE:-90}; GREEDY=${GREEDY:-1}
SERVE=/Volumes/SanDisk/llm-models/serve-qwen4.sh
for arm in $ARMS; do
  case $arm in base) E=(DFLASH=0);; h1df*) E=(HEAD=1 DFLASH=1 DFLASH_N=${arm#h1df});; df*) E=(DFLASH=1 DFLASH_N=${arm#df});; esac
  env "${E[@]}" "$SERVE" "$CTX" 1024 > "$R/$arm.$$.$RANDOM.log" 2>&1 & SP=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  python3 - "$HERE" "$arm" "$NPRED" "$GREEDY" "$R" <<'PY'
import json, sys, time, urllib.request, hashlib, subprocess
HERE, arm, npred, greedy, R = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", sys.argv[5]
src = open(f"{HERE}/llama.cpp/tools/server/server-context.cpp").read()[:9000]
prompts = {
 "code": "Here is a C++ file excerpt:\n```cpp\n" + src + "\n```\nRewrite the first function in this excerpt with clearer variable names. Output the full rewritten function.",
 "novel": "Design a small rate limiter for an HTTP API in Python: explain the trade-offs between token bucket and sliding window, then implement the one you pick with tests.",
}
def wired():
    try: return int(subprocess.run(["sysctl","-n","kern.memorystatus_level"],capture_output=True,text=True).stdout)
    except: return -1
for name, p in prompts.items():
    body = {"messages":[{"role":"user","content":p}], "max_tokens": npred, "cache_prompt": False}
    if greedy: body.update(temperature=0, top_k=1)
    r = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(), {"Content-Type":"application/json"})
    t0 = time.time(); j = json.load(urllib.request.urlopen(r, timeout=3600)); wall = time.time()-t0
    m = j["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
    t = j.get("timings", {})
    dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    n = t.get("predicted_n", 0)
    line = (f"| {arm} | {name} | {t.get('prompt_n')} @ {t.get('prompt_per_second',0):.1f} | {n} @ {t.get('predicted_per_second',0):.2f} | "
            f"{dn} / {da} ({(100*da/dn if dn else 0):.0f}%) | {(n/(n-da) if n>da else 0):.2f} | {hashlib.sha256(txt.encode()).hexdigest()[:12]} | {wired()} |")
    print(line, flush=True)
    open(f"{R}/{arm}-{name}-{'greedy' if greedy else 'temp1'}.txt","a").write(txt + "\n\n=====\n")
PY
  kill $SP; wait $SP 2>/dev/null
  vm_stat | awk '/Swapouts/{print "# swapouts " $2}'
  sleep "$IDLE"
done
