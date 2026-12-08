#!/bin/bash
# Size decode-at-depth (2026-12-07): how much of a decoded token at 16k/32k/60k context is attention/indexer (QSA) vs
# the rest, on the served config (64k, q4_0 KV, FA_MMA, two-stage head + guard). Two passes, one server each:
#   speed:   per depth, prefill a D-token prompt (public llama.cpp source), cool down 90 s, then decode 128 tokens greedy
#            on the cached prompt -> decode t/s with the heat of the prefill mostly gone
#   profile: GGML_METAL_PROFILE=1 (every op its own command buffer, GPU time per op label); per depth decode 8 tokens,
#            the last decode graph's summary is kept
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-depth-size}; mkdir -p "$R"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
M=$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export GGML_METAL_FA_SPARSE_MMA=1
[ "${NOHEAD:-0}" = 1 ] && unset LLAMA_HEAD_EXACT LLAMA_HEAD_N LLAMA_HEAD_CACHE LLAMA_HEAD_GUARD  # profiler mode hangs the two-stage re-score (2026-12-07)
DEPTHS=${DEPTHS:-"0 16384 32768 61440"}
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }
log "# depth sizing $(date '+%F %T'), level $(sysctl -n kern.memorystatus_level), depths $DEPTHS"
cat "$HERE"/llama.cpp/src/*.cpp > "$R/corpus.txt"   # public source, ~MBs: enough for 60k tokens

for pass in ${PASSES:-speed profile}; do
    [ $pass = profile ] && export GGML_METAL_PROFILE=2 || unset GGML_METAL_PROFILE
    "$BIN" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 \
        --host 127.0.0.1 --port 8080 > "$R/$pass.server.log" 2>&1 &
    SP=$!
    ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
    [ $ok = 0 ] && { log "- $pass: SERVER FAILED"; tail -5 "$R/$pass.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; }
    for d in $DEPTHS; do
        python3 - "$R" "$d" "$pass" <<'EOF' | tee -a "$L"
import json, sys, time, urllib.request
R, d, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
def post(path, body, t=7200):
    r = urllib.request.Request("http://127.0.0.1:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[: max(4 * d + 4000, 4000)]})["tokens"][: max(d, 16)]
t0 = time.time(); post("/completion", {"prompt": toks, "n_predict": 0, "cache_prompt": True}); fill = time.time() - t0
if mode == "speed":
    time.sleep(90)
    t = post("/completion", {"prompt": toks, "n_predict": 128, "cache_prompt": True, "temperature": 0})["timings"]
    print(f"- speed depth {d}: fill {fill:.0f} s, decode {t['predicted_per_second']:.2f} t/s ({t['predicted_ms']/t['predicted_n']:.1f} ms/token, cached {t.get('cache_n')})")
else:
    open(f"{R}/profile.mark", "a").write(f"DEPTH {d}\n")
    t = post("/completion", {"prompt": toks, "n_predict": 8, "cache_prompt": True, "temperature": 0})["timings"]
    print(f"- profile depth {d}: done ({t['predicted_n']} tokens)")
EOF
        [ $pass = profile ] && { echo "=== DEPTH $d" >> "$R/profile-marks.log"; wc -l < "$R/profile.server.log" >> "$R/profile-marks.log"; }
    done
    kill $SP; wait $SP 2>/dev/null; sleep 60
done
log "DONE $(date '+%T')"
