#!/bin/bash
# Cool decode A/B of prebuilt servers (2026-12-09), replacing kd-ab.sh, whose two arms both ran the new kernel. COOL s idle before
# each run; 256 greedy tokens (< the ~150 s it takes to throttle). ARMS = names under $W/server-<arm>; refuses identical binaries.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; W=${W:-$HOME/Git/llama.cpp-q4ovl/arms}; PORT=8085; COOL=${COOL:-60}
ARMS=${ARMS:-base kd xx xx kd base base kd xx xx kd base base kd xx xx kd base}; R=${R:-$HERE/bench/results/2026-12-09-kd-fresh}; mkdir -p "$R"
H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
u=$(printf '%s\n' $ARMS | sort -u); n=$(echo "$u" | wc -l); s=$(for a in $u; do shasum < "$W/server-$a"; done | sort -u | wc -l)
[ "$n" -eq "$s" ] || { echo "arms share a binary" >&2; exit 1; }
for a in $ARMS; do
  [ "$(sysctl -n kern.memorystatus_level)" -ge 15 ] || { echo "memory level low" >&2; exit 1; }
  "$W/server-$a" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 8192 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/server-$a.log" 2>&1 &
  SP=$!; for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  sleep "$COOL"
  python3 - $a $PORT <<'PY' | tee -a "$R/log.md"
import hashlib, json, sys, urllib.request
def gen(n):
    b = {"prompt": "Write a long story about a lighthouse keeper.", "n_predict": n, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
    return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{sys.argv[2]}/completion", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
gen(32); d = gen(256); t = d["timings"]
print(f"{sys.argv[1]:<5} {t['predicted_ms']/t['predicted_n']:.2f} ms/token  text {hashlib.sha1(d['content'].encode()).hexdigest()[:8]}", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null
done
python3 - "$R/log.md" <<'PY' | tee -a "$R/log.md"
import re, statistics as st, sys
d = {}
for m in re.finditer(r"^(\w+) +([\d.]+) ms", open(sys.argv[1]).read(), re.M): d.setdefault(m[1], []).append(float(m[2]))
for a, v in d.items(): print(f"# {a}: median {st.median(v):.2f} min {min(v):.2f} max {max(v):.2f} n {len(v)}")
PY
