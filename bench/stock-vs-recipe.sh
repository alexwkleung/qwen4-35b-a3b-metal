#!/bin/bash
# Headline A/B for the README: plain llama.cpp at BASE running unsloth's file unchanged, vs this recipe (patched build +
# BF16-router trunk). Both get the same n-gram table (Q5_1 via --ple) and the same server flags (serve.sh's: 64k ctx,
# ub 512, q4_0 KV), so the only differences are the patches and the router storage.
# Arms ABBA (stock recipe recipe stock), fresh server per arm. Per arm:
#   short  pp1024 from an empty context + tg128                       (decode: patch 0005 + routers)
#   deep   cold fill to 16k, 60 s cooldown, then pp1024 + tg128 at 16k (prefill at depth: patches 0008/0009)
# Run on a fresh boot, browser and other heavy apps closed, router stopped. ~25 min.
#   bench/stock-vs-recipe.sh            results -> bench/results/<date>-stock-vs-recipe/
# env: STOCK_BIN (llama-server of `PATCHES=0 LLAMA_DIR=... ./build.sh`), STOCK_GGUF (unsloth's shard 1), GGUF, PLE, CORPUS
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="${OUT:-$HERE/bench/results/$(date +%F)-stock-vs-recipe}"; L=$R/log.md; mkdir -p "$R"
STOCK_BIN="${STOCK_BIN:-$HOME/git/llama.cpp-qwen4-stock/build/bin/llama-server}"
STOCK_GGUF="${STOCK_GGUF:-/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/stock/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}"
BIN="$HERE/llama.cpp/build/bin/llama-server"
GGUF="${GGUF:-$HOME/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf}"
PLE="${PLE:-$HOME/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file}"
CORPUS="${CORPUS:-/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt}"   # llama.cpp src/*.cpp
COOL="${COOL:-120}"
for f in "$STOCK_BIN" "$STOCK_GGUF" "$BIN" "$GGUF" "$PLE" "$CORPUS"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
log(){ echo "$*" | tee -a "$L"; }
for _ in $(seq 180); do awk '{exit !($2<3)}' <(sysctl -n vm.loadavg) && break; sleep 10; done   # boot indexing
[ "$(sysctl -n kern.memorystatus_level)" -ge 25 ] || { log "memory level < 25, aborting"; exit 1; }
log "# stock vs recipe $(date '+%F %T'), uptime $(uptime | sed 's/.*up //;s/,.*//'), level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')"
log "| # | arm | pp1024 @0 | tg128 @0 | fill 16k | pp1024 @16k | tg128 @16k | min level | max wired GiB |"
log "|---|---|---|---|---|---|---|---|---|"
i=0
for arm in stock recipe recipe stock; do
  i=$((i+1))
  if [ $arm = stock ]; then B=$STOCK_BIN M=$STOCK_GGUF; else B=$BIN M=$GGUF; fi
  "$B" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
    --host 127.0.0.1 --port 8080 > "$R/$i-$arm.server.log" 2>&1 &
  SP=$!
  ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { log "| $i | $arm | SERVER FAILED |"; tail -5 "$R/$i-$arm.server.log" | tee -a "$L"; kill $SP 2>/dev/null; continue; }
  ( while :; do echo "$(sysctl -n kern.memorystatus_level) $(vm_stat | awk '/wired down/{printf "%.2f", $4*16384/2^30}')"; sleep 2; done ) > "$R/$i.mem" & MP=$!
  r=$(python3 - "$CORPUS" <<'EOF'
import json, sys, time, urllib.request
def post(body, path="/completion"):
    req = urllib.request.Request("http://localhost:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
toks = post({"content": open(sys.argv[1]).read()}, "/tokenize")["tokens"]
a = post({"prompt": toks[-1024:], "n_predict": 128, "cache_prompt": False, "ignore_eos": True, "temperature": 0})["timings"]
time.sleep(30)
t0 = time.time(); post({"prompt": toks[:16384], "n_predict": 1, "cache_prompt": True, "temperature": 0}); fill = time.time() - t0
time.sleep(60)
b = post({"prompt": toks[:16384 + 1024], "n_predict": 128, "cache_prompt": True, "ignore_eos": True, "temperature": 0})["timings"]
assert b["prompt_n"] <= 1100, b["prompt_n"]
print(f"{a['prompt_per_second']:.1f} | {a['predicted_per_second']:.2f} | {fill:.0f} s | {b['prompt_per_second']:.1f} | {b['predicted_per_second']:.2f}")
EOF
)
  kill $MP; wait $MP 2>/dev/null
  log "| $i | $arm | $r | $(awk 'NR==1||$1<l{l=$1} $2>w{w=$2} END{printf "%s | %s", l, w}' "$R/$i.mem") |"
  kill $SP; wait $SP 2>/dev/null
  [ $i -lt 4 ] && sleep "$COOL"
done
log "DONE $(date '+%T'), swap $(sysctl -n vm.swapusage | awk '{print $6}')"
