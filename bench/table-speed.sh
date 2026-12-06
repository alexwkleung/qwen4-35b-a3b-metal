#!/bin/bash
# n-gram table speed/memory check (2026-12-06): IQ4_NL vs Q5_1 table via --ple, served trunk, ABBA, fresh server per arm,
# q4_0 KV at 16k. Per arm: a ~4k-token prefill + 128 decoded tokens (ignore_eos), then a 128-token decode at short ctx.
# Logs prompt/decode t/s, min memory level and max wired.
set -u
R=~/Git/qwen4-35b-a3b-metal/bench/results/2026-12-06-kl-table; L=$R/speed.md
BIN=~/Git/qwen4-35b-a3b-metal/llama.cpp/build/bin/llama-server
M=~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
IQ4=~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
Q51=$1
CORPUS=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt
log(){ echo "$*" | tee -a "$L"; }
log "# table speed $(date '+%F %T'), level $(sysctl -n kern.memorystatus_level), swap $(sysctl -n vm.swapusage | awk '{print $6}')"
i=0
for arm in iq4nl q51 q51 iq4nl; do
  i=$((i+1)); [ $arm = q51 ] && P=$Q51 || P=$IQ4
  "$BIN" -m "$M" --ple "$P" -ngl 99 -c 16384 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
      --host 127.0.0.1 --port 8080 > "$R/speed-$i-$arm.server.log" 2>&1 &
  SP=$!
  ok=0; for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { log "- $i $arm: SERVER FAILED"; tail -5 "$R/speed-$i-$arm.server.log" | tee -a "$L"; continue; }
  ( while :; do echo "$(sysctl -n kern.memorystatus_level) $(vm_stat | awk '/wired down/{printf "%.2f", $4*16384/2^30}')"; sleep 2; done ) > "$R/speed-$i.mem" & MP=$!
  r=$(python3 - "$CORPUS" <<'EOF'
import json, sys, urllib.request
def post(path, body):
    req = urllib.request.Request("http://localhost:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
toks = post("/tokenize", {"content": open(sys.argv[1]).read()})["tokens"]
a = post("/completion", {"prompt": toks[:4096], "n_predict": 128, "cache_prompt": False, "ignore_eos": True, "temperature": 0})["timings"]
b = post("/completion", {"prompt": toks[5000:5064], "n_predict": 128, "cache_prompt": False, "ignore_eos": True, "temperature": 0})["timings"]
print(f"pp4096 {a['prompt_per_second']:.1f} t/s, tg@4k {a['predicted_per_second']:.2f} t/s, tg@64 {b['predicted_per_second']:.2f} t/s")
EOF
)
  kill $MP; wait $MP 2>/dev/null
  log "- $i $arm: $r ($(awk 'NR==1||$1<l{l=$1} $2>w{w=$2} END{printf "min level %s, max wired %s GiB", l, w}' "$R/speed-$i.mem"))"
  kill $SP; wait $SP 2>/dev/null; sleep 60
done
log "DONE $(date '+%T')"
