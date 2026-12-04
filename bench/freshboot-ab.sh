#!/bin/bash
# Fresh-boot A/B for Qwen4-35B-A3B (2026-12-04). Three parts, logged to $R:
#   C  decode, base vs oq4k output head:   llama-bench tg64 @ d0, ABBA, 60 s cooldowns
#   A  prefill at depth, vec vs sparse_mma: llama-bench pp1024 + tg32 @ d32768, ABBA, 180 s cooldowns
#      (wall clock of each arm ~= the 0 -> 32k fill, so it doubles as a long-prefill measurement)
#   B  end to end at the served config (serve-qwen4.sh 65536 512, q4_0 KV), one ~60k-token prompt
#      + 128 decoded tokens per arm, base then famma, 300 s cooldown; memory level / wired / swap every 5 s
set -u
R=~/Git/qwen4-35b-a3b-metal/bench/results/2026-12-04-freshboot; mkdir -p "$R"
BIN=~/Git/qwen4-35b-a3b-metal/llama.cpp/build/bin
G=~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS
M=$G/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf
MO=$G/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-oq4k-00001-of-00002.gguf
CORPUS=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/corpus-code.txt
L=$R/log.md
log(){ echo "$*" | tee -a "$L"; }

mem_start(){ ( while :; do
    echo "$(date +%s) $(sysctl -n kern.memorystatus_level) $(vm_stat | awk '/wired down/{printf "%.2f", $4*16384/2^30}') $(sysctl -n vm.swapusage | awk '{print $6}')"
    sleep 5; done ) > "$1" & MP=$!; }
mem_stop(){ kill $MP 2>/dev/null; wait $MP 2>/dev/null; awk 'NR==1||$2<l{l=$2} $3>w{w=$3} {s=$4} END{printf "min level %s, max wired %s GiB, swap at end %s", l, w, s}' "$1"; }

log "# fresh-boot A/B $(date '+%F %T'), uptime: $(uptime | sed 's/^ *//')"

log ""; log "## C: tg64 @ d0, base vs oq4k (ABBA)"
i=0
for arm in base oq4k oq4k base; do
    i=$((i+1)); [ $arm = base ] && f=$M || f=$MO
    mem_start "$R/C$i-$arm.mem"
    r=$("$BIN/llama-bench" -m "$f" -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 0 -n 64 -r 3 -o md 2>/dev/null | grep tg64 | awk -F'|' '{print $(NF-1)}')
    log "- C$i $arm: tg64 $r ($(mem_stop "$R/C$i-$arm.mem"))"
    sleep 60
done

log ""; log "## A: pp1024 / tg32 @ d32768, vec vs sparse_mma (ABBA)"
i=0
for e in 0 1 1 0; do
    i=$((i+1)); [ $e = 0 ] && arm=vec || arm=mma
    mem_start "$R/A$i-$arm.mem"; t0=$(date +%s)
    r=$(GGML_METAL_FA_SPARSE_MMA=$e "$BIN/llama-bench" -m "$M" -ngl 99 -fa 1 -ub 512 -ctk q4_0 -ctv q4_0 -p 1024 -n 32 -d 32768 -r 1 -o md 2>/dev/null | grep -E "pp1024|tg32" | awk -F'|' '{printf "%s%s ", $(NF-2), $(NF-1)}')
    log "- A$i $arm: $r| wall $(( $(date +%s) - t0 )) s ($(mem_stop "$R/A$i-$arm.mem"))"
    sleep 180
done

log ""; log "## B: end to end, serve-qwen4.sh 65536 512 (q4_0 KV), ~60k-token prompt + 128 tokens"
for arm in base famma; do
    [ $arm = famma ] && fm=1 || fm=0
    LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 KVQ=q4_0 FA_MMA=$fm \
        /Volumes/SanDisk/llm-models/serve-qwen4.sh 65536 512 > "$R/B-$arm.server.log" 2>&1 &
    SP=$!
    for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
    mem_start "$R/B-$arm.mem"
    r=$(python3 - "$CORPUS" "$R/B-$arm.json" <<'EOF'
import json, sys, time, urllib.request
def post(path, body, timeout=3600):
    req = urllib.request.Request("http://localhost:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
toks = post("/tokenize", {"content": open(sys.argv[1]).read()})["tokens"][:60000]
t0 = time.time()
r = post("/completion", {"prompt": toks, "n_predict": 128, "cache_prompt": False, "ignore_eos": True})
t = r["timings"]; json.dump(t, open(sys.argv[2], "w"), indent=1)
print(f"prompt {t['prompt_n']} tok in {t['prompt_ms']/1000:.1f} s = {t['prompt_per_second']:.1f} t/s | "
      f"decode {t['predicted_n']} tok at {t['predicted_per_second']:.2f} t/s | wall {time.time()-t0:.0f} s")
EOF
)
    log "- B $arm: $r ($(mem_stop "$R/B-$arm.mem"))"
    kill $SP; pkill -f "llama-server.*--port 8080"; sleep 5
    [ $arm = base ] && sleep 300
done
log ""; log "DONE $(date '+%T')"
