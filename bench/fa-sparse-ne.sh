#!/bin/bash
# Sparse FA vec kernel NE (2026-12-11): GGML_METAL_FA_SPARSE_NE unset (= the device's tuned NE, 4 on Apple8 for
# q4_0 dk/dv 256) vs =0 (the old baseline NE 1). Same binary, env only.
#   bench/fa-sparse-ne.sh kl     output: llama-perplexity at -c 8192 -ub 16 (every token through the small-batch
#                                sparse vec kernel at 4-8k depth; -ub 256 would take the sparse_mma path and -c 2048
#                                never engages QSA). Base = old; arms = new and old again (control).
#   bench/fa-sparse-ne.sh speed  decode at 16k depth through llama-server, served config, ARMS (default
#                                new old old new new old old new), IDLE s idle before each decode (default 90).
# LLAMA_DIR = build to test: ./llama.cpp + bench/fa-sparse-ne.diff (the served build lacks the env switch).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
R=${R:-$HERE/bench/results/2026-12-11-fa-sparse-ne}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B
M=$D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=$D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
K=${KLTMP:-/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld/tmp}; mkdir -p "$K"
arm_env() { if [ "$1" = old ]; then export GGML_METAL_FA_SPARSE_NE=0; else unset GGML_METAL_FA_SPARSE_NE; fi; }
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l" | tee -a "$R/log.md"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" | tee -a "$R/log.md"; exit 1; }; }
shasum -a 256 "$BIN/llama-server" "$BIN/llama-perplexity" | tee -a "$R/log.md"
case "${1:-}" in
kl)
  for c in code wiki; do
    G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld; f=$G/corpus-code.txt; [ $c = wiki ] && f=$G/wiki.test.raw
    run() { # $1 arm, $2 tag, rest = kl args
      local a=$1 t=$2; shift 2; arm_env $a; guard; sleep 30
      "$BIN/llama-perplexity" -m "$M" --ple "$PLE" -f "$f" -c 8192 --chunks 2 -b 16 -ub 16 -ngl 99 -fa on \
        -ctk q4_0 -ctv q4_0 "$@" > "$R/ppl-$c-$t.log" 2>&1
      echo "== $c $t" | tee -a "$R/log.md"
      grep -E 'Final estimate|Mean    KLD|Median  KLD|Maximum KLD|99.9%   KLD|Same top p' "$R/ppl-$c-$t.log" | tee -a "$R/log.md"; }
    run old base --kl-divergence-base "$K/ne-old-$c.kld"
    run new new  --kl-divergence-base "$K/ne-old-$c.kld" --kl-divergence
    run old ctrl --kl-divergence-base "$K/ne-old-$c.kld" --kl-divergence
    rm -f "$K/ne-old-$c.kld"
  done ;;
speed)
  cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp > "$R/corpus.txt"
  export LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
  for arm in ${ARMS:-new old old new new old old new}; do
    arm_env $arm; guard
    "$BIN/llama-server" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 \
      --host 127.0.0.1 --port 8080 > "$R/server-$arm.log" 2>&1 &
    SP=$!
    for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
    python3 - "$R" $arm "${NTOK:-16384}" "${IDLE:-90}" "$HERE/tools/thermal-state.swift" <<'PY' | tee -a "$R/log.md"
import json, sys, time, subprocess, urllib.request
R, arm, ntok, idle, th = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:200000]})["tokens"][:ntok]
r = post("/completion", {"prompt": toks, "n_predict": 1, "cache_prompt": True, "return_tokens": True})
p = r["timings"]; seq = toks + r["tokens"]
time.sleep(idle)
t0 = subprocess.run(["swift", th], capture_output=True, text=True).stdout.strip() or "?"
# a pure 8-token append (small-batch sparse vec path), then decode from it; both extend the cache exactly
seq = seq + toks[100:108]
r = post("/completion", {"prompt": seq, "n_predict": 1, "cache_prompt": True, "return_tokens": True})
a = r["timings"]; seq = seq + r["tokens"]
d = post("/completion", {"prompt": seq, "n_predict": 256, "ignore_eos": True, "temperature": 1.0, "seed": 1, "cache_prompt": True})["timings"]
print(f"- {arm}: prefill {p['prompt_per_second']:.1f} t/s; decode {d['predicted_n']} tok {d['predicted_per_second']:.2f} t/s "
      f"({d['predicted_ms']/d['predicted_n']:.2f} ms/tok); 8-tok append {a['prompt_n']} tok {a['prompt_ms']:.1f} ms; thermal {t0}", flush=True)
PY
    kill $SP; wait $SP 2>/dev/null
  done ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac
echo DONE | tee -a "$R/log.md"
