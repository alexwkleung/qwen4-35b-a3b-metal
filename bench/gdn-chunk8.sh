#!/bin/bash
# Chunked Gated DeltaNet prefill (2026-12-11, after MLX PR #4020): GGML_METAL_GDN_CHUNK8=1 vs the 8-lane kernel (=0), same binary.
# Patch 0030 (default on); the off arm is GGML_METAL_GDN_CHUNK8=0. LLAMA_DIR = another build. STEPS:
#   kl  on vs off, wiki + code, 6 x 2048 at ub 256 (each call 256 tokens, so the kernel runs), with an off-vs-off control
#   q8  on vs the Q8_0 CPU reference (kl-weights.sh method; served build: wiki 0.2088, code 0.1322)
#   ab  one NTOK-token prefill per server, served config, IDLE s idle before each, ARMS order (gdn-lanes8-ab.sh method)
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LLAMA_DIR:-$HERE/llama.cpp}/build/bin"
R=${R:-$HERE/bench/results/2026-12-11-gdn-chunk8}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B
M=$D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf
PLE=$D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
G=/Volumes/SanDisk/llm-models/gguf/Qwen4-35B-A3B/kld; K=$G/tmp; mkdir -p "$K"
export LLAMA_HEAD_EXACT=$D/head/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
corpus() { case $1 in wiki) echo "$G/wiki.test.raw" ;; code) echo "$G/corpus-code.txt" ;; esac; }
guard() { local l; l=$(sysctl -n kern.memorystatus_level); echo "[$(date +%T)] level=$l" >> "$R/log.md"
          [ "$l" -ge 25 ] || { echo "memory level $l < 25" | tee -a "$R/log.md"; exit 1; }; }
summ() { grep -E 'Mean    KLD|Median  KLD|99.0%   KLD|Maximum KLD|Same top p' "$1" | tee -a "$R/log.md"; }
ppl() { local t=$1 c8=$2 c=$3; shift 3; guard; sleep 30
        GGML_METAL_GDN_CHUNK8=$c8 "$BIN/llama-perplexity" -m "$M" --ple "$PLE" -f "$(corpus $c)" -ngl 99 -fa on "$@" > "$R/$t.log" 2>&1
        echo "== $t ($c, chunk8=$c8)" | tee -a "$R/log.md"; summ "$R/$t.log"; }
shasum -a 256 "$BIN/llama-perplexity" "$BIN/llama-server" | tee -a "$R/log.md"
for step in ${STEPS:-kl q8 ab}; do case $step in
kl)
  for c in wiki code; do
    ppl kl-base-$c 0 $c -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/c8-$c.kld"
    ppl kl-on-$c   1 $c -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/c8-$c.kld" --kl-divergence
    ppl kl-ctrl-$c 0 $c -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$K/c8-$c.kld" --kl-divergence
    rm -f "$K/c8-$c.kld"
  done ;;
q8)
  for c in wiki code; do
    ppl q8-on-$c 1 $c -c 2048 --chunks 6 -b 512 -ub 256 --kl-divergence-base "$G/q8ref-q51-$c.kld" --kl-divergence
  done ;;
ab)
  cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp "$HERE"/llama.cpp/tools/server/*.cpp > "$R/corpus.txt"
  for arm in ${ARMS:-new old old new new old old new}; do
    [ $arm = old ] && c8=0 || c8=1
    guard
    GGML_METAL_GDN_CHUNK8=$c8 "$BIN/llama-server" -m "$M" --ple "$PLE" -ngl 99 -c 65536 -fa on -ub 1024 \
      -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8085 > "$R/server-$arm.log" 2>&1 &
    SP=$!
    for _ in $(seq 300); do curl -sf localhost:8085/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
    sleep ${IDLE:-90}
    python3 - "$R" $arm "${NTOK:-16384}" <<'PY' | tee -a "$R/log.md"
import json, sys, urllib.request
R, arm = sys.argv[1:3]
def post(u, b):
    r = urllib.request.Request("http://127.0.0.1:8085" + u, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
toks = post("/tokenize", {"content": open(f"{R}/corpus.txt").read()[:200000]})["tokens"][:int(sys.argv[3])]
t = post("/completion", {"prompt": toks, "n_predict": 16, "cache_prompt": False})["timings"]
print(f"- {arm}: {t['prompt_n']} tok, {t['prompt_ms']/1000:.1f} s, {t['prompt_per_second']:.1f} t/s prefill; decode {t['predicted_per_second']:.1f} t/s", flush=True)
PY
    kill $SP; wait $SP 2>/dev/null
  done ;;
esac; done
echo DONE | tee -a "$R/log.md"
