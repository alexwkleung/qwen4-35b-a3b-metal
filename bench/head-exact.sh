#!/bin/bash
# Two-stage head exactness check (2026-12-06): the same prompts, greedy, 128 tokens each, through
#   base     the served trunk (Q5_K head)
#   twostage the hq2k trunk (Q2_K head) + LLAMA_HEAD_EXACT=<Q5_K head file>, N=$HEAD_N
# base again (the control: how far the SAME build drifts between two runs), and the Q2_K head alone
# (cheaponly: no re-score -- must differ, or the check proves nothing). Per generated token it compares the
# top-20 token sets and each top-20 token's logprob gap to the top-1 (normalisation-free, so the cheap tail does not
# enter). Output: bench/results/<date>-head-exact/. Not a speed test; any machine state is fine.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="${OUT:-$HERE/bench/results/$(date +%F)-head-exact}"; mkdir -p "$R"
BIN="$HERE/llama.cpp/build/bin/llama-server"; D="$HOME/llm-models/gguf/Qwen4-35B-A3B"
BASE="$D/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-00001-of-00002.gguf"
CHEAP="$D/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf"
EXACT="$D/head/Qwen4-35B-A3B-head-Q5_K.gguf"; PLE="$D/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file"
HEAD_N="${HEAD_N:-256}"
run() {  # $1 tag, $2 gguf, rest: env
  local tag=$1 g=$2; shift 2
  env "$@" "$BIN" -m "$g" --ple "$PLE" -ngl 99 -c 16384 -fa on -ub 512 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
    --host 127.0.0.1 --port 8080 > "$R/$tag.server.log" 2>&1 &
  local sp=$!
  for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
  python3 "$HERE/bench/head-exact.py" gen "$R/$tag.json"
  kill $sp; wait $sp 2>/dev/null; sleep 5
}
run base1 "$BASE"
run twostage "$CHEAP" LLAMA_HEAD_EXACT="$EXACT" LLAMA_HEAD_N="$HEAD_N" LLAMA_HEAD_STATS=1
run base2 "$BASE"
run cheaponly "$CHEAP"
python3 "$HERE/bench/head-exact.py" cmp "$R/base1.json" "$R/base2.json" | tee "$R/control.txt"
python3 "$HERE/bench/head-exact.py" cmp "$R/base1.json" "$R/twostage.json" | tee "$R/twostage.txt"
python3 "$HERE/bench/head-exact.py" cmp "$R/base1.json" "$R/cheaponly.json" | tee "$R/cheaponly.txt"
grep 'two-stage head' "$R/twostage.server.log" | tail -2 | tee -a "$R/twostage.txt"
