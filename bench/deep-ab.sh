#!/bin/bash
# Prefill and decode at depth, served config (64k, ub 1024, q4_0 KV), prebuilt servers $W/server-<arm> (2026-12-09).
# Each run: fresh server, COOL s idle, N-token prefill from empty, COOL2 s idle, then 256 greedy tokens on the cached prompt with top-5 logprobs.
# Prints the largest logprob difference of every run against the first one: 0 = bit-identical logits along the whole text.
# ARMS order, N, COOL, COOL2, R. Refuses identical binaries, another llama-server, low memory.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; W=${W:-$HOME/Git/llama.cpp-q4ovl/arms}; PORT=8085; N=${N:-60000}; COOL=${COOL:-120}; COOL2=${COOL2:-90}
ARMS=${ARMS:-kd idx idx kd}; R=${R:-$HERE/bench/results/$(date +%F)-deep-$N}; mkdir -p "$R"
CORPUS=${CORPUS:-$HERE/bench/results/2026-12-09-ub2048/corpus.txt}; H=~/llm-models/gguf/Qwen4-35B-A3B/head
export GGML_METAL_FA_SPARSE_MMA=1 LLAMA_HEAD_EXACT=$H/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
u=$(printf '%s\n' $ARMS | sort -u); [ "$(echo "$u" | wc -l)" -eq "$(for a in $u; do shasum < "$W/server-$a"; done | sort -u | wc -l)" ] || { echo "arms share a binary" >&2; exit 1; }
echo "# N=$N $(date '+%F %T') swap $(sysctl -n vm.swapusage | awk '{print $6}')" | tee -a "$R/log.md"
i=0; for a in $ARMS; do i=$((i+1))
  for _ in $(seq 60); do [ "$(sysctl -n kern.memorystatus_level)" -ge 40 ] && break; sleep 1; done
  [ "$(sysctl -n kern.memorystatus_level)" -ge 40 ] || { echo "memory level low before load" >&2; exit 1; }
  "$W/server-$a" -m $H/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file \
    -ngl 99 -c 65536 -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port $PORT > "$R/$i-$a.server.log" 2>&1 &
  SP=$!; for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  sleep "$COOL"
  python3 - $i-$a $PORT $N "$COOL2" "$CORPUS" "$R" "$HERE/tools/thermal-state" <<'PY' | tee -a "$R/log.md"
import glob, json, subprocess, sys, time, urllib.request
tag, port, n, cool2, corpus, R, TH = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), *sys.argv[5:8]
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{p}", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
tok = post("/tokenize", {"content": open(corpus, errors="ignore").read()})["tokens"]
if len(tok) < n: tok = tok * (n // len(tok) + 1)
tok = tok[:n]; th0 = sh(TH)
p = post("/completion", {"prompt": tok, "n_predict": 1, "temperature": 0, "cache_prompt": True})["timings"]; th1 = sh(TH)
time.sleep(cool2)
d = post("/completion", {"prompt": tok, "n_predict": 256, "temperature": 0, "ignore_eos": True, "cache_prompt": True, "n_probs": 5}); t = d["timings"]
lp = [[[x["id"], x["logprob"]] for x in c["top_logprobs"]] for c in d["completion_probabilities"]]
json.dump(lp, open(f"{R}/{tag}.json", "w"))
ref = json.load(open(sorted(glob.glob(f"{R}/1-*.json"))[0]))
same = sum(a[0][0] == b[0][0] for a, b in zip(lp, ref)); ids = all([x[0] for x in a] == [x[0] for x in b] for a, b in zip(lp, ref))
diff = max(abs(x[1] - y[1]) for a, b in zip(lp, ref) for x, y in zip(a, b)) if ids else "top-5 differ"
print(f"- {tag}: prefill {p['prompt_n']} tok {p['prompt_per_second']:.1f} t/s ({p['prompt_ms']/1000:.1f} s), thermal {th0}->{th1}; decode {t['predicted_ms']/t['predicted_n']:.2f} ms/token (re-processed {t['prompt_n']}); vs run 1: {same}/{len(lp)} tokens, max |dlogprob| {diff}; level {sh('sysctl','-n','kern.memorystatus_level')}", flush=True)
PY
  kill $SP; wait $SP 2>/dev/null
done
echo "DONE $(date '+%T')" | tee -a "$R/log.md"
