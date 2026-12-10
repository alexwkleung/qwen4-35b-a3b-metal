#!/bin/bash
# Slot swap through a real launcher: swap-launcher.sh <launcher> [args]. 12k conversation -> unrelated request -> conversation again; then a normal stop must leave no files.
set -u; export PORT=8085; D="$(getconf DARWIN_USER_TEMP_DIR)qwen4-slot-swap"; LOG=$(mktemp)
"$@" > "$LOG" 2>&1 & P=$!; for _ in $(seq 300); do curl -sf localhost:8085/health >/dev/null && break; kill -0 $P 2>/dev/null || { cat "$LOG"; exit 1; }; sleep 1; done
python3 - "$(cd "$(dirname "$0")/.." && pwd)/llama.cpp/src/llama-model.cpp" <<'P'
import json, sys, urllib.request
s = open(sys.argv[1]).read()
def ask(n, m):
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps({"messages": m, "max_tokens": 8}).encode(), {"Content-Type": "application/json"}), timeout=900))["timings"]; print(n, "cache_n", d["cache_n"], "prompt_n", d["prompt_n"], flush=True)
m = [{"role": "system", "content": "Agent."}, {"role": "user", "content": s[:40000]}]; ask("main", m); ask("side", [{"role": "system", "content": "Subagent."}, {"role": "user", "content": s[50000:56000]}])
ask("main again", m + [{"role": "assistant", "content": "Ok."}, {"role": "user", "content": "Continue."}])
P
grep "slot swap" "$LOG" | sed 's/^.*slot swap/slot swap/'; ls -ld "$D"; kill $P; wait $P 2>/dev/null; echo "files after a normal stop: $(ls "$D" | wc -l | tr -d ' ')"; rm -f "$LOG"
