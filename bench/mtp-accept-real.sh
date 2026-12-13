#!/bin/bash
# MTP n_max 1 (probabilistic, draft KV q4_0) acceptance on real reika sessions (2026-12-12), served sampler, 32k ctx
# (64k tripped the memory watchdog on 12-09). One arm: only the accept rate is wanted, not t/s. Numbers only.
# usage: SESSIONS="a.jsonl b.jsonl" [M=trunk.gguf] [MTP_N=1] [CTX=32768] bench/mtp-accept-real.sh
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/$(date +%F)-mtp-accept-real}; mkdir -p "$R"; rm -f "$R/ready" "$R/minlevel"
BIN=$HERE/llama.cpp/build/bin/llama-server
D=~/llm-models/gguf/Qwen4-35B-A3B/head
M=${M:-$D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-mtp1207-00001-of-00002.gguf}   # M= another grafted trunk (A/B of MTP heads)
PLE=~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
PORT=${PORT:-8085}; MINLEVEL=${MINLEVEL:-4}; LOADLEVEL=${LOADLEVEL:-2}   # load reads the GGUFs through the page cache: a transient dip
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5
export LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=8 GGML_METAL_FA_SPARSE_MMA=1
for f in "$BIN" "$M" "$PLE" "$LLAMA_HEAD_EXACT"; do [ -e "$f" ] || { echo "missing $f" >&2; exit 1; }; done
pgrep -x llama-server >/dev/null && { echo "another llama-server is running" >&2; exit 1; }
echo "# $(date '+%F %T') M=$(basename "$M") MTP_N=${MTP_N:-1} CTX=${CTX:-32768} level $(sysctl -n kern.memorystatus_level) $(git -C "$HERE/llama.cpp" log --oneline -1)" > "$R/log.md"
"$BIN" -m "$M" --ple "$PLE" -ngl 99 -c ${CTX:-32768} -fa on -ub 1024 -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 \
    --spec-type draft-mtp --spec-draft-n-max ${MTP_N:-1} --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0 \
    --host 127.0.0.1 --port "$PORT" > "$R/server.log" 2>&1 &
SP=$!
( minl=100; while kill -0 $SP 2>/dev/null; do l=$(sysctl -n kern.memorystatus_level); th=$LOADLEVEL; [ -e "$R/ready" ] && th=$MINLEVEL
  [ -e "$R/ready" ] && [ "$l" -lt "$minl" ] && { minl=$l; echo $minl > "$R/minlevel"; }
  [ "$l" -lt "$th" ] && { echo "WATCHDOG: level $l < $th, killing" >> "$R/server.log"; kill $SP; }; sleep 1; done ) &
WD=$!
for _ in $(seq 300); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
touch "$R/ready"; echo "ready: wired $(vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); printf "%.2f", $4*16384/2^30}') GiB, level $(sysctl -n kern.memorystatus_level)" >> "$R/log.md"
python3 "$HERE/bench/mtp-accept-real.py" $PORT "$R/turns.tsv" $SESSIONS
echo "min level $(cat "$R/minlevel" 2>/dev/null)" >> "$R/log.md"
grep -E "draft acceptance|accepted per pos|statistics" "$R/server.log" | sed -E 's/^.*(draft|accept|statist)/\1/' | tail -40 > "$R/accept-lines.txt"
kill $SP; wait $SP 2>/dev/null; kill $WD 2>/dev/null
echo DONE
