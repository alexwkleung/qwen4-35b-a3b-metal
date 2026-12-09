#!/bin/bash
# Noise floor for ckpt-q8.sh (2026-12-08): fresh prefills of the same 10 points at ub 512 (served: 1024), scored by
# kl-compare.py against the ub-1024 fresh logprobs. Any rounding change on this arch lands at a floor set by QSA's
# discrete top-k; re-encoded checkpoint states are judged against this floor, not against 0.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
B=$HERE/bench/results/2026-12-08-ckpt-q8; R=$B/floor-ub512; mkdir -p "$R"
SS=$(ls -S ~/.config/reika/history/projects/reika-af8f7554/2026-12-0[5-9]*.jsonl | head -5 | paste -sd, -)
D=~/llm-models/gguf/Qwen4-35B-A3B/head
LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 \
LLAMA_CKPT_ALL_MSGS=1 LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=1024 LLAMA_ARG_CTX_CHECKPOINTS=4 GGML_METAL_FA_SPARSE_MMA=1 \
"$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
  --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 512 \
  -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --jinja --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
SP=$!
for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
ONLY_FRESH=1 python3 "$HERE/bench/ckpt-q8-kl.py" "$SS" "$R/kl.json" 2
kill $SP; wait $SP 2>/dev/null
python3 "$HERE/bench/kl-compare.py" $B/kl-f32/kl.json $B/floor-ub512/kl.json $B/kl-q8_0/kl.json $B/kl-f16/kl.json | tee $B/kl-compare-floor.txt
echo ALLDONE
