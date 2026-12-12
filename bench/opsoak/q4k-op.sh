#!/bin/bash
# Q4_K subnormal decode (2026-12-11, ~/Git/llama.cpp-q4kd) inside the op mix: same binary, old kernel = GGML_METAL_PREP=Q4K_INT_DECODE=1.
# cool: 4 arms x 45 s, 60 s idle before each; hot: 5 min soak, then 12 arms x 60 s alternated, no cooling (as q2k-hot.sh).
cd "$(dirname "$0")"; M=~/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf; R=../results/2026-12-11-q4kd/op; mkdir -p $R
export GGML_METAL_CONCURRENCY_DISABLE=1
pgrep -x llama-server >/dev/null && { echo "a llama-server is running" >&2; exit 1; }
p() { [ $1 = old ] && echo Q4K_INT_DECODE=1 || echo Q4K_NEW=1; }
i=0; for a in old new new old; do i=$((i+1)); sleep 60; GGML_METAL_PREP=$(p $a) ./opsoak-q4kd $M 45 12 5 2>/dev/null > $R/c$i-$a.tsv; done
GGML_METAL_PREP=$(p old) ./opsoak-q4kd $M 300 12 15 2>/dev/null > $R/h0-soak.tsv
i=0; for a in old new new old old new new old old new new old; do i=$((i+1)); GGML_METAL_PREP=$(p $a) ./opsoak-q4kd $M 60 12 10 2>/dev/null > $R/h$i-$a.tsv; done
python3 - $R <<'PY'
import glob, os, statistics as st, sys
Q = ("qkv_gate q4_K", "hc_up q4_K")
for ph in ("c", "h"):
    rows = []
    for f in sorted(glob.glob(f"{sys.argv[1]}/{ph}[0-9]*-[on]*.tsv"), key=lambda f: int(os.path.basename(f).split("-")[0][1:])):
        L = [l.rstrip("\n").split("\t") for l in open(f)][1:]; H = L[0][1:]; w = [list(map(float, r[1:])) for r in L[1:] if r[0].strip() != "MB" and float(r[0]) > 15]
        m = {h: st.median(r[i] for r in w) for i, h in enumerate(H)}; q = sum(m[h] for h in Q); rest = sum(v for h, v in m.items() if not h.startswith("CTL") and h not in Q)
        a = os.path.basename(f).split("-")[1][:3]; rows.append((a, q, rest)); print(f"{os.path.basename(f)[:-4]:8s} q4_K {q:.2f}  other {rest:.2f}  total {q+rest:.2f}  alu {m['CTL alu']:.3f}")
    d = [(rows[i+1][1] - rows[i][1]) * (1 if rows[i][0] == "old" else -1) for i in range(0, len(rows) - 1, 2)]
    t = [((rows[i+1][1] + rows[i+1][2]) - (rows[i][1] + rows[i][2])) * (1 if rows[i][0] == "old" else -1) for i in range(0, len(rows) - 1, 2)]
    print(f"{'cool' if ph == 'c' else 'hot'}: new - old q4_K {st.mean(d):+.3f} ms (pairs {[round(x, 2) for x in d]}), total {st.mean(t):+.3f}")
PY
