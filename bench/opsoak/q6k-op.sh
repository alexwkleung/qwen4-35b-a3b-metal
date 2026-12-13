#!/bin/bash
# Q6_K mat-vec decode variants (2026-12-12, ~/Git/llama.cpp-q6kd) inside the op mix, one binary:
# GGML_METAL_PREP=Q6K_DECODE=0 stock integer path | 1 subnormal + per-group sum(y) bias | 2 exact half (1024+v)-1056.
# cool: 6 arms x 45 s (0 1 2 2 1 0), 60 s idle before each; hot: 5 min soak, then 12 arms x 60 s (ABC-CBA x2), no cooling.
cd "$(dirname "$0")"; M=~/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf; R=../results/2026-12-12-q6kd/op; mkdir -p $R
export GGML_METAL_CONCURRENCY_DISABLE=1
pgrep -x llama-server >/dev/null && { echo "a llama-server is running" >&2; exit 1; }
i=0; for a in 0 1 2 2 1 0; do i=$((i+1)); sleep 60; GGML_METAL_PREP=Q6K_DECODE=$a ./opsoak-q6kd $M 45 12 5 2>/dev/null > $R/c$i-v$a.tsv; done
GGML_METAL_PREP=Q6K_DECODE=0 ./opsoak-q6kd $M 300 12 15 2>/dev/null > $R/h0-soak.tsv
i=0; for a in 0 1 2 2 1 0 0 1 2 2 1 0; do i=$((i+1)); GGML_METAL_PREP=Q6K_DECODE=$a ./opsoak-q6kd $M 60 12 10 2>/dev/null > $R/h$i-v$a.tsv; done
python3 - $R <<'PY'
import glob, os, statistics as st, sys
Q = ("ssm_out q6_K", "attn_q q6_K", "attn_out q6_K")
for ph in ("c", "h"):
    by = {}
    for f in sorted(glob.glob(f"{sys.argv[1]}/{ph}[0-9]*-v*.tsv"), key=lambda f: int(os.path.basename(f).split("-")[0][1:])):
        L = [l.rstrip("\n").split("\t") for l in open(f)][1:]; H = L[0][1:]; w = [list(map(float, r[1:])) for r in L[1:] if r[0].strip() != "MB" and float(r[0]) > 15]
        m = {h: st.median(r[i] for r in w) for i, h in enumerate(H)}; q = sum(m[h] for h in Q); rest = sum(v for h, v in m.items() if not h.startswith("CTL") and h not in Q)
        a = os.path.basename(f)[:-4].split("-")[1]; by.setdefault(a, []).append((q, rest))
        print(f"{os.path.basename(f)[:-4]:8s} q6_K {q:.3f}  other {rest:.2f}  total {q+rest:.2f}  alu {m['CTL alu']:.3f}")
    b = by["v0"]
    for a in sorted(by):
        x = by[a]; print(f"{'cool' if ph == 'c' else 'hot'} {a}: q6_K {st.mean(t[0] for t in x):.3f} ms ({st.mean(t[0] for t in x) - st.mean(t[0] for t in b):+.3f} vs v0), total {st.mean(sum(t) for t in x):.2f} ({st.mean(sum(t) for t in x) - st.mean(sum(t) for t in b):+.3f})")
PY
