#!/bin/bash
# Hot Q2_K head A/B inside the op mix (2026-12-09): 5 min soak, then old/new kernel alternated (same binary, GGML_METAL_PREP), 60 s each, no cooling.
cd "$(dirname "$0")"; M=~/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf; R=../results/2026-12-09-q2k/ophot; mkdir -p $R
export GGML_METAL_CONCURRENCY_DISABLE=1
pgrep -x llama-server >/dev/null && { echo "a llama-server is running" >&2; exit 1; }
GGML_METAL_PREP=Q2K_INT_DECODE=1 ./opsoak-q2k $M 300 12 15 2>/dev/null > $R/0-soak.tsv
i=0; for a in old new new old old new new old old new new old; do i=$((i+1)); [ $a = old ] && p=Q2K_INT_DECODE=1 || p=Q2K_NEW=1
  GGML_METAL_PREP=$p ./opsoak-q2k $M 60 12 10 2>/dev/null > $R/$i-$a.tsv; done
python3 - $R <<'PY'
import glob, os, statistics as st, sys
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*-[on]*.tsv"), key=lambda f: int(os.path.basename(f).split("-")[0])):
    L = [l.rstrip("\n").split("\t") for l in open(f)][1:]; H = L[0][1:]; w = [list(map(float, r[1:])) for r in L[1:] if r[0].strip() != "MB" and float(r[0]) > 25]
    m = {h: st.median(r[i] for r in w) for i, h in enumerate(H)}; head = m["head q2_K"]; rest = sum(v for h, v in m.items() if not h.startswith("CTL") and h != "head q2_K")
    a = os.path.basename(f).split("-")[1][:3]; rows.append((a, head, rest)); print(f"{os.path.basename(f)[:-4]:8s} head {head:.2f}  other matmuls {rest:.2f}  total {head+rest:.2f}  alu {m['CTL alu']:.3f}  mem {m['CTL mem f32']:.3f}")
for a in ("old", "new"): print(a, "median head %.2f other %.2f total %.2f" % tuple(st.median(x) for x in ([r[1] for r in rows if r[0] == a], [r[2] for r in rows if r[0] == a], [r[1] + r[2] for r in rows if r[0] == a])))
PY
