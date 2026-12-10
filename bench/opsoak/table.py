#!/usr/bin/env python3
"""table.py <soak.tsv> [cool_end=121] [hot_from=285] [hot_to=411]: median ms per token cool vs hot, per matmul group."""
import sys, statistics as st
L = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])][1:]
ce, hf, ht = (float(x) for x in (sys.argv[2:5] + ["121", "285", "411"][len(sys.argv[2:5]):]))
H = L[0][1:]; rows = [(float(r[0]), list(map(float, r[1:]))) for r in L[1:] if r[0].strip() != "MB"]; mb = list(map(float, next(r for r in L if r[0].strip() == "MB")[1:]))
out = []
for i, h in enumerate(H):
    c = st.median(r[i] for t, r in rows if t <= ce); x = st.median(r[i] for t, r in rows if hf <= t <= ht); out.append((h, c, x, mb[i]))
tot = [o for o in out if not o[0].startswith("CTL")]
print("| group | MB/token | cool ms | hot ms | added ms | slowdown | GB/s cool -> hot |\n|---|---|---|---|---|---|---|")
for h, c, x, m in sorted(tot, key=lambda o: o[1] - o[2]) + [o for o in out if o not in tot]:
    print(f"| {h} | {m:.0f} | {c:.2f} | {x:.2f} | {x-c:+.2f} | {x/c:.2f}x | " + ("in cache |" if "alu" in h else f"{m/c:.0f} -> {m/x:.0f} |"))
C, X = sum(o[1] for o in tot), sum(o[2] for o in tot); print(f"| **all matmuls** | {sum(o[3] for o in tot):.0f} | {C:.1f} | {X:.1f} | {X-C:+.1f} | {X/C:.2f}x | |")
