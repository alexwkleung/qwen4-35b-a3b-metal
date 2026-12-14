#!/usr/bin/env python3
"""lpm-table.py <results dir>: per lpm-soak arm, fresh (requests ending before 150 s) and plateau (starting at >= 285 s) decode ms/token."""
import glob, os, re, statistics as st, sys
pat = re.compile(r"- soak t=(\d+)s: ([\d.]+) ms/token .*thermal (\S+), level (\d+)")
print("| arm | LPM | requests | fresh ms/token | plateau ms/token (t/s) | thermal states | min level |\n|---|---|---|---|---|---|---|")
by = {}
for d in sorted(glob.glob(sys.argv[1] + "/*-lpm*"), key=lambda p: int(os.path.basename(p).split("-")[0])):
    rows = [(int(m[1]), float(m[2]), m[3], int(m[4])) for m in map(pat.search, open(d + "/log.md")) if m]
    if not rows: continue
    lp = os.path.basename(d).split("lpm")[1]
    ends = [rows[k + 1][0] if k + 1 < len(rows) else None for k in range(len(rows))]
    fresh = [r[1] for r, e in zip(rows, ends) if e is not None and e <= 150]
    plat = [r[1] for r in rows if r[0] >= 285]
    by.setdefault(lp, []).append(st.median(plat) if plat else float("nan"))
    f = f"{st.median(fresh):.2f}" if fresh else "-"; p = f"{st.median(plat):.2f} ({1000/st.median(plat):.2f})" if plat else "-"
    print(f"| {os.path.basename(d)} | {'on' if lp == '1' else 'off'} | {len(rows)} | {f} | {p} | {','.join(sorted(set(r[2] for r in rows)))} | {min(r[3] for r in rows)} |")
for lp, v in sorted(by.items()): print(f"\nLPM {'on' if lp == '1' else 'off'}: plateau medians {[round(x, 2) for x in v]}, mean {st.mean(v):.2f} ms/token")
