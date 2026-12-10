#!/usr/bin/env python3
"""Compare Q4_PERF op times (us/run): 1 row, 2 rows upstream, 2 rows with K-quants on the shared-read kernel. Usage: kext-ops.py <dir>"""
import glob, re, sys
T = {}
for f in sorted(glob.glob(sys.argv[1] + "/op-bs*.txt")):
    arm = re.search(r"op-(bs\d-kext\d)", f).group(1)
    for l in open(f):
        l = re.sub(r"\x1b\[[0-9;]*m", "", l)
        m = re.search(r"(MUL_MAT(?:_ID)?)\((.*?)\):.*?([\d.]+) us/run", l)
        if not m: continue
        a = dict(re.findall(r"(\w+)=(\[[^\]]*\]|[^,]+)", m.group(2)))
        T.setdefault((m.group(1), a["type_a"], a["m"], a.get("k")), {}).setdefault(arm, []).append(float(m.group(3)))
arms = ["bs1-kext4", "bs2-kext4", "bs2-kext2"]
print(f"{'op type m k':42s}" + "".join(f"{a:>20s}" for a in arms))
for k, v in T.items():
    print(f"{' '.join(map(str, k)):42s}" + "".join(f"{'/'.join(f'{x:.1f}' for x in v.get(a, [])):>20s}" for a in arms))
