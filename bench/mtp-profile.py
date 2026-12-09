#!/usr/bin/env python3
"""Medians per decode pass from a PTRACE server log (bench/mtp-profile.sh). Usage: mtp-profile.py <server.log> [...]"""
import re, sys, statistics as st
def kv(l): return {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", l)}
for f in sys.argv[1:]:
    L = [l for l in open(f, errors="replace") if l.startswith("PT ")]
    passes, cur = [], None
    for l in L:
        w = l.split()
        if w[1] == "UB" and w[2] == "T":
            if cur: passes.append(cur)
            cur = {"T": kv(l), "ev": []}
        elif cur: cur["ev"].append((w[1], w[2], kv(l)))
    rows = {}
    def add(k, v): rows.setdefault(k, []).append(v)
    for n in (1, 2):
        sel = [p for p in passes if p["T"]["n"] == n][10:]
        if len(sel) < 20: continue
        rows = {}
        tgt = None
        for a, b in zip(sel, sel[1:]):
            g = [(c, e) for t, c, e in a["ev"] if t == "GPU" and e["n"] > 1]
            if not g: continue
            add("pass wall", b["T"]["t"] - a["T"]["t"])
            add("target GPU busy", g[0][1]["busy"]); add("target GPU span", g[0][1]["t1"] - g[0][1]["t0"])
            d = [e for c, e in g[1:]]
            if d: add("draft ctx GPU busy (catch-up + draft)", sum(e["busy"] for e in d))
            s = [e for t, c, e in a["ev"] if t == "SYNC" and c == "T"]
            if s: add("target head re-score (CPU)", s[0]["done"] - s[0]["synced"])
            for name in ("process", "accept", "draft"):
                v = [e["b"] - e["a"] for t, c, e in a["ev"] if t == "SRV" and c == name]
                if v: add("server " + name + " wall", v[0])
            v = [e["build"] for t, c, e in a["ev"] if t == "UB" and c == "D"]
            if v: add("draft ctx graph builds (CPU)", sum(v))
        print(f"{f}: target n={n}, nodes {int(sel[0]['T']['nodes'])}, {len(sel)} passes")
        for k, v in rows.items():
            q = sorted(v); print(f"  {k:40s} median {st.median(v):7.2f}  p10 {q[len(q)//10]:7.2f}  p90 {q[9*len(q)//10]:7.2f} ms")
