"""What a checkpoint kept just before a shed's change point could save, from reika debug logs (run inside the log dir; aggregates only).
Change point in tokens = the log's stable chars mapped through the (chars, prompt tokens) pairs of the session's earlier requests.
ideal = restore exactly there; task = one checkpoint at the end of the session's first request; prev = also one at the previous shed's change point."""
import re, glob, statistics as st
tot = 0.0; E = []; seqs = []
for f in sorted(glob.glob("2026-12-*.log")):
    s = open(f, errors="replace").read()
    if "qwen4" not in s.lower() or s.count("prefix-cache round") < 6: continue
    cur = None; M = []; first = None; last = None; seq = []
    for l in s.split("\n"):
        m = re.search(r"prefix-cache round=\d+.*?cause=(\S+) stable=(\d+)/(\d+)c.*?msgs=(\d+)/(\d+)", l)
        if m: cur = (m[1], *map(int, m.groups()[1:])); fc = re.search(r"firstChanged=(\S+)", l); fc = fc[1] if fc else "?"; continue
        m = re.search(r"usage\.promptTokens=(\d+) completion=(\d+).*?prompt_n=(\d+).*?prompt_ms=(\d+) cache_n=(\d+)", l)
        if not m or cur is None: continue
        P, C, N, ms, K = map(int, m.groups()); d = re.search(r" decode=([\d.]+)tok/s", l)
        tot += ms / 1000 + (C / float(d[1]) if d and float(d[1]) else 0); cause, S, T, i, n = cur
        if cause == "first-request": first, last, M = P, None, []
        if cause == "mid-history" and M:
            pts = sorted([(0, 0)] + M); D = P
            for (a, p), (b, q) in zip(pts, pts[1:]):
                if a <= S <= b and b > a: D = p + (q - p) * (S - a) / (b - a); break
            D = min(D, P); task = first if first and first <= D + 50 else 0; prev = max(task, last if last and last <= D + 50 else 0)
            E.append((P, K, D, task, prev, ms / 1000 / max(N, 1), fc)); seq.append((i, n, round(D))); last = D; M = []
        M.append((T, P)); cur = None
    if seq: seqs.append((f[5:16], seq))
print(f"sheds {len(E)}, model time {tot/3600:.1f} h; change point median {st.median(e[2] for e in E):.0f} mean {st.mean(e[2] for e in E):.0f} of mean prompt {st.mean(e[0] for e in E):.0f}; first changed:", {k: sum(e[6] == k for e in E) for k in {e[6] for e in E}})
now = sum((e[0] - e[1]) * e[5] for e in E); print(f"re-read now {now/60:.0f} min = {100*now/tot:.1f}% of model time")
for n, g in (("ideal", lambda e: e[2]), ("task", lambda e: e[3]), ("task+prev", lambda e: e[4])):
    sv = sum(max(0, g(e) - e[1]) * e[5] for e in E); print(f"{n:10s} saves {sv/60:5.0f} min = {100*sv/now:4.1f}% of shed time = {100*sv/tot:4.1f}% of model time; usable in {sum(g(e) > 50 for e in E)} of {len(E)}")
b = fw = 0
for _, q in seqs:
    for x, y in zip(q, q[1:]): fw += y[0] >= x[0]; b += y[0] < x[0]
print("next shed starts at or after the previous one:", fw, "earlier:", b)
for q in seqs: print(q[0], " ".join(f"{i}/{n}@{d}" for i, n, d in q[1]))
