#!/usr/bin/env python3
"""Reads the OVL traces of bench/overlap.sh (last 1-token graph): barrier groups as encoded vs what true data dependencies allow.
Cost model (rough): weight matmuls = bytes / isolated kernel rate (op table), every other kernel = SMALL us; a barrier group takes
max(longest kernel, group weight bytes / BW). True deps = conflicts on (root tensor, byte range), so allocator reuse does not count."""
import sys, collections
RATE = dict(q8_0=93, q4_K=90, q6_K=105, q5_K=76, q2_K=76, bf16=95, f16=95, f32=95, iq2_xxs=43, iq2_xs=42, iq2_s=40, iq3_xxs=62, iq3_s=65, q4_0=100)
BW = 90.
def graphs(path):
    g = []; last = -1
    for l in open(path, errors="replace"):
        if not l.startswith("OVL N "): continue
        h, *parts = l.rstrip("\n").split("|")
        f = h.split(" ", 6); idx = int(f[2])
        edge = idx <= last; last = idx            # a new command buffer (256-node chunk): numbering restarts, acts as a barrier
        if f[6] == "hc_init" and g: yield g; g = []
        t = []
        for p in parts:
            k, root, lo, hi, ty, a, b, c, data = p.split()
            t.append((k, root, int(lo), int(hi), ty, int(a), int(b), int(c), int(data, 16)))
        g.append(dict(i=idx, op=f[3], conc=f[4] == "1" and not edge, edge=edge, nf=int(f[5]), name=f[6], t=t))
    if g: yield g
def cost(n, small):
    if n["op"] in ("MUL_MAT", "MUL_MAT_ID"):
        s = n["t"][0]; b = s[3] - s[2]
        if n["op"] == "MUL_MAT_ID": b = b * 8 / s[7]
        if b > 20000: return b / RATE.get(s[4], 80) / 1e3 + 1, b
    return small, 0
def levels(g):
    """ASAP level per kernel from true dependencies; also returns deps"""
    hist = collections.defaultdict(list); deps = []
    for k, n in enumerate(g):
        d = set(); dst = {(x[1]) for x in n["t"] if x[0] == "D"}
        for x in n["t"]:
            for (j, w, lo, hi) in hist[x[1]]:
                if (w or x[0] == "D") and x[2] < hi and x[3] > lo: d.add(j)
        for x in n["t"]: hist[x[1]].append((k, x[0] == "D", x[2], x[3]))
        d.discard(k); deps.append(d)
    return deps
def gtime(ks, g, small):
    c = [cost(g[k], small) for k in ks]
    return max(max(x[0] for x in c), sum(x[1] for x in c) / BW / 1e3)
for path in sys.argv[1:]:
    gs = [g for g in graphs(path) if len(g) > 500]
    g = gs[-1]; deps = levels(g)
    groups = []
    for k, n in enumerate(g):
        if not n["conc"] or not groups: groups.append([])
        groups[-1].append(k)
    lev = []
    for k in range(len(g)): lev.append(1 + max((lev[j] for j in deps[k]), default=-1))
    by = collections.defaultdict(list)
    for k, l in enumerate(lev): by[l].append(k)
    # barriers with no true dependency on the group they close
    false_b = sum(1 for a, b in zip(groups, groups[1:]) if not g[b[0]]["edge"] and not (deps[b[0]] & set(a)))
    print(f"{path.split('/')[-1]}: {len(g)} kernels, {len(groups)} barrier groups ({false_b} barriers without a true dependency), {len(by)} levels minimum, "
          f"weights {sum(cost(n,0)[1] for n in g)/1e9:.2f} GB")
    for small in (1., 3., 5.):
        cp = []
        for k in range(len(g)): cp.append(cost(g[k], small)[0] + max((cp[j] for j in deps[k]), default=0))
        print(f"   small={small:.0f}us: serial {sum(cost(n,small)[0] for n in g)/1e3:.1f} ms, as encoded {sum(gtime(x,g,small) for x in groups)/1e3:.1f}, "
              f"ASAP levels {sum(gtime(x,g,small) for x in by.values())/1e3:.1f}, critical path {max(cp)/1e3:.1f}, bytes/BW {sum(cost(n,0)[1] for n in g)/BW/1e6:.1f}")
