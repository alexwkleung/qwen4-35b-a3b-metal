#!/usr/bin/env python3
"""kl-compare.py <control.json> <arm.json>...: KL(fresh || restored) per point, from ckpt-q8-kl.py dumps (token ids)."""
import json, math, sys
def kl(pa, pb):
    fl = min(pb.values()); return sum(math.exp(v) * (v - pb.get(t, fl)) for t, v in pa.items())
def row(pa, pb):
    c = set(pa) & set(pb)
    return kl(pa, pb), max(abs(pa[t] - pb[t]) for t in c), max(pa, key=pa.get) == max(pb, key=pb.get)
ctl = json.load(open(sys.argv[1]))
for f in sys.argv[1:]:
    arm = json.load(open(f)); ks = []; dl = []; t1 = 0
    for c, a in zip(ctl, arm):
        assert c["depth"] == a["depth"]
        k, d, s = row(c["fresh"], a["restored"]); ks.append(k); dl.append(d); t1 += s
    fl = [row(c["fresh"], c["fresh2"])[0] for c in ctl if "fresh2" in c]
    ks.sort()
    print(f"{f}: n={len(ks)} KL mean {sum(ks)/len(ks):.2e} median {ks[len(ks)//2]:.2e} max {ks[-1]:.2e} | "
          f"max|dlp| {max(dl):.3f} | top1 same {t1}/{len(ks)} | fresh-vs-fresh KL {fl}")
