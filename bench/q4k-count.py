# Patch 0025: how many Q4_K super-blocks does the old half-precision d/16 round, and by how much? Usage: python3 -I bench/q4k-count.py <gguf>...  (needs numpy, pyyaml)
import sys
from collections import defaultdict
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py"))
import numpy as np
from gguf import GGUFReader

# per tensor family: [tensors, blocks, affected blocks, max rel err, sum rel err over affected]
fam = defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
tot_w = 0
for path in sys.argv[1:]:
    r = GGUFReader(path)
    for t in r.tensors:
        if t.tensor_type.name != "Q4_K":
            continue
        b = np.asarray(t.data).reshape(-1, 144)
        d = b[:, 0:2].copy().view(np.float16).ravel()
        exact = d.astype(np.float32) / np.float32(16)            # fixed: float(d) / 16
        old = (d / np.float16(16)).astype(np.float32)             # old: half(d) / 16.h, rounded to half
        nz = exact != 0
        rel = np.zeros_like(exact)
        rel[nz] = np.abs(old[nz] - exact[nz]) / np.abs(exact[nz])
        hit = rel > 0
        name = t.name.split(".", 2)[-1] if t.name.startswith("blk.") else t.name
        f = fam[name]
        f[0] += 1; f[1] += d.size; f[2] += int(hit.sum())
        if hit.any():
            f[3] = max(f[3], float(rel[hit].max())); f[4] += float(rel[hit].sum())
        tot_w += d.size * 256

print(f"Q4_K weights total: {tot_w/1e6:.1f} M")
print(f"{'tensor':40s} {'n':>4s} {'blocks':>10s} {'affected':>10s} {'share':>9s} {'mean rel err':>13s} {'max rel err':>12s}")
ta = tb = 0
for k, (n, nb, na, mx, sm) in sorted(fam.items()):
    ta += na; tb += nb
    mean = sm / na if na else 0.0
    print(f"{k:40s} {n:4d} {nb:10d} {na:10d} {na/nb:9.4%} {mean:13.2e} {mx:12.2e}")
print(f"{'ALL':40s} {'':4s} {tb:10d} {ta:10d} {ta/tb:9.4%}")
