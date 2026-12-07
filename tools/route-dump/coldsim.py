#!/usr/bin/env python3
"""coldsim.py <routes.bin> <trunk.gguf> -- paper feasibility of a hot/cold expert split (2026-12-06).

routes.bin = route-dump output, uint8 [n_tokens][40][8]. The cold set is chosen on the first half of the tokens and
scored on the second half (held out). Cold experts are picked greedily over ALL (layer, expert) pairs by routing count
per byte (so cheap-to-keep experts stay hot), up to a target GiB moved off the GPU. For each target:
  cold mass       share of all routing picks that land on a cold expert (held out)
  hit layers/tok  layers per token where >= 1 of the 8 picks is cold = CPU<->GPU round trips per decoded token
  p95, P(0)       95th percentile of the above; share of tokens with no cold hit at all
  ub512 layers    layers per 512-token prefill ubatch with >= 1 cold pick (the prefill exposure)
  decode loss     predicted from hit layers x C ms on a 39.7 ms token (25.2 t/s), C = 0.7 (sync only) .. 1.5 ms
                  (one CPU layer, measured by polite-mem: ncmoe2 +3.3 ms, ncmoe4 +5.5 ms per token)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llama.cpp", "gguf-py")))
import gguf

R, GG = sys.argv[1:3]
a = np.fromfile(R, np.uint8).reshape(-1, 40, 8)
n = len(a); tr, te = a[: n // 2], a[n // 2:]
NE = 256
per_layer = np.zeros(40)
for t in gguf.GGUFReader(GG).tensors:
    if "_exps.weight" in t.name:
        il = int(t.name.split(".")[1])
        if il < 40: per_layer[il] += int(t.n_bytes)
eb = per_layer / NE                                    # bytes per expert, per layer
G = 2 ** 30


def counts(x):
    c = np.zeros((40, NE))
    for l in range(40):
        c[l] = np.bincount(x[:, l].ravel(), minlength=NE)
    return c


ctr = counts(tr)
order = np.argsort((ctr / eb[:, None]).ravel(), kind="stable")   # least routing per byte first
bytes_flat = np.repeat(eb, NE)
cum = np.cumsum(bytes_flat[order])
print(f"tokens {n} (train {len(tr)}, held-out {len(te)}); routed experts {per_layer.sum()/G:.2f} GiB")
print(f"never picked in train: {(ctr == 0).sum()} of {40*NE} experts, {bytes_flat[(ctr == 0).ravel()].sum()/G:.2f} GiB")
print("| cold GiB | cold experts | cold mass | hit layers/tok | p95 | P(no hit) | ub512 layers | decode loss (0.7..1.5 ms) |")
print("|---|---|---|---|---|---|---|---|")
for gib in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
    k = int(np.searchsorted(cum, gib * G))
    cold = np.zeros(40 * NE, bool); cold[order[:k]] = True; cold = cold.reshape(40, NE)
    hit = cold[np.arange(40)[None, :, None], te]           # [tok, 40, 8]
    mass = hit.mean()
    hl = hit.any(2).sum(1)                                 # cold-hit layers per token
    ub = [hit[i:i + 512].any((0, 2)).sum() for i in range(0, len(te) - 511, 512)]
    lo, hi = hl.mean() * 0.7 / 39.7, hl.mean() * 1.5 / 39.7
    print(f"| {gib:.2f} | {k} | {mass*100:.2f}% | {hl.mean():.2f} | {np.percentile(hl, 95):.0f} | {(hl == 0).mean()*100:.0f}% "
          f"| {np.mean(ub):.1f} | {lo*100:.0f}..{hi*100:.0f}% |")
