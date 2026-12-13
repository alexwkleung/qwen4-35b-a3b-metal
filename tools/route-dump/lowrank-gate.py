#!/usr/bin/env python3
"""lowrank-gate.py <hidden.f32> <head-Q5_K.gguf> -- could a low-rank f16 first pass replace the Q2_K shortlist head?

Offline gate for a two-stage head whose stage 1 is logits ~= A (B h), A [n_vocab x r] f16, B [r x 2048].
Fit on hidden tokens 0..n/2-1, score on the rest (as headsim.py). Three ways to pick B:
  svd  -- top-r right singular vectors of W (data-blind)
  pca  -- top-r principal directions of the hidden states
  opt  -- minimises E||W h - A B h||^2: top-r eigenvectors of S^1/2 W^T W S^1/2, S = E[h h^T]
Per rank and method, on held-out tokens:
  recall@N   share of tokens whose approx top-N holds every exact top-20 token
  err        |approx - exact| over tokens near the cutoff (exact logit >= 20th - 5): p99 / max
  guard rows rows the exact re-score must touch to keep the top 20 exact by construction, i.e.
             #{i : approx_i >= exact_20th - M} with M = the max near-cutoff error (as patch 0011's M=3.5 > 3.1)
Today's Q2_K two-stage head re-scores 256 + ~18 rows/token; stage 1 at rank r reads r * n_vocab * 2 bytes.
"""
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('/tools/', 1)[0] + '/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize

H, HEAD = sys.argv[1:3]
RANKS = (64, 128, 192, 256)
NS = (256, 512, 1024, 2048, 4096)

t0 = time.time()
r = GGUFReader(HEAD)
t = next(t for t in r.tensors if t.name == 'output.weight')
W = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1, 2048)
V = W.shape[0]
print(f"head {t.tensor_type.name} [{V} x 2048] dequantized in {time.time()-t0:.0f} s", flush=True)

h = np.fromfile(H, np.float32).reshape(-1, 2048)
fit, test = h[:len(h) // 2], h[len(h) // 2:]
S = fit.T @ fit / len(fit)
G = W.T @ W                                   # 2048 x 2048

def top_eig(M, k):
    w, U = np.linalg.eigh(M)
    return U[:, ::-1][:, :k]

es, Us = np.linalg.eigh(S); es = np.clip(es, 1e-12, None)
Sh = (Us * np.sqrt(es)) @ Us.T; Shi = (Us / np.sqrt(es)) @ Us.T
Vsvd, Vpca, Vopt = top_eig(G, max(RANKS)), top_eig(S, max(RANKS)), top_eig(Sh @ G @ Sh, max(RANKS))

def factors(method, k):
    if method == 'svd':  B = Vsvd[:, :k].T
    elif method == 'pca': B = Vpca[:, :k].T
    else:
        Q = Vopt[:, :k]; B = Q.T @ Shi            # B h = Q^T S^-1/2 h ; A = W S^1/2 Q
        return (W @ (Sh @ Q)).astype(np.float16).astype(np.float32), B
    return (W @ B.T).astype(np.float16).astype(np.float32), B   # A stored f16, as on the GPU

cfg = [(m, k) for m in ('svd', 'pca', 'opt') for k in RANKS]
F = {c: factors(*c) for c in cfg}
print(f"factors built at {time.time()-t0:.0f} s; {len(test)} held-out tokens", flush=True)

rec = {c: {N: 0 for N in NS} for c in cfg}
errs = {c: [] for c in cfg}
for i in range(0, len(test), 128):
    x = test[i:i + 128]
    L = x @ W.T
    top20 = np.argpartition(-L, 20, axis=1)[:, :20]
    t20 = np.take_along_axis(L, top20, 1).min(1)
    near = L >= (t20 - 5)[:, None]
    for c in cfg:
        A, B = F[c]
        P = (x @ B.T) @ A.T
        e = np.abs(P - L)[near]
        errs[c].append(e)
        order = np.argpartition(-P, max(NS), axis=1)[:, :max(NS)]
        ps = np.take_along_axis(P, order, 1); order = np.take_along_axis(order, np.argsort(-ps, 1), 1)
        for N in NS:
            rec[c][N] += sum(np.isin(top20[j], order[j, :N]).all() for j in range(len(x)))
    print(f"  {i + len(x)}/{len(test)} at {time.time()-t0:.0f} s", flush=True)

Ms = {c: float(np.concatenate(errs[c]).max()) for c in cfg}
cnts = {c: [] for c in cfg}                   # pass 2: guard rows, now that M is known
for i in range(0, len(test), 128):
    x = test[i:i + 128]
    L = x @ W.T
    t20 = -np.partition(-L, 19, axis=1)[:, 19]
    for c in cfg:
        A, B = F[c]
        cnts[c].append(((x @ B.T) @ A.T >= (t20 - Ms[c])[:, None]).sum(1))
print(f"guard pass done at {time.time()-t0:.0f} s", flush=True)

n = len(test)
print(f"\n{'method':6} {'rank':>4} {'MB':>5} | " + " ".join(f"r@{N:<5}" for N in NS) + " | err p99   max | guard rows median   p99    max")
for c in cfg:
    e = np.concatenate(errs[c]); M = Ms[c]
    cnt = np.concatenate(cnts[c])
    mb = c[1] * V * 2 / 1e6
    print(f"{c[0]:6} {c[1]:4d} {mb:5.0f} | " + " ".join(f"{rec[c][N]/n*100:6.2f}" for N in NS)
          + f" | {np.percentile(e, 99):6.2f} {M:6.2f} | {np.median(cnt):10.0f} {np.percentile(cnt, 99):6.0f} {cnt.max():6d}", flush=True)
