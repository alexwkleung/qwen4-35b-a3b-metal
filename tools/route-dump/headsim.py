#!/usr/bin/env python3
"""headsim.py <hidden.f32> <ref.f32> <cand.f32> [label] -- does a cheap head's shortlist contain the Q5_K top-20?

hidden = route-dump HIDDEN_OUT (f32 [n_tok][2048]); scores tokens from n_tok/2 on (the first half made the imatrix).
ref/cand = head-requant outputs (f32 [n_vocab][2048]). For N in 20..256: share of tokens whose cheap top-N contains
ALL of the reference top-20 (recall@N), and the mean share of the reference top-20 inside it.
"""
import sys
import numpy as np

H, REF, CAND = sys.argv[1:4]; lab = sys.argv[4] if len(sys.argv) > 4 else CAND
h = np.fromfile(H, np.float32).reshape(-1, 2048); h = h[len(h) // 2:]
V = np.fromfile(REF, np.float32).size // 2048
ref = np.fromfile(REF, np.float32).reshape(V, 2048)
cand = np.fromfile(CAND, np.float32).reshape(V, 2048)
Ns = (20, 32, 48, 64, 96, 128, 256)
full = {N: 0 for N in Ns}; part = {N: 0.0 for N in Ns}; top1 = 0; worst = {N: 20 for N in Ns}
for i in range(0, len(h), 256):
    x = h[i:i + 256]
    lr = x @ ref.T; lc = x @ cand.T
    r20 = np.argpartition(-lr, 20, axis=1)[:, :20]
    top1 += (lr.argmax(1) == lc.argmax(1)).sum()
    oc = np.argsort(-lc, axis=1)[:, :max(Ns)]
    for N in Ns:
        inn = np.array([np.isin(r20[j], oc[j, :N]).sum() for j in range(len(x))])
        full[N] += (inn == 20).sum(); part[N] += inn.sum() / 20; worst[N] = min(worst[N], inn.min())
n = len(h)
print(f"{lab}: {n} held-out tokens, top-1 agree {top1/n*100:.2f}%")
print("  " + "  ".join(f"N={N}: all-20 {full[N]/n*100:.2f}% (mean {part[N]/n*100:.3f}%, worst {worst[N]}/20)" for N in Ns))
