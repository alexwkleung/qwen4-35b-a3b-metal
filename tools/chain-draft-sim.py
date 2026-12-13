#!/usr/bin/env python3
"""chain-draft-sim.py [log_dir] -- would a CHAIN drafter of length k (EAGLE-3-style, MTP n_max k) pay on real reika
Qwen4 sessions, prefill included? Generalises tools/mtp-fused-sim.py from n_max 1 to k, and sweeps acceptance to find
the break-even. Prints AGGREGATES ONLY (the logs are session data).

Per real request: decode x pass_cost(k) / tokens_per_pass(k), prefill x (1 + tau).
  tokens_per_pass(k) = 1 + sum_{j<=k} prod_{i<=j} a_i   (a_i = acceptance at draft position i given 1..i-1 accepted)
  pass_cost(k)       = step + verify_extra(k+1 rows) + k * draft_step     (ms; step = 37.7, 16k cool, 12-09 trace)

verify_extra, two anchors that disagree (both 16k):
  low  = 12-08 bench/batch-cost.sh marginals (server appends): n=2 +0.9, n=4 +17.6 ms over n=1, ~9.6 ms/row after
  high = 12-09 pass trace: 2-row target GPU +18.1 ms (r2 Q4_K kernel), then ~9.6 ms/row
draft_step: a FUSED step (inside the trunk graph, no draft context): drafter layers + the shared head's Q2_K shortlist
  (2.26 ms/row, 12-09) + its own attention + dispatch. 4 ms (small drafter, 16k) / 6 ms (64k attention, MTP-size block).
  An unfused draft context measured ~10 ms per call (12-07/12-09).
"""
import re, glob, os, sys

LOGDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.config/reika/logs")
START = "2026-12-10T09-13"   # since pins + slot swap, same window as mtp-fused-sim.py
STEP = 37.7

reqs = []
for f in sorted(glob.glob(os.path.join(LOGDIR, "2026-12-*.log"))):
    if os.path.basename(f) < START: continue
    s = open(f, errors="replace").read()
    if "qwen4" not in s.lower(): continue
    for m in re.finditer(r"usage\.promptTokens=(\d+) completion=(\d+).*? decode=([\d.]+)tok/s.*?prompt_n=(\d+).*?prompt_ms=(\d+)", s):
        C, dec, ms = int(m[2]), float(m[3]), int(m[5])
        reqs.append((ms / 1000, C / dec if dec > 0 else 0.0))
P = sum(r[0] for r in reqs); D = sum(r[1] for r in reqs)

def verify_extra(rows, model):
    if rows <= 1: return 0.0
    first = 0.9 if model == "low" else 18.1
    if rows == 2: return first
    if model == "low":   # 12-08: n=4 is +17.6; interpolate n=3, then ~9.6/row
        return {3: 9.3, 4: 17.6}.get(rows, 17.6 + 9.6 * (rows - 4))
    return first + 9.6 * (rows - 2)

def tpp(acc):            # tokens per pass for a chain with conditional acceptances acc[0..k-1]
    t, p = 1.0, 1.0
    for a in acc: p *= a; t += p
    return t

def net(acc, vmodel, dstep, tau):
    k = len(acc)
    cost = (STEP + verify_extra(k + 1, vmodel) + k * dstep) / STEP
    dec_speed = tpp(acc) / cost
    return (P + D) / (P * (1 + tau) + D / dec_speed), dec_speed

print(f"window since {START}: {len(reqs)} requests, prefill {P/3600:.2f} h, decode {D/3600:.2f} h "
      f"(decode {100*D/(P+D):.0f}% of model time)\n")

PROFILES = {
    # conditional per-position acceptance
    "augen6 EAGLE-3 card (BF16 target, held-out thinking)": [0.598, 0.376, 0.223],
    "Qwen MTP real reika n1 (12-12, served sampler)":         [0.737],
    "MTP n3 probabilistic 12-07 (2.48 tok/pass, flat fit)":   None,   # filled below
    "card's own MTP head claim (3.05 tok/pass at k=3)":       None,
}
def flat_for(target, k):  # constant a with tpp == target
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if tpp([mid] * k) < target else (lo, mid)
    return [round(hi, 3)] * k
PROFILES["MTP n3 probabilistic 12-07 (2.48 tok/pass, flat fit)"] = flat_for(2.48, 3)
PROFILES["card's own MTP head claim (3.05 tok/pass at k=3)"] = flat_for(3.05, 3)

TAUS = [("no prefill tax", 0.0), ("drafter over prompt +3%", 0.03), ("+5.5% (MTP-size layer)", 0.055)]
for name, acc in PROFILES.items():
    print(f"## {name}: a = {acc}, {tpp(acc):.3f} tokens/pass")
    print("| verify / draft step | decode-only | " + " | ".join(t for t, _ in TAUS) + " |")
    print("|---|---|" + "---|" * len(TAUS))
    for vm in ("low", "high"):
        for ds in (4.0, 6.0, 10.0):
            row = [net(acc, vm, ds, tau) for _, tau in TAUS]
            print(f"| {vm} / {ds:.0f} ms | {row[0][1]:.3f}x | " + " | ".join(f"{n:.3f}x" for n, _ in row) + " |")
    print()

print("## break-even: constant per-position acceptance a needed for net 1.00x / 1.10x total model time")
print("| k | verify / draft step | prefill tax | 1.00x needs a >= | 1.10x needs a >= |")
print("|---|---|---|---|---|")
for k in (1, 2, 3, 4):
    for vm in ("low", "high"):
        for ds in (4.0, 6.0):
            for tname, tau in TAUS[:2]:
                out = []
                for target in (1.00, 1.10):
                    if net([0.999] * k, vm, ds, tau)[0] < target: out.append("unreachable"); continue
                    lo, hi = 0.0, 0.999
                    for _ in range(50):
                        mid = (lo + hi) / 2
                        (lo, hi) = (mid, hi) if net([mid] * k, vm, ds, tau)[0] < target else (lo, mid)
                    out.append(f"{hi:.2f}")
                print(f"| {k} | {vm} / {ds:.0f} ms | {tname} | {out[0]} | {out[1]} |")
