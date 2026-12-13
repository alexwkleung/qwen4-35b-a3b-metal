#!/usr/bin/env python3
"""mtp-fused-sim.py [log_dir] -- would a FUSED MTP drafter (n_max 1) pay on real reika Qwen4 sessions, prefill included?

Reads reika debug logs (default ~/.config/reika/logs; prints AGGREGATES ONLY -- the logs are session data). Each request
logs prompt_n / prompt_ms (prefill actually done) and completion / decode rate. Every request is re-costed:

  decode: a fused pass = one plain step x (1 + e) and yields 1 + a tokens (probabilistic drafting, accept rate a at
          position 1; a rejected draft costs nothing extra because the next draft is built at the start of the next
          pass's graph from the token the CPU just sampled). Decode time x (1 + e) / (1 + a).
  prefill: x (1 + tau), tau = the MTP block's cost over prompt tokens (0 if its KV starts at decode).

e is anchored on the 2026-12-09 pass trace (16k, cool): plain step 37.7 ms; 2-row target GPU 54.3 stock / 52.5 with the r2
Q4_K kernel vs 34.4 for 1 row (+19.9 / +18.1 ms; extending r2 to Q6_K/Q2_K est. -1.5 more), + the MTP row (~1-1.5 ms of block reads + the
2.26 ms Q2_K head) + CPU gaps. tau: MTP layer 197 ms per 1024-token ubatch over a 3562 ms target ubatch = 5.5%; the
target ubatch itself grew +6.6% with MTP loaded (3562 -> 3796 ms, cause not isolated).
"""
import re, glob, os, sys, statistics as st

LOGDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.config/reika/logs")
PERIODS = [("all qwen4", "0000"), ("since pins + slot swap (2026-12-10 09:13)", "2026-12-10T09-13")]

reqs = []   # (file, prefill_s, decode_s, completion)
for f in sorted(glob.glob(os.path.join(LOGDIR, "2026-12-*.log"))):
    s = open(f, errors="replace").read()
    if "qwen4" not in s.lower(): continue
    for l in s.split("\n"):
        m = re.search(r"usage\.promptTokens=(\d+) completion=(\d+).*? decode=([\d.]+)tok/s.*?prompt_n=(\d+).*?prompt_ms=(\d+)", l)
        if not m: continue
        P, C, dec, N, ms = int(m[1]), int(m[2]), float(m[3]), int(m[4]), int(m[5])
        reqs.append((os.path.basename(f), ms / 1000, C / dec if dec > 0 else 0.0, C, N))

def net(rs, e, a, tau):
    P = sum(r[1] for r in rs); D = sum(r[2] for r in rs)
    return (P + D) / (P * (1 + tau) + D * (1 + e) / (1 + a))

STEP = 37.7
E = {  # extra cost of a fused n1 pass over a plain step, as a fraction of the step
    "optimistic (r2 Q4_K + Q6_K/Q2_K, MTP row 3.0 ms, no gap)": (52.5 - 34.4 - 1.5 + 3.0) / STEP,
    "central (r2 Q4_K only, MTP row 3.5 ms, +1.5 ms gap)":      (52.5 - 34.4 + 3.5 + 1.5) / STEP,
    "pessimistic (stock kernels, MTP row 4.5 ms, +3 ms gap)":   (54.3 - 34.4 + 4.5 + 3.0) / STEP,
}
ALPHA = [0.60, 0.70, 0.78, 0.83]
TAU = {"MTP KV starts at decode, target graph unchanged": 0.0, "MTP layer over the prompt": 0.055,
       "layer + the unexplained +6.6% target ubatch": 0.121}

for name, start in PERIODS:
    rs = [r for r in reqs if r[0] >= start]
    if not rs: continue
    P = sum(r[1] for r in rs); D = sum(r[2] for r in rs); files = sorted({r[0] for r in rs})
    print(f"## {name}: {len(files)} sessions, {len(rs)} requests, prefill {P/3600:.2f} h / decode {D/3600:.2f} h "
          f"(decode {100*D/(P+D):.0f}% of model time), {sum(r[3] for r in rs)} generated, {sum(r[4] for r in rs)} prefilled tokens\n")
    for ename, e in E.items():
        print(f"### pass = step x {1+e:.3f}  ({ename}); decode-only speedup at a = " +
              ", ".join(f"{x:.2f}: {(1+x)/(1+e):.3f}x" for x in ALPHA) + "\n")
        print("| prefill tax | " + " | ".join(f"a = {x:.2f}" for x in ALPHA) + " |")
        print("|---|" + "---|" * len(ALPHA))
        for tname, tau in TAU.items():
            print(f"| {tname} (+{100*tau:.1f}%) | " + " | ".join(f"{net(rs, e, x, tau):.3f}x" for x in ALPHA) + " |")
        print()
    # per-session spread at the central point
    e = E["central (r2 Q4_K only, MTP row 3.5 ms, +1.5 ms gap)"]
    per = [net([r for r in rs if r[0] == f], e, 0.78, 0.055) for f in files if sum(r[1] + r[2] for r in rs if r[0] == f) > 60]
    if per:
        print(f"per-session net, central / a 0.78 / tau 5.5% (sessions > 1 min model time, n={len(per)}): "
              f"min {min(per):.3f}x  median {st.median(per):.3f}x  max {max(per):.3f}x\n")
    # break-even: what accept rate is needed for net 1.00 and 1.05 at the central e
    for tname, tau in TAU.items():
        out = []
        for target in (1.00, 1.05, 1.10):
            lo, hi = 0.0, 1.0
            if net(rs, e, hi, tau) < target: out.append(f"{target:.2f}x: unreachable"); continue
            for _ in range(40):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if net(rs, e, mid, tau) < target else (lo, mid)
            out.append(f"{target:.2f}x needs a >= {hi:.2f}")
        print(f"- central e, {tname}: " + "; ".join(out))
    print()
