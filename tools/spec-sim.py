#!/usr/bin/env python3
# usage: tools/spec-sim.py [cache.pkl]   (needs a llama-server for /tokenize on :8099, e.g. -ngl 0 -c 512 --no-warmup --no-repack)
# Reads the local reika history (session data: never commit its output beyond aggregate counts; the token cache stays local).
#
# Offline replay of context-copy speculation over real reika Qwen4 sessions, charged with the MEASURED decode-loop cost of
# verifying k tokens in one pass (FINDINGS 2026-12-07 verify-cost, 2026-12-08 batch-cost, 2026-12-09 MTP pass trace).
# A pass verifies [target token + draft d]; it yields a+1 tokens (a = accepted prefix of d) for cost c(1+len(d)).
# Speedup = (generated tokens x c(1)) / total cost: decode only, prefill untouched.
# Sampled output is fine to replay: a draft is accepted iff it equals what the model actually emitted.
import json, glob, os, sys, pickle, urllib.request
from collections import defaultdict

CACHE = sys.argv[1] if len(sys.argv) > 1 else None

def load_turns():
    if CACHE and os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    memo = {}
    def T(s):
        if not s: return []
        if s not in memo:
            r = urllib.request.Request("http://127.0.0.1:8099/tokenize", json.dumps({"content": s}).encode(),
                                       {"Content-Type": "application/json"})
            memo[s] = json.load(urllib.request.urlopen(r))["tokens"]
        return memo[s]
    sessions = []
    for p in sorted(glob.glob(os.path.expanduser('~/.config/reika/history/**/*.jsonl'), recursive=True)):
        L = open(p).read().splitlines()
        if not L or not str(json.loads(L[0]).get('model', '')).startswith('qwen4'): continue
        events = []  # ('ctx', toks) | ('gen', toks)
        for l in L[1:]:
            m = json.loads(l)
            if m.get('nested') or m.get('meta'): continue
            if m.get('role') == 'assistant':
                g = T(m.get('reasoning') or '') + T(m.get('content') or '') + \
                    [t for c in (m.get('toolCalls') or []) for t in T(json.dumps(c.get('arguments', c.get('args', c)), ensure_ascii=False))]
                events.append(('gen', g))
            else:
                txt = m.get('content') or ''
                if m.get('role') == 'tool': txt = m.get('payload') or m.get('rendered') or txt
                events.append(('ctx', T(txt)))
        sessions.append(events)
    if CACHE: pickle.dump(sessions, open(CACHE, 'wb'))
    return sessions

# ---- cost models: ms to verify k tokens in one decode-loop pass (k = 1 is a plain step) ----
def make_cost(c2, c3, marg=9.5, head=1.5, over=0.0):
    def c(k):
        if k == 1: return 38.4
        if k == 2: base = c2
        elif k == 3: base = c3
        else: base = 38.4 + marg * (k - 1) + head * (k - 1)   # >= 4 rows: shared-read matmuls, ~9.5 ms/token of experts
        return base + over
    return c
COSTS = {
    'stock':        make_cost(57.0, 64.0),
    'stock+5ms':    make_cost(57.0, 64.0, over=5.0),   # per-pass overhead the 12-07 live run suggests
    'r2kernel':     make_cost(52.0, 60.0),             # 2-row K-quant kernels (bench/mtp-ptrace.diff, extended)
}

# ---- drafters: given seq (list) return a draft list; observe(...) after each pass ----
class NgramMod:  # upstream ngram-mod: chained N-gram -> next-token lookups, K tokens, all must hit
    def __init__(s, N, K): s.N, s.K, s.name = N, K, f"ngram-mod {N}/{K}"
    def reset(s, seq): s.tab = {}; s.done = 0; s._index(seq)
    def _index(s, seq):
        N = s.N
        for i in range(max(0, s.done - N), len(seq) - N):
            s.tab[tuple(seq[i:i+N])] = seq[i+N]
        s.done = len(seq)
    def draft(s, seq, gen_pos):
        if len(seq) - s.done > 32: s._index(seq)
        key = seq[-s.N:]; d = []
        for _ in range(s.K):
            t = s.tab.get(tuple(key))
            if t is None: return []
            d.append(t); key = key[1:] + [t]
        return d
    def observe(s, *a): pass

class Copy:
    """Context copy (prompt-lookup style): find the latest earlier occurrence of the last M tokens, measure how far the
    match extends backwards (match length), and copy what followed it. Policies:
      fixed L      -- draft L tokens when match >= M
      adaptive     -- L starts at L0, doubles after a full accept, falls to max(L0, a+1) after a partial one
      costaware    -- per match-length bucket, learn P(run >= j) online; draft the L that maximises expected
                      tokens/ms, or nothing if a plain step is better (min L = 3 avoids the 2-3 row trough)"""
    def __init__(s, M, policy, L=8, Lmax=32, cost=None, minL=1):
        s.M, s.policy, s.L0, s.Lmax, s.cost, s.minL = M, policy, L, Lmax, cost, minL
        s.name = f"copy M{M} {policy}" + (f" L{L}" if policy != 'costaware' else f" min{minL}")
        s.hist = defaultdict(lambda: [0] * (Lmax + 2))   # bucket -> count of runs >= j  (index j), [Lmax+1] = n
    def reset(s, seq):
        s.pos = {}; s.done = 0; s.cur = s.L0   # indexed lazily in _lookup
    def _lookup(s, seq):
        # index all M-grams that END before the current suffix (exclude the suffix itself)
        M = s.M
        for i in range(max(0, s.done), len(seq) - M):
            s.pos[tuple(seq[i:i+M])] = i + M
        s.done = max(s.done, len(seq) - M)
        p = s.pos.get(tuple(seq[-M:]))
        if p is None or p >= len(seq): return None, 0
        m = M
        while m < 64 and p - m - 1 >= 0 and seq[p - m - 1] == seq[-m - 1]: m += 1
        return p, m
    def bucket(s, m): return min(m // 4, 8)
    def draft(s, seq, gen_pos):
        s.last = None
        if len(seq) < s.M + 1: return []
        p, m = s._lookup(seq)
        if p is None: return []
        src = seq[p:p + s.Lmax]
        if s.policy == 'fixed': L = s.L0
        elif s.policy == 'adaptive': L = s.cur
        else:
            h = s.hist[s.bucket(m)]; n = h[-1]
            if n < 20: L = 4      # explore until the bucket has data
            else:
                best, L, cum = 1.0 / s.cost(1), 0, 0
                for k in range(1, min(len(src), s.Lmax) + 1):
                    cum += h[k]
                    if k < s.minL: continue
                    r = (1 + cum / n) / s.cost(k + 1)
                    if r > best: best, L = r, k
        d = src[:L]
        s.last = (s.bucket(m), src)
        return d
    def observe(s, d, a, true_next):
        if s.policy == 'adaptive' and d:
            s.cur = min(s.Lmax, s.cur * 2) if a == len(d) else max(s.L0, a + 1)
        if s.policy == 'costaware' and s.last is not None:
            b, src = s.last
            # true run length of this source against the real continuation (known after the pass in a real engine only up
            # to len(d); here we use the accepted count, and extend only when the whole draft hit -- no oracle leak)
            run = a
            h = s.hist[b]
            for j in range(1, min(run, s.Lmax) + 1): h[j] += 1
            h[-1] += 1

def simulate(sessions, drafter, cost, oracle=False):
    gen = 0; tcost = 0.0; acc = 0; dpasses = 0; passes = 0
    for events in sessions:
        seq = []; drafter.reset(seq)
        for kind, toks in events:
            if kind == 'ctx': seq.extend(toks); continue
            g = toks
            pos = 0
            # first token of a turn comes out of prefill: free here (prefill untouched)
            if g: seq.append(g[0]); pos = 1
            while pos < len(g):
                d = drafter.draft(seq, pos) if pos < len(g) else []
                if oracle and d:
                    # oracle: truncate to the true run, draft only if it beats a plain step
                    a = 0
                    while a < len(d) and pos + a < len(g) and g[pos + a] == d[a]: a += 1
                    best_k, best = 0, 1.0 / cost(1)
                    for k in range(1, a + 1):
                        if (k + 1) / cost(k + 1) > best: best, best_k = (k + 1) / cost(k + 1), k
                    d = d[:best_k]
                a = 0
                while a < len(d) and pos + a < len(g) and g[pos + a] == d[a]: a += 1
                n_out = min(a + 1, len(g) - pos)
                tcost += cost(1 + len(d)); passes += 1
                if d: dpasses += 1; acc += a
                drafter.observe(d, a, g[pos:pos + n_out])
                seq.extend(g[pos:pos + n_out]); pos += n_out
            gen += len(g)
    base = (gen - sum(1 for ev in sessions for k, t in ev if k == 'gen' and t)) * cost(1)
    return dict(speedup=base / tcost, acc_pct=100 * acc / gen, dpass_pct=100 * dpasses / passes, gen=gen)

def main():
    sessions = load_turns()
    n_gen = sum(len(t) for ev in sessions for k, t in ev if k == 'gen')
    print(f"# {len(sessions)} qwen4 sessions, {sum(1 for ev in sessions for k, t in ev if k == 'gen')} assistant turns, {n_gen} generated tokens\n")
    for cname, cost in COSTS.items():
        print(f"## cost model {cname}: c(k) ms for k=1..8,16 = " +
              ", ".join(f"{cost(k):.0f}" for k in (1, 2, 3, 4, 5, 8, 16)) + "\n")
        print("| drafter | decode speedup | accepted, % of generated | draft passes, % |")
        print("|---|---|---|---|")
        drafters = [NgramMod(8, 4), NgramMod(6, 2), NgramMod(6, 4),
                    Copy(8, 'fixed', L=4), Copy(8, 'fixed', L=8), Copy(12, 'fixed', L=8), Copy(16, 'fixed', L=16),
                    Copy(6, 'adaptive', L=4), Copy(8, 'adaptive', L=4), Copy(12, 'adaptive', L=4),
                    Copy(6, 'costaware', cost=cost), Copy(8, 'costaware', cost=cost),
                    Copy(6, 'costaware', cost=cost, minL=3), Copy(8, 'costaware', cost=cost, minL=3)]
        for d in drafters:
            r = simulate(sessions, d, cost)
            print(f"| {d.name} | {r['speedup']:.3f}x | {r['acc_pct']:.1f}% | {r['dpass_pct']:.1f}% |", flush=True)
        for M in (4, 6, 8):
            r = simulate(sessions, Copy(M, 'fixed', L=32, Lmax=32), cost, oracle=True)
            print(f"| ORACLE copy M{M} (knows the run length, drafts only when it pays) | {r['speedup']:.3f}x | {r['acc_pct']:.1f}% | {r['dpass_pct']:.1f}% |", flush=True)
        print()

if __name__ == '__main__':
    main()
