#!/usr/bin/env python3
# usage: tools/ngram-sim.py [n_match] [n_max]   (needs a llama-server for /tokenize on :8099, e.g. -ngl 0 -c 512 --no-warmup)
# Reads the local reika history (session data: never commit its output beyond aggregate counts).
# Offline replay of llama.cpp ngram-mod (n_match N, n_max K, n_min > K => draft only if all K lookups hit) over real
# reika Qwen4 sessions. Per assistant turn: generated stream = reasoning + content + tool-call args; context = all prior
# message text. Prints aggregate counts only.
import json, glob, os, sys, urllib.request
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
def tok(s):
    if not s: return []
    r = urllib.request.Request("http://127.0.0.1:8099/tokenize", json.dumps({"content": s}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))["tokens"]
cache = {}
def T(s):
    if s not in cache: cache[s] = tok(s)
    return cache[s]
fs = glob.glob(os.path.expanduser('~/.config/reika/history/**/*.jsonl'), recursive=True)
tot = dict(gen=0, acc=0, passes=0, dpasses=0, dzero=0, turns=0, turns_any=0)
per = []
for p in sorted(fs):
    L = open(p).read().splitlines()
    if not str(json.loads(L[0]).get('model', '')).startswith('qwen4'): continue
    ctx = []; table = {}; last_add = 0
    def add_upto(seq, end):
        global last_add
    for l in L[1:]:
        m = json.loads(l)
        if m.get('nested') or m.get('meta'): continue
        if m.get('role') == 'assistant':
            g = T(m.get('reasoning') or '') + T(m.get('content') or '') + \
                [t for c in (m.get('toolCalls') or []) for t in T(json.dumps(c.get('arguments', c.get('args', c)), ensure_ascii=False))]
            # prompt is added at begin(): all n-grams of the context
            seq = ctx[:]
            for i in range(last_add, max(0, len(seq) - N)):
                table[tuple(seq[i:i+N])] = seq[i+N]
            last_add = max(last_add, len(seq) - N)
            pos = 0; acc_turn = 0
            while pos < len(g):
                # target emits g[pos]
                seq.append(g[pos]); pos += 1
                if last_add + 32 < len(seq):
                    for i in range(last_add, len(seq) - N):
                        table[tuple(seq[i:i+N])] = seq[i+N]
                    last_add = len(seq) - N
                tot['passes'] += 1
                if len(seq) < N or pos >= len(g): continue
                key = seq[-N:]; d = []
                for _ in range(K):
                    t = table.get(tuple(key))
                    if t is None: d = None; break
                    d.append(t); key = key[1:] + [t]
                if not d: continue
                a = 0
                while a < K and pos + a < len(g) and g[pos + a] == d[a]: a += 1
                tot['dpasses'] += 1; tot['dzero'] += (a == 0); tot['acc'] += a; acc_turn += a
                # accepted tokens come free in this pass; the next target token is emitted next loop iteration
                seq.extend(g[pos:pos + a]); pos += a
            tot['gen'] += len(g); tot['turns'] += 1; tot['turns_any'] += acc_turn > 0
            per.append((len(g), acc_turn))
            ctx = seq
        else:
            txt = m.get('content') or ''
            if m.get('role') == 'tool': txt = m.get('payload') or m.get('rendered') or txt
            ctx = ctx + T(txt)
g = tot['gen']
print(f"N={N} K={K}: {tot['turns']} turns, {g} generated tokens; accepted {tot['acc']} = {100*tot['acc']/g:.1f}% of generated; "
      f"draft passes {tot['dpasses']} ({100*tot['dpasses']/tot['passes']:.1f}% of passes), zero-accept {tot['dzero']}; "
      f"turns with any acceptance {tot['turns_any']}/{tot['turns']}")
per.sort(key=lambda x: -x[1]); top = sum(a for _, a in per[:10])
print(f"  top-10 turns hold {top}/{tot['acc']} accepted ({100*top/max(1,tot['acc']):.0f}%)")
