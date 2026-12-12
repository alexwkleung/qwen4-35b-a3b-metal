#!/usr/bin/env python3
# usage: tools/spec-split.py  (tokenizer llama-server on :8099, as for spec-sim.py). Splits ngram-mod 6/4 and the oracle copy
# drafter by output stream (reasoning / content / tool args by tool name). Reads local reika history; prints aggregates only.
import json, glob, os, sys, urllib.request
sys.argv=['x']; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spec-sim.py')).read().replace("if __name__ == '__main__':\n    main()",'')
exec(src)
memo={}
def T(s):
    if not s: return []
    if s not in memo:
        r=urllib.request.Request("http://127.0.0.1:8099/tokenize", json.dumps({"content": s}).encode(), {"Content-Type":"application/json"})
        memo[s]=json.load(urllib.request.urlopen(r))["tokens"]
    return memo[s]
sessions=[]; tags=[]
for p in sorted(glob.glob(os.path.expanduser('~/.config/reika/history/**/*.jsonl'), recursive=True)):
    L=open(p).read().splitlines()
    if not L or not str(json.loads(L[0]).get('model','')).startswith('qwen4'): continue
    ev=[]; tg=[]
    for l in L[1:]:
        m=json.loads(l)
        if m.get('nested') or m.get('meta'): continue
        if m.get('role')=='assistant':
            r=T(m.get('reasoning') or ''); c=T(m.get('content') or '')
            calls=m.get('toolCalls') or []
            t=[]; lab=[]
            for cl in calls:
                x=T(json.dumps(cl.get('arguments', cl.get('args', cl)), ensure_ascii=False)); t+=x
                lab+=[('tool:'+str(cl.get('name') or cl.get('function',{}).get('name') or '?'))]*len(x)
            ev.append(('gen', r+c+t)); tg.append(['reasoning']*len(r)+['content']*len(c)+lab)
        else:
            txt=m.get('content') or ''
            if m.get('role')=='tool': txt=m.get('payload') or m.get('rendered') or txt
            ev.append(('ctx', T(txt))); tg.append(None)
    sessions.append(ev); tags.append(tg)
from collections import Counter
def run(drafter, cost, oracle):
    gen=Counter(); acc=Counter(); saved=Counter()
    for events, tg in zip(sessions, tags):
        seq=[]; drafter.reset(seq)
        for (kind,g), lab in zip(events, tg):
            if kind=='ctx': seq.extend(g); continue
            for x in lab: gen[x]+=1
            pos=0
            if g: seq.append(g[0]); pos=1
            while pos<len(g):
                d=drafter.draft(seq,pos)
                if oracle and d:
                    a=0
                    while a<len(d) and pos+a<len(g) and g[pos+a]==d[a]: a+=1
                    bk,b=0,1/cost(1)
                    for k in range(1,a+1):
                        if (k+1)/cost(k+1)>b: b,bk=(k+1)/cost(k+1),k
                    d=d[:bk]
                a=0
                while a<len(d) and pos+a<len(g) and g[pos+a]==d[a]: a+=1
                n=min(a+1,len(g)-pos)
                # time saved vs plain steps, attributed to the label at pos
                saved[lab[pos]] += n*cost(1)-cost(1+len(d)); acc[lab[pos]]+=a
                drafter.observe(d,a,None); seq.extend(g[pos:pos+n]); pos+=n
    return gen,acc,saved
cost=COSTS['stock']
def grp(x): return x if not x.startswith('tool:') else x
for name,dr,orc in [('ngram-mod 6/4',NgramMod(6,4),False),('ORACLE copy M4',Copy(4,'fixed',L=32,Lmax=32),True)]:
    gen,acc,saved=run(dr,cost,orc); G=sum(gen.values()); base=G*cost(1)
    print(f"\n### {name}: total speedup {base/(base-sum(saved.values())):.3f}x")
    print("| stream | % of generated tokens | accepted % of its tokens | share of total time saved |\n|---|---|---|---|")
    tot=sum(saved.values())
    for k,v in sorted(gen.items(), key=lambda kv:-kv[1])[:10]:
        print(f"| {k} | {100*v/G:.1f}% | {100*acc[k]/v:.1f}% | {100*saved[k]/tot:.0f}% |")
