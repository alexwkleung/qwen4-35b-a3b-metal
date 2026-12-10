"""Re-read prompt tokens per cause from reika debug logs (run inside the log dir; prints aggregates only). re-read = previous prompt + reply - cache_n.
Dates split the checkpoint settings: spread eviction live 2026-12-08 03:40 UTC, 8 checkpoints 2026-12-09 07:22 UTC,
oldest-first + pinned checkpoints (0023) + slot swap (0024) 2026-12-10 09:13 UTC."""
import re,glob,statistics as st,collections
G={"before spread":collections.defaultdict(list),"spread, 4 ckpt":collections.defaultdict(list),"spread, 8 ckpt":collections.defaultdict(list),"pins + slot swap":collections.defaultdict(list)}
D=collections.defaultdict(float);PF=collections.defaultdict(float)
for f in sorted(glob.glob("2026-12-*.log")):
    s=open(f,errors="replace").read()
    if "qwen4" not in s.lower() or s.count("prefix-cache round")<6: continue
    g="before spread" if f<"2026-12-08T03-40" else "spread, 4 ckpt" if f<"2026-12-09T07-22" else "spread, 8 ckpt" if f<"2026-12-10T09-13" else "pins + slot swap"
    prev=cause=None
    for l in s.split("\n"):
        m=re.search(r"prefix-cache round=\d+.*?cause=(\S+) stable=(\d+)/(\d+)c",l)
        if m: cause=m[1]; sc=int(m[2])/max(1,int(m[3])); continue
        m=re.search(r"usage\.promptTokens=(\d+) completion=(\d+).*?prompt_n=(\d+).*?prompt_ms=(\d+) cache_n=(\d+)",l)
        if not m or cause is None: continue
        P,C,N,ms,K=map(int,m.groups()); d=re.search(r" decode=([\d.]+)tok/s",l)
        if d and float(d[1]): D[g]+=C/float(d[1])
        PF[g]+=ms/1000
        if prev and cause!="first-request": G[g][cause].append((max(0,min(prev[0]+prev[1],P)-K),ms/1000*min(1,max(0,min(prev[0]+prev[1],P)-K)/max(N,1)),P,K,sc*P-K,N,ms/1000))
        prev=(P,C);cause=None
for g,c in G.items():
    t=D[g]+PF[g]; print(f"== {g}: decode {D[g]/3600:.2f} h, prefill {PF[g]/3600:.2f} h ({100*PF[g]/t:.0f}%)")
    for k,v in c.items(): print(f"   {k:14s} n {len(v):4d}  re-read median {st.median(a[0] for a in v):6.0f} mean {st.mean(a[0] for a in v):6.0f}  mean {st.mean(a[1] for a in v):5.1f} s  {100*sum(a[1] for a in v)/t:4.1f}% of model time | mean kept {100*st.mean(a[3]/a[2] for a in v):.0f}%  kept 0: {sum(a[3]<50 for a in v)}  mean gap change point - restore {st.mean(a[4] for a in v):.0f}")
