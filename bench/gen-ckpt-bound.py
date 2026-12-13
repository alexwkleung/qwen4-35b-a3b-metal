"""Upper bound for generation checkpoints (every 1024 generated tokens) on Qwen4 reika sessions since pins (2026-12-10 09:13 UTC).
A turn can gain only if the restore point K is below the end of the previous prompt + reply (P0+C0) AND at or below P0
(the reply was not kept). Best case: divergence at the reply's end, so a gen checkpoint restores at P0 + 1024*floor(C0/1024)."""
import re,glob,collections,statistics as st
rows=[];pf_total=0;dec_total=0;nsess=0
for f in sorted(glob.glob("2026-12-*.log")):
    if f<"2026-12-10T09-13": continue
    s=open(f,errors="replace").read()
    if "qwen4" not in s.lower() or s.count("prefix-cache round")<6: continue
    nsess+=1; prev=cause=None
    for l in s.split("\n"):
        m=re.search(r"prefix-cache round=\d+.*?cause=(\S+)",l)
        if m: cause=m[1]; continue
        m=re.search(r"usage\.promptTokens=(\d+) completion=(\d+).*?prompt_n=(\d+).*?prompt_ms=(\d+) cache_n=(\d+)",l)
        if not m or cause is None: continue
        P,C,N,ms,K=map(int,m.groups()); d=re.search(r" decode=([\d.]+)tok/s",l)
        if d and float(d[1]): dec_total+=C/float(d[1])
        pf_total+=ms/1000
        if prev and cause!="first-request":
            P0,C0=prev; rate=N/max(ms/1000,1e-3)
            lost_reply = K<=P0+8 and P>=P0+C0      # restored at/below previous prompt end, reply was in the new prompt
            save=(1024*(C0//1024)) if lost_reply else 0
            save=min(save,N)
            rows.append((cause,C0,lost_reply,save,save/rate if rate else 0))
        prev=(P,C);cause=None
tot=pf_total+dec_total
print(f"sessions {nsess}, model time {tot/3600:.2f} h (prefill {pf_total/3600:.2f} h)")
by=collections.defaultdict(list)
for r in rows: by[r[0]].append(r)
for c,v in by.items():
    lost=[r for r in v if r[2]]
    print(f"{c:14s} turns {len(v):4d} | reply not kept {len(lost):4d} | prev reply median {st.median(r[1] for r in v):5.0f} tok, >=1024 in lost: {sum(r[1]>=1024 for r in lost)} | best-case save {sum(r[3] for r in v):7d} tok, {sum(r[4] for r in v):6.1f} s = {100*sum(r[4] for r in v)/tot:.2f}% of model time")
