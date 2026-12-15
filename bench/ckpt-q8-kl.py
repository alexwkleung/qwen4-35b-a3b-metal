#!/usr/bin/env python3
"""ckpt-q8-kl.py <session.jsonl[,session.jsonl...]> <out.tsv> [points_per_session]

Int8 checkpoint restore accuracy (2026-12-08). Builds the history of a real reika session at each assistant turn (same
flattening as session-attrib.py, no shedding) and, at n_points turns spread over 4k-36k tokens of depth:
  1. sends the history (max_tokens 1) so the server caches it and checkpoints it at message starts,
  2. sends it again with the LAST message edited, so the server restores a checkpoint and prefills the rest
     ("restored"), with next-token top-20 logprobs,
  3. sends the edited history with cache_prompt=false ("fresh") -- and at the first two points a second fresh run, the
     noise floor.
Logs KL(fresh || restored) over fresh's top 20 (missing entries floored), top-1 agreement and max |dlogprob|.
NUMBERS ONLY: no session text or generated text is written.
"""
import json, math, sys, urllib.request
sessions, out = sys.argv[1].split(","), sys.argv[2]
NP = int(sys.argv[3]) if len(sys.argv) > 3 else 2

def post(body):
    r = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))

def points(sess):
    L = [json.loads(l) for l in open(sess).read().splitlines()[1:]]
    L = [m for m in L if not m.get("nested") and not m.get("meta") and m.get("role") in ("user", "assistant", "tool")]
    hist, snaps, est = [], [], 0
    for m in L:
        if m["role"] == "assistant":
            if hist and hist[-1]["role"] == "user" and (not snaps or snaps[-1][1] != est):
                snaps.append(([dict(h) for h in hist], est))
            calls = "".join(f"\n[tool call] {json.dumps(c, ensure_ascii=False)[:2000]}" for c in (m.get("toolCalls") or []))
            hist.append({"role": "assistant", "content": (m.get("content") or "") + calls, "rc": m.get("reasoning") or ""})
            est += (len(hist[-1]["content"]) + len(hist[-1]["rc"])) // 3
        else:
            txt = m.get("content") or ""
            if m["role"] == "tool": txt = "[tool result]\n" + (m.get("payload") or m.get("rendered") or txt)
            if hist and hist[-1]["role"] == "user": hist[-1]["content"] += "\n\n" + txt
            else: hist.append({"role": "user", "content": txt})
            est += len(txt) // 3
    cand = [s for s in snaps if 4000 <= s[1] <= 36000 and len(s[0][-1]["content"]) > 1500]
    if not cand: return []
    idx = sorted({round(i * (len(cand) - 1) / max(1, NP - 1)) for i in range(NP)})
    return [cand[i] for i in idx]
pts = [p for s in sessions for p in points(s)]

def msgs(h):
    return [{"role": x["role"], "content": x["content"], **({"reasoning_content": x["rc"]} if x.get("rc") else {})} for x in h]
def req(h, **kw):
    return post({"messages": msgs(h), "max_tokens": 1, "temperature": 0, "top_k": 1, "logprobs": True,
                 "top_logprobs": 20, **kw})
def dist(r):
    c = r["choices"][0]["logprobs"]["content"][0]
    return {t.get("id", t["token"]): t["logprob"] for t in c["top_logprobs"]}
# FRESH=1 (the control arm) also runs the fresh prefills; the other arms only restore, and kl-compare.py scores them
# against the control's fresh distributions (fresh prefill is deterministic: fresh vs fresh measured identical)
import os
FRESH = os.environ.get("FRESH", "0") == "1"
ONLY_FRESH = os.environ.get("ONLY_FRESH", "0") == "1"   # floor arm: fresh prefills only (e.g. at another ubatch size)
dump = []
for i, (h, _) in enumerate(pts):
    e = [dict(x) for x in h]; e[-1]["content"] = e[-1]["content"][: len(e[-1]["content"]) // 2] + "\n\n[edited]"
    if ONLY_FRESH:
        fr = req(e, cache_prompt=False)
        dump.append({"point": i, "depth": fr["timings"]["prompt_n"], "cache_n": 0, "prompt_n": fr["timings"]["prompt_n"],
                     "restored": dist(fr)}); json.dump(dump, open(out, "w")); print(i, dump[-1]["depth"], flush=True)
        continue
    r0 = req(h)                                                # cache + checkpoints
    if os.environ.get("PRESS"):                                # ckpt-file.sh: let the server unwire (KEEP_ALIVE), then take PRESS GiB
        import subprocess, time                                # elsewhere so the checkpoint files and the KV are evicted before the restore
        time.sleep(12); subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "keepalive-press.py"), os.environ["PRESS"], "10"])
    r = req(e)
    d = {"point": i, "depth": r["timings"]["prompt_n"] + r["timings"].get("cache_n", 0),
         "cache_n": r["timings"].get("cache_n", 0), "prompt_n": r["timings"]["prompt_n"], "restored": dist(r),
         "fill_ms": r0["timings"]["prompt_ms"], "fill_n": r0["timings"]["prompt_n"], "restore_ms": r["timings"]["prompt_ms"]}
    if FRESH:
        fr = req(e, cache_prompt=False); d["fresh"] = dist(fr)
        if i < 2: d["fresh2"] = dist(req(e, cache_prompt=False))
    dump.append(d); json.dump(dump, open(out, "w"))
    print(i, d["depth"], d["cache_n"], d["prompt_n"], flush=True)
