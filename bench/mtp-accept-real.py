#!/usr/bin/env python3
"""mtp-accept-real.py <port> <out.tsv> <session.jsonl>... -- MTP draft acceptance on REAL reika work (2026-12-12).

The 12-09 n1 acceptance (76-83%) came from a btree explanation and a merge() bug fix. Reasoning is ~74% of what the model
writes in reika sessions; this measures acceptance there. For each session, walks the history (session-attrib.py's
construction: tool results folded into user messages, reasoning kept as reasoning_content) and, at every STRIDE-th
assistant turn while the prompt estimate is under MAXCTX tokens, asks the server (MTP n_max 1 probabilistic, served
sampler, thinking on) for MAXTOK tokens. Consecutive requests share a prefix, so prefill is mostly cached.
NUMBERS ONLY are written: no session or generated text leaves this process.
"""
import json, os, sys, urllib.request
port, out, sessions = sys.argv[1], sys.argv[2], sys.argv[3:]
STRIDE = int(os.environ.get("STRIDE", "3")); MAXCTX = int(os.environ.get("MAXCTX", "22000"))
MAXTOK = int(os.environ.get("MAXTOK", "400")); PER = int(os.environ.get("PER", "6"))

def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))

f = open(out, "w")
f.write("session\tturn\tprompt_n\tcache_n\tgen_n\ttg_tps\tdraft_n\tdraft_acc\tfinish\n")
for si, sess in enumerate(sessions):
    L = [json.loads(l) for l in open(sess).read().splitlines()[1:]]
    L = [m for m in L if not m.get("nested") and not m.get("meta") and m.get("role") in ("user", "assistant", "tool")]
    hist = []; est = 0; turn = 0; done = 0
    for m in L:
        if m["role"] == "assistant":
            turn += 1
            if est > MAXCTX or done >= PER: break
            if turn % STRIDE == 0 and hist:
                msgs = [{"role": h["role"], "content": h["content"], **({"reasoning_content": h["rc"]} if h.get("rc") else {})} for h in hist]
                res = post({"messages": msgs, "max_tokens": MAXTOK, "seed": 1000 * si + turn})
                t = res["timings"]; done += 1
                row = [si, turn, t["prompt_n"], t.get("cache_n", 0), t["predicted_n"], round(t["predicted_per_second"], 2),
                       t.get("draft_n", 0), t.get("draft_n_accepted", 0), res["choices"][0].get("finish_reason")]
                f.write("\t".join(map(str, row)) + "\n"); f.flush(); print(*row, sep="\t", flush=True)
            calls = "".join(f"\n[tool call] {json.dumps(c, ensure_ascii=False)[:2000]}" for c in (m.get("toolCalls") or []))
            hist.append({"role": "assistant", "content": (m.get("content") or "") + calls, "rc": m.get("reasoning") or ""})
            est += (len(hist[-1]["content"]) + len(hist[-1]["rc"])) // 3
        else:
            txt = m.get("content") or ""
            tool = m["role"] == "tool"
            if tool: txt = "[tool result]\n" + (m.get("payload") or m.get("rendered") or txt)
            if hist and hist[-1]["role"] == "user":
                hist[-1]["content"] += "\n\n" + txt
            else:
                hist.append({"role": "user", "content": txt})
            est += len(txt) // 3
