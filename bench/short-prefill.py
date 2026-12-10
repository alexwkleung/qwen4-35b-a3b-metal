#!/usr/bin/env python3
"""short-prefill.py run <port> <srcdir> <turns.jsonl> | parse <turns.jsonl> <server.log>
run:   a tool-calling loop at the served config: BASE tokens of context, then one tool result per turn of SIZES (estimated tokens, the
       p10-p75 of real reika turns), the model's own replies fed back. Text = llama.cpp sources, never repeated (cold n-gram rows).
parse: per turn, request sent -> first streamed token, on the GPU timestamps' clock (PTRACE build, bench/short-prefill.diff):
       GPU busy (union of command buffers) and, for the time the GPU is idle, which CPU event was running (innermost wins)."""
import sys, json, time, glob, os, re, collections, urllib.request
now = lambda: time.clock_gettime_ns(time.CLOCK_UPTIME_RAW) / 1e6
TOOL = [{"type": "function", "function": {"name": "read_file", "description": "Read the next part of a file.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "part": {"type": "integer"}}, "required": ["path", "part"]}}}]
def chat(port, msgs):
    body = json.dumps({"messages": msgs, "tools": TOOL, "stream": True, "max_tokens": 400, "seed": 1, "timings_per_token": False,
                       "chat_template_kwargs": {"reasoning_effort": "low"}}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = now(); t1 = None; m = {"role": "assistant", "content": "", "reasoning_content": ""}; calls = {}; tm = fin = None
    for l in urllib.request.urlopen(r, timeout=3600):
        if not l.startswith(b"data: {"): continue
        d = json.loads(l[6:]); tm = d.get("timings") or tm
        for c in d.get("choices", []):
            x = c["delta"]; fin = c.get("finish_reason") or fin
            if t1 is None and (x.get("content") or x.get("reasoning_content") or x.get("tool_calls")): t1 = now()
            m["content"] += x.get("content") or ""; m["reasoning_content"] += x.get("reasoning_content") or ""
            for k in x.get("tool_calls") or []:
                e = calls.setdefault(k["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                e["id"] = k.get("id") or e["id"]; f = k.get("function", {})
                e["function"]["name"] += f.get("name") or ""; e["function"]["arguments"] += f.get("arguments") or ""
    if calls: m["tool_calls"] = [calls[i] for i in sorted(calls)]
    return m, dict(t0=t0, t1=t1, t2=now(), fin=fin, calls=len(calls), prompt_n=tm["prompt_n"], cache_n=tm["cache_n"], gen=tm["predicted_n"], prompt_ms=tm["prompt_ms"])
def run(port, src, out):
    fs = sorted(glob.glob(src + "/src/*.cpp")) + sorted(glob.glob(src + "/src/models/*.cpp"))
    text = "".join(open(f, errors="replace").read() for f in fs); pos = 0
    def take(tok):
        nonlocal pos; n = int(tok * 3.1); s = text[pos:pos + n]; pos += n; return s
    msgs = [{"role": "system", "content": "You are a code-reading agent. Each turn, call read_file once for the next part. Do not comment on the code."},
            {"role": "user", "content": "Read src/all.cpp part by part, starting at part 2. Part 1:\n\n" + take(int(os.environ.get("BASE", 20000)))}]
    f = open(out, "w")
    for i, size in enumerate([0] + [int(x) for x in os.environ.get("SIZES", "200 700 75 1850 200 700 75 1850 200 700 75 1850").split()]):
        if i:
            for c in m.get("tool_calls") or [None]:
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": take(size)} if c else {"role": "user", "content": "Continue.\n" + take(size)})
            time.sleep(float(os.environ.get("GAP", 1)))    # the harness runs the tool
        m, r = chat(port, msgs); msgs.append(m); r["size"] = size
        f.write(json.dumps(r) + "\n"); f.flush(); print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k not in ("t0", "t1", "t2")}, "ttft", round(r["t1"] - r["t0"]), flush=True)
def parse(turns, log):
    ev, cb = [], []
    for l in open(log, errors="replace"):
        x = re.search(r"PT EV (\S+) a=([\d.]+) b=([\d.]+) x=(-?\d+)", l)
        if x: ev.append((float(x[2]), float(x[3]), x[1], int(x[4]))); continue
        x = re.search(r"PT CB a=([\d.]+) b=([\d.]+)", l)
        if x and float(x[2]) > 0: cb.append((float(x[1]), float(x[2])))
    cb.sort(); agg = collections.defaultdict(list)
    for r in map(json.loads, open(turns)):
        a, b = r["t0"], r["t1"]; idle = []; p = a
        for s, e in cb:
            if e <= a or s >= b: continue
            if s > p: idle.append((p, s))
            p = max(p, e)
        if p < b: idle.append((p, b))
        E = [e for e in ev if e[1] > a and e[0] < b]; why = collections.Counter()
        for s, e in idle:
            pts = sorted({s, e} | {t for q in E for t in q[:2] if s < t < e})
            for u, v in zip(pts, pts[1:]):
                c = [q for q in E if q[0] <= u and q[1] >= v]
                why[min(c, key=lambda q: q[1] - q[0])[2] if c else "none"] += v - u
        tot = sum(why.values()); ub = [q[3] for q in E if q[2] == "ub-submit"]
        print(f"size {r['size']:5d} new {r['prompt_n']:5d} cached {r['cache_n']:5d} ttft {b-a:7.0f} ms  idle {tot:6.1f} ({100*tot/(b-a):4.1f}%)  passes {ub}  " +
              "  ".join(f"{k} {v:.1f}" for k, v in why.most_common(9)))
        print("        wall: " + "  ".join(f"{q[2]}[{q[3]}] {q[1]-q[0]:.1f}" for q in E if q[2] not in ("ub-apply", "rescore", "decode-call", "ub-submit") and q[1] - q[0] > 1.5))
if __name__ == "__main__":
    run(sys.argv[2], sys.argv[3], sys.argv[4]) if sys.argv[1] == "run" else parse(sys.argv[2], sys.argv[3])
