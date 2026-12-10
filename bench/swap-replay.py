#!/usr/bin/env python3
"""swap-replay.py <side:0|1> <out.json> -- a ~45k agent conversation (filler text), optionally interrupted by 3 subagent conversations (3 requests, ~9-12k tokens each), then
its next turn (note replaced), another turn, and a shed. Saves cache_n, time and top-20 logprobs of 8 greedy tokens per main request, to compare side=1 against side=0."""
import glob, json, os, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); side = int(sys.argv[1])
src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp"))); pos = 0
def text(n):
    global pos; t = src[pos:pos + n]; pos += n; return t
def ask(msgs):
    b = {"messages": msgs, "max_tokens": 8, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "ignore_eos": True}
    t = time.time(); d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600)); t = time.time() - t
    lp = [[(x["id"], x["logprob"]) for x in s["top_logprobs"]] for s in d["choices"][0]["logprobs"]["content"]]; m = d["timings"]
    return {"cache_n": m["cache_n"], "prompt_n": m["prompt_n"], "wall_s": round(t, 2), "lp": lp}
U = lambda t: {"role": "user", "content": t}
def turn(k, n): return [{"role": "assistant", "content": f"Reading part {k}."}, U(f"<tool_result {k}>\n" + text(n) + "\n</tool_result>")]
NOTE = lambda k: [U(f"[status] round {k}: keep going, some older results were dropped.")]
main = [{"role": "system", "content": "You are a coding agent.\n" + text(12000)}, U("Review this project.")]
for k in range(14): main += turn(k, 9500)
more = [turn(20, 3000), turn(21, 3000)]; subs = [([{"role": "system", "content": f"Subagent {i}: search the code."}, U("Find the bug.\n" + text(28000))], [turn(30 + i, 3000), turn(40 + i, 3000)]) for i in range(3)]
out = []
def rec(name, m): r = ask(m); r["name"] = name; out.append(r); print(f"{name:14s} cache_n {r['cache_n']:6d}  prompt_n {r['prompt_n']:6d}  {r['wall_s']:7.2f} s", flush=True)
rec("main", main + NOTE(1))
if side:
    for i, (m, ts) in enumerate(subs):
        rec(f"side{i}", m)
        for t in ts: m = m + t; rec(f"side{i}", m)
main += more[0]; rec("main return", main + NOTE(2)); main += more[1]; rec("main next", main + NOTE(3))
for m in main[3:14:2]: m["content"] = "[dropped]"
rec("main shed", main + NOTE(4))
json.dump(out, open(sys.argv[2], "w"))
