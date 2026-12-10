#!/usr/bin/env python3
"""note-replay.py <out.tsv> -- reika's request pattern against a server on :8085, with filler text (llama.cpp source). Prompt sizes follow one real session (TRACE,
sizes only). Append-only until the first shed; a drop in size = a shed (oldest tool payloads become stubs); from the first shed on, every request ends with a
temporary user note that is absent from the next one. The model's own 8-token replies go back into the history, so plain appends really are appends."""
import glob, json, os, statistics as st, sys, urllib.request
TRACE = [6204, 7815, 8332, 12123, 17568, 19295, 20913, 26311, 28986, 29611, 30936, 31469, 33423, 34665, 41972, 43439, 43946, 44104, 45041, 45615, 47548, 48185, 50518, 51548,
  51744, 52708, 55319, 35267, 36170, 38473, 42368, 45183, 46784, 47715, 48675, 50163, 51770, 52801, 53399, 53680, 54605, 55193, 55458, 56381, 39618, 40701, 41403, 41748, 42703,
  42959, 44288, 44868, 45175, 45340, 45445, 45558, 46601, 48295, 55034, 36675]
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp"))); pos = 0
def post(path, b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085" + path, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
def ntok(s): return len(post("/tokenize", {"content": s})["tokens"])
def text(n):
    global pos
    if n <= 0: return "ok"
    s = SRC[pos:pos + 8 * n]; ids = post("/tokenize", {"content": s})["tokens"][:n]; s = post("/detokenize", {"tokens": ids})["content"]; pos += len(s); return s
H = [{"role": "system", "content": text(4000)}, {"role": "user", "content": "Task: review this code.\n" + text(TRACE[0] - 4050)}]
out = open(sys.argv[1], "w"); out.write("round\tkind\tprompt\tcache_n\tprompt_n\tnew\treread\tprompt_s\n"); R = []; prevP = prevG = 0; size = {}; shed = False
for i, target in enumerate(TRACE):
    kind = "first" if i == 0 else "note" if shed else "append"
    if i:
        if target < TRACE[i - 1]:
            kind = "shed"; shed = True; est = prevP + prevG
            for k, m in enumerate(H):
                if est <= target - 300: break
                if m["role"] == "tool" and size.get(k, 0) > 100: est -= size[k] - 8; m["content"] = "[output dropped, re-run the call]"; size[k] = 8
            add = 200
        else: add = target - TRACE[i - 1] - 20
        H.append({"role": "tool", "tool_call_id": f"c{i}", "content": text(add)}); size[len(H) - 1] = max(add, 1)
    msgs = H + ([{"role": "user", "content": f"[auto-generated, not user input] round {i}\n" + "dropped outputs: " + ", ".join(f"c{j}" for j in range(i, i + 60))}] if shed else [])
    d = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}); t = d["timings"]
    P = t["prompt_n"] + t["cache_n"]; re_ = 0 if i == 0 else max(0, min(prevP + prevG, P) - t["cache_n"])
    R.append((kind, t["prompt_n"], re_, t["prompt_ms"] / 1000, t["cache_n"])); row = (i, kind, P, t["cache_n"], t["prompt_n"], P - prevP, re_, round(t["prompt_ms"] / 1000, 1))
    out.write("\t".join(map(str, row)) + "\n"); out.flush(); prevP, prevG = P, t["predicted_n"]
    H.append({"role": "assistant", "content": d["choices"][0]["message"]["content"] or "ok"})
for k in ("append", "note", "shed"):
    v = [r for r in R if r[0] == k]
    print(f"  {k:6s} n {len(v):2d}  re-read median {st.median(r[2] for r in v):6.0f}  total {sum(r[2] for r in v):7d}  prefill {sum(r[3] for r in v):6.0f} s  restored from 0: {sum(r[4] < 50 for r in v)}")
print(f"  all prompt tokens processed {sum(r[1] for r in R)}  prefill {sum(r[3] for r in R):.0f} s")
