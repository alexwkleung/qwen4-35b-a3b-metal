#!/usr/bin/env python3
"""head-exact.py gen <out.json> | cmp <a.json> <b.json> -- see head-exact.sh."""
import json, sys, urllib.request

PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration like P3DT4H12M into seconds. Include edge cases.",
    "Explain why a hybrid recurrent model makes speculative decoding rollback expensive, in three short paragraphs.",
    "Here is a bug report: 'the router returns 502 after a model swap when the client streams'. List likely causes and how to check each.",
    "Translate into French, keeping the technical terms: 'The KV cache is quantized to 4 bits, which halves its memory footprint.'",
    "In TypeScript, write a debounce helper with a cancel() method and explain one subtle pitfall.",
    "What is 17 * 23 + 144 / 12? Show the steps briefly.",
]


def gen(out):
    res = []
    for p in PROMPTS:
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 128, "temperature": 0, "logprobs": True,
                "top_logprobs": 20, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
        req = urllib.request.Request("http://localhost:8080/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=900))
        steps = [[(t["token"], t["logprob"]) for t in s["top_logprobs"]] for s in r["choices"][0]["logprobs"]["content"]]
        res.append({"text": r["choices"][0]["message"]["content"], "steps": steps})
    json.dump(res, open(out, "w"))


def cmp(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    same_text = n = same_set = 0; worst = 0.0; diverged = []
    for i, (x, y) in enumerate(zip(A, B)):
        same_text += x["text"] == y["text"]
        for j, (sx, sy) in enumerate(zip(x["steps"], y["steps"])):
            if j and x["steps"][j - 1][0][0] != y["steps"][j - 1][0][0]:
                diverged.append((i, j)); break               # different token chosen before: contexts differ now
            n += 1
            dx = {t: lp - sx[0][1] for t, lp in sx}; dy = {t: lp - sy[0][1] for t, lp in sy}
            if set(dx) == set(dy):
                same_set += 1; worst = max(worst, max(abs(dx[t] - dy[t]) for t in dx))
    print(f"{a.split('/')[-1]} vs {b.split('/')[-1]}: identical text {same_text}/{len(A)}; steps compared {n}; "
          f"same top-20 set {same_set}/{n}; worst |logprob gap diff| over same-set steps {worst:.2e}; "
          f"diverged at {diverged}")


if __name__ == "__main__":
    {"gen": lambda: gen(sys.argv[2]), "cmp": lambda: cmp(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
