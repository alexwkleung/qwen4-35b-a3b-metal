# Cost of an n-token batch on top of a cached ~4k-token prompt, served config. /completion with cache_prompt:
# send base (cached), then base + n extra tokens -> prompt_n == n, prompt_ms = that batch.
import json, urllib.request, statistics
def post(path, body):
    r = urllib.request.Request("http://127.0.0.1:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
base = post("/tokenize", {"content": open("/Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp/tools/server/server.cpp").read()[:16000]})["tokens"]
extra = post("/tokenize", {"content": " the quick brown fox jumps over the lazy dog again and again"})["tokens"]
res = {}
for rep in range(4):
    for n in (1, 2, 3, 5, 9):
        post("/completion", {"prompt": base, "n_predict": 0, "cache_prompt": True})
        t = post("/completion", {"prompt": base + extra[:n], "n_predict": 1, "cache_prompt": True})["timings"]
        if t["prompt_n"] == n: res.setdefault(n, []).append(t["prompt_ms"])
d = post("/completion", {"prompt": base, "n_predict": 64, "cache_prompt": True, "temperature": 0})["timings"]
print("base", len(base), "tokens; decode", round(d["predicted_ms"] / d["predicted_n"], 1), "ms/token")
for n, v in sorted(res.items()): print(f"batch {n}: median {statistics.median(v):.1f} ms  {[round(x,1) for x in v]}")
