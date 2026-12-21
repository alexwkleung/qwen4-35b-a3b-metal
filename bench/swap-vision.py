#!/usr/bin/env python3
"""swap-vision.py <out_dir> [new_bin] [old_bin] -- slot swap (0024) with a vision projector loaded (patch 0042).
Chats: 'text' (no image) and 'image' (an image in the first message, another one added on turn 3), ~6k tokens each. Between turns a harness-style
image-description request takes the only slot. Arms, a fresh server each:
  plain  new build, no interruptions (the reference)
  swap   new build, interrupted      -> must reuse the chat and give the same tokens and top-10 logprobs as 'plain'
  old    old build, interrupted      -> what happens without the patch (skipped if no old_bin)
Guard kills the server below memory level 4."""
import base64, glob, io, json, os, subprocess, sys, tempfile, threading, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); D = os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B")
NEW = sys.argv[2] if len(sys.argv) > 2 else HERE + "/../llama.cpp/build/bin/llama-server"
src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp")))
level = lambda: int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
U = lambda t, *im: {"role": "user", "content": [{"type": "text", "text": t}] + list(im) if im else t}; A = lambda t: {"role": "assistant", "content": t}
def img(word, color):
    i = Image.new("RGB", (512, 384), "white"); d = ImageDraw.Draw(i); d.rectangle((30, 30, 200, 200), fill=color)
    d.text((230, 250), word, fill="black", font=ImageFont.load_default(60)); b = io.BytesIO(); i.save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
I1, I2, I3 = img("KIWI 42", "red"), img("PLUM 77", "blue"), img("FIG 13", "green")
helper = lambda: [{"role": "system", "content": "Describe images."}, U("Describe this image in one line.", I3)]
def chat(kind):
    s = [{"role": "system", "content": "Coding agent.\n" + src[:6000]}]; k = 40000 if kind == "text" else 80000
    t1 = s + [U(f"Task.\n{src[k:k + 16000]}\nReply OK.", *([I1] if kind == "image" else []))]
    t2 = t1 + [A("OK."), U("What word and number are in the image? Then continue." if kind == "image" else "Name one function in that code.")]
    t3 = t2 + [A("KIWI 42." if kind == "image" else "Several."), U("What word and number are in this new image?", I2) if kind == "image" else U("Name another one.")]
    return t1, t2, t3
def arm(name, binary, interrupt):
    T = tempfile.mkdtemp(); res = {}
    env = dict(os.environ, LLAMA_HEAD_EXACT=D + "/head/Qwen4-35B-A3B-head-Q5_K.gguf", LLAMA_HEAD_N="256", LLAMA_HEAD_CACHE="16384", LLAMA_HEAD_GUARD="3.5", LLAMA_SLOT_SWAP=T,
        LLAMA_CKPT_PIN="1", LLAMA_CKPT_ALL_MSGS="1", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="1024", LLAMA_ARG_CTX_CHECKPOINTS="8", GGML_METAL_RESIDENCY_KEEP_ALIVE_S="5")
    p = subprocess.Popen([binary, "-m", D + "/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf", "--ple", D + "/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file",
        "--mmproj", D + "/mmproj/mmproj-F16.gguf", "--no-mmproj-offload", "--image-max-tokens", "1024", "-ngl", "99", "-c", "16384", "-fa", "on", "-ub", "1024", "-ctk", "q4_0", "-ctv", "q4_0",
        "-np", "1", "--cache-ram", "0", "--jinja", "--host", "127.0.0.1", "--port", "8085"], env=env, stdout=open(f"{OUT}/{name}.log", "w"), stderr=subprocess.STDOUT)
    def guard():
        while p.poll() is None:
            if level() < 4: print("GUARD: level < 4, killing", flush=True); p.kill()
            time.sleep(0.5)
    threading.Thread(target=guard, daemon=True).start()
    def ask(tag, m, n=12):
        b = {"messages": m, "max_tokens": n, "temperature": 0, "cache_prompt": True, "logprobs": True, "top_logprobs": 10, "chat_template_kwargs": {"enable_thinking": False}}; t = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))
        c = r["choices"][0]; g = r["timings"]
        print(f"  {tag:16s} reused {g['cache_n']:5d}  read {g['prompt_n']:5d}  {time.time() - t:5.1f} s  {c['message']['content'][:45]!r}", flush=True)
        return g["cache_n"], [[(x["id"], x["logprob"]) for x in k["top_logprobs"]] for k in c["logprobs"]["content"]]
    try:
        while True:
            try: urllib.request.urlopen("http://127.0.0.1:8085/health", timeout=2); break
            except Exception: assert p.poll() is None, "server died"; time.sleep(1)
        print(f"== {name}, level {level()}", flush=True)
        for kind in ("text", "image"):
            for i, t in enumerate(chat(kind), 1):
                res[kind, i] = ask(f"{kind} turn {i}", t)
                if interrupt and i < 3: ask("  image request", helper(), 24)
    finally:
        p.terminate(); p.wait()
        for l in open(f"{OUT}/{name}.log", errors="replace"):
            if "slot swap" in l: print("  " + l[l.index("slot swap"):].rstrip())
        for f in glob.glob(T + "/*"): os.remove(f)
        os.rmdir(T)
    return res
ref = arm("plain", NEW, False); new = arm("swap", NEW, True)
if len(sys.argv) > 3: arm("old", sys.argv[3], True)
ok = True
for k in ref:
    a, b = ref[k][1], new[k][1]; same = a == b
    d = max((abs(x[1] - y[1]) for p, q in zip(a, b) for x, y in zip(p, q)), default=0)
    print(f"{k[0]} turn {k[1]}: logprobs {'IDENTICAL' if same else f'DIFFER (max {d:.4f}, same tokens {[p[0][0] for p in a] == [q[0][0] for q in b]})'}, reused {ref[k][0]} plain / {new[k][0]} swap")
    ok &= same and (k[1] == 1 or new[k][0] > 4000)
print("PASS" if ok else "FAIL"); sys.exit(not ok)
