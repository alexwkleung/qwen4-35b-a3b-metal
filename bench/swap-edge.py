#!/usr/bin/env python3
"""swap-edge.py <swap_dir> <binary> <log_prefix> -- slot swap edge cases (filler text, short conversations): 4 subagents taking turns; a state cut in half; checkpoints cut off; kill -9 with
files present. After a damaged file the server must process the prompt again and give the same logprobs as a server that never saw the file."""
import glob, json, os, signal, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); T, BIN, LOG = sys.argv[1:4]; D = os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B")
src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp"))); pos = 0; ok = True
def text(n):
    global pos; t = src[pos:pos + n]; pos += n; return t
def start(tag):
    p = subprocess.Popen([BIN, "-m", D + "/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf", "--ple", D + "/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file", "-ngl", "99", "-c", "65536", "-fa", "on", "-ub", "1024",
        "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "--cache-ram", "0", "--jinja", "--host", "127.0.0.1", "--port", "8085"], stdout=open(f"{LOG}{tag}.server.log", "w"), stderr=subprocess.STDOUT)
    while True:
        try: urllib.request.urlopen("http://127.0.0.1:8085/health", timeout=2); return p
        except Exception: assert p.poll() is None, "server died"; time.sleep(1)
def ask(name, m):
    b = {"messages": m, "max_tokens": 8, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "ignore_eos": True}; t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); c = d["timings"]["cache_n"]
    print(f"  {name:28s} cache_n {c:6d}  prompt_n {d['timings']['prompt_n']:6d}  {time.time() - t:6.1f} s", flush=True); return c, [[(x["id"], x["logprob"]) for x in s["top_logprobs"]] for s in d["choices"][0]["logprobs"]["content"]]
def check(what, v):
    global ok; ok &= bool(v); print(("PASS " if v else "FAIL ") + what, flush=True)
U = lambda t: {"role": "user", "content": t}; turn = lambda k: [{"role": "assistant", "content": f"Part {k}."}, U(f"<tool_result {k}>\n" + text(2500))]; note = lambda k: [U(f"[status] round {k}")]
conv = lambda n: [{"role": "system", "content": f"{n}: coding agent.\n" + text(20000)}, U("Go.\n" + text(18000))]
files = lambda: sorted(glob.glob(T + "/slot-swap-*"), key=os.path.getmtime)
p = start(1); main = conv("Main"); subs = [conv(f"Sub{i}") for i in range(4)]; ask("main", main + note(0))
for i, s in enumerate(subs): ask(f"sub{i} first", s)  # each must pass the 8192-token minimum (run 1 had one of 8068: not saved, by design)
cs = []
for r in range(2):
    for i in range(4): subs[i] += turn(i); cs.append(ask(f"sub{i} round {r}", subs[i])[0])
check("4 interleaved subagents all restored", min(cs) > 7000)
main += turn(9); check("main restored after them", ask("main return", main + note(1))[0] > 7000); check(f"at most 4 files ({len(files())})", len(files()) <= 4)
res = []
for what, cut in (("state cut in half", lambda n: 20 << 20), ("checkpoints cut off", lambda n: n - (10 << 20))):
    subs[0] += turn(1); ask("sub0", subs[0]); f = files()[-1]; n = os.path.getsize(f); os.truncate(f, cut(n)); main += turn(8); c, lp = ask("main, " + what, main + note(2))
    print(f"    {n >> 20} MiB -> {cut(n) >> 20} MiB"); check(what + ": processed again", c == 0); res.append(([dict(x) for x in main + note(2)], lp))
subs[0] += turn(2); ask("sub0", subs[0]); n = len(files()); p.send_signal(signal.SIGKILL); p.wait(); check(f"kill -9 leaves files ({n})", n > 0)
for k, (m, lp) in enumerate(res):
    p = start(2 + k); check("no leftover files once the server is up, before any request", not files()); c, ref = ask("fresh server", m); check(f"case {k}: logprobs identical to a fresh server, {sum(a == b for a, b in zip(lp, ref))}/{len(ref)}", lp == ref and c == 0)
    p.terminate(); p.wait()
print("ALL PASS" if ok else "FAILED")
