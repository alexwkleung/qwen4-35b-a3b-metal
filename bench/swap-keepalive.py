#!/usr/bin/env python3
"""swap-keepalive.py <out_dir> -- slot swap (patch 0024) with a short residency keep-alive (2026-12-14). Served config, one server per arm:
  ref      main conversation (~20k tokens), 20 s pause, main continues            (never leaves the slot)
  ka180    main, an unrelated request (main is saved to the SSD), 20 s pause, main continues (read back)
  ka5      the same with GGML_METAL_RESIDENCY_KEEP_ALIVE_S=5: the weights unwire during the pause
  ka5press the same, and another process takes 6 GiB during the pause (weights and the swap file evicted)
The continuation's top-20 logprobs (8 greedy tokens) must equal ref's. Prints the wall time of the return. A guard kills the server below memory level 5."""
import glob, json, os, subprocess, sys, tempfile, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); D = os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B")
BIN = HERE + "/../llama.cpp/build/bin/llama-server"; src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp")))
level = lambda: int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
wired = lambda: int(subprocess.run("vm_stat | awk '/wired down/ {print $4*16384}'", shell=True, capture_output=True, text=True).stdout or 0) / 2**30
U = lambda t: {"role": "user", "content": t}
main = [{"role": "system", "content": "Main: coding agent.\n" + src[:30000]}, U("Go.\n" + src[30000:62000])]
side = [{"role": "system", "content": "Sub: coding agent.\n" + src[200000:203000]}, U("Go.\n" + src[203000:206000])]
ret  = main + [{"role": "assistant", "content": "Part 1."}, U("<tool_result 1>\n" + src[62000:64500])]
def ask(name, m):
    b = {"messages": m, "max_tokens": 8, "temperature": 0, "logprobs": True, "top_logprobs": 20, "cache_prompt": True, "ignore_eos": True}; t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); c = d["timings"]
    print(f"  {name:12s} cache_n {c['cache_n']:6d}  prompt_n {c['prompt_n']:6d}  wall {time.time() - t:6.2f} s  (prompt {c['prompt_ms']/1000:.2f} s)", flush=True)
    return c["cache_n"], [[(x["id"], x["logprob"]) for x in s["top_logprobs"]] for s in d["choices"][0]["logprobs"]["content"]]
res = {}
for arm in ("ref", "ka180", "ka5", "ka5press"):
    T = tempfile.mkdtemp(); env = dict(os.environ, GGML_METAL_FA_SPARSE_MMA="1", LLAMA_HEAD_EXACT=D + "/head/Qwen4-35B-A3B-head-Q5_K.gguf", LLAMA_HEAD_N="256", LLAMA_HEAD_CACHE="16384",
        LLAMA_HEAD_GUARD="3.5", LLAMA_SLOT_SWAP=T, LLAMA_CKPT_SPREAD="0", LLAMA_CKPT_PIN="1", LLAMA_CKPT_ALL_MSGS="1", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="1024", LLAMA_ARG_CTX_CHECKPOINTS="8",
        GGML_METAL_RESIDENCY_KEEP_ALIVE_S="5" if arm.startswith("ka5") else "180")
    print(f"== {arm}  (level {level()}, wired {wired():.2f} GiB)", flush=True)
    p = subprocess.Popen([BIN, "-m", D + "/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf", "--ple", D + "/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file", "-ngl", "99", "-c", "65536", "-fa", "on",
        "-ub", "1024", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "--cache-ram", "0", "--jinja", "--host", "127.0.0.1", "--port", "8085"], env=env, stdout=open(f"{OUT}/{arm}.server.log", "w"), stderr=subprocess.STDOUT)
    def guard():
        while p.poll() is None:
            if level() < 5: print("GUARD: level < 5, killing", flush=True); subprocess.run(["pkill", "-f", "keepalive-press.py"]); p.kill()
            time.sleep(1)
    threading.Thread(target=guard, daemon=True).start()
    while True:
        try: urllib.request.urlopen("http://127.0.0.1:8085/health", timeout=2); break
        except Exception: assert p.poll() is None, "server died"; time.sleep(1)
    try:
        ask("main", main)
        if arm != "ref": ask("side", side)
        time.sleep(14); print(f"  after 14 s idle: wired {wired():.2f} GiB, level {level()}", flush=True)
        if arm == "ka5press": subprocess.run([sys.executable, HERE + "/keepalive-press.py", "6", "6"])
        else: time.sleep(6)
        res[arm] = ask("main return", ret); print(f"  end: level {level()}, swap {subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout.split()[5]}", flush=True)
    finally:
        p.terminate(); p.wait()
        for l in open(f"{OUT}/{arm}.server.log", errors="replace"):
            if "slot swap" in l: print("  " + l[l.index("slot swap"):].rstrip())
        for f in glob.glob(T + "/*"): os.remove(f)
        os.rmdir(T)
    time.sleep(60)
for arm in ("ka180", "ka5", "ka5press"):
    if arm in res and "ref" in res:
        same = sum(a == b for a, b in zip(res[arm][1], res["ref"][1])); print(f"{arm}: logprob steps identical to ref {same}/{len(res['ref'][1])}, cache_n {res[arm][0]} (ref {res['ref'][0]})")
