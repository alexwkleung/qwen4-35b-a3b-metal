#!/usr/bin/env python3
"""swap-shared.py <out_dir> -- does slot swap (patch 0024) fire when the interrupting request shares its opening with the main conversation, as a reika subagent does
(same system prompt and tool list, different task)? 2026-12-14: a real session re-read 44.6k tokens after a subagent run. One server, -c 24576 (the logic does not depend on ctx):
  main (system S + task + one turn) -> subagent 1 (2 requests) -> subagent 2 -> main continues -> main with its first tool result shed.   side 'distinct': its own system prompt.   side 'shared': the same S (~3k tokens), different task.
Then: a long conversation must survive 5 short ones (2,000-token minimum, shortest file dropped first, patch 0035). Prints cache_n of each request and the server's "slot swap" lines. Guard kills the server below memory level 6."""
import glob, json, os, subprocess, sys, tempfile, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); D = os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B")
BIN = os.environ.get("BIN", HERE + "/../llama.cpp/build/bin/llama-server"); src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp")))
level = lambda: int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
U = lambda t: {"role": "user", "content": t}; S = "Coding agent.\n" + src[:10000]; pos = 20000
def text(n):
    global pos; t = src[pos:pos + n]; pos += n; return t
def ask(name, m):
    b = {"messages": m, "max_tokens": 8, "temperature": 0, "cache_prompt": True, "ignore_eos": True}; t = time.time()
    c = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))["timings"]
    print(f"  {name:22s} cache_n {c['cache_n']:6d}  prompt_n {c['prompt_n']:6d}  wall {time.time() - t:6.1f} s", flush=True); return c["cache_n"]
T = tempfile.mkdtemp(); env = dict(os.environ, GGML_METAL_FA_SPARSE_MMA="1", LLAMA_HEAD_EXACT=D + "/head/Qwen4-35B-A3B-head-Q5_K.gguf", LLAMA_HEAD_N="256", LLAMA_HEAD_CACHE="16384", LLAMA_HEAD_GUARD="3.5",
    LLAMA_SLOT_SWAP=T, LLAMA_CKPT_SPREAD="0", LLAMA_CKPT_PIN="1", LLAMA_CKPT_ALL_MSGS="1", LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT="1024", LLAMA_ARG_CTX_CHECKPOINTS="8", GGML_METAL_RESIDENCY_KEEP_ALIVE_S="5")
p = subprocess.Popen([BIN, "-m", D + "/head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf", "--ple", D + "/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file", "-ngl", "99", "-c", "24576", "-fa", "on",
    "-ub", "1024", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "--cache-ram", "0", "--jinja", "--host", "127.0.0.1", "--port", "8085"], env=env, stdout=open(f"{OUT}/server.log", "w"), stderr=subprocess.STDOUT)
def guard():
    while p.poll() is None:
        if level() < 6: print("GUARD: level < 6, killing", flush=True); p.kill()
        time.sleep(0.5)
threading.Thread(target=guard, daemon=True).start()
try:
    while True:
        try: urllib.request.urlopen("http://127.0.0.1:8085/health", timeout=2); break
        except Exception: assert p.poll() is None, "server died"; time.sleep(1)
    print(f"loaded, level {level()}", flush=True)
    A = lambda k: [{"role": "assistant", "content": f"Part {k}."}, U(f"<tool_result {k}>\n" + text(2500))]
    for kind in ("distinct", "shared"):
        main = [{"role": "system", "content": S}, U(f"Task {kind}.\n" + text(30000))] + A(1)
        sub = lambda i: [{"role": "system", "content": S if kind == "shared" else f"Other agent {i}.\n" + text(10000)}, U(f"Subtask {kind} {i}.\n" + text(9000))]
        print(f"== side requests with a {kind} opening", flush=True); ask("main", main); s1 = sub(1); ask("sub 1", s1); s1 += A(2); ask("sub 1, next turn", s1)
        s2 = sub(2); ask("sub 2 (new)", s2)
        main += A(3); c = ask("main continues", main); ok = c > 8000; print(f"  -> main {'RESTORED' if ok else 'RE-READ FROM ' + str(c)}", flush=True)
        shed = main[:2] + [main[2], U("<tool_result 1>\n[dropped]")] + main[4:] + A(4); c = ask("main, first result shed", shed); print(f"  -> shed kept {c} (a shed must not be saved as another conversation)", flush=True)
    print("== 5 short unrelated conversations (~2.5k tokens each) while a long one is saved: 4 files at most, the long one must stay", flush=True)
    main = [{"role": "system", "content": S}, U("Task long.\n" + text(30000))] + A(5); ask("main", main)
    for i in range(5): ask(f"short {i}", [{"role": "system", "content": f"Helper {i}."}, U(f"Note {i}.\n" + text(9000))])
    print(f"  files: {len(glob.glob(T + '/*'))}", flush=True); main += A(6); c = ask("main continues", main); print(f"  -> main {'RESTORED' if c > 8000 else 'RE-READ FROM ' + str(c)}", flush=True)
finally:
    p.terminate(); p.wait()
    for l in open(f"{OUT}/server.log", errors="replace"):
        if "slot swap" in l: print("  " + l[l.index("slot swap"):].rstrip())
    for f in glob.glob(T + "/*"): os.remove(f)
    os.rmdir(T)
