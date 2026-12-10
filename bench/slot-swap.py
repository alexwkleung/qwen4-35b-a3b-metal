#!/usr/bin/env python3
"""slot-swap.py <server_pid> -- can a 45k conversation go to the SSD and come back exactly? Same continuation from the live state (ref) and from restored ones: top-20 logprobs
of 16 greedy tokens. 'append' continues the prompt; 'rewind' drops its last 3 tokens, so it needs a saved context checkpoint. Samples the memory level during save/restore."""
import glob, json, os, subprocess, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); pid = sys.argv[1]; N = int(os.environ.get("N", "45000"))
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8085" + p, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600))
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
src = "\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(HERE + "/../llama.cpp/src/*.cpp")))
ids = post("/tokenize", {"content": src[:N * 6]})["tokens"]; P, Q, Q2, SIDE = ids[:N], ids[N:N + 200], ids[N + 300:N + 500], ids[N + 1000:N + 6000]; assert len(SIDE) == 5000
def gen(p, n=16):
    d = post("/completion", {"prompt": p, "n_predict": n, "temperature": 0, "n_probs": 20, "cache_prompt": True, "ignore_eos": True}); t = d["timings"]
    return [[(x["id"], x["logprob"]) for x in s["top_logprobs"]] for s in d["completion_probabilities"]], t["cache_n"], t["prompt_n"], t["prompt_ms"] / 1000
def slot(act):
    lv = []; stop = threading.Event()
    def w():
        while not stop.is_set(): lv.append(int(sh("sysctl", "-n", "kern.memorystatus_level"))); time.sleep(.05)
    before = int(sh("sysctl", "-n", "kern.memorystatus_level")); th = threading.Thread(target=w); th.start(); t = time.time(); r = post(f"/slots/0?action={act}", {"filename": "main.bin"}); t = time.time() - t; stop.set(); th.join()
    print(f"{act}: {t:.2f} s, {(r.get('n_written') or r.get('n_read'))/2**20:.0f} MiB, level {before} -> min {min(lv)}, swap {sh('sysctl', '-n', 'vm.swapusage').split()[5]}", flush=True)
def cmp(name, a, b):
    same = sum(x == y for x, y in zip(a[0], b[0])); print(f"{name}: steps bit-identical {same}/{len(a[0])}, cache_n {a[1]} vs {b[1]}, prompt_n {a[2]} vs {b[2]}", flush=True)
r = gen(P, 1); print(f"fill {r[2]} tokens {r[3]:.0f} s", flush=True)
slot("save"); A = gen(P + Q); B = gen(P[:-3] + Q2)
slot("restore"); cmp("append, restored", A, gen(P + Q)); slot("restore"); cmp("rewind, restored", B, gen(P[:-3] + Q2))
s = gen(SIDE, 64); print(f"side conversation {s[2]} tokens, cache_n {s[1]}", flush=True)
slot("restore"); cmp("append, restored after a side conversation", A, gen(P + Q)); cmp("sanity: different text must differ", A, B)
