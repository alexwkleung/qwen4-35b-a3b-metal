#!/usr/bin/env python3
"""session-attrib.py <session.jsonl> <server_pid> <out.tsv> [max_turns]

Long-session slowdown attribution (2026-12-07). Replays a real reika session turn by turn against a running llama-server
(:8080): each request = the history so far (tool calls flattened to text, tool results as user messages, reasoning kept
as reasoning_content), generating up to 600 tokens at the server's sampler. Old tool payloads are dropped in blocks when
the prompt estimate passes BUDGET tokens (a crude stand-in for reika's shedding). Per turn it logs timings, the server's
disk page-ins (proc_pid_rusage), macOS thermal state, memory level, swap and wired -- NUMBERS ONLY: no session text or
generated text is written (session data never leaves the machine or enters the repo).
"""
import ctypes, json, os, subprocess, sys, time, urllib.request
sess, pid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
MAXT = int(sys.argv[4]) if len(sys.argv) > 4 else 60
BUDGET = int(os.environ.get("BUDGET", "56000"))
THERM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "thermal-state")

class RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in
        ("user", "system", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired", "resident", "footprint", "start", "exit")]
libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
def rusage():
    r = RU(); libc.proc_pid_rusage(pid, 0, ctypes.byref(r)); return r
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout.strip()
def wired():
    for l in sh("vm_stat").splitlines():
        if "wired down" in l: return int(l.split()[-1].rstrip(".")) * 16384 / 2**30
def post(path, body):
    r = urllib.request.Request("http://127.0.0.1:8080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))

L = [json.loads(l) for l in open(sess).read().splitlines()[1:]]
L = [m for m in L if not m.get("nested") and not m.get("meta") and m.get("role") in ("user", "assistant", "tool")]
hist = []; ntok_est = 0; turn = 0
f = open(out, "w")
f.write("turn\tt\tprompt_n\tcache_n\tdepth\tpp_tps\tgen_n\ttg_tps\ttg_ms\tpageins\tpageins_per_gen_tok\tthermal\tlevel\tswap_mb\twired_gib\tdropped\n")
t_start = time.time(); dropped = 0
for m in L:
    if m["role"] == "assistant":
        turn += 1
        if turn > MAXT: break
        while ntok_est > BUDGET:          # shed: drop the oldest 4 un-dropped tool payloads
            k = 0
            for h in hist:
                if h.get("_tool") and not h.get("_dropped"):
                    ntok_est -= len(h["content"]) // 3; h["content"] = "[tool result dropped]"; h["_dropped"] = True
                    dropped += 1; k += 1
                    if k == 4: break
            if k == 0: break
        msgs = [{"role": h["role"], "content": h["content"], **({"reasoning_content": h["rc"]} if h.get("rc") else {})} for h in hist]
        r0 = rusage().pageins
        res = post("/v1/chat/completions", {"messages": msgs or [{"role": "user", "content": "hi"}], "max_tokens": int(os.environ.get("MAXTOK", "600"))})
        t = res["timings"]; dp = rusage().pageins - r0
        depth = t["prompt_n"] + t.get("cache_n", 0)
        row = [turn, round(time.time() - t_start), t["prompt_n"], t.get("cache_n", 0), depth, round(t["prompt_per_second"], 1),
               t["predicted_n"], round(t["predicted_per_second"], 2), round(t["predicted_ms"] / max(1, t["predicted_n"]), 1),
               dp, round(dp / max(1, t["predicted_n"]), 2), sh(THERM), sh("sysctl", "-n", "kern.memorystatus_level"),
               sh("sysctl", "-n", "vm.swapusage").split()[5].rstrip("M"), round(wired(), 2), dropped]
        f.write("\t".join(map(str, row)) + "\n"); f.flush()
        print(*row, sep="\t", flush=True)
        calls = "".join(f"\n[tool call] {json.dumps(c, ensure_ascii=False)[:2000]}" for c in (m.get("toolCalls") or []))
        hist.append({"role": "assistant", "content": (m.get("content") or "") + calls, "rc": m.get("reasoning") or ""})
        ntok_est += (len(hist[-1]["content"]) + len(hist[-1]["rc"])) // 3
    else:
        txt = m.get("content") or ""
        tool = m["role"] == "tool"
        if tool: txt = "[tool result]\n" + (m.get("payload") or m.get("rendered") or txt)
        if hist and hist[-1]["role"] == "user" and not hist[-1].get("_dropped"):
            hist[-1]["content"] += "\n\n" + txt; hist[-1]["_tool"] = hist[-1].get("_tool") or tool
        else:
            hist.append({"role": "user", "content": txt, "_tool": tool})
        ntok_est += len(txt) // 3
