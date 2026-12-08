#!/bin/bash
# Do n-gram (PLE) table page faults stall prefill? (2026-12-07) Served config, cache_prompt off so every request prefills
# fully. Texts A, B, C, D (~8k tokens each, disjoint public source). Order: A B (cold rows) A B (warm: same tokens, same
# rows now in the page cache) C D (cold) C D (warm), 90 s idle before each so heat stays level. Logs prefill t/s, the
# server's disk page-ins (proc_pid_rusage) and thermal state per request.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R=${R:-$HERE/bench/results/2026-12-07-ple-warm}; mkdir -p "$R"
D=~/llm-models/gguf/Qwen4-35B-A3B/head
export LLAMA_HEAD_EXACT=$D/Qwen4-35B-A3B-head-Q5_K.gguf LLAMA_HEAD_N=256 LLAMA_HEAD_CACHE=16384 LLAMA_HEAD_GUARD=3.5 GGML_METAL_FA_SPARSE_MMA=1
"$HERE/llama.cpp/build/bin/llama-server" -m $D/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-00001-of-00002.gguf \
    --ple ~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file -ngl 99 -c 65536 -fa on -ub 512 \
    -ctk q4_0 -ctv q4_0 -np 1 --cache-ram 0 --host 127.0.0.1 --port 8080 > "$R/server.log" 2>&1 &
SP=$!
for _ in $(seq 300); do curl -sf localhost:8080/health >/dev/null && break; sleep 1; done
cat "$HERE"/llama.cpp/src/*.cpp "$HERE"/llama.cpp/common/*.cpp > "$R/corpus.txt"
python3 - "$R" "$HERE/tools/thermal-state" $SP <<'PY' | tee "$R/log.md"
import ctypes, json, subprocess, sys, time, urllib.request
R, TH, pid = sys.argv[1], sys.argv[2], int(sys.argv[3])
class RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in ("u","s","a","b","pageins","w","r","f","st","ex")]
libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
def pageins():
    r = RU(); libc.proc_pid_rusage(pid, 0, ctypes.byref(r)); return r.pageins
def post(p, b):
    r = urllib.request.Request("http://127.0.0.1:8080" + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=7200))
th = lambda: subprocess.run([TH], capture_output=True, text=True).stdout.strip()
corpus = open(f"{R}/corpus.txt").read()
texts = {k: post("/tokenize", {"content": corpus[o:o + 40000]})["tokens"][:8000] for k, o in
         (("A", 0), ("B", 300000), ("C", 600000), ("D", 900000))}
print(f"# ple warm/cold {time.strftime('%F %T')}")
for k, state in (("A","cold"),("B","cold"),("A","warm"),("B","warm"),("C","cold"),("D","cold"),("C","warm"),("D","warm")):
    time.sleep(90); s = th(); p0 = pageins()
    t = post("/completion", {"prompt": texts[k], "n_predict": 1, "cache_prompt": False})["timings"]
    dp = pageins() - p0
    print(f"- {k} {state}: {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s, page-ins {dp} ({dp/t['prompt_n']:.2f}/tok), thermal {s}")
PY
kill $SP; wait $SP 2>/dev/null; echo DONE
