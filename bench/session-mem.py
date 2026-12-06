#!/usr/bin/env python3
"""session-mem.py [out.tsv] -- passive memory logger for a real session (2026-12-06).

Why Qwen4 leaves less room for other apps than Inkling at a similar wired total: samples every INTERVAL s (default 10)
  level     kern.memorystatus_level            wired / free / filebacked / compressed  vm_stat, GiB
  swap      vm.swapusage used, GiB             srv_fp   llama-server phys_footprint (footprint -p), GiB
and every TABLE_EVERY samples (default 6, i.e. once a minute) how much of the n-gram table file is resident in RAM
(mincore on a read-only mmap: reads residency without faulting pages in, so it does not change what it measures).
Stop with Ctrl-C or kill. Lines are flushed as written.
env: TABLE (default the Q5_1 table), INTERVAL, TABLE_EVERY
"""
import ctypes, mmap, os, re, subprocess, sys, time
OUT = sys.argv[1] if len(sys.argv) > 1 else time.strftime("session-mem-%Y%m%d-%H%M.tsv")
TABLE = os.environ.get("TABLE", os.path.expanduser("~/llm-models/gguf/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file"))
INTERVAL = float(os.environ.get("INTERVAL", 10)); EVERY = int(os.environ.get("TABLE_EVERY", 6))
PAGE = os.sysconf("SC_PAGE_SIZE"); G = 2 ** 30
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout

def vm():
    s = sh("vm_stat"); v = {}
    for k, pat in (("free", "Pages free"), ("wired", "Pages wired down"), ("filebacked", "File-backed pages"),
                   ("compressed", "Pages occupied by compressor")):
        m = re.search(pat + r":\s+(\d+)", s); v[k] = int(m.group(1)) * PAGE / G if m else float("nan")
    return v

def swap():
    m = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage")); return float(m.group(1)) / 1024 if m else float("nan")

def server_fp():
    pids = sh("pgrep", "-f", "llama-server").split()
    tot = 0.0
    for p in pids:
        m = re.search(r"phys_footprint:\s+([\d.]+)\s*([KMG])B", sh("footprint", "-p", p) or "")
        if m: tot += float(m.group(1)) * {"K": 2**10, "M": 2**20, "G": 2**30}[m.group(2)] / G
    return tot if pids else 0.0

libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

def table_resident():
    """GiB of the table file resident in RAM: libc mmap (read-only, no access) + mincore; never faults pages in."""
    size = os.path.getsize(TABLE); fd = os.open(TABLE, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, 1, 1, fd, 0)          # PROT_READ, MAP_SHARED
        if addr in (None, ctypes.c_void_p(-1).value): return float("nan")
        vec = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
        rc = libc.mincore(addr, size, vec); libc.munmap(addr, size)
    finally:
        os.close(fd)
    return float("nan") if rc != 0 else sum(b & 1 for b in vec.raw) * PAGE / G

with open(OUT, "a") as o:
    o.write("time\tlevel\twired\tfree\tfilebacked\tcompressed\tswap\tsrv_fp\ttable_resident\n"); o.flush()
    i = 0
    while True:
        v = vm(); t = table_resident() if i % EVERY == 0 else float("nan")
        o.write(f"{time.strftime('%H:%M:%S')}\t{sh('sysctl', '-n', 'kern.memorystatus_level').strip()}\t{v['wired']:.2f}\t"
                f"{v['free']:.2f}\t{v['filebacked']:.2f}\t{v['compressed']:.2f}\t{swap():.2f}\t{server_fp():.2f}\t{t:.2f}\n")
        o.flush(); i += 1; time.sleep(INTERVAL)
