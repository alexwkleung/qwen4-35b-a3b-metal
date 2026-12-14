"""keepalive-press.py GIB HOLD_S: touch GIB of anonymous memory in 256 MiB steps (stops early if the memory level falls
below 8), hold it HOLD_S seconds, free it. Used by keepalive-probe.sh to evict unwired weight pages."""
import sys, time, subprocess, os
gib, hold = float(sys.argv[1]), float(sys.argv[2]); blocks = []
for i in range(int(gib * 4)):
    if int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_level"])) < 8: print("  press: stopped early at", i / 4, "GiB"); break
    blocks.append(bytearray(os.urandom(1 << 20) * 256))
print(f"  press: holding {len(blocks)/4:.2f} GiB"); time.sleep(hold)
