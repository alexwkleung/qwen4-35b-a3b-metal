# DFlash2 at the served config (64k, card sampler, thinking on) -- 2026-12-11, ABORTED BY AN OOM CRASH
bench/dflash-ab.sh CTX=65536 NPRED=768 GREEDY=0, planned arms base df3 df2 base df3 df2 base; same binary as
../2026-12-11-dflash-taps. Swap was already 5.3 GB from the greedy run before it started.

| arm | prompt | prefill t/s | decode t/s | mem level |
|---|---|---|---|---|
| base | code | 225.7 | 25.87 (494 tokens) | 4 |
| base | novel | 69.5 | 26.67 (768 tokens) | 4 |

df3: within ~3 min of the server starting, kern.memorystatus_level fell 86 -> 0 and swap rose 5.3 -> 6.4 GB (mem.log, 5 s
samples); the Mac then crashed (OOM). No df3 request completed. mem.log was a logger, not a guard.
