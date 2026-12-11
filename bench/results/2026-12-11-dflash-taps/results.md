# DFlash2 with the fixed taps (unsloth PR #544) -- 2026-12-11, bench/dflash-ab.sh
16k ctx, ub 1024, q4_0 KV, greedy (temp 0 / top_k 1), 256 generated tokens, fresh server per arm, 90 s idle between arms.
One binary for every arm (series 0001-0028 + bench/dflash-taps.diff; sha256 in binary.sha256). "old taps" =
`LLAMA_DFLASH2_HC_MEAN=1` (the stream mean before PLE, what the 12-08 run used). Run order: as listed, top to bottom.

| arm | prompt | prefill t/s | decode t/s | drafted / accepted | tokens per pass | text hash | mem level |
|---|---|---|---|---|---|---|---|
| base | code | 226.3 | 25.64 | - | 1.00 | fdfa801c812f | 6 |
| base | novel | 87.5 | 26.81 | - | 1.00 | 46a88d1860e5 | 7 |
| df3 | code | 180.0 | **31.18** | 247 / 172 (70%) | 3.05 | 8eb9fbc416d3 | 3 |
| df3 | novel | 72.5 | 20.87 | 379 / 127 (34%) | 1.98 | 46a88d1860e5 | 3 |
| df3 old taps | code | 203.5 | 22.45 | 342 / 140 (41%) | 2.21 | 8eb9fbc416d3 | 3 |
| df3 old taps | novel | 76.7 | 18.76 | 457 / 101 (22%) | 1.65 | 46a88d1860e5 | 3 |
| df7 | code | 204.7 | 30.94 | 404 / 197 (49%) | 4.34 | 7b05b9c6c185 | 3 |
| df7 | novel | 74.5 | 17.41 | 831 / 134 (16%) | 2.10 | 46a88d1860e5 | 3 |
| df7 old taps | code | 200.4 | 17.14 | 738 / 149 (20%) | 2.39 | 7b05b9c6c185 | 3 |
| df7 old taps | novel | 58.0 | 13.92 | 1009 / 108 (11%) | 1.73 | 46a88d1860e5 | 3 |
| df2 | code | 203.8 | 28.02 | 196 / 156 (80%) | 2.56 | 8eb9fbc416d3 | 3 |
| df2 | novel | 69.4 | 23.64 | 265 / 121 (46%) | 1.90 | 46a88d1860e5 | 3 |
| base | code | 246.3 | 26.38 | - | 1.00 | fdfa801c812f | 10 |
| base | novel | 86.5 | 27.62 | - | 1.00 | 46a88d1860e5 | 11 |

Old and new taps give identical text at the same draft length (only what is drafted changes). Novel text is identical in
every arm; code differs from base at a near-tie word choice in the drafter arms, as on 12-08 (not checked with logprobs).
Implied cost per pass (tokens per pass / t/s): ~96-98 ms at n 3, ~91 at n 2, ~140 at n 7, against 37.3 ms for a plain
step, so break-even is ~2.6 tokens per pass at n 3.
