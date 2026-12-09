# DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2, Q8_0) vs no drafter -- 2026-12-08, bench/dflash-ab.sh
16k ctx, ub 1024, q4_0 KV, greedy (temp 0 / top_k 1), 256 generated tokens, fresh server per arm.
code = rewrite a function from a 2.6k-token C++ excerpt (copy-heavy); novel = rate-limiter design (54-token prompt).

| arm | prompt | prefill t/s | decode t/s | drafted / accepted | tokens per pass | text hash | mem level |
|---|---|---|---|---|---|---|---|
| base | code | 241.5 / 248.7 | 26.29 / 26.24 | - | 1.00 | fdfa801c812f | 10-14 |
| base | novel | 84.5 | 27.01 / 27.00 | - | 1.00 | f1a7260a3931 | 11-15 |
| df7 (Q2_K shortlist head) | code | 208.2 | 15.71 | 777 / 143 (18%) | 2.27 | a17acd99ad98 | 4 |
| df7 (Q2_K shortlist head) | novel | 77.5 | 13.03 | 1012 / 109 (11%) | 1.74 | cdb7b848a152 | 4 |
| h1df7 (Q5_K head trunk) | code | 218.5 | 18.07 | 700 / 154 (22%) | 2.51 | a17acd99ad98 | 3 |
| h1df7 (Q5_K head trunk) | novel | 78.8 | 13.49 | 991 / 112 (11%) | 1.78 | cdb7b848a152 | 3 |
| df3 | code | 228.1 | 20.60 | 363 / 134 (37%) | 2.10 | a17acd99ad98 | 4 |
| df3 | novel | 78.5 | 17.99 | 452 / 104 (23%) | 1.68 | cdb7b848a152 | 5 |
| df2 | code | 231.3 | 21.93 | 254 / 127 (50%) | 1.98 | a17acd99ad98 | 4 |
| df2 | novel | 84.4 | 20.12 | 301 / 103 (34%) | 1.67 | 490f1d88bb72 | 5 |

Greedy text diverges from base at one word choice (~430-490 chars in), then stays coherent; identical across
drafter arms and heads (batched-verify rounding at a near tie, as with MTP; not confirmed with logprobs).
