# head cache 64k 2026-12-07 16:37:45, level 86, swap 161.56M, wired idle 1.51 GiB
- 1 c16384: prefill 8161 tok 220.3 t/s | sampled decode 26.79 t/s (600 tok) [wired load 12.45 / after 12.52 GiB, level 12, swap 161.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 190.9 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 898.5 us/row (top-N 64.6, exact rows 639.3), mean candidates 507, faults/row major 19.8 minor 7.2, cache hit 85.5%
- 2 c65536: prefill 8161 tok 220.5 t/s | sampled decode 26.75 t/s (600 tok) [wired load 12.47 / after 12.50 GiB, level 12, swap 153.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 198.2 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 967.3 us/row (top-N 65.7, exact rows 699.7), mean candidates 507, faults/row major 20.0 minor 15.8, cache hit 86.0%
- 3 c131072: prefill 8161 tok 220.5 t/s | sampled decode 26.08 t/s (600 tok) [wired load 12.43 / after 12.46 GiB, level 12, swap 153.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 212.8 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 1139.9 us/row (top-N 115.4, exact rows 805.1), mean candidates 507, faults/row major 19.7 minor 26.9, cache hit 86.0%
- 4 c131072: prefill 8161 tok 220.2 t/s | sampled decode 26.80 t/s (600 tok) [wired load 12.51 / after 12.40 GiB, level 12, swap 153.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 187.8 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 942.9 us/row (top-N 63.9, exact rows 687.2), mean candidates 507, faults/row major 19.8 minor 26.7, cache hit 86.0%
- 5 c65536: prefill 8161 tok 220.1 t/s | sampled decode 26.21 t/s (600 tok) [wired load 12.32 / after 12.37 GiB, level 13, swap 153.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 204.9 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 1120.2 us/row (top-N 125.8, exact rows 782.9), mean candidates 507, faults/row major 19.7 minor 15.8, cache hit 86.0%
- 6 c16384: prefill 8161 tok 220.1 t/s | sampled decode 26.06 t/s (600 tok) [wired load 12.30 / after 12.36 GiB, level 13, swap 153.56M]
    two-stage head guard: 512 rows, flagged 5.3%, extra rows/row 14.7, mean 202.5 us/row, CAUGHT 0 tokens in 0 rows
    two-stage head: 512 rows, mean 1087.0 us/row (top-N 117.8, exact rows 759.7), mean candidates 507, faults/row major 20.1 minor 7.0, cache hit 85.5%
DONE 16:50:21
