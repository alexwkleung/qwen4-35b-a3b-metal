# two-stage 2026-12-06 23:13:43, uptime 5 mins, level 90, swap 0.00M
| # | arm | wired delta GiB | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k | min level |
|---|---|---|---|---|---|---|---|
| 1 | twostage | 10.80 | 243.4 | 25.69 | 205.3 | 25.18 | 9 |
    1280 rows, mean 496.9 us/row (top-N 114.9, exact rows 375.7), mean candidates 511, faults/row major 3.2 minor 5.7, cache hit 92.9%
| 2 | guard | 10.77 | 245.3 | 26.08 | 206.3 | 24.99 | 9 |
    1280 rows, mean 605.6 us/row (top-N 115.3, exact rows 379.2), mean candidates 501, faults/row major 3.6 minor 5.8, cache hit 93.2%
    1280 rows, flagged 22.3%, extra rows/row 18.5, mean 104.2 us/row, CAUGHT 0 tokens in 0 rows
| 3 | guard | 10.82 | 246.5 | 26.98 | 207.1 | 25.10 | 9 |
    1280 rows, mean 511.9 us/row (top-N 110.4, exact rows 300.8), mean candidates 501, faults/row major 2.5 minor 4.8, cache hit 93.0%
    1280 rows, flagged 23.8%, extra rows/row 18.6, mean 94.2 us/row, CAUGHT 0 tokens in 0 rows
| 4 | twostage | 10.81 | 243.1 | 26.20 | 207.7 | 24.76 | 9 |
    1280 rows, mean 481.8 us/row (top-N 123.8, exact rows 350.9), mean candidates 513, faults/row major 2.2 minor 5.9, cache hit 93.0%
DONE 23:37:51, swap 0.00M
