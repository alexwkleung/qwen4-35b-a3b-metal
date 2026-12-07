# two-stage 2026-12-06 19:28:33, uptime 25 mins, level 84, swap 0.00M
| # | arm | wired delta GiB | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k | min level |
|---|---|---|---|---|---|---|---|
| 1 | base | 11.00 | 246.4 | 25.27 | 207.4 | 23.97 | 10 |
| 2 | twostage | 10.77 | 247.0 | 26.39 | 205.7 | 25.36 | 10 |
    1280 rows, mean 392.3 us/row (top-N 103.5, exact rows 282.9), mean candidates 497, faults/row major 1.5 minor 4.9, cache hit 92.2%
| 3 | twostage | 10.79 | 246.7 | 27.02 | 207.6 | 24.64 | 10 |
    1280 rows, mean 415.3 us/row (top-N 97.6, exact rows 312.1), mean candidates 495, faults/row major 2.3 minor 4.8, cache hit 92.6%
| 4 | base | 10.96 | 246.5 | 25.17 | 204.2 | 24.29 | 9 |
DONE 19:52:45, swap 0.00M
