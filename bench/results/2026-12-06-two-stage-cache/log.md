# two-stage 2026-12-06 19:08:45, uptime 6 mins, level 90, swap 0.00M
| # | arm | wired delta GiB | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k | min level |
|---|---|---|---|---|---|---|---|
| 1 | base | 10.93 | 242.6 | 25.35 | 202.5 | 24.60 | 9 |
| 2 | twostage | 10.77 | 241.8 | 27.25 | 207.8 | 25.25 | 9 |
    256 rows, mean 785.7 us/row (top-N 67.8, exact rows 713.8), mean candidates 479, faults/row major 13.7 minor 17.4, cache hit 80.3%
| 3 | twostage | 10.78 | 245.4 | 26.98 | 205.8 | 24.65 | 9 |
    256 rows, mean 876.8 us/row (top-N 90.7, exact rows 780.5), mean candidates 479, faults/row major 13.4 minor 17.3, cache hit 80.3%
| 4 | base | 10.95 | 246.7 | 25.33 | 207.7 | 24.25 | 9 |
DONE 19:28:14, swap 0.00M
