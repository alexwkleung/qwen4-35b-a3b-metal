# QSA mask cost at the served shape (bench/qsa-mask-cost.diff), base M2, 28-patch build, us per call per QSA layer

FLASH_ATTN_EXT (sparse path, q4_0 KV, dk/dv 256, 2 kv heads x gqa 8, top-k 2048), GGML_METAL_FA_IDX_REPEAT=1 / 5, two rounds:

| kv | nb | rep 1 | rep 5 | rep 1 | rep 5 | one compaction |
|---|---|---|---|---|---|---|
| 4096 | 1024 | 46646.73 | 48363.50 | 46722.55 | 48241.27 | ~400 |
| 4096 | 1 | 203.21 | 240.59 | 203.59 | 240.96 | ~9 |
| 16384 | 1024 | 49762.43 | 58220.61 | 49756.43 | 58191.78 | ~2110 |
| 16384 | 1 | 219.09 | 307.03 | 219.40 | 310.08 | ~22 |
| 65536 | 1024 | 79589.77 | 103427.60 | 84576.58 | 109253.90 | ~6100 |
| 65536 | 1 | 273.42 | 559.20 | 273.27 | 559.17 | ~71 |

TOP_K_MASK (F16, blocks of 4, 512 picks + 3 tail cells, real=true), two rounds; 38/38 TOP_K_MASK tests pass:

| kv | nb | round 1 | round 2 |
|---|---|---|---|
| 4096 | 1024 | 662.70 | 658.90 |
| 4096 | 1 | 9.19 | 9.22 |
| 16384 | 1024 | 1199.15 | 1205.89 |
| 16384 | 1 | 10.45 | 10.46 |
| 65536 | 1024 | 2719.76 | 2726.38 |
| 65536 | 1 | 11.11 | 11.09 |
