# MTP n_max 1 2026-12-09 02:21:08, uptime 56 mins, level 85, swap 3416.56M, wired idle 1.49 GiB
arms: base n1 n1kv n1kv n1 base, cooldown 90s, 3a4b75c memory-recurrent : LLAMA_CKPT_TYPE=q8_0|f16|bf16 re-encodes checkpoint states (opt-in, lossy)
- 1 base: prefill 8180 tok 252.9 t/s | btree 26.25 t/s (600 tok) | edit 26.34 t/s (600 tok) [wired load 12.64 / after 12.63 GiB, level min 7, swap 3184.56M]
- 2 n1: prefill 8180 tok 212.5 t/s | btree 25.72 t/s (600 tok, draft 258/341) | edit 26.65 t/s (600 tok, draft 271/327) [wired load 13.62 / after 13.76 GiB, level min 4, swap 3709.19M]
- 3 n1kv: prefill 8180 tok 215.4 t/s | btree 26.23 t/s (600 tok, draft 258/341) | edit 25.61 t/s (600 tok, draft 261/337) [wired load 13.55 / after 13.67 GiB, level min 4, swap 3792.69M]
- 4 n1kv: prefill 8180 tok 218.8 t/s | btree 26.67 t/s (600 tok, draft 258/341) | edit 26.45 t/s (600 tok, draft 261/337) [wired load 13.64 / after 13.56 GiB, level min 4, swap 3798.50M]
- 5 n1: prefill 8180 tok 217.0 t/s | btree 26.31 t/s (600 tok, draft 258/341) | edit 26.68 t/s (600 tok, draft 271/327) [wired load 13.66 / after 13.72 GiB, level min 4, swap 3803.88M]
- 6 base: prefill 8180 tok 256.9 t/s | btree 26.83 t/s (600 tok) | edit 25.97 t/s (600 tok) [wired load 12.60 / after 12.68 GiB, level min 8, swap 3499.81M]
DONE 02:43:13
