# fresh-boot A/B 2026-12-04 15:56:11, uptime: 15:56  up 5 mins, 16 users, load averages: 3.68 17.45 10.73

## C: tg64 @ d0, base vs oq4k (ABBA)
- C1 base: tg64          25.49 ± 0.27  (min level 17, max wired 11.88 GiB, swap at end 0.00M)
- C2 oq4k: tg64          26.88 ± 0.35  (min level 17, max wired 11.85 GiB, swap at end 0.00M)
- C3 oq4k: tg64          27.03 ± 0.11  (min level 17, max wired 11.80 GiB, swap at end 0.00M)
- C4 base: tg64          25.99 ± 0.16  (min level 16, max wired 11.85 GiB, swap at end 0.00M)

## A: pp1024 / tg32 @ d32768, vec vs sparse_mma (ABBA)
- A1 vec:  pp1024 @ d32768         161.50 ± 0.00     tg32 @ d32768          22.09 ± 0.00  | wall 175 s (min level 10, max wired 12.53 GiB, swap at end 0.00M)
- A2 mma:  pp1024 @ d32768         177.35 ± 0.00     tg32 @ d32768          22.16 ± 0.00  | wall 165 s (min level 8, max wired 12.82 GiB, swap at end 0.00M)
- A3 mma:  pp1024 @ d32768         172.89 ± 0.00     tg32 @ d32768          21.66 ± 0.00  | wall 164 s (min level 9, max wired 12.72 GiB, swap at end 0.00M)
- A4 vec:  pp1024 @ d32768         146.48 ± 0.00     tg32 @ d32768          20.88 ± 0.00  | wall 189 s (min level 9, max wired 12.60 GiB, swap at end 0.00M)

## B: end to end, serve-qwen4.sh 65536 512 (q4_0 KV), ~60k-token prompt + 128 tokens
- B base: prompt 60000 tok in 362.3 s = 165.6 t/s | decode 128 tok at 19.34 t/s | wall 369 s (min level 10, max wired 12.59 GiB, swap at end 0.00M)
- B famma: prompt 60000 tok in 305.9 s = 196.1 t/s | decode 128 tok at 18.57 t/s | wall 313 s (min level 9, max wired 12.59 GiB, swap at end 0.00M)

DONE 16:41:46
