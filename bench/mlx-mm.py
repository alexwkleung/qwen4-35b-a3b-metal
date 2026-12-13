# MLX fp16 matmul at Qwen4's prefill shapes (1024 tokens), for comparison with
#   Q4_PERF=1 Q4_PERF_BS=1024 Q4_PERF_TYPES=f16 test-backend-ops perf -o MUL_MAT -b MTL0
# Usage: python3 -I bench/mlx-mm.py   (2026-12-12; mlx 0.31.2 and 0.32.5)
import time, mlx.core as mx
# ggml MUL_MAT(m=out rows, n=tokens, k=inner); weight stored [m, k], so y = x @ W.T
shapes = [(8192,1024,256),(260,1024,8192),(256,1024,2048),(12288,1024,2048),(2048,1024,4096),(248320,1024,2048)]
def bench(f, reps):
    for _ in range(3): mx.eval(f())
    t=time.perf_counter()
    for _ in range(reps): mx.eval(f())
    return (time.perf_counter()-t)/reps
for m,n,k in shapes:
    W = mx.random.normal((m,k)).astype(mx.float16)
    x16 = mx.random.normal((n,k)).astype(mx.float16)
    x32 = x16.astype(mx.float32)
    fl = 2*m*n*k
    reps = max(3, int(2e11/fl))
    # T: weight transposed as stored (matches ggml); N: weight pre-laid [k, m]
    WT = mx.contiguous(W.T) if hasattr(mx,'contiguous') else mx.array(W.T)
    mx.eval(W, x16, x32, WT)
    t1 = bench(lambda: x16 @ W.T, reps)
    t2 = bench(lambda: x16 @ WT, reps)
    t3 = bench(lambda: x32 @ W.T.astype(mx.float32) if False else (x32.astype(mx.float16) @ W.T), reps)
    print(f"m={m:6d} n={n} k={k:5d}  f16 x@W.T {t1*1e6:9.1f} us {fl/t1/1e12:5.2f} TF | x@Wkm {fl/t2/1e12:5.2f} TF | f32 in, cast {t3*1e6:9.1f} us {fl/t3/1e12:5.2f} TF", flush=True)
