# Findings

## 2026-12-03: recon and stock baseline

**Arch** (`qwen4exp` in llama.cpp, PR #33626, merged 2026-12-03): 40 layers = 10 x (3 Gated DeltaNet + 1 QSA
sparse attention), MoE everywhere (256 experts, 8 routed + 1 shared, expert width 512), 4-stream
hyper-connection residual (rank 256), a 128 x 160M n-gram table (PLE) feeding layer 2, a 1-layer MTP head.

- **MTP is free at runtime.** Every unsloth trunk shard carries `blk.40` (0.45 GiB); llama.cpp skips it
  (`TENSOR_SKIP` unless MTP is requested). Disk only.
- **QSA is truly sparse in llama.cpp**: each attention layer reads top blocks of 4 cells up to a 2048-token
  budget plus the tail. KV exists in only 10 layers, 2 heads x 256: ~20 KiB/token at f16 (64k ~1.25 GiB,
  128k ~2.5 GiB; half at q8_0).
- **The n-gram table is the second shard** (10.73 GiB IQ4_NL in every quant up to Q4_K_XL) and is read
  lazily. unsloth also publishes it at Q5_1 and Q8_0; `--ple` swaps it without touching the trunk.

**Fit.** Bytes that end up wired (`tools/` header parse, MTP and token_embd excluded):

| unsloth quant | experts | everything else | resident |
|---|---|---|---|
| UD-IQ2_XXS | 8.67 | 1.66 | 10.33 GiB |
| UD-IQ2_XS | 9.48 | 1.85 | 11.33 |
| UD-IQ2_M | 11.61 | 1.72 | 13.33 |
| UD-IQ3_XXS | 13.20 | 2.10 | 15.30 |

unsloth's names run high here ("IQ2_M" is mostly IQ3_XXS experts). IQ3_XXS cannot fit with all 256 experts.

**Decode reads are dominated by the always-on path**: ~1.66 GiB/token vs ~0.27 GiB of routed experts. Expert
bits cost memory, not speed; always-on bits cost speed.

**Routing is broad** (`tools/routing.py` on unsloth's imatrix, 93 x 4096 tokens of general text): 206 of 256
experts per layer for 95% of routing, 75.8% covered by the top 128. Pruning is not part of this recipe.

**Stock baseline** (BASE, 0 patches, UD-IQ2_XXS + IQ4_NL table): pp512 **213 t/s**, tg64 **23.5 t/s**; a 32k
f16-KV server wires ~11.3 GiB (memory level fell to 5 with nothing else open). Coherent output, native tool
calls parsed (`supports_tools: true`), template accepts `reasoning_effort` low/high/xhigh.

## 2026-12-03: memory at 64k-128k, KV precision at depth, decode profile

**Wired at load** (`bench/memprobe.sh`, UD-IQ2_XXS, stock engine, ub 512; machine ~6 GB into swap):

| ctx | KV | wired delta | memory level |
|---|---|---|---|
| 32k | f16 | 11.32 GiB | 5 |
| 64k | q8_0 | 11.60 | 5 |
| 64k | q4_0 | 11.19 | 7 |
| 128k | q8_0 | 12.76 | 2 |
| 128k | q4_0 | 11.90 | 6 |

At 128k q8_0: weights 10,578 MiB on Metal (MTP skipped), KV 1,360, QSA indexer cache 340 (follows `-ctk`),
compute 641, recurrent state 63. The 11 GiB n-gram table is CPU-mapped and read lazily.

**KV precision at depth** (`bench/kv-longctx.sh`, same weights, f16 KV reference, -c 32768, 6 chunks of
llama.cpp source, last 1024 tokens of each chunk scored, i.e. positions ~31k-32k):

| KV | mean KL | median | 99% | max | same top |
|---|---|---|---|---|---|
| f16 (control) | 0.000000 | 0 | 0.000026 | 0.00006 | 100.00% |
| q8_0 | 0.00087 ± 0.00006 | 0.00002 | 0.014 | 0.31 | 99.35% |
| q4_0 | 0.00292 ± 0.00016 | 0.00005 | 0.047 | 0.63 | 99.01% |

- The f16 control is exact: a second fresh prefill of the same 32k prompt reproduces the logits, unlike
  Inkling's build (2e-2 split sensitivity).
- q8_0 costs half of Inkling's (0.0019) at the same depth: KV lives in only 10 of 40 layers.
- q4_0 is ~3.4x q8_0 but ~5% of the 2-bit weights' own error (Inkling-class ~0.06). Choice: q8_0 at 64k when
  apps are closed, q4_0 at 128k (q8_0 at 128k took the memory level to 2).
- The stock perplexity tool holds the scored half-window in RAM: at 248k vocab and -c 32768 that is ~15 GiB of
  float logits + ~15 GiB of uint16 log-probs, which swapped the machine to 13.9 GB. Patch 0004
  (`PPL_SCORE_LAST`) bounds it; the script also runs a swap watchdog.
- Prefill at depth: ~290 s per 32k chunk with f16 KV, ub 256 (~113 t/s averaged over 0-32k).

**Decode profile** (patch 0001, `GGML_METAL_PROFILE=1`, one token at short context, each op serialized):
2,382 kernels/token. Output head Q5_K 11% (57 GB/s); `linear_attn_qkvz` Q4_K 9.6% (~83 GB/s); **`hc_gate`
(80 x [256 -> 8192] Q4_K mat-vecs) 8.0% at ~22 GB/s** -- k=256 is one Q4_K block per row; routed experts
(IQ2_XXS/XS/S) ~16% at ~33 GB/s; elementwise (sigmoid, scale, norm, clamp, concat) ~10%.

## 2026-12-04: clean-boot speed, op table, weight re-types (none pass)

**Clean boot** (Chrome/Nori closed, 0 swap, `bench/clean-session.sh`): stock pp512 236 (cold first run; warm runs
~275-278) / tg64 23.95. **KV type does not change decode speed**: f16 / q8_0 / q4_0 all 23.5-23.9 t/s at depth
0 and ~22.4 at depth 16384 (ABBA, `bench/kv-longctx.sh speed`). 16k depth costs ~6% -- QSA's fixed budget.

**Op table** (`Q4_PERF=1 test-backend-ops perf`, patch 0003, `tools/opstable.py`; results/2026-12-04-clean-session):
- `hc_*_up` [256 -> 8192] x80/token: Q4_K 50.5 us, IQ4_NL 30.0, Q4_0 26.7; every type has a ~24 us floor at this
  shape (latency-bound, not bandwidth).
- output head: Q5_K 4,484 us, Q6_K 4,369, Q8_0 5,507.
- experts barely depend on bits at decode: IQ3_XXS gate/up 60.5 us vs IQ2_XXS 58.1.

**Splice tooling** (`tools/extract.py` + `llama-quantize` + `tools/splice.py`): re-type a few tensors from the
Q8_0 trunk and splice them into unsloth's file, everything else byte-identical. Identity splice reproduces
unsloth's file exactly (`cmp`). `--merge-gate-up` builds `ffn_gate_up_exps` (exact; PPL identical to stock).

**Speed A/B** (interleaved stock/merge/all/all/merge/stock, `bench/ab-speed.sh`): tg64 stock 24.05, merge-only
24.13 (no gain -- the op-level estimate did not survive end to end), merge + `hc_*_up` IQ4_NL + output Q6_K
25.23 (+4.9%). Warm pp512 ~275 for all three.

**Weight KL vs the Q8_0 trunk** (`bench/kl-run.sh`; reference on CPU streamed from the SanDisk, 110 s/chunk; arms on
Metal, f16 KV, same IQ4_NL n-gram table via `--ple`; 6 x 2048, second half scored):

| arm | wiki KL | code KL | same top (wiki/code) |
|---|---|---|---|
| stock UD-IQ2_XXS | 0.2049 ± 0.0050 | 0.1297 ± 0.0057 | 82.9 / 93.5% |
| output Q6_K (from Q8_0) | 0.2042 | 0.1296 | 82.8 / 93.4% |
| `hc_*_up` IQ4_NL (from Q8_0) | 0.2191 | 0.1511 | 82.9 / 92.5% |
| `hc_*_up` Q8_0 (copied) | 0.2152 | 0.1341 | 83.0 / 93.4% |
| CPU: stock / `hc_*_up` Q8_0 (code) | | 0.1309 / 0.1332 | |

- **No re-type passes.** Output Q6_K is neutral (not worth 60 MiB). `hc_*_up` IQ4_NL is ~3 sigma worse on both
  corpora (symmetric 32-blocks vs Q4_K's per-block mins). A near-lossless Q8_0 copy is no better than unsloth's
  Q4_K: the 2-bit experts dominate the error, so `hc_*_up` precision is not a lever.
- **Not a Metal bug**: test-backend-ops MUL_MAT k=256 passes 1273/1273 vs CPU, and CPU-only arms reproduce the
  Metal numbers (stock 0.1309 vs 0.1297).
- Weights stay **unsloth's UD-IQ2_XXS unmodified**. The `hc_*_up` speedup (~5%) has to come from a kernel for
  Q4_K at k=256, not a re-type.

## 2026-12-04: patch 0005 -- Q4_K mat-vec split for single-block rows (+6% decode)

At k = 256 a Q4_K row is ONE 256-weight block, and `kernel_mul_mv_q4_K_f32` assigns blocks to four 8-lane
groups (`ib = ix; ib += 4`), so 24 of 32 lanes idled -- the "~24 us floor" in the op table was really
this. Under `FC_mul_mv_split` (set for ne00 == 256, the same mechanism the IQ kernels use) each 8-lane group
takes its own 2 rows (nr0 = 8 per simdgroup) and reduces with three `simd_shuffle_xor`s.
- **Op**: hc_*_up [256 -> 8192] Q4_K 50.5 -> **14.6 us/call** (IQ4_NL 29, Q4_0 25 on the stock kernels).
  80 calls/token -> ~2.9 ms/token saved. Weights untouched: unsloth's Q4_K, so KL is unchanged.
- **Correct**: test-backend-ops MUL_MAT 2782/2782 (70 Q4_K k=256 cases), MUL_MAT_ID 1209/1209;
  PPL with every token through mat-vec (`-ub 1`): 1.9591 old vs 1.9587 split (reduction order).
- **End to end** (ABBA, `bench/ab-speed.sh`, one binary, `GGML_METAL_Q4K_NOSPLIT=1` = old path):
  tg64 old 23.62 / 23.16, split 24.81 / 25.09 -> **+6%**. pp512 unchanged (prefill uses mul_mm).
  Swap rose to ~3 GB mid-run (machine not idle); ABBA order absorbs the drift.
- This recovers the +5% the rejected IQ4_NL re-type bought, without its KL cost.
