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

**Clean boot** (browser and other heavy apps closed, 0 swap, `bench/clean-session.sh`): stock pp512 236 (cold first run; warm runs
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

## 2026-12-04: expert (IQ) mat-vec kernels -- three rewrites, none beat stock (closed)

Routed experts are ~8 ms of a ~41 ms token by the op table (24 layers IQ2_XXS gate/up 56 us x2 + IQ2_XS down
77; 8 x IQ2_XS/IQ2_S 212 us; 8 x IQ2_S/IQ3_XXS 224 us), ~38 GB/s on 2-bit bytes where Q4_0 reaches ~105 GB/s at
the same shape. Inkling's lane-balanced patch does not apply (K=2048 -> 64 chunks, K=512 -> 16: both already
balanced). Tried, each correct (test-backend-ops incl. Q4_PERF shapes) and each no faster:
- **rows/simdgroup x simdgroups/threadgroup sweep** (`bench/mv-sweep.sh`, patch 0006 `GGML_METAL_PREP` hook, no
  rebuild per point): stock (nr0 4 / split 8, nsg 2) is already the optimum; nsg 1 is WRONG for IQ2_XXS (the
  grid load needs >= 64 lanes -- 25/75 tests fail), which the sweep catches.
- **Inkling's vectorized form** (float4 y, sign via XOR on the float sign bit, `dot` with the uchar4 grid) on
  all four types: SLOWER, e.g. IQ2_XXS 58/62 -> 75/77 us (interleaved builds). It won on Inkling's K=2304
  shapes, not here.
- **half-precision pre-expanded grid + sign tables in threadgroup memory**: 57 -> 62 us.
- Ablation (IQ2_XXS, macros): table load ~0 us; removing the dequant math leaves 35 / 47 us -- the
  memory-access pattern alone runs at ~62 GB/s. The kernel is latency-bound, not formulation-bound.
Kept: stock IQ kernels; patch 0006 (sweep hook, inert when unset).

**Where the rest of the token goes** (op table x call counts, real shapes): output Q5_K 4.47 ms, qkvz Q4_K
30 x 152 us = 4.6 ms (~93 GB/s), experts ~8 ms, linear_attn_out Q6_K 30 x 63 us = 1.9 ms (~109 GB/s -- the
serialized profiler's 117 us/call is cold-cache inflation), hc_gate 1.2 ms (patch 0005), hc_down Q8_0 81 x 16 us
= 1.3 ms. Matmuls sum to ~25 ms; the remaining ~15 ms is spread over 2,382 kernels/token of small ops and
dispatch gaps. **Next target: kernel count** (fusion of the hc_* / gate / norm chains; Inkling's graph dedupe
7,489 -> 6,150 kernels was +7%).

## 2026-12-04: kernel count is NOT the lever here (measured)

Decode GDN layer = ~49 kernels (server graph, `GGML_METAL_GRAPH_DEBUG=1`), ~13 of them matmuls. The router
normalisation is already in the 6-op top-k fusion on the server path. Priced a kernel directly: an env switch
chained N no-op `ggml_scale(x, 1)` after each `hc_mixed` (80 sites). N=5 added **405 kernels/token** (2,382 ->
2,787, profiler-confirmed) and moved tg64 24.90 -> 24.61 (ABAB, n=2 each): **~0.7 us per dependent small
kernel**. Fusing away even 300 small ops would buy ~1%; Inkling's dedupe win came from removing real work, not
dispatches. Experiment code removed.

Also: the serialized profiler (`GGML_METAL_PROFILE`) idles the GPU between ops, so large kernels run at a lower
clock -- the output head reads 12.4 ms there vs 4.48 ms in test-backend-ops. Rank big ops by the op table.
Bytes/token: ~2.07 GB (always-on 1.66 GiB + experts 0.27) at ~40 ms = ~51 GB/s effective, vs ~90 achievable.
Largest always-on items: output head Q5_K 350 MB, qkvz 425 MB (30 x 14.2), linear_attn_out 206 MB, hc_down_inject
Q8_0 178 MB, shared experts Q8_0 133 MB, router F32 84 MB (40 x 2 MB).

## 2026-12-04: router F32 -> BF16 (exact, +1.9%) and output head Q5_K -> Q4_K (+~6%, ~1 SE of KL)

- **Router (`ffn_gate_inp`, 41 x [2048 x 256]) is BF16 data stored as F32**: all 21,495,808 values have zero low
  16 bits. `tools/retype-float.py ... bf16` stores them as BF16: bit-identical weights, 84 -> 42 MB/token.
  (llama-quantize never re-types routers, hence the tool.) F16 would round 5,372 values -- BF16 is the right
  format. Op: f32 9.7 -> bf16 6.9 us/call. KL = stock (wiki 0.2048 vs 0.2049, code 0.1302 vs 0.1297).
  **tg64 ABBA: stock 25.17 / 25.64, router 25.90 / 25.88 -> +1.9%.**
- **Output head Q4_K** (re-typed from the Q8_0 trunk; unsloth's imatrix has no output.weight entry), 350 -> 273
  MB/token: KL wiki 0.2132 (+0.0083, ~1 SE), code 0.1323 (+0.0026); same-top 82.9 -> 81.7% wiki, 93.5 -> 92.9% code.
  **tg64 ABBA, router + output Q4_K: stock 24.74 / 25.73, both 27.24 / 27.24 -> +~6% on top of the router.**
- pp512 unchanged within noise (~220-229) for both. Machine not fresh (swap ~2.9 GB, level 81-85); ABBA.

## 2026-12-04: serving files (local-llm-setup PR #47)

Internal `~/llm-models/gguf/Qwen4-35B-A3B/UD-IQ2_XXS/`:
- `*-rbf16-00001-of-00002.gguf` -- unsloth's trunk with routers BF16 (entry `qwen4-35b-a3b`). unsloth's own trunk was
  deleted for disk: it is this file with the routers widened back to F32 (exact), or re-download from HF.
- (`*-rbf16-oq4k-*`, + output head Q4_K: **REJECTED 2026-12-06** after reika use -- same task completions, but small
  slips it had to correct; +4-6% decode is not worth that. The head stays unsloth's Q5_K. File deleted.)
- The n-gram table: **since 2026-12-06 unsloth's `engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file`** in
  `~/llm-models/gguf/Qwen4-35B-A3B/engram/`, loaded with `--ple` (see the table section below). The bundled IQ4_NL
  shard `-00002-of-00002` was deleted, so the trunk only loads with `--ple`.
Verified: only `ffn_gate_inp` (and `output` in oq4k) differ from unsloth's trunk; every BF16 router expands to the
Q8_0 trunk's F32 router exactly. Launcher `serve-qwen4.sh`: 64k, q4_0 KV, ub 512, card sampling, 4 checkpoints at
tool/assistant starts. Smoke test through the router: 25.3 vs 26.6 t/s, tool calls and reasoning split OK.
Memory level 7-8 after a 64k load on a non-fresh machine (2.7 GB swap). Pending: fresh-boot A/B in real use.

## 2026-12-04: long-context prefill

Depth curve (ub 512, q4_0 KV, n=1, non-fresh machine): pp512 220 / 177 / 149 / 148 t/s and tg32 25.2 / 23.5 / 23.3 /
21.7 at depth 0 / 8k / 16k / 32k. ub 1024 / 2048 are SLOWER at 16k (135 / 119 vs 132-142): ub 512 stays.

Where depth goes (GGML_METAL_PROFILE, 512-token chunk): FLASH_ATTN_EXT 718 ms at 16k, 728 ms at 32k (~30%); the
indexer 38 -> 76 ms; top-k ~10 ms. FA is FLAT past 16k because QSA already runs llama.cpp's sparse FA path
(`n_kv_max` = n_sel = 2051 -> per-token index lists -> vec kernel over the selected cells only). Dense tile skipping
would not have helped anyway: `tools/mask-dump` measured only 17.8% of 8x64 FA tiles fully masked at 16k (12.5%
density; even 1x16 tiles reach 71%) -- the selected blocks are scattered.

TRIED, REVERTED: GQA-grouped sparse FA (8 query heads of a kv group as the FA query rows, one mask row per token,
Q heads per threadgroup sharing each K/V load). Exact (KL 0), but FA 718 ms (1 head/TG) -> 826 (2) -> 1193 (4).
The 8x re-reads hit cache; the vec kernel is compute/occupancy bound (~174 GFLOP/chunk at ~0.24 TFLOPS, scalar
dots), and fewer fatter threadgroups lose parallelism. The remaining lever is a simdgroup-matrix sparse kernel
(gather 8 heads x 32 selected cells per tile) -- not attempted.

KEPT, patch 0008: the sparse path never dequantizes or pads the KV and runs one workgroup for large batches, but the
op still reserved f16 K/V scratch + pad + split-KV temp. Sized 0 in sparse mode: MTL0 compute buffer at 64k
365.4 -> 209.0 MiB, KL 0 vs before (16k, last 1024 scored), server smoke test OK.

Method notes: llama-perplexity keeps logits for the whole context (~8 GB at 8k with this vocab) -> use
PPL_SCORE_LAST (patch 0004) for any long-ctx KL. A stride-0 K view with ne[3]=T made the always-reserved
f16 scratch ~4.3 GB each and OOM'd the GPU after 21 min of swap: check reserved sizes before inventing views.

## 2026-12-04: sparse FA on simdgroup matrices (patch 0009, GGML_METAL_FA_SPARSE_MMA; ON by default since the same evening, =0 reverts)

New Metal kernel `kernel_flash_attn_ext_sparse_mma`: one threadgroup per (token, KV head), the 8 GQA query heads as
the rows of an 8x8-tile, the token's index list walked 32 cells at a time; K then V gathered + dequantized into
threadgroup memory once per KV head (the vec kernel did it per query head), Q*K^T and P*V on simdgroup matrices,
online softmax. Prefill only (ne01 > 32); decode keeps the vec kernel. `serve-qwen4.sh FA_MMA=1` turns it on. **Default flipped ON 2026-12-04 evening** after the fresh-boot A/B
and a clean long-session reika smoke test (prefill >= 160 t/s, decode 20 -> worst 16 t/s). Check on the rebuilt
binary, pp1024 @ d8192: env unset 202.7, =1 201.9, =0 188.7 t/s.

- FA per 512-token chunk at 16k depth: 718 -> 523 ms (profiler). End to end, ABBA pp1024 @ d16384, 120 s cooldowns:
  old 135.4 / 176.3, new 204.9 / 204.7 t/s (non-overlapping; +16% vs the warmer old arm). tg32 unchanged (23-24).
- Accuracy: test-backend-ops vs CPU, QSA shape (256/256, 2 kv heads x 8, nb 64, n_kv_max 2048): NMSE equal to the
  vec kernel (q4_0/q8_0 ~1.6e-6 both, f16 3.9e-9 vs 3.7e-9). Model KL at 16k (code, last 1024 scored) vs the vec
  kernel: 0.0016 (same top 98.9%). CONTROL: the vec kernel with only its summation order changed
  (GGML_METAL_FA_SPARSE_NSG=2) gives 0.0016 (99.2%) against itself -- QSA's discrete top-k amplifies any rounding
  difference to this floor. An fp32 Q*K^T variant (=2) cuts the f16 op error to 8.5e-13 but leaves the model KL at
  0.0015, so the half Q*K^T is not the cause; =1 is kept.
- Method lessons: a batch-split (ub) change is NOT a rounding control here (per-row kernels, KL exactly 0); force a
  reduction-order change instead. Op-level NMSE cannot tell a bug from noise when the model amplifies; the
  summation-order control can.
- Pending: fresh-boot A/B through the router (`qwen4-35b-a3b-famma` entry), and tuning (C=64, more simdgroups).

## 2026-12-04: fresh-boot A/B (bench/freshboot-ab.sh, results/2026-12-04-freshboot/)

Booted 5 min, load < 4, level 90, swap 0, browser and other heavy apps closed. Swap stayed 0.00M through every arm.
- **oq4k decode**, tg64 @ d0 ABBA: base 25.49 / 25.99, oq4k 26.88 / 27.03 -> +4-6%, non-overlapping (min level 16-17, wired ~11.85 GiB).
- **sparse_mma prefill at depth**, pp1024 @ d32768 ABBA: vec 161.5 / 146.5, mma 177.4 / 172.9 -> +14%, non-overlapping;
  tg32 22.1 / 20.9 vs 22.2 / 21.7 (unchanged); arm wall (~ the 0->32k fill) 175 / 189 vs 165 / 164 s. Min level 8-10, wired 12.5-12.8 GiB both.
- **End to end at the served config** (serve-qwen4.sh 65536 512, q4_0 KV, 60,000-token prompt, n=1 each, base first, 300 s cooldown):
  vec 362.3 s (165.6 t/s), decode 19.34 t/s; mma **305.9 s (196.1 t/s)**, decode 18.57 t/s. Min level 10 / 9, wired 12.59 GiB both.
  -> a 60k fill costs ~1 min less. The decode gap is within n=1 noise (decode never runs the new kernel; tied at 32k).

## 2026-12-04: MTP (the model's own head, `--spec-type draft-mtp --spec-draft-n-max 3`) -- a wash, not enabled

bench/mtp-ab.sh, fresh boot, ABBA, fresh server per arm, greedy, thinking off, 300 tokens, ctx 16k q4_0 KV:

| arm | copy (rewrite ~1k tok of code with type hints) | novel (explain B-tree insertion) |
|---|---|---|
| base | 25.12 / 25.31 t/s | 25.21 / 25.74 t/s |
| mtp  | 26.29 / 26.03 t/s, draft 192/320 accepted (60%, mean len 2.79) | 23.27 / 23.69 t/s, 178/360 (49%, mean len 2.48) |

- copy +3.6%, novel -8%: both non-overlapping, opposite signs. Agentic turns are mostly novel text (reasoning,
  prose), so the expected net is ~0 or slightly negative. NOT the 2.4x loss MTP was on Qwen3.6-35B-A3B (gotcha 10):
  the head is cheap here, and with the hybrid's rollback it still only breaks even on copy-heavy output.
- Output: every arm deterministic (both base arms and both mtp arms hash-identical within the pair), but mtp != base.
  Divergences are near-tie word choices ("have" vs "has" at char 145; typing-import order at char 875), coherent on
  both sides -- the batch-verify numerics, amplified by QSA (cf. patch 0009), not corruption like the ngram n_rs_seq bug.
- Untested: n_max 2 (mean accepted length is 2.5-2.8 of 3, so shorter drafts waste less), and the cost at depth.

## 2026-12-06: n-gram table precision, IQ4_NL vs Q5_1 (`bench/kl-table.sh`)

unsloth ships the table separately (`engram/`): IQ4_NL 11.52 GB (7.6% row RMSE vs BF16, the table in every quant up
to Q4_K_XL), Q5_1 15.36 GB (3.8%), Q8_0 21.76 GB (0.5%). Every earlier KL held the table fixed at IQ4_NL, so its
own error was never in a number. Served trunk on Metal, only the table swapped via `--ple`, 6 x 2048, second half:

| | wiki | code |
|---|---|---|
| IQ4_NL vs Q5_1 table: mean KL | 0.0082 +/- 0.0003 | 0.0043 +/- 0.0002 |
| median / 99% KL | 0.0028 / 0.081 | 0.0001 / 0.066 |
| same top token | 96.2% | 98.7% |
| PPL ratio | 1.0004 +/- 0.0018 | 0.9995 +/- 0.0014 |
| control (Q5_1, other FA kernel) | 0.0000 | 0.0000 |

- Not noise: the control is exactly 0 (at 2048 ctx QSA's 2048-cell budget covers everything, so the sparse kernels
  never engage -- the control is a no-op here, but it also means there is no rounding term to subtract).
- Size of the effect: the same scale as the rejected output-head Q4_K re-type (+0.008 / +0.003), which the user
  noticed in reika as small self-corrected slips. Assuming independent errors, IQ4_NL alone is ~0.0066 / ~0.0034
  from a BF16 table and Q5_1 ~0.0016 / ~0.0009, i.e. Q5_1 removes ~3/4 of the table's share. Next to the trunk's
  0.205 / 0.130 vs Q8_0 that is ~3%: small, but it is the one cheap improvement left that costs no speed or RAM.
- In use (2026-12-06, one reika smoke session, anecdotal): felt slightly cleaner than earlier IQ4_NL-table runs --
  not significant on its own, but consistent with the measured KL and with the oq4k head going the other way.
- Cost: +3.6 GiB internal disk. The table is CPU-mapped and read lazily (a few rows per token), so neither wired
  memory nor decode bandwidth should move -- to be confirmed with a short speed check before switching.
- PPL does not separate them (both inside +/-0.2%); KL does.
- **Speed check, ABBA, fresh server per arm (`bench/table-speed.sh`, 16k q4_0 KV):** IQ4_NL 226.8 / 227.3 pp4096,
  24.55 / 24.83 tg at 4k, 25.87 / 25.65 tg at 64 tokens; Q5_1 226.9 / 228.3, 24.69 / 24.61, 25.82 / 25.55. Wired
  12.42-12.48 GiB on both. No difference. **Adopted**: the served config is now trunk + Q5_1 table.

## 2026-12-06: fresh-boot sweep of the final served config (`bench/sweep-final.sh`, results/2026-12-06-sweep/)

The models.yaml `qwen4-35b-a3b` line verbatim (64k, ub 512, q4_0 KV, Q5_1 table via `--ple`, sparse MMA on,
checkpoints at all messages), driven through llama-server because llama-bench cannot pass `--ple`. Per depth: fresh
server, timed cold fill of D tokens of llama.cpp source, 90 s cooldown, then +1024 tokens and 128 decoded at that depth.
Fresh boot (started at uptime 6 min after indexing settled), browser and other heavy apps closed, 120 s between arms, depths up then down:

| depth | cold fill | pp1024 @ depth (t/s) | tg128 @ depth (t/s) |
|---|---|---|---|
| 0 | -- | 234.9 / 239.2 | 25.37 / 25.35 |
| 16k | 73 / 73 s | 206.9 / 206.1 | 24.00 / 24.30 |
| 32k | 150 / 151 s | 202.0 / 203.8 | 23.92 / 23.64 |
| 60k | 304 / 316 s | 193.6 / 191.5 | 22.86 / 22.84 |

- Repeat arms agree within ~4% everywhere (fill) and ~1% for decode: on a fresh boot with the cooldowns this config is
  measurable to a few percent, unlike the 27B dense (AGENTS.md gotcha 17).
- Decode loses only ~10% from 0 to 60k: QSA reads a bounded top-k of the KV, and KV lives in 10 of 40 layers.
- A 60k-token prompt costs ~5 min cold. Prefill keeps ~200 t/s across depth.
- Memory: 12.6-12.9 GiB wired for the whole session (KV and compute buffers are allocated at load, so depth barely
  moves it), `kern.memorystatus_level` 8-12 while the server is up, **swap 0 throughout**. Tight: other apps will
  page. Close browsers and other heavy apps for long sessions; 32k (`serve-qwen4.sh 32768 512`) is the lighter option (not measured in this sweep).

## 2026-12-06: weight KL of the published config (`bench/kl-weights.sh`, results/2026-12-06-kl-weights/)

Reference = unsloth's Q8_0 trunk on the CPU; arm = the served trunk (UD-IQ2_XXS, routers BF16) on Metal, f16 KV;
the Q5_1 n-gram table on BOTH sides, so the trunk is the only variable. 6 x 2048, second half scored.

| corpus | Q8_0 PPL | served PPL | mean KL | median | 99% | same top |
|---|---|---|---|---|---|---|
| wikitext-2 | 5.883 | 5.636 | 0.2053 ± 0.0050 | 0.0827 | 2.00 | 82.08% |
| llama.cpp source | 1.751 | 1.686 | 0.1310 ± 0.0058 | 0.0015 | 2.29 | 93.29% |

- Same as 2026-12-04 with the IQ4_NL table on both sides (router_bf16: 0.2048 / 0.1302): the table cancels when shared,
  so this is the 2-bit trunk's own error. The table's own cost is separate (IQ4_NL vs Q5_1: 0.0082 / 0.0043, above).
- PPL below Q8_0's is the usual small-sample artefact of an aggressive quant, not a quality gain; judge by KL.
- References took ~13 min per corpus on the CPU (8.4-8.8 GB peak RSS, Q8_0 streamed from the SanDisk), no swap.

## 2026-12-06: stock vs recipe, headline A/B (`bench/stock-vs-recipe.sh`, results/2026-12-06-stock-vs-recipe/)

Stock = upstream llama.cpp at BASE with no patches (`PATCHES=0 ./build.sh`) running unsloth's UD-IQ2_XXS shard 1
unmodified (F32 routers); recipe = patched build + BF16-router trunk. Same Q5_1 table (`--ple`), same flags (64k,
ub 512, q4_0 KV). Fresh boot (uptime 5 min), apps closed, ABBA, fresh server per arm, 120 s between arms:

| arm | pp1024 @0 | tg128 @0 | cold 16k fill | pp1024 @16k | tg128 @16k | min level | max wired |
|---|---|---|---|---|---|---|---|
| stock | 227.3 | 23.42 | 80 s | 186.9 | 22.74 | 6 | 12.97 GiB |
| recipe | 246.4 | 25.04 | 74 s | 207.8 | 24.20 | 8 | 12.83 |
| recipe | 246.3 | 25.14 | 74 s | 207.5 | 23.99 | 9 | 12.71 |
| stock | 235.2 | 23.29 | 80 s | 191.1 | 22.55 | 8 | 12.74 |

- Every metric separates without overlap: decode +7.4% (@0) / +6.4% (@16k), prefill +6.5% (@0) / +9.9% (@16k), 16k fill
  80 -> 74 s. The parts add up: patch 0005 +6% and routers +1.9% on decode; patch 0009 at depth.
- Modest next to Inkling's 1.58x: upstream's qwen4exp support is already efficient (no NVFP4 or looped-graph overhead
  to remove). The recipe's value here is as much the measured config (table, KV, context) as the patches.
- Swap 0 -> 164 MB by the end of the 4th arm; wired 12.7-13.0 GiB both arms.

## 2026-12-06: "polite memory" probe -- can wired weights become evictable page cache? (`bench/polite-mem.sh`, results/2026-12-06-polite-mem/)

Served config (64k, q4_0 KV, Q5_1 table, sparse MMA) against `--n-cpu-moe 2|4` (the first 2/4 layers' routed experts
stay CPU-side in the mmap) and ub 256. Fresh boot, apps closed, ABBA, fresh server per arm, 120 s cooldowns. Bar agreed
beforehand: decode loss <= 5% at 0 and 16k, prefill loss <= 10%, wired saving >= 0.75 GiB. Means of the two runs:

| arm | wired added at load | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k | verdict |
|---|---|---|---|---|---|---|
| base | 10.93 GiB | 243.6 | 25.16 | 206.5 | 24.31 | -- |
| ncmoe2 | -0.37 | 170.1 (-30%) | 23.24 (-8%) | 199.9 (-3%) | 22.48 (-8%) | fail |
| ncmoe4 | -0.80 | 134.9 (-45%) | 22.13 (-12%) | 194.1 (-6%) | 22.08 (-9%) | fail |
| ub256 | -0.09 | 226.1 (-7%) | 25.25 (0%) | 193.3 (-6%) | 24.10 (-1%) | no saving |

- **All three fail; nothing adopted.** Runs agree to within ~3% per cell.
- ub 256 saves nothing worth having: patch 0008 already shrank the compute buffer.
- `--n-cpu-moe` frees what it moves: layers 0-23 hold 0.20 GiB of routed experts each (0.40 / 0.80 GiB for 2 / 4
  layers). (The 0.42 GiB first assumed was blk.40, the unused MTP layer.)
- Short-prompt prefill takes the worst hit: ggml's scheduler copies CPU-resident expert weights to the GPU for every
  batch of >= 32 tokens (the same mechanism as the stack's gotcha 22). Decode loses ~2-3% per CPU layer from the
  CPU<->GPU hops alone. A per-expert hot/cold split would hit the same sync cost in every layer a token touches a cold
  expert, so it needs a paper feasibility check (routing log -> cold-hit layers per token) before any engine work.
- The unused MTP block (blk.40) is not wired: base's 10.93 GiB is the active weights + KV + compute.

## 2026-12-06: what squeezes other apps in a real session (`bench/session-mem.py`, reika + browser + media app)

Total wired jumps 1.4 -> 12.6-12.8 GiB the moment the model loads (memory level 84 -> 9) and stays flat; compressed
~1.6 GiB, so ~1.7 GiB is left for macOS and every app. Opening a browser and a media app swapped 0 -> 3.0 GiB in a
minute and playback would not start. The n-gram table is NOT the squeeze: under pressure it was evicted to 0.01-0.08
GiB resident; llama-server's own footprint stays < 1 GiB. Media started BEFORE the model loads keeps playing, but
switching tracks or opening new media fails -- the stack's gotcha-20 signature (cold code paths fault in from swap).
The only lossless lever left is fewer wired weights (~1.5 GiB would match Inkling's headroom) -> hot/cold expert
split feasibility check.

## 2026-12-06: hot/cold expert split -- paper feasibility (`tools/route-dump`, `coldsim.py`)

`route-dump` records every token's 8 routed experts in all 40 layers (eval callback on `ffn_moe_topk-*`; all tokens
marked as outputs, otherwise the last layer computes only the output row). 126,420 tokens of reika sessions rendered
with the GGUF's template (corpus local, not committed). `coldsim.py` picks the cold set on the first half, greedily by
routing count per byte over all (layer, expert) pairs, and scores the held-out second half:

| cold GiB | cold experts | cold routing mass | layers/token with a cold hit | p95 | tokens with no hit | layers hit per 512-token ubatch |
|---|---|---|---|---|---|---|
| 0.50 | 583 | 0.14% | 0.45 | 2 | 70% | 30.7 |
| 0.75 | 876 | 0.34% | 1.02 | 4 | 48% | 36.7 |
| 1.00 | 1167 | 0.59% | 1.75 | 6 | 32% | 39.0 |
| 1.50 | 1746 | 1.29% | 3.61 | 10 | 15% | 39.8 |
| 2.00 | 2328 | 2.25% | 5.88 | 15 | 7% | 40.0 |

- **Routing on this workload is far more skewed than assumed**: the least-used 1.5 GiB of experts carry 1.3% of
  picks (a 7k-token sample said 9%: a small calibration set badly overstates the tail -- use >= 60k tokens).
- **But a split costs per layer, not per hit, so it fails anyway.** ggml fixes the CPU/GPU split when it builds the
  graph, so every layer that contains a cold expert pays the round trip on every token, hit or not. From polite-mem,
  one CPU layer costs ~1.65 ms/token (ncmoe2 +3.3 ms for 2 layers) of which CPU compute is ~0.1 ms (8 x 0.8 MB of
  weights) -- the rest is the handoff. Cold experts in all 40 layers = ~60 ms on a 40 ms token. Concentrating them in
  a few layers degenerates to `--n-cpu-moe`. Avoiding the per-layer handoff needs the router result on the CPU
  before the GPU continues, which is the same sync. **Closed.** (The GPU cannot read pageable memory, so the cold
  experts cannot simply stay GPU-side and unwired.)
- **What the skew does buy: pruning.** Dropping the experts instead of offloading them has no handoff. ~1.0-1.5 GiB
  of experts carry 0.6-1.3% of held-out routing -- the shape that made the Qwen3.6 prune work. It is lossy (KL must
  be measured, and tasks outside the calibration corpus are where it bites) and needs per-layer expert counts
  (the stack's `patches/0007`, written for qwen35moe) ported to qwen4exp.

## 2026-12-06: two-stage output head -- paper gate (`tools/route-dump/head-requant.cpp`, `headsim.py`)

Idea: a cheap head on the GPU shortlists the top N tokens, the exact Q5_K head re-scores only those N rows on the CPU
during the logits copy (no extra GPU<->CPU handoff), so sampling at the card's top_k 20 sees exact logits whenever the
shortlist holds the Q5_K top 20. The Q5_K head (333 MiB) then need not be wired at all.
Method: `route-dump HIDDEN_OUT=` captured 8,192 held-out reika tokens' final hidden states; the offline Q5_K head
matches the GPU logits (max |diff| 0.005, same top 20 on 8/8). Cheap heads = ggml's own quantizers on the dequantized
Q5_K, imatrix = mean squared hidden state of tokens 0-4095 (unsloth's imatrix has no `output` entry); scored on
tokens 4096-8191. "All-20" = share of tokens whose cheap top-N contains every one of the Q5_K top 20:

| cheap head | MiB | top-1 agree | all-20 @N=32 | @48 | @64 | @96 | @128 | @256 |
|---|---|---|---|---|---|---|---|---|
| q4_K | 273 | 97.4% | 99.90% | **100%** | 100% | 100% | 100% | 100% |
| q3_K | 208 | 93.9% | 95.75% | 99.95% | **100%** | 100% | 100% | 100% |
| iq3_xxs | 186 | 92.5% | 91.48% | 99.73% | 99.98% | **100%** | 100% | 100% |
| q2_K | 159 | 88.0% | 67.60% | 93.90% | 98.29% | 99.58% | 99.93% | **100%** |
| iq2_s | 155 | 89.0% | 72.05% | 96.00% | 99.24% | 99.90% | **100%** | 100% |
| iq2_xxs | 125 | 84.6% | 47.41% | 84.25% | 94.36% | 98.95% | 99.71% | **100%** |

- **The gate passes**: every candidate reaches 100% on 4,096 tokens at some N <= 256 (i.e. miss rate < ~0.07%).
  Re-scoring 256 Q5_K rows is ~360 KB of reads, ~0.1 ms on the CPU.
- **Size is not speed here**: the head is one big mat-vec, so its time is bytes / that type's Metal kernel rate. Old
  op table: q5_K 76 GB/s, q4_K 90, q2_K 76, iq3_xxs 62, q3_K 56, iq2_s 40 -> estimated head time q5_K 4.6 ms, q4_K 3.2,
  q3_K 3.9, iq3_xxs 3.1, iq2_s 4.0, **q2_K 2.2 ms**. So q2_K @N=256 is the speed candidate (~-2.4 ms/token, ~+6%,
  -174 MiB wired if Q5_K leaves the GPU); q4_K @N=48 is the safe one (~+3.5%, matching oq4k's measured +4-6%).
  Estimates only -- the patch measures them.
- Risk to measure: an unwired Q5_K head is pageable; under pressure re-scored rows fault in from disk.

## 2026-12-06: two-stage head -- patch 0010, exactness (`bench/head-exact.sh`, results/2026-12-06-head-exact/)

Patch 0010: `LLAMA_HEAD_EXACT=<gguf with output.weight>` makes the trunk's own `output.weight` the shortlist head; in
`synchronize()` each output row's top `LLAMA_HEAD_N` (256) cheap logits are overwritten with f32 dot products against
the exact head's rows (mmapped read-only, not wired). Files: `head/Qwen4-35B-A3B-UD-IQ2_XXS-rbf16-hq2k-*.gguf` (the
served trunk with `output.weight` re-quantized Q5_K -> Q2_K, imatrix = mean squared hidden state from reika text,
11.65 GB vs 11.83) and `head/Qwen4-35B-A3B-head-Q5_K.gguf` (the trunk's Q5_K head bytes, unchanged, 333 MiB).

Exactness, greedy, 6 prompts x 128 tokens, top-20 logprobs per step, gaps to the top-1 (normalisation-free):

| comparison | identical text | same top-20 set | worst logprob-gap diff |
|---|---|---|---|
| base vs base (control) | 6/6 | 678/678 | 0 |
| **two-stage vs base** | **6/6** | **678/678** | **2.3e-5** (CPU vs Metal summation order) |
| Q2_K head alone vs base | 0/6 | 3/148 | 2.0 (diverges within 1-71 tokens) |

Re-score cost, in situ: first version ~1.2 ms/token warm (heap top-N 0.45 + scalar exact rows 0.7) gave the head's
gain back. Now: top-N ~0.11 ms (1-in-16 sample threshold, NEON block-max filter, ~470 survivors, nth_element); exact
rows ~0.1 ms intrinsic (8-way GCD), ~0.3-0.4 ms in situ because the head file is evictable: under the model's memory
pressure only ~39% of it stayed resident, 2-3 major faults per token warm, ~16 cold. Unrested machine, indicative:
two-stage 26.6-27.2 t/s vs base ~23-24 earlier the same session. Fresh-boot ABBA: `bench/two-stage-ab.sh`.

## 2026-12-06: two-stage head -- fresh-boot A/B (`bench/two-stage-ab.sh`, results/2026-12-06-two-stage/)

Fresh boot (uptime 6 min), apps closed, ABBA base / twostage / cheap, fresh server per arm, 120 s cooldowns, served
flags (64k, q4_0 KV, Q5_1 table). Means of two runs (ranges in the log; base and twostage decode ranges do not overlap):

| arm | wired added | pp1024 @0 | tg128 @0 | pp1024 @16k | tg128 @16k |
|---|---|---|---|---|---|
| base (Q5_K head on Metal) | 10.93 GiB | 241.8 | 25.02 | 204.3 | 24.03 |
| **twostage** (Q2_K + exact re-score) | **10.81** (-0.12) | 244.5 (+1%) | **26.80 (+7.1%)** | 206.2 (+1%) | **24.91 (+3.7%)** |
| cheap (Q2_K head alone, NOT exact) | 10.74 (-0.19) | 245.1 | 27.14 (+8.5%) | 206.6 | 25.89 (+7.7%) |

- Exact output (previous section) at +7.1% decode empty / +3.7% at 16k, prefill unchanged, 0.12 GiB less wired.
- The re-score costs ~0.5 ms/token empty but ~1.5 ms at 16k (twostage vs cheap), varying between runs (24.63 vs 25.19).
  Likely cause: the evictable head file's pages are pushed out (the 16k fill churns the page cache), so re-scored rows
  fault in from disk. Not confirmed -- the stats interval (512 rows) exceeded the ~258 rows each arm decoded.
- Candidate fix: copy re-scored rows into an in-process cache (anonymous memory is compressed, not dropped, under
  pressure); the head's vocab use is Zipfian, so a few thousand rows should cover most shortlists.

## 2026-12-06: two-stage head + row cache -- fresh-boot A/Bs (results/2026-12-06-two-stage-cache/, -two-stage-warm/)

Row cache (patch 0010, `LLAMA_HEAD_CACHE`, default 16384 raw Q5_K rows = 22 MiB anonymous memory, CLOCK). Simulated on
8,192 session tokens' Q2_K shortlists (56k distinct rows): LRU hit 60/75/86/92.5/96.8% at 2k/4k/8k/16k/32k rows.
Same boot, apps closed, ABBA base/twostage/twostage/base each; means of two:

| run | arm | wired | tg128 @0 | tg128 @16k | cache hit | disk faults/token |
|---|---|---|---|---|---|---|
| cold (fresh server, 256 tokens) | base | 10.94 | 25.34 | 24.43 | | |
| | twostage | 10.78 | 27.12 (+7.0%) | 24.95 (+2.1%) | 80% | ~13.5 |
| warm (`WARM=4`: 4 x 256 tokens first, every arm) | base | 10.98 | 25.22 | 24.13 | | |
| | twostage | 10.78 | 26.71 (+5.9%) | 25.00 (+3.6%) | 92.4% | ~2 |

Prefill +-1% throughout; decode ranges never overlap the base's. With the earlier uncached run (+7.1% / +3.7%):
**exact output at +6-7% decode on an empty context and +2-4% at 16k, ~0.17-0.2 GiB less wired.** The cache cuts
disk faults ~7x once warm (re-score ~0.4 ms/token) but does not close the gap to the Q2_K-alone ceiling at 16k
(25.9): ~1 ms/token there is still unexplained. Adopt as is; the remaining gap is a possible follow-up.

## 2026-12-06: two-stage head adopted (`HEAD=2` default in serve.sh)

The published Q2_K head's imatrix comes from public text: mean squared final hidden state over 4,096 tokens each of
wikitext-2 and llama.cpp source (`data/head-imatrix-public.f32`). Scored on the same held-out SESSION tokens as the
session-derived head: all-20 recall 98.56 / 99.80 / 99.95 / **100%** at N = 64 / 96 / 128 / 256 (session imatrix:
98.29 / 99.58 / 99.93 / 100%) -- no loss from calibrating on other text. Exactness re-checked on the final file (6/6,
678/678, 2.3e-5). `make-gguf.sh build` reproduces both files' sha256 (head-requant is deterministic).

## 2026-12-06: two-stage head guard (patch 0011), ON by default

Offline, on 4,096 held-out reika tokens, no token outside the 256 shortlist had an exact logit reaching the exact top 20
-- but the margin is thinner than recall@N suggests: the gap (20th exact logit minus the best cheap logit outside the
shortlist) was as small as 1.45, and the Q2_K head's error on tokens near the cutoff reaches 3.1 (p99 2.5). So a miss is
possible, just not observed. The guard re-scores every outside token whose cheap logit is within M of the 20th exact
logit; with M = 3.5 > the largest measured error, the exact top 20 holds by construction.

- **It catches what it should**: shortlist N=20 without the guard kept the right top-20 set on 41/678 steps; with
  M=3.5, 678/678 (logprobs within 2.3e-5 of the plain trunk), 5,084 catches. At N=256: 678/678, 0 catches.
- **Cost, fresh boot, `ARMS="twostage guard guard twostage" WARM=4`**
  ([`bench/results/2026-12-06-two-stage-guard/`](bench/results/2026-12-06-two-stage-guard/)): flagged 22-24% of
  tokens, 18.5 extra rows per token, ~0.1 ms/token. Decode @0 twostage 25.69 / 26.20 vs guard 26.08 / 26.98; @16k
  25.18 / 24.76 vs 24.99 / 25.10; prefill and wired identical. Not measurable end to end. **0 catches in 2,560
  guarded tokens.** Default on in serve.sh (`HEAD_GUARD=0` turns it off).

## 2026-12-07: MTP re-test after Qwen's MTP weight update (1207) -- now a clear win

Qwen re-released the MTP layer only (`blk.40`; HF commit e45bb952 touched the last three safetensors shards). Our
trunk's `blk.40` matches unsloth's updated UD-IQ2_XXS shard 1 in name, shape and type for all 30 tensors except the
router (ours BF16, theirs F32; the new router is still BF16-exact), so `tools/graft-mtp.py` ranged-downloads only those
~464 MiB and patches an APFS clone of the hq2k trunk (`...-hq2k-mtp1207-...gguf`); every other byte is unchanged.

bench/mtp1207-ab.sh, fresh boot, palindrome base/new3/old3/new2/new2/old3/new3/base, same prompts and settings as
2026-12-04 (greedy, thinking off, 300 tokens, 16k q4_0 KV), two-stage head + guard on in every arm:

| arm | copy t/s | novel t/s | copy accepted/drafted | novel accepted/drafted |
|---|---|---|---|---|
| base | 26.12 / 27.30 | 26.54 / 27.12 | | |
| old MTP, n_max 3 | 25.54 / 25.87 | 22.56 / 22.12 | 178/359 | 164/402 |
| **new MTP, n_max 3** | **35.97 / 35.88** | **31.23 / 31.28** | 212/259 | 196/306 |
| new MTP, n_max 2 | 33.25 / 33.08 | 28.80 / 30.20 | 188/220 | 175/248 |

- new3 vs base: copy +34%, novel +16%, ranges far apart; old MTP reproduces the 12-04 wash (novel -17% here).
  n_max 3 beats 2 on both prompts. accepted/generated: copy 212/300 = 71%, novel 196/300 = 65% of tokens drafted.
- Output: deterministic per arm (both runs of each arm hash-identical; old3 and new3 hash-identical, as they must be:
  verification decides). vs base the divergences are near-tie wording again (typing import order at char 49;
  "can hold" vs "holds" at char 107) -- same class as 12-04.
- Memory: `kern.memorystatus_level` after each arm: base 13-14, MTP 9-10 (16k ctx). Not yet measured at 64k.
- Untested: sampled decoding (temp > 0 lowers acceptance), long-context decode, real agentic turns.

### ...but at the SERVED config it is a loss (bench/mtp-64k.sh, same day, same boot)

64k ctx, ub 512, q4_0 KV, checkpoints, FA_MMA, two-stage head + guard, card sampling with thinking ON (temp 1.0 /
top_p 0.95 / top_k 20, seed 1, 600 tokens), base / mtp / mtp / base:

| arm | 8,161-token prefill | sampled decode | draft | wired after load | memory level / swap |
|---|---|---|---|---|---|
| base | 220.3 / 220.6 t/s | 26.69 / 26.98 t/s | | 12.51 / 12.39 GiB | 10-13 / 0 |
| mtp (new, n_max 3) | 193.5 / 196.2 t/s | 23.56 / 23.31 t/s | 332/799 (42%), mean len 2.24 | 13.41 / 13.29 GiB | 6 / 186 MiB |

- Decode -13%, prefill -11% (the draft context also processes every prompt token), +0.9 GiB wired at 64k -- level 6
  and the first swap on a fresh boot with apps closed. Sampling at temp 1.0 on reasoning text drops acceptance from
  65-71% (greedy) to 42%, below the ~55% break-even the 12-04 numbers imply for a verify pass here.
- So the greedy +16% does not transfer to how this model is served. NOT adopted; the stack keeps MTP=1 as an
  opt-in on serve-qwen4.sh (for greedy / low-temperature use) and the -mtp1207 trunk (~0.5 GiB, APFS clone).

## 2026-12-07: ngram-mod speculation (patch 0012 = the stack's n_rs_seq fix) -- correct and free, but no measurable gain; not enabled

- Gate 1 memory (bench/ngram-gate.sh, 64k served config, n_max 4): wired after load 12.33 vs base 12.32 GiB -- the extra
  recurrent-state rows are negligible here.
- Gate 2 correctness: greedy output byte-identical to base on both prompts. (The bench's "copy" prompt is really a
  C++ -> Python translation, so ngram drafted only 8 tokens on it: it is not a copy test. MTP did well on it by predicting
  structure, which ngram cannot.)
- Offline replay of ngram-mod's exact rules (tools/ngram-sim.py) over all 17 local Qwen4 reika sessions, 1,025 assistant
  turns, 779,687 generated tokens (reasoning + content + tool args), tokenized with the model's tokenizer:

  | n_match / n_max | accepted, % of generated | draft passes, % of passes |
  |---|---|---|
  | 24 / 4 (defaults) | 3.2% | 1.0% |
  | 12 / 4 | 7.3% | 2.7% |
  | 8 / 2 | 9.1% | 6.5% |
  | 8 / 4 | 10.8% | 4.7% |
  | 8 / 8 | 11.9% | 3.5% |
  | 6 / 2 | 11.7% | 9.5% |
  | 6 / 4 | 13.9% | 7.2% |

  Spread, not lumpy: the top 10 turns hold 13% of accepted tokens (938/1025 turns accept something at n_match 8).
- Verify cost (bench/verify-cost.py, cached 3.9k prompt, served config): decode step 38.4 ms; an n-token batch on the
  prompt path costs 47.9 / 64.9 / 73.4 / 123.2 / 166.4 ms for n = 1 / 2 / 3 / 5 / 9 (cost jumps between 3 and 5).
- Predicted decode gain: n_match 8 / n_max 4 +3-4.5%; 8 / 2 +5.5-6%; 6 / 2 +6.5-8%. Prefill untouched (no draft model).

- LIVE (bench/ngram-live.sh, same boot, served config + card sampler temp 1.0 / thinking on, 800 tokens, seed 1,
  palindrome base / 6-2 / 8-4 / 8-4 / 6-2 / base). Both prompts spent all 800 tokens reasoning (the reasoning is most of
  what real turns generate too):

  | arm | edit (comment every function of 12k chars of C++) | novel (B-tree explanation) |
  |---|---|---|
  | base | 25.35 / 26.35 t/s | 26.30 / 26.65 t/s |
  | ngram 6/2 | 26.00 / 25.97 t/s, 53 of 800 tokens accepted (6.6%) | 26.06 / 25.36, 0/8 |
  | ngram 8/4 | 25.51 / 25.83 t/s, 44 accepted (5.5%) | 25.93 / 25.47, 0/8 |

  Edit arms sit inside base's range; novel arms 1-4% under it (the few failed drafts cost a 2-3 token verify each).
  The cost model predicted ~+4% for the edit run's counts; measured ~+0.5% -- per-pass overhead beyond the batch cost
  eats most of it. Scaling that to the sessions' 11.7% coverage gives ~+1-3%, under this machine's floor. Wired memory
  unchanged. Patch 0012 stays (it is the correctness fix any ngram use needs); nothing is enabled.

### MTP n_max 2 at the served config, and where an MTP pass goes (bench/mtp-64k.sh NMAX=2, same boot)

| arm | prefill | sampled decode | draft |
|---|---|---|---|
| base | 219.8 / 220.4 t/s | 26.36 / 27.04 t/s | |
| mtp n_max 2 | 195.7 / 196.4 t/s | 23.47 / 24.34 t/s | 299/599 (50%), 1.99 tokens/pass |

- n_max 2 is no better than 3 (23.4). Per pass ~85 ms = a 3-token verify (~64 ms on the decode path, bench/verify-cost.py)
  + 2 draft steps at ~10 ms each. One MTP layer + the Q2_K head is ~3 ms of bytes and the draft rows' exact re-score
  ~1.3 ms (the two-stage hook runs on the draft context too), so most of a draft step is per-call latency (graph,
  sync, CPU top-k), which a compressed MTP layer would not touch. Break-even at 1.99 tokens/pass needs draft steps
  <= ~5 ms; +10% needs ~1.5 ms. Compressing the layer + skipping the draft re-score gets to ~7 ms: still ~-4%.
- The prefill loss is NOT avoidable logits: the draft context adds every prompt token with output off; it is the MTP
  layer's real forward pass (MoE + QSA) over the prompt.
- Side finding (LLAMA_HEAD_STATS=256): at 64k the two-stage head's exact re-score costs ~1.0 ms/token in BASE
  (20 major page faults/row, row-cache hit 85.5%) vs ~0.1-0.2 ms at 16k: the mmapped Q5_K head gets evicted under the
  64k working set. Not yet A/B'd at 64k against HEAD=1.

### MTP with probabilistic drafting (`--spec-draft-sampling probabilistic`: draft sampled, target verifies by rejection
### sampling, min(1, p/q) -- exact target distribution), served config, same session

| arm | prefill | sampled decode | draft |
|---|---|---|---|
| base | 219.9 / 219.9 t/s | 26.11 / 26.11 t/s | |
| mtp n_max 3, probabilistic | 195.9 / 196.6 t/s | 25.48 / 25.30 t/s | 358/719 (50%), 2.48 tokens/pass |

The best MTP variant at temp 1.0 (greedy drafting: 42%, 2.24/pass, 23.4 t/s) but still -2.7%: break-even is ~2.55
tokens/pass with ~10 ms draft steps. Prefill -11% and +0.9 GiB wired unchanged. MTP closed for the served config.

## 2026-12-07: two-stage head row cache size at 64k -- no effect (bench/head-cache-64k.sh)

HEAD_CACHE 16384 / 65536 / 131072 rows, palindrome, served config, LLAMA_HEAD_STATS=256: decode 26.79 / 26.06,
26.75 / 26.21, 26.08 / 26.80 t/s; hit rate 85.5-86.0% and ~20 major faults/row in every arm. The misses are first-touch
rows on a fresh server (stats cover its first 512 tokens), not capacity: a bigger cache cannot fix them. 16384 stays.

## 2026-12-07: decode at depth -- sized; little headroom (bench/depth-size.sh)

Served config, cooled (90 s after each fill), greedy 128 tokens on the cached prompt: decode **37.4 / 40.0 / 40.1 / 43.4
ms/token at depth 0 / 16k / 32k / 61k** (26.5 / 24.8 / 24.7 / 22.9 t/s). Fill rates ~224 / ~215 / ~200 t/s per segment.

Per-op GPU profile (GGML_METAL_PROFILE=2, two-stage head off -- see patch 0013), last decode graph, 16k -> 61k growth:
LIGHTNING_INDEXER indexer_score 0.33 -> 1.27 ms, GET_ROWS 0.33 -> 1.18, FLASH_ATTN_EXT 2.61 -> 3.15, TOP_K indexer_top_k
0.25 -> 0.63: **+2.7 ms, i.e. the QSA indexer pipeline (score every block, top-k, gather), linear in context.** At 61k it is
~3.1 ms of ~43 (7%); halving it would buy ~+3.5% at 60k and nothing at 16k. The rest of the 16k -> 61k speed-pass gap
(+3.4 ms measured vs +2.7 GPU) is plausibly the two-stage head's re-score faults (on in the speed pass, ~1 ms at 64k).
**So decode-at-depth kernel work is not worth a project; the long-session 20 -> 16 t/s is mostly NOT attention.**
(The 16k -> 32k step is flat because QSA reads a fixed block budget; the indexer scoring is what grows.)

The first profile attempt hung: GGML_METAL_PROFILE produced NaN logits and the two-stage shortlist search retried
forever (100% CPU in synchronize). Fixed by patch 0013 (NaNs ranked as -inf on the last attempt).

## 2026-12-07: long-session slowdown attribution -- it is heat (bench/session-attrib.sh, bench/heat-check.sh)

Replay of a real 42-turn reika session (numbers only logged; served config, card sampler, thinking on) against the cooled
clean curve (depth-size.sh: ~41.5 ms/token at 45k):

| turns | mean depth | decode ms/token | page-ins per decoded token | per prompt token | thermal |
|---|---|---|---|---|---|
| 1-14 | 31k | 48.8 | 48.6 | 6.9 | nominal -> fair |
| 15-28 | 44k | 53.6 | 12.6 | 9.6 | fair |
| 29-42 | 45k | 54.2 | 3.2 | 9.7 | fair |

Memory level 10-12 and swap flat throughout. Big fills ran at ~160 t/s (cooled ~200-215).
- Decode is not paging-bound: page-ins per decoded token FALL to ~3 (an n-gram row cache would not help decode).
- Two-stage head in a real session: 1.37 ms per decoded token (8 major faults/row, row-cache hit 90.9%) -- the exact head
  is mmapped and partly evicted. Holding it in anonymous memory (~0.35 GB) should cut that to ~0.2 ms: ~+2% decode.
- Prefill pages in ~9.5 pages (~150 KB) per prompt token -- n-gram table rows. Whether that stalls the GPU is untested.
- The replay's shedding is cruder than reika's (8 full re-prefills = 73% of its prefill time); real Qwen4 sessions are
  82-94% cached, so only the per-token rates transfer.

Heat check, same depth (45k cached), same server: fill 45k at 172 t/s (thermal nominal -> fair), then decode
**52.2 ms/token hot -> 40.8 after 180 s idle -> 40.8 after 360 s** (thermal back to nominal). **The whole late-session
decode gap (~+11-12 ms, ~28%) is thermal throttling after prefill**, recovered within 3 minutes of idle. Software levers
are only indirect (fewer bytes/joules per token); physical cooling is the direct one.

## 2026-12-07: prefill page-ins do not cost speed (bench/ple-warm.sh)

Served config, cache_prompt off, 4 disjoint 8k-token texts, each prefilled cold then again warm (same rows), 90 s idle
before every request, thermal nominal throughout: **222.6-224.9 t/s in all 8 runs, cold and warm within 0.3%**. Page-ins
stayed ~5.3-6.9 per prompt token even on the warm repeat, so they are not first touches of n-gram rows (those would be
cached the second time); they are page churn the GPU never waits on. **No prefill prefetch project.** The long-session
prefill drop (~215 -> ~160 t/s) is thermal, like decode.

## 2026-12-07: spread checkpoints + resident exact head (patches 0014, 0015; bench/ckpt-ab.sh)

Same 42-turn session replayed twice, 8-token answers so the prompts (the recorded history) are identical across arms:

| | prompt tokens processed | prefill time | full re-prefills | head re-score | head major faults/row | memory level (mean) |
|---|---|---|---|---|---|---|
| control (oldest-first eviction, mmapped head) | 473,092 | 48.0 min | 8 | 2.73 ms/row | 59.6 | 11.5 |
| LLAMA_CKPT_SPREAD=1 + LLAMA_HEAD_RESIDENT=1 | **304,655 (-36%)** | **31.3 min** | 1 | **0.89 ms/row** | **0.0** | 9.3 |

- Spread checkpoints: 7 of the 8 shed turns now restore to a checkpoint before the change (9.3k / 22.2k / 35.1k) instead
  of re-processing from 0 -- e.g. turn 30 40.9k -> 5.8k tokens, turn 38 46.3k -> 11.2k. The miss (turn 15) changed history
  at ~5.3k, before any kept checkpoint. Restores are exact (patch 0017-era check), so output cannot change.
  **Caveat:** the replay sheds far more crudely than reika (real Qwen4 sessions are 82-94% cached), so the real gain is
  smaller than -36%; the mechanism is what this shows.
- Resident head: major faults gone; ~144 minor faults/row remain (compressed pages), so 0.89 not ~0.2 ms. Costs ~0.35 GiB
  resident: mean memory level 11.5 -> 9.3. The short-answer replay inflates per-row cost in both arms (most rows follow a
  long prefill); the full-answer replay measured 1.37 ms/row mmapped.

Spread eviction is ON by default in the recipe build since patch 0016 (`LLAMA_CKPT_SPREAD=0` restores oldest-first).
Unmeasured trade-off: a chat client that regenerates or edits only the LAST turn rewinds just behind the tail, where
oldest-first keeps the most checkpoints; spread may have evicted a recent one there, so that case could re-prefill more.
Small at upstream's default of 32 checkpoints; the stack runs 4. Agentic use, the target, is what was measured.

## 2026-12-08: 128k context, ub 1024, upstream since base, ds4 (bench/ctx-ub.sh)

Served config, fresh boot, nothing else open.

| | wired after load | wired peak | memory level min |
|---|---|---|---|
| -c 65536 (2k prefill) | 12.45 GiB | 12.47 | 7 |
| -c 131072 (2k prefill) | 13.01 GiB | 13.21 | **5** |

**128k costs ~0.6-0.75 GiB** (KV is only in the 10 QSA layers) but already reaches level 5 on an idle machine: not a
daily setting on 16 GB.

ub 512 vs 1024, ABBA at -c 65536, one 16k-token prefill per server, 90 s idle before each, thermal nominal:
**ub 512 222.2 / 221.8 t/s, ub 1024 231.9 / 231.0 t/s: +4.3%, ranges far apart.** Wired peak minus after-load was
+0.23-0.26 GiB for both; after-load wired drifted 12.23 -> 12.49 over the run, so ub 1024's extra compute buffer is
within ~0.1-0.2 GiB; level minimum 7 / 7 / 7 / 6, no visible difference.

Upstream since our base (59b7165, 139 commits): nearly all Metal work since is F8_E4M3, the M5 tensor API, or already
in our tree. The FA `kv_rows` fixes (a4e5552, c8abb2d) do not apply: kv_rows is used only with a unified KV cache, and
the served single slot runs kv_unified = false. Backported a420321 (NORM fusion guard) as patch 0017 -- correctness only,
our outputs are bit-identical with it. 882eca0 (thin checkpoints by min-step spacing) overlaps patch 0015; not taken.
218c576 (qwen4exp build_qkv) matters only for fused-QKV files; ours has separate q/k/v.

ds4 (antirez/ds4) runs Qwen4 too, but at Q4_K routed experts + BF16 everything else (60.9 GiB) on M5-class machines;
nothing in it targets bandwidth on a 16 GB M2. Its ideas we already have or measured: lazy n-gram rows from the GGUF,
exact MTP sampling (a loss here at the served sampler), rounding-sensitive expert choice (our QSA KL floor). Its MTP
drafts against a truncated 98k-row vocab to save head reads; on our Q2_K shortlist head that saves ~1 ms of a ~10 ms
draft step -- not enough to turn the -13% MTP result around.

## 2026-12-08: prefill per-op profile (bench/prefill-profile.sh)

Served config at ub 1024, one 16k-token prefill. Unprofiled: **231.7 t/s**. Profiled (GGML_METAL_PROFILE=2, every op its own
command buffer: 190.4 t/s, so read SHARES, not times). GPU time by op class, first ubatch (depth 0) / last (depth ~15k):

| op class | depth 0 | depth 15k |
|---|---|---|
| dense matmuls (linear_attn_qkvz Q4_K alone 17.7 / 14.3%) | 43.5% | 35.2% |
| routed experts (MUL_MAT_ID) | 26.8% | 20.8% |
| sparse attention (FA 7.2 / 24.0%, indexer 0.2 / 1.7%) | 7.6% | 26.2% |
| elementwise / norms / hc pre-post / concat | 14.2% | 11.5% |
| Gated DeltaNet scan + conv | 7.8% | 6.3% |
| n-gram row gathers | 0.1% | 0.0% |

- **The DeltaNet scan is not a target** (6-8%): the sequential part of the arch is cheap at prefill.
- **FA grows with depth only until the QSA budget fills:** each query attends at most top_k = 2048 keys, so past ~2k depth the
  FA cost per ubatch is flat and only the indexer (1.7% at 15k) keeps growing linearly. Prefill does not keep slowing with depth
  beyond that, apart from heat.
- **The bulk is prefill-shape matmuls already near ggml's mul_mm ceiling** (65% of peak quantized, measured 2026-09 on this
  machine). Remaining levers are small: sparse-MMA tuning (C=64, more simdgroups; FA is ~24% at depth, so a 10-20% kernel gain is
  ~2-5% prefill at depth) and fusing the elementwise tail (a few %, overstated here by per-op dispatch).

## 2026-12-08: sparse FA K/V staging in column passes (patch 0018, GGML_METAL_FA_SPARSE_VS)

Op benchmark: `QSA_PERF=1 test-backend-ops perf -b MTL0 -o FLASH_ATTN_EXT` (served shape: 1024 tokens, dk/dv 256,
2 kv heads x gqa 8, top-k 2048, q4_0 KV). The patch 0009 kernel took **~115 ms per call at kv 16384**, ~0.3 TFLOPS of
useful work. Ablation (gathers zeroed / matmuls skipped): skeleton 25 ms, + gathers 57 ms, + matmuls 34 ms = 115 --
**perfectly additive, no overlap**: ~25.7 KB of threadgroup memory allowed one threadgroup per core, so nothing hid
one threadgroup's K/V gathers behind another's matmuls.

Fix: stage K and V as [C][D/VS] in VS column passes. S = QK^T accumulates over the same kk order, each output tile
gets the same diag-rescale + P*V sequence, so the output is **bit-identical**. The final [8][D] output goes through
the Q region in two column halves.

| VS | threadgroup memory | op time (kv 16384) |
|---|---|---|
| 1 (patch 0009) | 25.7 KB | 113.7-115.9 ms |
| 2 | 13.5 KB | 64.3-64.9 |
| 4 | 9.5 KB | 52.9-53.1 |
| **8 (default)** | **7.5 KB** | **49.7-49.9** |

Correctness: all QSA test cases (f16 / q4_0 / q8_0 x kv 4096 / 16384) pass against CPU for every VS and both the half
and the fp32 Q*K^T variants; the full FLASH_ATTN_EXT suite passes 5360 cases with 0 failures and then aborts on a
`kv_rows` assert -- identically with the original kernel (pre-existing; kv_rows needs a unified KV cache, which the
served single slot does not use; upstream a4e5552 fixes it). Model: a 12k-token prompt then 32 greedy tokens, old vs
new: same text, same top-5 candidates, **max logprob difference 0.0**.

End to end (`bench/fa-split-ab.sh`, served config, one server per arm, 16k-token prefill, 150 s idle before each):
new 260.8 / 260.3 / 260.3, old 231.1 / 232.2 / 231.9 t/s -> **+12.4%**, ranges far apart; decode 24.8-25.7 both.
A first pass at 32k-token fills (~2.5 min arms, 90 s idle, 3.4 GB swap with apps open) gave new 250.0 / 218.1, old
229.0 / 227.1 -- the last arm's DECODE fell 15% too, which this kernel cannot touch, i.e. machine state; arms that
long are thermally contaminated. Lesson again: an op-level ablation finds what end-to-end profiles call "capped".

The README depth table (2026-12-06 fresh-boot sweep) predates this patch; prefill there is now ~12% low past ~2k
depth. Re-sweep after a normal reboot.

## 2026-12-08: prefill matmuls against the chip's ceiling (Q4_PERF=1 Q4_PERF_BS=1024)

Every prefill matmul shape at 1024 tokens per call, each quant type against F16 at the same shape (the GPU's matrix
path with no dequant). Dense shapes: **2.0-2.5 TFLOPS for every served type, 89-117% of F16** (2-bit types often beat
F16: fewer bytes to stage); served types qkvz Q4_K 2.27, ssm_out Q6_K 1.82, hc_gate Q4_K 2.14. Routed experts
(MUL_MAT_ID, 256 experts top-8 -> ~32 tokens per expert): 1.6-1.8 TFLOPS, 91-97% of F16 at the same shape.
- No outlier like the sparse attention kernel was (~0.3 TFLOPS before patch 0018): the quantized kernels cost
  little over F16, and F16 itself reaches ~2.1-2.5 TFLOPS of the M2's ~3.6 nominal, i.e. ggml's general mul_mm limit
  on this GPU, as measured 2026-09 on another model.
- The one structural gap: MUL_MAT_ID's own F16 is ~20-25% below the dense F16 shapes (small per-expert batches +
  routing gathers). Experts are ~21-27% of prefill, so closing all of it would be ~5% prefill, in generic upstream
  code. Not pursued.
Prefill is now close to the ceiling on every measured part. (2026-12-12: cool, F16 reaches 2.4-3.1 TFLOPS and MLX's GEMM is no faster -- see that entry.)

## 2026-12-08: fresh-boot re-sweep (bench/sweep-final.sh, results/2026-12-08-sweep/)

Same method as 2026-12-06 (fresh server per arm, depths up then down, cooldowns), now ub 1024 + patches through 0018.
Fresh boot, apps closed, swap 0.00M throughout, memory level min 8-10, wired max 12.55-12.75 GiB.

| depth | pp1024 t/s | tg128 t/s | cold fill | 2026-12-06 (pp / tg / fill) |
|---|---|---|---|---|
| 0 | 252.7 / 253.1 | 26.50 / 26.44 | - | 235-239 / 25.4 / - |
| 16k | 241.0 / 242.3 | 25.10 / 25.09 | 62 / 63 s | 206-207 / 24.0-24.3 / 73 s |
| 32k | 241.4 / 238.6 | 24.53 / 24.35 | 126 / 130 s | 202-204 / 23.6-23.9 / 150 s |
| 60k | 222.9 / 226.1 | 23.65 / 23.65 | 273 / 278 s | 192-194 / 22.8-22.9 / 304-316 s |

Prefill +6% empty (ub 1024: pp1024 is one ubatch), +16-19% at depth (ub 1024 + patch 0018). Prefill is flat 16k ->
32k: QSA caps attention at 2048 keys per token. The 60k fill averages ~225 t/s vs ~260 for 16-32k fills: a 4.5-minute
arm heats up (fill rate is measured over the whole fill). Decode +3-4% on a build whose decode path did not change:
between-boot spread, not a gain to claim.

## 2026-12-08: small-batch pass cost at 16k depth (bench/batch-cost.sh) -- the verify side of speculation

Served config, 16k filled, then pure appends of n tokens (n_predict 0, checkpoints off, cache exact), 3 rounds
interleaved; medians (the first n=1 and n=16 of round 1 are warm-up outliers):

| n | ms per pass | marginal ms per extra token |
|---|---|---|
| 1 | 67.0 | - |
| 2 | 67.9 | 0.9 |
| 4 | 84.6 | 8.4 |
| 8 | 123.1 | 9.6 |
| 16 | 210.7 | 11.0 |
| 32 | 323.0 | 7.0 |

The n=1 pass is 67 ms against a ~40 ms decode step (tg128 at 16k = 25.1 t/s): ~27 ms is per-request server work
(a 16k-token prompt sent and prefix-matched per request), so read MARGINALS. **Each extra token costs ~8-11 ms, about
the routed experts' share of a step (~8 ms): the small-batch kernels are NOT inefficient** -- the always-on weights are
effectively read once per pass, and 2 tokens cost the same as 1. There is no kernel fix to make here.
Correction: an earlier estimate (~65 ms to verify 2 tokens vs ~77 for two steps) was wrong; the 2-token pass is ~1 step.
MTP's served-config loss therefore came from acceptance at temp 1.0 (42%), the ~10 ms draft step and its draft context
(-11% prefill, +0.9 GiB), not from verify cost.

Speculation economics on this model: a k-token verify ~ 40 + ~9.5 (k-1) ms plus the head per row (CPU re-score ~1-2.7 ms)
plus the drafter. For a block drafter (DFlash, k = 8): ~120-130 ms per pass = ~3.1 steps, so it breaks even at ~3.1
accepted tokens per pass (bonus token included) and reaches 1.25x at ~4. Whether a drafter reaches that at temp 1.0 with
thinking on is the open question; the engine side is not the obstacle.

## 2026-12-08: DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2) -- a loss here, closed

Head: 395M params, 5 SWA layers, 8-token blocks, reads target layers 19-35 (mean of the 4 hc streams); Q8_0
411 MiB, converted from RadixArk's BF16 (sha256 = Hub) with patch 0019 (converter set_vocab fix; the two-stage
head gated to the target context -- it asserted in the drafter's). `serve-qwen4.sh DFLASH=1 DFLASH_N=n` (opt-in).
Table: bench/results/2026-12-08-dflash-ab/results.md (16k, greedy, 256 tokens).

- **Every draft length is slower than no drafter**: decode 26-27 t/s base vs 13.0-18.1 (n 7), 18.0-20.6 (n 3),
  20.1-21.9 (n 2). Tokens per pass 1.7-2.5, against RadixArk's 4.3-5.8 (NVFP4 target, SGLang) and a community
  Q4_K_M port's 1.4-1.8x speedups on the same llama.cpp base. Break-even from the batch-cost measurement above is
  ~3.1 for 8-token blocks, ~1.7 for 3.
- **CORRECTED 2026-12-11: the cause was the taps, not the 2-bit trunk** -- the graph fed the drafter the stream mean before
  PLE; with the rows it was trained on (unsloth PR #544) tokens per pass rise 2.21 -> 3.05 (code, n 3). See the 2026-12-11 entry.
- **Not the head**: grafting the Q5_K head back into the trunk (splice.py, sha256 = make-gguf.sh's TRUNK_SHA) moved
  code acceptance 18 -> 22%, novel 11 -> 11%. The likeliest cause is the 2-bit trunk: the drafter conditions on
  intermediate hidden states, which IQ2_XXS moves further from what it was trained on than Q4/NVFP4 do. MTP, which
  conditions on the final state, kept 65-71% greedy acceptance on the same trunk. Not verified further (needs a
  >= Q4 trunk, which does not fit).
- **Memory**: level ~14 -> 3-5 at 16k, at n 2 as at n 7 (so it is the drafter + feature path, not the extra
  recurrent-state copies). At the served 64k that is swap.
- Speculation on this model stays closed: MTP (acceptance at temp 1.0), ngram (coverage), DFlash2 (acceptance on a
  2-bit trunk + memory). Verify cost is not the obstacle (~9.5 ms per extra token).

## 2026-12-08/09: checkpoint count and lossy checkpoint states (patch 0020; bench/ckpt-q8.sh, ckpt-floor.sh)

A DeltaNet context checkpoint is the 30 layers' f32 recurrent state, 63.1 MiB. Two ways to get more of them per MiB:

**Lossy states (patch 0020, `LLAMA_CKPT_TYPE`)**: re-encode s_l on save, decode on restore. q8_0 19.0 MiB, f16 33.1.
Judged by next-token top-20 KL against a fresh prefill of the same edited prompt (`bench/ckpt-q8-kl.py`: 10 points from
the 5 largest 2026-12-05..09 reika sessions at 4k-36k tokens, last message halved; fresh prefill is deterministic, fresh
vs fresh = 0). The floor arm is a fresh prefill at ub 512 instead of 1024 -- an ordinary rounding change:

| arm | mean KL | median | max | points perturbed | top-1 flips |
|---|---|---|---|---|---|
| f32 restore | 1.81e-3 | 0 | 1.81e-2 | 1/10 (a batch-split edge) | 0 |
| floor: ub 512 vs 1024 | 3.58e-3 | 0 | 3.58e-2 | 1/10 | 0 |
| q8_0 restore | 7.22e-3 | 8.34e-3 | 2.14e-2 | 10/10 | 1 |
| f16 restore | 1.02e-2 | 9.53e-3 | 2.38e-2 | 10/10 | 1 |

Rounding on this model shows up as rare spikes (QSA's discrete top-k), exact elsewhere; a lossy state perturbs EVERY
restored turn by about one spike's worth. f16 is no better than q8_0, so it is not a precision ladder -- any change to the
state moves QSA's selections. **Not adopted**; patch 0020 stays as an opt-in for a memory-bound setup.

**More f32 checkpoints** (`bench/session-attrib.sh`, the same 42-turn reika session as 2026-12-07, MAXTOK 8, ub 1024):

| checkpoints | prompt tokens | prefill time | full re-prefills | checkpoint memory |
|---|---|---|---|---|
| 4 | 304,655 | 1,811 s | 2 | 252 MiB |
| **8** | 273,606 (-10.2%) | 1,664 s (-8.1%) | 1 | 505 MiB |
| 12 (f16 states; counts unaffected) | 269,256 (-11.6%) | 1,651 s (-8.8%) | 1 | 757 MiB at f32 |

Six turns differ (15, 21, 25, 27, 38, 39); 4 -> 8 gets 88% of 12's saving, 12's extra is turns 38-39. Memory level
mean 7.5 / 8.3 / 8.3, min 6 in all three. **serve.sh and the stack now run 8** (`CKPT_N`).

## 2026-12-08: decode per-op profile at depth 0 / 16k (bench/decode-profile.sh)

Real decode 35.06 ms/token at depth 0, 41.62 at 16k (served config, 24 tokens). Serialized profiler (ranking only):
MUL_MAT 64-72%, a per-layer CPY of the DeltaNet state into the cache 7-10%, GATED_DELTA_NET ~2%, FLASH_ATTN_EXT 1.0 /
3.3 ms, RMS_NORM ~2%, every other op ~1% or less; ~2,420 kernels/token. **The state CPY is a profiler artifact**: a
trace in `ggml_metal_fusion_check_gdn_cache` shows GATED_DELTA_NET + CPY fused on all 30 layers in a normal run (the
kernel writes the state straight into the cache); the profiler's one-op-per-command-buffer mode does not fuse.

## 2026-12-09: small-op fusion ceiling -- nothing to win (bench/fusion-ceiling.sh)

Timing-only probe build (a temporary graph edit, not kept): `QWEN4_PROBE` deleted, from all 30 DeltaNet layers, the
gate prep (beta sigmoid, alpha + dt, softplus, * A), the q/k L2 norms, and the gated output norm (RMS norm * sigmoid(z)).
Output is wrong; the time is the most fusing those chains could ever save. Served config, depth 0, 64 greedy tokens,
arms interleaved (0 7 1 2 4 0 7 4 2 1 0), 60 s cooldown:

| removed | ms/token |
|---|---|
| nothing | 39.88, 37.52, 36.23 |
| all three | 39.34, 38.93 |
| gate prep | 35.83, 36.05 |
| q/k norms | 37.64, 35.99 |
| gated output norm | 38.42, 36.93 |

Every arm sits inside the unmodified build's own 36.2-39.9 spread (the runs drift faster over time); deleting all
three is no faster. The ceiling is under ~1 ms, consistent with 2026-12-04's ~0.7 us per dependent small kernel.
**Small-op fusion is closed, and with it the case for a persistent-megakernel rewrite on this machine.**

## 2026-12-09: repacked IQ2_XXS expert layout (Kapitsa-style) -- slower than stock (bench/iqmv/)

Kapitsa (nace-ai/kapitsa) decodes the same Qwen3.6 UD-IQ2_XXS file 1.38x faster than llama.cpp on a 16 GB M1 Pro and
keeps the IQ experts in its own layout: a uint2 of grid indices + signs/scale per 32-value sub-block, rows contiguous,
the fp16 block scales in a separate section. 2026-12-04 found stock's access pattern alone capped at ~62 GB/s, so this
was the untested axis. Standalone Metal harness (`bench/iqmv/run.sh`): Qwen4's IQ2_XXS gate/up shape (2048 -> 512,
8 of a 64-expert pool, 35 MB so DRAM-resident), 240 layers per command buffer, 9 reps ABBA, two runs; every kernel
matches a CPU dequant reference.

| kernel (gate + up + SwiGLU per layer) | us/layer | GB/s | vs stock |
|---|---|---|---|
| stock llama.cpp (2 mat-vecs + swiglu) | 100.8 | 42.9 | -- |
| repacked, stock's decode, separate | 109.4 | 39.5 | -7.9% |
| repacked, stock's decode, gate+up+SwiGLU fused | 106.5 | 40.6 | -5.3% |
| repacked, 64-bit-shift decode, best of 8 shapes (nr 2/4/8, nsg 2/4, fused) | 114.7 | 37.7 | -12.1% |
| repacked, tables in constant memory | 121.2-128.1 | 34-36 | -17..-21% |

With the arithmetic identical, the layout alone costs ~8%: keeping the fp16 scale in the same block as its indices (one
cache line) beats a separate scale section. Fusing gate+up claws back ~3%, not enough. Constant-memory tables are the
worst variant (divergent indices serialize), matching 2026-12-04's threadgroup-table result. Kapitsa's speed is not its
layout; it is more likely its requantized always-on path and engine structure. **Expert kernels: closed** (fourth try).

## 2026-12-09: Kapitsa's IQ2_XXS sign/subnormal decode -- 28% faster kernel (end-to-end and KL results below are INVALID)

**CORRECTED the same day, see "patch 0021" below.** `build-base` was rebuilt for llama-perplexity and llama-server after the
new kernel had been restored to the source tree, so both arms of kd-kl.sh and kd-ab.sh ran the NEW kernel (both arms' text
hash is the new IQ2_XXS kernel's, not the old one's). The harness and op-level numbers are right; "decode unchanged", "KL
identical" and the bandwidth-bound explanation are withdrawn.

Kapitsa's decode (src/kernels/iq.h `nh_x2_*`): a grid byte (8/25/43) read as fp16 bits is the subnormal m * 2^-24,
exactly; the 8 signs (7 stored + parity) are spread into the halves' sign bits with one multiply per 4 values; the
sub-block scale is the subnormal half (2s + 1) * 2^-24, and a row's sum is scaled by 2^45 at the end. Same values as
the byte + sign-table decode, fewer ALU ops per weight. On STOCK's layout (only the arithmetic changes):

- harness (`bench/iqmv`, IQMV_ONLY=kd), gate+up+SwiGLU per layer, two runs: stock 98.5 / 100.6 us -> grid in
  threadgroup memory **76.6 / 78.5 us (+28%)**; grid in constant memory +16%; gate+up fused +13%.
- in llama.cpp's `kernel_mul_mv_iq2_xxs_f32_impl` (diff kept as `bench/iqmv/llama-kd-decode.diff`, with an unbuilt
  IQ2_XS port): test-backend-ops 88/88 MUL_MAT + 75/75 MUL_MAT_ID pass; `Q4_PERF=1` MUL_MAT_ID, ABAB: 2048 -> 512
  57.2 / 57.6 -> **41.4 / 41.3 us**, 512 -> 2048 71.7 / 72.1 -> 57.0 / 55.5 us.
- decode-path KL vs the old kernel (`bench/kd-kl.sh`, llama-perplexity -ub 1, wiki + code): identical to the old
  kernel against itself (max 5e-5 = the .kld resolution, same top 100%).
- **end to end** (`bench/kd-ab.sh`, served config, 128 greedy tokens, ABBA x3): old 37.44 35.57 35.42 35.89 35.29
  35.75, new 35.86 35.39 35.79 35.47 37.19 35.35 ms/token -- medians 35.66 vs 35.63. Greedy text identical in all 12.

The op-level saving (~0.8 ms/token predicted for 48 calls) does not reach the token. In the graph the routed-expert
mat-vecs run concurrently with the shared expert's and the group is bandwidth-bound, so cheaper decode arithmetic does
not shorten the critical path; the op benchmarks run one kernel alone, where it is ALU-bound. **Not adopted.** (WITHDRAWN,
see the correction at the top of this section.)

## 2026-12-09: CPU-side gaps per decode token -- ~3 ms exists, made of sub-ms pieces (closed)

Temporary traces (`bench/gaptrace.diff`: `GGML_METAL_GAPTRACE` = Metal command-buffer GPU times per sync, `LLAMA_TTRACE`
= CPU timeline of one decode step, `GGML_METAL_CHUNK0`/`CHUNKMAX` = submit-chunk schedule; reverted after). Depth 0,
served config, last ~100 tokens of 128:

| per token (ms) | greedy | served sampler |
|---|---|---|
| GPU busy | 34.3 | 34.3 |
| GPU gaps inside the token (24 command buffers) | 0.83 | 0.83 |
| GPU idle between tokens (median) | 3.2 | 2.4 |
| -- head re-score (mean / median) | 2.06 / 1.37 | 0.89 / 0.71 |
| -- server + sampling outside llama_decode | 0.30 | 0.30 |
| -- set_inputs | 0.19 | 0.18 |
| -- rest (wake-up after waitUntilCompleted, encode before the first commit) | ~0.8 | ~0.8 |

Graph reuse works (build 0.002 ms). Encoding the whole graph takes ~4.7 ms of CPU but overlaps the GPU. Chunk sweep
(`bench/chunk-sweep.sh`): a smaller first chunk (16/32/64 nodes) did NOT cut the idle before the GPU starts; larger
later chunks cut the in-token gaps 0.83 -> 0.26-0.34 ms. ABBA x3 of 256:256 vs 256:1024 (`bench/chunk-ab.sh`): GPU
trace net -0.3 ms/token (in-token gaps -0.57, idle before +0.32); wall medians 38.2 vs 37.9 ms/token inside a
+-1 ms spread; greedy text identical. **Not adopted**: ~1% and below the end-to-end floor. Every remaining piece is
under 1 ms (re-score 0.7-0.9, `HEAD_RESIDENT=1` already cuts its disk-fault part), so further work buys <= 2-3%
that cannot be verified end to end here.

## 2026-12-09: MTP n_max 1 and where an MTP pass really goes (bench/mtp-n1.sh, mtp-profile.sh, kext-ops.py)

**n_max 1, probabilistic, served config** (64k, ub 1024, 8 checkpoints; palindrome, two 600-token sampled answers per arm;
NOT a fresh boot: 3.2-3.8 GB swap, browser open). n1kv = n1 + draft KV q4_0:

| arm | prefill 8k | decode btree | decode edit | accepted | wired | min level |
|---|---|---|---|---|---|---|
| base | 252.9 / 256.9 | 26.25 / 26.83 | 26.34 / 25.97 | | 12.6 GiB | 7-8 |
| n1 | 212.5 / 217.0 | 25.72 / 26.31 | 26.65 / 26.68 | 76% / 83% | 13.6-13.8 | 4 |
| n1kv | 215.4 / 218.8 | 26.23 / 26.67 | 25.61 / 26.45 | 76% / 77% | 13.6 | 4 |

Decode is a wash at ~1.8 tokens per pass; prefill -15%, +1.0 GiB. Not adopted.

**Pass timeline** (PTRACE build = bench/mtp-ptrace.diff; 16k ctx because 64k tripped the memory watchdog; medians, ms):
pass 37.7 base vs 66.6 n1; target GPU busy 34.4 vs **54.3**; both draft-context calls 5.0 GPU; head re-score 0.6 vs 2.2.
- **The cost is the 2-token verify (+20 ms), not the draft calls.** This contradicts batch-cost.sh (2026-12-08), whose
  "2nd token +0.9 ms" does not hold in the decode loop (its n=1 pass was 67 ms, not a ~40 ms step; cause not checked).
  Its "verify cost is not the obstacle" conclusion is withdrawn.
- **Why**: ggml-metal reads the weights once for 2-3 rows only for Q8_0/BF16/Q4_0-like types; K-quants need >= 4 rows and
  otherwise run one mat-vec per row. Op times 1 -> 2 rows: qkvz Q4_K 157 -> 276 us (x30), ssm_out Q6_K 63 -> 111 (x30),
  hc_gate Q4_K 14.6 -> 27.2 (x80), head Q2_K 2257 -> 4437; Q8_0 at the ssm_out shape 95.6 -> 96.0. About 8 ms per pass
  of repeated reads; routed experts add ~8 ms more (the two tokens mostly pick different experts).
- **Upstream's shared-read kernels do not fix it** (GGML_METAL_KEXT_MIN=2): Q4_K and Q2_K get SLOWER (qkvz 276-307 -> 368-397,
  head 4437 -> 6436-6880), Q6_K unchanged. They unpack 16 weights at a time and re-decode block headers.
- Open: a 2-row version of the plain K-quant kernels (unpack once, two accumulators). Ceiling if all ~8 ms goes: pass
  ~58 ms, ~+14-18% decode. Unknown: at 1 row Q4_K is bandwidth-bound, at 2 rows the arithmetic may become the limit.
- **The +1 GiB**: blk.40 weights 463 MiB + draft compute buffer 330 + draft KV 45. **Prefill**, first 1024-token ubatch: target
  GPU 3562 -> 3796 ms (graph 5510 -> 6864 nodes; cause not isolated), draft layer ~197 ms.

## 2026-12-09: 2-row Q4_K mat-vec (GGML_METAL_Q4K_R2=1, in bench/mtp-ptrace.diff) -- works, too small to rescue MTP (closed)

`kernel_mul_mv_q4_K_f32_r2`: the stock Q4_K arithmetic with each block read and unpacked once for 2 src1 rows (float2
accumulators). MUL_MAT q4_K tests pass against the CPU for all three variants. Op times, us, 25 s cooldowns, repeats within ~1%:

| 2 rows | qkvz 2048 -> 12288 | hc_gate 256 -> 8192 | 4096 -> 2048 |
|---|---|---|---|
| stock (one mat-vec per row) | 272.5 / 271.2 | 27.5 / 27.4 | 89.6 / 88.9 |
| **shared read (V=0, nr0 2)** | **224.6 / 225.5** | 20.6 / 20.4 | 73.2 / 73.9 |
| 16 weights of 2 subblocks per lane (V=2) | 291.7 / 291.3 | 19.5 / 19.3 | 94.0 / 94.1 |
| (one row, stock) | 154.8 | 15.3 | 46.4 |

Vectorised nibble unpacking (V=1) and other nr0 were slower on the large shapes. The shared read recovers ~40% of the repeated-read cost.

**In the graph** (mtp-profile.sh, n_max 1, 16k ctx, stock / r2 / r2 / stock, 300 tokens, same 128/170 drafts accepted): target GPU
54.78 / **52.50 / 52.58** / 54.88 ms per pass, decode 25.83 / **26.67 / 26.48** / 25.66 t/s: +3% over stock MTP, ~+2% over
no speculation (26.05, n=1, earlier the same day). Extending it to Q6_K and Q2_K at the same efficiency would save ~1.5 ms more,
i.e. ~+4% over base in total (estimate). Against that MTP costs -15% prefill (~0.7 ms per prompt token) and +1 GiB wired, so a turn
would need roughly one generated token per two prompt tokens processed just to break even. **MTP closed at the served config**;
the kernel is kept as a diff, not a patch: without speculation nothing runs 2-row batches.

## 2026-12-09: patch 0021 -- cheaper IQ2_XXS / IQ2_XS decode arithmetic: +3.2% decode cool, +2.4% hot (ADOPTED)

The decode above plus its IQ2_XS port, now built. Same weight values; the order of the float operations differs, so output is
equal up to rounding, not bit-identical. `GGML_METAL_PREP=IQ2XXS_TABLE_DECODE=1` restores the old kernels at run time.

- **Op level** (`Q4_PERF=1`, 8 of 256 experts, us, two rounds): IQ2_XXS 2048 -> 512 56-57 -> 41-42, 512 -> 2048 71-72 -> 57;
  IQ2_XS 65 -> 47 and 77 -> 63. test-backend-ops MUL_MAT 2782/2782, MUL_MAT_ID 1209/1209.
- **Cool** (`bench/fresh-ab.sh`, 60 s idle before each run, 256 greedy tokens, 6 interleaved runs per arm), median (range) ms/token:
  old 35.92 (35.85-36.80), IQ2_XXS only 35.48 (35.28-35.58), **both 34.80 (34.75-35.37)**. No overlap between old and both.
- **Hot** (`bench/hot-ab.sh`, 8 min of continuous decode, then arms alternated without cooling, 768 tokens, 6 per arm): old
  45.90, **both 44.82**; faster in 6 of 6 neighbouring pairs.
- **Rounding check.** Control = the old kernels with each grid entry's 8 products summed in reverse. Fixed text through the decode
  path (`bench/kd-kl2.sh`, -ub 1, q4_0 KV, 6 x 1024-token chunks, KL vs the old kernels):

| | wiki KL | wiki same top | wiki PPL | code KL | code same top | code PPL |
|---|---|---|---|---|---|---|
| control | 0.00319 +- 0.00019 | 97.62% | +0.23 +- 0.16% | 0.00106 +- 0.00006 | 99.54% | +0.06 +- 0.09% |
| **patch 0021** | 0.00313 +- 0.00017 | 97.75% | +0.28 +- 0.16% | 0.00100 +- 0.00007 | 99.48% | +0.13 +- 0.09% |

  At the rounding floor. Not tested at long context. Greedy text (`bench/kd-diverge.sh`, 3 prompts x 768): the old kernel reproduces
  itself bit for bit; the control splits from it on 3 of 3 prompts, patch 0021 on 2 of 3, at close calls between the top two words.
- Rebuilt engine at the served config through the launcher: text matches the tested arm, the switch gives the old text, 3 of 3
  tool-call round trips clean.

**Method lessons.** (1) Hash the binaries of an A/B and check each arm contains the code it should; KL at the .kld resolution
(max 5e-5) with 100% same top means the arms are the same program, because on this model any rounding change shows ~1e-3.
(2) `make` compares timestamps: three source swaps within a second built one binary three times (first kd-kl2 run, discarded).

**Soak curve** (same run, old kernels, depth 0): 36.2 ms/token (27.6 t/s) for ~150 s of continuous decode, then falling to a plateau of
~44-45 ms (22.3 t/s) from ~265 s, -19%. Server CPU is bimodal (~4.7 or ~11 ms/token) in both arms, cause unknown, no clear speed link.

## 2026-12-09: ub 2048, concurrency reordering, cold reads (nothing adopted)

- **ub 2048 vs 1024** (`bench/ub2048.sh`, fresh boot, ABBA, 16k prefill): 261.5 / 261.7 -> 265.1 / 264.8 t/s (+1.3%) for ~0.25 GiB more
  wired; output identical. Stays 1024.
- **Reordering** (`bench/overlap.diff`, `overlap.sh`, `overlap.py`): a decode token is 2,219 kernels in 1,415 barrier groups; true
  dependencies need at least 1,291. Lifting ggml's reorder limits gives ~1,340 groups and 36.91 -> 36.79 ms/token (8 runs per arm): nothing.
  A first 4-run round had suggested 3%; it was noise. Concurrency off: 37.5 ms in both runs, inside that round's spread.
- **Dependent cold reads** (`bench/coldread`, no arithmetic): 128 KB 40 GB/s, 576 KB 75, 1.1 MB 81, 2.2 MB 87-91, 14 MB 96. Repeating one
  block reads up to 367 GB/s from cache, so the op table flatters small tensors.
- **Private async-copy instructions** (`air.simdgroup_async_copy`): the macOS 26 runtime compiler rejects them.

**Open leads, unmeasured** (estimates; the QSA indexer lead became patch 0022, below): CPU time before the GPU starts on a single-ubatch prefill (0.2 s and 0.5 s
in mtp-profile's log; measured and closed, last section); op table after a soak, to find which kernels slow most; macOS Low Power Mode; llama.cpp PR #33645 (DeltaNet prefill).

## 2026-12-09: patch 0022 -- QSA block search in place, 2 tokens per tile (ADOPTED, bit-identical)

Each QSA layer scores every 4-cell block against the query (LIGHTNING_INDEXER, linear in context). Two changes:
- **No copy**: the graph gathered all pooled keys q4_0 -> f32 (GET_ROWS) per layer and ubatch; `ggml_lightning_indexer_rows` reads the
  cache rows through the cell list. `LLAMA_QSA_GATHER=1` restores the copy.
- **Tile**: the kernel multiplies 8 x 8 tiles with one token per tile, but this model has 4 indexer heads, so half of every tile was zeros.
  It now packs 2 tokens. Threadgroup shape swept (simdgroups x tokens): 8x8 17.3, 8x16 15.9, 8x32 15.1, 4x16 15.1, **4x32 14.5**, 2x32 19.7 ms.

| per layer (`test-backend-ops perf -o LIGHTNING_INDEXER_ROWS`) | 16k context | 60k context |
|---|---|---|
| prefill, 1024 tokens | 7.3 -> **3.9 ms** | 27.3 -> **14.5 ms** |
| decode, 1 token | 17 -> **15 us** | 79 -> **47 us** |

**End to end** (`bench/deep-ab.sh`, served config, 60k prefill from empty, 90 s idle, 256 greedy tokens; old = patches through 0021):

| run | idle before | prefill | first 24,576 tokens | decode at 60k |
|---|---|---|---|---|
| 1 old | 7 min | 238.8 t/s | 89.98 s | 41.71 ms |
| 2 new | 2 min | 227.9 | 89.37 | 40.02 |
| 3 new | 2 min | 225.0 | 89.33 | 40.40 |
| 4 old | 2 min | 217.8 | 89.96 | 41.61 |

- The pre-set rule (both new prefills beat both old) FAILED: run 1 had a longer cooldown and throttled from ~41k tokens instead of ~27-31k.
  Before throttling the repeats agree within 0.04 s: -0.7% time over 24.6k tokens, -1.2% per step at 24k. On the hot plateau (~50-57k) the new runs
  are ~4% faster than run 4, which may have started warmer.
- Decode at 60k -3.4%, ranges apart but n = 2, and more than the op benchmark predicts (~0.3 ms); the copy probably costs more in the graph,
  where the keys are not already cached (not confirmed).
- **Bit-identical**: 256 of 256 tokens with top-5 logprob differences of exactly 0 at 16k and at 60k. Rebuilt engine: LIGHTNING_INDEXER 240/240, the new rows
  test 24/24, MUL_MAT_ID 1209/1209, 3 of 3 tool-call round trips clean.
- **Method**: a 60k prefill A/B measures cooldown unless every run starts equally cool. The server's per-2048-token progress lines before the first
  slowdown are far more precise than the total.
- Not ours: `test-backend-ops -o FLASH_ATTN_EXT` aborts after 5,360 passing cases, before and after this patch, on an assert that plain upstream
  contains (K/V row lists of unpadded length); this model's graph does not use row lists.

## 2026-12-09: GPU idle on short agent turns -- 0.1-0.4 s per turn, no single cause, nothing worth patching (closed)

`bench/short-prefill.sh` (+ `.py`, trace build `short-prefill.diff`): a real tool-calling loop, served config but `-c 40960`, 18-26k tokens deep, the
model's own replies fed back, new text every turn. Turn sizes from 1,121 real Qwen4 reika turns (tool-result characters / 3.3: p10 75, p25 194,
median 692, p75 1,853). Request sent -> first streamed token, mean of 3 turns per size, one run, Chrome open, memory level 8 and 2.5 GB swap at the end:

| target size (actual new tokens) | first token | GPU idle | n-gram reads | template + tokenize | last 4-token pass |
|---|---|---|---|---|---|
| 75 (76-79) | 0.74 s | 110 ms | 8 ms | 40 ms | 76 ms |
| 200 (190-201) | 1.18 s | 131 ms | 17 ms | 47 ms | 81 ms |
| 700 (642-672) | 2.88 s | 151 ms | 60 ms | 32 ms | 83 ms |
| 1850 (1519-1678) | 6.87 s | 384 ms | 237 ms | 44 ms | 79 ms |

(The last three columns are wall time; the 4-token pass is mostly GPU time, so it is not part of "idle".) The rest of the idle time is the 1-2
checkpoint copies (~10-60 ms per turn) and graph build + allocation (~10-30 ms). The cache matched on every turn: no restores, no re-prefill.

- **N-gram reads are the only part that grows**: ~0.1-0.2 ms per new token. In a long prefill they hide behind the previous ubatch; a turn's first ubatch
  has nothing to hide behind, and above 1,028 tokens the checkpoint split makes the server wait before the last 1,024 tokens too. The old 0.2 s / 0.5 s are
  consistent with this: the first full ubatches after a load spent 0.5-0.7 s here, later ones 0.1-0.3 s.
- **They cannot be issued faster** (`bench/pleread`, no model, cold random pages of the real table): the current single-threaded madvise takes ~17 us per page at
  2,500 pages; madvise on 4-16 threads or plain reads on 8-64 threads were at best ~7% better, several worse. That is ~1 GB/s of 16 KB reads.
- **Starting them earlier** (hash the new tokens right after tokenizing, read in the background) would be exact. Estimated ~0.19 s on the 41% of turns above
  1,028 tokens and ~0.03 s on the others: ~0.1 s per turn, against an estimated ~44 s of model time per turn (6 s prefill, 38 s decode): **~0.2%**. Not built.
- **The 4-token pass** exists so a checkpoint sits just before the end of the prompt. Dropping it would save under 0.1 s per turn, but one changed reply would
  then re-prefill the whole last tool result (~2.8 s at the median), so it stops paying if more than ~3% of turns diverge. Kept.
- (WRONG, see the checkpoint regression section: real logs give 58%.) **Decode is ~85% of model time per turn** by the same estimate, so sustained decode speed is where the remaining time is.

## 2026-12-09: which decode matmuls slow down when hot (bench/opsoak) -- arithmetic-heavy ones up to 1.65x, memory reads 1.05x

`bench/opsoak`: real trunk weights (4.1 GiB, a subset of the expert layers), the decode matmul groups in decode's own proportions plus two controls, run
without pausing for 8 min from thermal state 0, kernels serialized. The serialized profiler cannot do this: it idles the GPU between ops. Flat for ~150 s, then
slower, plateau from ~270 s: the same shape as the decode soak. Medians, cool = first 2 min, hot = 285-411 s (`table.py`), one run:

| group | MB/token | cool ms | hot ms | added ms | slowdown | GB/s cool -> hot |
|---|---|---|---|---|---|---|
| qkv_gate q4_K | 425 | 4.65 | 6.31 | +1.66 | 1.36x | 91 -> 67 |
| head q2_K | 167 | 2.27 | 3.74 | +1.47 | 1.65x | 73 -> 45 |
| exp g/u iq2_xxs | 104 | 1.98 | 3.09 | +1.11 | 1.56x | 52 -> 34 |
| exp down iq2_xs | 58 | 1.64 | 2.56 | +0.91 | 1.55x | 35 -> 23 |
| hc_up q4_K | 94 | 1.33 | 1.97 | +0.64 | 1.48x | 71 -> 48 |
| exp g/u iq2_s | 43 | 1.28 | 1.84 | +0.56 | 1.44x | 34 -> 23 |
| shexp down q8_0 | 45 | 0.89 | 1.40 | +0.51 | 1.57x | 50 -> 32 |
| ssm_out q6_K | 206 | 2.42 | 2.90 | +0.48 | 1.20x | 85 -> 71 |
| exp g/u iq2_xs | 39 | 0.81 | 1.23 | +0.43 | 1.53x | 48 -> 31 |
| attn_q q6_K | 138 | 1.57 | 1.97 | +0.40 | 1.25x | 88 -> 70 |
| exp down iq2_s | 22 | 0.73 | 1.09 | +0.36 | 1.49x | 29 -> 20 |
| exp down iq3_xxs | 26 | 0.66 | 1.00 | +0.34 | 1.51x | 39 -> 26 |
| shexp up q8_0 | 89 | 1.21 | 1.46 | +0.25 | 1.20x | 73 -> 61 |
| hc_down q8_0 | 181 | 2.29 | 2.46 | +0.17 | 1.07x | 79 -> 74 |
| attn_out q6_K | 69 | 0.85 | 1.01 | +0.17 | 1.19x | 81 -> 68 |
| router bf16 | 42 | 0.61 | 0.67 | +0.06 | 1.10x | 69 -> 62 |
| CTL alu | 45 | 0.50 | 0.75 | +0.25 | 1.50x | in cache |
| CTL mem f32 | 107 | 1.14 | 1.20 | +0.06 | 1.05x | 95 -> 90 |
| **all matmuls** | 1746 | 25.2 | 34.7 | +9.5 | 1.38x | |

- **The GPU clock drops, the memory barely does.** Reading memory loses 5%; pure arithmetic loses 50%; the Q2_K head loses 65%. So when hot, a kernel's
  arithmetic per byte decides its speed, and kernels that looked memory-bound cool (Q4_K at 91 GB/s) become arithmetic-bound (67).
- **Consistency check**: matmuls add 9.5 ms here; real decode goes 34.8 -> 44.8 ms/token (+10.0, patch 0021's A/Bs). Decode's other ops, ~10 ms cool,
  are not measured here and must slow somewhat too, so this loop probably runs a little hotter than real decode. Use the ranking, not the third digit.
- **Targets, with the most each could save hot** (to ~90 GB/s, the memory control's hot rate; real gains will be smaller):
  1. Q2_K head, 3.74 ms: at most ~1.9 ms (~4% of a hot token). The kernel is upstream's original one. Lowest risk: it only makes the shortlist, the top 20
     are re-scored with the exact head.
  2. Q4_K (qkv_gate + hc_up), 8.3 ms: at most ~2.5 ms. Any new float order changes rounding, so it needs the KL control run as in patch 0021.
  3. Q8_0 shared-expert down (512 -> 2048), 1.40 ms vs 0.73 for the same bytes in the 2048 -> 512 shape: short rows, the problem patch 0005 fixed for Q4_K.
     ~0.7 ms if it matched.
  The experts (10.8 ms hot) have the largest gap to memory speed, but patch 0021 already took the cheap part.

## 2026-12-09: Q2_K head kernel without integer conversion (bench/q2k-kernel.diff) -- faster head, FAILED the end-to-end A/B twice, not adopted

A masked 2-bit field read as a half is a subnormal, q x 2^(bit - 24) exactly, so one 32-bit AND unpacks two weights and the int -> float conversion goes away.
`GGML_METAL_PREP=Q2K_INT_DECODE=1` restores the old kernel. 8 or 16 rows per simdgroup are slower than 4.

- **Output**: 248,320 of 248,320 logits identical on a random input (control: scaling one term by 1 + 2^-20 changes 96% of them); through the model without the
  exact re-score, 6 prompts, 590 of 590 steps with the same top 20 and zero logprob difference. MUL_MAT 2782/2782, MUL_MAT_ID 1209/1209, both kernels.
- **Head alone, cool** (`opsoak/headmv`): 2.29 -> 1.82 ms, 73 -> 92 GB/s.
- **End to end** (`q2k-ab.sh`; rules set before the run), ms/token:

| | old | new | rule | |
|---|---|---|---|---|
| cool, 6 per arm | 36.50 (36.01-37.26) | 35.88 (34.92-36.37) | ranges do not overlap | failed |
| hot, 6 per arm | 44.8 | 45.8 | new wins >= 5 of 6 pairs | failed: 1 of 6, mean +0.78, se 0.30 |

  Hot runs drifted from 42 to 46 ms during the test, 2.6 GB swap at the end.
- **Op mix, hot** (`opsoak/q2k-hot.sh`, run afterwards to explain this; 5 min soak, same binary, 60 s per arm, 6 pairs): head 4.06 -> 2.66 ms (mean -1.41, se 0.06, 6 of 6).
  Other matmuls +0.09, se 0.38: no sign that a faster head slows the rest, but a loss of up to ~0.8 ms is not excluded. Total -1.32, se 0.44, 6 of 6.
- **The two hot results contradict each other** (+0.78 vs -1.32 ms) and this is unexplained. Real decode also runs the small ops, the CPU re-score and at ~3x the
  memory. Not adopted until `bench/q2k-repeat.sh` (fresh boot, 12 hot pairs, same rules) settles it; report it together with the failed run.
- **Fresh-boot repeat (`q2k-repeat.sh`, `bench/results/q2k-repeat-2026-12-09-2128`; 0 swap throughout, level 13-14, same binaries and rules): failed again.** Cool 35.52 (34.91-35.94) ->
  35.08 (34.30-35.37), ranges overlap. Hot: new faster in 6 of 12 pairs (rule: 10), mean -0.34 ms, se 0.25. All 18 hot pairs of both runs: mean +0.03 ms.
  The cool medians agree (-0.62, -0.44 ms, close to the -0.47 of the head alone); the 1.4 ms the op mix saves hot does not show up in real decode. Cause unknown.
  **Dropped.** An op-mix saving when hot is not evidence of a decode saving; the other kernel targets above need an in-situ measurement first.
- **Limits of this hot A/B**: each arm restarts the server, neighbouring runs of one arm differ by up to ~1.5 ms, and speed still drifts 43 -> 46 ms after the 8 min soak.
- **Server CPU per token is not a throttle stage**: this run shows 9-10 ms at thermal 0 and 4.6 ms at thermal 1, switching between requests of one server.

## 2026-12-09: REGRESSION from spread checkpoint eviction (patches 0015/0016) in real reika sessions; prefill is ~half of model time, not 15%

Engine timings in reika's debug logs, Qwen4 sessions since 12-05 (`bench/reika-reread.py`). Re-read = tokens the server had already processed or generated:

| | prefill share of model time | note turns: n, median / mean re-read, mean s | their share | sheds: n, mean s, restored from 0 |
|---|---|---|---|---|
| oldest-first, 4 checkpoints | 42% (10.8 of 25.6 h) | 735, 620 / 1451, 10.7 | 8.5% | 70, 247, 70 |
| **spread, 4 checkpoints** (4 sessions) | **63%** (6.6 of 10.4 h) | 241, **9654 / 9854, 68.6** | **44.4%** | 19, 215, 14 |
| spread, 8 checkpoints | 46% (0.7 h, 1-3 short sessions) | none occurred | -- | none |

- **Cause (reproduced live, next section)**: after its first shed reika ends each request with a temporary note (a user message) that is gone next round, so the
  next request must restore to the note's start. The server checkpoints there, then again 4 tokens before the prompt's end. Spread eviction removes the most crowded
  checkpoint, which is the one at the note. The logs show the same old restore point (e.g. 34,114) used for 10 rounds in a row while the prompt grows to 55k.
- The 42-turn replay that justified 0015 (-36% prompt tokens) had no such notes. In real sheds it helped little: 14 of 19 still restored from 0.
- 8 checkpoints do not remove the cause; unmeasured on note turns.
- **Fix to build**: never evict a checkpoint the current request created while an older one exists. Until then `CKPT_SPREAD=0` gives the first row's behaviour.

## 2026-12-09: CPU threads / polling: no effect (gate failed), but the server's CPU level tracks speed

`bench/threads-cool.sh`, 4 servers x 3 requests per arm: median CPU 7.3 ms/token default, 7.1 `-t 1` (prefill -3%), 6.8 `-t 2 --poll 0`; gate was -2 ms. Hot A/B not run.
Across all arms, requests at ~4.6-6 ms CPU decode 0.8-1.3 ms faster than those at ~8-10 (2nd request 34.88-34.97 vs 35.62-36.21, 3rd 34.79-35.09 vs 35.48-35.63: no overlap).
Corrects "no clear speed link" above. Hypothesis, untested: macOS places the decode thread on efficiency cores; a higher thread QoS would test it.
- **Corrections**: "re-read" above = previous prompt + reply - cache_n, so it includes the old note (~350 tokens, discarded, not re-read). 12 of the 735 note turns are not note costs but
  returns from a side conversation (6-10 requests, consistent with a reika subagent) that replaced the only slot: 41-53k tokens, 271-377 s each, 4.2% of model time.

## 2026-12-10: replay with trailing notes and sheds; pinned checkpoints pass (patch 0023, served since 2026-12-10)

`bench/note-replay.sh`: 60 requests with one real session's prompt sizes (filler text), 3 sheds, 30 note turns, 8 checkpoints; tokens re-read:

| | note turns: median / total | 3 sheds | all prompt tokens |
|---|---|---|---|
| oldest first (`LLAMA_CKPT_SPREAD=0`, served since 12-09) | 276 / 8,370 | 106,579 | 206,420 |
| spread (the regression) | **3,154 / 111,319** | 98,543 | 301,333 |
| spread, note checkpoint protected (`=2`) | 276 / 8,370 | 98,543 | 198,384 |
| **oldest first + `LLAMA_CKPT_PIN=1`** | 276 / 8,370 | **87,247 (-18%)** | **187,088 (-9.4%)** |

- Pins = two checkpoints kept out of eviction: where the first assistant message starts, and the first unchanged message after the last shed's changed ones. Rule set beforehand: notes
  <= 8,370, sheds <= 90,600. All three sheds restored at a pin, within 18 tokens of the change. The replay's change points (6.2-6.7k) are earlier than real ones (mean 12.4k).
- Real logs (`bench/shed-estimate.py`, 89 sheds): task pin 2.8% of model time, + previous change point 3.6%, ideal 5.4%. Verdict = the same log check after real sessions.
- Served build (patch series 0001-0023) replayed: token counts identical to the tested build on all 60 requests (`bench/results/2026-12-10-pin-served`).
- The first version pinned a position no request ever checkpointed (found in review, before its test): the first request must checkpoint at its generation prompt.

## 2026-12-10: a conversation can go to the SSD and back exactly (bench/slot-swap.sh) -- worth building for side conversations

Served engine and config, 45,000 tokens + checkpoints: 501 MiB, save 1.24 s, restore 0.13-0.34 s (file still in the page cache), against 234 s to process them. Memory level 12 -> min 11, 0 swap.
Top-20 logprobs of 16 greedy tokens bit-identical to the live state for an append, a rewind through a saved checkpoint, and after a 5k side conversation. Ceiling 4.2% of model time.
The automatic version is the next section.

## 2026-12-10: automatic slot swap passes (patch 0024, `LLAMA_SLOT_SWAP=<dir>`, served since 2026-12-10)

Saves the slot when a request shares < 1,024 tokens with a conversation of >= 8,192; restores the saved conversation that a request continues. 4 files, oldest dropped first, mode 0600, deleted after
a restore and at a normal stop, stale ones at startup; no save under 10 GiB free disk. Skipped with mtmd, LoRA or `cache_prompt: false`.

- `bench/swap-replay.sh`, 44k main conversation, 3 subagents (3 requests each) in a row, then the next turn: **44,704 -> 1,042 prompt tokens, 264.6 -> 10.1 s**. Save 3.1 s (870 MiB with 8 checkpoints),
  restore 0.8 s. cache_n and top-20 logprobs equal an uninterrupted run on all 4 main requests (32/32 steps), a shed included; re-reading from 0 instead differs on 16 of 24 (batch split).
  Min memory level 6 in all three arms (the machine was already ~3.3 GB into swap).
- `bench/swap-edge.sh`: 4 subagents taking turns all restore, and so does the main conversation; a file cut in the state or in the checkpoints is detected, the prompt processed again, logprobs equal to
  a fresh server's; files of a `kill -9` are gone once the next server is up. Run 1 failed one check: a subagent of 8,068 tokens is under the save minimum (test error; sizes raised, all rerun).
- Limits: 5+ long subagents without a main turn push the main conversation out (one full re-read, as before). No checksum: a file altered without changing its length would not be noticed.
  Ceiling from real logs 4.2% of model time.
- Served build (patch series 0001-0024) re-run: launcher smoke test (`bench/swap-launcher.sh`), the 44k replay (main turns 32/32 steps identical) and all edge cases pass; `edge/result.txt` is that run.

## 2026-12-10: where the power goes in a hot real session -- CPU, charging and screen drawing are not levers (closed)

`sudo powermetrics --samplers cpu_power,gpu_power,thermal,tasks -i 5000 -n 12`, twice, during a real reika session on the served config (n=2 captures of 60 s, one session;
decode ms/token was not recorded for the same minutes):

| | capture 1 | capture 2 |
|---|---|---|
| thermal pressure | Heavy 7 / Moderate 5 of 12 samples | not sampled |
| GPU power | 3.4-5.0 W | 2.9-4.2 W |
| CPU power | 0.34-1.40 W | not sampled |
| GPU active frequency (max state 1398 MHz) | 774-943 MHz | 661-872 MHz |
| GPU idle residency | 0-14% (10 of 12 samples under 6%) | 0.7-1.9% |

- **Real sessions throttle deeper than `heat-check.sh` reproduces**: that bench saw thermal "fair" and +28% decode; here pressure is Moderate/Heavy and the GPU runs at about 50-65% of its top clock.
- **CPU is not where the heat is**: under 1.5 W against 3-5 W for the GPU. Thread count, polling and thread QoS cannot free heat budget (QoS could still change latency; the 12-09 hypothesis stays untested).
- **Charging**: battery held at 80%, AC attached, not charging. Not a heat source here.
- **Other processes**: llama-server ~0.2 core; iTerm2 0.12-0.30, WindowServer 0.14-0.23, Nori ~0.09, reika (node) ~0.04-0.10, plus Chrome and Spotlight workers. More CPU time than the server, but inside that < 1.5 W.
- **Screen drawing takes ~3-4% of the GPU**: Activity Monitor, same session: llama-server 91.2% GPU (56:34 GPU time), WindowServer 2.9% (1:29), Nori Helper 0.9% (0:31), iTerm2 0.0%
  (under 1 s). Reducing reika's redraw rate or changing iTerm2's renderer is worth 1-2% at most. Not pursued.
- `powermetrics --show-process-gpu` reports 0.00 GPU ms/s for every process on macOS 26.5.1, llama-server included; use Activity Monitor's "% GPU" column instead.
- Low Power Mode was off; still unmeasured. `EFFORT=low` was declined by the user on quality grounds, not measured.

With the kernel, thread and speculation work above, this leaves no software lever for the sustained regime except processing fewer tokens (patches 0023/0024); the rest is heat removal.

## 2026-12-10: thread priority: no effect (rule failed); the decode thread is already user-interactive

Tests the 12-09 hypothesis. `bench/qos-cool.sh`, one binary (series 0001-0024 + `bench/qos.diff`, env-gated), 4 servers x 3 requests per arm, interleaved, 60 s idle before each:

| arm | prefill t/s | decode ms/token, median (range) | server CPU ms/token, median (range) |
|---|---|---|---|
| default | 252.8 (249.9-253.5) | 36.19 (34.91-37.37) | 8.4 (4.7-9.8) |
| `LLAMA_QOS=1` (main + ggml worker threads at user-interactive) | 254.4 (253.2-255.0) | 35.73 (35.06-37.41) | 9.1 (4.9-9.7) |
| `--prio 2` | 253.6 (253.6-255.3) | 35.80 (34.85-37.55) | 8.9 (4.8-10.1) |

- Rule, set beforehand: median decode >= 0.5 ms below default and no range overlap. Neither arm passes (-0.46 and -0.39 ms, ranges overlap fully). Text identical in all 36 requests.
- **The main thread already logs QoS 0x21 (user-interactive) in every server**, with or without the switch, so the hypothesis "the decode thread sits at a low class" was wrong for a
  server started from a terminal. `--prio 2`: the process-priority half fails without root (`Permission denied`); the per-thread half raised no warning.
- The low/high server CPU levels still appear in all three arms (4.7-5.6 vs 7.1-10.1 ms/token), and low-CPU requests are again mostly the faster ones (34.85-35.18 vs 35.35-35.86 on
  later requests; one slow default server is the exception). Priority does not select the level. Cause still unknown; not pursued (<= 1 ms cool, and CPU is < 1.5 W when hot, section above).
- Not adopted; `bench/qos.diff` is kept for the record, the served build does not contain it.

## 2026-12-10: first real-log check of pinned checkpoints + slot swap (patches 0023/0024): sheds no longer restore from 0

`bench/reika-reread.py` (new group: sessions from 2026-12-10 09:13 UTC), 3 real reika sessions, 2.26 h of model time:

| | prefill share | sheds: n, mean re-read, mean s, restored from 0, change point - restore | note turns: n, median / mean re-read, mean s, share |
|---|---|---|---|
| oldest-first, 4 checkpoints (before 12-08) | 42% | 70, 35,307, 246.5, 70, 11,810 tokens | 735, 620 / 1,451, 10.7, 8.5% |
| spread, 4 checkpoints (the regression) | 63% | 19, 31,929, 214.7, 14, 8,034 | 241, 9,654 / 9,854, 68.6, 44.4% |
| **oldest-first + pins + slot swap** | 40% | **8, 22,919, 143.4, 0, -345** | 71, 842 / 1,053, 7.4, 6.5% |

- **Pins work on real sheds**: all 8 restored at a checkpoint next to the change point (mean 345 tokens before it); re-read -35%, time -42% against the pre-spread baseline. n = 8, one user, 3 sessions.
  Sheds are still 14.1% of model time: the change points are early, so most of the prompt after them must be read again whatever the checkpoint.
- **The note-turn regression is gone**: back at the pre-spread level.
- **Slot swap: no evidence either way.** No note turn restored from 0 (12 of 735 before, 9 of them subagent returns), but at that rate ~1 was expected in 71. Needs a session with a long subagent run.
- User report, same sessions: a little more stable than before the spread regression (anecdotal).

## 2026-12-10: upstream + unsloth's fork since base; patches 0025 (Metal Q4_K dequant) and 0026 (server) ADOPTED

Survey: upstream master is 213 commits past BASE (74 newer than the 12-08 survey); unsloth's fork (`unslothai/llama.cpp`) is a set of pinned PRs on
upstream plus qwen4exp/Metal branches. Taken:
- **0025 = unsloth e67b7909d** (branch `pin-metal-q4k-dequant`, not upstream yet): `dequantize_q4_K` computed the high-nibble scale as `half d / 16.h`,
  which rounds once `d/16` falls into half's subnormal range. Used by prefill mul_mm / mul_mm_id and GET_ROWS; decode's mat-vec has its own math.
- **0026 = upstream b40e0def7** (#33777): a slot aborted by a failed decode clears its prompt (the batch may not have reached memory). With 0024
  this also keeps slot swap from saving that prompt.

Gate (`bench/q4k-fix-ab.sh`, results/2026-12-10-q4k-fix/):
- Op: unsloth's small-scale GET_ROWS case fails with the old line (ERR 0.145) and passes with it; GET_ROWS / MUL_MAT / MUL_MAT_ID q4_K pass vs CPU.
- **It changes the served model's output**: greedy split at token 0 on a 3.9k and an 18-token prompt, token 184 on a 6.8k prompt. Same-binary
  controls (old x2, new x2) are identical to the last logprob, so it is the change, not noise -- QSA's top-k amplifies any prefill rounding.
- **Quality unchanged**: KL vs the Q8_0 CPU reference (kl-weights.sh, exact head, 6 x 2048) old / new: wiki 0.2073 / 0.2079, code 0.1317 / 0.1320
  (± 0.005); same top 81.85 / 81.95%, 93.19 / 93.29%. New vs old directly (wiki): mean 0.0042, median 0.0013, same top 97.6% -- above the
  0.0016-0.0031 summation-order controls, but neither build is closer to Q8_0. Prefill ~10.2 s/pass both.
- **How much the bug touched** (`bench/q4k-count.py`, results/.../q4k-count.txt): not a few blocks -- **82% of all Q4_K super-blocks** (5.69 M of
  6.95 M), because this model's Q4_K scales sit routinely below 16 x 2^-14 (~9.8e-4). Served tensors: `attn_qkv_gate` (30 DeltaNet layers) 85%,
  `hc_attn_up` 55%, `hc_ffn_up` 40%; the rest are blk.40 (MTP, not served). But the error is small: the high-nibble half of each affected block had
  its scale off by **0.16% on average** (max 0.5-2%), against a Q4_K per-weight quantization error of several percent. Hence a measurable shift
  (KL 0.0042 old vs new) with no quality change (KL vs Q8_0 tied).
- Adopted as correctness: the fix matches the CPU reference by construction, at no measured cost.

Not taken (checked):
- unsloth `metal-qwen4exp-decode` (qwen4exp decode fusions, tuned on M5 Max): small-op fusion, closed 12-09 (ceiling < ~1 ms/token); its
  matmul parts target short Q8_0 / Q5_K rows (our short rows are Q4_K, patch 0005; the Q5_K head is on the CPU).
- upstream a105b1924 / 0a069810e (MTP fixes, postdate BASE, so the 12-07 n_max 2-3 runs lacked the hnorm fix): they raise acceptance on
  self-fed draft steps; 12-09 showed the 2-token verify cost is what blocks MTP. Speculation stays closed.
- unsloth `pin-qsa-allfit` (skip the block search while all blocks fit top-k): < ~2k tokens only. `qwen4exp-qsa-inplace`: = patch 0022.
  `pin-qwen4-ple-rowpair`: 256-block table types only (ours is Q5_1). Device argmax pins: greedy only.
- Upstream last-layer early crop (not qwen4exp), PLE direct conv (tiny op), per-split host copies, MoE cache, F8 / M5 Metal work.

Open leads:
- **upstream d521ac526** (#33007, QSA selection as K/V row lists): replaces the n_kv-wide mask, but only CPU/CUDA have the new op, so Metal keeps
  the mask; our sparse kernels build their lists by scanning that mask, O(n_kv) per row. Profile the mask build + scan at 60k first.
- **upstream PR #33645** (Metal Gated DeltaNet prefill, open): DeltaNet is 6-8% of prefill, ceiling ~3-5%; measurable at the op level.

## 2026-12-10: upstream PR #33645 (8-lane Gated DeltaNet prefill) on the M2 -- patches 0027 + 0028, ADOPTED (+1.7% prefill)

PR #33645 (open, based on our exact BASE) adds a GDN prefill kernel that maps 4 state rows to each 32-lane SIMD group (8 lanes per row)
for 128-wide rows, a scalar gate, one sequence and chunks of 128+ tokens. **It is gated to `gpu_family == 10` (Apple10 = M5), so as merged it
never runs on an M2 (Apple8).** Patch 0028 enables it on every family; the PR's own pipeline checks (execution width 32, threadgroup size)
still apply. `GGML_METAL_GDN_LANES8=0` reverts. Qwen4's shapes qualify: ne00 = ne20 = 128, scalar gate, one snapshot; it fires on the
1024-token ubatches and stays off for decode (verified with a temporary log line on the served model).

- Op: 92/92 GATED_DELTA_NET cases pass vs CPU with the kernel forced on (the 128-token cases run it) and off.
- Speed (`bench/gdn-lanes8-ab.sh`, served config, one 16k-token prefill per server, 90 s idle, thermal nominal, same binary, env only):
  on 266.3 / 264.9 / 265.8 / 266.8, off 262.2 / 260.9 / 261.5 / 261.4 t/s -> **+1.7%**, ranges apart. Decode 25.9-26.8 both.
  About what the profile allowed: DeltaNet was 6-8% of prefill, so the kernel is roughly 1.3x faster here (the PR measured 1.4-1.7x on an M5).
- Output: KL on vs off (wiki, 6 x 2048) 0.0034, median 0.00095, same top 97.9%; control off vs off **0** (max 5.7e-5), so the shift is the
  kernel's summation order (8-lane partial sums), the same size as the 0.0016-0.0031 summation-order controls. KL vs Q8_0: wiki 0.2088,
  code 0.1322 vs 0.2079 / 0.1320 without it (± 0.005): tied.
- Note: `llama-perplexity` and `llama-server` drop ggml-metal's INFO lines, so a kernel's own log line does not prove it ran; a nonzero
  on-vs-off KL against a zero control does.

## 2026-12-10: QSA row lists (upstream #33007) -- ceiling ~2% at 64k, not ported (bench/qsa-mask-cost.diff)

#33007 hands flash attention a list of each token's selected cells instead of an F16 [n_kv x n_tokens] mask. Same selected keys, so
quality is untouched (only summation order would change). On Metal the PR keeps the mask (its new op is CPU/CUDA only), and our sparse
path builds its index lists from that mask with a separate compaction dispatch inside the FA op. What a port could remove is that
compaction plus the mask build (TOP_K_MASK), minus the cost of building the lists. Priced at the op level
(`bench/qsa-mask-cost.diff`: QSA_PERF adds 64k and decode cases plus a served-shape TOP_K_MASK case; `GGML_METAL_FA_IDX_REPEAT=N` runs
the idempotent compaction N times, cost = (t5 - t1) / 4; two rounds agree; results/2026-12-10-qsa-mask-cost/):

| depth | compaction, prefill ubatch / decode token | TOP_K_MASK | x 10 QSA layers, prefill | share | x 10, decode | share |
|---|---|---|---|---|---|---|
| 16k | 2.1 ms / 22 us | 1.2 ms / 10 us | 33 ms of ~3.9 s | **~0.8%** | 0.32 ms of ~40 ms | **~0.8%** |
| 64k | 6.1 ms / 71 us | 2.7 ms / 11 us | 88 ms of ~4.6 s | **~1.9%** | 0.82 ms of ~42 ms | **~1.9%** |

An upper bound (building the lists is not free), below the 3% bar set beforehand, so not ported: a Metal kernel for the list op plus a
sparse-kernel input change for ~1-2% at 32-64k. Re-open if contexts beyond 64k become normal (the cost is linear in depth).

Side observation, not chased: the sparse FA op itself grows 50 -> 82 ms per layer per ubatch from 16k to 64k at the op level, of which the
compaction is only ~4 ms. ~10 x 28 ms = ~6% of a ubatch, about the 16k -> 60k prefill drop in the 12-08 sweep (241 -> 224 t/s, partly heat).
Row lists would not touch it (same keys read). The benchmark's picks are synthetic; if real, the likely cause is K/V gather locality across
a larger cache -- profile a real 60k ubatch before believing it.

## 2026-12-10: real 60k prefill profile -- the depth cost is the QSA selection, not attention (bench/prefill-profile.sh NTOK=61440)

Follow-up to the side observation above (the synthetic op benchmark had the sparse FA op growing ~30 ms per layer per ubatch from 16k
to 64k). Served config, one profiled 61,440-token prefill (`GGML_METAL_PROFILE=2`, every op its own command buffer, so read
differences, not absolute times), fresh server, 60 s idle. Per-ubatch GPU time, ubatch 4 (~4k depth) -> ubatch 60 (~61k):

| op (10 QSA layers) | ~4k | ~61k | growth |
|---|---|---|---|
| total | 3619 ms | 3873 ms | **+254 ms (+7.0%)** |
| LIGHTNING_INDEXER (block search) | 8.1 | 141.0 | +133 (52% of the growth) |
| FLASH_ATTN_EXT (incl. the mask compaction) | 452.8 | 517.2 | +64 (25%) |
| TOP_K (indexer_top_k) | 5.1 | 45.8 | +41 (16%) |
| TOP_K_MASK (indexer_sel) | 2.6 | 14.3 | +12 (5%) |
| matmuls (sum) | 2452 | 2454 | flat |

- **The synthetic FA growth does not happen on real picks.** Real FA grows 6.4 ms per layer per ubatch, which is the compaction's own
  growth priced above (0.4 -> 6.1 ms); the attention math itself is flat with depth, as QSA's 2048-key cap says it should be. The
  benchmark's 30 ms came from its synthetic picks. Side lead closed.
- **The whole depth slowdown is the QSA selection**, and it matches the sweep: +7% GPU time per ubatch here, 241 -> 224 t/s (-7%) between
  16k and 60k in the 12-08 fresh-boot sweep -- so that drop was this, not heat. Matmuls are flat, so no throttling inside this run.
- Remaining levers, all small: the block search (already halved by patch 0022) is 3.6% of a 60k ubatch -- it does ~8 GFLOP per layer per
  ubatch at ~0.55 TFLOPS against ~2 TFLOPS for ggml's matmuls, so perhaps ~2% at 60k and ~1% at 30k if it reached matmul speed; TOP_K
  1.2% at 60k; row lists (compaction + TOP_K_MASK) ~2% at 64k, priced above. None cross the 3% bar on its own.

## 2026-12-11: DFlash2 with the fixed taps (unsloth PR #544) -- the 12-08 loss was a tap bug; copy-heavy +20% at 16k, does not fit at 64k (closed)

unsloth PR #544 (open, `bench/dflash-taps.diff`, src/ part only, applies on the served series): for the layers a DFlash drafter reads, the qwen4exp
graph published the plain mean of the 4 hc streams taken before PLE; RadixArk's Qwen4-35B-A3B drafter was trained on the next layer's mixed hc rows
(`attn_mix.cur`, after PLE). No new op or compute. `LLAMA_DFLASH2_HC_MEAN=1` restores the old taps, so one binary runs both arms.
Upstream's other DFlash change since base, ffed92e85 (optional attention biases), does not apply: this drafter has no bias tensors.

Greedy, 16k, 256 tokens, fresh server per arm, 90 s idle (`bench/dflash-ab.sh`; results/2026-12-11-dflash-taps/results.md):

| arm | code edit t/s | tokens per pass | novel t/s | tokens per pass |
|---|---|---|---|---|
| no drafter (first / last arm) | 25.64 / 26.38 | 1 | 26.81 / 27.62 | 1 |
| n 2, fixed taps | 28.02 | 2.56 | 23.64 | 1.90 |
| **n 3, fixed taps** | **31.18 (+20%)** | 3.05 | 20.87 (-23%) | 1.98 |
| n 7, fixed taps | 30.94 | 4.34 | 17.41 | 2.10 |
| n 3, old taps | 22.45 | 2.21 | 18.76 | 1.65 |
| n 7, old taps | 17.14 | 2.39 | 13.92 | 1.73 |

- **The tap fix is the cause**: old taps on the same binary reproduce 12-08 (2.21 / 1.65 at n 3); fixed taps raise tokens per pass ~40-80%.
  Text is identical between old and new taps at each draft length. The 12-08 "2-bit trunk" explanation was wrong.
- **First drafter to beat no drafter on this model, but only on copy-heavy output.** A pass costs ~96-98 ms at n 3 (~2.6 plain steps of
  37.3 ms), ~140 at n 7, so break-even is ~2.6 tokens per pass at n 3. Novel text accepts ~0.6 per position, which caps tokens per pass at
  ~2.2 (n 3) and 2.5 (any n): a loss at every draft length, whatever the drafter. The verify cost (extra rows read extra experts) is what sets
  this on the M2; on a 5090 an extra verify row costs ~12% of a step and the same acceptance wins.
- **Memory**: level 3 in every drafter arm at 16k (10-11 without). At the served 64k (results/2026-12-11-dflash-taps-served/) the
  no-drafter arm ran (25.87 / 26.67 t/s, card sampler, thinking on); loading the n 3 drafter took the level 86 -> 0 and swap 5.3 -> 6.4 GB
  in ~3 min and the Mac crashed (OOM). Swap was already 5.3 GB from the greedy run. **Not servable at 64k on 16 GB.** The drafter's own KV
  is small (5 layers x 2 KV heads x 128, SWA 2048: ~10-20 MiB); the cost is its weights (411 MiB), the draft context's compute/output
  buffers (sized from the target's ubatch and 248k vocab; the draft context's n_ctx is hard-coded to the target's), and the target's
  feature path. Not broken down further.
- Not pursued: `ngram-mod,draft-dflash2` (llama.cpp uses the first type that returns a draft, so DFlash still drafts on prose); an
  acceptance-gated on/off switch (best case a wash on prose + the copy gain, still pays the memory); DMTP (arXiv 2611.37561: MTP drafts
  the first token, DFlash the rest, +10-28% accepted length over DFlash on Qwen3.6-35B-A3B; SGLang only, no Qwen4 checkpoint, needs both
  heads' memory, and does not change the verify cost).
- Speculation on this model stays closed for serving. If memory ever allows (smaller ctx, or a smaller drafter quant), n 3 with these taps
  is the setting to test, at the served sampler, behind a kill guard (not a logger).

## 2026-12-11: sparse FA vec kernel takes the M2's tuned NE -- 12-21% faster at the op level, null end to end (closed, not adopted)

A literature/engine/source survey (2026-12-11) found one Metal path that skips the M2's tuning: when sparse attention is on,
`ggml_metal_op_flash_attn_ext` uses `fa_vec_baseline_cfg` (NE 1 for dk/dv 256) instead of `fa_vec_pick`, although the Apple8 table has a
row for exactly the served case (`ggml-metal-tuning.cpp:320`, q4_0 256/256 decode -> Q 1, NE 4). The comment only requires Q == 1; the
kernel already indexes its sparse list by NE (`spidx[NE*cc + ty]`). This hits decode and every sparse batch of <= 32 tokens (agent-turn
appends), not prefill at ub 1024 (sparse_mma). `bench/fa-sparse-ne.diff`: take NE from `fa_vec_pick` with Q forced to 1,
`GGML_METAL_FA_SPARSE_NE` = unset (tuned) / 0 (old baseline) / 1|2|4 (forced), plus `QSA_PERF=2` decode cases in test-backend-ops.

- Correctness: `test-backend-ops -o FLASH_ATTN_EXT` passes at every head size with NE 0/1/2/4/unset (hsk=256: 188/188, incl. the q4_0
  sparse decode case at 32k). (Unrelated: the full FLASH_ATTN_EXT run aborts on a `kv_rows` case, `!has_rows || ne11_attn % NCPSG == 0`,
  on the served binary too; this model does not use kv_rows.)
- Op level (`QSA_PERF=2`, served shape: 2 KV heads x gqa 8, top-k 2048), two interleaved reps, us per call:

  | q4_0 KV | NE 1 (old) | NE 2 | NE 4 (tuned) |
  |---|---|---|---|
  | decode, 4k / 16k / 64k depth | 204 / 222 / 274 | 245 / 263 / 320 | **169 / 186 / 240** (-17 / -16 / -12%) |
  | 16-token append, 4k / 16k / 64k | 2500 / 2570 / 2750 | 2920 / 3000 / 3190 | **2010 / 2030 / 2200** (-20 / -21 / -20%) |

  f16 KV moves the same way (decode 152 -> 112 us at 4k). NE 2 is slower than both.
- Output: `llama-perplexity -c 8192 --chunks 2 -b 16 -ub 16` (every token through the small-batch sparse vec kernel at 4-8k depth;
  kl-weights.sh's -c 2048 / -ub 256 never runs it), q4_0 KV, same binary. new vs old: code mean KL 0.0008 (same top 99.5%), wiki 0.0030
  (97.6%); old vs old control 0 on both. Summation order, the same size as the 0.0016-0.0034 controls above.
- End to end (`bench/fa-sparse-ne.sh speed`, served config at 64k, 16k-token prompt, 90 s idle, decode 256 tokens, thermal nominal,
  same binary): round 1 (new old old new new old old new) new 26.07 / 26.51 / 25.82 / 26.20 vs old 26.28 / 25.65 / 25.58 / 25.60
  (+1.4%); round 2 (reversed order) new 25.83 / 25.52 / 25.64 / 26.53 vs old 25.46 / 26.31 / 26.37 / 26.36 (-1.0%). Pooled +0.2%.
  The arm spread (25.5-26.5, ~4%) is over twice the predicted effect: 10 layers x ~35 us = ~0.35 ms of ~38 ms per token (~0.9%).
  8-token appends (225-272 ms both arms) are too noisy to read; prefill unchanged (~267 t/s).
- **Not adopted**: same verdict as the Q2_K head kernel (12-09) -- a real op-level win that does not show end to end, and far under the
  3% bar. The skip is upstream and not M2-specific (Apple7-9 all have NE 4 rows for these shapes); it would matter more on a chip where
  attention is a bigger share of the token. Worth reporting upstream.

## 2026-12-11: Metal fast math vs safe math -- fast math is not a source of error here (closed)

Metal release builds compile the embedded shader library with the default `MTLCompileOptions`, i.e. fast math (reassociation,
approximate built-ins, finite-math assumptions); only `GGML_METAL_SHADER_DEBUG` builds pass `-fno-fast-math`. The question: is fast
math part of the 0.0016-0.0034 summation-order floor that QSA's top-k amplifies, and is it costing accuracy? `bench/safe-math.diff`
adds `GGML_METAL_MATH=safe|relaxed` (sets `options.mathMode` for every library compiled at load time), same binary both arms.

- Correctness: MUL_MAT, MUL_MAT_ID, GATED_DELTA_NET, TOP_K, TOP_K_MASK, LIGHTNING_INDEXER, ARGSORT, SOFT_MAX, RMS_NORM, GET_ROWS,
  SSM_CONV all pass vs CPU in both modes.
- Op cost of safe math (`Q4_PERF=1`, `QSA_PERF=2`, one rep, `results/2026-12-11-safe-math/op-perf.txt`): Q4_K mat-vec +40-110% (the
  hot qkv_gate and hc_up shapes), Q5_K/Q5_1 +6-57%, Q6_K/Q8_0 +4-18%, IQ2/IQ3 experts -6..+12%, sparse decode FA (q4_0) +11-56%,
  GATED_DELTA_NET +3.7%, LIGHTNING_INDEXER +1.5%, TOP_K +0.3% (sums over all cases). Arithmetic-heavy decode shapes pay; large
  memory-bound shapes barely move. A whole-library switch is out on speed alone.
- Output (`bench/safe-math.sh`; exact head as served, f16 KV unless noted; 6 x 2048 for q8/floor, 2 x 8192 at ub 1024 q4_0 KV for deep):

  | question | fast | safe |
  |---|---|---|
  | KL vs the Q8_0 CPU reference, wiki | 0.2088 | 0.2077 (± 0.005) |
  | KL vs the Q8_0 CPU reference, code | 0.1322 | 0.1316 (± 0.006) |
  | summation-order floor: GDN 8-lane on vs off (control 0 in both) | 0.00343 | 0.00348 |
  | safe vs fast directly at 8k, QSA engaged (control 0) | -- | code 0.0021 / wiki 0.0062 |

- **Fast math is not the floor and costs no accuracy**: safe math is tied with fast against Q8_0, and the GDN on/off floor is the same
  in both modes -- the floor comes from deliberate summation-order differences between kernels, which exact IEEE ordering inside
  each kernel cannot remove. Switching modes is itself a one-time shift of about floor size (larger on wiki at 8k), with no quality
  gain. The fast arm reproduces the 12-10 served number (wiki 0.2088) exactly.
- A scoped version (safe math only for the indexer / top-k / router softmax / argsort, ~free by the op numbers) has nothing to buy
  given the above. Closed.

## 2026-12-11: patch 0029 -- 0021's decode on the IQ3_XXS / IQ2_S experts, Q8_0 short rows on every simdgroup (+3.3% cool, +1.3% hot, adopted)

From a review of where decode time still goes: 0021 covered the IQ2_XXS / IQ2_XS experts (32 of 40 layers), but the other 8 layers
carry IQ2_S gate/up/down (24 tensors, 1.97 GiB) and IQ3_XXS down (8 tensors, 0.78 GiB) on the old table decode. Separately, the Q8_0
mat-vec starts each of its 4 simdgroups 8 blocks apart, so a 512-wide row (16 blocks: `ffn_down_shexp` x 40, k = 256 `output_hc_up`)
left 2-3 simdgroups idle.

- IQ3_XXS shares IQ2_XXS's 7-bit sign index + parity, so 0021's helpers apply as-is (grid from the threadgroup copy, scale
  0.5 + s as subnormal half 2s + 1, row sum x 2^46). IQ2_S has 8 explicit sign bits: `iq2s_kd_dec8` spreads only the low 7 by
  multiply (8-bit copies overlap and carry into sign bits -- the first version failed 3 of 49 tests for exactly that; checked
  exhaustively on the host for all 256 sign bytes after the fix) and puts bit 7 where the parity went.
- Q8_0: `nsg = min(4, ceil(blocks / 8))`, same per-lane work.
- Correctness: MUL_MAT 2782/2782, MUL_MAT_ID 1209/1209 on the rebuilt served build.
- Op time (`Q4_PERF=1`, 2 interleaved reps, `results/2026-12-11-kd2/op-perf*.txt`): IQ3_XXS MUL_MAT_ID -21% / -24%, IQ2_S -8% / -15%,
  Q8_0 2048 x 512 21.4 -> 15.4 us, 8192 x 256 66 -> 30 us; other Q8_0 shapes unchanged (isolated in a 3-arm run).
- KL (`bench/kd2-kl.sh`, kd-kl2.sh method: decode path -ub 1, 6 x 1024, q4_0 KV): wiki 0.000012, code 0.000004, control 0 -- ~250x
  under 0021's reverse-sum rounding control (0.0032 / 0.0011).
- End to end: fresh A/B (`fresh-ab.sh`, 6 per arm) 35.91 -> 34.73 ms/token median, **+3.3%**, greedy text identical; hot A/B
  (`hot-ab.sh`, 8 min soak) 45.32 -> 44.71, **+1.3%**, all three base/new/new/base blocks -1.2..-1.5%; greedy text diverged within
  768 tokens (QSA top-k at a near-tie, as with 0025/0027). Memory level 8-11 during the hot run (other apps), equal across arms.
- The hot gain is smaller than 0021's (2.4%): part of this is an occupancy fix whose saving is latency the throttled, memory-bound
  regime partly hides. Adopted: real in both regimes, exact in math, revert = `GGML_METAL_PREP=IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0`.

## 2026-12-11: patch 0030 -- MLX's chunked Gated DeltaNet prefill on the M2 (+1.5% prefill, adopted)

MLX PR #4020 (merged) added three GDN kernels; its "simdgroup" one processes 8 tokens per step in WY form on 8x8 simdgroup matrices:
per chunk, A = strictly-lower(diag(beta) K K^T), (I - A)^-1 as the exact product (I+P)(I+P^2)(I+P^4) (A is nilpotent), then
U = T^-1 (beta V), W = T^-1 (beta K), the output and the state update as matrix products. Each simdgroup keeps 8 value rows of the
[128 x 128] state in 16 simdgroup matrices. Ported to ggml's layout (same [v][k] state order; ggml's gate is already a log decay, so
MLX's log/clamp goes; 1/sqrt(128) applied at the store; q/k heads by modulo as in ggml) as `kernel_gated_delta_net_f32_4_chunk8`,
on the 8-lane kernel's eligibility (128-wide, scalar gate, one sequence, one snapshot, no replay, >= 128 tokens), replacing it.

- Correctness: 92/92 GATED_DELTA_NET tests, 16 of them on this kernel (127/129/257/4097-token tails, padded v, correlated keys).
- Op (`GDN_PERF=1`, served shape 16 x 2 heads, 3 reps): 512 tokens 2.77 -> 1.80 ms, 1024 5.57 -> 3.81, 2048 11.08 -> 7.53 (~1.45x).
  The op is ~4% of prefill (30 layers x 5.6 ms per 3.9 s ubatch), so ~+1.4% expected.
- KL (`bench/gdn-chunk8.sh`, 6 x 2048 at ub 256): vs the 8-lane kernel wiki 0.0036 / code 0.0012, control 0 -- the summation-order
  floor (8-lane vs 32-lane was 0.0034). vs Q8_0: wiki 0.2076, code 0.1319 (served 0.2088 / 0.1322): tied.
- Prefill A/B (16k fill, 90 s idle, served config, same binary, env only): new 271.6 / 272.2 / 272.4, old 268.0 x 3 t/s, **+1.5%**,
  ranges apart; decode 23.6-24.0 both. The run stopped after 6 of 8 arms on the script's memory guard (level 23, other apps).
- Not done: the 16 simdgroups of a head each recompute the same K K^T and Q K^T; sharing them through threadgroup memory is ~30% of the
  matrix ops, so at best ~1.2x more on the op, ~+0.5% prefill -- below what this A/B resolves.

## 2026-12-11: could a speculator built for this cost curve win? (tools/spec-sim.py, tools/spec-split.py) -- no: ceiling 1.18x, realistic ~1.07x simulated (closed)

Question: ngram-mod's drafting is ~free, so would a drafter designed around THIS model's verify cost turn speculation into a
gain? The verify curve (decode loop; 12-07 verify-cost, 12-08 batch-cost, 12-09 pass trace) has a trough: 2-3 rows cost
~57 / ~64 ms against a 38.4 ms step (K-quant mat-vec re-reads weights per row below 4 rows), then ~9.5 ms per extra token from
4 rows on (shared-read matmuls). So 4 tokens cost about what 2 do, and a tuned drafter should draft >= 3 or nothing.

Offline replay over all local Qwen4 reika sessions (37 sessions, 1,677 assistant turns, 1,230,917 generated tokens), every
pass charged c(k) ms for k verified tokens (models: stock; +5 ms per drafted pass; 2-row K-quant kernels). Decode only.
Results (stock cost; the other two models move every row by <= 0.01x): bench/results/2026-12-11-spec-sim/sim.md

| drafter | speedup | accepted, % of generated |
|---|---|---|
| ngram-mod 6/4 (best stock setting) | 1.070x | 13.5% |
| ngram-mod 8/4 | 1.064x | 10.6% |
| context copy, fixed L 4-16 / adaptive L (double on full accept) | 1.025-1.064x | 6-15% |
| cost-aware copy (learns P(run >= j) per match-length bucket, drafts the L that maximises tokens/ms, min L 3) | 1.066x | 10.4% |
| ORACLE copy, match 4 / 6 / 8 (knows the true run, drafts only when it pays) | 1.18 / 1.13 / 1.10x | 22 / 16 / 13% |

- Shaping the policy to the cost curve buys nothing: the cost-aware drafter ties plain ngram-mod. What separates realistic from
  the oracle is knowing WHICH short matches turn into long copies -- most of the oracle's extra comes from 4-token matches, most
  of which are false starts. Match length does not predict it.
- The sim over-predicts live: on 12-07 the same model predicted ~+4% for the edit run and live measured ~+0.5% (per-pass cost
  beyond the batch cost, not explained). Realistic live: ~+2-4%, under this machine's floor.
- By output stream (spec-split.md, ngram-mod 6/4): reasoning is 73.8% of generated tokens, 7.9% copyable, 36% of the saving;
  `edit` tool args 9.7% of tokens, 42% copyable, 37%; `bash` args 7.2%, 32%, 19%; content 3.9%, 4%, 0%. A tool-arg-aware drafter
  (e.g. long drafts inside `edit`'s old text, copied from a file just read) is the one target left, but tool args are ~19% of
  output and even the oracle stays at 1.18x overall.
- Speculation on this model stays closed. Tools kept: spec-sim.py (drafters + cost models, pickle cache of tokens kept LOCAL --
  it is session data) and spec-split.py (per-stream attribution); both need a tokenizer llama-server on :8099
  (-ngl 0 -c 512 --no-warmup --no-repack, ~3 s to tokenize everything).

## 2026-12-11: patch 0031 -- Q4_K mat-vec without int -> float (bench/q4k-kernel.diff) -- +1.8% hot decode, cool unchanged (adopted 2026-12-12)

0021's subnormal-half decode applied to the dense Q4_K mat-vec (qkv_gate, hc_up): one 32-bit AND unpacks two nibbles, products and
summation order kept, every term scaled by exactly 2^-24. Built in `~/Git/llama.cpp-q4kd` (served HEAD + this diff);
`GGML_METAL_PREP=Q4K_INT_DECODE=1` restores the old kernel in the same binary.

- **Correctness**: test-backend-ops MUL_MAT and MUL_MAT_ID all pass. Not bit-identical despite the design (fast math reorders the
  FMAs): decode-path KL vs the old kernel 0.0030 wiki / 0.0010 code (2 chunks; bench/q4kd-kl.sh), ctl 0.000000 -- equal to 0029's
  rounding control (0.0032 / 0.0011).
- **Op mix** (bench/opsoak/q4k-op.sh): cool Q4_K -0.05 ms (2 pairs). Hot Q4_K -1.26 ms (6 of 6) but the other matmuls +0.7 ms in
  the new arms, total -0.50 ms (pairs -3.8 .. +2.5).
- **End to end** (bench/q4kd-e2e.sh, q2k-repeat.sh's rules; NOT a fresh boot, 1:41 uptime, 2.2 GB swap at start): cool 35.61
  (34.74-36.90) -> 34.62 (34.36-34.69) ms/token, ranges just clear; hot -0.68 ms (se 0.17), faster in 10 of 12 pairs (rule 10).
- **Attribution re-run** (fresh-ab.sh, served binary / new binary forced to the old kernel / new kernel, 4 each, straight after):
  36.12 / 36.10 / 36.23 ms median -- **the cool gain did not reproduce**. The env arm's text hash equals the served binary's, so
  the switch restores the old kernel exactly. Cool spread in this run (34.6-36.7) is twice the first run's.
- **Fresh-boot repeat (2026-12-12, bench/results/q4kd-e2e-2026-12-12-*, 2 min uptime, swap 0, boot load ~40 during the first cool arms):**
  cool 35.62 (35.18-37.21) -> 35.48 (34.82-36.53), ranges overlap (fails the cool rule); **hot -0.88 ms (se 0.22), faster in 11 of 12
  pairs (passes)**. Both hot runs together: 21 of 24 pairs, mean -0.78 ms of ~44.5, **~+1.8% sustained decode**.
- Verdict: unlike the Q2_K head, the hot gain reproduced; the cool gain is within noise (the op mix also says ~0 cool: bandwidth-bound).
- **6-chunk KL vs the old kernel** (bench/q4kd-kl.sh, decode path -ub 1, 6 x 1024, q4_0 KV): wiki 0.00316, code 0.00114, ctl 0;
  same top 97.9 / 99.5%; ln PPL ratio -0.0029 / -0.0017 (within 2 se of 0). = the reverse-sum rounding control (0.0032 / 0.0011): a
  rounding change, not a quality change. No vs-Q8_0 run: that harness runs ub 256 batches, which use mul_mm, not this mat-vec.
- **Adopted 2026-12-12 as patches/0031** (user OK). Served build rebuilt (base + 31 patches, source identical to the tested tree): MUL_MAT
  2782/2782, MUL_MAT_ID 1209/1209; greedy smoke text a1bae18f (= the tested new-kernel arm), with Q4K_INT_DECODE=1 5cf4aa30 (= the old build).

## 2026-12-11: HEAD_N=128 (guard on) at 64k -- no gain, closed (bench/head-n-64k.sh)

Served config, LLAMA_HEAD_STATS, palindrome n256/n128 x3. Exact-row re-score 950 -> 640 us/row, but the guard flags 34% of rows
(was 4%) and re-scores 22.5 extra rows per row (60 -> 320 us): total head 1.09 -> 1.06 ms/row, decode t/s overlapping.
0 tokens caught in either arm. HEAD_N stays 256.

## 2026-12-12: a fused MTP drafter (draft step inside the target's graph) -- measured on paper + real acceptance: ~+2-5% net (closed)

Proposal (from three agent write-ups, which turned out to be one idea): run blk.40 inside the trunk's decode graph so a pass is
one command buffer -- no draft context (its 330 MiB compute buffer, 45 MiB KV, ~10 ms per call), no draft re-score, r2 kernels
on the 2-row verify. The write-ups had the draft coming out of THIS pass's graph; that cannot work: the next draft is
MTP(h, emb(next token)) and the next token is sampled on the CPU from the exact two-stage head after the graph ends (either the
bonus token on accept or the corrected one on reject). MTP(h_t, emb(d)) predicts the position the target's own d-row already
covers. Workable form: the draft step at the START of the next pass's graph (h carried on the device, token known), draft sampled
on the GPU and fed to trunk row 1 with get_rows, q read back for min(1, p/q); the MTP block must also process every accepted row
to keep its KV complete. An argmax draft = greedy drafting (12-07: 42% vs 50% probabilistic at n3), so it needs GPU sampling.

Measured before building anything:
- **Time split of real sessions** (reika debug logs since pins + slot swap went live, 2026-12-10 09:13: 60 sessions, 786 requests,
  344k generated / 2.04M prefilled tokens): decode 60% of model time, prefill 40% (all Qwen4 logs: 53 / 47).
- **Acceptance on real reika work** (bench/mtp-accept-real.sh: the existing MTP build, n_max 1 probabilistic, draft KV q4_0,
  served sampler, thinking on; 14 replayed turns from 6 real sessions, 400 tokens max each; 16k ctx): **0.737** (1367/1854),
  per request 0.59-0.87, median 0.75 -- a little under 12-09's 0.76-0.83 on the btree / merge() prompts. Early turns only (16k).
- **Memory**: this build at 16k loads to 13.14-13.19 GiB wired, memory level 4-7 (boot with 1.5 GB swap). At 32k the level fell
  73 -> 1 during load, twice (watchdog kill). Fusion removes ~375 MiB of that; the 64k served config stays at the edge.
- **Adjacent-token expert overlap** (route-data/routes.bin, 126,420 reika tokens): 2.61 of 8 experts shared (random 0.25), per
  layer 0.89-3.33; a 2-row pass reading the union would skip 16.3% of routed-expert reads, ~2.6 ms/pass if the kernel can share
  them (unverified: the SLC may already absorb part of it).

Net model (tools/mtp-fused-sim.py; per real request, decode x (1+e)/(1+a), prefill x (1+tau); e from the 12-09 pass trace:
step 37.7 ms, 2-row target GPU 52.5 r2 / 54.3 stock vs 34.4, + MTP row 3-4.5 ms, + 0-3 ms gaps), a = 0.737, since-12-10 logs:

| pass cost | prefill +0% (MTP KV from decode only) | +5.5% (MTP layer over the prompt) | +12.1% (+ the unexplained 12-09 target ubatch +6.6%) |
|---|---|---|---|
| optimistic (r2 on Q4_K/Q6_K/Q2_K, no gap) | 1.081x | 1.056x | 1.028x |
| central (r2 Q4_K, +1.5 ms gap) | **1.045x** | **1.022x** | 0.995x |
| central + expert-union read | 1.072x | 1.047x | 1.019x |
| pessimistic (stock kernels, +3 ms gap) | 1.004x | 0.982x | 0.957x |

All at 16k, cool; hot regime shrinks shared-read gains (0021/0031 pattern). Central ~+2-5% total model time, under this machine's
end-to-end floor, for days of engine work (qwen4exp graph + the server's decode loop) and most of the memory margin. **Closed.**
The +6.6% prefill question was not isolated: even the zero-tax column is under the floor in the central row. The expert-union
kernel only pays with 2-row decode batches, so it closes with this.

## 2026-12-12: ggml's F16 mul_mm vs MLX at the prefill shapes (bench/mlx-mm.py) -- no lever, closed

Question (from an outside review): is ggml's mul_mm the GPU's limit, or would a better GEMM (MLX's) speed up every quant type's
prefill, since they all run at ~F16 rate (12-08)? Same shapes, 1024 tokens per call, no model loaded, memory level 84, cool;
order ggml, mlx 0.31.2, ggml, mlx 0.32.5 (latest, scratch venv), mlx 0.31.2 ([`bench/results/2026-12-12-mlx-mm/`](bench/results/2026-12-12-mlx-mm/)):

| shape (out x in) | ggml (2 runs) | mlx 0.31.2 (2 runs) | mlx 0.32.5 |
|---|---|---|---|
| 12288 x 2048 | 3.10 / 3.10 TFLOPS | 3.23 / 3.21 | 3.23 |
| 2048 x 4096 | 3.07 / 3.07 | 3.09 / 3.02 | 3.01 |
| 248320 x 2048 | 3.13 / 3.13 | 3.28 / 3.28 | 3.27 |
| 8192 x 256 | 2.88 / 2.87 | 2.18-2.58 | 2.03 |
| 260 x 8192 | 2.40 / 2.39 | 2.18-2.20 | 1.98 |
| 256 x 2048 | 2.87 / 2.85 | 1.39-1.60 | 1.60 |

- **MLX is 0-5% faster on the large shapes and slower on the small ones** (partly its per-call eval sync in this loop). On the
  ~65% of prefill that is matmul, the best case is ~2-3% of prefill: not worth porting a GEMM. The MLX version makes no difference.
- **The 12-08 entry's ceiling was low**: cool, ggml F16 reaches 2.4-3.1 TFLOPS, ~85% of the M2's ~3.6 nominal on the big shapes
  (12-08 measured 2.1-2.5, likely warm). Prefill matmuls are at the chip, not at ggml; what is left there is heat.

## 2026-12-12: low-rank f16 first pass for the output head -- gate FAILED, closed (tools/route-dump/lowrank-gate.py)

Idea (outside review): replace the Q2_K shortlist head (167 MB/token, the most heat-sensitive decode matmul, 1.65x hot) with
logits ~= A (B h), A [248320 x r] f16, so stage 1 reads ~32-127 MB; the exact Q5_K re-score + guard keep the top 20 exact.
Gate on the 12-06 capture (`route-data/hidden.f32`, 8,192 reika tokens; fit on the first half, scored on 4,096 held-out), three
ways to pick B: SVD of W, PCA of the hidden states, and the data-optimal rank-r projection (eigvecs of S^1/2 W^T W S^1/2).
"guard rows" = rows the exact re-score must touch so the top 20 is exact by construction (M = max near-cutoff error, as patch 0011)
([`bench/results/2026-12-12-lowrank-gate/gate.txt`](bench/results/2026-12-12-lowrank-gate/gate.txt)):

| B | rank | MB | all-20 @256 | @1024 | @4096 | near-cutoff err p99 / max | guard rows |
|---|---|---|---|---|---|---|---|
| svd | 128 | 64 | 3.7% | 10.4% | 29.2% | 10.0 / 33.0 | whole vocab |
| pca | 128 | 64 | 25.5% | 61.1% | 85.3% | 5.8 / 28.4 | whole vocab |
| opt | 128 | 64 | 23.9% | 59.2% | 75.0% | 5.8 / 25.6 | whole vocab |
| opt | 256 | 127 | 42.0% | 77.6% | 92.4% | 4.9 / 19.4 | whole vocab |
| (Q2_K head, 12-06) | -- | 167 | **100%** | | | -- / 3.1 | 256 + ~18 |

- **The head is far from low rank where it matters**: even rank 256 (127 MB, most of Q2_K's bytes) misses part of the exact top 20
  on 58% of tokens at N=256 and on 8% at N=4096, and its worst near-cutoff error (19) makes an exact guard re-score every row.
  SVD of W alone is useless (it ignores which directions the hidden states use); PCA and the optimal projection tie.
- A low-rank stage 1 feeding the Q2_K head (stage 2 over ~2k rows) would also not be exact: the 2k-row cut itself has no bound.
  Q2_K keeps all the rank and drops bits, which is the right trade for this head. **Closed.**

## 2026-12-12: an EAGLE-3 chain drafter (augen6/Qwen4-35B-A3B-LookAtMyQuant-drafter) -- a loss on paper, not tested (closed)

Question: speculation was closed for MTP, DFlash2 and ngram, but not for EAGLE. Candidate: augen6's 52 MB EAGLE-3 drafter
(card, unverified: 2 layers, d 2048, 4 KV heads, fed the target's last-layer hidden state + next-token embedding, predicts through
the target's own output head, `nvfp4r` weights for the LookAtMyQuant MLX/CUDA runtime). Card acceptance on held-out long-thinking
traces against the BF16 target, conditional per position: **0.598 / 0.376 / 0.223 = 1.873 tokens per pass at k = 3**.
Card's own context: it now recommends the publisher's 3-bit MTP head (3.05 tokens/pass) and keeps this drafter for "ultra-tight
mobile RAM"; on H100 it reports quantized targets decoding SLOWER with drafting; its M5 Max speedups are "summed across measured
per-layer Metal kernels", not wall clock.

Why it was a fair question here: memory, not speed, is what rules MTP out at the served 64k (16k already 13.2 GiB wired, level
4-7; 32k hit level 1 during load). This drafter fits: 52 MB + ~256 MiB f16 KV at 64k (~70 MiB q4_0), head shared. But with MTP
off the table its opponent is plain decode, not MTP.

Net model (tools/chain-draft-sim.py; mtp-fused-sim.py generalised to a chain of k: decode x pass_cost(k) / tokens_per_pass(k),
prefill x (1 + tau); 786 real reika requests since 2026-12-10 09:13, decode 60% of model time;
[`bench/results/2026-12-12-chain-draft-sim/sim.md`](bench/results/2026-12-12-chain-draft-sim/sim.md)). Verify cost has two
anchors that disagree: 12-08 batch-cost (2 rows +0.9 ms) and the 12-09 pass trace (2 rows +18.1 ms, then ~9.6 ms/row). **Only
the trace matches a live measurement**: for MTP n1 with a ~10 ms draft step it predicts 0.995x decode, live measured a wash;
12-08's anchor predicts 1.35x. Draft step fused into the trunk graph, 4-6 ms (drafter + Q2_K head shortlist 2.26 ms + attention).

| drafter (acceptance) | tokens/pass | net, trace anchor, 4-6 ms draft, prefill tax 0-3% |
|---|---|---|
| augen6 EAGLE-3 (card, BF16) | 1.873 | **0.83-0.88x** |
| Qwen MTP n1, real reika (12-12) | 1.737 | 1.02-1.06x |
| Qwen MTP n3 probabilistic (12-07) | 2.48 | 0.99-1.04x |
| publisher's 3-bit MTP head (card claim, BF16) | 3.05 | 1.12-1.17x |

Break-even constant acceptance per position (trace anchor, 4-6 ms draft): k = 1 0.59-0.67, k = 2 0.59-0.66, k = 3 0.64-0.70;
+10% net needs 0.75-0.81 at k = 2-3 -- above Qwen's own MTP head on this quant (0.737 n1, ~0.69 flat at n3).

- **Bound that made a live test pointless**: at k = 3 a pass costs 87-93 ms = 2.31-2.47 plain steps, so break-even is 0.40-0.43
  passes per generated token. Reasoning is 73.8% of output (12-11 spec-split) -- the regime the card measured -- and at 1.873
  tokens/pass it alone uses 0.394. The other 26% would need ~7-24 accepted tokens per pass to break even; a 3-token chain yields
  at most 4. The drafter only pays if it beats its own card on reasoning against a 2-bit target it was not trained on.
- Not run: the LookAtMyQuant runtime with their smallest tier on this M2 (~10 GB download, third-party code, a ~10 GB load on a
  machine that has crashed twice from experiments, and it measures acceptance against their quant, not this one).
- Retraining (tier 3, pod) is the only lever on acceptance, and it would need to beat Qwen's own MTP head on this quant. Trees
  (EAGLE-2/3's real win on GPUs) are worse here: wide verify batches touch more of the 256 experts, every branch needs its own
  Gated DeltaNet state, and llama.cpp verifies chains only.
- **Reopen only if** a drafter publishes acceptance measured on a quantized target or on agentic/tool-call work at >= ~0.75 per
  position at temp 1.0. Speculation on this model stays closed.

## 2026-12-12: a community-tuned MTP head (wolfiesch/Qwen4-35B-A3B-mtp-tuned-GGUF) vs ours -- better than the OLD head, worse than 12-07's (closed)

An HF sweep for Qwen4 drafters (after the EAGLE entry above) found two retuned MTP heads that pass that entry's reopen bar on
paper: wolfiesch's (fine-tuned on the model's own coding-agent outputs; card: llama.cpp on an M5 Pro, n_max 3, greedy, Q4_K_M
target, accepted 0.513 -> 0.747, decode +19-27%) and zjj1993's chain-tuned v3/v5 (self-distilled for draft steps 2-4, temp 1.0,
69/62/56% at 2/3/4 drafts). The sweep also showed the EAGLE drafter's own publisher measured it live at 0.69x on an H100.

- **The wolfiesch head is a fine-tune of the OLD MTP head, not Qwen's 12-07 update**: router, indexer and nextn.enorm are
  byte-identical to our trunk's original blk.40; every other tensor differs. Its card's baseline is that old head.
- Grafted with tools/graft-mtp.py after `llama-quantize` pinned every blk.40 tensor to our types (11 differed: 4 Q6_K and 7 BF16
  -> Q4_K), so all arms run at the same precision; only the weights differ. `BF16_ROUND=1` (new, opt-in) was not needed: the
  router was BF16-exact.
- bench/mtp-accept-real.sh (now takes `M=` / `MTP_N=`), same 6 real sessions (nori, reika x3, this repo x2), same turns and
  seeds per arm, MTP n_max 3 probabilistic, served sampler, thinking on, 16k, MAXCTX 12000 (22000 overflowed 16k). Only 4 turns
  qualified, ~1.2k generated tokens per arm ([`bench/results/2026-12-12-mtp-heads-ab/`](bench/results/2026-12-12-mtp-heads-ab/);
  `-try1` = a first run cut at 8 turns by the overflow, 12-07 arm killed at load by the watchdog: old 0.384, wolfiesch 0.482):

| MTP head | drafted accepted | tokens/pass | median decode |
|---|---|---|---|
| old (wolfiesch's base) | 0.327 | 1.97 | 20.4 t/s |
| wolfiesch tuned | 0.445 | 2.33 | 23.8 t/s |
| **12-07 (MTP=1)** | **0.505** | **2.50** | **25.4 t/s** |

- **Its tuning transfers to the 2-bit trunk at temp 1.0 (+12 points over its base, +10 in try1; the card said +24 greedy on Q4),
  but Qwen's 12-07 update is a bigger step**: 12-07 beat it on 3/4 turns for acceptance and 4/4 for speed. And 12-07 itself only
  ties plain decode at 16k (~25 t/s; 12-07 measured 42-50% acceptance), for ~1 GiB wired, so neither head changes the verdict.
- The one untested lever is zjj1993's chain-tune recipe (public code, frozen experts, ~1 GPU-hour) applied to the 12-07 head on
  this trunk's own reika outputs. It would need ~0.80 per position (chain-draft-sim break-even for +10%) vs 0.505 here. Not
  pursued. Both downloaded heads and the grafted trunk were deleted.

## 2026-12-12: patch 0032 -- Q6_K mat-vec without int -> float (+1.5% hot decode, cool unchanged, adopted 2026-12-13)

From an outside review's list (hot op table above: Q6_K is 413 MB/token -- ssm_out 206, attn_q 138, attn_out 69 -- at 85 -> 70 GB/s
cool -> hot, and still the fattest integer path in the tree: mask, or, int8 cast, -32, convert, FMA per weight). Built in
`~/Git/llama.cpp-q6kd` (served HEAD + the diff), one binary, `GGML_METAL_PREP=Q6K_DECODE=<n>`: 0 = stock, 1 = 0031's subnormal
(v * 2^-24) with the -32 bias as -32 * sum(y) per 16-weight group, computed once per block and shared by every row, 2 = exact
(v - 32) as the half (1024 + v) - 1056 (same products and accumulator order as stock). A lane's four bytes are one 32-bit word,
read as two 16-bit loads (Q6_K blocks are 210 bytes, so a 32-bit load can be misaligned). `N_R0_Q6_K` / `N_SG_Q6_K` made PREP-tunable.

- **Correctness**: test-backend-ops MUL_MAT 71/71 q6_K, MUL_MAT_ID 5/5, all three variants.
- **Op mix** (bench/opsoak/q6k-op.sh, arms 0 1 2 2 1 0; results/2026-12-12-q6kd/op): cool Q6_K 4.85 ms -> -0.08 (v1) / -0.11 (v2);
  **hot 6.36 -> -1.28 (v1) / -1.18 (v2)**, every new arm faster than its stock neighbour by 1.0-1.7 ms; all matmuls -1.21 / -0.88.
  v1 hot ~81 GB/s on Q6_K bytes vs ~65 stock (hot memory control ~90). Far above the reviewers' estimate (0.3-1.0 ms).
- **KL vs stock** (bench/q6kd-kl.sh, decode path -ub 1, 6 x 1024, q4_0 KV; results/2026-12-12-q6kd/kl): ctl 0 / 0; v1 0.00387
  wiki / 0.00111 code, ln PPL ratio +0.0042 +- 0.0021 (wiki); **v2 0.00339 / 0.00117, ln PPL +0.0010 +- 0.0017**; same top 97.8 /
  99.5%. Not bit-identical (fast math reorders the FMAs, as in 0031); v2 = the reverse-sum rounding control (0.0032 / 0.0011), v1
  slightly above it on wiki. **v2 chosen** (same speed), v1 left selectable.
- **End to end** (bench/q6kd-e2e.sh = q4kd-e2e.sh's rules, arms in ~/Git/llama.cpp-q6kd/arms, served binary vs v2-default build):
  - run 1 (2026-12-12 23:18, 3:42 up, 2.9 GB swap, level 8-10 in the hot arms): cool overlap (35.26-36.34 vs 34.69-36.36, fails);
    hot -0.69 ms (se 0.27), **8 of 12 pairs (FAILED the >= 10 rule)**.
  - run 2, fresh boot (2026-12-13 00:10, 5 min up after waiting for boot load < 4, swap 0, level 12-13): cool overlap again
    (33.83-35.70 vs 34.17-34.32; v2 far tighter, not a gain); **hot -0.64 ms (se 0.15), 11 of 12 pairs (passes), the 12th a tie.**
  - Together: **19 of 24 pairs, -0.66 ms of ~44 = ~+1.5% sustained decode**; cool unchanged (bandwidth-bound), as with 0031.
    About half the op-mix saving reached decode -- the same shrinkage as 0031 (-1.26 op -> -0.78 e2e).
- Text hashes: greedy text changes (hot 7b4ba0aa -> 1aea259c, cool a1bae18f -> 9617b5ff), as expected from a rounding change.
- Not done: an nr0/nsg sweep for the Q4_K/Q6_K mat-vecs (now PREP-tunable for Q6_K; at ~81 of ~90 GB/s hot little is left there).
- **Adopted 2026-12-13 as patches/0032** (user OK). Served build rebuilt (base + 32 patches, Metal source identical to the tested tree):
  MUL_MAT 2782/2782, MUL_MAT_ID 1209/1209; greedy smoke text 9617b5ff (= the tested v2 arm), with Q6K_DECODE=0 a1bae18f (= the old build).

## 2026-12-13: upstream + unsloth's fork + qwen4-ad107-forge since 12-10; CPU sampler time measured (0.8% of a token) -- nothing taken

Survey: upstream master `5e2a182d8` (68 commits past the 12-10 survey), unsloth's fork (~70 branches pushed since 12-09), and
github.com/nethangabrielb/qwen4-ad107-forge (MIT, RTX 4050 / Windows, on the Basalt-Ada CUDA engine, not llama.cpp).
- Upstream: one Metal commit (d820375bd, PLE direct conv, a tiny op, seen 12-10). qwen4exp: 60322a5cc pins the hc norm to the
  layer's device (multi-device splits only), c0c90515a load-time sanity check. 038fad827 (server drops the prompt running hash)
  is a refactor that may conflict with 0024 on the next rebase. The rest is other backends, other models, server features.
- unsloth, not taken: `pin-kv-resident` (CUDA VMM paging of QSA K/V), `pin-metal-mmid-map0` (crash fix for top-k values
  other than ours; 8 was already instantiated), `pin-kv-keep-nonfinite-out` (CUDA fusion; our q4_0 KV already stores NaN rows
  as finite), `pin-server-lazy-yield` (matters only with speculation), `pin-ckpt-tail-fuse` (overlaps 0002/0023; revisit on a
  rebase only), the MoE cache / grammar / CUDA / Vulkan / HIP pins.
- unsloth `pin-gen-checkpoints` (a checkpoint every 1024 generated tokens): **closed, ceiling 0.03% of model time.** It helps only when
  the next request diverges INSIDE the previous answer. `bench/gen-ckpt-bound.py` (best case: divergence at the reply's end) on the 68
  Qwen4 reika sessions since the pins went live (10.8 h of model time): of 406 append-only turns, 15 lost the previous reply and 1 of those
  replies was >= 1024 tokens -> 2,048 tokens, 12 s, **0.03%**. Mid-history / system / tools changes kept the reply every time. The 401
  trailing-note turns also discard the reply (1.65% of model time if it were all recoverable), but there the divergence is the note,
  which sits BEFORE the reply: any checkpoint taken during generation already contains the note, so it cannot be restored. Not reachable.
- forge: its gains rest on VRAM/RAM KV paging, a VRAM expert cache and DFlash2 (+15-20% on CUDA; a loss here and OOM at 64k,
  12-11), none of which applies to unified memory. Two ideas carry over, both low priority: (1) K q8_0 / V q4_0 ("k8v4") --
  Metal FA requires K type == V type (`ggml-metal-device.m`, `src[1]->type != src[2]->type`), so it needs mixed-type kernels,
  and `KVQ=q8_0` already gives KL 0.0009 (vs 0.0029) for ~0.4 GiB more at 64k (estimated from the 128k numbers);
  (2) a Q8_0 n-gram table -- its "14x lower RMSE" is against IQ4_NL, which we left on 12-06 for Q5_1; Q8_0 costs several GiB
  of internal disk for an unmeasured, likely small, gain.

**CPU sampler time** (the case for unsloth `pin-spec-sampler-topk-scan` / `pin-sampling-penalty-scan`, which read the top-k
straight from the logits instead of filling and processing all 248k tokens): `bench/sampler-time.diff` logs the mean
`common_sampler_sample` time every 256 tokens; built in a throwaway worktree of the served tree (the served binary untouched),
run through the stack's serve-qwen4.sh with its defaults (32k / ub 512, HEAD=2, guard 3.5, q4_0 KV, thinking on, temp 1.0 /
top_p 0.95 / top_k 20 / presence 0), one 1600-token answer, raw in `bench/results/2026-12-13-sampler/`:
- **275 -> 287 us per token** (mean over 256-token windows; the rise is likely heat), every token on the full-vocab path.
- Decode over the same run 36.2 ms/token, so the sampler is **~0.8% of a token**; a shortcut removes at most that. Under the 3% bar:
  closed. The sampler's work depends only on vocab and chain, not on ctx or ub, so the 32k launch does not change the answer.

## 2026-12-13: hot op table on the served build (after 0029/0031/0032); single-row matmul on simdgroup matrices costed and closed

`bench/opsoak` rebuilt against the served tree (`opsoak-served`, libggml-metal sha256 2b1eff82...), same run as 12-09: 480 s, reps 12,
window 15, thermal 0 at start, ~2.1 GB swap already in use (not a fresh boot), one run; raw in `bench/results/2026-12-13-opsoak/`.

| group | MB/token | cool ms | hot ms | added ms | slowdown | GB/s cool -> hot | 12-09 hot ms |
|---|---|---|---|---|---|---|---|
| head q2_K | 167 | 2.26 | 3.39 | +1.12 | 1.50x | 74 -> 49 | 3.74 |
| exp down iq2_xs | 58 | 1.60 | 2.46 | +0.85 | 1.53x | 36 -> 24 | 2.56 |
| exp g/u iq2_xxs | 104 | 2.02 | 2.86 | +0.83 | 1.41x | 51 -> 36 | 3.09 |
| exp g/u iq2_s | 43 | 1.09 | 1.60 | +0.51 | 1.46x | 39 -> 27 | 1.84 |
| qkv_gate q4_K | 425 | 4.59 | 4.98 | +0.39 | 1.08x | 92 -> 85 | 6.31 |
| exp g/u iq2_xs | 39 | 0.80 | 1.18 | +0.38 | 1.48x | 49 -> 33 | 1.23 |
| shexp down q8_0 | 45 | 0.67 | 0.97 | +0.30 | 1.45x | 67 -> 46 | 1.40 |
| hc_up q4_K | 94 | 1.33 | 1.59 | +0.27 | 1.20x | 71 -> 59 | 1.97 |
| exp down iq2_s | 22 | 0.60 | 0.86 | +0.26 | 1.43x | 36 -> 25 | 1.09 |
| exp down iq3_xxs | 26 | 0.51 | 0.74 | +0.23 | 1.45x | 51 -> 35 | 1.00 |
| shexp up q8_0 | 89 | 1.25 | 1.39 | +0.13 | 1.11x | 71 -> 64 | 1.46 |
| ssm_out q6_K | 206 | 2.41 | 2.48 | +0.08 | 1.03x | 86 -> 83 | 2.90 |
| router bf16 | 42 | 0.60 | 0.67 | +0.07 | 1.12x | 70 -> 62 | 0.67 |
| attn_q q6_K | 138 | 1.52 | 1.60 | +0.07 | 1.05x | 90 -> 86 | 1.97 |
| attn_out q6_K | 69 | 0.82 | 0.90 | +0.07 | 1.09x | 83 -> 77 | 1.01 |
| hc_down q8_0 | 181 | 2.41 | 2.42 | +0.00 | 1.00x | 75 -> 75 | 2.46 |
| CTL alu | 45 | 0.48 | 0.84 | +0.36 | **1.75x** | in cache | 0.75 (1.50x) |
| CTL mem f32 | 107 | 1.12 | 1.16 | +0.04 | 1.04x | 96 -> 93 | 1.20 |
| **all matmuls** | 1746 | 24.5 | 30.1 | +5.6 | 1.23x | | 34.7 (+9.5) |

- **The patches did what they were measured to do; the machine was not cooler.** The ALU control slowed MORE than on 12-09 (1.75x vs 1.50x), yet
  the matmuls' hot excess fell 9.5 -> 5.6 ms. Q4_K (0031) went 6.31 -> 4.98 and Q6_K (0032) is now within ~5% of the memory control hot.
- **What is left hot is the 2-bit experts and the Q2_K head**: experts +3.06 ms of the 5.6, head +1.12 (its kernel change failed end to end
  twice, 12-09), Q8_0 shared expert down +0.30. The dense Q4_K/Q6_K/Q8_0 types together have ~1 ms of hot excess left.
- **The gap to the memory floor is no longer heat**: 1746 MB at the control's 93 GB/s hot is ~18.8 ms; cool already sits at 24.5. Most of
  that is small tensors read at small-read speed (12-09 `coldread`: 40-80 GB/s below ~1 MB), which no arithmetic change touches.

**Single-row decode on simdgroup matrices (an outside review's lead; upstream `mul_mv_mma.metal`): closed on paper.**
The proposal: run the 1-token mat-vec on the 8x8 simdgroup-matrix kernels, which upstream enables only from 2-3 rows (M3 Ultra table,
`ggml_metal_mul_mv_mma_rows_min`), filling the 7 idle token columns with k-slices so the multiplies leave the ALU that throttles hot.
- **The packing cannot work.** C = A x B with C[i][j] = sum_k A[i][k] B[k][j]: for column j to be slice j's partial dot, A would have to
  hold different weights per column. Any valid layout puts the wanted sums on the diagonal, 1 of 8 useful, the same waste as one token
  in one column. A mat-vec uses each weight once; an 8x8x8 step on 64 weights does 8x the multiplies whatever the layout.
- **M2 has no separate matrix pipe to move them to.** simdgroup_matrix on M1-M3 runs on the same shader ALUs (dedicated GPU matrix units
  are an M5 feature), and the hot loss is the GPU clock, which slows those ops the same way. The fragment build -- the per-weight unpack
  that IS the hot ALU cost -- would be unchanged ("same" in the proposal's own table).
- **And the targets are gone**: the exact types it would start with (q4_K, q6_K, q2_K, q8_0) have ~2.1 ms of hot excess left in total,
  1.1 of it the Q2_K head.
Same review, also not taken: permuting expert ids by routing frequency "without moving bytes" reads the same addresses (clustering needs
a repack, and experts are already contiguous 1-2 MB rows); the MMA rows-min override matters only for verify passes (speculation closed).

## 2026-12-13: macOS Low Power Mode vs sustained decode (bench/lpm-soak.sh) -- a 1.8x loss, closed

Served build (sha256 77fe920e...), hot-ab.sh's config (16k, q4_0 KV, ub 1024, greedy 768-token requests, same prompt), arms off / on / on / off,
each a 600 s continuous soak after 600 s idle and thermal state 0; AC power, ~2 GB swap, memory level 7-8 in every arm; raw in
`bench/results/2026-12-13-lpm/` (`lpm-table.py`). Fresh = requests ending by 150 s, plateau = requests starting at >= 285 s:

| arm | LPM | fresh ms/token | plateau ms/token (t/s) | thermal states |
|---|---|---|---|---|
| 1 | off | 36.41 | 42.64 (23.45) | 0, 1 |
| 2 | on | 78.78 | 77.38 (12.92) | 0 |
| 3 | on | 79.31 | 77.98 (12.82) | 0 |
| 4 | off | 36.35 | 39.84 (25.10) | 0, 1 |

- **Low Power Mode is a clock cap, not a way around throttling**: flat from the first request, thermal state never left 0, and 1.8x slower
  than the THROTTLED speed with it off. Arm 4 throttled later (from ~330 s, settling ~40.3) than arm 1 (~250 s); the ranking is not close.
- All 61 requests produced the same text (hash 1aea259c).
- **Toggling it dynamically would not help either**: macOS already scales the GPU clock continuously to what the chassis can shed (the
  throttled plateau). Power grows faster than clock, so alternating a fast and a slow state costs more energy per token than the steady
  clock in between; and LPM's 12.9 t/s is below that plateau. Changing it also needs root. Closes the last unmeasured knob of 12-10:
  the sustained regime's remaining levers are fewer bytes/ops per token and heat removal.

## 2026-12-13: sparse decode attention at depth (bench/decode-fa-depth.sh) -- ~5-7% of a token, a new kernel would buy ~2-3% (closed)

An outside review listed five decode/prefill ideas; the only one with a ceiling above 3% was the sparse FA vec kernel at decode,
which reads ~2 MiB of unique K/V per call (2048 cells, q4_0, 2 KV heads) in ~200 us, ~10 GB/s. Proposed: (1a) dispatch the small-batch
sparse path as nwg 8 / nsg 4 instead of nwg 32 / nsg 1 (`ggml-metal-ops.cpp`, small sparse batch branch: `2*nwg*nsg*ncpsg` already
equals 2048 at nsg 1, so nsg never grows); (1b) decode on the sparse MMA kernel with the cell list split over 8-16 threadgroups per KV
head and an M/S merge; (1c) a repacked K+V copy for the 10 QSA layers. Gate: what the op costs inside the real decode graph at depth.

- Method: served config (64k, ub 1024, q4_0 KV, two-stage head, FA_MMA), fresh boot, all apps closed, load < 4, swap 0, memory guard
  (kill below level 5; min seen 9). `GGML_METAL_PROFILE=4` (every op its own command buffer, serialized: read SHARES), 24 greedy
  decode tokens after a 16,384- and a 61,440-token prompt, then an unprofiled server for real ms/token. Binary hash in the results.
  (A first attempt on a machine with Chrome open and 1.3 GB swap hit memory level 1 during LOAD and was killed by the guard:
  `results/2026-12-13-decode-fa-depth-guard-killed/`.)
- Real decode: 39.31 ms/token at 16k, 42.22 at 61k. Per token, profiled (mean of 23 / 22 decode graphs):

  | op | 16k | 61k |
  |---|---|---|
  | FLASH_ATTN_EXT (10 calls, incl. mask compaction) | 2.57 ms, **5.4%** | 3.27 ms, **6.7%** |
  | LIGHTNING_INDEXER + TOP_K + TOP_K_MASK | 0.61 ms, 1.3% | 1.35 ms, 2.8% |
  | for scale: Q2_K head | 2.32 ms, 4.9% | 2.27 ms, 4.7% |

  On the real GPU time (~36 / ~39 ms after ~3 ms of CPU-side idle, 12-09) that is ~2.0 ms of FA at 16k and ~2.6 ms at 61k. Unchanged
  from 12-08 (2.57 ms at 16k): patches 0021-0032 did not touch it.
- The op is not all kernel: per call it grows 257 -> 327 us from 16k to 61k, the same growth as the op benchmark (222 -> 274 us), and
  that growth is the O(n_kv) mask compaction -- the attention over 2048 selected cells is flat. The vec kernel itself is ~200 us per
  call, ~1.6 ms real per token, and only that part is what (1a)-(1c) could change.
- The review's "32 threadgroups, most of the GPU idles" is wrong: the vec dispatch is `ceil(ne01/nqptg) x ceil(ne02/nhptg) x nwg`,
  ~16 query heads x 32 = ~512 threadgroups. The cost is the 12-04 diagnosis: each KV group's 8 query heads re-read the same cells
  and run scalar dots. (1b) is the form that addresses that.
- Ceiling: halving the vec kernel (optimistic) saves ~0.8 ms at 16k, ~1.1 ms at 61k = **~2-2.7%**; the unique-bytes memory floor would
  be ~4% and is not reachable with 8x re-reads. At or under the 3% bar, for a multi-day kernel, in the area where two op-level wins
  (Q2_K head 12-09, NE 12-11) did not show end to end. **Not built.** (1a) stays a 30-minute op-level check (`QSA_PERF=2`) if anyone
  wants it; build (1b) only if (1a) moves the op far more than NE 4 did. The review's other items were already below the bar:
  GDN state in f16 (= patch 0020's trap), Q8_0 split-K for `shexp down` (~0.3 ms hot, 12-13 table), a no-op tail kernel for the
  "wake-up" gap (that ~0.8 ms is wake-up AND encode, 12-09, every CPU gap < 1 ms), f16 accumulate in the block search (prefill at
  depth, <= ~2% at 60k, 12-10).

## 2026-12-13: prefill small-op fusion -- answered from the 12-08 profile: ~11.5% of GPU time in a dozen already-fused kernels, each under 2% (closed)

The 12-09 fusion-ceiling probe ran at decode only, where small ops are latency-bound. At prefill the same ops are full passes over
1024 tokens x 4 streams, so the question was open. No new run was needed: at prefill every op is 0.2-1 ms, so the serialized
profiler's dispatch overhead is small and its shares can be read directly. 12-08 profile, ubatch 15 (~15k depth), 4,315 ms of GPU time:
matmuls 56.2%, QSA 26.1%, DeltaNet scan + conv 6.3%, everything else **11.5%** (496 ms), made of:

| op | calls | us/call | share |
|---|---|---|---|
| DSV4_HC_PRE hc_mixed | 79 | 942 | 1.7% |
| RMS_NORM x2 (two labels) | 212 | 232-513 | 2.1% |
| CONCAT (30 = the DeltaNet conv state + input) | 41 | 902 | 0.9% |
| MUL x8 ffn_moe_weighted | 39 | 871 | 0.8% |
| ADD x7 (the expert sum) | 39 | 845 | 0.8% |
| DSV4_HC_POST x2 labels | 78 | 834-862 | 1.5% |
| IM2COL (n-gram conv, once per ubatch) | 1 | 27,406 | 0.6% |
| SWIGLU ffn_moe_swiglu | 39 | 637 | 0.6% |
| CONT gate_reshaped | 10 | 2,306 | 0.5% |
| the rest (MUL, SIGMOID, ADD, ROPE, ...) | | | ~2% |

- **There is no chain to delete**: the class is a dozen kernels that upstream already fused (x8, x7, x2, HC_PRE, HC_POST).
- What is left is removing single memory passes, each exact but each under 1% of prefill: a weighted expert sum in one kernel
  instead of MUL x8 + ADD x7 (~0.9%), a two-source conv instead of the CONCAT (~0.9%), the norm folded into HC_PRE's output
  (~0.7%), HC_POST + the next HC_PRE in one pass (~0.7%), upstream d820375bd's direct n-gram conv instead of IM2COL (~0.6%), a
  view instead of CONT gate_reshaped (~0.5%). All six together would be ~4% if every one landed in full; none crosses the 3% bar.

## 2026-12-13: Q8_0 -> Q6_K re-type of hc_*_down_inject + shared-expert gate/up -- about twice a rounding change, not free (closed, no speed test)

The lead: patch 0032 made the Q6_K mat-vec read at 83-90 GB/s hot, while `hc_down` Q8_0 sits at 75 cool and hot (12-13 op table), so
re-typing the Q8_0 always-on tensors would cut ~59 MiB/token and, on paper, ~1 ms (~2-3% of decode). The 12-04 re-type round predates
that kernel and only tried `hc_*_up` and the output head.

- **File**: 160 tensors, blocks 0-39 (`hc_{attn,ffn}_down_inject` [8192 -> 260] and `ffn_{gate,up}_shexp` [2048 -> 512]), extracted
  from the served trunk (`tools/extract.py`), `llama-quantize --allow-requantize --pure` to Q6_K with unsloth's imatrix, spliced back
  (`tools/splice.py`): 257.7 -> 198.9 MiB. `ffn_down_shexp` left Q8_0 (512-wide rows = two Q6_K blocks, the short-row case).
- **Op benchmark is blind here**: `Q4_PERF` at the `hc_down` shape gives Q8_0 15.7 / Q6_K 14.9 / Q4_K 14.5 us -- it re-reads one cached
  2 MB tensor, so bytes do not show (12-09 `coldread`). Only a decode A/B could have measured the speed side.
- **KL** (`bench/q8q6-kl.sh`, results/2026-12-13-q8-q6-retype/; exact Q5_K head in both trunks, f16 KV, 6 x 2048, second half scored;
  the baseline trunk has the published sha fc461688...):

  | corpus | a6 vs served, direct | control (served twice) | rounding floor (0021/0031/0032 controls) | vs Q8_0: served | vs Q8_0: a6 |
  |---|---|---|---|---|---|
  | wikitext-2 | **0.0058 ± 0.0002**, same top 96.6%, 99% 0.058 | 0.000000 | ~0.0032 | 0.2053 ± 0.0051 | 0.2048 ± 0.0050 |
  | llama.cpp source | **0.0022 ± 0.0002**, same top 98.8%, 99% 0.036 | 0.000000 | ~0.0011 | 0.1312 ± 0.0058 | 0.1315 ± 0.0059 |

- **Not at the floor**: 1.8x / 2.0x a rounding change, with no measurable move relative to Q8_0 (the shift is sideways at this sample
  size). The bar for a weight change on this file is the router re-type's kind of free (bit-identical) or, failing that, the rounding
  floor; the Q4_K head (+0.008 / +0.003 vs Q8_0) passed a looser reading and was retired after reika use. For at most 2-3% of decode,
  **closed without the speed test.** Both tensor groups were re-typed together, so which one carries the shift is unmeasured.
- `hc_down_inject` is a control path: 256 rows -> SiLU -> `hc_up` -> the sigmoid gates that mix the four streams into each block's
  input, 4 rows -> the sigmoid weights that write the block's output back. Sigmoids damp its error, but it acts at 80 sites per token
  with QSA's top-k downstream.
- The served baseline reproduces 12-06 (0.2053 / 0.1310) with every prefill patch since (0018-0030) in the build: the prefill path
  has not moved from Q8_0.

## 2026-12-13: do the decode kernel patches add up? No: all five on vs all five reverted are the same distance from Q8_0

Each decode mat-vec patch (0005 Q4_K split, 0021 IQ2_XXS/IQ2_XS, 0029 IQ2_S/IQ3_XXS + Q8_0 nsg, 0031 Q4_K, 0032 Q6_K) was checked
singly against a rounding control; the stack had never been measured against Q8_0. `bench/decode-stack-kl.sh`: one binary (the
served build), the one-token path (`-ub 1`, so every token goes through the mat-vec kernels), exact Q5_K head on the GPU, f16 KV,
6 x 2048 with the second half scored, against the 12-06 Q8_0 reference. `old` = every patch reverted by its switch
(`GGML_METAL_PREP=IQ2XXS_TABLE_DECODE=1,IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0,Q4K_INT_DECODE=1,Q6K_DECODE=0 GGML_METAL_Q4K_NOSPLIT=1`).

| corpus | arm | mean KL vs Q8_0 | median | 99% | same top |
|---|---|---|---|---|---|
| wikitext-2 | new (served) | 0.20479 ± 0.0051 | 0.0814 | 2.043 | 81.95% |
| wikitext-2 | old (all reverted) | 0.20477 ± 0.0051 | 0.0820 | 2.041 | 81.92% |
| llama.cpp source | new (served) | 0.13103 ± 0.0058 | 0.00150 | 2.292 | 93.14% |
| llama.cpp source | old (all reverted) | 0.13107 ± 0.0058 | 0.00149 | 2.254 | 93.17% |

- The arms differ in every digit past the fourth (PPL 5.63938 vs 5.64001), so the switches took effect; the distance to Q8_0 is the
  same to 0.00004. A rounding-order change replaces one draw of rounding error with another of the same size; it does not add one.
- With the prefill side (previous entry: 0.2053 / 0.1312 today vs 0.2053 / 0.1310 on 12-06), the patched build is where the
  12-06 build was on both paths. What does stack is removed precision (q4_0 KV, the Q5_1 table), each measured on its own.

## 2026-12-14: what 64k -> 128k costs, by buffer -- an SSD-backed KV tier would save at most 0.35 GiB (bench/ctxmem-split.sh)

Question: could an SSD-backed KV tier (MFlashKV / LMCache-style) give 128k at 64k's footprint? Served config (q4_0 KV, two-stage
head, FA_MMA, 8 checkpoints), fresh boot, apps closed, load + one 2k-token prefill per server, two passes (second with `-lv 4` for
the buffer lines). Wired delta after load, pass 1 / pass 2: 64k ub1024 10.92 / 10.96 GiB, 96k ub1024 11.36, 128k ub1024 11.67 / 11.66,
64k ub512 10.83 / 10.84, 128k ub512 11.44 / 11.43. Memory level minimum during the prefill: 64k 10, 128k **5-6** (ub1024) / 7 (ub512).

| 64k -> 128k, MiB | ub 1024 | ub 512 |
|---|---|---|
| KV, K + V q4_0 (10 layers) | 360 -> 720 (+360) | +360 |
| QSA indexer cache | 90 -> 180 (+90) | +90 |
| MTL0 compute buffer | 384 -> 642 (+258) | 209 -> 355 (+146) |
| CPU compute buffer | 73 -> 106 (+33) | 37 -> 54 (+17) |
| **sum** | **+741 (0.72 GiB)** | **+613 (0.60 GiB)** |
| measured wired delta | +0.72 GiB | +0.60 GiB |

- The buffer lines account for the whole wired difference. Weights (10.2 GiB Metal), RS state (63 MiB) and checkpoints (63 MiB each)
  do not depend on context.
- **KV is half the 64k -> 128k delta.** An SSD tier holding everything past 64k saves at most the +360 MiB of K/V. The indexer cache
  must stay resident (the block search scores every block every ubatch), and the compute growth is not KV at all. 128k with a perfect
  tier = ~11.3 GiB vs 64k's 10.95. Not 64k's footprint, and on Metal the tier needs a CPU round trip per QSA layer per token (GPU picks
  the blocks, Metal cannot read storage itself; a GPU-visible file-backed buffer is made resident whenever referenced, see stack gotcha
  22). Not built.
- **The compute growth is ~4 bytes per (KV cell x ubatch token)** (258 MiB / (64k x 1024)): the F16 `indexer_sel` mask [n_kv, n_tokens]
  (2 B) + the F32 indexer score over blocks [n_kv/4, n_tokens] (1 B) + the pool mask. Upstream's row lists (#33007, CPU/CUDA only) would
  replace the [n_kv, n_tokens] mask with [~2051, n_tokens] I32 lists: est. ~-0.13 GiB at 128k ub1024, unmeasured, needs Metal kernels.
- Levers that exist today, no I/O: ub 512 at 128k = 11.43 GiB (-0.23 vs ub 1024, costs the 4.3% prefill of 12-08). Even then 128k sits
  at level ~7 on an idle fresh boot: still not a daily setting with other apps open.
- MFlashKV, read for this: a GPU-initiated NVMe 4 KiB block I/O library (Hopper CUDA / Ascend, Linux, kernel module owns the drive), not a
  KV policy. Mooncake / LMCache store KV for reuse across requests -- here that is SLOT_SWAP (patch 0024), already served.

## 2026-12-14: weight bytes have no exact savings left; a short residency keep-alive frees ~10.4 GiB of wired memory while idle (bench/keepalive-probe.sh)

Question: can the weights take less wired memory at no quality cost? Served trunk by bucket (gguf-py header read): routed experts 8.67 GiB
(IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS), always-on ~1.3, Q2_K shortlist head 0.16; token_embd (0.27) and blk.40 (0.46) are not wired.

- **No lossless recode**: five 32 MiB samples of the file compress to 0.996-1.000 (zlib -9, lzma), byte entropy 7.92-7.96 of 8 bits.
- **No dead experts**: 21 of 10,240 (layer, expert) pairs are never picked in the 126,420-token reika routing log = 18 MiB; <= 100 picks:
  311 experts, 0.27 GiB, 0.03% of routing (that is pruning, declined).
- **The lever is time, not bytes.** ggml-metal re-requests residency for 180 s after the last graph (`GGML_METAL_RESIDENCY_KEEP_ALIVE_S`),
  longer than most reika tool runs, so the weights stay wired through `tsc` / vitest and while the user reads. Probe: served launcher at
  -c 8192, q4_0 KV, fresh boot, apps closed, no swap in either arm; 4 requests of ~25 prompt + 24 generated tokens, `cache_prompt` off:

  | keep-alive | wired while idle (system total) | memory level idle | next request, prompt phase | decode |
  |---|---|---|---|---|
  | 180 s (default) | 11.76 GiB for the whole 40 s | 17-18 | 0.38 s | 28.5 t/s |
  | 5 s | 11.76 -> **1.35 GiB** from ~9 s idle | **84** | 0.59 s (+0.2 s re-wire, pages still cached) | 28.6 t/s |
  | 5 s, after another process took and freed 6 GiB | 1.5 GiB | 82 | **3.79 s** (evicted pages re-read) | 26.8, then 28.7 t/s |

- Everything unwires, KV and compute buffers included (those become ordinary anonymous memory; the weights are clean file pages over
  the mmap, dropped without swap). Wired returns to 11.95 GiB on the next request. Output is not affected: no weight or kernel changes.
- Not measured: the served 64k config, a real reika session (how often the re-wire is cold, and whether apps that grew into the freed
  memory are pushed to swap when the model returns), and KV restored after being compressed or swapped.
- n=1 per cell. Opt-in in the stack launcher: `KEEP_ALIVE=5` on serve-qwen4.sh.
- Other exact levers, sized but not built: context checkpoints as SSD files (8 x 63 MiB of f32 host memory, like patch 0024), the QSA
  selection mask (~0.25 of the 0.375 GiB compute buffer at 64k ub 1024; row lists, #33007), KV grown on demand (0.44 GiB + mask wired
  for 64k from the first token).

## 2026-12-14: patch 0033 -- context checkpoints in unlinked mapped files (LLAMA_CKPT_DIR): 0.5 GiB less process memory, restores bit-identical (bench/ckpt-file.sh)

A checkpoint state is 63.1 MiB of f32 in anonymous memory, 8 of them at the served count. Under pressure float data compresses
badly and goes to swap. Patch 0033 gives `common_prompt_checkpoint::data_tgt` an allocator that maps an unlinked 0600 file in
`LLAMA_CKPT_DIR` (shared mapping), so the kernel can write a state to its own file and drop it. No other code changes: the
vector's bytes are the mapping. Unlinked, so the space returns when the mapping goes, also after a kill. Under 10 GiB free on the
disk, or on any failure, the state stays in anonymous memory.

- **Exact and smaller** (served config: 64k, ub 1024, q4_0 KV, 8 checkpoints, pins on; `ckpt-q8-kl.py` over 6 points from 3 reika
  sessions, depth 5.7k-30.6k: cache a history, edit its last message, restore; same binary, env only):

  | arm | restored top-20 logprobs vs ram | server phys_footprint |
  |---|---|---|
  | ram | -- | 1294 MB |
  | file | 6/6 identical, max diff 0 | 797 MB |
  | file + keep-alive 5 s + another process takes 6 GiB before each restore | 6/6 identical, max diff 0 | 797 MB |

  The third arm is also the first keep-alive run at 64k: KV and checkpoints survive being unwired and evicted bit for bit; its
  restores took ~3-4 s longer each (re-wire after eviction; heat between arms makes that approximate).
- **Write cost, one 63 MiB state** (standalone timing of the same calls, 30-40 states, 8 kept): heap 6.5 ms; file with
  `F_PREALLOCATE` + `msync(MS_ASYNC)` (first version) 175-186 ms; file with `F_PREALLOCATE` only 160-164; **file, no preallocation
  45-48 ms (served form)**; heap copy + `pwrite` + read-only map 32-40. A cached read-through of the mapping is 3-5 ms.
- **No msync**: nothing is written while memory is spare, and most checkpoints are evicted from the list before they would be
  needed from disk. With the eager write every checkpoint created was 63 MiB to the SSD.
- Final form re-checked on 2 points: file and press arms identical to ram, footprint 792-793 MB.
- **Prefill time between arms is not usable** (ram ran first and coolest: fill 480 s vs 546 / 537, restores 106 vs 118 / 128 s);
  the per-state timing above is the cost: ~40 ms per checkpoint created.
- Not measured: a restore at 50-60k depth, a real session, the SSD read of an evicted state on its own, 12 checkpoints with files
  (12 was -11.6% prompt tokens vs -10.2% for 8 on the 12-09 replay, then for +505 MiB of anonymous memory).
- Opt-in: `CKPT_FILES=1` on serve.sh / the stack's serve-qwen4.sh.

## 2026-12-14: slot swap with a 5 s keep-alive: exact, +0.3 s on the return turn

`bench/swap-keepalive.py`, served 64k config, fresh boot (0 swap), one server per arm, n=1. A 17.7k-token conversation, an
unrelated 1.8k request (the conversation goes to the SSD, 375 MiB), a 20 s pause, then the conversation continues with 769 new
tokens. Results in `bench/results/2026-12-14-swap-keepalive/`.

| arm | wired after 14 s idle | level | return turn (wall) | logprobs vs never swapped |
|---|---|---|---|---|
| never swapped, keep-alive 180 s | 12.27 GiB | 12 | 3.59 s | reference |
| swapped, keep-alive 180 s | 12.26 GiB | 13 | 3.82 s | 8/8 identical |
| swapped, keep-alive 5 s | 1.12 GiB | 85 | 4.11 s | 8/8 identical |
| swapped, keep-alive 5 s, 6 GiB taken by another process in the pause | 1.11 GiB | 85 | 7.34 s | 8/8 identical |

The save took 412-456 ms and the read-back 238-274 ms in every arm. No guard trip, swap stayed 0. Not measured: a 44k
conversation (state ~2.5x larger), and a read-back that itself outlasts the 5 s keep-alive.

## 2026-12-14: slot swap never fired for real reika subagents; patch 0034

The real-log check on the day's sessions showed a trailing-note turn that kept 0 of 44,623 tokens (287 s). It was the first main
turn after a subagent run (10 rounds, up to 47k tokens): the case patch 0024 exists for. Cause: 0024 saved the live conversation
only when the incoming request shared under 1,024 tokens with it. reika builds a subagent's prompt with the same function as the
main session's, so the two share the system prompt and tool list and the subagent counted as an edit of the same conversation.
Every earlier test (slot-swap, swap-edge, swap-replay, swap-keepalive) gave the side request its own opening.

Patch 0034: a request continues a conversation only if it shares the text up to that conversation's first assistant message
(the task pin of 0023, also stored with each saved entry); below that it is another conversation. Without a pin the old limit applies.

`bench/swap-shared.py`, -c 24576, keep-alive 5 s: main (2.8k-token system prompt + task + one turn), subagent 1 (two requests),
subagent 2, main continues, then main with its first tool result shed. cache_n of the main return:

| side requests | before 0034 | after 0034 |
|---|---|---|
| own system prompt | 13,220 of 13,959 (restored) | 12,245 of 12,961 (restored) |
| the main conversation's system prompt | 2,825 of 14,598 (re-read) | 13,367 of 14,132 (restored) |

After 0034 the shed turn kept 11,472 / 12,542 tokens and wrote no file (a shed diverges after the first assistant message).
The "before" run had one side conversation and no shed. Not measured: logprobs of a restore with a shared opening (the save and
restore code is unchanged, only the decision), and a real reika session.

**Give a test conversation the real harness's opening.** Three passing test scripts missed this because their subagents did not
look like reika's.

## 2026-12-14: slot swap minimum 8,192 -> 2,000 tokens, shortest file dropped first; patch 0035

First real session on 0034: a subagent started on the first turn, when the main conversation was 5,927 tokens, under the
8,192 minimum, so it was not saved and its return re-read 10,068 tokens (55 s, ~4k of them new). The only save was the
finished 38k subagent conversation, never read back. So 0034 was still unconfirmed in a real session (confirmed later the same day, last section).

Patch 0035: `SWAP_MIN_TOKENS` 2,000, and a full file list drops its shortest conversation, not its oldest (more conversations
now compete for the 4 files). `bench/swap-shared.py`, third phase added: a 12.7k conversation is saved, 5 unrelated ~2.6k
conversations run, 4 files exist, the long one is restored (12,733 of 13,488 tokens kept). The first two phases repeat the
0034 results. Results in `bench/results/2026-12-14-swap-shared/min2000/`.

Cost seen in the test: a 2.5-2.8k conversation saves in 276-468 ms as a 270-396 MiB file (the recurrent state and its
checkpoints do not shrink with the conversation), a 5.6-6.7k one in 332-690 ms, 291-425 MiB.

## 2026-12-14: slot swap confirmed on two real reika sessions (patches 0034 + 0035)

Two sessions with a prompt that names the subagent tool; `saved` and `restored` lines seen in the server output, figures
from the reika logs:

| main size when the subagent started | subagent grew to | main return kept | re-read | prompt time |
|---|---|---|---|---|
| 5,959 | 56k | 6,181 | 2,148 | 12 s |
| 22,839 | 43k | 23,559 | 2,230 | 13 s |

The re-read tokens are the subagent's report (new text). The first row is under the old 8,192 minimum: 0035's case. Without
0034 the second return would have re-read all 25.8k tokens (~150 s at that session's prefill rate).

## 2026-12-14: KEEP_ALIVE=5 is the launcher default

`serve.sh` (and the stack's `serve-qwen4.sh`) now export `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=5` unless `KEEP_ALIVE` or the
variable itself is set; `KEEP_ALIVE=180` restores ggml-metal's default. Basis: the probe and slot-swap checks above, and
five real 64k reika sessions the same day with no visible change in decode, prefill or shed re-reads. `CKPT_FILES` stays opt-in.

## 2026-12-14: checkpoint restores are logged with their time; patch 0036

The server printed pins and evictions but not restores (trace level). For the `CKPT_FILES` trial the open question is how
long a file-backed checkpoint takes to read back under memory pressure, and the reika log cannot show it: the restore runs
before prompt processing is timed. Patch 0036 prints the restore line at the default level with `in N ms`, and the
from-token-0 line as a warning. Checkpoint creation stays at trace level (it would print on most turns).

Smoke test, -c 8192, `LLAMA_CKPT_DIR` set, Chrome and Nori open (memory level 8, 2.7 GB swap in use), n=1: a shed restored
the 63 MiB checkpoint at token 1,458 in 253 ms; an unrelated request printed the from-0 warning. No in-memory or idle-machine
figure to compare against yet.

## 2026-12-14: the ANE as a prefill accelerator -- fast enough, but no exact format fits in memory on M2 (closed)

Question: could the Neural Engine take the dense matmuls during prefill (the approach in llama.cpp #10453, ggml-ane,
mlx-het-turbo, and NPUMoE, arXiv 2604.18788)? Probes in [`bench/ane/`](bench/ane/), raw output in
[`bench/results/2026-12-14-ane/`](bench/results/2026-12-14-ane/). Idle machine, no server loaded, memory level 83-85, short arms (<= 25 s: heat not tested).

**Ceiling, from the 12-08 profile:** dense matmuls are 43.5% of prefill GPU time at depth 0 and 35.2% at 15k. The ANE cannot
take the routed experts (2-bit IQ, `MUL_MAT_ID`), QSA, DeltaNet or the hc/elementwise ops. The fp16 dense weights are 1.85B
params = **3.44 GiB** (1,343 MiB as served); `attn_qkv_gate` alone is 755M = 1.41 GiB.

**Speed (private `_ANEInMemoryModel` API, conv1x1, fp16, 1024 tokens per call; GPU = Metal F16 `mul_mm` the same session):**

| shape | GPU | ANE eval | ANE + IOSurface copies | ratio |
|---|---|---|---|---|
| `attn_qkv_gate` 12288 x 2048 | 16.6 ms (3.10 TF) | 4.13 ms (12.5 TF) | 5.10 ms | **3.25x** |
| `attn_q` 8192 x 2048 | ~11.1 ms (rate) | 2.91 ms | 3.64 ms | ~3x |
| `ssm_out` / `attn_output` 2048 x 4096 | 5.57 ms | 2.70 ms | 3.02 ms | 1.8x |
| `hc_*_up` 8192 x 256 | 1.50 ms | 0.44 ms | 0.87 ms | 1.7x |
| shared expert 512 x 2048 / 2048 x 512 | ~0.75 ms | 0.27-0.33 ms | 0.41-0.48 ms | ~1.6-1.8x |
| `hc_*_down_inject` 260 x 8192 | 1.81 ms | eval fails (Program Inference error 0x1d) | | -- |

- Error vs an fp32 reference ~5e-5 relative. The GPU's `mul_mm` also dequantizes to half, so an fp16 copy carries the
  same weight values; the ANE's fp16 OUTPUT is the difference (needs a KL check). ggml-ane as published converts
  activations fp32<->fp16 on the CPU each call (+1.1 ms on qkv_gate) and runs ops serially.
- **Concurrent** (ANE qkv_gate loop + Metal perf): GPU qkv_gate -2.4%, ssm_out -22%; ANE -2.5%. They barely contend.
- Implied prefill at these ratios: whole dense ops on the ANE with the GPU waiting **~1.30x at depth 0 / ~1.23x at 15k**;
  token-split concurrency ~1.39x / ~1.29x; at 40% of session model time in prefill, **~+8-11% overall**. Per-ubatch
  handoffs (~200) cost ~1% at ~4 s per ubatch. Compile 41-542 ms per program (one per weight tensor).

**Memory -- the blocker:**
- A loaded fp16 program wires **1.4-1.8x its fp16 weight size** (8 x 48 MiB: +553 wired, +690 after evaluating all, plus
  28 MiB of IOSurfaces each); freed on destruction. **Unloading does not unwire** (unload 0.5 ms, reload 3.3 ms, wired
  stays +97 MiB); only destroying the program does, and rebuilding means recompiling (166-542 ms vs a 4-5 ms eval), so
  weights cannot be streamed through the ANE per layer.
- fp16 copy of all ANE-capable dense weights: ~5 GiB wired; `attn_qkv_gate` alone (the best value: ~1.14x prefill,
  ~5% overall) ~2-2.5 GiB. Both are ON TOP of the quantized trunk, which decode still needs; the served 64k config already
  wires ~11-12.5 GiB, and MTP's +0.9 GiB was enough to swap.
- **Compressed formats (public CoreML, coremltools 9.0, compute plan per format):**

| format | file per program | device | wired per program |
|---|---|---|---|
| fp16 | 48 MiB | ANE | ~55-64 MiB |
| int4 blockwise 32 (Q4_0-like) | 13.5 MiB | **CPU** (1.4 TF) | -- |
| uint4 + LUT per row x 32-block (= exact Q4_K levels) | 36 MiB | **CPU** (1.3 TF) | -- |
| 4-bit k-means LUT per 16-row group | 12 MiB | ANE, fp16 speed | ~17-27 MiB |

  The M2 ANE keeps a palettized program compressed, but the only compressed format it runs is a coarse LUT shared by
  whole rows: a NEW lossy 4-bit quantization of tensors that are already Q4_K/Q6_K, with prefill and decode then using
  different weights. A re-type far milder than that (Q8_0 -> Q6_K, 12-13) measured ~2x the rounding floor and was closed;
  this would be on the order of a 4-bit quant's own error. Not measured; not pursued.

**Closed on M2.** Speed is real (3x on the biggest dense op), but every exact option costs ~2-5 GiB wired and the only
compact ANE format is lossy. Reopen for: an exact compressed format the ANE runs (blockwise int4 may run on M4-class
ANEs; unverified here), or a machine with memory to spare. NPUMoE (M2 Ultra, CoreML) is not a counterexample: its
speedups are against CPU/CoreML baselines, its own table has the GPU faster, and it drops 10-20% of tokens.

### Addendum 2026-12-15: the smaller dense matmuls instead of `attn_qkv_gate` -- same memory per gain (estimate, not measured)

Question: would putting only the smaller dense matmuls on the ANE give a useful prefill gain for less memory? This is
arithmetic on existing numbers: the ANE + IOSurface times above, GPU time per tensor at the 12-08 served-kernel rates
(Q4_K ~2.1-2.3 TF, Q6_K ~1.8, at 1024 tokens per call), and 12-08's ~4.42 s per 1024-token ubatch at 16k. Check: it gives
`attn_qkv_gate` alone 1.135x, matching the ~1.14x above. The served rates and the ANE times come from different sessions
(the ANE arms were short and cool), so the savings may be ~20-30% high.

| tensor (served layers) | fp16 weights | GPU time saved per ubatch | saved per fp16 GiB |
|---|---|---|---|
| `attn_qkv_gate` (30) | 1.41 GiB | ~527 ms | 375 ms |
| `attn_q` (10) | 0.31 GiB | ~135 ms | 430 ms |
| `ssm_out` (30) | 0.47 GiB | ~193 ms | 410 ms |
| `attn_output` (10) | 0.16 GiB | ~64 ms | 410 ms |
| `hc_*_up` (80) | 0.31 GiB | ~90 ms | 290 ms |
| shared expert gate/up/down (120) | 0.23 GiB | ~36-66 ms | 150-280 ms |

- **Every dense tensor except `attn_qkv_gate`, taken together (1.48 GiB fp16), saves about what `attn_qkv_gate` alone saves:**
  ~530 ms per ubatch, ~1.14x prefill, for the same memory. Going smaller does not lower the memory per unit of gain.
- The mid-size Q6_K tensors are the best value per byte (they are slow on the GPU). The smallest are the worst: the ANE is
  only 1.6-1.8x faster at those shapes, the copies dominate, and they need 80-120 handoffs per ubatch.
- Rule of thumb, with programs wiring 1.4-1.8x their fp16 size: **~6% prefill (~2% of session time) per GiB of extra
  wired memory**, whichever tensors are chosen.
- The budget is ~0.5 GiB at most (MTP's +0.9 GiB swapped the 64k config). The best fit is `attn_q` alone: ~0.45-0.55 GiB
  wired, 10 handoffs per ubatch, ~+3% prefill, ~1% of session time. That is below what one A/B can separate here.
- Also against it: ANE programs stay wired after unload, so the slice would stay wired through decode and idle time,
  which undoes `KEEP_ALIVE=5` for it. Recompiling instead costs ~2.2 s per prefill burst for `attn_q`. The fp16 output
  error is still unmeasured against the rounding floor.
- **Shared-expert overlap, the one structurally different option.** In `build_layer_ffn` the shared expert reads the
  same input as the routed experts and meets them only at the final `ggml_add`, so it could run on the ANE while the GPU
  runs `MUL_MAT_ID`. That would hide all of its GPU time (~100-120 ms per ubatch at served rates), not just the
  difference: ~+2.5% prefill for ~0.35-0.4 GiB wired. Against it: 40 GPU -> ANE -> GPU round trips per ubatch, each a
  command-buffer split and a CPU wait; the concurrency probe above measured up to -22% on a GPU matmul running beside
  the ANE; and it needs the graph split at every layer. Best case is about the same as `attn_q` alone.
- **Contention measured 2026-12-15 (ABBA, idle machine, level 84; raw: `bench/results/2026-12-15-ane-overlap/`):** the
  served routed-expert matmuls (IQ2_XXS `MUL_MAT_ID`, 1024 tokens) with the shared expert's gate/up program looping
  non-stop on the ANE: gate/up 9831 / 9738 us alone vs 9891 / 9786 with the ANE (+0.5-0.6%), down 10199 / 10200 vs 10237 /
  10239 (+0.4%). The ANE side slowed ~10-18% (eval 335 -> ~380 us). Contention is not the blocker. Continuous looping is
  the worst case; in the overlap the ANE would be busy ~1.5 ms of each layer's ~20 ms of expert work, leaving plenty of
  slack for the handoff as well. What is left against it is the memory (~0.35-0.4 GiB wired), the ggml-metal work (an
  event-fenced external op per layer), and the unmeasured fp16 output error, for ~+2-2.5% prefill (~1% of session time).

Verdict unchanged: closed on M2. The gain is set by how many fp16 bytes move to the ANE, not by which tensors.

## 2026-12-15: CKPT_FILES=1 is the launcher default (real-session check passed)

The trial from 2026-12-14 (patch 0033 on the stack's served line) was checked on the real reika logs since the flag went
live (2026-12-15 00:29 UTC), with `bench/reika-reread.py` split at that time and the server's restore lines (patch 0036)
read from the stack's router logs:

| | sheds | restored from token 0 | mean re-read | mean time |
|---|---|---|---|---|
| pins + slot swap, before the flag (since 12-10) | 37 | 0 | 24.0k tokens | 150 s |
| with `CKPT_FILES=1` | 16 | 0 | 25.3k tokens | 153 s |

- Trailing-note turns: median re-read 587 tokens (571 before), n 83.
- 93 logged checkpoint restores (63 MiB each): median 222 ms, p90 304 ms, worst 516 ms. No checkpoint or mapping errors.
- The one from-zero warning in the logs is a new conversation right after a slot-swap save, not a shed.
- User report over the same sessions: no visible difference in stability (anecdotal).

`serve.sh` and the stack's `serve-qwen4.sh` now default to `CKPT_FILES=1`; `CKPT_FILES=0` keeps the states in process memory.

Not explained: one slot-swap save of a 55k-token conversation took 3,971 ms for 950 MiB (shorter ones measured 0.3-0.9 s).

## 2026-12-15: 12 context checkpoints trialled on real sessions, not adopted (stays 8)

The stack's served line ran `LLAMA_ARG_CTX_CHECKPOINTS=12` for three router sessions (from 2026-12-15 20:20 UTC), compared
with the 8-checkpoint sessions since `CKPT_FILES=1` went live. Same method as the section above.

| | 8 checkpoints | 12 checkpoints |
|---|---|---|
| sheds | 16 | 9 |
| restored from token 0 | 0 | 0 |
| mean shed re-read | 25.3k tokens / 153 s | 22.6k tokens / 140 s |
| mean gap, restore point to change point | 504 tokens | 356 tokens |
| trailing-note turns, median re-read | 587 tokens (n 83) | 646 tokens (n 68) |
| checkpoint restores | 93, median 222 ms, worst 516 | 81, median 230 ms, worst 686 |
| slot-swap save, 40-56k tokens | 848-950 MiB in 3.9-4.0 s (n 2) | 1,028-1,211 MiB in 6.0-6.8 s (n 3) |
| slot-swap read-back, ~53-55k tokens | 818 ms | 1,187 ms |

- The re-read and gap differences are inside the spread of 8-checkpoint groups (37 sheds before `CKPT_FILES`: 24.0k tokens,
  gap 307), and 9 sheds is a small sample. A checkpoint can only save the gap, already ~1-2% of a shed re-read.
- The slot-swap cost is the one clear change: about 240 MiB (4 x 63 MiB) and 2-3 s more per save of a long conversation.
- No errors. Two from-zero warnings in the 12-checkpoint logs; no reika turn in that group lost its cache, so they are
  taken to be new conversations (not traced one by one).
- User report: no visible difference.

`CKPT_N` stays 8. This also shows the 4 s save noted above scales with the checkpoint bytes written, though why a save of
~1 GiB takes several seconds is still not explained.

## 2026-12-15: upstream + unsloth's fork since 12-13 -- nothing taken; Hadamard folding is the one lead

Survey: upstream master `3f4c934b9` (108 commits past the 12-13 survey) and unsloth's fork (branches pushed 12-13..12-15).
- Upstream b046a8d2d (#34647) allows Hadamard-folded weights (`prism.hadamard`) for `qwen4exp`, `attn_qkv_gate` included.
  Our tree already has the loader and the Metal Hadamard kernel, so enabling it is 2 lines, but it needs a GGUF quantized
  with the rotation folded in. The two Qwen4 Hadamard builds on HF are NVFP4 (no Metal NVFP4 matmul) and a w4a16 CUDA build.
  Making our own = rotate the weights, a new imatrix in the rotated basis (a forward pass over the 35B), our own quant in
  place of unsloth's UD-IQ2_XXS, and a Hadamard transform on every matmul input during decode. Could lower 2-bit error;
  a project, not a pick.
- c873d177e (#34789, Metal FA `kv_rows` gather): the bug needs a head size that is a multiple of 4 but not of 16. Ours are
  256 (attention) and 128 (indexer), so not affected; the fix comes with the next rebase.
- d316259b1 (#34202, a draft context shares its compute buffers with the target): cuts part of MTP's +0.9-1.0 GiB wired,
  but MTP was closed on speed (12-07, 12-09, 12-12), not memory alone. Does not reopen it.
- The rest: MoE cache for offloaded experts (f8b2ea0be, 16284da37), BF16 GDN/SSM conv and matmul outputs, quantized KV in
  CPU FA (CPU/CUDA only), other backends, CI, UI, other models.
- unsloth, not taken: `pin-qsa-compact-indexer` (Metal keeps the dense F16 mask, per its own message), `pin-fa-pos-mask`
  (CPU/CUDA kernels only), `pin-1215-shexp-early` (overlaps the shared expert with CPU-side experts; ours are resident),
  `pin-qsa-kpool-reuse` / `pin-kv-row-pack` (host-side bookkeeping, no speed number, est. < 1%), the CUDA / Vulkan / HIP /
  MoE-cache pins.
- BeeLlama (github.com/Anbeeld/beellama.cpp, MIT, last push 12-13), not taken: KVarN KV types have no Metal kernels (its
  doc: Metal "not hardware-verified", generic long-context attention "substantially slower") and would bypass our sparse FA;
  the KV precision tail (F16 for the newest ~1024 tokens) needs a body + tail merge inside FA, CUDA/CPU/Vulkan only, i.e. a
  rewrite of our sparse kernel; SINQ is `qwen35`-only, needs an F16/BF16 source, skips routed experts and adds a per-channel
  input scale to each matmul; its DFlash/MTP/draft-cache features are moot (speculation closed), loop protection is reika's
  job. One lead it points to, testable without it: a KV type between q4_0 and q8_0. Upstream q5_0/q5_1 already have
  the Metal kernels our sparse path uses at head 256 (K/V gather to F16, FA, lightning indexer). Estimated KV + indexer cache at 64k
  (scaled from the 128k q8_0 numbers above): q4_0 ~450 MiB, q5_0 ~550, q5_1 ~600, q8_0 ~850. Not run.
- **License, when porting from unsloth:** their master is MIT, and the AGPL-3.0-only headers there are only on their
  build/CI tooling (`scripts/unsloth/`, `.github/`). Since 12-13 most NEW files on their feature branches carry an
  AGPL-3.0-only header (e.g. `src/llama-kv-row-pack.h`), though not all. Edits to existing upstream files carry none
  (patch 0025 was such an edit). Check the header of any file a pin adds before porting it.

## 2026-12-15: K/V vs indexer-cache precision at depth -- K/V is most of the q4_0 error; serving stays q4_0 / q4_0

Qwen serves this model with an NVFP4 K/V cache (quantization-aware trained, per the vLLM recipe) and an FP8 QSA indexer
cache. Our build gives the indexer cache `-ctk`, so the served config runs both at q4_0. To split the 12-03 KV KL into its
two parts, `bench/kv-idx-type.diff` (not in the served build) adds `LLAMA_IDX_TYPE_K=<type>`, which sets the indexer key
cache's type on its own and logs it as a warning, so each arm's log shows the type it ran. `bench/kv-idx.sh` runs the arms:
f16 K/V + f16 indexer reference, `-c 32768`, 6 chunks of llama.cpp source, last 1024 tokens of each scored (~31-32k deep),
served weights (hq2k trunk + exact Q5_K head + guard, Q5_1 table, sparse MMA). Fresh boot, apps closed, router stopped;
memory level 84-91 between arms, swap <= 0.9 GB. Results in `bench/results/2026-12-15-kv-idx/`.

| K/V : indexer | mean KL | 99% | 99.9% | max | same top |
|---|---|---|---|---|---|
| f16 : f16 (control) | 0.000000 | 0.00003 | 0.00005 | 0.00006 | 100% |
| **q4_0 : q4_0 (served)** | **0.00286** +- 0.00014 | 0.0435 | 0.119 | 0.355 | 99.14% |
| q4_0 : q8_0 | 0.00288 +- 0.00014 | 0.0455 | 0.120 | 0.278 | 99.15% |
| q5_1 : q8_0 | 0.00157 +- 0.00007 | 0.0268 | 0.062 | 0.130 | 99.28% |
| q8_0 : q4_0 | 0.00130 +- 0.00006 | 0.0230 | 0.063 | 0.093 | 99.19% |
| q8_0 : q8_0 | 0.00092 +- 0.00005 | 0.0158 | 0.052 | 0.083 | 99.28% |

- The served q4_0 / q4_0 repeats the 12-03 number (0.00292), and q8_0 / q8_0 its q8_0 number (0.00087).
- K/V precision is most of the error: q4_0 -> q8_0 K/V halves the mean (0.00286 -> 0.00130) and cuts the max ~4x.
- The indexer shows only once K/V is at q8_0 (0.00130 -> 0.00092, ~5 standard errors). Over q4_0 K/V, a q8_0 indexer
  changes nothing measurable, so on its own it buys nothing. Its cost was never run: the indexer path is 1.35 ms of a
  42 ms token at 61k (12-13 profile), so doubling its bytes is at most ~2-3% of decode.
- Rough split of the served error: ~55% K/V, ~13% indexer, ~32% left at q8_0 / q8_0.
- q5_1 K/V gets ~70% of the way from q4_0 to q8_0 (mean -46%, 99.9% halved), for an estimated ~+150 MiB at 64k vs ~+400
  for q8_0 / q8_0. q5_0 and q3 not run.
- In context it is small. The served cache's error is ~1-2% of the trunk's own error vs Q8_0 (0.207 wiki / 0.132 code)
  and about the size of the rounding floor (0.0031 / 0.0010 from summation-order controls). The one real gain from more
  precision would be the tail (99.9% 0.119 -> 0.062), not the mean.

Not adopted: serving stays q4_0 / q4_0 at 64k, which already starts at memory level ~9 on a fresh boot. If the tail ever
matters, q5_1 K/V is the type to try, after a 64k memory check and an ABBA decode test at depth.

## 2026-12-16: the MoE expert sum was already one kernel -- the profiler ran its adds twice (patch 0037); fusion bundle re-priced

The 12-13 fusion entry priced "a weighted expert sum in one kernel instead of MUL x8 + ADD x7 (~0.9%)". Upstream's `MOE_REDUCE`
fusion already does that on this model: "MUL x8 ffn_moe_weighted" IS the fused kernel (MUL + the 7 ADDs = 8 non-empty nodes).
The separate "ADD x7" line was a profiler artifact: `GGML_METAL_PROFILE` advanced `i += res` over raw graph nodes, but `res`
counts non-empty nodes, so after a fusion that spans views (MUL, 8 VIEWs, 7 ADDs) it resumed inside the fusion and ran the ADD
chain again as its own kernel. Serving never did this. Patch 0037 fixes the profiler (profile builds only; the served path is
untouched). Every profile before it overstates GPU time by ~0.8% and lists ~200 phantom kernels per ubatch (2376 -> 2170 at 16k).

Re-profiled (`bench/prefill-profile.sh` with `BIN=`, results/2026-12-16-prefill-profile, fresh boot, 16k fill; unprofiled
**268.5 t/s**). Last ubatch (~15k deep), 3,815 ms GPU: matmuls ~73% (qkvz Q4_K 16.2%, routed experts ~31%), sparse FA 12.7%,
Gated DeltaNet 3.1%. The removable single passes left from 12-13, with corrected shares:

| pass | share | note |
|---|---|---|
| CONCAT (DeltaNet conv state + input) | 1.0% | needs a two-source SSM_CONV (new op or fusion) and the state store read from x |
| HC_POST + next HC_PRE in one pass | <= 0.9% | HC_POST l_last 0.9% + hc_combine 0.9%, saving is one of the passes at most |
| IM2COL (n-gram conv) | 0.7% | upstream d820375bd's direct conv |
| CONT gate_reshaped | 0.6% | **done**: `bench/gate-nocopy.diff`, below |
| norm into HC_PRE | ~0.5% | part of RMS_NORM x2 (1.9%) |

So the bundle's ceiling is ~3.5% at best (was ~4% with the phantom), realistic ~2%, each piece under 1%.

**Gate without the copy** (first `bench/gate-nocopy.diff`, now part of patch 0038, next entry): the attention gate is a strided view of
`Qcur_full`; the sigmoid reads it directly (rows are contiguous) and writes a contiguous tensor, so the `ggml_cont_2d` pass goes.
`LLAMA_QWEN4_GATE_CONT=1` restores the copy (one binary for both arms). Profiled: 10 fewer kernels per ubatch, the
`gate_reshaped` op gone. Exact: next-token top-10 logprobs hash identical between arms on a 4k fill. Speed not yet measured --
0.6% is below what one A/B resolves; measured together with the conv change, next entry.

`bench/hot-prefill-ab.sh` (new): prefill counterpart of hot-ab.sh. SOAK s of back-to-back NTOK-token prefills on the first arm,
then arms alternated with no cooling (fresh server, 2048-token warm-up, scored NTOK fill), each arm = env assignments on one
binary; logs t/s, thermal state, memory level and a hash of the first token's top-10 logprobs (must match for exact changes).
Rule fixed in the header before any run: adopt only if the new arm wins at least 7 of 8 hot pairs.

## 2026-12-17: patch 0038 -- DeltaNet conv without the concat + gate without the copy: exact, -2.6% GPU time per ubatch, +0.6-0.7% hot prefill (7 of 8 pairs)

`ggml_ssm_conv_split(s, x, c)` computes `ggml_ssm_conv(concat(s, x^T), c)` without materializing the concat: `GGML_OP_SSM_CONV`
with `src[2] = x`. CPU reference plus a Metal kernel: one thread per channel (a threadgroup covers adjacent channels, so x and
dst accesses are coalesced -- the old batched kernel mapped threads to tokens and wrote 32 KB apart), each thread running 32
tokens with the window in registers; the sum is `dot(float4, float4)` like the old kernel, so results are bit-identical. The
conv state store reads the last 3 tokens of x. Used for ubatches of >= 3 tokens with no rollback/replay (decode keeps the
concat); `LLAMA_QWEN4_CONV_SPLIT=0` reverts. The SiLU is applied inside the helper so it directly follows the conv and the
Metal SSM_CONV+SILU fusion still fires (a first build put the state store in between and lost it). The conv must run before the
store in node order: the gathered state can be a view of the cache cell the store overwrites.

- Correctness: test-backend-ops, 24 new SSM_CONV cases (d_inner 1000/8192, n_t 1-1024, 1 and 3 sequences, x a strided view)
  and 24 with SILU fused, all OK against the CPU; existing SSM_CONV cases 99/99. Model: an 8k fill (8 ubatches, each restoring
  the previous one's stored state) + 64 greedy tokens + a cached append turn of 32: top-5 logprobs identical to the last digit
  across new / conv-only reverted / both reverted.
- Profile (fixed profiler, 16k fill, last ubatch): CONCAT 37.1 -> 1.6 ms (the 11 left are the PLE conv's), SSM_CONV+SILU
  30.6 -> 23.1 ms, gate CONT 22.9 -> 0; GPU time 3815 -> 3715 ms (-2.6%), 2170 -> 2130 kernels.
- Hot A/B (`bench/hot-prefill-ab.sh`, results/2026-12-17-hot-prefill-split; one binary, old = both env reverts, 8192-token
  fills, thermal state 1 throughout, memory level 7-10):

  | run | soak | pairs (new vs old, t/s) | new wins |
  |---|---|---|---|
  | 1 (ABBA x2) | 300 s | 211.9/211.4, 201.8/200.6, 200.3/202.3, 201.1/196.1 | 3 of 4 |
  | 2 (BAAB x2) | 120 s | 199.9/199.5, 204.3/202.5, 205.0/202.3, 207.5/207.0 | 4 of 4 |

  **7 of 8 pairs: the rule set in the bench header passes.** Mean +0.6% (run 1) / +0.7% (run 2), well under the profile's
  2.6%: the serialized profiler runs every op alone, while in real encoding these memory-bound passes overlap other work
  (concurrent dispatch), so removing them returns less. Several pairs differ by 0.2%, so the size is the uncertain part, not
  the sign. The logprob hash was the same in all 16 scored arms.

Adopted (exact, env-revertable). What is left of the 12-13 list is under ~2% together (HC_POST/HC_PRE merge, IM2COL, norm into
HC_PRE), and this entry suggests a profile share overstates a removed pass's end-to-end gain by ~3-4x. Not pursued.

## 2026-12-19: vision works on this build -- optional, encoder on the CPU, ~0.8 GiB more swap at 64k

unsloth's `mmproj-F16.gguf` (858 MiB, projector `qwen3vl_merger`, 27-layer ViT, patch 16, spatial merge 2, sha256
3805de49...) loads on the recipe build as is: `qwen4exp` uses `IMROPE`, the same image-position scheme as Qwen3-VL,
and mtmd already has the projector. Now `VISION=1` on `serve.sh` / `make-gguf.sh`; off by default. The mirror carries
the file unchanged as `Qwen4-35B-A3B-mmproj-F16.gguf`.

- **Correct.** A shapes-and-text image: colours, left-to-right order and text transcribed verbatim. A bar chart with
  no axis numbers: values given as exactly 2x the true heights, so every proportion right. Follow-up turns about both
  images right. The open question was the n-gram table, which is looked up by token ID at layer 2 while image
  positions carry no token: nothing went wrong in these tests, so it is fine in practice, not proven exact.
  A context-checkpoint restore on a conversation with an image worked.
- **Speed.** Encoder on the CPU (`--no-mmproj-offload`): ~9-14 s per ~400-token image (a 768x512 / 640x480 PNG).
  Decode unchanged, 25.8-27.3 t/s.
- **Memory, served config (64k, q4_0 KV, ub 1024), Chrome + a music player open, n=1 each, 90 s apart:**

| | text only | vision |
|---|---|---|
| lowest memory level | 5 | 4 |
| peak wired | 13.18 GiB | 12.89 GiB |
| swap growth | +0.43 GiB | +1.18 GiB |

  The encoder wires nothing; its memory is pageable and goes to swap. Both unwire to ~1.5 GiB after `KEEP_ALIVE`.
  An earlier run killed at memory level 3 was a guard set too tight (the load dip, which text-only shows too).
- Not measured: the encoder on Metal (`MMPROJ_GPU=1`), images larger than ~1024 tokens, the slowdown over a
  long session with many images.


## 2026-12-20: upstream since 12-15; patches 0039 (#34985) and 0040 (#35013) adopted -- exact, about +1% hot decode, prefill unchanged

Survey: upstream master `6a72ead81` (197 commits past the 12-15 survey), plus ~1,000 open, closed and merged PRs found by
keyword (oddly titled PRs can be missed). unsloth's fork was not part of this pass.

**Taken**
- **0039 = #34985** (merged): `ggml_mem_ranges` treated ranges that only touch as overlapping (`p1 >= p0`), adding barriers.
- **0040 = #35013** (open): the single-token `SSM_CONV` ran one thread per threadgroup, i.e. 1 of 32 SIMD lanes; it now packs
  up to 32 channels. Only the one-token path: 0038 already covers ubatches of 3+ tokens.

**Measured**
- Op, `test-backend-ops perf`, old/new/new/old: 8192 channels (this model) 17.24 / 1.86 / 1.89 / 17.70 us. x 30 DeltaNet
  layers = **0.47 ms/token serialized**, the most it can explain.
- Tests: SSM_CONV 111/111, SSM_CONV_BIAS_SILU 126/126 (18 new cases with 1, 17 and 37 channels).
- Hot prefill, 0039 alone vs the 0038 build (`bench/hot-prefill-ab.sh`, now takes a build per arm as `BIN_<name>`;
  8192-token fills; results/2026-12-20-memranges-prefill): **4 of 8 pairs, 206.4 vs 207.1 t/s = no change.** Logprob hashes equal.
- Hot decode, 0039 + 0040 vs the 0038 build (`bench/hot-ab.sh`, 512 tokens, no reboot; results/2026-12-20-n40-decode): **7 of 8
  pairs**, the rule set beforehand. Pair differences -1.82 +0.58 -0.37 -2.06 / -2.18 -0.37 -0.39 -0.22 ms/token: median -0.38
  (0.8%), mean -0.85 (1.9%, 44.81 vs 45.67). The mean is above the op's ceiling, so read it as **about 1%**; three pairs are
  noise. Greedy text hash equal in every arm. 0039's own share of decode was not separated.
- Both adopted: exact, and 0039 is already upstream.

**For the next rebase**: #32303 (merged, `--cache-disk`) overlaps slot swap (0024/0034/0035) but works through the RAM cache,
which is off here; #35118 (merged) is the gate half of 0038.

**Watch**
- #34806 (open): Metal QSA row lists (follow-up of #33007). Removes the selection mask; conflicts with 0009/0018/0022. On an M1 Pro
  prefill was about even and decode at 64k 24.1 -> 26.4 t/s against dense attention, not against our kernels (our ceiling ~2%).
- #34974 (open): cleans up a partly restored state when a read fails; applies clean; matters only for a damaged slot-swap file.
- #35058 (open): better IQ3 imatrix scaling (KLD -4 to -15% claimed); needs a re-quant, and only 8 tensors here are IQ3_XXS.

**Not taken**: #34822 (K-quant expert mat-vec; ours are IQ2/IQ3), #34106 (returns freed state blobs to macOS; 0033 mostly covers it),
#33685 (`hc_*` >= Q8_0; `hc_*_up` showed no clear gain in KL here), #34663 (Metal engine, Apple9+), #33873 (short contexts),
#34959 (row lists), #34045 (IM2COL) and #34110 (16-31-token batches). Already here: #34347 (0025), #33645 (0027/0028, replaced by 0030).

## 2026-12-20: unsloth's fork since 12-13 -- #725 (non-finite logits guard) ported as patch 0041

Survey: PRs #637-#789 on `unslothai/llama.cpp`, by title and touched files; the ones below by description or diff. Almost all are CUDA /
HIP / Vulkan kernels, the MoE cache for offloaded experts, or multi-slot KV. One touches Metal (#763).

- **#725 (open), ported as 0041**: when a token is sampled from NaN logits, the server ends the task with an error and clears the slot and its
  checkpoints. unsloth reports this failure on Qwen4-35B-A3B under CUDA (endless `/`); one cause is a CUDA compiler bug, a second
  report is unexplained. Never seen here. It matters because the bad state outlives the request, and slot swap (0024) and pinned
  checkpoints (0023) would keep it too. +55 lines in `server-context.cpp`. Their test file is AGPL-3.0, so it is not included; ours is `bench/nonfinite-guard.py`.
- **#684 + #759 (open), lead**: the QSA pool mask as a range per token, and indexer scores computed in chunks. Exact in their tests; on CUDA the
  compute buffer drops ~40% at ub 512-2048 and 199k context. No Metal kernel: ours would need the range mask in the indexer kernel. Same target
  as upstream #34806 (our 64k compute buffer is ~0.375 GiB).
- #763 (Metal GDN `short` token counter; same bug as upstream #34211): only at ub >= 32768. Applies clean, not needed.
- #734 (sample straight from the logits row): declines any chain with top-k, and we serve top-k 20.
- #781 (hybrid slot kept in the RAM prompt cache across an interleaved request): slot swap does this, and `--cache-ram` is 0.
- #766 (checkpoints inside one decode call): aimed at offloaded MoE prompts; +1281 lines, off by default.
- #678 / #760 (compact position masks for dense FA): CPU / CUDA only, and not the sparse path.

**Patch 0041 test** (`bench/nonfinite-guard.py`, real model, two-stage head, slot swap on, 8k; the embedding of one rare token is set to
NaN in an APFS clone of the trunk, so only prompts with that token break):

| | guard on | guard off |
|---|---|---|
| request with the bad token | HTTP 500, "non-finite logits" | 48 commas |
| next clean request | nothing reused, text as fresh | text as fresh |
| 3,007-token conversation with it, then an unrelated request | not saved | saved by slot swap |
| that conversation continued without the bad token | nothing reused | 3,006 tokens reused (all before the bad token), text fine |

So the guard stops the garbage and the save. The test did not show wrong text in a later request with the guard off: the part reused was
the healthy part. Normal output is unchanged (same greedy text hash as 0040).

## 2026-12-20: slot swap was off whenever VISION=1 was on -- fixed (patch 0042)

Until 0042, `swap_slot` (0024) returned early when a vision projector is loaded (`mctx != nullptr`), for text-only conversations too, and nothing is logged.
With `VISION=1` served, an image-description request (~230-1,065 tokens) takes the slot, the main conversation is not saved, and its next turn
prints `forcing full prompt re-processing` and starts from 0. Router logs of 2026-12-20: five such returns re-read 9.6k-44.9k tokens each,
~164k tokens and ~17 minutes in total. No `slot swap:` line in any of the nine logs with vision on. The same message on the short image request
itself is normal: it is a new prompt. 
**Fix:** drop the check. The save already stores media chunks, and the KV state in this base keeps the 2D image positions.
**Test** (`bench/swap-vision.py`, real model + projector, 16k, results/2026-12-20-swap-vision): a text chat and an image chat (~6k tokens, a
second image added after a restore), with an image request between turns.

| | tokens read on each return | time of the return turn |
|---|---|---|
| never interrupted | 19-226 | 0.7-7.9 s |
| interrupted, 0042 | the same 19-226 | 1.2-11.7 s |
| interrupted, before | 6,178-6,839 (all of it) | 32.9-67.8 s |

(The slowest is the turn that also encodes a new image.) Tokens and top-10 logprobs are identical to the uninterrupted run on all 6 turns. Save
0.5-1.1 s (358-551 MiB), read back 0.3-0.4 s. Served
line (64k, `VISION=1`, `CKPT_FILES=1`), n=1: a 32,573-token chat took 163 s to read; after an image request it came back in 1.5 s (19 tokens
read; save 541 MiB in 1.5 s, read back 0.43 s), lowest memory level 6.

**Real session** (router log, 2026-12-20 21:22, n=1): an image request (1,065 tokens, 45.4 s) replaced a 3,946-token chat, saved in 2.4 s (280 MiB). The
chat came back in 0.23 s with all 3,946 tokens reused, and only its 2,132 new tokens were read (9.3 s). No failed save or restore.

**Long real session** (router log, 2026-12-20 21:28, 64k served line, two returns after image requests):

| chat | save | read back | new prompt tokens read | before 0042, chat of similar size (12:27 log) |
|---|---|---|---|---|
| 42,363 tokens | 861 MiB, 5.5 s | 0.72 s | 3,292 in 18.8 s | 43,901 in 272 s |
| 46,237 tokens | 888 MiB, 5.8 s | 0.76 s | 3,977 in 23.7 s | 44,920 in 283 s |

No failed save or restore. Both returns also stepped back to a context checkpoint 1-2k tokens before the end, because the end of the prompt had
changed. The first read after a server start is still a full one (41,673 tokens, 216 s): the saved files are deleted when the server stops. The
image requests themselves took 57-63 s each before the first token.

## 2026-12-23: upstream + unsloth's fork since 12-20 -- nothing taken; IMG_MAX capped at the ubatch

Survey: upstream master `15dd768f9` (all commits past `6a72ead81`, plus open PRs by title and keyword) and unsloth's fork (PRs #696-#845 by
title, its Metal and qwen4exp branches). Read only: nothing was built or run. No upstream commit since 12-20 speeds up Metal for this model.

Not taken:
- **unsloth #499** (`metal-qwen4exp-decode`, open; closed here 12-10, looked at again): +16.9% decode on an M5 Max. Its conv-step kernel
  uses 128 threads per head where its base ran 1 lane; patch 0040 already fixed that here, so part of the gain is probably the same one
  (inferred, not measured). The rest is mostly small-op fusion (ceiling under ~1 ms/token, 12-09).
- **#34174** (merged, `--kv-offload-dir`: sparse-attention K/V in a mapped file): the decode gather needs the QSA row lists, which Metal does not
  have, so each decode step would copy the K/V window. On CUDA, with the lists, decode was 5.00 -> 6.98 ms/token. #34806 comes first.
- #35317 / #35446 (small Metal fusions; #35446 measured no speedup), #35461 (skipped expert slots; we skip none), #35490 (GQA fold in the
  vec FA kernel: inactive on Apple8, excludes sparse FA and quantized K/V), #35657 / #35281 (Q4_K tensor kernels, M5 only).

**Next rebase:** #35421 / #35455 (open): a reused allocation plan can write a node over a source that is broadcast in a later graph. The new check
never fired on the author's 14 real models; no sign that qwen4exp is affected.

**Watch:** #34806 (Metal QSA row lists), unchanged since 12-15.

**IMG_MAX <= ubatch.** `get_prev_tokens` (here and in upstream master) finds what precedes a micro-batch by position, but all tokens of an image
share one temporal position. If an image is split, the first tokens of the second part get the text before the image as their n-gram
history instead of image tokens. #33885 fixed this and was closed unmerged; it applies clean here. Images are decoded in their own call,
so one that fits the ubatch is never split: the served 1024 / ub 1024 was already safe. `serve.sh` now lowers `IMG_MAX` to the ubatch and says
so. Found by reading the code; the effect on output was not measured.

## 2026-12-23: other Apple-silicon engines, and a cheaper Q4_K / Q6_K prefill decode -- kernel gain 2.3%, below the 5% gate, not adopted

Read (READMEs, docs, PRs, kernel source where it mattered; nothing was run): oMLX, Splash 1.9.1 and its M1/M2 port
(paperniuk/splash), Synapse, turbospark, Zar-Manah's M4 engine, Kapitsa and ds4 since 12-08, MLX and mlx-lm PRs. vMLX by commit
titles only; mlx-vlm's PR list was not retrieved.
- **M1/M2 Splash port, #182 / #198: +8-10%, then +3% served prefill on an M1 Pro**, by using fewer registers so more threadgroups
  stay resident per core (3 -> 4 -> 5). Does not transfer: the pipeline thread limits here are already 832-1024 for `mul_mm` and
  896 for the 2-bit `mul_mm_id` (128 threads each, so 6-8 per core), and 1024 for the sparse attention kernel.
- **Splash #1233** (a block list per 4 query rows instead of a union over 8, +6-10% long prefill): our kernel's tile is one token's
  8 heads, so it never reads a union.
- **oMLX**: one-pass gather + dequant of 4-bit KV (we read KV in place), speculation work (closed here), 2 rows per simdgroup in
  the expert down launch (rows were swept 12-04).
- **Splash on a 16 GB M4** runs this model at 17-18 t/s with 14% of the experts resident. Synapse re-types layers and targets
  24 GB; the M4 engine streams Q4 on the CPU at ~15 t/s.

**Correction to 12-08** ("the quantized kernels cost little over F16"): that baseline was probably warm. Cool, mirrored order, 1024
tokens per call, TFLOPS F16 / Q8_0 / Q4_K / Q6_K: 3.10 / 2.82 / 2.53 / 2.45 at 12288 x 2048, 3.07 / 2.78 / 2.48 / 2.43 at 2048 x 4096.

So the decode cost was tried (`bench/kquant-mm-decode.diff`, against the 42-patch tree; `GGML_METAL_PREP=Q4K_MM_DECODE=<n>` /
`Q6K_MM_DECODE=<n>`). Idea from turbospark's wide loads (MIT, no code copied; 11-18% on its own expert kernel, M4 Max).
Gate set before measuring: 5% on the kernel alone. us per call, both runs of a mirrored order:

| Q4_K, 12288 x 2048 | us |
|---|---|
| served kernel | 20359-20426 |
| 16 codes in 2-byte / 4-byte loads / no int-to-float conversion | 20309-20350 |
| branch-free scale lookup | 20265 / 20323 |
| 16-byte block header in one load | 19944 / 19884 |
| the same + no int-to-float conversion (best) | 19923 / 19926 (**-2.3%**) |
| ablation: no scale lookup | 19197 / 19139 |
| ablation: no reads at all | 16501 / 16438 (F16: 16578-16603) |

Q6_K, 2048 x 4096: 7093 / 7063 -> 6934 / 6889 with the exact-half form (**-2.4%**); wide loads alone -0.8%.
- **Wide loads are worth nothing here**: Q4_K at 8192 x 256 did not move either. Presumably the compiler already merges the byte reads.
- Of the ~3.9 ms over F16, ~1.2 ms is the scale lookup; the rest is the reads and the affine arithmetic, which any exact version keeps.
- Estimated end to end: dense matmuls are 35-44% of prefill, so well under 1%. No model run was made.
- The variants are exact by construction (scale x code fits a float's 24 bits); GET_ROWS q4_K passes against the CPU for the last
  three, but outputs were not compared bit for bit, since none was adopted.
- Not measured: the same gap for the 2-bit routed experts.

## 2026-12-28: unsloth Dynamic v3.5 UD-IQ2_XXS -- further from Q8_0 on both texts and 496 MiB larger; staying on v3.1 (not adopted)

Unsloth re-uploaded most of the small quants as "Dynamic v3.5" (main, rev b068eecc; IQ2_XXS shard 1 sha256 ec9685f9...). **Our
trunk is Dynamic v3.1** (unsloth's v3.1 page: "Our Qwen4 GGUFs use Dynamic V3.1 as well"), from rev 85a51187, which `make-gguf.sh` pins.

What changed in the file (header diff + byte comparison with the served trunk):
- Same metadata, template, tensor names and shapes. The n-gram shard is unchanged.
- Types: `ffn_up_exps` IQ2_XXS -> IQ2_XS (24 layers) and IQ2_S -> IQ3_S (8 layers), +416 MiB; `hc_{attn,ffn}_up` Q4_K -> Q8_0, +80 MiB.
- Bytes: nearly every other quantized tensor differs at the same type, Q8_0 ones included (which take no imatrix), so it is more than
  a new imatrix. Identical: routers, norms, `ssm_out`, `indexer.*`, `ple_*`, `token_embd`. The repo's imatrix file is still the 12-04 one,
  so the new calibration cannot be reused.

KL vs the Q8_0 reference (`bench/ud35-kl.sh`, results/2026-12-28-ud35/; Q5_K head on the GPU, f16 KV, Q5_1 table, 6 x 2048, second
half scored; `old` = the HEAD=1 trunk rebuilt, sha fc461688...):

| arm | size vs served | wiki mean KL | wiki same top | code mean KL | code same top |
|---|---|---|---|---|---|
| v3.1 (served) | -- | **0.2053 ± 0.0051** | 81.9% | **0.1312 ± 0.0058** | 93.2% |
| v3.5 as published | +496 MiB | 0.2507 ± 0.0071 | 81.2% | 0.1741 ± 0.0080 | 92.6% |
| v3.5 bytes, our types (`ffn_up_exps`, `hc_*_up` from v3.1) | 0 | 0.2203 ± 0.0058 | 82.3% | 0.1491 ± 0.0067 | 92.9% |

- **Both v3.5 arms are worse than v3.1 in 12 of 12 chunks** (6 wiki, 6 code). The loss is in the tail: medians are close (wiki 0.0848 /
  0.0852 vs 0.0823) or lower (code 0.0010 / 0.0012 vs 0.0015), the 99th percentile is higher (code 3.47 / 2.83 vs 2.26).
- The same-size arm mixes two quantizations, so it says nothing about v3.5 on its own terms, only that the mix is no free gain.
- A fourth arm (v3.5 with our Q4_K `hc_*_up`, +416 MiB) was killed by the memory guard at level 3 during the wiki run; not repeated,
  since +0.4 GiB wired does not fit the served 64k + vision config (minimum level 4 with Chrome + Nori open).
- **Not tested**: unsloth's actual claims (agent benchmarks, 10-20% less reasoning), which compare v3.5 with other providers, not with
  v3.1, and have no IQ2_XXS row. No agent-session text was scored, no reika run made, speed not measured.
