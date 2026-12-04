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
