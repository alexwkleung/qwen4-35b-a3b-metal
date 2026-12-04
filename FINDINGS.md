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
