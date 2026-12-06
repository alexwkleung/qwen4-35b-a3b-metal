# Qwen4-35B-A3B recipe for a 16 GB M2 MacBook Air

A reproducible recipe for running Qwen's **Qwen4-35B-A3B** (hybrid Gated DeltaNet + sparse-attention MoE,
35B total / 3B active, plus a 20B n-gram table) on a base Apple M2 with 16 GB unified memory, through
llama.cpp, for agentic coding at 32k-128k context. Text only.

Same shape as [`inkling-2-mini-metal`](https://github.com/alexwkleung/inkling-2-mini-metal): upstream llama.cpp
pinned at [`BASE`](BASE) + [`patches/`](patches/), weights as close to the publisher's as possible, and every
change measured and gated in [`FINDINGS.md`](FINDINGS.md).

**Status (2026-12-04): daily-driver candidate.** Nine patches on BASE; unsloth's UD-IQ2_XXS with the 41 MoE
routers stored BF16 (bit-identical). The n-gram table is unsloth's separate Q5_1 file (loaded with `--ple`) instead
of the bundled IQ4_NL one: KL 0.0082 wiki / 0.0043 code closer, at no speed or memory cost. Served at 64k context with q4_0 KV. The sparse-attention prefill kernel
(patch 0009) is ON by default; `GGML_METAL_FA_SPARSE_MMA=0` reverts to the vec kernel. A long reika session ran
stable (prefill >= 160 t/s, decode ~20 falling to a worst of 16 t/s at depth).

## Principles

- **Vanilla weights first.** All 256 experts, unsloth's published imatrix, no pruning. Re-types are allowed
  only where they cost about one error bar of KL or less.
- **The n-gram table lives on the SSD.** It is read lazily, a few rows per token, so it needs internal disk,
  not wired memory.
- **Judge quality by KL against Q8_0, and speed by interleaved runs on a cool machine.**

## Build

```bash
./build.sh   # llama.cpp at BASE + patches/*.patch -> ./llama.cpp/build/bin
```

## Results so far

| | decode (tg64) | prefill (pp512) | wired at 32k (f16 KV) |
|---|---|---|---|
| stock llama.cpp + unsloth UD-IQ2_XXS | 23.5 t/s | 213 t/s | ~11.3 GiB |

Current build, fresh boot (2026-12-04, q4_0 KV, ABBA):

| | decode (tg64 @ d0) | prefill (pp1024 @ d32768) | 60k-token fill | wired at 64k |
|---|---|---|---|---|
| BASE + patches, BF16 routers | 25.5-26.0 t/s | 173-177 t/s (vec kernel: 147-162) | 306 s (vec: 362) | 12.6 GiB |
| same, output head Q4_K (`-oq4k`, rejected 2026-12-06) | 26.9-27.0 t/s | -- | -- | -- |

MTP (the model's own head) measured a wash and is not enabled; see FINDINGS.md.

See [`bench/results/`](bench/results/).
