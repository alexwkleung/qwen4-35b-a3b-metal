# Qwen4-35B-A3B recipe for a 16 GB M2 MacBook Air

A reproducible recipe for running Qwen's **Qwen4-35B-A3B** (hybrid Gated DeltaNet + sparse-attention MoE,
35B total / 3B active, plus a 20B n-gram table) on a base Apple M2 with 16 GB unified memory, through
llama.cpp, for agentic coding at 32k-128k context. Text only.

Same shape as [`inkling-2-mini-metal`](https://github.com/alexwkleung/inkling-2-mini-metal): upstream llama.cpp
pinned at [`BASE`](BASE) + [`patches/`](patches/), weights as close to the publisher's as possible, and every
change measured and gated in [`FINDINGS.md`](FINDINGS.md).

**Status: day 1 (2026-12-03).** Stock engine, unsloth's UD-IQ2_XXS. No patches yet.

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

See [`bench/results/`](bench/results/).
