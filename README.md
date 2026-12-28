![Qwen4-35B-A3B on a 16 GB M2 MacBook Air](assets/banner.webp)

# Qwen4-35B-A3B recipe for a 16 GB M2 MacBook Air

A reproducible recipe for running Qwen's **Qwen4-35B-A3B** on a base Apple M2 with 16 GB unified memory, through
llama.cpp, for agentic coding at up to 64k context. Qwen4-35B-A3B is a hybrid model: Gated DeltaNet layers plus
sparse attention, a 35B-total / 3B-active MoE, and a 20B n-gram table. Text by default; vision is optional
(`VISION=1`, see [Vision](#vision-optional)).

The goal is stability and quality at the lowest memory footprint, with as little departure from upstream as
possible.

As a concept, this is early proof that a model of this caliber can do real agent work at this compression on a
16 GB machine running at its limits. As of December 2026 it is the best model tested on this setup. It is not fast
enough for interactive use, but when time is not a concern it is one of the least frustrating models to work with.
In 28 real agent sessions in [reika](https://github.com/alexwkleung/reika) (1,759 turns, ~1.27M generated
tokens), its repetition and reasoning-spiral detectors never fired. Not perfect, but it works.

> [!IMPORTANT]
> **Before you start.** This recipe uses the whole machine: about 12–13 GiB of memory is wired, and the fanless
> chassis settles at ~20 t/s decode after a few minutes. A browser or other apps can stay open, but they can make
> the system swap, and that thrashing costs another quarter to a third of the speed. It suits long, unattended agent
> tasks more than quick back-and-forth. Decode is comfortable to read along with, but a long prompt is a wait: a cold
> 60k-token prompt takes ~4.6 minutes, and an agent harness that drops old tool results makes the model re-read tens
> of thousands of tokens, often a minute or two each time. Speed was pushed hard and the remaining gains are small
> ([`FINDINGS.md`](FINDINGS.md)); the limits here are the machine's memory and heat, not the engine.

- **Engine**: upstream llama.cpp pinned at [`BASE`](BASE) + 42 patches ([`patches/`](patches/)): a faster Q4_K
  mat-vec for the hyper-connection gates, a simdgroup-matrix kernel for the sparse attention's prefill, smaller
  attention scratch buffers, mid-prompt checkpoints for agent harnesses, and a two-stage output head (a Q2_K head
  shortlists 256 tokens, the original Q5_K head re-scores them on the CPU: same top-20 logits, faster decode)
- **Weights**: unsloth's UD-IQ2_XXS **unchanged except for storage**, in its **Dynamic v3.1** version (2026-12-04,
  pinned revision `85a51187`). Unsloth replaced that file with **Dynamic v3.5** on 2026-12-28; v3.5 measured further
  from Q8_0 here and is 496 MiB larger, so it is not used ([Quality](#quality)). The 41 MoE routers are stored as BF16
  instead of F32; their values are bit-identical, since every F32 value was already an exact BF16. The n-gram
  table is unsloth's separate Q5_1 file instead of the IQ4_NL one bundled with the quant. For the two-stage head
  the trunk carries a Q2_K re-quantization of the output head, and unsloth's Q5_K head ships byte-identical as its
  own file. All files are published at
  [`alexwkleung/Qwen4-35B-A3B-Metal-GGUF`](https://huggingface.co/alexwkleung/Qwen4-35B-A3B-Metal-GGUF); the table is
  a mirror of unsloth's, byte-identical
- **Harness**: real use, and the checkpoint measurements, ran through [reika](https://github.com/alexwkleung/reika), a
  coding agent built for small local models (the speed and KL benchmarks use llama.cpp's own tools). The checkpoint
  patches (0002, 0023, 0024) were tuned on its request pattern: one task message, older tool results dropped as the
  context fills, a temporary note at the end of the prompt, and subagents between turns. Other harnesses benefit to
  the extent they do the same; any OpenAI-compatible client works with the server.
- **Method**: how every change was measured and gated ([`FINDINGS.md`](FINDINGS.md)), including the ones that
  were rejected

This was ported out of a personal local LLM setup, so it is tuned to one machine (MacBook Air M2, 16 GB, fanless,
macOS 26). The kernels pass `test-backend-ops` against the CPU, but only Metal on a base M2 has been benchmarked.

## Results

### Speed

Against **plain llama.cpp today** (upstream at `BASE`, no patches, unsloth's file unmodified, the same Q5_1 table
and server flags), interleaved stock / recipe / recipe / stock on a freshly rebooted machine
([`bench/results/2026-12-06-stock-vs-recipe/`](bench/results/2026-12-06-stock-vs-recipe/)):

| | decode (tg128) | prefill (pp1024) | decode at 16k | prefill at 16k | cold 16k fill |
|---|---|---|---|---|---|
| stock llama.cpp + unsloth's file | 23.3–23.4 t/s | 227–235 t/s | 22.6–22.7 t/s | 187–191 t/s | 80 s |
| **this recipe** | **25.0–25.1 t/s (+7%)** | **246 t/s (+7%)** | **24.0–24.2 t/s (+6%)** | **208 t/s (+10%)** | **74 s** |

Upstream llama.cpp already runs this model well. The speed gains here are modest, and speed is not the main aim.
The recipe goes for the smallest footprint that stays stable through long agent sessions on a 16 GB fanless
machine, while staying as close to vanilla as possible. Unsloth's weights are unchanged except for how they're
stored. Every patch on by default must give exact or bit-identical output, or KL at the rounding floor. Changes that
cost quality for speed were rejected (the Q4_K head, lossy checkpoints, every speculative decoder). The speed
changes are in the next table. This comparison (2026-12-06, both arms at ub 512) predates the two-stage head (patch 0010), ub 1024, patch 0018 and
patches 0021-0022, whose gains come on top; the depth sweep below (2026-12-08) predates only patches 0021-0022. It was not re-run against stock.

Each change on its own, measured in interleaved A/B runs (FINDINGS.md):

| change | effect |
|---|---|
| patch 0005: Q4_K mat-vec split for single-block rows | **+6% decode** |
| routers stored BF16 (same values) | **+1.9% decode** |
| patch 0009: sparse attention prefill on simdgroup matrices | **+14% prefill at 32k depth**; a 60k fill 362 → 306 s |
| patch 0018: sparse attention stages K/V in 8 column passes | **+12.4% prefill at 16k** (ABBA); attention op 115 → 50 ms; bit-identical |
| patch 0021: cheaper 2-bit expert decode arithmetic | **+3.2% decode** cool, **+2.4%** hot; equal up to rounding |
| patch 0029: the same cheaper decode for the IQ3_XXS / IQ2_S experts, Q8_0 mat-vec uses every simdgroup on short rows | **+3.3% decode** cool, **+1.3%** hot; equal up to rounding |
| patch 0030: chunked DeltaNet prefill on simdgroup matrices (after MLX) | **+1.5% prefill** at a 16k fill; decode unchanged; equal up to rounding |
| patch 0031: Q4_K mat-vec without int → float conversion | **+1.8% decode hot** (sustained); cool unchanged; equal up to rounding |
| patch 0032: Q6_K mat-vec without int → float conversion | **+1.5% decode hot** (sustained); cool unchanged; equal up to rounding |
| patch 0022: sparse-attention block search in place, 2 tokens per tile | grows with context: prefill +1.2% at 24k before throttling, ~+4% hot at 50-57k; decode ~+3% at 60k (n = 2); bit-identical |
| ub 1024 instead of 512 | **+4.3% prefill** (ABBA), ~0.1–0.2 GiB |
| patch 0008: no f16 scratch reserved on the sparse path | GPU compute buffer at 64k 365 → 209 MiB, exact |
| patch 0010: two-stage output head (`HEAD=2`, the default) | **+6–7% decode** empty, **+2–4%** at 16k; prefill unchanged; ~0.17 GiB less wired; same top-20 logits |

By context depth, the served configuration (`./serve.sh`: 64k context, q4_0 KV, ub 1024, patches through 0018) on a
freshly rebooted machine, other apps closed. Each depth was run twice, depths going up and then back down, with
cooldowns between runs. Every pair agrees within ~2% ([`bench/results/2026-12-08-sweep/`](bench/results/2026-12-08-sweep/);
the 2026-12-06 sweep at ub 512 before patch 0018 is in [`bench/results/2026-12-06-sweep/`](bench/results/2026-12-06-sweep/)):

| context depth | decode (tg128) | prefill (pp1024 at that depth) | cold fill to that depth |
|---|---|---|---|
| 0 | **26.4–26.5 t/s** | **253 t/s** | — |
| 16k | 25.1 t/s | 241–242 t/s | 62–63 s |
| 32k | 24.4–24.5 t/s | 239–241 t/s | 126–130 s |
| 60k | 23.7 t/s | 223–226 t/s | 273–278 s |

Against the 2026-12-06 sweep: prefill +6% empty (ub 1024), **+16–19% at 16k-60k** (ub 1024 + patch 0018), a cold 60k
prompt 304–316 s -> 273–278 s; decode +3-4% (same build otherwise; within the spread of a fresh-boot run).

Decode loses only ~10% between an empty context and 60k: the sparse attention reads a bounded set of past
positions, and only 10 of the 40 layers have a KV cache at all.

### Quality

Mean KL divergence from unsloth's Q8_0, 6 × 2048 tokens, second half of each chunk scored, on wikitext-2 (prose)
and llama.cpp's own source (code). Lower is better
([`bench/results/2026-12-06-kl-weights/`](bench/results/2026-12-06-kl-weights/),
[`bench/results/2026-12-06-kl-table/`](bench/results/2026-12-06-kl-table/)):

| | wiki: mean KL | code: mean KL | same top token (wiki / code) |
|---|---|---|---|
| this recipe's trunk vs the Q8_0 trunk (same n-gram table on both sides) | 0.205 ± 0.005 | 0.131 ± 0.006 | 82.1% / 93.3% |
| n-gram table: unsloth's bundled IQ4_NL vs the Q5_1 used here | 0.0082 ± 0.0003 | 0.0043 ± 0.0002 | 96.2% / 98.7% |

- **The trunk is unsloth's**, so its KL is unsloth's 2-bit quantization error: the BF16 routers score the same as
  the original file (0.2048 vs 0.2049 wiki).
- **Unsloth's Dynamic v3.5 (2026-12-28) is not an upgrade at this size on these two texts**: 0.251 ± 0.007 wiki /
  0.174 ± 0.008 code against 0.205 / 0.131 for the v3.1 file used here, worse in 12 of 12 chunks, and 496 MiB larger.
  KL does not test what unsloth reports for v3.5 (agent benchmarks, reasoning length; IQ2_XXS is not in their tables).
  Details: [`FINDINGS.md`](FINDINGS.md), 2026-12-28.
- **The Q5_1 table removes a measurable error at no runtime cost.** The table is memory-mapped and read a few rows
  per token, so swapping it changed neither speed nor wired memory. It costs 3.6 GiB more disk.
- **The output head's precision is unsloth's Q5_K.** The two-stage head (patch 0010) uses a Q2_K copy only to pick
  256 candidates; the Q5_K head then scores those exactly. On 4,096 held-out tokens the Q2_K top 256 always held the
  Q5_K top 20, and greedy generations match the plain trunk token for token (top-20 logprobs within 2.3e-5,
  [`bench/results/2026-12-06-head-exact/`](bench/results/2026-12-06-head-exact/)). A guard (patch 0011, on by
  default) also re-scores any token outside the shortlist whose Q2_K logit comes within 3.5 of the 20th exact one,
  more than the Q2_K head's largest measured error near the cutoff (3.1), so the top 20 is exact by construction, at
  ~0.1 ms per token. Tokens further down keep approximate logits: exact for sampling with top_k up to 20 (the card's
  value), not for tools that read the whole distribution. Plainly re-typing the head to Q4_K, by contrast, was rejected: +4–6% decode for +0.008 /
  +0.003 KL and small slips in real agent use.
- **Also tried and not adopted** (all in FINDINGS.md): other re-types of the hyper-connection weights (a KL cost,
  or no gain), merging gate/up experts (no gain), three rewrites of the IQ expert kernels (none beat stock), kernel
  fusion (~0.7 µs saved per kernel, ~1% at best), and every speculative decoder: the model's own MTP head (a
  wash; Qwen's updated MTP weights −13% decode at the served settings, 42% acceptance at temp 1.0, +0.9 GiB), n-gram
  drafting (7–14% of tokens covered, no gain) and RadixArk's DFlash2 block drafter. With the taps fixed (unsloth PR
  #544, `bench/dflash-taps.diff`, not in the series) DFlash2 is +20% on copy-heavy output at 16k but a loss on new text at
  every draft length, and it does not fit at the served 64k (memory level 86 → 0, the Mac crashed). Verifying several
  tokens at once is the limit here: a 3-token DFlash pass costs ~2.6 plain steps, and new text never accepts enough.
  A fused MTP drafter (draft step inside the main graph, no second context) was costed before building: 74% acceptance
  on real agent turns, and ~+2–5% of total model time once prefill is counted, with the 16k MTP build already at
  13.2 GiB wired. Not built.
- **No looping observed in real use.** 28 agent sessions in the [reika](https://github.com/alexwkleung/reika)
  harness (2026-12-05 to 12-10; 1,759 turns, ~1.27M generated tokens) at the served settings: its repetition and
  reasoning-spiral detectors never fired. On the same harness they cut an expert-pruned Qwen3.6-35B-A3B 48 times in
  1,986 turns. This is one harness and one user's work, so it says the failure is rare here, not impossible.
- **KV cache q4_0** costs KL 0.0029 against f16 at 32k depth (q8_0: 0.0009), about 2% of the weights' own error,
  at the same decode speed.

### What to expect in real sessions

These come from different conditions. Keep them separate.

| regime | decode | prefill | how measured |
|---|---|---|---|
| cool machine, short context | **~26.5 t/s** | **~253 t/s** | fresh boot, llama-server, cooldowns between runs (2026-12-08) |
| cool machine, 60k context | ~23.7 t/s | ~225 t/s (a cold 60k prompt: ~4.6 min) | same sweep |
| **long agent session, sustained** | **~20 t/s, worst 16** | **≥ 160 t/s** | one ~1 h 20 min session of real use, not benchmarked (2026-12-04, before ub 1024 and patch 0018) |
| long session with the machine swapping (other apps open) | ~12–13 t/s at worst | ~120–130 t/s at worst | observed in real use, not benchmarked |

The gap between the first rows and the long-session row is mostly heat. The machine is fanless: a matmul held
under load loses ~25% within about two minutes and stays there, and an agent session never cools down between
turns. Depth costs comparatively little here (~10% from 0 to 60k). The last row is memory pressure: with other
apps open the system swaps and pages the model's working set, which costs another quarter to a third. Close heavy apps
(browsers, Electron apps) for long sessions. Use the bench numbers to compare builds, and the last two rows to
plan sessions.

## Quick start

```sh
./build.sh                 # llama.cpp at BASE + patches -> ./llama.cpp/build/bin (Metal, static)
./make-gguf.sh             # download the trunk, the Q5_K head and the Q5_1 table into ./gguf/, verify sha256
                           # (or: ./make-gguf.sh build -> rebuild them from unsloth's file; byte-identical)
./serve.sh                 # 64k ctx, q4_0 KV, checkpoints on; OpenAI API on 127.0.0.1:8080
```

The defaults are the model's own: reasoning on at the template's default effort (high), with the sampling from
Qwen's model card (temp 1.0, top_p 0.95, top_k 20). Options, if you want them: `EFFORT=low|xhigh` changes the
reasoning effort, and `THINK=0` turns reasoning off and switches to the card's non-thinking sampler. `HEAD=1`
(with `HEAD=1 ./make-gguf.sh`) serves the plain trunk, with the Q5_K head on the GPU, instead of the two-stage head.

Without `serve.sh`, pass `--ple <table>` to llama-server: the trunk's header names a second shard that is not
shipped, and `--ple` supplies the n-gram table in its place. For the two-stage head also set
`LLAMA_HEAD_EXACT=<Q5_K head file>`; without it the hq2k trunk runs on its Q2_K head alone, which is not exact.

Requirements:

| what | for | install |
|---|---|---|
| Apple Silicon Mac, 16 GB+ | running it | tested on a base M2 / 16 GB, macOS 26 |
| Xcode command-line tools (clang, git) | `build.sh` | `xcode-select --install` |
| cmake | `build.sh` | `brew install cmake` |
| `hf` CLI | `make-gguf.sh` | `pip install -U huggingface_hub` |
| Python 3 + numpy | `make-gguf.sh build` only | `pip install numpy` |
| ~26.5 GiB disk on the internal SSD (+0.84 GiB with `VISION=1`) | trunk 10.9 GiB + Q5_K head 0.3 GiB + table 14.3 GiB + build tree (`make-gguf.sh build`: ~37 GiB peak) | — |

### Vision (optional)

Qwen4-35B-A3B can see images. Vision is off by default; to turn it on:

```sh
VISION=1 ./make-gguf.sh    # also fetches Qwen4-35B-A3B-mmproj-F16.gguf (unsloth's mmproj-F16, unchanged, 858 MiB)
VISION=1 ./serve.sh        # images through the OpenAI API (image_url parts); same 64k defaults
```

The recipe build already supports the projector (`qwen3vl_merger`); no extra patch. The image encoder runs on the
CPU by default, so nothing extra is wired on Metal: its ~0.9 GiB is ordinary memory, and on a 16 GB machine at 64k
with a browser open it showed up as ~0.8 GiB more swap than text-only (lowest memory level 4 vs 5, peak wired
unchanged). An image costs ~9-14 s to encode at ~400 image tokens, and decode speed is unchanged. `MMPROJ_GPU=1`
puts the encoder on Metal (faster per image, ~0.9 GiB more wired; not measured). `IMG_MAX` caps the image tokens per
image (default 1024, never above the ubatch, so that an image is not split across micro-batches). Details in FINDINGS.md, 2026-12-19.

**Keep the model on the internal disk.** The n-gram table is read from disk during inference. On an external drive
formatted exFAT (served by a userspace file system on macOS), memory pressure stalls every reader of that volume.

## GPU memory limit

macOS caps how much memory the GPU may wire. On a 16 GB Mac the default is ~12.7 GB (`iogpu.wired_limit_mb` = 0).
Every measurement here was taken with it raised to **14 GiB** (14336 MB), which leaves ~2 GB for macOS. It is a
ceiling, not a reservation: nothing is held while no model is loaded.

The weights are ~10.3 GiB of what gets wired, so **context size barely moves the total**: the KV cache lives in 10
layers only. Wired delta when the model loads (2026-12-03, stock engine, machine already in swap):

| ctx (KV) | wired at load | memory level | verdict |
|---|---|---|---|
| 32k (f16) | 11.32 GiB | 5 | fine |
| **64k (q4_0)** | **11.19 GiB** | 7 | **default** (`./serve.sh`). Fresh boot, apps closed: 12.6–12.9 GiB system wired, level 8–12, no swap through 60k |
| 64k (q8_0) | 11.60 GiB | 5 | possible: `KVQ=q8_0 ./serve.sh` |
| 128k (q4_0) | 11.90 GiB | 6 | possible: `./serve.sh 131072`; a cold 128k prompt would take ~11–12 min (extrapolated) |
| 128k (q8_0) | 12.76 GiB | 2 | not recommended |

The two-stage head (the default) wires ~0.17 GiB less than these figures: its Q5_K head is read from an ordinary
memory-mapped file instead of sitting on the GPU. Because the weights dominate, closing heavy apps (browsers, Electron apps) matters more than the context setting.
Single-digit memory levels (`sysctl kern.memorystatus_level`) are expected while it runs, and other apps will page.

```sh
# one session (resets at reboot)
sudo sysctl iogpu.wired_limit_mb=14336
sudo sysctl iogpu.wired_limit_mb=0          # back to the default

# every boot: install the LaunchDaemon in extras/
sudo cp extras/com.local.iogpu-wired-limit.plist /Library/LaunchDaemons/
sudo chown root:wheel /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo chmod 644 /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sysctl iogpu.wired_limit_mb                 # -> 14336

# remove it
sudo launchctl bootout system /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
sudo rm /Library/LaunchDaemons/com.local.iogpu-wired-limit.plist
```

When it is too tight, the failure is a beachballed machine (memory pressure), not a clean error.

## Layout

| path | what |
|---|---|
| `BASE` | upstream llama.cpp commit the patches apply to |
| `patches/` | `git am` series; see the table below |
| `build.sh` | fetch BASE (shallow), apply the series, build |
| `make-gguf.sh` | download the trunk, the Q5_K head and the n-gram table, or rebuild them from unsloth's file (`HEAD=1`: the plain trunk; `VISION=1`: also the vision projector) |
| `serve.sh` | llama-server with the settings used in practice |
| `extras/com.local.iogpu-wired-limit.plist` | LaunchDaemon that raises the GPU wired limit to 14 GiB at boot |
| `tools/retype-float.py` | casts matching F32 tensors to BF16 or F16; used for the routers |
| `tools/route-dump/` | `head-requant` (re-quantizes the output head; built by `build.sh`), `route-dump` (per-token expert routing and final hidden states), and the offline simulations behind the two-stage head and the rejected hot/cold expert split |
| `tools/head-files.py`, `data/head-imatrix-public.f32` | write the two-stage head's files; the Q2_K head's importance weights, from wikitext-2 + llama.cpp source hidden states |
| `tools/extract.py`, `tools/splice.py` | re-type a few tensors and splice them into a file, everything else byte-identical (the re-type experiments) |
| `tools/opstable.py` | time and achieved bandwidth per op shape from `test-backend-ops perf` output |
| `tools/routing.py` | per-layer expert routing coverage from an imatrix |
| `tools/mask-dump` | dumps the sparse-attention mask to measure tile density |
| `bench/` | every measurement script; results in `bench/results/`. Scripts dated before 2026-12-06 load the trunk with unsloth's bundled IQ4_NL table (`UD-IQ2_XXS/…-00002-of-00002.gguf`), because `llama-bench` cannot pass `--ple`: download that shard next to the trunk to re-run them |

### Patch series

| # | what | effect |
|---|---|---|
| 0001 | `GGML_METAL_PROFILE=1`: per-op GPU profiler | off unless set |
| 0002 | `LLAMA_CKPT_ALL_MSGS=1`: server checkpoints at tool/assistant message starts | fewer re-prefilled tokens when a harness drops old tool results (−7.5% / −11.6% on two other hybrid models; not measured on this one) |
| 0003 | `Q4_PERF=1` perf cases at this model's decode shapes (test-backend-ops) | tests only |
| 0004 | `PPL_SCORE_LAST=N` in llama-perplexity: score only the last N tokens of each chunk | tools only; keeps long-context KL runs in memory |
| 0005 | Q4_K mat-vec split for single-block rows (k = 256) | +6% decode; `GGML_METAL_Q4K_NOSPLIT=1` reverts |
| 0006 | `GGML_METAL_PREP`: experiment hook for the IQ mat-vec launch shape | inert unless set |
| 0007 | `Q4_PERF` adds F32 and router shapes | tests only |
| 0008 | the sparse attention path reserves no f16 KV, pad, or split-KV scratch | −156 MiB GPU compute buffer at 64k, exact |
| 0009 | sparse attention prefill on simdgroup matrices (`GGML_METAL_FA_SPARSE_MMA`, on by default; `=0` reverts) | +14–16% prefill at depth; decode unchanged |
| 0010 | two-stage output head: `LLAMA_HEAD_EXACT` re-scores the top `LLAMA_HEAD_N` (256) logits with an mmapped exact head; `LLAMA_HEAD_CACHE` rows (16384) kept in RAM | +6–7% decode, same top-20 logits; inert unless set |
| 0011 | two-stage head guard: `LLAMA_HEAD_GUARD=<margin>` re-scores outside tokens that could still reach the exact top `LLAMA_HEAD_GUARD_K` (20); logs catches | exact top 20 by construction; ~0.1 ms/token, unmeasurable end to end |
| 0012 | speculative: size `n_rs_seq` for the ngram types (they ran with 0 on a recurrent arch, so every rejection discarded the verify pass) | only matters with `--spec-type ngram-*`; greedy output byte-identical to base, no wired-memory change at n_max 4 |
| 0013 | two-stage head: the shortlist search ranks NaN logits as -inf instead of retrying forever (a NaN fails every threshold; seen under `GGML_METAL_PROFILE`) | robustness only; no effect on finite logits |
| 0014 | `LLAMA_HEAD_RESIDENT=1`: the two-stage exact head is read into anonymous memory instead of mmapped (row cache off) | long-session replay: re-score 2.7 -> 0.89 ms/row, 0 major faults; ~0.35 GiB more resident |
| 0015 | `LLAMA_CKPT_SPREAD=1`: when the context-checkpoint list is full, evict the most crowded checkpoint, not the oldest | **not served**: -36% prompt tokens on a replay without trailing notes, but in real agent sessions it evicted the checkpoint at the harness's temporary note (note turns re-read ~9.7k tokens instead of ~620) |
| 0016 | made 0015 the default | reverted by 0023 |
| 0017 | upstream backport a420321 (#34108): Metal rejects NORM fusion when an intermediate is reused | correctness guard; our graphs never hit it (greedy tokens and top-5 logprobs bit-identical) |
| 0018 | sparse FA (patch 0009's kernel) stages K/V in 8 column passes: threadgroup memory 25.7 -> 7.5 KB, so several threadgroups share a core and gathers overlap matmuls | **+12.4% prefill** at 16k (ABBA x3); attention op 115 -> 50 ms; output bit-identical; `GGML_METAL_FA_SPARSE_VS=1` reverts |
| 0019 | DFlash2 drafter fixes: converter `set_vocab` MRO; two-stage head applied to the target context only (a drafter context asserted) | enables `--spec-type draft-dflash2`; no change without a drafter. DFlash2 itself measured a loss here (FINDINGS) |
| 0020 | `LLAMA_CKPT_TYPE=q8_0\|f16\|bf16`: context checkpoints store the recurrent state re-encoded (63.1 -> 19.0 / 33.1 MiB) | **not served**: every restore perturbed, next-token KL 7.2e-3 / 1.0e-2 vs a 3.6e-3 floor that is 0 on 9 of 10 points; unset = f32, byte-identical |
| 0021 | IQ2_XXS / IQ2_XS mat-vec: signs by multiply and subnormal halves instead of byte + sign tables (after Kapitsa) | **+3.2% decode** cool, **+2.4%** hot; same weight values, KL at the rounding floor; `GGML_METAL_PREP=IQ2XXS_TABLE_DECODE=1` reverts |
| 0022 | QSA block search reads pooled keys from the KV cache in place (`ggml_lightning_indexer_rows`) and packs 2 tokens per matrix tile | search op -47% in prefill, -40% in decode at 60k; small end to end, grows with context; bit-identical; `LLAMA_QSA_GATHER=1` restores the copy (not the old tile) |
| 0023 | `LLAMA_CKPT_PIN=1` (on in `serve.sh`): keeps the checkpoint where the first assistant message starts and the one where the last shed ended; `LLAMA_CKPT_SPREAD` back to 0 by default | replay with 3 sheds and 30 trailing-note turns: tokens re-read at sheds -18%, all prompt tokens -9%, note turns unchanged |
| 0024 | `LLAMA_SLOT_SWAP=<dir>` (on in `serve.sh`): a conversation of 8k+ tokens is written to the SSD before an unrelated request (a subagent) replaces it, and read back when it continues | return to a 44k conversation after 3 subagents: **265 -> 10 s**, logprobs bit-identical to an uninterrupted run; up to ~3.5 GB of temporary files; `SLOT_SWAP=0` = off |
| 0025 | from unsloth's fork (e67b7909d, not upstream yet): the Metal Q4_K dequant computes the high-nibble scale `d/16` in float, not half (a small `d` rounded in half's subnormal range). Affects prefill matmuls and GET_ROWS, not decode's mat-vec | correctness: unsloth's small-scale GET_ROWS test fails without it (error 0.145). KL vs the Q8_0 reference unchanged (wiki 0.2073 -> 0.2079, code 0.1317 -> 0.1320, ± 0.005); new vs old directly 0.0042 (above the 0.0016–0.0031 summation-order controls, not a quality change): the bug touched 82% of Q4_K super-blocks, but by 0.16% of the scale on average; prefill speed unchanged |
| 0026 | upstream backport b40e0def7 (#33777): a slot aborted by a failed decode drops its cached prompt | correctness: the failed batch may not have reached memory, so neither the next request nor slot swap (0024) reuses a prompt that no longer matches it |
| 0027 | upstream PR #33645 (open): an 8-lane Gated DeltaNet prefill kernel, 4 state rows per SIMD group, for 128-wide rows on chunks of 128+ tokens. Upstream enables it on Apple10 (M5) only | inert on an M2 by itself; 0028 enables it |
| 0028 | the 0027 kernel on every Apple family (`GGML_METAL_GDN_LANES8=0` = the old 32-lane kernel) | **+1.7% prefill** at a 16k fill (ABBA x2, 264.9–266.8 vs 260.9–262.2 t/s); decode unchanged; 92/92 GATED_DELTA_NET tests vs CPU; KL vs the old kernel 0.0034 (determinism control 0), KL vs Q8_0 unchanged (wiki 0.2088, code 0.1322) |
| 0029 | the 0021 decode ported to IQ3_XXS (8 `ffn_down_exps`) and IQ2_S (24 expert tensors); Q8_0 mat-vec `nsg` capped by row length (a k = 512 row used 2 of 4 simdgroups: `ffn_down_shexp`, `output_hc_up`). `GGML_METAL_PREP=IQ_KD2_TABLE_DECODE=1,Q8_0_NSG_CLAMP=0` = the old kernels | **+3.3% decode** cool (fresh A/B, 6 runs per arm, 35.91 → 34.73 ms/token), **+1.3%** hot (44.71 vs 45.32, every pair); op time IQ3_XXS -18..-30%, IQ2_S -5..-28%, Q8_0 k=512 -28%; KL vs the old kernels 0.000012 wiki / 0.000004 code, far under the rounding control (0.0032 / 0.0011); all MUL_MAT / MUL_MAT_ID tests pass |
| 0030 | MLX's chunked Gated DeltaNet kernel (ml-explore/mlx PR #4020): 8 tokens per step on 8x8 simdgroup matrices in WY form, replacing the 0027-0028 8-lane kernel on the same shapes. `GGML_METAL_GDN_CHUNK8=0` = the 8-lane kernel | **+1.5% prefill** (16k fill, 271.6-272.4 vs 268.0 t/s, 3 per arm); op 5.57 → 3.81 ms per 1024-token call; decode unchanged; 92/92 GATED_DELTA_NET tests; KL vs the 8-lane kernel 0.0036 wiki / 0.0012 code (control 0), vs Q8_0 tied (0.2076 / 0.1319) |
| 0031 | the 0021 subnormal-half decode on the dense Q4_K mat-vec (`attn_qkv_gate`, `hc_ffn_up`): one 32-bit AND unpacks two nibbles, no int → float per weight. `GGML_METAL_PREP=Q4K_INT_DECODE=1` = the old kernel | **+1.8% decode hot**: -0.78 ms/token of ~44.5, faster in 21 of 24 hot pairs over two runs (one on a fresh boot); cool unchanged (bandwidth-bound there); KL vs the old kernel 0.0032 wiki / 0.0011 code = the rounding control; all MUL_MAT / MUL_MAT_ID tests pass |
| 0032 | the same idea for the dense Q6_K mat-vec (`ssm_out`, `attn_q`, `attn_output`): a lane's four 6-bit fields assembled with 32-bit ops, each turned into the exact (v - 32) as the half (1024 + v) - 1056, no int → float per weight. `GGML_METAL_PREP=Q6K_DECODE=0` = the old kernel (`=1`: subnormal variant, equally fast, slightly above the rounding floor); `N_R0_Q6_K` / `N_SG_Q6_K` tunable the same way | **+1.5% decode hot**: -0.66 ms/token of ~44, faster in 19 of 24 hot pairs over two runs (11 of 12 on a fresh boot, the 12th a tie); op mix hot Q6_K 6.36 → 5.18 ms/token; cool unchanged (bandwidth-bound there); KL vs the old kernel 0.0034 wiki / 0.0012 code = the rounding control; all MUL_MAT / MUL_MAT_ID tests pass |
| 0033 | `LLAMA_CKPT_DIR=<dir>`: context checkpoint states live in unlinked mapped files instead of anonymous memory, so under pressure they are written to their file and dropped rather than compressed or swapped | server footprint 1294 -> 797 MB with 8 checkpoints; restores bit-identical (6/6 points, also after forced eviction); ~40 ms more per checkpoint created; inert unless set |
| 0034 | Slot swap (0024) fix: a request counts as the same conversation only if it shares the text up to the first assistant message. A reika subagent shares the main session's system prompt and tool list (thousands of tokens), so under the old 1,024-token rule the main conversation was never saved: a real session re-read 44.6k tokens (287 s) after a subagent run. No switch. |
| 0035 | Slot swap: minimum conversation size 8,192 -> 2,000 tokens (a save costs ~0.4 s, re-reading 2,000 tokens ~10 s), and when the 4 files are full the shortest saved conversation is dropped first instead of the oldest. Test: a 12.7k conversation survives 5 short ones. No switch. |
| 0036 | Logging only: a context checkpoint restore prints at the default level with its time (`restored context checkpoint (...) in N ms`), and a restore from token 0 prints as a warning (`forcing full prompt re-processing`). Both were trace-only. |
| 0037 | Profiling only: `GGML_METAL_PROFILE` advances past a fusion by its non-empty nodes. Before, a fusion spanning views (`MOE_REDUCE`) left it inside the fusion and it re-ran the expert-sum ADD chain, a phantom ~0.8% "ADD x7" in every earlier profile. Serving unchanged. |
| 0038 | DeltaNet conv without the concat (`ggml_ssm_conv_split`: Metal kernel over channels, state store from x; ubatches of 3+ tokens) and the attention gate without its copy. Exact (logprobs identical). `LLAMA_QWEN4_CONV_SPLIT=0` / `LLAMA_QWEN4_GATE_CONT=1` revert | **+0.6-0.7% prefill hot** (7 of 8 pairs); GPU time per 16k ubatch -2.6% (serialized profile); 48 new test-backend-ops cases |
| 0039 | upstream backport b8d32bd4f (#34985): Metal buffer ranges that only touch no longer count as overlapping, so fewer barriers. No switch | exact; no measurable prefill change here (4 of 8 hot pairs; the PR reports +1.5% on an M3 Ultra) |
| 0040 | upstream PR #35013 (open): the single-token DeltaNet conv packs up to 32 channels per threadgroup instead of 1. No switch | op 17.5 -> 1.9 us at 8192 channels; **about +1% decode hot** (0039 + 0040 together: 7 of 8 pairs, median -0.38 ms/token); output identical |
| 0041 | unsloth's PR #725 (open; server part only): a token sampled from NaN logits ends the request with an error and clears the slot and its checkpoints. `LLAMA_SERVER_NONFINITE_GUARD=0` turns it off | safety only: without it a NaN state is reused by later requests and written by slot swap (0024). Never seen here in real use |
| 0042 | Slot swap (0024) fix: it skipped itself when a vision projector was loaded, for text-only conversations too, so an image request made the main conversation re-read from the start. No switch | `VISION=1`: a ~6k-token chat comes back in ~0.3-0.4 s instead of being read again; logprobs identical to an uninterrupted run, with images too |

Each effect is measured against the build before that patch.

## Support

If this is useful to you, you can [buy me a coffee on Ko-fi](https://ko-fi.com/U6U21EB7NZ). It goes toward local
hardware for quantizing and testing larger models. I also build [Reika](https://github.com/alexwkleung/reika), a
coding agent designed for small local models.

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/U6U21EB7NZ)

## Credits and licenses

- Model: Qwen (Alibaba Cloud), Qwen4-35B-A3B (Apache-2.0).
- Quantization: unsloth (`unsloth/Qwen4-35B-A3B-GGUF`: the Dynamic v3.1 UD-IQ2_XXS trunk, the Q5_1 n-gram table and
  the F16 vision projector).
- Engine: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT; its license is in `patches/LICENSE-llama.cpp`).
- This repository (scripts, docs, and the changes in `patches/`) is MIT, see [`LICENSE`](LICENSE). The patches
  are modifications of llama.cpp, so llama.cpp's own notice in `patches/LICENSE-llama.cpp` applies to them too.
  Patches 0017 and 0026 are upstream llama.cpp commits (backports), 0027 is upstream PR #33645 (not merged yet), and 0025 is from
  [unsloth's llama.cpp fork](https://github.com/unslothai/llama.cpp);
  their authors are in each patch's `From:` line, and llama.cpp's MIT license covers them.
  Patches 0021, 0029, 0031 and 0032 adapt code from [Kapitsa](https://github.com/nace-ai/kapitsa) (Apache-2.0, Copyright 2026 Nace AI;
  `patches/LICENSE-kapitsa`), and that code stays under Apache-2.0.
  Patch 0030 adapts code from [MLX](https://github.com/ml-explore/mlx) (MIT, Copyright 2023 Apple Inc.; `patches/LICENSE-mlx`).
  The model weights are not in this repo; they keep Apache-2.0.
