# ANE prefill probes (2026-12-14)

Does the M2's Neural Engine help Qwen4 prefill? Results and verdict: FINDINGS.md, 2026-12-14 "ANE as a prefill
accelerator". Raw output: `bench/results/2026-12-14-ane/`.

- `anebench [N] [secs] [shape]`: conv1x1 (= matmul) at the model's dense shapes, fp16, via the private
  `_ANEInMemoryModel` API. Prints compile time, eval-only, +IOSurface copies, + ggml-ane's per-call fp32<->fp16
  conversion, and the error against an fp32 CPU reference. `shape` = index to run one shape only.
- `anemem [P]`: loads P distinct 12288x2048 fp16 programs and prints system wired/free after each.
- `anereload`: unload/load cycle cost and wired memory while unloaded.
- `coreml_w4.py fp16|int4|lut4 [P]` and `coreml_lutblock.py [P] [block]`: the same memory probe through public
  CoreML (coremltools 9.0) with compressed weight formats; prints which device CoreML's compute plan picks.

`./build.sh` (OUT= for the binaries). The CoreML scripts need a venv with `coremltools numpy`; they write
`.mlpackage` files to `$ANE_WORK` (default `/tmp/ane-w4`; ~0.3-0.4 GB per format).
Run on an idle machine (no server loaded); `anemem 8` wires ~0.5-0.7 GiB.

`ane_bridge.m` / `ane_bridge.h`: from github.com/arozanov/ggml-ane at fecc9c9 (MIT, `ane_bridge.LICENSE`), unmodified.
Private API: may break on any macOS update (measured on 26.5.1).
