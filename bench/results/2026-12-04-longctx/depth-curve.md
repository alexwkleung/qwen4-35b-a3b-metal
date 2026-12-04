ggml_metal_has_tensor: tensor API disabled for pre-M5 and pre-A19 devices
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 0.013 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 0.071 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 0.046 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 0.032 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 0.029 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 0.061 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 0.044 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 0.109 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.054 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 0.078 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 0.121 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 0.060 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 0.092 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 0.108 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 0.103 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 0.054 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 0.026 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.120 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 0.043 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 0.048 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.048 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 0.014 sec
ggml_metal_library_compile_all: compiled 'norm' library in 0.030 sec
ggml_metal_library_compile_all: compiled 'unary' library in 0.010 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 0.011 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.009 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 0.011 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 0.014 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 0.041 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 0.020 sec
ggml_metal_library_compile_all: compiled 'rope' library in 0.020 sec
ggml_metal_library_compile_all: compiled 'conv' library in 0.073 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 0.071 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 0.019 sec
ggml_metal_library_compile_all: compiled 'pool' library in 0.100 sec
ggml_metal_library_compile_all: compiled 'misc' library in 0.072 sec
ggml_metal_library_compile_all: loaded 37 libraries from embedded data in 0.121 sec (max single = 0.121 sec)
ggml_metal_rsets_init: creating a residency set collection (keep_alive = 180 s)
ggml_metal_device_init: GPU name:   MTL0 (Apple M2)
ggml_metal_device_init: GPU family: MTLGPUFamilyApple8  (1008)
ggml_metal_device_init: GPU family: MTLGPUFamilyMetal4  (5002)
ggml_metal_device_init: simdgroup reduction   = true
ggml_metal_device_init: simdgroup matrix mul. = true
ggml_metal_device_init: has unified memory    = true
ggml_metal_device_init: has bfloat            = true
ggml_metal_device_init: has tensor            = false
ggml_metal_device_init: use residency sets    = true
ggml_metal_device_init: use shared buffers    = true
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 15032.39 MB
| model                          |       size |     params | backend    | threads | type_k | type_v |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | -----: | -----: | --: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |           pp512 |        220.22 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |            tg32 |         25.19 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |   pp512 @ d8192 |        176.59 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |    tg32 @ d8192 |         23.49 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |  pp512 @ d16384 |        149.39 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |   tg32 @ d16384 |         23.33 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |  pp512 @ d32768 |        148.48 ± 0.00 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.74 GiB |    56.38 B | MTL,BLAS   |       4 |   q4_0 |   q4_0 |   1 |   tg32 @ d32768 |         21.67 ± 0.00 |

build: cdff4d0 (306)
