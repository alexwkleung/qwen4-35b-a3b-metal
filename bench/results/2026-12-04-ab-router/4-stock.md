ggml_metal_has_tensor: tensor API disabled for pre-M5 and pre-A19 devices
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 0.007 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 0.071 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 0.052 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 0.118 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 0.116 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 0.027 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 0.084 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 0.025 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.006 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 0.024 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 0.009 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 0.109 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 0.114 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 0.037 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 0.056 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 0.082 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.095 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 0.050 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 0.083 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.118 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 0.032 sec
ggml_metal_library_compile_all: compiled 'norm' library in 0.114 sec
ggml_metal_library_compile_all: compiled 'unary' library in 0.112 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 0.050 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 0.111 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.111 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 0.049 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 0.075 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 0.075 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 0.113 sec
ggml_metal_library_compile_all: compiled 'rope' library in 0.052 sec
ggml_metal_library_compile_all: compiled 'conv' library in 0.051 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 0.112 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 0.031 sec
ggml_metal_library_compile_all: compiled 'pool' library in 0.111 sec
ggml_metal_library_compile_all: compiled 'misc' library in 0.030 sec
ggml_metal_library_compile_all: loaded 37 libraries from embedded data in 0.124 sec (max single = 0.118 sec)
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
| model                          |       size |     params | backend    | threads |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | MTL,BLAS   |       4 |   1 |           pp512 |        220.69 ± 5.10 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | MTL,BLAS   |       4 |   1 |            tg64 |         25.64 ± 0.10 |

build: cdff4d0 (306)
