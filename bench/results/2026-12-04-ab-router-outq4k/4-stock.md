ggml_metal_has_tensor: tensor API disabled for pre-M5 and pre-A19 devices
ggml_metal_library_init: using embedded metal library
ggml_metal_library_compile_all: compiled 'fa_aux' library in 0.012 sec
ggml_metal_library_compile_all: compiled 'fa_f16' library in 0.068 sec
ggml_metal_library_compile_all: compiled 'fa_f32' library in 0.097 sec
ggml_metal_library_compile_all: compiled 'fa_q4_0' library in 0.123 sec
ggml_metal_library_compile_all: compiled 'fa_q4_1' library in 0.058 sec
ggml_metal_library_compile_all: compiled 'fa_q5_0' library in 0.090 sec
ggml_metal_library_compile_all: compiled 'fa_q5_1' library in 0.098 sec
ggml_metal_library_compile_all: compiled 'fa_q8_0' library in 0.084 sec
ggml_metal_library_compile_all: compiled 'fa_tensor' library in 0.010 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f16' library in 0.121 sec
ggml_metal_library_compile_all: compiled 'fa_vec_f32' library in 0.054 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_0' library in 0.044 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q4_1' library in 0.082 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_0' library in 0.103 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q5_1' library in 0.052 sec
ggml_metal_library_compile_all: compiled 'fa_vec_q8_0' library in 0.095 sec
ggml_metal_library_compile_all: compiled 'mul_mv' library in 0.025 sec
ggml_metal_library_compile_all: compiled 'mul_mv_mma' library in 0.036 sec
ggml_metal_library_compile_all: compiled 'mul_mm' library in 0.114 sec
ggml_metal_library_compile_all: compiled 'mul_mm_tensor' library in 0.090 sec
ggml_metal_library_compile_all: compiled 'quantize' library in 0.088 sec
ggml_metal_library_compile_all: compiled 'softmax' library in 0.055 sec
ggml_metal_library_compile_all: compiled 'norm' library in 0.056 sec
ggml_metal_library_compile_all: compiled 'unary' library in 0.070 sec
ggml_metal_library_compile_all: compiled 'binbcast' library in 0.010 sec
ggml_metal_library_compile_all: compiled 'reduce' library in 0.008 sec
ggml_metal_library_compile_all: compiled 'tri' library in 0.008 sec
ggml_metal_library_compile_all: compiled 'ssm' library in 0.068 sec
ggml_metal_library_compile_all: compiled 'wkv' library in 0.008 sec
ggml_metal_library_compile_all: compiled 'gated_delta_net' library in 0.050 sec
ggml_metal_library_compile_all: compiled 'solve_tri' library in 0.048 sec
ggml_metal_library_compile_all: compiled 'rope' library in 0.006 sec
ggml_metal_library_compile_all: compiled 'conv' library in 0.081 sec
ggml_metal_library_compile_all: compiled 'upscale' library in 0.074 sec
ggml_metal_library_compile_all: compiled 'argsort' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'pool' library in 0.017 sec
ggml_metal_library_compile_all: compiled 'misc' library in 0.046 sec
ggml_metal_library_compile_all: loaded 37 libraries from embedded data in 0.123 sec (max single = 0.123 sec)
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
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | MTL,BLAS   |       4 |   1 |           pp512 |        225.38 ± 7.92 |
| qwen4exp 35B.A3B IQ2_XXS - 2.0625 bpw |  21.78 GiB |    56.38 B | MTL,BLAS   |       4 |   1 |            tg64 |         25.73 ± 0.09 |

build: cdff4d0 (306)
