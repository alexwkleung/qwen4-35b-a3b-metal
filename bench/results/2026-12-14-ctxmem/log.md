# ctxmem 2026-12-14 11:11:40 uptime: 11:11  up 2 mins, 16 users, load averages: 69.56 30.58 12.23
## c65536-ub1024
- wired before 1.52 -> after load 12.44 (delta 10.92) GiB; level 90 -> 12; prefill 2048 tok 251 t/s, wired peak 12.65, level min 10
    0.19.871.995 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 65536, kv_unified = 'false'
    0.25.759.467 I slot   operator(): id  0 | task 0 | checkpoint pins: task -1, shed -1 (shared prefix 0 of 0 cached)
## c98304-ub1024
- wired before 1.35 -> after load 12.71 (delta 11.36) GiB; level 84 -> 10; prefill 2048 tok 252 t/s, wired peak 12.95, level min 8
    0.02.256.725 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 98304, kv_unified = 'false'
    0.08.194.407 I slot   operator(): id  0 | task 0 | checkpoint pins: task -1, shed -1 (shared prefix 0 of 0 cached)
## c131072-ub1024
- wired before 1.39 -> after load 13.06 (delta 11.67) GiB; level 84 -> 8; prefill 2048 tok 254 t/s, wired peak 13.31, level min 5
    0.02.278.869 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 131072, kv_unified = 'false'
    0.08.243.937 I slot   operator(): id  0 | task 0 | checkpoint pins: task -1, shed -1 (shared prefix 0 of 0 cached)
## c65536-ub512
- wired before 1.35 -> after load 12.18 (delta 10.83) GiB; level 84 -> 14; prefill 2048 tok 259 t/s, wired peak 12.39, level min 12
    0.02.142.671 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 65536, kv_unified = 'false'
    0.08.220.405 I slot   operator(): id  0 | task 0 | checkpoint pins: task -1, shed -1 (shared prefix 0 of 0 cached)
## c131072-ub512
- wired before 1.32 -> after load 12.76 (delta 11.44) GiB; level 84 -> 9; prefill 2048 tok 262 t/s, wired peak 13.02, level min 7
    0.01.697.053 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 131072, kv_unified = 'false'
    0.07.229.158 I slot   operator(): id  0 | task 0 | checkpoint pins: task -1, shed -1 (shared prefix 0 of 0 cached)
DONE
# ctxmem 65536:1024 131072:1024 65536:512 131072:512 LV=4 2026-12-14 11:15:41 uptime: 11:15  up 6 mins, 16 users, load averages: 3.00 14.81 9.74
## c65536-ub1024
- wired before 1.38 -> after load 12.34 (delta 10.96) GiB; level 84 -> 12; prefill 2048 tok 280 t/s, wired peak 12.55, level min 10
    0.00.066.280 I cmn  common_param:   - MTL0    : Apple M2 (14336 MiB, 14335 MiB free)
    0.00.066.281 I cmn  common_param:   - BLAS    : Accelerate (0 MiB, 0 MiB free)
    0.00.066.287 I cmn  common_param:   - CPU     : Apple M2 (16384 MiB, 16384 MiB free)
    0.00.230.230 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
    0.00.243.793 I common_params_fit_impl: projected to use 11268 MiB of device memory vs. 14335 MiB of free device memory
    0.00.243.796 I common_params_fit_impl: will leave 3067 >= 1024 MiB of free device memory, no changes needed
    0.00.287.116 I llama_prepare_model_devices: using device MTL0 (Apple M2) (unknown id) - 14335 MiB free
    0.00.370.105 I add: tensor per_layer_token_embd.weight (size = 14648 MiB) lazy read enabled
    0.01.569.109 I load_tensors:   CPU_Mapped model buffer size =   272.81 MiB
    0.01.569.109 I load_tensors:  MTL0_Mapped model buffer size = 10205.35 MiB
    0.01.569.110 I load_tensors:  MTL0_Mapped model buffer size =   159.14 MiB
    0.01.569.110 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
    0.01.572.205 I llama_context:        CPU  output buffer size =     0.95 MiB
    0.01.601.873 I llama_kv_cache:       MTL0 KV buffer size =   360.00 MiB
    0.01.601.877 I llama_kv_cache: size =  360.00 MiB ( 65536 cells,  10 layers,  1/1 seqs), K (q4_0):  180.00 MiB, V (q4_0):  180.00 MiB
    0.01.602.145 I init_rotation:       MTL0 rotation buffer size =     2.66 MiB
    0.01.606.677 I llama_memory_recurrent:       MTL0 RS buffer size =    63.09 MiB
    0.01.606.682 I llama_memory_recurrent: size =   63.09 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    2.81 MiB, S (f32):   60.00 MiB, P (f32):    0.28 MiB
    0.01.614.102 I llama_kv_cache:       MTL0 KV buffer size =    90.00 MiB
    0.01.614.106 I llama_kv_cache: size =   90.00 MiB ( 65536 cells,  10 layers,  1/1 seqs), K (q4_0):   90.00 MiB, V (q4_0):    0.00 MiB
    0.01.614.337 I init_rotation:       MTL0 rotation buffer size =     2.50 MiB
    0.01.693.307 I sched_reserve:       MTL0 compute buffer size =   383.78 MiB
    0.01.693.311 I sched_reserve:        CPU compute buffer size =    73.19 MiB
    0.02.042.057 W head_exact: two-stage head: exact q5_K head from /Users/alex/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-head-Q5_K.gguf (333.4 MiB, mmapped), shortlist N = 256, row cache 16384 rows, guard on (M 3.50, K 20)
    0.11.791.664 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 8 (pos_min = 1019, pos_max = 1019, n_tokens = 1020, size = 63.094 MiB)
    0.15.454.255 I slot create_check: id  0 | task 0 | created context checkpoint 2 of 8 (pos_min = 2043, pos_max = 2043, n_tokens = 2044, size = 63.094 MiB)
    0.15.954.494 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
## c131072-ub1024
- wired before 1.37 -> after load 13.03 (delta 11.66) GiB; level 84 -> 8; prefill 2048 tok 254 t/s, wired peak 13.24, level min 6
    0.00.072.739 I cmn  common_param:   - MTL0    : Apple M2 (14336 MiB, 14335 MiB free)
    0.00.072.740 I cmn  common_param:   - BLAS    : Accelerate (0 MiB, 0 MiB free)
    0.00.072.748 I cmn  common_param:   - CPU     : Apple M2 (16384 MiB, 16384 MiB free)
    0.00.229.743 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
    0.00.241.539 I common_params_fit_impl: projected to use 11976 MiB of device memory vs. 14335 MiB of free device memory
    0.00.241.542 I common_params_fit_impl: will leave 2358 >= 1024 MiB of free device memory, no changes needed
    0.00.286.712 I llama_prepare_model_devices: using device MTL0 (Apple M2) (unknown id) - 14335 MiB free
    0.00.366.741 I add: tensor per_layer_token_embd.weight (size = 14648 MiB) lazy read enabled
    0.01.582.188 I load_tensors:   CPU_Mapped model buffer size =   272.81 MiB
    0.01.582.189 I load_tensors:  MTL0_Mapped model buffer size = 10205.35 MiB
    0.01.582.189 I load_tensors:  MTL0_Mapped model buffer size =   159.14 MiB
    0.01.582.190 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
    0.01.585.255 I llama_context:        CPU  output buffer size =     0.95 MiB
    0.01.668.848 I llama_kv_cache:       MTL0 KV buffer size =   720.00 MiB
    0.01.668.859 I llama_kv_cache: size =  720.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q4_0):  360.00 MiB, V (q4_0):  360.00 MiB
    0.01.669.305 I init_rotation:       MTL0 rotation buffer size =     2.66 MiB
    0.01.676.023 I llama_memory_recurrent:       MTL0 RS buffer size =    63.09 MiB
    0.01.676.030 I llama_memory_recurrent: size =   63.09 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    2.81 MiB, S (f32):   60.00 MiB, P (f32):    0.28 MiB
    0.01.697.129 I llama_kv_cache:       MTL0 KV buffer size =   180.00 MiB
    0.01.697.133 I llama_kv_cache: size =  180.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q4_0):  180.00 MiB, V (q4_0):    0.00 MiB
    0.01.697.475 I init_rotation:       MTL0 rotation buffer size =     2.50 MiB
    0.01.795.366 I sched_reserve:       MTL0 compute buffer size =   641.97 MiB
    0.01.795.370 I sched_reserve:        CPU compute buffer size =   106.13 MiB
    0.02.129.023 W head_exact: two-stage head: exact q5_K head from /Users/alex/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-head-Q5_K.gguf (333.4 MiB, mmapped), shortlist N = 256, row cache 16384 rows, guard on (M 3.50, K 20)
    0.12.163.318 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 8 (pos_min = 1019, pos_max = 1019, n_tokens = 1020, size = 63.094 MiB)
    0.16.219.484 I slot create_check: id  0 | task 0 | created context checkpoint 2 of 8 (pos_min = 2043, pos_max = 2043, n_tokens = 2044, size = 63.094 MiB)
    0.16.509.627 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
## c65536-ub512
- wired before 1.33 -> after load 12.17 (delta 10.84) GiB; level 85 -> 13; prefill 2048 tok 262 t/s, wired peak 12.38, level min 12
    0.00.144.415 I cmn  common_param:   - MTL0    : Apple M2 (14336 MiB, 14335 MiB free)
    0.00.144.416 I cmn  common_param:   - BLAS    : Accelerate (0 MiB, 0 MiB free)
    0.00.144.422 I cmn  common_param:   - CPU     : Apple M2 (16384 MiB, 16384 MiB free)
    0.00.303.993 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
    0.00.315.804 I common_params_fit_impl: projected to use 11091 MiB of device memory vs. 14335 MiB of free device memory
    0.00.315.807 I common_params_fit_impl: will leave 3243 >= 1024 MiB of free device memory, no changes needed
    0.00.359.417 I llama_prepare_model_devices: using device MTL0 (Apple M2) (unknown id) - 14335 MiB free
    0.00.437.405 I add: tensor per_layer_token_embd.weight (size = 14648 MiB) lazy read enabled
    0.01.675.158 I load_tensors:   CPU_Mapped model buffer size =   272.81 MiB
    0.01.675.159 I load_tensors:  MTL0_Mapped model buffer size = 10205.35 MiB
    0.01.675.165 I load_tensors:  MTL0_Mapped model buffer size =   159.14 MiB
    0.01.675.165 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
    0.01.678.569 I llama_context:        CPU  output buffer size =     0.95 MiB
    0.01.715.935 I llama_kv_cache:       MTL0 KV buffer size =   360.00 MiB
    0.01.715.939 I llama_kv_cache: size =  360.00 MiB ( 65536 cells,  10 layers,  1/1 seqs), K (q4_0):  180.00 MiB, V (q4_0):  180.00 MiB
    0.01.716.229 I init_rotation:       MTL0 rotation buffer size =     2.66 MiB
    0.01.721.426 I llama_memory_recurrent:       MTL0 RS buffer size =    63.09 MiB
    0.01.721.432 I llama_memory_recurrent: size =   63.09 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    2.81 MiB, S (f32):   60.00 MiB, P (f32):    0.28 MiB
    0.01.749.435 I llama_kv_cache:       MTL0 KV buffer size =    90.00 MiB
    0.01.749.443 I llama_kv_cache: size =   90.00 MiB ( 65536 cells,  10 layers,  1/1 seqs), K (q4_0):   90.00 MiB, V (q4_0):    0.00 MiB
    0.01.749.867 I init_rotation:       MTL0 rotation buffer size =     2.50 MiB
    0.01.785.352 I sched_reserve:       MTL0 compute buffer size =   208.98 MiB
    0.01.785.357 I sched_reserve:        CPU compute buffer size =    37.07 MiB
    0.02.122.734 W head_exact: two-stage head: exact q5_K head from /Users/alex/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-head-Q5_K.gguf (333.4 MiB, mmapped), shortlist N = 256, row cache 16384 rows, guard on (M 3.50, K 20)
    0.13.971.013 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 8 (pos_min = 1531, pos_max = 1531, n_tokens = 1532, size = 63.094 MiB)
    0.15.977.397 I slot create_check: id  0 | task 0 | created context checkpoint 2 of 8 (pos_min = 2043, pos_max = 2043, n_tokens = 2044, size = 63.094 MiB)
    0.16.475.805 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
## c131072-ub512
- wired before 1.31 -> after load 12.74 (delta 11.43) GiB; level 84 -> 9; prefill 2048 tok 253 t/s, wired peak 12.99, level min 7
    0.00.072.425 I cmn  common_param:   - MTL0    : Apple M2 (14336 MiB, 14335 MiB free)
    0.00.072.426 I cmn  common_param:   - BLAS    : Accelerate (0 MiB, 0 MiB free)
    0.00.072.433 I cmn  common_param:   - CPU     : Apple M2 (16384 MiB, 16384 MiB free)
    0.00.232.118 I common_memory_breakdown_print: | memory breakdown [MiB] | total    free     self   model   context   compute    unaccounted |
    0.00.243.906 I common_params_fit_impl: projected to use 11687 MiB of device memory vs. 14335 MiB of free device memory
    0.00.243.910 I common_params_fit_impl: will leave 2647 >= 1024 MiB of free device memory, no changes needed
    0.00.287.238 I llama_prepare_model_devices: using device MTL0 (Apple M2) (unknown id) - 14335 MiB free
    0.00.365.440 I add: tensor per_layer_token_embd.weight (size = 14648 MiB) lazy read enabled
    0.01.477.208 I load_tensors:   CPU_Mapped model buffer size =   272.81 MiB
    0.01.477.209 I load_tensors:  MTL0_Mapped model buffer size = 10205.35 MiB
    0.01.477.209 I load_tensors:  MTL0_Mapped model buffer size =   159.14 MiB
    0.01.477.210 I load_tensors:   CPU_Mapped model buffer size = 14648.77 MiB
    0.01.480.267 I llama_context:        CPU  output buffer size =     0.95 MiB
    0.01.545.802 I llama_kv_cache:       MTL0 KV buffer size =   720.00 MiB
    0.01.545.808 I llama_kv_cache: size =  720.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q4_0):  360.00 MiB, V (q4_0):  360.00 MiB
    0.01.546.112 I init_rotation:       MTL0 rotation buffer size =     2.66 MiB
    0.01.556.698 I llama_memory_recurrent:       MTL0 RS buffer size =    63.09 MiB
    0.01.556.708 I llama_memory_recurrent: size =   63.09 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    2.81 MiB, S (f32):   60.00 MiB, P (f32):    0.28 MiB
    0.01.600.153 I llama_kv_cache:       MTL0 KV buffer size =   180.00 MiB
    0.01.600.158 I llama_kv_cache: size =  180.00 MiB (131072 cells,  10 layers,  1/1 seqs), K (q4_0):  180.00 MiB, V (q4_0):    0.00 MiB
    0.01.600.521 I init_rotation:       MTL0 rotation buffer size =     2.50 MiB
    0.01.653.459 I sched_reserve:       MTL0 compute buffer size =   355.17 MiB
    0.01.653.464 I sched_reserve:        CPU compute buffer size =    54.00 MiB
    0.01.984.398 W head_exact: two-stage head: exact q5_K head from /Users/alex/llm-models/gguf/Qwen4-35B-A3B/head/Qwen4-35B-A3B-head-Q5_K.gguf (333.4 MiB, mmapped), shortlist N = 256, row cache 16384 rows, guard on (M 3.50, K 20)
    0.14.147.369 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 8 (pos_min = 1531, pos_max = 1531, n_tokens = 1532, size = 63.094 MiB)
    0.16.276.924 I slot create_check: id  0 | task 0 | created context checkpoint 2 of 8 (pos_min = 2043, pos_max = 2043, n_tokens = 2044, size = 63.094 MiB)
    0.16.572.244 I common_memory_breakdown_print: | memory breakdown [MiB] | total   free     self   model   context   compute    unaccounted |
DONE
