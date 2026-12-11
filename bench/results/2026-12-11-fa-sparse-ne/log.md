e9d591b863b56e82aaef5407e9fce134e84b768ac7066f6471c30c103fdacc7c  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-server
9219a27f8a0d672d8009aff83ad2c63d574f52bc40defa4df6d1dfd2a33a71b0  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-perplexity
[15:26:38] level=74
== code base
5.01.613.447 I Final estimate: PPL = 1.5089 +/- 0.02240
[15:32:11] level=85
== code new
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000795 ±   0.000036
Maximum KLD:   0.095680
99.9%   KLD:   0.043191
Median  KLD:   0.000021
Same top p: 99.487 ± 0.079 %
[15:37:09] level=88
== code ctrl
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Maximum KLD:   0.000059
99.9%   KLD:   0.000039
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
[15:42:22] level=89
== wiki base
5.07.307.226 I Final estimate: PPL = 5.6224 +/- 0.14356
[15:48:01] level=77
== wiki new
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.002960 ±   0.000072
Maximum KLD:   0.165434
99.9%   KLD:   0.072004
Median  KLD:   0.000986
Same top p: 97.631 ± 0.168 %
[15:53:16] level=64
== wiki ctrl
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Maximum KLD:   0.000061
99.9%   KLD:   0.000052
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
DONE
e9d591b863b56e82aaef5407e9fce134e84b768ac7066f6471c30c103fdacc7c  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-server
9219a27f8a0d672d8009aff83ad2c63d574f52bc40defa4df6d1dfd2a33a71b0  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-perplexity
[15:58:40] level=89
- new: prefill 206.8 t/s; decode 256 tok 26.07 t/s (38.21 ms/tok); 8-tok append 9 tok 267.8 ms; thermal 0
[16:01:45] level=38
- old: prefill 268.4 t/s; decode 256 tok 26.28 t/s (37.91 ms/tok); 8-tok append 9 tok 237.7 ms; thermal 0
[16:04:30] level=38
- old: prefill 266.0 t/s; decode 256 tok 25.65 t/s (38.84 ms/tok); 8-tok append 9 tok 252.8 ms; thermal 0
[16:07:17] level=35
- new: prefill 267.6 t/s; decode 256 tok 26.51 t/s (37.57 ms/tok); 8-tok append 9 tok 240.4 ms; thermal 0
[16:10:02] level=37
- new: prefill 266.1 t/s; decode 256 tok 25.82 t/s (38.58 ms/tok); 8-tok append 9 tok 241.2 ms; thermal 0
[16:12:48] level=35
- old: prefill 268.0 t/s; decode 256 tok 25.58 t/s (38.94 ms/tok); 8-tok append 9 tok 255.0 ms; thermal 0
[16:15:34] level=60
- old: prefill 267.9 t/s; decode 256 tok 25.60 t/s (38.92 ms/tok); 8-tok append 9 tok 225.7 ms; thermal 0
[16:18:20] level=42
- new: prefill 267.7 t/s; decode 256 tok 26.20 t/s (38.02 ms/tok); 8-tok append 9 tok 266.2 ms; thermal 0
DONE
## round 2
e9d591b863b56e82aaef5407e9fce134e84b768ac7066f6471c30c103fdacc7c  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-server
9219a27f8a0d672d8009aff83ad2c63d574f52bc40defa4df6d1dfd2a33a71b0  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-ne/build/bin/llama-perplexity
[16:22:48] level=86
- old: prefill 267.2 t/s; decode 256 tok 25.46 t/s (39.13 ms/tok); 8-tok append 9 tok 270.8 ms; thermal 0
[16:25:40] level=34
- new: prefill 267.5 t/s; decode 256 tok 25.83 t/s (38.57 ms/tok); 8-tok append 9 tok 257.2 ms; thermal 0
[16:28:26] level=57
- new: prefill 267.5 t/s; decode 256 tok 25.52 t/s (39.03 ms/tok); 8-tok append 9 tok 242.5 ms; thermal 0
[16:31:12] level=35
- old: prefill 267.2 t/s; decode 256 tok 26.31 t/s (37.86 ms/tok); 8-tok append 9 tok 254.4 ms; thermal 0
[16:33:57] level=59
- old: prefill 267.3 t/s; decode 256 tok 26.37 t/s (37.77 ms/tok); 8-tok append 9 tok 259.9 ms; thermal 0
[16:36:43] level=58
- new: prefill 267.6 t/s; decode 256 tok 25.64 t/s (38.85 ms/tok); 8-tok append 9 tok 255.8 ms; thermal 0
[16:39:29] level=32
- new: prefill 268.2 t/s; decode 256 tok 26.53 t/s (37.54 ms/tok); 8-tok append 9 tok 254.9 ms; thermal 0
[16:42:15] level=34
- old: prefill 267.7 t/s; decode 256 tok 26.36 t/s (37.78 ms/tok); 8-tok append 9 tok 271.9 ms; thermal 0
DONE
