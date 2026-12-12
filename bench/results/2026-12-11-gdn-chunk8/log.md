e8253de6936824f73b917847de575b01edec132748075961ea8743dc84da0800  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-gdnc/build/bin/llama-perplexity
39f8e3526e70b6be91c951c397ab609d8c04c3cc2571b2c753d55a646a10a257  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-gdnc/build/bin/llama-server
[20:56:53] level=86
== kl-base-wiki (wiki, chunk8=0)
[20:58:50] level=87
== kl-on-wiki (wiki, chunk8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.003631 ±   0.000141
Maximum KLD:   0.540544
99.0%   KLD:   0.038524
Median  KLD:   0.001011
Same top p: 97.654 ± 0.193 %
[21:00:26] level=53
== kl-ctrl-wiki (wiki, chunk8=0)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000000 ±   0.000000
Maximum KLD:   0.000062
99.0%   KLD:   0.000036
Median  KLD:  -0.000000
Same top p: 99.984 ± 0.016 %
[21:02:02] level=87
== kl-base-code (code, chunk8=0)
[21:03:37] level=60
== kl-on-code (code, chunk8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.001240 ±   0.000066
Maximum KLD:   0.178500
99.0%   KLD:   0.020364
Median  KLD:   0.000024
Same top p: 99.267 ± 0.109 %
[21:05:14] level=69
== kl-ctrl-code (code, chunk8=0)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Maximum KLD:   0.000056
99.0%   KLD:   0.000027
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
[21:06:56] level=87
== q8-on-wiki (wiki, chunk8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.207590 ±   0.005104
Maximum KLD:   4.919983
99.0%   KLD:   2.091397
Median  KLD:   0.083372
Same top p: 81.867 ± 0.492 %
[21:08:37] level=57
== q8-on-code (code, chunk8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.131853 ±   0.005867
Maximum KLD:   7.170530
99.0%   KLD:   2.272751
Median  KLD:   0.001511
Same top p: 93.206 ± 0.321 %
[21:10:18] level=87
- new: 16384 tok, 60.3 s, 271.6 t/s prefill; decode 23.8 t/s
[21:12:53] level=25
- old: 16384 tok, 61.1 s, 268.0 t/s prefill; decode 24.0 t/s
[21:15:28] level=26
- old: 16384 tok, 61.1 s, 268.0 t/s prefill; decode 23.7 t/s
[21:18:04] level=26
- new: 16384 tok, 60.2 s, 272.2 t/s prefill; decode 23.7 t/s
[21:20:38] level=38
- new: 16384 tok, 60.1 s, 272.4 t/s prefill; decode 23.7 t/s
[21:23:12] level=84
- old: 16384 tok, 61.1 s, 268.0 t/s prefill; decode 23.6 t/s
[21:25:48] level=23
memory level 23 < 25
