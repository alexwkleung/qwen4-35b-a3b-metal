8600976c9cdd9d3c364a5bf4e98f87e83e0a62fc4a04aeb2509767ac274acf12  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-safemath/build/bin/llama-perplexity
[18:02:56] level=81
== q8-fast-wiki (wiki, math=fast, lanes8=1)
[18:03:56] level=78
== q8-safe-wiki (wiki, math=safe, lanes8=1)
[18:04:30] level=60
== q8-fast-code (code, math=fast, lanes8=1)
[18:05:07] level=35
== q8-safe-code (code, math=safe, lanes8=1)
[18:05:41] level=31
== floor-fast-base (wiki, math=fast, lanes8=0)
[18:07:27] level=87
== floor-fast-on (wiki, math=fast, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.003426 ±   0.000131
Maximum KLD:   0.402636
99.0%   KLD:   0.034786
Median  KLD:   0.000953
Same top p: 97.866 ± 0.184 %
[18:09:14] level=86
== floor-fast-ctrl (wiki, math=fast, lanes8=0)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Maximum KLD:   0.000057
99.0%   KLD:   0.000036
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
[18:11:41] level=86
== floor-safe-base (wiki, math=safe, lanes8=0)
[18:14:01] level=86
== floor-safe-on (wiki, math=safe, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.003479 ±   0.000106
Maximum KLD:   0.136561
99.0%   KLD:   0.039616
Median  KLD:   0.000936
Same top p: 97.752 ± 0.189 %
[18:16:31] level=86
== floor-safe-ctrl (wiki, math=safe, lanes8=0)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000000 ±   0.000000
Maximum KLD:   0.000057
99.0%   KLD:   0.000038
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
[18:18:28] level=85
== deep-fast-code (code, math=fast, lanes8=1)
[18:24:58] level=86
== deep-safe-code (code, math=safe, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.002127 ±   0.000122
Maximum KLD:   0.494422
99.0%   KLD:   0.031754
Median  KLD:   0.000035
Same top p: 99.096 ± 0.105 %
[18:29:43] level=88
== deep-ctrl-code (code, math=fast, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000000 ±   0.000000
Maximum KLD:   0.000051
99.0%   KLD:   0.000024
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
[18:34:24] level=87
== deep-fast-wiki (wiki, math=fast, lanes8=1)
[18:38:58] level=88
== deep-safe-wiki (wiki, math=safe, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.006243 ±   0.000142
Maximum KLD:   0.442243
99.0%   KLD:   0.054349
Median  KLD:   0.002484
Same top p: 96.972 ± 0.189 %
[18:43:09] level=89
== deep-ctrl-wiki (wiki, math=fast, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Maximum KLD:   0.000072
99.0%   KLD:   0.000036
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
DONE
## q8 rerun (reference path fixed)
8600976c9cdd9d3c364a5bf4e98f87e83e0a62fc4a04aeb2509767ac274acf12  /Users/alex/Git/qwen4-35b-a3b-metal/llama.cpp-safemath/build/bin/llama-perplexity
[19:07:31] level=87
== q8-fast-wiki (wiki, math=fast, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.208756 ±   0.005126
Maximum KLD:   4.994061
99.0%   KLD:   2.007265
Median  KLD:   0.083556
Same top p: 81.932 ± 0.491 %
[19:09:20] level=86
== q8-safe-wiki (wiki, math=safe, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.207746 ±   0.005088
Maximum KLD:   5.066029
99.0%   KLD:   2.072758
Median  KLD:   0.083551
Same top p: 82.079 ± 0.490 %
[19:11:24] level=63
== q8-fast-code (code, math=fast, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.132156 ±   0.005863
Maximum KLD:   7.554040
99.0%   KLD:   2.275334
Median  KLD:   0.001499
Same top p: 93.369 ± 0.318 %
[19:13:16] level=86
== q8-safe-code (code, math=safe, lanes8=1)
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.131580 ±   0.005830
Maximum KLD:   7.155324
99.0%   KLD:   2.250491
Median  KLD:   0.001537
Same top p: 93.304 ± 0.319 %
DONE
