[13:09:36] level=79 swap=2047.50M
== new wiki
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   6.214782 ±   0.201854
Mean    KLD:   0.250703 ±   0.007100
99.0%   KLD:   2.871889
Median  KLD:   0.084773
Same top p: 81.150 ± 0.499 %
[13:13:39] level=65 swap=4244.25M
== new code
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   1.836742 ±   0.042978
Mean    KLD:   0.174058 ±   0.008043
99.0%   KLD:   3.472657
Median  KLD:   0.000976
Same top p: 92.587 ± 0.334 %
[13:16:01] level=88 swap=4404.06M
[13:16:32] level=86 swap=3563.81M
[13:17:02] level=86 swap=3491.81M
[13:17:41] level=85 swap=3020.62M
== old wiki
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   5.644456 ±   0.172276
Mean    KLD:   0.205320 ±   0.005068
99.0%   KLD:   2.090861
Median  KLD:   0.082285
Same top p: 81.851 ± 0.492 %
[13:19:56] level=64 swap=4075.81M
== old code
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   1.685827 ±   0.033418
Mean    KLD:   0.131233 ±   0.005832
99.0%   KLD:   2.264893
Median  KLD:   0.001509
Same top p: 93.206 ± 0.321 %
[13:21:35] level=87 swap=4018.69M
== new-samesize wiki
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   5.827066 ±   0.182116
Mean    KLD:   0.220295 ±   0.005842
99.0%   KLD:   2.322568
Median  KLD:   0.085161
Same top p: 82.258 ± 0.488 %
[13:25:31] level=84 swap=3816.75M
== new-samesize code
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean PPL(Q)                   :   1.747840 ±   0.037304
Mean    KLD:   0.149096 ±   0.006744
99.0%   KLD:   2.829085
Median  KLD:   0.001215
Same top p: 92.929 ± 0.327 %
[13:28:52] level=85 swap=4013.31M
/Users/alex/Git/qwen4-35b-a3b-metal/bench/kl-weights.sh: line 36:  6238 Killed: 9               "$BIN/llama-perplexity" -m "$m" --ple "$PLE" -f "$(corpus $c)" -c 2048 --chunks 6 -b 512 -ub 256 -ngl 99 -fa on --kl-divergence-base "$D/q8ref-$TABLE-$c.kld" --kl-divergence "$@" > "$OUT/arm-$name-$c.log" 2>&1
