window since 2026-12-10T09-13: 786 requests, prefill 3.35 h, decode 5.07 h (decode 60% of model time)

## augen6 EAGLE-3 card (BF16 target, held-out thinking): a = [0.598, 0.376, 0.223], 1.873 tokens/pass
| verify / draft step | decode-only | no prefill tax | drafter over prompt +3% | +5.5% (MTP-size layer) |
|---|---|---|---|---|
| low / 4 ms | 1.049x | 1.029x | 1.017x | 1.006x |
| low / 6 ms | 0.963x | 0.978x | 0.966x | 0.957x |
| low / 10 ms | 0.828x | 0.889x | 0.879x | 0.872x |
| high / 4 ms | 0.812x | 0.877x | 0.868x | 0.861x |
| high / 6 ms | 0.759x | 0.840x | 0.831x | 0.825x |
| high / 10 ms | 0.672x | 0.773x | 0.766x | 0.760x |

## Qwen MTP real reika n1 (12-12, served sampler): a = [0.737], 1.737 tokens/pass
| verify / draft step | decode-only | no prefill tax | drafter over prompt +3% | +5.5% (MTP-size layer) |
|---|---|---|---|---|
| low / 4 ms | 1.537x | 1.266x | 1.248x | 1.232x |
| low / 6 ms | 1.468x | 1.238x | 1.220x | 1.205x |
| low / 10 ms | 1.347x | 1.184x | 1.167x | 1.154x |
| high / 4 ms | 1.095x | 1.055x | 1.042x | 1.031x |
| high / 6 ms | 1.060x | 1.035x | 1.022x | 1.012x |
| high / 10 ms | 0.995x | 0.997x | 0.985x | 0.976x |

## MTP n3 probabilistic 12-07 (2.48 tok/pass, flat fit): a = [0.686, 0.686, 0.686], 2.479 tokens/pass
| verify / draft step | decode-only | no prefill tax | drafter over prompt +3% | +5.5% (MTP-size layer) |
|---|---|---|---|---|
| low / 4 ms | 1.389x | 1.203x | 1.186x | 1.172x |
| low / 6 ms | 1.275x | 1.149x | 1.134x | 1.121x |
| low / 10 ms | 1.096x | 1.056x | 1.042x | 1.032x |
| high / 4 ms | 1.074x | 1.044x | 1.031x | 1.020x |
| high / 6 ms | 1.005x | 1.003x | 0.991x | 0.982x |
| high / 10 ms | 0.890x | 0.931x | 0.921x | 0.912x |

## card's own MTP head claim (3.05 tok/pass at k=3): a = [0.821, 0.821, 0.821], 3.048 tokens/pass
| verify / draft step | decode-only | no prefill tax | drafter over prompt +3% | +5.5% (MTP-size layer) |
|---|---|---|---|---|
| low / 4 ms | 1.708x | 1.332x | 1.311x | 1.295x |
| low / 6 ms | 1.568x | 1.279x | 1.260x | 1.244x |
| low / 10 ms | 1.347x | 1.184x | 1.167x | 1.154x |
| high / 4 ms | 1.321x | 1.171x | 1.155x | 1.142x |
| high / 6 ms | 1.236x | 1.130x | 1.115x | 1.102x |
| high / 10 ms | 1.095x | 1.055x | 1.042x | 1.031x |

## break-even: constant per-position acceptance a needed for net 1.00x / 1.10x total model time
| k | verify / draft step | prefill tax | 1.00x needs a >= | 1.10x needs a >= |
|---|---|---|---|---|
| 1 | low / 4 ms | no prefill tax | 0.13 | 0.33 |
| 1 | low / 4 ms | drafter over prompt +3% | 0.15 | 0.36 |
| 1 | low / 6 ms | no prefill tax | 0.18 | 0.39 |
| 1 | low / 6 ms | drafter over prompt +3% | 0.21 | 0.43 |
| 1 | high / 4 ms | no prefill tax | 0.59 | 0.87 |
| 1 | high / 4 ms | drafter over prompt +3% | 0.62 | 0.91 |
| 1 | high / 6 ms | no prefill tax | 0.64 | 0.93 |
| 1 | high / 6 ms | drafter over prompt +3% | 0.67 | 0.98 |
| 2 | low / 4 ms | no prefill tax | 0.34 | 0.48 |
| 2 | low / 4 ms | drafter over prompt +3% | 0.36 | 0.50 |
| 2 | low / 6 ms | no prefill tax | 0.40 | 0.55 |
| 2 | low / 6 ms | drafter over prompt +3% | 0.42 | 0.57 |
| 2 | high / 4 ms | no prefill tax | 0.59 | 0.74 |
| 2 | high / 4 ms | drafter over prompt +3% | 0.61 | 0.76 |
| 2 | high / 6 ms | no prefill tax | 0.64 | 0.79 |
| 2 | high / 6 ms | drafter over prompt +3% | 0.66 | 0.81 |
| 3 | low / 4 ms | no prefill tax | 0.47 | 0.58 |
| 3 | low / 4 ms | drafter over prompt +3% | 0.48 | 0.59 |
| 3 | low / 6 ms | no prefill tax | 0.52 | 0.63 |
| 3 | low / 6 ms | drafter over prompt +3% | 0.54 | 0.65 |
| 3 | high / 4 ms | no prefill tax | 0.64 | 0.75 |
| 3 | high / 4 ms | drafter over prompt +3% | 0.65 | 0.76 |
| 3 | high / 6 ms | no prefill tax | 0.68 | 0.79 |
| 3 | high / 6 ms | drafter over prompt +3% | 0.70 | 0.81 |
| 4 | low / 4 ms | no prefill tax | 0.56 | 0.65 |
| 4 | low / 4 ms | drafter over prompt +3% | 0.57 | 0.66 |
| 4 | low / 6 ms | no prefill tax | 0.61 | 0.70 |
| 4 | low / 6 ms | drafter over prompt +3% | 0.62 | 0.71 |
| 4 | high / 4 ms | no prefill tax | 0.68 | 0.77 |
| 4 | high / 4 ms | drafter over prompt +3% | 0.69 | 0.78 |
| 4 | high / 6 ms | no prefill tax | 0.72 | 0.80 |
| 4 | high / 6 ms | drafter over prompt +3% | 0.73 | 0.82 |
