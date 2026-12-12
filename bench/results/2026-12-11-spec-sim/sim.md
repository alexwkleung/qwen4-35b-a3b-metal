# 37 qwen4 sessions, 1677 assistant turns, 1230917 generated tokens

## cost model stock: c(k) ms for k=1..8,16 = 38, 57, 64, 71, 82, 115, 203

| drafter | decode speedup | accepted, % of generated | draft passes, % |
|---|---|---|---|
| ngram-mod 8/4 | 1.064x | 10.6% | 4.5% |
| ngram-mod 6/2 | 1.063x | 11.4% | 9.2% |
| ngram-mod 6/4 | 1.070x | 13.5% | 7.0% |
| copy M8 fixed L4 | 1.064x | 10.7% | 4.5% |
| copy M8 fixed L8 | 1.053x | 11.8% | 3.3% |
| copy M12 fixed L8 | 1.045x | 8.1% | 1.8% |
| copy M16 fixed L16 | 1.025x | 6.3% | 0.9% |
| copy M6 adaptive L4 | 1.058x | 14.7% | 5.7% |
| copy M8 adaptive L4 | 1.055x | 11.7% | 3.4% |
| copy M12 adaptive L4 | 1.043x | 8.2% | 1.7% |
| copy M6 costaware min1 | 1.062x | 9.9% | 4.5% |
| copy M8 costaware min1 | 1.066x | 10.4% | 4.7% |
| copy M6 costaware min3 | 1.062x | 9.9% | 4.5% |
| copy M8 costaware min3 | 1.066x | 10.4% | 4.7% |
| ORACLE copy M4 (knows the run length, drafts only when it pays) | 1.179x | 21.8% | 5.9% |
| ORACLE copy M6 (knows the run length, drafts only when it pays) | 1.126x | 15.9% | 2.9% |
| ORACLE copy M8 (knows the run length, drafts only when it pays) | 1.098x | 12.6% | 1.8% |

## cost model stock+5ms: c(k) ms for k=1..8,16 = 38, 62, 69, 76, 87, 120, 208

| drafter | decode speedup | accepted, % of generated | draft passes, % |
|---|---|---|---|
| ngram-mod 8/4 | 1.058x | 10.6% | 4.5% |
| ngram-mod 6/2 | 1.051x | 11.4% | 9.2% |
| ngram-mod 6/4 | 1.062x | 13.5% | 7.0% |
| copy M8 fixed L4 | 1.059x | 10.7% | 4.5% |
| copy M8 fixed L8 | 1.049x | 11.8% | 3.3% |
| copy M12 fixed L8 | 1.043x | 8.1% | 1.8% |
| copy M16 fixed L16 | 1.024x | 6.3% | 0.9% |
| copy M6 adaptive L4 | 1.051x | 14.7% | 5.7% |
| copy M8 adaptive L4 | 1.051x | 11.7% | 3.4% |
| copy M12 adaptive L4 | 1.041x | 8.2% | 1.7% |
| copy M6 costaware min1 | 1.056x | 9.9% | 4.5% |
| copy M8 costaware min1 | 1.059x | 10.4% | 4.7% |
| copy M6 costaware min3 | 1.056x | 9.9% | 4.5% |
| copy M8 costaware min3 | 1.059x | 10.4% | 4.7% |
| ORACLE copy M4 (knows the run length, drafts only when it pays) | 1.170x | 21.8% | 5.9% |
| ORACLE copy M6 (knows the run length, drafts only when it pays) | 1.122x | 15.9% | 2.9% |
| ORACLE copy M8 (knows the run length, drafts only when it pays) | 1.095x | 12.6% | 1.8% |

## cost model r2kernel: c(k) ms for k=1..8,16 = 38, 52, 60, 71, 82, 115, 203

| drafter | decode speedup | accepted, % of generated | draft passes, % |
|---|---|---|---|
| ngram-mod 8/4 | 1.064x | 10.6% | 4.5% |
| ngram-mod 6/2 | 1.072x | 11.4% | 9.2% |
| ngram-mod 6/4 | 1.070x | 13.5% | 7.0% |
| copy M8 fixed L4 | 1.064x | 10.7% | 4.5% |
| copy M8 fixed L8 | 1.053x | 11.8% | 3.3% |
| copy M12 fixed L8 | 1.045x | 8.1% | 1.8% |
| copy M16 fixed L16 | 1.025x | 6.3% | 0.9% |
| copy M6 adaptive L4 | 1.058x | 14.7% | 5.7% |
| copy M8 adaptive L4 | 1.055x | 11.7% | 3.4% |
| copy M12 adaptive L4 | 1.043x | 8.2% | 1.7% |
| copy M6 costaware min1 | 1.061x | 9.4% | 5.0% |
| copy M8 costaware min1 | 1.064x | 9.8% | 5.4% |
| copy M6 costaware min3 | 1.062x | 9.9% | 4.5% |
| copy M8 costaware min3 | 1.066x | 10.4% | 4.7% |
| ORACLE copy M4 (knows the run length, drafts only when it pays) | 1.183x | 21.8% | 5.9% |
| ORACLE copy M6 (knows the run length, drafts only when it pays) | 1.128x | 15.9% | 2.9% |
| ORACLE copy M8 (knows the run length, drafts only when it pays) | 1.098x | 12.6% | 1.8% |

