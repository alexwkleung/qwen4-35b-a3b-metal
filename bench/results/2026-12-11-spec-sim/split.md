
### ngram-mod 6/4: total speedup 1.070x
| stream | % of generated tokens | accepted % of its tokens | share of total time saved |
|---|---|---|---|
| reasoning | 73.8% | 7.9% | 36% |
| tool:edit | 9.7% | 42.2% | 37% |
| tool:bash | 7.2% | 31.7% | 19% |
| content | 3.9% | 3.9% | 0% |
| tool:subagent | 3.1% | 15.7% | 4% |
| tool:write | 1.3% | 30.3% | 3% |
| tool:read | 0.9% | 30.9% | 1% |
| tool:grep | 0.1% | 7.1% | 0% |
| tool:ask_user | 0.0% | 1.7% | -0% |
| tool:glob | 0.0% | 0.0% | -0% |

### ORACLE copy M4: total speedup 1.178x
| stream | % of generated tokens | accepted % of its tokens | share of total time saved |
|---|---|---|---|
| reasoning | 73.8% | 14.2% | 48% |
| tool:edit | 9.7% | 59.5% | 27% |
| tool:bash | 7.2% | 46.9% | 15% |
| content | 3.9% | 10.0% | 2% |
| tool:subagent | 3.1% | 25.7% | 4% |
| tool:write | 1.3% | 45.0% | 3% |
| tool:read | 0.9% | 48.8% | 2% |
| tool:grep | 0.1% | 16.2% | 0% |
| tool:ask_user | 0.0% | 6.8% | 0% |
| tool:glob | 0.0% | 9.3% | 0% |
