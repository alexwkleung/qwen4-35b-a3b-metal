#!/usr/bin/env python3
"""ckpt-file-compare.py <ram.json> <arm.json>...: are an arm's restored next-token logprobs the ram arm's? (ckpt-q8-kl.py dumps)"""
import json, sys
ctl = json.load(open(sys.argv[1]))
for f in sys.argv[1:]:
    arm = json.load(open(f)); same = 0; mx = 0.0
    for c, a in zip(ctl, arm):
        assert c["depth"] == a["depth"], (c["depth"], a["depth"])
        ok = c["restored"] == a["restored"] and c["cache_n"] == a["cache_n"]; same += ok
        mx = max([mx] + [abs(v - a["restored"].get(t, -99)) for t, v in c["restored"].items()])
    print(f"{f}: {same}/{len(arm)} points identical (max |dlogprob| {mx:.2e}) | fill {sum(a['fill_n'] for a in arm)} tok "
          f"{sum(a['fill_ms'] for a in arm)/1000:.1f} s | restores {sum(a['prompt_n'] for a in arm)} tok {sum(a['restore_ms'] for a in arm)/1000:.1f} s")
