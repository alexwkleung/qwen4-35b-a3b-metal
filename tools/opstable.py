#!/usr/bin/env python3
"""opstable.py <test-backend-ops perf output>... -> time and achieved weight bandwidth per (shape, type).
Bytes = weight bytes actually read: m*k for MUL_MAT; n_used experts x m*k for MUL_MAT_ID (n=1 decode)."""
import re, sys, collections
BLK = {'f32':(1,4),'f16':(1,2),'bf16':(1,2),'q4_0':(32,18),'q4_1':(32,20),'q5_0':(32,22),'q5_1':(32,24),
       'q8_0':(32,34),'q2_K':(256,84),'q3_K':(256,110),'q4_K':(256,144),'q5_K':(256,176),'q6_K':(256,210),
       'iq2_xxs':(256,66),'iq2_xs':(256,74),'iq2_s':(256,82),'iq3_xxs':(256,98),'iq3_s':(256,110),
       'iq4_nl':(32,18),'iq4_xs':(256,136),'iq1_s':(256,50),'iq1_m':(256,56)}
SHAPE = {('mm',8192,256):'hc_*_up (hc_gate) x80', ('mm',260,8192):'hc_*_down_inject x81',
         ('mm',12288,2048):'linear_attn_qkvz x30', ('mm',2048,4096):'ssm_out x30', ('mm',248320,2048):'output x1',
         ('id',512,2048):'ffn_{gate,up}_exps x80', ('id',2048,512):'ffn_down_exps x40'}
rows = collections.defaultdict(dict)
for f in sys.argv[1:]:
    for line in open(f):
        m = re.search(r'(MUL_MAT(?:_ID)?)\((.*?)\):\s+\d+ runs -\s+([\d.]+) us/run', line)
        if not m: continue
        op, args, us = m.group(1), dict(kv.split('=',1) for kv in re.findall(r'(\w+=[^,\[]+|\w+=\[[^\]]*\])', m.group(2))), float(m.group(3))
        t, mm, k = args['type_a'], int(args['m']), int(args['k'])
        used = int(args.get('n_used', 1)) if op == 'MUL_MAT_ID' else 1
        b, s = BLK[t]; nbytes = used * mm * k // b * s
        key = SHAPE.get(('id' if op == 'MUL_MAT_ID' else 'mm', mm, k), f'{op} m={mm} k={k}')
        rows[key][t] = (us, nbytes / us / 1e3)
types = sorted({t for r in rows.values() for t in r}, key=lambda t: BLK[t][1]/BLK[t][0])
print(f"{'shape':26s}" + ''.join(f"{t:>14s}" for t in types))
for key in sorted(rows):
    print(f"{key:26s}" + ''.join(f"{rows[key][t][0]:7.1f}us{rows[key][t][1]:4.0f}G" if t in rows[key] else f"{'-':>14s}" for t in types))
print("\ncell = microseconds per call, achieved GB/s of weight reads")
