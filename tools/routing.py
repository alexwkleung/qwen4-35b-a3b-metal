import sys, numpy as np
import os
sys.path.insert(0, os.environ.get('GGUF_PY', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llama.cpp', 'gguf-py')))
import gguf
r = gguf.GGUFReader(sys.argv[1])
for k in r.fields:
    if 'imatrix' in k or 'general' in k:
        f = r.fields[k]
        try: v = bytes(f.parts[-1]).decode() if f.types[0]==gguf.GGUFValueType.STRING else f.parts[-1].tolist()
        except Exception: v='?'
        print(k, str(v)[:120])
cnt = {}
for t in r.tensors:
    if t.name.endswith('ffn_down_exps.counts') or (t.name.endswith('.counts') and 'down_exps' in t.name):
        il = int(t.name.split('.')[1]); cnt[il] = np.array(t.data, dtype=np.float64).ravel()
print('layers with counts:', len(cnt), 'experts:', len(next(iter(cnt.values()))))
need95=[]; cov128=[]; cov160=[]; cov192=[]
for il in sorted(cnt):
    c = np.sort(cnt[il])[::-1]; p = c / c.sum(); cs = np.cumsum(p)
    need95.append(int(np.searchsorted(cs, 0.95))+1); cov128.append(cs[127]); cov160.append(cs[159]); cov192.append(cs[191])
    print(f"L{il:2d} tok-sel={c.sum():.0f} need95={need95[-1]:3d} cov128={cs[127]:.3f} cov160={cs[159]:.3f} cov192={cs[191]:.3f} zero={int((c==0).sum())}")
print(f"MEAN need95={np.mean(need95):.0f} (min {min(need95)}, max {max(need95)})  cov128 mean={np.mean(cov128):.3f} worst={min(cov128):.3f}  cov160 mean={np.mean(cov160):.3f} worst={min(cov160):.3f}  cov192 mean={np.mean(cov192):.3f} worst={min(cov192):.3f}")
