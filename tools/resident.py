import sys, re, collections, ast
full = open('/Volumes/SanDisk/llm-models/gguf-mixture.py').read()
g = {}
exec(full[:full.index('\nfor label, url in')], g)          # fetch/R/skipval/parse/classify
i = full.index('BLK={'); j = full.index('\nprint(', i)
exec(full[i:j], g)                                           # BLK + nbytes
B='https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main'
for q in sys.argv[1:]:
    agg = collections.Counter()
    for name, dims, typ in g['parse'](f'{B}/{q}/Qwen4-35B-A3B-{q}-00001-of-00002.gguf'):
        m = re.match(r'blk\.(\d+)\.', name)
        k = ('mtp' if m and int(m.group(1)) == 40 else 'experts' if '_exps' in name
             else 'tok_embd' if name.startswith('token_embd') else 'output' if name.startswith('output.') else 'always_on')
        agg[k] += g['nbytes'](dims, typ)
    res = sum(agg.values()) - agg['mtp'] - agg['tok_embd']
    print(f"{q:11s} " + "  ".join(f"{k}={agg[k]/2**30:.2f}" for k in ('experts','always_on','output','tok_embd','mtp')) + f"   => resident ~{res/2**30:.2f} GiB")
