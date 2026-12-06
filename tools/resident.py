"""resident.py QUANT...: per-bucket bytes (experts / always-on / output / token_embd / MTP) of unsloth's Qwen4
shards, read from the GGUF headers over HTTP. Reuses the header parser of the author's gguf-mixture.py (not in
this repo): set GGUF_MIXTURE=<path to it>."""
import os, sys, re, collections, ast
if not os.environ.get("GGUF_MIXTURE"): sys.exit("set GGUF_MIXTURE to gguf-mixture.py (see the docstring)")
full = open(os.environ["GGUF_MIXTURE"]).read()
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
