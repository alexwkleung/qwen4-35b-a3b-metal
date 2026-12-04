#!/usr/bin/env python3
"""extract.py <src.gguf> <out.gguf> REGEX [REGEX ...]

Write a mini GGUF holding the src file's metadata (minus split.*) and only the tensors whose name matches one
of the regexes (re.search), bytes copied unchanged. Used to feed a handful of Q8_0 tensors to llama-quantize
(which only reads the tensors present) so they can be re-typed with llama.cpp's own quantizer and then
spliced into the publisher's file (tools/splice.py). Streams tensor data; peak RAM ~ the largest tensor.
"""
import os, re, sys
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, out, *rx = sys.argv[1:]
rx = [re.compile(x) for x in rx]
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(out, arch=arch)
for name, f in r.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture" or name.startswith("split."):
        continue
    vt = f.types[0]
    sub = f.types[-1] if vt == GGUFValueType.ARRAY else None
    w.add_key_value(name, f.contents(), vt, sub)
picked = [t for t in r.tensors if any(x.search(t.name) for x in rx)]
for t in picked:
    w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
print(f"{out}: {len(picked)} tensors, {sum(t.n_bytes for t in picked)/2**20:.1f} MiB")
