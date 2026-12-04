#!/usr/bin/env python3
"""retype-float.py <src.gguf> <out.gguf> <f16|bf16> REGEX [REGEX ...]

Mini GGUF (src metadata minus split.*) with the matching F32 tensors cast to F16 or BF16 (round to nearest even).
llama-quantize never touches ffn_gate_inp (the MoE router), so this is how a router re-type is made; splice the
result with tools/splice.py.
"""
import os, re, sys
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
src, out, ty, *rx = sys.argv[1:]
rx = [re.compile(x) for x in rx]
r = GGUFReader(src)
w = GGUFWriter(out, arch=r.fields["general.architecture"].contents())
for name, f in r.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture" or name.startswith("split."):
        continue
    vt = f.types[0]; sub = f.types[-1] if vt == GGUFValueType.ARRAY else None
    w.add_key_value(name, f.contents(), vt, sub)
n = 0; err = 0.0
for t in r.tensors:
    if not any(x.search(t.name) for x in rx): continue
    assert t.tensor_type == GGMLQuantizationType.F32, t.name
    a = np.asarray(t.data, dtype=np.float32)
    if ty == "f16":
        b = a.astype(np.float16); w.add_tensor(t.name, b, raw_dtype=GGMLQuantizationType.F16)
        back = b.astype(np.float32)
    else:
        u = a.view(np.uint32); u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        w.add_tensor(t.name, u, raw_shape=u.shape, raw_dtype=GGMLQuantizationType.BF16)
        back = (u.astype(np.uint32) << 16).view(np.float32)
    err = max(err, float(np.sqrt(np.mean((back - a) ** 2)) / np.sqrt(np.mean(a ** 2))))
    n += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
print(f"{out}: {n} tensors -> {ty}, worst rel RMS rounding error {err:.2e}")
