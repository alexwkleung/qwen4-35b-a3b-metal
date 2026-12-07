#!/usr/bin/env python3
"""head-files.py <trunk.gguf> <q2k.raw> <exact-head.gguf> <donor.gguf> -- the two-stage head's files (patch 0010).

exact-head.gguf: the trunk's own output.weight (Q5_K), bytes unchanged, alone in a GGUF (LLAMA_HEAD_EXACT).
donor.gguf:      output.weight as Q2_K from <q2k.raw> (head-requant RAW_OUT=, imatrix data/head-imatrix-public.f32),
                 for tools/splice.py to put into the trunk in place of the Q5_K head.
"""
import os, sys
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llama.cpp", "gguf-py")))
import numpy as np
import gguf

TRUNK, RAW, EXACT, DONOR = sys.argv[1:5]
t = next(x for x in gguf.GGUFReader(TRUNK).tensors if x.name == "output.weight")
assert t.tensor_type == gguf.GGMLQuantizationType.Q5_K, t.tensor_type


def write(path, data, qtype):
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("output.weight", data, raw_dtype=qtype)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


write(EXACT, np.asarray(t.data), t.tensor_type)
write(DONOR, np.fromfile(RAW, np.uint8).reshape(t.data.shape[0], -1), gguf.GGMLQuantizationType.Q2_K)
