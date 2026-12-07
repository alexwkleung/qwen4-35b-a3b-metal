// head-requant <trunk.gguf> <type|ref> <out.f32> [imatrix.f32]
// Dequantize the trunk's output.weight (Q5_K) to f32; with a type, re-quantize it to that type with ggml's own
// quantizer (optionally weighted by an imatrix: n_embd f32 = mean squared head input per column) and dequantize
// again (RAW_OUT=<file>: also write the quantized bytes). Writes f32 [n_vocab][n_embd]. Used to test cheap shortlist heads offline (two-stage head, 2026-12-06).
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s trunk.gguf type|ref out.f32 [imatrix.f32]\n", argv[0]); return 1; }
    gguf_init_params ip = { /*no_alloc*/ true, nullptr };
    gguf_context * g = gguf_init_from_file(argv[1], ip);
    const int64_t ti = gguf_find_tensor(g, "output.weight"); if (ti < 0) return 1;
    const ggml_type st = gguf_get_tensor_type(g, ti);
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, ti), sz = gguf_get_tensor_size(g, ti);
    const int64_t ne0 = 2048, nrow = (int64_t) (sz / ggml_row_size(st, ne0));
    std::vector<uint8_t> raw(sz);
    FILE * f = fopen(argv[1], "rb"); fseeko(f, (off_t) off, SEEK_SET); fread(raw.data(), 1, sz, f); fclose(f);
    std::vector<float> w((size_t) ne0 * nrow);
    ggml_get_type_traits(st)->to_float(raw.data(), w.data(), (int64_t) w.size());
    fprintf(stderr, "output.weight %s %lld x %lld\n", ggml_type_name(st), (long long) nrow, (long long) ne0);
    if (strcmp(argv[2], "ref") != 0) {
        ggml_type t = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; i++) { const char * n = ggml_type_name((ggml_type) i); if (n && strcasecmp(n, argv[2]) == 0) t = (ggml_type) i; }
        if (t == GGML_TYPE_COUNT) { fprintf(stderr, "unknown type %s\n", argv[2]); return 1; }
        std::vector<float> im;
        if (argc > 4) { im.resize(ne0); FILE * fi = fopen(argv[4], "rb"); fread(im.data(), 4, ne0, fi); fclose(fi); }
        if (ggml_quantize_requires_imatrix(t) && im.empty()) { fprintf(stderr, "%s needs an imatrix\n", argv[2]); return 1; }
        ggml_quantize_init(t);
        std::vector<uint8_t> q(ggml_row_size(t, ne0) * nrow);
        ggml_quantize_chunk(t, w.data(), q.data(), 0, nrow, ne0, im.empty() ? nullptr : im.data());
        if (getenv("RAW_OUT")) { FILE * r = fopen(getenv("RAW_OUT"), "wb"); fwrite(q.data(), 1, q.size(), r); fclose(r); }
        ggml_get_type_traits(t)->to_float(q.data(), w.data(), (int64_t) w.size());
        fprintf(stderr, "-> %s, %.1f MiB\n", ggml_type_name(t), q.size() / 1048576.0);
    }
    FILE * o = fopen(argv[3], "wb"); fwrite(w.data(), 4, w.size(), o); fclose(o);
    return 0;
}
