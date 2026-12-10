// Output-head mat-vec kernel bench: full head (memory + arithmetic) and an in-cache slice (arithmetic only, the hot predictor).
// Usage: headmv <trunk.gguf> [rounds=9] [dump.bin]; env GGML_METAL_PREP picks the kernel. dump = logits for a bit compare.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
int main(int c, char ** v) {
    const int rounds = c > 2 ? atoi(v[2]) : 9; ggml_context * meta = nullptr; gguf_init_params gp = { true, &meta }; gguf_context * gg = gguf_init_from_file(v[1], gp); if (!gg) return 1;
    ggml_backend_t be = ggml_backend_metal_init(); ggml_init_params ip = { 16u << 20, nullptr, true }; ggml_context * cx = ggml_init(ip);
    ggml_tensor * t = ggml_get_tensor(meta, "output.weight"), * w = ggml_dup_tensor(cx, t), * y = ggml_new_tensor_1d(cx, GGML_TYPE_F32, t->ne[0]);
    const int nslice = 4096, rep = 64, full = 8; ggml_tensor * sl = ggml_view_2d(cx, w, w->ne[0], nslice, w->nb[1], 0);
    ggml_cgraph * g1 = ggml_new_graph(cx), * g2 = ggml_new_graph(cx); ggml_tensor * out = nullptr;
    for (int i = 0; i < full; i++) ggml_build_forward_expand(g1, out = ggml_mul_mat(cx, w, y));
    for (int i = 0; i < rep;  i++) ggml_build_forward_expand(g2, ggml_mul_mat(cx, sl, y));
    if (!ggml_backend_alloc_ctx_tensors(cx, be)) return 1;
    std::vector<char> b(ggml_nbytes(w)); FILE * f = fopen(v[1], "rb"); fseeko(f, gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, gguf_find_tensor(gg, "output.weight")), SEEK_SET);
    if (fread(b.data(), 1, b.size(), f) != b.size()) return 1; ggml_backend_tensor_set(w, b.data(), 0, b.size());
    std::mt19937 r(1); std::normal_distribution<float> nd; std::vector<float> x(w->ne[0]); for (auto & q : x) q = nd(r); ggml_backend_tensor_set(y, x.data(), 0, ggml_nbytes(y));
    std::vector<double> A, B;
    for (int i = 0; i < rounds + 2; i++) {
        int64_t a = ggml_time_us(); for (int k = 0; k < 4; k++) ggml_backend_graph_compute(be, g1); int64_t m = ggml_time_us(); for (int k = 0; k < 4; k++) ggml_backend_graph_compute(be, g2); int64_t e = ggml_time_us();
        if (i > 1) { A.push_back((m - a)/1e3/4/full); B.push_back((e - m)/1e3/4/rep*w->ne[1]/nslice); }
    }
    std::sort(A.begin(), A.end()); std::sort(B.begin(), B.end());
    printf("full %.3f ms (%.3f-%.3f)  in-cache, scaled to full %.3f ms (%.3f-%.3f)\n", A[A.size()/2], A[0], A.back(), B[B.size()/2], B[0], B.back());
    if (c > 3) { std::vector<float> o(w->ne[1]); ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out)); FILE * d = fopen(v[3], "wb"); fwrite(o.data(), 4, o.size(), d); fclose(d); }
}
