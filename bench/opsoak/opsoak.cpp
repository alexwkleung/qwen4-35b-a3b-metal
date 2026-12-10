// Which decode matmuls slow down most when the chip is hot. Loads real weights from the trunk GGUF and cycles through the decode matmul groups,
// REPS tokens' worth of each per cycle (so the heat has decode's mix), for SECONDS without pausing. One graph per group, kernels serialized.
// Usage: GGML_METAL_CONCURRENCY_DISABLE=1 opsoak <trunk.gguf> [seconds=480] [reps=12] [window=15] ; prints ms per token-equivalent per group and window.
// Controls: "alu" = one small in-cache tensor over and over (arithmetic only), "mem" = F32 mat-vec over 512 MB (almost only reads).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
struct group { std::string name, suffix; ggml_type type; int maxl; double ntok; std::vector<ggml_tensor *> w; ggml_cgraph * gf; int nops; std::vector<double> t; double bytes; };
int main(int c, char ** v) {
    const double secs = c > 2 ? atof(v[2]) : 480; const int reps = c > 3 ? atoi(v[3]) : 12; const double win = c > 4 ? atof(v[4]) : 15;
    // suffix, type, layers loaded (experts: a subset), ops per token
    std::vector<group> G = {
        {"qkv_gate q4_K",   "attn_qkv_gate",       GGML_TYPE_Q4_K,    99, 30}, {"ssm_out q6_K",     "ssm_out",        GGML_TYPE_Q6_K,    99, 30},
        {"attn_q q6_K",     "attn_q",              GGML_TYPE_Q6_K,    99, 10}, {"attn_out q6_K",    "attn_output",    GGML_TYPE_Q6_K,    99, 10},
        {"head q2_K",       "output",              GGML_TYPE_Q2_K,    99, 1},  {"hc_down q8_0",     "hc_ffn_down_inject", GGML_TYPE_Q8_0, 99, 80},
        {"hc_up q4_K",      "hc_ffn_up",           GGML_TYPE_Q4_K,    99, 80}, {"shexp up q8_0",    "ffn_up_shexp",   GGML_TYPE_Q8_0,    99, 80},
        {"shexp down q8_0", "ffn_down_shexp",      GGML_TYPE_Q8_0,    99, 40}, {"router bf16",      "ffn_gate_inp",   GGML_TYPE_BF16,    99, 40},
        {"exp g/u iq2_xxs", "ffn_gate_exps",       GGML_TYPE_IQ2_XXS,  8, 48}, {"exp down iq2_xs",  "ffn_down_exps",  GGML_TYPE_IQ2_XS,   8, 24},
        {"exp g/u iq2_xs",  "ffn_gate_exps",       GGML_TYPE_IQ2_XS,   4, 16}, {"exp g/u iq2_s",    "ffn_gate_exps",  GGML_TYPE_IQ2_S,    4, 16},
        {"exp down iq2_s",  "ffn_down_exps",       GGML_TYPE_IQ2_S,    4, 8},  {"exp down iq3_xxs", "ffn_down_exps",  GGML_TYPE_IQ3_XXS,  4, 8},
        {"CTL alu",         "ffn_up_shexp",        GGML_TYPE_Q8_0,     1, 40}, {"CTL mem f32",      "",               GGML_TYPE_F32,      1, .2}};
    ggml_context * meta = nullptr; gguf_init_params gp = { true, &meta }; gguf_context * gg = gguf_init_from_file(v[1], gp); if (!gg) return 1;
    ggml_backend_t be = ggml_backend_metal_init(); ggml_init_params ip = { 64u << 20, nullptr, true }; ggml_context * cw = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, size_t>> load;
    for (auto & g : G) {
        if (g.suffix.empty()) { g.w.push_back(ggml_new_tensor_2d(cw, GGML_TYPE_F32, 8192, 16384)); continue; }
        for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
            std::string n = t->name; if (n.rfind("blk.40.", 0) == 0 || t->type != g.type || (int) g.w.size() >= g.maxl) continue;
            const size_t d = n.rfind("blk.", 0) == 0 ? n.find('.', 4) + 1 : 0;
            if (n.substr(d) != g.suffix + ".weight") continue;
            ggml_tensor * x = ggml_dup_tensor(cw, t); g.w.push_back(x);
            load.push_back({x, gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, gguf_find_tensor(gg, t->name))});
        }
        if (g.w.empty()) { fprintf(stderr, "no tensors for %s\n", g.name.c_str()); return 1; }
    }
    // inputs: one vector per width (x8 rows for expert down), 64 random expert choices
    std::map<int64_t, ggml_tensor *> in; std::vector<ggml_tensor *> ids;
    for (auto & g : G) { const int64_t w = g.w[0]->ne[0]; if (!in.count(w)) in[w] = ggml_new_tensor_3d(cw, GGML_TYPE_F32, w, 8, 1); }
    for (int i = 0; i < 64; i++) ids.push_back(ggml_new_tensor_2d(cw, GGML_TYPE_I32, 8, 1));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be); if (!buf) return 1;
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    FILE * f = fopen(v[1], "rb"); std::vector<char> tmp;
    for (auto & [t, off] : load) { tmp.resize(ggml_nbytes(t)); fseeko(f, off, SEEK_SET); if (fread(tmp.data(), 1, tmp.size(), f) != tmp.size()) return 1; ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size()); }
    tmp = {}; std::mt19937 rng(1); std::normal_distribution<float> nd;
    for (auto & [w, t] : in) { std::vector<float> x(ggml_nelements(t)); for (auto & y : x) y = nd(rng); ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t)); }
    for (auto * t : ids) { std::vector<int> p(256); for (int i = 0; i < 256; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng); ggml_backend_tensor_set(t, p.data(), 0, 32); }
    for (auto & g : G) ggml_backend_buffer_get_size(buf);
    size_t nid = 0;
    for (auto & g : G) {
        ggml_init_params p2 = { ggml_tensor_overhead()*8192 + ggml_graph_overhead_custom(4096, false), nullptr, true }; ggml_context * cg = ggml_init(p2);
        g.gf = ggml_new_graph_custom(cg, 4096, false); g.nops = std::max(1, (int) (g.ntok*reps)); g.bytes = 0;
        for (int i = 0; i < g.nops; i++) {
            ggml_tensor * w = g.w[i % g.w.size()], * x = in[w->ne[0]]; const bool ex = w->ne[2] > 1;
            ggml_tensor * b = ex && w->ne[0] == 512 ? x : ggml_view_3d(cg, x, w->ne[0], 1, 1, x->nb[1], x->nb[2], 0);
            ggml_build_forward_expand(g.gf, ex ? ggml_mul_mat_id(cg, w, b, ids[nid++ % 64]) : ggml_mul_mat(cg, w, b));
            g.bytes += ex ? ggml_nbytes(w)*8./256 : ggml_nbytes(w);
        }
        if (!ggml_backend_alloc_ctx_tensors(cg, be)) return 1;
    }
    printf("loaded %.2f GiB; columns: ms per token (median per window)\n%5s", ggml_backend_buffer_get_size(buf)/1073741824., "t"); 
    for (auto & g : G) printf("\t%s", g.name.c_str()); printf("\n"); fflush(stdout);
    for (int i = 0; i < 2; i++) for (auto & g : G) ggml_backend_graph_compute(be, g.gf);      // compile pipelines, touch pages
    const double t0 = ggml_time_us()/1e6; double tw = t0;
    for (;;) {
        for (auto & g : G) { const int64_t a = ggml_time_us(); if (ggml_backend_graph_compute(be, g.gf) != GGML_STATUS_SUCCESS) return 1; g.t.push_back((ggml_time_us() - a)/1e3*g.ntok/g.nops); }
        const double now = ggml_time_us()/1e6;
        if (now - tw >= win) {
            printf("%5.0f", now - t0); for (auto & g : G) { std::sort(g.t.begin(), g.t.end()); printf("\t%.3f", g.t[g.t.size()/2]); g.t.clear(); } printf("\n"); fflush(stdout); tw = now;
            if (now - t0 >= secs) break;
        }
    }
    printf("MB"); for (auto & g : G) printf("\t%.1f", g.bytes/g.nops*g.ntok/1e6); printf("\n");
    fflush(stdout); _Exit(0);   // skip the Metal device teardown, which asserts on buffers still alive
}
