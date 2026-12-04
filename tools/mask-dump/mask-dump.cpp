// mask-dump: decode a long prompt in ubatches; on the LAST ubatch capture every QSA layer's `indexer_sel`
// mask (F16 [n_kv, n_tokens], 0 = kept, -inf = dropped) and report how many FA tiles are fully masked
// (= skippable by Metal's flash_attn_ext_blk pre-pass) for several (tokens x cells) tile shapes.
//   MASK_PROMPT=<text file> MASK_NTOK=16384 mask-dump -m model.gguf -ngl 99 -c 20480 -ub 512 -b 512 -fa on -ctk q4_0 -ctv q4_0
// Aborts below kern.memorystatus_level MASK_MIN_LEVEL (default 15).
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <sys/sysctl.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

struct st_t { bool capture = false; int n_layers = 0; std::vector<double> dens; };
static const int SHAPES[][2] = {{8,64},{4,64},{2,64},{1,64},{1,32},{8,32},{1,16}};
static const int NS = sizeof(SHAPES)/sizeof(SHAPES[0]);
static double skip_sum[NS]; static long tiles_sum[NS];

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (st_t *) ud;
    bool want = st->capture && strncmp(t->name, "indexer_sel-", 12) == 0;
    if (ask) return want;
    if (!want) return true;
    const int64_t nkv = t->ne[0], nt = t->ne[1];
    std::vector<ggml_fp16_t> m((size_t) nkv*nt);
    ggml_backend_tensor_get(t, m.data(), 0, m.size()*sizeof(ggml_fp16_t));
    std::vector<uint8_t> keep(m.size());
    long kept = 0;
    for (size_t i = 0; i < m.size(); i++) { keep[i] = std::isfinite(ggml_fp16_to_fp32(m[i])); kept += keep[i]; }
    st->dens.push_back((double) kept / m.size());
    char line[512]; int o = snprintf(line, sizeof line, "%-16s nkv=%lld nt=%lld kept/tok=%.0f dens=%.4f |", t->name,
                                     (long long) nkv, (long long) nt, (double) kept/nt, (double) kept/m.size());
    for (int s = 0; s < NS; s++) {
        int Q = SHAPES[s][0], C = SHAPES[s][1]; long tiles = 0, empty = 0;
        for (int64_t q0 = 0; q0 < nt; q0 += Q) for (int64_t c0 = 0; c0 < nkv; c0 += C) {
            bool any = false;
            for (int64_t q = q0; q < std::min<int64_t>(q0+Q, nt) && !any; q++)
                for (int64_t c = c0; c < std::min<int64_t>(c0+C, nkv); c++) if (keep[q*nkv + c]) { any = true; break; }
            tiles++; empty += !any;
        }
        skip_sum[s] += (double) empty/tiles; tiles_sum[s]++;
        o += snprintf(line+o, sizeof line - o, " %dx%d:%.3f", Q, C, (double) empty/tiles);
    }
    fprintf(stdout, "%s\n", line); fflush(stdout);
    return true;
}
static int level() { int v = 100; size_t sz = sizeof v; sysctlbyname("kern.memorystatus_level", &v, &sz, nullptr, 0); return v; }

int main(int argc, char ** argv) {
    common_params params; common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char * pf = getenv("MASK_PROMPT"); if (!pf) { fprintf(stderr, "set MASK_PROMPT\n"); return 1; }
    const int ntok = getenv("MASK_NTOK") ? atoi(getenv("MASK_NTOK")) : 16384;
    const int minl = getenv("MASK_MIN_LEVEL") ? atoi(getenv("MASK_MIN_LEVEL")) : 15;
    st_t st; params.cb_eval = cb; params.cb_eval_user_data = &st; params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * ctx = init->context(); if (!ctx) return 1;
    std::ifstream f(pf); std::stringstream ss; ss << f.rdbuf();
    auto toks = common_tokenize(ctx, ss.str(), true, true);
    if ((int) toks.size() < ntok) { fprintf(stderr, "prompt has only %zu tokens\n", toks.size()); return 1; }
    toks.resize(ntok);
    const int ub = llama_n_ubatch(ctx);
    for (int i = 0; i < ntok; i += ub) {
        if (level() < minl) { fprintf(stderr, "ABORT memory level %d\n", level()); return 2; }
        int n = std::min(ub, ntok - i);
        st.capture = (i + n >= ntok);
        if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, n))) { fprintf(stderr, "decode failed at %d\n", i); return 1; }
    }
    printf("MEAN over %d layers:", (int) tiles_sum[0]);
    for (int s = 0; s < NS; s++) printf(" %dx%d:%.3f", SHAPES[s][0], SHAPES[s][1], skip_sum[s]/tiles_sum[s]);
    printf("\n"); return 0;
}
