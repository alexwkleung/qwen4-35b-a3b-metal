// route-dump: run a text file through the model in ubatches and write every token's routed experts per layer
// (the `ffn_moe_topk-<il>` ids) to a flat uint8 file: [n_tokens][n_moe_layers][n_used]. Forward only.
//   ROUTE_PROMPT=<text file> ROUTE_OUT=<out.bin> [ROUTE_NTOK=0 (all)] route-dump -m model.gguf --ple table -ngl 99 \
//     -c 4096 -ub 256 -b 256 -fa on
// (all tokens are outputs: the logits buffer is n_ubatch x n_vocab floats, ~250 MB at ub 256)
// The prompt is processed in independent windows of n_ctx tokens (cache cleared between windows).
// Aborts below kern.memorystatus_level ROUTE_MIN_LEVEL (default 15). Prints n_moe_layers and n_used on stderr.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <sys/sysctl.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

struct st_t { std::map<int, std::vector<uint8_t>> ub; int n_used = 0; int64_t nt = 0; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (st_t *) ud;
    bool want = strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    if (ask) return want;
    if (!want) return true;
    const int il = atoi(t->name + 13);
    const int64_t k = t->ne[0], nt = t->ne[1];
    GGML_ASSERT(t->type == GGML_TYPE_I32);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    auto & v = st->ub[il]; v.resize((size_t) k * nt);
    for (int64_t j = 0; j < nt; j++) for (int64_t i = 0; i < k; i++) {
        int32_t e; memcpy(&e, raw.data() + j*t->nb[1] + i*t->nb[0], 4);
        GGML_ASSERT(e >= 0 && e < 256);
        v[j*k + i] = (uint8_t) e;
    }
    st->n_used = (int) k; st->nt = nt;
    return true;
}
static int level() { int v = 100; size_t sz = sizeof v; sysctlbyname("kern.memorystatus_level", &v, &sz, nullptr, 0); return v; }

int main(int argc, char ** argv) {
    common_params params; common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char * pf = getenv("ROUTE_PROMPT"); const char * of = getenv("ROUTE_OUT");
    if (!pf || !of) { fprintf(stderr, "set ROUTE_PROMPT and ROUTE_OUT\n"); return 1; }
    const int ntok_max = getenv("ROUTE_NTOK") ? atoi(getenv("ROUTE_NTOK")) : 0;
    const int minl = getenv("ROUTE_MIN_LEVEL") ? atoi(getenv("ROUTE_MIN_LEVEL")) : 15;
    st_t st; params.cb_eval = cb; params.cb_eval_user_data = &st; params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * ctx = init->context(); if (!ctx) return 1;
    std::ifstream f(pf); std::stringstream ss; ss << f.rdbuf();
    auto toks = common_tokenize(ctx, ss.str(), true, true);
    if (ntok_max > 0 && (int) toks.size() > ntok_max) toks.resize(ntok_max);
    const int ub = llama_n_ubatch(ctx), nctx = llama_n_ctx(ctx);
    FILE * out = fopen(of, "wb"); if (!out) { perror(of); return 1; }
    int nlay = -1; long done = 0;
    for (size_t w = 0; w < toks.size(); w += nctx) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int wn = (int) std::min<size_t>(nctx, toks.size() - w);
        for (int i = 0; i < wn; i += ub) {
            if (level() < minl) { fprintf(stderr, "ABORT memory level %d\n", level()); fclose(out); return 2; }
            const int n = std::min(ub, wn - i);
            st.ub.clear();
            // every token is an output, so the last layer is not pruned to the output rows
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int j = 0; j < n; j++) {
                b.token[j] = toks[w + i + j]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
            }
            b.n_tokens = n;
            const int rc = llama_decode(ctx, b); llama_batch_free(b);
            if (rc) { fprintf(stderr, "decode failed\n"); return 1; }
            if (nlay < 0) { nlay = (int) st.ub.size(); fprintf(stderr, "n_moe_layers=%d n_used=%d\n", nlay, st.n_used); }
            GGML_ASSERT((int) st.ub.size() == nlay && st.nt == n);
            std::vector<uint8_t> row((size_t) nlay * st.n_used);
            for (int j = 0; j < n; j++) {
                int li = 0;
                for (auto & [il, v] : st.ub) { memcpy(row.data() + (size_t) li * st.n_used, v.data() + (size_t) j * st.n_used, st.n_used); li++; }
                fwrite(row.data(), 1, row.size(), out);
            }
            done += n;
        }
        fprintf(stderr, "tokens %ld / %zu, level %d\n", done, toks.size(), level());
    }
    fclose(out);
    fprintf(stderr, "DONE %ld tokens -> %s\n", done, of);
    return 0;
}
