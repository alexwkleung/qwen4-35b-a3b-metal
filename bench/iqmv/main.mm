// IQ2_XXS expert gate/up microbench (2026-12-09): stock llama.cpp kernel vs repacked layouts, Qwen4-35B-A3B decode shape
// (K 2048 -> N 512, 8 routed experts per token). Build/run: ./run.sh. Random weights, checked against a CPU dequant.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "tables.h"

static const uint32_t K = 2048, N = 512, SLOTS = 8;
static const uint32_t POOL = 64;   // experts per matrix in the pool (35 MB of gate+up, well past the 8 MB SLC)
static const uint32_t L = 240;     // layers per command buffer
static const uint32_t NB = K / 256, NB32 = K / 32;
static const size_t ROWB = NB * 66, EXPB = ROWB * N;

struct P { uint32_t K, N, nb01, estride; };

static float h2f(uint16_t h) { __fp16 x; memcpy(&x, &h, 2); return (float) x; }
static uint16_t f2h(float f) { __fp16 x = (__fp16) f; uint16_t h; memcpy(&h, &x, 2); return h; }

// CPU reference: row (e, n) of a stock-layout matrix . y
static double ref_dot(const uint8_t * W, uint32_t e, uint32_t n, const float * y) {
    const uint8_t * row = W + e * EXPB + n * ROWB;
    double acc = 0;
    for (uint32_t b = 0; b < NB; ++b) {
        const uint8_t * blk = row + b * 66;
        uint16_t dh; memcpy(&dh, blk, 2);
        const float d = h2f(dh);
        const uint16_t * qs = (const uint16_t *) (blk + 2);
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t * q2 = qs + 4 * ib;
            const uint8_t * aux8 = (const uint8_t *) q2;
            const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
            const double db = d * (0.5 + (aux32 >> 28)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *) &iq2xxs_grid[aux8[l]];
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j)
                    acc += db * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0 : 1.0) * y[b * 256 + ib * 32 + l * 8 + j];
            }
        }
    }
    return acc;
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        const int reps = argc > 1 ? atoi(argv[1]) : 7;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSString * dir = [[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent];
        NSString * src = [[NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"tables.metal"] encoding:NSUTF8StringEncoding error:nil]
                          stringByAppendingString:[NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"kernels.metal"] encoding:NSUTF8StringEncoding error:nil]];
        NSError * err = nil;
        MTLCompileOptions * opt = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto pso = [&](const char * name) {
            NSError * e = nil;
            id<MTLComputePipelineState> s = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:&e];
            if (!s) { fprintf(stderr, "pso %s: %s\n", name, e.localizedDescription.UTF8String); exit(1); }
            return s;
        };

        std::mt19937 rng(1234);
        std::uniform_int_distribution<int> ub(0, 255);
        std::normal_distribution<float> nd(0.f, 1.f);
        // weights: gate and up, stock layout, POOL experts each
        std::vector<uint8_t> Ws[2];
        for (int m = 0; m < 2; ++m) {
            Ws[m].resize(EXPB * POOL);
            for (size_t o = 0; o < Ws[m].size(); o += 66) {
                const uint16_t d = f2h(0.002f + 0.004f * (ub(rng) / 255.f));
                memcpy(&Ws[m][o], &d, 2);
                for (int i = 2; i < 66; ++i) Ws[m][o + i] = (uint8_t) ub(rng);
            }
        }
        // repacked
        std::vector<uint32_t> Q[2];
        std::vector<uint16_t> D[2];
        for (int m = 0; m < 2; ++m) {
            Q[m].resize((size_t) POOL * N * NB32 * 2);
            D[m].resize((size_t) POOL * N * NB);
            for (size_t r = 0; r < (size_t) POOL * N; ++r)
                for (uint32_t b = 0; b < NB; ++b) {
                    const uint8_t * blk = &Ws[m][r * ROWB + b * 66];
                    memcpy(&D[m][r * NB + b], blk, 2);
                    const uint16_t * qs = (const uint16_t *) (blk + 2);
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint16_t * q2 = qs + 4 * ib;
                        Q[m][(r * NB32 + b * 8 + ib) * 2 + 0] = q2[0] | ((uint32_t) q2[1] << 16);
                        Q[m][(r * NB32 + b * 8 + ib) * 2 + 1] = q2[2] | ((uint32_t) q2[3] << 16);
                    }
                }
        }
        std::vector<float> y(K);
        for (auto & v : y) v = nd(rng);
        std::vector<uint32_t> ids((size_t) L * SLOTS);
        for (uint32_t l = 0; l < L; ++l) {
            std::vector<uint32_t> perm(POOL);
            for (uint32_t i = 0; i < POOL; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (uint32_t s = 0; s < SLOTS; ++s) ids[l * SLOTS + s] = perm[s];
        }

        auto buf = [&](const void * p, size_t n) { return [dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> bWs[2] = {buf(Ws[0].data(), Ws[0].size()), buf(Ws[1].data(), Ws[1].size())};
        id<MTLBuffer> bQ[2]  = {buf(Q[0].data(), Q[0].size() * 4), buf(Q[1].data(), Q[1].size() * 4)};
        id<MTLBuffer> bD[2]  = {buf(D[0].data(), D[0].size() * 2), buf(D[1].data(), D[1].size() * 2)};
        id<MTLBuffer> by = buf(y.data(), K * 4);
        id<MTLBuffer> bids = buf(ids.data(), ids.size() * 4);
        id<MTLBuffer> bg = [dev newBufferWithLength:SLOTS * N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bu = [dev newBufferWithLength:SLOTS * N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bh = [dev newBufferWithLength:SLOTS * N * 4 options:MTLResourceStorageModeShared];
        P p = {K, N, (uint32_t) ROWB, (uint32_t) EXPB};

        id<MTLComputePipelineState> stock = pso("stock_mv"), sw = pso("swiglu");
        id<MTLCommandQueue> q = [dev newCommandQueue];

        struct Arm { std::string name; std::string k; int nr; int nsg; bool fused; bool stock; int kd = 0; };
        std::vector<Arm> arms = {
            {"stock (gate, up, swiglu)", "", 4, 2, false, true},
            {"rp nr4 tg  sep",  "rp_mv_4_tg", 4, 2, false, false},
            {"rp nr2 tg  sep",  "rp_mv_2_tg", 2, 2, false, false},
            {"rp nr8 tg  sep",  "rp_mv_8_tg", 8, 2, false, false},
            {"rp nr4 tg  sep nsg4", "rp_mv_4_tg", 4, 4, false, false},
            {"rp nr4 cst sep",  "rp_mv_4_c",  4, 2, false, false},
            {"rp nr4 tg  fused", "rp_gu_4_tg", 4, 2, true, false},
            {"rp nr2 tg  fused", "rp_gu_2_tg", 2, 2, true, false},
            {"rp nr2 tg  fused nsg4", "rp_gu_2_tg", 2, 4, true, false},
            {"rp nr4 cst fused", "rp_gu_4_c",  4, 2, true, false},
            {"rp nr4 stock-decode sep",   "rp_mv_4_tb", 4, 2, false, false},
            {"rp nr4 stock-decode fused", "rp_gu_4_tb", 4, 2, true, false},
            {"kapitsa-decode cst sep",   "kd_mv_c",  4, 2, false, false, 1},
            {"kapitsa-decode tg  sep",   "kd_mv_tg", 4, 2, false, false, 1},
            {"kapitsa-decode cst fused", "kd_gu_c",  4, 2, true,  false, 1},
        };
        std::vector<id<MTLComputePipelineState>> psos;
        for (auto & a : arms) psos.push_back(a.stock ? stock : pso(a.k.c_str()));
        if (getenv("IQMV_ONLY")) {  // e.g. IQMV_ONLY=kd: stock + the arms whose kernel name starts with it
            std::vector<Arm> a2; std::vector<id<MTLComputePipelineState>> p2;
            for (size_t i = 0; i < arms.size(); ++i)
                if (arms[i].stock || arms[i].k.rfind(getenv("IQMV_ONLY"), 0) == 0) { a2.push_back(arms[i]); p2.push_back(psos[i]); }
            arms = a2; psos = p2;
        }

        auto run = [&](size_t ai, uint32_t nl) -> double {
            const Arm & a = arms[ai];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (uint32_t l = 0; l < nl; ++l) {
                const NSUInteger io = (NSUInteger) l * SLOTS * 4;
                if (a.kd) {
                    [enc setComputePipelineState:psos[ai]];
                    [enc setBytes:&p length:sizeof p atIndex:0];
                    [enc setThreadgroupMemoryLength:256 * 8 atIndex:0];
                    if (a.fused) {
                        [enc setBuffer:bWs[0] offset:0 atIndex:1]; [enc setBuffer:bWs[1] offset:0 atIndex:2];
                        [enc setBuffer:by offset:0 atIndex:3]; [enc setBuffer:bh offset:0 atIndex:4];
                        [enc setBuffer:bids offset:io atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, SLOTS) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
                        [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bids offset:io atIndex:4];
                        for (int m = 0; m < 2; ++m) {
                            [enc setBuffer:bWs[m] offset:0 atIndex:1];
                            [enc setBuffer:(m ? bu : bg) offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, SLOTS) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:sw];
                        [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:bu offset:0 atIndex:1]; [enc setBuffer:bh offset:0 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(SLOTS * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else if (a.stock) {
                    [enc setComputePipelineState:stock];
                    [enc setBytes:&p length:sizeof p atIndex:0];
                    [enc setBuffer:by offset:0 atIndex:2];
                    [enc setBuffer:bids offset:io atIndex:4];
                    [enc setThreadgroupMemoryLength:256 * 8 + 128 atIndex:0];
                    for (int m = 0; m < 2; ++m) {
                        [enc setBuffer:bWs[m] offset:0 atIndex:1];
                        [enc setBuffer:(m ? bu : bg) offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, SLOTS) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:sw];
                    [enc setBuffer:bg offset:0 atIndex:0];
                    [enc setBuffer:bu offset:0 atIndex:1];
                    [enc setBuffer:bh offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(SLOTS * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:psos[ai]];
                    [enc setBytes:&p length:sizeof p atIndex:0];
                    [enc setThreadgroupMemoryLength:256 * 8 + 128 atIndex:0];
                    const NSUInteger ntg = (N + a.nr * a.nsg - 1) / (a.nr * a.nsg);
                    if (a.fused) {
                        [enc setBuffer:bQ[0] offset:0 atIndex:1]; [enc setBuffer:bD[0] offset:0 atIndex:2];
                        [enc setBuffer:bQ[1] offset:0 atIndex:3]; [enc setBuffer:bD[1] offset:0 atIndex:4];
                        [enc setBuffer:by offset:0 atIndex:5]; [enc setBuffer:bh offset:0 atIndex:6];
                        [enc setBuffer:bids offset:io atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, SLOTS) threadsPerThreadgroup:MTLSizeMake(32 * a.nsg, 1, 1)];
                    } else {
                        [enc setBuffer:by offset:0 atIndex:3]; [enc setBuffer:bids offset:io atIndex:5];
                        for (int m = 0; m < 2; ++m) {
                            [enc setBuffer:bQ[m] offset:0 atIndex:1]; [enc setBuffer:bD[m] offset:0 atIndex:2];
                            [enc setBuffer:(m ? bu : bg) offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, SLOTS) threadsPerThreadgroup:MTLSizeMake(32 * a.nsg, 1, 1)];
                        }
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [enc setComputePipelineState:sw];
                        [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:bu offset:0 atIndex:1]; [enc setBuffer:bh offset:0 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(SLOTS * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "cb error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / nl;
        };

        // correctness: one layer (ids of layer 0) per arm vs CPU
        std::vector<double> rg(SLOTS * N), ru(SLOTS * N), rh(SLOTS * N);
        for (uint32_t s = 0; s < SLOTS; ++s)
            for (uint32_t n = 0; n < N; ++n) {
                rg[s * N + n] = ref_dot(Ws[0].data(), ids[s], n, y.data());
                ru[s * N + n] = ref_dot(Ws[1].data(), ids[s], n, y.data());
                const double g = rg[s * N + n];
                rh[s * N + n] = g / (1 + std::exp(-g)) * ru[s * N + n];
            }
        bool ok = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            memset(bh.contents, 0, SLOTS * N * 4);
            run(ai, 1);
            const float * h = (const float *) bh.contents;
            double maxe = 0, maxr = 0;
            for (size_t i = 0; i < SLOTS * N; ++i) { maxe = std::max(maxe, std::fabs(h[i] - rh[i])); maxr = std::max(maxr, std::fabs(rh[i])); }
            const bool good = maxe <= 1e-4 * maxr + 1e-6;
            ok &= good;
            printf("check %-24s max|err| %.3g (max|h| %.3g) %s\n", arms[ai].name.c_str(), maxe, maxr, good ? "ok" : "FAIL");
        }
        if (!ok) return 1;
        if (reps == 0) return 0;

        const double mb = 2.0 * SLOTS * EXPB / 1e6;
        std::vector<std::vector<double>> t(arms.size());
        for (size_t ai = 0; ai < arms.size(); ++ai) run(ai, L);  // warm-up
        for (int r = 0; r < reps; ++r)
            for (size_t k = 0; k < arms.size(); ++k) {
                const size_t ai = (r % 2) ? arms.size() - 1 - k : k;  // ABBA-style alternation
                t[ai].push_back(run(ai, L));
            }
        printf("\n%u layers/cb, %d reps, gate+up %.2f MB/layer\n", L, reps, mb);
        const double base = [&] { auto v = t[0]; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }();
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            auto v = t[ai];
            std::sort(v.begin(), v.end());
            const double med = v[v.size() / 2];
            printf("%-26s median %7.1f us/layer (min %6.1f max %6.1f)  %5.1f GB/s  %+6.1f%% vs stock\n", arms[ai].name.c_str(),
                   med, v.front(), v.back(), mb / med * 1e3, (base / med - 1) * 100);
        }
    }
    return 0;
}
