// Dependent weight-sized reads on the GPU (2026-12-09): B bytes per dispatch, a barrier after each, no arithmetic beyond an add.
// pool = B: the same block every time (what an op benchmark that repeats one tensor sees; fits the SLC when small).
// pool = 1 / 3 GB: a different block every time (what the decode graph sees). GPU time per dispatch, median of REPS.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
static const char * SRC = R"(
#include <metal_stdlib>
using namespace metal;
// one 128-thread group reads 32 KB: 16 strided uint4 per thread, coalesced across the group
kernel void rd(device const uint4 * w [[buffer(0)]], device uint * out [[buffer(1)]], uint tg [[threadgroup_position_in_grid]],
               uint ti [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint si [[thread_index_in_simdgroup]]) {
    device const uint4 * p = w + tg * 2048 + ti;
    uint4 a = out[0] & 0;
    for (uint i = 0; i < 16; ++i) a += p[i * 128];
    const uint s = simd_sum(a.x + a.y + a.z + a.w);
    if (si == 0) out[1 + tg * 4 + sg] = s;
}
)";
int main(int argc, char ** argv) { @autoreleasepool {
    const int reps = argc > 1 ? atoi(argv[1]) : 9;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:nil error:&e];
    if (!lib) { fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&e];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const size_t MAXP = 3ull << 30;
    id<MTLBuffer> w = [dev newBufferWithLength:MAXP options:MTLResourceStorageModeShared];
    if (!w) { fprintf(stderr, "alloc failed\n"); return 1; }
    for (size_t o = 0; o < MAXP; o += 4) ((uint32_t *) w.contents)[o / 4] = (uint32_t) (o * 2654435761u);
    id<MTLBuffer> out = [dev newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
    std::mt19937_64 rng(7);
    printf("%10s %14s %14s %14s   (us per dispatch / GB/s)\n", "KB", "same block", "1 GB pool", "3 GB pool");
    for (size_t kb : {32, 128, 320, 576, 1152, 2208, 4608, 6912, 14144}) {
        const size_t B = kb / 32 * 32768; const int nd = (int) std::max<size_t>(40, std::min<size_t>(400, (400ull << 20) / B));
        printf("%10zu", B / 1024);
        for (size_t pool : {B, (size_t) 1 << 30, MAXP}) {
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [en setComputePipelineState:pso]; [en setBuffer:out offset:0 atIndex:1];
                for (int i = 0; i < nd; ++i) {
                    [en setBuffer:w offset:(pool == B ? 0 : (rng() % ((pool - B) / 16384)) * 16384) atIndex:0];
                    [en dispatchThreadgroups:MTLSizeMake(B / 32768, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
                t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / nd);
            }
            std::sort(t.begin(), t.end()); const double m = t[t.size() / 2];
            printf("  %7.1f /%5.1f", m, B / m / 1e3);
        }
        printf("\n"); fflush(stdout);
    }
} return 0; }
