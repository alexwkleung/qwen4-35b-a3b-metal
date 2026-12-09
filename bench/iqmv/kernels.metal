// IQ2_XXS expert mat-vec microbench (2026-12-09). Prepended at runtime with tables.metal.
// stock_mv: llama.cpp's kernel_mul_mv_iq2_xxs_f32_impl (non-split, nr0 4, nsg 2) with the mul_mv_id expert offset.
// rp_*:     the same arithmetic on a repacked layout: Q = one uint2 per 32-value sub-block (4 grid bytes | signs+scale),
//           D = one half per 256-value block, rows contiguous. Only the memory layout (and optionally the table space)
//           differs from stock, so a timing gap is the access pattern.
#include <metal_stdlib>
using namespace metal;

struct block_iq2_xxs { half d; ushort qs[32]; };

struct P { uint K; uint N; uint nb01; uint estride; };

kernel void stock_mv(constant P & p [[buffer(0)]], device const char * W [[buffer(1)]], device const float * y [[buffer(2)]],
                     device float * dst [[buffer(3)]], device const uint * ids [[buffer(4)]],
                     threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                     ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = 2;
    const int nr0 = 4;
    const int nb32 = (p.K / 256) * 8;
    const int first_row = (tgpig.x * NSG + sgitg) * nr0;
    const uint slot = tgpig.z;
    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (W + (ulong) first_row * p.nb01 + (ulong) ids[slot] * p.estride);
    float yl[32];
    float sumf[nr0] = {0.f};
    threadgroup ulong * svalues = (threadgroup ulong *) shmem;
    threadgroup uchar * ssigns  = (threadgroup uchar *) (svalues + 256);
    {
        int pos = (32 * sgitg + tiisg) * 4;
        for (int i = 0; i < 4; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        pos = (32 * sgitg + tiisg) * 2;
        for (int i = 0; i < 2; ++i) ssigns[pos + i] = ksigns_iq2xs[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const short ix = tiisg;
    device const float * y4 = y + 32 * ix;
    for (int ib32 = ix; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];
        const int ibl = ib32 / 8;
        const int ib  = ib32 % 8;
        device const block_iq2_xxs * xr = x + ibl;
        device const ushort * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;
        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            device const uchar * aux8 = (device const uchar *) q2;
            const uint aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));
            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uchar * grid = (const threadgroup uchar *) (svalues + aux8[l]);
                const uchar signs = ssigns[(aux32 >> 7 * l) & 127];
                for (short j = 0; j < 8; ++j) sum += yl[8 * l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            sumf[row] += d * sum;
            dh += p.nb01 / 2;
            q2 += p.nb01 / 2;
        }
        y4 += 32 * 32;
    }
    device float * d = dst + slot * p.N;
    for (int row = 0; row < nr0 && first_row + row < (int) p.N; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) d[first_row + row] = s * 0.25f;
    }
}

kernel void swiglu(device const float * g [[buffer(0)]], device const float * u [[buffer(1)]], device float * h [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    const float x = g[i];
    h[i] = x / (1.0f + exp(-x)) * u[i];
}

// table loads: TG = threadgroup copies (as stock), C = constant address space
template <typename GT, typename ST>
inline float rp_sub(uint2 q, half dh, thread const float * yl, GT grid, ST signs) {
    const float d = (float) dh * (0.5f + (q.y >> 28));
    float sum = 0;
    for (short l = 0; l < 4; ++l) {
        const ulong g = grid[(q.x >> (8 * l)) & 255];
        const uchar s = signs[(q.y >> (7 * l)) & 127];
        for (short j = 0; j < 8; ++j) {
            const float w = float((g >> (8 * j)) & 255);
            sum += yl[8 * l + j] * w * ((s >> j) & 1 ? -1.f : 1.f);
        }
    }
    return d * sum;
}

inline void rp_load_y(device const float * y, uint j, thread float * yl) {
    device const float4 * y4 = (device const float4 *) (y + 32 * j);
    for (short i = 0; i < 8; ++i) {
        const float4 v = y4[i];
        yl[4 * i + 0] = v.x; yl[4 * i + 1] = v.y; yl[4 * i + 2] = v.z; yl[4 * i + 3] = v.w;
    }
}

#define RP_TABLES(TGT)                                                                              \
    threadgroup ulong * sv = (threadgroup ulong *) shmem;                                          \
    threadgroup uchar * ss = (threadgroup uchar *) (sv + 256);                                     \
    if (TGT) {                                                                                     \
        for (uint i = tid; i < 256; i += ntg) sv[i] = iq2xxs_grid[i];                              \
        for (uint i = tid; i < 128; i += ntg) ss[i] = ksigns_iq2xs[i];                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                           \
    }

#define RP_ARGS                                                                                    \
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],     \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],       \
    ushort nsg [[simdgroups_per_threadgroup]], ushort tid [[thread_index_in_threadgroup]],         \
    uint3 ntg3 [[threads_per_threadgroup]]

template <int NR, bool TGT>
inline void rp_mv_body(constant P & p, device const uint2 * Q, device const half * D, device const float * y,
                       device float * dst, device const uint * ids, threadgroup char * shmem, uint3 tgpig,
                       ushort lane, ushort sg, ushort nsg, ushort tid, ushort ntg) {
    RP_TABLES(TGT)
    const uint slot = tgpig.z;
    const uint n0 = (tgpig.x * nsg + sg) * NR;
    if (n0 >= p.N) return;
    const uint KB32 = p.K / 32, KB = p.K / 256;
    const ulong rb = (ulong) ids[slot] * p.N + n0;
    float sumf[NR] = {0.f};
    float yl[32];
    for (uint j = lane; j < KB32; j += 32) {
        rp_load_y(y, j, yl);
        for (short r = 0; r < NR; ++r) {
            const uint2 q = Q[(rb + r) * KB32 + j];
            const half dh = D[(rb + r) * KB + j / 8];
            sumf[r] += TGT ? rp_sub(q, dh, yl, (const threadgroup ulong *) sv, (const threadgroup uchar *) ss)
                           : rp_sub(q, dh, yl, iq2xxs_grid, ksigns_iq2xs);
        }
    }
    for (short r = 0; r < NR; ++r) {
        const float s = simd_sum(sumf[r]);
        if (lane == 0) dst[slot * p.N + n0 + r] = s * 0.25f;
    }
}

// gate + up + SwiGLU in one dispatch
template <int NR, bool TGT>
inline void rp_gu_body(constant P & p, device const uint2 * Qg, device const half * Dg, device const uint2 * Qu,
                       device const half * Du, device const float * y, device float * h, device const uint * ids,
                       threadgroup char * shmem, uint3 tgpig, ushort lane, ushort sg, ushort nsg, ushort tid, ushort ntg) {
    RP_TABLES(TGT)
    const uint slot = tgpig.z;
    const uint n0 = (tgpig.x * nsg + sg) * NR;
    if (n0 >= p.N) return;
    const uint KB32 = p.K / 32, KB = p.K / 256;
    const ulong rb = (ulong) ids[slot] * p.N + n0;
    float sg_[NR] = {0.f}, su[NR] = {0.f};
    float yl[32];
    for (uint j = lane; j < KB32; j += 32) {
        rp_load_y(y, j, yl);
        for (short r = 0; r < NR; ++r) {
            const ulong o = (rb + r) * KB32 + j, od = (rb + r) * KB + j / 8;
            const uint2 qg = Qg[o], qu = Qu[o];
            const half dg = Dg[od], du = Du[od];
            if (TGT) {
                sg_[r] += rp_sub(qg, dg, yl, (const threadgroup ulong *) sv, (const threadgroup uchar *) ss);
                su[r]  += rp_sub(qu, du, yl, (const threadgroup ulong *) sv, (const threadgroup uchar *) ss);
            } else {
                sg_[r] += rp_sub(qg, dg, yl, iq2xxs_grid, ksigns_iq2xs);
                su[r]  += rp_sub(qu, du, yl, iq2xxs_grid, ksigns_iq2xs);
            }
        }
    }
    for (short r = 0; r < NR; ++r) {
        const float g = simd_sum(sg_[r]) * 0.25f;
        const float u = simd_sum(su[r]) * 0.25f;
        if (lane == 0) h[slot * p.N + n0 + r] = g / (1.0f + exp(-g)) * u;
    }
}

#define RP_MV(NAME, NR, TGT)                                                                                   \
kernel void NAME(constant P & p [[buffer(0)]], device const uint2 * Q [[buffer(1)]], device const half * D [[buffer(2)]], \
                 device const float * y [[buffer(3)]], device float * dst [[buffer(4)]], device const uint * ids [[buffer(5)]], \
                 RP_ARGS) { rp_mv_body<NR, TGT>(p, Q, D, y, dst, ids, shmem, tgpig, lane, sg, nsg, tid, (ushort) ntg3.x); }

#define RP_GU(NAME, NR, TGT)                                                                                   \
kernel void NAME(constant P & p [[buffer(0)]], device const uint2 * Qg [[buffer(1)]], device const half * Dg [[buffer(2)]], \
                 device const uint2 * Qu [[buffer(3)]], device const half * Du [[buffer(4)]],                   \
                 device const float * y [[buffer(5)]], device float * h [[buffer(6)]], device const uint * ids [[buffer(7)]], \
                 RP_ARGS) { rp_gu_body<NR, TGT>(p, Qg, Dg, Qu, Du, y, h, ids, shmem, tgpig, lane, sg, nsg, tid, (ushort) ntg3.x); }

RP_MV(rp_mv_2_tg, 2, true)
RP_MV(rp_mv_4_tg, 4, true)
RP_MV(rp_mv_8_tg, 8, true)
RP_MV(rp_mv_4_c,  4, false)
RP_GU(rp_gu_2_tg, 2, true)
RP_GU(rp_gu_4_tg, 4, true)
RP_GU(rp_gu_4_c,  4, false)

// stock's decode exactly (bytes from the threadgroup grid copy, kmask sign test); only the layout differs
inline float rp_sub_b(uint2 q, half dh, thread const float * yl, const threadgroup ulong * sv, const threadgroup uchar * ss) {
    const float d = (float) dh * (0.5f + (q.y >> 28));
    const uchar4 aux8 = as_type<uchar4>(q.x);
    float sum = 0;
    for (short l = 0; l < 4; ++l) {
        const threadgroup uchar * grid = (const threadgroup uchar *) (sv + aux8[l]);
        const uchar signs = ss[(q.y >> 7 * l) & 127];
        for (short j = 0; j < 8; ++j) sum += yl[8 * l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
    }
    return d * sum;
}

kernel void rp_mv_4_tb(constant P & p [[buffer(0)]], device const uint2 * Q [[buffer(1)]], device const half * D [[buffer(2)]],
                       device const float * y [[buffer(3)]], device float * dst [[buffer(4)]], device const uint * ids [[buffer(5)]],
                       RP_ARGS) {
    const ushort ntg = (ushort) ntg3.x;
    RP_TABLES(true)
    const uint slot = tgpig.z;
    const uint n0 = (tgpig.x * nsg + sg) * 4;
    if (n0 >= p.N) return;
    const uint KB32 = p.K / 32, KB = p.K / 256;
    const ulong rb = (ulong) ids[slot] * p.N + n0;
    float sumf[4] = {0.f};
    float yl[32];
    for (uint j = lane; j < KB32; j += 32) {
        device const float * y4 = y + 32 * j;
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];
        for (short r = 0; r < 4; ++r) sumf[r] += rp_sub_b(Q[(rb + r) * KB32 + j], D[(rb + r) * KB + j / 8], yl, sv, ss);
    }
    for (short r = 0; r < 4; ++r) { const float s = simd_sum(sumf[r]); if (lane == 0) dst[slot * p.N + n0 + r] = s * 0.25f; }
}

kernel void rp_gu_4_tb(constant P & p [[buffer(0)]], device const uint2 * Qg [[buffer(1)]], device const half * Dg [[buffer(2)]],
                       device const uint2 * Qu [[buffer(3)]], device const half * Du [[buffer(4)]],
                       device const float * y [[buffer(5)]], device float * h [[buffer(6)]], device const uint * ids [[buffer(7)]],
                       RP_ARGS) {
    const ushort ntg = (ushort) ntg3.x;
    RP_TABLES(true)
    const uint slot = tgpig.z;
    const uint n0 = (tgpig.x * nsg + sg) * 4;
    if (n0 >= p.N) return;
    const uint KB32 = p.K / 32, KB = p.K / 256;
    const ulong rb = (ulong) ids[slot] * p.N + n0;
    float a[4] = {0.f}, b[4] = {0.f};
    float yl[32];
    for (uint j = lane; j < KB32; j += 32) {
        device const float * y4 = y + 32 * j;
        for (short i = 0; i < 32; ++i) yl[i] = y4[i];
        for (short r = 0; r < 4; ++r) {
            const ulong o = (rb + r) * KB32 + j, od = (rb + r) * KB + j / 8;
            a[r] += rp_sub_b(Qg[o], Dg[od], yl, sv, ss);
            b[r] += rp_sub_b(Qu[o], Du[od], yl, sv, ss);
        }
    }
    for (short r = 0; r < 4; ++r) {
        const float g = simd_sum(a[r]) * 0.25f, u = simd_sum(b[r]) * 0.25f;
        if (lane == 0) h[slot * p.N + n0 + r] = g / (1.0f + exp(-g)) * u;
    }
}

// ---- Kapitsa's IQ2_XXS decode (nace-ai/kapitsa src/kernels/iq.h, nh_x2_*), on stock's layout ----
// A grid byte m (8/25/43) read as fp16 bits is the subnormal m * 2^-24; the 8 signs (7 stored + parity) are spread into
// the halves' sign bits by one multiply each; the sub-block scale (0.5 + s) / 4 is the subnormal (2s + 1) 2^-24 times
// 2^-3, so results are scaled by 2^45 at the end.
inline uint4 kd_dec8(uint2 G, uint s7) {
    const uint lo_m = (s7 * 0x20408010u) & 0x80808080u;
    const uint hi_m = ((s7 * 0x02040800u) | (popcount(s7) << 7)) & 0x80808080u;
    const uint lo = G.x ^ lo_m, hi = G.y ^ hi_m;
    const uint M = 0x807F807Fu;
    return uint4(lo & M, rotate(lo, 24u) & M, hi & M, rotate(hi, 24u) & M);
}
inline float kd_fma8(uint4 w, float4 xa, float4 xb, float d) {
    const half2 w0 = as_type<half2>(w.x), w1 = as_type<half2>(w.y), w2 = as_type<half2>(w.z), w3 = as_type<half2>(w.w);
    d = fma(float(w0.x), xa.x, d); d = fma(float(w1.x), xa.y, d); d = fma(float(w0.y), xa.z, d); d = fma(float(w1.y), xa.w, d);
    d = fma(float(w2.x), xb.x, d); d = fma(float(w3.x), xb.y, d); d = fma(float(w2.y), xb.z, d); d = fma(float(w3.y), xb.w, d);
    return d;
}
template <typename GT>
inline float kd_dot32(uint2 aux, thread const float4 * xv, GT gt) {
    float d = kd_fma8(kd_dec8(gt[aux.x & 0xFFu], extract_bits(aux.y, 0, 7)), xv[0], xv[1], 0.0f);
    d = kd_fma8(kd_dec8(gt[extract_bits(aux.x, 8, 8)], extract_bits(aux.y, 7, 7)), xv[2], xv[3], d);
    d = kd_fma8(kd_dec8(gt[extract_bits(aux.x, 16, 8)], extract_bits(aux.y, 14, 7)), xv[4], xv[5], d);
    return kd_fma8(kd_dec8(gt[aux.x >> 24], extract_bits(aux.y, 21, 7)), xv[6], xv[7], d);
}
inline float kd_sub(uint auxy) { return float(as_type<half>(ushort((auxy >> 27) | 1u))); }
constant constexpr float kKdScale = 35184372088832.0f;  // 2^45

// stock layout and loop structure (nr0 4, nsg 2), only the per-sub-block arithmetic replaced
template <bool TGT>
inline void kd_stock_rows(constant P & p, device const char * W, device const float * y, uint slot, uint first_row,
                          device const uint * ids, ushort tiisg, threadgroup uint2 * sg2, thread float * sumf) {
    const int nb32 = (p.K / 256) * 8;
    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (W + (ulong) first_row * p.nb01 + (ulong) ids[slot] * p.estride);
    float4 xv[8];
    device const float4 * y4 = (device const float4 *) (y + 32 * tiisg);
    for (int ib32 = tiisg; ib32 < nb32; ib32 += 32) {
        for (short i = 0; i < 8; ++i) xv[i] = y4[i];
        device const block_iq2_xxs * xr = x + ib32 / 8;
        device const ushort * q2 = xr->qs + 4 * (ib32 % 8);
        device const half * dh = &xr->d;
        for (short row = 0; row < 4; row++) {
            const uint2 aux = uint2(q2[0] | ((uint) q2[1] << 16), q2[2] | ((uint) q2[3] << 16));
            const float dot = TGT ? kd_dot32(aux, xv, (const threadgroup uint2 *) sg2) : kd_dot32(aux, xv, (constant uint2 *) iq2xxs_grid);
            sumf[row] = fma((float) dh[0] * kd_sub(aux.y), dot, sumf[row]);
            dh += p.nb01 / 2;
            q2 += p.nb01 / 2;
        }
        y4 += 8 * 32;
    }
}

#define KD_LOAD_TG                                                                     \
    threadgroup uint2 * sg2 = (threadgroup uint2 *) shmem;                             \
    if (TGT) {                                                                         \
        for (uint i = tid; i < 256; i += 64) sg2[i] = ((constant uint2 *) iq2xxs_grid)[i]; \
        threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    }

#define KD_ARGS threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]], ushort tid [[thread_index_in_threadgroup]]

template <bool TGT>
inline void kd_mv_body(constant P & p, device const char * W, device const float * y, device float * dst, device const uint * ids,
                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg, ushort tid) {
    KD_LOAD_TG
    const uint first_row = (tgpig.x * 2 + sgitg) * 4;
    float sumf[4] = {0.f};
    kd_stock_rows<TGT>(p, W, y, tgpig.z, first_row, ids, tiisg, sg2, sumf);
    for (short r = 0; r < 4; ++r) { const float s = simd_sum(sumf[r]); if (tiisg == 0) dst[tgpig.z * p.N + first_row + r] = s * kKdScale; }
}
kernel void kd_mv_c(constant P & p [[buffer(0)]], device const char * W [[buffer(1)]], device const float * y [[buffer(2)]],
                    device float * dst [[buffer(3)]], device const uint * ids [[buffer(4)]], KD_ARGS) {
    kd_mv_body<false>(p, W, y, dst, ids, shmem, tgpig, tiisg, sgitg, tid);
}
kernel void kd_mv_tg(constant P & p [[buffer(0)]], device const char * W [[buffer(1)]], device const float * y [[buffer(2)]],
                     device float * dst [[buffer(3)]], device const uint * ids [[buffer(4)]], KD_ARGS) {
    kd_mv_body<true>(p, W, y, dst, ids, shmem, tgpig, tiisg, sgitg, tid);
}
// gate + up + SwiGLU, stock layout, Kapitsa decode, constant grid
kernel void kd_gu_c(constant P & p [[buffer(0)]], device const char * Wg [[buffer(1)]], device const char * Wu [[buffer(2)]],
                    device const float * y [[buffer(3)]], device float * h [[buffer(4)]], device const uint * ids [[buffer(5)]], KD_ARGS) {
    threadgroup uint2 * sg2 = (threadgroup uint2 *) shmem;
    const uint first_row = (tgpig.x * 2 + sgitg) * 4;
    float a[4] = {0.f}, b[4] = {0.f};
    kd_stock_rows<false>(p, Wg, y, tgpig.z, first_row, ids, tiisg, sg2, a);
    kd_stock_rows<false>(p, Wu, y, tgpig.z, first_row, ids, tiisg, sg2, b);
    for (short r = 0; r < 4; ++r) {
        const float g = simd_sum(a[r]) * kKdScale, u = simd_sum(b[r]) * kKdScale;
        if (tiisg == 0) h[tgpig.z * p.N + first_row + r] = g / (1.0f + exp(-g)) * u;
    }
}
