#pragma once

#include "common.cuh"
#include <type_traits>

// GP100 has packed FP16 arithmetic but no DP4A. For 0 <= v < 1024,
// interpreting 0x6400 | v as binary16 gives 1024 + v exactly. Decode
// adjacent lanes together, then apply the block's floating scales in FP32.
static __host__ __device__ __forceinline__ half2 p100_unpack(int a, int b, int zero) {
    const half2 bits = __halves2half2(__ushort_as_half(0x6400 | a), __ushort_as_half(0x6400 | b));
    return __hsub2(bits, __float2half2_rn(1024.0f + zero));
}

static __host__ __device__ __forceinline__ int p100_q3k_scale(const uint8_t * s, int is) {
    if (is < 4) {
        return (s[is] & 0x0F) | (((s[8 + is] >> 0) & 3) << 4);
    }
    if (is < 8) {
        return (s[is] & 0x0F) | (((s[4 + is] >> 2) & 3) << 4);
    }
    if (is < 12) {
        return (s[is - 8] >> 4) | (((s[is] >> 4) & 3) << 4);
    }
    return (s[is - 8] >> 4) | (((s[is - 4] >> 6) & 3) << 4);
}

static __host__ __device__ __forceinline__ uint32_t p100_load_u32_unaligned(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

template<ggml_type type>
static __host__ __device__ __forceinline__ float2 p100_pair(const void * weights, int64_t i) {
    // i is always even. Each pair resides in one quantization group.
    half2 codes;
    float d, bias = 0;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const auto & w = static_cast<const block *>(weights)[i / QK_K];
        const int g = (i % QK_K) / 32;
        const int pos = i % 32;
        const int offset = 32*(g/2) + pos;
        const int shift = 4*(g%2);
        int a = (w.qs[offset    ] >> shift) & 15;
        int b = (w.qs[offset + 1] >> shift) & 15;
        if constexpr (type == GGML_TYPE_Q5_K) {
            a |= ((w.qh[pos    ] >> g) & 1) << 4;
            b |= ((w.qh[pos + 1] >> g) & 1) << 4;
        }
        const auto * s = w.scales;
        const int sc = g < 4 ? s[g] & 63   : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
        const int mn = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g]   >> 6) << 4);
        // Both products are exact integers <= 31*63, within binary16's exact range.
        codes = __hmul2(p100_unpack(a, b, 0), __float2half2_rn(float(sc)));
        const float2 dm = __half22float2(w.dm);
        d = dm.x;
        bias = -dm.y * mn;
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const auto & w = static_cast<const block_q6_K *>(weights)[i / QK_K];
        const int g = (i % 128) / 32;
        const int lo = 64*((i % QK_K)/128) + 32*(g%2) + i%32;
        const int hi = 32*((i % QK_K)/128) + i%32;
        const int a = ((w.ql[lo  ] >> (4*(g/2))) & 15) | (((w.qh[hi  ] >> (2*g)) & 3) << 4);
        const int b = ((w.ql[lo+1] >> (4*(g/2))) & 15) | (((w.qh[hi+1] >> (2*g)) & 3) << 4);
        codes = p100_unpack(a, b, 32);
        d = __half2float(w.d) * w.scales[(i % QK_K)/16];
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const auto & w = static_cast<const block_q2_K *>(weights)[i / QK_K];
        const int j = i % QK_K;
        const int half = j / 128;
        const int sub = (j % 128) / 32;
        const int pos = j % 32;
        const int is = 8*half + 2*sub + pos/16;
        const int shift = 2*sub;
        const uint8_t sc = w.scales[is];
        const int a = (w.qs[32*half + pos    ] >> shift) & 3;
        const int b = (w.qs[32*half + pos + 1] >> shift) & 3;
        codes = p100_unpack(a, b, 0);
        const float2 dm = __half22float2(w.dm);
        d = dm.x * (sc & 0x0F);
        bias = -dm.y * (sc >> 4);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const auto & w = static_cast<const block_q3_K *>(weights)[i / QK_K];
        const int j = i % QK_K;
        const int half = j / 128;
        const int sub = (j % 128) / 32;
        const int pos = j % 32;
        const int is = 8*half + 2*sub + pos/16;
        const int shift = 2*sub;
        const uint8_t m = uint8_t(1u << (4*half + sub));
        const int a = ((w.qs[32*half + pos    ] >> shift) & 3) | ((w.hmask[pos    ] & m) ? 4 : 0);
        const int b = ((w.qs[32*half + pos + 1] >> shift) & 3) | ((w.hmask[pos + 1] & m) ? 4 : 0);
        codes = p100_unpack(a, b, 4);
        d = __half2float(w.d) * (p100_q3k_scale(w.scales, is) - 32);
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const auto & w = static_cast<const block_q4_0 *>(weights)[i / QK4_0];
        const int shift = 4*((i % QK4_0)/16);
        codes = p100_unpack((w.qs[i%16] >> shift) & 15, (w.qs[i%16+1] >> shift) & 15, 8);
        d = __half2float(w.d);
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const auto & w = static_cast<const block_q4_1 *>(weights)[i / QK4_1];
        const int shift = 4*((i % QK4_1)/16);
        codes = p100_unpack((w.qs[i%16] >> shift) & 15, (w.qs[i%16+1] >> shift) & 15, 0);
        const float2 dm = __half22float2(w.dm);
        d = dm.x;
        bias = dm.y;
    } else if constexpr (type == GGML_TYPE_Q5_0) {
        const auto & w = static_cast<const block_q5_0 *>(weights)[i / QK5_0];
        const int j = i % QK5_0;
        const int lo = j % 16;
        const int shift = 4*(j/16);
        const uint32_t qh = p100_load_u32_unaligned(w.qh);
        const int a = ((w.qs[lo    ] >> shift) & 15) | (((qh >>  j     ) & 1) << 4);
        const int b = ((w.qs[lo + 1] >> shift) & 15) | (((qh >> (j + 1)) & 1) << 4);
        codes = p100_unpack(a, b, 16);
        d = __half2float(w.d);
    } else if constexpr (type == GGML_TYPE_Q5_1) {
        const auto & w = static_cast<const block_q5_1 *>(weights)[i / QK5_1];
        const int j = i % QK5_1;
        const int lo = j % 16;
        const int shift = 4*(j/16);
        const uint32_t qh = p100_load_u32_unaligned(w.qh);
        const int a = ((w.qs[lo    ] >> shift) & 15) | (((qh >>  j     ) & 1) << 4);
        const int b = ((w.qs[lo + 1] >> shift) & 15) | (((qh >> (j + 1)) & 1) << 4);
        codes = p100_unpack(a, b, 0);
        const float2 dm = __half22float2(w.dm);
        d = dm.x;
        bias = dm.y;
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const auto & w = static_cast<const block_q8_0 *>(weights)[i / QK8_0];
        codes = p100_unpack(w.qs[i%32] + 128, w.qs[i%32+1] + 128, 128);
        d = __half2float(w.d);
    } else {
        static_assert(type == GGML_TYPE_PTQ1_0, "unsupported P100 format");
        const auto & w = static_cast<const block_ptq1_0 *>(weights)[i / QK_PTQ1_0];
        const int j = i % QK_PTQ1_0;
        // 16x5 + 8x5 + 2x4 trits. Extract two digits with one packed multiply.
        const uint8_t * q = j < 80 ? w.qs + j%16 : j < 120 ? w.qs + 16 + j%8 : w.qh;
        const int n = j < 80 ? j/16 : j < 120 ? (j-80)/8 : (j-120)/2;
        constexpr unsigned pow3[] = { 1, 3, 9, 27, 81 };
        const unsigned packed = unsigned(q[0]) | (unsigned(q[1]) << 16);
        const unsigned digits = ((packed * pow3[n]) & 0x00ff00ffu) * 3;
        codes = p100_unpack((digits >> 8) & 3, digits >> 24, 1);
        d = __half2float(w.d);
    }
    const float2 q = __half22float2(codes);
    return make_float2(d*q.x + bias, d*q.y + bias);
}

template<ggml_type type>
static constexpr int p100_block_qk() {
    if constexpr (type == GGML_TYPE_Q4_0)   return QK4_0;
    if constexpr (type == GGML_TYPE_Q4_1)   return QK4_1;
    if constexpr (type == GGML_TYPE_Q5_0)   return QK5_0;
    if constexpr (type == GGML_TYPE_Q5_1)   return QK5_1;
    if constexpr (type == GGML_TYPE_Q8_0)   return QK8_0;
    if constexpr (type == GGML_TYPE_PTQ1_0) return QK_PTQ1_0;
    return QK_K;
}

template<ggml_type type>
static constexpr size_t p100_block_bytes() {
    if constexpr (type == GGML_TYPE_Q4_0)   return sizeof(block_q4_0);
    if constexpr (type == GGML_TYPE_Q4_1)   return sizeof(block_q4_1);
    if constexpr (type == GGML_TYPE_Q5_0)   return sizeof(block_q5_0);
    if constexpr (type == GGML_TYPE_Q5_1)   return sizeof(block_q5_1);
    if constexpr (type == GGML_TYPE_Q8_0)   return sizeof(block_q8_0);
    if constexpr (type == GGML_TYPE_Q2_K)   return sizeof(block_q2_K);
    if constexpr (type == GGML_TYPE_Q3_K)   return sizeof(block_q3_K);
    if constexpr (type == GGML_TYPE_Q4_K)   return sizeof(block_q4_K);
    if constexpr (type == GGML_TYPE_Q5_K)   return sizeof(block_q5_K);
    if constexpr (type == GGML_TYPE_Q6_K)   return sizeof(block_q6_K);
    if constexpr (type == GGML_TYPE_PTQ1_0) return sizeof(block_ptq1_0);
    return 0;
}

// Block-level warp dot product: each block/super-block is decoded once per warp
// (no repeated dm/scales reloads or 64-bit div/mod), activations are loaded in
// coalesced 128-byte warp transactions via __ldg, and accumulation stays strictly FP32.
template<ggml_type type, int cols>
static __device__ __forceinline__ void p100_block_dot(
        const void * __restrict__ row_weights, int ib, int lane,
        const float * __restrict__ x, int stride, float (&sums)[cols]) {
    constexpr int qk = p100_block_qk<type>();
    const int base = ib * qk;

    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const auto & w = static_cast<const block *>(row_weights)[ib];
        const float2 dm = __half22float2(w.dm);
        const uint8_t * s = w.scales;
        uint8_t hbyte = 0;
        if constexpr (type == GGML_TYPE_Q5_K) {
            hbyte = w.qh[lane];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int g0 = 2*j;
            const int g1 = 2*j + 1;
            const int sc0 = g0 < 4 ? s[g0] & 63   : (s[g0+4] & 15) | ((s[g0-4] >> 6) << 4);
            const int mn0 = g0 < 4 ? s[g0+4] & 63 : (s[g0+4] >> 4) | ((s[g0]   >> 6) << 4);
            const int sc1 = g1 < 4 ? s[g1] & 63   : (s[g1+4] & 15) | ((s[g1-4] >> 6) << 4);
            const int mn1 = g1 < 4 ? s[g1+4] & 63 : (s[g1+4] >> 4) | ((s[g1]   >> 6) << 4);
            const uint8_t qbyte = w.qs[32*j + lane];
            int q0 = qbyte & 15;
            int q1 = qbyte >> 4;
            if constexpr (type == GGML_TYPE_Q5_K) {
                q0 |= ((hbyte >> g0) & 1) << 4;
                q1 |= ((hbyte >> g1) & 1) << 4;
            }
            const float w0 = fmaf(dm.x, float(sc0 * q0), -dm.y * float(mn0));
            const float w1 = fmaf(dm.x, float(sc1 * q1), -dm.y * float(mn1));
            const int idx0 = base + 64*j + lane;
            const int idx1 = idx0 + 32;
#pragma unroll
            for (int col = 0; col < cols; ++col) {
                const float * xc = x + int64_t(col)*stride;
                sums[col] = fmaf(w0, __ldg(xc + idx0), fmaf(w1, __ldg(xc + idx1), sums[col]));
            }
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const auto & w = static_cast<const block_q6_K *>(row_weights)[ib];
        const float d_all = __half2float(w.d);
        const int s_off = lane >> 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t qh  = w.qh[32*h + lane];
            const uint8_t ql0 = w.ql[64*h + lane];
            const uint8_t ql1 = w.ql[64*h + 32 + lane];
            const int q0 = ((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32;
            const int q1 = ((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32;
            const int q2 = ((ql0 >>   4) | (((qh >> 4) & 3) << 4)) - 32;
            const int q3 = ((ql1 >>   4) | (((qh >> 6) & 3) << 4)) - 32;
            const float w0 = (d_all * float(w.scales[8*h + 0 + s_off])) * float(q0);
            const float w1 = (d_all * float(w.scales[8*h + 2 + s_off])) * float(q1);
            const float w2 = (d_all * float(w.scales[8*h + 4 + s_off])) * float(q2);
            const float w3 = (d_all * float(w.scales[8*h + 6 + s_off])) * float(q3);
            const int idx0 = base + 128*h + lane;
#pragma unroll
            for (int col = 0; col < cols; ++col) {
                const float * xc = x + int64_t(col)*stride + idx0;
                float acc = sums[col];
                acc = fmaf(w0, __ldg(xc +  0), acc);
                acc = fmaf(w1, __ldg(xc + 32), acc);
                acc = fmaf(w2, __ldg(xc + 64), acc);
                acc = fmaf(w3, __ldg(xc + 96), acc);
                sums[col] = acc;
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const auto & w = static_cast<const block_q2_K *>(row_weights)[ib];
        const float2 dm = __half22float2(w.dm);
        const int s_off = lane >> 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t qbyte = w.qs[32*h + lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc = w.scales[8*h + 2*j + s_off];
                const int q = (qbyte >> (2*j)) & 3;
                const float wv = fmaf(dm.x * float(sc & 0x0F), float(q), -dm.y * float(sc >> 4));
                const int idx = base + 128*h + 32*j + lane;
#pragma unroll
                for (int col = 0; col < cols; ++col) {
                    sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const auto & w = static_cast<const block_q3_K *>(row_weights)[ib];
        const float d_all = __half2float(w.d);
        const uint8_t hbyte = w.hmask[lane];
        const int s_off = lane >> 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t qbyte = w.qs[32*h + lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int is = 8*h + 2*j + s_off;
                const int q = ((qbyte >> (2*j)) & 3) - (((hbyte >> (4*h + j)) & 1) ? 0 : 4);
                const float wv = (d_all * float(p100_q3k_scale(w.scales, is) - 32)) * float(q);
                const int idx = base + 128*h + 32*j + lane;
#pragma unroll
                for (int col = 0; col < cols; ++col) {
                    sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const auto & w = static_cast<const block_q4_0 *>(row_weights)[ib];
        const int q = ((w.qs[lane & 15] >> ((lane >> 4) << 2)) & 15) - 8;
        const float wv = __half2float(w.d) * float(q);
        const int idx = base + lane;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const auto & w = static_cast<const block_q4_1 *>(row_weights)[ib];
        const float2 dm = __half22float2(w.dm);
        const int q = (w.qs[lane & 15] >> ((lane >> 4) << 2)) & 15;
        const float wv = fmaf(dm.x, float(q), dm.y);
        const int idx = base + lane;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else if constexpr (type == GGML_TYPE_Q5_0) {
        const auto & w = static_cast<const block_q5_0 *>(row_weights)[ib];
        const uint32_t qh = p100_load_u32_unaligned(w.qh);
        const int q = (((w.qs[lane & 15] >> ((lane >> 4) << 2)) & 15) | (((qh >> lane) & 1) << 4)) - 16;
        const float wv = __half2float(w.d) * float(q);
        const int idx = base + lane;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else if constexpr (type == GGML_TYPE_Q5_1) {
        const auto & w = static_cast<const block_q5_1 *>(row_weights)[ib];
        const float2 dm = __half22float2(w.dm);
        const uint32_t qh = p100_load_u32_unaligned(w.qh);
        const int q = ((w.qs[lane & 15] >> ((lane >> 4) << 2)) & 15) | (((qh >> lane) & 1) << 4);
        const float wv = fmaf(dm.x, float(q), dm.y);
        const int idx = base + lane;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const auto & w = static_cast<const block_q8_0 *>(row_weights)[ib];
        const float wv = __half2float(w.d) * float(w.qs[lane]);
        const int idx = base + lane;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, __ldg(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else {
        static_assert(type == GGML_TYPE_PTQ1_0, "unsupported P100 format");
        const auto * blk = static_cast<const block_ptq1_0 *>(row_weights) + ib;
        const float2 w0 = p100_pair<GGML_TYPE_PTQ1_0>(blk, 2*lane);
        const float2 w1 = p100_pair<GGML_TYPE_PTQ1_0>(blk, 2*lane + 64);
        const int idx0 = base + 2*lane;
        const int idx1 = idx0 + 64;
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float * xc = x + int64_t(col)*stride;
            float acc = sums[col];
            acc = fmaf(w0.x, __ldg(xc + idx0    ), acc);
            acc = fmaf(w0.y, __ldg(xc + idx0 + 1), acc);
            acc = fmaf(w1.x, __ldg(xc + idx1    ), acc);
            acc = fmaf(w1.y, __ldg(xc + idx1 + 1), acc);
            sums[col] = acc;
        }
    }
}
