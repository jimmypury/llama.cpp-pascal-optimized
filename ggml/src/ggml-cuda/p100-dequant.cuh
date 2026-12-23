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
    const int lo = (s[is % 8] >> (4*(is/8))) & 15;
    const int hi = (s[8 + is%4] >> (2*(is/4))) & 3;
    return lo | (hi << 4);
}

static __host__ __device__ __forceinline__ uint32_t p100_load_u32_unaligned(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// PTQ1 packs 16x5 + 8x5 + 2x4 trits. Extract adjacent digits with one multiply.
static __host__ __device__ __forceinline__ float2 p100_ptq1_pair(const block_ptq1_0 & w, int j) {
    const uint8_t * q = j < 80 ? w.qs + j%16 : j < 120 ? w.qs + 16 + j%8 : w.qh;
    const int n = j < 80 ? j/16 : j < 120 ? (j-80)/8 : (j-120)/2;
    constexpr unsigned pow3[] = { 1, 3, 9, 27, 81 };
    const unsigned packed = unsigned(q[0]) | (unsigned(q[1]) << 16);
    const unsigned digits = ((packed * pow3[n]) & 0x00ff00ffu) * 3;
    const float2 codes = __half22float2(p100_unpack((digits >> 8) & 3, digits >> 24, 1));
    const float d = __half2float(w.d);
    return make_float2(d*codes.x, d*codes.y);
}

template<ggml_type type>
static __host__ __device__ constexpr int p100_block_qk() {
    if constexpr (type == GGML_TYPE_Q4_0)   return QK4_0;
    if constexpr (type == GGML_TYPE_Q4_1)   return QK4_1;
    if constexpr (type == GGML_TYPE_Q5_0)   return QK5_0;
    if constexpr (type == GGML_TYPE_Q5_1)   return QK5_1;
    if constexpr (type == GGML_TYPE_Q8_0)   return QK8_0;
    if constexpr (type == GGML_TYPE_PTQ1_0) return QK_PTQ1_0;
    return QK_K;
}

static __host__ __device__ __forceinline__ float p100_load(const float * p) {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
}

// Limit unrolling for wide batches to keep the register count down on GP100.
// One warp per quantization block. Use the same indexing and arithmetic for the host tests.
template<ggml_type type, int cols>
static __host__ __device__ __forceinline__ void p100_block_dot(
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
#ifdef __CUDA_ARCH__
#pragma unroll (cols > 4 ? 2 : 4)
#endif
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
            // 31*63 fits exactly in binary16. Apply floating scales in FP32.
            const half2 scales = __floats2half2_rn(float(sc0), float(sc1));
            const float2 codes = __half22float2(__hmul2(p100_unpack(q0, q1, 0), scales));
            const float w0 = fmaf(dm.x, codes.x, -dm.y * float(mn0));
            const float w1 = fmaf(dm.x, codes.y, -dm.y * float(mn1));
            const int idx0 = base + 64*j + lane;
            const int idx1 = idx0 + 32;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int col = 0; col < cols; ++col) {
                const float * xc = x + int64_t(col)*stride;
                sums[col] = fmaf(w0, p100_load(xc + idx0), fmaf(w1, p100_load(xc + idx1), sums[col]));
            }
        }
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        const auto & w = static_cast<const block_q6_K *>(row_weights)[ib];
        const float d_all = __half2float(w.d);
        const int s_off = lane >> 4;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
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
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int col = 0; col < cols; ++col) {
                const float * xc = x + int64_t(col)*stride + idx0;
                float acc = sums[col];
                acc = fmaf(w0, p100_load(xc +  0), acc);
                acc = fmaf(w1, p100_load(xc + 32), acc);
                acc = fmaf(w2, p100_load(xc + 64), acc);
                acc = fmaf(w3, p100_load(xc + 96), acc);
                sums[col] = acc;
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const auto & w = static_cast<const block_q2_K *>(row_weights)[ib];
        const float2 dm = __half22float2(w.dm);
        const int s_off = lane >> 4;
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (int h = 0; h < 2; ++h) {
            const uint8_t qbyte = w.qs[32*h + lane];
#ifdef __CUDA_ARCH__
#pragma unroll (cols > 4 ? 2 : 4)
#endif
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc = w.scales[8*h + 2*j + s_off];
                const int q = (qbyte >> (2*j)) & 3;
                const float wv = fmaf(dm.x * float(sc & 0x0F), float(q), -dm.y * float(sc >> 4));
                const int idx = base + 128*h + 32*j + lane;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
                for (int col = 0; col < cols; ++col) {
                    sums[col] = fmaf(wv, p100_load(x + int64_t(col)*stride + idx), sums[col]);
                }
            }
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const auto & w = static_cast<const block_q3_K *>(row_weights)[ib];
        const float d_all = __half2float(w.d);
        const uint8_t hbyte = w.hmask[lane];
        const int s_off = lane >> 4;
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (int h = 0; h < 2; ++h) {
            const uint8_t qbyte = w.qs[32*h + lane];
#ifdef __CUDA_ARCH__
#pragma unroll (cols > 4 ? 2 : 4)
#endif
            for (int j = 0; j < 4; ++j) {
                const int is = 8*h + 2*j + s_off;
                const int q = ((qbyte >> (2*j)) & 3) - (((hbyte >> (4*h + j)) & 1) ? 0 : 4);
                const float wv = (d_all * float(p100_q3k_scale(w.scales, is) - 32)) * float(q);
                const int idx = base + 128*h + 32*j + lane;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
                for (int col = 0; col < cols; ++col) {
                    sums[col] = fmaf(wv, p100_load(x + int64_t(col)*stride + idx), sums[col]);
                }
            }
        }
    } else if constexpr (qk == 32) {
        float wv;
        if constexpr (type == GGML_TYPE_Q8_0) {
            const auto & w = static_cast<const block_q8_0 *>(row_weights)[ib];
            wv = __half2float(w.d) * float(w.qs[lane]);
        } else {
            constexpr bool five = type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1;
            constexpr bool bias = type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1;
            using q4 = std::conditional_t<bias, block_q4_1, block_q4_0>;
            using q5 = std::conditional_t<bias, block_q5_1, block_q5_0>;
            using block = std::conditional_t<five, q5, q4>;
            const auto & w = static_cast<const block *>(row_weights)[ib];
            int q = (w.qs[lane & 15] >> (4*(lane/16))) & 15;
            if constexpr (five) {
                q |= ((p100_load_u32_unaligned(w.qh) >> lane) & 1) << 4;
            }
            if constexpr (bias) {
                const float2 dm = __half22float2(w.dm);
                wv = fmaf(dm.x, float(q), dm.y);
            } else {
                wv = __half2float(w.d) * float(q - (five ? 16 : 8));
            }
        }
        const int idx = base + lane;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int col = 0; col < cols; ++col) {
            sums[col] = fmaf(wv, p100_load(x + int64_t(col)*stride + idx), sums[col]);
        }
    } else {
        static_assert(type == GGML_TYPE_PTQ1_0, "unsupported P100 format");
        const auto * blk = static_cast<const block_ptq1_0 *>(row_weights) + ib;
        const float2 w0 = p100_ptq1_pair(*blk, 2*lane);
        const float2 w1 = p100_ptq1_pair(*blk, 2*lane + 64);
        const int idx0 = base + 2*lane;
        const int idx1 = idx0 + 64;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int col = 0; col < cols; ++col) {
            const float * xc = x + int64_t(col)*stride;
            float acc = sums[col];
            acc = fmaf(w0.x, p100_load(xc + idx0    ), acc);
            acc = fmaf(w0.y, p100_load(xc + idx0 + 1), acc);
            acc = fmaf(w1.x, p100_load(xc + idx1    ), acc);
            acc = fmaf(w1.y, p100_load(xc + idx1 + 1), acc);
            sums[col] = acc;
        }
    }
}
