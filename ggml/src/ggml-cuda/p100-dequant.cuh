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
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const auto & w = static_cast<const block_q4_0 *>(weights)[i / QK4_0];
        const int shift = 4*((i % QK4_0)/16);
        codes = p100_unpack((w.qs[i%16] >> shift) & 15, (w.qs[i%16+1] >> shift) & 15, 8);
        d = __half2float(w.d);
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
