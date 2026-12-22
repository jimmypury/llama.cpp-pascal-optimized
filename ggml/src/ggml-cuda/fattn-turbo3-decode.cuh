#pragma once

#include "../ggml-turbo3.h"
#include "common-math.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Pascal register attention: each warp owns a shape-selected group of query
// heads. K/V are decoded once per warp and shared by those heads. Query columns
// are independent CUDA blocks, including short resumed prompt suffixes.
static __device__ __forceinline__ float turbo3_decode_coefficient(const char * row, int j) {
    const auto & b = reinterpret_cast<const block_turbo3_0 *>(row)[j / QK_TURBO3];
    return turbo3_centroid(turbo3_index(&b, j % QK_TURBO3)) * __half2float(b.d);
}

template<int D, int G, int Warps, bool Softcap>
__launch_bounds__(32*Warps, 2)
static __global__ void flash_attn_turbo3_register(
        const float2 * Q_ptr, const char * K_ptr, const char * V_ptr,
        const half * mask_ptr, const float * sinks_ptr, const int *, const int *,
        float * dst, float2 * dst_meta,
        const float scale, const float max_bias, const float m0, const float m1,
        const uint32_t n_head_log2, const float logit_softcap,
        const int32_t ne00, const uint3 ne01, const int32_t ne02, const int32_t ne03,
        const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
        const int32_t nb11, const int32_t nb12, const int64_t nb13,
        const int32_t nb21, const int32_t nb22, const int64_t nb23,
        const int32_t ne31, const int32_t ne32, const int32_t ne33,
        const int32_t nb31, const int64_t nb32, const int64_t nb33, const fattn_bias_indexed) {
    GGML_UNUSED_VARS(ne00,ne03,ne10,ne13,ne31,ne32,nb32);
    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x, warp = threadIdx.y, column = blockIdx.x;
    constexpr int J = D/32;
    const int groups = ne02/G, seq = blockIdx.z/groups, head0 = (blockIdx.z%groups)*G;
    const int kv_head = head0/(ne02/ne12);
    const char * kr = K_ptr + int64_t(seq)*nb13 + int64_t(kv_head)*nb12;
    const char * vr = V_ptr + int64_t(seq)*nb23 + int64_t(kv_head)*nb22;
    const half * mask = mask_ptr ? mask_ptr + int64_t(seq%ne33)*nb33 + int64_t(column)*nb31 : nullptr;
    const float slope = G == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;
    float query[G][J], output[G][J] = {};
    float maximum[G];
    float denominator[G] = {};
#pragma unroll
    for (int h = 0; h < G; ++h) {
        maximum[h] = -INFINITY;
        const float * qp = reinterpret_cast<const float *>(Q_ptr + int64_t(seq)*nb03 + int64_t(head0+h)*nb02 + int64_t(column)*nb01);
#pragma unroll
        for (int j = 0; j < J; ++j) query[h][j] = qp[lane+32*j];
    }
    for (int pos = blockIdx.y*Warps+warp; pos < ne11; pos += gridDim.y*Warps) {
        const float mask_value = mask ? __half2float(mask[pos]) : 0.0f;
        if (mask_value == -INFINITY) continue;
        float key[J], value[J];
#pragma unroll
        for (int j = 0; j < J; ++j) {
            key[j] = turbo3_decode_coefficient(kr + int64_t(pos)*nb11,lane+32*j);
            value[j] = turbo3_decode_coefficient(vr + int64_t(pos)*nb21,lane+32*j);
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            float score = 0;
#pragma unroll
            for (int j = 0; j < J; ++j) score = fmaf(query[h][j],key[j],score);
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) score += __shfl_xor_sync(0xffffffffu,score,offset);
            score *= scale;
            if constexpr (Softcap) score = logit_softcap*tanhf(score);
            score += slope*mask_value;
            const float next = fmaxf(maximum[h],score);
            const float rescale = next > maximum[h] ? expf(maximum[h]-next) : 1.0f;
            const float weight = expf(score-next);
            maximum[h] = next;
            denominator[h] = fmaf(denominator[h],rescale,weight);
#pragma unroll
            for (int j = 0; j < J; ++j) output[h][j] = fmaf(value[j],weight,output[h][j]*rescale);
        }
    }
    __shared__ float maxima[Warps][G], sums[Warps][G];
    __shared__ float partial[Warps][G][D];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        if (lane == 0) { maxima[warp][h] = maximum[h]; sums[warp][h] = denominator[h]; }
#pragma unroll
        for (int j = 0; j < J; ++j) partial[warp][h][lane+32*j] = output[h][j];
    }
    __syncthreads();
    // Warps write distinct query heads after the CTA-wide merge.
    for (int h = warp; h < G; h += Warps) {
        float top = -INFINITY;
#pragma unroll
        for (int w = 0; w < Warps; ++w) top = fmaxf(top,maxima[w][h]);
        const float sink = sinks_ptr && blockIdx.y == 0 ? sinks_ptr[head0+h] : -INFINITY;
        top = fmaxf(top,sink);
        float sum = sink != -INFINITY ? expf(sink-top) : 0;
        float combined[J] = {};
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const float weight = sums[w][h] > 0 ? expf(maxima[w][h]-top) : 0;
            sum += sums[w][h]*weight;
#pragma unroll
            for (int j = 0; j < J; ++j) combined[j] = fmaf(partial[w][h][lane+32*j],weight,combined[j]);
        }
        const int64_t row = ((int64_t(seq)*ne01.z+column)*ne02 + head0+h)*gridDim.y + blockIdx.y;
        const float normalize = gridDim.y == 1 && sum > 0 ? 1.0f/sum : 1.0f;
#pragma unroll
        for (int j = 0; j < J; ++j) dst[row*D+lane+32*j] = combined[j]*normalize;
        if (gridDim.y > 1 && lane == 0) dst_meta[row] = make_float2(top,sum);
    }
    ggml_cuda_pdl_lc();
}

template<int D, int G, int Warps>
static void launch_turbo3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool softcap = ggml_get_op_params_f32(dst, 2) != 0;
    fattn_kernel_t kernel = softcap ? flash_attn_turbo3_register<D,G,Warps,true>
                                   : flash_attn_turbo3_register<D,G,Warps,false>;
    launch_fattn<D,1,G,char,char>(ctx, dst, kernel, Warps, 0, 32, false, false, false, false, 32);
}

template<int D, int G>
static void launch_turbo3_group(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int variant) {
    const int64_t length = dst->src[1]->ne[1];
    if (variant == 3 || (variant == 0 && (D == 512 || G*D > 1024 || length <= 512 || (D >= 256 && length > 65536)))) {
        launch_turbo3<D,G,4>(ctx, dst);
    } else {
        launch_turbo3<D,G,1>(ctx, dst);
    }
}

template<int D>
static void dispatch_turbo3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const int variant = [] {
        const char * value = getenv("GGML_CUDA_T3_DECODE_TILE");
        if (!value || !*value || !strcmp(value, "auto")) return 0;
        if (!strcmp(value, "scalar")) return 1;
        if (!strcmp(value, "warp1")) return 2;
        if (!strcmp(value, "warp4")) return 3;
        GGML_ABORT("GGML_CUDA_T3_DECODE_TILE must be auto, scalar, warp1 or warp4");
    }();
    const int ratio = dst->src[0]->ne[2] / dst->src[1]->ne[2];
    if (variant != 1 && ggml_get_op_params_f32(dst, 1) == 0.0f) {
        if constexpr (D == 256) {
            if (ratio % 6 == 0) return launch_turbo3_group<D,6>(ctx, dst, variant);
        }
        if constexpr (D == 128) {
            if (ratio % 8 == 0) return launch_turbo3_group<D,8>(ctx, dst, variant);
        }
        if constexpr (D <= 256) {
            if (ratio % 4 == 0) return launch_turbo3_group<D,4>(ctx, dst, variant);
            if (ratio % 3 == 0) return launch_turbo3_group<D,3>(ctx, dst, variant);
        }
        if (ratio % 2 == 0) return launch_turbo3_group<D,2>(ctx, dst, variant);
    }
    launch_turbo3_group<D,1>(ctx, dst, variant);
}

#endif // NVIDIA CUDA
