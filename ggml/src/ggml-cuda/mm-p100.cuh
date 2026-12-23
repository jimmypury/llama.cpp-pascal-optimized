#pragma once

#include "p100-dequant.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

static inline bool p100_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_PTQ1_0:
            return true;
        default:
            return false;
    }
}

// One warp per output row (4 rows per CTA). Each block/super-block is decoded
// once per warp and reused across all columns. No Q8 activation buffer or atomics.
template<ggml_type type, int cols>
static __global__ __launch_bounds__(128, 2) void p100_gemv(
        const void * __restrict__ weights, const float * __restrict__ x, float * __restrict__ y,
        int nb, int rows, size_t row_byte_stride, int stride) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const void * row_w = static_cast<const char *>(weights) + size_t(row) * row_byte_stride;
    float sums[cols] = {};
    for (int ib = 0; ib < nb; ++ib) {
        p100_block_dot<type, cols>(row_w, ib, lane, x, stride, sums);
    }
#pragma unroll
    for (int col = 0; col < cols; ++col) {
        const float result = warp_reduce_sum<32, true>(sums[col]);
        if (lane == 0) {
            y[int64_t(col)*rows + row] = result;
        }
    }
}

// Four warps per output row (1 row per CTA) for small-M projections (e.g. GQA K/V
// with rows <= 1024) to saturate all 56 SMs on Tesla P100 without atomics.
template<ggml_type type, int cols>
static __global__ __launch_bounds__(128, 2) void p100_gemv_1row(
        const void * __restrict__ weights, const float * __restrict__ x, float * __restrict__ y,
        int nb, int rows, size_t row_byte_stride, int stride) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    if (row >= rows) {
        return;
    }
    const void * row_w = static_cast<const char *>(weights) + size_t(row) * row_byte_stride;
    float sums[cols] = {};
    for (int ib = warp; ib < nb; ib += 4) {
        p100_block_dot<type, cols>(row_w, ib, lane, x, stride, sums);
    }
    __shared__ float smem[4][cols];
#pragma unroll
    for (int col = 0; col < cols; ++col) {
        const float partial = warp_reduce_sum<32, true>(sums[col]);
        if (lane == 0) {
            smem[warp][col] = partial;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < cols) {
        const float total = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
        y[int64_t(lane)*rows + row] = total;
    }
}

// MoE MUL_MAT_ID: 4 rows per CTA, grid (row_blocks, n_expert_used, n_tokens).
// Direct FP32 activation read + native FP32 accumulation without Q8_1 or DP4A emulation.
template<ggml_type type>
static __global__ __launch_bounds__(128, 2) void p100_gemv_id(
        const void * __restrict__ weights, const float * __restrict__ x,
        const int32_t * __restrict__ ids, float * __restrict__ y,
        int nb, int rows, size_t row_byte_stride, size_t expert_byte_stride,
        int nchannels_y, int64_t s11, int64_t s12, int64_t s1_dst, int64_t s2_dst,
        int64_t ids_stride) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int slot  = blockIdx.y;
    const int token = blockIdx.z;
    const int expert = __ldg(ids + int64_t(token)*ids_stride + slot);
    const void * row_w = static_cast<const char *>(weights) +
        size_t(expert) * expert_byte_stride + size_t(row) * row_byte_stride;
    const float * x_vec = x + int64_t(token)*s12 + int64_t(slot % nchannels_y)*s11;
    float sums[1] = {};
    for (int ib = 0; ib < nb; ++ib) {
        p100_block_dot<type, 1>(row_w, ib, lane, x_vec, 0, sums);
    }
    const float result = warp_reduce_sum<32, true>(sums[0]);
    if (lane == 0) {
        y[int64_t(token)*s2_dst + int64_t(slot)*s1_dst + row] = result;
    }
}

// Small-M MoE MUL_MAT_ID: 4 warps per row (1 row per CTA).
template<ggml_type type>
static __global__ __launch_bounds__(128, 2) void p100_gemv_id_1row(
        const void * __restrict__ weights, const float * __restrict__ x,
        const int32_t * __restrict__ ids, float * __restrict__ y,
        int nb, int rows, size_t row_byte_stride, size_t expert_byte_stride,
        int nchannels_y, int64_t s11, int64_t s12, int64_t s1_dst, int64_t s2_dst,
        int64_t ids_stride) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    if (row >= rows) {
        return;
    }
    const int slot  = blockIdx.y;
    const int token = blockIdx.z;
    const int expert = __ldg(ids + int64_t(token)*ids_stride + slot);
    const void * row_w = static_cast<const char *>(weights) +
        size_t(expert) * expert_byte_stride + size_t(row) * row_byte_stride;
    const float * x_vec = x + int64_t(token)*s12 + int64_t(slot % nchannels_y)*s11;
    float sums[1] = {};
    for (int ib = warp; ib < nb; ib += 4) {
        p100_block_dot<type, 1>(row_w, ib, lane, x_vec, 0, sums);
    }
    __shared__ float smem[4];
    const float partial = warp_reduce_sum<32, true>(sums[0]);
    if (lane == 0) {
        smem[warp] = partial;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        y[int64_t(token)*s2_dst + int64_t(slot)*s1_dst + row] = smem[0] + smem[1] + smem[2] + smem[3];
    }
}

static __global__ void p100_unpack_ptq1(const block_ptq1_0 * __restrict__ weights, float2 * __restrict__ panel, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (2*i < elements) {
        panel[i] = p100_pair<GGML_TYPE_PTQ1_0>(weights, 2*i);
    }
}

// Bound PTQ1 expansion even for a large vocabulary projection. cuBLAS
// reads the original strided activations, writing into the final output.
static void p100_ptq1_prefill(ggml_backend_cuda_context & ctx, const block_ptq1_0 * w,
                              const float * x, float * y, int k, int rows, int cols, int stride) {
    constexpr int capacity = 64*1024*1024 / sizeof(float);
    const int panel_rows = std::min(rows, capacity/k);
    ggml_cuda_pool_alloc<float> panel(ctx.pool(), panel_rows*k);
    const float alpha = 1.0f, beta = 0.0f;
    for (int64_t first = 0; first < rows; first += panel_rows) {
        const int count = std::min<int64_t>(panel_rows, rows - first);
        const ggml_cuda_kernel_launch_params params(dim3((count*k+511)/512), dim3(256), 0, ctx.stream());
        ggml_cuda_kernel_launch(p100_unpack_ptq1, params, w + first*(k/QK_PTQ1_0),
                                reinterpret_cast<float2 *>(panel.get()), count*k);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                count, cols, k, &alpha, panel.get(), k, x, stride, &beta, y + first, rows));
    }
}

static inline bool p100_gemv_enabled() {
    static const bool enabled = [] {
        const char * mode = getenv("GGML_CUDA_P100_GEMV");
        return !mode || strcmp(mode, "off") != 0;
    }();
    return enabled;
}

// Restricted to dense, normal-layout weights. Other shapes and explicitly
// quantized activations keep the existing backend dispatch.
static bool p100_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                         const ggml_tensor * x, ggml_tensor * y) {
    constexpr int p100_max_cols = 8;
    if (w->type != GGML_TYPE_PTQ1_0 &&
        (x->ne[1] > p100_max_cols || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
         !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(y) ||
         x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) || x->nb[1]/sizeof(float) > INT_MAX ||
         w->ne[0] > INT_MAX - 64 || w->ne[1] > INT_MAX - 4 ||
         ggml_prec_get_src(y, 1) != GGML_PREC_UNDEFINED || ggml_get_src_scale(y, 1))) {
        return false;
    }
    if (!p100_type_supported(w->type)) {
        return false;
    }

    const int k = w->ne[0], rows = w->ne[1], cols = x->ne[1];
    const int stride = cols == 1 ? k : int(x->nb[1]/sizeof(float));
    const float * input = static_cast<const float *>(x->data);
    float * output = static_cast<float *>(y->data);
    if (!p100_gemv_enabled() || cols > p100_max_cols) {
        if (w->type != GGML_TYPE_PTQ1_0) {
            return false;
        }
        p100_ptq1_prefill(ctx, static_cast<const block_ptq1_0 *>(w->data), input, output, k, rows, cols, stride);
        return true;
    }

    const size_t row_byte_stride = w->nb[1];
    auto launch = [&](auto format) {
        constexpr ggml_type type = decltype(format)::value;
        constexpr int qk = p100_block_qk<type>();
        const int nb = k / qk;
        const bool use_1row = rows <= 1024 && nb >= 4;
        const ggml_cuda_kernel_launch_params params(
            dim3(use_1row ? rows : (rows + 3) / 4), dim3(32, 4), 0, ctx.stream());
#define P100_LAUNCH_COLS(C) \
        case C: \
            if (use_1row) { \
                ggml_cuda_kernel_launch(p100_gemv_1row<type, C>, params, w->data, input, output, nb, rows, row_byte_stride, stride); \
            } else { \
                ggml_cuda_kernel_launch(p100_gemv<type, C>, params, w->data, input, output, nb, rows, row_byte_stride, stride); \
            } \
            break
        switch (cols) {
            P100_LAUNCH_COLS(1);
            P100_LAUNCH_COLS(2);
            P100_LAUNCH_COLS(3);
            P100_LAUNCH_COLS(4);
            P100_LAUNCH_COLS(5);
            P100_LAUNCH_COLS(6);
            P100_LAUNCH_COLS(7);
            P100_LAUNCH_COLS(8);
            default: GGML_ABORT("invalid P100 column count");
        }
#undef P100_LAUNCH_COLS
        return true;
    };
    switch (w->type) {
        case GGML_TYPE_Q4_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
        case GGML_TYPE_Q4_1:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_1>{});
        case GGML_TYPE_Q5_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});
        case GGML_TYPE_Q5_1:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_1>{});
        case GGML_TYPE_Q8_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        case GGML_TYPE_Q2_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
        case GGML_TYPE_Q3_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_Q4_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q5_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case GGML_TYPE_Q6_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case GGML_TYPE_PTQ1_0: return launch(std::integral_constant<ggml_type, GGML_TYPE_PTQ1_0>{});
        default: return false;
    }
}

static inline bool p100_mul_mat_id_supported(
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    if (cc != GGML_CUDA_CC_PASCAL || !p100_gemv_enabled() || !p100_type_supported(src0->type)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || dst->ne[2] > 8) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 || src1->nb[2] % sizeof(float) != 0 ||
        dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    if (ggml_prec_get_src(dst, 1) != GGML_PREC_UNDEFINED || ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    return true;
}

static bool p100_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    const int k = src0->ne[0];
    const int rows = src0->ne[1];
    const int n_expert_used = dst->ne[1];
    const int n_tokens = dst->ne[2];
    const int nchannels_y = src1->ne[1];
    const size_t row_byte_stride = src0->nb[1];
    const size_t expert_byte_stride = src0->nb[2];
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t s12 = src1->nb[2] / sizeof(float);
    const int64_t s1_dst = dst->nb[1] / sizeof(float);
    const int64_t s2_dst = dst->nb[2] / sizeof(float);
    const int64_t ids_stride = ids->nb[1] / sizeof(int32_t);

    auto launch = [&](auto format) {
        constexpr ggml_type type = decltype(format)::value;
        constexpr int qk = p100_block_qk<type>();
        const int nb = k / qk;
        const bool use_1row = rows <= 1024 && nb >= 4;
        const ggml_cuda_kernel_launch_params params(
            dim3(use_1row ? rows : (rows + 3) / 4, n_expert_used, n_tokens), dim3(32, 4), 0, ctx.stream());
        if (use_1row) {
            ggml_cuda_kernel_launch(p100_gemv_id_1row<type>, params,
                src0->data, static_cast<const float *>(src1->data), static_cast<const int32_t *>(ids->data),
                static_cast<float *>(dst->data), nb, rows, row_byte_stride, expert_byte_stride,
                nchannels_y, s11, s12, s1_dst, s2_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(p100_gemv_id<type>, params,
                src0->data, static_cast<const float *>(src1->data), static_cast<const int32_t *>(ids->data),
                static_cast<float *>(dst->data), nb, rows, row_byte_stride, expert_byte_stride,
                nchannels_y, s11, s12, s1_dst, s2_dst, ids_stride);
        }
        return true;
    };
    switch (src0->type) {
        case GGML_TYPE_Q4_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
        case GGML_TYPE_Q4_1:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_1>{});
        case GGML_TYPE_Q5_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_0>{});
        case GGML_TYPE_Q5_1:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_1>{});
        case GGML_TYPE_Q8_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        case GGML_TYPE_Q2_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
        case GGML_TYPE_Q3_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
        case GGML_TYPE_Q4_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q5_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case GGML_TYPE_Q6_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case GGML_TYPE_PTQ1_0: return launch(std::integral_constant<ggml_type, GGML_TYPE_PTQ1_0>{});
        default: return false;
    }
}
