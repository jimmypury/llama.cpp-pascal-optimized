#pragma once

#include "p100-dequant.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

template<class F>
static bool p100_dispatch(ggml_type type, F launch) {
    switch (type) {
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

// A warp normally computes one row. For a small number of output rows
// split the K blocks across four warps and reduce deterministically in shared memory.
// In the split variant every thread in a CTA works on the same row.
template<ggml_type type, int cols, bool split>
static __device__ __forceinline__ void p100_dot_row(
        const void * weights, const float * x, float * y, int nb, int stride, int rows) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    float sums[cols] = {};
    for (int ib = split ? warp : 0; ib < nb; ib += split ? 4 : 1) {
        p100_block_dot<type, cols>(weights, ib, lane, x, stride, sums);
    }
    if constexpr (split) {
        __shared__ float partial[4][cols];
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float sum = warp_reduce_sum<32, true>(sums[col]);
            if (lane == 0) {
                partial[warp][col] = sum;
            }
        }
        __syncthreads();
        if (warp == 0 && lane < cols) {
            y[int64_t(lane)*rows] = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
        }
    } else {
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float sum = warp_reduce_sum<32, true>(sums[col]);
            if (lane == 0) {
                y[int64_t(col)*rows] = sum;
            }
        }
    }
}

template<ggml_type type, int cols, bool split>
static __global__ __launch_bounds__(128, 2) void p100_gemv(
        const void * weights, const float * x, float * y, int nb, int rows, size_t row_stride, int stride) {
    const int row = split ? blockIdx.x : blockIdx.x * blockDim.y + threadIdx.y;
    if (row < rows) {
        const auto * w = static_cast<const char *>(weights) + size_t(row)*row_stride;
        p100_dot_row<type, cols, split>(w, x, y + row, nb, stride, rows);
    }
}

template<ggml_type type, bool split>
static __global__ __launch_bounds__(128, 2) void p100_gemv_id(
        const void * weights, const float * x, const int32_t * ids, float * y,
        int nb, int rows, size_t row_stride, size_t expert_stride, int experts,
        int channels, int64_t s11, int64_t s12, int64_t s1_dst, int64_t s2_dst, int64_t ids_stride) {
    const int row = split ? blockIdx.x : blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) {
        return;
    }
    const int slot = blockIdx.y;
    const int token = blockIdx.z;
    const int expert = __ldg(ids + token*ids_stride + slot);
    float * out = y + token*s2_dst + slot*s1_dst + row;
    // -1 is a skipped expert. Check before forming a weight pointer or
    // entering the split reduction. All warps in the CTA see the same ID.
    if (expert < 0 || expert >= experts) {
        if (threadIdx.x == 0 && (!split || threadIdx.y == 0)) {
            *out = 0.0f;
        }
        return;
    }
    const auto * w = static_cast<const char *>(weights) + size_t(expert)*expert_stride + size_t(row)*row_stride;
    const float * input = x + token*s12 + (slot % channels)*s11;
    p100_dot_row<type, 1, split>(w, input, out, nb, 0, rows);
}

static __global__ void p100_unpack_ptq1(const block_ptq1_0 * __restrict__ weights, float2 * __restrict__ panel, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (2*i < elements) {
        panel[i] = p100_ptq1_pair(weights[2*i/QK_PTQ1_0], 2*i % QK_PTQ1_0);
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

// Keep the kernel arguments as template parameters. NVCC with MSVC cannot
// use a captured constexpr from an outer lambda to specialize the launch.
template<ggml_type type, int cols>
static void p100_launch_dense(bool split, const ggml_cuda_kernel_launch_params & params,
        const ggml_tensor * w, const float * x, float * y, int nb, int rows, int stride) {
    if (split) {
        ggml_cuda_kernel_launch(p100_gemv<type, cols, true>, params, w->data, x, y, nb, rows, w->nb[1], stride);
    } else {
        ggml_cuda_kernel_launch(p100_gemv<type, cols, false>, params, w->data, x, y, nb, rows, w->nb[1], stride);
    }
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

    return p100_dispatch(w->type, [&](auto format) {
        constexpr ggml_type type = decltype(format)::value;
        constexpr int qk = p100_block_qk<type>();
        const int nb = k / qk;
        const bool split = rows <= 1024 && nb >= 4;
        const ggml_cuda_kernel_launch_params params(
            dim3(split ? rows : (rows + 3) / 4), dim3(32, 4), 0, ctx.stream());
        switch (cols) {
            case 1: p100_launch_dense<type, 1>(split, params, w, input, output, nb, rows, stride); break;
            case 2: p100_launch_dense<type, 2>(split, params, w, input, output, nb, rows, stride); break;
            case 3: p100_launch_dense<type, 3>(split, params, w, input, output, nb, rows, stride); break;
            case 4: p100_launch_dense<type, 4>(split, params, w, input, output, nb, rows, stride); break;
            case 5: p100_launch_dense<type, 5>(split, params, w, input, output, nb, rows, stride); break;
            case 6: p100_launch_dense<type, 6>(split, params, w, input, output, nb, rows, stride); break;
            case 7: p100_launch_dense<type, 7>(split, params, w, input, output, nb, rows, stride); break;
            case 8: p100_launch_dense<type, 8>(split, params, w, input, output, nb, rows, stride); break;
            default: GGML_ABORT("invalid P100 column count");
        }
        return true;
    });
}

static inline bool p100_mul_mat_id_supported(
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    // PTQ1 is only registered for dense MUL_MAT. Keep the sync predicate
    // and actual dispatch identical, including when the user opts out.
    if (cc != GGML_CUDA_CC_PASCAL || !p100_gemv_enabled() || src0->type == GGML_TYPE_PTQ1_0 ||
            !p100_dispatch(src0->type, [](auto) { return true; })) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || dst->ne[2] > 8) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || src0->ne[0] > INT_MAX || src0->ne[1] > INT_MAX-4 ||
        src0->ne[2] > INT_MAX || src1->ne[1] < 1 || dst->ne[1] > 65535 || dst->ne[2] < 1) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 || src1->nb[2] % sizeof(float) != 0 ||
        dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0 ||
        ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    if (ggml_prec_get_src(dst, 1) != GGML_PREC_UNDEFINED || ggml_get_src_scale(dst, 0) || ggml_get_src_scale(dst, 1)) {
        return false;
    }
    return true;
}

template<ggml_type type, bool split>
static void p100_launch_id(const ggml_cuda_kernel_launch_params & params, const ggml_tensor * w,
        const ggml_tensor * x, const ggml_tensor * ids, ggml_tensor * dst, int nb, int rows) {
    ggml_cuda_kernel_launch(p100_gemv_id<type, split>, params, w->data, static_cast<const float *>(x->data),
            static_cast<const int32_t *>(ids->data), static_cast<float *>(dst->data), nb, rows,
            w->nb[1], w->nb[2], int(w->ne[2]), int(x->ne[1]),
            int64_t(x->nb[1]/sizeof(float)), int64_t(x->nb[2]/sizeof(float)),
            int64_t(dst->nb[1]/sizeof(float)), int64_t(dst->nb[2]/sizeof(float)), int64_t(ids->nb[1]/sizeof(int32_t)));
}

static void p100_mul_mat_id(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {
    const int k = src0->ne[0];
    const int rows = src0->ne[1];
    const int n_expert_used = dst->ne[1];
    const int n_tokens = dst->ne[2];

    const bool launched = p100_dispatch(src0->type, [&](auto format) {
        constexpr ggml_type type = decltype(format)::value;
        if constexpr (type == GGML_TYPE_PTQ1_0) {
            return false;
        } else {
            const int nb = k / p100_block_qk<type>();
            const bool split = rows <= 1024 && nb >= 4;
            const ggml_cuda_kernel_launch_params params(
                dim3(split ? rows : (rows + 3)/4, n_expert_used, n_tokens), dim3(32, 4), 0, ctx.stream());
            if (split) {
                p100_launch_id<type, true>(params, src0, src1, ids, dst, nb, rows);
            } else {
                p100_launch_id<type, false>(params, src0, src1, ids, dst, nb, rows);
            }
            return true;
        }
    });
    GGML_ASSERT(launched);
}
