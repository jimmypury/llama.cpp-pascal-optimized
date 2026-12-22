#pragma once

#include "p100-dequant.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

// One warp per output row. Read activations in coalesced pairs and reuse
// each decoded weight for all columns. No Q8 activation buffer or atomics.
template<ggml_type type, int cols>
static __global__ void p100_gemv(const void * weights, const float * x, float * y,
                               int k, int rows, int stride) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    float sums[cols] = {};
    for (int i = 2*lane; i < k; i += 64) {
        const float2 w = p100_pair<type>(weights, int64_t(row)*k + i);
#pragma unroll
        for (int col = 0; col < cols; ++col) {
            const float * v = x + int64_t(col)*stride + i;
            sums[col] = fmaf(w.x, v[0], fmaf(w.y, v[1], sums[col]));
        }
    }
#pragma unroll
    for (int col = 0; col < cols; ++col) {
        const float result = warp_reduce_sum<32, true>(sums[col]);
        if (lane == 0) {
            y[int64_t(col)*rows + row] = result;
        }
    }
}

static __global__ void p100_unpack_ptq1(const block_ptq1_0 * weights, float2 * panel, int elements) {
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

// Restricted to dense, normal-layout weights. Other shapes and explicitly
// quantized activations keep the existing backend dispatch.
static bool p100_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                         const ggml_tensor * x, ggml_tensor * y) {
    if (w->type != GGML_TYPE_PTQ1_0 &&
        (x->ne[1] > 4 || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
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
    static const bool enabled = [] {
        const char * mode = getenv("GGML_CUDA_P100_GEMV");
        return !mode || strcmp(mode, "off") != 0;
    }();
    if (!enabled || cols > 4) {
        if (w->type != GGML_TYPE_PTQ1_0) {
            return false;
        }
        p100_ptq1_prefill(ctx, static_cast<const block_ptq1_0 *>(w->data), input, output, k, rows, cols, stride);
        return true;
    }
    const ggml_cuda_kernel_launch_params params(dim3((rows+3)/4), dim3(32, 4), 0, ctx.stream());
    auto launch = [&](auto format) {
        constexpr ggml_type type = decltype(format)::value;
        switch (cols) {
            case 1: ggml_cuda_kernel_launch(p100_gemv<type, 1>, params, w->data, input, output, k, rows, stride); break;
            case 2: ggml_cuda_kernel_launch(p100_gemv<type, 2>, params, w->data, input, output, k, rows, stride); break;
            case 3: ggml_cuda_kernel_launch(p100_gemv<type, 3>, params, w->data, input, output, k, rows, stride); break;
            case 4: ggml_cuda_kernel_launch(p100_gemv<type, 4>, params, w->data, input, output, k, rows, stride); break;
            default: GGML_ABORT("invalid P100 column count");
        }
        return true;
    };
    switch (w->type) {
        case GGML_TYPE_Q4_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
        case GGML_TYPE_Q8_0:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
        case GGML_TYPE_Q4_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
        case GGML_TYPE_Q5_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        case GGML_TYPE_Q6_K:   return launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
        case GGML_TYPE_PTQ1_0: return launch(std::integral_constant<ggml_type, GGML_TYPE_PTQ1_0>{});
        default: return false;
    }
}
