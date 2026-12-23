#include "ggml-cuda/p100-dequant.cuh"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Decode with the same code used by the GP100 kernels, comparing against
// the independent GGML CPU reference even on a runner without a driver.
template<ggml_type type>
static void check(ggml_backend_t gpu, int k, int m, int n) {
    const auto * traits = ggml_get_type_traits(type);
    std::mt19937 rng(101 + k + m + n);
    std::vector<float> w(k*m);
    for (int i = 0; i < k*m; ++i) {
        w[i] = i < k ? 0.f : float(int(rng()%2001)-1000) / (1000 + (i/32 % 17)*100);
    }
    std::vector<uint8_t> packed(ggml_row_size(type, k)*m);
    traits->from_float_ref(w.data(), packed.data(), k*m);
    traits->to_float(packed.data(), w.data(), k*m);
    for (int i = 0; i < k*m; i += 2) {
        const float2 pair = p100_pair<type>(packed.data(), i);
        if (pair.x != w[i] || pair.y != w[i+1]) {
            GGML_ABORT("%s decoder mismatch at %d: (%g, %g) vs (%g, %g)",
                       ggml_type_name(type), i, pair.x, pair.y, w[i], w[i+1]);
        }
    }
    if (!gpu) {
        return;
    }

    ggml_context * ctx = ggml_init({ 4*1024*1024, nullptr, true });
    const int stride = k + 3; // unaligned second column and padding
    auto * a = ggml_new_tensor_2d(ctx, type, k, m);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride, n);
    auto * x = ggml_view_2d(ctx, storage, k, n, stride*sizeof(float), 0);
    auto * y = ggml_mul_mat(ctx, a, x);
    GGML_ASSERT(ggml_backend_supports_op(gpu, y));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    std::vector<float> input(n*stride), result(n*m);
    for (auto & value : input) {
        value = float(int(rng()%2001)-1000) / 1000;
    }
    ggml_backend_tensor_set(a, packed.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(storage, input.data(), 0, ggml_nbytes(storage));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double ref = 0;
            for (int l = 0; l < k; ++l) {
                ref += double(w[i*k+l]) * input[j*stride+l];
            }
            const float actual = result[j*m+i];
            if (!std::isfinite(actual) || std::abs(actual-ref) > 2e-4*(1+std::abs(ref))) {
                GGML_ABORT("%s K=%d M=%d N=%d row=%d col=%d got %g expected %g",
                           ggml_type_name(type), k, m, n, i, j, actual, ref);
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    ggml_backend_t gpu = nullptr;
    if (argc == 1) {
        cudaDeviceProp prop = {};
        const auto err = cudaGetDeviceProperties(&prop, 0);
        if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver ||
            (err == cudaSuccess && (prop.major != 6 || prop.minor != 0))) {
            std::puts("SKIP: select an SM 6.0 GPU with CUDA_VISIBLE_DEVICES");
            return 77;
        }
        GGML_ASSERT(err == cudaSuccess);
        ggml_backend_load_all();
        gpu = ggml_backend_init_by_name("CUDA0", nullptr);
        GGML_ASSERT(gpu);
    } else if (argc != 2 || strcmp(argv[1], "--host") != 0) {
        return 2;
    }
    for (int n : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        check<GGML_TYPE_Q4_0>(gpu, 544, 37, n);
        check<GGML_TYPE_Q4_1>(gpu, 544, 37, n);
        check<GGML_TYPE_Q5_0>(gpu, 544, 37, n);
        check<GGML_TYPE_Q5_1>(gpu, 544, 37, n);
        check<GGML_TYPE_Q8_0>(gpu, 544, 37, n);
        check<GGML_TYPE_Q2_K>(gpu, 768, 37, n);
        check<GGML_TYPE_Q3_K>(gpu, 768, 37, n);
        check<GGML_TYPE_Q4_K>(gpu, 768, 37, n);
        check<GGML_TYPE_Q5_K>(gpu, 768, 37, n);
        check<GGML_TYPE_Q6_K>(gpu, 768, 37, n);
        check<GGML_TYPE_PTQ1_0>(gpu, 384, 37, n);
    }
    // Exercise small-M 1-row Split-K path (nb >= 4, rows <= 1024)
    check<GGML_TYPE_Q4_K>(gpu, 1024, 64, 2);
    check<GGML_TYPE_Q6_K>(gpu, 1024, 64, 2);
    check<GGML_TYPE_PTQ1_0>(gpu, 512, 37, 17);
    if (gpu) {
        // Cross the 64 MiB panel boundary and check the last partial panel.
        check<GGML_TYPE_PTQ1_0>(gpu, 4096, 4097, 9);
        ggml_backend_free(gpu);
        std::puts("P100 graph computations passed");
    }
    std::puts("All eleven P100 weight decoders matched the GGML reference");
}
