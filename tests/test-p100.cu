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
    constexpr int qk = p100_block_qk<type>();
    constexpr int values = qk/32;
    GGML_ASSERT(qk == ggml_blck_size(type));
    // Each column selects exactly one weight per lane. Verify all positions
    // through the actual block dot code, including the PTQ1 paired layout.
    float probe[values*qk] = {};
    for (int i = 0; i < qk; ++i) {
        const int col = type == GGML_TYPE_PTQ1_0 ? 2*(i/64) + i%2 : i/32;
        probe[col*qk+i] = 1.0f;
    }
    for (int ib = 0; ib < k*m/qk; ++ib) {
        const auto * block = packed.data() + ib*traits->type_size;
        for (int lane = 0; lane < 32; ++lane) {
            float dot[values] = {};
            p100_block_dot<type, values>(block, 0, lane, probe, qk, dot);
            for (int c = 0; c < values; ++c) {
                const int pos = type == GGML_TYPE_PTQ1_0 ? 64*(c/2) + 2*lane + c%2 : 32*c + lane;
                if (dot[c] != w[ib*qk + pos]) {
                    GGML_ABORT("%s block %d index %d got %g expected %g",
                            ggml_type_name(type), ib, pos, dot[c], w[ib*qk + pos]);
                }
            }
        }
    }
    const int stride = k + 3; // unaligned second column and padding
    std::vector<float> input(std::max(n, 8)*stride), result(n*m);
    for (auto & value : input) {
        value = float(int(rng()%2001)-1000) / 1000;
    }
    if (!gpu && n > 8) {
        return; // PTQ1 prefill uses cuBLAS, exercised on the device.
    }
    if (!gpu) {
        // Reproduce the one- and four-warp reductions for strided inputs.
        const int warps = m <= 1024 && k/qk >= 4 ? 4 : 1;
        for (int i = 0; i < m; ++i) {
            const auto * row = packed.data() + i*ggml_row_size(type, k);
            for (int warp = 0; warp < warps; ++warp) {
                float partial[32][8] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    for (int ib = warp; ib < k/qk; ib += warps) {
                        p100_block_dot<type, 8>(row, ib, lane, input.data(), stride, partial[lane]);
                    }
                }
                for (int step = 16; step > 0; step /= 2) {
                    for (int lane = 0; lane < step; ++lane) {
                        for (int j = 0; j < n; ++j) {
                            partial[lane][j] += partial[lane+step][j];
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    result[j*m+i] += partial[0][j];
                }
            }
        }
    } else {
        ggml_context * ctx = ggml_init({ 4*1024*1024, nullptr, true });
        auto * a = ggml_new_tensor_2d(ctx, type, k, m);
        auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride, n);
        auto * x = ggml_view_2d(ctx, storage, k, n, stride*sizeof(float), 0);
        auto * y = ggml_mul_mat(ctx, a, x);
        GGML_ASSERT(ggml_backend_supports_op(gpu, y));
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        GGML_ASSERT(buffer);
        ggml_backend_tensor_set(a, packed.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(storage, input.data(), 0, ggml_nbytes(storage));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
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
}

// Both the one-warp and split paths must zero skipped experts, honor
// non-packed ID and input strides, and broadcast input channels by slot.
static void check_moe(ggml_backend_t gpu, int k, int channels) {
    constexpr int m = 37, experts = 3, slots = 4, tokens = 3;
    constexpr int ids_stride = slots + 1;
    const int stride = k + 3;
    const int32_t ids[tokens*ids_stride] = {2, -1, 0, 2, 0, 1, 2, 1, 0, 0, -1, -1, -1, -1, 0};
    auto * ctx = ggml_init({4*1024*1024, nullptr, true});
    auto * a = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, k, m, experts);
    auto * xs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, stride, channels, tokens);
    auto * x = ggml_view_3d(ctx, xs, k, channels, tokens, stride*sizeof(float), stride*channels*sizeof(float), 0);
    auto * is = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids_stride, tokens);
    auto * id = ggml_view_2d(ctx, is, slots, tokens, ids_stride*sizeof(int32_t), 0);
    auto * y = ggml_mul_mat_id(ctx, a, x, id);
    GGML_ASSERT(ggml_backend_supports_op(gpu, y));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf);
    std::mt19937 rng(k + channels);
    std::vector<float> w(k*m*experts), input(stride*channels*tokens), result(m*slots*tokens, -123.0f);
    for (auto * data : { &w, &input }) {
        for (float & v : *data) {
            v = float(int(rng()%2001)-1000)/1000;
        }
    }
    const auto * traits = ggml_get_type_traits(a->type);
    std::vector<uint8_t> packed(ggml_nbytes(a));
    traits->from_float_ref(w.data(), packed.data(), w.size());
    traits->to_float(packed.data(), w.data(), w.size());
    ggml_backend_tensor_set(a, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(xs, input.data(), 0, ggml_nbytes(xs));
    ggml_backend_tensor_set(is, ids, 0, sizeof(ids));
    ggml_backend_tensor_set(y, result.data(), 0, ggml_nbytes(y));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int t = 0; t < tokens; ++t) {
        for (int slot = 0; slot < slots; ++slot) {
            const int expert = ids[t*ids_stride+slot];
            for (int row = 0; row < m; ++row) {
                double ref = 0;
                if (expert >= 0) {
                    for (int j = 0; j < k; ++j) {
                        ref += double(w[(expert*m+row)*k+j])*input[(t*channels+slot%channels)*stride+j];
                    }
                }
                const float actual = result[(t*slots+slot)*m+row];
                GGML_ASSERT(expert < 0 ? actual == 0.0f : std::abs(actual-ref) < 2e-4*(1+std::abs(ref)));
            }
        }
    }
    ggml_backend_buffer_free(buf);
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
    check<GGML_TYPE_Q6_K>(gpu, 1280, 65, 2);
    check<GGML_TYPE_Q4_0>(gpu, 544, 1025, 3);
    check<GGML_TYPE_PTQ1_0>(gpu, 512, 37, 17);
    if (gpu) {
        check_moe(gpu, 768, 1);
        check_moe(gpu, 1280, 2);
        // Cross the 64 MiB panel boundary and check the last partial panel.
        check<GGML_TYPE_PTQ1_0>(gpu, 4096, 4097, 9);
        ggml_backend_free(gpu);
        std::puts("P100 graph computations passed");
    }
    std::puts("All eleven P100 block dot products matched the GGML reference");
}
