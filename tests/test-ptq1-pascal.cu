#include "mmvq-ptq1-pascal.cuh"
#include "quantize-unpack.cuh"
#include "quantize.cuh"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include <vector>
#include <random>
#include <cstdio>
#include <functional>

// Independent AoS reference from spiritbuun/buun-llama-cpp, vecdotq.cuh.
static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1_cuda(const void * __restrict__ vbq,
                                                               const block_q8_1 * __restrict__ bq8_1,
                                                               const int & kbx,
                                                               const int & iqs) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    int sumi[4] = {};

    // Widen four bytes to 16-bit lanes so multiply-by-three cannot carry between bytes.
#    pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t packed = get_int_b4(bq->qs, g);
        uint32_t       v_lo   = __byte_perm(packed, 0, 0x4140);
        uint32_t       v_hi   = __byte_perm(packed, 0, 0x4342);

#    pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3;
            const uint32_t w_hi = v_hi * 3;
            v_lo                = w_lo & 0x00FF00FF;
            v_hi                = w_hi & 0x00FF00FF;

            const int q = __vsub4(__byte_perm(w_lo, w_hi, 0x7531), 0x01010101);
            const int e = t * 16 + 4 * g;
            const int u = get_int_b4(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            sumi[e >> 5] = ggml_cuda_dp4a(q, u, sumi[e >> 5]);
        }
    }

#    pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t packed = get_int_b4(bq->qs + 16, g);
        uint32_t       v_lo   = __byte_perm(packed, 0, 0x4140);
        uint32_t       v_hi   = __byte_perm(packed, 0, 0x4342);

#    pragma unroll
        for (int t = 0; t < 5; ++t) {
            const uint32_t w_lo = v_lo * 3;
            const uint32_t w_hi = v_hi * 3;
            v_lo                = w_lo & 0x00FF00FF;
            v_hi                = w_hi & 0x00FF00FF;

            const int q = __vsub4(__byte_perm(w_lo, w_hi, 0x7531), 0x01010101);
            const int e = 80 + t * 8 + 4 * g;
            const int u = get_int_b4(bq8_1[iqs + (e >> 5)].qs, (e & 31) >> 2);
            sumi[e >> 5] = ggml_cuda_dp4a(q, u, sumi[e >> 5]);
        }
    }

    uint32_t v = (uint32_t) bq->qh[0] | ((uint32_t) bq->qh[1] << 16);
#    pragma unroll
    for (int t = 0; t < 4; t += 2) {
        const uint32_t w0 = v * 3;
        v                 = w0 & 0x00FF00FF;
        const uint32_t w1 = v * 3;
        v                 = w1 & 0x00FF00FF;

        const int q = __vsub4(__byte_perm(w0, w1, 0x7531), 0x01010101);
        const int u = get_int_b4(bq8_1[iqs + 3].qs, 6 + t / 2);
        sumi[3] = ggml_cuda_dp4a(q, u, sumi[3]);
    }

    float acc = 0.0f;
#    pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc += __low2float(bq8_1[iqs + k].ds) * (float) sumi[k];
    }
    return (float) bq->d * acc;
}

static __global__ void reference(const block_ptq1_0 * w,const block_q8_1 * a,
        float * dst,int k,int m,int padded) {
    float v = 0;
    for (int kb = threadIdx.x; kb < k/128; kb += 32)
        v += vec_dot_ptq1_0_q8_1_cuda(w+size_t(blockIdx.x)*(k/128),
            a+size_t(blockIdx.y)*(padded/32),kb,4*kb);
    v = warp_reduce_sum(v);
    if (threadIdx.x == 0) dst[size_t(blockIdx.y)*m+blockIdx.x] = v;
}

static float timing(const std::function<void()> & f) {
    for(int i=0;i<5;++i) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start,end; CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(start));
    for(int i=0;i<40;++i) f();
    CUDA_CHECK(cudaEventRecord(end));CUDA_CHECK(cudaEventSynchronize(end));
    float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(end));return ms/40;
}

static void shape(int k,int m,int n,bool bench,bool extreme=false) {
    std::mt19937 rng(1234+k+m+n);
    std::vector<block_ptq1_0> hw(size_t(k/128)*m);
    for(auto & b:hw) {
        for(auto & q:b.qs) q=rng()%243;
        for(auto & q:b.qh) q=rng()%81;
        b.d=__float2half(float(1+rng()%16)/32);
    }
    std::vector<float> hx(k*n);
    for(size_t i=0;i<hx.size();++i) hx[i]=extreme ?
        (i/32%3==0 ? 0.0f : (i%32==0 ? 127.0f : (i%3==0 ? -126.0f : 3.25f))) :
        float(int(rng()%20001)-10000)/3333;
    block_ptq1_0 * w;float * x,* dst,* ref;uint32_t * a;block_q8_1 * aos;
    const int padded=GGML_PAD(k,MATRIX_ROW_PADDING);
    CUDA_CHECK(cudaMalloc(&w,hw.size()*sizeof(*w)));CUDA_CHECK(cudaMalloc(&x,hx.size()*4));
    CUDA_CHECK(cudaMalloc(&a,ptq1_pascal_bytes(k,n)));CUDA_CHECK(cudaMalloc(&aos,size_t(padded/32)*n*sizeof(*aos)));
    CUDA_CHECK(cudaMalloc(&dst,size_t(m)*n*4));CUDA_CHECK(cudaMalloc(&ref,size_t(m)*n*4));
    CUDA_CHECK(cudaMemcpy(w,hw.data(),hw.size()*sizeof(*w),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x,hx.data(),hx.size()*4,cudaMemcpyHostToDevice));
    quantize_ptq1_pascal_cuda(x,a,k,n,k,nullptr);
    quantize_row_q8_1_cuda(x,GGML_TYPE_F32,aos,k,k,k*n,k*n,padded,n,1,1,nullptr);
    reference<<<dim3(m,n),32>>>(w,aos,ref,k,m,padded);
    CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> expected(size_t(m)*n),out(expected.size());
    CUDA_CHECK(cudaMemcpy(expected.data(),ref,expected.size()*4,cudaMemcpyDeviceToHost));
    // Verify every activation byte, FP16 scale and exact integer sum against
    // the existing AoS quantizer. Never use rounded floating-point sums.
    std::vector<uint32_t> ha(ptq1_pascal_bytes(k,n)/4);
    std::vector<block_q8_1> hq(size_t(padded/32)*n);
    CUDA_CHECK(cudaMemcpy(ha.data(),a,ha.size()*4,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq.data(),aos,hq.size()*sizeof(*aos),cudaMemcpyDeviceToHost));
    const int pitch=ptq1_pascal_pitch(k);
    for(int col=0;col<n;++col) for(int kb=0;kb<k/128;++kb) for(int j=0;j<4;++j) {
        const auto & b=hq[col*(padded/32)+kb*4+j];int sum=0;
        for(int e=0;e<32;++e) {
            sum+=b.qs[e];
            uint32_t word=ha[(size_t(col)*36+j*8+e/4)*pitch+kb];
            if(int8_t(word>>(8*(e%4)))!=b.qs[e]) GGML_ABORT("Q8 byte mismatch");
        }
        uint32_t meta=ha[(size_t(col)*36+32+j)*pitch+kb];
        uint16_t d;memcpy(&d,&b.ds,2);
        if((meta&65535)!=d || int16_t(meta>>16)!=sum) GGML_ABORT("Q8 scale/sum mismatch");
    }
    // Independent scalar CPU arithmetic on selected output rows.
    const auto * traits=ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    std::vector<float> deq(k);
    for(int row : {0,m/2,m-1}) {
        traits->to_float(hw.data()+size_t(row)*(k/128),deq.data(),k);
        for(int col=0;col<n;++col) {
            double value=0;
            for(int e=0;e<k;++e) {
                const auto & b=hq[col*(padded/32)+e/32];ggml_fp16_t d;memcpy(&d,&b.ds,2);
                value+=double(deq[e])*GGML_FP16_TO_FP32(d)*int(b.qs[e%32]);
            }
            if(fabs(value-expected[size_t(col)*m+row])>1e-4*(1+fabs(value)))
                GGML_ABORT("CPU oracle mismatch k=%d m=%d n=%d row=%d col=%d cpu=%g gpu=%g scale=%g",
                    k,m,n,row,col,value,expected[size_t(col)*m+row],__half2float(hw[0].d));
        }
    }
    double quant_us = bench ? timing([&]{quantize_ptq1_pascal_cuda(x,a,k,n,k,nullptr);})*1000 : 0;
    for(int threads:{96,128,160,192}) for(int rows:{1,2,4}) for(bool flat:{true,false}) {
        auto launch=[&]{ptq1_pascal_launch({threads,rows,flat},w,a,dst,k,m,n,k/128,m,{},nullptr);};
        launch();CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(out.data(),dst,out.size()*4,cudaMemcpyDeviceToHost));
        double err=0,norm=0,maxabs=0;
        for(size_t i=0;i<out.size();++i) {double d=out[i]-expected[i];err+=d*d;norm+=double(expected[i])*expected[i];maxabs=fmax(maxabs,fabs(d));}
        if(!std::isfinite(err) || err/fmax(norm,1e-30)>1e-10) GGML_ABORT("Pascal PTQ1 oracle mismatch");
        double us=bench ? timing(launch)*1000 : 0;
        printf("{\"k\":%d,\"m\":%d,\"n\":%d,\"threads\":%d,\"rows\":%d,\"ownership\":\"%s\",\"gemv_us\":%.6f,\"quant_us\":%.6f,\"nmse\":%.12g,\"max_abs\":%.8g}\n",
            k,m,n,threads,rows,flat?"flat":"warp",us,quant_us,err/fmax(norm,1e-30),maxabs);
        fflush(stdout);
    }
    if (bench) {
        const auto c=ptq1_pascal_select(k);
        // Isolate raw-digit correction and GP104 read-only caching while
        // holding geometry, Q8 bytes, and the weight lookahead unchanged.
        double normal=timing([&]{ptq1_pascal_launch(c,w,a,dst,k,m,n,k/128,m,{},nullptr);})*1000;
        double centered,uncached;
        auto verify=[&] {
            CUDA_CHECK(cudaMemcpy(out.data(),dst,out.size()*4,cudaMemcpyDeviceToHost));
            double err=0,norm=0;
            for(size_t i=0;i<out.size();++i) {double d=out[i]-expected[i];err+=d*d;norm+=double(expected[i])*expected[i];}
            if(!std::isfinite(err) || err/fmax(norm,1e-30)>1e-10) GGML_ABORT("Ablation oracle mismatch");
        };
#define PTQ1_ABLATE(T,R) \
        centered=timing([&]{ptq1_pascal_launch_ownership<T,R,false,true>(c.flat,w,a,dst,k,m,n,k/128,m,{},nullptr);})*1000; verify(); \
        uncached=timing([&]{ptq1_pascal_launch_ownership<T,R,true,false>(c.flat,w,a,dst,k,m,n,k/128,m,{},nullptr);})*1000; verify();
        if(c.threads==96 && c.rows==4) {PTQ1_ABLATE(96,4)}
        else if(c.threads==96 && c.rows==2) {PTQ1_ABLATE(96,2)}
        else {PTQ1_ABLATE(128,4)}
#undef PTQ1_ABLATE
        printf("{\"ablation\":true,\"k\":%d,\"m\":%d,\"n\":%d,\"threads\":%d,\"rows\":%d,\"ownership\":\"%s\",\"raw_ldg_us\":%.6f,\"centered_ldg_us\":%.6f,\"raw_l2_us\":%.6f}\n",
            k,m,n,c.threads,c.rows,c.flat?"flat":"warp",normal,centered,uncached);
    }
    CUDA_CHECK(cudaFree(w));CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(a));CUDA_CHECK(cudaFree(aos));CUDA_CHECK(cudaFree(dst));CUDA_CHECK(cudaFree(ref));
}

// Exercise actual ggml dispatch. Each activation block contains 127, so the
// Q8 scale is exactly one in both the GEMV and the MMQ operand layouts.
static void check_dispatch(ggml_backend_t backend, int k, int m, int n) {
    ggml_context * ctx = ggml_init({2*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, k, m);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx, w, x);
    GGML_ASSERT(ggml_backend_supports_op(backend, y));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);

    std::mt19937 rng(k + 17*m + n);
    std::vector<float> weights(k*m), input(k*n), result(m*n);
    for (auto & v : weights) v = float(int(rng()%3) - 1);
    for (int i = 0; i < k*n; ++i) input[i] = i%32 == 0 ? 127.0f : float(int(rng()%255) - 127);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    const auto * traits = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    traits->from_float_ref(weights.data(), packed.data(), k*m);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            float expected = 0;
            for (int t = 0; t < k; ++t) expected += weights[i*k+t]*input[j*k+t];
            if (expected != result[j*m+i]) {
                GGML_ABORT("PTQ1 dispatch mismatch K=%d M=%d N=%d row=%d col=%d expected=%g got=%g",
                    k,m,n,i,j,expected,result[j*m+i]);
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// Make the Q8 activation scale exactly 1 in every block. Distinct gate/up
// rows and biases catch swapped operands, including on a partial final CTA.
static void check_epilogue(ggml_backend_t backend, ggml_type type, int n, bool glu, bool bias) {
    constexpr int k = 384, m = 37;
    auto * ctx = ggml_init({2*1024*1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, type, k, m);
    auto * g = ggml_dup_tensor(ctx, w);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
    auto * c = ggml_dup_tensor(ctx, b);
    auto * up = ggml_mul_mat(ctx, w, x);
    auto * gate = ggml_mul_mat(ctx, g, x);
    if (bias) {
        up = ggml_add(ctx, up, b);
        gate = ggml_add(ctx, gate, c);
    }
    auto * y = glu ? ggml_swiglu_split(ctx, gate, up) : up;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::vector<float> input(k*n), result(m*n), up_bias(m), gate_bias(m);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < k; i += 32) {
            input[j*k+i] = 127;
        }
        input[j*k+1] = 2+j;
        input[j*k+2] = 1-j;
    }
    for (int i = 0; i < m; ++i) {
        up_bias[i] = (i-15)*0.125f;
        gate_bias[i] = (i-20)*0.0625f;
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(b, up_bias.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_set(c, gate_bias.data(), 0, ggml_nbytes(c));
    const auto * traits = ggml_get_type_traits(type);
    auto make_weights = [&](ggml_tensor * t, int pos) {
        std::vector<float> a(k*m);
        for (int i = 0; i < m; ++i) {
            a[i*k+pos] = (i % (pos+1) == 0) ? -1.0f : 1.0f;
        }
        std::vector<uint8_t> packed(ggml_nbytes(t));
        traits->from_float_ref(a.data(), packed.data(), k*m);
        traits->to_float(packed.data(), a.data(), k*m);
        ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
        return a;
    };
    const auto u = make_weights(w, 1);
    const auto v = make_weights(g, 2);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const float a = u[i*k+1]*input[j*k+1] + (bias ? up_bias[i] : 0);
            const float z = v[i*k+2]*input[j*k+2] + (bias ? gate_bias[i] : 0);
            const float ref = glu ? a*z/(1.0f + expf(-z)) : a;
            GGML_ASSERT(fabsf(result[j*m+i] - ref) < 1e-4f*(1.0f + fabsf(ref)));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc,char ** argv) {
    int count = 0;
    const auto err = cudaGetDeviceCount(&count);
    if (err == cudaErrorInsufficientDriver || err == cudaErrorNoDevice) return 77;
    CUDA_CHECK(err);
    if (!count) return 77;
    ggml_context * init=ggml_init({1024,nullptr,true});ggml_free(init);
    ggml_backend_t backend=ggml_backend_cuda_init(0);
    if(!backend) return 1;
    const auto & device=ggml_cuda_info().devices[0];
    if(device.cc!=610) {fprintf(stderr,"This sweep targets sm_61; detected %d\n",device.cc);ggml_backend_free(backend);return 77;}
    bool bench=argc>1 && !strcmp(argv[1],"--bench");
    if(bench && argc==5) shape(atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),true);
    else if(bench) for(auto s: std::initializer_list<std::pair<int,int>>{{5120,1024},{5120,6144},{5120,10240},{5120,12288},{5120,17408},{6144,5120},{17408,5120},{5120,248320}})
        for(int n:{1,2,4}) shape(s.first,s.second,n,true);
    else {
        for (int n : {1,4,5,17,64,71}) {
            check_dispatch(backend, 512, 128, n);
            check_dispatch(backend, 768, 37, n);
        }
        check_dispatch(backend, 384, 37, 9);
        check_dispatch(backend, 4096, 128, 7);
        check_epilogue(backend, GGML_TYPE_Q8_0, 1, false, true);
        check_epilogue(backend, GGML_TYPE_PTQ1_0, 1, false, true);
        check_epilogue(backend, GGML_TYPE_PTQ1_0, 1, true, true);
        check_epilogue(backend, GGML_TYPE_PTQ1_0, 4, true, false);
        for(int k:{128,384,4096,5120,6144,17408}) for(int n:{1,2,3,4}) shape(k,37,n,false);
        shape(5120,37,4,false,true);
        for (int n : {5,8,17}) shape(5120,37,n,false);
    }
    ggml_backend_free(backend);return 0;
}
