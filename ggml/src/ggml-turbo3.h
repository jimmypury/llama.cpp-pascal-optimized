#pragma once
#include <math.h>

// TurboQuant 3-bit centroids from buun-llama-cpp. The attention graph
// applies the orthogonal transform to K/Q and V/output exactly once.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
#define T3_FN static __device__ __forceinline__
#else
#define T3_FN static inline
#endif

T3_FN float turbo3_centroid(int code) {
    const float table[8] = { -0.190685f, -0.117832f, -0.065717f, -0.021460f,
                              0.021460f,  0.065717f,  0.117832f,  0.190685f };
    return table[code];
}

T3_FN int turbo3_index(const block_turbo3_0 * b, int j) {
    return ((b->qs[j/4] >> (2*(j%4))) & 3) | (((b->signs[j/8] >> (j%8)) & 1) << 2);
}

// Scale the 128-dimensional codebook to the RMS of each 32-value block.
// Correct the reconstructed norm after assigning the nearest centroids.
T3_FN float turbo3_pack(const float * x, block_turbo3_0 * b) {
    float norm2 = 0.0f;
    for (int j = 0; j < QK_TURBO3; ++j) {
        norm2 += x[j]*x[j];
    }
    const float scale = 2.0f * sqrtf(norm2);
    float decoded2 = 0.0f;
    for (int i = 0; i < QK_TURBO3/8; ++i) {
        unsigned low = 0, high = 0;
        for (int j = 0; j < 8; ++j) {
            const float v = x[i*8+j];
            const float a = fabsf(v);
            const int m = (a > 0.0435885f*scale) + (a > 0.0917745f*scale) + (a > 0.1542585f*scale);
            const int code = v < 0 ? 3-m : 4+m;
            const float y = turbo3_centroid(code);
            decoded2 += y*y;
            low |= (code & 3) << (2*j);
            high |= (code >> 2) << j;
        }
        b->qs[2*i] = (uint8_t) low;
        b->qs[2*i+1] = (uint8_t) (low >> 8);
        b->signs[i] = (uint8_t) high;
    }
    return sqrtf(norm2/decoded2);
}

#undef T3_FN
