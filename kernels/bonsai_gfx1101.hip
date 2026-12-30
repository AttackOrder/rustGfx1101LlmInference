// Hand-tuned gfx1101 (RDNA3 / Radeon RX 7800 XT, Wave32) HIP kernels for:
//   - Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf (qwen35 hybrid Gated DeltaNet + Full Attn + MTP Q4_0)
//   - Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf (qwen3vl_merger BF16 ViT)
//
// Optimized specifically for gfx1101:
//   - Native Wave32 shuffles, v_dot2_f32_f16 (fdot2), v_wmma_f32_16x16x16_{f16,bf16}_w32
//   - Coalesced 512B uint4 weight loads + LDS-staged 64x64 WMMA tiles
//   - Zero-spill templated small-batch GEMV (M=1..5) for MTP speculative verification
//   - Device-pointer kv_pos for zero-overhead HIP Graph capture & replay

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <math.h>

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
typedef _Float16 f16x16_t __attribute__((ext_vector_type(16)));
typedef short bf16x16_t __attribute__((ext_vector_type(16)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float wave32_sum(float v) {
    int iv = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x0B1, 0xF, 0xF, true));
    iv = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201F));
    v += __shfl_xor(v, 16, 32);
    return v;
}

static __device__ __forceinline__ float wave32_max(float v) {
    int iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x0B1, 0xF, 0xF, true)));
    iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x04E, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201F)));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

static __device__ __forceinline__ float halfwave_sum(float v) {
    int iv = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x0B1, 0xF, 0xF, true));
    iv = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101F));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201F));
    return v;
}

static __device__ __forceinline__ float halfwave_max(float v) {
    int iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x0B1, 0xF, 0xF, true)));
    iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x04E, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101F)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201F)));
    return v;
}

static __device__ __forceinline__ void halfwave_max_pair(float& a, float& b) {
    a = fmaxf(a, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, a), 0x0B1, 0xF, 0xF, true)));
    b = fmaxf(b, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, b), 0x0B1, 0xF, 0xF, true)));
    a = fmaxf(a, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, a), 0x04E, 0xF, 0xF, true)));
    b = fmaxf(b, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, b), 0x04E, 0xF, 0xF, true)));
    float sa4 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, a), 0x101F));
    float sb4 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, b), 0x101F));
    a = fmaxf(a, sa4);
    b = fmaxf(b, sb4);
    float sa8 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, a), 0x201F));
    float sb8 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, b), 0x201F));
    a = fmaxf(a, sa8);
    b = fmaxf(b, sb8);
}

static __device__ __forceinline__ void halfwave_sum_pair(float& a, float& b) {
    a += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, a), 0x0B1, 0xF, 0xF, true));
    b += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, b), 0x0B1, 0xF, 0xF, true));
    a += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, a), 0x04E, 0xF, 0xF, true));
    b += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, b), 0x04E, 0xF, 0xF, true));
    float sa4 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, a), 0x101F));
    float sb4 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, b), 0x101F));
    a += sa4;
    b += sb4;
    float sa8 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, a), 0x201F));
    float sb8 = __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, b), 0x201F));
    a += sa8;
    b += sb8;
}

static __device__ __forceinline__ float fdot2_h2(__half2 a, __half2 b, float c) {
    return __builtin_amdgcn_fdot2(
        __builtin_bit_cast(f16x2_t, a),
        __builtin_bit_cast(f16x2_t, b),
        c,
        false
    );
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float gelu_f32(float x) {
    const float c = 0.7978845608028654f; // sqrt(2/pi)
    float t = tanhf(c * (x + 0.044715f * x * x * x));
    return 0.5f * x * (1.0f + t);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(&f);
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

// ============================================================================
// 1. In-block 1024-point Normalized Sylvester Walsh-Hadamard Transform (FWHT)
// ============================================================================
static __device__ __forceinline__ void fwht_1024_block(
    float v0, float v1, float v2, float v3,
    float* __restrict__ smem,
    int tid
) {
    float t0 = v0 + v1; float t1 = v0 - v1;
    float t2 = v2 + v3; float t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;

    const int lane = tid & 31;
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float o0 = __shfl_xor(v0, s, 32);
        float o1 = __shfl_xor(v1, s, 32);
        float o2 = __shfl_xor(v2, s, 32);
        float o3 = __shfl_xor(v3, s, 32);
        if ((lane & s) == 0) {
            v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
        } else {
            v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
        }
    }

    const int base = tid * 4;
    smem[base + 0] = v0;
    smem[base + 1] = v1;
    smem[base + 2] = v2;
    smem[base + 3] = v3;
    __syncthreads();

    if (tid < 128) {
        float u0 = smem[tid +   0];
        float u1 = smem[tid + 128];
        float u2 = smem[tid + 256];
        float u3 = smem[tid + 384];
        float u4 = smem[tid + 512];
        float u5 = smem[tid + 640];
        float u6 = smem[tid + 768];
        float u7 = smem[tid + 896];

        float a0 = u0 + u1, a1 = u0 - u1;
        float a2 = u2 + u3, a3 = u2 - u3;
        float a4 = u4 + u5, a5 = u4 - u5;
        float a6 = u6 + u7, a7 = u6 - u7;

        float b0 = a0 + a2, b2 = a0 - a2;
        float b1 = a1 + a3, b3 = a1 - a3;
        float b4 = a4 + a6, b6 = a4 - a6;
        float b5 = a5 + a7, b7 = a5 - a7;

        const float sc = 0.03125f;
        smem[tid +   0] = (b0 + b4) * sc;
        smem[tid + 512] = (b0 - b4) * sc;
        smem[tid + 128] = (b1 + b5) * sc;
        smem[tid + 640] = (b1 - b5) * sc;
        smem[tid + 256] = (b2 + b6) * sc;
        smem[tid + 768] = (b2 - b6) * sc;
        smem[tid + 384] = (b3 + b7) * sc;
        smem[tid + 896] = (b3 - b7) * sc;
    }
    __syncthreads();
}

// ============================================================================
// 2. PQ2_0 Tile-Major [N/16, nb, 2, 16, 4] Wave32-Native GEMV & WMMA Kernels!
//    Every Wave32 loads 32 x uint4 = 512 CONTIGUOUS BYTES in 1 single coalesced
//    transaction! Powers M=1 GEMV, M=2..16 MTP WMMA, and M>16 Prefill WMMA!
// ============================================================================

static __device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return __builtin_bit_cast(__half2, u);
}

static __device__ __forceinline__ float dot_word_pq2_h2(
    uint32_t p,
    const __half2* __restrict__ xp,
    float acc
) {
    const __half2 h_bias = __half2(__float2half(-1025.0f), __float2half(-1025.0f));
    float a0 = acc, a1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        uint32_t bits0 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t bits1 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        __half2 w0 = __hadd2(u32_to_h2(bits0), h_bias);
        __half2 w1 = __hadd2(u32_to_h2(bits1), h_bias);
        a0 = fdot2_h2(w0, xp[k], a0);
        a1 = fdot2_h2(w1, xp[k + 1], a1);
    }
    return a0 + a1;
}

// Ultra-fast M=1 Decode GEMV on Tile-Major [N/16, nb, 2, 16, 4]:
//   - Direct L1 scalar broadcast of x (ZERO LDS barrier) + 2-block prefetch (591 GB/s cold GDDR6!)
extern "C" __global__ void pq2_0_gemv_m1(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half2* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N
) {
    __shared__ float s_wave[4][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int tile = blockIdx.x;
    const int row = tile * 16 + r16;
    if (row >= N) return;

    const int nb = K >> 7;
    const uint4* qs4_tile = reinterpret_cast<const uint4*>(qs) + (size_t)tile * nb * 32;
    const __half* sc_tile = scales + (size_t)tile * nb * 16;

    float sum = 0.0f;

    int blk = wave;
    for (; blk + 4 < nb; blk += 8) {
        const uint4 w4_0 = qs4_tile[(size_t)blk * 32 + lane];
        const float d0 = __half2float(sc_tile[(size_t)blk * 16 + r16]);
        const uint4 w4_1 = qs4_tile[(size_t)(blk + 4) * 32 + lane];
        const float d1 = __half2float(sc_tile[(size_t)(blk + 4) * 16 + r16]);

        const __half2* xbase0 = x + blk * 64 + half * 32;
        float a0 = 0.0f;
        const uint32_t words0[4] = { w4_0.x, w4_0.y, w4_0.z, w4_0.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xbase0 + wi * 8);
            const uint4 t0 = x4[0], t1 = x4[1];
            const __half2 xv[8] = {
                u32_to_h2(t0.x), u32_to_h2(t0.y), u32_to_h2(t0.z), u32_to_h2(t0.w),
                u32_to_h2(t1.x), u32_to_h2(t1.y), u32_to_h2(t1.z), u32_to_h2(t1.w)
            };
            a0 = dot_word_pq2_h2(words0[wi], xv, a0);
        }
        sum += a0 * d0;

        const __half2* xbase1 = x + (blk + 4) * 64 + half * 32;
        float a1 = 0.0f;
        const uint32_t words1[4] = { w4_1.x, w4_1.y, w4_1.z, w4_1.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xbase1 + wi * 8);
            const uint4 t0 = x4[0], t1 = x4[1];
            const __half2 xv[8] = {
                u32_to_h2(t0.x), u32_to_h2(t0.y), u32_to_h2(t0.z), u32_to_h2(t0.w),
                u32_to_h2(t1.x), u32_to_h2(t1.y), u32_to_h2(t1.z), u32_to_h2(t1.w)
            };
            a1 = dot_word_pq2_h2(words1[wi], xv, a1);
        }
        sum += a1 * d1;
    }

    for (; blk < nb; blk += 4) {
        const uint4 w4 = qs4_tile[(size_t)blk * 32 + lane];
        const float d = __half2float(sc_tile[(size_t)blk * 16 + r16]);

        const __half2* xbase = x + blk * 64 + half * 32;
        float a = 0.0f;
        const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xbase + wi * 8);
            const uint4 t0 = x4[0], t1 = x4[1];
            const __half2 xv[8] = {
                u32_to_h2(t0.x), u32_to_h2(t0.y), u32_to_h2(t0.z), u32_to_h2(t0.w),
                u32_to_h2(t1.x), u32_to_h2(t1.y), u32_to_h2(t1.z), u32_to_h2(t1.w)
            };
            a = dot_word_pq2_h2(words[wi], xv, a);
        }
        sum += a * d;
    }

    sum += __shfl_xor(sum, 16, 32);

    if (half == 0) {
        s_wave[wave][r16] = sum;
    }
    __syncthreads();

    if (tid < 16) {
        float tot = s_wave[0][tid] + s_wave[1][tid] + s_wave[2][tid] + s_wave[3][tid];
        int out_row = tile * 16 + tid;
        if (out_row < N) {
            out[out_row] = (residual != nullptr) ? (tot + residual[out_row]) : tot;
        }
    }
}

// (2-wave GEMV tested and reverted: 4-wave pq2_0_gemv_m1 matches RDNA3's 4 SIMD32/CU = 590.9 GB/s!)

// Zero-spill register helper: load 16 consecutive _Float16 values into f16x16_t without taking address!
static __device__ __forceinline__ f16x16_t load_f16x16(const __half* __restrict__ p) {
    const _Float16* fp = reinterpret_cast<const _Float16*>(p);
    return f16x16_t{
        fp[0],  fp[1],  fp[2],  fp[3],  fp[4],  fp[5],  fp[6],  fp[7],
        fp[8],  fp[9],  fp[10], fp[11], fp[12], fp[13], fp[14], fp[15]
    };
}

// Zero-spill register helper: unpack 1 pair-packed PQ2_0 uint32_t word into f16x16_t (NO scratch!)
static __device__ __forceinline__ f16x16_t unpack_pq2_f16x16(uint32_t p) {
    const __half2 h_bias = __half2(__float2half(-1025.0f), __float2half(-1025.0f));
    __half2 h0 = __hadd2(u32_to_h2(((p >>  0) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h1 = __hadd2(u32_to_h2(((p >>  2) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h2 = __hadd2(u32_to_h2(((p >>  4) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h3 = __hadd2(u32_to_h2(((p >>  6) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h4 = __hadd2(u32_to_h2(((p >>  8) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h5 = __hadd2(u32_to_h2(((p >> 10) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h6 = __hadd2(u32_to_h2(((p >> 12) & 0x00030003u) | 0x64006400u), h_bias);
    __half2 h7 = __hadd2(u32_to_h2(((p >> 14) & 0x00030003u) | 0x64006400u), h_bias);
    return f16x16_t{
        static_cast<_Float16>(__low2half(h0)),  static_cast<_Float16>(__high2half(h0)),
        static_cast<_Float16>(__low2half(h1)),  static_cast<_Float16>(__high2half(h1)),
        static_cast<_Float16>(__low2half(h2)),  static_cast<_Float16>(__high2half(h2)),
        static_cast<_Float16>(__low2half(h3)),  static_cast<_Float16>(__high2half(h3)),
        static_cast<_Float16>(__low2half(h4)),  static_cast<_Float16>(__high2half(h4)),
        static_cast<_Float16>(__low2half(h5)),  static_cast<_Float16>(__high2half(h5)),
        static_cast<_Float16>(__low2half(h6)),  static_cast<_Float16>(__high2half(h6)),
        static_cast<_Float16>(__low2half(h7)),  static_cast<_Float16>(__high2half(h7))
    };
}

static __device__ __forceinline__ bf16x16_t load_bf16x16(const uint16_t* __restrict__ p) {
    const short* sp = reinterpret_cast<const short*>(p);
    return bf16x16_t{
        sp[0],  sp[1],  sp[2],  sp[3],  sp[4],  sp[5],  sp[6],  sp[7],
        sp[8],  sp[9],  sp[10], sp[11], sp[12], sp[13], sp[14], sp[15]
    };
}

template <int M_CONST>
static __device__ __forceinline__ void dot_pq2_smem_x_m(
    uint4 w4,
    float d,
    const __half2* __restrict__ x,
    int x_stride,
    int x_blk_off,
    float sum[M_CONST]
) {
    const __half2 h_bias = __half2(__float2half(-1025.0f), __float2half(-1025.0f));
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t p = words[wi];

        // First half: w0..w3 + SMEM xlo[0..M-1] (keeps SGPR peak well under 106!)
        uint32_t b0 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b1 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b2 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b3 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        __half2 w0 = __hadd2(u32_to_h2(b0), h_bias);
        __half2 w1 = __hadd2(u32_to_h2(b1), h_bias);
        __half2 w2 = __hadd2(u32_to_h2(b2), h_bias);
        __half2 w3 = __hadd2(u32_to_h2(b3), h_bias);

        uint4 xlo[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            xlo[m] = reinterpret_cast<const uint4*>(x + (size_t)m * x_stride + x_blk_off + wi * 8)[0];
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w0, u32_to_h2(xlo[m].x), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w1, u32_to_h2(xlo[m].y), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w2, u32_to_h2(xlo[m].z), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w3, u32_to_h2(xlo[m].w), acc[m]);

        // Second half: w4..w7 + SMEM xhi[0..M-1]
        uint32_t b4 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b5 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b6 = (p & 0x00030003u) | 0x64006400u; p >>= 2;
        uint32_t b7 = (p & 0x00030003u) | 0x64006400u;
        __half2 w4h = __hadd2(u32_to_h2(b4), h_bias);
        __half2 w5  = __hadd2(u32_to_h2(b5), h_bias);
        __half2 w6  = __hadd2(u32_to_h2(b6), h_bias);
        __half2 w7  = __hadd2(u32_to_h2(b7), h_bias);

        uint4 xhi[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            xhi[m] = reinterpret_cast<const uint4*>(x + (size_t)m * x_stride + x_blk_off + wi * 8)[1];
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w4h, u32_to_h2(xhi[m].x), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w5,  u32_to_h2(xhi[m].y), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w6,  u32_to_h2(xhi[m].z), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(w7,  u32_to_h2(xhi[m].w), acc[m]);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        sum[m] += acc[m] * d;
    }
}

// Ultra-fast Wave-Uniform SMEM-x 2-Tile GEMV for Small-Batch Verify (M = 2, 3, 4, 5):
//   - Lanes 0..15 compute tile0 (16 rows), lanes 16..31 compute tile1 (16 rows) on the SAME half_id!
//   - (blk, half_id) is wave-uniform (readfirstlane), so x[0..M-1] loads become SMEM s_load into SGPRs.
//   - Tested & reverted (Dec 2026): 4-wave FP16 WMMA (189 VGPR, 2.4x slower), dual-accumulator
//     __hfma2 (8.4e-3 FP16 error), 16-row L1-x VMEM fdot2 (2.4x slower), and 1-step w4 prefetch
//     (+30% slower). This simple loop remains fastest at M=4/5 on gfx1101.
template <int M_CONST>
static __device__ __forceinline__ void pq2_0_gemv_tiled_m_impl(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half2* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N
) {
    __shared__ float s_wave[8][M_CONST][32];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int t_sel = lane >> 4;          // 0 -> tile0, 1 -> tile1
    const int tile = blockIdx.x * 2 + t_sel;
    const int row = tile * 16 + r16;
    const bool valid = (row < N);

    const int nb = K >> 7;
    const int nb2 = nb << 1;              // total (blk, half_id) steps (80/96/272 -> exact mult of 8!)
    const int x_stride = K >> 1;
    const uint4* qs4_tile = valid ? (reinterpret_cast<const uint4*>(qs) + (size_t)tile * nb * 32)
                                  : reinterpret_cast<const uint4*>(qs);
    const __half* sc_tile = valid ? (scales + (size_t)tile * nb * 16) : scales;

    // Invalidate scalar K-cache once per wave so s_load reads fresh VMEM-written x!
    asm volatile("s_dcache_inv" ::: "memory");

    float sum[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

    for (int bh = wave; bh < nb2; bh += 8) {
        const int bh0 = __builtin_amdgcn_readfirstlane(bh);
        const int blk0 = bh0 >> 1, h0 = bh0 & 1;
        const uint4 w4 = valid ? qs4_tile[(size_t)blk0 * 32 + h0 * 16 + r16] : make_uint4(0, 0, 0, 0);
        const float d = valid ? __half2float(sc_tile[(size_t)blk0 * 16 + r16]) : 0.0f;
        dot_pq2_smem_x_m<M_CONST>(w4, d, x, x_stride, bh0 * 32, sum);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        s_wave[wave][m][lane] = sum[m];
    }
    __syncthreads();

    if (tid < 32) {
        int out_row = blockIdx.x * 32 + tid;
        if (out_row < N) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = s_wave[0][m][tid] + s_wave[1][m][tid] + s_wave[2][m][tid] + s_wave[3][m][tid]
                          + s_wave[4][m][tid] + s_wave[5][m][tid] + s_wave[6][m][tid] + s_wave[7][m][tid];
                size_t idx = (size_t)m * N + out_row;
                out[idx] = (residual != nullptr) ? (tot + residual[idx]) : tot;
            }
        }
    }
}

extern "C" __global__ void pq2_0_gemv_m2(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { pq2_0_gemv_tiled_m_impl<2>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void pq2_0_gemv_m3(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { pq2_0_gemv_tiled_m_impl<3>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void pq2_0_gemv_m4(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { pq2_0_gemv_tiled_m_impl<4>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void pq2_0_gemv_m5(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { pq2_0_gemv_tiled_m_impl<5>(qs, scales, x, residual, out, K, N); }

// Deterministic Split-K=3 SMEM-x GEMV for N=5120 (ffn_down & out_proj):
//   - Grid: (160, 3, 1) = 480 blocks = EXACT 8 x 60 CUs (eliminates 33% CU tail!)
//   - Block: 128 threads (4 waves) -> 32 waves/CU = 16 waves/SIMD max occupancy!
template <int M_CONST>
static __device__ __forceinline__ void pq2_0_gemv_sk3_impl(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half2* __restrict__ x,
    float* __restrict__ part,
    int K,
    int N
) {
    __shared__ float s_wave[4][M_CONST][32];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int t_sel = lane >> 4;
    const int tile = blockIdx.x * 2 + t_sel;
    const int row = tile * 16 + r16;
    const bool valid = (row < N);

    const int nb = K >> 7;
    const int nb2 = nb << 1;
    const int split = __builtin_amdgcn_readfirstlane(blockIdx.y); // 0..2
    const int chunk = (nb2 + 2) / 3;
    const int bh_start = split * chunk;
    const int bh_end = (bh_start + chunk < nb2) ? (bh_start + chunk) : nb2;

    const int x_stride = K >> 1;
    const uint4* qs4_tile = valid ? (reinterpret_cast<const uint4*>(qs) + (size_t)tile * nb * 32)
                                  : reinterpret_cast<const uint4*>(qs);
    const __half* sc_tile = valid ? (scales + (size_t)tile * nb * 16) : scales;

    asm volatile("s_dcache_inv" ::: "memory");

    float sum[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

    for (int bh = bh_start + wave; bh < bh_end; bh += 4) {
        const int bh0 = __builtin_amdgcn_readfirstlane(bh);
        const int blk0 = bh0 >> 1, h0 = bh0 & 1;
        const uint4 w4 = valid ? qs4_tile[(size_t)blk0 * 32 + h0 * 16 + r16] : make_uint4(0, 0, 0, 0);
        const float d = valid ? __half2float(sc_tile[(size_t)blk0 * 16 + r16]) : 0.0f;
        dot_pq2_smem_x_m<M_CONST>(w4, d, x, x_stride, bh0 * 32, sum);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        s_wave[wave][m][lane] = sum[m];
    }
    __syncthreads();

    if (tid < 32) {
        int out_row = blockIdx.x * 32 + tid;
        if (out_row < N) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = s_wave[0][m][tid] + s_wave[1][m][tid]
                          + s_wave[2][m][tid] + s_wave[3][m][tid];
                part[((size_t)split * M_CONST + m) * N + out_row] = tot;
            }
        }
    }
}

extern "C" __global__ void pq2_0_gemv_sk3_m4(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { pq2_0_gemv_sk3_impl<4>(qs, scales, x, part, K, N); }

extern "C" __global__ void pq2_0_gemv_sk3_m5(
    const uint32_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { pq2_0_gemv_sk3_impl<5>(qs, scales, x, part, K, N); }

extern "C" __global__ void pq2_0_gemv_sk3_reduce(
    const float* __restrict__ part,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int N,
    int M
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (col < N) {
        const size_t stride = (size_t)M * N;
        const size_t idx = (size_t)m * N + col;
        float tot = part[idx] + part[stride + idx] + part[2 * stride + idx];
        out[idx] = (residual != nullptr) ? (tot + residual[idx]) : tot;
    }
}

// Zero-Spill Small-Batch (M = 6..16) WMMA on Tile-Major PQ2_0!
extern "C" __global__ void pq2_0_gemm_wmma_m16(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N,
    int M
) {
    __shared__ __half s_a[16][128];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    const int tile = blockIdx.x * 4 + wave;
    const int n_col = tile * 16 + l16;
    const bool tile_valid = (tile * 16 < N);

    const int nb = K >> 7;
    const uint4* qs4_tile = tile_valid ? (reinterpret_cast<const uint4*>(qs) + (size_t)tile * nb * 32) : reinterpret_cast<const uint4*>(qs);
    const __half* sc_tile = tile_valid ? (scales + (size_t)tile * nb * 16) : scales;

    f32x8_t c_acc = {};

    for (int blk = 0; blk < nb; ++blk) {
        const int k0 = blk * 128;

        {
            const int col_u4 = tid & 15;
            const int row_base = tid >> 4;
            uint4 v0 = (row_base < M)
                ? reinterpret_cast<const uint4*>(x + (size_t)row_base * K + k0)[col_u4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_a[row_base][0])[col_u4] = v0;
            const int r1 = row_base + 8;
            uint4 v1 = (r1 < M)
                ? reinterpret_cast<const uint4*>(x + (size_t)r1 * K + k0)[col_u4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_a[r1][0])[col_u4] = v1;
        }

        uint4 w4 = tile_valid ? qs4_tile[(size_t)blk * 32 + lane] : make_uint4(0, 0, 0, 0);
        float d = tile_valid ? __half2float(sc_tile[(size_t)blk * 16 + l16]) : 0.0f;

        __syncthreads();

        uint32_t o0 = __shfl_xor(w4.x, 16, 32);
        uint32_t o1 = __shfl_xor(w4.y, 16, 32);
        uint32_t o2 = __shfl_xor(w4.z, 16, 32);
        uint32_t o3 = __shfl_xor(w4.w, 16, 32);

        const uint32_t words[8] = {
            lhi ? o0 : w4.x, lhi ? o1 : w4.y, lhi ? o2 : w4.z, lhi ? o3 : w4.w,
            lhi ? w4.x : o0, lhi ? w4.y : o1, lhi ? w4.z : o2, lhi ? w4.w : o3
        };

        f32x8_t blk_acc = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            f16x16_t a_frag = load_f16x16(&s_a[l16][ks * 16]);
            f16x16_t b_frag = unpack_pq2_f16x16(words[ks]);
            blk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, blk_acc);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c_acc[i] += blk_acc[i] * d;
        }

        __syncthreads();
    }

    if (n_col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = i * 2 + lhi;
            if (mr < M) {
                size_t idx = (size_t)mr * N + n_col;
                out[idx] = (residual != nullptr) ? (c_acc[i] + residual[idx]) : c_acc[i];
            }
        }
    }
}

// High-Throughput 8-Wave (256 threads) 48x128 WMMA Prefill GEMM on Tile-Major PQ2_0!
//   - Exact divisor of M=480 (10 x 48 = 480 -> ZERO wasted rows vs 6.25% waste at 64!)
//   - LDS = 13,056 B (4 WGs/CU!) & 117 VGPRs (ZERO spills, 50.3-54.3 TFLOPS = 67-73% of 74.65 TFLOPS peak!)
extern "C" __global__ void pq2_0_gemm_wmma(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N,
    int M
) {
    __shared__ __half s_a[48][136];

    const int tid = threadIdx.x;  // 0..255
    const int wave = tid >> 5;    // 0..7 -> 16 N-cols each (128 cols/WG)
    const int lane = tid & 31;

    const int wg_m0 = blockIdx.y * 48;
    const int wg_tile0 = blockIdx.x * 8;
    const int nb = K >> 7;

    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    const int tile = wg_tile0 + wave;
    const bool t_valid = (tile * 16 < N);

    const uint4* qs4_base = reinterpret_cast<const uint4*>(qs);
    const uint4* qs4_t = t_valid ? (qs4_base + (size_t)tile * nb * 32) : qs4_base;
    const __half* sc_t = t_valid ? (scales + (size_t)tile * nb * 16) : scales;

    f32x8_t c0 = {}, c1 = {}, c2 = {};

    for (int blk = 0; blk < nb; ++blk) {
        const int k0 = blk * 128;

        {
            const int col_u4 = tid & 15;
            const int row_base = tid >> 4;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int r = row_base + iter * 16;
                const int g_m = wg_m0 + r;
                uint4 v = (g_m < M)
                    ? reinterpret_cast<const uint4*>(x + (size_t)g_m * K + k0)[col_u4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_a[r][0])[col_u4] = v;
            }
        }

        uint4 w0 = t_valid ? qs4_t[(size_t)blk * 32 + lane] : make_uint4(0, 0, 0, 0);
        float d0 = t_valid ? __half2float(sc_t[(size_t)blk * 16 + l16]) : 0.0f;

        __syncthreads();

        uint32_t o0_0 = __shfl_xor(w0.x, 16, 32), o0_1 = __shfl_xor(w0.y, 16, 32);
        uint32_t o0_2 = __shfl_xor(w0.z, 16, 32), o0_3 = __shfl_xor(w0.w, 16, 32);

        const uint32_t p0_arr[8] = {
            lhi ? o0_0 : w0.x, lhi ? o0_1 : w0.y, lhi ? o0_2 : w0.z, lhi ? o0_3 : w0.w,
            lhi ? w0.x : o0_0, lhi ? w0.y : o0_1, lhi ? w0.z : o0_2, lhi ? w0.w : o0_3
        };

        f32x8_t b0 = {}, b1 = {}, b2 = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            f16x16_t b_frag = unpack_pq2_f16x16(p0_arr[ks]);
            f16x16_t a0 = load_f16x16(&s_a[     l16][ks * 16]);
            b0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_frag, b0);
            f16x16_t a1 = load_f16x16(&s_a[16 + l16][ks * 16]);
            b1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_frag, b1);
            f16x16_t a2 = load_f16x16(&s_a[32 + l16][ks * 16]);
            b2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b_frag, b2);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c0[i] += b0[i] * d0;
            c1[i] += b1[i] * d0;
            c2[i] += b2[i] * d0;
        }

        __syncthreads();
    }

    const int n_col = tile * 16 + l16;
    if (n_col < N) {
        const int m0 = wg_m0 + lhi;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r0 = m0 + i * 2;
            if (r0 < M) {
                size_t idx = (size_t)r0 * N + n_col;
                out[idx] = (residual != nullptr) ? (c0[i] + residual[idx]) : c0[i];
            }
            int r1 = r0 + 16;
            if (r1 < M) {
                size_t idx = (size_t)r1 * N + n_col;
                out[idx] = (residual != nullptr) ? (c1[i] + residual[idx]) : c1[i];
            }
            int r2 = r0 + 32;
            if (r2 < M) {
                size_t idx = (size_t)r2 * N + n_col;
                out[idx] = (residual != nullptr) ? (c2[i] + residual[idx]) : c2[i];
            }
        }
    }
}

// ============================================================================
// 2b. Dense 5-Trit PTQ1_0 Tile-Major [N/16, nb, 416] (26 exact uint4s/tile)
//     + [N/16, nb, 16] FP16 scales = 448 B/tile (-17.65% vs PQ2_0 544 B/tile!)
//     Zero padding, 100% coalesced global_load_b128/b64/u16 Wave32 reads!
// ============================================================================

// Zero-bias SWAR branchless multiply-shift 5-trit pair unpacker:
//   Input v = b_e | (b_o << 16), encoding perm codes {0->0.0h, 1->+1.0h, 2->-1.0h}.
//   Directly synthesizes exact FP16 __half2 via v_perm_b32(0, 0x00BC3C00, v & 0x03000300)
//   with ZERO v_pk_add_f16! Both v_and_b32 masks dual-issue on RDNA3 VOPD!
static __device__ __forceinline__ void ptq1_swar_unpack5_h2(
    uint32_t v,
    __half2& h0, __half2& h1, __half2& h2, __half2& h3, __half2& h4
) {
    constexpr uint32_t PLUT = 0x00BC3C00u;
    v = (v << 1) + v;
    h0 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h1 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h2 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h3 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h4 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
}

// Interleaved 2-chain zero-bias SWAR 10-trit-pair unpacker (20 weights):
//   Unpacks v0 = word & 0x00FF00FFu (pairs 0..4) and v1 = (word >> 8) & 0x00FF00FFu (pairs 5..9)
//   in lockstep -> halves serial dependency chain & maximizes RDNA3 VOPD dual-issue!
static __device__ __forceinline__ void ptq1_swar_unpack10_h2(
    uint32_t word,
    __half2& h0, __half2& h1, __half2& h2, __half2& h3, __half2& h4,
    __half2& h5, __half2& h6, __half2& h7, __half2& h8, __half2& h9
) {
    constexpr uint32_t PLUT = 0x00BC3C00u;
    uint32_t v0 = word & 0x00FF00FFu;
    uint32_t v1 = (word >> 8) & 0x00FF00FFu;
    v0 = (v0 << 1) + v0; v1 = (v1 << 1) + v1;
    h0 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v0 & 0x03000300u));
    h5 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v1 & 0x03000300u));
    v0 &= 0x00FF00FFu; v1 &= 0x00FF00FFu;
    v0 = (v0 << 1) + v0; v1 = (v1 << 1) + v1;
    h1 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v0 & 0x03000300u));
    h6 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v1 & 0x03000300u));
    v0 &= 0x00FF00FFu; v1 &= 0x00FF00FFu;
    v0 = (v0 << 1) + v0; v1 = (v1 << 1) + v1;
    h2 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v0 & 0x03000300u));
    h7 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v1 & 0x03000300u));
    v0 &= 0x00FF00FFu; v1 &= 0x00FF00FFu;
    v0 = (v0 << 1) + v0; v1 = (v1 << 1) + v1;
    h3 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v0 & 0x03000300u));
    h8 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v1 & 0x03000300u));
    v0 &= 0x00FF00FFu; v1 &= 0x00FF00FFu;
    v0 = (v0 << 1) + v0; v1 = (v1 << 1) + v1;
    h4 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v0 & 0x03000300u));
    h9 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v1 & 0x03000300u));
}

static __device__ __forceinline__ void ptq1_swar_unpack4_h2(
    uint32_t v,
    __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
    constexpr uint32_t PLUT = 0x00BC3C00u;
    v = (v << 1) + v;
    h0 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h1 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h2 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
    v &= 0x00FF00FFu; v = (v << 1) + v;
    h3 = u32_to_h2(__builtin_amdgcn_perm(0u, PLUT, v & 0x03000300u));
}

static __device__ __forceinline__ f16x16_t h2x8_to_f16x16(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3,
    __half2 h4, __half2 h5, __half2 h6, __half2 h7
) {
    return f16x16_t{
        static_cast<_Float16>(__low2half(h0)), static_cast<_Float16>(__high2half(h0)),
        static_cast<_Float16>(__low2half(h1)), static_cast<_Float16>(__high2half(h1)),
        static_cast<_Float16>(__low2half(h2)), static_cast<_Float16>(__high2half(h2)),
        static_cast<_Float16>(__low2half(h3)), static_cast<_Float16>(__high2half(h3)),
        static_cast<_Float16>(__low2half(h4)), static_cast<_Float16>(__high2half(h4)),
        static_cast<_Float16>(__low2half(h5)), static_cast<_Float16>(__high2half(h5)),
        static_cast<_Float16>(__low2half(h6)), static_cast<_Float16>(__high2half(h6)),
        static_cast<_Float16>(__low2half(h7)), static_cast<_Float16>(__high2half(h7))
    };
}

// (Old L1-x 4-wave M=1 PTQ1_0 GEMV replaced by faster 8-wave SMEM-x + LDS-LUT ptq1_0_gemv_m1 below)

static __device__ __forceinline__ uint64_t uniform_ptr64(const void* p) {
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)((uint64_t)p & 0xFFFFFFFFull));
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)((uint64_t)p >> 32));
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

template <int BYTE_OFF>
static __device__ __forceinline__ void smem_load_all_5(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t b0, uint64_t b1,
    uint4& ra0, uint4& ra1, uint4& ra2, uint4& rb0, uint4& rb1
) {
    asm volatile(
        "s_load_b128 %0, %5, %10\n\t"
        "s_load_b128 %1, %6, %10\n\t"
        "s_load_b128 %2, %7, %10\n\t"
        "s_load_b128 %3, %8, %10\n\t"
        "s_load_b128 %4, %9, %10\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&s"(ra0), "=&s"(ra1), "=&s"(ra2), "=&s"(rb0), "=&s"(rb1)
        : "s"(a0), "s"(a1), "s"(a2), "s"(b0), "s"(b1), "i"(BYTE_OFF)
        : "memory"
    );
}

template <int BYTE_OFF>
static __device__ __forceinline__ void smem_load_all_6(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t b0, uint64_t b1, uint64_t b2,
    uint4& ra0, uint4& ra1, uint4& ra2, uint4& rb0, uint4& rb1, uint4& rb2
) {
    asm volatile(
        "s_load_b128 %0, %6, %12\n\t"
        "s_load_b128 %1, %7, %12\n\t"
        "s_load_b128 %2, %8, %12\n\t"
        "s_load_b128 %3, %9, %12\n\t"
        "s_load_b128 %4, %10, %12\n\t"
        "s_load_b128 %5, %11, %12\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&s"(ra0), "=&s"(ra1), "=&s"(ra2), "=&s"(rb0), "=&s"(rb1), "=&s"(rb2)
        : "s"(a0), "s"(a1), "s"(a2), "s"(b0), "s"(b1), "s"(b2), "i"(BYTE_OFF)
        : "memory"
    );
}

template <int BYTE_OFF>
static __device__ __forceinline__ void smem_load_all_7(
    uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t b0, uint64_t b1, uint64_t b2,
    uint4& ra0, uint4& ra1, uint4& ra2, uint4& ra3, uint4& rb0, uint4& rb1, uint4& rb2
) {
    asm volatile(
        "s_load_b128 %0, %7, %14\n\t"
        "s_load_b128 %1, %8, %14\n\t"
        "s_load_b128 %2, %9, %14\n\t"
        "s_load_b128 %3, %10, %14\n\t"
        "s_load_b128 %4, %11, %14\n\t"
        "s_load_b128 %5, %12, %14\n\t"
        "s_load_b128 %6, %13, %14\n\t"
        "s_waitcnt lgkmcnt(0)"
        : "=&s"(ra0), "=&s"(ra1), "=&s"(ra2), "=&s"(ra3), "=&s"(rb0), "=&s"(rb1), "=&s"(rb2)
        : "s"(a0), "s"(a1), "s"(a2), "s"(a3), "s"(b0), "s"(b1), "s"(b2), "i"(BYTE_OFF)
        : "memory"
    );
}

template <int M_CONST, bool FORCE_SPLIT_SMEM = false, int U4_IDX = 0>
static __device__ __forceinline__ void ptq1_dot_u4_smem(
    __half2 h0, __half2 h1, __half2 h2, __half2 h3,
    const __half2* __restrict__ x,
    int x_stride,
    int x_blk_off,
    const uint64_t xp[M_CONST],
    float acc[M_CONST]
) {
    if constexpr (M_CONST >= 6 || FORCE_SPLIT_SMEM) {
        // Explicit coalesced SMEM s_load_b128 burst with hoisted uniform 64-bit base pointers xp[0..M-1]:
        //   - Single s_waitcnt lgkmcnt(0) per u4 (safe under RDNA3 out-of-order SMEM returns),
        //     zero address recomputation inside the 16 u4 steps, zero VMEM demotion, SGPR <= 70, VGPR <= 40!
        constexpr int BOFF = U4_IDX * 16;
        uint4 xv[M_CONST];
        if constexpr (M_CONST == 5) {
            smem_load_all_5<BOFF>(xp[0], xp[1], xp[2], xp[3], xp[4], xv[0], xv[1], xv[2], xv[3], xv[4]);
        } else if constexpr (M_CONST == 6) {
            smem_load_all_6<BOFF>(xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xv[0], xv[1], xv[2], xv[3], xv[4], xv[5]);
        } else {
            smem_load_all_7<BOFF>(xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6], xv[0], xv[1], xv[2], xv[3], xv[4], xv[5], xv[6]);
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h0, u32_to_h2(xv[m].x), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h1, u32_to_h2(xv[m].y), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h2, u32_to_h2(xv[m].z), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h3, u32_to_h2(xv[m].w), acc[m]);
    } else {
        uint4 xv[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            xv[m] = reinterpret_cast<const uint4*>(x + (size_t)m * x_stride + x_blk_off)[U4_IDX];
        }
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h0, u32_to_h2(xv[m].x), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h1, u32_to_h2(xv[m].y), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h2, u32_to_h2(xv[m].z), acc[m]);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = fdot2_h2(h3, u32_to_h2(xv[m].w), acc[m]);
    }
}

// Wave-Uniform SMEM-x Dot for PTQ1_0 M = 1..7:
//   - 16 exact 16B-aligned uint4 s_load_b128s per M (3 groups x 5 uint4 + 1 tail uint4)
//   - Interleaved 2-chain zero-bias SWAR unpack (0 v_pk_add_f16, 0 LDS bank conflicts, 0 VMEM demotion)
template <int M_CONST, bool FORCE_SPLIT_SMEM = false>
static __device__ __forceinline__ void dot_ptq1_smem_x_m(
    uint4 w0,
    uint2 w1,
    uint16_t w2,
    float d,
    const __half2* __restrict__ x,
    int x_stride,
    int x_blk_off,
    float sum[M_CONST]
) {
    float acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

    uint64_t xp[M_CONST];
    if constexpr (M_CONST >= 6 || FORCE_SPLIT_SMEM) {
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            xp[m] = uniform_ptr64(x + (size_t)m * x_stride + x_blk_off);
        }
    }

    auto run_group = [&]<int G>(uint32_t wa, uint32_t wb) {
        constexpr int U = G * 5;
        __half2 a0, a1, a2, a3, a4, a5, a6, a7, a8, a9;
        ptq1_swar_unpack10_h2(wa, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
        ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, U + 0>(a0, a1, a2, a3, x, x_stride, x_blk_off, xp, acc);
        ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, U + 1>(a4, a5, a6, a7, x, x_stride, x_blk_off, xp, acc);

        __half2 b0, b1, b2, b3, b4, b5, b6, b7, b8, b9;
        ptq1_swar_unpack10_h2(wb, b0, b1, b2, b3, b4, b5, b6, b7, b8, b9);
        ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, U + 2>(a8, a9, b0, b1, x, x_stride, x_blk_off, xp, acc);
        ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, U + 3>(b2, b3, b4, b5, x, x_stride, x_blk_off, xp, acc);
        ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, U + 4>(b6, b7, b8, b9, x, x_stride, x_blk_off, xp, acc);
    };

    run_group.template operator()<0>(w0.x, w0.y);
    run_group.template operator()<1>(w0.z, w0.w);
    run_group.template operator()<2>(w1.x, w1.y);

    __half2 z0, z1, z2, z3;
    uint32_t vz = ((uint32_t)(w2 & 0xFFu)) | (((uint32_t)(w2 >> 8)) << 16);
    ptq1_swar_unpack4_h2(vz, z0, z1, z2, z3);
    ptq1_dot_u4_smem<M_CONST, FORCE_SPLIT_SMEM, 15>(z0, z1, z2, z3, x, x_stride, x_blk_off, xp, acc);

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        sum[m] += acc[m] * d;
    }
}

// Wave-Uniform SMEM-x 2-Tile PTQ1_0 GEMV for Small-Batch Verify (M = 1..5)
template <int M_CONST>
static __device__ __forceinline__ void ptq1_0_gemv_tiled_m_impl(
    const uint8_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half2* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N
) {
    __shared__ float s_wave[8][M_CONST][32];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int t_sel = lane >> 4;
    const int tile = blockIdx.x * 2 + t_sel;
    const int row = tile * 16 + r16;
    const bool valid = (row < N);

    const int nb = K >> 7;
    const int x_stride = K >> 1;
    const uint8_t* qs_tile = valid ? (qs + (size_t)tile * nb * 416) : qs;
    const __half* sc_tile = valid ? (scales + (size_t)tile * nb * 16) : scales;

    asm volatile("s_dcache_inv" ::: "memory");

    float sum[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

    for (int blk = wave; blk < nb; blk += 8) {
        const int blk0 = __builtin_amdgcn_readfirstlane(blk);
        const uint8_t* p = qs_tile + (size_t)blk0 * 416;
        const uint4 w0 = valid ? reinterpret_cast<const uint4*>(p)[r16] : make_uint4(0, 0, 0, 0);
        const uint2 w1 = valid ? reinterpret_cast<const uint2*>(p + 256)[r16] : make_uint2(0, 0);
        const uint16_t w2 = valid ? reinterpret_cast<const uint16_t*>(p + 384)[r16] : 0u;
        const float d = valid ? __half2float(sc_tile[(size_t)blk0 * 16 + r16]) : 0.0f;
        dot_ptq1_smem_x_m<M_CONST>(w0, w1, w2, d, x, x_stride, blk0 * 64, sum);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        s_wave[wave][m][lane] = sum[m];
    }
    __syncthreads();

    if (tid < 32) {
        int out_row = blockIdx.x * 32 + tid;
        if (out_row < N) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = s_wave[0][m][tid] + s_wave[1][m][tid] + s_wave[2][m][tid] + s_wave[3][m][tid]
                          + s_wave[4][m][tid] + s_wave[5][m][tid] + s_wave[6][m][tid] + s_wave[7][m][tid];
                size_t idx = (size_t)m * N + out_row;
                out[idx] = (residual != nullptr) ? (tot + residual[idx]) : tot;
            }
        }
    }
}

extern "C" __global__ void ptq1_0_gemv_m1(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<1>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m2(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<2>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m3(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<3>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m4(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<4>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m5(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<5>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m6(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<6>(qs, scales, x, residual, out, K, N); }

extern "C" __global__ void ptq1_0_gemv_m7(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, const float* __restrict__ residual, float* __restrict__ out, int K, int N
) { ptq1_0_gemv_tiled_m_impl<7>(qs, scales, x, residual, out, K, N); }

// Deterministic Split-K=3 SMEM-x SWAR PTQ1_0 GEMV for ffn_down (17408->5120) at M=4..7 (SGPR <= 97, 0 spills!)
template <int M_CONST, bool FORCE_SPLIT_SMEM = false>
static __device__ __forceinline__ void ptq1_0_gemv_sk3_impl(
    const uint8_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half2* __restrict__ x,
    float* __restrict__ part,
    int K,
    int N
) {
    __shared__ float s_wave[4][M_CONST][32];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int t_sel = lane >> 4;
    const int tile = blockIdx.x * 2 + t_sel;
    const int row = tile * 16 + r16;
    const bool valid = (row < N);

    const int nb = K >> 7;
    const int split = __builtin_amdgcn_readfirstlane(blockIdx.y); // 0..2
    const int chunk = (nb + 2) / 3;
    const int b_start = split * chunk;
    const int b_end = (b_start + chunk < nb) ? (b_start + chunk) : nb;

    const int x_stride = K >> 1;
    const uint8_t* qs_tile = valid ? (qs + (size_t)tile * nb * 416) : qs;
    const __half* sc_tile = valid ? (scales + (size_t)tile * nb * 16) : scales;

    asm volatile("s_dcache_inv" ::: "memory");

    float sum[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

    for (int blk = b_start + wave; blk < b_end; blk += 4) {
        const int blk0 = __builtin_amdgcn_readfirstlane(blk);
        const uint8_t* p = qs_tile + (size_t)blk0 * 416;
        const uint4 w0 = valid ? reinterpret_cast<const uint4*>(p)[r16] : make_uint4(0, 0, 0, 0);
        const uint2 w1 = valid ? reinterpret_cast<const uint2*>(p + 256)[r16] : make_uint2(0, 0);
        const uint16_t w2 = valid ? reinterpret_cast<const uint16_t*>(p + 384)[r16] : 0u;
        const float d = valid ? __half2float(sc_tile[(size_t)blk0 * 16 + r16]) : 0.0f;
        dot_ptq1_smem_x_m<M_CONST, FORCE_SPLIT_SMEM>(w0, w1, w2, d, x, x_stride, blk0 * 64, sum);
    }

    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        s_wave[wave][m][lane] = sum[m];
    }
    __syncthreads();

    if (tid < 32) {
        int out_row = blockIdx.x * 32 + tid;
        if (out_row < N) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                float tot = s_wave[0][m][tid] + s_wave[1][m][tid]
                          + s_wave[2][m][tid] + s_wave[3][m][tid];
                part[((size_t)split * M_CONST + m) * N + out_row] = tot;
            }
        }
    }
}

extern "C" __global__ void ptq1_0_gemv_sk3_m4(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { ptq1_0_gemv_sk3_impl<4, false>(qs, scales, x, part, K, N); }

extern "C" __global__ void ptq1_0_gemv_sk3_m5(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { ptq1_0_gemv_sk3_impl<5, true>(qs, scales, x, part, K, N); }

extern "C" __global__ void ptq1_0_gemv_sk3_m6(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { ptq1_0_gemv_sk3_impl<6>(qs, scales, x, part, K, N); }

extern "C" __global__ void ptq1_0_gemv_sk3_m7(
    const uint8_t* __restrict__ qs, const __half* __restrict__ scales,
    const __half2* __restrict__ x, float* __restrict__ part, int K, int N
) { ptq1_0_gemv_sk3_impl<7>(qs, scales, x, part, K, N); }

// Small-Batch (M = 6..16) PTQ1_0 WMMA (4 waves, 16x64)
extern "C" __global__ void ptq1_0_gemm_wmma_m16(
    const uint8_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N,
    int M
) {
    __shared__ __half s_a[16][136];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    const int tile = blockIdx.x * 4 + wave;
    const int n_col = tile * 16 + l16;
    const bool tile_valid = (tile * 16 < N);

    const int nb = K >> 7;
    const uint8_t* qs_tile = tile_valid ? (qs + (size_t)tile * nb * 416) : qs;
    const __half* sc_tile = tile_valid ? (scales + (size_t)tile * nb * 16) : scales;

    f32x8_t c_acc = {};

    for (int blk = 0; blk < nb; ++blk) {
        const int k0 = blk * 128;
        {
            const int col_u4 = tid & 15;
            const int row_base = tid >> 4;
            uint4 v0 = (row_base < M)
                ? reinterpret_cast<const uint4*>(x + (size_t)row_base * K + k0)[col_u4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_a[row_base][0])[col_u4] = v0;
            const int r1 = row_base + 8;
            uint4 v1 = (r1 < M)
                ? reinterpret_cast<const uint4*>(x + (size_t)r1 * K + k0)[col_u4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_a[r1][0])[col_u4] = v1;
        }

        const uint8_t* bp = qs_tile + (size_t)blk * 416;
        const uint4 w0 = tile_valid ? reinterpret_cast<const uint4*>(bp)[l16] : make_uint4(0, 0, 0, 0);
        const uint2 w1 = tile_valid ? reinterpret_cast<const uint2*>(bp + 256)[l16] : make_uint2(0, 0);
        const uint16_t w2 = tile_valid ? reinterpret_cast<const uint16_t*>(bp + 384)[l16] : 0u;
        const float d = tile_valid ? __half2float(sc_tile[(size_t)blk * 16 + l16]) : 0.0f;

        __syncthreads();

        f32x8_t blk_acc = {};
        auto run_ks = [&](int ks, __half2 h0, __half2 h1, __half2 h2, __half2 h3, __half2 h4, __half2 h5, __half2 h6, __half2 h7) {
            f16x16_t b_frag = h2x8_to_f16x16(h0, h1, h2, h3, h4, h5, h6, h7);
            f16x16_t a_frag = load_f16x16(&s_a[l16][ks * 16]);
            blk_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, blk_acc);
        };

        __half2 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9;
        ptq1_swar_unpack5_h2(w0.x & 0x00FF00FFu, p0, p1, p2, p3, p4);
        ptq1_swar_unpack5_h2((w0.x >> 8) & 0x00FF00FFu, p5, p6, p7, p8, p9);
        run_ks(0, p0, p1, p2, p3, p4, p5, p6, p7);

        __half2 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9;
        ptq1_swar_unpack5_h2(w0.y & 0x00FF00FFu, q0, q1, q2, q3, q4);
        ptq1_swar_unpack5_h2((w0.y >> 8) & 0x00FF00FFu, q5, q6, q7, q8, q9);
        run_ks(1, p8, p9, q0, q1, q2, q3, q4, q5);

        ptq1_swar_unpack5_h2(w0.z & 0x00FF00FFu, p0, p1, p2, p3, p4);
        run_ks(2, q6, q7, q8, q9, p0, p1, p2, p3);

        ptq1_swar_unpack5_h2((w0.z >> 8) & 0x00FF00FFu, p5, p6, p7, p8, p9);
        ptq1_swar_unpack5_h2(w0.w & 0x00FF00FFu, q0, q1, q2, q3, q4);
        run_ks(3, p4, p5, p6, p7, p8, p9, q0, q1);

        ptq1_swar_unpack5_h2((w0.w >> 8) & 0x00FF00FFu, q5, q6, q7, q8, q9);
        run_ks(4, q2, q3, q4, q5, q6, q7, q8, q9);

        ptq1_swar_unpack5_h2(w1.x & 0x00FF00FFu, p0, p1, p2, p3, p4);
        ptq1_swar_unpack5_h2((w1.x >> 8) & 0x00FF00FFu, p5, p6, p7, p8, p9);
        run_ks(5, p0, p1, p2, p3, p4, p5, p6, p7);

        ptq1_swar_unpack5_h2(w1.y & 0x00FF00FFu, q0, q1, q2, q3, q4);
        ptq1_swar_unpack5_h2((w1.y >> 8) & 0x00FF00FFu, q5, q6, q7, q8, q9);
        run_ks(6, p8, p9, q0, q1, q2, q3, q4, q5);

        uint32_t vz = ((uint32_t)(w2 & 0xFFu)) | (((uint32_t)(w2 >> 8)) << 16);
        ptq1_swar_unpack4_h2(vz, p0, p1, p2, p3);
        run_ks(7, q6, q7, q8, q9, p0, p1, p2, p3);

        #pragma unroll
        for (int i = 0; i < 8; ++i) c_acc[i] += blk_acc[i] * d;
        __syncthreads();
    }

    if (n_col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr = i * 2 + lhi;
            if (mr < M) {
                size_t idx = (size_t)mr * N + n_col;
                out[idx] = (residual != nullptr) ? (c_acc[i] + residual[idx]) : c_acc[i];
            }
        }
    }
}

// High-Throughput 8-Wave (256 thr) 48x128 WMMA Prefill GEMM on Dense 5-Trit PTQ1_0!
//   - Zero-bias interleaved 2-chain SWAR unpack (0 v_pk_add_f16, 0 LDS bank conflicts, 4 WGs/CU)
//   - Every one of the 26 bytes/row is unpacked EXACTLY ONCE with <= 4 VGPRs carryover!
extern "C" __global__ void ptq1_0_gemm_wmma(
    const uint8_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int K,
    int N,
    int M
) {
    __shared__ __half s_a[48][136];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wg_m0 = blockIdx.y * 48;
    const int wg_tile0 = blockIdx.x * 8;
    const int nb = K >> 7;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    const int tile = wg_tile0 + wave;
    const bool t_valid = (tile * 16 < N);

    const uint8_t* qs_t = t_valid ? (qs + (size_t)tile * nb * 416) : qs;
    const __half* sc_t = t_valid ? (scales + (size_t)tile * nb * 16) : scales;

    f32x8_t c0 = {}, c1 = {}, c2 = {};

    for (int blk = 0; blk < nb; ++blk) {
        const int k0 = blk * 128;
        {
            const int col_u4 = tid & 15;
            const int row_base = tid >> 4;
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int r = row_base + iter * 16;
                const int g_m = wg_m0 + r;
                uint4 v = (g_m < M)
                    ? reinterpret_cast<const uint4*>(x + (size_t)g_m * K + k0)[col_u4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_a[r][0])[col_u4] = v;
            }
        }

        const uint8_t* bp = qs_t + (size_t)blk * 416;
        const uint4 w0 = t_valid ? reinterpret_cast<const uint4*>(bp)[l16] : make_uint4(0, 0, 0, 0);
        const uint2 w1 = t_valid ? reinterpret_cast<const uint2*>(bp + 256)[l16] : make_uint2(0, 0);
        const uint16_t w2 = t_valid ? reinterpret_cast<const uint16_t*>(bp + 384)[l16] : 0u;
        const float d0 = t_valid ? __half2float(sc_t[(size_t)blk * 16 + l16]) : 0.0f;

        __syncthreads();

        f32x8_t b0 = {}, b1 = {}, b2 = {};
        auto run_ks = [&](int ks, __half2 h0, __half2 h1, __half2 h2, __half2 h3, __half2 h4, __half2 h5, __half2 h6, __half2 h7) {
            f16x16_t b_frag = h2x8_to_f16x16(h0, h1, h2, h3, h4, h5, h6, h7);
            f16x16_t a0 = load_f16x16(&s_a[     l16][ks * 16]);
            b0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_frag, b0);
            f16x16_t a1 = load_f16x16(&s_a[16 + l16][ks * 16]);
            b1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_frag, b1);
            f16x16_t a2 = load_f16x16(&s_a[32 + l16][ks * 16]);
            b2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b_frag, b2);
        };

        __half2 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9;
        ptq1_swar_unpack10_h2(w0.x, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9);
        run_ks(0, p0, p1, p2, p3, p4, p5, p6, p7);

        __half2 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9;
        ptq1_swar_unpack10_h2(w0.y, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9);
        run_ks(1, p8, p9, q0, q1, q2, q3, q4, q5);

        ptq1_swar_unpack5_h2(w0.z & 0x00FF00FFu, p0, p1, p2, p3, p4);
        run_ks(2, q6, q7, q8, q9, p0, p1, p2, p3);

        ptq1_swar_unpack5_h2((w0.z >> 8) & 0x00FF00FFu, p5, p6, p7, p8, p9);
        ptq1_swar_unpack5_h2(w0.w & 0x00FF00FFu, q0, q1, q2, q3, q4);
        run_ks(3, p4, p5, p6, p7, p8, p9, q0, q1);

        ptq1_swar_unpack5_h2((w0.w >> 8) & 0x00FF00FFu, q5, q6, q7, q8, q9);
        run_ks(4, q2, q3, q4, q5, q6, q7, q8, q9);

        ptq1_swar_unpack10_h2(w1.x, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9);
        run_ks(5, p0, p1, p2, p3, p4, p5, p6, p7);

        ptq1_swar_unpack10_h2(w1.y, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9);
        run_ks(6, p8, p9, q0, q1, q2, q3, q4, q5);

        uint32_t vz = ((uint32_t)(w2 & 0xFFu)) | (((uint32_t)(w2 >> 8)) << 16);
        ptq1_swar_unpack4_h2(vz, p0, p1, p2, p3);
        run_ks(7, q6, q7, q8, q9, p0, p1, p2, p3);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c0[i] += b0[i] * d0;
            c1[i] += b1[i] * d0;
            c2[i] += b2[i] * d0;
        }
        __syncthreads();
    }

    const int n_col = tile * 16 + l16;
    if (n_col < N) {
        const int m0 = wg_m0 + lhi;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r0 = m0 + i * 2;
            if (r0 < M) {
                size_t idx = (size_t)r0 * N + n_col;
                out[idx] = (residual != nullptr) ? (c0[i] + residual[idx]) : c0[i];
            }
            int r1 = r0 + 16;
            if (r1 < M) {
                size_t idx = (size_t)r1 * N + n_col;
                out[idx] = (residual != nullptr) ? (c1[i] + residual[idx]) : c1[i];
            }
            int r2 = r0 + 32;
            if (r2 < M) {
                size_t idx = (size_t)r2 * N + n_col;
                out[idx] = (residual != nullptr) ? (c2[i] + residual[idx]) : c2[i];
            }
        }
    }
}

// ============================================================================
// 3. Fast Q4_0 Repacked SoA GEMV + Prefill WMMA (for blk.64 MTP!)
// ============================================================================
static __device__ __forceinline__ f16x16_t unpack_q4_lo_f16x16(uint4 q) {
    const __half2 h_bias = __half2(__float2half(-1032.0f), __float2half(-1032.0f));
    const uint32_t w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
    __half2 h0 = __hadd2(u32_to_h2(((w0 & 0x0000000Fu) | ((w0 & 0x00000F00u) << 8)) | 0x64006400u), h_bias);
    __half2 h1 = __hadd2(u32_to_h2((((w0 >> 16) & 0x0000000Fu) | ((w0 >> 8) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h2 = __hadd2(u32_to_h2(((w1 & 0x0000000Fu) | ((w1 & 0x00000F00u) << 8)) | 0x64006400u), h_bias);
    __half2 h3 = __hadd2(u32_to_h2((((w1 >> 16) & 0x0000000Fu) | ((w1 >> 8) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h4 = __hadd2(u32_to_h2(((w2 & 0x0000000Fu) | ((w2 & 0x00000F00u) << 8)) | 0x64006400u), h_bias);
    __half2 h5 = __hadd2(u32_to_h2((((w2 >> 16) & 0x0000000Fu) | ((w2 >> 8) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h6 = __hadd2(u32_to_h2(((w3 & 0x0000000Fu) | ((w3 & 0x00000F00u) << 8)) | 0x64006400u), h_bias);
    __half2 h7 = __hadd2(u32_to_h2((((w3 >> 16) & 0x0000000Fu) | ((w3 >> 8) & 0x000F0000u)) | 0x64006400u), h_bias);
    return f16x16_t{
        static_cast<_Float16>(__low2half(h0)), static_cast<_Float16>(__high2half(h0)),
        static_cast<_Float16>(__low2half(h1)), static_cast<_Float16>(__high2half(h1)),
        static_cast<_Float16>(__low2half(h2)), static_cast<_Float16>(__high2half(h2)),
        static_cast<_Float16>(__low2half(h3)), static_cast<_Float16>(__high2half(h3)),
        static_cast<_Float16>(__low2half(h4)), static_cast<_Float16>(__high2half(h4)),
        static_cast<_Float16>(__low2half(h5)), static_cast<_Float16>(__high2half(h5)),
        static_cast<_Float16>(__low2half(h6)), static_cast<_Float16>(__high2half(h6)),
        static_cast<_Float16>(__low2half(h7)), static_cast<_Float16>(__high2half(h7))
    };
}

static __device__ __forceinline__ f16x16_t unpack_q4_hi_f16x16(uint4 q) {
    const __half2 h_bias = __half2(__float2half(-1032.0f), __float2half(-1032.0f));
    const uint32_t w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
    __half2 h0 = __hadd2(u32_to_h2((((w0 >> 4) & 0x0000000Fu) | ((w0 & 0x0000F000u) << 4)) | 0x64006400u), h_bias);
    __half2 h1 = __hadd2(u32_to_h2((((w0 >> 20) & 0x0000000Fu) | ((w0 >> 12) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h2 = __hadd2(u32_to_h2((((w1 >> 4) & 0x0000000Fu) | ((w1 & 0x0000F000u) << 4)) | 0x64006400u), h_bias);
    __half2 h3 = __hadd2(u32_to_h2((((w1 >> 20) & 0x0000000Fu) | ((w1 >> 12) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h4 = __hadd2(u32_to_h2((((w2 >> 4) & 0x0000000Fu) | ((w2 & 0x0000F000u) << 4)) | 0x64006400u), h_bias);
    __half2 h5 = __hadd2(u32_to_h2((((w2 >> 20) & 0x0000000Fu) | ((w2 >> 12) & 0x000F0000u)) | 0x64006400u), h_bias);
    __half2 h6 = __hadd2(u32_to_h2((((w3 >> 4) & 0x0000000Fu) | ((w3 & 0x0000F000u) << 4)) | 0x64006400u), h_bias);
    __half2 h7 = __hadd2(u32_to_h2((((w3 >> 20) & 0x0000000Fu) | ((w3 >> 12) & 0x000F0000u)) | 0x64006400u), h_bias);
    return f16x16_t{
        static_cast<_Float16>(__low2half(h0)), static_cast<_Float16>(__high2half(h0)),
        static_cast<_Float16>(__low2half(h1)), static_cast<_Float16>(__high2half(h1)),
        static_cast<_Float16>(__low2half(h2)), static_cast<_Float16>(__high2half(h2)),
        static_cast<_Float16>(__low2half(h3)), static_cast<_Float16>(__high2half(h3)),
        static_cast<_Float16>(__low2half(h4)), static_cast<_Float16>(__high2half(h4)),
        static_cast<_Float16>(__low2half(h5)), static_cast<_Float16>(__high2half(h5)),
        static_cast<_Float16>(__low2half(h6)), static_cast<_Float16>(__high2half(h6)),
        static_cast<_Float16>(__low2half(h7)), static_cast<_Float16>(__high2half(h7))
    };
}

// High-Throughput 8-Wave (256 threads) 64x128 FP16 WMMA Prefill GEMM on Q4_0 SoA (for blk.64 MTP catch-up!)
//   - Cuts MTP eh_proj + kv_proj prompt catch-up from 23.6 ms -> ~1.5 ms/chunk (15x faster!)
extern "C" __global__ void q4_0_gemm_wmma(
    const uint4* __restrict__ qs4,
    const __half* __restrict__ scales,
    const float* __restrict__ x,        // [M, K]
    const float* __restrict__ residual, // [M, N] or nullptr
    float* __restrict__ out,            // [M, N]
    int K,
    int N,
    int M
) {
    __shared__ __half s_a[2][64][40]; // 10,240 B (double-buffered, 16B-aligned ds_load_b128!)

    const int tid = threadIdx.x; // 0..255
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    const int wg_m0 = __builtin_amdgcn_readfirstlane(blockIdx.y * 64);
    const int tile = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + wave);
    const int n_col = tile * 16 + l16;
    const bool col_valid = (n_col < N);
    const int nb = K >> 5;

    const uint4* w_row = col_valid ? (qs4 + (size_t)n_col * nb) : qs4;
    const __half* s_row = col_valid ? (scales + (size_t)n_col * nb) : scales;

    const int r_ld = tid >> 2;         // 0..63
    const int c_ld = (tid & 3) * 8;    // 0, 8, 16, 24
    const int g_m_ld = wg_m0 + r_ld;

    auto load_sa = [&](int buf, int blk_idx) {
        const int k0 = blk_idx * 32 + c_ld;
        uint4 h8 = make_uint4(0, 0, 0, 0);
        if (g_m_ld < M) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t)g_m_ld * K + k0);
            const float4 f0 = xp[0];
            const float4 f1 = xp[1];
            h8.x = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(f0.x, f0.y)));
            h8.y = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(f0.z, f0.w)));
            h8.z = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(f1.x, f1.y)));
            h8.w = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(f1.z, f1.w)));
        }
        *reinterpret_cast<uint4*>(&s_a[buf][r_ld][c_ld]) = h8;
    };

    f32x8_t c0 = {}, c1 = {}, c2 = {}, c3 = {};

    load_sa(0, 0);
    uint4 q_cur = col_valid ? w_row[0] : make_uint4(0, 0, 0, 0);
    float d_cur = col_valid ? __half2float(s_row[0]) : 0.0f;
    __syncthreads();

    for (int blk = 0; blk < nb; ++blk) {
        const int buf = blk & 1;
        const int next_blk = blk + 1;
        uint4 q_nxt = make_uint4(0, 0, 0, 0);
        float d_nxt = 0.0f;
        if (next_blk < nb) {
            load_sa(buf ^ 1, next_blk);
            if (col_valid) {
                q_nxt = w_row[next_blk];
                d_nxt = __half2float(s_row[next_blk]);
            }
        }

        f32x8_t b0 = {}, b1 = {}, b2 = {}, b3 = {};
        {
            f16x16_t bf_lo = unpack_q4_lo_f16x16(q_cur);
            f16x16_t a0 = load_f16x16(&s_a[buf][     l16][0]);
            b0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf_lo, b0);
            f16x16_t a1 = load_f16x16(&s_a[buf][16 + l16][0]);
            b1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf_lo, b1);
            f16x16_t a2 = load_f16x16(&s_a[buf][32 + l16][0]);
            b2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf_lo, b2);
            f16x16_t a3 = load_f16x16(&s_a[buf][48 + l16][0]);
            b3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf_lo, b3);
        }
        {
            f16x16_t bf_hi = unpack_q4_hi_f16x16(q_cur);
            f16x16_t a0 = load_f16x16(&s_a[buf][     l16][16]);
            b0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf_hi, b0);
            f16x16_t a1 = load_f16x16(&s_a[buf][16 + l16][16]);
            b1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf_hi, b1);
            f16x16_t a2 = load_f16x16(&s_a[buf][32 + l16][16]);
            b2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, bf_hi, b2);
            f16x16_t a3 = load_f16x16(&s_a[buf][48 + l16][16]);
            b3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, bf_hi, b3);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c0[i] += b0[i] * d_cur;
            c1[i] += b1[i] * d_cur;
            c2[i] += b2[i] * d_cur;
            c3[i] += b3[i] * d_cur;
        }

        q_cur = q_nxt;
        d_cur = d_nxt;
        if (next_blk < nb) {
            __syncthreads();
        }
    }

    if (col_valid) {
        const int m0 = wg_m0 + lhi;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r0 = m0 + i * 2;
            if (r0 < M) { size_t idx = (size_t)r0 * N + n_col; out[idx] = (residual != nullptr) ? (c0[i] + residual[idx]) : c0[i]; }
            int r1 = r0 + 16;
            if (r1 < M) { size_t idx = (size_t)r1 * N + n_col; out[idx] = (residual != nullptr) ? (c1[i] + residual[idx]) : c1[i]; }
            int r2 = r0 + 32;
            if (r2 < M) { size_t idx = (size_t)r2 * N + n_col; out[idx] = (residual != nullptr) ? (c2[i] + residual[idx]) : c2[i]; }
            int r3 = r0 + 48;
            if (r3 < M) { size_t idx = (size_t)r3 * N + n_col; out[idx] = (residual != nullptr) ? (c3[i] + residual[idx]) : c3[i]; }
        }
    }
}
static __device__ __forceinline__ float dot_q4_block_h2(
    uint4 q,
    const float4* __restrict__ xb4
) {
    const __half2 h_bias = __half2(__float2half(-1032.0f), __float2half(-1032.0f));
    const uint32_t words[4] = { q.x, q.y, q.z, q.w };
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t p = words[wi];
        const float4 xlo = xb4[wi];
        const float4 xhi = xb4[wi + 4];
        const uint32_t lo0 = ((p & 0x0000000Fu) | ((p & 0x00000F00u) << 8)) | 0x64006400u;
        const uint32_t lo1 = (((p >> 16) & 0x0000000Fu) | ((p >> 8) & 0x000F0000u)) | 0x64006400u;
        const uint32_t hi0 = (((p >> 4) & 0x0000000Fu) | ((p & 0x0000F000u) << 4)) | 0x64006400u;
        const uint32_t hi1 = (((p >> 20) & 0x0000000Fu) | ((p >> 12) & 0x000F0000u)) | 0x64006400u;
        a0 = fdot2_h2(__hadd2(u32_to_h2(lo0), h_bias), __float22half2_rn(make_float2(xlo.x, xlo.y)), a0);
        a1 = fdot2_h2(__hadd2(u32_to_h2(lo1), h_bias), __float22half2_rn(make_float2(xlo.z, xlo.w)), a1);
        a0 = fdot2_h2(__hadd2(u32_to_h2(hi0), h_bias), __float22half2_rn(make_float2(xhi.x, xhi.y)), a0);
        a1 = fdot2_h2(__hadd2(u32_to_h2(hi1), h_bias), __float22half2_rn(make_float2(xhi.z, xhi.w)), a1);
    }
    return a0 + a1;
}

extern "C" __global__ void q4_0_gemv_batch(
    const uint4* __restrict__ qs4,
    const __half* __restrict__ scales,
    const float* __restrict__ x,        // [M, K]
    const float* __restrict__ residual, // [M, N] or nullptr
    float* __restrict__ out,            // [M, N]
    int K,
    int N,
    int M
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + wave) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);

    const int nb = K >> 5;
    const uint4* w0 = qs4 + (size_t)row0 * nb;
    const uint4* w1 = has1 ? (w0 + nb) : w0;
    const __half* s0 = scales + (size_t)row0 * nb;
    const __half* s1 = has1 ? (s0 + nb) : s0;

    for (int m = 0; m < M; ++m) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            uint4 q0 = w0[b];
            uint4 q1 = has1 ? w1[b] : make_uint4(0, 0, 0, 0);
            float d0 = __half2float(s0[b]);
            float d1 = has1 ? __half2float(s1[b]) : 0.0f;
            const float4* xb4 = x4 + b * 8;
            sum0 += dot_q4_block_h2(q0, xb4) * d0;
            if (has1) sum1 += dot_q4_block_h2(q1, xb4) * d1;
        }
        sum0 = wave32_sum(sum0);
        if (has1) sum1 = wave32_sum(sum1);
        if (lane == 0) {
            size_t idx0 = (size_t)m * N + row0;
            out[idx0] = (residual != nullptr) ? (sum0 + residual[idx0]) : sum0;
            if (has1) {
                size_t idx1 = idx0 + 1;
                out[idx1] = (residual != nullptr) ? (sum1 + residual[idx1]) : sum1;
            }
        }
    }
}

// ============================================================================
// 4. FP16 GEMV/GEMM (for ssm_alpha + ssm_beta: K=5120, N=96 -> 1 Wave32/row = 96 blocks!)
//    Cuts ssm_alpha_beta traffic in HALF (94 -> 47 MB/tok) and lights up all 60 CUs!
// ============================================================================
extern "C" __global__ void f16_gemv_batch(
    const __half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ out,
    int K,
    int N,
    int M
) {
    const int lane = threadIdx.x; // 0..31
    const int row = blockIdx.x;   // 0..N-1 (96 blocks -> saturates all 60 CUs!)
    if (row >= N) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k8 = K >> 3;

    for (int m = 0; m < M; ++m) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
        float sum = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = w8[i];
            const float2 w01 = __half22float2(u32_to_h2(w.x));
            const float2 w23 = __half22float2(u32_to_h2(w.y));
            const float2 w45 = __half22float2(u32_to_h2(w.z));
            const float2 w67 = __half22float2(u32_to_h2(w.w));
            const float4 xa = x4[i * 2 + 0];
            const float4 xb = x4[i * 2 + 1];
            sum += w01.x * xa.x + w01.y * xa.y + w23.x * xa.z + w23.y * xa.w
                 + w45.x * xb.x + w45.y * xb.y + w67.x * xb.z + w67.y * xb.w;
        }
        sum = wave32_sum(sum);
        if (lane == 0) {
            out[(size_t)m * N + row] = sum;
        }
    }
}

// ============================================================================
// 5. Fused Embedding Lookup (PQ2_0) + Inverse FWHT-1024 + SignFlip-5120 -> F32
// ============================================================================
extern "C" __global__ void embed_pq2_0_inv_hadamard(
    const uint32_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const float* __restrict__ signs,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int hidden_dim
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int blk1024 = blockIdx.x;
    const int tok_idx = blockIdx.y;
    const int tok = tokens[tok_idx];

    const int n_words = hidden_dim >> 4;
    const int nb = hidden_dim >> 7;
    const int elem0 = blk1024 * 1024 + tid * 4;
    const int q_blk = elem0 >> 7;
    const int word_idx = elem0 >> 4;
    const int sub_pair = (elem0 & 15) >> 1;

    const float d = __half2float(scales[(size_t)tok * nb + q_blk]);
    const uint32_t p = qs[(size_t)tok * n_words + word_idx];

    int s0 = sub_pair * 2;
    int s1 = (sub_pair + 1) * 2;
    float v0 = (float)((int)((p >> s0) & 3u) - 1) * d;
    float v1 = (float)((int)((p >> (16 + s0)) & 3u) - 1) * d;
    float v2 = (float)((int)((p >> s1) & 3u) - 1) * d;
    float v3 = (float)((int)((p >> (16 + s1)) & 3u) - 1) * d;

    fwht_1024_block(v0, v1, v2, v3, smem, tid);

    const int out_base = tok_idx * hidden_dim + blk1024 * 1024;
    const int sign_base = blk1024 * 1024;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int idx = tid * 4 + r;
        out[out_base + idx] = smem[idx] * signs[sign_base + idx];
    }
}

// ============================================================================
// 5b. Fused Embedding Lookup (PTQ1_0) + Inverse FWHT-1024 + SignFlip-5120 -> F32
// ============================================================================
static __device__ __forceinline__ float unpack_ptq1_row_elem(const uint8_t* blk26, int e) {
    static constexpr uint8_t POW3[5] = { 1, 3, 9, 27, 81 };
    int b_idx, t_idx;
    if (e < 120) {
        const int pair = e / 10;
        const int rem = e - pair * 10;
        b_idx = pair * 2 + (rem & 1);
        t_idx = rem >> 1;
    } else {
        const int rem = e - 120;
        b_idx = 24 + (rem & 1);
        t_idx = rem >> 1;
    }
    const uint32_t q = ((uint32_t)blk26[b_idx] * (uint32_t)POW3[t_idx]) & 0xFFu;
    const int code = (int)((q * 3u) >> 8);
    return (code == 0) ? 0.0f : ((code == 1) ? 1.0f : -1.0f);
}

extern "C" __global__ void embed_ptq1_0_inv_hadamard(
    const uint8_t* __restrict__ qs,
    const __half* __restrict__ scales,
    const float* __restrict__ signs,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int hidden_dim
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int blk1024 = blockIdx.x;
    const int tok_idx = blockIdx.y;
    const int tok = tokens[tok_idx];

    const int nb = hidden_dim >> 7;
    const int elem0 = blk1024 * 1024 + tid * 4;
    const int q_blk = elem0 >> 7;
    const int e0 = elem0 & 127;

    const float d = __half2float(scales[(size_t)tok * nb + q_blk]);
    const uint8_t* blk26 = qs + ((size_t)tok * nb + q_blk) * 26;

    float v0 = unpack_ptq1_row_elem(blk26, e0 + 0) * d;
    float v1 = unpack_ptq1_row_elem(blk26, e0 + 1) * d;
    float v2 = unpack_ptq1_row_elem(blk26, e0 + 2) * d;
    float v3 = unpack_ptq1_row_elem(blk26, e0 + 3) * d;

    fwht_1024_block(v0, v1, v2, v3, smem, tid);

    const int out_base = tok_idx * hidden_dim + blk1024 * 1024;
    const int sign_base = blk1024 * 1024;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int idx = tid * 4 + r;
        out[out_base + idx] = smem[idx] * signs[sign_base + idx];
    }
}

// ============================================================================
// 6. Fused RMSNorm + SignFlip + FWHT-1024 -> FP16 (5120 dims)
//    Grid: (5, M, 1) -> 5 blocks compute all 5 FWHT-1024 blocks IN PARALLEL!
// ============================================================================
extern "C" __global__ void rmsnorm_sign_fwht_5120(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ signs,
    __half* __restrict__ out_rot_f16,
    float* __restrict__ out_norm_f32,
    float eps
) {
    __shared__ float smem[1024];
    __shared__ float wave_sums[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.x; // 0..4
    const int m = blockIdx.y;

    const float* xm = x + (size_t)m * 5120;
    float* norm_m = out_norm_f32 ? (out_norm_f32 + (size_t)m * 5120) : nullptr;
    __half* rot_m = out_rot_f16 + (size_t)m * 5120;

    float ss = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        float4 v = x4[k * 256 + tid];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = wave32_sum(ss);
    if (lane == 0) wave_sums[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += wave_sums[w];
        wave_sums[0] = rsqrtf(total * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = wave_sums[0];

    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* s4 = reinterpret_cast<const float4*>(signs);
    const int idx4 = b * 256 + tid;
    float4 xv = x4[idx4];
    float4 wv = w4[idx4];
    float4 sv = s4[idx4];

    float n0 = xv.x * inv_rms * wv.x;
    float n1 = xv.y * inv_rms * wv.y;
    float n2 = xv.z * inv_rms * wv.z;
    float n3 = xv.w * inv_rms * wv.w;

    if (norm_m != nullptr) {
        reinterpret_cast<float4*>(norm_m)[idx4] = make_float4(n0, n1, n2, n3);
    }

    fwht_1024_block(n0 * sv.x, n1 * sv.y, n2 * sv.z, n3 * sv.w, smem, tid);

    const int base = b * 1024 + tid * 4;
    rot_m[base + 0] = __float2half(smem[tid * 4 + 0]);
    rot_m[base + 1] = __float2half(smem[tid * 4 + 1]);
    rot_m[base + 2] = __float2half(smem[tid * 4 + 2]);
    rot_m[base + 3] = __float2half(smem[tid * 4 + 3]);
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps
) {
    __shared__ float wave_sums[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x;

    const float* xm = x + (size_t)m * dim;
    float* om = out + (size_t)m * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = xm[i];
        ss += v * v;
    }
    ss = wave32_sum(ss);
    if (lane == 0) wave_sums[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += wave_sums[w];
        wave_sums[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = wave_sums[0];

    for (int i = tid; i < dim; i += 256) {
        om[i] = xm[i] * inv_rms * weight[i];
    }
}

// ============================================================================
// 7. Fused SwiGLU + SignFlip + FWHT-1024 -> FP16
// ============================================================================
extern "C" __global__ void swiglu_sign_fwht_f16(
    const float* __restrict__ gate_up,
    const float* __restrict__ signs,
    __half* __restrict__ out_rot_f16,
    int n_ff
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int m = blockIdx.y;

    const float* gm = gate_up + (size_t)m * (2 * n_ff) + blk * 1024;
    const float* um = gm + n_ff;
    const float* sm = signs + blk * 1024;

    const float4 g = reinterpret_cast<const float4*>(gm)[tid];
    const float4 u = reinterpret_cast<const float4*>(um)[tid];
    const float4 s = reinterpret_cast<const float4*>(sm)[tid];

    float v0 = silu_f32(g.x) * u.x * s.x;
    float v1 = silu_f32(g.y) * u.y * s.y;
    float v2 = silu_f32(g.z) * u.z * s.z;
    float v3 = silu_f32(g.w) * u.w * s.w;

    fwht_1024_block(v0, v1, v2, v3, smem, tid);

    __half* om = out_rot_f16 + (size_t)m * n_ff + blk * 1024 + tid * 4;
    om[0] = __float2half(smem[tid * 4 + 0]);
    om[1] = __float2half(smem[tid * 4 + 1]);
    om[2] = __float2half(smem[tid * 4 + 2]);
    om[3] = __float2half(smem[tid * 4 + 3]);
}

// Companion SignFlip + FWHT-1024 -> FP16 after fused pq2_0_gemv_swiglu_m1 (reads half as much!)
extern "C" __global__ void sign_fwht_f16(
    const float* __restrict__ inp,
    const float* __restrict__ signs,
    __half* __restrict__ out_rot_f16,
    int n_ff
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int m = blockIdx.y;

    const float* im = inp + (size_t)m * n_ff + blk * 1024;
    const float* sm = signs + blk * 1024;

    const float4 v = reinterpret_cast<const float4*>(im)[tid];
    const float4 s = reinterpret_cast<const float4*>(sm)[tid];

    fwht_1024_block(v.x * s.x, v.y * s.y, v.z * s.z, v.w * s.w, smem, tid);

    __half* om = out_rot_f16 + (size_t)m * n_ff + blk * 1024 + tid * 4;
    om[0] = __float2half(smem[tid * 4 + 0]);
    om[1] = __float2half(smem[tid * 4 + 1]);
    om[2] = __float2half(smem[tid * 4 + 2]);
    om[3] = __float2half(smem[tid * 4 + 3]);
}

extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int n_ff
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= n_ff) return;
    const float* gm = gate_up + (size_t)m * (2 * n_ff);
    out[(size_t)m * n_ff + i] = silu_f32(gm[i]) * gm[n_ff + i];
}

// ============================================================================
// 8. Fused AttnGate + SignFlip-6144 + FWHT-1024 -> FP16
// ============================================================================
extern "C" __global__ void attn_gate_sign_fwht_6144(
    const float* __restrict__ attn_out,
    const float* __restrict__ qkv_full,
    const float* __restrict__ signs,
    __half* __restrict__ out_rot_f16,
    int qkv_stride
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const int m = blockIdx.y;

    const int elem0 = blk * 1024 + tid * 4;
    const int h = elem0 >> 8;
    const int d = elem0 & 255;

    const float4 a = *reinterpret_cast<const float4*>(attn_out + (size_t)m * 6144 + elem0);
    const float4 g = *reinterpret_cast<const float4*>(qkv_full + (size_t)m * qkv_stride + h * 512 + 256 + d);
    const float4 s = *reinterpret_cast<const float4*>(signs + elem0);

    float v0 = a.x * sigmoid_f32(g.x) * s.x;
    float v1 = a.y * sigmoid_f32(g.y) * s.y;
    float v2 = a.z * sigmoid_f32(g.z) * s.z;
    float v3 = a.w * sigmoid_f32(g.w) * s.w;

    fwht_1024_block(v0, v1, v2, v3, smem, tid);

    __half* om = out_rot_f16 + (size_t)m * 6144 + blk * 1024 + tid * 4;
    om[0] = __float2half(smem[tid * 4 + 0]);
    om[1] = __float2half(smem[tid * 4 + 1]);
    om[2] = __float2half(smem[tid * 4 + 2]);
    om[3] = __float2half(smem[tid * 4 + 3]);
}

extern "C" __global__ void attn_gate_f32(
    const float* __restrict__ attn_out,
    const float* __restrict__ qkv_full,
    float* __restrict__ out,
    int qkv_stride
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    const int idx = h * 256 + d;
    float a = attn_out[(size_t)m * 6144 + idx];
    float g = qkv_full[(size_t)m * qkv_stride + h * 512 + 256 + d];
    out[(size_t)m * 6144 + idx] = a * sigmoid_f32(g);
}

// ============================================================================
// 9. Fused GatedRMSNorm + GDN_V_Grouped_Permute + SignFlip-6144 + FWHT-1024
// ============================================================================
extern "C" __global__ void gdn_norm_gate_perm_fwht_6144(
    const float* __restrict__ gdn_out,
    const float* __restrict__ qkv_z,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ signs,
    __half* __restrict__ out_rot_f16,
    float eps
) {
    __shared__ float smem[1024];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int m = blockIdx.y;

    const int h_grouped = blk * 8 + wave;
    const int nk = h_grouped / 3;
    const int rep = h_grouped % 3;
    const int h_tiled = rep * 16 + nk;

    const float4 y = *reinterpret_cast<const float4*>(gdn_out + (size_t)m * 6144 + h_tiled * 128 + lane * 4);
    const float4 z = *reinterpret_cast<const float4*>(qkv_z + (size_t)m * 16384 + 10240 + h_tiled * 128 + lane * 4);
    const float4 nw = *reinterpret_cast<const float4*>(ssm_norm + lane * 4);
    const float4 sv = *reinterpret_cast<const float4*>(signs + h_grouped * 128 + lane * 4);

    float ss = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    ss = wave32_sum(ss);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float v0 = (y.x * inv_rms * nw.x) * silu_f32(z.x) * sv.x;
    float v1 = (y.y * inv_rms * nw.y) * silu_f32(z.y) * sv.y;
    float v2 = (y.z * inv_rms * nw.z) * silu_f32(z.z) * sv.z;
    float v3 = (y.w * inv_rms * nw.w) * silu_f32(z.w) * sv.w;

    fwht_1024_block(v0, v1, v2, v3, smem, tid);

    __half* om = out_rot_f16 + (size_t)m * 6144 + blk * 1024 + tid * 4;
    om[0] = __float2half(smem[tid * 4 + 0]);
    om[1] = __float2half(smem[tid * 4 + 1]);
    om[2] = __float2half(smem[tid * 4 + 2]);
    om[3] = __float2half(smem[tid * 4 + 3]);
}

// ============================================================================
// 10. Fused GDN Conv1D+SiLU+L2Norm AND FP16 ssm_alpha_beta IN ONE PARALLEL KERNEL!
//     Grid: (176, 1, 1), Block: (128, 1, 1)
//       - Blocks 0..79:  GDN Conv1D + SiLU + QK L2-Norm (80 heads x 128 dims)
//       - Blocks 80..175: FP16 ssm_alpha_beta GEMV (96 rows, 1 Wave32 per row!)
//     Eliminates 48 standalone kernel launches/barriers per token!
// ============================================================================
extern "C" __global__ void gdn_conv1d_and_alpha_beta(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ snap_conv_state,
    float* __restrict__ out_qkv,
    const __half* __restrict__ ab_w,
    const float* __restrict__ x_norm,
    float* __restrict__ out_ab,
    int M,
    float eps
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;

    if (blk >= 80) {
        // Blocks 80..175 -> FP16 ssm_alpha_beta row (0..95) using Wave 0 (tid < 32)
        if (tid >= 32) return;
        const int row = blk - 80;
        const int lane = tid;
        const uint4* w8 = reinterpret_cast<const uint4*>(ab_w + (size_t)row * 5120);
        const int k8 = 5120 >> 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x_norm + (size_t)m * 5120);
            float sum = 0.0f;
            for (int i = lane; i < k8; i += 32) {
                const uint4 w = w8[i];
                const float2 w01 = __half22float2(u32_to_h2(w.x));
                const float2 w23 = __half22float2(u32_to_h2(w.y));
                const float2 w45 = __half22float2(u32_to_h2(w.z));
                const float2 w67 = __half22float2(u32_to_h2(w.w));
                const float4 xa = x4[i * 2 + 0];
                const float4 xb = x4[i * 2 + 1];
                sum += w01.x * xa.x + w01.y * xa.y + w23.x * xa.z + w23.y * xa.w
                     + w45.x * xb.x + w45.y * xb.y + w67.x * xb.z + w67.y * xb.w;
            }
            sum = wave32_sum(sum);
            if (lane == 0) {
                out_ab[(size_t)m * 96 + row] = sum;
            }
        }
        return;
    }

    __shared__ float wave_ss[4];
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int head = blk;
    const int c = head * 128 + tid;
    const bool is_qk = (head < 32);

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];

    for (int t = 0; t < M; ++t) {
        float x = qkv_z[(size_t)t * 16384 + c];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float val = silu_f32(conv);

        s0 = s1;
        s1 = s2;
        s2 = x;

        if (snap_conv_state != nullptr) {
            size_t soff = ((size_t)t * 10240 + c) * 3;
            snap_conv_state[soff + 0] = s0;
            snap_conv_state[soff + 1] = s1;
            snap_conv_state[soff + 2] = s2;
        }

        if (is_qk) {
            float ss = wave32_sum(val * val);
            if (lane == 0) wave_ss[wave] = ss;
            __syncthreads();
            float total = wave_ss[0] + wave_ss[1] + wave_ss[2] + wave_ss[3];
            float inv = rsqrtf(fmaxf(total, eps * eps));
            val *= inv;
            __syncthreads();
        }

        out_qkv[(size_t)t * 10240 + c] = val;
    }

    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// High-Throughput Prefill Fused GDN Conv1D + 4-Wave x 8-Token ssm_alpha_beta (M > 5)
extern "C" __global__ void gdn_conv1d_and_alpha_beta_prefill(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ snap_conv_state,
    float* __restrict__ out_qkv,
    const __half* __restrict__ ab_w,
    const float* __restrict__ x_norm,
    float* __restrict__ out_ab,
    int M,
    float eps
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (blk >= 80) {
        const int row = blk - 80;
        const uint4* w8 = reinterpret_cast<const uint4*>(ab_w + (size_t)row * 5120);
        const int k8 = 5120 >> 3;
        for (int m0 = wave * 8; m0 < M; m0 += 32) {
            if (m0 + 8 <= M) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                const float4* x0 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 0) * 5120);
                const float4* x1 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 1) * 5120);
                const float4* x2 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 2) * 5120);
                const float4* x3 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 3) * 5120);
                const float4* x4p = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 4) * 5120);
                const float4* x5 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 5) * 5120);
                const float4* x6 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 6) * 5120);
                const float4* x7 = reinterpret_cast<const float4*>(x_norm + (size_t)(m0 + 7) * 5120);
                for (int i = lane; i < k8; i += 32) {
                    const uint4 w = w8[i];
                    const float2 w01 = __half22float2(u32_to_h2(w.x));
                    const float2 w23 = __half22float2(u32_to_h2(w.y));
                    const float2 w45 = __half22float2(u32_to_h2(w.z));
                    const float2 w67 = __half22float2(u32_to_h2(w.w));
                    const int i2 = i * 2;
                    float4 a, b;
                    a = x0[i2]; b = x0[i2 + 1]; s0 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x1[i2]; b = x1[i2 + 1]; s1 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x2[i2]; b = x2[i2 + 1]; s2 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x3[i2]; b = x3[i2 + 1]; s3 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x4p[i2]; b = x4p[i2 + 1]; s4 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x5[i2]; b = x5[i2 + 1]; s5 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x6[i2]; b = x6[i2 + 1]; s6 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                    a = x7[i2]; b = x7[i2 + 1]; s7 += w01.x*a.x + w01.y*a.y + w23.x*a.z + w23.y*a.w + w45.x*b.x + w45.y*b.y + w67.x*b.z + w67.y*b.w;
                }
                s0 = wave32_sum(s0); s1 = wave32_sum(s1); s2 = wave32_sum(s2); s3 = wave32_sum(s3);
                s4 = wave32_sum(s4); s5 = wave32_sum(s5); s6 = wave32_sum(s6); s7 = wave32_sum(s7);
                if (lane == 0) {
                    out_ab[(size_t)(m0 + 0) * 96 + row] = s0;
                    out_ab[(size_t)(m0 + 1) * 96 + row] = s1;
                    out_ab[(size_t)(m0 + 2) * 96 + row] = s2;
                    out_ab[(size_t)(m0 + 3) * 96 + row] = s3;
                    out_ab[(size_t)(m0 + 4) * 96 + row] = s4;
                    out_ab[(size_t)(m0 + 5) * 96 + row] = s5;
                    out_ab[(size_t)(m0 + 6) * 96 + row] = s6;
                    out_ab[(size_t)(m0 + 7) * 96 + row] = s7;
                }
            } else {
                for (int m = m0; m < M; ++m) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_norm + (size_t)m * 5120);
                    float sum = 0.0f;
                    for (int i = lane; i < k8; i += 32) {
                        const uint4 w = w8[i];
                        const float2 w01 = __half22float2(u32_to_h2(w.x));
                        const float2 w23 = __half22float2(u32_to_h2(w.y));
                        const float2 w45 = __half22float2(u32_to_h2(w.z));
                        const float2 w67 = __half22float2(u32_to_h2(w.w));
                        const float4 xa = x4[i * 2 + 0];
                        const float4 xb = x4[i * 2 + 1];
                        sum += w01.x * xa.x + w01.y * xa.y + w23.x * xa.z + w23.y * xa.w
                             + w45.x * xb.x + w45.y * xb.y + w67.x * xb.z + w67.y * xb.w;
                    }
                    sum = wave32_sum(sum);
                    if (lane == 0) {
                        out_ab[(size_t)m * 96 + row] = sum;
                    }
                }
            }
        }
        return;
    }

    __shared__ float wave_ss[4];
    const int head = blk;
    const int c = head * 128 + tid;
    const bool is_qk = (head < 32);

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];

    for (int t = 0; t < M; ++t) {
        float x = qkv_z[(size_t)t * 16384 + c];
        float conv = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float val = silu_f32(conv);

        s0 = s1;
        s1 = s2;
        s2 = x;

        if (is_qk) {
            float ss = wave32_sum(val * val);
            if (lane == 0) wave_ss[wave] = ss;
            __syncthreads();
            float total = wave_ss[0] + wave_ss[1] + wave_ss[2] + wave_ss[3];
            float inv = rsqrtf(fmaxf(total, eps * eps));
            val *= inv;
            __syncthreads();
        }

        out_qkv[(size_t)t * 10240 + c] = val;
    }

    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

// ============================================================================
// 11. Gated DeltaNet Recurrent State Update
//     - Default: FP32-Factorized FP16 State Store (S_{h,j} = c_{h,j} * U_{h,j})
//       with per-row FP32 scale c_{h,j} = max_k |S_{h,j,k}| and normalized FP16 U in [-1, 1]
//       (full FP32 dynamic range, zero subnormal underflow/overflow, 1.15 MB scale overhead!)
//     - Optional (--fp32-ssm): Lossless FP32 State Store for long-horizon A/B parity!
// ============================================================================
static __device__ __forceinline__ float4 load_gdn_row_f16_scaled(
    const uint2* __restrict__ S_head,
    const float* __restrict__ sc_head,
    int j,
    int lane
) {
    const float c = sc_head[j];
    const uint2 mh = S_head[j * 32 + lane];
    const float2 a = __half22float2(u32_to_h2(mh.x));
    const float2 b = __half22float2(u32_to_h2(mh.y));
    return make_float4(a.x * c, a.y * c, b.x * c, b.y * c);
}

static __device__ __forceinline__ void store_gdn_row_f16_scaled(
    uint2* __restrict__ S_head,
    float* __restrict__ sc_head,
    int j,
    int lane,
    float4 m
) {
    float amax = fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w)));
    amax = wave32_max(amax);
    const float inv_c = (amax > 1e-30f) ? (1.0f / amax) : 0.0f;
    if (lane == 0) {
        sc_head[j] = (amax > 1e-30f) ? amax : 0.0f;
    }
    uint2 mh;
    mh.x = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(m.x * inv_c, m.y * inv_c)));
    mh.y = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(m.z * inv_c, m.w * inv_c)));
    S_head[j * 32 + lane] = mh;
}

// Factorized FP16 (S = c * U) Gated DeltaNet Recurrent State Update (--fp16-ssm, M = 1..5).
// Supports double-buffered verify (state_in != state_out, zero intermediate snapshots),
// in-place decode (state_in == state_out), and pure replay (out == nullptr).
extern "C" __global__ void gated_delta_net_step(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha_beta,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const __half* state_in,
    const float* scales_in,
    __half* state_out,
    float* scales_out,
    float* __restrict__ out,
    int M
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int hk = h & 15;

    const float dt_bias = ssm_dt_bias[h];
    const float a_val = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    const uint2* S_in = reinterpret_cast<const uint2*>(state_in + (size_t)h * 128 * 128);
    const float* sc_in = scales_in + (size_t)h * 128;
    uint2* S_out = reinterpret_cast<uint2*>(state_out + (size_t)h * 128 * 128);
    float* sc_out = scales_out + (size_t)h * 128;

    if (M <= 7) {
        __shared__ float4 s_q[7][32];
        __shared__ float4 s_k[7][32];
        __shared__ float s_v[7][32];
        __shared__ float s_decay[7];
        __shared__ float s_beta[7];

        const int j_base = blockIdx.y * 32;

        for (int t = 0; t < M; ++t) {
            const float* qkv_t = qkv + (size_t)t * 10240;
            if (tid < 32) {
                if (out != nullptr) {
                    s_q[t][tid] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[tid];
                }
                s_k[t][tid] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[tid];
                s_v[t][tid] = qkv_t[4096 + h * 128 + j_base + tid];
            }
        }
        if (tid < M) {
            const float alpha = alpha_beta[(size_t)tid * 96 + h];
            s_beta[tid] = sigmoid_f32(alpha_beta[(size_t)tid * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            s_decay[tid] = __expf(a_val * sp);
        }
        __syncthreads();

        for (int jl = wave; jl < 32; jl += 4) {
            const int j = j_base + jl;
            float4 m = load_gdn_row_f16_scaled(S_in, sc_in, j, lane);

            for (int t = 0; t < M; ++t) {
                const float decay = s_decay[t];
                const float beta = s_beta[t];
                const float4 k4 = s_k[t][lane];
                const float vj = s_v[t][jl];

                m.x *= decay; m.y *= decay; m.z *= decay; m.w *= decay;

                float kv = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
                kv = wave32_sum(kv);
                float delta = (vj - kv) * beta;

                m.x += delta * k4.x;
                m.y += delta * k4.y;
                m.z += delta * k4.z;
                m.w += delta * k4.w;

                if (out != nullptr) {
                    const float4 q4 = s_q[t][lane];
                    float o = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
                    o = wave32_sum(o);
                    if (lane == 0) {
                        out[((size_t)t * 48 + h) * 128 + j] = o * q_scale;
                    }
                }
            }

            store_gdn_row_f16_scaled(S_out, sc_out, j, lane, m);
        }
        return;
    }

    for (int j = wave; j < 128; j += 4) {
        float4 m = load_gdn_row_f16_scaled(S_in, sc_in, j, lane);

        for (int t = 0; t < M; ++t) {
            const float* qkv_t = qkv + (size_t)t * 10240;
            const float4 k4 = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
            const float vj = qkv_t[4096 + h * 128 + j];

            const float alpha = alpha_beta[(size_t)t * 96 + h];
            const float beta = sigmoid_f32(alpha_beta[(size_t)t * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            const float decay = __expf(a_val * sp);

            m.x *= decay; m.y *= decay; m.z *= decay; m.w *= decay;

            float kv = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
            kv = wave32_sum(kv);
            float delta = (vj - kv) * beta;

            m.x += delta * k4.x;
            m.y += delta * k4.y;
            m.z += delta * k4.z;
            m.w += delta * k4.w;

            if (out != nullptr) {
                const float4 q4 = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
                float o = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
                o = wave32_sum(o);
                if (lane == 0) {
                    out[((size_t)t * 48 + h) * 128 + j] = o * q_scale;
                }
            }
        }

        store_gdn_row_f16_scaled(S_out, sc_out, j, lane, m);
    }
}

// High-Throughput Prefill Gated DeltaNet (M > 5, factorized FP16 S = c * U):
extern "C" __global__ void gated_delta_net_prefill(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha_beta,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    __half* __restrict__ state,
    float* __restrict__ state_scales,
    float* __restrict__ out,
    int M
) {
    __shared__ float4 s_q[8][32];
    __shared__ float4 s_k[8][32];
    __shared__ float  s_v[8][16];
    __shared__ float  s_decay[8];
    __shared__ float  s_beta[8];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int hk = h & 15;
    const int j_base = blockIdx.y * 16;

    const float dt_bias = ssm_dt_bias[h];
    const float a_val = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    uint2* S_head = reinterpret_cast<uint2*>(state + (size_t)h * 128 * 128);
    float* sc_head = state_scales + (size_t)h * 128;
    const int j0 = j_base + wave * 4;

    float4 m0 = load_gdn_row_f16_scaled(S_head, sc_head, j0 + 0, lane);
    float4 m1 = load_gdn_row_f16_scaled(S_head, sc_head, j0 + 1, lane);
    float4 m2 = load_gdn_row_f16_scaled(S_head, sc_head, j0 + 2, lane);
    float4 m3 = load_gdn_row_f16_scaled(S_head, sc_head, j0 + 3, lane);

    const int ti0 = tid >> 5;
    const int ti1 = ti0 + 4;
    const int tv = tid >> 4;
    const int jv = tid & 15;

    for (int tb = 0; tb < M; tb += 8) {
        const int n_t = (tb + 8 <= M) ? 8 : (M - tb);
        if (ti0 < n_t) {
            const float* qkv_t = qkv + (size_t)(tb + ti0) * 10240;
            s_q[ti0][lane] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
            s_k[ti0][lane] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
        }
        if (ti1 < n_t) {
            const float* qkv_t = qkv + (size_t)(tb + ti1) * 10240;
            s_q[ti1][lane] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
            s_k[ti1][lane] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
        }
        if (tv < n_t) {
            s_v[tv][jv] = qkv[(size_t)(tb + tv) * 10240 + 4096 + h * 128 + j_base + jv];
        }
        if (tid < n_t) {
            const float alpha = alpha_beta[(size_t)(tb + tid) * 96 + h];
            s_beta[tid] = sigmoid_f32(alpha_beta[(size_t)(tb + tid) * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            s_decay[tid] = __expf(a_val * sp);
        }
        __syncthreads();

        for (int ti = 0; ti < n_t; ++ti) {
            const float decay = s_decay[ti];
            const float beta = s_beta[ti];
            const float4 q4 = s_q[ti][lane];
            const float4 k4 = s_k[ti][lane];
            const float v0 = s_v[ti][wave * 4 + 0];
            const float v1 = s_v[ti][wave * 4 + 1];
            const float v2 = s_v[ti][wave * 4 + 2];
            const float v3 = s_v[ti][wave * 4 + 3];

            m0.x *= decay; m0.y *= decay; m0.z *= decay; m0.w *= decay;
            m1.x *= decay; m1.y *= decay; m1.z *= decay; m1.w *= decay;
            m2.x *= decay; m2.y *= decay; m2.z *= decay; m2.w *= decay;
            m3.x *= decay; m3.y *= decay; m3.z *= decay; m3.w *= decay;

            const float kv0 = wave32_sum(m0.x * k4.x + m0.y * k4.y + m0.z * k4.z + m0.w * k4.w);
            const float kv1 = wave32_sum(m1.x * k4.x + m1.y * k4.y + m1.z * k4.z + m1.w * k4.w);
            const float kv2 = wave32_sum(m2.x * k4.x + m2.y * k4.y + m2.z * k4.z + m2.w * k4.w);
            const float kv3 = wave32_sum(m3.x * k4.x + m3.y * k4.y + m3.z * k4.z + m3.w * k4.w);

            const float d0 = (v0 - kv0) * beta;
            const float d1 = (v1 - kv1) * beta;
            const float d2 = (v2 - kv2) * beta;
            const float d3 = (v3 - kv3) * beta;

            m0.x += d0 * k4.x; m0.y += d0 * k4.y; m0.z += d0 * k4.z; m0.w += d0 * k4.w;
            m1.x += d1 * k4.x; m1.y += d1 * k4.y; m1.z += d1 * k4.z; m1.w += d1 * k4.w;
            m2.x += d2 * k4.x; m2.y += d2 * k4.y; m2.z += d2 * k4.z; m2.w += d2 * k4.w;
            m3.x += d3 * k4.x; m3.y += d3 * k4.y; m3.z += d3 * k4.z; m3.w += d3 * k4.w;

            const float o0 = wave32_sum(m0.x * q4.x + m0.y * q4.y + m0.z * q4.z + m0.w * q4.w);
            const float o1 = wave32_sum(m1.x * q4.x + m1.y * q4.y + m1.z * q4.z + m1.w * q4.w);
            const float o2 = wave32_sum(m2.x * q4.x + m2.y * q4.y + m2.z * q4.z + m2.w * q4.w);
            const float o3 = wave32_sum(m3.x * q4.x + m3.y * q4.y + m3.z * q4.z + m3.w * q4.w);

            if (lane == 0) {
                float* op = out + ((size_t)(tb + ti) * 48 + h) * 128 + j0;
                op[0] = o0 * q_scale;
                op[1] = o1 * q_scale;
                op[2] = o2 * q_scale;
                op[3] = o3 * q_scale;
            }
        }
        __syncthreads();
    }

    store_gdn_row_f16_scaled(S_head, sc_head, j0 + 0, lane, m0);
    store_gdn_row_f16_scaled(S_head, sc_head, j0 + 1, lane, m1);
    store_gdn_row_f16_scaled(S_head, sc_head, j0 + 2, lane, m2);
    store_gdn_row_f16_scaled(S_head, sc_head, j0 + 3, lane, m3);
}

// Lossless Full-FP32 Gated DeltaNet Recurrent State Update (--fp32-ssm, M = 1..5).
// Supports double-buffered verify (state_in != state_out, zero intermediate snapshots),
// in-place decode (state_in == state_out), and pure replay (out == nullptr).
extern "C" __global__ void gated_delta_net_step_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha_beta,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* state_in,
    float* state_out,
    float* __restrict__ out,
    int M
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int hk = h & 15;

    const float dt_bias = ssm_dt_bias[h];
    const float a_val = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    const float4* S_in = reinterpret_cast<const float4*>(state_in + (size_t)h * 128 * 128);
    float4* S_out = reinterpret_cast<float4*>(state_out + (size_t)h * 128 * 128);

    if (M <= 7) {
        __shared__ float4 s_q[7][32];
        __shared__ float4 s_k[7][32];
        __shared__ float s_v[7][32];
        __shared__ float s_decay[7];
        __shared__ float s_beta[7];

        const int j_base = blockIdx.y * 32;

        for (int t = 0; t < M; ++t) {
            const float* qkv_t = qkv + (size_t)t * 10240;
            if (tid < 32) {
                if (out != nullptr) {
                    s_q[t][tid] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[tid];
                }
                s_k[t][tid] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[tid];
                s_v[t][tid] = qkv_t[4096 + h * 128 + j_base + tid];
            }
        }
        if (tid < M) {
            const float alpha = alpha_beta[(size_t)tid * 96 + h];
            s_beta[tid] = sigmoid_f32(alpha_beta[(size_t)tid * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            s_decay[tid] = __expf(a_val * sp);
        }
        __syncthreads();

        for (int jl = wave; jl < 32; jl += 4) {
            const int j = j_base + jl;
            float4 m = S_in[j * 32 + lane];

            for (int t = 0; t < M; ++t) {
                const float decay = s_decay[t];
                const float beta = s_beta[t];
                const float4 k4 = s_k[t][lane];
                const float vj = s_v[t][jl];

                m.x *= decay; m.y *= decay; m.z *= decay; m.w *= decay;

                float kv = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
                kv = wave32_sum(kv);
                float delta = (vj - kv) * beta;

                m.x += delta * k4.x;
                m.y += delta * k4.y;
                m.z += delta * k4.z;
                m.w += delta * k4.w;

                if (out != nullptr) {
                    const float4 q4 = s_q[t][lane];
                    float o = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
                    o = wave32_sum(o);
                    if (lane == 0) {
                        out[((size_t)t * 48 + h) * 128 + j] = o * q_scale;
                    }
                }
            }

            S_out[j * 32 + lane] = m;
        }
        return;
    }

    for (int j = wave; j < 128; j += 4) {
        float4 m = S_in[j * 32 + lane];
        for (int t = 0; t < M; ++t) {
            const float* qkv_t = qkv + (size_t)t * 10240;
            const float4 k4 = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
            const float vj = qkv_t[4096 + h * 128 + j];
            const float alpha = alpha_beta[(size_t)t * 96 + h];
            const float beta = sigmoid_f32(alpha_beta[(size_t)t * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            const float decay = __expf(a_val * sp);
            m.x *= decay; m.y *= decay; m.z *= decay; m.w *= decay;
            float kv = wave32_sum(m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w);
            float delta = (vj - kv) * beta;
            m.x += delta * k4.x; m.y += delta * k4.y; m.z += delta * k4.z; m.w += delta * k4.w;
            if (out != nullptr) {
                const float4 q4 = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
                float o = wave32_sum(m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w);
                if (lane == 0) out[((size_t)t * 48 + h) * 128 + j] = o * q_scale;
            }
        }
        S_out[j * 32 + lane] = m;
    }
}

// Lossless Full-FP32 Prefill Gated DeltaNet (--fp32-ssm, M > 5):
extern "C" __global__ void gated_delta_net_prefill_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha_beta,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ state,
    float* __restrict__ out,
    int M
) {
    __shared__ float4 s_q[8][32];
    __shared__ float4 s_k[8][32];
    __shared__ float  s_v[8][16];
    __shared__ float  s_decay[8];
    __shared__ float  s_beta[8];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int hk = h & 15;
    const int j_base = blockIdx.y * 16;

    const float dt_bias = ssm_dt_bias[h];
    const float a_val = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    float4* S_head = reinterpret_cast<float4*>(state + (size_t)h * 128 * 128);
    const int j0 = j_base + wave * 4;

    float4 m0 = S_head[(j0 + 0) * 32 + lane];
    float4 m1 = S_head[(j0 + 1) * 32 + lane];
    float4 m2 = S_head[(j0 + 2) * 32 + lane];
    float4 m3 = S_head[(j0 + 3) * 32 + lane];

    const int ti0 = tid >> 5;
    const int ti1 = ti0 + 4;
    const int tv = tid >> 4;
    const int jv = tid & 15;

    for (int tb = 0; tb < M; tb += 8) {
        const int n_t = (tb + 8 <= M) ? 8 : (M - tb);
        if (ti0 < n_t) {
            const float* qkv_t = qkv + (size_t)(tb + ti0) * 10240;
            s_q[ti0][lane] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
            s_k[ti0][lane] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
        }
        if (ti1 < n_t) {
            const float* qkv_t = qkv + (size_t)(tb + ti1) * 10240;
            s_q[ti1][lane] = reinterpret_cast<const float4*>(qkv_t + hk * 128)[lane];
            s_k[ti1][lane] = reinterpret_cast<const float4*>(qkv_t + 2048 + hk * 128)[lane];
        }
        if (tv < n_t) {
            s_v[tv][jv] = qkv[(size_t)(tb + tv) * 10240 + 4096 + h * 128 + j_base + jv];
        }
        if (tid < n_t) {
            const float alpha = alpha_beta[(size_t)(tb + tid) * 96 + h];
            s_beta[tid] = sigmoid_f32(alpha_beta[(size_t)(tb + tid) * 96 + 48 + h]);
            const float x_sp = alpha + dt_bias;
            const float sp = (x_sp > 20.0f) ? x_sp : logf(1.0f + __expf(x_sp));
            s_decay[tid] = __expf(a_val * sp);
        }
        __syncthreads();

        for (int ti = 0; ti < n_t; ++ti) {
            const float decay = s_decay[ti];
            const float beta = s_beta[ti];
            const float4 q4 = s_q[ti][lane];
            const float4 k4 = s_k[ti][lane];
            const float v0 = s_v[ti][wave * 4 + 0];
            const float v1 = s_v[ti][wave * 4 + 1];
            const float v2 = s_v[ti][wave * 4 + 2];
            const float v3 = s_v[ti][wave * 4 + 3];

            m0.x *= decay; m0.y *= decay; m0.z *= decay; m0.w *= decay;
            m1.x *= decay; m1.y *= decay; m1.z *= decay; m1.w *= decay;
            m2.x *= decay; m2.y *= decay; m2.z *= decay; m2.w *= decay;
            m3.x *= decay; m3.y *= decay; m3.z *= decay; m3.w *= decay;

            const float kv0 = wave32_sum(m0.x * k4.x + m0.y * k4.y + m0.z * k4.z + m0.w * k4.w);
            const float kv1 = wave32_sum(m1.x * k4.x + m1.y * k4.y + m1.z * k4.z + m1.w * k4.w);
            const float kv2 = wave32_sum(m2.x * k4.x + m2.y * k4.y + m2.z * k4.z + m2.w * k4.w);
            const float kv3 = wave32_sum(m3.x * k4.x + m3.y * k4.y + m3.z * k4.z + m3.w * k4.w);

            const float d0 = (v0 - kv0) * beta;
            const float d1 = (v1 - kv1) * beta;
            const float d2 = (v2 - kv2) * beta;
            const float d3 = (v3 - kv3) * beta;

            m0.x += d0 * k4.x; m0.y += d0 * k4.y; m0.z += d0 * k4.z; m0.w += d0 * k4.w;
            m1.x += d1 * k4.x; m1.y += d1 * k4.y; m1.z += d1 * k4.z; m1.w += d1 * k4.w;
            m2.x += d2 * k4.x; m2.y += d2 * k4.y; m2.z += d2 * k4.z; m2.w += d2 * k4.w;
            m3.x += d3 * k4.x; m3.y += d3 * k4.y; m3.z += d3 * k4.z; m3.w += d3 * k4.w;

            const float o0 = wave32_sum(m0.x * q4.x + m0.y * q4.y + m0.z * q4.z + m0.w * q4.w);
            const float o1 = wave32_sum(m1.x * q4.x + m1.y * q4.y + m1.z * q4.z + m1.w * q4.w);
            const float o2 = wave32_sum(m2.x * q4.x + m2.y * q4.y + m2.z * q4.z + m2.w * q4.w);
            const float o3 = wave32_sum(m3.x * q4.x + m3.y * q4.y + m3.z * q4.z + m3.w * q4.w);

            if (lane == 0) {
                float* op = out + ((size_t)(tb + ti) * 48 + h) * 128 + j0;
                op[0] = o0 * q_scale;
                op[1] = o1 * q_scale;
                op[2] = o2 * q_scale;
                op[3] = o3 * q_scale;
            }
        }
        __syncthreads();
    }

    S_head[(j0 + 0) * 32 + lane] = m0;
    S_head[(j0 + 1) * 32 + lane] = m1;
    S_head[(j0 + 2) * 32 + lane] = m2;
    S_head[(j0 + 3) * 32 + lane] = m3;
}

// ============================================================================
// 12. Full Attention: Fused Q/K RMSNorm + IMROPE + Q8_0 KV Cache Write
//     Per-32-element symmetric int8 + FP16 scale (each Wave32 = 1 exact 32-elem block!).
//     Halves KV VRAM (128K ctx fits in 4.56 GB!) and doubles KV bandwidth!
// ============================================================================
extern "C" __global__ void full_attn_qknorm_imrope_kvwrite(
    const float* __restrict__ qkv_full,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_3d,
    float* __restrict__ q_out,
    __half* __restrict__ q_out_f16,
    int8_t* __restrict__ k_cache_q8,
    __half* __restrict__ k_cache_sc,
    int8_t* __restrict__ v_cache_q8,
    __half* __restrict__ v_cache_sc,
    const int32_t* __restrict__ kv_pos_dev,
    float eps,
    int max_ctx
) {
    __shared__ float smem[256];
    __shared__ float wave_ss[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7 (exact 32-element Q8_0 block index!)
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int m = blockIdx.y;
    const int kv_start_pos = kv_pos_dev[0];

    const float* row = qkv_full + (size_t)m * 14336;
    const bool is_q = (blk < 24);
    const int h = is_q ? blk : (blk - 24);

    const float val = is_q ? row[h * 512 + tid] : row[12288 + h * 256 + tid];
    const float nw = is_q ? q_norm_w[tid] : k_norm_w[tid];

    if (!is_q) {
        const float v_val = row[13312 + h * 256 + tid];
        const float vamax = wave32_max(fabsf(v_val));
        const float vsc = vamax * (1.0f / 127.0f);
        const float vinv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
        int vq = __float2int_rn(v_val * vinv);
        vq = (vq > 127) ? 127 : ((vq < -127) ? -127 : vq);
        const size_t head_idx = (size_t)h * max_ctx + (kv_start_pos + m);
        v_cache_q8[head_idx * 256 + tid] = (int8_t)vq;
        if (lane == 0) {
            v_cache_sc[head_idx * 8 + wave] = __float2half(vsc);
        }
    }

    float ss = wave32_sum(val * val);
    if (lane == 0) wave_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += wave_ss[w];
        wave_ss[0] = rsqrtf(total * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float normed = val * wave_ss[0] * nw;
    smem[tid] = normed;
    __syncthreads();

    float out_v = normed;
    if (tid < 64) {
        const int d = tid & 31;
        const int sec = d % 3;
        const int p = pos_3d[m * 3 + sec];
        const float freq = powf(10000000.0f, -(float)d * (1.0f / 32.0f));
        const float angle = (float)p * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        const float x0 = smem[d];
        const float x1 = smem[d + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        const size_t q_idx = ((size_t)m * 24 + h) * 256 + tid;
        q_out[q_idx] = out_v;
        if (q_out_f16 != nullptr) {
            q_out_f16[q_idx] = __float2half(out_v * 0.0625f);
        }
    } else {
        const float kamax = wave32_max(fabsf(out_v));
        const float ksc = kamax * (1.0f / 127.0f);
        const float kinv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
        int kq = __float2int_rn(out_v * kinv);
        kq = (kq > 127) ? 127 : ((kq < -127) ? -127 : kq);
        const size_t head_idx = (size_t)h * max_ctx + (kv_start_pos + m);
        k_cache_q8[head_idx * 256 + tid] = (int8_t)kq;
        if (lane == 0) {
            k_cache_sc[head_idx * 8 + wave] = __float2half(ksc);
        }
    }
}

// KV-only Q8_0 write for blk.64 MTP (skips computing Q for prompt catch-up & lead rows!)
// Input kv_only: [M, 2048] = [K(1024), V(1024)], Grid: (4, M, 1), Block: (256, 1, 1)
extern "C" __global__ void full_attn_kvwrite_only(
    const float* __restrict__ kv_only,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_3d,
    int8_t* __restrict__ k_cache_q8,
    __half* __restrict__ k_cache_sc,
    int8_t* __restrict__ v_cache_q8,
    __half* __restrict__ v_cache_sc,
    const int32_t* __restrict__ kv_pos_dev,
    float eps,
    int max_ctx
) {
    __shared__ float smem[256];
    __shared__ float wave_ss[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x; // 0..3
    const int m = blockIdx.y;
    const int kv_start_pos = kv_pos_dev[0];

    const float* row = kv_only + (size_t)m * 2048;
    const size_t head_idx = (size_t)h * max_ctx + (kv_start_pos + m);

    // V -> Q8_0
    const float v_val = row[1024 + h * 256 + tid];
    const float vamax = wave32_max(fabsf(v_val));
    const float vsc = vamax * (1.0f / 127.0f);
    const float vinv = (vamax > 1e-12f) ? (127.0f / vamax) : 0.0f;
    int vq = __float2int_rn(v_val * vinv);
    vq = (vq > 127) ? 127 : ((vq < -127) ? -127 : vq);
    v_cache_q8[head_idx * 256 + tid] = (int8_t)vq;
    if (lane == 0) v_cache_sc[head_idx * 8 + wave] = __float2half(vsc);

    // K RMSNorm + IMROPE -> Q8_0
    const float val = row[h * 256 + tid];
    float ss = wave32_sum(val * val);
    if (lane == 0) wave_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += wave_ss[w];
        wave_ss[0] = rsqrtf(total * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float normed = val * wave_ss[0] * k_norm_w[tid];
    smem[tid] = normed;
    __syncthreads();

    float out_v = normed;
    if (tid < 64) {
        const int d = tid & 31;
        const int sec = d % 3;
        const int p = pos_3d[m * 3 + sec];
        const float freq = powf(10000000.0f, -(float)d * (1.0f / 32.0f));
        const float angle = (float)p * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        const float x0 = smem[d];
        const float x1 = smem[d + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    const float kamax = wave32_max(fabsf(out_v));
    const float ksc = kamax * (1.0f / 127.0f);
    const float kinv = (kamax > 1e-12f) ? (127.0f / kamax) : 0.0f;
    int kq = __float2int_rn(out_v * kinv);
    kq = (kq > 127) ? 127 : ((kq < -127) ? -127 : kq);
    k_cache_q8[head_idx * 256 + tid] = (int8_t)kq;
    if (lane == 0) k_cache_sc[head_idx * 8 + wave] = __float2half(ksc);
}

// Q-only RMSNorm + IMROPE for blk.64 MTP last draft row (Grid: 24, 1, 1, Block: 256)
extern "C" __global__ void full_attn_qnorm_imrope_only(
    const float* __restrict__ q_full, // [12288] = 24 x [Q(256), Gate(256)]
    const float* __restrict__ q_norm_w,
    const int32_t* __restrict__ pos_3d, // [3]
    float* __restrict__ q_out,          // [24, 256]
    float eps
) {
    __shared__ float smem[256];
    __shared__ float wave_ss[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x; // 0..23

    const float val = q_full[h * 512 + tid];
    float ss = wave32_sum(val * val);
    if (lane == 0) wave_ss[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += wave_ss[w];
        wave_ss[0] = rsqrtf(total * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    const float normed = val * wave_ss[0] * q_norm_w[tid];
    smem[tid] = normed;
    __syncthreads();

    float out_v = normed;
    if (tid < 64) {
        const int d = tid & 31;
        const int sec = d % 3;
        const int p = pos_3d[sec];
        const float freq = powf(10000000.0f, -(float)d * (1.0f / 32.0f));
        const float angle = (float)p * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        const float x0 = smem[d];
        const float x1 = smem[d + 32];
        out_v = (tid < 32) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    q_out[h * 256 + tid] = out_v;
}

static __device__ __forceinline__ float dot_q8_8(
    uint2 u,
    float4 qa,
    float4 qb,
    float scale
) {
    float d0 = (float)(int8_t)(u.x & 0xFFu);
    float d1 = (float)(int8_t)((u.x >> 8) & 0xFFu);
    float d2 = (float)(int8_t)((u.x >> 16) & 0xFFu);
    float d3 = (float)(int8_t)((u.x >> 24) & 0xFFu);
    float d4 = (float)(int8_t)(u.y & 0xFFu);
    float d5 = (float)(int8_t)((u.y >> 8) & 0xFFu);
    float d6 = (float)(int8_t)((u.y >> 16) & 0xFFu);
    float d7 = (float)(int8_t)((u.y >> 24) & 0xFFu);
    return (qa.x * d0 + qa.y * d1 + qa.z * d2 + qa.w * d3
          + qb.x * d4 + qb.y * d5 + qb.z * d6 + qb.w * d7) * scale;
}

// ============================================================================
// 13. Full Attention: Short-Context Single-Kernel Q8_0 FlashAttention
// ============================================================================
extern "C" __global__ void full_attn_flash(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ out,
    const int32_t* __restrict__ kv_pos_dev,
    int M,
    int max_ctx
) {
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk8 = lane >> 2; // 0..7 (exact 32-element Q8_0 block!)
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int kvh = qh / 6;

    const int kv_len = kv_pos_dev[0] + m + 1;
    const float scale = 0.0625f;

    const float4* q4p = reinterpret_cast<const float4*>(q + ((size_t)m * 24 + qh) * 256);
    const float4 qa = q4p[lane * 2 + 0];
    const float4 qb = q4p[lane * 2 + 1];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;

    const size_t head_base = (size_t)kvh * max_ctx;
    for (int t = wave; t < kv_len; t += 8) {
        const size_t head_idx = head_base + t;
        const uint2 k_u2 = reinterpret_cast<const uint2*>(k_cache_q8 + head_idx * 256)[lane];
        const float ksc = __half2float(k_cache_sc[head_idx * 8 + blk8]);

        float dot = dot_q8_8(k_u2, qa, qb, ksc);
        float score = wave32_sum(dot) * scale;

        float new_m = fmaxf(m_max, score);
        float alpha = __expf(m_max - new_m);
        float p = __expf(score - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;

        const uint2 v_u2 = reinterpret_cast<const uint2*>(v_cache_q8 + head_idx * 256)[lane];
        const float pv = p * __half2float(v_cache_sc[head_idx * 8 + blk8]);

        o0 = o0 * alpha + pv * (float)(int8_t)(v_u2.x & 0xFFu);
        o1 = o1 * alpha + pv * (float)(int8_t)((v_u2.x >> 8) & 0xFFu);
        o2 = o2 * alpha + pv * (float)(int8_t)((v_u2.x >> 16) & 0xFFu);
        o3 = o3 * alpha + pv * (float)(int8_t)((v_u2.x >> 24) & 0xFFu);
        o4 = o4 * alpha + pv * (float)(int8_t)(v_u2.y & 0xFFu);
        o5 = o5 * alpha + pv * (float)(int8_t)((v_u2.y >> 8) & 0xFFu);
        o6 = o6 * alpha + pv * (float)(int8_t)((v_u2.y >> 16) & 0xFFu);
        o7 = o7 * alpha + pv * (float)(int8_t)((v_u2.y >> 24) & 0xFFu);
    }

    if (lane == 0) {
        smem_m[wave] = m_max;
        smem_l[wave] = l_sum;
    }
    smem_o[wave][lane * 8 + 0] = o0;
    smem_o[wave][lane * 8 + 1] = o1;
    smem_o[wave][lane * 8 + 2] = o2;
    smem_o[wave][lane * 8 + 3] = o3;
    smem_o[wave][lane * 8 + 4] = o4;
    smem_o[wave][lane * 8 + 5] = o5;
    smem_o[wave][lane * 8 + 6] = o6;
    smem_o[wave][lane * 8 + 7] = o7;
    __syncthreads();

    float global_m = smem_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) global_m = fmaxf(global_m, smem_m[w]);

    float total_l = 0.0f;
    float total_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (smem_l[w] > 0.0f) {
            float scale_w = __expf(smem_m[w] - global_m);
            total_l += smem_l[w] * scale_w;
            total_o += smem_o[w][tid] * scale_w;
        }
    }

    out[((size_t)m * 24 + qh) * 256 + tid] = total_o / total_l;
}

// ============================================================================
// 13b. Adaptive Split-K + GQA 6:1 KV-Sharing Q8_0 FlashAttention (M = 1..5)
//      - Grid: (4 KV heads, n_splits [16, 32, or 64], M) -> 64-256 blocks!
//      - Quantizes Q once in VGPRs to per-32-element int8 via DPP quad-perm (0x0B1, 0x04E)
//      - Evaluates Q*K^T with 2x __builtin_amdgcn_sudot4 (v_dot4_i32_iu8) per lane
//      - Reduces quad with 2x DPP adds -> multiplies q_sc*k_sc ONCE per quad ->
//        sums 8 quads via ds_swizzle(0x101F, 0x201F) + __shfl_xor(16) (ZERO masking!)
//      - 12-token cooperative LDS tiles (2 tokens/wave -> 2x MLP & 2x fewer barriers!)
// ============================================================================
#define ATTN_SPLITK_MAX 128

static __device__ __forceinline__ float dpp_quad_max(float v) {
    int iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x0B1, 0xF, 0xF, true)));
    iv = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, 0x04E, 0xF, 0xF, true)));
    return v;
}

static __device__ __forceinline__ uint32_t pack_q8_4(float a, float b, float c, float d, float inv) {
    int i0 = __float2int_rn(a * inv); i0 = (i0 > 127) ? 127 : ((i0 < -127) ? -127 : i0);
    int i1 = __float2int_rn(b * inv); i1 = (i1 > 127) ? 127 : ((i1 < -127) ? -127 : i1);
    int i2 = __float2int_rn(c * inv); i2 = (i2 > 127) ? 127 : ((i2 < -127) ? -127 : i2);
    int i3 = __float2int_rn(d * inv); i3 = (i3 > 127) ? 127 : ((i3 < -127) ? -127 : i3);
    return (uint32_t)(uint8_t)(int8_t)i0
         | ((uint32_t)(uint8_t)(int8_t)i1 << 8)
         | ((uint32_t)(uint8_t)(int8_t)i2 << 16)
         | ((uint32_t)(uint8_t)(int8_t)i3 << 24);
}

extern "C" __global__ void full_attn_gqa_splitk(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ part_o,  // [M, 24, ATTN_SPLITK_MAX, 256]
    float* __restrict__ part_ml, // [M, 24, ATTN_SPLITK_MAX, 2]
    const int32_t* __restrict__ kv_pos_dev,
    int n_splits,
    int max_ctx
) {
    __shared__ uint2 s_k[2][12][32];
    __shared__ uint2 s_v[2][12][32];
    __shared__ __half s_ksc[2][12][8];
    __shared__ __half s_vsc[2][12][8];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..5 (SGPR)
    const int lane = tid & 31;    // 0..31 (8 dims/lane)
    const int blk8 = lane >> 2;   // 0..7 (exact 1-to-1 quad <-> 32-elem Q8_0 block!)
    const int kvh = __builtin_amdgcn_readfirstlane(blockIdx.x);   // 0..3 (SGPR)
    const int split = __builtin_amdgcn_readfirstlane(blockIdx.y); // 0..n_splits-1 (SGPR)
    const int m = __builtin_amdgcn_readfirstlane(blockIdx.z);     // 0..M-1 (SGPR)
    const int qh = kvh * 6 + wave;

    const int kv_len = __builtin_amdgcn_readfirstlane(kv_pos_dev[0]) + m + 1;
    const int chunk = (kv_len + n_splits - 1) / n_splits;
    const int t_start = split * chunk;
    const int t_end = (t_start + chunk < kv_len) ? (t_start + chunk) : kv_len;

    const size_t ml_idx = ((size_t)m * 24 + qh) * ATTN_SPLITK_MAX + split;
    if (t_start >= t_end) {
        if (lane == 0) {
            part_ml[ml_idx * 2 + 0] = -1e30f;
            part_ml[ml_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    // Quantize Q[m, qh, 0..255] ONCE to per-32-element int8 in VGPRs (1 quad = 32 elements)
    const float4* q4p = reinterpret_cast<const float4*>(q + ((size_t)m * 24 + qh) * 256);
    const float4 qa = q4p[lane * 2 + 0];
    const float4 qb = q4p[lane * 2 + 1];

    float q_amax = fmaxf(
        fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
        fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w)))
    );
    q_amax = dpp_quad_max(q_amax);
    const float q_inv = (q_amax > 1e-12f) ? (127.0f / q_amax) : 0.0f;
    // Pre-fold 1/sqrt(256) = 0.0625f into q_sc (uses compiler-tracked __expf -> v_exp_f32 + TRANS32_DEP!)
    const float q_sc = (q_amax * (1.0f / 127.0f)) * 0.0625f;
    const uint2 q_i8 = make_uint2(
        pack_q8_4(qa.x, qa.y, qa.z, qa.w, q_inv),
        pack_q8_4(qb.x, qb.y, qb.z, qb.w, q_inv)
    );

    const size_t head_base = (size_t)kvh * (size_t)max_ctx;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const int tok_u4 = tid >> 4; // 0..11 (16 uint4s = 256 bytes per token)

    // Prologue: load first tile into buffer 0
    {
        const int n0 = (t_start + 12 <= t_end) ? 12 : (t_end - t_start);
        const size_t hpos = head_base + (size_t)t_start;
        if (n0 == 12) {
            reinterpret_cast<uint4*>(&s_k[0][0][0])[tid] = reinterpret_cast<const uint4*>(k_cache_q8 + hpos * 256)[tid];
            reinterpret_cast<uint4*>(&s_v[0][0][0])[tid] = reinterpret_cast<const uint4*>(v_cache_q8 + hpos * 256)[tid];
            if (tid < 24) {
                reinterpret_cast<uint2*>(&s_ksc[0][0][0])[tid] = reinterpret_cast<const uint2*>(k_cache_sc + hpos * 8)[tid];
                reinterpret_cast<uint2*>(&s_vsc[0][0][0])[tid] = reinterpret_cast<const uint2*>(v_cache_sc + hpos * 8)[tid];
            }
        } else {
            if (tok_u4 < n0) {
                reinterpret_cast<uint4*>(&s_k[0][0][0])[tid] = reinterpret_cast<const uint4*>(k_cache_q8 + hpos * 256)[tid];
                reinterpret_cast<uint4*>(&s_v[0][0][0])[tid] = reinterpret_cast<const uint4*>(v_cache_q8 + hpos * 256)[tid];
            }
            if (tid < n0 * 2) {
                reinterpret_cast<uint2*>(&s_ksc[0][0][0])[tid] = reinterpret_cast<const uint2*>(k_cache_sc + hpos * 8)[tid];
                reinterpret_cast<uint2*>(&s_vsc[0][0][0])[tid] = reinterpret_cast<const uint2*>(v_cache_sc + hpos * 8)[tid];
            }
        }
    }
    __syncthreads();

    int buf = 0;
    for (int tb = t_start; tb < t_end; tb += 12) {
        const int n_tok = (tb + 12 <= t_end) ? 12 : (t_end - tb);
        const int next_tb = tb + 12;
        const bool has_next = (next_tb < t_end);
        const int next_n = has_next ? ((next_tb + 12 <= t_end) ? 12 : (t_end - next_tb)) : 0;

        // Prefetch next tile from GDDR6 into VGPRs BEFORE compute (overlaps GDDR6 latency 100%!)
        uint4 pk = make_uint4(0, 0, 0, 0);
        uint4 pv = make_uint4(0, 0, 0, 0);
        uint2 pks = make_uint2(0, 0);
        uint2 pvs = make_uint2(0, 0);
        if (has_next) {
            const size_t nhpos = head_base + (size_t)next_tb;
            if (next_n == 12) {
                pk = reinterpret_cast<const uint4*>(k_cache_q8 + nhpos * 256)[tid];
                pv = reinterpret_cast<const uint4*>(v_cache_q8 + nhpos * 256)[tid];
                if (tid < 24) {
                    pks = reinterpret_cast<const uint2*>(k_cache_sc + nhpos * 8)[tid];
                    pvs = reinterpret_cast<const uint2*>(v_cache_sc + nhpos * 8)[tid];
                }
            } else {
                if (tok_u4 < next_n) {
                    pk = reinterpret_cast<const uint4*>(k_cache_q8 + nhpos * 256)[tid];
                    pv = reinterpret_cast<const uint4*>(v_cache_q8 + nhpos * 256)[tid];
                }
                if (tid < next_n * 2) {
                    pks = reinterpret_cast<const uint2*>(k_cache_sc + nhpos * 8)[tid];
                    pvs = reinterpret_cast<const uint2*>(v_cache_sc + nhpos * 8)[tid];
                }
            }
        }

        // Low-VGPR streaming sudot4 + DPP + ds_swizzle + hardware __expf + 2-token v_dot2 V-accum!
        int i = 0;
        for (; i + 1 < n_tok; i += 2) {
            // Token 0 Q*K^T + Softmax
            const uint2 k0 = s_k[buf][i][lane];
            int id0 = __builtin_amdgcn_sudot4(true, (int)q_i8.x, true, (int)k0.x, 0, false);
            id0 = __builtin_amdgcn_sudot4(true, (int)q_i8.y, true, (int)k0.y, id0, false);
            id0 += __builtin_amdgcn_mov_dpp(id0, 0x0B1, 0xF, 0xF, true);
            id0 += __builtin_amdgcn_mov_dpp(id0, 0x04E, 0xF, 0xF, true);
            float sc0 = (float)id0 * q_sc * __half2float(s_ksc[buf][i][blk8]);
            sc0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, sc0), 0x101F));
            sc0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, sc0), 0x201F));
            sc0 += __shfl_xor(sc0, 16, 32);
            sc0 = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sc0)));

            // Token 1 Q*K^T
            const uint2 k1 = s_k[buf][i + 1][lane];
            int id1 = __builtin_amdgcn_sudot4(true, (int)q_i8.x, true, (int)k1.x, 0, false);
            id1 = __builtin_amdgcn_sudot4(true, (int)q_i8.y, true, (int)k1.y, id1, false);
            id1 += __builtin_amdgcn_mov_dpp(id1, 0x0B1, 0xF, 0xF, true);
            id1 += __builtin_amdgcn_mov_dpp(id1, 0x04E, 0xF, 0xF, true);
            float sc1 = (float)id1 * q_sc * __half2float(s_ksc[buf][i + 1][blk8]);
            sc1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, sc1), 0x101F));
            sc1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, sc1), 0x201F));
            sc1 += __shfl_xor(sc1, 16, 32);
            sc1 = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sc1)));

            const float pair_max = fmaxf(sc0, sc1);
            if (pair_max > m_max) {
                const float alpha = (m_max > -1e29f) ? __expf(m_max - pair_max) : 0.0f;
                l_sum *= alpha;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                m_max = pair_max;
            }
            const float p0 = __expf(sc0 - m_max);
            const float p1 = __expf(sc1 - m_max);
            l_sum += p0 + p1;

            const __half2 pv01 = __float22half2_rn(make_float2(
                p0 * __half2float(s_vsc[buf][i][blk8]),
                p1 * __half2float(s_vsc[buf][i + 1][blk8])
            ));
            const __half2 h_neg1152 = __half2(__float2half(-1152.0f), __float2half(-1152.0f));
            const uint2 va = s_v[buf][i][lane];
            const uint2 vb = s_v[buf][i + 1][lane];
            const uint32_t ax = va.x ^ 0x80808080u;
            const uint32_t bx = vb.x ^ 0x80808080u;
            o0 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(bx, ax, 0x0C040C00u) | 0x64006400u), h_neg1152), pv01, o0);
            o1 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(bx, ax, 0x0C050C01u) | 0x64006400u), h_neg1152), pv01, o1);
            o2 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(bx, ax, 0x0C060C02u) | 0x64006400u), h_neg1152), pv01, o2);
            o3 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(bx, ax, 0x0C070C03u) | 0x64006400u), h_neg1152), pv01, o3);
            const uint32_t ay = va.y ^ 0x80808080u;
            const uint32_t by = vb.y ^ 0x80808080u;
            o4 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(by, ay, 0x0C040C00u) | 0x64006400u), h_neg1152), pv01, o4);
            o5 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(by, ay, 0x0C050C01u) | 0x64006400u), h_neg1152), pv01, o5);
            o6 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(by, ay, 0x0C060C02u) | 0x64006400u), h_neg1152), pv01, o6);
            o7 = fdot2_h2(__hadd2(u32_to_h2(__builtin_amdgcn_perm(by, ay, 0x0C070C03u) | 0x64006400u), h_neg1152), pv01, o7);
        }
        if (i < n_tok) {
            const uint2 k_u2 = s_k[buf][i][lane];
            int idot = __builtin_amdgcn_sudot4(true, (int)q_i8.x, true, (int)k_u2.x, 0, false);
            idot = __builtin_amdgcn_sudot4(true, (int)q_i8.y, true, (int)k_u2.y, idot, false);
            idot += __builtin_amdgcn_mov_dpp(idot, 0x0B1, 0xF, 0xF, true);
            idot += __builtin_amdgcn_mov_dpp(idot, 0x04E, 0xF, 0xF, true);
            float score = (float)idot * q_sc * __half2float(s_ksc[buf][i][blk8]);
            score += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, score), 0x101F));
            score += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, score), 0x201F));
            score += __shfl_xor(score, 16, 32);
            score = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, score)));

            float p;
            if (score > m_max) {
                const float alpha = (m_max > -1e29f) ? __expf(m_max - score) : 0.0f;
                l_sum = l_sum * alpha + 1.0f;
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
                m_max = score;
                p = 1.0f;
            } else {
                p = __expf(score - m_max);
                l_sum += p;
            }
            const uint2 v_u2 = s_v[buf][i][lane];
            const float pv = p * __half2float(s_vsc[buf][i][blk8]);
            o0 = fmaf(pv, (float)(int8_t)(v_u2.x & 0xFFu), o0);
            o1 = fmaf(pv, (float)(int8_t)((v_u2.x >> 8) & 0xFFu), o1);
            o2 = fmaf(pv, (float)(int8_t)((v_u2.x >> 16) & 0xFFu), o2);
            o3 = fmaf(pv, (float)(int8_t)((v_u2.x >> 24) & 0xFFu), o3);
            o4 = fmaf(pv, (float)(int8_t)(v_u2.y & 0xFFu), o4);
            o5 = fmaf(pv, (float)(int8_t)((v_u2.y >> 8) & 0xFFu), o5);
            o6 = fmaf(pv, (float)(int8_t)((v_u2.y >> 16) & 0xFFu), o6);
            o7 = fmaf(pv, (float)(int8_t)((v_u2.y >> 24) & 0xFFu), o7);
        }

        if (has_next) {
            buf ^= 1;
            if (next_n == 12) {
                reinterpret_cast<uint4*>(&s_k[buf][0][0])[tid] = pk;
                reinterpret_cast<uint4*>(&s_v[buf][0][0])[tid] = pv;
                if (tid < 24) {
                    reinterpret_cast<uint2*>(&s_ksc[buf][0][0])[tid] = pks;
                    reinterpret_cast<uint2*>(&s_vsc[buf][0][0])[tid] = pvs;
                }
            } else {
                if (tok_u4 < next_n) {
                    reinterpret_cast<uint4*>(&s_k[buf][0][0])[tid] = pk;
                    reinterpret_cast<uint4*>(&s_v[buf][0][0])[tid] = pv;
                }
                if (tid < next_n * 2) {
                    reinterpret_cast<uint2*>(&s_ksc[buf][0][0])[tid] = pks;
                    reinterpret_cast<uint2*>(&s_vsc[buf][0][0])[tid] = pvs;
                }
            }
            __syncthreads();
        }
    }

    if (lane == 0) {
        part_ml[ml_idx * 2 + 0] = m_max;
        part_ml[ml_idx * 2 + 1] = l_sum;
    }
    float4* out4 = reinterpret_cast<float4*>(part_o + ml_idx * 256);
    out4[lane * 2 + 0] = make_float4(o0, o1, o2, o3);
    out4[lane * 2 + 1] = make_float4(o4, o5, o6, o7);
}

extern "C" __global__ void full_attn_gqa_splitk_reduce(
    const float* __restrict__ part_o,  // [M, 24, ATTN_SPLITK_MAX, 256]
    const float* __restrict__ part_ml, // [M, 24, ATTN_SPLITK_MAX, 2]
    float* __restrict__ out,           // [M, 24, 256]
    int n_splits
) {
    const int d = threadIdx.x; // 0..255
    const int qh = blockIdx.x; // 0..23
    const int m = blockIdx.y;  // 0..M-1
    const size_t base = ((size_t)m * 24 + qh) * ATTN_SPLITK_MAX;

    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        float sm = part_ml[(base + s) * 2 + 0];
        if (part_ml[(base + s) * 2 + 1] > 0.0f) {
            gm = fmaxf(gm, sm);
        }
    }

    float total_l = 0.0f;
    float total_o = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        float sl = part_ml[(base + s) * 2 + 1];
        if (sl > 0.0f) {
            float sc = __expf(part_ml[(base + s) * 2 + 0] - gm);
            total_l += sl * sc;
            total_o += part_o[(base + s) * 256 + d] * sc;
        }
    }

    out[((size_t)m * 24 + qh) * 256 + d] = total_o / total_l;
}

// Fast exact RDNA3 int8x4 -> 2x __half2 unpack via v_perm_b32 + 0x6400 FP16 bit-trick (0 spills!)
static __device__ __forceinline__ void unpack_i8x4_h2(
    uint32_t u,
    __half2 sc2,
    __half2& out0,
    __half2& out1
) {
    const __half2 h_neg1152 = __half2(__float2half(-1152.0f), __float2half(-1152.0f));
    const uint32_t ux = u ^ 0x80808080u;
    const uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, ux, 0x04010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, ux, 0x04030402u);
    out0 = __hmul2(__hadd2(u32_to_h2(p0), h_neg1152), sc2);
    out1 = __hmul2(__hadd2(u32_to_h2(p1), h_neg1152), sc2);
}

// ============================================================================
// 13b-wmma. D-Split FP16 WMMA Split-K Q8_0 Attention (M = 1..5, Q_GROUPS = 1 or 2)
//   - Q_GROUPS=1 (128 thr, 4 waves): M = 1..2 (6..12 queries/KV head)
//   - Q_GROUPS=2 (256 thr, 8 waves): M = 3..5 (18..30 queries/KV head)
//   - Each wave owns 64 of 256 D-dims (q_reg[4] + o_acc[4] = ~100 VGPRs, ZERO spills!)
//   - Only 4 Q*K^T WMMAs + 2-row parallel softmax + 4 P*V WMMAs per 16 KV tokens!
// ============================================================================
template <int Q_GROUPS>
static __device__ __forceinline__ void full_attn_gqa_splitk_wmma_impl(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ part_o,  // [M, 24, ATTN_SPLITK_MAX, 256]
    float* __restrict__ part_ml, // [M, 24, ATTN_SPLITK_MAX, 2]
    const int32_t* __restrict__ kv_pos_dev,
    int n_splits,
    int max_ctx,
    int M
) {
    __shared__ __half s_k[16][264];                  // 8,448 B (+8 pad -> min bank conflicts)
    __shared__ __half s_vt[16][324];                 // 10,368 B (16 tiles x [16 rows x 20 + 4 pad] -> 8B-aligned 0-conflict loads, 2-way paired b32 stores!)
    __shared__ float  s_scores[Q_GROUPS][4][16][16]; // 4 KB (g1) or 8 KB (g2)
    __shared__ __half s_p[Q_GROUPS][16][16];         // 512 B / 1 KB
    __shared__ float  s_m[Q_GROUPS][16];
    __shared__ float  s_l[Q_GROUPS][16];
    __shared__ float  s_alpha[Q_GROUPS][16];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;
    const int q_grp = wave >> 2; // 0 (or 1 for Q_GROUPS=2)
    const int wd = wave & 3;     // 0..3 -> 64 D-dims each!

    const int kvh = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const int split = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const int kv_pos = __builtin_amdgcn_readfirstlane(kv_pos_dev[0]);
    const int kv_len_max = kv_pos + M;
    const int chunk = (kv_len_max + n_splits - 1) / n_splits;
    const int t_start = split * chunk;
    const int t_end = (t_start + chunk < kv_len_max) ? (t_start + chunk) : kv_len_max;
    const int total_q = M * 6;

    if (t_start >= t_end) {
        if (wd == 0 && lhi == 0) {
            const int r_glob = q_grp * 16 + l16;
            if (r_glob < total_q) {
                const int mm = r_glob / 6;
                const int qh = kvh * 6 + (r_glob - mm * 6);
                const size_t ml_idx = ((size_t)mm * 24 + qh) * ATTN_SPLITK_MAX + split;
                part_ml[ml_idx * 2 + 0] = -1e30f;
                part_ml[ml_idx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // Load & pre-scale Q[q_grp*16 + l16, wd*64 .. wd*64+63] ONCE into registers!
    f16x16_t q_reg[4];
    {
        const int r_glob = q_grp * 16 + l16;
        if (r_glob < total_q) {
            const int mm = r_glob / 6;
            const int qh = kvh * 6 + (r_glob - mm * 6);
            const float* qp = q + ((size_t)mm * 24 + qh) * 256 + wd * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const float* p = qp + ks * 16;
                q_reg[ks] = f16x16_t{
                    static_cast<_Float16>(p[0]  * 0.0625f), static_cast<_Float16>(p[1]  * 0.0625f),
                    static_cast<_Float16>(p[2]  * 0.0625f), static_cast<_Float16>(p[3]  * 0.0625f),
                    static_cast<_Float16>(p[4]  * 0.0625f), static_cast<_Float16>(p[5]  * 0.0625f),
                    static_cast<_Float16>(p[6]  * 0.0625f), static_cast<_Float16>(p[7]  * 0.0625f),
                    static_cast<_Float16>(p[8]  * 0.0625f), static_cast<_Float16>(p[9]  * 0.0625f),
                    static_cast<_Float16>(p[10] * 0.0625f), static_cast<_Float16>(p[11] * 0.0625f),
                    static_cast<_Float16>(p[12] * 0.0625f), static_cast<_Float16>(p[13] * 0.0625f),
                    static_cast<_Float16>(p[14] * 0.0625f), static_cast<_Float16>(p[15] * 0.0625f)
                };
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) q_reg[ks] = f16x16_t{};
        }
    }

    if (wd == 0 && lane < 16) {
        s_m[q_grp][lane] = -1e30f;
        s_l[q_grp][lane] = 0.0f;
    }

    f32x8_t o_acc[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = f32x8_t{};

    const size_t head_base = (size_t)kvh * (size_t)max_ctx;
    constexpr int N_THR = Q_GROUPS * 128;

    if constexpr (Q_GROUPS >= 2) {
        // Ultra-fast 3-barrier software-pipelined Q8_0 WMMA Split-K (Q_GROUPS=2: 256 thr, Q_GROUPS=3: 384 thr):
        //  - First 256 threads (waves 0..7) own 16B (uint4) of K and V for 1 token; all Q_GROUPS*4 waves run WMMA!
        //  - Paired __shfl_xor(16) + ds_store_b32 into s_vt[16][324] (eliminates 16-way conflicts!)
        //  - 3 barriers/tile: K_next unpacked during P*V, V unpacked during Softmax!
        const bool is_loader = (tid < 256);
        const int kt = tid >> 4;        // 0..15 (valid when is_loader)
        const int kl16 = tid & 15;      // 0..15 (16-byte chunk = 16-row tile index!)
        const int kblk = kl16 >> 1;     // 0..7  (exact 32-elem Q8_0 block!)
        const int d_base = kl16 * 16;
        const int v_r_off = lhi * 8;    // lhi=0 writes rows 0..7, lhi=1 writes rows 8..15
        const int v_kt_pair = wave * 2; // even kt column (2 halfs = 1 uint32 store!)

        uint4 pk = make_uint4(0, 0, 0, 0);
        uint4 pv = make_uint4(0, 0, 0, 0);
        __half pksc = __float2half(0.0f);
        __half pvsc = __float2half(0.0f);

        auto unpack_k_to_lds = [&](int t_pos, uint4 k_raw, __half ksc_val) {
            if (!is_loader) return;
            uint4* k_dst = reinterpret_cast<uint4*>(&s_k[kt][d_base]);
            if (t_pos < t_end) {
                const __half2 ksc2 = __half2(ksc_val, ksc_val);
                __half2 kh0, kh1, kh2, kh3, kh4, kh5, kh6, kh7;
                unpack_i8x4_h2(k_raw.x, ksc2, kh0, kh1);
                unpack_i8x4_h2(k_raw.y, ksc2, kh2, kh3);
                unpack_i8x4_h2(k_raw.z, ksc2, kh4, kh5);
                unpack_i8x4_h2(k_raw.w, ksc2, kh6, kh7);
                uint4 ka, kb;
                ka.x = __builtin_bit_cast(uint32_t, kh0);
                ka.y = __builtin_bit_cast(uint32_t, kh1);
                ka.z = __builtin_bit_cast(uint32_t, kh2);
                ka.w = __builtin_bit_cast(uint32_t, kh3);
                kb.x = __builtin_bit_cast(uint32_t, kh4);
                kb.y = __builtin_bit_cast(uint32_t, kh5);
                kb.z = __builtin_bit_cast(uint32_t, kh6);
                kb.w = __builtin_bit_cast(uint32_t, kh7);
                k_dst[0] = ka;
                k_dst[1] = kb;
            } else {
                k_dst[0] = make_uint4(0, 0, 0, 0);
                k_dst[1] = make_uint4(0, 0, 0, 0);
            }
        };

        auto unpack_v_to_lds = [&](int t_pos, uint4 v_raw, __half vsc_val) {
            if (!is_loader) return;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            if (t_pos < t_end) {
                const __half2 vsc2 = __half2(vsc_val, vsc_val);
                __half2 vh0, vh1, vh2, vh3, vh4, vh5, vh6, vh7;
                unpack_i8x4_h2(v_raw.x, vsc2, vh0, vh1);
                unpack_i8x4_h2(v_raw.y, vsc2, vh2, vh3);
                unpack_i8x4_h2(v_raw.z, vsc2, vh4, vh5);
                unpack_i8x4_h2(v_raw.w, vsc2, vh6, vh7);
                a0 = __builtin_bit_cast(uint32_t, vh0);
                a1 = __builtin_bit_cast(uint32_t, vh1);
                a2 = __builtin_bit_cast(uint32_t, vh2);
                a3 = __builtin_bit_cast(uint32_t, vh3);
                a4 = __builtin_bit_cast(uint32_t, vh4);
                a5 = __builtin_bit_cast(uint32_t, vh5);
                a6 = __builtin_bit_cast(uint32_t, vh6);
                a7 = __builtin_bit_cast(uint32_t, vh7);
            }
            const uint32_t s0 = (lhi == 0) ? a4 : a0;
            const uint32_t s1 = (lhi == 0) ? a5 : a1;
            const uint32_t s2 = (lhi == 0) ? a6 : a2;
            const uint32_t s3 = (lhi == 0) ? a7 : a3;
            const uint32_t p0 = __shfl_xor(s0, 16, 32);
            const uint32_t p1 = __shfl_xor(s1, 16, 32);
            const uint32_t p2 = __shfl_xor(s2, 16, 32);
            const uint32_t p3 = __shfl_xor(s3, 16, 32);

            const uint32_t ev0 = (lhi == 0) ? a0 : p0;
            const uint32_t od0 = (lhi == 0) ? p0 : a4;
            const uint32_t ev1 = (lhi == 0) ? a1 : p1;
            const uint32_t od1 = (lhi == 0) ? p1 : a5;
            const uint32_t ev2 = (lhi == 0) ? a2 : p2;
            const uint32_t od2 = (lhi == 0) ? p2 : a6;
            const uint32_t ev3 = (lhi == 0) ? a3 : p3;
            const uint32_t od3 = (lhi == 0) ? p3 : a7;

            __half* dst_base = &s_vt[kl16][v_r_off * 20 + v_kt_pair];
            *reinterpret_cast<uint32_t*>(dst_base +  0 * 20) = __builtin_amdgcn_perm(od0, ev0, 0x05040100u);
            *reinterpret_cast<uint32_t*>(dst_base +  1 * 20) = __builtin_amdgcn_perm(od0, ev0, 0x07060302u);
            *reinterpret_cast<uint32_t*>(dst_base +  2 * 20) = __builtin_amdgcn_perm(od1, ev1, 0x05040100u);
            *reinterpret_cast<uint32_t*>(dst_base +  3 * 20) = __builtin_amdgcn_perm(od1, ev1, 0x07060302u);
            *reinterpret_cast<uint32_t*>(dst_base +  4 * 20) = __builtin_amdgcn_perm(od2, ev2, 0x05040100u);
            *reinterpret_cast<uint32_t*>(dst_base +  5 * 20) = __builtin_amdgcn_perm(od2, ev2, 0x07060302u);
            *reinterpret_cast<uint32_t*>(dst_base +  6 * 20) = __builtin_amdgcn_perm(od3, ev3, 0x05040100u);
            *reinterpret_cast<uint32_t*>(dst_base +  7 * 20) = __builtin_amdgcn_perm(od3, ev3, 0x07060302u);
        };

        // Prologue: load tile 0 K+V and unpack K0 into s_k
        {
            const int t0 = t_start + kt;
            if (is_loader && t0 < t_end) {
                const size_t hpos = head_base + (size_t)t0;
                pk = reinterpret_cast<const uint4*>(k_cache_q8 + hpos * 256)[kl16];
                pv = reinterpret_cast<const uint4*>(v_cache_q8 + hpos * 256)[kl16];
                pksc = k_cache_sc[hpos * 8 + kblk];
                pvsc = v_cache_sc[hpos * 8 + kblk];
            }
            unpack_k_to_lds(t0, pk, pksc);
        }
        __syncthreads();

        for (int tk = t_start; tk < t_end; tk += 16) {
            const int tk_next = tk + 16;
            const int t_next = tk_next + kt;

            // Phase 1: Prefetch K(tk+16) + compute Q*K^T(tk)
            if (is_loader && t_next < t_end) {
                const size_t nhpos = head_base + (size_t)t_next;
                pk = reinterpret_cast<const uint4*>(k_cache_q8 + nhpos * 256)[kl16];
                pksc = k_cache_sc[nhpos * 8 + kblk];
            }
            f32x8_t s_part = {};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                f16x16_t k_frag = load_f16x16(&s_k[l16][wd * 64 + ks * 16]);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], k_frag, s_part);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_scores[q_grp][wd][i * 2 + lhi][l16] = s_part[i];
            }
            __syncthreads();

            // Phase 2: Unpack V(tk) -> s_vt + prefetch V(tk+16) + compute Softmax(tk)
            unpack_v_to_lds(tk + kt, pv, pvsc);
            if (is_loader && t_next < t_end) {
                const size_t nhpos = head_base + (size_t)t_next;
                pv = reinterpret_cast<const uint4*>(v_cache_q8 + nhpos * 256)[kl16];
                pvsc = v_cache_sc[nhpos * 8 + kblk];
            }
            const int k_pos = tk + l16;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r = (wd * 2 + it) * 2 + lhi;
                const int r_glob = q_grp * 16 + r;
                const int mm = r_glob / 6;
                const bool valid = (r_glob < total_q) && (k_pos < t_end) && (k_pos <= kv_pos + mm);
                const float sc = valid
                    ? (s_scores[q_grp][0][r][l16] + s_scores[q_grp][1][r][l16]
                     + s_scores[q_grp][2][r][l16] + s_scores[q_grp][3][r][l16])
                    : -1e30f;
                const float rmax = halfwave_max(sc);
                const float old_m = s_m[q_grp][r];
                const float new_m = fmaxf(old_m, rmax);
                float alpha = 1.0f;
                float old_l = s_l[q_grp][r];
                if (new_m > old_m && old_m > -1e29f) {
                    alpha = __expf(old_m - new_m);
                    old_l *= alpha;
                }
                const float pv_w = (valid && new_m > -1e29f) ? __expf(sc - new_m) : 0.0f;
                const float rsum = halfwave_sum(pv_w);
                if (l16 == 0) {
                    s_m[q_grp][r] = new_m;
                    s_l[q_grp][r] = old_l + rsum;
                    s_alpha[q_grp][r] = alpha;
                }
                s_p[q_grp][r][l16] = __float2half(pv_w);
            }
            __syncthreads();

            // Phase 3: Unpack K(tk+16) -> s_k (safe: s_k dead since Barrier #1!) + Rescale + P*V(tk)
            if (tk_next < t_end) {
                unpack_k_to_lds(t_next, pk, pksc);
            }
            float alphas[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                alphas[i] = s_alpha[q_grp][i * 2 + lhi];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[0][i] *= alphas[i];
                o_acc[1][i] *= alphas[i];
                o_acc[2][i] *= alphas[i];
                o_acc[3][i] *= alphas[i];
            }
            f16x16_t p_frag = load_f16x16(&s_p[q_grp][l16][0]);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                f16x16_t v_frag = load_f16x16(&s_vt[wd * 4 + dt][l16 * 20]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[dt]);
            }
            __syncthreads();
        }
    } else {
        for (int tk = t_start; tk < t_end; tk += 16) {
            // 1. Cooperatively load & unpack 16 tokens of K & V via v_perm_b32 bit-trick
            #pragma unroll
            for (int idx = tid; idx < 512; idx += N_THR) {
                const int kt = idx >> 5;
                const int kl = idx & 31;
                const int kblk = kl >> 2;
                const int t_pos = tk + kt;
                const int d0 = kl * 8;
                const int vt_tile = d0 >> 4;
                const int vt_r0 = d0 & 15;
                uint4* k_dst = reinterpret_cast<uint4*>(&s_k[kt][d0]);
                if (t_pos < t_end) {
                    const size_t hpos = head_base + (size_t)t_pos;
                    const uint2 uk = reinterpret_cast<const uint2*>(k_cache_q8 + hpos * 256)[kl];
                    const __half ksc = k_cache_sc[hpos * 8 + kblk];
                    const __half2 ksc2 = __half2(ksc, ksc);
                    __half2 kh0, kh1, kh2, kh3;
                    unpack_i8x4_h2(uk.x, ksc2, kh0, kh1);
                    unpack_i8x4_h2(uk.y, ksc2, kh2, kh3);
                    uint4 k4;
                    k4.x = __builtin_bit_cast(uint32_t, kh0);
                    k4.y = __builtin_bit_cast(uint32_t, kh1);
                    k4.z = __builtin_bit_cast(uint32_t, kh2);
                    k4.w = __builtin_bit_cast(uint32_t, kh3);
                    *k_dst = k4;

                    const uint2 uv = reinterpret_cast<const uint2*>(v_cache_q8 + hpos * 256)[kl];
                    const __half vsc = v_cache_sc[hpos * 8 + kblk];
                    const __half2 vsc2 = __half2(vsc, vsc);
                    __half2 vh0, vh1, vh2, vh3;
                    unpack_i8x4_h2(uv.x, vsc2, vh0, vh1);
                    unpack_i8x4_h2(uv.y, vsc2, vh2, vh3);
                    s_vt[vt_tile][(vt_r0 + 0) * 20 + kt] = __low2half(vh0);
                    s_vt[vt_tile][(vt_r0 + 1) * 20 + kt] = __high2half(vh0);
                    s_vt[vt_tile][(vt_r0 + 2) * 20 + kt] = __low2half(vh1);
                    s_vt[vt_tile][(vt_r0 + 3) * 20 + kt] = __high2half(vh1);
                    s_vt[vt_tile][(vt_r0 + 4) * 20 + kt] = __low2half(vh2);
                    s_vt[vt_tile][(vt_r0 + 5) * 20 + kt] = __high2half(vh2);
                    s_vt[vt_tile][(vt_r0 + 6) * 20 + kt] = __low2half(vh3);
                    s_vt[vt_tile][(vt_r0 + 7) * 20 + kt] = __high2half(vh3);
                } else {
                    *k_dst = make_uint4(0, 0, 0, 0);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) s_vt[vt_tile][(vt_r0 + c) * 20 + kt] = __float2half(0.0f);
                }
            }
            __syncthreads();

            // 2. Partial Q*K^T via ONLY 4 WMMAs per wave (Q in registers -> ZERO Q LDS loads!)
            f32x8_t s_part = {};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                f16x16_t k_frag = load_f16x16(&s_k[l16][wd * 64 + ks * 16]);
                s_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], k_frag, s_part);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_scores[q_grp][wd][i * 2 + lhi][l16] = s_part[i];
            }
            __syncthreads();

            // 3. 4-wave parallel softmax (each wave wd handles 4 rows: i = wd*2, wd*2+1 -> 2 iters!)
            const int k_pos = tk + l16;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int r = (wd * 2 + it) * 2 + lhi;
                const int r_glob = q_grp * 16 + r;
                const int mm = r_glob / 6;
                const bool valid = (r_glob < total_q) && (k_pos < t_end) && (k_pos <= kv_pos + mm);
                const float sc = valid
                    ? (s_scores[q_grp][0][r][l16] + s_scores[q_grp][1][r][l16]
                     + s_scores[q_grp][2][r][l16] + s_scores[q_grp][3][r][l16])
                    : -1e30f;
                const float rmax = halfwave_max(sc);
                const float old_m = s_m[q_grp][r];
                const float new_m = fmaxf(old_m, rmax);
                float alpha = 1.0f;
                float old_l = s_l[q_grp][r];
                if (new_m > old_m && old_m > -1e29f) {
                    alpha = __expf(old_m - new_m);
                    old_l *= alpha;
                }
                const float pv_w = (valid && new_m > -1e29f) ? __expf(sc - new_m) : 0.0f;
                const float rsum = halfwave_sum(pv_w);
                if (l16 == 0) {
                    s_m[q_grp][r] = new_m;
                    s_l[q_grp][r] = old_l + rsum;
                    s_alpha[q_grp][r] = alpha;
                }
                s_p[q_grp][r][l16] = __float2half(pv_w);
            }
            __syncthreads();

            // 4. Branchless rescale o_acc[4] + P*V via ONLY 4 WMMAs per wave!
            float alphas[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                alphas[i] = s_alpha[q_grp][i * 2 + lhi];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_acc[0][i] *= alphas[i];
                o_acc[1][i] *= alphas[i];
                o_acc[2][i] *= alphas[i];
                o_acc[3][i] *= alphas[i];
            }
            f16x16_t p_frag = load_f16x16(&s_p[q_grp][l16][0]);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                f16x16_t v_frag = load_f16x16(&s_vt[wd * 4 + dt][l16 * 20]);
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[dt]);
            }
            __syncthreads();
        }
    }

    // 5. Write unnormalized partial O and (m, l) to Split-K reduction buffers
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + lhi;
        const int r_glob = q_grp * 16 + r;
        if (r_glob < total_q) {
            const int mm = r_glob / 6;
            const int qh = kvh * 6 + (r_glob - mm * 6);
            const size_t ml_idx = ((size_t)mm * 24 + qh) * ATTN_SPLITK_MAX + split;
            if (wd == 0 && l16 == 0) {
                part_ml[ml_idx * 2 + 0] = s_m[q_grp][r];
                part_ml[ml_idx * 2 + 1] = s_l[q_grp][r];
            }
            float* dst = part_o + ml_idx * 256 + wd * 64;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                dst[dt * 16 + l16] = o_acc[dt][i];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void full_attn_gqa_splitk_wmma_g1(
    const float* __restrict__ q, const int8_t* __restrict__ kc, const __half* __restrict__ ks,
    const int8_t* __restrict__ vc, const __half* __restrict__ vs,
    float* __restrict__ po, float* __restrict__ pml, const int32_t* __restrict__ kvp,
    int ns, int max_ctx, int M
) { full_attn_gqa_splitk_wmma_impl<1>(q, kc, ks, vc, vs, po, pml, kvp, ns, max_ctx, M); }

extern "C" __global__ __launch_bounds__(256, 2) void full_attn_gqa_splitk_wmma_g2(
    const float* __restrict__ q, const int8_t* __restrict__ kc, const __half* __restrict__ ks,
    const int8_t* __restrict__ vc, const __half* __restrict__ vs,
    float* __restrict__ po, float* __restrict__ pml, const int32_t* __restrict__ kvp,
    int ns, int max_ctx, int M
) { full_attn_gqa_splitk_wmma_impl<2>(q, kc, ks, vc, vs, po, pml, kvp, ns, max_ctx, M); }

extern "C" __global__ __launch_bounds__(384, 1) void full_attn_gqa_splitk_wmma_g3(
    const float* __restrict__ q, const int8_t* __restrict__ kc, const __half* __restrict__ ks,
    const int8_t* __restrict__ vc, const __half* __restrict__ vs,
    float* __restrict__ po, float* __restrict__ pml, const int32_t* __restrict__ kvp,
    int ns, int max_ctx, int M
) { full_attn_gqa_splitk_wmma_impl<3>(q, kc, ks, vc, vs, po, pml, kvp, ns, max_ctx, M); }

// ============================================================================
// 13c. ZERO-SPILL 3-Barrier Bq=32, Bk=32 12-Wave D-Split=2 GQA 6:1 WMMA FA2 Prefill!
//      - Templated on IS_SPLITK:
//        * full_attn_flash_prefill_q8:        Grid (ceil(M/32), 4, 1)         [M >= 450 or small kv]
//        * full_attn_flash_prefill_q8_splitk: Grid (ceil(M/32), 4, n_splits)  [M = 6..448, kv >= 4096]
//      - 192 Q-vectors/WG (6 Q heads x 32 tokens) -> 2x less KV traffic & 2x less Q8->FP16 unpack!
//      - sp_lds[6][2] union overlays s_p[16][40] in-place over s_scores[16][32] -> frees 15 KB LDS!
//      - Separate s_k[32][264] + s_vt[16][648] -> 3 barriers/tile (K_next unpacks during P*V!)
// ============================================================================
template <bool IS_SPLITK>
static __device__ __forceinline__ void full_attn_flash_prefill_q8_impl(
    const __half* __restrict__ q_f16,     // [M, 24, 256] pre-scaled by 0.0625f
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ out,              // !IS_SPLITK: [M, 24, 256]; IS_SPLITK: part_o [n_splits, M, 24, 256]
    float* __restrict__ part_ml,          // IS_SPLITK: [n_splits, M, 24, 2]
    const int32_t* __restrict__ kv_pos_dev,
    int M,
    int max_ctx,
    int n_splits
) {
    __shared__ __half s_k[32][264];       // 16,896 B (+8 pad -> 16B-aligned ds_load_b128)
    __shared__ __half s_vt[16][648];      // 20,736 B (16 tiles x [16 rows x 40 + 8 pad] -> 16B-aligned ds_load_b128!)
    __shared__ union {
        float  scores[16][32];            // 2,048 B per (qh, qt) slice (128 B/row)
        __half p[16][40];                 // 1,280 B per (qh, qt) slice ( 80 B/row: private to wave (qh, wd)!)
    } sp_lds[6][2];                       // 24,576 B total
    __shared__ float  s_m[6][2][16];      //    768 B
    __shared__ float  s_l[6][2][16];      //    768 B
    __shared__ float  s_alpha[6][2][16];  //    768 B (Total LDS = 64,512 B <= 65,536 B!)

    const int tid = threadIdx.x;                                       // 0..383
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);         // 0..11 (SGPR)
    const int qh_local = __builtin_amdgcn_readfirstlane(wave >> 1);    // 0..5  (SGPR)
    const int wd = __builtin_amdgcn_readfirstlane(wave & 1);           // 0..1  (SGPR)
    const int lane = tid & 31;                                         // 0..31
    const int l16 = lane & 15;                                         // 0..15
    const int lhi = lane >> 4;                                         // 0..1

    const int q_start = __builtin_amdgcn_readfirstlane(blockIdx.x * 32);
    const int kvh = __builtin_amdgcn_readfirstlane(blockIdx.y);        // 0..3
    const int qh = __builtin_amdgcn_readfirstlane(kvh * 6 + qh_local); // 0..23 (SGPR)
    const int kv_start_pos = __builtin_amdgcn_readfirstlane(kv_pos_dev[0]);
    const int q_rows = __builtin_amdgcn_readfirstlane((q_start + 32 <= M) ? 32 : (M - q_start));
    const int kv_end = __builtin_amdgcn_readfirstlane(kv_start_pos + q_start + q_rows);
    const size_t head_base = (size_t)kvh * (size_t)max_ctx;

    int split = 0;
    int t_start = 0;
    int t_end = kv_end;
    if constexpr (IS_SPLITK) {
        split = __builtin_amdgcn_readfirstlane(blockIdx.z);
        const int n_tiles = (kv_end + 31) >> 5;
        const int tiles_per_split = (n_tiles + n_splits - 1) / n_splits;
        t_start = __builtin_amdgcn_readfirstlane((split * tiles_per_split) << 5);
        const int t_end_raw = ((split + 1) * tiles_per_split) << 5;
        t_end = __builtin_amdgcn_readfirstlane((t_end_raw < kv_end) ? t_end_raw : kv_end);
        if (t_start >= t_end) {
            if (wd == 0 && l16 == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = i * 2 + lhi;
                    if (r < q_rows) {
                        const size_t ml_idx = (((size_t)split * M + (q_start + r)) * 24 + qh) * 2;
                        part_ml[ml_idx + 0] = -1e30f;
                        part_ml[ml_idx + 1] = 0.0f;
                    }
                    if (16 + r < q_rows) {
                        const size_t ml_idx = (((size_t)split * M + (q_start + 16 + r)) * 24 + qh) * 2;
                        part_ml[ml_idx + 0] = -1e30f;
                        part_ml[ml_idx + 1] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const int full_q = __builtin_amdgcn_readfirstlane((int)(q_rows == 32));
    const bool q0_valid = (l16 < q_rows);
    const bool q1_valid = (16 + l16 < q_rows);
    const __half* qp0 = q_f16 + ((size_t)(q_start + (q0_valid ? l16 : 0)) * 24 + qh) * 256 + wd * 128;
    const __half* qp1 = q_f16 + ((size_t)(q_start + (q1_valid ? (16 + l16) : 0)) * 24 + qh) * 256 + wd * 128;

    if (lhi == 0) {
        s_m[qh_local][wd][l16] = -1e30f;
        s_l[qh_local][wd][l16] = 0.0f;
    }

    f32x8_t o_acc0[8];
    f32x8_t o_acc1[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc0[dt] = f32x8_t{};
        o_acc1[dt] = f32x8_t{};
    }

    // Balanced 32-token K/V loader across 12 waves (has_k1 & has_v1 are mutually exclusive -> shared pkv1!):
    const int kl16 = l16;                    // 0..15 (16-byte chunk = 16-row tile index!)
    const int kblk = kl16 >> 1;              // 0..7  (exact 32-elem Q8_0 block!)
    const int pair0 = wave;                  // 0..11 (SGPR)
    const int kt0 = pair0 * 2 + lhi;         // 0..23
    const int has_k1 = __builtin_amdgcn_readfirstlane((int)(wave < 4));
    const int has_v1 = __builtin_amdgcn_readfirstlane((int)(wave >= 4 && wave < 8));
    const int pair1 = __builtin_amdgcn_readfirstlane(12 + (wave & 3)); // 12..15 for waves 0..3 & 4..7!
    const int kt1 = pair1 * 2 + lhi;         // 24..31

    uint4 pk0 = make_uint4(0, 0, 0, 0);
    uint4 pv0 = make_uint4(0, 0, 0, 0);
    uint4 pkv1 = make_uint4(0, 0, 0, 0);     // K1 for waves 0..3, V1 for waves 4..7 (saves 5 VGPRs!)
    __half pksc0 = __float2half(0.0f);
    __half pvsc0 = __float2half(0.0f);
    __half pkvsc1 = __float2half(0.0f);

    auto unpack_k_pair = [&](int kt_col, int t_pos, uint4 k_raw, __half ksc_val) {
        uint4* k_dst = reinterpret_cast<uint4*>(&s_k[kt_col][kl16 * 16]);
        if (t_pos < t_end) {
            const __half2 ksc2 = __half2(ksc_val, ksc_val);
            __half2 kh0, kh1, kh2, kh3, kh4, kh5, kh6, kh7;
            unpack_i8x4_h2(k_raw.x, ksc2, kh0, kh1);
            unpack_i8x4_h2(k_raw.y, ksc2, kh2, kh3);
            unpack_i8x4_h2(k_raw.z, ksc2, kh4, kh5);
            unpack_i8x4_h2(k_raw.w, ksc2, kh6, kh7);
            uint4 ka, kb;
            ka.x = __builtin_bit_cast(uint32_t, kh0);
            ka.y = __builtin_bit_cast(uint32_t, kh1);
            ka.z = __builtin_bit_cast(uint32_t, kh2);
            ka.w = __builtin_bit_cast(uint32_t, kh3);
            kb.x = __builtin_bit_cast(uint32_t, kh4);
            kb.y = __builtin_bit_cast(uint32_t, kh5);
            kb.z = __builtin_bit_cast(uint32_t, kh6);
            kb.w = __builtin_bit_cast(uint32_t, kh7);
            k_dst[0] = ka;
            k_dst[1] = kb;
        } else {
            k_dst[0] = make_uint4(0, 0, 0, 0);
            k_dst[1] = make_uint4(0, 0, 0, 0);
        }
    };

    auto unpack_v_pair = [&](int pair_idx, int t_pos, uint4 v_raw, __half vsc_val) {
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        if (t_pos < t_end) {
            const __half2 vsc2 = __half2(vsc_val, vsc_val);
            __half2 vh0, vh1, vh2, vh3, vh4, vh5, vh6, vh7;
            unpack_i8x4_h2(v_raw.x, vsc2, vh0, vh1);
            unpack_i8x4_h2(v_raw.y, vsc2, vh2, vh3);
            unpack_i8x4_h2(v_raw.z, vsc2, vh4, vh5);
            unpack_i8x4_h2(v_raw.w, vsc2, vh6, vh7);
            a0 = __builtin_bit_cast(uint32_t, vh0);
            a1 = __builtin_bit_cast(uint32_t, vh1);
            a2 = __builtin_bit_cast(uint32_t, vh2);
            a3 = __builtin_bit_cast(uint32_t, vh3);
            a4 = __builtin_bit_cast(uint32_t, vh4);
            a5 = __builtin_bit_cast(uint32_t, vh5);
            a6 = __builtin_bit_cast(uint32_t, vh6);
            a7 = __builtin_bit_cast(uint32_t, vh7);
        }
        const uint32_t s0 = (lhi == 0) ? a4 : a0;
        const uint32_t s1 = (lhi == 0) ? a5 : a1;
        const uint32_t s2 = (lhi == 0) ? a6 : a2;
        const uint32_t s3 = (lhi == 0) ? a7 : a3;
        const uint32_t p0 = __shfl_xor(s0, 16, 32);
        const uint32_t p1 = __shfl_xor(s1, 16, 32);
        const uint32_t p2 = __shfl_xor(s2, 16, 32);
        const uint32_t p3 = __shfl_xor(s3, 16, 32);

        const uint32_t ev0 = (lhi == 0) ? a0 : p0;
        const uint32_t od0 = (lhi == 0) ? p0 : a4;
        const uint32_t ev1 = (lhi == 0) ? a1 : p1;
        const uint32_t od1 = (lhi == 0) ? p1 : a5;
        const uint32_t ev2 = (lhi == 0) ? a2 : p2;
        const uint32_t od2 = (lhi == 0) ? p2 : a6;
        const uint32_t ev3 = (lhi == 0) ? a3 : p3;
        const uint32_t od3 = (lhi == 0) ? p3 : a7;

        __half* dst_base = &s_vt[kl16][(lhi * 8) * 40 + pair_idx * 2];
        *reinterpret_cast<uint32_t*>(dst_base +  0 * 40) = __builtin_amdgcn_perm(od0, ev0, 0x05040100u);
        *reinterpret_cast<uint32_t*>(dst_base +  1 * 40) = __builtin_amdgcn_perm(od0, ev0, 0x07060302u);
        *reinterpret_cast<uint32_t*>(dst_base +  2 * 40) = __builtin_amdgcn_perm(od1, ev1, 0x05040100u);
        *reinterpret_cast<uint32_t*>(dst_base +  3 * 40) = __builtin_amdgcn_perm(od1, ev1, 0x07060302u);
        *reinterpret_cast<uint32_t*>(dst_base +  4 * 40) = __builtin_amdgcn_perm(od2, ev2, 0x05040100u);
        *reinterpret_cast<uint32_t*>(dst_base +  5 * 40) = __builtin_amdgcn_perm(od2, ev2, 0x07060302u);
        *reinterpret_cast<uint32_t*>(dst_base +  6 * 40) = __builtin_amdgcn_perm(od3, ev3, 0x05040100u);
        *reinterpret_cast<uint32_t*>(dst_base +  7 * 40) = __builtin_amdgcn_perm(od3, ev3, 0x07060302u);
    };

    // Prologue: load first tile (at t_start) K+V and unpack K0 into s_k
    {
        if (t_start + kt0 < t_end) {
            const size_t hpos = head_base + (size_t)(t_start + kt0);
            pk0 = reinterpret_cast<const uint4*>(k_cache_q8 + hpos * 256)[kl16];
            pksc0 = k_cache_sc[hpos * 8 + kblk];
            pv0 = reinterpret_cast<const uint4*>(v_cache_q8 + hpos * 256)[kl16];
            pvsc0 = v_cache_sc[hpos * 8 + kblk];
        }
        if (has_k1 && (t_start + kt1 < t_end)) {
            const size_t hpos = head_base + (size_t)(t_start + kt1);
            pkv1 = reinterpret_cast<const uint4*>(k_cache_q8 + hpos * 256)[kl16];
            pkvsc1 = k_cache_sc[hpos * 8 + kblk];
        }
        if (has_v1 && (t_start + kt1 < t_end)) {
            const size_t hpos = head_base + (size_t)(t_start + kt1);
            pkv1 = reinterpret_cast<const uint4*>(v_cache_q8 + hpos * 256)[kl16];
            pkvsc1 = v_cache_sc[hpos * 8 + kblk];
        }
        unpack_k_pair(kt0, t_start + kt0, pk0, pksc0);
        if (has_k1) {
            unpack_k_pair(kt1, t_start + kt1, pkv1, pkvsc1);
        }
    }
    __syncthreads();

    // Main loop over head-major KV cache in steps of BK = 32 (ONLY 3 barriers/tile!)
    for (int tk = t_start; tk < t_end; tk += 32) {
        const int tk_next = tk + 32;

        // Phase 1: Prefetch K(tk+32) + compute half-D Q*K^T(tk) via 32 WMMAs (2x2 outer product!)
        if (tk_next + kt0 < t_end) {
            const size_t nhpos = head_base + (size_t)(tk_next + kt0);
            pk0 = reinterpret_cast<const uint4*>(k_cache_q8 + nhpos * 256)[kl16];
            pksc0 = k_cache_sc[nhpos * 8 + kblk];
        }
        if (has_k1 && (tk_next + kt1 < t_end)) {
            const size_t nhpos = head_base + (size_t)(tk_next + kt1);
            pkv1 = reinterpret_cast<const uint4*>(k_cache_q8 + nhpos * 256)[kl16];
            pkvsc1 = k_cache_sc[nhpos * 8 + kblk];
        }

        f32x8_t s_lo0 = {}, s_hi0 = {}, s_lo1 = {}, s_hi1 = {};
        if (full_q) {
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                f16x16_t q0   = load_f16x16(qp0 + ks * 16);
                f16x16_t q1   = load_f16x16(qp1 + ks * 16);
                f16x16_t k_lo = load_f16x16(&s_k[     l16][wd * 128 + ks * 16]);
                f16x16_t k_hi = load_f16x16(&s_k[16 + l16][wd * 128 + ks * 16]);
                s_lo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q0, k_lo, s_lo0);
                s_hi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q0, k_hi, s_hi0);
                s_lo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q1, k_lo, s_lo1);
                s_hi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q1, k_hi, s_hi1);
            }
        } else {
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                f16x16_t q0   = q0_valid ? load_f16x16(qp0 + ks * 16) : f16x16_t{};
                f16x16_t q1   = q1_valid ? load_f16x16(qp1 + ks * 16) : f16x16_t{};
                f16x16_t k_lo = load_f16x16(&s_k[     l16][wd * 128 + ks * 16]);
                f16x16_t k_hi = load_f16x16(&s_k[16 + l16][wd * 128 + ks * 16]);
                s_lo0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q0, k_lo, s_lo0);
                s_hi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q0, k_hi, s_hi0);
                s_lo1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q1, k_lo, s_lo1);
                s_hi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q1, k_hi, s_hi1);
            }
        }

        // Cross-half partial sum write: wd=0 writes qt=1, wd=1 writes qt=0!
        if (wd == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = i * 2 + lhi;
                sp_lds[qh_local][1].scores[r][l16] = s_lo1[i];
                sp_lds[qh_local][1].scores[r][16 + l16] = s_hi1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = i * 2 + lhi;
                sp_lds[qh_local][0].scores[r][l16] = s_lo0[i];
                sp_lds[qh_local][0].scores[r][16 + l16] = s_hi0[i];
            }
        }
        __syncthreads();

        // Phase 2: Unpack V(tk) -> s_vt + prefetch V(tk+32) + In-Place Softmax (sp_lds[qh][wd].scores -> .p)!
        unpack_v_pair(pair0, tk + kt0, pv0, pvsc0);
        if (has_v1) {
            unpack_v_pair(pair1, tk + kt1, pkv1, pkvsc1);
        }
        if (tk_next + kt0 < t_end) {
            const size_t nhpos = head_base + (size_t)(tk_next + kt0);
            pv0 = reinterpret_cast<const uint4*>(v_cache_q8 + nhpos * 256)[kl16];
            pvsc0 = v_cache_sc[nhpos * 8 + kblk];
        }
        if (has_v1 && (tk_next + kt1 < t_end)) {
            const size_t nhpos = head_base + (size_t)(tk_next + kt1);
            pkv1 = reinterpret_cast<const uint4*>(v_cache_q8 + nhpos * 256)[kl16];
            pkvsc1 = v_cache_sc[nhpos * 8 + kblk];
        }

        const int my_qt = wd; // SGPR: 0 -> qt=0 (rows 0..15), 1 -> qt=1 (rows 16..31)
        const f32x8_t my_lo = (wd == 0) ? s_lo0 : s_lo1;
        const f32x8_t my_hi = (wd == 0) ? s_hi0 : s_hi1;
        const int is_fast_tile = __builtin_amdgcn_readfirstlane((int)(full_q && (tk + 31 <= kv_start_pos + q_start) && (tk + 31 < t_end)));

        if (is_fast_tile) {
            // 2-row batched softmax (99.9% of tiles at 64K-100K!): halves ds_swizzle/LDS waits!
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int rA = i * 2 + lhi;
                const int rB = (i + 1) * 2 + lhi;
                const float sc0A = my_lo[i]     + sp_lds[qh_local][my_qt].scores[rA][l16];
                const float sc1A = my_hi[i]     + sp_lds[qh_local][my_qt].scores[rA][16 + l16];
                const float sc0B = my_lo[i + 1] + sp_lds[qh_local][my_qt].scores[rB][l16];
                const float sc1B = my_hi[i + 1] + sp_lds[qh_local][my_qt].scores[rB][16 + l16];
                const float old_mA = s_m[qh_local][my_qt][rA];
                const float old_mB = s_m[qh_local][my_qt][rB];

                float rmaxA = fmaxf(sc0A, sc1A);
                float rmaxB = fmaxf(sc0B, sc1B);
                halfwave_max_pair(rmaxA, rmaxB);

                const float new_mA = fmaxf(old_mA, rmaxA);
                const float new_mB = fmaxf(old_mB, rmaxB);
                const float p0A = __expf(sc0A - new_mA);
                const float p1A = __expf(sc1A - new_mA);
                const float p0B = __expf(sc0B - new_mB);
                const float p1B = __expf(sc1B - new_mB);

                float rsumA = p0A + p1A;
                float rsumB = p0B + p1B;
                halfwave_sum_pair(rsumA, rsumB);

                if (l16 == 0) {
                    const float old_lA = s_l[qh_local][my_qt][rA];
                    const float old_lB = s_l[qh_local][my_qt][rB];
                    const float alphaA = (new_mA > old_mA && old_mA > -1e29f) ? __expf(old_mA - new_mA) : 1.0f;
                    const float alphaB = (new_mB > old_mB && old_mB > -1e29f) ? __expf(old_mB - new_mB) : 1.0f;
                    s_m[qh_local][my_qt][rA] = new_mA;
                    s_m[qh_local][my_qt][rB] = new_mB;
                    s_l[qh_local][my_qt][rA] = old_lA * alphaA + rsumA;
                    s_l[qh_local][my_qt][rB] = old_lB * alphaB + rsumB;
                    s_alpha[qh_local][my_qt][rA] = alphaA;
                    s_alpha[qh_local][my_qt][rB] = alphaB;
                }
                __builtin_amdgcn_sched_barrier(0);
                sp_lds[qh_local][my_qt].p[rA][l16] = __float2half(p0A);
                sp_lds[qh_local][my_qt].p[rA][16 + l16] = __float2half(p1A);
                sp_lds[qh_local][my_qt].p[rB][l16] = __float2half(p0B);
                sp_lds[qh_local][my_qt].p[rB][16 + l16] = __float2half(p1B);
            }
        } else {
            const int k_pos_lo = tk + l16;
            const int k_pos_hi = tk + 16 + l16;
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                const int r = i * 2 + lhi;
                const int r_glob = my_qt * 16 + r;
                const bool r_ok = (r_glob < q_rows);
                const bool v_lo = r_ok && (k_pos_lo < t_end) && (k_pos_lo <= kv_start_pos + q_start + r_glob);
                const bool v_hi = r_ok && (k_pos_hi < t_end) && (k_pos_hi <= kv_start_pos + q_start + r_glob);
                const float sc0 = v_lo ? (my_lo[i] + sp_lds[qh_local][my_qt].scores[r][l16]) : -1e30f;
                const float sc1 = v_hi ? (my_hi[i] + sp_lds[qh_local][my_qt].scores[r][16 + l16]) : -1e30f;
                const float rmax = halfwave_max(fmaxf(sc0, sc1));
                const float old_m = s_m[qh_local][my_qt][r];
                const float new_m = fmaxf(old_m, rmax);
                const float alpha = (new_m > old_m && old_m > -1e29f) ? __expf(old_m - new_m) : 1.0f;
                const float p0 = (v_lo && new_m > -1e29f) ? __expf(sc0 - new_m) : 0.0f;
                const float p1 = (v_hi && new_m > -1e29f) ? __expf(sc1 - new_m) : 0.0f;
                const float rsum = halfwave_sum(p0 + p1);
                if (l16 == 0) {
                    s_m[qh_local][my_qt][r] = new_m;
                    s_l[qh_local][my_qt][r] = s_l[qh_local][my_qt][r] * alpha + rsum;
                    s_alpha[qh_local][my_qt][r] = alpha;
                }
                __builtin_amdgcn_sched_barrier(0);
                sp_lds[qh_local][my_qt].p[r][l16] = __float2half(p0);
                sp_lds[qh_local][my_qt].p[r][16 + l16] = __float2half(p1);
            }
        }
        __syncthreads();

        // Phase 3: Unpack K(tk+32) -> s_k (safe: s_k dead since Barrier #1!) + Rescale + Pipelined P*V!
        if (tk_next < t_end) {
            unpack_k_pair(kt0, tk_next + kt0, pk0, pksc0);
            if (has_k1) {
                unpack_k_pair(kt1, tk_next + kt1, pkv1, pkvsc1);
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a0 = s_alpha[qh_local][0][i * 2 + lhi];
            const float a1 = s_alpha[qh_local][1][i * 2 + lhi];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc0[dt][i] *= a0;
                o_acc1[dt][i] *= a1;
            }
        }

        {
            f16x16_t p_lo0 = load_f16x16(&sp_lds[qh_local][0].p[l16][0]);
            f16x16_t p_lo1 = load_f16x16(&sp_lds[qh_local][1].p[l16][0]);
            f16x16_t v_cur = load_f16x16(&s_vt[wd * 8 + 0][l16 * 40 + 0]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                f16x16_t v_nxt;
                if (dt + 1 < 8) {
                    v_nxt = load_f16x16(&s_vt[wd * 8 + dt + 1][l16 * 40 + 0]);
                }
                o_acc0[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_lo0, v_cur, o_acc0[dt]);
                o_acc1[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_lo1, v_cur, o_acc1[dt]);
                if (dt + 1 < 8) {
                    v_cur = v_nxt;
                }
            }
        }
        {
            f16x16_t p_hi0 = load_f16x16(&sp_lds[qh_local][0].p[l16][16]);
            f16x16_t p_hi1 = load_f16x16(&sp_lds[qh_local][1].p[l16][16]);
            #pragma unroll
            for (int dt = 0; dt < 8; dt += 2) {
                f16x16_t v0 = load_f16x16(&s_vt[wd * 8 + dt + 0][l16 * 40 + 16]);
                f16x16_t v1 = load_f16x16(&s_vt[wd * 8 + dt + 1][l16 * 40 + 16]);
                o_acc0[dt + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_hi0, v0, o_acc0[dt + 0]);
                o_acc1[dt + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_hi1, v0, o_acc1[dt + 0]);
                o_acc0[dt + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_hi0, v1, o_acc0[dt + 1]);
                o_acc1[dt + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_hi1, v1, o_acc1[dt + 1]);
            }
        }
        __syncthreads();
    }

    // 5. Store normalized O (!IS_SPLITK) or unnormalized partial O + (m, l) (IS_SPLITK)
    if constexpr (!IS_SPLITK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = i * 2 + lhi;
            if (r < q_rows) {
                const float l0 = s_l[qh_local][0][r];
                const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                float* out_row0 = out + ((size_t)(q_start + r) * 24 + qh) * 256 + wd * 128;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_row0[dt * 16 + l16] = o_acc0[dt][i] * inv_l0;
                }
            }
            if (16 + r < q_rows) {
                const float l1 = s_l[qh_local][1][r];
                const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                float* out_row1 = out + ((size_t)(q_start + 16 + r) * 24 + qh) * 256 + wd * 128;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_row1[dt * 16 + l16] = o_acc1[dt][i] * inv_l1;
                }
            }
        }
    } else {
        const size_t split_base = (size_t)split * (size_t)M;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = i * 2 + lhi;
            if (r < q_rows) {
                const size_t row_idx = (split_base + (size_t)(q_start + r)) * 24 + qh;
                if (wd == 0 && l16 == 0) {
                    part_ml[row_idx * 2 + 0] = s_m[qh_local][0][r];
                    part_ml[row_idx * 2 + 1] = s_l[qh_local][0][r];
                }
                float* out_row0 = out + row_idx * 256 + wd * 128;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_row0[dt * 16 + l16] = o_acc0[dt][i];
                }
            }
            if (16 + r < q_rows) {
                const size_t row_idx = (split_base + (size_t)(q_start + 16 + r)) * 24 + qh;
                if (wd == 0 && l16 == 0) {
                    part_ml[row_idx * 2 + 0] = s_m[qh_local][1][r];
                    part_ml[row_idx * 2 + 1] = s_l[qh_local][1][r];
                }
                float* out_row1 = out + row_idx * 256 + wd * 128;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out_row1[dt * 16 + l16] = o_acc1[dt][i];
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void full_attn_flash_prefill_q8(
    const __half* __restrict__ q_f16,
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ out,
    const int32_t* __restrict__ kv_pos_dev,
    int M,
    int max_ctx
) {
    full_attn_flash_prefill_q8_impl<false>(
        q_f16, k_cache_q8, k_cache_sc, v_cache_q8, v_cache_sc,
        out, nullptr, kv_pos_dev, M, max_ctx, 1
    );
}

extern "C" __global__ __launch_bounds__(384, 1) void full_attn_flash_prefill_q8_splitk(
    const __half* __restrict__ q_f16,
    const int8_t* __restrict__ k_cache_q8,
    const __half* __restrict__ k_cache_sc,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ v_cache_sc,
    float* __restrict__ part_o,   // [n_splits, M, 24, 256]
    float* __restrict__ part_ml,  // [n_splits, M, 24, 2]
    const int32_t* __restrict__ kv_pos_dev,
    int M,
    int max_ctx,
    int n_splits
) {
    full_attn_flash_prefill_q8_impl<true>(
        q_f16, k_cache_q8, k_cache_sc, v_cache_q8, v_cache_sc,
        part_o, part_ml, kv_pos_dev, M, max_ctx, n_splits
    );
}


extern "C" __global__ void full_attn_flash_prefill_splitk_reduce(
    const float* __restrict__ part_o,  // [n_splits, M, 24, 256]
    const float* __restrict__ part_ml, // [n_splits, M, 24, 2]
    float* __restrict__ out,           // [M, 24, 256]
    int M,
    int n_splits
) {
    const int d = threadIdx.x; // 0..255
    const int qh = blockIdx.x; // 0..23
    const int m = blockIdx.y;  // 0..M-1
    const size_t stride_rows = (size_t)M * 24;
    const size_t row_off = (size_t)m * 24 + qh;

    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (size_t)s * stride_rows + row_off;
        if (part_ml[idx * 2 + 1] > 0.0f) {
            gm = fmaxf(gm, part_ml[idx * 2 + 0]);
        }
    }

    float total_l = 0.0f;
    float total_o = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (size_t)s * stride_rows + row_off;
        const float sl = part_ml[idx * 2 + 1];
        if (sl > 0.0f) {
            const float sc = __expf(part_ml[idx * 2 + 0] - gm);
            total_l += sl * sc;
            total_o += part_o[idx * 256 + d] * sc;
        }
    }

    out[row_off * 256 + d] = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
}

// ============================================================================
// 14. MTP & Utility Kernels
// ============================================================================
extern "C" __global__ void concat_2_5120(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int M
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= 5120 || m >= M) return;
    out[(size_t)m * 10240 + i] = a[(size_t)m * 5120 + i];
    out[(size_t)m * 10240 + 5120 + i] = b[(size_t)m * 5120 + i];
}

extern "C" __global__ void argmax_vocab_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab
) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x;

    const float* row = logits + (size_t)m * vocab;
    float best_v = -1e30f;
    int32_t best_i = 0;

    for (int i = tid; i < vocab; i += 1024) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor(best_v, s, 32);
        int32_t oi = __shfl_xor(best_i, s, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[wave] = best_v;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (wave == 0) {
        best_v = s_val[lane];
        best_i = s_idx[lane];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor(best_v, s, 32);
            int32_t oi = __shfl_xor(best_i, s, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_ids[m] = best_i;
    }
}

// ============================================================================
// 14b. GPU Sampling Uniforms, Philox4x32-10 PRNG, Presence Penalty & Chained Draft Tails
// ============================================================================
struct SamplingParamsDev {
    float inv_temp;
    float top_p;
    float min_p;
    float presence_penalty;
    int32_t top_k;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t counter_base;
};

static __device__ __forceinline__ float philox4x32_10_f32(
    uint32_t key0,
    uint32_t key1,
    uint32_t ctr0,
    uint32_t ctr1
) {
    uint32_t c0 = ctr0, c1 = ctr1, c2 = 0u, c3 = 0u;
    uint32_t k0 = key0, k1 = key1;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t lo0 = (uint32_t)p0;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo1 = (uint32_t)p1;
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

// Commit up to 7 accepted token IDs into the GPU presence bitmap (0 H2D DMA, 0 mutation on rejected drafts!)
extern "C" __global__ void presence_bitmap_set_tokens(
    uint32_t* __restrict__ bitmap,
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5, int32_t t6,
    int count
) {
    const int tid = threadIdx.x;
    if (tid >= count) return;
    int32_t toks[7] = { t0, t1, t2, t3, t4, t5, t6 };
    const int32_t t = toks[tid];
    if (t >= 0) {
        atomicOr(&bitmap[(uint32_t)t >> 5], 1u << ((uint32_t)t & 31u));
    }
}

// Chained Greedy Draft Argmax + Online Softmax p_max + On-Device Next-Step State Update:
//   - Computes exact argmax (identical tie-break to argmax_vocab_f32) AND exact p_max = softmax(logits)[argmax]
//     in a single pass over vocab logits.
//   - Writes drafted token to draft_out_tokens[draft_step], next_tok_dev[0], and advances mtp_kv_pos_dev!
extern "C" __global__ void argmax_vocab_draft_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ draft_out_tokens,
    float* __restrict__ draft_out_pmax,
    int32_t* __restrict__ next_tok_dev,
    int32_t* __restrict__ mtp_kv_pos_dev,
    int32_t* __restrict__ mtp_last_kv_pos_dev,
    int vocab,
    int draft_step
) {
    __shared__ float s_val[32];
    __shared__ float s_l[32];
    __shared__ int32_t s_idx[32];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float best_v = -1e30f;
    float l_sum = 0.0f;
    int32_t best_i = 0;

    for (int i = tid; i < vocab; i += 1024) {
        const float v = logits[i];
        if (v > best_v) {
            l_sum = (best_v > -1e29f) ? (l_sum * __expf(best_v - v) + 1.0f) : 1.0f;
            best_v = v;
            best_i = i;
        } else if (v > best_v - 20.0f) {
            l_sum += __expf(v - best_v);
        }
    }

    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        const float ov = __shfl_xor(best_v, s, 32);
        const float ol = __shfl_xor(l_sum, s, 32);
        const int32_t oi = __shfl_xor(best_i, s, 32);
        if (ov > best_v) {
            l_sum = ol + ((best_v > -1e29f) ? l_sum * __expf(best_v - ov) : 0.0f);
            best_v = ov;
            best_i = oi;
        } else if (ov == best_v) {
            l_sum += ol;
            if (oi < best_i) best_i = oi;
        } else if (ov > -1e29f) {
            l_sum += ol * __expf(ov - best_v);
        }
    }
    if (lane == 0) {
        s_val[wave] = best_v;
        s_l[wave] = l_sum;
        s_idx[wave] = best_i;
    }
    __syncthreads();

    if (wave == 0) {
        best_v = s_val[lane];
        l_sum = s_l[lane];
        best_i = s_idx[lane];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float ov = __shfl_xor(best_v, s, 32);
            const float ol = __shfl_xor(l_sum, s, 32);
            const int32_t oi = __shfl_xor(best_i, s, 32);
            if (ov > best_v) {
                l_sum = ol + ((best_v > -1e29f) ? l_sum * __expf(best_v - ov) : 0.0f);
                best_v = ov;
                best_i = oi;
            } else if (ov == best_v) {
                l_sum += ol;
                if (oi < best_i) best_i = oi;
            } else if (ov > -1e29f) {
                l_sum += ol * __expf(ov - best_v);
            }
        }
        if (lane == 0) {
            draft_out_tokens[draft_step] = best_i;
            draft_out_pmax[draft_step] = (l_sum > 0.0f) ? (1.0f / l_sum) : 1.0f;
            next_tok_dev[0] = best_i;
            const int32_t nxt = mtp_last_kv_pos_dev[0] + 1;
            mtp_kv_pos_dev[0] = nxt;
            mtp_last_kv_pos_dev[0] = nxt;
        }
    }
}

// Exact GPU Top-32 selection over vocab logits [M, vocab] -> sorted (out_vals, out_ids) [M, 32],
// with optional exact presence_penalty (committed bitmap + speculative round tokens, zero mutation!).
extern "C" __global__ void topk32_vocab_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int vocab,
    const uint32_t* __restrict__ presence_bitmap,
    const SamplingParamsDev* __restrict__ sp,
    const int32_t* __restrict__ spec_tokens,
    int spec_count_base
) {
    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    __shared__ float s_wv[16];
    __shared__ int32_t s_wi[16];
    __shared__ float s_best_v;
    __shared__ int32_t s_best_i;
    __shared__ int32_t s_overflow;
    __shared__ int32_t s_cnt;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x;
    const float* row = logits + (size_t)m * vocab;

    const float pen = (sp != nullptr) ? sp->presence_penalty : 0.0f;
    const bool has_pen = (pen != 0.0f);
    int n_spec = 0;
    int32_t st[8];
    if (has_pen && spec_count_base >= 0 && spec_tokens != nullptr) {
        n_spec = spec_count_base + m;
        if (n_spec > 8) n_spec = 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            st[s] = (s < n_spec) ? spec_tokens[s] : -1;
        }
    }

    auto read_logit = [&](int idx) -> float {
        float v = row[idx];
        if (has_pen) {
            bool seen = (presence_bitmap != nullptr) && (((presence_bitmap[(uint32_t)idx >> 5] >> ((uint32_t)idx & 31u)) & 1u) != 0u);
            if (!seen && n_spec > 0) {
                for (int s = 0; s < n_spec; ++s) {
                    if (st[s] == idx) { seen = true; break; }
                }
            }
            if (seen) v -= pen;
        }
        return v;
    };

    constexpr float NEG_INF = -3.4028234e38f;
    float v0 = NEG_INF, v1 = NEG_INF, v2 = NEG_INF, v3 = NEG_INF;
    int32_t i0 = vocab, i1 = vocab, i2 = vocab;

    for (int i = tid; i < vocab; i += 512) {
        const float v = read_logit(i);
        if (v > v0) {
            v3 = v2;
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = i;
        } else if (v > v1) {
            v3 = v2;
            v2 = v1; i2 = i1;
            v1 = v;  i1 = i;
        } else if (v > v2) {
            v3 = v2;
            v2 = v;  i2 = i;
        } else if (v > v3) {
            v3 = v;
        }
    }

    const int32_t init_i0 = i0;
    const int32_t init_i1 = i1;
    const int32_t init_i2 = i2;

    // Fast path: 32-step exact max extraction over the 512*3 = 1536 per-thread top-3 candidates
    for (int k = 0; k < 32; ++k) {
        float bv = v0;
        int32_t bi = i0;
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float ov = __shfl_xor(bv, s, 32);
            const int32_t oi = __shfl_xor(bi, s, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wave] = bv;
            s_wi[wave] = bi;
        }
        __syncthreads();

        if (wave == 0) {
            float wv = (lane < 16) ? s_wv[lane] : NEG_INF;
            int32_t wi = (lane < 16) ? s_wi[lane] : vocab;
            #pragma unroll
            for (int s = 8; s >= 1; s >>= 1) {
                const float ov = __shfl_xor(wv, s, 32);
                const int32_t oi = __shfl_xor(wi, s, 32);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_best_v = wv;
                s_best_i = wi;
                out_vals[(size_t)m * 32 + k] = wv;
                out_ids[(size_t)m * 32 + k] = wi;
            }
        }
        __syncthreads();

        if (i0 == s_best_i) {
            v0 = v1; i0 = i1;
            v1 = v2; i1 = i2;
            v2 = NEG_INF; i2 = vocab;
        }
    }

    const float lb = s_best_v;
    if (tid == 0) {
        s_overflow = 0;
        s_cnt = 32;
    }
    __syncthreads();

    if (v3 > lb) {
        atomicAdd(&s_overflow, 1);
    }
    __syncthreads();

    if (s_overflow == 0) {
        return;
    }

    // Rare exact fallback (~0.03% of rows where one thread holds >=4 of the true top-32):
    if (tid < 32) {
        s_v[tid] = out_vals[(size_t)m * 32 + tid];
        s_i[tid] = out_ids[(size_t)m * 32 + tid];
    }
    __syncthreads();

    for (int i = tid; i < vocab; i += 512) {
        const float v = read_logit(i);
        if (v > lb && i != init_i0 && i != init_i1 && i != init_i2) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < 1024) {
                s_v[pos] = v;
                s_i[pos] = i;
            }
        }
    }
    __syncthreads();

    const int n_cand = s_cnt;
    if (n_cand <= 1024) {
        float a_v = (tid < n_cand) ? s_v[tid] : NEG_INF;
        int32_t a_i = (tid < n_cand) ? s_i[tid] : vocab;
        float b_v = (tid + 512 < n_cand) ? s_v[tid + 512] : NEG_INF;
        int32_t b_i = (tid + 512 < n_cand) ? s_i[tid + 512] : vocab;

        for (int k = 0; k < 32; ++k) {
            float bv = a_v;
            int32_t bi = a_i;
            if (b_v > bv || (b_v == bv && b_i < bi)) {
                bv = b_v;
                bi = b_i;
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                const float ov = __shfl_xor(bv, s, 32);
                const int32_t oi = __shfl_xor(bi, s, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_wv[wave] = bv;
                s_wi[wave] = bi;
            }
            __syncthreads();

            if (wave == 0) {
                float wv = (lane < 16) ? s_wv[lane] : NEG_INF;
                int32_t wi = (lane < 16) ? s_wi[lane] : vocab;
                #pragma unroll
                for (int s = 8; s >= 1; s >>= 1) {
                    const float ov = __shfl_xor(wv, s, 32);
                    const int32_t oi = __shfl_xor(wi, s, 32);
                    if (ov > wv || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if (lane == 0) {
                    s_best_v = wv;
                    s_best_i = wi;
                    out_vals[(size_t)m * 32 + k] = wv;
                    out_ids[(size_t)m * 32 + k] = wi;
                }
            }
            __syncthreads();

            if (a_i == s_best_i) { a_v = NEG_INF; a_i = vocab; }
            if (b_i == s_best_i) { b_v = NEG_INF; b_i = vocab; }
        }
        return;
    }

    // Adversarial ultra-rare fallback (>992 elements strictly > lb): exact 32-pass scan
    for (int k = 0; k < 32; ++k) {
        float bv = NEG_INF;
        int32_t bi = vocab;
        for (int i = tid; i < vocab; i += 512) {
            const float v = read_logit(i);
            if (v > bv || (v == bv && i < bi)) {
                bool taken = false;
                for (int p = 0; p < k; ++p) {
                    if (s_i[p] == i) { taken = true; break; }
                }
                if (!taken) {
                    bv = v;
                    bi = i;
                }
            }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float ov = __shfl_xor(bv, s, 32);
            const int32_t oi = __shfl_xor(bi, s, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wave] = bv;
            s_wi[wave] = bi;
        }
        __syncthreads();

        if (wave == 0) {
            float wv = (lane < 16) ? s_wv[lane] : NEG_INF;
            int32_t wi = (lane < 16) ? s_wi[lane] : vocab;
            #pragma unroll
            for (int s = 8; s >= 1; s >>= 1) {
                const float ov = __shfl_xor(wv, s, 32);
                const int32_t oi = __shfl_xor(wi, s, 32);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                s_i[k] = wi;
                out_vals[(size_t)m * 32 + k] = wv;
                out_ids[(size_t)m * 32 + k] = wi;
            }
        }
        __syncthreads();
    }
}

// 1-Wave32 GPU Stochastic Top-K Sampler (Philox4x32-10) for Chained MTP Draft HIP Graphs:
//   - Applies exact temperature softmax, min_p, top_p nucleus truncation, and renormalization on-device.
//   - Records exact normalized q(x) (ids + probs + len), p_max, q(chosen), sampled token, updates
//     spec_tokens[draft_step] for exact next-step presence_penalty, writes next_tok_dev[0], and
//     increments mtp_kv_pos_dev & mtp_last_kv_pos_dev in ~2 us with 0 spills!
extern "C" __global__ void topk32_sample_draft_step_f32(
    const float* __restrict__ topk_vals,
    const int32_t* __restrict__ topk_ids,
    const SamplingParamsDev* __restrict__ sp,
    int32_t* __restrict__ draft_out_tokens,
    float* __restrict__ draft_out_pmax,
    float* __restrict__ draft_out_qchosen,
    float* __restrict__ draft_q_probs,
    int32_t* __restrict__ draft_q_ids,
    int32_t* __restrict__ draft_q_len,
    int32_t* __restrict__ spec_tokens,
    int32_t* __restrict__ next_tok_dev,
    int32_t* __restrict__ mtp_kv_pos_dev,
    int32_t* __restrict__ mtp_last_kv_pos_dev,
    int draft_step
) {
    const int lane = threadIdx.x; // 0..31
    const int top_k = (sp->top_k >= 1 && sp->top_k <= 32) ? sp->top_k : 32;
    const float inv_t = sp->inv_temp;
    const float min_p = sp->min_p;
    const float top_p = sp->top_p;

    const float val = topk_vals[lane];
    const int32_t id = topk_ids[lane];
    const float max_l = __shfl(val, 0, 32);

    float p = (lane < top_k) ? expf((val - max_l) * inv_t) : 0.0f;
    float sum = wave32_sum(p);
    if (sum > 0.0f) p /= sum;

    // min_p filter
    if (min_p > 0.0f) {
        const float thresh = __shfl(p, 0, 32) * min_p;
        if (p < thresh) p = 0.0f;
    }

    // top_p nucleus filter (exact inclusive prefix sum matching CPU Sampler::filtered_probs_from_topk)
    float cum = p;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float prev = __shfl_up(cum, s, 32);
        if (lane >= s) cum += prev;
    }
    const float prev_cum = (lane > 0) ? __shfl_up(cum, 1, 32) : 0.0f;
    if (top_p < 1.0f && lane > 0 && prev_cum >= top_p) {
        p = 0.0f;
    }

    // Renormalize filtered q(x)
    const float norm = wave32_sum(p);
    if (norm > 0.0f) {
        p /= norm;
    } else {
        p = (lane == 0) ? 1.0f : 0.0f;
    }

    const int q_base = draft_step * 32;
    draft_q_probs[q_base + lane] = p;
    draft_q_ids[q_base + lane] = id;

    // Lane 0 draws Philox4x32-10 and picks the token + records exact count and confidences
    __shared__ float s_p[32];
    __shared__ int32_t s_id[32];
    s_p[lane] = p;
    s_id[lane] = id;
    __syncthreads();

    if (lane == 0) {
        int k_keep = 0;
        for (int j = 0; j < top_k; ++j) {
            if (s_p[j] > 0.0f) k_keep = j + 1;
        }
        if (k_keep < 1) k_keep = 1;

        float r = philox4x32_10_f32(sp->seed_lo, sp->seed_hi, sp->counter_base, (uint32_t)draft_step);
        int32_t chosen_tok = s_id[0];
        float chosen_p = s_p[0];
        for (int j = 0; j < k_keep; ++j) {
            r -= s_p[j];
            if (r <= 0.0f) {
                chosen_tok = s_id[j];
                chosen_p = s_p[j];
                break;
            }
        }

        draft_out_tokens[draft_step] = chosen_tok;
        draft_out_pmax[draft_step] = s_p[0];
        draft_out_qchosen[draft_step] = chosen_p;
        draft_q_len[draft_step] = k_keep;
        spec_tokens[draft_step] = chosen_tok;
        next_tok_dev[0] = chosen_tok;
        const int32_t nxt = mtp_last_kv_pos_dev[0] + 1;
        mtp_kv_pos_dev[0] = nxt;
        mtp_last_kv_pos_dev[0] = nxt;
    }
}

// ============================================================================
// 15. Vision Encoder (mmproj-BF16): Coalesced LDS-staged 64x64 WMMA BF16 GEMM!
// ============================================================================
extern "C" __global__ void bf16_gemm_wmma(
    const uint16_t* __restrict__ W_bf16, // [N, K]
    const float* __restrict__ X_f32,     // [M, K]
    const float* __restrict__ bias,      // [N] or nullptr
    const float* __restrict__ residual,  // [M, N] or nullptr
    float* __restrict__ out,             // [M, N]
    int K,
    int N,
    int M,
    int apply_gelu
) {
    // 64x32 tile in K=32 chunks: A[64][32] bf16 (4 KB) + B[64][32] bf16 (4 KB) = 8 KB LDS!
    __shared__ uint16_t s_a[64][32];
    __shared__ uint16_t s_b[64][32];

    const int tid = threadIdx.x; // 0..127
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;

    const int wg_m0 = blockIdx.y * 64;
    const int wg_n0 = blockIdx.x * 64;
    const int l16 = lane & 15;
    const int lhi = lane >> 4;

    f32x8_t c00 = {}, c01 = {}, c10 = {}, c11 = {};

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int k_rem = K - k0;

        // Coalesced load of B[64][32] bf16: 64 rows x 4 uint4s = 256 uint4s -> 2 per thread!
        {
            const int col_u4 = tid & 3;   // 0..3 -> 8 bf16s each = 32 bf16s
            const int row_base = tid >> 2; // 0..31
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int r = row_base + iter * 32;
                const int g_n = wg_n0 + r;
                uint4 v = (g_n < N && col_u4 * 8 < k_rem)
                    ? reinterpret_cast<const uint4*>(W_bf16 + (size_t)g_n * K + k0)[col_u4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_b[r][0])[col_u4] = v;
            }
        }

        // Coalesced load of A[64][32] f32 -> bf16: 64 rows x 8 float4s = 512 float4s -> 4 per thread!
        {
            const int col_f4 = tid & 7;    // 0..7 -> 4 floats each = 32 floats
            const int row_base = tid >> 3; // 0..15
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int r = row_base + iter * 16;
                const int g_m = wg_m0 + r;
                float4 fv = (g_m < M && col_f4 * 4 < k_rem)
                    ? reinterpret_cast<const float4*>(X_f32 + (size_t)g_m * K + k0)[col_f4]
                    : make_float4(0, 0, 0, 0);
                s_a[r][col_f4 * 4 + 0] = f32_to_bf16_rne(fv.x);
                s_a[r][col_f4 * 4 + 1] = f32_to_bf16_rne(fv.y);
                s_a[r][col_f4 * 4 + 2] = f32_to_bf16_rne(fv.z);
                s_a[r][col_f4 * 4 + 3] = f32_to_bf16_rne(fv.w);
            }
        }

        __syncthreads();

        const int rm0 = wave_m * 32 + l16;
        const int rm1 = rm0 + 16;
        const int cn0 = wave_n * 32 + l16;
        const int cn1 = cn0 + 16;

        // 2 WMMA K-steps of 16 (or 1 if k_rem == 16)
        const int n_steps = (k_rem >= 32) ? 2 : 1;
        for (int ks = 0; ks < n_steps; ++ks) {
            const int kk = ks * 16;
            bf16x16_t a0 = load_bf16x16(&s_a[rm0][kk]);
            bf16x16_t a1 = load_bf16x16(&s_a[rm1][kk]);
            bf16x16_t b0 = load_bf16x16(&s_b[cn0][kk]);
            bf16x16_t b1 = load_bf16x16(&s_b[cn1][kk]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b1, c01);
            c10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b0, c10);
            c11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, c11);
        }

        __syncthreads();
    }

    const int n_col0 = wg_n0 + wave_n * 32 + l16;
    const int n_col1 = n_col0 + 16;
    const int m_base0 = wg_m0 + wave_m * 32 + lhi;
    const int m_base1 = m_base0 + 16;

    if (n_col0 < N) {
        const float bv = (bias != nullptr) ? bias[n_col0] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr0 = m_base0 + i * 2;
            if (mr0 < M) {
                size_t idx = (size_t)mr0 * N + n_col0;
                float val = c00[i] + bv;
                if (apply_gelu) val = gelu_f32(val);
                if (residual != nullptr) val += residual[idx];
                out[idx] = val;
            }
            int mr1 = m_base1 + i * 2;
            if (mr1 < M) {
                size_t idx = (size_t)mr1 * N + n_col0;
                float val = c10[i] + bv;
                if (apply_gelu) val = gelu_f32(val);
                if (residual != nullptr) val += residual[idx];
                out[idx] = val;
            }
        }
    }
    if (n_col1 < N) {
        const float bv = (bias != nullptr) ? bias[n_col1] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mr0 = m_base0 + i * 2;
            if (mr0 < M) {
                size_t idx = (size_t)mr0 * N + n_col1;
                float val = c01[i] + bv;
                if (apply_gelu) val = gelu_f32(val);
                if (residual != nullptr) val += residual[idx];
                out[idx] = val;
            }
            int mr1 = m_base1 + i * 2;
            if (mr1 < M) {
                size_t idx = (size_t)mr1 * N + n_col1;
                float val = c11[i] + bv;
                if (apply_gelu) val = gelu_f32(val);
                if (residual != nullptr) val += residual[idx];
                out[idx] = val;
            }
        }
    }
}

extern "C" __global__ void vit_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int dim,
    float eps
) {
    __shared__ float s_mean[8];
    __shared__ float s_var[8];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x;

    const float* xm = x + (size_t)m * dim;
    float* om = out + (size_t)m * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += xm[i];
    sum = wave32_sum(sum);
    if (lane == 0) s_mean[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_mean[w];
        s_mean[0] = tot / (float)dim;
    }
    __syncthreads();
    const float mean = s_mean[0];

    float var = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float d = xm[i] - mean;
        var += d * d;
    }
    var = wave32_sum(var);
    if (lane == 0) s_var[wave] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_var[w];
        s_var[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv_std = s_var[0];

    for (int i = tid; i < dim; i += 256) {
        om[i] = (xm[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

extern "C" __global__ void vit_rope_2d_qkv(
    float* __restrict__ qkv,
    const int32_t* __restrict__ pos_yx
) {
    const int d = threadIdx.x;
    const int blk = blockIdx.x;
    const int p_idx = blockIdx.y;

    const bool is_k = (blk >= 16);
    const int h = is_k ? (blk - 16) : blk;
    float* head = qkv + (size_t)p_idx * 3456 + (is_k ? 1152 : 0) + h * 72;

    const int y = pos_yx[p_idx * 2 + 0];
    const int x = pos_yx[p_idx * 2 + 1];

    const int sector = (d < 18) ? d : (d - 18);
    const int coord = (d < 18) ? y : x;
    const float freq = powf(10000.0f, -(float)sector * (1.0f / 18.0f));
    const float angle = (float)coord * freq;
    float s, c;
    __sincosf(angle, &s, &c);

    const float x0 = head[d];
    const float x1 = head[d + 36];
    head[d]      = x0 * c - x1 * s;
    head[d + 36] = x0 * s + x1 * c;
}

extern "C" __global__ void vit_attention_f32(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int n_pos
) {
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][72];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int q_pos = blockIdx.y;

    const float scale = 0.11785113019775793f;
    const float* q_row = qkv + (size_t)q_pos * 3456 + h * 72;

    const float q0 = q_row[lane];
    const float q1 = q_row[lane + 32];
    const float q2 = (lane < 8) ? q_row[lane + 64] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (int t = wave; t < n_pos; t += 4) {
        const float* k_row = qkv + (size_t)t * 3456 + 1152 + h * 72;
        float dot = q0 * k_row[lane] + q1 * k_row[lane + 32];
        if (lane < 8) dot += q2 * k_row[lane + 64];
        float score = wave32_sum(dot) * scale;

        float new_m = fmaxf(m_max, score);
        float alpha = __expf(m_max - new_m);
        float p = __expf(score - new_m);
        l_sum = l_sum * alpha + p;
        m_max = new_m;

        const float* v_row = qkv + (size_t)t * 3456 + 2304 + h * 72;
        o0 = o0 * alpha + p * v_row[lane];
        o1 = o1 * alpha + p * v_row[lane + 32];
        if (lane < 8) o2 = o2 * alpha + p * v_row[lane + 64];
    }

    if (lane == 0) {
        smem_m[wave] = m_max;
        smem_l[wave] = l_sum;
    }
    smem_o[wave][lane] = o0;
    smem_o[wave][lane + 32] = o1;
    if (lane < 8) smem_o[wave][lane + 64] = o2;
    __syncthreads();

    if (tid < 72) {
        float gm = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float tl = 0.0f, to = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (smem_l[w] > 0.0f) {
                float sw = __expf(smem_m[w] - gm);
                tl += smem_l[w] * sw;
                to += smem_o[w][tid] * sw;
            }
        }
        out[(size_t)q_pos * 1152 + h * 72 + tid] = to / tl;
    }
}
