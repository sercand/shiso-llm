/* The `nemochonk` CUDA kernel module (compute_80+, verified on GB10 sm_121).
 *
 * Original kernels matching the NemoChonk-Nano-95B-A7B-Preview checkpoint
 * tensor layouts and math:
 * - 3-stream wide residuals (embed init, fused read+RMSNorm, write with
 *   retention/discount and optional extra addend)
 * - Vectorized BF16 linear projections (128-bit weight loads) and f32->bf16 cast
 * - Standalone RMSNorm, LayerNorm (with bias), and clamped squared-ReLU
 * - Gated DeltaProduct (width-4 causal conv1d+SiLU, multi-Householder
 *   delta-rule recurrence in f32 registers, gated grouped RMSNorm with
 *   norm_before_gate=false)
 * - DSA FP8 indexer (UE8M0 Q/K quantization, ReLU weighted scoring,
 *   deterministic 4-pass radix top-k)
 * - 528-byte FP8 Sparse MQA KV cache and online-softmax attention
 * - Score-biased normalized-sigmoid MoE routing and native packed MXFP4
 *   (E2M1 nibbles + linear UE8M0 scales) routed experts (direct + grouped)
 */

#include <math.h>
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef uint16_t u16;
typedef uint8_t u8;

#define NC_BLOCK 256u
#define NC_MV_WARPS 4u
#define NC_MV_THREADS (32u * NC_MV_WARPS)
#define NC_MAX_STREAMS 8u
#define NC_MAX_CONV_K 8u
#define NC_MAX_HOUSEHOLDER 8u
#define NC_MAX_IDX_HEADS 16u
#define NC_MAX_EXPERTS 1024u
#define NC_MAX_TOPK 32u
#define NC_MOE_GROUP_ROWS 8u
#define NC_FP8_KV_ROW_BYTES 528u

// ---- scalar & warp helpers -------------------------------------------------

__device__ __forceinline__ float nc_bf16_to_f32(u16 bits) {
    return __uint_as_float(u32(bits) << 16u);
}

__device__ __forceinline__ u16 nc_f32_to_bf16(float x) {
    u32 bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return u16((bits >> 16u) | 0x0040u);
    }
    u32 lsb = (bits >> 16u) & 1u;
    u32 rounded = bits + (0x7FFFu + lsb);
    return u16(rounded >> 16u);
}

__device__ __forceinline__ float nc_e4m3_to_f32(u32 b) {
    // Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 without SFU exp2f().
    const u32 sign = (b & 0x80u) << 24u;
    const u32 e = (b >> 3u) & 0xFu;
    const u32 m = b & 7u;
    if (e == 0u) {
        return __uint_as_float(sign | __float_as_uint(float(m) * 0.001953125f));
    }
    if (e == 15u && m == 7u) {
        return (b & 0x80u) ? -0.0f : 0.0f;
    }
    return __uint_as_float(sign | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ u8 nc_f32_to_e4m3(float x) {
    u32 bits = __float_as_uint(x);
    u32 sign = (bits >> 24u) & 0x80u;
    float ax = fabsf(x);
    if (!(ax > 0.0f)) {
        return u8(sign);
    }
    if (ax > 448.0f) {
        ax = 448.0f;
    }
    u32 abits = __float_as_uint(ax);
    int exp_f32 = int((abits >> 23u) & 0xFFu) - 127;
    u32 mant_f32 = abits & 0x7FFFFFu;
    if (exp_f32 < -6) {
        int m = __float2int_rn(ax * 512.0f);
        if (m <= 0) {
            return u8(sign);
        }
        if (m >= 8) {
            return u8(sign | 0x08u);
        }
        return u8(sign | u32(m));
    }
    int e4 = exp_f32 + 7;
    u32 lsb = (mant_f32 >> 20u) & 1u;
    u32 rounded = mant_f32 + (0x7FFFFu + lsb);
    u32 m3 = rounded >> 20u;
    if (m3 == 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        e4 = 15;
        m3 = 6u;
    }
    return u8(sign | (u32(e4) << 3u) | m3);
}

__device__ __forceinline__ float2 nc_e4m3x2_to_f2(u16 packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(nc_e4m3_to_f32(u32(packed) & 0xFFu), nc_e4m3_to_f32(u32(packed) >> 8u));
#endif
}

__device__ __forceinline__ uint4 nc_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32 nc_ld_cs_u32(const u32* ptr) {
    u32 v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ u8 nc_ld_cs_u8(const u8* ptr) {
    u32 v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return u8(v);
}

__device__ __forceinline__ float4 nc_ld_ca_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float nc_ue8m0_to_f32(u32 b) {
    if (b == 255u) {
        return 0.0f;
    }
    if (b == 0u) {
        return __uint_as_float(0x00400000u); // 2^-127
    }
    return __uint_as_float(b << 23u);
}

__device__ __forceinline__ float nc_pow2_ceil_scale(float amax, float amax_floor) {
    float m = fmaxf(amax, amax_floor);
    float raw = m * (1.0f / 448.0f);
    if (!(raw > 0.0f)) {
        return 0.0f;
    }
    u32 bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float nc_e2m1_to_f32(u32 nib) {
    const u32 sign = (nib & 8u) << 28u;
    const u32 mag = nib & 7u;
    const u32 bits = (mag >= 2u) ? ((mag + 252u) << 22u) : (mag * 0x3F000000u);
    return __uint_as_float(sign | bits);
}

// Decodes 2 packed E2M1 nibbles in the low byte of `byte_lo` into exact `__half2`.
// Uses single-cycle hardware `cvt.rn.f16x2.e2m1x2` on Blackwell (`sm_120a`/`sm_121a`/`sm_100a`)
// and branchless exact ALU decode on older architectures.
__device__ __forceinline__ __half2 nc_e2m1x2_to_h2(u32 byte_lo) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
    u32 h2;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.u8.u32 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n" : "=r"(h2) : "r"(byte_lo));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    return __floats2half2_rn(nc_e2m1_to_f32(byte_lo & 0xFu), nc_e2m1_to_f32((byte_lo >> 4u) & 0xFu));
#endif
}

__device__ __forceinline__ float nc_fp16_to_f32(u16 h) {
    const u32 sign = u32(h & 0x8000u) << 16u;
    const u32 exp = (u32(h) >> 10u) & 0x1Fu;
    const u32 mant = u32(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        return __uint_as_float(sign | __float_as_uint(float(mant) * 5.960464477539063e-8f));
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7F800000u | (mant << 13u));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ u16 nc_f32_to_fp16(float x) {
    const u32 b = __float_as_uint(x);
    const u16 sign = u16((b >> 16u) & 0x8000u);
    const int exp = int((b >> 23u) & 0xFFu) - 127 + 15;
    u32 mant = b & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x800000u;
        const u32 shift = u32(14 - exp);
        const u32 half = 1u << (shift - 1u);
        const u32 sticky = (mant & (half - 1u)) | ((mant >> shift) & 1u);
        u32 m16 = mant >> shift;
        if ((mant & half) && sticky) {
            m16 += 1u;
        }
        return u16(sign | m16);
    }
    if (exp >= 31) {
        return u16(sign | 0x7BFFu);
    }
    const u32 lsb = (mant >> 13u) & 1u;
    const u32 rounded = mant + (0xFFFu + lsb);
    u32 m16 = rounded >> 13u;
    int e16 = exp;
    if (m16 == 0x400u) {
        m16 = 0u;
        e16 += 1;
        if (e16 >= 31) {
            return u16(sign | 0x7BFFu);
        }
    }
    return u16(sign | (u32(e16) << 10u) | m16);
}

__device__ __forceinline__ void nc_ld_stream_u32x8(
    const u32* ptr,
    u32& r0, u32& r1, u32& r2, u32& r3,
    u32& r4, u32& r5, u32& r6, u32& r7
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "l"(ptr)
    );
#else
    const uint4 a = __ldcs(reinterpret_cast<const uint4*>(ptr));
    const uint4 b = __ldcs(reinterpret_cast<const uint4*>(ptr + 4));
    r0 = a.x; r1 = a.y; r2 = a.z; r3 = a.w;
    r4 = b.x; r5 = b.y; r6 = b.z; r7 = b.w;
#endif
}

__device__ __forceinline__ float nc_dot8_e2m1_f32(
    u32 packed32,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    float s = nc_e2m1_to_f32(packed32) * x0;
    s = fmaf(nc_e2m1_to_f32(packed32 >> 4u), x1, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 8u), x2, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 12u), x3, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 16u), x4, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 20u), x5, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 24u), x6, s);
    s = fmaf(nc_e2m1_to_f32(packed32 >> 28u), x7, s);
    return s;
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float nc_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float r = fmaxf(0.0f, c);
    return r * r;
}

__device__ __forceinline__ u32 nc_f32_to_ord(float v) {
    if (isnan(v)) {
        return 0u;
    }
    if (v == 0.0f) {
        return 0x80000000u;
    }
    u32 bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float nc_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float nc_warp_sum_all(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float nc_warp_max_all(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// ---- argument blocks -------------------------------------------------------

struct nc_args_embed_wide {
    u32 rows;
    u32 hidden;
    u32 num_streams;
};
static_assert(sizeof(nc_args_embed_wide) == 12, "nc_args_embed_wide layout");

struct nc_args_wide_read {
    u32 rows;
    u32 hidden;
    u32 num_streams;
    float eps;
};
static_assert(sizeof(nc_args_wide_read) == 16, "nc_args_wide_read layout");

struct nc_args_wide_write {
    u32 rows;
    u32 hidden;
    u32 num_streams;
    u32 has_extra;
    float max_forget;
};
static_assert(sizeof(nc_args_wide_write) == 20, "nc_args_wide_write layout");

struct nc_args_norm {
    u32 rows;
    u32 dim;
    float eps;
};
static_assert(sizeof(nc_args_norm) == 12, "nc_args_norm layout");

struct nc_args_count {
    u32 count;
};
static_assert(sizeof(nc_args_count) == 4, "nc_args_count layout");

struct nc_args_linear {
    u32 rows;
    u32 in_dim;
    u32 out_dim;
};
static_assert(sizeof(nc_args_linear) == 12, "nc_args_linear layout");

struct nc_args_clamped_relu2 {
    u32 count;
    float clamp_scale;
};
static_assert(sizeof(nc_args_clamped_relu2) == 8, "nc_args_clamped_relu2 layout");

struct nc_args_gdp_conv {
    u32 rows;
    u32 channels;
    u32 kernel_size;
};
static_assert(sizeof(nc_args_gdp_conv) == 12, "nc_args_gdp_conv layout");

struct nc_args_gdp_recurrence {
    u32 rows;
    u32 n_heads;
    u32 qk_dim;
    u32 v_dim;
    u32 num_householder;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_recurrence) == 28, "nc_args_gdp_recurrence layout");

struct nc_args_gated_norm {
    u32 rows;
    u32 n_heads;
    u32 v_dim;
    float eps;
};
static_assert(sizeof(nc_args_gated_norm) == 16, "nc_args_gated_norm layout");

struct nc_args_idx_q_quant {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    float weights_scale;
    float amax_floor;
};
static_assert(sizeof(nc_args_idx_q_quant) == 20, "nc_args_idx_q_quant layout");

struct nc_args_idx_k_cache {
    u32 rows;
    u32 head_dim;
    u32 pos0;
    u32 kv_cap;
    float eps;
    float amax_floor;
};
static_assert(sizeof(nc_args_idx_k_cache) == 24, "nc_args_idx_k_cache layout");

struct nc_args_idx_scores {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 pos0;
    u32 score_stride;
};
static_assert(sizeof(nc_args_idx_scores) == 20, "nc_args_idx_scores layout");

struct nc_args_idx_topk {
    u32 rows;
    u32 pos0;
    u32 score_stride;
    u32 topk;
};
static_assert(sizeof(nc_args_idx_topk) == 16, "nc_args_idx_topk layout");

struct nc_args_mqa_kv_write {
    u32 rows;
    u32 head_dim;
    u32 pos0;
    u32 kv_cap;
    float amax_floor;
};
static_assert(sizeof(nc_args_mqa_kv_write) == 20, "nc_args_mqa_kv_write layout");

struct nc_args_mqa_attn {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 pos0;
    u32 topk;
    float scale;
};
static_assert(sizeof(nc_args_mqa_attn) == 24, "nc_args_mqa_attn layout");

struct nc_args_moe_route {
    u32 rows;
    u32 n_experts;
    u32 top_k;
    float routed_scale;
};
static_assert(sizeof(nc_args_moe_route) == 16, "nc_args_moe_route layout");

struct nc_args_moe_plan {
    u32 rows;
    u32 top_k;
    u32 n_experts;
    u32 max_items;
};
static_assert(sizeof(nc_args_moe_plan) == 16, "nc_args_moe_plan layout");

struct nc_moe_work_item {
    u32 expert;
    u32 start;
    u32 count;
    u32 pad;
};
static_assert(sizeof(nc_moe_work_item) == 16, "nc_moe_work_item layout");

struct nc_args_moe_w1 {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 out_dim;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1) == 20, "nc_args_moe_w1 layout");

struct nc_args_moe_w2 {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 out_dim;
};
static_assert(sizeof(nc_args_moe_w2) == 16, "nc_args_moe_w2 layout");

struct nc_args_argmax {
    u32 rows;
    u32 vocab;
};
static_assert(sizeof(nc_args_argmax) == 8, "nc_args_argmax layout");

struct nc_args_embed_f32 {
    u32 rows;
    u32 hidden;
};
static_assert(sizeof(nc_args_embed_f32) == 8, "nc_args_embed_f32 layout");

struct nc_args_suppress {
    u32 rows;
    u32 vocab;
    u32 n_suppressed;
};
static_assert(sizeof(nc_args_suppress) == 12, "nc_args_suppress layout");

struct nc_args_mqa_attn_splitk {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 pos0;
    u32 topk;
    u32 splits;
    float scale;
};
static_assert(sizeof(nc_args_mqa_attn_splitk) == 28, "nc_args_mqa_attn_splitk layout");

struct nc_args_mqa_splitk_reduce {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 splits;
};
static_assert(sizeof(nc_args_mqa_splitk_reduce) == 16, "nc_args_mqa_splitk_reduce layout");

struct nc_args_idx_topk_mb {
    u32 rows;
    u32 pos0;
    u32 score_stride;
    u32 topk;
    u32 stage;
};
static_assert(sizeof(nc_args_idx_topk_mb) == 20, "nc_args_idx_topk_mb layout");

struct nc_args_vit_rope2d {
    u32 grid_h;
    u32 grid_w;
    u32 n_heads;
    u32 head_dim;
    float theta;
};
static_assert(sizeof(nc_args_vit_rope2d) == 20, "nc_args_vit_rope2d layout");

struct nc_args_vit_attn {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    float scale;
};
static_assert(sizeof(nc_args_vit_attn) == 16, "nc_args_vit_attn layout");

struct nc_args_vit_merge {
    u32 grid_h;
    u32 grid_w;
    u32 dim;
    u32 merge;
};
static_assert(sizeof(nc_args_vit_merge) == 16, "nc_args_vit_merge layout");

struct nc_args_vit_gelu {
    u32 count;
    u32 tanh_approx;
};
static_assert(sizeof(nc_args_vit_gelu) == 8, "nc_args_vit_gelu layout");

// ---- 1. embedding & wide residual streams ----------------------------------

extern "C" __global__ void kernel_nemochonk_embed_wide_bf16(
    nc_args_embed_wide args,
    const u32* __restrict__ tokens,
    const u16* __restrict__ embed,
    float* __restrict__ streams
) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const u64 tok = u64(tokens[row]);
    const float val = nc_bf16_to_f32(embed[tok * u64(args.hidden) + d]);
    const u64 row_base = u64(row) * u64(args.num_streams) * u64(args.hidden);
    for (u32 s = 0u; s < args.num_streams; ++s) {
        streams[row_base + u64(s) * u64(args.hidden) + d] = val;
    }
}

extern "C" __global__ void kernel_nemochonk_wide_read_rmsnorm_bf16(
    nc_args_wide_read args,
    const float* __restrict__ streams,
    const u16* __restrict__ read_logit,
    const u16* __restrict__ norm_w,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_factors[NC_MAX_STREAMS];
    __shared__ float s_partial[8];
    if (tid < args.num_streams && tid < NC_MAX_STREAMS) {
        s_factors[tid] = nc_sigmoid(nc_bf16_to_f32(read_logit[tid]));
    }
    __syncthreads();

    const u64 row_base = u64(row) * u64(args.num_streams) * u64(args.hidden);
    float ss = 0.0f;
    if (args.num_streams == 3u && (args.hidden & 3u) == 0u
        && ((reinterpret_cast<uintptr_t>(streams + row_base) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out + u64(row) * u64(args.hidden)) & 15u) == 0u)) {
        const u32 h4 = args.hidden >> 2u;
        const float f0 = s_factors[0];
        const float f1 = s_factors[1];
        const float f2 = s_factors[2];
        const float4* __restrict__ st0 = reinterpret_cast<const float4*>(streams + row_base);
        const float4* __restrict__ st1 = st0 + h4;
        const float4* __restrict__ st2 = st1 + h4;
        for (u32 i = tid; i < h4; i += blockDim.x) {
            const float4 a = st0[i];
            const float4 b = st1[i];
            const float4 c = st2[i];
            const float m0 = fmaf(f2, c.x, fmaf(f1, b.x, f0 * a.x));
            const float m1 = fmaf(f2, c.y, fmaf(f1, b.y, f0 * a.y));
            const float m2 = fmaf(f2, c.z, fmaf(f1, b.z, f0 * a.z));
            const float m3 = fmaf(f2, c.w, fmaf(f1, b.w, f0 * a.w));
            ss = fmaf(m0, m0, ss);
            ss = fmaf(m1, m1, ss);
            ss = fmaf(m2, m2, ss);
            ss = fmaf(m3, m3, ss);
        }
        ss = nc_warp_sum(ss);
        if (lane == 0u) {
            s_partial[warp] = ss;
        }
        __syncthreads();
        if (warp == 0u) {
            float sum = (lane < (blockDim.x >> 5u)) ? s_partial[lane] : 0.0f;
            sum = nc_warp_sum(sum);
            if (lane == 0u) {
                s_partial[0] = rsqrtf(sum / float(args.hidden) + args.eps);
            }
        }
        __syncthreads();
        const float inv_rms = s_partial[0];
        const uint2* __restrict__ nw4 = reinterpret_cast<const uint2*>(norm_w);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(out + u64(row) * u64(args.hidden));
        for (u32 i = tid; i < h4; i += blockDim.x) {
            const float4 a = st0[i];
            const float4 b = st1[i];
            const float4 c = st2[i];
            const uint2 wb = nw4[i];
            float4 o;
            o.x = fmaf(f2, c.x, fmaf(f1, b.x, f0 * a.x)) * inv_rms * nc_bf16_to_f32(u16(wb.x & 0xFFFFu));
            o.y = fmaf(f2, c.y, fmaf(f1, b.y, f0 * a.y)) * inv_rms * nc_bf16_to_f32(u16(wb.x >> 16u));
            o.z = fmaf(f2, c.z, fmaf(f1, b.z, f0 * a.z)) * inv_rms * nc_bf16_to_f32(u16(wb.y & 0xFFFFu));
            o.w = fmaf(f2, c.w, fmaf(f1, b.w, f0 * a.w)) * inv_rms * nc_bf16_to_f32(u16(wb.y >> 16u));
            dst4[i] = o;
        }
        return;
    }

    for (u32 d = tid; d < args.hidden; d += blockDim.x) {
        float mix = 0.0f;
        for (u32 s = 0u; s < args.num_streams; ++s) {
            mix = fmaf(s_factors[s], streams[row_base + u64(s) * u64(args.hidden) + d], mix);
        }
        ss = fmaf(mix, mix, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_partial[warp] = ss;
    }
    __syncthreads();

    if (warp == 0u) {
        float sum = (lane < (blockDim.x >> 5u)) ? s_partial[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) {
            s_partial[0] = rsqrtf(sum / float(args.hidden) + args.eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_partial[0];

    float* __restrict__ dst = out + u64(row) * u64(args.hidden);
    for (u32 d = tid; d < args.hidden; d += blockDim.x) {
        float mix = 0.0f;
        for (u32 s = 0u; s < args.num_streams; ++s) {
            mix = fmaf(s_factors[s], streams[row_base + u64(s) * u64(args.hidden) + d], mix);
        }
        dst[d] = mix * inv_rms * nc_bf16_to_f32(norm_w[d]);
    }
}

extern "C" __global__ void kernel_nemochonk_wide_write_f32(
    nc_args_wide_write args,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    __shared__ float s_ws[NC_MAX_STREAMS];
    __shared__ float s_rs[NC_MAX_STREAMS];
    if (threadIdx.x < args.num_streams && threadIdx.x < NC_MAX_STREAMS) {
        s_ws[threadIdx.x] = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[threadIdx.x]));
        s_rs[threadIdx.x] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[threadIdx.x]));
    }
    __syncthreads();

    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const u64 idx = u64(row) * u64(args.hidden) + d;
    float u = update[idx];
    if (args.has_extra != 0u) {
        u += extra_update[idx];
    }
    const u64 row_base = u64(row) * u64(args.num_streams) * u64(args.hidden);
    for (u32 s = 0u; s < args.num_streams; ++s) {
        const float w_s = (s < NC_MAX_STREAMS) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[s])));
        const float r_s = (s < NC_MAX_STREAMS) ? s_rs[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[s])));
        float* ptr = streams + row_base + u64(s) * u64(args.hidden) + d;
        *ptr = fmaf(u, w_s, (*ptr) * r_s);
    }
}

// ---- 2. standalone norms, casts, activations -------------------------------

extern "C" __global__ void kernel_nemochonk_rmsnorm_bf16(
    nc_args_norm args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_partial[8];

    const float* __restrict__ src = x + u64(row) * u64(args.dim);
    float ss = 0.0f;
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        float v = src[d];
        ss = fmaf(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_partial[warp] = ss;
    }
    __syncthreads();
    if (warp == 0u) {
        float sum = (lane < (blockDim.x >> 5u)) ? s_partial[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) {
            s_partial[0] = rsqrtf(sum / float(args.dim) + args.eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_partial[0];

    float* __restrict__ dst = out + u64(row) * u64(args.dim);
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = src[d] * inv_rms * nc_bf16_to_f32(w[d]);
    }
}

extern "C" __global__ void kernel_nemochonk_layernorm_bf16(
    nc_args_norm args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    const u16* __restrict__ b,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];

    const float* __restrict__ src = x + u64(row) * u64(args.dim);
    float sum_local = 0.0f;
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        sum_local += src[d];
    }
    sum_local = nc_warp_sum(sum_local);
    if (lane == 0u) {
        s_sum[warp] = sum_local;
    }
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < (blockDim.x >> 5u)) ? s_sum[lane] : 0.0f;
        total = nc_warp_sum(total);
        if (lane == 0u) {
            s_sum[0] = total / float(args.dim);
        }
    }
    __syncthreads();
    const float mean = s_sum[0];

    float var_local = 0.0f;
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        float diff = src[d] - mean;
        var_local = fmaf(diff, diff, var_local);
    }
    var_local = nc_warp_sum(var_local);
    if (lane == 0u) {
        s_sq[warp] = var_local;
    }
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < (blockDim.x >> 5u)) ? s_sq[lane] : 0.0f;
        total = nc_warp_sum(total);
        if (lane == 0u) {
            s_sq[0] = rsqrtf(total / float(args.dim) + args.eps);
        }
    }
    __syncthreads();
    const float rstd = s_sq[0];

    float* __restrict__ dst = out + u64(row) * u64(args.dim);
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = (src[d] - mean) * rstd * nc_bf16_to_f32(w[d]) + nc_bf16_to_f32(b[d]);
    }
}

extern "C" __global__ void kernel_nemochonk_f32_to_bf16(
    nc_args_count args,
    const float* __restrict__ src,
    u16* __restrict__ dst
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        dst[i] = nc_f32_to_bf16(src[i]);
    }
}

extern "C" __global__ void kernel_nemochonk_clamped_relu2_f32(
    nc_args_clamped_relu2 args,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = nc_clamped_relu2(x[i], args.clamp_scale);
    }
}

// ---- 3. vectorized BF16 linear projection ----------------------------------
// 4 warps/block, 1 output row per warp, up to 4 activation rows per block.
// Vectorized 128-bit weight loads (8 BF16 elements per lane per step) when
// `in_dim % 8 == 0`, with exact scalar tail fallback for arbitrary test widths.

extern "C" __global__ void kernel_nemochonk_linear_bf16(
    nc_args_linear args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * NC_MV_WARPS + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (out_row >= args.out_dim || row0 >= args.rows) {
        return;
    }
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;

    const u16* __restrict__ w_row = w + u64(out_row) * u64(args.in_dim);
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;

    const u32 vec_end = args.in_dim & ~7u;
    if (((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(x0) & 15u) == 0u)
        && ((args.in_dim & 3u) == 0u)) {
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const float w0 = nc_bf16_to_f32(u16(wv.x & 0xFFFFu));
            const float w1 = nc_bf16_to_f32(u16(wv.x >> 16u));
            const float w2 = nc_bf16_to_f32(u16(wv.y & 0xFFFFu));
            const float w3 = nc_bf16_to_f32(u16(wv.y >> 16u));
            const float w4 = nc_bf16_to_f32(u16(wv.z & 0xFFFFu));
            const float w5 = nc_bf16_to_f32(u16(wv.z >> 16u));
            const float w6 = nc_bf16_to_f32(u16(wv.w & 0xFFFFu));
            const float w7 = nc_bf16_to_f32(u16(wv.w >> 16u));

            {
                const float4 v0 = *reinterpret_cast<const float4*>(x0 + k);
                const float4 v1 = *reinterpret_cast<const float4*>(x0 + k + 4u);
                a0 = fmaf(v0.x, w0, a0);
                a0 = fmaf(v0.y, w1, a0);
                a0 = fmaf(v0.z, w2, a0);
                a0 = fmaf(v0.w, w3, a0);
                a0 = fmaf(v1.x, w4, a0);
                a0 = fmaf(v1.y, w5, a0);
                a0 = fmaf(v1.z, w6, a0);
                a0 = fmaf(v1.w, w7, a0);
            }
            if (nr > 1u) {
                const float4 v0 = *reinterpret_cast<const float4*>(x1 + k);
                const float4 v1 = *reinterpret_cast<const float4*>(x1 + k + 4u);
                a1 = fmaf(v0.x, w0, a1);
                a1 = fmaf(v0.y, w1, a1);
                a1 = fmaf(v0.z, w2, a1);
                a1 = fmaf(v0.w, w3, a1);
                a1 = fmaf(v1.x, w4, a1);
                a1 = fmaf(v1.y, w5, a1);
                a1 = fmaf(v1.z, w6, a1);
                a1 = fmaf(v1.w, w7, a1);
            }
            if (nr > 2u) {
                const float4 v0 = *reinterpret_cast<const float4*>(x2 + k);
                const float4 v1 = *reinterpret_cast<const float4*>(x2 + k + 4u);
                a2 = fmaf(v0.x, w0, a2);
                a2 = fmaf(v0.y, w1, a2);
                a2 = fmaf(v0.z, w2, a2);
                a2 = fmaf(v0.w, w3, a2);
                a2 = fmaf(v1.x, w4, a2);
                a2 = fmaf(v1.y, w5, a2);
                a2 = fmaf(v1.z, w6, a2);
                a2 = fmaf(v1.w, w7, a2);
            }
            if (nr > 3u) {
                const float4 v0 = *reinterpret_cast<const float4*>(x3 + k);
                const float4 v1 = *reinterpret_cast<const float4*>(x3 + k + 4u);
                a3 = fmaf(v0.x, w0, a3);
                a3 = fmaf(v0.y, w1, a3);
                a3 = fmaf(v0.z, w2, a3);
                a3 = fmaf(v0.w, w3, a3);
                a3 = fmaf(v1.x, w4, a3);
                a3 = fmaf(v1.y, w5, a3);
                a3 = fmaf(v1.z, w6, a3);
                a3 = fmaf(v1.w, w7, a3);
            }
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            const float wv = nc_bf16_to_f32(w_row[k]);
            a0 = fmaf(x0[k], wv, a0);
            if (nr > 1u) a1 = fmaf(x1[k], wv, a1);
            if (nr > 2u) a2 = fmaf(x2[k], wv, a2);
            if (nr > 3u) a3 = fmaf(x3[k], wv, a3);
        }
    } else {
        for (u32 k = lane; k < args.in_dim; k += 32u) {
            const float wv = nc_bf16_to_f32(w_row[k]);
            a0 = fmaf(x0[k], wv, a0);
            if (nr > 1u) a1 = fmaf(x1[k], wv, a1);
            if (nr > 2u) a2 = fmaf(x2[k], wv, a2);
            if (nr > 3u) a3 = fmaf(x3[k], wv, a3);
        }
    }

    a0 = nc_warp_sum(a0);
    if (nr > 1u) a1 = nc_warp_sum(a1);
    if (nr > 2u) a2 = nc_warp_sum(a2);
    if (nr > 3u) a3 = nc_warp_sum(a3);

    if (lane == 0u) {
        out[u64(row0) * u64(args.out_dim) + out_row] = a0;
        if (nr > 1u) out[u64(row0 + 1u) * u64(args.out_dim) + out_row] = a1;
        if (nr > 2u) out[u64(row0 + 2u) * u64(args.out_dim) + out_row] = a2;
        if (nr > 3u) out[u64(row0 + 3u) * u64(args.out_dim) + out_row] = a3;
    }
}

// ---- 4. Gated DeltaProduct (GDP) kernels -----------------------------------

extern "C" __global__ void kernel_nemochonk_gdp_conv1d_silu(
    nc_args_gdp_conv args,
    const float* __restrict__ src,
    const u16* __restrict__ w,
    float* __restrict__ state,
    float* __restrict__ dst
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= args.channels) {
        return;
    }
    const u32 k = args.kernel_size;
    const u32 lags = k - 1u;

    // Load weights and lags into registers (k <= NC_MAX_CONV_K).
    float wt[NC_MAX_CONV_K];
    float st[NC_MAX_CONV_K];
    const u16* __restrict__ w_row = w + u64(c) * u64(k);
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        wt[j] = (j < k) ? nc_bf16_to_f32(w_row[j]) : 0.0f;
        st[j] = (j < lags) ? state[u64(j) * u64(args.channels) + c] : 0.0f;
    }

    for (u32 t = 0u; t < args.rows; ++t) {
        const float xv = src[u64(t) * u64(args.channels) + c];
        float acc = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
            if (j < lags) {
                acc = fmaf(st[j], wt[j], acc);
            } else if (j == lags) {
                acc = fmaf(xv, wt[j], acc);
            }
        }
        dst[u64(t) * u64(args.channels) + c] = nc_silu(acc);

        // Shift lag window left and append current raw input xv.
        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K - 1u; ++j) {
            if (j + 1u < lags) {
                st[j] = st[j + 1u];
            } else if (j + 1u == lags) {
                st[j] = xv;
            }
        }
    }

    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) {
            state[u64(j) * u64(args.channels) + c] = st[j];
        }
    }
}

// One warp owns one `(head, v_row)` row of the `[n_heads, v_dim, qk_dim]` f32
// recurrent state (up to qk_dim = 256 -> 8 floats/lane in registers).
// Grid: (v_dim.div_ceil(4), n_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_gdp_recurrence(
    nc_args_gdp_recurrence args,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v_row = blockIdx.x * 4u + warp;
    const u32 h = blockIdx.y;
    if (h >= args.n_heads || v_row >= args.v_dim) {
        return;
    }

    const u32 K = args.qk_dim;
    const u32 V = args.v_dim;
    const u32 H = args.n_heads;
    const u32 U = args.num_householder;
    const float neg_exp_a = -expf(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);

    float* __restrict__ s_ptr = state + (u64(h) * u64(V) + u64(v_row)) * u64(K);

    // Up to 256 key dims = 8 elements per warp lane in registers.
    float s_reg[8];
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        s_reg[c] = (idx < K) ? s_ptr[idx] : 0.0f;
    }

    for (u32 t = 0u; t < args.rows; ++t) {
        const float d_logit = decay_in[u64(t) * u64(H) + h];
        const float log_g = neg_exp_a * nc_softplus(d_logit + bias_h);
        const float decay = expf(log_g);

        // Apply decay ONCE at the start of token t (Householder step u == 0).
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            s_reg[c] *= decay;
        }

        // Apply num_householder delta-rule updates sequentially.
        const u64 kv_tok_h = u64(t) * u64(H) + u64(h);
        for (u32 u = 0u; u < U; ++u) {
            const float* __restrict__ k_ptr = k + (kv_tok_h * u64(U) + u64(u)) * u64(K);
            float k_reg[8];
            float k_ss = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                float kv = (idx < K) ? k_ptr[idx] : 0.0f;
                k_reg[c] = kv;
                k_ss = fmaf(kv, kv, k_ss);
            }
            const float k_inv = rsqrtf(nc_warp_sum_all(k_ss) + args.eps);

            float pred_v = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                k_reg[c] *= k_inv;
                pred_v = fmaf(s_reg[c], k_reg[c], pred_v);
            }
            pred_v = nc_warp_sum_all(pred_v);

            const float v_val = v[(kv_tok_h * u64(U) + u64(u)) * u64(V) + v_row];
            const float beta = nc_sigmoid(beta_in[kv_tok_h * u64(U) + u64(u)]);
            const float delta = beta * (v_val - pred_v);

            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                s_reg[c] = fmaf(delta, k_reg[c], s_reg[c]);
            }
        }

        // Read state with L2-normalized, scaled query q[t, h, :].
        const float* __restrict__ q_ptr = q + kv_tok_h * u64(K);
        float q_reg[8];
        float q_ss = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const u32 idx = c * 32u + lane;
            float qv = (idx < K) ? q_ptr[idx] : 0.0f;
            q_reg[c] = qv;
            q_ss = fmaf(qv, qv, q_ss);
        }
        const float q_inv = rsqrtf(nc_warp_sum_all(q_ss) + args.eps) * args.q_scale;

        float o_val = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            o_val = fmaf(s_reg[c], q_reg[c] * q_inv, o_val);
        }
        o_val = nc_warp_sum(o_val);
        if (lane == 0u) {
            out[kv_tok_h * u64(V) + v_row] = o_val;
        }
    }

    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        if (idx < K) {
            s_ptr[idx] = s_reg[c];
        }
    }
}

// Grouped RMSNorm with `norm_before_gate = false` and SiLU gate:
// y[g] = RMSNorm(x[g] * silu(gate[g])) * w[g]
// Grid: (n_heads.div_ceil(4), rows, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_gdp_gated_rmsnorm_bf16(
    nc_args_gated_norm args,
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 h = blockIdx.x * 4u + warp;
    const u32 row = blockIdx.y;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }

    const u64 base = (u64(row) * u64(args.n_heads) + u64(h)) * u64(args.v_dim);
    const u32 w_base = h * args.v_dim;
    float ss = 0.0f;
    for (u32 d = lane; d < args.v_dim; d += 32u) {
        const float xg = x[base + d] * nc_silu(gate[base + d]);
        ss = fmaf(xg, xg, ss);
    }
    const float inv_rms = rsqrtf(nc_warp_sum_all(ss) / float(args.v_dim) + args.eps);
    for (u32 d = lane; d < args.v_dim; d += 32u) {
        const float xg = x[base + d] * nc_silu(gate[base + d]);
        out[base + d] = xg * inv_rms * nc_bf16_to_f32(w[w_base + d]);
    }
}

// ---- 5. DSA FP8 indexer & Sparse MQA FP8 attention -------------------------

// Grid: (n_heads, rows, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_q_quant(
    nc_args_idx_q_quant args,
    const float* __restrict__ q,
    const float* __restrict__ weights,
    u8* __restrict__ q_fp8,
    float* __restrict__ weights_out
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_max[4];

    const u64 base = (u64(row) * u64(args.n_heads) + u64(h)) * u64(args.head_dim);
    float amax = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        amax = fmaxf(amax, fabsf(q[base + d]));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) {
        s_max[warp] = amax;
    }
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_max[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) {
            s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
        }
    }
    __syncthreads();
    const float scale = s_max[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        q_fp8[base + d] = nc_f32_to_e4m3(q[base + d] * inv_scale);
    }
    if (tid == 0u) {
        const u64 w_idx = u64(row) * u64(args.n_heads) + u64(h);
        weights_out[w_idx] = weights[w_idx] * scale * args.weights_scale;
    }
}

// LayerNorm(k) -> BF16 rounding -> UE8M0 FP8 quant -> store into [kv_cap, head_dim + 4].
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_k_cache_write(
    nc_args_idx_k_cache args,
    const float* __restrict__ k,
    const u16* __restrict__ norm_w,
    const u16* __restrict__ norm_b,
    u8* __restrict__ k_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_buf[4];
    __shared__ float s_norm[256];

    const float* __restrict__ src = k + u64(row) * u64(args.head_dim);
    float sum_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        sum_v += src[d];
    }
    sum_v = nc_warp_sum(sum_v);
    if (lane == 0u) {
        s_buf[warp] = sum_v;
    }
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_buf[0] = tot / float(args.head_dim);
        }
    }
    __syncthreads();
    const float mean = s_buf[0];

    float var_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        float diff = src[d] - mean;
        var_v = fmaf(diff, diff, var_v);
    }
    var_v = nc_warp_sum(var_v);
    if (lane == 0u) {
        s_buf[warp] = var_v;
    }
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_buf[0] = rsqrtf(tot / float(args.head_dim) + args.eps);
        }
    }
    __syncthreads();
    const float rstd = s_buf[0];

    float amax = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        float y = (src[d] - mean) * rstd * nc_bf16_to_f32(norm_w[d]) + nc_bf16_to_f32(norm_b[d]);
        // Match the reference BF16 rounding before FP8 cache quantization.
        y = nc_bf16_to_f32(nc_f32_to_bf16(y));
        s_norm[d] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) {
        s_buf[warp] = amax;
    }
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) {
            s_buf[0] = nc_pow2_ceil_scale(m, args.amax_floor);
        }
    }
    __syncthreads();
    const float scale = s_buf[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const u64 row_stride = u64(args.head_dim) + 4u;
    u8* __restrict__ dst = k_cache + u64(slot) * row_stride;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        dst[d] = nc_f32_to_e4m3(s_norm[d] * inv_scale);
    }
    if (tid == 0u) {
        *reinterpret_cast<float*>(dst + args.head_dim) = scale;
    }
}

// A decode warp reuses its four query fragments across four keys. Keep
// the scalar kernel's dot and head reduction order for near-tied keys.
__device__ __forceinline__ void nc_idx_scores_h4(
    const u8* q, const float* weights, const u8* cache, float* scores,
    u32 block_key0, u32 seq_len
) {
    const u32 lane = threadIdx.x & 31u;
    float qr[4][4];
    #pragma unroll
    for (u32 h = 0; h < 4u; ++h) {
        const u32 word = reinterpret_cast<const u32*>(q)[32u * h + lane];
        #pragma unroll
        for (u32 c = 0; c < 4u; ++c) qr[h][c] = nc_e4m3_to_f32((word >> (8u*c)) & 255u);
    }
    #pragma unroll
    for (u32 rep = 0; rep < 4u; ++rep) {
        const u32 idx = block_key0 + rep * 4u + (threadIdx.x >> 5u);
        if (idx >= seq_len) return;
        const u8* k = cache + u64(idx) * 132u;
        const float scale = *reinterpret_cast<const float*>(k + 128u);
        const u32 word = reinterpret_cast<const u32*>(k)[lane];
        float dots[4] = {};
        #pragma unroll
        for (u32 c = 0; c < 4u; ++c) {
            const float kv = nc_e4m3_to_f32((word >> (8u*c)) & 255u);
            #pragma unroll
            for (u32 h = 0; h < 4u; ++h) dots[h] = fmaf(qr[h][c], kv, dots[h]);
        }
        float total = 0.0f;
        #pragma unroll
        for (u32 h = 0; h < 4u; ++h) {
            const float dot = nc_warp_sum(dots[h]);
            total = fmaf(weights[h], fmaxf(0.0f, dot) * scale, total);
        }
        if (lane == 0u) scores[idx] = total;
    }
}

// Compute causal FP8 indexer scores:
// score(row, j) = sum_{h=0..n_heads-1} weights[row, h] * relu(dot(q_fp8[row, h], k_fp8[j])) * k_scale[j]
// Fast path for `head_dim == 128 && n_heads <= 16`: caches `q_fp8` and `weights` in shared memory
// and processes 16 keys per block (4 warps x 4 keys/warp) using aligned 32-bit loads.
// Grid: (score_stride.div_ceil(16), rows, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_scores(
    nc_args_idx_scores args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ k_cache,
    float* __restrict__ scores
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const u32 seq_len = args.pos0 + row + 1u;
    const u32 D = args.head_dim;
    const u32 H = args.n_heads;
    const u64 k_stride = u64(D) + 4u;
    const u8* __restrict__ q_row = q_fp8 + u64(row) * u64(H) * u64(D);
    const float* __restrict__ w_row = weights + u64(row) * u64(H);
    const u32 block_key0 = blockIdx.x * 16u;
    if (block_key0 >= seq_len) {
        return;
    }

    if (D == 128u && H == 4u) {
        nc_idx_scores_h4(q_row, w_row, k_cache, scores + u64(row) * args.score_stride, block_key0, seq_len);
        return;
    }
    if (D == 128u && H <= NC_MAX_IDX_HEADS) {
        __shared__ u32 s_q32[NC_MAX_IDX_HEADS * 32u];
        __shared__ float s_w[NC_MAX_IDX_HEADS];
        const u32 total_q32 = H * 32u;
        for (u32 i = tid; i < total_q32; i += blockDim.x) {
            s_q32[i] = *reinterpret_cast<const u32*>(q_row + u64(i) * 4u);
        }
        if (tid < H) {
            s_w[tid] = w_row[tid];
        }
        __syncthreads();

        for (u32 rep = 0u; rep < 4u; ++rep) {
            const u32 key_idx = block_key0 + rep * 4u + warp;
            if (key_idx >= seq_len) {
                continue;
            }
            const u8* __restrict__ k_row = k_cache + u64(key_idx) * k_stride;
            const float k_scale = *reinterpret_cast<const float*>(k_row + 128u);
            const u32 k4 = *reinterpret_cast<const u32*>(k_row + lane * 4u);
            const float k0 = nc_e4m3_to_f32(k4 & 0xFFu);
            const float k1 = nc_e4m3_to_f32((k4 >> 8u) & 0xFFu);
            const float k2 = nc_e4m3_to_f32((k4 >> 16u) & 0xFFu);
            const float k3 = nc_e4m3_to_f32(k4 >> 24u);

            float total = 0.0f;
            for (u32 h = 0u; h < H; ++h) {
                const u32 q4 = s_q32[h * 32u + lane];
                float dot = nc_e4m3_to_f32(q4 & 0xFFu) * k0;
                dot = fmaf(nc_e4m3_to_f32((q4 >> 8u) & 0xFFu), k1, dot);
                dot = fmaf(nc_e4m3_to_f32((q4 >> 16u) & 0xFFu), k2, dot);
                dot = fmaf(nc_e4m3_to_f32(q4 >> 24u), k3, dot);
                dot = nc_warp_sum(dot);
                if (lane == 0u) {
                    total = fmaf(s_w[h], fmaxf(0.0f, dot) * k_scale, total);
                }
            }
            if (lane == 0u) {
                scores[u64(row) * u64(args.score_stride) + key_idx] = total;
            }
        }
        return;
    }

    // Generic fallback for arbitrary head_dim / n_heads.
    for (u32 rep = 0u; rep < 4u; ++rep) {
        const u32 key_idx = block_key0 + rep * 4u + warp;
        if (key_idx >= seq_len) {
            continue;
        }
        const u8* __restrict__ k_row = k_cache + u64(key_idx) * k_stride;
        const float k_scale = *reinterpret_cast<const float*>(k_row + D);
        float k_reg[8];
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const u32 idx = c * 32u + lane;
            k_reg[c] = (idx < D) ? nc_e4m3_to_f32(k_row[idx]) : 0.0f;
        }
        float total = 0.0f;
        for (u32 h = 0u; h < H; ++h) {
            const u8* __restrict__ qh = q_row + u64(h) * u64(D);
            float dot = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                if (idx < D) {
                    dot = fmaf(nc_e4m3_to_f32(qh[idx]), k_reg[c], dot);
                }
            }
            dot = nc_warp_sum(dot);
            if (lane == 0u) {
                total = fmaf(w_row[h], fmaxf(0.0f, dot) * k_scale, total);
            }
        }
        if (lane == 0u) {
            scores[u64(row) * u64(args.score_stride) + key_idx] = total;
        }
    }
}

// Deterministic 4-pass 8-bit radix top-k selection over `scores[row, 0..seq_len]`.
// Ties are broken strictly by lowest key index `j`.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_select(
    nc_args_idx_topk args,
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 seq_len = args.pos0 + row + 1u;
    int32_t* __restrict__ dst = topk_out + u64(row) * u64(args.topk);

    if (seq_len <= args.topk) {
        for (u32 j = tid; j < args.topk; j += blockDim.x) {
            dst[j] = (j < seq_len) ? int32_t(j) : -1;
        }
        return;
    }

    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    __shared__ u32 hist[256];
    __shared__ u32 s_prefix;
    __shared__ u32 s_remaining;

    if (tid == 0u) {
        s_prefix = 0u;
        s_remaining = args.topk;
    }
    __syncthreads();

    for (u32 pass = 0u; pass < 4u; ++pass) {
        const u32 shift = 24u - pass * 8u;
        const u32 prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        const u32 cur_prefix = s_prefix;

        hist[tid] = 0u;
        __syncthreads();

        for (u32 j = tid; j < seq_len; j += blockDim.x) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            if ((ord & prefix_mask) == cur_prefix) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            u32 rem = s_remaining;
            u32 chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 cnt = hist[b];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    chosen = u32(b);
                    break;
                }
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const u32 thresh = s_prefix;
    const u32 eq_keep = s_remaining;
    const u32 total_gt = args.topk - eq_keep;

    // Deterministic chunked block-prefix scan for output emission (no atomics).
    __shared__ u32 s_gt_warp[8];
    __shared__ u32 s_eq_warp[8];
    __shared__ u32 s_gt_base;
    __shared__ u32 s_eq_base;
    if (tid == 0u) {
        s_gt_base = 0u;
        s_eq_base = 0u;
    }
    __syncthreads();

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);

    for (u32 base = 0u; base < seq_len; base += blockDim.x) {
        const u32 j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < seq_len) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            is_gt = (ord > thresh);
            is_eq = (ord == thresh);
        }

        const u32 gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        const u32 eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const u32 gt_in_warp = __popc(gt_ballot & lower_mask);
        const u32 eq_in_warp = __popc(eq_ballot & lower_mask);
        if (lane == 31u) {
            s_gt_warp[warp] = __popc(gt_ballot);
            s_eq_warp[warp] = __popc(eq_ballot);
        }
        __syncthreads();

        if (tid == 0u) {
            u32 g_sum = 0u;
            u32 e_sum = 0u;
            for (u32 w = 0u; w < 8u; ++w) {
                u32 gc = s_gt_warp[w];
                u32 ec = s_eq_warp[w];
                s_gt_warp[w] = g_sum;
                s_eq_warp[w] = e_sum;
                g_sum += gc;
                e_sum += ec;
            }
            hist[0] = g_sum;
            hist[1] = e_sum;
        }
        __syncthreads();

        const u32 gt_pos = s_gt_base + s_gt_warp[warp] + gt_in_warp;
        const u32 eq_pos = s_eq_base + s_eq_warp[warp] + eq_in_warp;
        if (is_gt && gt_pos < total_gt) {
            dst[gt_pos] = int32_t(j);
        } else if (is_eq && eq_pos < eq_keep) {
            dst[total_gt + eq_pos] = int32_t(j);
        }
        __syncthreads();

        if (tid == 0u) {
            s_gt_base += hist[0];
            s_eq_base += hist[1];
        }
        __syncthreads();
    }
}

// Write 528-byte FP8 MQA KV cache rows:
// `[K0 e4m3(128) | K1 e4m3(128) | V0 e4m3(128) | V1 e4m3(128) | 4 f32 scales]`
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_fp8_kv_write(
    nc_args_mqa_kv_write args,
    const float* __restrict__ k,
    const float* __restrict__ v,
    u8* __restrict__ kv_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const u32 tid = threadIdx.x; // 0..127 = group size 128
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_max[4];

    const u32 D = args.head_dim; // 256
    const u32 G = 128u;
    u8* __restrict__ dst = kv_cache + u64(slot) * u64(NC_FP8_KV_ROW_BYTES);
    float* __restrict__ scales = reinterpret_cast<float*>(dst + 2u * D);

    for (u32 part = 0u; part < 2u; ++part) {
        const float* __restrict__ src = (part == 0u ? k : v) + u64(row) * u64(D);
        for (u32 g = 0u; g < 2u; ++g) {
            const float val = src[g * G + tid];
            float amax = nc_warp_max_all(fabsf(val));
            if (lane == 0u) {
                s_max[warp] = amax;
            }
            __syncthreads();
            if (warp == 0u) {
                float m = (lane < 4u) ? s_max[lane] : 0.0f;
                m = nc_warp_max_all(m);
                if (lane == 0u) {
                    s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
                }
            }
            __syncthreads();
            const float scale = s_max[0];
            const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
            dst[part * D + g * G + tid] = nc_f32_to_e4m3(val * inv_scale);
            if (tid == 0u) {
                scales[part * 2u + g] = scale;
            }
            __syncthreads();
        }
    }
}

// Sparse MQA attention over 528-byte FP8 KV cache rows (head_dim = 256, 1 KV head).
// When `seq_len <= topk`, attends to all causal keys `0..seq_len` directly;
// otherwise attends to `topk_indices[row, 0..topk]`.
// One warp per (row, head) -> 8 floats/lane in registers.
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_fp8_attn(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }

    const u32 seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 n_steps = dense ? seq_len : args.topk;

    const float* __restrict__ q_ptr = q + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);

    float q0[4];
    float q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        q0[c] = q_ptr[c * 32u + lane];
        q1[c] = q_ptr[128u + c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (u32 step = 0u; step < n_steps; ++step) {
        const int32_t key_idx = dense ? int32_t(step) : idx_row[step];
        if (key_idx < 0 || u32(key_idx) >= seq_len) {
            continue;
        }
        const u8* __restrict__ kv_row = kv_cache + u64(key_idx) * u64(NC_FP8_KV_ROW_BYTES);
        const float* __restrict__ sc = reinterpret_cast<const float*>(kv_row + 512u);
        const float sk0 = sc[0];
        const float sk1 = sc[1];
        const float sv0 = sc[2];
        const float sv1 = sc[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 o = c * 32u + lane;
            dot0 = fmaf(q0[c], nc_e4m3_to_f32(kv_row[o]), dot0);
            dot1 = fmaf(q1[c], nc_e4m3_to_f32(kv_row[128u + o]), dot1);
        }
        dot0 = nc_warp_sum_all(dot0);
        dot1 = nc_warp_sum_all(dot1);
        const float score = (dot0 * sk0 + dot1 * sk1) * args.scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float pv0 = p * sv0;
        const float pv1 = p * sv1;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 o = c * 32u + lane;
            acc0[c] = fmaf(pv0, nc_e4m3_to_f32(kv_row[256u + o]), acc0[c] * alpha);
            acc1[c] = fmaf(pv1, nc_e4m3_to_f32(kv_row[384u + o]), acc1[c] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* __restrict__ out_ptr = out + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        const u32 o = c * 32u + lane;
        out_ptr[o] = acc0[c] * inv_l;
        out_ptr[128u + o] = acc1[c] * inv_l;
    }
}

// ---- 6. MoE routing & MXFP4 routed experts ---------------------------------

// Normalized-sigmoid routing with score-space load-balancing bias.
// Ties break by lowest expert index.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_route_sigmoid_bias(
    nc_args_moe_route args,
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_scores[NC_MAX_EXPERTS];
    __shared__ float s_keys[NC_MAX_EXPERTS];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_chosen[NC_MAX_TOPK];

    const float* __restrict__ row_logits = logits + u64(row) * u64(args.n_experts);
    for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
        const float sc = nc_sigmoid(row_logits[e]);
        const float k = sc + bias[e];
        s_scores[e] = sc;
        s_keys[e] = isnan(k) ? INFINITY : k;
    }
    __syncthreads();

    for (u32 k = 0u; k < args.top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = int32_t(args.n_experts);
        for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
            const float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && int32_t(e) < best_i)) {
                best_v = kv;
                best_i = int32_t(e);
            }
        }
        // Warp reduction with deterministic lower-index tie break.
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = best_v;
            s_widx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0u) {
            float fv = -INFINITY;
            int32_t fi = int32_t(args.n_experts);
            for (u32 w = 0u; w < 8u; ++w) {
                if (s_wval[w] > fv || (s_wval[w] == fv && s_widx[w] < fi)) {
                    fv = s_wval[w];
                    fi = s_widx[w];
                }
            }
            s_chosen[k] = fi;
            if (fi >= 0 && u32(fi) < args.n_experts) {
                s_keys[fi] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (u32 k = 0u; k < args.top_k; ++k) {
            w_sum += s_scores[s_chosen[k]];
        }
        const float inv = (w_sum > 0.0f) ? (args.routed_scale / w_sum) : 0.0f;
        int32_t* __restrict__ id_dst = topk_ids + u64(row) * u64(args.top_k);
        float* __restrict__ w_dst = topk_weights + u64(row) * u64(args.top_k);
        for (u32 k = 0u; k < args.top_k; ++k) {
            const int32_t eid = s_chosen[k];
            id_dst[k] = eid;
            w_dst[k] = s_scores[eid] * inv;
        }
    }
}

// Deterministic expert grouping planner.
// Fast path (`total_pairs <= 64`): 64-thread 6-stage SMEM bitonic sort (~2 us, covers
// both 1-token MTP `10` pairs and 4-token verify `40` pairs).
// General path (`total_pairs > 64`): 256-thread counting sort over all `n_experts`.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_plan_groups(
    nc_args_moe_plan args,
    const int32_t* __restrict__ topk_ids,
    u32* __restrict__ sorted_pairs,
    nc_moe_work_item* __restrict__ items,
    u32* __restrict__ num_items_out
) {
    const u32 tid = threadIdx.x;
    const u32 total_pairs = args.rows * args.top_k;

    if (total_pairs <= 256u) {
        __shared__ u32 s_keys[256];
        const u32 n_sort = (total_pairs <= 64u) ? 64u : 256u;
        if (tid < n_sort) {
            u32 key = 0xFFFFFFFFu;
            if (tid < total_pairs) {
                const int32_t e = topk_ids[tid];
                if (e >= 0 && u32(e) < args.n_experts) {
                    key = (u32(e) << 9u) | tid;
                }
            }
            s_keys[tid] = key;
        }
        __syncthreads();

        for (u32 size = 2u; size <= n_sort; size <<= 1u) {
            const bool dir = ((tid & size) == 0u);
            for (u32 stride = size >> 1u; stride > 0u; stride >>= 1u) {
                u32 next_k = 0xFFFFFFFFu;
                if (tid < n_sort) {
                    const u32 a = s_keys[tid];
                    const u32 b = s_keys[tid ^ stride];
                    const bool up = ((tid & stride) == 0u);
                    const bool want_min = (dir == up);
                    next_k = want_min ? (a < b ? a : b) : (a > b ? a : b);
                }
                __syncthreads();
                if (tid < n_sort) {
                    s_keys[tid] = next_k;
                }
                __syncthreads();
            }
        }

        if (tid < total_pairs) {
            const u32 k = s_keys[tid];
            if (k != 0xFFFFFFFFu) {
                sorted_pairs[tid] = k & 0x1FFu;
            }
        }
        if (tid == 0u) {
            u32 n_items = 0u;
            u32 pos = 0u;
            while (pos < total_pairs && s_keys[pos] != 0xFFFFFFFFu && n_items < args.max_items) {
                const u32 e = s_keys[pos] >> 9u;
                u32 end = pos + 1u;
                while (end < total_pairs && s_keys[end] != 0xFFFFFFFFu && (s_keys[end] >> 9u) == e) {
                    end += 1u;
                }
                u32 cur = pos;
                while (cur < end && n_items < args.max_items) {
                    const u32 take = (end - cur < NC_MOE_GROUP_ROWS) ? (end - cur) : NC_MOE_GROUP_ROWS;
                    items[n_items++] = nc_moe_work_item{e, cur, take, 0u};
                    cur += take;
                }
                pos = end;
            }
            *num_items_out = n_items;
        }
        return;
    }

    __shared__ u32 counts[NC_MAX_EXPERTS];

    for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
        counts[e] = 0u;
    }
    __syncthreads();

    for (u32 p = tid; p < total_pairs; p += blockDim.x) {
        const int32_t e = topk_ids[p];
        if (e >= 0 && u32(e) < args.n_experts) {
            atomicAdd(&counts[u32(e)], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        u32 off = 0u;
        u32 n_items = 0u;
        for (u32 e = 0u; e < args.n_experts; ++e) {
            const u32 c = counts[e];
            counts[e] = off; // reuse counts[] as write cursor
            u32 pos = 0u;
            while (pos < c && n_items < args.max_items) {
                const u32 take = (c - pos < NC_MOE_GROUP_ROWS) ? (c - pos) : NC_MOE_GROUP_ROWS;
                items[n_items] = nc_moe_work_item{e, off + pos, take, 0u};
                n_items += 1u;
                pos += take;
            }
            off += c;
        }
        *num_items_out = n_items;
        // Fill sorted_pairs in strictly ascending pair order -> 100% deterministic.
        for (u32 p = 0u; p < total_pairs; ++p) {
            const int32_t e = topk_ids[p];
            if (e >= 0 && u32(e) < args.n_experts) {
                const u32 dst = counts[u32(e)]++;
                sorted_pairs[dst] = p;
            }
        }
    }
}

// Direct MXFP4 W1 + clamped squared-ReLU for decode / small passes.
// Grid: (out_dim.div_ceil(4), rows * top_k, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_mxfp4_w1(
    nc_args_moe_w1 args,
    const float* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ scales,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ act_out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * NC_MV_WARPS + warp;
    const u32 pair = blockIdx.y;
    const u32 total_pairs = args.rows * args.top_k;
    if (out_row >= args.out_dim || pair >= total_pairs) {
        return;
    }

    const u32 row = pair / args.top_k;
    const int32_t eid = topk_ids[pair];
    if (eid < 0) {
        if (lane == 0u) {
            act_out[u64(pair) * u64(args.out_dim) + out_row] = 0.0f;
        }
        return;
    }

    const u32 k_blocks = args.in_dim >> 5u; // in_dim / 32
    const u64 w_stride = u64(args.in_dim >> 1u);
    const u8* __restrict__ w_row =
        w + (u64(eid) * u64(args.out_dim) + u64(out_row)) * w_stride;
    const u8* __restrict__ s_row =
        scales + (u64(eid) * u64(args.out_dim) + u64(out_row)) * u64(k_blocks);
    const float* __restrict__ x_row = x + u64(row) * u64(args.in_dim);

    float acc = 0.0f;
    for (u32 b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const u8 packed = w_row[u64(b) * 16u + (lane >> 1u)];
        const u32 nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        acc = fmaf(x_row[b * 32u + lane], wv, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) {
        act_out[u64(pair) * u64(args.out_dim) + out_row] =
            nc_clamped_relu2(acc, args.clamp_scale);
    }
}

// Expert-grouped MXFP4 W1 + clamped squared-ReLU (bit-identical to direct).
// Grid: (out_dim.div_ceil(4), max_items, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_mxfp4_w1_grouped(
    nc_args_moe_w1 args,
    const float* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ scales,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ act_out
) {
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * NC_MV_WARPS + warp;
    if (out_row >= args.out_dim) {
        return;
    }

    const nc_moe_work_item item = items[item_idx];
    const u32 cnt = item.count;
    u32 pairs[NC_MOE_GROUP_ROWS];
    u32 tok_rows[NC_MOE_GROUP_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        const u32 p = (r < cnt) ? sorted_pairs[item.start + r] : 0u;
        pairs[r] = p;
        tok_rows[r] = p / args.top_k;
    }

    const u32 k_blocks = args.in_dim >> 5u;
    const u64 w_stride = u64(args.in_dim >> 1u);
    const u8* __restrict__ w_row =
        w + (u64(item.expert) * u64(args.out_dim) + u64(out_row)) * w_stride;
    const u8* __restrict__ s_row =
        scales + (u64(item.expert) * u64(args.out_dim) + u64(out_row)) * u64(k_blocks);

    float acc[NC_MOE_GROUP_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (u32 b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const u8 packed = w_row[u64(b) * 16u + (lane >> 1u)];
        const u32 nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        const u32 col = b * 32u + lane;
        #pragma unroll
        for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
            if (r < cnt) {
                acc[r] = fmaf(x[u64(tok_rows[r]) * u64(args.in_dim) + col], wv, acc[r]);
            }
        }
    }

    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        if (r < cnt) {
            const float sum = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                act_out[u64(pairs[r]) * u64(args.out_dim) + out_row] =
                    nc_clamped_relu2(sum, args.clamp_scale);
            }
        }
    }
}

// Direct MXFP4 W2 for decode / small passes.
// Grid: (out_dim.div_ceil(4), rows * top_k, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_mxfp4_w2(
    nc_args_moe_w2 args,
    const float* __restrict__ act,
    const u8* __restrict__ w,
    const u8* __restrict__ scales,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ slots_out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * NC_MV_WARPS + warp;
    const u32 pair = blockIdx.y;
    const u32 total_pairs = args.rows * args.top_k;
    if (out_row >= args.out_dim || pair >= total_pairs) {
        return;
    }

    const int32_t eid = topk_ids[pair];
    if (eid < 0) {
        if (lane == 0u) {
            slots_out[u64(pair) * u64(args.out_dim) + out_row] = 0.0f;
        }
        return;
    }

    const u32 k_blocks = args.in_dim >> 5u;
    const u64 w_stride = u64(args.in_dim >> 1u);
    const u8* __restrict__ w_row =
        w + (u64(eid) * u64(args.out_dim) + u64(out_row)) * w_stride;
    const u8* __restrict__ s_row =
        scales + (u64(eid) * u64(args.out_dim) + u64(out_row)) * u64(k_blocks);
    const float* __restrict__ a_row = act + u64(pair) * u64(args.in_dim);

    float acc = 0.0f;
    for (u32 b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const u8 packed = w_row[u64(b) * 16u + (lane >> 1u)];
        const u32 nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        acc = fmaf(a_row[b * 32u + lane], wv, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) {
        slots_out[u64(pair) * u64(args.out_dim) + out_row] = acc;
    }
}

// Expert-grouped MXFP4 W2 (bit-identical to direct).
// Grid: (out_dim.div_ceil(4), max_items, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_mxfp4_w2_grouped(
    nc_args_moe_w2 args,
    const float* __restrict__ act,
    const u8* __restrict__ w,
    const u8* __restrict__ scales,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * NC_MV_WARPS + warp;
    if (out_row >= args.out_dim) {
        return;
    }

    const nc_moe_work_item item = items[item_idx];
    const u32 cnt = item.count;
    u32 pairs[NC_MOE_GROUP_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        pairs[r] = (r < cnt) ? sorted_pairs[item.start + r] : 0u;
    }

    const u32 k_blocks = args.in_dim >> 5u;
    const u64 w_stride = u64(args.in_dim >> 1u);
    const u8* __restrict__ w_row =
        w + (u64(item.expert) * u64(args.out_dim) + u64(out_row)) * w_stride;
    const u8* __restrict__ s_row =
        scales + (u64(item.expert) * u64(args.out_dim) + u64(out_row)) * u64(k_blocks);

    float acc[NC_MOE_GROUP_ROWS];
    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (u32 b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const u8 packed = w_row[u64(b) * 16u + (lane >> 1u)];
        const u32 nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        const u32 col = b * 32u + lane;
        #pragma unroll
        for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
            if (r < cnt) {
                acc[r] = fmaf(act[u64(pairs[r]) * u64(args.in_dim) + col], wv, acc[r]);
            }
        }
    }

    #pragma unroll
    for (u32 r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        if (r < cnt) {
            const float sum = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                slots_out[u64(pairs[r]) * u64(args.out_dim) + out_row] = sum;
            }
        }
    }
}

// Deterministic weighted reduction over `slot = 0..top_k`.
// Grid: ((rows * out_dim).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_reduce_topk(
    nc_args_moe_w2 args,
    const float* __restrict__ slots_in,
    const float* __restrict__ topk_weights,
    float* __restrict__ out
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 total = args.rows * args.out_dim;
    if (idx >= total) {
        return;
    }
    const u32 row = idx / args.out_dim;
    const u32 col = idx % args.out_dim;
    const float* __restrict__ w_row = topk_weights + u64(row) * u64(args.top_k);
    float sum = 0.0f;
    for (u32 k = 0u; k < args.top_k; ++k) {
        const u64 slot_idx = u64(row) * u64(args.top_k) + u64(k);
        sum = fmaf(w_row[k], slots_in[slot_idx * u64(args.out_dim) + col], sum);
    }
    out[idx] = sum;
}

// Greedy argmax over `[rows, vocab]` f32 logits (lowest index on tie; -1 if no finite logit).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_argmax_f32(
    nc_args_argmax args,
    const float* __restrict__ logits,
    int32_t* __restrict__ picks
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const float* __restrict__ src = logits + u64(row) * u64(args.vocab);
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (u32 i = tid; i < args.vocab; i += blockDim.x) {
        const float v = src[i];
        if (isfinite(v) && (best_i < 0 || v > best_v || (v == best_v && int32_t(i) < best_i))) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        picks[row] = fi;
    }
}

// ---- 7. Embedded MTP, Split-K MQA, Multi-Block Top-K, & Vision Kernels -----

// Embed `tokens[rows]` (u32) from BF16 `embed[vocab, hidden]` -> F32 `out[rows, hidden]`.
// Grid: (hidden.div_ceil(256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_embed_f32(
    nc_args_embed_f32 args,
    const u32* __restrict__ tokens,
    const u16* __restrict__ embed,
    float* __restrict__ out
) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const u32 tok = tokens[row];
    out[u64(row) * u64(args.hidden) + d] = nc_bf16_to_f32(embed[u64(tok) * u64(args.hidden) + d]);
}

// Broadcast F32 `src[rows, hidden]` into `streams[rows, num_streams, hidden]`.
// Grid: (hidden.div_ceil(256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_repeat_wide_streams(
    nc_args_embed_wide args,
    const float* __restrict__ src,
    float* __restrict__ streams
) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const float v = src[u64(row) * u64(args.hidden) + d];
    float* __restrict__ dst = streams + u64(row) * u64(args.num_streams) * u64(args.hidden);
    for (u32 s = 0u; s < args.num_streams; ++s) {
        dst[u64(s) * u64(args.hidden) + d] = v;
    }
}

// Fused MTP input fusion:
// blockIdx.y == 0 -> out[row, 0..dim]       = RMSNorm(embed[row], norm_e, eps)
// blockIdx.y == 1 -> out[row, dim..2*dim]   = RMSNorm(hidden[row], norm_h, eps)
// Grid: (rows, 2, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_mtp_fuse_norm(
    nc_args_norm args,
    const float* __restrict__ embed,
    const float* __restrict__ hidden,
    const u16* __restrict__ norm_e,
    const u16* __restrict__ norm_h,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    const u32 half = blockIdx.y;
    if (row >= args.rows || half > 1u) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_sum[8];

    const float* __restrict__ src = (half == 0u ? embed : hidden) + u64(row) * u64(args.dim);
    const u16* __restrict__ w = (half == 0u) ? norm_e : norm_h;
    float* __restrict__ dst = out + (u64(row) * 2u + u64(half)) * u64(args.dim);

    float ss = 0.0f;
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        const float v = src[d];
        ss = fmaf(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_sum[warp] = ss;
    }
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_sum[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_sum[0] = rsqrtf(tot / float(args.dim) + args.eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (u32 d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = src[d] * inv_rms * nc_bf16_to_f32(w[d]);
    }
}

// Elementwise residual sum: `out[i] = a[i] + b[i]` (safe in-place when `out == a`).
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_add_f32(
    nc_args_count args,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = a[i] + b[i];
    }
}

// Elementwise 3-way residual sum: `out[i] = a[i] + b[i] + c[i]`.
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_add3_f32(
    nc_args_count args,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ out
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = a[i] + b[i] + c[i];
    }
}

// Mask suppressed control tokens in `logits[rows, vocab]` to `-INFINITY`.
// Grid: (n_suppressed.div_ceil(256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_suppress_logits_f32(
    nc_args_suppress args,
    const u32* __restrict__ suppressed,
    float* __restrict__ logits
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 row = blockIdx.y;
    if (row >= args.rows || i >= args.n_suppressed) {
        return;
    }
    const u32 tok = suppressed[i];
    if (tok < args.vocab) {
        logits[u64(row) * u64(args.vocab) + tok] = -INFINITY;
    }
}

// Write BF16 MQA KV cache rows (used by MTP where `fp8_kv_cache == false`):
// Layout per slot: `[K bf16(head_dim) | V bf16(head_dim)]`.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_bf16_kv_write(
    nc_args_mqa_kv_write args,
    const float* __restrict__ k,
    const float* __restrict__ v,
    u16* __restrict__ kv_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const u32 D = args.head_dim;
    u16* __restrict__ dst = kv_cache + u64(slot) * u64(2u * D);
    const float* __restrict__ k_row = k + u64(row) * u64(D);
    const float* __restrict__ v_row = v + u64(row) * u64(D);
    for (u32 d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = nc_f32_to_bf16(k_row[d]);
        dst[D + d] = nc_f32_to_bf16(v_row[d]);
    }
}

// Sparse MQA attention over BF16 KV cache rows (`head_dim == 256`, 1 KV head).
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_bf16_attn(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const u32 seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 n_steps = dense ? seq_len : args.topk;

    const float* __restrict__ q_ptr = q + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);

    float qr[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        qr[c] = q_ptr[c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (u32 step = 0u; step < n_steps; ++step) {
        const int32_t key_idx = dense ? int32_t(step) : idx_row[step];
        if (key_idx < 0 || u32(key_idx) >= seq_len) {
            continue;
        }
        const u16* __restrict__ kv_row = kv_cache + u64(key_idx) * 512u;
        float dot = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            dot = fmaf(qr[c], nc_bf16_to_f32(kv_row[c * 32u + lane]), dot);
        }
        const float score = nc_warp_sum_all(dot) * args.scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            acc[c] = fmaf(p, nc_bf16_to_f32(kv_row[256u + c * 32u + lane]), acc[c] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* __restrict__ out_ptr = out + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        out_ptr[c * 32u + lane] = acc[c] * inv_l;
    }
}

// Split-K Sparse MQA FP8 attention pass 1: distributes keys across `args.splits` blocks per head.
// Grid: (n_heads, rows, splits), Block: (32, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_fp8_attn_splitk(
    nc_args_mqa_attn_splitk args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    const u32 split = blockIdx.z;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows || split >= args.splits) {
        return;
    }

    const u32 seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 n_steps = dense ? seq_len : args.topk;
    const u32 chunk = (n_steps + args.splits - 1u) / args.splits;
    const u32 step_start = split * chunk;
    const u32 step_end = (step_start + chunk < n_steps) ? (step_start + chunk) : n_steps;

    const u64 slot_idx = (u64(row) * u64(args.n_heads) + u64(h)) * u64(args.splits) + u64(split);
    float* __restrict__ p_acc = partial_acc + slot_idx * 256u;
    float* __restrict__ p_ml = partial_ml + slot_idx * 2u;

    if (step_start >= step_end) {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            p_acc[c * 32u + lane] = 0.0f;
        }
        if (lane == 0u) {
            p_ml[0] = -INFINITY;
            p_ml[1] = 0.0f;
        }
        return;
    }

    const float* __restrict__ q_ptr = q + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);

    float q0[4];
    float q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        q0[c] = q_ptr[c * 32u + lane];
        q1[c] = q_ptr[128u + c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (u32 step = step_start; step < step_end; ++step) {
        const int32_t key_idx = dense ? int32_t(step) : idx_row[step];
        if (key_idx < 0 || u32(key_idx) >= seq_len) {
            continue;
        }
        const u8* __restrict__ kv_row = kv_cache + u64(key_idx) * u64(NC_FP8_KV_ROW_BYTES);
        const float* __restrict__ sc = reinterpret_cast<const float*>(kv_row + 512u);
        const float sk0 = sc[0];
        const float sk1 = sc[1];
        const float sv0 = sc[2];
        const float sv1 = sc[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 o = c * 32u + lane;
            dot0 = fmaf(q0[c], nc_e4m3_to_f32(kv_row[o]), dot0);
            dot1 = fmaf(q1[c], nc_e4m3_to_f32(kv_row[128u + o]), dot1);
        }
        const float score = (nc_warp_sum_all(dot0) * sk0 + nc_warp_sum_all(dot1) * sk1) * args.scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float pv0 = p * sv0;
        const float pv1 = p * sv1;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 o = c * 32u + lane;
            acc0[c] = fmaf(pv0, nc_e4m3_to_f32(kv_row[256u + o]), acc0[c] * alpha);
            acc1[c] = fmaf(pv1, nc_e4m3_to_f32(kv_row[384u + o]), acc1[c] * alpha);
        }
    }

    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        const u32 o = c * 32u + lane;
        p_acc[o] = acc0[c];
        p_acc[128u + o] = acc1[c];
    }
    if (lane == 0u) {
        p_ml[0] = m_max;
        p_ml[1] = l_sum;
    }
}

// Split-K Sparse MQA BF16 attention pass 1.
// Grid: (n_heads, rows, splits), Block: (32, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_bf16_attn_splitk(
    nc_args_mqa_attn_splitk args,
    const float* __restrict__ q,
    const u16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    const u32 split = blockIdx.z;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows || split >= args.splits) {
        return;
    }

    const u32 seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 n_steps = dense ? seq_len : args.topk;
    const u32 chunk = (n_steps + args.splits - 1u) / args.splits;
    const u32 step_start = split * chunk;
    const u32 step_end = (step_start + chunk < n_steps) ? (step_start + chunk) : n_steps;

    const u64 slot_idx = (u64(row) * u64(args.n_heads) + u64(h)) * u64(args.splits) + u64(split);
    float* __restrict__ p_acc = partial_acc + slot_idx * 256u;
    float* __restrict__ p_ml = partial_ml + slot_idx * 2u;

    if (step_start >= step_end) {
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            p_acc[c * 32u + lane] = 0.0f;
        }
        if (lane == 0u) {
            p_ml[0] = -INFINITY;
            p_ml[1] = 0.0f;
        }
        return;
    }

    const float* __restrict__ q_ptr = q + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);

    float qr[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        qr[c] = q_ptr[c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (u32 step = step_start; step < step_end; ++step) {
        const int32_t key_idx = dense ? int32_t(step) : idx_row[step];
        if (key_idx < 0 || u32(key_idx) >= seq_len) {
            continue;
        }
        const u16* __restrict__ kv_row = kv_cache + u64(key_idx) * 512u;
        float dot = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            dot = fmaf(qr[c], nc_bf16_to_f32(kv_row[c * 32u + lane]), dot);
        }
        const float score = nc_warp_sum_all(dot) * args.scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            acc[c] = fmaf(p, nc_bf16_to_f32(kv_row[256u + c * 32u + lane]), acc[c] * alpha);
        }
    }

    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        p_acc[c * 32u + lane] = acc[c];
    }
    if (lane == 0u) {
        p_ml[0] = m_max;
        p_ml[1] = l_sum;
    }
}

// Split-K reduction pass 2 (shared by FP8 and BF16 MQA attention).
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_splitk_reduce(
    nc_args_mqa_splitk_reduce args,
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_ml,
    float* __restrict__ out
) {
    const u32 h = blockIdx.x;
    const u32 row = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const u64 base_slot = (u64(row) * u64(args.n_heads) + u64(h)) * u64(args.splits);
    float m_global = -INFINITY;
    for (u32 s = 0u; s < args.splits; ++s) {
        const float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            m_global = fmaxf(m_global, partial_ml[(base_slot + s) * 2u]);
        }
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_global = 0.0f;
    for (u32 s = 0u; s < args.splits; ++s) {
        const float m_s = partial_ml[(base_slot + s) * 2u];
        const float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = expf(m_s - m_global);
            l_global = fmaf(l_s, w, l_global);
            const float* __restrict__ pa = partial_acc + (base_slot + s) * 256u;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                acc[c] = fmaf(pa[c * 32u + lane], w, acc[c]);
            }
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* __restrict__ out_ptr = out + (u64(row) * u64(args.n_heads) + u64(h)) * 256u;
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        out_ptr[c * 32u + lane] = acc[c] * inv_l;
    }
}

// Multi-block 2-stage (11+11-bit) radix top-k for long contexts (`seq_len > 16384`, up to 1M+).
// `hist`: U32 [rows, 2048], `meta`: U32 [rows, 8].
// Init: Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_mb_init(
    nc_args_idx_topk_mb args,
    u32* __restrict__ hist,
    u32* __restrict__ meta
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    u32* __restrict__ h_row = hist + u64(row) * 2048u;
    for (u32 b = threadIdx.x; b < 2048u; b += blockDim.x) {
        h_row[b] = 0u;
    }
    if (threadIdx.x < 8u) {
        meta[u64(row) * 8u + threadIdx.x] = 0u;
    }
}

// Stage 1 histogram (top 11 bits of ordered f32).
// Grid: (48, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_mb_hist1(
    nc_args_idx_topk_mb args,
    const float* __restrict__ scores,
    u32* __restrict__ hist
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const u32 seq_len = args.pos0 + row + 1u;
    if (seq_len <= args.topk) {
        return;
    }
    const u32 tid = threadIdx.x;
    __shared__ u32 s_hist[2048];
    for (u32 b = tid; b < 2048u; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const u32 b1 = nc_f32_to_ord(row_scores[k]) >> 21u;
        atomicAdd(&s_hist[b1], 1u);
    }
    __syncthreads();

    u32* __restrict__ h_row = hist + u64(row) * 2048u;
    for (u32 b = tid; b < 2048u; b += blockDim.x) {
        const u32 cnt = s_hist[b];
        if (cnt > 0u) {
            atomicAdd(&h_row[b], cnt);
        }
    }
}

// Threshold scan + histogram reset (stage == 0 -> bucket1/gt1; stage == 1 -> bucket2/gt2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_mb_thresh(
    nc_args_idx_topk_mb args,
    u32* __restrict__ hist,
    u32* __restrict__ meta
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    u32* __restrict__ h_row = hist + u64(row) * 2048u;
    u32* __restrict__ m_row = meta + u64(row) * 8u;
    // Search the 2048 bins in descending order. Each lane owns eight adjacent
    // bins, so only the lane straddling the requested rank needs a local scan.
    if (args.pos0 + row + 1u > args.topk) {
        const u32 need = args.stage == 0u ? args.topk : args.topk - m_row[1];
        const u32 lane = threadIdx.x & 31u;
        const u32 warp = threadIdx.x >> 5u;
        const u32 start = 2048u - (threadIdx.x + 1u) * 8u;
        const uint4 lo = *reinterpret_cast<const uint4*>(h_row + start);
        const uint4 hi = *reinterpret_cast<const uint4*>(h_row + start + 4u);
        const u32 count = lo.x + lo.y + lo.z + lo.w + hi.x + hi.y + hi.z + hi.w;
        u32 sum = count;
        #pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const u32 prev = __shfl_up_sync(0xffffffffu, sum, delta);
            if (lane >= u32(delta)) sum += prev;
        }
        __shared__ u32 totals[8];
        if (lane == 31u) totals[warp] = sum;
        __syncthreads();
        u32 gt = sum - count;
        #pragma unroll
        for (u32 w = 0; w < 7u; ++w) {
            if (w < warp) gt += totals[w];
        }
        if (gt < need && need <= gt + count) {
            const u32 bins[8] = {hi.w, hi.z, hi.y, hi.x, lo.w, lo.z, lo.y, lo.x};
            #pragma unroll
            for (u32 k = 0; k < 8u; ++k) {
                if (gt + bins[k] >= need) {
                    m_row[args.stage * 2u] = start + 7u - k;
                    m_row[args.stage * 2u + 1u] = gt;
                    break;
                }
                gt += bins[k];
            }
        }
    }
    __syncthreads();
    for (u32 b = threadIdx.x; b < 2048u; b += blockDim.x) {
        h_row[b] = 0u;
    }
}

// Pass 2: scatter `b1 > bucket1` into `[0..gt1)` and build stage-2 histogram for `b1 == bucket1`.
// Grid: (48, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_mb_pass2(
    nc_args_idx_topk_mb args,
    const float* __restrict__ scores,
    u32* __restrict__ hist,
    u32* __restrict__ meta,
    int32_t* __restrict__ topk_out
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const u32 seq_len = args.pos0 + row + 1u;
    if (seq_len <= args.topk) {
        return;
    }
    const u32 tid = threadIdx.x;
    __shared__ u32 s_hist[2048];
    for (u32 b = tid; b < 2048u; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    u32* __restrict__ m_row = meta + u64(row) * 8u;
    const u32 b1_thresh = m_row[0];
    const u32 gt1 = m_row[1];
    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    int32_t* __restrict__ dst = topk_out + u64(row) * u64(args.topk);
    const u32 stride = gridDim.x * blockDim.x;

    for (u32 k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const u32 ord = nc_f32_to_ord(row_scores[k]);
        const u32 b1 = ord >> 21u;
        if (b1 > b1_thresh) {
            const u32 pos = atomicAdd(&m_row[4], 1u);
            if (pos < gt1) {
                dst[pos] = int32_t(k);
            }
        } else if (b1 == b1_thresh) {
            atomicAdd(&s_hist[(ord >> 10u) & 0x7FFu], 1u);
        }
    }
    __syncthreads();

    u32* __restrict__ h_row = hist + u64(row) * 2048u;
    for (u32 b = tid; b < 2048u; b += blockDim.x) {
        const u32 cnt = s_hist[b];
        if (cnt > 0u) {
            atomicAdd(&h_row[b], cnt);
        }
    }
}

// Pass 3: scatter `b1 == bucket1 && b2 > bucket2` into `[gt1..gt1+gt2)` and
// `b1 == bucket1 && b2 == bucket2` into `[gt1+gt2..topk)`.
// Grid: (48, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_mb_pass3(
    nc_args_idx_topk_mb args,
    const float* __restrict__ scores,
    u32* __restrict__ meta,
    int32_t* __restrict__ topk_out
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const u32 seq_len = args.pos0 + row + 1u;
    int32_t* __restrict__ dst = topk_out + u64(row) * u64(args.topk);
    const u32 tid = threadIdx.x;
    if (seq_len <= args.topk) {
        if (blockIdx.x == 0u) {
            for (u32 j = tid; j < args.topk; j += blockDim.x) {
                dst[j] = (j < seq_len) ? int32_t(j) : -1;
            }
        }
        return;
    }
    u32* __restrict__ m_row = meta + u64(row) * 8u;
    const u32 b1_thresh = m_row[0];
    const u32 gt1 = m_row[1];
    const u32 b2_thresh = m_row[2];
    const u32 gt2 = m_row[3];
    const u32 eq_cap = args.topk - gt1 - gt2;

    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const u32 ord = nc_f32_to_ord(row_scores[k]);
        const u32 b1 = ord >> 21u;
        if (b1 == b1_thresh) {
            const u32 b2 = (ord >> 10u) & 0x7FFu;
            if (b2 > b2_thresh) {
                const u32 pos = atomicAdd(&m_row[5], 1u);
                if (pos < gt2) {
                    dst[gt1 + pos] = int32_t(k);
                }
            } else if (b2 == b2_thresh) {
                const u32 pos = atomicAdd(&m_row[6], 1u);
                if (pos < eq_cap) {
                    dst[gt1 + gt2 + pos] = int32_t(k);
                }
            }
        }
    }
}

// 2D interleaved complex RoPE for the vision transformer (in-place on Q and K):
// `freqs[j] = theta^(-2*j / head_dim)` for `j in 0..head_dim/2`.
// First half of pairs (`p in 0..head_dim/4`) rotate by `row * freqs[2*p]`;
// second half (`p in head_dim/4..head_dim/2`) rotate by `col * freqs[2*(p - quarter) + 1]`.
// Grid: (grid_h * grid_w, n_heads, 1), Block: (head_dim / 2, 1, 1).
extern "C" __global__ void kernel_nemochonk_vit_rope2d(
    nc_args_vit_rope2d args,
    float* __restrict__ q,
    float* __restrict__ k
) {
    const u32 tok = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 p = threadIdx.x;
    const u32 half = args.head_dim >> 1u;
    const u32 quarter = half >> 1u;
    const u32 n_tok = args.grid_h * args.grid_w;
    if (tok >= n_tok || h >= args.n_heads || p >= half) {
        return;
    }
    const u32 row = tok / args.grid_w;
    const u32 col = tok % args.grid_w;
    const u32 freq_idx = (p < quarter) ? (2u * p) : (2u * (p - quarter) + 1u);
    const float pos = float((p < quarter) ? row : col);
    const float inv_freq = exp2f((-float(2u * freq_idx) / float(args.head_dim)) * log2f(args.theta));
    float s;
    float c;
    sincosf(pos * inv_freq, &s, &c);

    const u64 base = (u64(tok) * u64(args.n_heads) + u64(h)) * u64(args.head_dim) + u64(2u * p);
    const float q0 = q[base];
    const float q1 = q[base + 1u];
    q[base] = q0 * c - q1 * s;
    q[base + 1u] = q0 * s + q1 * c;

    const float k0 = k[base];
    const float k1 = k[base + 1u];
    k[base] = k0 * c - k1 * s;
    k[base + 1u] = k0 * s + k1 * c;
}

// Tiled bidirectional multi-head attention for the vision transformer (`head_dim <= 128`).
// 4 warps/block (128 threads): each warp owns 1 query row, cooperatively tiling 16 K/V rows
// into shared memory (`16 * 128 * 4 * 2 = 16 KiB`).
// Grid: (rows.div_ceil(4), n_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_vit_attn(
    nc_args_vit_attn args,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 q_row = blockIdx.x * 4u + warp;
    const u32 h = blockIdx.y;
    const u32 D = args.head_dim;
    if (h >= args.n_heads || D > 128u) {
        return;
    }

    __shared__ float s_k[16][128];
    __shared__ float s_v[16][128];

    const u64 stride = u64(args.n_heads) * u64(D);
    const u64 head_off = u64(h) * u64(D);

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_row < args.rows) {
        const float* __restrict__ qp = q + u64(q_row) * stride + head_off;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 d = c * 32u + lane;
            qr[c] = (d < D) ? qp[d] : 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (u32 k0 = 0u; k0 < args.rows; k0 += 16u) {
        const u32 tile = (args.rows - k0 < 16u) ? (args.rows - k0) : 16u;
        // 4 warps cooperatively load `tile` rows of K and V into shared memory.
        for (u32 r = warp; r < tile; r += 4u) {
            const float* __restrict__ kp = k + u64(k0 + r) * stride + head_off;
            const float* __restrict__ vp = v + u64(k0 + r) * stride + head_off;
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 d = c * 32u + lane;
                s_k[r][d] = (d < D) ? kp[d] : 0.0f;
                s_v[r][d] = (d < D) ? vp[d] : 0.0f;
            }
        }
        __syncthreads();

        if (q_row < args.rows) {
            for (u32 r = 0u; r < tile; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    const u32 d = c * 32u + lane;
                    dot = fmaf(qr[c], s_k[r][d], dot);
                }
                const float score = nc_warp_sum_all(dot) * args.scale;
                const float m_new = fmaxf(m_max, score);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                const float p = expf(score - m_new);
                l_sum = l_sum * alpha + p;
                m_max = m_new;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    const u32 d = c * 32u + lane;
                    acc[c] = fmaf(p, s_v[r][d], acc[c] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (q_row < args.rows) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float* __restrict__ op = out + u64(q_row) * stride + head_off;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 d = c * 32u + lane;
            if (d < D) {
                op[d] = acc[c] * inv_l;
            }
        }
    }
}

// Vision FFN SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_vit_swiglu(
    nc_args_count args,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = nc_silu(gate[i]) * up[i];
    }
}

// Channel-major 2D spatial patch merger gather:
// `src[grid_h * grid_w, dim]` -> `dst[(grid_h/m) * (grid_w/m), dim * m * m]`.
// Output column order matches `unfold(k=m, s=m)`: `col = c * (m*m) + sy * m + sx`.
// Grid: ((dim * merge * merge).div_ceil(256), (grid_h / merge) * (grid_w / merge), 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_vit_patch_merge(
    nc_args_vit_merge args,
    const float* __restrict__ src,
    float* __restrict__ dst
) {
    const u32 m = args.merge;
    const u32 m2 = m * m;
    const u32 out_dim = args.dim * m2;
    const u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 out_tok = blockIdx.y;
    const u32 out_h = args.grid_h / m;
    const u32 out_w = args.grid_w / m;
    if (out_tok >= out_h * out_w || col >= out_dim) {
        return;
    }
    const u32 mh = out_tok / out_w;
    const u32 mw = out_tok % out_w;
    const u32 c = col / m2;
    const u32 sub = col % m2;
    const u32 sy = sub / m;
    const u32 sx = sub % m;
    const u32 src_tok = (mh * m + sy) * args.grid_w + (mw * m + sx);
    dst[u64(out_tok) * u64(out_dim) + col] = src[u64(src_tok) * u64(args.dim) + c];
}

// Vision adapter GELU (tanh approximation when `tanh_approx != 0`, exact erf otherwise).
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_vit_gelu(
    nc_args_vit_gelu args,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        const float v = x[i];
        if (args.tanh_approx != 0u) {
            const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
            out[i] = 0.5f * v * (1.0f + tanhf(inner));
        } else {
            out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
    }
}

// ---- 8. High-Throughput Decode, Sparse MoE, & Screened LM Head Kernels -----

struct nc_args_linear_split6 {
    u32 rows;
    u32 in_dim;
    u32 d0;
    u32 d1;
    u32 d2;
    u32 d3;
    u32 d4;
    u32 d5;
};
static_assert(sizeof(nc_args_linear_split6) == 32, "nc_args_linear_split6 layout");

struct nc_args_linear_split4 {
    u32 rows;
    u32 in_dim;
    u32 d0;
    u32 d1;
    u32 d2;
    u32 d3;
};
static_assert(sizeof(nc_args_linear_split4) == 24, "nc_args_linear_split4 layout");

struct nc_args_linear_split2 {
    u32 rows;
    u32 in_dim;
    u32 d0;
    u32 d1;
};
static_assert(sizeof(nc_args_linear_split2) == 16, "nc_args_linear_split2 layout");

struct nc_args_mqa_sharedkv {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 pos0;
    u32 topk;
    u32 use_pos_dev;
    u32 pos_offset;
    float scale;
};
static_assert(sizeof(nc_args_mqa_sharedkv) == 32, "nc_args_mqa_sharedkv layout");

struct nc_args_kv_write_dpos {
    u32 rows;
    u32 head_dim;
    u32 kv_cap;
    u32 pos_offset;
    float eps;
    float amax_floor;
};
static_assert(sizeof(nc_args_kv_write_dpos) == 24, "nc_args_kv_write_dpos layout");

struct nc_args_lm_pack {
    u32 vocab;
    u32 in_dim;
};
static_assert(sizeof(nc_args_lm_pack) == 8, "nc_args_lm_pack layout");

struct nc_args_lm_screen {
    u32 rows;
    u32 vocab;
    u32 in_dim;
    u32 has_suppressed;
};
static_assert(sizeof(nc_args_lm_screen) == 16, "nc_args_lm_screen layout");

struct nc_args_lm_collect {
    u32 rows;
    u32 vocab;
    u32 cap;
    u32 in_dim;
};
static_assert(sizeof(nc_args_lm_collect) == 16, "nc_args_lm_collect layout");

struct nc_args_lm_q2_refine {
    u32 vocab;
    u32 in_dim;
    u32 n_cand;
    u32 out_slot;
};
static_assert(sizeof(nc_args_lm_q2_refine) == 16, "nc_args_lm_q2_refine layout");

struct nc_expert_meta {
    u32 offset;
    u32 n_live;
};
static_assert(sizeof(nc_expert_meta) == 8, "nc_expert_meta layout");

struct nc_args_moe_w1_compact {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 max_out_dim;
    u32 mask_words;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1_compact) == 24, "nc_args_moe_w1_compact layout");

struct nc_args_moe_w2_sparse {
    u32 rows;
    u32 top_k;
    u32 max_in_dim;
    u32 out_dim;
    u32 orig_k_blocks;
    u32 mask_words;
};
static_assert(sizeof(nc_args_moe_w2_sparse) == 24, "nc_args_moe_w2_sparse layout");

struct nc_args_gdp_conv_qkv_snap {
    u32 rows;
    u32 q_channels;
    u32 k_channels;
    u32 v_channels;
    u32 kernel_size;
    u32 save_snaps;
};
static_assert(sizeof(nc_args_gdp_conv_qkv_snap) == 24, "nc_args_gdp_conv_qkv_snap layout");

struct nc_args_gdp_rec_snap {
    u32 rows;
    u32 n_heads;
    u32 qk_dim;
    u32 v_dim;
    u32 num_householder;
    u32 save_snaps;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_rec_snap) == 32, "nc_args_gdp_rec_snap layout");

struct nc_args_argmax_stage {
    u32 rows;
    u32 vocab;
    u32 n_blocks;
};
static_assert(sizeof(nc_args_argmax_stage) == 12, "nc_args_argmax_stage layout");

// Helper: 8-warp BF16 GEMV core for `1..=4` rows.
// Reads `x` directly via L1-cached `float4 __ldg` (zero SMEM, zero __syncthreads()
// barriers, zero bank conflicts) and loads 16-byte `uint4` BF16 weight vectors
// (8 BF16 / lane = 256 BF16 / warp per iteration, hitting ~98% of LPDDR5X peak BW).
__device__ __forceinline__ void nc_bf16_v8_dot(
    const u16* __restrict__ w_row,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    u32 in_dim,
    u32 nr,
    bool valid_row,
    float& a0, float& a1, float& a2, float& a3
) {
    const u32 lane = threadIdx.x & 31u;
    a0 = 0.0f;
    a1 = 0.0f;
    a2 = 0.0f;
    a3 = 0.0f;
    if (!valid_row) {
        return;
    }

    const u32 tiled_end = in_dim & ~255u;
    #define NC_U4_LOAD_W(IDX) \
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (IDX)); \
        const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16u); \
        const float w1 = __uint_as_float(wv.x & 0xFFFF0000u); \
        const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16u); \
        const float w3 = __uint_as_float(wv.y & 0xFFFF0000u); \
        const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16u); \
        const float w5 = __uint_as_float(wv.z & 0xFFFF0000u); \
        const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16u); \
        const float w7 = __uint_as_float(wv.w & 0xFFFF0000u)

    #define NC_U4_ACC_ROW(XR, IDX, ACC) do { \
        const float4 v0 = __ldg(reinterpret_cast<const float4*>((XR) + (IDX))); \
        const float4 v1 = __ldg(reinterpret_cast<const float4*>((XR) + (IDX) + 4u)); \
        (ACC) = fmaf(v0.x, w0, (ACC)); (ACC) = fmaf(v0.y, w1, (ACC)); \
        (ACC) = fmaf(v0.z, w2, (ACC)); (ACC) = fmaf(v0.w, w3, (ACC)); \
        (ACC) = fmaf(v1.x, w4, (ACC)); (ACC) = fmaf(v1.y, w5, (ACC)); \
        (ACC) = fmaf(v1.z, w6, (ACC)); (ACC) = fmaf(v1.w, w7, (ACC)); \
    } while (0)

    if (nr == 4u) {
        #pragma unroll 2
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W(idx);
            NC_U4_ACC_ROW(x0, idx, a0);
            NC_U4_ACC_ROW(x1, idx, a1);
            NC_U4_ACC_ROW(x2, idx, a2);
            NC_U4_ACC_ROW(x3, idx, a3);
        }
    } else if (nr == 1u) {
        #pragma unroll 2
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W(idx);
            NC_U4_ACC_ROW(x0, idx, a0);
        }
    } else {
        #pragma unroll 2
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W(idx);
            NC_U4_ACC_ROW(x0, idx, a0);
            if (nr > 1u) { NC_U4_ACC_ROW(x1, idx, a1); }
            if (nr > 2u) { NC_U4_ACC_ROW(x2, idx, a2); }
        }
    }
    #undef NC_U4_ACC_ROW
    #undef NC_U4_LOAD_W

    for (u32 k = tiled_end + lane; k < in_dim; k += 32u) {
        const float wv = nc_bf16_to_f32(w_row[k]);
        a0 = fmaf(__ldg(x0 + k), wv, a0);
        if (nr > 1u) a1 = fmaf(__ldg(x1 + k), wv, a1);
        if (nr > 2u) a2 = fmaf(__ldg(x2 + k), wv, a2);
        if (nr > 3u) a3 = fmaf(__ldg(x3 + k), wv, a3);
    }
    a0 = nc_warp_sum(a0);
    if (nr > 1u) a1 = nc_warp_sum(a1);
    if (nr > 2u) a2 = nc_warp_sum(a2);
    if (nr > 3u) a3 = nc_warp_sum(a3);
}

// 8-warp streaming BF16 linear projection (Grid: (out_dim.div_ceil(8), rows.div_ceil(4), 1), Block: 256).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8(
    nc_args_linear args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) {
        return;
    }
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < args.out_dim);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (valid && lane == 0u) {
        out[u64(row0) * u64(args.out_dim) + out_row] = a0;
        if (nr > 1u) out[u64(row0 + 1u) * u64(args.out_dim) + out_row] = a1;
        if (nr > 2u) out[u64(row0 + 2u) * u64(args.out_dim) + out_row] = a2;
        if (nr > 3u) out[u64(row0 + 3u) * u64(args.out_dim) + out_row] = a3;
    }
}

// Fused 6-way stacked BF16 linear (GDP: q, k, v, gate, decay, beta).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split6(
    nc_args_linear_split6 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    float* __restrict__ o3,
    float* __restrict__ o4,
    float* __restrict__ o5
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) {
        return;
    }
    const u32 total_out = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
        else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
        else { col -= args.d4; dst = o5; stride = args.d5; }
        dst[u64(row0) * u64(stride) + col] = a0;
        if (nr > 1u) dst[u64(row0 + 1u) * u64(stride) + col] = a1;
        if (nr > 2u) dst[u64(row0 + 2u) * u64(stride) + col] = a2;
        if (nr > 3u) dst[u64(row0 + 3u) * u64(stride) + col] = a3;
    }
}

// Fused 4-way stacked BF16 linear (Sparse MQA: q, k, v, idx_k).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split4(
    nc_args_linear_split4 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    float* __restrict__ o3
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) {
        return;
    }
    const u32 total_out = args.d0 + args.d1 + args.d2 + args.d3;
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else { col -= args.d2; dst = o3; stride = args.d3; }
        dst[u64(row0) * u64(stride) + col] = a0;
        if (nr > 1u) dst[u64(row0 + 1u) * u64(stride) + col] = a1;
        if (nr > 2u) dst[u64(row0 + 2u) * u64(stride) + col] = a2;
        if (nr > 3u) dst[u64(row0 + 3u) * u64(stride) + col] = a3;
    }
}

// Fused 2-way stacked BF16 linear (Shortcut MoE: router gate + latent down_proj).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split2(
    nc_args_linear_split2 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) {
        return;
    }
    const u32 total_out = args.d0 + args.d1;
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (valid && lane == 0u) {
        float* dst = (out_row < args.d0) ? o0 : o1;
        const u32 stride = (out_row < args.d0) ? args.d0 : args.d1;
        const u32 col = (out_row < args.d0) ? out_row : (out_row - args.d0);
        dst[u64(row0) * u64(stride) + col] = a0;
        if (nr > 1u) dst[u64(row0 + 1u) * u64(stride) + col] = a1;
        if (nr > 2u) dst[u64(row0 + 2u) * u64(stride) + col] = a2;
        if (nr > 3u) dst[u64(row0 + 3u) * u64(stride) + col] = a3;
    }
}

// Parallel 2-stage deterministic argmax over `[rows, vocab]` f32 logits.
// Stage 1: Grid (n_blocks, rows, 1), Block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_argmax_f32_stage1(
    nc_args_argmax_stage args,
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const float* __restrict__ src = logits + u64(row) * u64(args.vocab);
    const u32 stride = args.n_blocks * blockDim.x;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (u32 i = blockIdx.x * blockDim.x + tid; i < args.vocab; i += stride) {
        const float v = src[i];
        if (isfinite(v) && (best_i < 0 || v > best_v || (v == best_v && int32_t(i) < best_i))) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        const u64 slot = u64(row) * u64(args.n_blocks) + u64(blockIdx.x);
        part_val[slot] = fv;
        part_idx[slot] = fi;
    }
}

// Stage 2: Grid (rows, 1, 1), Block (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64) kernel_nemochonk_argmax_f32_stage2(
    nc_args_argmax_stage args,
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ picks
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 tid = threadIdx.x;
    __shared__ float s_val[64];
    __shared__ int32_t s_idx[64];
    float v = -INFINITY;
    int32_t idx = -1;
    const u64 base = u64(row) * u64(args.n_blocks);
    for (u32 i = tid; i < args.n_blocks; i += blockDim.x) {
        const float ov = part_val[base + i];
        const int32_t oi = part_idx[base + i];
        if (oi >= 0 && (idx < 0 || ov > v || (ov == v && oi < idx))) {
            v = ov;
            idx = oi;
        }
    }
    s_val[tid] = v;
    s_idx[tid] = idx;
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 i = 0u; i < blockDim.x; ++i) {
            const float ov = s_val[i];
            const int32_t oi = s_idx[i];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        picks[row] = fi;
    }
}

// One warp per head. Cooperatively decode each key/value once for all
// heads. Splitting the keys over grid.y keeps the device busy even for one
// query row, including graph replays where the sequence length lives on device.
__device__ __forceinline__ void nc_mqa_sharedkv(
    u32 heads, u32 topk, float scale, u32 seq_len, bool fp8,
    const float* __restrict__ q, const void* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices, float* __restrict__ out,
    float* __restrict__ partial_ml
) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 h = tid >> 5u;
    const u32 lane = tid & 31u;
    const bool dense = seq_len <= topk;
    const u32 steps = min(seq_len, topk);
    const u32 chunk = (steps + gridDim.y - 1u) / gridDim.y;
    const u32 start = blockIdx.y * chunk;
    const u32 end = min(start + chunk, steps);
    const u64 head = u64(row) * heads + h;
    const int32_t* idx = topk_indices + u64(row) * topk;
    __shared__ float kv[8][512];
    __shared__ u32 valid[8];
    float qr[8], acc[8] = {};
    if (h < heads) {
        #pragma unroll
        for (u32 c = 0; c < 8u; ++c) qr[c] = q[head * 256u + c * 32u + lane];
    }
    float peak = -INFINITY;
    float mass = 0.f;
    for (u32 base = start; base < end; base += 8u) {
        const u32 tile = min(end - base, 8u);
        for (u32 t = 0; t < tile; ++t) {
            const u32 key = dense ? base + t : u32(__ldg(idx + base + t));
            if (tid == t) valid[t] = key < seq_len;
            if (key < seq_len) {
                if (fp8) {
                    const u8* src = static_cast<const u8*>(kv_cache) + u64(key) * NC_FP8_KV_ROW_BYTES;
                    const float sc = __ldg(reinterpret_cast<const float*>(src + 512u) + (tid >> 7u));
                    kv[t][tid] = nc_e4m3_to_f32(__ldg(src + tid)) * sc;
                } else {
                    const u16* src = static_cast<const u16*>(kv_cache) + u64(key) * 512u;
                    kv[t][tid] = nc_bf16_to_f32(__ldg(src + tid));
                }
            }
        }
        __syncthreads();
        if (h < heads) {
            for (u32 t = 0; t < tile; ++t) {
                if (!valid[t]) continue;
                float dot = 0.f;
                #pragma unroll
                for (u32 c = 0; c < 8u; ++c) dot = fmaf(qr[c], kv[t][c * 32u + lane], dot);
                const float score = nc_warp_sum_all(dot) * scale;
                const float next = fmaxf(peak, score);
                const float alpha = (peak == -INFINITY) ? 0.f : expf(peak - next);
                const float p = expf(score - next);
                mass = mass * alpha + p;
                peak = next;
                #pragma unroll
                for (u32 c = 0; c < 8u; ++c) {
                    acc[c] = fmaf(p, kv[t][256u + c * 32u + lane], acc[c] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (h >= heads) return;
    // Empty splits publish zero mass so the reduction can safely ignore them.
    const u64 slot = head * gridDim.y + blockIdx.y;
    if (partial_ml && !lane) {
        partial_ml[2 * slot] = peak;
        partial_ml[2 * slot + 1] = mass;
    }
    const float norm = partial_ml ? 1.f : (mass > 0.f ? 1.f / mass : 0.f);
    #pragma unroll
    for (u32 c = 0; c < 8u; ++c) out[slot * 256u + c * 32u + lane] = acc[c] * norm;
}

// Shared-KV 16-head Sparse MQA FP8 attention (`head_dim == 256`, `n_heads == 16`).
// All 16 Q heads run in one 512-thread block (16 warps), cooperatively loading and
// decoding each 528-byte KV row ONCE into shared memory (16x less KV DRAM traffic!).
// Grid: (rows, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_mqa_fp8_attn_sharedkv(
    nc_args_mqa_sharedkv args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    const u32* __restrict__ pos_dev,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 pos0 = args.use_pos_dev ? pos_dev[0] + args.pos_offset : args.pos0;
    const u32 seq_len = pos0 + row + 1u;
    nc_mqa_sharedkv(args.n_heads, args.topk, args.scale, seq_len, true,
                    q, kv_cache, topk_indices, out, nullptr);
}

// Device-position wrappers for CUDA Graph capture (KV write, indexer K write, BF16 MQA).
extern "C" __global__ void kernel_nemochonk_mqa_fp8_kv_write_dpos(
    nc_args_kv_write_dpos args,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const u32* __restrict__ pos_dev,
    u8* __restrict__ kv_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 slot = pos_dev[0] + args.pos_offset + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_max[4];
    const u32 D = args.head_dim;
    const u32 G = 128u;
    u8* __restrict__ dst = kv_cache + u64(slot) * u64(NC_FP8_KV_ROW_BYTES);
    float* __restrict__ scales = reinterpret_cast<float*>(dst + 2u * D);
    for (u32 part = 0u; part < 2u; ++part) {
        const float* __restrict__ src = (part == 0u ? k : v) + u64(row) * u64(D);
        for (u32 g = 0u; g < 2u; ++g) {
            const float val = src[g * G + tid];
            float amax = nc_warp_max_all(fabsf(val));
            if (lane == 0u) s_max[warp] = amax;
            __syncthreads();
            if (warp == 0u) {
                float m = (lane < 4u) ? s_max[lane] : 0.0f;
                m = nc_warp_max_all(m);
                if (lane == 0u) s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
            }
            __syncthreads();
            const float scale = s_max[0];
            const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
            dst[part * D + g * G + tid] = nc_f32_to_e4m3(val * inv_scale);
            if (tid == 0u) scales[part * 2u + g] = scale;
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_nemochonk_idx_k_cache_write_dpos(
    nc_args_kv_write_dpos args,
    const float* __restrict__ k,
    const u16* __restrict__ norm_w,
    const u16* __restrict__ norm_b,
    const u32* __restrict__ pos_dev,
    u8* __restrict__ k_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const u32 slot = pos_dev[0] + args.pos_offset + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_buf[4];
    __shared__ float s_norm[256];
    const float* __restrict__ src = k + u64(row) * u64(args.head_dim);
    float sum_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) sum_v += src[d];
    sum_v = nc_warp_sum(sum_v);
    if (lane == 0u) s_buf[warp] = sum_v;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) s_buf[0] = tot / float(args.head_dim);
    }
    __syncthreads();
    const float mean = s_buf[0];
    float var_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        const float diff = src[d] - mean;
        var_v = fmaf(diff, diff, var_v);
    }
    var_v = nc_warp_sum(var_v);
    if (lane == 0u) s_buf[warp] = var_v;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) s_buf[0] = rsqrtf(tot / float(args.head_dim) + args.eps);
    }
    __syncthreads();
    const float rstd = s_buf[0];
    float amax = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        float y = (src[d] - mean) * rstd * nc_bf16_to_f32(norm_w[d]) + nc_bf16_to_f32(norm_b[d]);
        y = nc_bf16_to_f32(nc_f32_to_bf16(y));
        s_norm[d] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) s_buf[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) s_buf[0] = nc_pow2_ceil_scale(m, args.amax_floor);
    }
    __syncthreads();
    const float scale = s_buf[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const u64 row_stride = u64(args.head_dim) + 4u;
    u8* __restrict__ dst = k_cache + u64(slot) * row_stride;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        dst[d] = nc_f32_to_e4m3(s_norm[d] * inv_scale);
    }
    if (tid == 0u) {
        *reinterpret_cast<float*>(dst + args.head_dim) = scale;
    }
}

extern "C" __global__ void kernel_nemochonk_mqa_bf16_kv_write_dpos(
    nc_args_kv_write_dpos args,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const u32* __restrict__ pos_dev,
    u16* __restrict__ kv_cache
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 slot = pos_dev[0] + args.pos_offset + row;
    if (slot >= args.kv_cap) return;
    const u32 D = args.head_dim;
    u16* __restrict__ dst = kv_cache + u64(slot) * u64(2u * D);
    const float* __restrict__ k_row = k + u64(row) * u64(D);
    const float* __restrict__ v_row = v + u64(row) * u64(D);
    for (u32 d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = nc_f32_to_bf16(k_row[d]);
        dst[D + d] = nc_f32_to_bf16(v_row[d]);
    }
}

extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_mqa_bf16_attn_sharedkv(
    nc_args_mqa_sharedkv args,
    const float* __restrict__ q,
    const u16* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    const u32* __restrict__ pos_dev,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 pos0 = args.use_pos_dev ? pos_dev[0] + args.pos_offset : args.pos0;
    const u32 seq_len = pos0 + row + 1u;
    nc_mqa_sharedkv(args.n_heads, args.topk, args.scale, seq_len, false,
                    q, kv_cache, topk_indices, out, nullptr);
}

// ---- 8b. Fused 3-in-1 GDP Conv1d + Recurrence with Inline Rollback Snaps ---

// Single-launch Q+K+V causal conv1d + SiLU with optional per-row lag snapshots
// for speculative verification (`rows <= 4`, `save_snaps != 0` writes rows `0..rows-2`
// into contiguous `[max_depth, lags, channels]` snapshot buffers).
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_silu_qkv_snap(
    nc_args_gdp_conv_qkv_snap args,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const u16* __restrict__ q_w,
    const u16* __restrict__ k_w,
    const u16* __restrict__ v_w,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    float* __restrict__ q_snaps,
    float* __restrict__ k_snaps,
    float* __restrict__ v_snaps
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total) return;

    const float* src;
    const u16* w;
    float* state;
    float* dst;
    float* snaps;
    u32 ch;
    u32 c;
    if (gid < args.q_channels) {
        src = q_src; w = q_w; state = q_state; dst = q_dst; snaps = q_snaps; ch = args.q_channels; c = gid;
    } else if (gid < qk) {
        src = k_src; w = k_w; state = k_state; dst = k_dst; snaps = k_snaps; ch = args.k_channels; c = gid - args.q_channels;
    } else {
        src = v_src; w = v_w; state = v_state; dst = v_dst; snaps = v_snaps; ch = args.v_channels; c = gid - qk;
    }

    const u32 k = args.kernel_size;
    const u32 lags = k - 1u;
    const u64 snap_stride = u64(lags) * u64(ch);

    float wt[NC_MAX_CONV_K];
    float st[NC_MAX_CONV_K];
    const u16* __restrict__ w_row = w + u64(c) * u64(k);
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        wt[j] = (j < k) ? nc_bf16_to_f32(w_row[j]) : 0.0f;
        st[j] = (j < lags) ? state[u64(j) * u64(ch) + c] : 0.0f;
    }

    for (u32 t = 0u; t < args.rows; ++t) {
        const float xv = src[u64(t) * u64(ch) + c];
        float acc = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
            if (j < lags) acc = fmaf(st[j], wt[j], acc);
            else if (j == lags) acc = fmaf(xv, wt[j], acc);
        }
        dst[u64(t) * u64(ch) + c] = nc_silu(acc);

        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K - 1u; ++j) {
            if (j + 1u < lags) st[j] = st[j + 1u];
            else if (j + 1u == lags) st[j] = xv;
        }

        if (args.save_snaps != 0u && t + 1u < args.rows) {
            float* __restrict__ sp = snaps + u64(t) * snap_stride;
            #pragma unroll
            for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
                if (j < lags) sp[u64(j) * u64(ch) + c] = st[j];
            }
        }
    }

    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) state[u64(j) * u64(ch) + c] = st[j];
    }
}

// Single-launch multi-Householder GDP recurrence writing inline rollback snapshots
// for rows `0..rows-2` into contiguous `state_snaps[max_depth, n_heads, v_dim, qk_dim]`.
// Grid: (v_dim.div_ceil(4), n_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_gdp_recurrence_snap(
    nc_args_gdp_rec_snap args,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ state_snaps,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v_row = blockIdx.x * 4u + warp;
    const u32 h = blockIdx.y;
    if (h >= args.n_heads || v_row >= args.v_dim) return;

    const u32 K = args.qk_dim;
    const u32 V = args.v_dim;
    const u32 H = args.n_heads;
    const u32 U = args.num_householder;
    const float neg_exp_a = -expf(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);
    const u64 row_off = (u64(h) * u64(V) + u64(v_row)) * u64(K);
    const u64 state_elems = u64(H) * u64(V) * u64(K);
    float* __restrict__ s_ptr = state + row_off;

    float s_reg[8];
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        s_reg[c] = (idx < K) ? s_ptr[idx] : 0.0f;
    }

    for (u32 t = 0u; t < args.rows; ++t) {
        const float d_logit = decay_in[u64(t) * u64(H) + h];
        const float log_g = neg_exp_a * nc_softplus(d_logit + bias_h);
        const float decay = expf(log_g);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) s_reg[c] *= decay;

        const u64 kv_tok_h = u64(t) * u64(H) + u64(h);
        for (u32 u = 0u; u < U; ++u) {
            const float* __restrict__ k_ptr = k + (kv_tok_h * u64(U) + u64(u)) * u64(K);
            float k_reg[8];
            float k_ss = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                const float kv = (idx < K) ? k_ptr[idx] : 0.0f;
                k_reg[c] = kv;
                k_ss = fmaf(kv, kv, k_ss);
            }
            const float k_inv = rsqrtf(nc_warp_sum_all(k_ss) + args.eps);
            float pred_v = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                k_reg[c] *= k_inv;
                pred_v = fmaf(s_reg[c], k_reg[c], pred_v);
            }
            pred_v = nc_warp_sum_all(pred_v);
            const float v_val = v[(kv_tok_h * u64(U) + u64(u)) * u64(V) + v_row];
            const float beta = nc_sigmoid(beta_in[kv_tok_h * u64(U) + u64(u)]);
            const float delta = beta * (v_val - pred_v);
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) s_reg[c] = fmaf(delta, k_reg[c], s_reg[c]);
        }

        const float* __restrict__ q_ptr = q + kv_tok_h * u64(K);
        float q_reg[8];
        float q_ss = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const u32 idx = c * 32u + lane;
            const float qv = (idx < K) ? q_ptr[idx] : 0.0f;
            q_reg[c] = qv;
            q_ss = fmaf(qv, qv, q_ss);
        }
        const float q_inv = rsqrtf(nc_warp_sum_all(q_ss) + args.eps) * args.q_scale;
        float o_val = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) o_val = fmaf(s_reg[c], q_reg[c] * q_inv, o_val);
        o_val = nc_warp_sum(o_val);
        if (lane == 0u) out[kv_tok_h * u64(V) + v_row] = o_val;

        if (args.save_snaps != 0u && t + 1u < args.rows) {
            float* __restrict__ sp = state_snaps + u64(t) * state_elems + row_off;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                if (idx < K) sp[idx] = s_reg[c];
            }
        }
    }

    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        if (idx < K) s_ptr[idx] = s_reg[c];
    }
}

// ---- 8c. Bit-Exact Compacted Grouped MXFP4 W1 + Column-Major Sparse W2 -----

// Compacted grouped MXFP4 W1 + Clamped-ReLU^2 + zero-atomic 32-bit active mask.
// Uses native Blackwell `cvt.rn.f16x2.e2m1x2` + `__hfma2` inside each 32-element
// MXFP4 block (exact E2M1 in FP16, FP32 block scale + FP32 accumulation across blocks),
// with padded bank-conflict-free `__half2` SMEM staging tiled in groups of 4 tokens.
// Grid: (max_out_dim.div_ceil(32), max_items, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_mxfp4_w1_compact_grouped(
    nc_args_moe_w1_compact args,
    const float* __restrict__ x,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ act_out,
    u32* __restrict__ act_mask
) {
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 word_idx = blockIdx.x;
    const u32 j0 = word_idx * 32u;
    const u32 tid = threadIdx.x;
    const u32 sub_wid = tid >> 3u;   // 0..31 (row within this 32-neuron tile)
    const u32 sub_lane = tid & 7u;   // 0..7  (each lane handles stride-8 MXFP4 blocks)
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 cnt = item.count;

    // If this entire 32-neuron word lies past `em.n_live`, clear mask and exit immediately.
    if (j0 >= em.n_live) {
        if (tid < cnt) {
            const u32 p = sorted_pairs[item.start + tid];
            act_mask[u64(p) * u64(args.mask_words) + word_idx] = 0u;
        }
        return;
    }

    __shared__ u32 s_pairs[NC_MOE_GROUP_ROWS];
    // Up to 24 blocks of 32 floats (768 dims) padded to stride 34 (8B-aligned, zero bank conflicts).
    __shared__ float s_x[4][24 * 34];
    __shared__ u32 s_masks[4][8];

    if (tid < cnt) {
        s_pairs[tid] = sorted_pairs[item.start + tid];
    }
    __syncthreads();

    const u32 j = j0 + sub_wid;
    const bool live = (j < em.n_live);
    const u32 k_blocks = args.in_dim >> 5u;
    const bool use_smem = (args.in_dim <= 768u) && ((args.in_dim & 31u) == 0u);
    const u64 abs_row = u64(em.offset) + u64(j);
    const uint4* __restrict__ wp =
        live ? reinterpret_cast<const uint4*>(w1_compact + abs_row * u64(args.in_dim >> 1u)) : nullptr;
    const u8* __restrict__ sp = live ? (s1_compact + abs_row * u64(k_blocks)) : nullptr;

    for (u32 t0 = 0u; t0 < cnt; t0 += 4u) {
        const u32 tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        if (use_smem) {
            const u32 half_in = args.in_dim >> 1u;
            for (u32 r = 0u; r < tc; ++r) {
                const float* __restrict__ xr = x + u64(s_pairs[t0 + r] / args.top_k) * u64(args.in_dim);
                for (u32 i = tid; i < half_in; i += 256u) {
                    const float2 v = __ldg(reinterpret_cast<const float2*>(xr + i * 2u));
                    const u32 blk = i >> 4u;
                    const u32 sub = i & 15u;
                    *reinterpret_cast<float2*>(&s_x[r][blk * 34u + sub * 2u]) = v;
                }
            }
            __syncthreads();
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (live) {
            if (use_smem) {
                #pragma unroll
                for (u32 b = sub_lane; b < k_blocks; b += 8u) {
                    const uint4 wv = wp[b];
                    const float sc = nc_ue8m0_to_f32(__ldg(sp + b));
                    const u32 off = b * 34u;
                    const u32 words[4] = {wv.x, wv.y, wv.z, wv.w};
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = words[u];
                        const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk & 0xFFu));
                        const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk >> 8u) & 0xFFu));
                        const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk >> 16u) & 0xFFu));
                        const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk >> 24u));
                        const u32 uo = off + u * 8u;
                        #define NC_W1_F32_ROW(R, BD) do { \
                            const float2* xp = reinterpret_cast<const float2*>(&s_x[(R)][uo]); \
                            const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                            (BD) = fmaf(f0.x, x0.x, (BD)); (BD) = fmaf(f0.y, x0.y, (BD)); \
                            (BD) = fmaf(f1.x, x1.x, (BD)); (BD) = fmaf(f1.y, x1.y, (BD)); \
                            (BD) = fmaf(f2.x, x2.x, (BD)); (BD) = fmaf(f2.y, x2.y, (BD)); \
                            (BD) = fmaf(f3.x, x3.x, (BD)); (BD) = fmaf(f3.y, x3.y, (BD)); \
                        } while (0)
                        NC_W1_F32_ROW(0, b0);
                        if (tc > 1u) { NC_W1_F32_ROW(1, b1); }
                        if (tc > 2u) { NC_W1_F32_ROW(2, b2); }
                        if (tc > 3u) { NC_W1_F32_ROW(3, b3); }
                        #undef NC_W1_F32_ROW
                    }
                    acc[0] = fmaf(b0, sc, acc[0]);
                    if (tc > 1u) acc[1] = fmaf(b1, sc, acc[1]);
                    if (tc > 2u) acc[2] = fmaf(b2, sc, acc[2]);
                    if (tc > 3u) acc[3] = fmaf(b3, sc, acc[3]);
                }
            } else {
                for (u32 b = sub_lane; b < k_blocks; b += 8u) {
                    const uint4 wv = wp[b];
                    const float sc = nc_ue8m0_to_f32(__ldg(sp + b));
                    const u32 col0 = b * 32u;
                    const u32 words[4] = {wv.x, wv.y, wv.z, wv.w};
                    float bd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = words[u];
                        const float2 f01 = __half22float2(nc_e2m1x2_to_h2(pk & 0xFFu));
                        const float2 f23 = __half22float2(nc_e2m1x2_to_h2((pk >> 8u) & 0xFFu));
                        const float2 f45 = __half22float2(nc_e2m1x2_to_h2((pk >> 16u) & 0xFFu));
                        const float2 f67 = __half22float2(nc_e2m1x2_to_h2(pk >> 24u));
                        const u32 off = col0 + u * 8u;
                        for (u32 r = 0u; r < tc; ++r) {
                            const float* __restrict__ xr = x + u64(s_pairs[t0 + r] / args.top_k) * u64(args.in_dim) + off;
                            const float4 xa = __ldg(reinterpret_cast<const float4*>(xr));
                            const float4 xb = __ldg(reinterpret_cast<const float4*>(xr + 4u));
                            float d = bd[r];
                            d = fmaf(f01.x, xa.x, d); d = fmaf(f01.y, xa.y, d);
                            d = fmaf(f23.x, xa.z, d); d = fmaf(f23.y, xa.w, d);
                            d = fmaf(f45.x, xb.x, d); d = fmaf(f45.y, xb.y, d);
                            d = fmaf(f67.x, xb.z, d); d = fmaf(f67.y, xb.w, d);
                            bd[r] = d;
                        }
                    }
                    for (u32 r = 0u; r < tc; ++r) acc[r] = fmaf(bd[r], sc, acc[r]);
                }
            }
        }

        for (u32 r = 0u; r < tc; ++r) {
            float s = acc[r];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            u32 bit = 0u;
            if (live && sub_lane == 0u) {
                const float act_v = nc_clamped_relu2(s, args.clamp_scale);
                act_out[u64(s_pairs[t0 + r]) * u64(args.max_out_dim) + j] = act_v;
                if (act_v > 0.0f) {
                    bit = 1u << sub_wid;
                }
            }
            u32 wmask = bit;
            wmask |= __shfl_xor_sync(0xFFFFFFFFu, wmask, 8);
            wmask |= __shfl_xor_sync(0xFFFFFFFFu, wmask, 16);
            if (lane == 0u) {
                s_masks[r][warp] = wmask;
            }
        }
        __syncthreads();

        if (tid < tc) {
            u32 full_mask = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                full_mask |= s_masks[tid][w];
            }
            act_mask[u64(s_pairs[t0 + tid]) * u64(args.mask_words) + word_idx] = full_mask;
        }
        __syncthreads();
    }
}

// Column-major dynamic-sparse grouped MXFP4 W2 skipping BOTH static dead columns
// (already removed from `w2_col`) AND dynamic exact-zero Clamped-ReLU^2 activations!
// Block owns 256 output rows `[r0 .. r0 + 256)` across 16 warps (512 threads); each
// lane owns 8 consecutive output rows (`u32` = 4B/lane = exact 128B cache line per warp,
// `uint2` scales = 8B/lane = 256B/warp) using Blackwell single-cycle `cvt.rn.f16x2.e2m1x2`,
// with a low-register `cnt == 1` fast path for decode/verify single-token experts.
// Grid: (out_dim.div_ceil(256), max_items, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_moe_mxfp4_w2_colmajor_sparse(
    nc_args_moe_w2_sparse args,
    const float* __restrict__ act,
    const u32* __restrict__ act_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;  // 0..15
    const u32 lane = tid & 31u;
    const u32 r0 = blockIdx.x * 256u;
    const u32 cnt = item.count;
    const u32 col_bytes = args.out_dim >> 1u;

    __shared__ u32 s_pairs[NC_MOE_GROUP_ROWS];
    __shared__ u32 s_cmask[128];
    __shared__ float s_red[16][256];

    if (tid < cnt) {
        s_pairs[tid] = sorted_pairs[item.start + tid];
    }
    __syncthreads();

    const u32 n_live_words = (em.n_live + 31u) >> 5u;
    const u32 row_base = r0 + lane * 8u;
    const bool valid_lane = (row_base < args.out_dim);
    const u64 exp_s2_base = u64(item.expert) * u64(args.orig_k_blocks) * u64(args.out_dim);
    const u32 w_start = (warp * n_live_words) >> 4u;
    const u32 w_end = ((warp + 1u) * n_live_words) >> 4u;

    if (cnt == 1u) {
        const u32 pair0 = s_pairs[0];
        const float* __restrict__ act_row = act + u64(pair0) * u64(args.max_in_dim);
        const u32* __restrict__ mask_row = act_mask + u64(pair0) * u64(args.mask_words);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        u32 cached_blk = 0xFFFFFFFFu;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;

        for (u32 wi = w_start; wi < w_end; ++wi) {
            u32 m = __ldg(mask_row + wi);
            while (m != 0u) {
                const u32 bit = u32(__ffs(int(m)) - 1);
                m &= (m - 1u);
                const u32 j = wi * 32u + bit;
                const u64 abs_col = u64(em.offset) + u64(j);
                const u32 orig_blk = u32(__ldg(live_blk_idx + abs_col));
                if (orig_blk != cached_blk && valid_lane) {
                    cached_blk = orig_blk;
                    const uint2 s8 = *reinterpret_cast<const uint2*>(
                        s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + row_base
                    );
                    sc0 = nc_ue8m0_to_f32(s8.x & 0xFFu);
                    sc1 = nc_ue8m0_to_f32((s8.x >> 8u) & 0xFFu);
                    sc2 = nc_ue8m0_to_f32((s8.x >> 16u) & 0xFFu);
                    sc3 = nc_ue8m0_to_f32(s8.x >> 24u);
                    sc4 = nc_ue8m0_to_f32(s8.y & 0xFFu);
                    sc5 = nc_ue8m0_to_f32((s8.y >> 8u) & 0xFFu);
                    sc6 = nc_ue8m0_to_f32((s8.y >> 16u) & 0xFFu);
                    sc7 = nc_ue8m0_to_f32(s8.y >> 24u);
                }
                if (valid_lane) {
                    const float a = __ldg(act_row + j);
                    const u32 pk32 = nc_ld_cs_u32(reinterpret_cast<const u32*>(
                        w2_col + abs_col * u64(col_bytes) + (row_base >> 1u)
                    ));
                    const float2 f01 = __half22float2(nc_e2m1x2_to_h2(pk32 & 0xFFu));
                    const float2 f23 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 8u) & 0xFFu));
                    const float2 f45 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 16u) & 0xFFu));
                    const float2 f67 = __half22float2(nc_e2m1x2_to_h2(pk32 >> 24u));
                    a0 = fmaf(a, f01.x * sc0, a0);
                    a1 = fmaf(a, f01.y * sc1, a1);
                    a2 = fmaf(a, f23.x * sc2, a2);
                    a3 = fmaf(a, f23.y * sc3, a3);
                    a4 = fmaf(a, f45.x * sc4, a4);
                    a5 = fmaf(a, f45.y * sc5, a5);
                    a6 = fmaf(a, f67.x * sc6, a6);
                    a7 = fmaf(a, f67.y * sc7, a7);
                }
            }
        }
        if (valid_lane) {
            s_red[warp][lane * 8u + 0u] = a0;
            s_red[warp][lane * 8u + 1u] = a1;
            s_red[warp][lane * 8u + 2u] = a2;
            s_red[warp][lane * 8u + 3u] = a3;
            s_red[warp][lane * 8u + 4u] = a4;
            s_red[warp][lane * 8u + 5u] = a5;
            s_red[warp][lane * 8u + 6u] = a6;
            s_red[warp][lane * 8u + 7u] = a7;
        }
        __syncthreads();
        if (tid < 256u && (r0 + tid) < args.out_dim) {
            float sum = 0.0f;
            #pragma unroll
            for (u32 w = 0u; w < 16u; ++w) {
                sum += s_red[w][tid];
            }
            slots_out[u64(pair0) * u64(args.out_dim) + r0 + tid] = sum;
        }
        return;
    }

    for (u32 t0 = 0u; t0 < cnt; t0 += 4u) {
        const u32 tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        if (tid < n_live_words) {
            u32 cm = 0u;
            for (u32 r = 0u; r < tc; ++r) {
                cm |= act_mask[u64(s_pairs[t0 + r]) * u64(args.mask_words) + tid];
            }
            s_cmask[tid] = cm;
        }
        __syncthreads();

        float acc[4][8];
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (u32 o = 0u; o < 8u; ++o) acc[r][o] = 0.0f;
        }

        u32 cached_blk = 0xFFFFFFFFu;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;

        for (u32 wi = w_start; wi < w_end; ++wi) {
            u32 m = s_cmask[wi];
            while (m != 0u) {
                const u32 bit = u32(__ffs(int(m)) - 1);
                m &= (m - 1u);
                const u32 j = wi * 32u + bit;
                const u64 abs_col = u64(em.offset) + u64(j);
                const u32 orig_blk = u32(__ldg(live_blk_idx + abs_col));
                if (orig_blk != cached_blk && valid_lane) {
                    cached_blk = orig_blk;
                    const uint2 s8 = *reinterpret_cast<const uint2*>(
                        s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + row_base
                    );
                    sc0 = nc_ue8m0_to_f32(s8.x & 0xFFu);
                    sc1 = nc_ue8m0_to_f32((s8.x >> 8u) & 0xFFu);
                    sc2 = nc_ue8m0_to_f32((s8.x >> 16u) & 0xFFu);
                    sc3 = nc_ue8m0_to_f32(s8.x >> 24u);
                    sc4 = nc_ue8m0_to_f32(s8.y & 0xFFu);
                    sc5 = nc_ue8m0_to_f32((s8.y >> 8u) & 0xFFu);
                    sc6 = nc_ue8m0_to_f32((s8.y >> 16u) & 0xFFu);
                    sc7 = nc_ue8m0_to_f32(s8.y >> 24u);
                }
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                float w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
                if (valid_lane) {
                    const u32 pk32 = nc_ld_cs_u32(reinterpret_cast<const u32*>(
                        w2_col + abs_col * u64(col_bytes) + (row_base >> 1u)
                    ));
                    const float2 f01 = __half22float2(nc_e2m1x2_to_h2(pk32 & 0xFFu));
                    const float2 f23 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 8u) & 0xFFu));
                    const float2 f45 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 16u) & 0xFFu));
                    const float2 f67 = __half22float2(nc_e2m1x2_to_h2(pk32 >> 24u));
                    w0 = f01.x * sc0; w1 = f01.y * sc1;
                    w2 = f23.x * sc2; w3 = f23.y * sc3;
                    w4 = f45.x * sc4; w5 = f45.y * sc5;
                    w6 = f67.x * sc6; w7 = f67.y * sc7;
                }
                for (u32 r = 0u; r < tc; ++r) {
                    const float a = __ldg(act + u64(s_pairs[t0 + r]) * u64(args.max_in_dim) + j);
                    if (a != 0.0f) {
                        acc[r][0] = fmaf(a, w0, acc[r][0]);
                        acc[r][1] = fmaf(a, w1, acc[r][1]);
                        acc[r][2] = fmaf(a, w2, acc[r][2]);
                        acc[r][3] = fmaf(a, w3, acc[r][3]);
                        acc[r][4] = fmaf(a, w4, acc[r][4]);
                        acc[r][5] = fmaf(a, w5, acc[r][5]);
                        acc[r][6] = fmaf(a, w6, acc[r][6]);
                        acc[r][7] = fmaf(a, w7, acc[r][7]);
                    }
                }
            }
        }

        for (u32 r = 0u; r < tc; ++r) {
            if (valid_lane) {
                #pragma unroll
                for (u32 o = 0u; o < 8u; ++o) {
                    s_red[warp][lane * 8u + o] = acc[r][o];
                }
            }
            __syncthreads();
            if (tid < 256u && (r0 + tid) < args.out_dim) {
                float sum = 0.0f;
                #pragma unroll
                for (u32 w = 0u; w < 16u; ++w) {
                    sum += s_red[w][tid];
                }
                slots_out[u64(s_pairs[t0 + r]) * u64(args.out_dim) + r0 + tid] = sum;
            }
            __syncthreads();
        }
    }
}

// ---- 8d. Lossless 2-Stage Cauchy-Schwarz Q4 Target LM Head & Q2 Draft Head --

// Packs BF16 `lm_head[vocab, in_dim]` (in_dim % 64 == 0) into:
// - `q4_out`: `[vocab, in_dim / 2]` U8 (per-64 symmetric signed int4 biased by +8 -> [1..15])
// - `s4_out`: `[vocab, in_dim / 64]` U16 (FP16 block scale)
// - `err_norm_out`: `[vocab, 2]` F32 (`(||w - w_hat||_2, ||w_hat||_2)` for exact Cauchy-Schwarz)
// - `q2_out`: `[vocab, in_dim / 8]` U8 (1-bit binary sign shadow for MTP draft screening)
// - `s2_out`: `[vocab]` U16 (per-row FP16 `mean(|w_v|)` scale for 1-bit draft screening)
// Grid: (vocab.div_ceil(4), 1, 1), Block: (128, 1, 1) -> 1 warp per vocab row.
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_lm_head_pack_shadows(
    nc_args_lm_pack args,
    const u16* __restrict__ w_bf16,
    u8* __restrict__ q4_out,
    u16* __restrict__ s4_out,
    float* __restrict__ err_norm_out,
    u8* __restrict__ q2_out,
    u16* __restrict__ s2_out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v = blockIdx.x * 4u + warp;
    if (v >= args.vocab) return;

    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u; // D / 64
    const u16* __restrict__ w_row = w_bf16 + u64(v) * u64(D);
    u8* __restrict__ q4_row = q4_out + u64(v) * u64(D >> 1u);
    u16* __restrict__ s4_row = s4_out + u64(v) * u64(n_blk);
    u8* __restrict__ q1_row = q2_out + u64(v) * u64(D >> 3u);

    float row_err_sq = 0.0f;
    float row_what_sq = 0.0f;
    float row_abs_sum = 0.0f;
    for (u32 b = 0u; b < n_blk; ++b) {
        const u32 base = b * 64u;
        // 32 lanes each own 2 elements: base + 2*lane and base + 2*lane + 1.
        const float w0 = nc_bf16_to_f32(w_row[base + lane * 2u]);
        const float w1 = nc_bf16_to_f32(w_row[base + lane * 2u + 1u]);
        const float aw0 = fabsf(w0);
        const float aw1 = fabsf(w1);
        row_abs_sum += aw0 + aw1;
        const float amax = nc_warp_max_all(fmaxf(aw0, aw1));

        // Q4 symmetric: step = amax / 7.0f
        const u16 s4_h = nc_f32_to_fp16(amax * (1.0f / 7.0f));
        const float s4 = nc_fp16_to_f32(s4_h);
        const float inv_s4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;
        int q0 = __float2int_rn(w0 * inv_s4);
        int q1 = __float2int_rn(w1 * inv_s4);
        q0 = (q0 < -7) ? -7 : ((q0 > 7) ? 7 : q0);
        q1 = (q1 < -7) ? -7 : ((q1 > 7) ? 7 : q1);
        q4_row[b * 32u + lane] = u8(((q0 + 8) & 0xFu) | (((q1 + 8) & 0xFu) << 4u));
        if (lane == 0u) s4_row[b] = s4_h;

        const float wh0 = float(q0) * s4;
        const float wh1 = float(q1) * s4;
        const float d0 = w0 - wh0;
        const float d1 = w1 - wh1;
        row_err_sq = fmaf(d0, d0, fmaf(d1, d1, row_err_sq));
        row_what_sq = fmaf(wh0, wh0, fmaf(wh1, wh1, row_what_sq));

        // 1-bit binary sign packing (bit k = 1 iff w[k] >= 0.0f): 4 lanes -> 1 byte (8 bits).
        const u32 pair0 = ((w0 >= 0.0f) ? 1u : 0u) | ((w1 >= 0.0f) ? 2u : 0u);
        const u32 pair1 = __shfl_down_sync(0xFFFFFFFFu, pair0, 1);
        const u32 pair2 = __shfl_down_sync(0xFFFFFFFFu, pair0, 2);
        const u32 pair3 = __shfl_down_sync(0xFFFFFFFFu, pair0, 3);
        if ((lane & 3u) == 0u) {
            q1_row[b * 8u + (lane >> 2u)] = u8(pair0 | (pair1 << 2u) | (pair2 << 4u) | (pair3 << 6u));
        }
    }

    row_err_sq = nc_warp_sum(row_err_sq);
    row_what_sq = nc_warp_sum(row_what_sq);
    row_abs_sum = nc_warp_sum(row_abs_sum);
    if (lane == 0u) {
        // Store `(||w - w_hat||_2, ||w_hat||_2)` as `float2` for exact triangle-inequality
        // Cauchy-Schwarz bounds with int8-quantized `x_hat` (`__dp4a`).
        err_norm_out[u64(v) * 2u + 0u] = sqrtf(row_err_sq) * 1.001f + 1e-4f;
        err_norm_out[u64(v) * 2u + 1u] = sqrtf(row_what_sq) * 1.001f + 1e-4f;
        s2_out[v] = nc_f32_to_fp16(row_abs_sum / float(D));
    }
}

// Per-row packed `x_quant` stride (in `u32` words) for `D <= 4096` (`n_blk <= 64`):
//   [0]:     float norm_x    (||x||_2)
//   [1]:     float err_x     (||x - x_hat||_2)
//   [16..80]:  float sx[64]        (per-64-block scale)
//   [80..208]: int32_t bx_half[128] (exact 8 * sum_{32 elems} qx for unsigned-biased Q4 dp4a)
//   [256..1280]: int32_t qx[1024]  (packed int8x4 quantized x)
static constexpr u32 NC_LM_XPACK_STRIDE = 1280u;

// Quantizes each row `x[r, 0..in_dim]` to per-64-block signed int8 `qx`, computes exact
// `norm_x = ||x||_2`, `err_x = ||x - x_hat||_2`, half-block bias sums `bx_half`, and resets
// screening accumulators for `rows <= 4`.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_prep_rows(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    u32* __restrict__ x_pack,
    u32* __restrict__ best_lb_ord,
    u64* __restrict__ best_approx_pair,
    u32* __restrict__ surv_count
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 sw = tid >> 4u; // 0..15 sub-warps of 16 lanes
    const u32 sl = tid & 15u; // 0..15 lanes (4 floats/lane = 64 floats/sub-warp)
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u;

    __shared__ float s_nx[16];
    __shared__ float s_ex[16];

    const float* __restrict__ xr = x + u64(row) * u64(D);
    u32* __restrict__ xp = x_pack + u64(row) * u64(NC_LM_XPACK_STRIDE);
    float* __restrict__ sx_out = reinterpret_cast<float*>(xp + 16u);
    int32_t* __restrict__ bx_out = reinterpret_cast<int32_t*>(xp + 80u);
    int32_t* __restrict__ qx_out = reinterpret_cast<int32_t*>(xp + 256u);

    float local_nx = 0.0f;
    float local_ex = 0.0f;
    for (u32 b = sw; b < n_blk; b += 16u) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + b * 64u + sl * 4u));
        local_nx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, local_nx))));
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q0 = __float2int_rn(xv.x * inv);
        int q1 = __float2int_rn(xv.y * inv);
        int q2v = __float2int_rn(xv.z * inv);
        int q3 = __float2int_rn(xv.w * inv);
        q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
        q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
        q2v = (q2v < -127) ? -127 : ((q2v > 127) ? 127 : q2v);
        q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);

        const float dx0 = xv.x - float(q0) * sc;
        const float dx1 = xv.y - float(q1) * sc;
        const float dx2 = xv.z - float(q2v) * sc;
        const float dx3 = xv.w - float(q3) * sc;
        local_ex = fmaf(dx0, dx0, fmaf(dx1, dx1, fmaf(dx2, dx2, fmaf(dx3, dx3, local_ex))));

        const u32 pk = (u32(u8(q0)))
            | (u32(u8(q1)) << 8u)
            | (u32(u8(q2v)) << 16u)
            | (u32(u8(q3)) << 24u);
        qx_out[b * 16u + sl] = static_cast<int32_t>(pk);
        if (sl == 0u) {
            sx_out[b] = sc;
        }

        // Exact 32-element half-block sum across 8 lanes (`sl = 0..7` and `sl = 8..15`).
        int32_t hsum = q0 + q1 + q2v + q3;
        hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 4);
        hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 2);
        hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 1);
        if ((sl & 7u) == 0u) {
            bx_out[b * 2u + (sl >> 3u)] = hsum * 8;
        }
    }

    // Reduce `local_nx` and `local_ex` across each 16-lane sub-warp, then across 16 sub-warps.
    local_nx += __shfl_xor_sync(0xFFFFFFFFu, local_nx, 8);
    local_nx += __shfl_xor_sync(0xFFFFFFFFu, local_nx, 4);
    local_nx += __shfl_xor_sync(0xFFFFFFFFu, local_nx, 2);
    local_nx += __shfl_xor_sync(0xFFFFFFFFu, local_nx, 1);
    local_ex += __shfl_xor_sync(0xFFFFFFFFu, local_ex, 8);
    local_ex += __shfl_xor_sync(0xFFFFFFFFu, local_ex, 4);
    local_ex += __shfl_xor_sync(0xFFFFFFFFu, local_ex, 2);
    local_ex += __shfl_xor_sync(0xFFFFFFFFu, local_ex, 1);
    if (sl == 0u) {
        s_nx[sw] = local_nx;
        s_ex[sw] = local_ex;
    }
    __syncthreads();

    if (tid == 0u) {
        float tnx = 0.0f;
        float tex = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 16u; ++i) {
            tnx += s_nx[i];
            tex += s_ex[i];
        }
        reinterpret_cast<float*>(xp)[0] = sqrtf(tnx);
        reinterpret_cast<float*>(xp)[1] = sqrtf(tex);
        best_lb_ord[row] = 0u;
        best_approx_pair[row] = 0ull;
        surv_count[row] = 0u;
    }
}

// Stage 1 (Target Greedy Exact Cauchy-Schwarz via `__dp4a`):
// 8 warps = 8 vocab rows per block. Each warp's 32 lanes read 16B `uint4` (32 nibbles =
// 1 half-block of 64) and evaluate `approx = w_hat · x_hat` via `__dp4a` at ~236 GB/s!
// Exact triangle-inequality Cauchy-Schwarz bound:
//   `|w·x - w_hat·x_hat| <= ||w - w_hat||_2 * ||x||_2 + ||w_hat||_2 * ||x - x_hat||_2`
// guarantees zero false negatives while reading 4x fewer bytes than full BF16.
// Grid: (vocab.div_ceil(8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q4_screen(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u32* __restrict__ x_pack,
    const u8* __restrict__ q4,
    const u16* __restrict__ s4,
    const float* __restrict__ err_norm,
    const u32* __restrict__ suppressed_mask,
    float* __restrict__ ub_out,
    u32* __restrict__ best_lb_ord,
    u64* __restrict__ best_approx_pair
) {
    (void)x;
    __shared__ int32_t s_qx[4][768];   // 12 KiB (up to D = 3072)
    __shared__ float s_sx[4][48];      // 768 B
    __shared__ int32_t s_bx[4][96];    // 1.5 KiB
    __shared__ float s_norm_x[4];
    __shared__ float s_err_x[4];
    __shared__ u32 s_best_lb[4];
    __shared__ unsigned long long s_best_pair[4];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;  // 0..7 vocab row in block
    const u32 lane = tid & 31u;  // 0..31 half-block lane
    const u32 v = blockIdx.x * 8u + warp;
    const u32 nr = args.rows;
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u;
    const u32 n_half = D >> 5u;
    const u32 n_q4 = D >> 2u;

    for (u32 r = 0u; r < nr; ++r) {
        const u32* __restrict__ xp = x_pack + u64(r) * u64(NC_LM_XPACK_STRIDE);
        const float* __restrict__ sxp = reinterpret_cast<const float*>(xp + 16u);
        const int32_t* __restrict__ bxp = reinterpret_cast<const int32_t*>(xp + 80u);
        const int32_t* __restrict__ qxp = reinterpret_cast<const int32_t*>(xp + 256u);
        for (u32 i = tid; i < n_q4; i += 256u) {
            s_qx[r][i] = qxp[i];
        }
        if (tid < n_blk) {
            s_sx[r][tid] = sxp[tid];
        }
        if (tid < n_half) {
            s_bx[r][tid] = bxp[tid];
        }
        if (tid == 0u) {
            s_norm_x[r] = reinterpret_cast<const float*>(xp)[0];
            s_err_x[r] = reinterpret_cast<const float*>(xp)[1];
        }
    }
    if (tid < nr) {
        s_best_lb[tid] = 0u;
        s_best_pair[tid] = 0ull;
    }
    __syncthreads();

    bool active = (v < args.vocab);
    if (active && args.has_suppressed != 0u) {
        if ((__ldg(suppressed_mask + (v >> 5u)) >> (v & 31u)) & 1u) {
            active = false;
        }
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const u8* __restrict__ q4_row = q4 + u64(v) * u64(D >> 1u);
        const u16* __restrict__ s4_row = s4 + u64(v) * u64(n_blk);
        for (u32 k0 = 0u; k0 < D; k0 += 1024u) {
            const u32 half_b = (k0 >> 5u) + lane;
            if (half_b < n_half) {
                const u32 b = half_b >> 1u;
                const float sw = nc_fp16_to_f32(__ldg(s4_row + b));
                const uint4 wv = *reinterpret_cast<const uint4*>(q4_row + u64(half_b) * 16u);
                const u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                const u32 qoff = half_b * 8u;
                #pragma unroll
                for (u32 u = 0u; u < 4u; ++u) {
                    const u32 p = ws[u];
                    const u32 lo4 = (p & 0x0Fu)
                        | ((p & 0xF0u) << 4u)
                        | ((p & 0x0F00u) << 8u)
                        | ((p & 0xF000u) << 12u);
                    const u32 ph = p >> 16u;
                    const u32 hi4 = (ph & 0x0Fu)
                        | ((ph & 0xF0u) << 4u)
                        | ((ph & 0x0F00u) << 8u)
                        | ((ph & 0xF000u) << 12u);
                    const int32_t i_lo = static_cast<int32_t>(lo4);
                    const int32_t i_hi = static_cast<int32_t>(hi4);
                    d0 = __dp4a(i_lo, s_qx[0][qoff + u * 2u], d0);
                    d0 = __dp4a(i_hi, s_qx[0][qoff + u * 2u + 1u], d0);
                    if (nr > 1u) {
                        d1 = __dp4a(i_lo, s_qx[1][qoff + u * 2u], d1);
                        d1 = __dp4a(i_hi, s_qx[1][qoff + u * 2u + 1u], d1);
                    }
                    if (nr > 2u) {
                        d2 = __dp4a(i_lo, s_qx[2][qoff + u * 2u], d2);
                        d2 = __dp4a(i_hi, s_qx[2][qoff + u * 2u + 1u], d2);
                    }
                    if (nr > 3u) {
                        d3 = __dp4a(i_lo, s_qx[3][qoff + u * 2u], d3);
                        d3 = __dp4a(i_hi, s_qx[3][qoff + u * 2u + 1u], d3);
                    }
                }
                acc[0] = fmaf(float(d0 - s_bx[0][half_b]), sw * s_sx[0][b], acc[0]);
                if (nr > 1u) acc[1] = fmaf(float(d1 - s_bx[1][half_b]), sw * s_sx[1][b], acc[1]);
                if (nr > 2u) acc[2] = fmaf(float(d2 - s_bx[2][half_b]), sw * s_sx[2][b], acc[2]);
                if (nr > 3u) acc[3] = fmaf(float(d3 - s_bx[3][half_b]), sw * s_sx[3][b], acc[3]);
            }
        }
    }

    // 32-lane warp reduction.
    if (v < args.vocab) {
        const float2 ew = active ? __ldg(reinterpret_cast<const float2*>(err_norm) + v) : make_float2(0.0f, 0.0f);
        for (u32 r = 0u; r < nr; ++r) {
            const float s = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                if (active) {
                    const float margin = (ew.x * s_norm_x[r] + ew.y * s_err_x[r]) * 1.0005f + 1e-4f;
                    const float ub = s + margin;
                    const float lb = s - margin;
                    ub_out[u64(r) * u64(args.vocab) + v] = ub;
                    const u32 lb_ord = nc_f32_to_ord(lb);
                    const u32 ap_ord = nc_f32_to_ord(s);
                    atomicMax(&s_best_lb[r], lb_ord);
                    const unsigned long long pair = (static_cast<unsigned long long>(ap_ord) << 32u) | static_cast<unsigned long long>(v);
                    atomicMax(&s_best_pair[r], pair);
                } else {
                    ub_out[u64(r) * u64(args.vocab) + v] = -INFINITY;
                }
            }
        }
    }
    __syncthreads();

    if (tid < nr) {
        const u32 lb_ord = s_best_lb[tid];
        if (lb_ord > 0u) {
            atomicMax(&best_lb_ord[tid], lb_ord);
        }
        const unsigned long long pair = s_best_pair[tid];
        if (pair > 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&best_approx_pair[tid]), pair);
        }
    }
}

// Stage 1.5: Evaluate exact BF16 dot on `best_approx_pair[r]` to tighten `best_lb_ord[r]`.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_lm_head_q4_anchor(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u64* __restrict__ best_approx_pair,
    u32* __restrict__ best_lb_ord
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_sum[4];
    const u64 pair = best_approx_pair[row];
    if (pair == 0ull) return;
    const u32 vid = u32(pair & 0xFFFFFFFFull);
    if (vid >= args.vocab) return;
    const float* __restrict__ xr = x + u64(row) * u64(args.in_dim);
    const u16* __restrict__ wr = w_bf16 + u64(vid) * u64(args.in_dim);
    float acc = 0.0f;
    for (u32 d = tid; d < args.in_dim; d += blockDim.x) {
        acc = fmaf(xr[d], nc_bf16_to_f32(wr[d]), acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 4u) ? s_sum[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            const u32 ord = nc_f32_to_ord(tot);
            atomicMax(&best_lb_ord[row], ord);
        }
    }
}

// Stage 2a: Collect all vocab indices `v` with `ub[r, v] >= best_lb[r]` into `survivors[r, 0..cap]`.
// Grid: (64, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q4_collect(
    nc_args_lm_collect args,
    const float* __restrict__ ub,
    const u32* __restrict__ best_lb_ord,
    u32* __restrict__ survivors,
    u32* __restrict__ surv_count
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) return;
    const u32 thresh_ord = best_lb_ord[row];
    const float* __restrict__ row_ub = ub + u64(row) * u64(args.vocab);
    u32* __restrict__ dst = survivors + u64(row) * u64(args.cap);
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 v = blockIdx.x * blockDim.x + threadIdx.x; v < args.vocab; v += stride) {
        const float u = row_ub[v];
        if (isfinite(u) && nc_f32_to_ord(u) >= thresh_ord) {
            const u32 pos = atomicAdd(&surv_count[row], 1u);
            if (pos < args.cap) {
                dst[pos] = v;
            }
        }
    }
}

// Stage 2b: Exact BF16 dot product over all surviving candidates (`surv_count[r] <= cap`)
// and deterministic lowest-index argmax! If `surv_count[r] > cap` (rare overflow), writes
// `-2` to `picks[r]` so host falls back cleanly to exact full BF16 linear + argmax.
// Grid: (rows, 1, 1), Block: (256, 1, 1) -> 8 warps cooperating over survivors.
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q4_refine(
    nc_args_lm_collect args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u32* __restrict__ survivors,
    const u32* __restrict__ surv_count,
    int32_t* __restrict__ picks
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 cnt = surv_count[row];
    const u32 tid = threadIdx.x;
    if (cnt == 0u || cnt > args.cap) {
        if (tid == 0u) {
            picks[row] = -2; // overflow or empty -> fallback to exact full BF16
        }
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const float* __restrict__ xr = x + u64(row) * u64(args.in_dim);
    const u32* __restrict__ row_surv = survivors + u64(row) * u64(args.cap);
    const u32 vec_end = args.in_dim & ~7u;

    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (u32 c = warp; c < cnt; c += 8u) {
        const u32 v = row_surv[c];
        const u16* __restrict__ wr = w_bf16 + u64(v) * u64(args.in_dim);
        float acc = 0.0f;
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const float4 x0 = *reinterpret_cast<const float4*>(xr + k);
            const float4 x1 = *reinterpret_cast<const float4*>(xr + k + 4u);
            acc = fmaf(x0.x, nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), acc);
            acc = fmaf(x0.y, nc_bf16_to_f32(u16(wv.x >> 16u)), acc);
            acc = fmaf(x0.z, nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), acc);
            acc = fmaf(x0.w, nc_bf16_to_f32(u16(wv.y >> 16u)), acc);
            acc = fmaf(x1.x, nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), acc);
            acc = fmaf(x1.y, nc_bf16_to_f32(u16(wv.z >> 16u)), acc);
            acc = fmaf(x1.z, nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), acc);
            acc = fmaf(x1.w, nc_bf16_to_f32(u16(wv.w >> 16u)), acc);
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            acc = fmaf(xr[k], nc_bf16_to_f32(wr[k]), acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u && isfinite(acc)) {
            if (best_i < 0 || acc > best_v || (acc == best_v && int32_t(v) < best_i)) {
                best_v = acc;
                best_i = int32_t(v);
            }
        }
    }

    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        picks[row] = fi;
    }
}

// MTP Draft LM Head Stage 1 (2-bit per-64-block screen via 256-entry SMEM LUT + __dp4a).
// Quantizes `x` per 64-element block to signed int8 in SMEM (`3 KiB` + `1 KiB` LUT = `4 KiB`),
// then evaluates 4 2-bit weights per cycle with `__dp4a` instead of scalar int->float math.
// Emits top-2 candidates per block (`256 * 2 = 512` candidates) for exact BF16 refinement.
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q2_screen(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u8* __restrict__ q2,
    const u16* __restrict__ s2,
    const u32* __restrict__ suppressed_mask,
    u32* __restrict__ cand_ids
) {
    __shared__ u32 s_lut[256];       // byte of 4 2-bit codes -> packed int8x4 {-3,-1,+1,+3}
    __shared__ int32_t s_qx[64][16]; // up to 4096 dims = 64 blocks of 64 int8 (16 int32/block)
    __shared__ float s_sx[64];       // per-64-block float scale for quantized x
    __shared__ float s_val[16];
    __shared__ u32 s_id[16];

    const u32 tid = threadIdx.x;
    const u32 sw = tid >> 4u;  // 0..15 vocab rows per iteration
    const u32 sl = tid & 15u;  // 0..15 lanes per row
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u; // 48 blocks of 64 for D=3072

    // 1. Build 256-entry 2-bit->int8x4 LUT (1 thread per entry).
    {
        const int v0 = int((tid >> 0u) & 3u) * 2 - 3;
        const int v1 = int((tid >> 2u) & 3u) * 2 - 3;
        const int v2 = int((tid >> 4u) & 3u) * 2 - 3;
        const int v3 = int((tid >> 6u) & 3u) * 2 - 3;
        s_lut[tid] = (u32(u8(v0)))
            | (u32(u8(v1)) << 8u)
            | (u32(u8(v2)) << 16u)
            | (u32(u8(v3)) << 24u);
    }

    // 2. Cooperatively quantize `x` per 64-element block into `s_qx[b][0..15]` + `s_sx[b]`.
    // 16 sub-warps of 16 lanes: each sub-warp handles blocks `b = sw, sw+16, ...`,
    // and each of its 16 lanes owns 4 consecutive floats (`sl*4 .. sl*4+3`).
    for (u32 b = sw; b < n_blk; b += 16u) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + b * 64u + sl * 4u));
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q0 = __float2int_rn(xv.x * inv);
        int q1 = __float2int_rn(xv.y * inv);
        int q2v = __float2int_rn(xv.z * inv);
        int q3 = __float2int_rn(xv.w * inv);
        q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
        q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
        q2v = (q2v < -127) ? -127 : ((q2v > 127) ? 127 : q2v);
        q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
        const u32 pk = (u32(u8(q0)))
            | (u32(u8(q1)) << 8u)
            | (u32(u8(q2v)) << 16u)
            | (u32(u8(q3)) << 24u);
        s_qx[b][sl] = static_cast<int32_t>(pk);
        if (sl == 0u) {
            s_sx[b] = sc;
        }
    }
    __syncthreads();

    float best_v = -INFINITY;
    u32 best_id = 0xFFFFFFFFu;

    const u32 stride_v = gridDim.x * 16u;
    for (u32 v = blockIdx.x * 16u + sw; v < args.vocab; v += stride_v) {
        bool ok = true;
        if (args.has_suppressed != 0u) {
            if ((__ldg(suppressed_mask + (v >> 5u)) >> (v & 31u)) & 1u) {
                ok = false;
            }
        }
        float acc = 0.0f;
        if (ok) {
            const u8* __restrict__ q2_row = q2 + u64(v) * u64(D >> 2u);
            const u16* __restrict__ s2_row = s2 + u64(v) * u64(n_blk);
            #pragma unroll 3
            for (u32 b = sl; b < n_blk; b += 16u) {
                const float sc = nc_fp16_to_f32(__ldg(s2_row + b)) * s_sx[b];
                const uint4 wv = *reinterpret_cast<const uint4*>(q2_row + u64(b) * 16u);
                const int32_t* __restrict__ qp = &s_qx[b][0];
                int32_t idot = 0;
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.x & 0xFFu]), qp[0], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.x >> 8u) & 0xFFu]), qp[1], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.x >> 16u) & 0xFFu]), qp[2], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.x >> 24u]), qp[3], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.y & 0xFFu]), qp[4], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.y >> 8u) & 0xFFu]), qp[5], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.y >> 16u) & 0xFFu]), qp[6], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.y >> 24u]), qp[7], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.z & 0xFFu]), qp[8], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.z >> 8u) & 0xFFu]), qp[9], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.z >> 16u) & 0xFFu]), qp[10], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.z >> 24u]), qp[11], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.w & 0xFFu]), qp[12], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.w >> 8u) & 0xFFu]), qp[13], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[(wv.w >> 16u) & 0xFFu]), qp[14], idot);
                idot = __dp4a(static_cast<int32_t>(s_lut[wv.w >> 24u]), qp[15], idot);
                acc = fmaf(float(idot), sc, acc);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sl == 0u && ok && isfinite(acc) && acc > best_v) {
            best_v = acc;
            best_id = v;
        }
    }

    if (sl == 0u) {
        s_val[sw] = best_v;
        s_id[sw] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv0 = -INFINITY;
        u32 fi0 = 0xFFFFFFFFu;
        for (u32 i = 0u; i < 16u; ++i) {
            const float v = s_val[i];
            const u32 id = s_id[i];
            if (id != 0xFFFFFFFFu && (fi0 == 0xFFFFFFFFu || v > fv0)) {
                fv0 = v;
                fi0 = id;
            }
        }
        cand_ids[blockIdx.x] = fi0;
    }
}

// Match the scheduler's keyed Gumbel draw on the refined draft shortlist.
// The target still applies all sampling filters and verifies every proposal.
__device__ __forceinline__ u64 nc_mix(u64 x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float nc_draft_uniform(uint4 hint, u32 id) {
    const u64 key = (u64(hint.y) << 32) | hint.x;
    u64 x = nc_mix(key + 0x9E3779B97F4A7C15ull);
    x = nc_mix(x ^ (u64(hint.z) * 0xD1B54A32D192ED03ull));
    const float bits = float(u32(nc_mix(x ^ id) >> 40));
    return fminf((bits + 0.5f) * 0x1p-24f, 0x1.fffffep-1f);
}

__device__ __forceinline__ float nc_draft_score(float logit, uint4 hint, u32 id) {
    const float temp = __uint_as_float(hint.w);
    if (!(temp > 0.0f)) return logit;
    const float u = nc_draft_uniform(hint, id);
    return logit / temp - logf(-logf(u));
}

// Keep every ID that can win the scheduler's draw. For u >= 1/2,
// 1-u <= -ln u <= 2(1-u), so -ln(-ln u) lies between -(e+2)ln 2
// and -e ln 2, e=floor(log2(1-u)). Below 1/2 the 24-bit uniform
// bounds it between -3 and 0.37. Round outwards to cover host ln.
__device__ __forceinline__ float nc_draw_bound(uint4 hint, u32 id, bool upper) {
    const float u = nc_draft_uniform(hint, id);
    if (u < 0.5f) return upper ? 0.37f : -3.f;
    const int e = int(__float_as_uint(1.f - u) >> 23u) - 127;
    return upper ? -float(e) * 0.69314718f + 0.001f : -float(e + 2) * 0.69314718f - 0.001f;
}

// Output row: count, best lower bound, then (token, logit bits) pairs.
// Only unperturbed target logits reach the sampler for the final decision.
extern "C" __global__ void kernel_nemochonk_lm_draw_max(
    nc_args_lm_collect args, const float* logits, const uint4* hints, u32* rows
) {
    const u32 row = blockIdx.y;
    u32* dst = rows + row * (2u + 2u * args.cap);
    const uint4 hint = hints[row];
    float lower = -INFINITY;
    for (u32 id = blockIdx.x * blockDim.x + threadIdx.x; id < args.vocab; id += blockDim.x * gridDim.x) {
        const float scaled = __fmul_rn(logits[u64(row) * args.vocab + id], __uint_as_float(hint.w));
        lower = fmaxf(lower, scaled + nc_draw_bound(hint, id, false));
    }
    lower = nc_warp_max_all(lower);
    if (!(threadIdx.x & 31u)) atomicMax(dst + 1, nc_f32_to_ord(lower));
}

extern "C" __global__ void kernel_nemochonk_lm_draw_collect(
    nc_args_lm_collect args, const float* logits, const uint4* hints, u32* rows
) {
    const u32 row = blockIdx.y;
    const u32 id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= args.vocab) return;
    u32* dst = rows + row * (2u + 2u * args.cap);
    const uint4 hint = hints[row];
    const float raw = logits[u64(row) * args.vocab + id];
    const float scaled = __fmul_rn(raw, __uint_as_float(hint.w));
    if (nc_f32_to_ord(scaled + 17.f) < dst[1]) return;
    if (nc_f32_to_ord(scaled + nc_draw_bound(hint, id, true)) >= dst[1]) {
        const u32 slot = atomicAdd(dst, 1u);
        if (slot < args.cap) {
            dst[2u + 2u * slot] = id;
            dst[3u + 2u * slot] = __float_as_uint(raw);
        }
    }
}

// Stage 2a computes exact BF16 dots for the screened candidates.
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q2_refine_p1(
    nc_args_lm_q2_refine args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u32* __restrict__ cand_ids,
    const uint4* __restrict__ noise,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const u32 global_warp = blockIdx.x * 8u + warp;
    const u32 total_warps = gridDim.x * 8u;
    const u32 vec_end = args.in_dim & ~7u;
    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (u32 c = global_warp; c < args.n_cand; c += total_warps) {
        const u32 v = cand_ids[c];
        if (v >= args.vocab) continue;
        const u16* __restrict__ wr = w_bf16 + u64(v) * u64(args.in_dim);
        float acc = 0.0f;
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + k + 4u));
            acc = fmaf(x0.x, nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), acc);
            acc = fmaf(x0.y, nc_bf16_to_f32(u16(wv.x >> 16u)), acc);
            acc = fmaf(x0.z, nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), acc);
            acc = fmaf(x0.w, nc_bf16_to_f32(u16(wv.y >> 16u)), acc);
            acc = fmaf(x1.x, nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), acc);
            acc = fmaf(x1.y, nc_bf16_to_f32(u16(wv.z >> 16u)), acc);
            acc = fmaf(x1.z, nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), acc);
            acc = fmaf(x1.w, nc_bf16_to_f32(u16(wv.w >> 16u)), acc);
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            acc = fmaf(__ldg(x + k), nc_bf16_to_f32(wr[k]), acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u && isfinite(acc)) {
            acc = nc_draft_score(acc, noise[0], v);
            if (best_i < 0 || acc > best_v || (acc == best_v && int32_t(v) < best_i)) {
                best_v = acc;
                best_i = int32_t(v);
            }
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        part_val[blockIdx.x] = fv;
        part_idx[blockIdx.x] = fi;
    }
}

// MTP Draft LM Head Stage 2b: Reduces 32 block winners and writes `step_tokens[out_slot]`.
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_lm_head_q2_refine_p2(
    nc_args_lm_q2_refine args,
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    u32* __restrict__ step_tokens
) {
    const u32 lane = threadIdx.x;
    float v = (lane < 32u) ? part_val[lane] : -INFINITY;
    int32_t i = (lane < 32u) ? part_idx[lane] : -1;
    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
        if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
            v = ov;
            i = oi;
        }
    }
    if (lane == 0u) {
        step_tokens[args.out_slot] = (i >= 0) ? u32(i) : 0u;
    }
}

// Legacy single-block refine kept for ABI stability.
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q2_refine(
    nc_args_lm_q2_refine args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u32* __restrict__ cand_ids,
    u32* __restrict__ step_tokens
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const u32 vec_end = args.in_dim & ~7u;
    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (u32 c = warp; c < args.n_cand; c += 8u) {
        const u32 v = cand_ids[c];
        if (v >= args.vocab) continue;
        const u16* __restrict__ wr = w_bf16 + u64(v) * u64(args.in_dim);
        float acc = 0.0f;
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
            const float4 x0 = *reinterpret_cast<const float4*>(x + k);
            const float4 x1 = *reinterpret_cast<const float4*>(x + k + 4u);
            acc = fmaf(x0.x, nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), acc);
            acc = fmaf(x0.y, nc_bf16_to_f32(u16(wv.x >> 16u)), acc);
            acc = fmaf(x0.z, nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), acc);
            acc = fmaf(x0.w, nc_bf16_to_f32(u16(wv.y >> 16u)), acc);
            acc = fmaf(x1.x, nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), acc);
            acc = fmaf(x1.y, nc_bf16_to_f32(u16(wv.z >> 16u)), acc);
            acc = fmaf(x1.z, nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), acc);
            acc = fmaf(x1.w, nc_bf16_to_f32(u16(wv.w >> 16u)), acc);
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            acc = fmaf(x[k], nc_bf16_to_f32(wr[k]), acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u && isfinite(acc)) {
            if (best_i < 0 || acc > best_v || (acc == best_v && int32_t(v) < best_i)) {
                best_v = acc;
                best_i = int32_t(v);
            }
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        step_tokens[args.out_slot] = (fi >= 0) ? u32(fi) : 0u;
    }
}

// ---- 8e. Fused Mega-Kernels (Q1 Draft Screen, Multi-Block Q4 Refine,
//          Fused W1+ReLU^2+W2 MoE, and Fused Layer-Boundary BF16 Projections)

// MTP Draft LM Head Stage 1 (1-bit binary sign + per-row FP16 mean_abs via carry-free
// ALU nibble-expand `((nib * 0x00204081u) & 0x01010101u)` + `__dp4a`, ZERO SMEM LUT!).
// Uses exact identity: `sum (2*b_k - 1)*qx_k = 2*sum(b_k*qx_k) - sum(qx_k)`.
// Reads only `101.2 MB` for 262K vocab (2.24x less DRAM than Q2) at near-peak LPDDR5X BW.
// Grid: (384, 1, 1), Block: (256, 1, 1) -> 1 top candidate per block (384 total, 8x48 SMs).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q1_screen(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u8* __restrict__ q1,
    const u16* __restrict__ s1_row,
    const u32* __restrict__ suppressed_mask,
    u32* __restrict__ cand_ids
) {
    __shared__ int32_t s_qx[64][17];  // stride-17 bank-conflict-free: up to 4096 dims
    __shared__ float s_sx[64];        // per-64-block float scale for quantized x
    __shared__ int32_t s_sum_qx[64];  // exact sum_{k=0..63} qx[b][k] for 2*sum(b*qx) - sum(qx)
    __shared__ float s_val[32];
    __shared__ u32 s_id[32];

    const u32 tid = threadIdx.x;
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u;       // 48 blocks of 64 for D=3072
    const u32 row_bytes = D >> 3u;   // 384 bytes for D=3072
    const u32 n_u4 = row_bytes >> 4u; // 24 uint4s for D=3072 (each covers 128 dims = 2 blocks of 64)

    // Cooperatively quantize `x` per 64-element block into `s_qx[b][0..15]`, `s_sx[b]`, `s_sum_qx[b]`.
    const u32 qsw = tid >> 4u; // 0..15 sub-warps of 16 lanes
    const u32 qsl = tid & 15u;
    for (u32 b = qsw; b < n_blk; b += 16u) {
        const float4 xv = __ldg(reinterpret_cast<const float4*>(x + b * 64u + qsl * 4u));
        float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q0 = __float2int_rn(xv.x * inv);
        int q1v = __float2int_rn(xv.y * inv);
        int q2v = __float2int_rn(xv.z * inv);
        int q3 = __float2int_rn(xv.w * inv);
        q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
        q1v = (q1v < -127) ? -127 : ((q1v > 127) ? 127 : q1v);
        q2v = (q2v < -127) ? -127 : ((q2v > 127) ? 127 : q2v);
        q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
        const u32 pk = (u32(u8(q0)))
            | (u32(u8(q1v)) << 8u)
            | (u32(u8(q2v)) << 16u)
            | (u32(u8(q3)) << 24u);
        s_qx[b][qsl] = static_cast<int32_t>(pk);
        int32_t bsum = q0 + q1v + q2v + q3;
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 8);
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 4);
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 2);
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 1);
        if (qsl == 0u) {
            s_sx[b] = sc;
            s_sum_qx[b] = bsum;
        }
    }
    __syncthreads();

    // 32 sub-warps of 8 lanes: each lane reads 1 uint4 = 16B = 128 sign bits -> 128B cache line/sub-warp.
    const u32 sw = tid >> 3u; // 0..31
    const u32 sl = tid & 7u;  // 0..7
    float best_v = -INFINITY;
    u32 best_id = 0xFFFFFFFFu;
    const u32 stride_v = gridDim.x * 32u;

    for (u32 v = blockIdx.x * 32u + sw; v < args.vocab; v += stride_v) {
        bool ok = true;
        if (args.has_suppressed != 0u) {
            if ((__ldg(suppressed_mask + (v >> 5u)) >> (v & 31u)) & 1u) {
                ok = false;
            }
        }
        float acc = 0.0f;
        if (ok) {
            const uint4* __restrict__ wp = reinterpret_cast<const uint4*>(q1 + u64(v) * u64(row_bytes));
            #pragma unroll 3
            for (u32 idx = sl; idx < n_u4; idx += 8u) {
                const uint4 wv = __ldcs(wp + idx);
                const u32 b0 = idx * 2u;
                const int32_t* __restrict__ qp0 = &s_qx[b0][0];
                const int32_t* __restrict__ qp1 = &s_qx[b0 + 1u][0];
                int32_t d0 = 0, d1 = 0;
                #define NC_Q1_WORD(W, QP, DACC) do { \
                    const u32 _w = (W); \
                    (DACC) = __dp4a(static_cast<int32_t>(((_w & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[0], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[1], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 8u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[2], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[3], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 16u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[4], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 20u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[5], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 24u) & 0xFu) * 0x00204081u) & 0x01010101u), (QP)[6], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>(((_w >> 28u) * 0x00204081u) & 0x01010101u), (QP)[7], (DACC)); \
                } while (0)
                NC_Q1_WORD(wv.x, qp0, d0);
                NC_Q1_WORD(wv.y, qp0 + 8u, d0);
                NC_Q1_WORD(wv.z, qp1, d1);
                NC_Q1_WORD(wv.w, qp1 + 8u, d1);
                #undef NC_Q1_WORD
                acc = fmaf(float(d0 * 2 - s_sum_qx[b0]), s_sx[b0],
                           fmaf(float(d1 * 2 - s_sum_qx[b0 + 1u]), s_sx[b0 + 1u], acc));
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sl == 0u && ok) {
            const float score = acc * nc_fp16_to_f32(__ldg(s1_row + v));
            if (isfinite(score) && score > best_v) {
                best_v = score;
                best_id = v;
            }
        }
    }

    if (sl == 0u) {
        s_val[sw] = best_v;
        s_id[sw] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv0 = -INFINITY;
        u32 fi0 = 0xFFFFFFFFu;
        for (u32 i = 0u; i < 32u; ++i) {
            const float v = s_val[i];
            const u32 id = s_id[i];
            if (id != 0xFFFFFFFFu && (fi0 == 0xFFFFFFFFu || v > fv0)) {
                fv0 = v;
                fi0 = id;
            }
        }
        cand_ids[blockIdx.x] = fi0;
    }
}

// Multi-block parallel exact Q4 survivor refinement Stage 2b-1 (`16` blocks per row = 64 CTAs).
// Cuts exact Q4 survivor refinement from ~450-570 us (4 CTAs) down to ~35 us (64 CTAs).
// Grid: (16, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q4_refine_p1(
    nc_args_lm_collect args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u32* __restrict__ survivors,
    const u32* __restrict__ surv_count,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) return;
    const u32 cnt = surv_count[row];
    const u32 tid = threadIdx.x;
    const u64 slot = u64(row) * u64(gridDim.x) + u64(blockIdx.x);
    if (cnt == 0u || cnt > args.cap) {
        if (tid == 0u) {
            part_val[slot] = -INFINITY;
            part_idx[slot] = -2;
        }
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const u32 global_warp = blockIdx.x * 8u + warp;
    const u32 total_warps = gridDim.x * 8u;
    const float* __restrict__ xr = x + u64(row) * u64(args.in_dim);
    const u32* __restrict__ row_surv = survivors + u64(row) * u64(args.cap);
    const u32 vec_end = args.in_dim & ~7u;

    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (u32 c = global_warp; c < cnt; c += total_warps) {
        const u32 v = row_surv[c];
        const u16* __restrict__ wr = w_bf16 + u64(v) * u64(args.in_dim);
        float acc = 0.0f;
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + k + 4u));
            acc = fmaf(x0.x, nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), acc);
            acc = fmaf(x0.y, nc_bf16_to_f32(u16(wv.x >> 16u)), acc);
            acc = fmaf(x0.z, nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), acc);
            acc = fmaf(x0.w, nc_bf16_to_f32(u16(wv.y >> 16u)), acc);
            acc = fmaf(x1.x, nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), acc);
            acc = fmaf(x1.y, nc_bf16_to_f32(u16(wv.z >> 16u)), acc);
            acc = fmaf(x1.z, nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), acc);
            acc = fmaf(x1.w, nc_bf16_to_f32(u16(wv.w >> 16u)), acc);
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            acc = fmaf(__ldg(xr + k), nc_bf16_to_f32(wr[k]), acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u && isfinite(acc)) {
            if (best_i < 0 || acc > best_v || (acc == best_v && int32_t(v) < best_i)) {
                best_v = acc;
                best_i = int32_t(v);
            }
        }
    }

    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        part_val[slot] = fv;
        part_idx[slot] = fi;
    }
}

// Stage 2b-2: Reduce 16 block winners per row into final deterministic `picks[row]` (or `-2` overflow).
// Grid: (rows, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_lm_head_q4_refine_p2(
    nc_args_lm_collect args,
    const u32* __restrict__ surv_count,
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ picks
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 lane = threadIdx.x;
    const u32 cnt = surv_count[row];
    if (cnt == 0u || cnt > args.cap) {
        if (lane == 0u) picks[row] = -2;
        return;
    }
    const u64 base = u64(row) * 16u;
    float v = (lane < 16u) ? part_val[base + lane] : -INFINITY;
    int32_t i = (lane < 16u) ? part_idx[base + lane] : -1;
    #pragma unroll
    for (u32 off = 8u; off > 0u; off >>= 1u) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
        if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
            v = ov;
            i = oi;
        }
    }
    if (lane == 0u) {
        picks[row] = i;
    }
}

// ---- Fused Layer-Boundary BF16 Mega-Kernels --------------------------------

struct nc_args_linear_relu2 {
    u32 rows;
    u32 in_dim;
    u32 out_dim;
    float clamp_scale;
};
static_assert(sizeof(nc_args_linear_relu2) == 16, "nc_args_linear_relu2 layout");

struct nc_args_linear_wide_write {
    u32 rows;
    u32 in_dim;
    u32 out_dim;
    u32 num_streams;
    u32 has_extra;
    float max_forget;
};
static_assert(sizeof(nc_args_linear_wide_write) == 24, "nc_args_linear_wide_write layout");

// 8-warp streaming BF16 linear + fused Clamped-ReLU^2 (full 8-warp occupancy,
// eliminates standalone `clamped_relu2_f32` launch + intermediate activation DRAM traffic).
// Grid: (out_dim.div_ceil(8), rows.div_ceil(4), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8_relu2(
    nc_args_linear_relu2 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < args.out_dim);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (valid && lane == 0u) {
        out[u64(row0) * u64(args.out_dim) + out_row] = nc_clamped_relu2(a0, args.clamp_scale);
        if (nr > 1u) out[u64(row0 + 1u) * u64(args.out_dim) + out_row] = nc_clamped_relu2(a1, args.clamp_scale);
        if (nr > 2u) out[u64(row0 + 2u) * u64(args.out_dim) + out_row] = nc_clamped_relu2(a2, args.clamp_scale);
        if (nr > 3u) out[u64(row0 + 3u) * u64(args.out_dim) + out_row] = nc_clamped_relu2(a3, args.clamp_scale);
    }
}

// 8-warp streaming BF16 linear + coalesced in-place wide residual stream update.
// Precomputes `w_s`/`ret_s` once per CTA and uses a single coalesced warp (`tid < nr * 8`)
// to update `streams` in 32B sectors (zero SMEM pressure, full 8-warp streaming throughput).
// Grid: (out_dim.div_ceil(8), rows.div_ceil(4), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8_wide_write(
    nc_args_linear_wide_write args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ streams,
    const float* __restrict__ extra,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    __shared__ float s_out[4][8];
    __shared__ float s_ws[16];
    __shared__ float s_ret[16];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 4u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;
    const bool valid = (out_row < args.out_dim);

    if (tid < args.num_streams && tid < 16u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + tid)));
        s_ret[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + tid)));
    }

    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x0 = x + u64(row0) * u64(args.in_dim);
    const float* __restrict__ x1 = (nr > 1u) ? (x0 + u64(args.in_dim)) : x0;
    const float* __restrict__ x2 = (nr > 2u) ? (x0 + u64(2u) * u64(args.in_dim)) : x0;
    const float* __restrict__ x3 = (nr > 3u) ? (x0 + u64(3u) * u64(args.in_dim)) : x0;

    float a0, a1, a2, a3;
    nc_bf16_v8_dot(w_row, x0, x1, x2, x3, args.in_dim, nr, valid, a0, a1, a2, a3);

    if (lane == 0u) {
        s_out[0][warp] = a0;
        if (nr > 1u) s_out[1][warp] = a1;
        if (nr > 2u) s_out[2][warp] = a2;
        if (nr > 3u) s_out[3][warp] = a3;
    }
    __syncthreads();

    if (tid < nr * 8u) {
        const u32 r = tid >> 3u;
        const u32 o = tid & 7u;
        const u32 col = blockIdx.x * 8u + o;
        if (col < args.out_dim) {
            float upd = s_out[r][o];
            if (args.has_extra != 0u) {
                upd += __ldg(extra + u64(row0 + r) * u64(args.out_dim) + col);
            }
            const u64 row_base = u64(row0 + r) * u64(args.num_streams) * u64(args.out_dim) + col;
            for (u32 s = 0u; s < args.num_streams; ++s) {
                const float ws = (s < 16u) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s))));
                const float rs = (s < 16u) ? s_ret[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s))));
                const u64 idx = row_base + u64(s) * u64(args.out_dim);
                streams[idx] = fmaf(ws, upd, streams[idx] * rs);
            }
        }
    }
}

// ---- Fused Single-Launch MXFP4 W1 + Clamped-ReLU^2 + Sparse W2 Mega-Kernel -

struct nc_args_moe_w1w2_fused {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 out_dim;
    u32 orig_k_blocks;
    u32 k_splits;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1w2_fused) == 28, "nc_args_moe_w1w2_fused layout");

struct nc_args_moe_reduce_split {
    u32 rows;
    u32 top_k;
    u32 dim;
    u32 k_splits;
};
static_assert(sizeof(nc_args_moe_reduce_split) == 16, "nc_args_moe_reduce_split layout");

// 1-barrier double-buffered FUSED W1 + Clamped-ReLU^2 + Dynamic-Sparse W2 Mega-Kernel.
// Eliminates global DRAM writes/reads of `moe_act` (18 MB/rnd) and `moe_act_mask` plus the
// separate W2 kernel launch and 48-SM pipeline drain between W1 and W2!
// Supports `in_dim <= 768` (`in_dim % 32 == 0`) and `out_dim <= 768` (`out_dim % 8 == 0`).
// Grid: (k_splits, max_items, 1), Block: (192, 1, 1) -> 6 warps = 24 W1 sub-warps = 2x3 W2 warp-groups.
extern "C" __global__ void __launch_bounds__(192) kernel_nemochonk_moe_mxfp4_w1w2_fused(
    nc_args_moe_w1w2_fused args,
    const float* __restrict__ x,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_part
) {
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 tid = threadIdx.x;
    const u32 sw = tid >> 3u;   // 0..23 W1 neuron sub-warp
    const u32 sl = tid & 7u;    // 0..7  W1 MXFP4 block lane
    const u32 warp = tid >> 5u; // 0..5
    const u32 lane = tid & 31u; // 0..31
    const u32 grp = warp / 3u;  // 0..1 W2 warp-group
    const u32 gw = warp % 3u;   // 0..2 W2 warp inside group (each owns 256 rows = 32*8)
    const u32 row_base = gw * 256u + lane * 8u;
    const bool valid_lane = (row_base < args.out_dim);

    const u32 cnt = item.count;
    const u32 k_blocks = args.in_dim >> 5u;
    const u32 col_bytes = args.out_dim >> 1u;
    const u32 split = blockIdx.x;
    const u32 tiles_total = (em.n_live + 23u) / 24u;
    const u32 t_start = (split * tiles_total) / args.k_splits;
    const u32 t_end = ((split + 1u) * tiles_total) / args.k_splits;
    const u64 exp_s2_base = u64(item.expert) * u64(args.orig_k_blocks) * u64(args.out_dim);

    __shared__ u32 s_pairs[NC_MOE_GROUP_ROWS];
    __shared__ float s_x[4][24 * 34]; // 13.05 KiB (stride-34 bank-conflict-free)
    __shared__ float s_act[2][4][24]; // 768 B double-buffered (1 barrier per 24-neuron tile!)
    __shared__ float s_red[768];      // 3 KiB

    if (tid < cnt) {
        s_pairs[tid] = sorted_pairs[item.start + tid];
    }
    __syncthreads();

    const u32 half_in = args.in_dim >> 1u;

    if (cnt == 1u) {
        const u32 pair0 = s_pairs[0];
        const float* __restrict__ xr = x + u64(pair0 / args.top_k) * u64(args.in_dim);
        for (u32 i = tid; i < half_in; i += 192u) {
            const float2 v = __ldg(reinterpret_cast<const float2*>(xr + i * 2u));
            *reinterpret_cast<float2*>(&s_x[0][(i >> 4u) * 34u + (i & 15u) * 2u]) = v;
        }
        __syncthreads();

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        u32 cb = 0xFFFFFFFFu;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;

        u32 buf = 0u;
        for (u32 t = t_start; t < t_end; ++t) {
            const u32 j0 = t * 24u;
            const u32 j = j0 + sw;
            float dot = 0.0f;
            if (j < em.n_live) {
                const u64 abs_r = u64(em.offset) + u64(j);
                const uint4* __restrict__ wp =
                    reinterpret_cast<const uint4*>(w1_compact + abs_r * u64(args.in_dim >> 1u));
                const u8* __restrict__ sp = s1_compact + abs_r * u64(k_blocks);
                #pragma unroll
                for (u32 b = sl; b < k_blocks; b += 8u) {
                    const uint4 wv = nc_ld_cs_u4(wp + b);
                    const float sc = nc_ue8m0_to_f32(nc_ld_cs_u8(sp + b));
                    const u32 off = b * 34u;
                    const u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
                    float bd = 0.0f;
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = ws[u];
                        const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk & 0xFFu));
                        const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk >> 8u) & 0xFFu));
                        const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk >> 16u) & 0xFFu));
                        const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk >> 24u));
                        const float2* xp = reinterpret_cast<const float2*>(&s_x[0][off + u * 8u]);
                        const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                        bd = fmaf(f0.x, x0.x, bd); bd = fmaf(f0.y, x0.y, bd);
                        bd = fmaf(f1.x, x1.x, bd); bd = fmaf(f1.y, x1.y, bd);
                        bd = fmaf(f2.x, x2.x, bd); bd = fmaf(f2.y, x2.y, bd);
                        bd = fmaf(f3.x, x3.x, bd); bd = fmaf(f3.y, x3.y, bd);
                    }
                    dot = fmaf(bd, sc, dot);
                }
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (sl == 0u) {
                s_act[buf][0][sw] = (j < em.n_live) ? nc_clamped_relu2(dot, args.clamp_scale) : 0.0f;
            }
            __syncthreads();

            const u32 k_lo = grp * 12u;
            const u32 k_hi = k_lo + 12u;
            for (u32 k = k_lo; k < k_hi; ++k) {
                const float av = s_act[buf][0][k];
                if (av > 0.0f && valid_lane) {
                    const u64 abs_col = u64(em.offset) + u64(j0 + k);
                    const u32 ob = u32(__ldg(live_blk_idx + abs_col));
                    if (ob != cb) {
                        cb = ob;
                        const uint2 s8 = *reinterpret_cast<const uint2*>(
                            s2_blk + exp_s2_base + u64(ob) * u64(args.out_dim) + row_base
                        );
                        sc0 = nc_ue8m0_to_f32(s8.x & 0xFFu);
                        sc1 = nc_ue8m0_to_f32((s8.x >> 8u) & 0xFFu);
                        sc2 = nc_ue8m0_to_f32((s8.x >> 16u) & 0xFFu);
                        sc3 = nc_ue8m0_to_f32(s8.x >> 24u);
                        sc4 = nc_ue8m0_to_f32(s8.y & 0xFFu);
                        sc5 = nc_ue8m0_to_f32((s8.y >> 8u) & 0xFFu);
                        sc6 = nc_ue8m0_to_f32((s8.y >> 16u) & 0xFFu);
                        sc7 = nc_ue8m0_to_f32(s8.y >> 24u);
                    }
                    const u32 pk32 = nc_ld_cs_u32(reinterpret_cast<const u32*>(
                        w2_col + abs_col * u64(col_bytes) + (row_base >> 1u)
                    ));
                    const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk32 & 0xFFu));
                    const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 8u) & 0xFFu));
                    const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 16u) & 0xFFu));
                    const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk32 >> 24u));
                    a0 = fmaf(av, f0.x * sc0, a0); a1 = fmaf(av, f0.y * sc1, a1);
                    a2 = fmaf(av, f1.x * sc2, a2); a3 = fmaf(av, f1.y * sc3, a3);
                    a4 = fmaf(av, f2.x * sc4, a4); a5 = fmaf(av, f2.y * sc5, a5);
                    a6 = fmaf(av, f3.x * sc6, a6); a7 = fmaf(av, f3.y * sc7, a7);
                }
            }
            buf ^= 1u;
        }
        __syncthreads();
        if (grp == 1u && valid_lane) {
            s_red[row_base + 0u] = a0; s_red[row_base + 1u] = a1;
            s_red[row_base + 2u] = a2; s_red[row_base + 3u] = a3;
            s_red[row_base + 4u] = a4; s_red[row_base + 5u] = a5;
            s_red[row_base + 6u] = a6; s_red[row_base + 7u] = a7;
        }
        __syncthreads();
        if (grp == 0u && valid_lane) {
            float* __restrict__ dst =
                slots_part + (u64(pair0) * u64(args.k_splits) + u64(split)) * u64(args.out_dim) + row_base;
            dst[0] = a0 + s_red[row_base + 0u]; dst[1] = a1 + s_red[row_base + 1u];
            dst[2] = a2 + s_red[row_base + 2u]; dst[3] = a3 + s_red[row_base + 3u];
            dst[4] = a4 + s_red[row_base + 4u]; dst[5] = a5 + s_red[row_base + 5u];
            dst[6] = a6 + s_red[row_base + 6u]; dst[7] = a7 + s_red[row_base + 7u];
        }
        return;
    }

    // General path (`cnt >= 2`): chunks of up to 4 tokens sharing W1 & W2 weight loads.
    for (u32 t0 = 0u; t0 < cnt; t0 += 4u) {
        const u32 tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (u32 r = 0u; r < tc; ++r) {
            const float* __restrict__ xr = x + u64(s_pairs[t0 + r] / args.top_k) * u64(args.in_dim);
            for (u32 i = tid; i < half_in; i += 192u) {
                const float2 v = __ldg(reinterpret_cast<const float2*>(xr + i * 2u));
                *reinterpret_cast<float2*>(&s_x[r][(i >> 4u) * 34u + (i & 15u) * 2u]) = v;
            }
        }
        __syncthreads();

        float acc[4][8];
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (u32 o = 0u; o < 8u; ++o) acc[r][o] = 0.0f;
        }
        u32 cb = 0xFFFFFFFFu;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float sc4 = 0.0f, sc5 = 0.0f, sc6 = 0.0f, sc7 = 0.0f;

        u32 buf = 0u;
        for (u32 t = t_start; t < t_end; ++t) {
            const u32 j0 = t * 24u;
            const u32 j = j0 + sw;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (j < em.n_live) {
                const u64 abs_r = u64(em.offset) + u64(j);
                const uint4* __restrict__ wp =
                    reinterpret_cast<const uint4*>(w1_compact + abs_r * u64(args.in_dim >> 1u));
                const u8* __restrict__ sp = s1_compact + abs_r * u64(k_blocks);
                #pragma unroll
                for (u32 b = sl; b < k_blocks; b += 8u) {
                    const uint4 wv = nc_ld_cs_u4(wp + b);
                    const float sc = nc_ue8m0_to_f32(nc_ld_cs_u8(sp + b));
                    const u32 off = b * 34u;
                    const u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = ws[u];
                        const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk & 0xFFu));
                        const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk >> 8u) & 0xFFu));
                        const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk >> 16u) & 0xFFu));
                        const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk >> 24u));
                        const u32 uo = off + u * 8u;
                        #define NC_FW1_ROW(R, BD) do { \
                            const float2* xp = reinterpret_cast<const float2*>(&s_x[(R)][uo]); \
                            const float2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                            (BD) = fmaf(f0.x, x0.x, (BD)); (BD) = fmaf(f0.y, x0.y, (BD)); \
                            (BD) = fmaf(f1.x, x1.x, (BD)); (BD) = fmaf(f1.y, x1.y, (BD)); \
                            (BD) = fmaf(f2.x, x2.x, (BD)); (BD) = fmaf(f2.y, x2.y, (BD)); \
                            (BD) = fmaf(f3.x, x3.x, (BD)); (BD) = fmaf(f3.y, x3.y, (BD)); \
                        } while (0)
                        NC_FW1_ROW(0, b0);
                        if (tc > 1u) { NC_FW1_ROW(1, b1); }
                        if (tc > 2u) { NC_FW1_ROW(2, b2); }
                        if (tc > 3u) { NC_FW1_ROW(3, b3); }
                        #undef NC_FW1_ROW
                    }
                    d0 = fmaf(b0, sc, d0);
                    if (tc > 1u) d1 = fmaf(b1, sc, d1);
                    if (tc > 2u) d2 = fmaf(b2, sc, d2);
                    if (tc > 3u) d3 = fmaf(b3, sc, d3);
                }
            }
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 4); d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2); d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
            if (tc > 1u) { d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 4); d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2); d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1); }
            if (tc > 2u) { d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 4); d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 2); d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 1); }
            if (tc > 3u) { d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 4); d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 2); d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 1); }
            if (sl == 0u) {
                const bool live_j = (j < em.n_live);
                s_act[buf][0][sw] = live_j ? nc_clamped_relu2(d0, args.clamp_scale) : 0.0f;
                if (tc > 1u) s_act[buf][1][sw] = live_j ? nc_clamped_relu2(d1, args.clamp_scale) : 0.0f;
                if (tc > 2u) s_act[buf][2][sw] = live_j ? nc_clamped_relu2(d2, args.clamp_scale) : 0.0f;
                if (tc > 3u) s_act[buf][3][sw] = live_j ? nc_clamped_relu2(d3, args.clamp_scale) : 0.0f;
            }
            __syncthreads();

            const u32 k_lo = grp * 12u;
            const u32 k_hi = k_lo + 12u;
            for (u32 k = k_lo; k < k_hi; ++k) {
                const float av0 = s_act[buf][0][k];
                const float av1 = (tc > 1u) ? s_act[buf][1][k] : 0.0f;
                const float av2 = (tc > 2u) ? s_act[buf][2][k] : 0.0f;
                const float av3 = (tc > 3u) ? s_act[buf][3][k] : 0.0f;
                if ((av0 > 0.0f || av1 > 0.0f || av2 > 0.0f || av3 > 0.0f) && valid_lane) {
                    const u64 abs_col = u64(em.offset) + u64(j0 + k);
                    const u32 ob = u32(__ldg(live_blk_idx + abs_col));
                    if (ob != cb) {
                        cb = ob;
                        const uint2 s8 = *reinterpret_cast<const uint2*>(
                            s2_blk + exp_s2_base + u64(ob) * u64(args.out_dim) + row_base
                        );
                        sc0 = nc_ue8m0_to_f32(s8.x & 0xFFu);
                        sc1 = nc_ue8m0_to_f32((s8.x >> 8u) & 0xFFu);
                        sc2 = nc_ue8m0_to_f32((s8.x >> 16u) & 0xFFu);
                        sc3 = nc_ue8m0_to_f32(s8.x >> 24u);
                        sc4 = nc_ue8m0_to_f32(s8.y & 0xFFu);
                        sc5 = nc_ue8m0_to_f32((s8.y >> 8u) & 0xFFu);
                        sc6 = nc_ue8m0_to_f32((s8.y >> 16u) & 0xFFu);
                        sc7 = nc_ue8m0_to_f32(s8.y >> 24u);
                    }
                    const u32 pk32 = nc_ld_cs_u32(reinterpret_cast<const u32*>(
                        w2_col + abs_col * u64(col_bytes) + (row_base >> 1u)
                    ));
                    const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk32 & 0xFFu));
                    const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 8u) & 0xFFu));
                    const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk32 >> 16u) & 0xFFu));
                    const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk32 >> 24u));
                    const float w0 = f0.x * sc0, w1 = f0.y * sc1, w2 = f1.x * sc2, w3 = f1.y * sc3;
                    const float w4 = f2.x * sc4, w5 = f2.y * sc5, w6 = f3.x * sc6, w7 = f3.y * sc7;
                    #define NC_FW2_ACC(R, AV) if ((AV) > 0.0f) { \
                        acc[(R)][0] = fmaf((AV), w0, acc[(R)][0]); acc[(R)][1] = fmaf((AV), w1, acc[(R)][1]); \
                        acc[(R)][2] = fmaf((AV), w2, acc[(R)][2]); acc[(R)][3] = fmaf((AV), w3, acc[(R)][3]); \
                        acc[(R)][4] = fmaf((AV), w4, acc[(R)][4]); acc[(R)][5] = fmaf((AV), w5, acc[(R)][5]); \
                        acc[(R)][6] = fmaf((AV), w6, acc[(R)][6]); acc[(R)][7] = fmaf((AV), w7, acc[(R)][7]); \
                    }
                    NC_FW2_ACC(0, av0);
                    if (tc > 1u) { NC_FW2_ACC(1, av1); }
                    if (tc > 2u) { NC_FW2_ACC(2, av2); }
                    if (tc > 3u) { NC_FW2_ACC(3, av3); }
                    #undef NC_FW2_ACC
                }
            }
            buf ^= 1u;
        }
        __syncthreads();
        for (u32 r = 0u; r < tc; ++r) {
            if (grp == 1u && valid_lane) {
                #pragma unroll
                for (u32 o = 0u; o < 8u; ++o) s_red[row_base + o] = acc[r][o];
            }
            __syncthreads();
            if (grp == 0u && valid_lane) {
                float* __restrict__ dst =
                    slots_part + (u64(s_pairs[t0 + r]) * u64(args.k_splits) + u64(split)) * u64(args.out_dim) + row_base;
                #pragma unroll
                for (u32 o = 0u; o < 8u; ++o) dst[o] = acc[r][o] + s_red[row_base + o];
            }
            __syncthreads();
        }
    }
}

// Parallel coalesced deterministic reduction of `k_splits` L2-hot partial slots × `topk_weights`.
// Grid: (dim.div_ceil(32), rows, 1), Block: (32, 1, 1) -> 96 CTAs for rows=4 (zero join() stalls!).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_moe_reduce_topk_split(
    nc_args_moe_reduce_split args,
    const float* __restrict__ slots_part,
    const float* __restrict__ topk_weights,
    float* __restrict__ out
) {
    const u32 row = blockIdx.y;
    const u32 d = blockIdx.x * 32u + threadIdx.x;
    if (row >= args.rows || d >= args.dim) return;
    const u32 ks = args.k_splits;
    const u32 D = args.dim;
    float acc = 0.0f;
    for (u32 k = 0u; k < args.top_k; ++k) {
        const u32 pair = row * args.top_k + k;
        const float w = __ldg(topk_weights + pair);
        float ps = 0.0f;
        const u64 pbase = u64(pair) * u64(ks) * u64(D) + d;
        for (u32 sp = 0u; sp < ks; ++sp) {
            ps += __ldg(slots_part + pbase + u64(sp) * u64(D));
        }
        acc = fmaf(w, ps, acc);
    }
    out[u64(row) * u64(D) + d] = acc;
}

// ---- 9. Cross-Session Batched Stateful & Screened LM Head Kernels ----------

struct nc_batch_sess {
    u32 row_start;
    u32 row_len;
    u32 pos0;
    u32 kv_cap;
};
static_assert(sizeof(nc_batch_sess) == 16, "nc_batch_sess layout");

struct nc_batch_row {
    u32 sess_idx;
    u32 pos;
    u32 kv_cap;
    u32 row_in_sess;
};
static_assert(sizeof(nc_batch_row) == 16, "nc_batch_row layout");

struct nc_args_gdp_conv_qkv_batch {
    u32 n_sessions;
    u32 q_channels;
    u32 k_channels;
    u32 v_channels;
    u32 kernel_size;
    u32 save_snaps;
    u32 snap_depth;
};
static_assert(sizeof(nc_args_gdp_conv_qkv_batch) == 28, "nc_args_gdp_conv_qkv_batch layout");

struct nc_args_gdp_rec_batch {
    u32 n_sessions;
    u32 n_heads;
    u32 qk_dim;
    u32 v_dim;
    u32 num_householder;
    u32 save_snaps;
    u32 snap_depth;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_rec_batch) == 36, "nc_args_gdp_rec_batch layout");

struct nc_args_kv_write_batch {
    u32 rows;
    u32 head_dim;
    float eps;
    float amax_floor;
};
static_assert(sizeof(nc_args_kv_write_batch) == 16, "nc_args_kv_write_batch layout");

struct nc_args_idx_scores_batch {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 topk;
    u32 score_stride;
};
static_assert(sizeof(nc_args_idx_scores_batch) == 20, "nc_args_idx_scores_batch layout");

struct nc_args_idx_topk_batch {
    u32 rows;
    u32 score_stride;
    u32 topk;
};
static_assert(sizeof(nc_args_idx_topk_batch) == 12, "nc_args_idx_topk_batch layout");

struct nc_args_mqa_attn_batch {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 topk;
    float scale;
};
static_assert(sizeof(nc_args_mqa_attn_batch) == 20, "nc_args_mqa_attn_batch layout");

struct nc_args_lm_q1_refine_batch {
    u32 rows;
    u32 vocab;
    u32 in_dim;
    u32 n_cand;
    u32 out_row_offset;
};
static_assert(sizeof(nc_args_lm_q1_refine_batch) == 20, "nc_args_lm_q1_refine_batch layout");

// Cross-session batched 3-in-1 Q/K/V GDP causal conv1d + SiLU with optional per-session
// inline rollback snapshots (`snaps[s * snap_depth + t]`).
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), n_sessions, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_silu_qkv_batch(
    nc_args_gdp_conv_qkv_batch args,
    const nc_batch_sess* __restrict__ sess_meta,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const u16* __restrict__ q_w,
    const u16* __restrict__ k_w,
    const u16* __restrict__ v_w,
    const u64* __restrict__ q_state_ptrs,
    const u64* __restrict__ k_state_ptrs,
    const u64* __restrict__ v_state_ptrs,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    float* __restrict__ q_snaps,
    float* __restrict__ k_snaps,
    float* __restrict__ v_snaps
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 s = blockIdx.y;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total || s >= args.n_sessions) return;

    const nc_batch_sess sm = sess_meta[s];
    const float* src;
    const u16* w;
    float* state;
    float* dst;
    float* snaps;
    u32 ch;
    u32 c;
    if (gid < args.q_channels) {
        src = q_src;
        w = q_w;
        state = reinterpret_cast<float*>(q_state_ptrs[s]);
        dst = q_dst;
        snaps = q_snaps;
        ch = args.q_channels;
        c = gid;
    } else if (gid < qk) {
        src = k_src;
        w = k_w;
        state = reinterpret_cast<float*>(k_state_ptrs[s]);
        dst = k_dst;
        snaps = k_snaps;
        ch = args.k_channels;
        c = gid - args.q_channels;
    } else {
        src = v_src;
        w = v_w;
        state = reinterpret_cast<float*>(v_state_ptrs[s]);
        dst = v_dst;
        snaps = v_snaps;
        ch = args.v_channels;
        c = gid - qk;
    }

    const u32 k = args.kernel_size;
    const u32 lags = k - 1u;
    const u64 snap_stride = u64(lags) * u64(ch);
    const u64 sess_snap_base = u64(s) * u64(args.snap_depth);

    float wt[NC_MAX_CONV_K];
    float st[NC_MAX_CONV_K];
    const u16* __restrict__ w_row = w + u64(c) * u64(k);
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        wt[j] = (j < k) ? nc_bf16_to_f32(w_row[j]) : 0.0f;
        st[j] = (j < lags) ? state[u64(j) * u64(ch) + c] : 0.0f;
    }

    for (u32 t = 0u; t < sm.row_len; ++t) {
        const u64 row = u64(sm.row_start) + u64(t);
        const float xv = src[row * u64(ch) + c];
        float acc = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
            if (j < lags) acc = fmaf(st[j], wt[j], acc);
            else if (j == lags) acc = fmaf(xv, wt[j], acc);
        }
        dst[row * u64(ch) + c] = nc_silu(acc);

        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K - 1u; ++j) {
            if (j + 1u < lags) st[j] = st[j + 1u];
            else if (j + 1u == lags) st[j] = xv;
        }

        if (args.save_snaps != 0u && t + 1u < sm.row_len) {
            float* __restrict__ sp = snaps + (sess_snap_base + u64(t)) * snap_stride;
            #pragma unroll
            for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
                if (j < lags) sp[u64(j) * u64(ch) + c] = st[j];
            }
        }
    }

    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) state[u64(j) * u64(ch) + c] = st[j];
    }
}

// Cross-session batched multi-Householder GDP recurrence with optional per-session
// inline rollback snapshots (`state_snaps[s * snap_depth + t]`).
// Grid: (v_dim.div_ceil(4), n_heads, n_sessions), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_gdp_recurrence_batch(
    nc_args_gdp_rec_batch args,
    const nc_batch_sess* __restrict__ sess_meta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    const u64* __restrict__ state_ptrs,
    float* __restrict__ state_snaps,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v_row = blockIdx.x * 4u + warp;
    const u32 h = blockIdx.y;
    const u32 s = blockIdx.z;
    if (h >= args.n_heads || v_row >= args.v_dim || s >= args.n_sessions) return;

    const nc_batch_sess sm = sess_meta[s];
    const u32 K = args.qk_dim;
    const u32 V = args.v_dim;
    const u32 H = args.n_heads;
    const u32 U = args.num_householder;
    const float neg_exp_a = -expf(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);
    const u64 row_off = (u64(h) * u64(V) + u64(v_row)) * u64(K);
    const u64 state_elems = u64(H) * u64(V) * u64(K);
    const u64 sess_snap_base = u64(s) * u64(args.snap_depth);
    float* __restrict__ s_ptr = reinterpret_cast<float*>(state_ptrs[s]) + row_off;

    float s_reg[8];
    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        s_reg[c] = (idx < K) ? s_ptr[idx] : 0.0f;
    }

    for (u32 t = 0u; t < sm.row_len; ++t) {
        const u64 row = u64(sm.row_start) + u64(t);
        const float d_logit = decay_in[row * u64(H) + h];
        const float log_g = neg_exp_a * nc_softplus(d_logit + bias_h);
        const float decay = expf(log_g);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) s_reg[c] *= decay;

        const u64 kv_tok_h = row * u64(H) + u64(h);
        for (u32 u = 0u; u < U; ++u) {
            const float* __restrict__ k_ptr = k + (kv_tok_h * u64(U) + u64(u)) * u64(K);
            float k_reg[8];
            float k_ss = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                const float kv = (idx < K) ? k_ptr[idx] : 0.0f;
                k_reg[c] = kv;
                k_ss = fmaf(kv, kv, k_ss);
            }
            const float k_inv = rsqrtf(nc_warp_sum_all(k_ss) + args.eps);
            float pred_v = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                k_reg[c] *= k_inv;
                pred_v = fmaf(s_reg[c], k_reg[c], pred_v);
            }
            pred_v = nc_warp_sum_all(pred_v);
            const float v_val = v[(kv_tok_h * u64(U) + u64(u)) * u64(V) + v_row];
            const float beta = nc_sigmoid(beta_in[kv_tok_h * u64(U) + u64(u)]);
            const float delta = beta * (v_val - pred_v);
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) s_reg[c] = fmaf(delta, k_reg[c], s_reg[c]);
        }

        const float* __restrict__ q_ptr = q + kv_tok_h * u64(K);
        float q_reg[8];
        float q_ss = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const u32 idx = c * 32u + lane;
            const float qv = (idx < K) ? q_ptr[idx] : 0.0f;
            q_reg[c] = qv;
            q_ss = fmaf(qv, qv, q_ss);
        }
        const float q_inv = rsqrtf(nc_warp_sum_all(q_ss) + args.eps) * args.q_scale;
        float o_val = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) o_val = fmaf(s_reg[c], q_reg[c] * q_inv, o_val);
        o_val = nc_warp_sum(o_val);
        if (lane == 0u) out[kv_tok_h * u64(V) + v_row] = o_val;

        if (args.save_snaps != 0u && t + 1u < sm.row_len) {
            float* __restrict__ sp = state_snaps + (sess_snap_base + u64(t)) * state_elems + row_off;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                if (idx < K) sp[idx] = s_reg[c];
            }
        }
    }

    #pragma unroll
    for (u32 c = 0u; c < 8u; ++c) {
        const u32 idx = c * 32u + lane;
        if (idx < K) s_ptr[idx] = s_reg[c];
    }
}

// Cross-session batched 528-byte FP8 MQA KV cache write.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_fp8_kv_write_batch(
    nc_args_kv_write_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const u64* __restrict__ kv_ptrs
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    if (rm.pos >= rm.kv_cap) return;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_max[4];
    const u32 D = args.head_dim;
    const u32 G = 128u;
    u8* __restrict__ kv_cache = reinterpret_cast<u8*>(kv_ptrs[rm.sess_idx]);
    u8* __restrict__ dst = kv_cache + u64(rm.pos) * u64(NC_FP8_KV_ROW_BYTES);
    float* __restrict__ scales = reinterpret_cast<float*>(dst + 2u * D);
    for (u32 part = 0u; part < 2u; ++part) {
        const float* __restrict__ src = (part == 0u ? k : v) + u64(row) * u64(D);
        for (u32 g = 0u; g < 2u; ++g) {
            const float val = src[g * G + tid];
            float amax = nc_warp_max_all(fabsf(val));
            if (lane == 0u) s_max[warp] = amax;
            __syncthreads();
            if (warp == 0u) {
                float m = (lane < 4u) ? s_max[lane] : 0.0f;
                m = nc_warp_max_all(m);
                if (lane == 0u) s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
            }
            __syncthreads();
            const float scale = s_max[0];
            const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
            dst[part * D + g * G + tid] = nc_f32_to_e4m3(val * inv_scale);
            if (tid == 0u) scales[part * 2u + g] = scale;
            __syncthreads();
        }
    }
}

// Cross-session batched BF16 MQA KV cache write.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_mqa_bf16_kv_write_batch(
    nc_args_kv_write_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const u64* __restrict__ kv_ptrs
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    if (rm.pos >= rm.kv_cap) return;
    const u32 D = args.head_dim;
    u16* __restrict__ kv_cache = reinterpret_cast<u16*>(kv_ptrs[rm.sess_idx]);
    u16* __restrict__ dst = kv_cache + u64(rm.pos) * u64(2u * D);
    const float* __restrict__ k_row = k + u64(row) * u64(D);
    const float* __restrict__ v_row = v + u64(row) * u64(D);
    for (u32 d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = nc_f32_to_bf16(k_row[d]);
        dst[D + d] = nc_f32_to_bf16(v_row[d]);
    }
}

// Cross-session batched FP8 DSA indexer K cache write.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_k_cache_write_batch(
    nc_args_kv_write_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ k,
    const u16* __restrict__ norm_w,
    const u16* __restrict__ norm_b,
    const u64* __restrict__ idx_k_ptrs
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    if (rm.pos >= rm.kv_cap) return;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_buf[4];
    __shared__ float s_norm[256];
    const float* __restrict__ src = k + u64(row) * u64(args.head_dim);
    float sum_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) sum_v += src[d];
    sum_v = nc_warp_sum(sum_v);
    if (lane == 0u) s_buf[warp] = sum_v;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) s_buf[0] = tot / float(args.head_dim);
    }
    __syncthreads();
    const float mean = s_buf[0];
    float var_v = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        const float diff = src[d] - mean;
        var_v = fmaf(diff, diff, var_v);
    }
    var_v = nc_warp_sum(var_v);
    if (lane == 0u) s_buf[warp] = var_v;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) s_buf[0] = rsqrtf(tot / float(args.head_dim) + args.eps);
    }
    __syncthreads();
    const float rstd = s_buf[0];
    float amax = 0.0f;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        float y = (src[d] - mean) * rstd * nc_bf16_to_f32(norm_w[d]) + nc_bf16_to_f32(norm_b[d]);
        y = nc_bf16_to_f32(nc_f32_to_bf16(y));
        s_norm[d] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) s_buf[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) s_buf[0] = nc_pow2_ceil_scale(m, args.amax_floor);
    }
    __syncthreads();
    const float scale = s_buf[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const u64 row_stride = u64(args.head_dim) + 4u;
    u8* __restrict__ k_cache = reinterpret_cast<u8*>(idx_k_ptrs[rm.sess_idx]);
    u8* __restrict__ dst = k_cache + u64(rm.pos) * row_stride;
    for (u32 d = tid; d < args.head_dim; d += blockDim.x) {
        dst[d] = nc_f32_to_e4m3(s_norm[d] * inv_scale);
    }
    if (tid == 0u) {
        *reinterpret_cast<float*>(dst + args.head_dim) = scale;
    }
}

// Cross-session batched causal FP8 indexer ReLU scoring (skips rows with `seq_len <= topk`).
// Grid: (score_stride.div_ceil(16), rows, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_scores_batch(
    nc_args_idx_scores_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u64* __restrict__ idx_k_ptrs,
    float* __restrict__ scores
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.y;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    const u32 seq_len = rm.pos + 1u;
    const u32 block_key0 = blockIdx.x * 16u;
    if (seq_len <= args.topk || block_key0 >= seq_len) return;

    const u32 D = args.head_dim;
    const u32 H = args.n_heads;
    const u64 k_stride = u64(D) + 4u;
    const u8* __restrict__ q_row = q_fp8 + u64(row) * u64(H) * u64(D);
    const float* __restrict__ w_row = weights + u64(row) * u64(H);
    const u8* __restrict__ k_cache = reinterpret_cast<const u8*>(idx_k_ptrs[rm.sess_idx]);

    if (D == 128u && H == 4u) {
        nc_idx_scores_h4(q_row, w_row, k_cache, scores + u64(row) * args.score_stride, block_key0, seq_len);
        return;
    }
    if (D == 128u && H <= NC_MAX_IDX_HEADS) {
        __shared__ u32 s_q32[NC_MAX_IDX_HEADS * 32u];
        __shared__ float s_w[NC_MAX_IDX_HEADS];
        const u32 total_q32 = H * 32u;
        for (u32 i = tid; i < total_q32; i += blockDim.x) {
            s_q32[i] = *reinterpret_cast<const u32*>(q_row + u64(i) * 4u);
        }
        if (tid < H) s_w[tid] = w_row[tid];
        __syncthreads();

        for (u32 rep = 0u; rep < 4u; ++rep) {
            const u32 key_idx = block_key0 + rep * 4u + warp;
            if (key_idx >= seq_len) continue;
            const u8* __restrict__ k_row = k_cache + u64(key_idx) * k_stride;
            const float k_scale = *reinterpret_cast<const float*>(k_row + 128u);
            const u32 k4 = *reinterpret_cast<const u32*>(k_row + lane * 4u);
            const float k0 = nc_e4m3_to_f32(k4 & 0xFFu);
            const float k1 = nc_e4m3_to_f32((k4 >> 8u) & 0xFFu);
            const float k2 = nc_e4m3_to_f32((k4 >> 16u) & 0xFFu);
            const float k3 = nc_e4m3_to_f32(k4 >> 24u);

            float total = 0.0f;
            for (u32 h = 0u; h < H; ++h) {
                const u32 q4 = s_q32[h * 32u + lane];
                float dot = nc_e4m3_to_f32(q4 & 0xFFu) * k0;
                dot = fmaf(nc_e4m3_to_f32((q4 >> 8u) & 0xFFu), k1, dot);
                dot = fmaf(nc_e4m3_to_f32((q4 >> 16u) & 0xFFu), k2, dot);
                dot = fmaf(nc_e4m3_to_f32(q4 >> 24u), k3, dot);
                dot = nc_warp_sum(dot);
                if (lane == 0u) total = fmaf(s_w[h], fmaxf(0.0f, dot) * k_scale, total);
            }
            if (lane == 0u) scores[u64(row) * u64(args.score_stride) + key_idx] = total;
        }
        return;
    }

    for (u32 rep = 0u; rep < 4u; ++rep) {
        const u32 key_idx = block_key0 + rep * 4u + warp;
        if (key_idx >= seq_len) continue;
        const u8* __restrict__ k_row = k_cache + u64(key_idx) * k_stride;
        const float k_scale = *reinterpret_cast<const float*>(k_row + D);
        float k_reg[8];
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const u32 idx = c * 32u + lane;
            k_reg[c] = (idx < D) ? nc_e4m3_to_f32(k_row[idx]) : 0.0f;
        }
        float total = 0.0f;
        for (u32 h = 0u; h < H; ++h) {
            const u8* __restrict__ qh = q_row + u64(h) * u64(D);
            float dot = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 8u; ++c) {
                const u32 idx = c * 32u + lane;
                if (idx < D) dot = fmaf(nc_e4m3_to_f32(qh[idx]), k_reg[c], dot);
            }
            dot = nc_warp_sum(dot);
            if (lane == 0u) total = fmaf(w_row[h], fmaxf(0.0f, dot) * k_scale, total);
        }
        if (lane == 0u) scores[u64(row) * u64(args.score_stride) + key_idx] = total;
    }
}

// Cross-session batched deterministic 4-pass radix top-k selection.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_idx_topk_select_batch(
    nc_args_idx_topk_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 seq_len = row_meta[row].pos + 1u;
    int32_t* __restrict__ dst = topk_out + u64(row) * u64(args.topk);

    if (seq_len <= args.topk) {
        for (u32 j = tid; j < args.topk; j += blockDim.x) {
            dst[j] = (j < seq_len) ? int32_t(j) : -1;
        }
        return;
    }

    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    __shared__ u32 hist[256];
    __shared__ u32 s_prefix;
    __shared__ u32 s_remaining;
    if (tid == 0u) {
        s_prefix = 0u;
        s_remaining = args.topk;
    }
    __syncthreads();

    for (u32 pass = 0u; pass < 4u; ++pass) {
        const u32 shift = 24u - pass * 8u;
        const u32 prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        const u32 cur_prefix = s_prefix;
        hist[tid] = 0u;
        __syncthreads();
        for (u32 j = tid; j < seq_len; j += blockDim.x) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            if ((ord & prefix_mask) == cur_prefix) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            u32 rem = s_remaining;
            u32 chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 cnt = hist[b];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    chosen = u32(b);
                    break;
                }
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const u32 thresh = s_prefix;
    const u32 eq_keep = s_remaining;
    const u32 total_gt = args.topk - eq_keep;

    __shared__ u32 s_gt_warp[8];
    __shared__ u32 s_eq_warp[8];
    __shared__ u32 s_gt_base;
    __shared__ u32 s_eq_base;
    if (tid == 0u) {
        s_gt_base = 0u;
        s_eq_base = 0u;
    }
    __syncthreads();

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);

    for (u32 base = 0u; base < seq_len; base += blockDim.x) {
        const u32 j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < seq_len) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            is_gt = (ord > thresh);
            is_eq = (ord == thresh);
        }
        const u32 gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        const u32 eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const u32 gt_in_warp = __popc(gt_ballot & lower_mask);
        const u32 eq_in_warp = __popc(eq_ballot & lower_mask);
        if (lane == 31u) {
            s_gt_warp[warp] = __popc(gt_ballot);
            s_eq_warp[warp] = __popc(eq_ballot);
        }
        __syncthreads();
        if (tid == 0u) {
            u32 g_sum = 0u;
            u32 e_sum = 0u;
            for (u32 w = 0u; w < 8u; ++w) {
                u32 gc = s_gt_warp[w];
                u32 ec = s_eq_warp[w];
                s_gt_warp[w] = g_sum;
                s_eq_warp[w] = e_sum;
                g_sum += gc;
                e_sum += ec;
            }
            hist[0] = g_sum;
            hist[1] = e_sum;
        }
        __syncthreads();
        const u32 gt_pos = s_gt_base + s_gt_warp[warp] + gt_in_warp;
        const u32 eq_pos = s_eq_base + s_eq_warp[warp] + eq_in_warp;
        if (is_gt && gt_pos < total_gt) {
            dst[gt_pos] = int32_t(j);
        } else if (is_eq && eq_pos < eq_keep) {
            dst[total_gt + eq_pos] = int32_t(j);
        }
        __syncthreads();
        if (tid == 0u) {
            s_gt_base += hist[0];
            s_eq_base += hist[1];
        }
        __syncthreads();
    }
}

// Grid (rows, splits, 1), one 512-thread CTA per key range. The batch
// stores one pointer per session and an absolute position per packed row.
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_mqa_sharedkv_splitk(
    nc_args_mqa_sharedkv args, u32 fp8, u32 batched, const u32* __restrict__ positions,
    const float* __restrict__ q, const void* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices, float* __restrict__ partial_acc,
    float* __restrict__ partial_ml
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const void* kv = kv_cache;
    u32 pos;
    if (batched) {
        const nc_batch_row rm = reinterpret_cast<const nc_batch_row*>(positions)[row];
        pos = rm.pos;
        kv = reinterpret_cast<const void*>(static_cast<const u64*>(kv_cache)[rm.sess_idx]);
    } else {
        pos = (args.use_pos_dev ? positions[0] + args.pos_offset : args.pos0) + row;
    }
    nc_mqa_sharedkv(args.n_heads, args.topk, args.scale, pos + 1u, fp8 != 0u,
                    q, kv, topk_indices, partial_acc, partial_ml);
}

// Cross-session batched cooperative shared-KV FP8 Sparse MQA attention (`head_dim == 256`, `n_heads <= 16`).
// Grid: (rows, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_mqa_fp8_attn_sharedkv_batch(
    nc_args_mqa_attn_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ q,
    const u64* __restrict__ kv_ptrs,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    const u32 seq_len = rm.pos + 1u;
    const auto* kv_cache = reinterpret_cast<const u8*>(kv_ptrs[rm.sess_idx]);
    nc_mqa_sharedkv(args.n_heads, args.topk, args.scale, seq_len, true,
                    q, kv_cache, topk_indices, out, nullptr);
}

// Cross-session batched cooperative shared-KV BF16 Sparse MQA attention (`head_dim == 256`, `n_heads <= 16`).
// Grid: (rows, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_mqa_bf16_attn_sharedkv_batch(
    nc_args_mqa_attn_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ q,
    const u64* __restrict__ kv_ptrs,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    const u32 seq_len = rm.pos + 1u;
    const auto* kv_cache = reinterpret_cast<const u16*>(kv_ptrs[rm.sess_idx]);
    nc_mqa_sharedkv(args.n_heads, args.topk, args.scale, seq_len, false,
                    q, kv_cache, topk_indices, out, nullptr);
}

// K-tiled Exact Cauchy-Schwarz Q4 target LM head screening for up to 16 rows in ONE
// single pass over `q4` (19.3 KiB SMEM, bit-exact with `kernel_nemochonk_lm_head_q4_screen`).
// Grid: (vocab.div_ceil(8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q4_screen_batch(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u32* __restrict__ x_pack,
    const u8* __restrict__ q4,
    const u16* __restrict__ s4,
    const float* __restrict__ err_norm,
    const u32* __restrict__ suppressed_mask,
    float* __restrict__ ub_out,
    u32* __restrict__ best_lb_ord,
    u64* __restrict__ best_approx_pair
) {
    (void)x;
    __shared__ int32_t s_qx[16][256]; // 16 KiB (1024-dim K-tile)
    __shared__ float s_sx[16][16];    // 1 KiB
    __shared__ int32_t s_bx[16][32];  // 2 KiB
    __shared__ float s_norm_x[16];
    __shared__ float s_err_x[16];
    __shared__ u32 s_best_lb[16];
    __shared__ unsigned long long s_best_pair[16];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 v = blockIdx.x * 8u + warp;
    const u32 nr = (args.rows <= 16u) ? args.rows : 16u;
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u;
    const u32 n_half = D >> 5u;

    if (tid < nr) {
        const u32* __restrict__ xp = x_pack + u64(tid) * u64(NC_LM_XPACK_STRIDE);
        s_norm_x[tid] = reinterpret_cast<const float*>(xp)[0];
        s_err_x[tid] = reinterpret_cast<const float*>(xp)[1];
        s_best_lb[tid] = 0u;
        s_best_pair[tid] = 0ull;
    }

    bool active = (v < args.vocab);
    if (active && args.has_suppressed != 0u) {
        if ((__ldg(suppressed_mask + (v >> 5u)) >> (v & 31u)) & 1u) {
            active = false;
        }
    }

    float acc[16];
    #pragma unroll
    for (u32 r = 0u; r < 16u; ++r) acc[r] = 0.0f;

    const u8* __restrict__ q4_row = active ? (q4 + u64(v) * u64(D >> 1u)) : q4;
    const u16* __restrict__ s4_row = active ? (s4 + u64(v) * u64(n_blk)) : s4;

    for (u32 k0 = 0u; k0 < D; k0 += 1024u) {
        const u32 k_end = (k0 + 1024u < D) ? (k0 + 1024u) : D;
        const u32 tile_q4 = (k_end - k0) >> 2u;
        const u32 tile_blk = (k_end - k0) >> 6u;
        const u32 tile_half = (k_end - k0) >> 5u;
        const u32 q4_base = k0 >> 2u;
        const u32 blk_base = k0 >> 6u;
        const u32 half_base = k0 >> 5u;

        for (u32 r = 0u; r < nr; ++r) {
            const u32* __restrict__ xp = x_pack + u64(r) * u64(NC_LM_XPACK_STRIDE);
            const float* __restrict__ sxp = reinterpret_cast<const float*>(xp + 16u);
            const int32_t* __restrict__ bxp = reinterpret_cast<const int32_t*>(xp + 80u);
            const int32_t* __restrict__ qxp = reinterpret_cast<const int32_t*>(xp + 256u);
            if (tid < tile_q4) s_qx[r][tid] = qxp[q4_base + tid];
            if (tid < tile_blk) s_sx[r][tid] = sxp[blk_base + tid];
            if (tid < tile_half) s_bx[r][tid] = bxp[half_base + tid];
        }
        __syncthreads();

        if (active) {
            const u32 half_b = half_base + lane;
            if (half_b < n_half) {
                const u32 local_b = lane >> 1u;
                const float sw = nc_fp16_to_f32(__ldg(s4_row + blk_base + local_b));
                const uint4 wv = *reinterpret_cast<const uint4*>(q4_row + u64(half_b) * 16u);
                const u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
                int32_t i_lo[4];
                int32_t i_hi[4];
                #pragma unroll
                for (u32 u = 0u; u < 4u; ++u) {
                    const u32 p = ws[u];
                    const u32 lo4 = (p & 0x0Fu)
                        | ((p & 0xF0u) << 4u)
                        | ((p & 0x0F00u) << 8u)
                        | ((p & 0xF000u) << 12u);
                    const u32 ph = p >> 16u;
                    const u32 hi4 = (ph & 0x0Fu)
                        | ((ph & 0xF0u) << 4u)
                        | ((ph & 0x0F00u) << 8u)
                        | ((ph & 0xF000u) << 12u);
                    i_lo[u] = static_cast<int32_t>(lo4);
                    i_hi[u] = static_cast<int32_t>(hi4);
                }
                const u32 qoff = lane * 8u;
                for (u32 r = 0u; r < nr; ++r) {
                    int32_t dr = 0;
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        dr = __dp4a(i_lo[u], s_qx[r][qoff + u * 2u], dr);
                        dr = __dp4a(i_hi[u], s_qx[r][qoff + u * 2u + 1u], dr);
                    }
                    acc[r] = fmaf(float(dr - s_bx[r][lane]), sw * s_sx[r][local_b], acc[r]);
                }
            }
        }
        __syncthreads();
    }

    if (v < args.vocab) {
        const float2 ew = active
            ? __ldg(reinterpret_cast<const float2*>(err_norm) + v)
            : make_float2(0.0f, 0.0f);
        for (u32 r = 0u; r < nr; ++r) {
            const float s = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                if (active) {
                    const float margin = (ew.x * s_norm_x[r] + ew.y * s_err_x[r]) * 1.0005f + 1e-4f;
                    const float ub = s + margin;
                    const float lb = s - margin;
                    ub_out[u64(r) * u64(args.vocab) + v] = ub;
                    const u32 lb_ord = nc_f32_to_ord(lb);
                    const u32 ap_ord = nc_f32_to_ord(s);
                    atomicMax(&s_best_lb[r], lb_ord);
                    const unsigned long long pair =
                        (static_cast<unsigned long long>(ap_ord) << 32u)
                        | static_cast<unsigned long long>(v);
                    atomicMax(&s_best_pair[r], pair);
                } else {
                    ub_out[u64(r) * u64(args.vocab) + v] = -INFINITY;
                }
            }
        }
    }
    __syncthreads();

    if (tid < nr) {
        const u32 lb_ord = s_best_lb[tid];
        if (lb_ord > 0u) atomicMax(&best_lb_ord[tid], lb_ord);
        const unsigned long long pair = s_best_pair[tid];
        if (pair > 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&best_approx_pair[tid]), pair);
        }
    }
}

// Cross-session batched 1-bit MTP draft LM head screening (`rows <= 4`, `in_dim <= 4096`).
// Reads the 1-bit shadow matrix ONCE across all `nr <= 4` sessions and emits
// `gridDim.x` (384) top candidate vocab IDs per row into `cand_ids[r * gridDim.x + blockIdx.x]`.
// Grid: (384, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q1_screen_batch(
    nc_args_lm_screen args,
    const float* __restrict__ x,
    const u8* __restrict__ q1,
    const u16* __restrict__ s1_row,
    const u32* __restrict__ suppressed_mask,
    u32* __restrict__ cand_ids
) {
    __shared__ int32_t s_qx[4][64][17];
    __shared__ float s_sx[4][64];
    __shared__ int32_t s_sum_qx[4][64];
    __shared__ float s_val[4][32];
    __shared__ u32 s_id[4][32];

    const u32 tid = threadIdx.x;
    const u32 nr = (args.rows <= 4u) ? args.rows : 4u;
    const u32 D = args.in_dim;
    const u32 n_blk = D >> 6u;
    const u32 row_bytes = D >> 3u;
    const u32 n_u4 = row_bytes >> 4u;

    const u32 qsw = tid >> 4u;
    const u32 qsl = tid & 15u;
    for (u32 r = 0u; r < nr; ++r) {
        const float* __restrict__ xr = x + u64(r) * u64(D);
        for (u32 b = qsw; b < n_blk; b += 16u) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + b * 64u + qsl * 4u));
            float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q0 = __float2int_rn(xv.x * inv);
            int q1v = __float2int_rn(xv.y * inv);
            int q2v = __float2int_rn(xv.z * inv);
            int q3 = __float2int_rn(xv.w * inv);
            q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
            q1v = (q1v < -127) ? -127 : ((q1v > 127) ? 127 : q1v);
            q2v = (q2v < -127) ? -127 : ((q2v > 127) ? 127 : q2v);
            q3 = (q3 < -127) ? -127 : ((q3 > 127) ? 127 : q3);
            const u32 pk = (u32(u8(q0)))
                | (u32(u8(q1v)) << 8u)
                | (u32(u8(q2v)) << 16u)
                | (u32(u8(q3)) << 24u);
            s_qx[r][b][qsl] = static_cast<int32_t>(pk);
            int32_t bsum = q0 + q1v + q2v + q3;
            bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 8);
            bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 4);
            bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 2);
            bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 1);
            if (qsl == 0u) {
                s_sx[r][b] = sc;
                s_sum_qx[r][b] = bsum;
            }
        }
    }
    __syncthreads();

    const u32 sw = tid >> 3u;
    const u32 sl = tid & 7u;
    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    u32 best_id[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    const u32 stride_v = gridDim.x * 32u;

    for (u32 v = blockIdx.x * 32u + sw; v < args.vocab; v += stride_v) {
        bool ok = true;
        if (args.has_suppressed != 0u) {
            if ((__ldg(suppressed_mask + (v >> 5u)) >> (v & 31u)) & 1u) {
                ok = false;
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const uint4* __restrict__ wp = reinterpret_cast<const uint4*>(q1 + u64(v) * u64(row_bytes));
            #pragma unroll 3
            for (u32 idx = sl; idx < n_u4; idx += 8u) {
                const uint4 wv = __ldcs(wp + idx);
                const u32 b0 = idx * 2u;
                #define NC_Q1B_WORD(W, B_IDX, QOFF, R_IDX, DACC) do { \
                    const u32 _w = (W); \
                    const int32_t* _qp = &s_qx[(R_IDX)][(B_IDX)][(QOFF)]; \
                    (DACC) = __dp4a(static_cast<int32_t>(((_w & 0xFu) * 0x00204081u) & 0x01010101u), _qp[0], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[1], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 8u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[2], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[3], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 16u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[4], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 20u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[5], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>((((_w >> 24u) & 0xFu) * 0x00204081u) & 0x01010101u), _qp[6], (DACC)); \
                    (DACC) = __dp4a(static_cast<int32_t>(((_w >> 28u) * 0x00204081u) & 0x01010101u), _qp[7], (DACC)); \
                } while (0)
                for (u32 r = 0u; r < nr; ++r) {
                    int32_t d0 = 0, d1 = 0;
                    NC_Q1B_WORD(wv.x, b0, 0u, r, d0);
                    NC_Q1B_WORD(wv.y, b0, 8u, r, d0);
                    NC_Q1B_WORD(wv.z, b0 + 1u, 0u, r, d1);
                    NC_Q1B_WORD(wv.w, b0 + 1u, 8u, r, d1);
                    acc[r] = fmaf(
                        float(d0 * 2 - s_sum_qx[r][b0]),
                        s_sx[r][b0],
                        fmaf(float(d1 * 2 - s_sum_qx[r][b0 + 1u]), s_sx[r][b0 + 1u], acc[r])
                    );
                }
                #undef NC_Q1B_WORD
            }
        }
        const float s1_scale = ok ? nc_fp16_to_f32(__ldg(s1_row + v)) : 0.0f;
        for (u32 r = 0u; r < nr; ++r) {
            float a = acc[r];
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 4);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 2);
            a += __shfl_xor_sync(0xFFFFFFFFu, a, 1);
            if (sl == 0u && ok) {
                const float score = a * s1_scale;
                if (isfinite(score) && score > best_v[r]) {
                    best_v[r] = score;
                    best_id[r] = v;
                }
            }
        }
    }

    if (sl == 0u) {
        for (u32 r = 0u; r < nr; ++r) {
            s_val[r][sw] = best_v[r];
            s_id[r][sw] = best_id[r];
        }
    }
    __syncthreads();

    if (tid < nr) {
        const u32 r = tid;
        float fv0 = -INFINITY;
        u32 fi0 = 0xFFFFFFFFu;
        for (u32 i = 0u; i < 32u; ++i) {
            const float v = s_val[r][i];
            const u32 id = s_id[r][i];
            if (id != 0xFFFFFFFFu && (fi0 == 0xFFFFFFFFu || v > fv0)) {
                fv0 = v;
                fi0 = id;
            }
        }
        cand_ids[u64(r) * u64(gridDim.x) + blockIdx.x] = fi0;
    }
}

// Batched MTP Draft LM Head Stage 2a: Multi-block exact BF16 dot over per-row candidates.
// Grid: (32, rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_lm_head_q2_refine_p1_batch(
    nc_args_lm_q1_refine_batch args,
    const float* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const u32* __restrict__ cand_ids,
    const uint4* __restrict__ noise,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx
) {
    const u32 row = blockIdx.y;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const u32 global_warp = blockIdx.x * 8u + warp;
    const u32 total_warps = gridDim.x * 8u;
    const u32 vec_end = args.in_dim & ~7u;
    const float* __restrict__ xr = x + u64(row) * u64(args.in_dim);
    const u32* __restrict__ row_cands = cand_ids + u64(row) * u64(args.n_cand);
    float best_v = -INFINITY;
    int32_t best_i = -1;

    for (u32 c = global_warp; c < args.n_cand; c += total_warps) {
        const u32 v = row_cands[c];
        if (v >= args.vocab) continue;
        const u16* __restrict__ wr = w_bf16 + u64(v) * u64(args.in_dim);
        float acc = 0.0f;
        for (u32 k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + k));
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + k));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xr + k + 4u));
            acc = fmaf(x0.x, nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), acc);
            acc = fmaf(x0.y, nc_bf16_to_f32(u16(wv.x >> 16u)), acc);
            acc = fmaf(x0.z, nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), acc);
            acc = fmaf(x0.w, nc_bf16_to_f32(u16(wv.y >> 16u)), acc);
            acc = fmaf(x1.x, nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), acc);
            acc = fmaf(x1.y, nc_bf16_to_f32(u16(wv.z >> 16u)), acc);
            acc = fmaf(x1.z, nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), acc);
            acc = fmaf(x1.w, nc_bf16_to_f32(u16(wv.w >> 16u)), acc);
        }
        for (u32 k = vec_end + lane; k < args.in_dim; k += 32u) {
            acc = fmaf(__ldg(xr + k), nc_bf16_to_f32(wr[k]), acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u && isfinite(acc)) {
            acc = nc_draft_score(acc, noise[row], v);
            if (best_i < 0 || acc > best_v || (acc == best_v && int32_t(v) < best_i)) {
                best_v = acc;
                best_i = int32_t(v);
            }
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = -INFINITY;
        int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int32_t oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        const u64 slot = u64(row) * u64(gridDim.x) + u64(blockIdx.x);
        part_val[slot] = fv;
        part_idx[slot] = fi;
    }
}

// Batched MTP Draft LM Head Stage 2b: Reduces 32 block winners per row and writes
// `step_tokens[out_row_offset + row]`.
// Grid: (rows, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_lm_head_q2_refine_p2_batch(
    nc_args_lm_q1_refine_batch args,
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    u32* __restrict__ step_tokens
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 lane = threadIdx.x;
    const u64 base = u64(row) * 32u;
    float v = (lane < 32u) ? part_val[base + lane] : -INFINITY;
    int32_t i = (lane < 32u) ? part_idx[base + lane] : -1;
    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
        if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
            v = ov;
            i = oi;
        }
    }
    if (lane == 0u) {
        step_tokens[args.out_row_offset + row] = (i >= 0) ? u32(i) : 0u;
    }
}

// ---- Batched 8-Warp Streaming BF16 Linear Kernels (`5 <= rows <= 16`) ------
// Reads each BF16 weight row ONCE in 16-byte `uint4` vectors and dots against
// up to 16 L1/L2-hot FP32 activation rows in the exact same `k0 += 256` lane
// reduction order as `nc_bf16_v8_dot` (`rows <= 4`), guaranteeing bit-exact
// FP32 parity across `C=1`, `C=2` (`rows=8`), and `C=4` (`rows=16`) while
// avoiding cuBLAS SM80 WMMA activation truncation and ~695 extra launches/round.

__device__ __forceinline__ void nc_bf16_v8_dot16(
    const u16* __restrict__ w_row,
    const float* __restrict__ x_base,
    u32 in_dim,
    u32 nr,
    bool valid_row,
    float a[16]
) {
    const u32 lane = threadIdx.x & 31u;
    #pragma unroll
    for (u32 r = 0u; r < 16u; ++r) {
        a[r] = 0.0f;
    }
    if (!valid_row) {
        return;
    }

    const u32 tiled_end = in_dim & ~255u;
    const u64 stride_d = u64(in_dim);

    #define NC_U4_LOAD_W16(IDX) \
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (IDX)); \
        const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16u); \
        const float w1 = __uint_as_float(wv.x & 0xFFFF0000u); \
        const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16u); \
        const float w3 = __uint_as_float(wv.y & 0xFFFF0000u); \
        const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16u); \
        const float w5 = __uint_as_float(wv.z & 0xFFFF0000u); \
        const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16u); \
        const float w7 = __uint_as_float(wv.w & 0xFFFF0000u)

    #define NC_U4_ACC16(R, IDX) do { \
        const float* __restrict__ xr = x_base + u64(R) * stride_d + (IDX); \
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(xr)); \
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(xr + 4u)); \
        a[(R)] = fmaf(v0.x, w0, a[(R)]); a[(R)] = fmaf(v0.y, w1, a[(R)]); \
        a[(R)] = fmaf(v0.z, w2, a[(R)]); a[(R)] = fmaf(v0.w, w3, a[(R)]); \
        a[(R)] = fmaf(v1.x, w4, a[(R)]); a[(R)] = fmaf(v1.y, w5, a[(R)]); \
        a[(R)] = fmaf(v1.z, w6, a[(R)]); a[(R)] = fmaf(v1.w, w7, a[(R)]); \
    } while (0)

    if (nr == 16u) {
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W16(idx);
            NC_U4_ACC16(0, idx);  NC_U4_ACC16(1, idx);  NC_U4_ACC16(2, idx);  NC_U4_ACC16(3, idx);
            NC_U4_ACC16(4, idx);  NC_U4_ACC16(5, idx);  NC_U4_ACC16(6, idx);  NC_U4_ACC16(7, idx);
            NC_U4_ACC16(8, idx);  NC_U4_ACC16(9, idx);  NC_U4_ACC16(10, idx); NC_U4_ACC16(11, idx);
            NC_U4_ACC16(12, idx); NC_U4_ACC16(13, idx); NC_U4_ACC16(14, idx); NC_U4_ACC16(15, idx);
        }
    } else if (nr == 8u) {
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W16(idx);
            NC_U4_ACC16(0, idx); NC_U4_ACC16(1, idx); NC_U4_ACC16(2, idx); NC_U4_ACC16(3, idx);
            NC_U4_ACC16(4, idx); NC_U4_ACC16(5, idx); NC_U4_ACC16(6, idx); NC_U4_ACC16(7, idx);
        }
    } else {
        for (u32 k0 = 0u; k0 < tiled_end; k0 += 256u) {
            const u32 idx = k0 + lane * 8u;
            NC_U4_LOAD_W16(idx);
            if (nr > 0u)  { NC_U4_ACC16(0, idx); }
            if (nr > 1u)  { NC_U4_ACC16(1, idx); }
            if (nr > 2u)  { NC_U4_ACC16(2, idx); }
            if (nr > 3u)  { NC_U4_ACC16(3, idx); }
            if (nr > 4u)  { NC_U4_ACC16(4, idx); }
            if (nr > 5u)  { NC_U4_ACC16(5, idx); }
            if (nr > 6u)  { NC_U4_ACC16(6, idx); }
            if (nr > 7u)  { NC_U4_ACC16(7, idx); }
            if (nr > 8u)  { NC_U4_ACC16(8, idx); }
            if (nr > 9u)  { NC_U4_ACC16(9, idx); }
            if (nr > 10u) { NC_U4_ACC16(10, idx); }
            if (nr > 11u) { NC_U4_ACC16(11, idx); }
            if (nr > 12u) { NC_U4_ACC16(12, idx); }
            if (nr > 13u) { NC_U4_ACC16(13, idx); }
            if (nr > 14u) { NC_U4_ACC16(14, idx); }
            if (nr > 15u) { NC_U4_ACC16(15, idx); }
        }
    }
    #undef NC_U4_ACC16
    #undef NC_U4_LOAD_W16

    for (u32 k = tiled_end + lane; k < in_dim; k += 32u) {
        const float wv = nc_bf16_to_f32(w_row[k]);
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                a[r] = fmaf(__ldg(x_base + u64(r) * stride_d + k), wv, a[r]);
            }
        }
    }
    #pragma unroll
    for (u32 r = 0u; r < 16u; ++r) {
        if (r < nr) {
            a[r] = nc_warp_sum(a[r]);
        }
    }
}

// 8-warp streaming BF16 linear projection (16-row tile).
// Grid: (out_dim.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8_b16(
    nc_args_linear args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < args.out_dim);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (valid && lane == 0u) {
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                out[u64(row0 + r) * u64(args.out_dim) + out_row] = a[r];
            }
        }
    }
}

// Fused 6-way stacked BF16 linear (GDP: q, k, v, gate, decay, beta; 16-row tile).
// Grid: (total_out.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split6_b16(
    nc_args_linear_split6 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    float* __restrict__ o3,
    float* __restrict__ o4,
    float* __restrict__ o5
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 total_out = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
        else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
        else { col -= args.d4; dst = o5; stride = args.d5; }
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                dst[u64(row0 + r) * u64(stride) + col] = a[r];
            }
        }
    }
}

// Fused 4-way stacked BF16 linear (Sparse MQA: q, k, v, idx_k; 16-row tile).
// Grid: (total_out.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split4_b16(
    nc_args_linear_split4 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    float* __restrict__ o3
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 total_out = args.d0 + args.d1 + args.d2 + args.d3;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else { col -= args.d2; dst = o3; stride = args.d3; }
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                dst[u64(row0 + r) * u64(stride) + col] = a[r];
            }
        }
    }
}

// Fused 2-way stacked BF16 linear (Shortcut MoE: router gate + latent down_proj; 16-row tile).
// Grid: (total_out.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_split2_b16(
    nc_args_linear_split2 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ o0,
    float* __restrict__ o1
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 total_out = args.d0 + args.d1;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < total_out);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (valid && lane == 0u) {
        float* dst = (out_row < args.d0) ? o0 : o1;
        const u32 stride = (out_row < args.d0) ? args.d0 : args.d1;
        const u32 col = (out_row < args.d0) ? out_row : (out_row - args.d0);
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                dst[u64(row0 + r) * u64(stride) + col] = a[r];
            }
        }
    }
}

// 8-warp streaming BF16 linear + fused Clamped-ReLU^2 (16-row tile).
// Grid: (out_dim.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8_relu2_b16(
    nc_args_linear_relu2 args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < args.out_dim);
    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (valid && lane == 0u) {
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                out[u64(row0 + r) * u64(args.out_dim) + out_row] =
                    nc_clamped_relu2(a[r], args.clamp_scale);
            }
        }
    }
}

// 8-warp streaming BF16 linear + coalesced in-place wide residual stream update (16-row tile).
// Grid: (out_dim.div_ceil(8), rows.div_ceil(16), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_bf16_v8_wide_write_b16(
    nc_args_linear_wide_write args,
    const float* __restrict__ x,
    const u16* __restrict__ w,
    float* __restrict__ streams,
    const float* __restrict__ extra,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    __shared__ float s_out[16][8];
    __shared__ float s_ws[16];
    __shared__ float s_ret[16];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 out_row = blockIdx.x * 8u + warp;
    const u32 row0 = blockIdx.y * 16u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const bool valid = (out_row < args.out_dim);

    if (tid < args.num_streams && tid < 16u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + tid)));
        s_ret[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + tid)));
    }

    const u16* __restrict__ w_row = valid ? (w + u64(out_row) * u64(args.in_dim)) : w;
    const float* __restrict__ x_base = x + u64(row0) * u64(args.in_dim);

    float a[16];
    nc_bf16_v8_dot16(w_row, x_base, args.in_dim, nr, valid, a);

    if (lane == 0u) {
        #pragma unroll
        for (u32 r = 0u; r < 16u; ++r) {
            if (r < nr) {
                s_out[r][warp] = a[r];
            }
        }
    }
    __syncthreads();

    if (tid < nr * 8u) {
        const u32 r = tid >> 3u;
        const u32 o = tid & 7u;
        const u32 col = blockIdx.x * 8u + o;
        if (col < args.out_dim) {
            float upd = s_out[r][o];
            if (args.has_extra != 0u) {
                upd += __ldg(extra + u64(row0 + r) * u64(args.out_dim) + col);
            }
            const u64 row_base = u64(row0 + r) * u64(args.num_streams) * u64(args.out_dim) + col;
            for (u32 s = 0u; s < args.num_streams; ++s) {
                const float ws = (s < 16u) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s))));
                const float rs = (s < 16u) ? s_ret[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s))));
                const u64 idx = row_base + u64(s) * u64(args.out_dim);
                streams[idx] = fmaf(ws, upd, streams[idx] * rs);
            }
        }
    }
}

// ============================================================================
// 10. High-Throughput Prefill Kernels (Single & Cross-Session Batched)
// ============================================================================

#define NC_MOE_PREFILL_GROUP_ROWS 64u

struct nc_args_moe_plan_prefill {
    u32 rows;
    u32 top_k;
    u32 n_experts;
    u32 max_items;
    u32 group_rows;
};
static_assert(sizeof(nc_args_moe_plan_prefill) == 20, "nc_args_moe_plan_prefill layout");

struct nc_args_moe_w1_tc {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 max_out_dim;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1_tc) == 20, "nc_args_moe_w1_tc layout");

struct nc_args_moe_w2_tc {
    u32 rows;
    u32 top_k;
    u32 max_in_dim;
    u32 out_dim;
    u32 orig_k_blocks;
};
static_assert(sizeof(nc_args_moe_w2_tc) == 20, "nc_args_moe_w2_tc layout");

struct nc_args_gdp_prefill_prep {
    u32 rows;
    u32 n_heads;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_prefill_prep) == 16, "nc_args_gdp_prefill_prep layout");

struct nc_args_gdp_prefill_scan {
    u32 rows;
    u32 n_heads;
    u32 v_dim;
};
static_assert(sizeof(nc_args_gdp_prefill_scan) == 12, "nc_args_gdp_prefill_scan layout");

struct nc_args_gdp_prefill_scan_batch {
    u32 n_sessions;
    u32 n_heads;
    u32 v_dim;
};
static_assert(sizeof(nc_args_gdp_prefill_scan_batch) == 12, "nc_args_gdp_prefill_scan_batch layout");

// ---- 10a. BF16 Tensor Core & packing helpers (sm_80+) ----------------------

__device__ __forceinline__ u32 nc_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return u32(nc_f32_to_bf16(a)) | (u32(nc_f32_to_bf16(b)) << 16u);
#endif
}

__device__ __forceinline__ void nc_ldmatrix_x4(u32 (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void nc_ldmatrix_x2(u32& r0, u32& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void nc_ldmatrix_x2_trans(u32& r0, u32& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void nc_mma_m16n8k16_bf16(
    float (&c)[4],
    const u32 (&a)[4],
    u32 b0,
    u32 b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// ---- 10b. Vectorized residual & exact BF16 residual cast -------------------

// Casts FP32 residual `x - f32(bf16(x))` to BF16 for exact 2-pass BF16 Tensor-Core GEMM.
// Grid: (count.div_ceil(4 * 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_f32_to_bf16_lo(
    nc_args_count args,
    const float* __restrict__ src,
    u16* __restrict__ dst
) {
    const u32 idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 base = idx4 * 4u;
    if (base + 4u <= args.count) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        const u16 h0 = nc_f32_to_bf16(v.x);
        const u16 h1 = nc_f32_to_bf16(v.y);
        const u16 h2 = nc_f32_to_bf16(v.z);
        const u16 h3 = nc_f32_to_bf16(v.w);
        const u32 p0 = nc_pack_bf16x2(v.x - nc_bf16_to_f32(h0), v.y - nc_bf16_to_f32(h1));
        const u32 p1 = nc_pack_bf16x2(v.z - nc_bf16_to_f32(h2), v.w - nc_bf16_to_f32(h3));
        *reinterpret_cast<uint2*>(dst + base) = make_uint2(p0, p1);
    } else {
        for (u32 i = base; i < args.count; ++i) {
            const float x = src[i];
            dst[i] = nc_f32_to_bf16(x - nc_bf16_to_f32(nc_f32_to_bf16(x)));
        }
    }
}

// Vectorized 128-bit float4 wide-stream write (hidden % 4 == 0).
// Grid: ((hidden / 4).div_ceil(256), rows, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_wide_write_f32_vec4(
    nc_args_wide_write args,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    __shared__ float s_ws[NC_MAX_STREAMS];
    __shared__ float s_rs[NC_MAX_STREAMS];
    if (threadIdx.x < args.num_streams && threadIdx.x < NC_MAX_STREAMS) {
        s_ws[threadIdx.x] = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[threadIdx.x]));
        s_rs[threadIdx.x] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[threadIdx.x]));
    }
    __syncthreads();

    const u32 d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 d = d4 * 4u;
    const u32 row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const u64 idx = u64(row) * u64(args.hidden) + d;
    float4 u = *reinterpret_cast<const float4*>(update + idx);
    if (args.has_extra != 0u) {
        const float4 e = *reinterpret_cast<const float4*>(extra_update + idx);
        u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
    }
    const u64 row_base = u64(row) * u64(args.num_streams) * u64(args.hidden) + d;
    for (u32 s = 0u; s < args.num_streams; ++s) {
        const float w_s = (s < NC_MAX_STREAMS) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[s])));
        const float r_s = (s < NC_MAX_STREAMS) ? s_rs[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[s])));
        float4* ptr = reinterpret_cast<float4*>(streams + row_base + u64(s) * u64(args.hidden));
        float4 cur = *ptr;
        cur.x = fmaf(u.x, w_s, cur.x * r_s);
        cur.y = fmaf(u.y, w_s, cur.y * r_s);
        cur.z = fmaf(u.z, w_s, cur.z * r_s);
        cur.w = fmaf(u.w, w_s, cur.w * r_s);
        *ptr = cur;
    }
}

// ---- 10c. Parallel Prefill MoE Group Planner & BF16 Tensor-Core MXFP4 MoE --

// Parallel 256-thread counting sort & work-item planner for large prefill batches
// (`group_rows` up to 64). Each pair writes to its own independent `act_bf16` and
// `slots_out` slot, and `moe_reduce_topk` sums `k = 0..top_k-1` in fixed order,
// so parallel pair scattering within an expert preserves exact determinism.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_plan_groups_prefill(
    nc_args_moe_plan_prefill args,
    const int32_t* __restrict__ topk_ids,
    u32* __restrict__ sorted_pairs,
    nc_moe_work_item* __restrict__ items,
    u32* __restrict__ num_items_out
) {
    __shared__ u32 s_counts[NC_MAX_EXPERTS];
    const u32 tid = threadIdx.x;
    const u32 total_pairs = args.rows * args.top_k;
    const u32 grp_rows = (args.group_rows == 0u) ? NC_MOE_PREFILL_GROUP_ROWS : args.group_rows;

    for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
        s_counts[e] = 0u;
    }
    __syncthreads();

    for (u32 p = tid; p < total_pairs; p += blockDim.x) {
        const int32_t e = __ldg(topk_ids + p);
        if (e >= 0 && u32(e) < args.n_experts) {
            atomicAdd(&s_counts[u32(e)], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        u32 off = 0u;
        u32 n_items = 0u;
        for (u32 e = 0u; e < args.n_experts; ++e) {
            const u32 c = s_counts[e];
            s_counts[e] = off;
            u32 pos = 0u;
            while (pos < c && n_items < args.max_items) {
                const u32 take = (c - pos < grp_rows) ? (c - pos) : grp_rows;
                items[n_items++] = nc_moe_work_item{e, off + pos, take, 0u};
                pos += take;
            }
            off += c;
        }
        *num_items_out = n_items;
    }
    __syncthreads();

    for (u32 p = tid; p < total_pairs; p += blockDim.x) {
        const int32_t e = __ldg(topk_ids + p);
        if (e >= 0 && u32(e) < args.n_experts) {
            const u32 dst = atomicAdd(&s_counts[u32(e)], 1u);
            sorted_pairs[dst] = p;
        }
    }
}

// BF16 Tensor-Core Grouped Compacted MXFP4 W1 + Clamped-ReLU^2 -> BF16 `act_bf16`.
// Every E2M1 weight * UE8M0 power-of-two scale is represented exactly in BF16 (8-bit
// exponent, 7-bit mantissa vs E2M1's 2-bit precision) with FP32 MMA accumulation.
// Tile: 64 output neurons x 32 tokens x 32 K-elements, 4 warps (128 threads), ~8 KB SMEM.
// Grid: (max_live.div_ceil(64), max_items, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_moe_mxfp4_w1_tc_grouped(
    nc_args_moe_w1_tc args,
    const u16* __restrict__ x_bf16,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    u16* __restrict__ act_bf16
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) return;
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 row0 = blockIdx.x * 64u;
    const u32 cnt = item.count;
    if (row0 >= em.n_live || cnt == 0u) return;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;   // 0..3
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;    // 0..7
    const u32 tig = lane & 3u;   // 0..3

    __shared__ u32 s_pairs[NC_MOE_PREFILL_GROUP_ROWS];
    __shared__ u32 s_toks[NC_MOE_PREFILL_GROUP_ROWS];
    __shared__ __align__(16) u16 s_W[64][40];
    __shared__ __align__(16) u16 s_A[32][40];

    if (tid < cnt) {
        const u32 p = sorted_pairs[item.start + tid];
        s_pairs[tid] = p;
        s_toks[tid] = p / args.top_k;
    }
    __syncthreads();

    const u32 k_blocks = args.in_dim >> 5u;
    const u32 w1_row_bytes = args.in_dim >> 1u;

    for (u32 t0 = 0u; t0 < cnt; t0 += 32u) {
        const u32 tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        float acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };

        for (u32 blk = 0u; blk < k_blocks; ++blk) {
            // 1. Dequantize 64 rows x 32 MXFP4 weights into s_W[64][32] BF16 (2 threads/row).
            {
                const u32 r = tid >> 1u;
                const u32 half = tid & 1u;
                const u32 gr = row0 + r;
                if (gr < em.n_live) {
                    const u64 abs_row = u64(em.offset) + u64(gr);
                    const float sc = nc_ue8m0_to_f32(__ldg(s1_compact + abs_row * u64(k_blocks) + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(
                        w1_compact + abs_row * u64(w1_row_bytes) + blk * 16u + half * 8u
                    );
                    const u32 words[2] = {w2.x, w2.y};
                    u32 out_u32[8];
                    #pragma unroll
                    for (u32 u = 0u; u < 2u; ++u) {
                        const u32 pk = words[u];
                        const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pk & 0xFFu));
                        const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pk >> 8u) & 0xFFu));
                        const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pk >> 16u) & 0xFFu));
                        const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pk >> 24u));
                        out_u32[u * 4u + 0u] = nc_pack_bf16x2(f0.x * sc, f0.y * sc);
                        out_u32[u * 4u + 1u] = nc_pack_bf16x2(f1.x * sc, f1.y * sc);
                        out_u32[u * 4u + 2u] = nc_pack_bf16x2(f2.x * sc, f2.y * sc);
                        out_u32[u * 4u + 3u] = nc_pack_bf16x2(f3.x * sc, f3.y * sc);
                    }
                    *reinterpret_cast<uint4*>(&s_W[r][half * 16u + 0u]) =
                        make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                    *reinterpret_cast<uint4*>(&s_W[r][half * 16u + 8u]) =
                        make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
                } else {
                    *reinterpret_cast<uint4*>(&s_W[r][half * 16u + 0u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_W[r][half * 16u + 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            // 2. Load 32 tokens x 32 BF16 activations into s_A[32][32] (4 threads/token).
            {
                const u32 tr = tid >> 2u;
                const u32 col = (tid & 3u) * 8u;
                if (tr < tc) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4*>(
                        x_bf16 + u64(s_toks[t0 + tr]) * u64(args.in_dim) + blk * 32u + col
                    ));
                    *reinterpret_cast<uint4*>(&s_A[tr][col]) = av;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[tr][col]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            // 3. Tensor-Core MMA: 2 K-halves x 4 N-tiles (16 rows x 32 tokens per warp).
            const u32 a_row = wid * 16u + (lane & 15u);
            const u32 a_col = (lane >> 4u) * 8u;
            const u32 b_row = lane & 7u;
            const u32 b_col = ((lane >> 3u) & 1u) * 8u;
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                u32 a_frag[4];
                nc_ldmatrix_x4(a_frag, &s_W[a_row][ks + a_col]);
                #pragma unroll
                for (u32 nt = 0u; nt < 4u; ++nt) {
                    if (nt * 8u < tc) {
                        u32 b0, b1;
                        nc_ldmatrix_x2(b0, b1, &s_A[nt * 8u + b_row][ks + b_col]);
                        nc_mma_m16n8k16_bf16(acc[nt], a_frag, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        const u32 gr0 = row0 + wid * 16u + g;
        const u32 gr1 = gr0 + 8u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u32 c0 = nt * 8u + 2u * tig;
            const u32 c1 = c0 + 1u;
            if (gr0 < em.n_live) {
                if (c0 < tc) {
                    act_bf16[u64(s_pairs[t0 + c0]) * u64(args.max_out_dim) + gr0] =
                        nc_f32_to_bf16(nc_clamped_relu2(acc[nt][0], args.clamp_scale));
                }
                if (c1 < tc) {
                    act_bf16[u64(s_pairs[t0 + c1]) * u64(args.max_out_dim) + gr0] =
                        nc_f32_to_bf16(nc_clamped_relu2(acc[nt][1], args.clamp_scale));
                }
            }
            if (gr1 < em.n_live) {
                if (c0 < tc) {
                    act_bf16[u64(s_pairs[t0 + c0]) * u64(args.max_out_dim) + gr1] =
                        nc_f32_to_bf16(nc_clamped_relu2(acc[nt][2], args.clamp_scale));
                }
                if (c1 < tc) {
                    act_bf16[u64(s_pairs[t0 + c1]) * u64(args.max_out_dim) + gr1] =
                        nc_f32_to_bf16(nc_clamped_relu2(acc[nt][3], args.clamp_scale));
                }
            }
        }
    }
#else
    (void)args; (void)x_bf16; (void)w1_compact; (void)s1_compact; (void)meta;
    (void)sorted_pairs; (void)items; (void)num_items; (void)act_bf16;
#endif
}

// BF16 Tensor-Core Grouped Compacted Column-Major MXFP4 W2 -> FP32 `slots_out`.
// Reads coalesced column-major `w2_col[abs_col, out_dim/2]` and `s2_blk`, multiplies
// against BF16 `act_bf16` via `mma.m16n8k16` with FP32 accumulation.
// Tile: 64 output rows x 32 tokens x 32 live neurons, 4 warps (128 threads), ~8 KB SMEM.
// Grid: (out_dim.div_ceil(64), max_items, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_moe_mxfp4_w2_tc_grouped(
    nc_args_moe_w2_tc args,
    const u16* __restrict__ act_bf16,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) return;
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 r0 = blockIdx.x * 64u;
    const u32 cnt = item.count;
    if (r0 >= args.out_dim || cnt == 0u) return;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 tig = lane & 3u;

    __shared__ u32 s_pairs[NC_MOE_PREFILL_GROUP_ROWS];
    __shared__ __align__(16) u16 s_W[64][40];
    __shared__ __align__(16) u16 s_A[32][40];

    if (tid < cnt) {
        s_pairs[tid] = sorted_pairs[item.start + tid];
    }
    __syncthreads();

    const u32 col_bytes = args.out_dim >> 1u;
    const u64 exp_s2_base = u64(item.expert) * u64(args.orig_k_blocks) * u64(args.out_dim);

    for (u32 t0 = 0u; t0 < cnt; t0 += 32u) {
        const u32 tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        float acc[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
        };

        for (u32 k0 = 0u; k0 < em.n_live; k0 += 32u) {
            // 1. Load 32 live columns x 64 output rows from column-major w2_col into s_W[64][32].
            //    128 threads = 32 columns (kc) x 4 row chunks of 16 output rows (rc).
            {
                const u32 kc = tid >> 2u;
                const u32 rc = tid & 3u;
                const u32 rr = rc * 16u;
                const u32 gr = r0 + rr;
                if (k0 + kc < em.n_live && gr + 16u <= args.out_dim) {
                    const u64 abs_col = u64(em.offset) + u64(k0 + kc);
                    const u32 orig_blk = u32(__ldg(live_blk_idx + abs_col));
                    const uint2 w8 = *reinterpret_cast<const uint2*>(
                        w2_col + abs_col * u64(col_bytes) + (gr >> 1u)
                    );
                    const uint4 s16 = *reinterpret_cast<const uint4*>(
                        s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + gr
                    );
                    const u32 w_arr[2] = {w8.x, w8.y};
                    const u32 s_arr[4] = {s16.x, s16.y, s16.z, s16.w};
                    #pragma unroll
                    for (u32 h = 0u; h < 2u; ++h) {
                        const u32 pw = w_arr[h];
                        const u32 sa = s_arr[h * 2u + 0u];
                        const u32 sb = s_arr[h * 2u + 1u];
                        const float2 f0 = __half22float2(nc_e2m1x2_to_h2(pw & 0xFFu));
                        const float2 f1 = __half22float2(nc_e2m1x2_to_h2((pw >> 8u) & 0xFFu));
                        const float2 f2 = __half22float2(nc_e2m1x2_to_h2((pw >> 16u) & 0xFFu));
                        const float2 f3 = __half22float2(nc_e2m1x2_to_h2(pw >> 24u));
                        const u32 rb = rr + h * 8u;
                        s_W[rb + 0u][kc] = nc_f32_to_bf16(f0.x * nc_ue8m0_to_f32(sa & 0xFFu));
                        s_W[rb + 1u][kc] = nc_f32_to_bf16(f0.y * nc_ue8m0_to_f32((sa >> 8u) & 0xFFu));
                        s_W[rb + 2u][kc] = nc_f32_to_bf16(f1.x * nc_ue8m0_to_f32((sa >> 16u) & 0xFFu));
                        s_W[rb + 3u][kc] = nc_f32_to_bf16(f1.y * nc_ue8m0_to_f32(sa >> 24u));
                        s_W[rb + 4u][kc] = nc_f32_to_bf16(f2.x * nc_ue8m0_to_f32(sb & 0xFFu));
                        s_W[rb + 5u][kc] = nc_f32_to_bf16(f2.y * nc_ue8m0_to_f32((sb >> 8u) & 0xFFu));
                        s_W[rb + 6u][kc] = nc_f32_to_bf16(f3.x * nc_ue8m0_to_f32((sb >> 16u) & 0xFFu));
                        s_W[rb + 7u][kc] = nc_f32_to_bf16(f3.y * nc_ue8m0_to_f32(sb >> 24u));
                    }
                } else if (k0 + kc < em.n_live && gr < args.out_dim) {
                    const u64 abs_col = u64(em.offset) + u64(k0 + kc);
                    const u32 orig_blk = u32(__ldg(live_blk_idx + abs_col));
                    const u8* wptr = w2_col + abs_col * u64(col_bytes);
                    const u8* sptr = s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim);
                    for (u32 i = 0u; i < 16u; ++i) {
                        const u32 row = gr + i;
                        if (row < args.out_dim) {
                            const u8 b = wptr[row >> 1u];
                            const u32 nib = (row & 1u) ? (b >> 4u) : (b & 0xFu);
                            s_W[rr + i][kc] = nc_f32_to_bf16(nc_e2m1_to_f32(nib) * nc_ue8m0_to_f32(sptr[row]));
                        } else {
                            s_W[rr + i][kc] = 0u;
                        }
                    }
                } else {
                    #pragma unroll
                    for (u32 i = 0u; i < 16u; ++i) s_W[rr + i][kc] = 0u;
                }
            }

            // 2. Load 32 tokens x 32 BF16 activations into s_A[32][32].
            {
                const u32 tr = tid >> 2u;
                const u32 col = (tid & 3u) * 8u;
                if (tr < tc && k0 + col + 8u <= em.n_live) {
                    const uint4 av = __ldg(reinterpret_cast<const uint4*>(
                        act_bf16 + u64(s_pairs[t0 + tr]) * u64(args.max_in_dim) + k0 + col
                    ));
                    *reinterpret_cast<uint4*>(&s_A[tr][col]) = av;
                } else if (tr < tc && k0 + col < em.n_live) {
                    const u16* ap = act_bf16 + u64(s_pairs[t0 + tr]) * u64(args.max_in_dim) + k0 + col;
                    for (u32 i = 0u; i < 8u; ++i) {
                        s_A[tr][col + i] = (k0 + col + i < em.n_live) ? __ldg(ap + i) : 0u;
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_A[tr][col]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            // 3. Tensor-Core MMA.
            const u32 a_row = wid * 16u + (lane & 15u);
            const u32 a_col = (lane >> 4u) * 8u;
            const u32 b_row = lane & 7u;
            const u32 b_col = ((lane >> 3u) & 1u) * 8u;
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                u32 a_frag[4];
                nc_ldmatrix_x4(a_frag, &s_W[a_row][ks + a_col]);
                #pragma unroll
                for (u32 nt = 0u; nt < 4u; ++nt) {
                    if (nt * 8u < tc) {
                        u32 b0, b1;
                        nc_ldmatrix_x2(b0, b1, &s_A[nt * 8u + b_row][ks + b_col]);
                        nc_mma_m16n8k16_bf16(acc[nt], a_frag, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        const u32 gr0 = r0 + wid * 16u + g;
        const u32 gr1 = gr0 + 8u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u32 c0 = nt * 8u + 2u * tig;
            const u32 c1 = c0 + 1u;
            if (gr0 < args.out_dim) {
                if (c0 < tc) slots_out[u64(s_pairs[t0 + c0]) * u64(args.out_dim) + gr0] = acc[nt][0];
                if (c1 < tc) slots_out[u64(s_pairs[t0 + c1]) * u64(args.out_dim) + gr0] = acc[nt][1];
            }
            if (gr1 < args.out_dim) {
                if (c0 < tc) slots_out[u64(s_pairs[t0 + c0]) * u64(args.out_dim) + gr1] = acc[nt][2];
                if (c1 < tc) slots_out[u64(s_pairs[t0 + c1]) * u64(args.out_dim) + gr1] = acc[nt][3];
            }
        }
    }
#else
    (void)args; (void)act_bf16; (void)w2_col; (void)s2_blk; (void)live_blk_idx;
    (void)meta; (void)sorted_pairs; (void)items; (void)num_items; (void)slots_out;
#endif
}

// ---- 10d. Shared-KV Tensor-Core FP8 MQA Prefill Attention ------------------

// Shared device body: 1 CTA = 1 query token (16 MQA heads sharing 1 FP8 KV head,
// head_dim == 256), 4 warps (128 threads), 32-key tiles, ~29.8 KB SMEM.
// Uses BF16 mma.m16n8k16 for QK^T and two-pass hi+lo BF16 residual for PV to preserve
// FP32 softmax precision while cutting KV DRAM reads and FP8 dequants by 16x.
__device__ __forceinline__ void nc_mqa_fp8_attn_tc_token(
    u32 row,
    u32 seq_len,
    u32 topk,
    float scale,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ idx_row,
    float* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;   // 0..3
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;    // 0..7
    const u32 tig = lane & 3u;   // 0..3

    __shared__ __align__(16) u16 s_Q[16][264];
    __shared__ __align__(16) u16 s_KV[32][264];
    __shared__ __align__(16) float s_S[16][32];
    __shared__ __align__(16) u16 s_P_hi[16][32];
    __shared__ __align__(16) u16 s_P_lo[16][32];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int32_t s_key_idx[32];

    if (tid < 16u) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    // Load Q[16][256] (FP32) -> s_Q[16][256] (BF16) once per CTA.
    const float* __restrict__ q_base = q + u64(row) * 16u * 256u;
    for (u32 idx4 = tid; idx4 < 16u * 64u; idx4 += 128u) {
        const u32 h = idx4 >> 6u;
        const u32 d4 = idx4 & 63u;
        const float4 qv = *reinterpret_cast<const float4*>(q_base + h * 256u + d4 * 4u);
        *reinterpret_cast<uint2*>(&s_Q[h][d4 * 4u]) = make_uint2(
            nc_pack_bf16x2(qv.x, qv.y),
            nc_pack_bf16x2(qv.z, qv.w)
        );
    }
    __syncthreads();

    const bool dense = (seq_len <= topk);
    const u32 n_steps = dense ? seq_len : topk;

    // Each warp accumulates 64 output dims (8 x m16n8 tiles) across all 16 heads.
    float acc[8][4];
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (u32 tile = 0u; tile < n_steps; tile += 32u) {
        const u32 nt = (n_steps - tile < 32u) ? (n_steps - tile) : 32u;
        if (tid < 32u) {
            int32_t kidx = -1;
            if (tid < nt) {
                const int32_t cand = dense ? int32_t(tile + tid) : __ldg(idx_row + tile + tid);
                if (cand >= 0 && u32(cand) < seq_len) {
                    kidx = cand;
                }
            }
            s_key_idx[tid] = kidx;
        }
        __syncthreads();

        // 1. Dequantize 32 FP8 K rows into s_KV[32][256] BF16 (4 threads/key -> 64 elems/thread).
        {
            const u32 k_local = tid >> 2u;   // 0..31
            const u32 seg = tid & 3u;        // 0..3 (each 64 dims)
            const int32_t kidx = s_key_idx[k_local];
            if (kidx >= 0) {
                const u8* __restrict__ kv_row = kv_cache + u64(kidx) * u64(NC_FP8_KV_ROW_BYTES);
                const float* __restrict__ sc = reinterpret_cast<const float*>(kv_row + 512u);
                const float sk = (seg < 2u) ? sc[0] : sc[1];
                const u32 d0 = seg * 64u;
                #pragma unroll
                for (u32 c = 0u; c < 64u; c += 16u) {
                    const uint4 kb = *reinterpret_cast<const uint4*>(kv_row + d0 + c);
                    const u32 w[4] = {kb.x, kb.y, kb.z, kb.w};
                    u32 out_u32[8];
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = w[u];
                        out_u32[u * 2u + 0u] = nc_pack_bf16x2(
                            nc_e4m3_to_f32(pk & 0xFFu) * sk,
                            nc_e4m3_to_f32((pk >> 8u) & 0xFFu) * sk
                        );
                        out_u32[u * 2u + 1u] = nc_pack_bf16x2(
                            nc_e4m3_to_f32((pk >> 16u) & 0xFFu) * sk,
                            nc_e4m3_to_f32(pk >> 24u) * sk
                        );
                    }
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c + 0u]) =
                        make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c + 8u]) =
                        make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
                }
            } else {
                const u32 d0 = seg * 64u;
                #pragma unroll
                for (u32 c = 0u; c < 64u; c += 8u) {
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // 2. QK^T: [16, 256] x [32, 256]^T -> s_S[16][32] (warp w computes keys w*8..w*8+7).
        {
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const u32 k_base = wid * 8u;
            const u32 a_row = lane & 15u;
            const u32 a_col = (lane >> 4u) * 8u;
            const u32 b_row = k_base + (lane & 7u);
            const u32 b_col = ((lane >> 3u) & 1u) * 8u;
            #pragma unroll 4
            for (u32 d = 0u; d < 256u; d += 16u) {
                u32 qa[4], kb0, kb1;
                nc_ldmatrix_x4(qa, &s_Q[a_row][d + a_col]);
                nc_ldmatrix_x2(kb0, kb1, &s_KV[b_row][d + b_col]);
                nc_mma_m16n8k16_bf16(z, qa, kb0, kb1);
            }
            const u32 c0 = k_base + 2u * tig;
            const u32 c1 = c0 + 1u;
            const bool v0 = (s_key_idx[c0] >= 0);
            const bool v1 = (s_key_idx[c1] >= 0);
            s_S[g][c0] = v0 ? (z[0] * scale) : -INFINITY;
            s_S[g][c1] = v1 ? (z[1] * scale) : -INFINITY;
            s_S[g + 8u][c0] = v0 ? (z[2] * scale) : -INFINITY;
            s_S[g + 8u][c1] = v1 ? (z[3] * scale) : -INFINITY;
        }
        __syncthreads();

        // 3. Online FP32 softmax across 16 heads x 32 keys (8 lanes per head) +
        //    exact 2-pass hi+lo BF16 probability packing.
        {
            const u32 h = tid >> 3u;     // 0..15
            const u32 gl = tid & 7u;     // 0..7
            const u32 k0 = gl * 4u;
            const float4 sv = *reinterpret_cast<const float4*>(&s_S[h][k0]);
            float tmax = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 4));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));

            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const bool all_masked = (m_new == -INFINITY);
            const float alpha = (m_old == -INFINITY || all_masked) ? (all_masked ? 1.0f : 0.0f) : expf(m_old - m_new);

            const float p0 = (sv.x == -INFINITY) ? 0.0f : expf(sv.x - m_new);
            const float p1 = (sv.y == -INFINITY) ? 0.0f : expf(sv.y - m_new);
            const float p2 = (sv.z == -INFINITY) ? 0.0f : expf(sv.z - m_new);
            const float p3 = (sv.w == -INFINITY) ? 0.0f : expf(sv.w - m_new);

            float tsum = (p0 + p1) + (p2 + p3);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 4);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 2);
            tsum += __shfl_xor_sync(0xFFFFFFFFu, tsum, 1);

            if (gl == 0u) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + tsum;
                s_alpha[h] = alpha;
            }

            const u16 h0 = nc_f32_to_bf16(p0);
            const u16 h1 = nc_f32_to_bf16(p1);
            const u16 h2 = nc_f32_to_bf16(p2);
            const u16 h3 = nc_f32_to_bf16(p3);
            *reinterpret_cast<uint2*>(&s_P_hi[h][k0]) = make_uint2(
                u32(h0) | (u32(h1) << 16u),
                u32(h2) | (u32(h3) << 16u)
            );
            *reinterpret_cast<uint2*>(&s_P_lo[h][k0]) = make_uint2(
                nc_pack_bf16x2(p0 - nc_bf16_to_f32(h0), p1 - nc_bf16_to_f32(h1)),
                nc_pack_bf16x2(p2 - nc_bf16_to_f32(h2), p3 - nc_bf16_to_f32(h3))
            );
        }

        // 4. Dequantize 32 FP8 V rows into s_KV[32][256] BF16 (reusing s_KV after QK^T).
        {
            const u32 k_local = tid >> 2u;
            const u32 seg = tid & 3u;
            const int32_t kidx = s_key_idx[k_local];
            if (kidx >= 0) {
                const u8* __restrict__ kv_row = kv_cache + u64(kidx) * u64(NC_FP8_KV_ROW_BYTES);
                const float* __restrict__ sc = reinterpret_cast<const float*>(kv_row + 512u);
                const float sv = (seg < 2u) ? sc[2] : sc[3];
                const u32 d0 = seg * 64u;
                #pragma unroll
                for (u32 c = 0u; c < 64u; c += 16u) {
                    const uint4 vb = *reinterpret_cast<const uint4*>(kv_row + 256u + d0 + c);
                    const u32 w[4] = {vb.x, vb.y, vb.z, vb.w};
                    u32 out_u32[8];
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; ++u) {
                        const u32 pk = w[u];
                        out_u32[u * 2u + 0u] = nc_pack_bf16x2(
                            nc_e4m3_to_f32(pk & 0xFFu) * sv,
                            nc_e4m3_to_f32((pk >> 8u) & 0xFFu) * sv
                        );
                        out_u32[u * 2u + 1u] = nc_pack_bf16x2(
                            nc_e4m3_to_f32((pk >> 16u) & 0xFFu) * sv,
                            nc_e4m3_to_f32(pk >> 24u) * sv
                        );
                    }
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c + 0u]) =
                        make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c + 8u]) =
                        make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
                }
            } else {
                const u32 d0 = seg * 64u;
                #pragma unroll
                for (u32 c = 0u; c < 64u; c += 8u) {
                    *reinterpret_cast<uint4*>(&s_KV[k_local][d0 + c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // 5. PV: [16, 32] x [32, 256] -> acc[8][4] (warp w owns dims w*64..w*64+63).
        {
            const float ag0 = s_alpha[g];
            const float ag1 = s_alpha[g + 8u];
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                acc[j][0] *= ag0;
                acc[j][1] *= ag0;
                acc[j][2] *= ag1;
                acc[j][3] *= ag1;
            }
            const u32 d_base = wid * 64u;
            const u32 p_row = lane & 15u;
            const u32 p_col = (lane >> 4u) * 8u;
            const u32 v_row = lane & 15u;
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                u32 phi[4], plo[4];
                nc_ldmatrix_x4(phi, &s_P_hi[p_row][ks + p_col]);
                nc_ldmatrix_x4(plo, &s_P_lo[p_row][ks + p_col]);
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 v0, v1;
                    nc_ldmatrix_x2_trans(v0, v1, &s_KV[ks + v_row][d_base + j * 8u]);
                    nc_mma_m16n8k16_bf16(acc[j], phi, v0, v1);
                    nc_mma_m16n8k16_bf16(acc[j], plo, v0, v1);
                }
            }
        }
        __syncthreads();
    }

    // Store normalized output out[row, 16, 256].
    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const float inv_l1 = (s_l[g + 8u] > 0.0f) ? (1.0f / s_l[g + 8u]) : 0.0f;
    const u32 d_base = wid * 64u;
    float* __restrict__ o_h0 = out + (u64(row) * 16u + u64(g)) * 256u + d_base;
    float* __restrict__ o_h1 = out + (u64(row) * 16u + u64(g + 8u)) * 256u + d_base;
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        const u32 d = j * 8u + 2u * tig;
        o_h0[d] = acc[j][0] * inv_l0;
        o_h0[d + 1u] = acc[j][1] * inv_l0;
        o_h1[d] = acc[j][2] * inv_l1;
        o_h1[d + 1u] = acc[j][3] * inv_l1;
    }
#else
    (void)row; (void)seq_len; (void)topk; (void)scale; (void)q; (void)kv_cache; (void)idx_row; (void)out;
#endif
}

// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_mqa_fp8_attn_tc_prefill(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 seq_len = args.pos0 + row + 1u;
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);
    nc_mqa_fp8_attn_tc_token(row, seq_len, args.topk, args.scale, q, kv_cache, idx_row, out);
}

// Cross-session batched Tensor-Core FP8 MQA prefill attention.
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_mqa_fp8_attn_tc_batch(
    nc_args_mqa_attn_batch args,
    const nc_batch_row* __restrict__ row_meta,
    const float* __restrict__ q,
    const u64* __restrict__ kv_ptrs,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const nc_batch_row rm = row_meta[row];
    const u32 seq_len = rm.pos + 1u;
    const u8* __restrict__ kv_cache = reinterpret_cast<const u8*>(kv_ptrs[rm.sess_idx]);
    const int32_t* __restrict__ idx_row = topk_indices + u64(row) * u64(args.topk);
    nc_mqa_fp8_attn_tc_token(row, seq_len, args.topk, args.scale, q, kv_cache, idx_row, out);
}

// ---- 10e. Parallel Prefill GDP Conv1D & Exact FP32 Gram-Staged Scan -------

// Parallelized causal conv1d+SiLU across (channels, token_tiles) for prefill (`save_snaps == 0`).
// Does NOT mutate `*_state` (call `kernel_nemochonk_gdp_conv1d_qkv_state_update` immediately after).
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), rows.div_ceil(32), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_silu_qkv_prefill(
    nc_args_gdp_conv_qkv_snap args,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const u16* __restrict__ q_w,
    const u16* __restrict__ k_w,
    const u16* __restrict__ v_w,
    const float* __restrict__ q_state,
    const float* __restrict__ k_state,
    const float* __restrict__ v_state,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    const u32 t0 = blockIdx.y * 32u;
    if (gid >= total || t0 >= args.rows) return;
    const u32 t_end = (t0 + 32u < args.rows) ? (t0 + 32u) : args.rows;

    const float* src;
    const u16* w;
    const float* state;
    float* dst;
    u32 ch;
    u32 c;
    if (gid < args.q_channels) {
        src = q_src; w = q_w; state = q_state; dst = q_dst; ch = args.q_channels; c = gid;
    } else if (gid < qk) {
        src = k_src; w = k_w; state = k_state; dst = k_dst; ch = args.k_channels; c = gid - args.q_channels;
    } else {
        src = v_src; w = v_w; state = v_state; dst = v_dst; ch = args.v_channels; c = gid - qk;
    }

    const u32 k = args.kernel_size;
    const u32 lags = k - 1u;
    float wt[NC_MAX_CONV_K];
    float st[NC_MAX_CONV_K];
    const u16* __restrict__ w_row = w + u64(c) * u64(k);
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        wt[j] = (j < k) ? nc_bf16_to_f32(w_row[j]) : 0.0f;
        if (j < lags) {
            const int src_t = int(t0) - int(lags - j);
            st[j] = (src_t < 0)
                ? state[u64(lags + u32(src_t)) * u64(ch) + c]
                : src[u64(src_t) * u64(ch) + c];
        } else {
            st[j] = 0.0f;
        }
    }

    for (u32 t = t0; t < t_end; ++t) {
        const float xv = src[u64(t) * u64(ch) + c];
        float acc = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
            if (j < lags) acc = fmaf(st[j], wt[j], acc);
            else if (j == lags) acc = fmaf(xv, wt[j], acc);
        }
        dst[u64(t) * u64(ch) + c] = nc_silu(acc);

        #pragma unroll
        for (u32 j = 0u; j < NC_MAX_CONV_K - 1u; ++j) {
            if (j + 1u < lags) st[j] = st[j + 1u];
            else if (j + 1u == lags) st[j] = xv;
        }
    }
}

// Updates Q/K/V conv1d lag states after `kernel_nemochonk_gdp_conv1d_silu_qkv_prefill`.
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_qkv_state_update(
    nc_args_gdp_conv_qkv_snap args,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total || args.rows == 0u) return;

    const float* src;
    float* state;
    u32 ch;
    u32 c;
    if (gid < args.q_channels) {
        src = q_src; state = q_state; ch = args.q_channels; c = gid;
    } else if (gid < qk) {
        src = k_src; state = k_state; ch = args.k_channels; c = gid - args.q_channels;
    } else {
        src = v_src; state = v_state; ch = args.v_channels; c = gid - qk;
    }

    const u32 lags = args.kernel_size - 1u;
    float next_st[NC_MAX_CONV_K];
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) {
            const int src_t = int(args.rows) - int(lags - j);
            next_st[j] = (src_t < 0)
                ? state[u64(lags + u32(src_t)) * u64(ch) + c]
                : src[u64(src_t) * u64(ch) + c];
        }
    }
    #pragma unroll
    for (u32 j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) {
            state[u64(j) * u64(ch) + c] = next_st[j];
        }
    }
}

// Per-(token, head) exact FP32 GDP prefill preparation (`qk_dim == 128`, `num_householder == 3`):
// normalizes `q` (including `q_scale`) and `k[0..2]` in-place and computes `decay`, `beta[0..2]`,
// and the 6 intra-token Gram inner products `(k0·k1, k0·k2, k1·k2, k0·q, k1·q, k2·q)` once per
// `(token, head)` instead of redundantly across all 64 `v_row` warps.
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_gdp_prefill_prep(
    nc_args_gdp_prefill_prep args,
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    float* __restrict__ gram_out
) {
    const u32 h = blockIdx.x;
    const u32 t = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (h >= args.n_heads || t >= args.rows) return;

    const u64 th = u64(t) * u64(args.n_heads) + u64(h);
    float* __restrict__ q_ptr = q + th * 128u;
    float* __restrict__ k0_ptr = k + (th * 3u + 0u) * 128u;
    float* __restrict__ k1_ptr = k + (th * 3u + 1u) * 128u;
    float* __restrict__ k2_ptr = k + (th * 3u + 2u) * 128u;

    float4 qv = *reinterpret_cast<const float4*>(q_ptr + lane * 4u);
    float4 k0 = *reinterpret_cast<const float4*>(k0_ptr + lane * 4u);
    float4 k1 = *reinterpret_cast<const float4*>(k1_ptr + lane * 4u);
    float4 k2 = *reinterpret_cast<const float4*>(k2_ptr + lane * 4u);

    const float q_ss = nc_warp_sum_all(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    const float k0_ss = nc_warp_sum_all(k0.x * k0.x + k0.y * k0.y + k0.z * k0.z + k0.w * k0.w);
    const float k1_ss = nc_warp_sum_all(k1.x * k1.x + k1.y * k1.y + k1.z * k1.z + k1.w * k1.w);
    const float k2_ss = nc_warp_sum_all(k2.x * k2.x + k2.y * k2.y + k2.z * k2.z + k2.w * k2.w);

    const float q_inv = rsqrtf(q_ss + args.eps) * args.q_scale;
    const float k0_inv = rsqrtf(k0_ss + args.eps);
    const float k1_inv = rsqrtf(k1_ss + args.eps);
    const float k2_inv = rsqrtf(k2_ss + args.eps);

    qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
    k0.x *= k0_inv; k0.y *= k0_inv; k0.z *= k0_inv; k0.w *= k0_inv;
    k1.x *= k1_inv; k1.y *= k1_inv; k1.z *= k1_inv; k1.w *= k1_inv;
    k2.x *= k2_inv; k2.y *= k2_inv; k2.z *= k2_inv; k2.w *= k2_inv;

    *reinterpret_cast<float4*>(q_ptr + lane * 4u) = qv;
    *reinterpret_cast<float4*>(k0_ptr + lane * 4u) = k0;
    *reinterpret_cast<float4*>(k1_ptr + lane * 4u) = k1;
    *reinterpret_cast<float4*>(k2_ptr + lane * 4u) = k2;

    const float g01 = nc_warp_sum_all(k0.x * k1.x + k0.y * k1.y + k0.z * k1.z + k0.w * k1.w);
    const float g02 = nc_warp_sum_all(k0.x * k2.x + k0.y * k2.y + k0.z * k2.z + k0.w * k2.w);
    const float g12 = nc_warp_sum_all(k1.x * k2.x + k1.y * k2.y + k1.z * k2.z + k1.w * k2.w);
    const float gq0 = nc_warp_sum_all(k0.x * qv.x + k0.y * qv.y + k0.z * qv.z + k0.w * qv.w);
    const float gq1 = nc_warp_sum_all(k1.x * qv.x + k1.y * qv.y + k1.z * qv.z + k1.w * qv.w);
    const float gq2 = nc_warp_sum_all(k2.x * qv.x + k2.y * qv.y + k2.z * qv.z + k2.w * qv.w);

    if (lane == 0u) {
        const float neg_exp_a = -expf(nc_bf16_to_f32(__ldg(a_log + h)));
        const float bias_h = nc_bf16_to_f32(__ldg(dt_bias + h));
        const float decay = expf(neg_exp_a * nc_softplus(decay_in[th] + bias_h));
        const float b0 = nc_sigmoid(beta_in[th * 3u + 0u]);
        const float b1 = nc_sigmoid(beta_in[th * 3u + 1u]);
        const float b2 = nc_sigmoid(beta_in[th * 3u + 2u]);
        float* __restrict__ gp = gram_out + th * 16u;
        gp[0] = decay;
        gp[1] = b0;
        gp[2] = b1;
        gp[3] = b2;
        gp[4] = g01;
        gp[5] = g02;
        gp[6] = g12;
        gp[7] = gq0;
        gp[8] = gq1;
        gp[9] = gq2;
    }
}

// Shared SMEM-staged exact FP32 rank-3 GDP recurrence scan (`qk_dim == 128`, `num_householder == 3`).
// 1 CTA owns 16 `v_rows` (4 warps x 4 `v_rows`/warp; 8 lanes per `v_row` holding 16 state floats).
// Stages 8 tokens of normalized `q, k[0..2], v[0..2], gram` in ~18 KB SMEM, computing all 4 state
// dots in one pass over registers and updating state in one fused pass.
__device__ __forceinline__ void nc_gdp_prefill_scan_body(
    u32 row_start,
    u32 n_rows,
    u32 h,
    u32 H,
    u32 V,
    u32 v_base,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gram,
    float* __restrict__ state,
    float* __restrict__ out
) {
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;       // 0..3
    const u32 lane = tid & 31u;
    const u32 part = lane & 7u;      // 0..7 (each lane owns 4 x float4 = 16 K-elements)
    const u32 sub_v = lane >> 3u;    // 0..3
    const u32 vl = wid * 4u + sub_v; // 0..15 within CTA
    const u32 v_row = v_base + vl;
    const bool valid_v = (v_row < V);

    __shared__ __align__(16) float s_q[8][128];
    __shared__ __align__(16) float s_k[8][3][128];
    __shared__ __align__(16) float s_v[8][3][16];
    __shared__ __align__(16) float s_g[8][16];

    float* __restrict__ s_ptr = state + (u64(h) * u64(V) + u64(v_row)) * 128u;
    float s[16];
    if (valid_v) {
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const float4 sv = *reinterpret_cast<const float4*>(s_ptr + (c * 8u + part) * 4u);
            s[c * 4u + 0u] = sv.x;
            s[c * 4u + 1u] = sv.y;
            s[c * 4u + 2u] = sv.z;
            s[c * 4u + 3u] = sv.w;
        }
    }

    for (u32 t0 = 0u; t0 < n_rows; t0 += 8u) {
        const u32 tc = (n_rows - t0 < 8u) ? (n_rows - t0) : 8u;

        // Cooperative float4 load of tc tokens of q, k[0..2], gram, and v[0..2] into SMEM.
        for (u32 dt = tid >> 5u; dt < tc; dt += 4u) {
            const u64 th = u64(row_start + t0 + dt) * u64(H) + u64(h);
            *reinterpret_cast<float4*>(&s_q[dt][lane * 4u]) =
                *reinterpret_cast<const float4*>(q + th * 128u + lane * 4u);
            *reinterpret_cast<float4*>(&s_k[dt][0][lane * 4u]) =
                *reinterpret_cast<const float4*>(k + (th * 3u + 0u) * 128u + lane * 4u);
            *reinterpret_cast<float4*>(&s_k[dt][1][lane * 4u]) =
                *reinterpret_cast<const float4*>(k + (th * 3u + 1u) * 128u + lane * 4u);
            *reinterpret_cast<float4*>(&s_k[dt][2][lane * 4u]) =
                *reinterpret_cast<const float4*>(k + (th * 3u + 2u) * 128u + lane * 4u);
            if (lane < 16u) {
                s_g[dt][lane] = gram[th * 16u + lane];
                const u32 vr = v_base + lane;
                if (vr < V) {
                    s_v[dt][0][lane] = v[(th * 3u + 0u) * u64(V) + vr];
                    s_v[dt][1][lane] = v[(th * 3u + 1u) * u64(V) + vr];
                    s_v[dt][2][lane] = v[(th * 3u + 2u) * u64(V) + vr];
                } else {
                    s_v[dt][0][lane] = 0.0f;
                    s_v[dt][1][lane] = 0.0f;
                    s_v[dt][2][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_v) {
            for (u32 dt = 0u; dt < tc; ++dt) {
                const float decay = s_g[dt][0];
                const float b0 = s_g[dt][1];
                const float b1 = s_g[dt][2];
                const float b2 = s_g[dt][3];
                const float g01 = s_g[dt][4];
                const float g02 = s_g[dt][5];
                const float g12 = s_g[dt][6];
                const float gq0 = s_g[dt][7];
                const float gq1 = s_g[dt][8];
                const float gq2 = s_g[dt][9];

                float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dq = 0.0f;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    const u32 off = (c * 8u + part) * 4u;
                    const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[dt][0][off]);
                    const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[dt][1][off]);
                    const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[dt][2][off]);
                    const float4 qv = *reinterpret_cast<const float4*>(&s_q[dt][off]);
                    const float s0 = s[c * 4u + 0u];
                    const float s1 = s[c * 4u + 1u];
                    const float s2 = s[c * 4u + 2u];
                    const float s3 = s[c * 4u + 3u];
                    dk0 = fmaf(s0, kv0.x, fmaf(s1, kv0.y, fmaf(s2, kv0.z, fmaf(s3, kv0.w, dk0))));
                    dk1 = fmaf(s0, kv1.x, fmaf(s1, kv1.y, fmaf(s2, kv1.z, fmaf(s3, kv1.w, dk1))));
                    dk2 = fmaf(s0, kv2.x, fmaf(s1, kv2.y, fmaf(s2, kv2.z, fmaf(s3, kv2.w, dk2))));
                    dq  = fmaf(s0, qv.x,  fmaf(s1, qv.y,  fmaf(s2, qv.z,  fmaf(s3, qv.w,  dq))));
                }
                #pragma unroll
                for (u32 off = 4u; off >= 1u; off >>= 1u) {
                    dk0 += __shfl_xor_sync(0xFFFFFFFFu, dk0, off);
                    dk1 += __shfl_xor_sync(0xFFFFFFFFu, dk1, off);
                    dk2 += __shfl_xor_sync(0xFFFFFFFFu, dk2, off);
                    dq  += __shfl_xor_sync(0xFFFFFFFFu, dq,  off);
                }

                const float d0 = b0 * (s_v[dt][0][vl] - decay * dk0);
                const float d1 = b1 * (s_v[dt][1][vl] - fmaf(d0, g01, decay * dk1));
                const float d2 = b2 * (s_v[dt][2][vl] - fmaf(d1, g12, fmaf(d0, g02, decay * dk2)));
                const float o_val = fmaf(d2, gq2, fmaf(d1, gq1, fmaf(d0, gq0, decay * dq)));

                if (part == 0u) {
                    const u64 th = u64(row_start + t0 + dt) * u64(H) + u64(h);
                    out[th * u64(V) + v_row] = o_val;
                }

                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    const u32 off = (c * 8u + part) * 4u;
                    const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[dt][0][off]);
                    const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[dt][1][off]);
                    const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[dt][2][off]);
                    s[c * 4u + 0u] = fmaf(d2, kv2.x, fmaf(d1, kv1.x, fmaf(d0, kv0.x, s[c * 4u + 0u] * decay)));
                    s[c * 4u + 1u] = fmaf(d2, kv2.y, fmaf(d1, kv1.y, fmaf(d0, kv0.y, s[c * 4u + 1u] * decay)));
                    s[c * 4u + 2u] = fmaf(d2, kv2.z, fmaf(d1, kv1.z, fmaf(d0, kv0.z, s[c * 4u + 2u] * decay)));
                    s[c * 4u + 3u] = fmaf(d2, kv2.w, fmaf(d1, kv1.w, fmaf(d0, kv0.w, s[c * 4u + 3u] * decay)));
                }
            }
        }
        __syncthreads();
    }

    if (valid_v) {
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            *reinterpret_cast<float4*>(s_ptr + (c * 8u + part) * 4u) =
                make_float4(s[c * 4u + 0u], s[c * 4u + 1u], s[c * 4u + 2u], s[c * 4u + 3u]);
        }
    }
}

// Grid: (v_dim.div_ceil(16), n_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_gdp_prefill_scan(
    nc_args_gdp_prefill_scan args,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gram,
    float* __restrict__ state,
    float* __restrict__ out
) {
    const u32 h = blockIdx.y;
    const u32 v_base = blockIdx.x * 16u;
    if (h >= args.n_heads || v_base >= args.v_dim) return;
    nc_gdp_prefill_scan_body(0u, args.rows, h, args.n_heads, args.v_dim, v_base, q, k, v, gram, state, out);
}

// Cross-session batched exact FP32 GDP prefill scan.
// Grid: (v_dim.div_ceil(16), n_heads, n_sessions), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_gdp_prefill_scan_batch(
    nc_args_gdp_prefill_scan_batch args,
    const nc_batch_sess* __restrict__ sess_meta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gram,
    const u64* __restrict__ state_ptrs,
    float* __restrict__ out
) {
    const u32 s_idx = blockIdx.z;
    const u32 h = blockIdx.y;
    const u32 v_base = blockIdx.x * 16u;
    if (s_idx >= args.n_sessions || h >= args.n_heads || v_base >= args.v_dim) return;
    const nc_batch_sess sm = sess_meta[s_idx];
    if (sm.row_len == 0u) return;
    float* __restrict__ state = reinterpret_cast<float*>(state_ptrs[s_idx]);
    nc_gdp_prefill_scan_body(
        sm.row_start, sm.row_len, h, args.n_heads, args.v_dim, v_base, q, k, v, gram, state, out
    );
}

// ---- 10f. Tensor-Core Tiled DSA FP8 Indexer Scoring (`D == 128`, `H <= 16`) -

// Computes exact E4M3 DSA indexer scores for 16 query rows x 32 keys per CTA using
// BF16 `mma.m16n8k16` (every E4M3 value is exact in BF16) while sharing each 32-key
// K-cache tile across all 16 query rows (16x fewer K-cache reads).
// Grid: (score_stride.div_ceil(32), rows.div_ceil(16), 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_idx_scores_tc(
    nc_args_idx_scores args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ k_cache,
    float* __restrict__ scores
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const u32 row0 = blockIdx.y * 16u;
    const u32 key0 = blockIdx.x * 32u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const u32 max_seq = args.pos0 + row0 + nr;
    if (key0 >= max_seq) return;
    const u32 nk = (max_seq - key0 < 32u) ? (max_seq - key0) : 32u;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 tig = lane & 3u;
    const u32 H = args.n_heads;

    // Raw FP8 E4M3 XOR-swizzled tiles (6 KiB total, 0 software E4M3->BF16 decode, native m16n8k32.e4m3!).
    __shared__ __align__(16) u8 s_K[32][128];
    __shared__ __align__(16) u8 s_Q[16][128];
    __shared__ float s_k_scale[32];
    __shared__ float s_w[16][NC_MAX_IDX_HEADS];

    // 1. Load 32 K rows x 128 FP8 bytes -> XOR-swizzled s_K[32][128] (4 threads/key -> 32B/thread).
    {
        const u32 kl = tid >> 2u;   // 0..31
        const u32 seg = tid & 3u;   // 0..3 (two 16B chunks each)
        const u32 c0 = seg * 2u;
        const u32 c1 = c0 + 1u;
        const u32 sw0 = (c0 ^ (kl & 7u)) << 4u;
        const u32 sw1 = (c1 ^ (kl & 7u)) << 4u;
        if (kl < nk) {
            const u8* __restrict__ k_row = k_cache + u64(key0 + kl) * 132u;
            if (seg == 0u) {
                s_k_scale[kl] = *reinterpret_cast<const float*>(k_row + 128u);
            }
            const u32* __restrict__ kp0 = reinterpret_cast<const u32*>(k_row + c0 * 16u);
            const u32* __restrict__ kp1 = reinterpret_cast<const u32*>(k_row + c1 * 16u);
            *reinterpret_cast<uint4*>(&s_K[kl][sw0]) = make_uint4(kp0[0], kp0[1], kp0[2], kp0[3]);
            *reinterpret_cast<uint4*>(&s_K[kl][sw1]) = make_uint4(kp1[0], kp1[1], kp1[2], kp1[3]);
        } else {
            if (seg == 0u) s_k_scale[kl] = 0.0f;
            *reinterpret_cast<uint4*>(&s_K[kl][sw0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_K[kl][sw1]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    for (u32 i = tid; i < nr * H; i += 128u) {
        const u32 r = i / H;
        const u32 h = i % H;
        s_w[r][h] = weights[u64(row0 + r) * u64(H) + h];
    }
    __syncthreads();

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const u32 k_base = wid * 8u;
    const u32 c0 = k_base + 2u * tig;
    const u32 c1 = c0 + 1u;
    const float ks0 = s_k_scale[c0];
    const float ks1 = s_k_scale[c1];
    const u32 sw_g = g << 4u;
    const u8* __restrict__ k_ptr = &s_K[k_base + g][0];

    for (u32 h = 0u; h < H; ++h) {
        // Load s_Q[16][128] for head h (8 threads/row -> 16B/thread, XOR-swizzled).
        {
            const u32 r = tid >> 3u;     // 0..15
            const u32 c16 = tid & 7u;    // 0..7
            const u32 sw = (c16 ^ (r & 7u)) << 4u;
            if (r < nr) {
                const u8* __restrict__ q_row = q_fp8 + (u64(row0 + r) * u64(H) + u64(h)) * 128u;
                *reinterpret_cast<uint4*>(&s_Q[r][sw]) = *reinterpret_cast<const uint4*>(q_row + c16 * 16u);
            } else {
                *reinterpret_cast<uint4*>(&s_Q[r][sw]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            const u32 off0 = (ks * 32u + 4u * tig) ^ sw_g;
            const u32 off1 = (ks * 32u + 16u + 4u * tig) ^ sw_g;
            const u32 a0 = *reinterpret_cast<const u32*>(&s_Q[g     ][off0]);
            const u32 a1 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][off0]);
            const u32 a2 = *reinterpret_cast<const u32*>(&s_Q[g     ][off1]);
            const u32 a3 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][off1]);
            const u32 b0 = *reinterpret_cast<const u32*>(k_ptr + off0);
            const u32 b1 = *reinterpret_cast<const u32*>(k_ptr + off1);
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        const float wh0 = (g < nr) ? s_w[g][h] : 0.0f;
        const float wh1 = (g + 8u < nr) ? s_w[g + 8u][h] : 0.0f;
        total[0] = fmaf(wh0, fmaxf(0.0f, dot[0]) * ks0, total[0]);
        total[1] = fmaf(wh0, fmaxf(0.0f, dot[1]) * ks1, total[1]);
        total[2] = fmaf(wh1, fmaxf(0.0f, dot[2]) * ks0, total[2]);
        total[3] = fmaf(wh1, fmaxf(0.0f, dot[3]) * ks1, total[3]);
        __syncthreads();
    }

    const u32 gk0 = key0 + c0;
    const u32 gk1 = key0 + c1;
    if (g < nr) {
        const u32 r = row0 + g;
        const u32 seq_len = args.pos0 + r + 1u;
        if (gk0 < seq_len) scores[u64(r) * u64(args.score_stride) + gk0] = total[0];
        if (gk1 < seq_len) scores[u64(r) * u64(args.score_stride) + gk1] = total[1];
    }
    if (g + 8u < nr) {
        const u32 r = row0 + g + 8u;
        const u32 seq_len = args.pos0 + r + 1u;
        if (gk0 < seq_len) scores[u64(r) * u64(args.score_stride) + gk0] = total[2];
        if (gk1 < seq_len) scores[u64(r) * u64(args.score_stride) + gk1] = total[3];
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32 row0 = blockIdx.y * 16u;
    const u32 key0 = blockIdx.x * 32u;
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const u32 max_seq = args.pos0 + row0 + nr;
    if (key0 >= max_seq) return;
    const u32 nk = (max_seq - key0 < 32u) ? (max_seq - key0) : 32u;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 tig = lane & 3u;
    const u32 H = args.n_heads;

    __shared__ __align__(16) u16 s_K[32][136];
    __shared__ __align__(16) u16 s_Q[16][136];
    __shared__ float s_k_scale[32];
    __shared__ float s_w[16][NC_MAX_IDX_HEADS];

    // 1. Load 32 K rows x 128 FP8 bytes -> s_K[32][128] BF16 (4 threads/key -> 32 elems/thread).
    {
        const u32 kl = tid >> 2u;      // 0..31
        const u32 seg = tid & 3u;      // 0..3 (32 elems each)
        if (kl < nk) {
            const u8* __restrict__ k_row = k_cache + u64(key0 + kl) * 132u;
            if (seg == 0u) {
                s_k_scale[kl] = *reinterpret_cast<const float*>(k_row + 128u);
            }
            const u32 d0 = seg * 32u;
            #pragma unroll
            for (u32 c = 0u; c < 32u; c += 16u) {
                // `k_row` stride is 132 bytes (4-byte aligned, not 16-byte aligned).
                const u32* __restrict__ kp = reinterpret_cast<const u32*>(k_row + d0 + c);
                const u32 w[4] = {kp[0], kp[1], kp[2], kp[3]};
                u32 out_u32[8];
                #pragma unroll
                for (u32 u = 0u; u < 4u; ++u) {
                    const u32 pk = w[u];
                    out_u32[u * 2u + 0u] = nc_pack_bf16x2(
                        nc_e4m3_to_f32(pk & 0xFFu),
                        nc_e4m3_to_f32((pk >> 8u) & 0xFFu)
                    );
                    out_u32[u * 2u + 1u] = nc_pack_bf16x2(
                        nc_e4m3_to_f32((pk >> 16u) & 0xFFu),
                        nc_e4m3_to_f32(pk >> 24u)
                    );
                }
                *reinterpret_cast<uint4*>(&s_K[kl][d0 + c + 0u]) =
                    make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                *reinterpret_cast<uint4*>(&s_K[kl][d0 + c + 8u]) =
                    make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
            }
        } else {
            if (seg == 0u) s_k_scale[kl] = 0.0f;
            const u32 d0 = seg * 32u;
            #pragma unroll
            for (u32 c = 0u; c < 32u; c += 8u) {
                *reinterpret_cast<uint4*>(&s_K[kl][d0 + c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    for (u32 i = tid; i < nr * H; i += 128u) {
        const u32 r = i / H;
        const u32 h = i % H;
        s_w[r][h] = weights[u64(row0 + r) * u64(H) + h];
    }
    __syncthreads();

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const u32 k_base = wid * 8u;
    const u32 c0 = k_base + 2u * tig;
    const u32 c1 = c0 + 1u;
    const float ks0 = s_k_scale[c0];
    const float ks1 = s_k_scale[c1];
    const u32 a_row = lane & 15u;
    const u32 a_col = (lane >> 4u) * 8u;
    const u32 b_row = k_base + (lane & 7u);
    const u32 b_col = ((lane >> 3u) & 1u) * 8u;

    for (u32 h = 0u; h < H; ++h) {
        // Load s_Q[16][128] for head h (8 threads/row -> 16 FP8 bytes/thread).
        {
            const u32 r = tid >> 3u;     // 0..15
            const u32 seg = tid & 7u;    // 0..7 (16 elems each)
            const u32 d0 = seg * 16u;
            if (r < nr) {
                const u8* __restrict__ q_row = q_fp8 + (u64(row0 + r) * u64(H) + u64(h)) * 128u;
                const uint4 qb = *reinterpret_cast<const uint4*>(q_row + d0);
                const u32 w[4] = {qb.x, qb.y, qb.z, qb.w};
                u32 out_u32[8];
                #pragma unroll
                for (u32 u = 0u; u < 4u; ++u) {
                    const u32 pk = w[u];
                    out_u32[u * 2u + 0u] = nc_pack_bf16x2(
                        nc_e4m3_to_f32(pk & 0xFFu),
                        nc_e4m3_to_f32((pk >> 8u) & 0xFFu)
                    );
                    out_u32[u * 2u + 1u] = nc_pack_bf16x2(
                        nc_e4m3_to_f32((pk >> 16u) & 0xFFu),
                        nc_e4m3_to_f32(pk >> 24u)
                    );
                }
                *reinterpret_cast<uint4*>(&s_Q[r][d0 + 0u]) =
                    make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                *reinterpret_cast<uint4*>(&s_Q[r][d0 + 8u]) =
                    make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
            } else {
                *reinterpret_cast<uint4*>(&s_Q[r][d0 + 0u]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_Q[r][d0 + 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 d = 0u; d < 128u; d += 16u) {
            u32 qa[4], kb0, kb1;
            nc_ldmatrix_x4(qa, &s_Q[a_row][d + a_col]);
            nc_ldmatrix_x2(kb0, kb1, &s_K[b_row][d + b_col]);
            nc_mma_m16n8k16_bf16(dot, qa, kb0, kb1);
        }
        const float wh0 = (g < nr) ? s_w[g][h] : 0.0f;
        const float wh1 = (g + 8u < nr) ? s_w[g + 8u][h] : 0.0f;
        total[0] = fmaf(wh0, fmaxf(0.0f, dot[0]) * ks0, total[0]);
        total[1] = fmaf(wh0, fmaxf(0.0f, dot[1]) * ks1, total[1]);
        total[2] = fmaf(wh1, fmaxf(0.0f, dot[2]) * ks0, total[2]);
        total[3] = fmaf(wh1, fmaxf(0.0f, dot[3]) * ks1, total[3]);
        __syncthreads();
    }

    const u32 gk0 = key0 + c0;
    const u32 gk1 = key0 + c1;
    if (g < nr) {
        const u32 r = row0 + g;
        const u32 seq_len = args.pos0 + r + 1u;
        if (gk0 < seq_len) scores[u64(r) * u64(args.score_stride) + gk0] = total[0];
        if (gk1 < seq_len) scores[u64(r) * u64(args.score_stride) + gk1] = total[1];
    }
    if (g + 8u < nr) {
        const u32 r = row0 + g + 8u;
        const u32 seq_len = args.pos0 + r + 1u;
        if (gk0 < seq_len) scores[u64(r) * u64(args.score_stride) + gk0] = total[2];
        if (gk1 < seq_len) scores[u64(r) * u64(args.score_stride) + gk1] = total[3];
    }
#else
    (void)args; (void)q_fp8; (void)weights; (void)k_cache; (void)scores;
#endif
}

// ---- 11. Runtime Directional-Ablation Residual Projection ------------------

struct nc_args_abliterate_project {
    u32 rows;
    u32 dim;
    u32 rank;
    u32 has_extra;
    u32 has_mask;
};

// In-place directional ablation of residual writer output `y` (optionally
// adding `extra` first so `shared_experts.w2 + routed_expert_up_proj` are
// combined and projected in one pass):
//
//   sum = (has_extra ? y[r] + extra[r] : y[r])
//   if (!has_mask || row_mask[r] != 0):
//       y[r] = sum - B diag(s) (B^T sum)
//   else:
//       y[r] = sum
//
// `basis` is row-major F32 [dim, rank], `strength` is F32 [rank],
// `row_mask` is U8 [rows] (ignored when has_mask == 0).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_abliterate_project_f32(
    nc_args_abliterate_project args,
    float* __restrict__ y,
    const float* __restrict__ extra,
    const float* __restrict__ basis,
    const float* __restrict__ strength,
    const u8* __restrict__ row_mask
) {
    const u32 r = blockIdx.x;
    if (r >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 dim = args.dim;
    const u32 rank = args.rank;
    float* __restrict__ yr = y + u64(r) * u64(dim);
    const float* __restrict__ er = extra + u64(r) * u64(dim);

    const bool apply = (args.has_mask == 0u) || (row_mask[r] != 0u);
    if (!apply) {
        if (args.has_extra != 0u) {
            for (u32 d = tid; d < dim; d += 256u) {
                yr[d] += er[d];
            }
        }
        return;
    }

    __shared__ double smem[8][8];
    __shared__ double s_coeff[8];
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;

    for (u32 k0 = 0u; k0 < rank; k0 += 8u) {
        const u32 k_cnt = (rank - k0 < 8u) ? (rank - k0) : 8u;
        double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (u32 d = tid; d < dim; d += 256u) {
            double v = (double)yr[d];
            if (k0 == 0u && args.has_extra != 0u) {
                v += (double)er[d];
                yr[d] = (float)v;
            }
            const float* brow = basis + u64(d) * u64(rank) + k0;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                if (j < k_cnt) {
                    acc[j] += v * (double)brow[j];
                }
            }
        }
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            if (j < k_cnt) {
                double val = acc[j];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    val += __shfl_down_sync(0xffffffffu, val, off);
                }
                if (lane == 0u) smem[j][wid] = val;
            }
        }
        __syncthreads();
        if (tid < k_cnt) {
            double total = 0.0;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) total += smem[tid][w];
            s_coeff[tid] = total * (double)strength[k0 + tid];
        }
        __syncthreads();
        for (u32 d = tid; d < dim; d += 256u) {
            double v = (double)yr[d];
            const float* brow = basis + u64(d) * u64(rank) + k0;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                if (j < k_cnt) {
                    v -= s_coeff[j] * (double)brow[j];
                }
            }
            yr[d] = (float)v;
        }
        if (k0 + 8u < rank) {
            __syncthreads();
        }
    }
}

// Lossless decode shadow. One warp packs a 256-weight tile into 384 bytes
// plus a bias word. The low byte stays intact, the high byte contributes its
// sign and three exponent bits. If any exponent falls outside the window the
// decoder uses the original BF16 tile, which prefill needs in any case.
extern "C" __global__ void kernel_nemochonk_pack12(
    u32 tiles, const u16* __restrict__ w, u32* __restrict__ packed
) {
    const u32 tile = blockIdx.x * 8u + threadIdx.x / 32u;
    if (tile >= tiles) return;
    const u32 lane = threadIdx.x % 32u;
    const uint4 v = reinterpret_cast<const uint4*>(w)[tile * 32u + lane];
    const u32 words[4] = {v.x, v.y, v.z, v.w};
    u32 lo = 127u, hi = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 a = (words[i] >> 8u) & 127u;
        const u32 b = (words[i] >> 24u) & 127u;
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
    }
    lo = __reduce_min_sync(0xffffffffu, lo);
    hi = __reduce_max_sync(0xffffffffu, hi);
    if (!lane) packed[tiles * 96u + tile] = hi - lo <= 7u ? lo * 0x01000100u : 0u;
    if (hi - lo > 7u || lo == 0u) return;
    u32* p = packed + tile * 96u;
    reinterpret_cast<uint2*>(p)[lane] = make_uint2(
        __byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420));
    const u32 a = __byte_perm(v.x, v.y, 0x7531) - lo * 0x01010101u;
    const u32 b = __byte_perm(v.z, v.w, 0x7531) - lo * 0x01010101u;
    p[64u + lane] = a | ((b & 0x07070707u) << 3u) | ((b & 0x80808080u) >> 1u);
}

// Optional signed INT8 with one symmetric scale per output channel. Bias
// the stored byte by 128 for an exact integer-to-float conversion in GEMV.
extern "C" __global__ void kernel_nemochonk_pack8(
    u32 dim, const u16* __restrict__ w, u32* __restrict__ packed
) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u16* src = w + u64(row) * dim;
    u8* dest = reinterpret_cast<u8*>(packed) + u64(row) * dim;
    float m = 0.f;
    for (u32 i = tid; i < dim; i += blockDim.x) m = fmaxf(m, fabsf(nc_bf16_to_f32(src[i])));
    __shared__ float peaks[8];
    m = nc_warp_max_all(m);
    if (!(tid & 31u)) peaks[tid / 32u] = m;
    __syncthreads();
    const float scale = nc_warp_max_all(peaks[tid & 7u]) / 127.f;
    if (!tid) packed[gridDim.x * (dim / 4u) + row] = __float_as_uint(scale);
    for (u32 i = tid; i < dim; i += blockDim.x) {
        const int q = scale > 0.f ? __float2int_rn(nc_bf16_to_f32(src[i]) / scale) : 0;
        dest[i] = u8(128 + q);
    }
}

__device__ __forceinline__ uint4 nc_unpack12(
    const u16* w, const u32* packed, u32 tiles, u32 tile, u32 lane
) {
    const u32 bias = packed[tiles * 96u + tile];
    if (!bias) return reinterpret_cast<const uint4*>(w)[tile * 32u + lane];
    const u32* p = packed + tile * 96u;
    const uint2 lo = reinterpret_cast<const uint2*>(p)[lane];
    const u32 hi = p[64u + lane];
    const u32 a = hi & 0x87878787u;
    const u32 b = ((hi & 0x38383838u) >> 3u) | ((hi & 0x40404040u) << 1u);
    return make_uint4(__byte_perm(lo.x, a, 0x5140) + bias, __byte_perm(lo.x, a, 0x7362) + bias,
                      __byte_perm(lo.y, b, 0x5140) + bias, __byte_perm(lo.y, b, 0x7362) + bias);
}

// Match the lane mapping, FMA order and warp tree of nc_bf16_v8_dot. At
// 16 rows, two output channels per warp amortize the activation loads across
// both channels. Four such warps keep the same eight outputs per block.
template<int N, bool Int8>
__device__ __forceinline__ void nc_packed_linear(
    nc_args_linear_split6 args, const float* x, const u16* w, const u32* packed,
    float* o0, float* o1, float* o2, float* o3, float* o4, float* o5
) {
    constexpr int P = N > 4 ? 2 : 1;
    const u32 dim = args.in_dim;
    const u32 width = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
    const u32 first = blockIdx.x * 8u + (threadIdx.x / 32u) * P;
    if (first >= width) return;
    const u32 lane = threadIdx.x % 32u;
    const u32 tiles = dim / 256u;
    float sums[P][N] = {};
    #pragma unroll 1
    for (u32 j = 0; j < tiles; ++j) {
        float vals[P][8];
        #pragma unroll
        for (int m = 0; m < P; ++m) {
            // Duplicate the last channel in an odd tail. Only live channels store.
            const u32 tile = min(first + m, width - 1u) * tiles + j;
            if (Int8) {
                const uint2 raw = reinterpret_cast<const uint2*>(packed)[tile * 32u + lane];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 byte = ((i < 4 ? raw.x : raw.y) >> (8 * (i % 4))) & 255u;
                    vals[m][i] = __uint_as_float(0x4b000000u | byte) - 8388736.f;
                }
            } else {
                const uint4 raw = nc_unpack12(w, packed, tiles * width, tile, lane);
                const u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[m][i] = nc_bf16_to_f32(u16(words[i / 2] >> (16 * (i % 2))));
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < N; ++r) {
            if (N == 4 && r >= args.rows) continue;
            // Avoid a branch per FMA chain in the large unrolled tile.
            const u32 src_row = min(u32(r), args.rows - 1u);
            const float4* src = reinterpret_cast<const float4*>(x + src_row * dim + j * 256u + lane * 8u);
            const float4 a = __ldg(src), b = __ldg(src + 1);
            const float act[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int m = 0; m < P; ++m) sums[m][r] = fmaf(act[i], vals[m][i], sums[m][r]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < P; ++m) {
        const u32 row = first + m;
        if (row >= width) break;
        float* dst;
        u32 stride;
        u32 col = row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
        else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
        else { col -= args.d4; dst = o5; stride = args.d5; }
        const float scale = Int8 ? __uint_as_float(packed[width * (dim / 4u) + row]) : 1.f;
        #pragma unroll
        for (int r = 0; r < N; ++r) {
            if (N == 4 && r >= args.rows) continue;
            const float value = nc_warp_sum(sums[m][r]);
            if (!lane && r < args.rows) dst[r * stride + col] = value * scale;
        }
    }
}

#define NC_PACKED_LINEAR(NAME, N, INT8, THREADS) \
extern "C" __global__ void __launch_bounds__(THREADS) NAME( \
    nc_args_linear_split6 args, const float* x, const u16* w, const u32* pack, \
    float* o0, float* o1, float* o2, float* o3, float* o4, float* o5) { \
    nc_packed_linear<N, INT8>(args, x, w, pack, o0, o1, o2, o3, o4, o5); \
}
NC_PACKED_LINEAR(kernel_nemochonk_linear_p12, 4, false, 256)
NC_PACKED_LINEAR(kernel_nemochonk_linear_i8, 4, true, 256)
NC_PACKED_LINEAR(kernel_nemochonk_linear_p12_b16, 16, false, 128)
NC_PACKED_LINEAR(kernel_nemochonk_linear_i8_b16, 16, true, 128)
#undef NC_PACKED_LINEAR

// ---- MXFP8 (E4M3 + UE8M0 block-32) Quantizer & SM121 Streaming GEMV --------

struct nc_args_quant_mxfp8 {
    u32 out_dim;
    u32 in_dim;
    u32 has_qscale;
};
static_assert(sizeof(nc_args_quant_mxfp8) == 12, "nc_args_quant_mxfp8 layout");

__device__ __forceinline__ u8 nc_f32_to_ue8m0_ceil(float scale) {
    if (!(scale > 0.0f)) return 0u;
    const u32 bits = __float_as_uint(scale);
    const u32 exp = (bits >> 23u) & 0xFFu;
    const u32 mant = bits & 0x7FFFFFu;
    const u32 round_up = (mant != 0u && (exp != 0u || mant > 0x400000u)) ? 1u : 0u;
    const u32 e8m0 = exp + round_up;
    return u8(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ float nc_mxfp8_scale_to_f32(u8 e) {
    return (e == 0u) ? 0.0f : __uint_as_float(u32(e) << 23u);
}

// Quantizes BF16 `[out_dim, in_dim]` to MXFP8 (`dst_fp8 [out_dim, in_dim]`,
// `dst_ue8m0 [out_dim, in_dim / 32]`), honoring checkpoint `opt_qscale_f32` when
// `has_qscale != 0` and falling back to dynamic block-32 `ceil(amax / 448)` otherwise.
// Grid: ((out_dim * (in_dim / 32)).div_ceil(8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_quantize_bf16_to_mxfp8(
    nc_args_quant_mxfp8 args,
    const u16* __restrict__ src_bf16,
    const float* __restrict__ opt_qscale_f32,
    u8* __restrict__ dst_fp8,
    u8* __restrict__ dst_ue8m0
) {
    const u64 total_blocks = u64(args.out_dim) * u64(args.in_dim >> 5u);
    const u64 blk = u64(blockIdx.x) * 8u + u64(threadIdx.x >> 5u);
    const u32 lane = threadIdx.x & 31u;
    if (blk >= total_blocks) return;

    const u64 base = blk << 5u;
    const float val = nc_bf16_to_f32(src_bf16[base + lane]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    u8 e8m0 = 0u;
    if (args.has_qscale != 0u) {
        const float sc = opt_qscale_f32[blk];
        if (sc > 0.0f) {
            const u32 exp = (__float_as_uint(sc) >> 23u) & 0xFFu;
            e8m0 = u8(exp > 254u ? 254u : exp);
        }
    } else {
        e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    }

    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);
    const float qf = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    dst_fp8[base + lane] = nc_f32_to_e4m3(qf);
    if (lane == 0u) {
        dst_ue8m0[blk] = e8m0;
    }
}

__device__ __forceinline__ uint2 nc_ld_cs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32 nc_f2_to_bf162_u32(float lo, float hi) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const u32*>(&b2);
}

__device__ __forceinline__ u32 nc_ue8m0_to_bf162_rebased(u8 e) {
    return (e == 0u) ? 0u : (((u32(e) + 112u) << 7u) * 0x00010001u);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ u32 nc_decode_mx8_pair_rebase(u16 packed, u32 s_bf16x2) {
    u32 h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
    const u32 x = ((h >> 3u) & 0x0fff0fffu) | (h & 0x80008000u);
    u32 y;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(x), "r"(s_bf16x2));
    return y;
}
#endif

__device__ __forceinline__ u32 nc_decode_fp8x2_to_bf162_u32(u16 packed, float sc) {
    const float2 wf = nc_e4m3x2_to_f2(packed);
    return nc_f2_to_bf162_u32(wf.x * sc, wf.y * sc);
}

__device__ __forceinline__ void nc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

union nc_tc_gemv_smem {
    struct {
        u16 s_A[2][16][136];
        u8  s_W[2][32][144];
        u32 s_S[2][8][33];
    } mx8;
    struct {
        u16 s_A[2][16][72];
        u16 s_W[2][32][72];
    } bf16;
};

// 128B-coalesced double-buffered 1-barrier MXFP8 Tensor-Core GEMV (M <= 16, BN = 32, BK = 128).
// Converts FP32 `x_base[nr, K]` -> BF16 on-the-fly during SMEM prefetch, uses PTX 9.0 BF16x2
// exponent rebasing on sm_90+ and mma.sync.aligned.m16n8k16.f32.bf16.bf16.f32 -> ~48 regs, 0 spills.
__device__ __forceinline__ void nc_tc_mxfp8_b16_dot(
    nc_tc_gemv_smem& smem,
    const float* __restrict__ x_base,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    u32 nr,
    u32 N,
    u32 K,
    u32 n_base,
    float& d0, float& d1, float& d2, float& d3
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 num_blocks_k = K >> 5u;
    const u32 s_row = tid >> 2u; // 0..31
    const u32 s_col = tid & 3u;  // 0..3
    const u32 sn = n_base + s_row;

    d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;

    auto prefetch_aw = [&](u32 k0, uint4 a_reg[2], uint4 w_reg[2]) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 am = idx >> 4u;
            const u32 col16 = idx & 15u;
            const u32 k_off = k0 + (col16 << 3u);
            if (am < nr && k_off < K) {
                const float4* xp = reinterpret_cast<const float4*>(
                    x_base + u64(am) * u64(K) + k_off
                );
                const float4 f0 = nc_ld_ca_f4(xp);
                const float4 f1 = nc_ld_ca_f4(xp + 1);
                a_reg[i] = make_uint4(
                    nc_f2_to_bf162_u32(f0.x, f0.y),
                    nc_f2_to_bf162_u32(f0.z, f0.w),
                    nc_f2_to_bf162_u32(f1.x, f1.y),
                    nc_f2_to_bf162_u32(f1.z, f1.w)
                );
            } else {
                a_reg[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 wn = idx >> 3u;
            const u32 col8 = idx & 7u;
            const u32 n_abs = n_base + wn;
            const u32 k_off = k0 + (col8 << 4u);
            w_reg[i] = (n_abs < N && k_off < K)
                ? nc_ld_cs_u4(reinterpret_cast<const uint4*>(
                      w_fp8 + u64(n_abs) * u64(K) + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](u32 buf, const uint4 a_reg[2], const uint4 w_reg[2]) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&smem.mx8.s_A[buf][idx >> 4u][(idx & 15u) << 3u]) = a_reg[i];
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&smem.mx8.s_W[buf][idx >> 3u][(idx & 7u) << 4u]) = w_reg[i];
        }
    };

    auto prefetch_scales_super = [&](u32 bk_super, uint2& sv) {
        if (sn < N && bk_super < num_blocks_k) {
            const u8* sp = w_scale + u64(sn) * u64(num_blocks_k) + bk_super;
            if (bk_super + 32u <= num_blocks_k) {
                sv = nc_ld_cs_u2(reinterpret_cast<const uint2*>(sp + (s_col << 3u)));
            } else {
                const u32 rem = num_blocks_k - bk_super;
                u32 p0 = 0u, p1 = 0u;
                const u32 b0 = s_col << 3u;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    if (b0 + j < rem)      p0 |= u32(sp[b0 + j]) << (j * 8u);
                    if (b0 + 4u + j < rem) p1 |= u32(sp[b0 + 4u + j]) << (j * 8u);
                }
                sv = make_uint2(p0, p1);
            }
        } else {
            sv = make_uint2(0u, 0u);
        }
    };

    auto store_scales_super = [&](u32 sbuf, uint2 sv) {
        smem.mx8.s_S[sbuf][s_col * 2u + 0u][s_row] = sv.x;
        smem.mx8.s_S[sbuf][s_col * 2u + 1u][s_row] = sv.y;
    };

    uint4 r_a[2], r_w[2];
    uint2 r_sv;
    prefetch_aw(0u, r_a, r_w);
    prefetch_scales_super(0u, r_sv);
    store_aw(0u, r_a, r_w);
    store_scales_super(0u, r_sv);
    __syncthreads();

    const u32 n_loc = warp * 8u + g;
    for (u32 k0 = 0u, tile_idx = 0u; k0 < K; k0 += 128u, ++tile_idx) {
        const u32 cur = tile_idx & 1u;
        const u32 nxt = cur ^ 1u;
        const u32 sub = tile_idx & 7u;
        const u32 sbuf = (tile_idx >> 3u) & 1u;
        const u32 k_next = k0 + 128u;

        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
            if (sub == 7u) {
                prefetch_scales_super(k_next >> 5u, r_sv);
            }
        }

        const u32 bk0 = k0 >> 5u;
        const u32 n_blocks = (bk0 + 4u <= num_blocks_k) ? 4u : (num_blocks_k - bk0);
        const u32 sc_pack = smem.mx8.s_S[sbuf][sub][n_loc];

        #pragma unroll
        for (u32 b = 0u; b < 4u; ++b) {
            if (b < n_blocks) {
                const u32 kb = b << 5u;
                const u16* w16 = reinterpret_cast<const u16*>(&smem.mx8.s_W[cur][n_loc][kb]);
                const u8 e8 = u8((sc_pack >> (b * 8u)) & 0xFFu);
                u32 b0_lo, b1_lo, b0_hi, b1_hi;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                if (e8 <= 142u) {
                    const u32 s_bf = nc_ue8m0_to_bf162_rebased(e8);
                    b0_lo = nc_decode_mx8_pair_rebase(w16[t     ], s_bf);
                    b1_lo = nc_decode_mx8_pair_rebase(w16[t + 4u], s_bf);
                    b0_hi = nc_decode_mx8_pair_rebase(w16[t + 8u], s_bf);
                    b1_hi = nc_decode_mx8_pair_rebase(w16[t + 12u], s_bf);
                } else
#endif
                {
                    const float sc = nc_mxfp8_scale_to_f32(e8);
                    b0_lo = nc_decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                    b1_lo = nc_decode_fp8x2_to_bf162_u32(w16[t + 4u], sc);
                    b0_hi = nc_decode_fp8x2_to_bf162_u32(w16[t + 8u], sc);
                    b1_hi = nc_decode_fp8x2_to_bf162_u32(w16[t + 12u], sc);
                }

                const u32 a0_lo = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g     ][kb + 2u * t     ]);
                const u32 a1_lo = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g + 8u][kb + 2u * t     ]);
                const u32 a2_lo = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g     ][kb + 2u * t +  8u]);
                const u32 a3_lo = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g + 8u][kb + 2u * t +  8u]);
                nc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                const u32 a0_hi = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g     ][kb + 2u * t + 16u]);
                const u32 a1_hi = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g + 8u][kb + 2u * t + 16u]);
                const u32 a2_hi = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g     ][kb + 2u * t + 24u]);
                const u32 a3_hi = *reinterpret_cast<const u32*>(&smem.mx8.s_A[cur][g + 8u][kb + 2u * t + 24u]);
                nc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
            }
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            if (sub == 7u) {
                store_scales_super(sbuf ^ 1u, r_sv);
            }
            __syncthreads();
        }
    }
}

// 128B-coalesced double-buffered 1-barrier BF16 Tensor-Core GEMV (M <= 16, BN = 32, BK = 64),
// used for exact BF16 tail channels (GDP decay/beta, SMQA idx_k) inside split6/split4 CTAs.
__device__ __forceinline__ void nc_tc_bf16_b16_dot(
    nc_tc_gemv_smem& smem,
    const float* __restrict__ x_base,
    const u16* __restrict__ w_bf16,
    u32 nr,
    u32 N,
    u32 K,
    u32 n_base,
    float& d0, float& d1, float& d2, float& d3
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;

    d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;

    auto prefetch_aw = [&](u32 k0, uint4& a_reg, uint4 w_reg[2]) {
        const u32 am = tid >> 3u;
        const u32 col8 = tid & 7u;
        const u32 k_off = k0 + (col8 << 3u);
        if (am < nr && k_off < K) {
            const float4* xp = reinterpret_cast<const float4*>(
                x_base + u64(am) * u64(K) + k_off
            );
            const float4 f0 = nc_ld_ca_f4(xp);
            const float4 f1 = nc_ld_ca_f4(xp + 1);
            a_reg = make_uint4(
                nc_f2_to_bf162_u32(f0.x, f0.y),
                nc_f2_to_bf162_u32(f0.z, f0.w),
                nc_f2_to_bf162_u32(f1.x, f1.y),
                nc_f2_to_bf162_u32(f1.z, f1.w)
            );
        } else {
            a_reg = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 wn = idx >> 3u;
            const u32 wcol8 = idx & 7u;
            const u32 n_abs = n_base + wn;
            const u32 wk_off = k0 + (wcol8 << 3u);
            w_reg[i] = (n_abs < N && wk_off < K)
                ? nc_ld_cs_u4(reinterpret_cast<const uint4*>(
                      w_bf16 + u64(n_abs) * u64(K) + wk_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](u32 buf, const uint4& a_reg, const uint4 w_reg[2]) {
        *reinterpret_cast<uint4*>(&smem.bf16.s_A[buf][tid >> 3u][(tid & 7u) << 3u]) = a_reg;
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&smem.bf16.s_W[buf][idx >> 3u][(idx & 7u) << 3u]) = w_reg[i];
        }
    };

    uint4 r_a, r_w[2];
    prefetch_aw(0u, r_a, r_w);
    store_aw(0u, r_a, r_w);
    __syncthreads();

    const u32 n_loc = warp * 8u + g;
    for (u32 k0 = 0u, tile_idx = 0u; k0 < K; k0 += 64u, ++tile_idx) {
        const u32 cur = tile_idx & 1u;
        const u32 nxt = cur ^ 1u;
        const u32 k_next = k0 + 64u;
        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
        }

        #pragma unroll
        for (u32 s = 0u; s < 4u; ++s) {
            const u32 ks = s << 4u;
            const u32 b0 = *reinterpret_cast<const u32*>(&smem.bf16.s_W[cur][n_loc][ks + 2u * t     ]);
            const u32 b1 = *reinterpret_cast<const u32*>(&smem.bf16.s_W[cur][n_loc][ks + 2u * t + 8u]);
            const u32 a0 = *reinterpret_cast<const u32*>(&smem.bf16.s_A[cur][g     ][ks + 2u * t     ]);
            const u32 a1 = *reinterpret_cast<const u32*>(&smem.bf16.s_A[cur][g + 8u][ks + 2u * t     ]);
            const u32 a2 = *reinterpret_cast<const u32*>(&smem.bf16.s_A[cur][g     ][ks + 2u * t + 8u]);
            const u32 a3 = *reinterpret_cast<const u32*>(&smem.bf16.s_A[cur][g + 8u][ks + 2u * t + 8u]);
            nc_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            __syncthreads();
        }
    }
}

// One warp per output row, 100% coalesced across all 32 lanes:
// 4 contiguous lanes share each 32-element MXFP8 block (8 weights = 1x uint2 per lane,
// 256 contiguous elements per warp per tile -> 2x 128B weight cache lines and 8x 128B
// FP32 activation cache lines, zero register spills, ~40 regs/thread).
template<int MAX_M>
__device__ __forceinline__ void nc_mxfp8_dot(
    const u8* __restrict__ w_fp8_row,
    const u8* __restrict__ w_sc_row,
    const float* __restrict__ x_base,
    u32 in_dim,
    u32 nr,
    bool valid,
    float (&acc)[MAX_M]
) {
    const u32 lane = threadIdx.x & 31u;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    if (!valid) return;

    const u32 sub_blk = lane >> 2u;    // 0..7 (which 32-elem MX block within the 256-elem tile)
    const u32 col_in_tile = lane << 3u; // 0, 8, 16, ..., 248 (100% contiguous across warp!)
    const u32 tiles = in_dim >> 8u;

    #pragma unroll 1
    for (u32 t = 0u; t < tiles; ++t) {
        const u32 col = (t << 8u) + col_in_tile;
        const float sc = nc_mxfp8_scale_to_f32(nc_ld_cs_u8(w_sc_row + (t << 3u) + sub_blk));
        const uint2 wv = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w_fp8_row + col));

        // Hardware FP8x2 -> float2 decode + UE8M0 pre-scale hoisted OUTSIDE the M loop!
        float2 f0 = nc_e4m3x2_to_f2(u16(wv.x & 0xFFFFu));
        float2 f1 = nc_e4m3x2_to_f2(u16(wv.x >> 16u));
        float2 f2 = nc_e4m3x2_to_f2(u16(wv.y & 0xFFFFu));
        float2 f3 = nc_e4m3x2_to_f2(u16(wv.y >> 16u));
        const float w0 = f0.x * sc, w1 = f0.y * sc;
        const float w2 = f1.x * sc, w3 = f1.y * sc;
        const float w4 = f2.x * sc, w5 = f2.y * sc;
        const float w6 = f3.x * sc, w7 = f3.y * sc;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 4 && u32(m) >= nr) continue;
            const u32 src_m = (MAX_M == 4) ? u32(m) : min(u32(m), nr - 1u);
            const float4* xp = reinterpret_cast<const float4*>(
                x_base + u64(src_m) * u64(in_dim) + col
            );
            const float4 x0 = nc_ld_ca_f4(xp);
            const float4 x1 = nc_ld_ca_f4(xp + 1);
            float s = acc[m];
            s = fmaf(w0, x0.x, s);
            s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s);
            s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s);
            s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s);
            s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }

    // Tail for synthetic checkpoints where `in_dim` is a multiple of 32 but not 256.
    const u32 rem_start = tiles << 8u;
    if (rem_start < in_dim) {
        const u32 col = rem_start + col_in_tile;
        if (col < in_dim) {
            const float sc = nc_mxfp8_scale_to_f32(nc_ld_cs_u8(w_sc_row + (col >> 5u)));
            const uint2 wv = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w_fp8_row + col));
            float2 f0 = nc_e4m3x2_to_f2(u16(wv.x & 0xFFFFu));
            float2 f1 = nc_e4m3x2_to_f2(u16(wv.x >> 16u));
            float2 f2 = nc_e4m3x2_to_f2(u16(wv.y & 0xFFFFu));
            float2 f3 = nc_e4m3x2_to_f2(u16(wv.y >> 16u));
            const float w0 = f0.x * sc, w1 = f0.y * sc;
            const float w2 = f1.x * sc, w3 = f1.y * sc;
            const float w4 = f2.x * sc, w5 = f2.y * sc;
            const float w6 = f3.x * sc, w7 = f3.y * sc;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (u32(m) < nr) {
                    const float4* xp = reinterpret_cast<const float4*>(
                        x_base + u64(m) * u64(in_dim) + col
                    );
                    const float4 x0 = nc_ld_ca_f4(xp);
                    const float4 x1 = nc_ld_ca_f4(xp + 1);
                    float s = acc[m];
                    s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
                    s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
                    s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
                    s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
                    acc[m] = s;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (u32(m) < nr) {
            acc[m] = nc_warp_sum(acc[m]);
        }
    }
}

// BF16 streaming tail dot (100% coalesced 8 BF16/lane = 256 elems/warp,
// used for exact BF16 rows like GDP decay/beta & SMQA idx_k).
template<int MAX_M>
__device__ __forceinline__ void nc_bf16_tail_dot(
    const u16* __restrict__ w_bf16_row,
    const float* __restrict__ x_base,
    u32 in_dim,
    u32 nr,
    bool valid,
    float (&acc)[MAX_M]
) {
    const u32 lane = threadIdx.x & 31u;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    if (!valid) return;

    const u32 k_vec = in_dim >> 3u; // 8 bf16 per uint4
    const uint4* wv_base = reinterpret_cast<const uint4*>(w_bf16_row);
    #pragma unroll 1
    for (u32 kv = lane; kv < k_vec; kv += 32u) {
        const uint4 wv = nc_ld_cs_u4(wv_base + kv);
        const float w0 = nc_bf16_to_f32(u16(wv.x & 0xFFFFu));
        const float w1 = nc_bf16_to_f32(u16(wv.x >> 16u));
        const float w2 = nc_bf16_to_f32(u16(wv.y & 0xFFFFu));
        const float w3 = nc_bf16_to_f32(u16(wv.y >> 16u));
        const float w4 = nc_bf16_to_f32(u16(wv.z & 0xFFFFu));
        const float w5 = nc_bf16_to_f32(u16(wv.z >> 16u));
        const float w6 = nc_bf16_to_f32(u16(wv.w & 0xFFFFu));
        const float w7 = nc_bf16_to_f32(u16(wv.w >> 16u));
        const u64 x_col_off = u64(kv) << 3u;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 4 && u32(m) >= nr) continue;
            const u32 src_m = (MAX_M == 4) ? u32(m) : min(u32(m), nr - 1u);
            const float4* xp = reinterpret_cast<const float4*>(
                x_base + u64(src_m) * u64(in_dim) + x_col_off
            );
            const float4 x0 = nc_ld_ca_f4(xp);
            const float4 x1 = nc_ld_ca_f4(xp + 1);
            float s = acc[m];
            s = fmaf(w0, x0.x, s); s = fmaf(w1, x0.y, s);
            s = fmaf(w2, x0.z, s); s = fmaf(w3, x0.w, s);
            s = fmaf(w4, x1.x, s); s = fmaf(w5, x1.y, s);
            s = fmaf(w6, x1.z, s); s = fmaf(w7, x1.w, s);
            acc[m] = s;
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (u32(m) < nr) {
            acc[m] = nc_warp_sum(acc[m]);
        }
    }
}

template<int MAX_M, u32 WARPS>
__device__ __forceinline__ void nc_linear_mxfp8_impl(
    nc_args_linear args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * WARPS + warp;
    const u32 row0 = blockIdx.y * u32(MAX_M);
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < u32(MAX_M)) ? (args.rows - row0) : u32(MAX_M);
    const bool valid = (out_row < args.out_dim);
    const u32 num_blocks = args.in_dim >> 5u;
    float acc[MAX_M];
    nc_mxfp8_dot<MAX_M>(
        valid ? (w_fp8 + u64(out_row) * u64(args.in_dim)) : w_fp8,
        valid ? (w_scale + u64(out_row) * u64(num_blocks)) : w_scale,
        x + u64(row0) * u64(args.in_dim),
        args.in_dim, nr, valid, acc
    );
    if (valid && lane == 0u) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (u32(m) < nr) {
                out[u64(row0 + u32(m)) * u64(args.out_dim) + out_row] = acc[m];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_mxfp8(
    nc_args_linear args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) {
    nc_linear_mxfp8_impl<4, 8u>(args, x, w_fp8, w_scale, out);
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_linear_mxfp8_b16(
    nc_args_linear args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) {
    __shared__ nc_tc_gemv_smem smem;
    const u32 n_base = blockIdx.x * 32u;
    const u32 row0 = blockIdx.y * 16u;
    if (n_base >= args.out_dim || row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    float d0, d1, d2, d3;
    nc_tc_mxfp8_b16_dot(
        smem, x + u64(row0) * u64(args.in_dim), w_fp8, w_scale,
        nr, args.out_dim, args.in_dim, n_base, d0, d1, d2, d3
    );
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 r0 = g;
    const u32 r1 = g + 8u;
    if (col + 1u < args.out_dim) {
        if (r0 < nr) *reinterpret_cast<float2*>(&out[u64(row0 + r0) * u64(args.out_dim) + col]) = make_float2(d0, d1);
        if (r1 < nr) *reinterpret_cast<float2*>(&out[u64(row0 + r1) * u64(args.out_dim) + col]) = make_float2(d2, d3);
    } else if (col < args.out_dim) {
        if (r0 < nr) out[u64(row0 + r0) * u64(args.out_dim) + col] = d0;
        if (r1 < nr) out[u64(row0 + r1) * u64(args.out_dim) + col] = d2;
    }
}

// Fused 6-way GDP `w_in`: rows `< d0+d1+d2+d3` (q,k,v,gate) from MXFP8,
// tail rows `>= d0+d1+d2+d3` (decay, beta) from exact BF16 `w_bf16`.
template<int MAX_M, u32 WARPS>
__device__ __forceinline__ void nc_linear_mxfp8_split6_impl(
    nc_args_linear_split6 args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * WARPS + warp;
    const u32 row0 = blockIdx.y * u32(MAX_M);
    if (row0 >= args.rows) return;
    const u32 mx_rows = args.d0 + args.d1 + args.d2 + args.d3;
    const u32 total_out = mx_rows + args.d4 + args.d5;
    const u32 nr = (args.rows - row0 < u32(MAX_M)) ? (args.rows - row0) : u32(MAX_M);
    const bool valid = (out_row < total_out);
    const float* x_base = x + u64(row0) * u64(args.in_dim);
    float acc[MAX_M];
    if (valid && out_row < mx_rows) {
        const u32 num_blocks = args.in_dim >> 5u;
        nc_mxfp8_dot<MAX_M>(
            w_fp8 + u64(out_row) * u64(args.in_dim),
            w_scale + u64(out_row) * u64(num_blocks),
            x_base, args.in_dim, nr, true, acc
        );
    } else {
        nc_bf16_tail_dot<MAX_M>(
            valid ? (w_bf16 + u64(out_row) * u64(args.in_dim)) : w_bf16,
            x_base, args.in_dim, nr, valid, acc
        );
    }
    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
        else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
        else { col -= args.d4; dst = o5; stride = args.d5; }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (u32(m) < nr) {
                dst[u64(row0 + u32(m)) * u64(stride) + col] = acc[m];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_mxfp8_split6(
    nc_args_linear_split6 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) {
    nc_linear_mxfp8_split6_impl<4, 8u>(args, x, w_fp8, w_scale, w_bf16, o0, o1, o2, o3, o4, o5);
}

__device__ __forceinline__ void nc_store_split6_elem(
    const nc_args_linear_split6& args,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5,
    u32 row_abs, u32 out_col, float val
) {
    float* dst;
    u32 stride;
    u32 col = out_col;
    if (col < args.d0) { dst = o0; stride = args.d0; }
    else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
    else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
    else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
    else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
    else { col -= args.d4; dst = o5; stride = args.d5; }
    dst[u64(row_abs) * u64(stride) + col] = val;
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_linear_mxfp8_split6_b16(
    nc_args_linear_split6 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) {
    __shared__ nc_tc_gemv_smem smem;
    const u32 mx_rows = args.d0 + args.d1 + args.d2 + args.d3;
    const u32 total_out = mx_rows + args.d4 + args.d5;
    const u32 n_base = blockIdx.x * 32u;
    const u32 row0 = blockIdx.y * 16u;
    if (n_base >= total_out || row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const float* x_base = x + u64(row0) * u64(args.in_dim);
    float d0, d1, d2, d3;
    if (n_base + 32u <= mx_rows) {
        nc_tc_mxfp8_b16_dot(smem, x_base, w_fp8, w_scale, nr, mx_rows, args.in_dim, n_base, d0, d1, d2, d3);
    } else {
        nc_tc_bf16_b16_dot(smem, x_base, w_bf16, nr, total_out, args.in_dim, n_base, d0, d1, d2, d3);
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 r0 = g;
    const u32 r1 = g + 8u;
    if (col < total_out) {
        if (r0 < nr) nc_store_split6_elem(args, o0, o1, o2, o3, o4, o5, row0 + r0, col, d0);
        if (r1 < nr) nc_store_split6_elem(args, o0, o1, o2, o3, o4, o5, row0 + r1, col, d2);
    }
    if (col + 1u < total_out) {
        if (r0 < nr) nc_store_split6_elem(args, o0, o1, o2, o3, o4, o5, row0 + r0, col + 1u, d1);
        if (r1 < nr) nc_store_split6_elem(args, o0, o1, o2, o3, o4, o5, row0 + r1, col + 1u, d3);
    }
}

// Fused 4-way SMQA `w_in`: rows `< d0+d1+d2` (q,k,v) from MXFP8,
// tail rows `>= d0+d1+d2` (idx_k) from exact BF16 `w_bf16`.
template<int MAX_M, u32 WARPS>
__device__ __forceinline__ void nc_linear_mxfp8_split4_impl(
    nc_args_linear_split4 args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1,
    float* __restrict__ o2, float* __restrict__ o3
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * WARPS + warp;
    const u32 row0 = blockIdx.y * u32(MAX_M);
    if (row0 >= args.rows) return;
    const u32 mx_rows = args.d0 + args.d1 + args.d2;
    const u32 total_out = mx_rows + args.d3;
    const u32 nr = (args.rows - row0 < u32(MAX_M)) ? (args.rows - row0) : u32(MAX_M);
    const bool valid = (out_row < total_out);
    const float* x_base = x + u64(row0) * u64(args.in_dim);
    float acc[MAX_M];
    if (valid && out_row < mx_rows) {
        const u32 num_blocks = args.in_dim >> 5u;
        nc_mxfp8_dot<MAX_M>(
            w_fp8 + u64(out_row) * u64(args.in_dim),
            w_scale + u64(out_row) * u64(num_blocks),
            x_base, args.in_dim, nr, true, acc
        );
    } else {
        nc_bf16_tail_dot<MAX_M>(
            valid ? (w_bf16 + u64(out_row) * u64(args.in_dim)) : w_bf16,
            x_base, args.in_dim, nr, valid, acc
        );
    }
    if (valid && lane == 0u) {
        float* dst;
        u32 stride;
        u32 col = out_row;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else { col -= args.d2; dst = o3; stride = args.d3; }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (u32(m) < nr) {
                dst[u64(row0 + u32(m)) * u64(stride) + col] = acc[m];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_mxfp8_split4(
    nc_args_linear_split4 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3
) {
    nc_linear_mxfp8_split4_impl<4, 8u>(args, x, w_fp8, w_scale, w_bf16, o0, o1, o2, o3);
}

__device__ __forceinline__ void nc_store_split4_elem(
    const nc_args_linear_split4& args,
    float* __restrict__ o0, float* __restrict__ o1,
    float* __restrict__ o2, float* __restrict__ o3,
    u32 row_abs, u32 out_col, float val
) {
    float* dst;
    u32 stride;
    u32 col = out_col;
    if (col < args.d0) { dst = o0; stride = args.d0; }
    else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
    else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
    else { col -= args.d2; dst = o3; stride = args.d3; }
    dst[u64(row_abs) * u64(stride) + col] = val;
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_linear_mxfp8_split4_b16(
    nc_args_linear_split4 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3
) {
    __shared__ nc_tc_gemv_smem smem;
    const u32 mx_rows = args.d0 + args.d1 + args.d2;
    const u32 total_out = mx_rows + args.d3;
    const u32 n_base = blockIdx.x * 32u;
    const u32 row0 = blockIdx.y * 16u;
    if (n_base >= total_out || row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    const float* x_base = x + u64(row0) * u64(args.in_dim);
    float d0, d1, d2, d3;
    if (n_base + 32u <= mx_rows) {
        nc_tc_mxfp8_b16_dot(smem, x_base, w_fp8, w_scale, nr, mx_rows, args.in_dim, n_base, d0, d1, d2, d3);
    } else {
        nc_tc_bf16_b16_dot(smem, x_base, w_bf16, nr, total_out, args.in_dim, n_base, d0, d1, d2, d3);
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 r0 = g;
    const u32 r1 = g + 8u;
    if (col < total_out) {
        if (r0 < nr) nc_store_split4_elem(args, o0, o1, o2, o3, row0 + r0, col, d0);
        if (r1 < nr) nc_store_split4_elem(args, o0, o1, o2, o3, row0 + r1, col, d2);
    }
    if (col + 1u < total_out) {
        if (r0 < nr) nc_store_split4_elem(args, o0, o1, o2, o3, row0 + r0, col + 1u, d1);
        if (r1 < nr) nc_store_split4_elem(args, o0, o1, o2, o3, row0 + r1, col + 1u, d3);
    }
}

// MXFP8 linear + fused Clamped-ReLU^2 (Dense FFN `w1` & Shared Expert `shared_w1`).
template<int MAX_M, u32 WARPS>
__device__ __forceinline__ void nc_linear_mxfp8_relu2_impl(
    nc_args_linear_relu2 args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 out_row = blockIdx.x * WARPS + warp;
    const u32 row0 = blockIdx.y * u32(MAX_M);
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < u32(MAX_M)) ? (args.rows - row0) : u32(MAX_M);
    const bool valid = (out_row < args.out_dim);
    const u32 num_blocks = args.in_dim >> 5u;
    float acc[MAX_M];
    nc_mxfp8_dot<MAX_M>(
        valid ? (w_fp8 + u64(out_row) * u64(args.in_dim)) : w_fp8,
        valid ? (w_scale + u64(out_row) * u64(num_blocks)) : w_scale,
        x + u64(row0) * u64(args.in_dim),
        args.in_dim, nr, valid, acc
    );
    if (valid && lane == 0u) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (u32(m) < nr) {
                out[u64(row0 + u32(m)) * u64(args.out_dim) + out_row] =
                    nc_clamped_relu2(acc[m], args.clamp_scale);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_mxfp8_relu2(
    nc_args_linear_relu2 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) {
    nc_linear_mxfp8_relu2_impl<4, 8u>(args, x, w_fp8, w_scale, out);
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_linear_mxfp8_relu2_b16(
    nc_args_linear_relu2 args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) {
    __shared__ nc_tc_gemv_smem smem;
    const u32 n_base = blockIdx.x * 32u;
    const u32 row0 = blockIdx.y * 16u;
    if (n_base >= args.out_dim || row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;
    float d0, d1, d2, d3;
    nc_tc_mxfp8_b16_dot(
        smem, x + u64(row0) * u64(args.in_dim), w_fp8, w_scale,
        nr, args.out_dim, args.in_dim, n_base, d0, d1, d2, d3
    );
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 r0 = g;
    const u32 r1 = g + 8u;
    d0 = nc_clamped_relu2(d0, args.clamp_scale);
    d1 = nc_clamped_relu2(d1, args.clamp_scale);
    d2 = nc_clamped_relu2(d2, args.clamp_scale);
    d3 = nc_clamped_relu2(d3, args.clamp_scale);
    if (col + 1u < args.out_dim) {
        if (r0 < nr) *reinterpret_cast<float2*>(&out[u64(row0 + r0) * u64(args.out_dim) + col]) = make_float2(d0, d1);
        if (r1 < nr) *reinterpret_cast<float2*>(&out[u64(row0 + r1) * u64(args.out_dim) + col]) = make_float2(d2, d3);
    } else if (col < args.out_dim) {
        if (r0 < nr) out[u64(row0 + r0) * u64(args.out_dim) + col] = d0;
        if (r1 < nr) out[u64(row0 + r1) * u64(args.out_dim) + col] = d2;
    }
}

// MXFP8 linear + fused coalesced wide residual stream write (GDP `wo`, SMQA `wo`, Dense FFN `w2`).
template<int MAX_M, u32 WARPS>
__device__ __forceinline__ void nc_linear_mxfp8_wide_write_impl(
    nc_args_linear_wide_write args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    float* __restrict__ streams,
    const float* __restrict__ extra,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    __shared__ float s_out[MAX_M][WARPS];
    __shared__ float s_ws[16];
    __shared__ float s_ret[16];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 out_row = blockIdx.x * WARPS + warp;
    const u32 row0 = blockIdx.y * u32(MAX_M);
    if (row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < u32(MAX_M)) ? (args.rows - row0) : u32(MAX_M);
    const bool valid = (out_row < args.out_dim);

    if (tid < args.num_streams && tid < 16u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + tid)));
        s_ret[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + tid)));
    }

    const u32 num_blocks = args.in_dim >> 5u;
    float acc[MAX_M];
    nc_mxfp8_dot<MAX_M>(
        valid ? (w_fp8 + u64(out_row) * u64(args.in_dim)) : w_fp8,
        valid ? (w_scale + u64(out_row) * u64(num_blocks)) : w_scale,
        x + u64(row0) * u64(args.in_dim),
        args.in_dim, nr, valid, acc
    );

    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (u32(m) < nr) s_out[m][warp] = acc[m];
        }
    }
    __syncthreads();

    if (tid < nr * WARPS) {
        const u32 r = tid / WARPS;
        const u32 o = tid % WARPS;
        const u32 col = blockIdx.x * WARPS + o;
        if (col < args.out_dim) {
            float upd = s_out[r][o];
            if (args.has_extra != 0u) {
                upd += __ldg(extra + u64(row0 + r) * u64(args.out_dim) + col);
            }
            const u64 row_base = u64(row0 + r) * u64(args.num_streams) * u64(args.out_dim) + col;
            for (u32 s = 0u; s < args.num_streams; ++s) {
                const float ws = (s < 16u) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s))));
                const float rs = (s < 16u) ? s_ret[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s))));
                const u64 idx = row_base + u64(s) * u64(args.out_dim);
                streams[idx] = fmaf(ws, upd, streams[idx] * rs);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_linear_mxfp8_wide_write(
    nc_args_linear_wide_write args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale,
    float* __restrict__ streams, const float* __restrict__ extra,
    const u16* __restrict__ write_logit, const u16* __restrict__ retention_logit
) {
    nc_linear_mxfp8_wide_write_impl<4, 8u>(args, x, w_fp8, w_scale, streams, extra, write_logit, retention_logit);
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_linear_mxfp8_wide_write_b16(
    nc_args_linear_wide_write args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale,
    float* __restrict__ streams, const float* __restrict__ extra,
    const u16* __restrict__ write_logit, const u16* __restrict__ retention_logit
) {
    __shared__ nc_tc_gemv_smem smem;
    __shared__ float s_ws[16];
    __shared__ float s_ret[16];

    const u32 tid = threadIdx.x;
    const u32 n_base = blockIdx.x * 32u;
    const u32 row0 = blockIdx.y * 16u;
    if (n_base >= args.out_dim || row0 >= args.rows) return;
    const u32 nr = (args.rows - row0 < 16u) ? (args.rows - row0) : 16u;

    if (tid < args.num_streams && tid < 16u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + tid)));
        s_ret[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + tid)));
    }

    float d0, d1, d2, d3;
    nc_tc_mxfp8_b16_dot(
        smem, x + u64(row0) * u64(args.in_dim), w_fp8, w_scale,
        nr, args.out_dim, args.in_dim, n_base, d0, d1, d2, d3
    );

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 r0 = g;
    const u32 r1 = g + 8u;

    auto write_elem = [&](u32 r_loc, u32 c, float upd) {
        if (r_loc >= nr || c >= args.out_dim) return;
        const u32 r_abs = row0 + r_loc;
        if (args.has_extra != 0u) {
            upd += __ldg(extra + u64(r_abs) * u64(args.out_dim) + c);
        }
        const u64 row_base = u64(r_abs) * u64(args.num_streams) * u64(args.out_dim) + c;
        for (u32 s = 0u; s < args.num_streams; ++s) {
            const float ws = (s < 16u) ? s_ws[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s))));
            const float rs = (s < 16u) ? s_ret[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s))));
            const u64 idx = row_base + u64(s) * u64(args.out_dim);
            streams[idx] = fmaf(ws, upd, streams[idx] * rs);
        }
    };
    write_elem(r0, col, d0);
    write_elem(r0, col + 1u, d1);
    write_elem(r1, col, d2);
    write_elem(r1, col + 1u, d3);
}

// ---- Phase 2: PCA-256 Draft Head & FP64 Optimal Block Verification ---------

#define NC_PCA_MAX_K 4096u
#define NC_PV_TILES 64u

struct nc_args_pca_pack_u {
    u32 row0;
    u32 nr;
    u32 rank;
    u32 num_tiles;
    u32 strided_tiles;
};
static_assert(sizeof(nc_args_pca_pack_u) == 20, "nc_args_pca_pack_u layout");

// Computes column-wise FP32 mean `out_mean[c] = (1/V) * sum_r w_bf16[r, c]` over BF16 `[V, D]`.
// Grid: (D, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_bf16_col_mean(
    u32 vocab,
    u32 dim,
    const u16* __restrict__ w_bf16,
    float* __restrict__ out_mean
) {
    const u32 col = blockIdx.x;
    if (col >= dim) return;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    double acc = 0.0;
    for (u32 r = tid; r < vocab; r += 256u) {
        acc += double(nc_bf16_to_f32(w_bf16[u64(r) * u64(dim) + col]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ double s_sum[8];
    if (lane == 0u) s_sum[warp] = acc;
    __syncthreads();
    if (tid == 0u) {
        double tot = 0.0;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) tot += s_sum[w];
        out_mean[col] = float(tot / double(vocab));
    }
}

// Quantizes FP32 `(src_u[r, tid] - mu_proj[tid])` per-row to FP8 E4M3 + FP32 scale, writing into
// strided-tile layout (`dst_row = (orig_v % num_tiles) * 1024 + (orig_v / num_tiles)`)
// when `strided_tiles != 0`. Grid: (nr, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pca_pack_u_fp8(
    nc_args_pca_pack_u args,
    const float* __restrict__ src_u,
    const float* __restrict__ mu_proj,
    u8* __restrict__ dst_fp8,
    float* __restrict__ dst_scale
) {
    const u32 r = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (r >= args.nr || tid >= args.rank) return;

    const float v = src_u[u64(r) * u64(args.rank) + tid] - mu_proj[tid];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float s_max[8];
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    if (lane == 0u) s_max[warp] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = s_max[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) m = fmaxf(m, s_max[w]);
        s_max[0] = fmaxf(m * (1.0f / 448.0f), 1e-12f);
    }
    __syncthreads();
    const float scale = s_max[0];
    const u32 orig_v = args.row0 + r;
    const u32 dst_row = (args.strided_tiles != 0u)
        ? ((orig_v % args.num_tiles) * 1024u + (orig_v / args.num_tiles))
        : orig_v;
    const float qf = fminf(fmaxf(v / scale, -448.0f), 448.0f);
    dst_fp8[u64(dst_row) * u64(args.rank) + tid] = nc_f32_to_e4m3(qf);
    if (tid == 0u) {
        dst_scale[dst_row] = scale;
    }
}

struct nc_args_gather_u32 {
    u32 count;
    u32 stride;
    u32 offset;
};
static_assert(sizeof(nc_args_gather_u32) == 12, "nc_args_gather_u32 layout");

// Gathers `dst[i] = src[i * stride + offset]` for GPU-chained MTP step inputs.
// Grid: (count.div_ceil(32), 1, 1), Block: (32, 1, 1).
extern "C" __global__ void __launch_bounds__(32) kernel_nemochonk_gather_strided_u32(
    nc_args_gather_u32 args,
    const u32* __restrict__ src,
    u32* __restrict__ dst
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        dst[i] = src[u64(i) * u64(args.stride) + args.offset];
    }
}

// Open-interval FP64 uniform in (0, 1) via Philox-4x32-10 (exact 52-bit resolution).
__device__ __forceinline__ double nc_philox_u64(
    u64 key, u64 step, u32 lane, u32 row_pos, u32 purpose, u32 vocab_id
) {
    u32 k0 = u32(key);
    u32 k1 = u32(key >> 32u);
    u32 c0 = u32(step);
    u32 c1 = u32(step >> 32u);
    u32 c2 = ((lane & 0xFFFFu) << 16u) | ((row_pos & 0xFFu) << 8u) | (purpose & 0xFFu);
    u32 c3 = vocab_id;

    const u32 M0 = 0xD2511F53u;
    const u32 M1 = 0xCD9E8D57u;
    const u32 W0 = 0x9E3779B9u;
    const u32 W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const u32 hi0 = __umulhi(M0, c0);
        const u32 lo0 = M0 * c0;
        const u32 hi1 = __umulhi(M1, c2);
        const u32 lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }

    const u64 bits52 = (u64(c0) << 20u) | u64(c1 >> 12u);
    return (double(bits52) + 0.5) * 2.220446049250313080847263336181640625e-16;
}

__device__ __forceinline__ double nc_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void nc_warp_min_key_f64(double& key, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double ok = __shfl_xor_sync(0xFFFFFFFFu, key, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (ok < key || (ok == key && oi < id)) {
            key = ok;
            id = oi;
        }
    }
}

__device__ __forceinline__ void nc_warp_max_f32_idx(float& val, int32_t& id) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id = oi;
        }
    }
}

struct nc_args_pca_project {
    u32 batch;
    u32 rank;
    u32 dim;
};
static_assert(sizeof(nc_args_pca_project) == 12, "nc_args_pca_project layout");

// Stage 1: h_proj[b, r] = dot(h_f32[b, 0..dim], V_r_bf16[r, 0..dim]) for batch <= 4.
// Grid: (rank.div_ceil(4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_pca_project_h(
    nc_args_pca_project args,
    const float* __restrict__ h_batch,
    const u16* __restrict__ v_r,
    float* __restrict__ h_proj
) {
    const u32 r = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const u32 lane = threadIdx.x & 31u;
    if (r >= args.rank) return;

    const uint4* vr_u4 = reinterpret_cast<const uint4*>(v_r + u64(r) * u64(args.dim));
    const u32 d_vec = args.dim >> 3u;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 dv = lane; dv < d_vec; dv += 32u) {
        const uint4 v4 = nc_ld_cs_u4(vr_u4 + dv);
        const float v0 = nc_bf16_to_f32(u16(v4.x & 0xFFFFu));
        const float v1 = nc_bf16_to_f32(u16(v4.x >> 16u));
        const float v2 = nc_bf16_to_f32(u16(v4.y & 0xFFFFu));
        const float v3 = nc_bf16_to_f32(u16(v4.y >> 16u));
        const float v4f = nc_bf16_to_f32(u16(v4.z & 0xFFFFu));
        const float v5 = nc_bf16_to_f32(u16(v4.z >> 16u));
        const float v6 = nc_bf16_to_f32(u16(v4.w & 0xFFFFu));
        const float v7 = nc_bf16_to_f32(u16(v4.w >> 16u));
        const u64 col = u64(dv) << 3u;
        #pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            if (b < args.batch) {
                const float4* hp = reinterpret_cast<const float4*>(h_batch + u64(b) * u64(args.dim) + col);
                const float4 h0 = nc_ld_ca_f4(hp);
                const float4 h1 = nc_ld_ca_f4(hp + 1);
                float s = acc[b];
                s = fmaf(v0, h0.x, s); s = fmaf(v1, h0.y, s);
                s = fmaf(v2, h0.z, s); s = fmaf(v3, h0.w, s);
                s = fmaf(v4f, h1.x, s); s = fmaf(v5, h1.y, s);
                s = fmaf(v6, h1.z, s); s = fmaf(v7, h1.w, s);
                acc[b] = s;
            }
        }
    }
    #pragma unroll
    for (u32 b = 0u; b < 8u; ++b) {
        if (b < args.batch) {
            const float sum = nc_warp_sum(acc[b]);
            if (lane == 0u) h_proj[u64(b) * u64(args.rank) + r] = sum;
        }
    }
}

struct nc_args_pca_shortlist {
    u32 vocab_size;
    u32 num_tiles;
    u32 strided_tiles;
};
static_assert(sizeof(nc_args_pca_shortlist) == 12, "nc_args_pca_shortlist layout");

// Stage 2: Fused Multi-Lane Rank-256 PCA Shortlist (16 threads/row = 256B coalesced, top-8/tile).
// Uses XOR-swizzled `s_x` to avoid bank conflicts and supports cross-group L2 sharing (`xgroup`).
template<int B_D>
__device__ __forceinline__ void nc_pca_shortlist_r256_tile(
    nc_args_pca_shortlist args,
    const u32 tile,
    const u32 lane_base,
    const float* __restrict__ h_proj,
    const u8* __restrict__ u_r_fp8,
    const float* __restrict__ u_r_scale,
    u32* __restrict__ shortlist_ids
) {
    constexpr int TILE_ROWS = 1024;
    constexpr int RANK = 256;
    constexpr int TOP_PER_TILE = 8;
    constexpr int MERGE_N = 8 * TOP_PER_TILE; // 64
    constexpr int MERGE_PER_LANE = MERGE_N / 32; // 2

    if (tile >= args.num_tiles) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float   s_x[B_D][RANK];
    __shared__ float   s_scores[B_D][TILE_ROWS];
    __shared__ float   s_cval[B_D][MERGE_N];
    __shared__ int32_t s_cid[B_D][MERGE_N];

    for (u32 idx = tid; idx < u32(B_D * RANK); idx += 256u) {
        const u32 b = idx / u32(RANK);
        const u32 r = idx - b * u32(RANK);
        s_x[b][r ^ (r >> 4u)] = h_proj[u64(lane_base + b) * u64(RANK) + r];
    }
    __syncthreads();

    const u32 sub_row = tid >> 4u; // 0..15
    const u32 sub_col = tid & 15u; // 0..15
    const u32 col_base = sub_col << 4u;

    for (u32 it = 0u; it < 64u; ++it) {
        const u32 row = (it << 4u) + sub_row;
        const u64 g_row = u64(tile) * u64(TILE_ROWS) + row;
        if (g_row < u64(args.vocab_size)) {
            const uint4 u4 = nc_ld_cs_u4(
                reinterpret_cast<const uint4*>(u_r_fp8 + g_row * u64(RANK) + col_base)
            );
            float acc[B_D];
            #pragma unroll
            for (int b = 0; b < B_D; ++b) acc[b] = 0.0f;

            auto accum_u32 = [&](u32 word, u32 c) {
                const float2 uf0 = nc_e4m3x2_to_f2(u16(word & 0xFFFFu));
                const float2 uf1 = nc_e4m3x2_to_f2(u16(word >> 16u));
                const u32 sw = c >> 4u;
                #pragma unroll
                for (int b = 0; b < B_D; ++b) {
                    acc[b] = fmaf(uf0.x, s_x[b][(c     ) ^ sw], acc[b]);
                    acc[b] = fmaf(uf0.y, s_x[b][(c + 1u) ^ sw], acc[b]);
                    acc[b] = fmaf(uf1.x, s_x[b][(c + 2u) ^ sw], acc[b]);
                    acc[b] = fmaf(uf1.y, s_x[b][(c + 3u) ^ sw], acc[b]);
                }
            };
            accum_u32(u4.x, col_base +  0u);
            accum_u32(u4.y, col_base +  4u);
            accum_u32(u4.z, col_base +  8u);
            accum_u32(u4.w, col_base + 12u);

            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 8);
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 4);
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 2);
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 1);
            }
            if (sub_col == 0u) {
                const float sc = u_r_scale[g_row];
                #pragma unroll
                for (int b = 0; b < B_D; ++b) {
                    s_scores[b][row] = acc[b] * sc;
                }
            }
        } else if (sub_col == 0u) {
            #pragma unroll
            for (int b = 0; b < B_D; ++b) {
                s_scores[b][row] = -3.402823466e+38f;
            }
        }
    }
    __syncthreads();

    const int32_t w_row_base = int32_t(warp * 128u + lane);
    for (int b = 0; b < B_D; ++b) {
        float sv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sv[j] = s_scores[b][w_row_base + j * 32];
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = sv[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sv[j] > bv) { bv = sv[j]; bj = j; }
            }
            const int32_t bid = w_row_base + bj * 32;
            float wv = bv;
            int32_t wid = bid;
            nc_warp_max_f32_idx(wv, wid);
            if (lane == 0u) {
                s_cval[b][warp * TOP_PER_TILE + k] = wv;
                s_cid[b][warp * TOP_PER_TILE + k] = wid;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j == bj) sv[j] = -3.402823466e+38f;
                }
            }
        }
    }
    __syncthreads();

    if (warp < u32(B_D)) {
        const u32 b = warp;
        float mv[MERGE_PER_LANE];
        int32_t mid[MERGE_PER_LANE];
        #pragma unroll
        for (int j = 0; j < MERGE_PER_LANE; ++j) {
            const u32 idx = lane + u32(j) * 32u;
            mv[j] = s_cval[b][idx];
            mid[j] = s_cid[b][idx];
        }
        const u32 k_short = args.num_tiles * u32(TOP_PER_TILE);
        u32* dst = shortlist_ids + u64(lane_base + b) * u64(k_short) + u64(tile) * u64(TOP_PER_TILE);
        for (int k = 0; k < TOP_PER_TILE; ++k) {
            float bv = mv[0];
            int32_t bid = mid[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < MERGE_PER_LANE; ++j) {
                if (mv[j] > bv || (mv[j] == bv && mid[j] < bid)) {
                    bv = mv[j]; bid = mid[j]; bj = j;
                }
            }
            float wv = bv;
            int32_t wid = bid;
            nc_warp_max_f32_idx(wv, wid);
            if (lane == 0u) {
                const u32 orig_v = (args.strided_tiles != 0u)
                    ? (u32(wid) * args.num_tiles + tile)
                    : (tile * u32(TILE_ROWS) + u32(wid));
                dst[k] = (orig_v < args.vocab_size) ? orig_v : 0u;
            }
            if (bid == wid) {
                #pragma unroll
                for (int j = 0; j < MERGE_PER_LANE; ++j) {
                    if (j == bj) mv[j] = -3.402823466e+38f;
                }
            }
        }
    }
}

#define NC_PCA_SHORTLIST_R256(NAME, BD) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
    nc_args_pca_shortlist args, const float* __restrict__ h_proj, \
    const u8* __restrict__ u_r_fp8, const float* __restrict__ u_r_scale, \
    u32* __restrict__ shortlist_ids) { \
    nc_pca_shortlist_r256_tile<BD>(args, blockIdx.x, 0u, h_proj, u_r_fp8, u_r_scale, shortlist_ids); \
}
NC_PCA_SHORTLIST_R256(kernel_nemochonk_pca_shortlist_r256_b1, 1)
NC_PCA_SHORTLIST_R256(kernel_nemochonk_pca_shortlist_r256_b2, 2)
NC_PCA_SHORTLIST_R256(kernel_nemochonk_pca_shortlist_r256_b3, 3)
NC_PCA_SHORTLIST_R256(kernel_nemochonk_pca_shortlist_r256_b4, 4)
#undef NC_PCA_SHORTLIST_R256

// Cross-group L2-localized shortlist for B=5..8: grid=(2, num_tiles, 1).
// Both CTAs for the same vocab tile `blockIdx.y` launch adjacently so the 260 KiB
// `u_r_fp8` tile hits L2 across both groups (halving DRAM reads vs two sequential launches).
#define NC_PCA_SHORTLIST_R256_XGROUP(NAME, BD1) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
    nc_args_pca_shortlist args, const float* __restrict__ h_proj, \
    const u8* __restrict__ u_r_fp8, const float* __restrict__ u_r_scale, \
    u32* __restrict__ shortlist_ids) { \
    if (blockIdx.x == 0u) { \
        nc_pca_shortlist_r256_tile<4>(args, blockIdx.y, 0u, h_proj, u_r_fp8, u_r_scale, shortlist_ids); \
    } else { \
        nc_pca_shortlist_r256_tile<BD1>(args, blockIdx.y, 4u, h_proj, u_r_fp8, u_r_scale, shortlist_ids); \
    } \
}
NC_PCA_SHORTLIST_R256_XGROUP(kernel_nemochonk_pca_shortlist_r256_xgroup_b5, 1)
NC_PCA_SHORTLIST_R256_XGROUP(kernel_nemochonk_pca_shortlist_r256_xgroup_b6, 2)
NC_PCA_SHORTLIST_R256_XGROUP(kernel_nemochonk_pca_shortlist_r256_xgroup_b7, 3)
NC_PCA_SHORTLIST_R256_XGROUP(kernel_nemochonk_pca_shortlist_r256_xgroup_b8, 4)
#undef NC_PCA_SHORTLIST_R256_XGROUP

struct nc_args_pca_rerank {
    u32 k_short;
    u32 dim;
    u32 has_suppressed;
};
static_assert(sizeof(nc_args_pca_rerank) == 12, "nc_args_pca_rerank layout");

// Stage 3a: Coalesced Exact MXFP8 LM-head rerank over `k_short` candidates.
// Grid: (k_short.div_ceil(8), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pca_rerank_mxfp8(
    nc_args_pca_rerank args,
    const float* __restrict__ h_batch,
    const u8* __restrict__ lm_fp8,
    const u8* __restrict__ lm_scale,
    const u32* __restrict__ suppressed_mask,
    const u32* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_logits
) {
    __shared__ float s_h[3072];
    const u32 b = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 idx = blockIdx.x * 8u + warp;

    const float* h_src = h_batch + u64(b) * u64(args.dim);
    const bool use_smem = (args.dim <= 3072u);
    if (use_smem) {
        const u32 d4 = args.dim >> 2u;
        const float4* h_f4 = reinterpret_cast<const float4*>(h_src);
        float4* sh_f4 = reinterpret_cast<float4*>(s_h);
        for (u32 i = tid; i < d4; i += 256u) {
            sh_f4[i] = h_f4[i];
        }
        __syncthreads();
    }
    if (idx >= args.k_short) return;

    const u32 v = shortlist_ids[u64(b) * u64(args.k_short) + idx];
    if (args.has_suppressed != 0u && ((suppressed_mask[v >> 5u] >> (v & 31u)) & 1u) != 0u) {
        if (lane == 0u) shortlist_logits[u64(b) * u64(args.k_short) + idx] = -INFINITY;
        return;
    }

    const u32 num_blks = args.dim >> 5u;
    const u8* w_row = lm_fp8 + u64(v) * u64(args.dim);
    const u8* s_row = lm_scale + u64(v) * u64(num_blks);
    const float* h_ptr = use_smem ? s_h : h_src;

    const u32 sub_blk = lane >> 2u;
    const u32 col_in_tile = lane << 3u;
    const u32 tiles = args.dim >> 8u;
    float acc = 0.0f;

    for (u32 t = 0u; t < tiles; ++t) {
        const u32 col = (t << 8u) + col_in_tile;
        const float sc = nc_mxfp8_scale_to_f32(nc_ld_cs_u8(s_row + (t << 3u) + sub_blk));
        const uint2 wv = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w_row + col));
        const float2 f0 = nc_e4m3x2_to_f2(u16(wv.x & 0xFFFFu));
        const float2 f1 = nc_e4m3x2_to_f2(u16(wv.x >> 16u));
        const float2 f2 = nc_e4m3x2_to_f2(u16(wv.y & 0xFFFFu));
        const float2 f3 = nc_e4m3x2_to_f2(u16(wv.y >> 16u));
        const float4* hp = reinterpret_cast<const float4*>(h_ptr + col);
        const float4 h0 = hp[0];
        const float4 h1 = hp[1];
        float blk = 0.0f;
        blk = fmaf(f0.x, h0.x, blk); blk = fmaf(f0.y, h0.y, blk);
        blk = fmaf(f1.x, h0.z, blk); blk = fmaf(f1.y, h0.w, blk);
        blk = fmaf(f2.x, h1.x, blk); blk = fmaf(f2.y, h1.y, blk);
        blk = fmaf(f3.x, h1.z, blk); blk = fmaf(f3.y, h1.w, blk);
        acc = fmaf(blk, sc, acc);
    }
    const u32 rem_start = tiles << 8u;
    if (rem_start < args.dim) {
        const u32 col = rem_start + col_in_tile;
        if (col < args.dim) {
            const float sc = nc_mxfp8_scale_to_f32(nc_ld_cs_u8(s_row + (col >> 5u)));
            const uint2 wv = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w_row + col));
            const float2 f0 = nc_e4m3x2_to_f2(u16(wv.x & 0xFFFFu));
            const float2 f1 = nc_e4m3x2_to_f2(u16(wv.x >> 16u));
            const float2 f2 = nc_e4m3x2_to_f2(u16(wv.y & 0xFFFFu));
            const float2 f3 = nc_e4m3x2_to_f2(u16(wv.y >> 16u));
            const float4* hp = reinterpret_cast<const float4*>(h_ptr + col);
            const float4 h0 = hp[0];
            const float4 h1 = hp[1];
            float blk = 0.0f;
            blk = fmaf(f0.x, h0.x, blk); blk = fmaf(f0.y, h0.y, blk);
            blk = fmaf(f1.x, h0.z, blk); blk = fmaf(f1.y, h0.w, blk);
            blk = fmaf(f2.x, h1.x, blk); blk = fmaf(f2.y, h1.y, blk);
            blk = fmaf(f3.x, h1.z, blk); blk = fmaf(f3.y, h1.w, blk);
            acc = fmaf(blk, sc, acc);
        }
    }
    const float sum = nc_warp_sum(acc);
    if (lane == 0u) shortlist_logits[u64(b) * u64(args.k_short) + idx] = sum;
}

// Stage 3b: BF16 LM-head rerank fallback when MXFP8 LM head is unavailable.
// Grid: (k_short.div_ceil(8), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pca_rerank_bf16(
    nc_args_pca_rerank args,
    const float* __restrict__ h_batch,
    const u16* __restrict__ lm_bf16,
    const u32* __restrict__ suppressed_mask,
    const u32* __restrict__ shortlist_ids,
    float* __restrict__ shortlist_logits
) {
    __shared__ float s_h[3072];
    const u32 b = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 idx = blockIdx.x * 8u + warp;

    const float* h_src = h_batch + u64(b) * u64(args.dim);
    const bool use_smem = (args.dim <= 3072u);
    if (use_smem) {
        const u32 d4 = args.dim >> 2u;
        const float4* h_f4 = reinterpret_cast<const float4*>(h_src);
        float4* sh_f4 = reinterpret_cast<float4*>(s_h);
        for (u32 i = tid; i < d4; i += 256u) {
            sh_f4[i] = h_f4[i];
        }
        __syncthreads();
    }
    if (idx >= args.k_short) return;

    const u32 v = shortlist_ids[u64(b) * u64(args.k_short) + idx];
    if (args.has_suppressed != 0u && ((suppressed_mask[v >> 5u] >> (v & 31u)) & 1u) != 0u) {
        if (lane == 0u) shortlist_logits[u64(b) * u64(args.k_short) + idx] = -INFINITY;
        return;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(lm_bf16 + u64(v) * u64(args.dim));
    const float* h_ptr = use_smem ? s_h : h_src;
    const u32 d_vec = args.dim >> 3u;
    float acc = 0.0f;
    for (u32 dv = lane; dv < d_vec; dv += 32u) {
        const uint4 wv = nc_ld_cs_u4(w_u4 + dv);
        const float4* hp = reinterpret_cast<const float4*>(h_ptr + (dv << 3u));
        const float4 h0 = hp[0];
        const float4 h1 = hp[1];
        acc = fmaf(nc_bf16_to_f32(u16(wv.x & 0xFFFFu)), h0.x, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.x >> 16u)),    h0.y, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.y & 0xFFFFu)), h0.z, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.y >> 16u)),    h0.w, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.z & 0xFFFFu)), h1.x, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.z >> 16u)),    h1.y, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.w & 0xFFFFu)), h1.z, acc);
        acc = fmaf(nc_bf16_to_f32(u16(wv.w >> 16u)),    h1.w, acc);
    }
    const float sum = nc_warp_sum(acc);
    if (lane == 0u) shortlist_logits[u64(b) * u64(args.k_short) + idx] = sum;
}

struct nc_draft_lane_desc {
    u64 rng_key;
    u64 rng_step;
    float temperature;
    float min_p;
    int32_t prop_slot;
    u32 out_win_idx;
    u32 logical_lane;
    u32 draft_depth;
    u32 greedy;
    u32 _pad;
};
static_assert(sizeof(nc_draft_lane_desc) == 48, "nc_draft_lane_desc layout");

struct nc_args_pca_finalize {
    u32 k_short;
    u32 bitset_u32;
    u32 emit_stats;
    u32 _pad;
};
static_assert(sizeof(nc_args_pca_finalize) == 16, "nc_args_pca_finalize layout");

// Stage 4: Finalize sparse FP64 draft proposal + in-kernel bitset clear/set + Philox sample.
// Optionally emits pre-sample distribution statistics `(entropy, p_max)` to `out_stats[b*2..b*2+2]`.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pca_finalize_sparse_draft(
    nc_args_pca_finalize args,
    const u32* __restrict__ shortlist_ids,
    const float* __restrict__ shortlist_logits,
    const nc_draft_lane_desc* __restrict__ descs,
    u32* __restrict__ arena_ids,
    double* __restrict__ arena_probs,
    u32* __restrict__ arena_counts,
    double* __restrict__ arena_sampled_q,
    u32* __restrict__ arena_bitsets,
    u32* __restrict__ d_verify_window,
    float* __restrict__ out_stats
) {
    const u32 b = blockIdx.x;
    const nc_draft_lane_desc d = descs[b];
    const u32* ids = shortlist_ids + u64(b) * u64(args.k_short);
    const float* lgt = shortlist_logits + u64(b) * u64(args.k_short);

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float   s_fval[8];
    __shared__ int32_t s_fidx[8];
    __shared__ double  s_dval[8];
    __shared__ int32_t s_didx[8];
    __shared__ double  s_bp[8];
    __shared__ float   s_ent[8];
    __shared__ float   s_pmax[8];
    __shared__ double  s_inv_z;
    __shared__ u32     s_cnt;

    // 1. Max logit & argmax
    float mv = -INFINITY;
    int32_t mi = 0;
    for (u32 i = tid; i < args.k_short; i += 256u) {
        const float lv = lgt[i];
        const int32_t id = int32_t(ids[i]);
        if (isfinite(lv) && (lv > mv || (lv == mv && id < mi))) {
            mv = lv;
            mi = id;
        }
    }
    nc_warp_max_f32_idx(mv, mi);
    if (lane == 0u) { s_fval[warp] = mv; s_fidx[warp] = mi; }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_fval[0]; int32_t bi = s_fidx[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_fval[w] > bv || (s_fval[w] == bv && s_fidx[w] < bi)) {
                bv = s_fval[w]; bi = s_fidx[w];
            }
        }
        s_fval[0] = bv; s_fidx[0] = bi;
        s_cnt = 0u;
    }
    __syncthreads();
    const float gmax = s_fval[0];
    const int32_t argmax_id = s_fidx[0];

    if (d.greedy != 0u || d.temperature <= 1e-6f || d.prop_slot < 0) {
        if (tid == 0u) {
            d_verify_window[d.out_win_idx] = u32(argmax_id);
            if (args.emit_stats != 0u) {
                out_stats[u64(b) * 2u + 0u] = 0.0f;
                out_stats[u64(b) * 2u + 1u] = 1.0f;
            }
        }
        return;
    }

    // Clear this proposal slot's bitset in-kernel (avoids separate cudaMemsetAsync!).
    u32* bs = arena_bitsets + u64(d.prop_slot) * u64(args.bitset_u32);
    for (u32 i = tid; i < args.bitset_u32; i += 256u) {
        bs[i] = 0u;
    }
    __syncthreads();

    const double inv_T = 1.0 / double(d.temperature);
    const double cutoff = (d.min_p > 0.0f)
        ? (double(gmax) + double(d.temperature) * log(double(d.min_p)))
        : -1e300;

    u32* out_ids = arena_ids + u64(d.prop_slot) * u64(NC_PCA_MAX_K);
    double* out_probs = arena_probs + u64(d.prop_slot) * u64(NC_PCA_MAX_K);

    double local_z = 0.0;
    for (u32 i = tid; i < args.k_short; i += 256u) {
        const float lvf = lgt[i];
        const double lv = double(lvf);
        if (isfinite(lvf) && lv >= cutoff) {
            const u32 pos = atomicAdd(&s_cnt, 1u);
            if (pos < NC_PCA_MAX_K) {
                const u32 vid = ids[i];
                const double w = exp((lv - double(gmax)) * inv_T);
                out_ids[pos] = vid;
                out_probs[pos] = w;
                local_z += w;
                atomicOr(&bs[vid >> 5u], 1u << (vid & 31u));
            }
        }
    }
    const double wz = nc_warp_sum_f64(local_z);
    if (lane == 0u) s_dval[warp] = wz;
    __syncthreads();
    if (tid == 0u) {
        double tot = 0.0;
        for (u32 w = 0u; w < 8u; ++w) tot += s_dval[w];
        s_inv_z = (tot > 0.0) ? (1.0 / tot) : 0.0;
        const u32 cnt = (s_cnt < NC_PCA_MAX_K) ? s_cnt : NC_PCA_MAX_K;
        arena_counts[d.prop_slot] = cnt;
    }
    __syncthreads();

    const double inv_z = s_inv_z;
    const u32 cnt = (s_cnt < NC_PCA_MAX_K) ? s_cnt : NC_PCA_MAX_K;
    __syncthreads();

    double best_key = 1e300;
    int32_t best_id = argmax_id;
    double best_p = 1.0;
    float local_ent = 0.0f;
    float local_pmax = 0.0f;

    for (u32 m = tid; m < cnt; m += 256u) {
        const double p = out_probs[m] * inv_z;
        out_probs[m] = p;
        if (p > 0.0) {
            const u32 vid = out_ids[m];
            if (args.emit_stats != 0u) {
                const float pf = float(p);
                local_ent -= pf * __logf(fmaxf(pf, 1e-30f));
                if (pf > local_pmax) local_pmax = pf;
            }
            const double u = nc_philox_u64(
                d.rng_key, d.rng_step, d.logical_lane, d.draft_depth, 1u, vid
            );
            const double key = -log(u) / p;
            if (key < best_key || (key == best_key && int32_t(vid) < best_id)) {
                best_key = key;
                best_id = int32_t(vid);
                best_p = p;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double ok = __shfl_xor_sync(0xFFFFFFFFu, best_key, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        const double op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
        if (ok < best_key || (ok == best_key && oi < best_id)) {
            best_key = ok; best_id = oi; best_p = op;
        }
        if (args.emit_stats != 0u) {
            local_ent += __shfl_xor_sync(0xFFFFFFFFu, local_ent, off);
            local_pmax = fmaxf(local_pmax, __shfl_xor_sync(0xFFFFFFFFu, local_pmax, off));
        }
    }
    if (lane == 0u) {
        s_dval[warp] = best_key;
        s_didx[warp] = best_id;
        s_bp[warp] = best_p;
        if (args.emit_stats != 0u) {
            s_ent[warp] = local_ent;
            s_pmax[warp] = local_pmax;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        double fk = s_dval[0]; int32_t fi = s_didx[0]; double fp = s_bp[0];
        float ent_tot = s_ent[0];
        float pmax_tot = s_pmax[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_dval[w] < fk || (s_dval[w] == fk && s_didx[w] < fi)) {
                fk = s_dval[w]; fi = s_didx[w]; fp = s_bp[w];
            }
            if (args.emit_stats != 0u) {
                ent_tot += s_ent[w];
                if (s_pmax[w] > pmax_tot) pmax_tot = s_pmax[w];
            }
        }
        d_verify_window[d.out_win_idx] = u32(fi);
        arena_sampled_q[d.prop_slot] = fp;
        if (args.emit_stats != 0u) {
            out_stats[u64(b) * 2u + 0u] = ent_tot;
            out_stats[u64(b) * 2u + 1u] = pmax_tot;
        }
    }
}

struct nc_args_gather_rows_ptrs {
    u32 n_rows;
    u32 dim;
};
static_assert(sizeof(nc_args_gather_rows_ptrs) == 8, "nc_args_gather_rows_ptrs layout");

// Gathers `dst[b, 0..dim] = ptrs[b][0..dim]` for session-agnostic batched MTP CUDA graphs.
// Grid: (n_rows, dim.div_ceil(256), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gather_rows_f32_ptrs(
    nc_args_gather_rows_ptrs args,
    const u64* __restrict__ src_ptrs,
    float* __restrict__ dst
) {
    const u32 b = blockIdx.x;
    const u32 col = blockIdx.y * 256u + threadIdx.x;
    if (b >= args.n_rows || col >= args.dim) return;
    const float* src = reinterpret_cast<const float*>(src_ptrs[b]);
    dst[u64(b) * u64(args.dim) + col] = src[col];
}

struct nc_pv_row_desc {
    u64 rng_key;
    u64 rng_step;
    float temperature;
    float min_p;
    u32 lane_idx;
    u32 row_pos;
    u32 prop_mode; // 0=terminal/standalone, 1=Dirac, 2=Sparse PCA arena
    int32_t prop_slot;
    u32 draft_win_idx;
    u32 greedy;
};
static_assert(sizeof(nc_pv_row_desc) == 48, "nc_pv_row_desc layout");

struct nc_pv_lane_desc {
    u64 rng_key;
    u64 rng_step;
    float temperature;
    float min_p;
    u32 row0;
    u32 win_base;
    u32 k;
    u32 prop_mode;
    u32 prop_base;
    u32 greedy;
};
static_assert(sizeof(nc_pv_lane_desc) == 48, "nc_pv_lane_desc layout");

struct nc_args_pack_var_tokens {
    u32 n_lanes;
    u32 _pad;
};
static_assert(sizeof(nc_args_pack_var_tokens) == 8, "nc_args_pack_var_tokens layout");

// Packs variable-length per-lane verify windows into contiguous `dst_tokens[0..total_rows]`
// using `ldescs[b].row0`, `ldescs[b].win_base`, and `ldescs[b].k`.
// Grid: (1, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_pack_var_tokens(
    nc_args_pack_var_tokens args,
    const nc_pv_lane_desc* __restrict__ ldescs,
    const u32* __restrict__ verify_window,
    u32* __restrict__ dst_tokens
) {
    const u32 tid = threadIdx.x;
    for (u32 b = 0u; b < args.n_lanes; ++b) {
        const nc_pv_lane_desc ld = ldescs[b];
        const u32 len = ld.k + 1u;
        if (tid < len) {
            dst_tokens[ld.row0 + tid] = verify_window[ld.win_base + tid];
        }
    }
}

struct nc_args_pack_pv_readback {
    u32 n_lanes;
    u32 total_rows;
};
static_assert(sizeof(nc_args_pack_pv_readback) == 8, "nc_args_pack_pv_readback layout");

// Packs `out_accepted[n_lanes]`, `out_next_tok[n_lanes]`, and `tokens[total_rows]` into one
// contiguous u32 buffer for a single-sync D2H readback.
// Grid: (1, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_pack_pv_readback(
    nc_args_pack_pv_readback args,
    const u32* __restrict__ out_accepted,
    const u32* __restrict__ out_next_tok,
    const u32* __restrict__ tokens,
    u32* __restrict__ packed_out
) {
    const u32 tid = threadIdx.x;
    const u32 b = args.n_lanes;
    if (tid < b) {
        packed_out[tid] = out_accepted[tid];
        packed_out[b + tid] = out_next_tok[tid];
    }
    for (u32 i = tid; i < args.total_rows; i += 128u) {
        packed_out[2u * b + i] = tokens[i];
    }
}

struct nc_args_pv {
    u32 vocab_size;
    u32 bitset_u32;
    u32 use_block_verify;
    u32 _pad;
};
static_assert(sizeof(nc_args_pv) == 16, "nc_args_pv layout");

// Parallel Block Verify Kernel 1: Parallel Tile Max & Argmax (grid(64, R), block(256)).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pv_k1_tile_max(
    nc_args_pv args,
    const float* __restrict__ logits_f32,
    float* __restrict__ tile_max,
    int32_t* __restrict__ tile_argmax
) {
    const u32 tile = blockIdx.x;
    const u32 r = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    const u32 tile_elems = (args.vocab_size + NC_PV_TILES - 1u) / NC_PV_TILES;
    const u32 v0 = tile * tile_elems;
    const u32 v1 = (v0 + tile_elems < args.vocab_size) ? (v0 + tile_elems) : args.vocab_size;

    const float* row = logits_f32 + u64(r) * u64(args.vocab_size);
    float mv = -INFINITY;
    int32_t mi = 0x7FFFFFFF;
    for (u32 v = v0 + tid; v < v1; v += 256u) {
        const float lv = row[v];
        if (isfinite(lv) && (lv > mv || (lv == mv && int32_t(v) < mi))) {
            mv = lv;
            mi = int32_t(v);
        }
    }
    nc_warp_max_f32_idx(mv, mi);

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0u) { s_val[warp] = mv; s_idx[warp] = mi; }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_val[0]; int32_t bi = s_idx[0];
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w]; bi = s_idx[w];
            }
        }
        tile_max[u64(r) * u64(NC_PV_TILES) + tile] = bv;
        tile_argmax[u64(r) * u64(NC_PV_TILES) + tile] = (bi == 0x7FFFFFFF) ? 0 : bi;
    }
}

// Parallel Block Verify Kernel 2: FP64 Normalization (Z_in, Z_out) + Outside/Terminal Gumbel Race.
// Grid: (64, R, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pv_k2_norm_race(
    nc_args_pv args,
    const float* __restrict__ logits_f32,
    const nc_pv_row_desc* __restrict__ rdescs,
    const u32* __restrict__ arena_bitsets,
    const u32* __restrict__ d_verify_window,
    const float* __restrict__ tile_max,
    double* __restrict__ tile_z_in,
    double* __restrict__ tile_z_out,
    double* __restrict__ tile_best_key,
    int32_t* __restrict__ tile_best_id
) {
    const u32 tile = blockIdx.x;
    const u32 r = blockIdx.y;
    const nc_pv_row_desc rd = rdescs[r];
    if (rd.greedy != 0u || rd.temperature <= 1e-6f) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_w[2];
    __shared__ float s_gmax;
    if (tid < 64u) {
        float v = tile_max[u64(r) * u64(NC_PV_TILES) + tid];
        int32_t dummy = int32_t(tid);
        nc_warp_max_f32_idx(v, dummy);
        if (lane == 0u) s_w[warp] = v;
    }
    __syncthreads();
    if (tid == 0u) s_gmax = fmaxf(s_w[0], s_w[1]);
    __syncthreads();

    const double gmax = double(s_gmax);
    const double inv_T = 1.0 / double(rd.temperature);
    const double cutoff = (rd.min_p > 0.0f)
        ? (gmax + double(rd.temperature) * log(double(rd.min_p)))
        : -1e300;

    const u32 tile_elems = (args.vocab_size + NC_PV_TILES - 1u) / NC_PV_TILES;
    const u32 v0 = tile * tile_elems;
    const u32 v1 = (v0 + tile_elems < args.vocab_size) ? (v0 + tile_elems) : args.vocab_size;

    const float* row = logits_f32 + u64(r) * u64(args.vocab_size);
    const u32* bs = (rd.prop_mode == 2u && rd.prop_slot >= 0)
        ? (arena_bitsets + u64(rd.prop_slot) * u64(args.bitset_u32))
        : nullptr;
    const u32 single_id = (rd.prop_mode == 1u) ? d_verify_window[rd.draft_win_idx] : 0xFFFFFFFFu;
    const u32 purpose = (rd.prop_mode == 0u) ? 6u : 4u;

    double local_zin = 0.0;
    double local_zout = 0.0;
    double best_key = 1e300;
    int32_t best_id = -1;

    for (u32 v = v0 + tid; v < v1; v += 256u) {
        const float zvf = row[v];
        const double zv = double(zvf);
        if (isfinite(zvf) && zv >= cutoff) {
            const double scaled = (zv - gmax) * inv_T;
            const double w = exp(scaled);
            bool is_in = false;
            if (rd.prop_mode == 2u) {
                is_in = ((bs[v >> 5u] >> (v & 31u)) & 1u) != 0u;
            } else if (rd.prop_mode == 1u) {
                is_in = (v == single_id);
            }
            if (is_in) {
                local_zin += w;
            } else {
                local_zout += w;
                const double u = nc_philox_u64(
                    rd.rng_key, rd.rng_step, rd.lane_idx, rd.row_pos, purpose, v
                );
                const double key = log(-log(u)) - scaled;
                if (key < best_key || (key == best_key && int32_t(v) < best_id)) {
                    best_key = key;
                    best_id = int32_t(v);
                }
            }
        }
    }

    const double wzin = nc_warp_sum_f64(local_zin);
    const double wzout = nc_warp_sum_f64(local_zout);
    nc_warp_min_key_f64(best_key, best_id);

    __shared__ double  s_zin[8];
    __shared__ double  s_zout[8];
    __shared__ double  s_bk[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0u) {
        s_zin[warp] = wzin;
        s_zout[warp] = wzout;
        s_bk[warp] = best_key;
        s_bi[warp] = best_id;
    }
    __syncthreads();

    if (tid == 0u) {
        double t_in = 0.0, t_out = 0.0;
        double fk = 1e300; int32_t fi = -1;
        for (u32 w = 0u; w < 8u; ++w) {
            t_in += s_zin[w];
            t_out += s_zout[w];
            if (s_bi[w] >= 0 && (s_bk[w] < fk || (s_bk[w] == fk && s_bi[w] < fi))) {
                fk = s_bk[w]; fi = s_bi[w];
            }
        }
        const u64 out_idx = u64(r) * u64(NC_PV_TILES) + tile;
        tile_z_in[out_idx] = t_in;
        tile_z_out[out_idx] = t_out;
        tile_best_key[out_idx] = fk;
        tile_best_id[out_idx] = fi;
    }
}

// Parallel Block Verify Kernel 3: Exact k=1..3 Optimal Block Verification (Sun et al., ICLR 2025)
// + Sparse Inside Residual Race. Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pv_k3_block_verify(
    nc_args_pv args,
    const float* __restrict__ logits_f32,
    const nc_pv_lane_desc* __restrict__ ldescs,
    const u32* __restrict__ arena_ids,
    const double* __restrict__ arena_probs,
    const u32* __restrict__ arena_counts,
    const double* __restrict__ arena_sampled_q,
    const u32* __restrict__ d_verify_window,
    const float* __restrict__ tile_max,
    const int32_t* __restrict__ tile_argmax,
    const double* __restrict__ tile_z_in,
    const double* __restrict__ tile_z_out,
    const double* __restrict__ tile_best_key,
    const int32_t* __restrict__ tile_best_id,
    u32* __restrict__ out_accepted,
    u32* __restrict__ out_next_tok
) {
    const u32 b = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    const nc_pv_lane_desc ld = ldescs[b];
    const u32 k = ld.k; // 0..3

    __shared__ float   s_gmax[4];
    __shared__ int32_t s_argmax[4];
    __shared__ double  s_zin[4];
    __shared__ double  s_zout[4];
    __shared__ int32_t s_out_id[4];

    __shared__ float   s_twv[2];
    __shared__ int32_t s_twi[2];
    __shared__ double  s_tzi[2];
    __shared__ double  s_tzo[2];
    __shared__ double  s_tbk[2];
    __shared__ int32_t s_tbi[2];

    for (u32 i = 0u; i <= k; ++i) {
        const u32 r = ld.row0 + i;
        if (tid < 64u) {
            const u64 idx = u64(r) * u64(NC_PV_TILES) + tid;
            float mv = tile_max[idx];
            int32_t mi = tile_argmax[idx];
            nc_warp_max_f32_idx(mv, mi);
            if (lane == 0u) { s_twv[warp] = mv; s_twi[warp] = mi; }

            if (ld.greedy == 0u && ld.temperature > 1e-6f) {
                const double zi = nc_warp_sum_f64(tile_z_in[idx]);
                const double zo = nc_warp_sum_f64(tile_z_out[idx]);
                double bk = tile_best_key[idx];
                int32_t bi = tile_best_id[idx];
                if (bi < 0) bk = 1e300;
                nc_warp_min_key_f64(bk, bi);
                if (lane == 0u) {
                    s_tzi[warp] = zi;
                    s_tzo[warp] = zo;
                    s_tbk[warp] = bk;
                    s_tbi[warp] = bi;
                }
            }
        }
        __syncthreads();
        if (tid == 0u) {
            if (s_twv[1] > s_twv[0] || (s_twv[1] == s_twv[0] && s_twi[1] < s_twi[0])) {
                s_gmax[i] = s_twv[1]; s_argmax[i] = s_twi[1];
            } else {
                s_gmax[i] = s_twv[0]; s_argmax[i] = s_twi[0];
            }
            if (ld.greedy == 0u && ld.temperature > 1e-6f) {
                s_zin[i] = s_tzi[0] + s_tzi[1];
                s_zout[i] = s_tzo[0] + s_tzo[1];
                if (s_tbi[1] >= 0 && (s_tbi[0] < 0 || s_tbk[1] < s_tbk[0] || (s_tbk[1] == s_tbk[0] && s_tbi[1] < s_tbi[0]))) {
                    s_out_id[i] = s_tbi[1];
                } else {
                    s_out_id[i] = s_tbi[0];
                }
            }
        }
        __syncthreads();
    }

    // Greedy path
    if (ld.greedy != 0u || ld.temperature <= 1e-6f) {
        if (tid == 0u) {
            u32 tau = k;
            int32_t next_tok = s_argmax[k];
            for (u32 i = 0u; i < k; ++i) {
                const u32 dtok = d_verify_window[ld.win_base + i + 1u];
                if (u32(s_argmax[i]) != dtok) {
                    tau = i;
                    next_tok = s_argmax[i];
                    break;
                }
            }
            out_accepted[b] = tau;
            out_next_tok[b] = u32(next_tok);
        }
        return;
    }

    // Standalone stochastic (k == 0)
    if (k == 0u || ld.prop_mode == 0u) {
        if (tid == 0u) {
            out_accepted[b] = 0u;
            out_next_tok[b] = u32((s_out_id[0] >= 0) ? s_out_id[0] : s_argmax[0]);
        }
        return;
    }

    const double inv_T = 1.0 / double(ld.temperature);
    const double log_minp = (ld.min_p > 0.0f)
        ? (double(ld.temperature) * log(double(ld.min_p)))
        : -1e300;

    __shared__ double s_w[4];
    __shared__ double s_din[3];
    __shared__ double s_dout[3];
    __shared__ double s_red[8];
    __shared__ u32    s_tau;
    __shared__ u32    s_need_inside;
    __shared__ double s_w_eff;

    // 4a. Forward block weights w[0..k]
    if (tid == 0u) {
        s_w[0] = 1.0;
        for (u32 i = 0u; i < k; ++i) {
            const u32 xi = d_verify_window[ld.win_base + i + 1u];
            const double gmax_i = double(s_gmax[i]);
            const double cut_i = (ld.min_p > 0.0f) ? (gmax_i + log_minp) : -1e300;
            const double z_i = s_zin[i] + s_zout[i];
            const float zvf = logits_f32[u64(ld.row0 + i) * u64(args.vocab_size) + xi];
            const double zv = double(zvf);
            const double p_xi = (isfinite(zvf) && zv >= cut_i && z_i > 0.0)
                ? (exp((zv - gmax_i) * inv_T) / z_i)
                : 0.0;
            const double q_xi = (ld.prop_mode == 1u) ? 1.0 : arena_sampled_q[ld.prop_base + i];
            const double ratio = (q_xi > 0.0) ? (p_xi / q_xi) : 0.0;
            if (args.use_block_verify != 0u) {
                const double wi = s_w[i] * ratio;
                s_w[i + 1u] = (wi < 1.0) ? wi : 1.0;
            } else {
                s_w[i + 1u] = (ratio < 1.0) ? ratio : 1.0;
            }
        }
    }
    __syncthreads();

    if (args.use_block_verify != 0u) {
        // 4b. Exact sparse D_in[j] and D_out[j] for j = 0..k-1
        for (u32 j = 0u; j < k; ++j) {
            const double wj = s_w[j];
            const double zj = s_zin[j] + s_zout[j];
            if (ld.prop_mode == 1u) {
                if (tid == 0u) {
                    s_din[j] = 0.0;
                    s_dout[j] = (zj > 0.0) ? (wj * (s_zout[j] / zj)) : 0.0;
                }
            } else {
                const u32 slot = ld.prop_base + j;
                const u32 cnt = arena_counts[slot];
                const u32* pids = arena_ids + u64(slot) * u64(NC_PCA_MAX_K);
                const double* pprb = arena_probs + u64(slot) * u64(NC_PCA_MAX_K);
                const float* lrow = logits_f32 + u64(ld.row0 + j) * u64(args.vocab_size);
                const double gmax_j = double(s_gmax[j]);
                const double cut_j = (ld.min_p > 0.0f) ? (gmax_j + log_minp) : -1e300;
                const double inv_zj = (zj > 0.0) ? (1.0 / zj) : 0.0;

                double local_din = 0.0;
                for (u32 m = tid; m < cnt; m += 256u) {
                    const u32 vid = pids[m];
                    const float zvf = lrow[vid];
                    const double zv = double(zvf);
                    const double pv = (isfinite(zvf) && zv >= cut_j)
                        ? (exp((zv - gmax_j) * inv_T) * inv_zj)
                        : 0.0;
                    const double diff = wj * pv - pprb[m];
                    if (diff > 0.0) local_din += diff;
                }
                const double wd = nc_warp_sum_f64(local_din);
                if (lane == 0u) s_red[warp] = wd;
                __syncthreads();
                if (tid == 0u) {
                    double tot = 0.0;
                    for (u32 w = 0u; w < 8u; ++w) tot += s_red[w];
                    s_din[j] = tot;
                    s_dout[j] = (zj > 0.0) ? (wj * (s_zout[j] / zj)) : 0.0;
                }
            }
            __syncthreads();
        }

        // 4c. Exact backward acceptance traversal (Sun et al., ICLR 2025)
        if (tid == 0u) {
            u32 tau = 0u;
            const double u_k = nc_philox_u64(ld.rng_key, ld.rng_step, b, k, 2u, 0u);
            if (u_k < s_w[k]) {
                tau = k;
            } else {
                for (int j = int(k) - 1; j >= 1; --j) {
                    const double Dj = s_dout[j] + s_din[j];
                    const double denom = Dj + (1.0 - s_w[j]);
                    const double hj = (denom > 0.0) ? (Dj / denom) : 0.0;
                    const double u_j = nc_philox_u64(ld.rng_key, ld.rng_step, b, u32(j), 2u, 0u);
                    if (u_j < hj) {
                        tau = u32(j);
                        break;
                    }
                }
            }
            s_tau = tau;
            if (tau == k) {
                s_need_inside = 0u;
                out_accepted[b] = k;
                out_next_tok[b] = u32((s_out_id[k] >= 0) ? s_out_id[k] : s_argmax[k]);
            } else {
                const double Dout = s_dout[tau];
                const double Din = s_din[tau];
                const double Dtot = Dout + Din;
                const double u_mix = nc_philox_u64(ld.rng_key, ld.rng_step, b, tau, 3u, 0u);
                if (Dtot <= 0.0 || ld.prop_mode == 1u || Din <= 0.0 || (u_mix * Dtot < Dout)) {
                    s_need_inside = 0u;
                    out_accepted[b] = tau;
                    out_next_tok[b] = u32((s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau]);
                } else {
                    s_need_inside = 1u;
                    s_w_eff = s_w[tau];
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            u32 tau = k;
            for (u32 i = 0u; i < k; ++i) {
                const double u_i = nc_philox_u64(ld.rng_key, ld.rng_step, b, i + 1u, 2u, 0u);
                if (!(u_i < s_w[i + 1u])) {
                    tau = i;
                    break;
                }
            }
            s_tau = tau;
            if (tau == k) {
                s_need_inside = 0u;
                out_accepted[b] = k;
                out_next_tok[b] = u32((s_out_id[k] >= 0) ? s_out_id[k] : s_argmax[k]);
            } else {
                s_need_inside = (ld.prop_mode == 2u) ? 2u : 0u;
                if (ld.prop_mode == 1u) {
                    out_accepted[b] = tau;
                    out_next_tok[b] = u32((s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau]);
                }
            }
        }
        __syncthreads();
        if (s_need_inside == 2u) {
            const u32 tau = s_tau;
            const u32 slot = ld.prop_base + tau;
            const u32 cnt = arena_counts[slot];
            const u32* pids = arena_ids + u64(slot) * u64(NC_PCA_MAX_K);
            const double* pprb = arena_probs + u64(slot) * u64(NC_PCA_MAX_K);
            const float* lrow = logits_f32 + u64(ld.row0 + tau) * u64(args.vocab_size);
            const double zt = s_zin[tau] + s_zout[tau];
            const double gmax_t = double(s_gmax[tau]);
            const double cut_t = (ld.min_p > 0.0f) ? (gmax_t + log_minp) : -1e300;
            const double inv_zt = (zt > 0.0) ? (1.0 / zt) : 0.0;

            double local_din = 0.0;
            for (u32 m = tid; m < cnt; m += 256u) {
                const u32 vid = pids[m];
                const float zvf = lrow[vid];
                const double zv = double(zvf);
                const double pv = (isfinite(zvf) && zv >= cut_t)
                    ? (exp((zv - gmax_t) * inv_T) * inv_zt)
                    : 0.0;
                const double diff = pv - pprb[m];
                if (diff > 0.0) local_din += diff;
            }
            const double wd = nc_warp_sum_f64(local_din);
            if (lane == 0u) s_red[warp] = wd;
            __syncthreads();
            if (tid == 0u) {
                double Din = 0.0;
                for (u32 w = 0u; w < 8u; ++w) Din += s_red[w];
                const double Dout = (zt > 0.0) ? (s_zout[tau] / zt) : 0.0;
                const double Dtot = Dout + Din;
                const double u_mix = nc_philox_u64(ld.rng_key, ld.rng_step, b, tau, 3u, 0u);
                if (Dtot <= 0.0 || Din <= 0.0 || (u_mix * Dtot < Dout)) {
                    s_need_inside = 0u;
                    out_accepted[b] = tau;
                    out_next_tok[b] = u32((s_out_id[tau] >= 0) ? s_out_id[tau] : s_argmax[tau]);
                } else {
                    s_need_inside = 1u;
                    s_w_eff = 1.0;
                }
            }
            __syncthreads();
        }
    }

    // 4d. Sparse inside residual exponential race over <= 4096 support IDs
    if (s_need_inside == 1u) {
        const u32 tau = s_tau;
        const u32 slot = ld.prop_base + tau;
        const u32 cnt = arena_counts[slot];
        const double we = s_w_eff;
        const u32* pids = arena_ids + u64(slot) * u64(NC_PCA_MAX_K);
        const double* pprb = arena_probs + u64(slot) * u64(NC_PCA_MAX_K);
        const float* lrow = logits_f32 + u64(ld.row0 + tau) * u64(args.vocab_size);
        const double zt = s_zin[tau] + s_zout[tau];
        const double gmax_t = double(s_gmax[tau]);
        const double cut_t = (ld.min_p > 0.0f) ? (gmax_t + log_minp) : -1e300;
        const double inv_zt = (zt > 0.0) ? (1.0 / zt) : 0.0;

        double best_key = 1e300;
        int32_t best_id = -1;
        for (u32 m = tid; m < cnt; m += 256u) {
            const u32 vid = pids[m];
            const float zvf = lrow[vid];
            const double zv = double(zvf);
            const double pv = (isfinite(zvf) && zv >= cut_t)
                ? (exp((zv - gmax_t) * inv_T) * inv_zt)
                : 0.0;
            const double diff = we * pv - pprb[m];
            if (diff > 0.0) {
                const double u = nc_philox_u64(ld.rng_key, ld.rng_step, b, tau, 5u, vid);
                const double key = -log(u) / diff;
                if (key < best_key || (key == best_key && int32_t(vid) < best_id)) {
                    best_key = key;
                    best_id = int32_t(vid);
                }
            }
        }
        nc_warp_min_key_f64(best_key, best_id);

        __shared__ double s_ik[8];
        __shared__ int32_t s_ii[8];
        if (lane == 0u) { s_ik[warp] = best_key; s_ii[warp] = best_id; }
        __syncthreads();
        if (tid == 0u) {
            double fk = 1e300; int32_t fi = -1;
            for (u32 w = 0u; w < 8u; ++w) {
                if (s_ii[w] >= 0 && (s_ik[w] < fk || (s_ik[w] == fk && s_ii[w] < fi))) {
                    fk = s_ik[w]; fi = s_ii[w];
                }
            }
            out_accepted[b] = tau;
            out_next_tok[b] = u32((fi >= 0) ? fi : s_argmax[tau]);
        }
    }
}

// ---- Phase 3: Unified Anchored Deferred B1 GDP Rollback & Unbounded DSA ----

struct nc_gdp_b1_ctrl {
    u32 pending_tau;
    u32 read_bank;
};
static_assert(sizeof(nc_gdp_b1_ctrl) == 8, "nc_gdp_b1_ctrl layout");

struct nc_args_gdp_conv_b1 {
    u32 rows;
    u32 q_channels;
    u32 k_channels;
    u32 v_channels;
    u32 kernel_size;
    u32 gdp_idx;
    u32 num_gdp_blocks;
    u32 max_depth;
    u32 layer_floats;
};
static_assert(sizeof(nc_args_gdp_conv_b1) == 36, "nc_args_gdp_conv_b1 layout");

// Single-session Anchored Deferred B1 Q+K+V Conv1d + SiLU (ZERO rollback copies!).
// Replays `ctrl[0].pending_tau` saved raw inputs into `(s0,s1,s2)`, anchors `live.{q,k,v}_conv`
// ONCE after row `t = 0`, and writes raw inputs for `t = 1..rows-1` into ping-pong bank `rb ^ 1`.
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_silu_qkv_b1(
    nc_args_gdp_conv_b1 args,
    const nc_gdp_b1_ctrl* __restrict__ ctrl,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const u16* __restrict__ q_w,
    const u16* __restrict__ k_w,
    const u16* __restrict__ v_w,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst,
    float* __restrict__ b1_buf
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total) return;

    const float* src;
    const u16* w;
    float* state;
    float* dst;
    u32 ch, c;
    if (gid < args.q_channels) {
        src = q_src; w = q_w; state = q_state; dst = q_dst; ch = args.q_channels; c = gid;
    } else if (gid < qk) {
        src = k_src; w = k_w; state = k_state; dst = k_dst; ch = args.k_channels; c = gid - args.q_channels;
    } else {
        src = v_src; w = v_w; state = v_state; dst = v_dst; ch = args.v_channels; c = gid - qk;
    }

    const u32 lags = args.kernel_size - 1u; // 3
    const nc_gdp_b1_ctrl ctl = ctrl[0];
    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(ctl.read_bank) * bank_stride;
    float* wbank = b1_buf + u64(ctl.read_bank ^ 1u) * bank_stride;

    const u16* w_row = w + u64(c) * u64(args.kernel_size);
    const float w0 = nc_bf16_to_f32(w_row[0]);
    const float w1 = nc_bf16_to_f32(w_row[1]);
    const float w2 = nc_bf16_to_f32(w_row[2]);
    const float w3 = nc_bf16_to_f32(w_row[3]);

    float s0 = state[c];
    float s1 = state[u64(ch) + c];
    float s2 = state[u64(2u * ch) + c];

    // Step A: Deferred shift replay of `pending_tau` (0..3) accepted speculative rows.
    for (u32 p = 0u; p < ctl.pending_tau; ++p) {
        const u64 rec_off = (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats);
        const float xp = rbank[rec_off + gid];
        s0 = s1;
        s1 = s2;
        s2 = xp;
    }

    // Step B: Process rows 0..rows-1; anchor-write ONCE after t == 0, record raw x for t >= 1.
    for (u32 t = 0u; t < args.rows; ++t) {
        const float xv = src[u64(t) * u64(ch) + c];
        const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xv * w3)));
        dst[u64(t) * u64(ch) + c] = nc_silu(acc);
        s0 = s1;
        s1 = s2;
        s2 = xv;
        if (t == 0u) {
            state[c] = s0;
            state[u64(ch) + c] = s1;
            state[u64(2u * ch) + c] = s2;
        } else if (t - 1u < args.max_depth) {
            const u64 rec_off = (u64(t - 1u) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats);
            wbank[rec_off + gid] = xv;
        }
    }
    (void)lags;
}

struct nc_args_gdp_rec_b1 {
    u32 rows;
    u32 n_heads;
    u32 qk_dim;
    u32 v_dim;
    u32 num_householder;
    u32 gdp_idx;
    u32 num_gdp_blocks;
    u32 max_depth;
    u32 conv_total;
    u32 layer_floats;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_rec_b1) == 48, "nc_args_gdp_rec_b1 layout");

// Single-session Anchored Deferred B1 Rank-1 SSM Recurrence (256T: 8 warps x 2 V-rows/warp, float4 state I/O).
// Grid: (v_dim.div_ceil(16), n_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_recurrence_b1(
    nc_args_gdp_rec_b1 args,
    const nc_gdp_b1_ctrl* __restrict__ ctrl,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ b1_buf,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v0 = blockIdx.x * 16u + warp * 2u;
    const u32 v1 = v0 + 1u;
    const u32 h = blockIdx.y;
    if (h >= args.n_heads || v0 >= args.v_dim) return;
    const bool has_v1 = (v1 < args.v_dim);

    const u32 K = args.qk_dim;       // 128
    const u32 V = args.v_dim;        // 64
    const u32 H = args.n_heads;      // 24
    const u32 U = args.num_householder; // 3
    const u32 k_base = lane * 4u;
    const float neg_exp_a = -expf(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);
    float4* __restrict__ s_ptr0 = reinterpret_cast<float4*>(state + (u64(h) * u64(V) + u64(v0)) * u64(K) + k_base);
    float4* __restrict__ s_ptr1 = has_v1
        ? reinterpret_cast<float4*>(state + (u64(h) * u64(V) + u64(v1)) * u64(K) + k_base)
        : s_ptr0;

    const nc_gdp_b1_ctrl ctl = ctrl[0];
    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(ctl.read_bank) * bank_stride;
    float* wbank = b1_buf + u64(ctl.read_bank ^ 1u) * bank_stride;
    const u64 dv_off = u64(H) + u64(H) * u64(U) * u64(K);
    const bool write_k_owner = (blockIdx.x == 0u && warp == 0u);

    float4 st0 = *s_ptr0;
    float4 st1 = has_v1 ? *s_ptr1 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Step A: Deferred exact zero-reduction FP32 rank-1 replay of `pending_tau` accepted rows.
    for (u32 p = 0u; p < ctl.pending_tau; ++p) {
        const float* rec = rbank
            + (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats)
            + u64(args.conv_total);
        const float g_exp = rec[h];
        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
        for (u32 u = 0u; u < U; ++u) {
            const float4 kv = *reinterpret_cast<const float4*>(rec + u64(H) + (u64(h) * u64(U) + u64(u)) * u64(K) + k_base);
            const float* dv_p = rec + dv_off + (u64(h) * u64(U) + u64(u)) * u64(V);
            const float d0 = dv_p[v0];
            const float d1 = has_v1 ? dv_p[v1] : 0.0f;
            st0.x = fmaf(d0, kv.x, st0.x); st0.y = fmaf(d0, kv.y, st0.y);
            st0.z = fmaf(d0, kv.z, st0.z); st0.w = fmaf(d0, kv.w, st0.w);
            st1.x = fmaf(d1, kv.x, st1.x); st1.y = fmaf(d1, kv.y, st1.y);
            st1.z = fmaf(d1, kv.z, st1.z); st1.w = fmaf(d1, kv.w, st1.w);
        }
    }

    // Step B: Main token loop (t = 0..rows-1); anchor-write ONCE after t == 0, record B1 for t >= 1.
    for (u32 t = 0u; t < args.rows; ++t) {
        const float d_logit = decay_in[u64(t) * u64(H) + h];
        const float decay = expf(neg_exp_a * nc_softplus(d_logit + bias_h));
        st0.x *= decay; st0.y *= decay; st0.z *= decay; st0.w *= decay;
        st1.x *= decay; st1.y *= decay; st1.z *= decay; st1.w *= decay;

        float* wrec = (t >= 1u && (t - 1u) < args.max_depth)
            ? (wbank + (u64(t - 1u) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats) + u64(args.conv_total))
            : nullptr;
        if (wrec != nullptr && write_k_owner && lane == 0u) {
            wrec[h] = decay;
        }

        const u64 kv_tok_h = u64(t) * u64(H) + u64(h);
        for (u32 u = 0u; u < U; ++u) {
            float4 kv = *reinterpret_cast<const float4*>(k + (kv_tok_h * u64(U) + u64(u)) * u64(K) + k_base);
            const float k_ss = nc_warp_sum_all(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
            const float k_inv = rsqrtf(k_ss + args.eps);
            kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

            const float pred0 = nc_warp_sum_all(fmaf(st0.x, kv.x, fmaf(st0.y, kv.y, fmaf(st0.z, kv.z, st0.w * kv.w))));
            const float pred1 = nc_warp_sum_all(fmaf(st1.x, kv.x, fmaf(st1.y, kv.y, fmaf(st1.z, kv.z, st1.w * kv.w))));

            const float* v_p = v + (kv_tok_h * u64(U) + u64(u)) * u64(V);
            const float beta = nc_sigmoid(beta_in[kv_tok_h * u64(U) + u64(u)]);
            const float d0 = beta * (v_p[v0] - pred0);
            const float d1 = has_v1 ? (beta * (v_p[v1] - pred1)) : 0.0f;

            st0.x = fmaf(d0, kv.x, st0.x); st0.y = fmaf(d0, kv.y, st0.y);
            st0.z = fmaf(d0, kv.z, st0.z); st0.w = fmaf(d0, kv.w, st0.w);
            st1.x = fmaf(d1, kv.x, st1.x); st1.y = fmaf(d1, kv.y, st1.y);
            st1.z = fmaf(d1, kv.z, st1.z); st1.w = fmaf(d1, kv.w, st1.w);

            if (wrec != nullptr) {
                if (write_k_owner) {
                    *reinterpret_cast<float4*>(wrec + u64(H) + (u64(h) * u64(U) + u64(u)) * u64(K) + k_base) = kv;
                }
                if (lane == 0u) {
                    float* dv_dst = wrec + dv_off + (u64(h) * u64(U) + u64(u)) * u64(V);
                    dv_dst[v0] = d0;
                    if (has_v1) dv_dst[v1] = d1;
                }
            }
        }

        float4 qv = *reinterpret_cast<const float4*>(q + kv_tok_h * u64(K) + k_base);
        const float q_ss = nc_warp_sum_all(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        const float q_inv = rsqrtf(q_ss + args.eps) * args.q_scale;
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;

        const float o0 = nc_warp_sum(fmaf(st0.x, qv.x, fmaf(st0.y, qv.y, fmaf(st0.z, qv.z, st0.w * qv.w))));
        const float o1 = nc_warp_sum(fmaf(st1.x, qv.x, fmaf(st1.y, qv.y, fmaf(st1.z, qv.z, st1.w * qv.w))));
        if (lane == 0u) {
            float* o_dst = out + kv_tok_h * u64(V);
            o_dst[v0] = o0;
            if (has_v1) o_dst[v1] = o1;
        }

        if (t == 0u) {
            *s_ptr0 = st0;
            if (has_v1) *s_ptr1 = st1;
        }
    }
}

// Batched multi-session Anchored Deferred B1 Q+K+V Conv1d + SiLU (`n_sessions` in blockIdx.y).
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), n_sessions, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_silu_qkv_b1_batch(
    nc_args_gdp_conv_b1 args, // args.rows holds n_sessions!
    const nc_batch_sess* __restrict__ sess_meta,
    const nc_gdp_b1_ctrl* __restrict__ ctrl,
    const float* __restrict__ q_src,
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    const u16* __restrict__ q_w,
    const u16* __restrict__ k_w,
    const u16* __restrict__ v_w,
    const u64* __restrict__ q_state_ptrs,
    const u64* __restrict__ k_state_ptrs,
    const u64* __restrict__ v_state_ptrs,
    const u64* __restrict__ b1_buf_ptrs,
    float* __restrict__ q_dst,
    float* __restrict__ k_dst,
    float* __restrict__ v_dst
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 s = blockIdx.y;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total || s >= args.rows) return;

    const nc_batch_sess sm = sess_meta[s];
    const nc_gdp_b1_ctrl ctl = ctrl[s];
    float* b1_buf = reinterpret_cast<float*>(b1_buf_ptrs[s]);

    const float* src;
    const u16* w;
    float* state;
    float* dst;
    u32 ch, c;
    if (gid < args.q_channels) {
        src = q_src; w = q_w; state = reinterpret_cast<float*>(q_state_ptrs[s]); dst = q_dst; ch = args.q_channels; c = gid;
    } else if (gid < qk) {
        src = k_src; w = k_w; state = reinterpret_cast<float*>(k_state_ptrs[s]); dst = k_dst; ch = args.k_channels; c = gid - args.q_channels;
    } else {
        src = v_src; w = v_w; state = reinterpret_cast<float*>(v_state_ptrs[s]); dst = v_dst; ch = args.v_channels; c = gid - qk;
    }

    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(ctl.read_bank) * bank_stride;
    float* wbank = b1_buf + u64(ctl.read_bank ^ 1u) * bank_stride;

    const u16* w_row = w + u64(c) * u64(args.kernel_size);
    const float w0 = nc_bf16_to_f32(w_row[0]);
    const float w1 = nc_bf16_to_f32(w_row[1]);
    const float w2 = nc_bf16_to_f32(w_row[2]);
    const float w3 = nc_bf16_to_f32(w_row[3]);

    float s0 = state[c];
    float s1 = state[u64(ch) + c];
    float s2 = state[u64(2u * ch) + c];

    for (u32 p = 0u; p < ctl.pending_tau; ++p) {
        const u64 rec_off = (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats);
        const float xp = rbank[rec_off + gid];
        s0 = s1; s1 = s2; s2 = xp;
    }

    for (u32 t = 0u; t < sm.row_len; ++t) {
        const u64 row = u64(sm.row_start) + u64(t);
        const float xv = src[row * u64(ch) + c];
        const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xv * w3)));
        dst[row * u64(ch) + c] = nc_silu(acc);
        s0 = s1; s1 = s2; s2 = xv;
        if (t == 0u) {
            state[c] = s0;
            state[u64(ch) + c] = s1;
            state[u64(2u * ch) + c] = s2;
        } else if (t - 1u < args.max_depth) {
            const u64 rec_off = (u64(t - 1u) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats);
            wbank[rec_off + gid] = xv;
        }
    }
}

// Batched multi-session Anchored Deferred B1 Rank-1 SSM Recurrence (256T: 8 warps x 2 V-rows/warp, float4 state I/O).
// Grid: (v_dim.div_ceil(16), n_heads, n_sessions), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_recurrence_b1_batch(
    nc_args_gdp_rec_b1 args, // args.rows holds n_sessions!
    const nc_batch_sess* __restrict__ sess_meta,
    const nc_gdp_b1_ctrl* __restrict__ ctrl,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta_in,
    const u16* __restrict__ a_log,
    const u16* __restrict__ dt_bias,
    const u64* __restrict__ state_ptrs,
    const u64* __restrict__ b1_buf_ptrs,
    float* __restrict__ out
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v0 = blockIdx.x * 16u + warp * 2u;
    const u32 v1 = v0 + 1u;
    const u32 h = blockIdx.y;
    const u32 s = blockIdx.z;
    if (h >= args.n_heads || v0 >= args.v_dim || s >= args.rows) return;
    const bool has_v1 = (v1 < args.v_dim);

    const nc_batch_sess sm = sess_meta[s];
    const nc_gdp_b1_ctrl ctl = ctrl[s];
    const u32 K = args.qk_dim;
    const u32 V = args.v_dim;
    const u32 H = args.n_heads;
    const u32 U = args.num_householder;
    const u32 k_base = lane * 4u;
    const float neg_exp_a = -expf(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);
    float* state_base = reinterpret_cast<float*>(state_ptrs[s]);
    float4* __restrict__ s_ptr0 = reinterpret_cast<float4*>(state_base + (u64(h) * u64(V) + u64(v0)) * u64(K) + k_base);
    float4* __restrict__ s_ptr1 = has_v1
        ? reinterpret_cast<float4*>(state_base + (u64(h) * u64(V) + u64(v1)) * u64(K) + k_base)
        : s_ptr0;
    float* __restrict__ b1_buf = reinterpret_cast<float*>(b1_buf_ptrs[s]);

    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(ctl.read_bank) * bank_stride;
    float* wbank = b1_buf + u64(ctl.read_bank ^ 1u) * bank_stride;
    const u64 dv_off = u64(H) + u64(H) * u64(U) * u64(K);
    const bool write_k_owner = (blockIdx.x == 0u && warp == 0u);

    float4 st0 = *s_ptr0;
    float4 st1 = has_v1 ? *s_ptr1 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (u32 p = 0u; p < ctl.pending_tau; ++p) {
        const float* rec = rbank
            + (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats)
            + u64(args.conv_total);
        const float g_exp = rec[h];
        st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
        st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
        for (u32 u = 0u; u < U; ++u) {
            const float4 kv = *reinterpret_cast<const float4*>(rec + u64(H) + (u64(h) * u64(U) + u64(u)) * u64(K) + k_base);
            const float* dv_p = rec + dv_off + (u64(h) * u64(U) + u64(u)) * u64(V);
            const float d0 = dv_p[v0];
            const float d1 = has_v1 ? dv_p[v1] : 0.0f;
            st0.x = fmaf(d0, kv.x, st0.x); st0.y = fmaf(d0, kv.y, st0.y);
            st0.z = fmaf(d0, kv.z, st0.z); st0.w = fmaf(d0, kv.w, st0.w);
            st1.x = fmaf(d1, kv.x, st1.x); st1.y = fmaf(d1, kv.y, st1.y);
            st1.z = fmaf(d1, kv.z, st1.z); st1.w = fmaf(d1, kv.w, st1.w);
        }
    }

    for (u32 t = 0u; t < sm.row_len; ++t) {
        const u64 row = u64(sm.row_start) + u64(t);
        const float d_logit = decay_in[row * u64(H) + h];
        const float decay = expf(neg_exp_a * nc_softplus(d_logit + bias_h));
        st0.x *= decay; st0.y *= decay; st0.z *= decay; st0.w *= decay;
        st1.x *= decay; st1.y *= decay; st1.z *= decay; st1.w *= decay;

        float* wrec = (t >= 1u && (t - 1u) < args.max_depth)
            ? (wbank + (u64(t - 1u) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats) + u64(args.conv_total))
            : nullptr;
        if (wrec != nullptr && write_k_owner && lane == 0u) {
            wrec[h] = decay;
        }

        const u64 kv_tok_h = row * u64(H) + u64(h);
        for (u32 u = 0u; u < U; ++u) {
            float4 kv = *reinterpret_cast<const float4*>(k + (kv_tok_h * u64(U) + u64(u)) * u64(K) + k_base);
            const float k_ss = nc_warp_sum_all(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
            const float k_inv = rsqrtf(k_ss + args.eps);
            kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

            const float pred0 = nc_warp_sum_all(fmaf(st0.x, kv.x, fmaf(st0.y, kv.y, fmaf(st0.z, kv.z, st0.w * kv.w))));
            const float pred1 = nc_warp_sum_all(fmaf(st1.x, kv.x, fmaf(st1.y, kv.y, fmaf(st1.z, kv.z, st1.w * kv.w))));

            const float* v_p = v + (kv_tok_h * u64(U) + u64(u)) * u64(V);
            const float beta = nc_sigmoid(beta_in[kv_tok_h * u64(U) + u64(u)]);
            const float d0 = beta * (v_p[v0] - pred0);
            const float d1 = has_v1 ? (beta * (v_p[v1] - pred1)) : 0.0f;

            st0.x = fmaf(d0, kv.x, st0.x); st0.y = fmaf(d0, kv.y, st0.y);
            st0.z = fmaf(d0, kv.z, st0.z); st0.w = fmaf(d0, kv.w, st0.w);
            st1.x = fmaf(d1, kv.x, st1.x); st1.y = fmaf(d1, kv.y, st1.y);
            st1.z = fmaf(d1, kv.z, st1.z); st1.w = fmaf(d1, kv.w, st1.w);

            if (wrec != nullptr) {
                if (write_k_owner) {
                    *reinterpret_cast<float4*>(wrec + u64(H) + (u64(h) * u64(U) + u64(u)) * u64(K) + k_base) = kv;
                }
                if (lane == 0u) {
                    float* dv_dst = wrec + dv_off + (u64(h) * u64(U) + u64(u)) * u64(V);
                    dv_dst[v0] = d0;
                    if (has_v1) dv_dst[v1] = d1;
                }
            }
        }

        float4 qv = *reinterpret_cast<const float4*>(q + kv_tok_h * u64(K) + k_base);
        const float q_ss = nc_warp_sum_all(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        const float q_inv = rsqrtf(q_ss + args.eps) * args.q_scale;
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;

        const float o0 = nc_warp_sum(fmaf(st0.x, qv.x, fmaf(st0.y, qv.y, fmaf(st0.z, qv.z, st0.w * qv.w))));
        const float o1 = nc_warp_sum(fmaf(st1.x, qv.x, fmaf(st1.y, qv.y, fmaf(st1.z, qv.z, st1.w * qv.w))));
        if (lane == 0u) {
            float* o_dst = out + kv_tok_h * u64(V);
            o_dst[v0] = o0;
            if (has_v1) o_dst[v1] = o1;
        }

        if (t == 0u) {
            *s_ptr0 = st0;
            if (has_v1) *s_ptr1 = st1;
        }
    }
}

// Canonical flush of deferred B1 conv1d records into `q_state, k_state, v_state`
// (called ONLY before prefill, decode_batch, or checkpoint serialization).
// Grid: ((q_ch + k_ch + v_ch).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_flush_conv_b1(
    nc_args_gdp_conv_b1 args, // args.rows = pending_tau, args.kernel_size = read_bank
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    const float* __restrict__ b1_buf
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 qk = args.q_channels + args.k_channels;
    const u32 total = qk + args.v_channels;
    if (gid >= total || args.rows == 0u) return;

    float* state;
    u32 ch, c;
    if (gid < args.q_channels) { state = q_state; ch = args.q_channels; c = gid; }
    else if (gid < qk) { state = k_state; ch = args.k_channels; c = gid - args.q_channels; }
    else { state = v_state; ch = args.v_channels; c = gid - qk; }

    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(args.kernel_size) * bank_stride;
    float s0 = state[c];
    float s1 = state[u64(ch) + c];
    float s2 = state[u64(2u * ch) + c];
    for (u32 p = 0u; p < args.rows; ++p) {
        const u64 rec_off = (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats);
        const float xp = rbank[rec_off + gid];
        s0 = s1; s1 = s2; s2 = xp;
    }
    state[c] = s0;
    state[u64(ch) + c] = s1;
    state[u64(2u * ch) + c] = s2;
}

// Canonical flush of deferred B1 SSM records into `state`.
// Grid: (v_dim.div_ceil(4), n_heads, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_gdp_flush_ssm_b1(
    nc_args_gdp_rec_b1 args, // args.rows = pending_tau, args.eps bits unused; q_scale unused; use num_householder & read_bank in _pad?
    u32 read_bank,
    float* __restrict__ state,
    const float* __restrict__ b1_buf
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 v_row = blockIdx.x * 4u + warp;
    const u32 h = blockIdx.y;
    if (h >= args.n_heads || v_row >= args.v_dim || args.rows == 0u) return;

    const u32 K = args.qk_dim;
    const u32 V = args.v_dim;
    const u32 H = args.n_heads;
    const u32 U = args.num_householder;
    const u64 row_off = (u64(h) * u64(V) + u64(v_row)) * u64(K);
    float* __restrict__ s_ptr = state + row_off;
    const u64 bank_stride = u64(args.max_depth) * u64(args.num_gdp_blocks) * u64(args.layer_floats);
    const float* rbank = b1_buf + u64(read_bank) * bank_stride;
    const u64 dv_off = u64(H) + u64(H) * u64(U) * u64(K);

    float s_reg[4];
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) s_reg[c] = s_ptr[c * 32u + lane];
    for (u32 p = 0u; p < args.rows; ++p) {
        const float* rec = rbank
            + (u64(p) * u64(args.num_gdp_blocks) + u64(args.gdp_idx)) * u64(args.layer_floats)
            + u64(args.conv_total);
        const float g_exp = rec[h];
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) s_reg[c] *= g_exp;
        for (u32 u = 0u; u < U; ++u) {
            const float* k_rec = rec + u64(H) + (u64(h) * u64(U) + u64(u)) * u64(K);
            const float delta = rec[dv_off + (u64(h) * u64(U) + u64(u)) * u64(V) + v_row];
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) s_reg[c] = fmaf(delta, k_rec[c * 32u + lane], s_reg[c]);
        }
    }
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) s_ptr[c * 32u + lane] = s_reg[c];
}

// Device-position DSA Indexer scoring for unbounded >2K CUDA Graphs (`head_dim == 128`).
// Fixed grid: (64, rows, 1), Block: (128, 1, 1). Uses hardware `cvt.rn.f16x2.e4m3x2`!
struct nc_args_idx_dpos {
    u32 rows;
    u32 n_heads;
    u32 head_dim;
    u32 topk;
    u32 score_stride;
};
static_assert(sizeof(nc_args_idx_dpos) == 20, "nc_args_idx_dpos layout");

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_idx_scores_dpos(
    nc_args_idx_dpos args,
    const u32* __restrict__ pos_dev,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ k_cache,
    float* __restrict__ scores
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.y;
    if (row >= args.rows) return;
    const u32 seq_len = (*pos_dev) + row + 1u;
    if (seq_len <= args.topk) return;

    const u32 H = args.n_heads;
    const u64 k_stride = u64(args.head_dim) + 4u;
    const u8* __restrict__ q_row = q_fp8 + u64(row) * u64(H) * u64(args.head_dim);
    const float* __restrict__ w_row = weights + u64(row) * u64(H);

    __shared__ u32 s_q32[NC_MAX_IDX_HEADS * 32u];
    __shared__ float s_w[NC_MAX_IDX_HEADS];
    const u32 total_q32 = H * 32u;
    for (u32 i = tid; i < total_q32; i += 128u) {
        s_q32[i] = *reinterpret_cast<const u32*>(q_row + u64(i) * 4u);
    }
    if (tid < H) s_w[tid] = w_row[tid];
    __syncthreads();

    const u32 stride_keys = gridDim.x * 4u;
    for (u32 key_idx = blockIdx.x * 4u + warp; key_idx < seq_len; key_idx += stride_keys) {
        const u8* __restrict__ k_row = k_cache + u64(key_idx) * k_stride;
        const float k_scale = *reinterpret_cast<const float*>(k_row + 128u);
        const u32 k4 = nc_ld_cs_u32(reinterpret_cast<const u32*>(k_row + lane * 4u));
        const float2 kf0 = nc_e4m3x2_to_f2(u16(k4 & 0xFFFFu));
        const float2 kf1 = nc_e4m3x2_to_f2(u16(k4 >> 16u));

        float total = 0.0f;
        for (u32 h = 0u; h < H; ++h) {
            const u32 q4 = s_q32[h * 32u + lane];
            const float2 qf0 = nc_e4m3x2_to_f2(u16(q4 & 0xFFFFu));
            const float2 qf1 = nc_e4m3x2_to_f2(u16(q4 >> 16u));
            float dot = qf0.x * kf0.x;
            dot = fmaf(qf0.y, kf0.y, dot);
            dot = fmaf(qf1.x, kf1.x, dot);
            dot = fmaf(qf1.y, kf1.y, dot);
            dot = nc_warp_sum(dot);
            if (lane == 0u) {
                total = fmaf(s_w[h], fmaxf(0.0f, dot) * k_scale, total);
            }
        }
        if (lane == 0u) {
            scores[u64(row) * u64(args.score_stride) + key_idx] = total;
        }
    }
}

// Device-position 4-pass 8-bit radix top-k selection for unbounded >2K CUDA Graphs.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_idx_topk_dpos(
    nc_args_idx_dpos args,
    const u32* __restrict__ pos_dev,
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 seq_len = (*pos_dev) + row + 1u;
    if (seq_len <= args.topk) return;

    int32_t* __restrict__ dst = topk_out + u64(row) * u64(args.topk);
    const float* __restrict__ row_scores = scores + u64(row) * u64(args.score_stride);
    __shared__ u32 hist[256];
    __shared__ u32 s_prefix;
    __shared__ u32 s_remaining;

    if (tid == 0u) {
        s_prefix = 0u;
        s_remaining = args.topk;
    }
    __syncthreads();

    for (u32 pass = 0u; pass < 4u; ++pass) {
        const u32 shift = 24u - pass * 8u;
        const u32 prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        const u32 cur_prefix = s_prefix;
        hist[tid] = 0u;
        __syncthreads();
        for (u32 j = tid; j < seq_len; j += 256u) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            if ((ord & prefix_mask) == cur_prefix) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            u32 rem = s_remaining;
            u32 chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 cnt = hist[b];
                if (cnt < rem) { rem -= cnt; } else { chosen = u32(b); break; }
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const u32 thresh = s_prefix;
    const u32 eq_keep = s_remaining;
    const u32 total_gt = args.topk - eq_keep;

    __shared__ u32 s_gt_warp[8];
    __shared__ u32 s_eq_warp[8];
    __shared__ u32 s_gt_base;
    __shared__ u32 s_eq_base;
    if (tid == 0u) { s_gt_base = 0u; s_eq_base = 0u; }
    __syncthreads();

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);

    for (u32 base = 0u; base < seq_len; base += 256u) {
        const u32 j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < seq_len) {
            const u32 ord = nc_f32_to_ord(row_scores[j]);
            is_gt = (ord > thresh);
            is_eq = (ord == thresh);
        }
        const u32 gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        const u32 eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const u32 gt_in_warp = __popc(gt_ballot & lower_mask);
        const u32 eq_in_warp = __popc(eq_ballot & lower_mask);
        if (lane == 31u) {
            s_gt_warp[warp] = __popc(gt_ballot);
            s_eq_warp[warp] = __popc(eq_ballot);
        }
        __syncthreads();
        if (tid == 0u) {
            u32 g_sum = 0u, e_sum = 0u;
            for (u32 w = 0u; w < 8u; ++w) {
                const u32 gc = s_gt_warp[w];
                const u32 ec = s_eq_warp[w];
                s_gt_warp[w] = g_sum;
                s_eq_warp[w] = e_sum;
                g_sum += gc;
                e_sum += ec;
            }
            hist[0] = g_sum;
            hist[1] = e_sum;
        }
        __syncthreads();
        const u32 gt_pos = s_gt_base + s_gt_warp[warp] + gt_in_warp;
        const u32 eq_pos = s_eq_base + s_eq_warp[warp] + eq_in_warp;
        if (is_gt && gt_pos < total_gt) {
            dst[gt_pos] = int32_t(j);
        } else if (is_eq && eq_pos < eq_keep) {
            dst[total_gt + eq_pos] = int32_t(j);
        }
        __syncthreads();
        if (tid == 0u) {
            s_gt_base += hist[0];
            s_eq_base += hist[1];
        }
        __syncthreads();
    }
}


// ============================================================================
// Phase 4A: Track B cuBLASLt MXFP8 Dense Prefill + BQ=3 Dense Flash-MQA +
//           FP16 TC Split-K Decode MQA (cp.async L2::256B + exp2f)
// ============================================================================

struct nc_args_mxfp8_lt {
    u32 rows;
    u32 k;
    u32 sf_rows;
};
static_assert(sizeof(nc_args_mxfp8_lt) == 12, "nc_args_mxfp8_lt layout");

__device__ __forceinline__ u64 nc_mxfp8_lt_offset(u32 r, u32 g, u32 K) {
    const u64 tile = (u64(r) >> 7u) * u64(K >> 7u) + (u64(g) >> 2u);
    return 512ULL * tile + 16ULL * u64(r & 31u) + 4ULL * u64((r >> 5u) & 3u) + u64(g & 3u);
}

// Packs row-major UE8M0 scales `[rows, k/32]` into cuBLASLt 128x4 swizzled layout `[sf_rows, k/32]`.
// Grid: ((sf_rows * (k / 32)).div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_pack_mxfp8_scales_lt(
    nc_args_mxfp8_lt args,
    const u8* __restrict__ src_flat,
    u8* __restrict__ dst_lt
) {
    const u32 G = args.k >> 5u;
    const u64 total = u64(args.sf_rows) * u64(G);
    const u64 idx = u64(blockIdx.x) * u64(blockDim.x) + u64(threadIdx.x);
    if (idx >= total) return;
    const u32 r = u32(idx / G);
    const u32 g = u32(idx - u64(r) * u64(G));
    const u8 val = (r < args.rows) ? src_flat[u64(r) * u64(G) + u64(g)] : 0u;
    dst_lt[nc_mxfp8_lt_offset(r, g, args.k)] = val;
}

__device__ __forceinline__ u16 nc_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return u16(nc_f32_to_e4m3(lo)) | (u16(nc_f32_to_e4m3(hi)) << 8u);
#endif
}

// Fast vectorized FP32 `[rows, k]` -> E4M3 `[rows, k]` + cuBLASLt 128x4 swizzled UE8M0 scales.
// 4 threads per 32-element MX block -> each thread loads 2x float4 and writes uint2 E4M3.
// Grid: ((sf_rows * (k / 32)).div_ceil(64), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_quantize_f32_to_mxfp8_lt(
    nc_args_mxfp8_lt args,
    const float* __restrict__ src,
    u8* __restrict__ dst_fp8,
    u8* __restrict__ dst_scale_lt
) {
    const u32 G = args.k >> 5u;
    const u64 total_blks = u64(args.sf_rows) * u64(G);
    const u64 blk = u64(blockIdx.x) * u64(blockDim.x >> 2u) + u64(threadIdx.x >> 2u);
    const u32 sub = threadIdx.x & 3u;
    if (blk >= total_blks) return;

    const u32 r = u32(blk / G);
    const u32 g = u32(blk - u64(r) * u64(G));

    if (r >= args.rows) {
        if (sub == 0u) {
            dst_scale_lt[nc_mxfp8_lt_offset(r, g, args.k)] = 0u;
        }
        return;
    }

    const u64 base = u64(r) * u64(args.k) + u64(g) * 32u + u64(sub) * 8u;
    const float4 v0 = *reinterpret_cast<const float4*>(src + base);
    const float4 v1 = *reinterpret_cast<const float4*>(src + base + 4u);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);

    const u16 p0 = nc_f32x2_to_e4m3x2(v0.x * inv_scale, v0.y * inv_scale);
    const u16 p1 = nc_f32x2_to_e4m3x2(v0.z * inv_scale, v0.w * inv_scale);
    const u16 p2 = nc_f32x2_to_e4m3x2(v1.x * inv_scale, v1.y * inv_scale);
    const u16 p3 = nc_f32x2_to_e4m3x2(v1.z * inv_scale, v1.w * inv_scale);
    *reinterpret_cast<uint2*>(dst_fp8 + base) = make_uint2(
        u32(p0) | (u32(p1) << 16u),
        u32(p2) | (u32(p3) << 16u)
    );

    if (sub == 0u) {
        dst_scale_lt[nc_mxfp8_lt_offset(r, g, args.k)] = e8m0;
    }
}

// Vectorized BF16 -> FP32 conversion (`uint4` -> `2x float4`).
// Grid: (count.div_ceil(256 * 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_bf16_to_f32(
    nc_args_count args,
    const u16* __restrict__ src,
    float* __restrict__ dst
) {
    const u64 idx8 = (u64(blockIdx.x) * u64(blockDim.x) + u64(threadIdx.x)) * 8u;
    if (idx8 + 8u <= u64(args.count)) {
        const uint4 v = *reinterpret_cast<const uint4*>(src + idx8);
        *reinterpret_cast<float4*>(dst + idx8) = make_float4(
            nc_bf16_to_f32(u16(v.x & 0xFFFFu)),
            nc_bf16_to_f32(u16(v.x >> 16u)),
            nc_bf16_to_f32(u16(v.y & 0xFFFFu)),
            nc_bf16_to_f32(u16(v.y >> 16u))
        );
        *reinterpret_cast<float4*>(dst + idx8 + 4u) = make_float4(
            nc_bf16_to_f32(u16(v.z & 0xFFFFu)),
            nc_bf16_to_f32(u16(v.z >> 16u)),
            nc_bf16_to_f32(u16(v.w & 0xFFFFu)),
            nc_bf16_to_f32(u16(v.w >> 16u))
        );
    } else {
        for (u64 i = idx8; i < u64(args.count); ++i) {
            dst[i] = nc_bf16_to_f32(src[i]);
        }
    }
}

__device__ __forceinline__ void nc_cp_async_cg_16_l2_256(
    void* smem_ptr, const void* gmem_ptr, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %0, 0;\n"
        "  @p cp.async.cg.shared.global.L2::256B [%1], [%2], 16;\n"
        "  @!p st.shared.v4.u32 [%1], {0, 0, 0, 0};\n"
        "}\n"
        :: "r"(pred ? 1 : 0), "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void nc_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %0, 0;\n"
        "  @p cp.async.cg.shared.global [%1], [%2], 16;\n"
        "  @!p st.shared.v4.u32 [%1], {0, 0, 0, 0};\n"
        "}\n"
        :: "r"(pred ? 1 : 0), "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void nc_cp_async_ca_4(
    void* smem_ptr, const void* gmem_ptr, bool pred
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %0, 0;\n"
        "  @p cp.async.ca.shared.global [%1], [%2], 4;\n"
        "  @!p st.shared.u32 [%1], 0x7F7F7F7F;\n"
        "}\n"
        :: "r"(pred ? 1 : 0), "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    if (pred) *reinterpret_cast<u32*>(smem_ptr) = *reinterpret_cast<const u32*>(gmem_ptr);
    else *reinterpret_cast<u32*>(smem_ptr) = 0x7F7F7F7Fu;
#endif
}

__device__ __forceinline__ void nc_cp_async_cg_16_u(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void nc_cp_async_cg_16_l2_256_u(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void nc_cp_async_ca_4_u(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<u32*>(smem_ptr) = *reinterpret_cast<const u32*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void nc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" :: : "memory");
#endif
}

template <int N>
__device__ __forceinline__ void nc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ u32 nc_cvt_e4m3x2_to_f16x2_u32(u16 raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    u32 out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw2));
    return out;
#else
    const __half2 h2 = __floats2half2_rn(nc_e4m3_to_f32(raw2 & 0xFFu), nc_e4m3_to_f32(raw2 >> 8u));
    return *reinterpret_cast<const u32*>(&h2);
#endif
}

__device__ __forceinline__ void nc_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ u32 nc_pack_f16x2_rn(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const u32*>(&h2);
}

// Zero-barrier 1-warp BK=16 FP8->FP16 TC attention core (`exp2f`, in-register P & vs_rel).
template <int Q_STRIDE>
__device__ __forceinline__ void nc_mqa_w1_bk16_step(
    const __half (*s_Q)[Q_STRIDE],
    const u8 (*s_KV_cur)[NC_FP8_KV_ROW_BYTES],
    u32 valid_mask,
    float qk_scale_log2,
    u32 g, u32 r,
    float& m0, float& m1, float& l0, float& l1,
    float (&o_acc)[32][4]
) {
    float acc_g0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc_g1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) {
        const u32 d0 = ks * 16u;
        const u32 a0 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r     ]);
        const u32 a1 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r     ]);
        const u32 a2 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r + 8u]);
        const u32 a3 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r + 8u]);
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; ++nt) {
            const u8* kp = s_KV_cur[nt * 8u + g] + d0 + 2u * r;
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(kp));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(kp + 8u));
            nc_mma_m16n8k16_f16(acc_g0[nt][0], acc_g0[nt][1], acc_g0[nt][2], acc_g0[nt][3],
                                a0, a1, a2, a3, b0, b1);
        }
    }

    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) {
        const u32 d0 = 128u + ks * 16u;
        const u32 a0 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r     ]);
        const u32 a1 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r     ]);
        const u32 a2 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r + 8u]);
        const u32 a3 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r + 8u]);
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; ++nt) {
            const u8* kp = s_KV_cur[nt * 8u + g] + d0 + 2u * r;
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(kp));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(kp + 8u));
            nc_mma_m16n8k16_f16(acc_g1[nt][0], acc_g1[nt][1], acc_g1[nt][2], acc_g1[nt][3],
                                a0, a1, a2, a3, b0, b1);
        }
    }

    float s[2][4];
    float vs0_k[2][2], vs1_k[2][2];
    float mx0 = -3.402823466e+38f, mx1 = -3.402823466e+38f;
    float vm0 = 0.0f, vm1 = 0.0f;
    #pragma unroll
    for (u32 nt = 0u; nt < 2u; ++nt) {
        const u32 kc0 = nt * 8u + 2u * r;
        const u32 kc1 = kc0 + 1u;
        const bool ok0 = ((valid_mask >> kc0) & 1u) != 0u;
        const bool ok1 = ((valid_mask >> kc1) & 1u) != 0u;
        const float4 sc0 = *reinterpret_cast<const float4*>(s_KV_cur[kc0] + 512u);
        const float4 sc1 = *reinterpret_cast<const float4*>(s_KV_cur[kc1] + 512u);
        vs0_k[nt][0] = ok0 ? sc0.z : 0.0f;
        vs0_k[nt][1] = ok1 ? sc1.z : 0.0f;
        vs1_k[nt][0] = ok0 ? sc0.w : 0.0f;
        vs1_k[nt][1] = ok1 ? sc1.w : 0.0f;
        vm0 = fmaxf(vm0, fmaxf(vs0_k[nt][0], vs0_k[nt][1]));
        vm1 = fmaxf(vm1, fmaxf(vs1_k[nt][0], vs1_k[nt][1]));

        const float k00 = sc0.x * qk_scale_log2, k01 = sc0.y * qk_scale_log2;
        const float k10 = sc1.x * qk_scale_log2, k11 = sc1.y * qk_scale_log2;
        s[nt][0] = ok0 ? fmaf(acc_g0[nt][0], k00, acc_g1[nt][0] * k01) : -3.402823466e+38f;
        s[nt][1] = ok1 ? fmaf(acc_g0[nt][1], k10, acc_g1[nt][1] * k11) : -3.402823466e+38f;
        s[nt][2] = ok0 ? fmaf(acc_g0[nt][2], k00, acc_g1[nt][2] * k01) : -3.402823466e+38f;
        s[nt][3] = ok1 ? fmaf(acc_g0[nt][3], k10, acc_g1[nt][3] * k11) : -3.402823466e+38f;
        mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }

    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
    vm0 = fmaxf(vm0, __shfl_xor_sync(0xFFFFFFFFu, vm0, 1));
    vm0 = fmaxf(vm0, __shfl_xor_sync(0xFFFFFFFFu, vm0, 2));
    vm1 = fmaxf(vm1, __shfl_xor_sync(0xFFFFFFFFu, vm1, 1));
    vm1 = fmaxf(vm1, __shfl_xor_sync(0xFFFFFFFFu, vm1, 2));

    const float mn0 = fmaxf(m0, mx0);
    const float mn1 = fmaxf(m1, mx1);
    const float eo0 = (m0 == -3.402823466e+38f || mn0 == -3.402823466e+38f) ? 0.0f : exp2f(m0 - mn0);
    const float eo1 = (m1 == -3.402823466e+38f || mn1 == -3.402823466e+38f) ? 0.0f : exp2f(m1 - mn1);
    const float inv_vm0 = (vm0 > 0.0f) ? (1.0f / vm0) : 0.0f;
    const float inv_vm1 = (vm1 > 0.0f) ? (1.0f / vm1) : 0.0f;

    float ls0 = 0.0f, ls1 = 0.0f;
    u32 pa0[4], pa1[4];
    #pragma unroll
    for (u32 nt = 0u; nt < 2u; ++nt) {
        const float p0 = (s[nt][0] == -3.402823466e+38f) ? 0.0f : exp2f(s[nt][0] - mn0);
        const float p1 = (s[nt][1] == -3.402823466e+38f) ? 0.0f : exp2f(s[nt][1] - mn0);
        const float p2 = (s[nt][2] == -3.402823466e+38f) ? 0.0f : exp2f(s[nt][2] - mn1);
        const float p3 = (s[nt][3] == -3.402823466e+38f) ? 0.0f : exp2f(s[nt][3] - mn1);
        ls0 += p0 + p1;
        ls1 += p2 + p3;
        const float r00 = vs0_k[nt][0] * inv_vm0, r01 = vs0_k[nt][1] * inv_vm0;
        const float r10 = vs1_k[nt][0] * inv_vm1, r11 = vs1_k[nt][1] * inv_vm1;
        pa0[nt * 2u + 0u] = nc_pack_f16x2_rn(p0 * r00, p1 * r01);
        pa0[nt * 2u + 1u] = nc_pack_f16x2_rn(p2 * r00, p3 * r01);
        pa1[nt * 2u + 0u] = nc_pack_f16x2_rn(p0 * r10, p1 * r11);
        pa1[nt * 2u + 1u] = nc_pack_f16x2_rn(p2 * r10, p3 * r11);
    }
    ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
    ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
    ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
    ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
    l0 = fmaf(l0, eo0, ls0);
    l1 = fmaf(l1, eo1, ls1);
    m0 = mn0;
    m1 = mn1;

    #pragma unroll
    for (u32 dt = 0u; dt < 32u; ++dt) {
        const bool g1 = (dt >= 16u);
        const u32* pa = g1 ? pa1 : pa0;
        const float vm = g1 ? vm1 : vm0;
        const u32 vc = 256u + dt * 8u + g;
        const u16 vp0 = u16(s_KV_cur[2u * r     ][vc]) | (u16(s_KV_cur[2u * r + 1u][vc]) << 8u);
        const u16 vp1 = u16(s_KV_cur[8u + 2u * r][vc]) | (u16(s_KV_cur[8u + 2u * r + 1u][vc]) << 8u);
        float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
        nc_mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa[0], pa[1], pa[2], pa[3],
                            nc_cvt_e4m3x2_to_f16x2_u32(vp0), nc_cvt_e4m3x2_to_f16x2_u32(vp1));
        o_acc[dt][0] = fmaf(pv0, vm, o_acc[dt][0] * eo0);
        o_acc[dt][1] = fmaf(pv1, vm, o_acc[dt][1] * eo0);
        o_acc[dt][2] = fmaf(pv2, vm, o_acc[dt][2] * eo1);
        o_acc[dt][3] = fmaf(pv3, vm, o_acc[dt][3] * eo1);
    }
}

// Dense causal BQ=3 Flash-MQA prefill (3 warps = 3 query rows sharing 1 double-buffered KV tile).
// Static SMEM: 16,896 + 24,576 = 41,472 B <= 49,152 B -> 2 CTAs/SM = 6 warps/SM, 0 dynamic SMEM.
// Grid: (rows.div_ceil(3), 1, 1), Block: (96, 1, 1).
extern "C" __global__ void __launch_bounds__(96, 2) kernel_nemochonk_mqa_fp8_attn_dense_bq3(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    float* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 BK = 16u;
    constexpr u32 BQ = 3u;
    const float scale_log2 = args.scale * 1.4426950408889634f;

    __align__(16) __shared__ u8 s_KV[2][BK][NC_FP8_KV_ROW_BYTES]; // 16,896 B
    __align__(16) __shared__ __half s_Q[BQ][16][256];             // 24,576 B

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 r = lane & 3u;

    const u32 t0 = blockIdx.x * BQ;
    const u32 t_w = t0 + warp;
    const bool t_valid = (t_w < args.rows);
    const u32 max_valid_w = t_valid ? (args.pos0 + t_w) : 0u;
    const u32 last_t = (t0 + BQ - 1u < args.rows) ? (t0 + BQ - 1u) : (args.rows - 1u);
    const u32 n_keys_blk = args.pos0 + last_t + 1u;

    float qk_scale_log2 = 0.0f;
    if (t_valid) {
        const float* q_base = q + u64(t_w) * 4096u;
        float local_amax = 0.0f;
        #pragma unroll
        for (u32 idx = lane; idx < 4096u; idx += 32u) {
            local_amax = fmaxf(local_amax, fabsf(q_base[idx]));
        }
        const float q_amax = nc_warp_max_all(local_amax);
        const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
        const float inv_q_scale = 1.0f / q_scale;
        qk_scale_log2 = q_scale * scale_log2;
        #pragma unroll
        for (u32 idx = lane; idx < 4096u; idx += 32u) {
            s_Q[warp][idx >> 8u][idx & 255u] = __float2half(q_base[idx] * inv_q_scale);
        }
    }

    auto issue_kv_blk = [&](u32 st, u32 kb) {
        #pragma unroll
        for (u32 ki = warp; ki < BK; ki += BQ) {
            const u32 pos = kb + ki;
            const bool ok = (pos < n_keys_blk);
            const u8* src_row = ok ? (kv_cache + u64(pos) * u64(NC_FP8_KV_ROW_BYTES)) : kv_cache;
            nc_cp_async_cg_16_l2_256(&s_KV[st][ki][lane * 16u], src_row + lane * 16u, ok);
            if (lane == 0u) {
                nc_cp_async_cg_16(&s_KV[st][ki][512u], src_row + 512u, ok);
            }
        }
    };

    float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f, l0 = 0.0f, l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (u32 dt = 0u; dt < 32u; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    if (n_keys_blk > 0u) {
        issue_kv_blk(0u, 0u);
        nc_cp_async_commit();
    }
    __syncthreads();

    for (u32 k_base = 0u; k_base < n_keys_blk; k_base += BK) {
        const u32 cur = (k_base >> 4u) & 1u;
        const u32 nxt = cur ^ 1u;
        if (k_base + BK < n_keys_blk) {
            issue_kv_blk(nxt, k_base + BK);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        if (t_valid && k_base <= max_valid_w) {
            const u32 rem = max_valid_w - k_base + 1u;
            const u32 vmask = (rem >= BK) ? 0xFFFFu : ((1u << rem) - 1u);
            nc_mqa_w1_bk16_step<256>(s_Q[warp], s_KV[cur], vmask, qk_scale_log2, g, r, m0, m1, l0, l1, o_acc);
        }
        __syncthreads();
    }

    if (t_valid) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* o0 = out + (u64(t_w) * 16u + u64(g)) * 256u;
        float* o1 = o0 + 8u * 256u;
        #pragma unroll
        for (u32 dt = 0u; dt < 32u; ++dt) {
            const u32 col = dt * 8u + 2u * r;
            *reinterpret_cast<float2*>(o0 + col) = make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            *reinterpret_cast<float2*>(o1 + col) = make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
#else
    (void)args; (void)q; (void)kv_cache; (void)out;
#endif
}

// FP16 Tensor-Core Split-K Decode MQA (`n_heads == 16`, `head_dim == 256`, `BK == 32`, 4 warps).
// Static SMEM: 47,256 B <= 49,152 B -> cp.async L2::256B + m16n8k16.f16 + exp2f!
// Grid: (rows, splits, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_mqa_sharedkv_fp8_tc_splitk(
    nc_args_mqa_sharedkv args,
    u32 batched,
    const u32* __restrict__ positions,
    const float* __restrict__ q,
    const void* __restrict__ kv_cache_arg,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_ml
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 BK = 32u;
    constexpr float LN2_SCALE = 0.6931471805599453f;
    const float scale_log2 = args.scale * 1.4426950408889634f;

    const u32 row = blockIdx.x;
    const u32 sp = blockIdx.y;
    const u32 num_splits = gridDim.y;
    if (row >= args.rows) return;

    const u8* kv_cache = static_cast<const u8*>(kv_cache_arg);
    u32 pos;
    if (batched) {
        const nc_batch_row rm = reinterpret_cast<const nc_batch_row*>(positions)[row];
        pos = rm.pos;
        kv_cache = reinterpret_cast<const u8*>(static_cast<const u64*>(kv_cache_arg)[rm.sess_idx]);
    } else {
        pos = (args.use_pos_dev ? positions[0] + args.pos_offset : args.pos0) + row;
    }

    const u32 seq_len = pos + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 eff_topk = dense ? seq_len : args.topk;

    const u32 total_tiles = (eff_topk + BK - 1u) / BK;
    const u32 tiles_per_split = (total_tiles + num_splits - 1u) / num_splits;
    const u32 tile_beg = sp * tiles_per_split;
    const u32 tile_end = (tile_beg + tiles_per_split < total_tiles) ? (tile_beg + tiles_per_split) : total_tiles;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 r = lane & 3u;

    if (tile_beg >= tile_end) {
        if (tid < 16u) {
            const u64 slot = (u64(row) * 16u + u64(tid)) * u64(num_splits) + u64(sp);
            partial_ml[2u * slot] = -INFINITY;
            partial_ml[2u * slot + 1u] = 0.0f;
        }
        return;
    }

    __align__(16) __shared__ u8 s_KV[2][BK][NC_FP8_KV_ROW_BYTES]; // 33,792 B
    __align__(16) __shared__ __half s_Q[16][264];                 //  8,448 B
    __align__(16) __shared__ __half s_P0[16][40];                 //  1,280 B
    __align__(16) __shared__ __half s_P1[16][40];                 //  1,280 B
    __shared__ float s_S[16][BK];                                 //  2,048 B
    __shared__ u8 s_valid[2][BK];                                 //     64 B
    __shared__ float s_vs0_rel[BK];                               //    128 B
    __shared__ float s_vs1_rel[BK];                               //    128 B
    __shared__ float s_alpha[16];                                 //     64 B
    __shared__ float s_qmax[4];                                   //     16 B
    __shared__ float s_vs_max[2];                                 //      8 B

    const float* q_base = q + u64(row) * 4096u;
    float local_amax = 0.0f;
    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        local_amax = fmaxf(local_amax, fabsf(q_base[idx]));
    }
    local_amax = nc_warp_max_all(local_amax);
    if (lane == 0u) s_qmax[warp] = local_amax;
    __syncthreads();

    const float q_amax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    const float inv_q_scale = 1.0f / q_scale;
    const float qk_scale = q_scale * scale_log2;

    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        s_Q[idx >> 8u][idx & 255u] = __float2half(q_base[idx] * inv_q_scale);
    }

    const int32_t* idx_row = topk_indices + u64(row) * u64(args.topk);
    auto issue_kv = [&](u32 st, u32 kb) {
        #pragma unroll
        for (u32 ri = 0u; ri < 8u; ++ri) {
            const u32 k_local = warp * 8u + ri;
            const u32 k_abs = kb + k_local;
            const int32_t key = (k_abs < eff_topk) ? (dense ? int32_t(k_abs) : __ldg(idx_row + k_abs)) : -1;
            const bool ok = (key >= 0 && u32(key) < seq_len);
            if (lane == 0u) s_valid[st][k_local] = ok ? 1u : 0u;
            const u8* src_row = ok ? (kv_cache + u64(u32(key)) * u64(NC_FP8_KV_ROW_BYTES)) : kv_cache;
            nc_cp_async_cg_16_l2_256(&s_KV[st][k_local][lane * 16u], src_row + lane * 16u, ok);
            if (lane == 0u) {
                nc_cp_async_cg_16(&s_KV[st][k_local][512u], src_row + 512u, ok);
            }
        }
    };

    float m_i[4] = {-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[8][4];
    #pragma unroll
    for (u32 nt = 0u; nt < 8u; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    issue_kv(0u, tile_beg * BK);
    nc_cp_async_commit();
    __syncthreads();

    for (u32 ti = tile_beg; ti < tile_end; ++ti) {
        const u32 cur = (ti - tile_beg) & 1u;
        const u32 nxt = cur ^ 1u;
        if (ti + 1u < tile_end) {
            issue_kv(nxt, (ti + 1u) * BK);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        const u32 k_off = warp * 8u;
        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const u8* k_row_ptr = s_KV[cur][k_off + g];

        #pragma unroll
        for (u32 ks = 0u; ks < 8u; ++ks) {
            const u32 d0 = ks * 16u;
            const u32 a0 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r     ]);
            const u32 a1 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r     ]);
            const u32 a2 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r + 8u]);
            const u32 a3 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r + 8u]);
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r + 8u));
            nc_mma_m16n8k16_f16(acc_g0[0], acc_g0[1], acc_g0[2], acc_g0[3], a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (u32 ks = 0u; ks < 8u; ++ks) {
            const u32 d0 = 128u + ks * 16u;
            const u32 a0 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r     ]);
            const u32 a1 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r     ]);
            const u32 a2 = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r + 8u]);
            const u32 a3 = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r + 8u]);
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r + 8u));
            nc_mma_m16n8k16_f16(acc_g1[0], acc_g1[1], acc_g1[2], acc_g1[3], a0, a1, a2, a3, b0, b1);
        }

        const u32 kc0 = k_off + 2u * r;
        const u32 kc1 = kc0 + 1u;
        const float* sc_c0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512u);
        const float* sc_c1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512u);
        const float ks0_0 = sc_c0[0] * qk_scale, ks1_0 = sc_c0[1] * qk_scale;
        const float ks0_1 = sc_c1[0] * qk_scale, ks1_1 = sc_c1[1] * qk_scale;
        const bool v0 = (s_valid[cur][kc0] != 0u);
        const bool v1 = (s_valid[cur][kc1] != 0u);

        s_S[g     ][kc0] = v0 ? fmaf(acc_g0[0], ks0_0, acc_g1[0] * ks1_0) : -3.402823466e+38f;
        s_S[g     ][kc1] = v1 ? fmaf(acc_g0[1], ks0_1, acc_g1[1] * ks1_1) : -3.402823466e+38f;
        s_S[g + 8u][kc0] = v0 ? fmaf(acc_g0[2], ks0_0, acc_g1[2] * ks1_0) : -3.402823466e+38f;
        s_S[g + 8u][kc1] = v1 ? fmaf(acc_g0[3], ks0_1, acc_g1[3] * ks1_1) : -3.402823466e+38f;

        if (warp == 0u) {
            const float vs0 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520u) : 0.0f;
            const float vmax0 = nc_warp_max_all(vs0);
            s_vs0_rel[lane] = (vmax0 > 0.0f) ? (vs0 / vmax0) : 0.0f;
            if (lane == 0u) s_vs_max[0] = vmax0;
        } else if (warp == 1u) {
            const float vs1 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 524u) : 0.0f;
            const float vmax1 = nc_warp_max_all(vs1);
            s_vs1_rel[lane] = (vmax1 > 0.0f) ? (vs1 / vmax1) : 0.0f;
            if (lane == 0u) s_vs_max[1] = vmax1;
        }
        __syncthreads();

        const float rel0 = s_vs0_rel[lane];
        const float rel1 = s_vs1_rel[lane];
        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            const u32 h = warp * 4u + hi;
            const float score = s_S[h][lane];
            const float tile_max = nc_warp_max_all(score);
            const float m_new = fmaxf(m_i[hi], tile_max);
            const float alpha = (m_i[hi] == -3.402823466e+38f || m_new == -3.402823466e+38f)
                ? 0.0f : exp2f(m_i[hi] - m_new);
            const float p = (score == -3.402823466e+38f) ? 0.0f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + nc_warp_sum_all(p);
            m_i[hi] = m_new;
            if (lane == 0u) s_alpha[h] = alpha;
            s_P0[h][lane] = __float2half(p * rel0);
            s_P1[h][lane] = __float2half(p * rel1);
        }
        __syncthreads();

        const u32 v_group = warp >> 1u;
        const __half (*s_P)[40] = (v_group == 0u) ? s_P0 : s_P1;
        const float vs_max = s_vs_max[v_group];
        const float alpha0 = s_alpha[g];
        const float alpha1 = s_alpha[g + 8u];

        const u32 pa0_0 = *reinterpret_cast<const u32*>(&s_P[g     ][2u * r      ]);
        const u32 pa1_0 = *reinterpret_cast<const u32*>(&s_P[g + 8u][2u * r      ]);
        const u32 pa2_0 = *reinterpret_cast<const u32*>(&s_P[g     ][2u * r +  8u]);
        const u32 pa3_0 = *reinterpret_cast<const u32*>(&s_P[g + 8u][2u * r +  8u]);
        const u32 pa0_1 = *reinterpret_cast<const u32*>(&s_P[g     ][16u + 2u * r     ]);
        const u32 pa1_1 = *reinterpret_cast<const u32*>(&s_P[g + 8u][16u + 2u * r     ]);
        const u32 pa2_1 = *reinterpret_cast<const u32*>(&s_P[g     ][16u + 2u * r + 8u]);
        const u32 pa3_1 = *reinterpret_cast<const u32*>(&s_P[g + 8u][16u + 2u * r + 8u]);

        const u32 v_col_base = 256u + warp * 64u + g;
        #pragma unroll
        for (u32 nt = 0u; nt < 8u; ++nt) {
            const u32 vc = v_col_base + nt * 8u;
            float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
            {
                const u16 vp0 = u16(s_KV[cur][2u * r     ][vc]) | (u16(s_KV[cur][2u * r + 1u][vc]) << 8u);
                const u16 vp1 = u16(s_KV[cur][2u * r + 8u][vc]) | (u16(s_KV[cur][2u * r + 9u][vc]) << 8u);
                nc_mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_0, pa1_0, pa2_0, pa3_0,
                                    nc_cvt_e4m3x2_to_f16x2_u32(vp0), nc_cvt_e4m3x2_to_f16x2_u32(vp1));
            }
            {
                const u16 vp0 = u16(s_KV[cur][16u + 2u * r     ][vc]) | (u16(s_KV[cur][16u + 2u * r + 1u][vc]) << 8u);
                const u16 vp1 = u16(s_KV[cur][16u + 2u * r + 8u][vc]) | (u16(s_KV[cur][16u + 2u * r + 9u][vc]) << 8u);
                nc_mma_m16n8k16_f16(pv0, pv1, pv2, pv3, pa0_1, pa1_1, pa2_1, pa3_1,
                                    nc_cvt_e4m3x2_to_f16x2_u32(vp0), nc_cvt_e4m3x2_to_f16x2_u32(vp1));
            }
            o_acc[nt][0] = fmaf(pv0, vs_max, o_acc[nt][0] * alpha0);
            o_acc[nt][1] = fmaf(pv1, vs_max, o_acc[nt][1] * alpha0);
            o_acc[nt][2] = fmaf(pv2, vs_max, o_acc[nt][2] * alpha1);
            o_acc[nt][3] = fmaf(pv3, vs_max, o_acc[nt][3] * alpha1);
        }
        __syncthreads();
    }

    // Store partial m (natural log), l, and unnormalized FP32 O in shiso's [rows, 16, splits, ...] layout.
    if (lane == 0u) {
        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            const u32 h = warp * 4u + hi;
            const u64 slot = (u64(row) * 16u + u64(h)) * u64(num_splits) + u64(sp);
            partial_ml[2u * slot] = (m_i[hi] == -3.402823466e+38f) ? -INFINITY : (m_i[hi] * LN2_SCALE);
            partial_ml[2u * slot + 1u] = l_i[hi];
        }
    }
    const u64 slot0 = (u64(row) * 16u + u64(g)) * u64(num_splits) + u64(sp);
    const u64 slot1 = (u64(row) * 16u + u64(g + 8u)) * u64(num_splits) + u64(sp);
    float* o_dst0 = partial_acc + slot0 * 256u;
    float* o_dst1 = partial_acc + slot1 * 256u;
    #pragma unroll
    for (u32 nt = 0u; nt < 8u; ++nt) {
        const u32 col = warp * 64u + nt * 8u + 2u * r;
        *reinterpret_cast<float2*>(o_dst0 + col) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        *reinterpret_cast<float2*>(o_dst1 + col) = make_float2(o_acc[nt][2], o_acc[nt][3]);
    }
#else
    (void)args; (void)batched; (void)positions; (void)q; (void)kv_cache_arg;
    (void)topk_indices; (void)partial_acc; (void)partial_ml;
#endif
}


// ============================================================================
// Phase 4B: Chunk-16 TF32 WY GDP Prefill + Blackwell QMMA.SF Sparse MoE Prefill
// ============================================================================

struct nc_args_gdp_wy {
    u32 rows;
    u32 num_chunks;
    float eps;
    float q_scale;
    u32 t_off;
    u32 _pad;
};
static_assert(sizeof(nc_args_gdp_wy) == 24, "nc_args_gdp_wy layout");

__device__ __forceinline__ u32 nc_f32_to_tf32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void nc_mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Chunk-16 TF32 WY Prep for Gated DeltaProduct (`n_heads == 24`, `qk_dim == 128`, `v_dim == 64`, `H == 3`).
// Static SMEM = 44,032 B <= 49,152 B -> 2 CTAs/SM, 0 dynamic SMEM.
// Grid: (num_chunks, 24, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_gdp_wy_prep_chunk16(
    nc_args_gdp_wy args,
    const float* __restrict__ q_in,       // [rows, 24, 128]
    const float* __restrict__ k_in,       // [rows, 24, 3, 128]
    const float* __restrict__ v_in,       // [rows, 24, 3, 64]
    const float* __restrict__ decay_in,   // [rows, 24]
    const float* __restrict__ beta_in,    // [rows, 24, 3]
    const u16* __restrict__ a_log,        // [24]
    const u16* __restrict__ dt_bias,      // [24]
    float* __restrict__ d_W,              // [24 * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,        // [24 * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,        // [24 * num_chunks, 4, 48, 16] (blocked U2)
    float* __restrict__ d_Q_dec,          // [24 * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,         // [24 * num_chunks, 16, 48]
    float* __restrict__ d_g_end           // [24 * num_chunks]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 N_HEADS = 24u;
    constexpr u32 K_DIM   = 128u;
    constexpr u32 V_DIM   = 64u;
    constexpr u32 H_STEPS = 3u;
    constexpr u32 B       = 16u;
    constexpr u32 M       = 48u;

    const u32 c = blockIdx.x;
    const u32 head = blockIdx.y;
    if (c >= args.num_chunks || head >= N_HEADS) return;

    const u32 tid  = threadIdx.x; // 0..127 (4 warps)
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;  // 0..7
    const u32 r    = lane & 3u;   // 0..3

    const u32 c_off = c * B;
    const u32 t0 = args.t_off + c_off;
    const u32 b_act = (args.rows > c_off) ? ((args.rows - c_off < B) ? (args.rows - c_off) : B) : 0u;
    const u64 chunk_id = u64(head) * u64(args.num_chunks) + u64(c);

    __shared__ float s_K[M][132];   // 25,344 B (reused for V_tilde[48][68] at end)
    __shared__ float s_T[M][52];    //  9,984 B (L -> in-place T = (I+L)^-1)
    __shared__ union {
        float Q[B][132];            //  8,448 B
        float L_pack[M * (M - 1) / 2]; // 4,512 B
    } s_QL;
    __shared__ float s_gamma[B];    //     64 B
    __shared__ float s_beta[M];     //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47]
    if (tid == 0u) {
        const float a_neg_exp = -expf(nc_bf16_to_f32(a_log[head]));
        const float dt_b = nc_bf16_to_f32(dt_bias[head]);
        float acc = 0.0f;
        for (u32 tau = 0u; tau < B; ++tau) {
            if (tau < b_act) {
                const float d_raw = decay_in[u64(t0 + tau) * N_HEADS + head] + dt_b;
                const float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                acc += a_neg_exp * sp;
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        const u32 tau = tid / 3u;
        const u32 hr = tid - tau * 3u;
        if (tau < b_act) {
            const float br = beta_in[(u64(t0 + tau) * N_HEADS + head) * H_STEPS + hr];
            s_beta[tid] = nc_sigmoid(br);
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Load & L2-normalize K[48, 128] -> s_K[48][132]
    #pragma unroll
    for (u32 ri = 0u; ri < 12u; ++ri) {
        const u32 i = warp * 12u + ri;
        const u32 tau = i / 3u;
        const u32 hr = i - tau * 3u;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (tau < b_act) {
            const float* kp = k_in + ((u64(t0 + tau) * N_HEADS + head) * H_STEPS + hr) * K_DIM + lane * 4u;
            const float4 kv = *reinterpret_cast<const float4*>(kp);
            const float ss = nc_warp_sum_all(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float inv = rsqrtf(ss + args.eps);
            k0 = kv.x * inv; k1 = kv.y * inv; k2 = kv.z * inv; k3 = kv.w * inv;
        }
        s_K[i][lane * 4u + 0u] = k0;
        s_K[i][lane * 4u + 1u] = k1;
        s_K[i][lane * 4u + 2u] = k2;
        s_K[i][lane * 4u + 3u] = k3;
    }

    // 3. Load & L2-normalize Q[16, 128] -> s_QL.Q[16][132], and write d_Q_dec[16, 128]
    float* q_dec_out = d_Q_dec + chunk_id * u64(B * K_DIM);
    #pragma unroll
    for (u32 ri = 0u; ri < 4u; ++ri) {
        const u32 tau = warp * 4u + ri;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float dec = 0.0f;
        if (tau < b_act) {
            const float* qp = q_in + (u64(t0 + tau) * N_HEADS + head) * K_DIM + lane * 4u;
            const float4 qv = *reinterpret_cast<const float4*>(qp);
            const float ss = nc_warp_sum_all(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float inv = rsqrtf(ss + args.eps) * args.q_scale;
            q0 = qv.x * inv; q1 = qv.y * inv; q2 = qv.z * inv; q3 = qv.w * inv;
            dec = expf(s_gamma[tau]);
        }
        s_QL.Q[tau][lane * 4u + 0u] = q0;
        s_QL.Q[tau][lane * 4u + 1u] = q1;
        s_QL.Q[tau][lane * 4u + 2u] = q2;
        s_QL.Q[tau][lane * 4u + 3u] = q3;
        *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4u) =
            make_float4(q0 * dec, q1 * dec, q2 * dec, q3 * dec);
    }
    __syncthreads();

    // 4. Compute M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T))
    float* m_attn_out = d_M_attn + chunk_id * u64(B * M);
    for (u32 nt = warp; nt < 6u; nt += 4u) {
        const u32 n0 = nt * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < 16u; ++ks) {
            const u32 k0 = ks * 8u;
            const u32 a0 = nc_f32_to_tf32(s_QL.Q[g     ][k0 + r     ]);
            const u32 a1 = nc_f32_to_tf32(s_QL.Q[g + 8u][k0 + r     ]);
            const u32 a2 = nc_f32_to_tf32(s_QL.Q[g     ][k0 + r + 4u]);
            const u32 a3 = nc_f32_to_tf32(s_QL.Q[g + 8u][k0 + r + 4u]);
            const u32 b0 = nc_f32_to_tf32(s_K[n0 + g][k0 + r     ]);
            const u32 b1 = nc_f32_to_tf32(s_K[n0 + g][k0 + r + 4u]);
            nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const u32 col0 = n0 + 2u * r;
        const u32 col1 = col0 + 1u;
        const u32 row0 = g;
        const u32 row1 = g + 8u;
        const float g_c0 = s_gamma[col0 / 3u];
        const float g_c1 = s_gamma[col1 / 3u];
        const float m00 = (col0 <= 3u * row0 + 2u) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        const float m01 = (col1 <= 3u * row0 + 2u) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        const float m10 = (col0 <= 3u * row1 + 2u) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        const float m11 = (col1 <= 3u * row1 + 2u) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
        *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
    }

    // 5. Strictly lower L[48, 48] + identity diagonal in s_T[48][52] (12 lower-tri 16x8 tiles -> 3/warp)
    for (u32 idx = tid; idx < M * M; idx += 128u) {
        const u32 i = idx / M;
        const u32 j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr u8 LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr u8 LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (u32 ti = 0u; ti < 3u; ++ti) {
        const u32 t_idx = warp * 3u + ti;
        const u32 m0 = u32(LT_MT[t_idx]) * 16u;
        const u32 n0 = u32(LT_NT[t_idx]) * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < 16u; ++ks) {
            const u32 k0 = ks * 8u;
            const u32 a0 = nc_f32_to_tf32(s_K[m0 + g     ][k0 + r     ]);
            const u32 a1 = nc_f32_to_tf32(s_K[m0 + g + 8u][k0 + r     ]);
            const u32 a2 = nc_f32_to_tf32(s_K[m0 + g     ][k0 + r + 4u]);
            const u32 a3 = nc_f32_to_tf32(s_K[m0 + g + 8u][k0 + r + 4u]);
            const u32 b0 = nc_f32_to_tf32(s_K[n0 + g     ][k0 + r     ]);
            const u32 b1 = nc_f32_to_tf32(s_K[n0 + g     ][k0 + r + 4u]);
            nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const u32 row0 = m0 + g, row1 = m0 + g + 8u;
        const u32 col0 = n0 + 2u * r, col1 = col0 + 1u;
        const float gc0 = s_gamma[col0 / 3u], gc1 = s_gamma[col1 / 3u];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact in-place unit-lower-triangular inversion: s_T <- (I + L)^-1 (1-warp-per-column right-looking)
    for (u32 idx = tid; idx < M * M; idx += 128u) {
        const u32 i = idx / M;
        const u32 p = idx - i * M;
        if (p < i) {
            const u32 col_base = (p * (95u - p)) >> 1u;
            s_QL.L_pack[col_base + (i - p - 1u)] = s_T[i][p];
        }
    }
    __syncthreads();
    {
        const u32 i0 = lane;
        const u32 i1 = lane + 32u;
        for (u32 ci = 0u; ci < 12u; ++ci) {
            const u32 j = (ci & 1u) ? (ci * 4u + (3u - warp)) : (ci * 4u + warp);
            if (j < M - 1u) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                u32 col_base = (j * (95u - j)) >> 1u;
                for (u32 p = j; p < M - 1u; ++p) {
                    const float own = (p < 32u) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xFFFFFFFFu, own, p & 31u);
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1u;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1u - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
    }
    __syncthreads();

    // 7. Write d_K_end_T[128, 48] = exp(Gamma[15] - Gamma[i/3]) * s_K[i, k]
    float* k_end_t_out = d_K_end_T + chunk_id * u64(K_DIM * M);
    const float gamma_end = s_gamma[B - 1u];
    const float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3u]);
    const float k_end_sc1 = (lane < 16u) ? expf(gamma_end - s_gamma[(lane + 32u) / 3u]) : 0.0f;
    #pragma unroll
    for (u32 ki = 0u; ki < 32u; ++ki) {
        const u32 k = warp * 32u + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16u) {
            dst[lane + 32u] = s_K[lane + 32u][k] * k_end_sc1;
        }
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128] = (beta[i] * exp(Gamma[i/3])) * s_K[i, :]
    #pragma unroll
    for (u32 ri = 0u; ri < 12u; ++ri) {
        const u32 i = warp * 12u + ri;
        const float sc = s_beta[i] * expf(s_gamma[i / 3u]);
        s_K[i][lane * 4u + 0u] *= sc;
        s_K[i][lane * 4u + 1u] *= sc;
        s_K[i][lane * 4u + 2u] *= sc;
        s_K[i][lane * 4u + 3u] *= sc;
    }
    __syncthreads();

    // 9. Compute d_W[48, 128] = s_T[48, 48] x K_tilde[48, 128] (48 tiles -> 12/warp)
    float* w_out = d_W + chunk_id * u64(M * K_DIM);
    #pragma unroll
    for (u32 mt = 0u; mt < 3u; ++mt) {
        const u32 m0 = mt * 16u;
        #pragma unroll
        for (u32 ni = 0u; ni < 4u; ++ni) {
            const u32 n0 = (warp * 4u + ni) * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_K[k0 + r     ][n0 + g]);
                const u32 b1 = nc_f32_to_tf32(s_K[k0 + r + 4u][n0 + g]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            *reinterpret_cast<float2*>(w_out + (m0 + g     ) * K_DIM + col0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(w_out + (m0 + g + 8u) * K_DIM + col0) = make_float2(c2, c3);
        }
    }
    __syncthreads();

    // 10. Reuse s_K to load V_tilde[48, 64] = beta[i] * V[i, :]
    #pragma unroll
    for (u32 ri = 0u; ri < 12u; ++ri) {
        const u32 i = warp * 12u + ri;
        const u32 tau = i / 3u;
        const u32 hr = i - tau * 3u;
        const float sc = s_beta[i];
        float v0 = 0.0f, v1 = 0.0f;
        if (tau < b_act) {
            const float2* vp2 = reinterpret_cast<const float2*>(
                v_in + ((u64(t0 + tau) * N_HEADS + head) * H_STEPS + hr) * V_DIM);
            const float2 vf = vp2[lane];
            v0 = vf.x * sc;
            v1 = vf.y * sc;
        }
        *reinterpret_cast<float2*>(&s_K[i][lane * 2u]) = make_float2(v0, v1);
    }
    __syncthreads();

    // 11. Compute blocked d_U_bar_T[4, 48, 16] = (s_T[48, 48] x V_tilde[48, 64])
    float* u_bar_t_out = d_U_bar_T + chunk_id * u64(V_DIM * M);
    #pragma unroll
    for (u32 mt = 0u; mt < 3u; ++mt) {
        const u32 m0 = mt * 16u;
        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            const u32 n0 = (warp * 2u + ni) * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_K[k0 + r     ][n0 + g]);
                const u32 b1 = nc_f32_to_tf32(s_K[k0 + r + 4u][n0 + g]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 vl0 = ni * 8u + 2u * r;
            float* tile_dst = u_bar_t_out + warp * (M * 16u);
            *reinterpret_cast<float2*>(tile_dst + (m0 + g     ) * 16u + vl0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(tile_dst + (m0 + g + 8u) * 16u + vl0) = make_float2(c2, c3);
        }
    }
#else
    (void)args; (void)q_in; (void)k_in; (void)v_in; (void)decay_in; (void)beta_in;
    (void)a_log; (void)dt_bias; (void)d_W; (void)d_K_end_T; (void)d_U_bar_T;
    (void)d_Q_dec; (void)d_M_attn; (void)d_g_end;
#endif
}

// 8-Warp Fused Chunk-16 TF32 WY Scan (`256` threads, `46,848 B` SMEM -> 2 CTAs/SM).
// Grid: (24, 4, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_gdp_wy_scan_chunk16_8w(
    nc_args_gdp_wy args,
    const float* __restrict__ d_W,
    const float* __restrict__ d_K_end_T,
    const float* __restrict__ d_U_bar_T,
    const float* __restrict__ d_Q_dec,
    const float* __restrict__ d_M_attn,
    const float* __restrict__ d_g_end,
    float* __restrict__ ssm_state,        // [24, 64, 128]
    float* __restrict__ out               // [rows, 24, 64]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 N_HEADS = 24u;
    constexpr u32 K_DIM   = 128u;
    constexpr u32 V_DIM   = 64u;
    constexpr u32 B       = 16u;
    constexpr u32 M       = 48u;

    const u32 head = blockIdx.x;
    const u32 v_tile = blockIdx.y;
    if (head >= N_HEADS || v_tile >= 4u) return;

    const u32 tid  = threadIdx.x; // 0..255 (8 warps)
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;
    const u32 v_base = v_tile * 16u;

    __shared__ float s_S[16][132];
    __shared__ float s_U[16][52];
    __shared__ float s_O[16][20];
    __shared__ union {
        struct {
            float W[M][132];
            float Q_dec[B][132];
        } a;
        struct {
            float K_end_T[K_DIM][52];
            float M_attn[B][52];
        } bc;
    } s_B;

    float* s_gmem = ssm_state + (u64(head) * V_DIM + v_base) * K_DIM;
    #pragma unroll
    for (u32 ri = 0u; ri < 2u; ++ri) {
        const u32 vr = warp * 2u + ri;
        const float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4u);
        s_S[vr][lane * 4u + 0u] = sv.x;
        s_S[vr][lane * 4u + 1u] = sv.y;
        s_S[vr][lane * 4u + 2u] = sv.z;
        s_S[vr][lane * 4u + 3u] = sv.w;
    }
    __syncthreads();

    for (u32 c = 0u; c < args.num_chunks; ++c) {
        const u64 chunk_id = u64(head) * u64(args.num_chunks) + u64(c);
        const float* w_ptr     = d_W       + chunk_id * u64(M * K_DIM);
        const float* k_end_ptr = d_K_end_T + chunk_id * u64(K_DIM * M);
        const float* u_bar_ptr = d_U_bar_T + chunk_id * u64(V_DIM * M) + v_tile * (M * 16u);
        const float* q_dec_ptr = d_Q_dec   + chunk_id * u64(B * K_DIM);
        const float* m_ptr     = d_M_attn  + chunk_id * u64(B * M);
        const float g_end      = d_g_end[chunk_id];

        #pragma unroll
        for (u32 ri = 0u; ri < 6u; ++ri) {
            const u32 i = warp * 6u + ri;
            const float4 wv = *reinterpret_cast<const float4*>(w_ptr + i * K_DIM + lane * 4u);
            s_B.a.W[i][lane * 4u + 0u] = wv.x;
            s_B.a.W[i][lane * 4u + 1u] = wv.y;
            s_B.a.W[i][lane * 4u + 2u] = wv.z;
            s_B.a.W[i][lane * 4u + 3u] = wv.w;
        }
        #pragma unroll
        for (u32 ri = 0u; ri < 2u; ++ri) {
            const u32 tau = warp * 2u + ri;
            const float4 qv = *reinterpret_cast<const float4*>(q_dec_ptr + tau * K_DIM + lane * 4u);
            s_B.a.Q_dec[tau][lane * 4u + 0u] = qv.x;
            s_B.a.Q_dec[tau][lane * 4u + 1u] = qv.y;
            s_B.a.Q_dec[tau][lane * 4u + 2u] = qv.z;
            s_B.a.Q_dec[tau][lane * 4u + 3u] = qv.w;
        }
        if (warp < 6u) {
            const u32 m  = (warp >> 1u) * 16u + (lane >> 1u);
            const u32 vl = ((warp & 1u) * 2u + (lane & 1u)) * 4u;
            const float4 uv = *reinterpret_cast<const float4*>(u_bar_ptr + m * 16u + vl);
            s_U[vl + 0u][m] = uv.x;
            s_U[vl + 1u][m] = uv.y;
            s_U[vl + 2u][m] = uv.z;
            s_U[vl + 3u][m] = uv.w;
        }
        __syncthreads();

        if (warp < 6u) {
            const u32 n0 = warp * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 16u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_S[g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_S[g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_S[g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_S[g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_B.a.W[n0 + g][k0 + r     ]);
                const u32 b1 = nc_f32_to_tf32(s_B.a.W[n0 + g][k0 + r + 4u]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            const u32 col1 = col0 + 1u;
            s_U[g     ][col0] -= c0;
            s_U[g     ][col1] -= c1;
            s_U[g + 8u][col0] -= c2;
            s_U[g + 8u][col1] -= c3;
        } else {
            const u32 n0 = (warp - 6u) * 8u;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 16u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_S[g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_S[g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_S[g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_S[g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r     ]);
                const u32 b1 = nc_f32_to_tf32(s_B.a.Q_dec[n0 + g][k0 + r + 4u]);
                nc_mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            s_O[g     ][col0     ] = o0;
            s_O[g     ][col0 + 1u] = o1;
            s_O[g + 8u][col0     ] = o2;
            s_O[g + 8u][col0 + 1u] = o3;
        }
        __syncthreads();

        #pragma unroll
        for (u32 idx = tid; idx < 128u * 12u; idx += 256u) {
            const u32 k = idx / 12u;
            const u32 c4 = idx - k * 12u;
            const float4 kv = *reinterpret_cast<const float4*>(k_end_ptr + k * M + c4 * 4u);
            s_B.bc.K_end_T[k][c4 * 4u + 0u] = kv.x;
            s_B.bc.K_end_T[k][c4 * 4u + 1u] = kv.y;
            s_B.bc.K_end_T[k][c4 * 4u + 2u] = kv.z;
            s_B.bc.K_end_T[k][c4 * 4u + 3u] = kv.w;
        }
        if (tid < 16u * 12u) {
            const u32 mr = tid / 12u;
            const u32 mc4 = tid - mr * 12u;
            const float4 mv = *reinterpret_cast<const float4*>(m_ptr + mr * M + mc4 * 4u);
            s_B.bc.M_attn[mr][mc4 * 4u + 0u] = mv.x;
            s_B.bc.M_attn[mr][mc4 * 4u + 1u] = mv.y;
            s_B.bc.M_attn[mr][mc4 * 4u + 2u] = mv.z;
            s_B.bc.M_attn[mr][mc4 * 4u + 3u] = mv.w;
        }
        __syncthreads();

        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            const u32 n0 = (warp * 2u + ni) * 8u;
            const u32 col0 = n0 + 2u * r;
            const u32 col1 = col0 + 1u;
            float c0 = g_end * s_S[g     ][col0];
            float c1 = g_end * s_S[g     ][col1];
            float c2 = g_end * s_S[g + 8u][col0];
            float c3 = g_end * s_S[g + 8u][col1];
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_U[g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_U[g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_U[g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_U[g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r     ]);
                const u32 b1 = nc_f32_to_tf32(s_B.bc.K_end_T[n0 + g][k0 + r + 4u]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            s_S[g     ][col0] = c0;
            s_S[g     ][col1] = c1;
            s_S[g + 8u][col0] = c2;
            s_S[g + 8u][col1] = c3;
        }

        if (warp >= 6u) {
            const u32 n0 = (warp - 6u) * 8u;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_U[g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_U[g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_U[g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_U[g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r     ]);
                const u32 b1 = nc_f32_to_tf32(s_B.bc.M_attn[n0 + g][k0 + r + 4u]);
                nc_mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            const u32 tau0 = c * B + col0;
            const u32 tau1 = tau0 + 1u;
            const u32 vr0  = v_base + g;
            const u32 vr1  = v_base + g + 8u;
            if (tau0 < args.rows) {
                float* row = out + (u64(args.t_off + tau0) * N_HEADS + head) * V_DIM;
                row[vr0] = s_O[g     ][col0] + o0;
                row[vr1] = s_O[g + 8u][col0] + o2;
            }
            if (tau1 < args.rows) {
                float* row = out + (u64(args.t_off + tau1) * N_HEADS + head) * V_DIM;
                row[vr0] = s_O[g     ][col0 + 1u] + o1;
                row[vr1] = s_O[g + 8u][col0 + 1u] + o3;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 ri = 0u; ri < 2u; ++ri) {
        const u32 vr = warp * 2u + ri;
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4u) = make_float4(
            s_S[vr][lane * 4u + 0u], s_S[vr][lane * 4u + 1u],
            s_S[vr][lane * 4u + 2u], s_S[vr][lane * 4u + 3u]
        );
    }
#else
    (void)args; (void)d_W; (void)d_K_end_T; (void)d_U_bar_T; (void)d_Q_dec;
    (void)d_M_attn; (void)d_g_end; (void)ssm_state; (void)out;
#endif
}

// ---- Phase 4B.2: Blackwell QMMA.SF MoE W1 + Column-Sparse BM=64 MoE W2 ----

__device__ __forceinline__ void nc_ue8m0_from_amax_e4m3(float amax, u8& out_e, float& out_inv) {
    if (!(amax > 0.0f)) {
        out_e = 127u;
        out_inv = 1.0f;
        return;
    }
    const float sc = amax * (1.0f / 448.0f);
    const u32 bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    int e = int(bits >> 23u);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    out_e = u8(e);
    out_inv = __uint_as_float(u32(254 - e) << 23u);
}

// Quantizes FP32 `[rows, k]` to permuted E4M3 `[even0..15, odd0..15]` per 32-blk + UE8M0 scales
// for Blackwell native QMMA.SF (`m16n8k32.e4m3.e2m1`).
// Grid: ((rows * (k / 32)).div_ceil(64), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_quantize_f32_to_mxfp8_perm(
    nc_args_mxfp8_lt args,
    const float* __restrict__ src,
    u8* __restrict__ dst_fp8_perm,
    u8* __restrict__ dst_scale
) {
    const u32 G = args.k >> 5u;
    const u64 total_blks = u64(args.rows) * u64(G);
    const u64 blk = u64(blockIdx.x) * u64(blockDim.x >> 2u) + u64(threadIdx.x >> 2u);
    const u32 sub = threadIdx.x & 3u;
    if (blk >= total_blks) return;

    const u64 blk_base = blk << 5u;
    const u64 base = blk_base + u64(sub) * 8u;
    const float4 v0 = *reinterpret_cast<const float4*>(src + base);
    const float4 v1 = *reinterpret_cast<const float4*>(src + base + 4u);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    u8 e8m0 = 127u;
    float inv_scale = 1.0f;
    nc_ue8m0_from_amax_e4m3(amax, e8m0, inv_scale);

    // Pack 4 even elements -> dst[blk_base + sub*4], 4 odd elements -> dst[blk_base + 16 + sub*4]
    const u16 ev0 = nc_f32x2_to_e4m3x2(v0.x * inv_scale, v0.z * inv_scale);
    const u16 ev1 = nc_f32x2_to_e4m3x2(v1.x * inv_scale, v1.z * inv_scale);
    const u16 od0 = nc_f32x2_to_e4m3x2(v0.y * inv_scale, v0.w * inv_scale);
    const u16 od1 = nc_f32x2_to_e4m3x2(v1.y * inv_scale, v1.w * inv_scale);
    *reinterpret_cast<u32*>(dst_fp8_perm + blk_base + u64(sub) * 4u) = u32(ev0) | (u32(ev1) << 16u);
    *reinterpret_cast<u32*>(dst_fp8_perm + blk_base + 16u + u64(sub) * 4u) = u32(od0) | (u32(od1) << 16u);

    if (sub == 0u) {
        dst_scale[blk] = e8m0;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void nc_mma_mxf8f4_m16n8k32(
    float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1, u32 sfA, u32 sfB
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale."
        "scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfA), "n"(BA), "n"(TA), "r"(sfB), "n"(BB), "n"(TB));
}
#endif

// Blackwell QMMA.SF Grouped Compacted MXFP4 W1 + Clamped-ReLU^2 -> BF16 `act_bf16` + per-item `tile_col_mask`.
// BM = 64, BN = 128, BK = 128, 8 warps (256 threads), 2-stage cp.async L2::256B, 40,992 B static SMEM.
// Grid: (max_live.div_ceil(128), max_items, 1), Block: (256, 1, 1).
__device__ __forceinline__ void nc_ldmatrix_m16n16_x2_trans_b8(
    u32& r0, u32& r1, u32& r2, u32& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const u32 smem_addr = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

template <u32 BM, u32 W_PAD>
__device__ __forceinline__ void nc_moe_mxfp4_w1_qmma_impl(
    nc_args_moe_w1_tc args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr u32 BN = 128u;
    constexpr u32 BK = 128u;
    constexpr u32 THREADS = 256u;
    constexpr u32 M_FRAGS = BM / 16u;

    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) return;
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 n_base = blockIdx.x * BN;
    const u32 m_cnt = item.count;
    if (n_base >= em.n_live || m_cnt == 0u) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 t    = lane & 3u;

    union SmemW1 {
        struct {
            __align__(16) u8 s_A[2][BM][BK + 16];
            __align__(16) u8 s_W[2][BN][BK / 2 + W_PAD];
            __align__(16) u8 s_SA[2][BM][4];
            __align__(16) u8 s_SW[2][BN][4];
        } ml;
        struct {
            __align__(16) u8 s_q[BM][BN];
            float s_amax[M_FRAGS][8][16];
            u32 s_wmask[8];
        } epi;
    };
    __shared__ SmemW1 smem;
    __shared__ u32 s_toks[BM];

    if (tid < m_cnt) {
        s_toks[tid] = sorted_pairs[item.start + tid] / args.top_k;
    }
    __syncthreads();

    const u32 K = args.in_dim;
    const u32 num_blocks_k = K >> 5u;
    const u32 num_slabs = K >> 7u;
    const u32 w1_row_bytes = K >> 1u;
    const u32 active_frags = (m_cnt + 15u) >> 4u;
    const u32 n0 = warp * 16u + g;
    const u32 n1 = warp * 16u + 8u + g;

    auto issue_W_and_SW = [&](u32 st, u32 k_slab) {
        const u32 bk0 = k_slab >> 5u;
        constexpr u32 W_VECS = BN * 4u;
        #pragma unroll
        for (u32 idx = tid; idx < W_VECS; idx += THREADS) {
            const u32 wn = idx >> 2u;
            const u32 wc = idx & 3u;
            const u32 gr = n_base + wn;
            const bool pred = (gr < em.n_live) && (((k_slab >> 1u) + wc * 16u) < w1_row_bytes);
            const u64 abs_row = u64(em.offset) + u64(gr);
            const void* src = pred
                ? static_cast<const void*>(w1_compact + abs_row * u64(w1_row_bytes) + (k_slab >> 1u) + wc * 16u)
                : static_cast<const void*>(w1_compact);
            nc_cp_async_cg_16_l2_256(&smem.ml.s_W[st][wn][wc * 16u], src, pred);
        }
        if (tid < BN) {
            const u32 gr = n_base + tid;
            const bool pred = (gr < em.n_live) && (bk0 + 3u < num_blocks_k);
            if (pred) {
                const u64 abs_row = u64(em.offset) + u64(gr);
                *reinterpret_cast<u32*>(&smem.ml.s_SW[st][tid][0]) =
                    *reinterpret_cast<const u32*>(s1_compact + abs_row * u64(num_blocks_k) + bk0);
            } else {
                *reinterpret_cast<u32*>(&smem.ml.s_SW[st][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    };

    auto issue_A_and_SA = [&](u32 st, u32 k_slab) {
        const u32 bk0 = k_slab >> 5u;
        constexpr u32 A_VECS = BM * 8u;
        #pragma unroll
        for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
            const u32 am = idx >> 3u;
            const u32 ac = idx & 7u;
            const bool pred = (am < m_cnt) && ((k_slab + ac * 16u) < K);
            const void* src = pred
                ? static_cast<const void*>(x_fp8_perm + u64(s_toks[am]) * u64(K) + k_slab + ac * 16u)
                : static_cast<const void*>(x_fp8_perm);
            nc_cp_async_cg_16(&smem.ml.s_A[st][am][ac * 16u], src, pred);
        }
        if (tid < BM) {
            const bool pred = (tid < m_cnt) && (bk0 + 3u < num_blocks_k);
            if (pred) {
                *reinterpret_cast<u32*>(&smem.ml.s_SA[st][tid][0]) =
                    *reinterpret_cast<const u32*>(x_scale + u64(s_toks[tid]) * u64(num_blocks_k) + bk0);
            } else {
                *reinterpret_cast<u32*>(&smem.ml.s_SA[st][tid][0]) = 0x7F7F7F7Fu;
            }
        }
    };

    float acc[M_FRAGS][2][4];
    #pragma unroll
    for (u32 mf = 0u; mf < M_FRAGS; ++mf) {
        acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
        acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
    }

    issue_A_and_SA(0u, 0u);
    issue_W_and_SW(0u, 0u);
    nc_cp_async_commit();
    if (num_slabs > 1u) {
        issue_A_and_SA(1u, BK);
        issue_W_and_SW(1u, BK);
        nc_cp_async_commit();
    }

    constexpr u32 E2M1_MASK = 0x3C3C3C3Cu;
    for (u32 slab = 0u; slab < num_slabs; ++slab) {
        if (slab + 1u < num_slabs) nc_cp_async_wait<1>();
        else                       nc_cp_async_wait<0>();
        __syncthreads();

        const u32 st = slab & 1u;
        const u32 sfB0 = (t == 0u) ? *reinterpret_cast<const u32*>(&smem.ml.s_SW[st][n0][0]) : 0x7F7F7F7Fu;
        const u32 sfB1 = (t == 0u) ? *reinterpret_cast<const u32*>(&smem.ml.s_SW[st][n1][0]) : 0x7F7F7F7Fu;

        u32 sfA_f[M_FRAGS];
        #pragma unroll
        for (u32 mf = 0u; mf < M_FRAGS; ++mf) {
            const u32 m0 = mf * 16u;
            if (t == 0u)      sfA_f[mf] = *reinterpret_cast<const u32*>(&smem.ml.s_SA[st][m0 + g     ][0]);
            else if (t == 1u) sfA_f[mf] = *reinterpret_cast<const u32*>(&smem.ml.s_SA[st][m0 + g + 8u][0]);
            else              sfA_f[mf] = 0x7F7F7F7Fu;
        }

        auto run_k32 = [&](auto k_tag) {
            constexpr int ks = decltype(k_tag)::value;
            const u32 wb = u32(ks) * 16u + 4u * t;
            const u32 x0 = *reinterpret_cast<const u32*>(&smem.ml.s_W[st][n0][wb]);
            const u32 x1 = *reinterpret_cast<const u32*>(&smem.ml.s_W[st][n1][wb]);
            const u32 b0_0 = (x0 << 2u) & E2M1_MASK;
            const u32 b1_0 = (x0 >> 2u) & E2M1_MASK;
            const u32 b0_1 = (x1 << 2u) & E2M1_MASK;
            const u32 b1_1 = (x1 >> 2u) & E2M1_MASK;

            const u32 ka = u32(ks) * 32u + 4u * t;
            #pragma unroll
            for (u32 mf = 0u; mf < M_FRAGS; ++mf) {
                if (mf < active_frags) {
                    const u32 m0 = mf * 16u;
                    const u32 a0 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g     ][ka      ]);
                    const u32 a1 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g + 8u][ka      ]);
                    const u32 a2 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g     ][ka + 16u]);
                    const u32 a3 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g + 8u][ka + 16u]);

                    nc_mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                    nc_mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                }
            }
        };

        run_k32(std::integral_constant<int, 0>{});
        run_k32(std::integral_constant<int, 1>{});
        run_k32(std::integral_constant<int, 2>{});
        run_k32(std::integral_constant<int, 3>{});

        __syncthreads();
        if (slab + 2u < num_slabs) {
            const u32 nxt = slab + 2u;
            issue_A_and_SA(nxt & 1u, nxt * BK);
            issue_W_and_SW(nxt & 1u, nxt * BK);
            nc_cp_async_commit();
        }
    }

    const u32 col_w0 = n_base + warp * 16u + 2u * t;
    const bool ok0 = (col_w0 < em.n_live);
    const bool ok1 = (col_w0 + 1u < em.n_live);
    const bool ok2 = (col_w0 + 8u < em.n_live);
    const bool ok3 = (col_w0 + 9u < em.n_live);

    #pragma unroll
    for (u32 mf = 0u; mf < M_FRAGS; ++mf) {
        if (mf < active_frags) {
            acc[mf][0][0] = ok0 ? nc_clamped_relu2(acc[mf][0][0], args.clamp_scale) : 0.0f;
            acc[mf][0][1] = ok1 ? nc_clamped_relu2(acc[mf][0][1], args.clamp_scale) : 0.0f;
            acc[mf][0][2] = ok0 ? nc_clamped_relu2(acc[mf][0][2], args.clamp_scale) : 0.0f;
            acc[mf][0][3] = ok1 ? nc_clamped_relu2(acc[mf][0][3], args.clamp_scale) : 0.0f;
            acc[mf][1][0] = ok2 ? nc_clamped_relu2(acc[mf][1][0], args.clamp_scale) : 0.0f;
            acc[mf][1][1] = ok3 ? nc_clamped_relu2(acc[mf][1][1], args.clamp_scale) : 0.0f;
            acc[mf][1][2] = ok2 ? nc_clamped_relu2(acc[mf][1][2], args.clamp_scale) : 0.0f;
            acc[mf][1][3] = ok3 ? nc_clamped_relu2(acc[mf][1][3], args.clamp_scale) : 0.0f;

            float mx0 = fmaxf(fmaxf(acc[mf][0][0], acc[mf][0][1]),
                              fmaxf(acc[mf][1][0], acc[mf][1][1]));
            float mx1 = fmaxf(fmaxf(acc[mf][0][2], acc[mf][0][3]),
                              fmaxf(acc[mf][1][2], acc[mf][1][3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
            if (t == 0u) {
                smem.epi.s_amax[mf][warp][g     ] = mx0;
                smem.epi.s_amax[mf][warp][g + 8u] = mx1;
            }
        }
    }
    __syncthreads();

    const u32 num_n_blks = args.max_out_dim >> 5u;
    const u32 n_blk_base = n_base >> 5u;
    const u32 blk = warp >> 1u;
    const u32 wa  = blk << 1u;
    const u32 wb  = wa + 1u;
    const u32 half_col = (warp & 1u) * 16u;
    u32 local_nz = 0u;

    #pragma unroll
    for (u32 mf = 0u; mf < M_FRAGS; ++mf) {
        if (mf < active_frags) {
            const u32 r0 = mf * 16u + g;
            const u32 r1 = r0 + 8u;
            if (r0 < m_cnt) {
                const float amax0 = fmaxf(smem.epi.s_amax[mf][wa][g], smem.epi.s_amax[mf][wb][g]);
                u8 e0 = 127u;
                float inv0 = 1.0f;
                nc_ue8m0_from_amax_e4m3(amax0, e0, inv0);
                if ((warp & 1u) == 0u && t == 0u && (n_blk_base + blk) < num_n_blks) {
                    act_scale[u64(item.start + r0) * u64(num_n_blks) + n_blk_base + blk] = e0;
                }
                #pragma unroll
                for (u32 ns = 0u; ns < 2u; ++ns) {
                    const u32 lc0 = half_col + ns * 8u + 2u * t;
                    const u8 q0 = nc_f32_to_e4m3(fminf(acc[mf][ns][0] * inv0, 448.0f));
                    const u8 q1 = nc_f32_to_e4m3(fminf(acc[mf][ns][1] * inv0, 448.0f));
                    smem.epi.s_q[r0][blk * 32u + (lc0 >> 1u)]       = q0;
                    smem.epi.s_q[r0][blk * 32u + 16u + (lc0 >> 1u)] = q1;
                    if ((q0 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                    if ((q1 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1u));
                }
            }
            if (r1 < m_cnt) {
                const float amax1 = fmaxf(smem.epi.s_amax[mf][wa][g + 8u], smem.epi.s_amax[mf][wb][g + 8u]);
                u8 e1 = 127u;
                float inv1 = 1.0f;
                nc_ue8m0_from_amax_e4m3(amax1, e1, inv1);
                if ((warp & 1u) == 0u && t == 0u && (n_blk_base + blk) < num_n_blks) {
                    act_scale[u64(item.start + r1) * u64(num_n_blks) + n_blk_base + blk] = e1;
                }
                #pragma unroll
                for (u32 ns = 0u; ns < 2u; ++ns) {
                    const u32 lc0 = half_col + ns * 8u + 2u * t;
                    const u8 q2 = nc_f32_to_e4m3(fminf(acc[mf][ns][2] * inv1, 448.0f));
                    const u8 q3 = nc_f32_to_e4m3(fminf(acc[mf][ns][3] * inv1, 448.0f));
                    smem.epi.s_q[r1][blk * 32u + (lc0 >> 1u)]       = q2;
                    smem.epi.s_q[r1][blk * 32u + 16u + (lc0 >> 1u)] = q3;
                    if ((q2 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                    if ((q3 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1u));
                }
            }
        }
    }

    local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 16);
    local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 8);
    local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 4);
    local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 2);
    local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 1);
    if (lane == 0u) {
        smem.epi.s_wmask[warp] = local_nz;
    }
    __syncthreads();

    if (tid < 4u) {
        const u32 word_idx = n_blk_base + tid;
        if (word_idx < num_n_blks) {
            tile_col_mask[u64(item_idx) * u64(num_n_blks) + word_idx] =
                smem.epi.s_wmask[tid * 2u] | smem.epi.s_wmask[tid * 2u + 1u];
        }
    }

    const u32 total_u4 = m_cnt * 8u;
    for (u32 idx = tid; idx < total_u4; idx += THREADS) {
        const u32 rr = idx >> 3u;
        const u32 vc = idx & 7u;
        if ((n_base + vc * 16u) < em.n_live) {
            *reinterpret_cast<uint4*>(
                act_fp8 + u64(item.start + rr) * u64(args.max_out_dim) + n_base + vc * 16u
            ) = *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16u]);
        }
    }
#else
    (void)args; (void)x_fp8_perm; (void)x_scale; (void)w1_compact; (void)s1_compact;
    (void)meta; (void)sorted_pairs; (void)items; (void)num_items; (void)act_fp8;
    (void)act_scale; (void)tile_col_mask;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w1_qmma_grouped(
    nc_args_moe_w1_tc args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
    nc_moe_mxfp4_w1_qmma_impl<64u, 16u>(
        args, x_fp8_perm, x_scale, w1_compact, s1_compact, meta, sorted_pairs, items, num_items,
        act_fp8, act_scale, tile_col_mask
    );
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w1_qmma_bm96_grouped(
    nc_args_moe_w1_tc args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
    nc_moe_mxfp4_w1_qmma_impl<96u, 0u>(
        args, x_fp8_perm, x_scale, w1_compact, s1_compact, meta, sorted_pairs, items, num_items,
        act_fp8, act_scale, tile_col_mask
    );
}

template <u32 BM>
__device__ __forceinline__ void nc_moe_mxfp4_w2_qmma_impl(
    nc_args_moe_w2_tc args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale,
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr u32 BM_HALF = BM / 2u;
    constexpr u32 M_FRAGS_HALF = BM_HALF / 16u;
    constexpr u32 THREADS = 128u;
    constexpr u32 E2M1_MASK = 0x3C3C3C3Cu;

    const u32 item_idx = blockIdx.y;
    if (item_idx >= *num_items) return;
    const nc_moe_work_item item = items[item_idx];
    const nc_expert_meta em = meta[item.expert];
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile << 6u;
    const u32 m_cnt  = item.count;
    if (n_base >= args.out_dim || m_cnt == 0u) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 mg   = warp >> 1u;
    const u32 wn   = warp & 1u;
    const u32 g    = lane >> 2u;
    const u32 t    = lane & 3u;

    __align__(16) __shared__ u8 s_A[2][BM][144];
    __align__(16) __shared__ u8 s_SA[2][BM][4];
    __align__(16) __shared__ u8 s_W[2][4][32][32];
    __align__(16) __shared__ u8 s_SW[2][4][64];
    __shared__ u32 s_pairs[BM];
    __shared__ u32 s_jmask[128];
    __shared__ u16 s_live_bk[128];
    __shared__ u32 s_live_msk[128];
    __shared__ u32 s_n_live;

    if (tid < m_cnt) {
        s_pairs[tid] = sorted_pairs[item.start + tid];
    }

    const u32 num_bk = args.max_in_dim >> 5u;
    const u32 live_blks = em.n_live >> 5u;
    s_jmask[tid] = (tid < live_blks && tid < num_bk)
        ? __ldg(tile_col_mask + u64(item_idx) * u64(num_bk) + tid)
        : 0u;
    __syncthreads();

    if (tid == 0u) {
        u32 nl = 0u;
        for (u32 bk = 0u; bk < live_blks && bk < num_bk; ++bk) {
            const u32 m = s_jmask[bk];
            if (m != 0u) {
                s_live_bk[nl]  = u16(bk);
                s_live_msk[nl] = m;
                nl++;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();

    float acc[M_FRAGS_HALF][4][4];
    #pragma unroll
    for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
        #pragma unroll
        for (u32 ns = 0u; ns < 4u; ++ns) {
            acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
            acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
        }
    }

    const u32 n_live = s_n_live;
    const u32 m_grp0 = mg * BM_HALF;
    if (n_live > 0u) {
        const u32 col_bytes = args.out_dim >> 1u;
        const u32 n_byte_base = n_base >> 1u;
        const u64 exp_s2_base = u64(item.expert) * u64(args.orig_k_blocks) * u64(args.out_dim);
        const u32 k_phys = 2u * (lane & 15u) + (lane >> 4u);
        const u32 p_warp = wn * 16u;
        const u32 active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15u) >> 4u) : 0u;
        const u32 n_quads = (n_live + 3u) >> 2u;

        auto issue_quad = [&](u32 st, u32 qi) {
            const u32 li_base = qi << 2u;
            constexpr u32 A_VECS = BM * 8u;
            #pragma unroll
            for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
                const u32 am    = idx >> 3u;
                const u32 ac    = idx & 7u;
                const u32 sub   = ac >> 1u;
                const u32 ac_in = ac & 1u;
                const u32 li    = li_base + sub;
                const bool pred = (am < m_cnt) && (li < n_live);
                const u32 bk    = pred ? u32(s_live_bk[li]) : 0u;
                const void* src = pred
                    ? static_cast<const void*>(act_fp8 + u64(item.start + am) * u64(args.max_in_dim) + (bk << 5u) + (ac_in << 4u))
                    : static_cast<const void*>(act_fp8);
                nc_cp_async_cg_16(&s_A[st][am][ac << 4u], src, pred);
            }
            constexpr u32 SA_ELEMS = BM * 4u;
            #pragma unroll
            for (u32 idx = tid; idx < SA_ELEMS; idx += THREADS) {
                const u32 am  = idx >> 2u;
                const u32 sub = idx & 3u;
                const u32 li  = li_base + sub;
                const bool pred = (am < m_cnt) && (li < n_live);
                s_SA[st][am][sub] = pred
                    ? __ldg(act_scale + u64(item.start + am) * u64(num_bk) + u32(s_live_bk[li]))
                    : 127u;
            }
            if (tid < 16u) {
                const u32 sub = tid >> 2u;
                const u32 c16 = tid & 3u;
                const u32 li  = li_base + sub;
                const bool pred = (li < n_live) && ((n_base + (c16 << 4u)) < args.out_dim);
                const u32 bk = pred ? u32(s_live_bk[li]) : 0u;
                const u32 orig_blk = pred ? u32(__ldg(live_blk_idx + u64(em.offset) + (u64(bk) << 5u))) : 0u;
                const void* src = pred
                    ? static_cast<const void*>(s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + n_base + (c16 << 4u))
                    : static_cast<const void*>(s2_blk);
                nc_cp_async_cg_16(&s_SW[st][sub][c16 << 4u], src, pred);
            }
            #pragma unroll
            for (u32 idx = tid; idx < 256u; idx += THREADS) {
                const u32 sub  = idx >> 6u;
                const u32 rem  = idx & 63u;
                const u32 k_in = rem >> 1u;
                const u32 c16  = rem & 1u;
                const u32 li   = li_base + sub;
                const bool pred = (li < n_live)
                    && (((s_live_msk[li] >> k_in) & 1u) != 0u)
                    && ((n_byte_base + (c16 << 4u)) < col_bytes);
                const u32 bk = (li < n_live) ? u32(s_live_bk[li]) : 0u;
                const u64 abs_col = u64(em.offset) + (u64(bk) << 5u) + u64(k_in);
                const void* src = pred
                    ? static_cast<const void*>(w2_col + abs_col * u64(col_bytes) + n_byte_base + (c16 << 4u))
                    : static_cast<const void*>(w2_col);
                nc_cp_async_cg_16_l2_256(&s_W[st][sub][k_in][c16 << 4u], src, pred);
            }
            nc_cp_async_commit();
        };

        issue_quad(0u, 0u);
        if (n_quads > 1u) issue_quad(1u, 1u);

        for (u32 qi = 0u; qi < n_quads; ++qi) {
            if (qi + 1u < n_quads) nc_cp_async_wait<1>();
            else                   nc_cp_async_wait<0>();
            __syncthreads();

            const u32 cur = qi & 1u;
            u32 sfA_f[M_FRAGS_HALF];
            #pragma unroll
            for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                const u32 m0 = m_grp0 + mf * 16u;
                if (t == 0u)      sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g     ][0]);
                else if (t == 1u) sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g + 8u][0]);
                else              sfA_f[mf] = 0x7F7F7F7Fu;
            }

            auto run_sub = [&](auto sub_tag) {
                constexpr int sub = decltype(sub_tag)::value;
                const u32 li = (qi << 2u) + u32(sub);
                if (li >= n_live) return;

                u32 r0, r1, r2, r3;
                nc_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                const u32 b0_0 = (r0 << 2u) & E2M1_MASK;
                const u32 b1_0 = (r2 << 2u) & E2M1_MASK;
                const u32 b0_1 = (r0 >> 2u) & E2M1_MASK;
                const u32 b1_1 = (r2 >> 2u) & E2M1_MASK;
                const u32 b0_2 = (r1 << 2u) & E2M1_MASK;
                const u32 b1_2 = (r3 << 2u) & E2M1_MASK;
                const u32 b0_3 = (r1 >> 2u) & E2M1_MASK;
                const u32 b1_3 = (r3 >> 2u) & E2M1_MASK;

                const u32 sfB0 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g     ]) : 0x7Fu;
                const u32 sfB1 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g + 1u]) : 0x7Fu;
                const u32 sfB2 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g     ]) : 0x7Fu;
                const u32 sfB3 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g + 1u]) : 0x7Fu;

                const u32 ka = (u32(sub) << 5u) + 4u * t;
                #pragma unroll
                for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                    if (mf < active_frags) {
                        const u32 m0 = m_grp0 + mf * 16u;
                        const u32 a0 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka      ]);
                        const u32 a1 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka      ]);
                        const u32 a2 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka + 16u]);
                        const u32 a3 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka + 16u]);

                        nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                        nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                        nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                        nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                    }
                }
            };

            run_sub(std::integral_constant<int, 0>{});
            run_sub(std::integral_constant<int, 1>{});
            run_sub(std::integral_constant<int, 2>{});
            run_sub(std::integral_constant<int, 3>{});

            __syncthreads();
            if (qi + 2u < n_quads) {
                issue_quad(cur, qi + 2u);
            }
        }
    }

    const u32 col0 = n_base + wn * 32u + 4u * t;
    const u32 col1 = col0 + 16u;
    #pragma unroll
    for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
        const u32 r0 = m_grp0 + mf * 16u + g;
        const u32 r1 = r0 + 8u;
        if (r0 < m_cnt) {
            float* dst0 = slots_out + u64(s_pairs[r0]) * u64(args.out_dim);
            if (col0 + 3u < args.out_dim) {
                *reinterpret_cast<float4*>(dst0 + col0) = make_float4(
                    acc[mf][0][0], acc[mf][1][0], acc[mf][0][1], acc[mf][1][1]
                );
            }
            if (col1 + 3u < args.out_dim) {
                *reinterpret_cast<float4*>(dst0 + col1) = make_float4(
                    acc[mf][2][0], acc[mf][3][0], acc[mf][2][1], acc[mf][3][1]
                );
            }
        }
        if (r1 < m_cnt) {
            float* dst1 = slots_out + u64(s_pairs[r1]) * u64(args.out_dim);
            if (col0 + 3u < args.out_dim) {
                *reinterpret_cast<float4*>(dst1 + col0) = make_float4(
                    acc[mf][0][2], acc[mf][1][2], acc[mf][0][3], acc[mf][1][3]
                );
            }
            if (col1 + 3u < args.out_dim) {
                *reinterpret_cast<float4*>(dst1 + col1) = make_float4(
                    acc[mf][2][2], acc[mf][3][2], acc[mf][2][3], acc[mf][3][3]
                );
            }
        }
    }
#else
    (void)args; (void)act_fp8; (void)act_scale; (void)tile_col_mask; (void)w2_col;
    (void)s2_blk; (void)live_blk_idx; (void)meta; (void)sorted_pairs; (void)items;
    (void)num_items; (void)slots_out;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_moe_mxfp4_w2_qmma_grouped(
    nc_args_moe_w2_tc args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale,
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
    nc_moe_mxfp4_w2_qmma_impl<64u>(
        args, act_fp8, act_scale, tile_col_mask, w2_col, s2_blk, live_blk_idx,
        meta, sorted_pairs, items, num_items, slots_out
    );
}

extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_moe_mxfp4_w2_qmma_bm96_grouped(
    nc_args_moe_w2_tc args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale,
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ sorted_pairs,
    const nc_moe_work_item* __restrict__ items,
    const u32* __restrict__ num_items,
    float* __restrict__ slots_out
) {
    nc_moe_mxfp4_w2_qmma_impl<96u>(
        args, act_fp8, act_scale, tile_col_mask, w2_col, s2_blk, live_blk_idx,
        meta, sorted_pairs, items, num_items, slots_out
    );
}

// Reports compiled device SM architecture (e.g., 1210 on sm_121a) for safe runtime QMMA.SF gating.
extern "C" __global__ void kernel_nemochonk_query_arch(u32* __restrict__ out_arch) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
#ifdef __CUDA_ARCH__
        *out_arch = u32(__CUDA_ARCH__);
#else
        *out_arch = 0u;
#endif
    }
}


// ============================================================================
// Phase 4B.2: Fused Track B GDP Prefill + Fused FFN ReLU2->MXFP8 + FP16 TC Sparse MQA
// ============================================================================

struct nc_args_bf16_relu2_mx8 {
    u32 rows;
    u32 k;
    u32 sf_rows;
    float clamp_scale;
};
static_assert(sizeof(nc_args_bf16_relu2_mx8) == 16, "nc_args_bf16_relu2_mx8 layout");

struct nc_args_gdp_gated_mx8 {
    u32 rows;
    u32 sf_rows;
    u32 in_stride;
    u32 gate_off;
    float eps;
};
static_assert(sizeof(nc_args_gdp_gated_mx8) == 20, "nc_args_gdp_gated_mx8 layout");

// Stage 1 (Fused Conv1d+SiLU+WY Prep) reading single-GEMM BF16 `[rows, 18432]` directly!
// Eliminates `gdp_q_raw / k_raw / v_raw / q / k / v` F32 DRAM round-trips (6x less GDP DRAM traffic!).
// Grid: (num_chunks, 24, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_bf16(
    nc_args_gdp_wy args,
    const u16* __restrict__ qkvg_bf16,    // [rows, 18432] BF16 (Q=0..3072, K=3072..12288, V=12288..16896)
    const u16* __restrict__ q_conv1d,     // [3072, 4] BF16
    const u16* __restrict__ k_conv1d,     // [9216, 4] BF16
    const u16* __restrict__ v_conv1d,     // [4608, 4] BF16
    const float* __restrict__ q_state,    // [3, 3072] FP32 (read-only)
    const float* __restrict__ k_state,    // [3, 9216] FP32 (read-only)
    const float* __restrict__ v_state,    // [3, 4608] FP32 (read-only)
    const float* __restrict__ decay_beta, // [rows, 96] FP32 (decay=0..24, beta=24..96)
    const u16* __restrict__ a_log,        // [24] BF16
    const u16* __restrict__ dt_bias,      // [24] BF16
    float* __restrict__ d_W,              // [24 * num_chunks, 48, 128]
    float* __restrict__ d_K_end_T,        // [24 * num_chunks, 128, 48]
    float* __restrict__ d_U_bar_T,        // [24 * num_chunks, 64, 48]
    float* __restrict__ d_Q_dec,          // [24 * num_chunks, 16, 128]
    float* __restrict__ d_M_attn,         // [24 * num_chunks, 16, 48]
    float* __restrict__ d_g_end           // [24 * num_chunks]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 N_HEADS   = 24u;
    constexpr u32 K_DIM     = 128u;
    constexpr u32 V_DIM     = 64u;
    constexpr u32 H_STEPS   = 3u;
    constexpr u32 B         = 16u;
    constexpr u32 M         = 48u;
    constexpr u32 IN_STRIDE = 18432u;
    constexpr u32 Q_OFF     = 0u;
    constexpr u32 K_OFF     = 3072u;
    constexpr u32 V_OFF     = 12288u;

    const u32 c = blockIdx.x;
    const u32 head = blockIdx.y;
    if (c >= args.num_chunks || head >= N_HEADS) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    const int t0 = int(args.t_off + c * B);
    const u32 b_act = (args.rows > c * B) ? ((args.rows - c * B < B) ? (args.rows - c * B) : B) : 0u;
    const u64 chunk_id = u64(head) * u64(args.num_chunks) + u64(c);

    __shared__ float s_K[M][132];          // 25,344 B (reused for V_tilde[48][68])
    __shared__ float s_T[M][52];           //  9,984 B
    __shared__ union {
        float Q[B][132];                   //  8,448 B
        float L_pack[M * (M - 1) / 2];     //  4,512 B
    } s_QL;
    __shared__ float s_gamma[B];           //     64 B
    __shared__ float s_beta[M];            //    192 B

    // 1. Decay prefix sum Gamma[0..15] & beta[0..47].
    if (tid == 0u) {
        const float a_neg_exp = -expf(nc_bf16_to_f32(a_log[head]));
        const float dt_b = nc_bf16_to_f32(dt_bias[head]);
        float acc = 0.0f;
        for (u32 tau = 0u; tau < B; ++tau) {
            if (tau < b_act) {
                const float d_raw = decay_beta[u64(u32(t0) + tau) * 96ULL + u64(head)] + dt_b;
                const float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
                acc += a_neg_exp * sp;
            }
            s_gamma[tau] = acc;
        }
        d_g_end[chunk_id] = expf(acc);
    }
    if (tid < M) {
        const u32 tau = tid / 3u;
        const u32 hr  = tid - tau * 3u;
        if (tau < b_act) {
            const float br = decay_beta[u64(u32(t0) + tau) * 96ULL + 24ULL + u64(head * H_STEPS + hr)];
            s_beta[tid] = 1.0f / (1.0f + expf(-br));
        } else {
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2+3 Fused: Causal Conv1d(k=4) + SiLU + L2-Norm for Q (warp 0) & K[0..2] (warps 1..3).
    {
        const u32 ch_off = (warp == 0u) ? Q_OFF : K_OFF;
        const u32 ch_total = (warp == 0u) ? 3072u : 9216u;
        const u32 ch_local = (warp == 0u)
            ? (head * K_DIM + lane * 4u)
            : ((head * H_STEPS + (warp - 1u)) * K_DIM + lane * 4u);
        const u16* conv_w = (warp == 0u) ? q_conv1d : k_conv1d;
        const float* conv_st = (warp == 0u) ? q_state : k_state;

        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + u64(ch_local) * 4ULL);
        const uint2 cw0 = cw_ptr[0];
        const uint2 cw1 = cw_ptr[1];
        const uint2 cw2 = cw_ptr[2];
        const uint2 cw3 = cw_ptr[3];

        auto load_qk4 = [&](int t_abs) -> float4 {
            if (t_abs < 0) {
                const u32 hi = u32(t_abs + 3);
                return *reinterpret_cast<const float4*>(conv_st + u64(hi) * u64(ch_total) + u64(ch_local));
            }
            const uint2 raw = *reinterpret_cast<const uint2*>(
                qkvg_bf16 + u64(u32(t_abs)) * u64(IN_STRIDE) + u64(ch_off + ch_local)
            );
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            return make_float4(a.x, a.y, b.x, b.y);
        };

        auto eval_conv = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return nc_silu(y);
        };

        float4 h0 = load_qk4(t0 - 3);
        float4 h1 = load_qk4(t0 - 2);
        float4 h2 = load_qk4(t0 - 1);

        float* q_dec_out = d_Q_dec + chunk_id * u64(B * K_DIM);

        #pragma unroll 1
        for (u32 tau = 0u; tau < B; ++tau) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                const uint2 raw = *reinterpret_cast<const uint2*>(
                    qkvg_bf16 + u64(u32(t0) + tau) * u64(IN_STRIDE) + u64(ch_off + ch_local)
                );
                const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                const float4 xf = make_float4(xa.x, xa.y, xb.x, xb.y);

                v0 = eval_conv(h0.x, h1.x, h2.x, xf.x, cw0);
                v1 = eval_conv(h0.y, h1.y, h2.y, xf.y, cw1);
                v2 = eval_conv(h0.z, h1.z, h2.z, xf.z, cw2);
                v3 = eval_conv(h0.w, h1.w, h2.w, xf.w, cw3);
                h0 = h1; h1 = h2; h2 = xf;

                const float ss = nc_warp_sum_all(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + args.eps);
                if (warp == 0u) {
                    inv *= args.q_scale;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (warp == 0u) {
                s_QL.Q[tau][lane * 4u + 0u] = v0;
                s_QL.Q[tau][lane * 4u + 1u] = v1;
                s_QL.Q[tau][lane * 4u + 2u] = v2;
                s_QL.Q[tau][lane * 4u + 3u] = v3;
                *reinterpret_cast<float4*>(q_dec_out + tau * K_DIM + lane * 4u) =
                    make_float4(v0 * dec, v1 * dec, v2 * dec, v3 * dec);
            } else {
                const u32 i = tau * 3u + (warp - 1u);
                s_K[i][lane * 4u + 0u] = v0;
                s_K[i][lane * 4u + 1u] = v1;
                s_K[i][lane * 4u + 2u] = v2;
                s_K[i][lane * 4u + 3u] = v3;
            }
        }
    }
    __syncthreads();

    // 4. M_attn[16, 48] = causal(exp(Gamma[tau] - Gamma[j/3]) * (s_Q * s_K^T)).
    float* m_attn_out = d_M_attn + chunk_id * u64(B * M);
    for (u32 nt = warp; nt < 6u; nt += 4u) {
        const u32 n0 = nt * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < 16u; ++ks) {
            const u32 k0 = ks * 8u;
            const u32 a0 = nc_f32_to_tf32(s_QL.Q[g     ][k0 + r     ]);
            const u32 a1 = nc_f32_to_tf32(s_QL.Q[g + 8u][k0 + r     ]);
            const u32 a2 = nc_f32_to_tf32(s_QL.Q[g     ][k0 + r + 4u]);
            const u32 a3 = nc_f32_to_tf32(s_QL.Q[g + 8u][k0 + r + 4u]);
            const u32 b0 = nc_f32_to_tf32(s_K[n0 + g][k0 + r     ]);
            const u32 b1 = nc_f32_to_tf32(s_K[n0 + g][k0 + r + 4u]);
            nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const u32 col0 = n0 + 2u * r;
        const u32 col1 = col0 + 1u;
        const u32 row0 = g;
        const u32 row1 = g + 8u;
        const float g_c0 = s_gamma[col0 / 3u];
        const float g_c1 = s_gamma[col1 / 3u];
        const float m00 = (col0 <= 3u * row0 + 2u) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
        const float m01 = (col1 <= 3u * row0 + 2u) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
        const float m10 = (col0 <= 3u * row1 + 2u) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
        const float m11 = (col1 <= 3u * row1 + 2u) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
        *reinterpret_cast<float2*>(m_attn_out + row0 * M + col0) = make_float2(m00, m01);
        *reinterpret_cast<float2*>(m_attn_out + row1 * M + col0) = make_float2(m10, m11);
    }

    // 5. Strictly lower L[48, 48] + identity diagonal in s_T[48][52].
    for (u32 idx = tid; idx < M * M; idx += 128u) {
        const u32 i = idx / M;
        const u32 j = idx - i * M;
        if (j >= i) s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    static constexpr u8 LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    static constexpr u8 LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
    #pragma unroll
    for (u32 ti = 0u; ti < 3u; ++ti) {
        const u32 t_idx = warp * 3u + ti;
        const u32 m0 = u32(LT_MT[t_idx]) * 16u;
        const u32 n0 = u32(LT_NT[t_idx]) * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < 16u; ++ks) {
            const u32 k0 = ks * 8u;
            const u32 a0 = nc_f32_to_tf32(s_K[m0 + g     ][k0 + r     ]);
            const u32 a1 = nc_f32_to_tf32(s_K[m0 + g + 8u][k0 + r     ]);
            const u32 a2 = nc_f32_to_tf32(s_K[m0 + g     ][k0 + r + 4u]);
            const u32 a3 = nc_f32_to_tf32(s_K[m0 + g + 8u][k0 + r + 4u]);
            const u32 b0 = nc_f32_to_tf32(s_K[n0 + g     ][k0 + r     ]);
            const u32 b1 = nc_f32_to_tf32(s_K[n0 + g     ][k0 + r + 4u]);
            nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const u32 row0 = m0 + g, row1 = m0 + g + 8u;
        const u32 col0 = n0 + 2u * r, col1 = col0 + 1u;
        const float gc0 = s_gamma[col0 / 3u], gc1 = s_gamma[col1 / 3u];
        if (row0 > col0) s_T[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc0) * c0;
        if (row0 > col1) s_T[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc1) * c1;
        if (row1 > col0) s_T[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc0) * c2;
        if (row1 > col1) s_T[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc1) * c3;
    }
    __syncthreads();

    // 6. Exact column-packed right-looking inverse: s_T <- (I + L)^-1.
    for (u32 idx = tid; idx < M * M; idx += 128u) {
        const u32 i = idx / M;
        const u32 p = idx - i * M;
        if (p < i) {
            const u32 col_base = (p * (95u - p)) >> 1u;
            s_QL.L_pack[col_base + (i - p - 1u)] = s_T[i][p];
        }
    }
    __syncthreads();
    {
        const u32 i0 = lane;
        const u32 i1 = lane + 32u;
        for (u32 ci = 0u; ci < 12u; ++ci) {
            const u32 j = (ci & 1u) ? (ci * 4u + (3u - warp)) : (ci * 4u + warp);
            if (j < M - 1u) {
                float acc0 = 0.0f, acc1 = 0.0f;
                u32 col_base = (j * (95u - j)) >> 1u;
                for (u32 p = j; p < M - 1u; ++p) {
                    const float own = (p < 32u) ? -acc0 : -acc1;
                    float pivot = __shfl_sync(0xFFFFFFFFu, own, int(p & 31u));
                    if (p == j) pivot = 1.0f;
                    const float* lp = s_QL.L_pack + col_base - p - 1u;
                    if (i0 > p) acc0 = fmaf(lp[i0], pivot, acc0);
                    if (i1 < M && i1 > p) acc1 = fmaf(lp[i1], pivot, acc1);
                    col_base += (M - 1u - p);
                }
                if (i0 > j) s_T[i0][j] = -acc0;
                if (i1 < M && i1 > j) s_T[i1][j] = -acc1;
            }
        }
    }
    __syncthreads();

    // 7. Write d_K_end_T[128, 48].
    float* k_end_t_out = d_K_end_T + chunk_id * u64(K_DIM * M);
    const float gamma_end = s_gamma[B - 1u];
    const float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3u]);
    const float k_end_sc1 = (lane < 16u) ? expf(gamma_end - s_gamma[(lane + 32u) / 3u]) : 0.0f;
    #pragma unroll
    for (u32 ki = 0u; ki < 32u; ++ki) {
        const u32 k = warp * 32u + ki;
        float* dst = k_end_t_out + k * M;
        dst[lane] = s_K[lane][k] * k_end_sc0;
        if (lane < 16u) dst[lane + 32u] = s_K[lane + 32u][k] * k_end_sc1;
    }
    __syncthreads();

    // 8. Scale s_K in-place -> K_tilde[48, 128].
    #pragma unroll
    for (u32 ri = 0u; ri < 12u; ++ri) {
        const u32 i = warp * 12u + ri;
        const float sc = s_beta[i] * expf(s_gamma[i / 3u]);
        s_K[i][lane * 4u + 0u] *= sc;
        s_K[i][lane * 4u + 1u] *= sc;
        s_K[i][lane * 4u + 2u] *= sc;
        s_K[i][lane * 4u + 3u] *= sc;
    }
    __syncthreads();

    // 9. Compute d_W[48, 128] = s_T[48, 48] x K_tilde[48, 128].
    float* w_out = d_W + chunk_id * u64(M * K_DIM);
    #pragma unroll
    for (u32 mt = 0u; mt < 3u; ++mt) {
        const u32 m0 = mt * 16u;
        #pragma unroll
        for (u32 ni = 0u; ni < 4u; ++ni) {
            const u32 n0 = (warp * 4u + ni) * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_K[k0 + r     ][n0 + g]);
                const u32 b1 = nc_f32_to_tf32(s_K[k0 + r + 4u][n0 + g]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            *reinterpret_cast<float2*>(w_out + (m0 + g     ) * K_DIM + col0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(w_out + (m0 + g + 8u) * K_DIM + col0) = make_float2(c2, c3);
        }
    }
    __syncthreads();

    // 10 Fused: Causal Conv1d(k=4) + SiLU + beta scaling for V[0..2] (warps 0..2) -> reused s_K!
    if (warp < 3u) {
        const u32 hr = warp;
        const u32 ch_local = (head * H_STEPS + hr) * V_DIM + lane * 2u;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(v_conv1d + u64(ch_local) * 4ULL);
        const uint2 cw0 = cw_ptr[0];
        const uint2 cw1 = cw_ptr[1];

        auto load_v2 = [&](int t_abs) -> float2 {
            if (t_abs < 0) {
                const u32 hi = u32(t_abs + 3);
                return *reinterpret_cast<const float2*>(v_state + u64(hi) * 4608ULL + u64(ch_local));
            }
            const u32 raw = *reinterpret_cast<const u32*>(
                qkvg_bf16 + u64(u32(t_abs)) * u64(IN_STRIDE) + u64(V_OFF + ch_local)
            );
            return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        };

        auto eval_conv = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return nc_silu(y);
        };

        float2 h0 = load_v2(t0 - 3);
        float2 h1 = load_v2(t0 - 2);
        float2 h2 = load_v2(t0 - 1);

        #pragma unroll 1
        for (u32 tau = 0u; tau < B; ++tau) {
            const u32 i = tau * 3u + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                const u32 raw = *reinterpret_cast<const u32*>(
                    qkvg_bf16 + u64(u32(t0) + tau) * u64(IN_STRIDE) + u64(V_OFF + ch_local)
                );
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                const float sc = s_beta[i];
                v0 = eval_conv(h0.x, h1.x, h2.x, xf.x, cw0) * sc;
                v1 = eval_conv(h0.y, h1.y, h2.y, xf.y, cw1) * sc;
                h0 = h1; h1 = h2; h2 = xf;
            }
            *reinterpret_cast<float2*>(&s_K[i][lane * 2u]) = make_float2(v0, v1);
        }
    }
    __syncthreads();

    // 11. Compute blocked d_U_bar_T[4, 48, 16] = (s_T[48, 48] x V_tilde[48, 64]) matching wy_scan_chunk16_8w.
    float* u_bar_t_out = d_U_bar_T + chunk_id * u64(V_DIM * M);
    #pragma unroll
    for (u32 mt = 0u; mt < 3u; ++mt) {
        const u32 m0 = mt * 16u;
        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            const u32 n0 = (warp * 2u + ni) * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(s_T[m0 + g     ][k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(s_T[m0 + g + 8u][k0 + r + 4u]);
                const u32 b0 = nc_f32_to_tf32(s_K[k0 + r     ][n0 + g]);
                const u32 b1 = nc_f32_to_tf32(s_K[k0 + r + 4u][n0 + g]);
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 vl0 = ni * 8u + 2u * r;
            float* tile_dst = u_bar_t_out + warp * (M * 16u);
            *reinterpret_cast<float2*>(tile_dst + (m0 + g     ) * 16u + vl0) = make_float2(c0, c1);
            *reinterpret_cast<float2*>(tile_dst + (m0 + g + 8u) * 16u + vl0) = make_float2(c2, c3);
        }
    }
#else
    (void)args; (void)qkvg_bf16; (void)q_conv1d; (void)k_conv1d; (void)v_conv1d;
    (void)q_state; (void)k_state; (void)v_state; (void)decay_beta; (void)a_log; (void)dt_bias;
    (void)d_W; (void)d_K_end_T; (void)d_U_bar_T; (void)d_Q_dec; (void)d_M_attn; (void)d_g_end;
#endif
}

// Updates FP32 `[3, ch]` Q/K/V conv1d states from the tail of BF16 `qkvg_bf16 [rows, 18432]`.
// Grid: (16896.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_gdp_conv1d_qkv_state_update_bf16(
    nc_args_gdp_wy args,
    const u16* __restrict__ qkvg_bf16,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= 16896u || args.rows == 0u) return;

    float* st;
    u32 ch_total;
    u32 c;
    if (gid < 3072u) {
        st = q_state; ch_total = 3072u; c = gid;
    } else if (gid < 12288u) {
        st = k_state; ch_total = 9216u; c = gid - 3072u;
    } else {
        st = v_state; ch_total = 4608u; c = gid - 12288u;
    }

    constexpr u32 IN_STRIDE = 18432u;
    if (args.rows >= 3u) {
        st[0ULL * u64(ch_total) + c] = nc_bf16_to_f32(qkvg_bf16[u64(args.rows - 3u) * u64(IN_STRIDE) + gid]);
        st[1ULL * u64(ch_total) + c] = nc_bf16_to_f32(qkvg_bf16[u64(args.rows - 2u) * u64(IN_STRIDE) + gid]);
        st[2ULL * u64(ch_total) + c] = nc_bf16_to_f32(qkvg_bf16[u64(args.rows - 1u) * u64(IN_STRIDE) + gid]);
    } else {
        float tmp[3];
        tmp[0] = st[0ULL * u64(ch_total) + c];
        tmp[1] = st[1ULL * u64(ch_total) + c];
        tmp[2] = st[2ULL * u64(ch_total) + c];
        for (u32 j = 0u; j < 3u; ++j) {
            const int src_idx = int(j) + int(args.rows) - 3;
            st[u64(j) * u64(ch_total) + c] = (src_idx < 0)
                ? tmp[u32(src_idx + 3)]
                : nc_bf16_to_f32(qkvg_bf16[u64(u32(src_idx)) * u64(IN_STRIDE) + gid]);
        }
    }
}

// Fused GDP Gated RMSNorm (reading BF16 `gate` directly from `qkvg_bf16`) -> MXFP8 E4M3 + 128x4 UE8M0 scales!
// Eliminates `gdp_gate` F32, `gdp_norm_out` F32, and separate `quantize_f32_to_mxfp8_lt` launch.
// Grid: (24, sf_rows, 1), Block: (64, 1, 1) — 2 warps = 64 v_dim = 2 MXFP8 blocks per head!
extern "C" __global__ void __launch_bounds__(64, 8) kernel_nemochonk_gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt(
    nc_args_gdp_gated_mx8 args,
    const float* __restrict__ rec_out,    // [rows, 1536] FP32
    const u16* __restrict__ qkvg_bf16,    // [rows, in_stride] BF16 (gate at gate_off)
    const u16* __restrict__ o_norm,       // [1536] BF16
    u8* __restrict__ dst_fp8,             // [rows, 1536] E4M3
    u8* __restrict__ dst_scale_lt         // [sf_rows, 48] 128x4 swizzled UE8M0
) {
    const u32 h = blockIdx.x;    // 0..23
    const u32 row = blockIdx.y;  // 0..sf_rows-1
    if (h >= 24u || row >= args.sf_rows) return;

    const u32 warp = threadIdx.x >> 5u; // 0..1
    const u32 lane = threadIdx.x & 31u;
    const u32 g_blk = h * 2u + warp;

    if (row >= args.rows) {
        if (lane == 0u) {
            dst_scale_lt[nc_mxfp8_lt_offset(row, g_blk, 1536u)] = 0u;
        }
        return;
    }

    __shared__ float s_ss[2];
    const u32 d = warp * 32u + lane;
    const u32 col = h * 64u + d;
    const float xv = rec_out[u64(row) * 1536ULL + u64(col)];
    const float gv = nc_bf16_to_f32(qkvg_bf16[u64(row) * u64(args.in_stride) + u64(args.gate_off + col)]);
    const float xg = xv * nc_silu(gv);

    const float wss = nc_warp_sum_all(xg * xg);
    if (lane == 0u) s_ss[warp] = wss;
    __syncthreads();

    const float inv_rms = rsqrtf((s_ss[0] + s_ss[1]) * (1.0f / 64.0f) + args.eps);
    const float val = xg * inv_rms * nc_bf16_to_f32(o_norm[col]);

    const float amax = nc_warp_max_all(fabsf(val));
    const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);

    dst_fp8[u64(row) * 1536ULL + u64(col)] = nc_f32_to_e4m3(val * inv_scale);
    if (lane == 0u) {
        dst_scale_lt[nc_mxfp8_lt_offset(row, g_blk, 1536u)] = e8m0;
    }
}

// Fused BF16 Clamped-ReLU^2 -> MXFP8 E4M3 + 128x4 swizzled UE8M0 scales!
// Eliminates `bf16_to_f32`, `clamped_relu2_f32`, and `ffn_hidden` F32 traffic across all 32 Dense/Shared FFNs!
// Grid: ((sf_rows * (k/32)).div_ceil(64), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_bf16_clamped_relu2_to_mxfp8_lt(
    nc_args_bf16_relu2_mx8 args,
    const u16* __restrict__ src_bf16,
    u8* __restrict__ dst_fp8,
    u8* __restrict__ dst_scale_lt
) {
    const u32 G = args.k >> 5u;
    const u64 total_blks = u64(args.sf_rows) * u64(G);
    const u64 blk = u64(blockIdx.x) * u64(blockDim.x >> 2u) + u64(threadIdx.x >> 2u);
    const u32 sub = threadIdx.x & 3u;
    if (blk >= total_blks) return;

    const u32 r = u32(blk / G);
    const u32 g = u32(blk - u64(r) * u64(G));

    if (r >= args.rows) {
        if (sub == 0u) {
            dst_scale_lt[nc_mxfp8_lt_offset(r, g, args.k)] = 0u;
        }
        return;
    }

    const u64 base = u64(r) * u64(args.k) + u64(g) * 32u + u64(sub) * 8u;
    const uint4 raw = *reinterpret_cast<const uint4*>(src_bf16 + base);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    const float v0 = nc_clamped_relu2(f0.x, args.clamp_scale);
    const float v1 = nc_clamped_relu2(f0.y, args.clamp_scale);
    const float v2 = nc_clamped_relu2(f1.x, args.clamp_scale);
    const float v3 = nc_clamped_relu2(f1.y, args.clamp_scale);
    const float v4 = nc_clamped_relu2(f2.x, args.clamp_scale);
    const float v5 = nc_clamped_relu2(f2.y, args.clamp_scale);
    const float v6 = nc_clamped_relu2(f3.x, args.clamp_scale);
    const float v7 = nc_clamped_relu2(f3.y, args.clamp_scale);

    float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    amax = fmaxf(amax, fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);

    const u16 p0 = nc_f32x2_to_e4m3x2(v0 * inv_scale, v1 * inv_scale);
    const u16 p1 = nc_f32x2_to_e4m3x2(v2 * inv_scale, v3 * inv_scale);
    const u16 p2 = nc_f32x2_to_e4m3x2(v4 * inv_scale, v5 * inv_scale);
    const u16 p3 = nc_f32x2_to_e4m3x2(v6 * inv_scale, v7 * inv_scale);
    *reinterpret_cast<uint2*>(dst_fp8 + base) = make_uint2(
        u32(p0) | (u32(p1) << 16u),
        u32(p2) | (u32(p3) << 16u)
    );

    if (sub == 0u) {
        dst_scale_lt[nc_mxfp8_lt_offset(r, g, args.k)] = e8m0;
    }
}

// Upgraded FP16 TC + 2-Stage `cp.async.cg.L2::256B` + `cvt.rn.f16x2.e4m3x2` + `exp2f`
// Sparse/Dense FP8 MQA Prefill Attention (`n_heads == 16`, `head_dim == 256`).
// Eliminates scalar E4M3 LUT, 2-pass BF16 P_hi+P_lo, and `expf` (~2.5x faster on sparse prefill!).
// Grid: (rows, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_mqa_fp8_attn_tc_prefill_v2(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr u32 BK = 32u;
    constexpr float LOG2E_SCALE = 1.4426950408889634f;

    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const u32 eff_topk = dense ? seq_len : args.topk;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    // H1: Alias s_Q staging inside s_KV[1] before pipelining, then keep Q in q_frag[16][4] registers
    // (saves 8,448 B SMEM -> 40,920 B total and eliminates all s_Q LDS inside the K loop).
    __shared__ __align__(16) u8     s_KV[2][BK][NC_FP8_KV_ROW_BYTES]; // 33,792 B
    __shared__ __align__(16) __half s_P0[16][40];                     //  1,280 B
    __shared__ __align__(16) __half s_P1[16][40];                     //  1,280 B
    __shared__ __align__(8)  float  s_S[16][40];                      //  2,560 B (H2: padded -> 0 bank conflicts)
    __shared__ float s_vs0_rel[BK];
    __shared__ float s_vs1_rel[BK];
    __shared__ float s_vs_max[2];
    __shared__ float s_alpha[16];
    __shared__ float s_l[16];
    __shared__ float s_warp_max[4];
    __shared__ u8    s_valid[2][BK];

    __half (*s_Q)[264] = reinterpret_cast<__half (*)[264]>(&s_KV[1][0][0]);

    const float* q_base = q + u64(row) * 4096ULL;
    float local_qmax = 0.0f;
    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        local_qmax = fmaxf(local_qmax, fabsf(q_base[idx]));
    }
    const float wmax = nc_warp_max_all(local_qmax);
    if (lane == 0u) s_warp_max[warp] = wmax;
    __syncthreads();

    const float q_amax = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]), fmaxf(s_warp_max[2], s_warp_max[3]));
    const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
    const float inv_q_scale = 1.0f / q_scale;
    const float qk_scale = q_scale * (args.scale * LOG2E_SCALE);

    for (u32 idx = tid; idx < 4096u; idx += 128u) {
        s_Q[idx >> 8u][idx & 255u] = __float2half(q_base[idx] * inv_q_scale);
    }
    __syncthreads();

    u32 q_frag[16][4];
    #pragma unroll
    for (u32 ks = 0u; ks < 16u; ++ks) {
        const u32 d0 = ks * 16u;
        q_frag[ks][0] = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r     ]);
        q_frag[ks][1] = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r     ]);
        q_frag[ks][2] = *reinterpret_cast<const u32*>(&s_Q[g     ][d0 + 2u * r + 8u]);
        q_frag[ks][3] = *reinterpret_cast<const u32*>(&s_Q[g + 8u][d0 + 2u * r + 8u]);
    }
    __syncthreads();

    const int32_t* idx_row = topk_indices + u64(row) * u64(args.topk);
    const u32 num_tiles = (eff_topk + BK - 1u) / BK;

    auto issue_kv = [&](u32 st, u32 kb) {
        #pragma unroll
        for (u32 ri = 0u; ri < 8u; ++ri) {
            const u32 k_local = warp * 8u + ri;
            const u32 k_abs = kb + k_local;
            const int32_t key = (k_abs < eff_topk) ? (dense ? int32_t(k_abs) : __ldg(idx_row + k_abs)) : -1;
            const bool ok = (key >= 0 && u32(key) < seq_len);
            if (lane == 0u) s_valid[st][k_local] = ok ? 1u : 0u;
            const u8* src_row = ok ? (kv_cache + u64(u32(key)) * u64(NC_FP8_KV_ROW_BYTES)) : kv_cache;
            nc_cp_async_cg_16_l2_256(&s_KV[st][k_local][lane * 16u], src_row + lane * 16u, ok);
            if (lane == 0u) {
                nc_cp_async_cg_16(&s_KV[st][k_local][512u], src_row + 512u, ok);
            }
        }
    };

    float m_i[4] = {-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[8][4];
    #pragma unroll
    for (u32 nt = 0u; nt < 8u; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    if (num_tiles > 0u) {
        issue_kv(0u, 0u);
        nc_cp_async_commit();
    }
    __syncthreads();

    for (u32 ti = 0u; ti < num_tiles; ++ti) {
        const u32 cur = ti & 1u;
        const u32 nxt = cur ^ 1u;
        if (ti + 1u < num_tiles) {
            issue_kv(nxt, (ti + 1u) * BK);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        const u32 k_off = warp * 8u;
        float acc_g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const u8* k_row_ptr = s_KV[cur][k_off + g];

        #pragma unroll
        for (u32 ks = 0u; ks < 8u; ++ks) {
            const u32 d0 = ks * 16u;
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r + 8u));
            nc_mma_m16n8k16_f16(
                acc_g0[0], acc_g0[1], acc_g0[2], acc_g0[3],
                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
        }
        #pragma unroll
        for (u32 ks = 0u; ks < 8u; ++ks) {
            const u32 d0 = 128u + ks * 16u;
            const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r));
            const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(*reinterpret_cast<const u16*>(k_row_ptr + d0 + 2u * r + 8u));
            nc_mma_m16n8k16_f16(
                acc_g1[0], acc_g1[1], acc_g1[2], acc_g1[3],
                q_frag[8u + ks][0], q_frag[8u + ks][1], q_frag[8u + ks][2], q_frag[8u + ks][3], b0, b1);
        }

        const u32 kc0 = k_off + 2u * r;
        const u32 kc1 = kc0 + 1u;
        const float* sc_c0 = reinterpret_cast<const float*>(s_KV[cur][kc0] + 512u);
        const float* sc_c1 = reinterpret_cast<const float*>(s_KV[cur][kc1] + 512u);
        const float ks0_0 = sc_c0[0] * qk_scale, ks1_0 = sc_c0[1] * qk_scale;
        const float ks0_1 = sc_c1[0] * qk_scale, ks1_1 = sc_c1[1] * qk_scale;
        const bool v0 = (s_valid[cur][kc0] != 0u);
        const bool v1 = (s_valid[cur][kc1] != 0u);

        // H2: Vectorized float2 stores into 40-wide padded s_S (0 bank conflicts).
        const float s00 = v0 ? fmaf(acc_g0[0], ks0_0, acc_g1[0] * ks1_0) : -3.402823466e+38f;
        const float s01 = v1 ? fmaf(acc_g0[1], ks0_1, acc_g1[1] * ks1_1) : -3.402823466e+38f;
        const float s10 = v0 ? fmaf(acc_g0[2], ks0_0, acc_g1[2] * ks1_0) : -3.402823466e+38f;
        const float s11 = v1 ? fmaf(acc_g0[3], ks0_1, acc_g1[3] * ks1_1) : -3.402823466e+38f;
        *reinterpret_cast<float2*>(&s_S[g     ][kc0]) = make_float2(s00, s01);
        *reinterpret_cast<float2*>(&s_S[g + 8u][kc0]) = make_float2(s10, s11);

        if (warp == 0u) {
            const float vs0 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 520u) : 0.0f;
            const float vmax0 = nc_warp_max_all(vs0);
            const float inv0 = (vmax0 > 0.0f) ? (1.0f / vmax0) : 0.0f;
            s_vs0_rel[lane] = vs0 * inv0;
            if (lane == 0u) s_vs_max[0] = vmax0;
        } else if (warp == 1u) {
            const float vs1 = s_valid[cur][lane] ? *reinterpret_cast<const float*>(s_KV[cur][lane] + 524u) : 0.0f;
            const float vmax1 = nc_warp_max_all(vs1);
            const float inv1 = (vmax1 > 0.0f) ? (1.0f / vmax1) : 0.0f;
            s_vs1_rel[lane] = vs1 * inv1;
            if (lane == 0u) s_vs_max[1] = vmax1;
        }
        __syncthreads();

        const float rel0 = s_vs0_rel[lane];
        const float rel1 = s_vs1_rel[lane];
        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            const u32 h = warp * 4u + hi;
            const float score = s_S[h][lane];
            const float tile_max = nc_warp_max_all(score);
            const float m_new = fmaxf(m_i[hi], tile_max);
            const float alpha = (m_i[hi] == -3.402823466e+38f || m_new == -3.402823466e+38f)
                ? 0.0f : exp2f(m_i[hi] - m_new);
            const float p = (score == -3.402823466e+38f) ? 0.0f : exp2f(score - m_new);
            l_i[hi] = l_i[hi] * alpha + nc_warp_sum_all(p);
            m_i[hi] = m_new;
            if (lane == 0u) s_alpha[h] = alpha;
            s_P0[h][lane] = __float2half(p * rel0);
            s_P1[h][lane] = __float2half(p * rel1);
        }
        __syncthreads();

        const u32 v_group = warp >> 1u;
        const __half (*s_P)[40] = (v_group == 0u) ? s_P0 : s_P1;
        const float vs_max = s_vs_max[v_group];
        const float alpha0 = s_alpha[g];
        const float alpha1 = s_alpha[g + 8u];

        const u32 pa0_0 = *reinterpret_cast<const u32*>(&s_P[g     ][2u * r     ]);
        const u32 pa1_0 = *reinterpret_cast<const u32*>(&s_P[g + 8u][2u * r     ]);
        const u32 pa2_0 = *reinterpret_cast<const u32*>(&s_P[g     ][2u * r + 8u]);
        const u32 pa3_0 = *reinterpret_cast<const u32*>(&s_P[g + 8u][2u * r + 8u]);
        const u32 pa0_1 = *reinterpret_cast<const u32*>(&s_P[g     ][16u + 2u * r     ]);
        const u32 pa1_1 = *reinterpret_cast<const u32*>(&s_P[g + 8u][16u + 2u * r     ]);
        const u32 pa2_1 = *reinterpret_cast<const u32*>(&s_P[g     ][16u + 2u * r + 8u]);
        const u32 pa3_1 = *reinterpret_cast<const u32*>(&s_P[g + 8u][16u + 2u * r + 8u]);

        // H4: 16x LDS.32 + __byte_perm for V tile (4x fewer SMEM loads, 0 bank conflicts).
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            const u32 vc4 = 256u + warp * 64u + half * 32u + (g << 2u);
            float pv[4][4] = {
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f, 0.0f}
            };
            constexpr u32 SEL[4] = {0x0040u, 0x0051u, 0x0062u, 0x0073u};
            {
                const u32 r0 = *reinterpret_cast<const u32*>(&s_KV[cur][2u * r     ][vc4]);
                const u32 r1 = *reinterpret_cast<const u32*>(&s_KV[cur][2u * r + 1u][vc4]);
                const u32 r2 = *reinterpret_cast<const u32*>(&s_KV[cur][2u * r + 8u][vc4]);
                const u32 r3 = *reinterpret_cast<const u32*>(&s_KV[cur][2u * r + 9u][vc4]);
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(static_cast<u16>(__byte_perm(r0, r1, SEL[j])));
                    const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(static_cast<u16>(__byte_perm(r2, r3, SEL[j])));
                    nc_mma_m16n8k16_f16(pv[j][0], pv[j][1], pv[j][2], pv[j][3], pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
                }
            }
            {
                const u32 r0 = *reinterpret_cast<const u32*>(&s_KV[cur][16u + 2u * r     ][vc4]);
                const u32 r1 = *reinterpret_cast<const u32*>(&s_KV[cur][16u + 2u * r + 1u][vc4]);
                const u32 r2 = *reinterpret_cast<const u32*>(&s_KV[cur][16u + 2u * r + 8u][vc4]);
                const u32 r3 = *reinterpret_cast<const u32*>(&s_KV[cur][16u + 2u * r + 9u][vc4]);
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    const u32 b0 = nc_cvt_e4m3x2_to_f16x2_u32(static_cast<u16>(__byte_perm(r0, r1, SEL[j])));
                    const u32 b1 = nc_cvt_e4m3x2_to_f16x2_u32(static_cast<u16>(__byte_perm(r2, r3, SEL[j])));
                    nc_mma_m16n8k16_f16(pv[j][0], pv[j][1], pv[j][2], pv[j][3], pa0_1, pa1_1, pa2_1, pa3_1, b0, b1);
                }
            }
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                const u32 nt = half * 4u + j;
                o_acc[nt][0] = fmaf(pv[j][0], vs_max, o_acc[nt][0] * alpha0);
                o_acc[nt][1] = fmaf(pv[j][1], vs_max, o_acc[nt][1] * alpha0);
                o_acc[nt][2] = fmaf(pv[j][2], vs_max, o_acc[nt][2] * alpha1);
                o_acc[nt][3] = fmaf(pv[j][3], vs_max, o_acc[nt][3] * alpha1);
            }
        }
        __syncthreads();
    }

    if (lane == 0u) {
        #pragma unroll
        for (u32 hi = 0u; hi < 4u; ++hi) {
            s_l[warp * 4u + hi] = l_i[hi];
        }
    }
    __syncthreads();

    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const float inv_l1 = (s_l[g + 8u] > 0.0f) ? (1.0f / s_l[g + 8u]) : 0.0f;
    float* __restrict__ o_h0 = out + (u64(row) * 16ULL + u64(g)) * 256ULL;
    float* __restrict__ o_h1 = out + (u64(row) * 16ULL + u64(g + 8u)) * 256ULL;
    // Permuted V-column order produces 4 contiguous output columns per (half, 2r) -> coalesced float4 stores.
    #pragma unroll
    for (u32 half = 0u; half < 2u; ++half) {
        const u32 b = half * 4u;
        const u32 c_even = warp * 64u + half * 32u + (2u * r) * 4u;
        const u32 c_odd  = c_even + 4u;
        *reinterpret_cast<float4*>(o_h0 + c_even) = make_float4(
            o_acc[b + 0u][0] * inv_l0, o_acc[b + 1u][0] * inv_l0,
            o_acc[b + 2u][0] * inv_l0, o_acc[b + 3u][0] * inv_l0);
        *reinterpret_cast<float4*>(o_h0 + c_odd) = make_float4(
            o_acc[b + 0u][1] * inv_l0, o_acc[b + 1u][1] * inv_l0,
            o_acc[b + 2u][1] * inv_l0, o_acc[b + 3u][1] * inv_l0);
        *reinterpret_cast<float4*>(o_h1 + c_even) = make_float4(
            o_acc[b + 0u][2] * inv_l1, o_acc[b + 1u][2] * inv_l1,
            o_acc[b + 2u][2] * inv_l1, o_acc[b + 3u][2] * inv_l1);
        *reinterpret_cast<float4*>(o_h1 + c_odd) = make_float4(
            o_acc[b + 0u][3] * inv_l1, o_acc[b + 1u][3] * inv_l1,
            o_acc[b + 2u][3] * inv_l1, o_acc[b + 3u][3] * inv_l1);
    }
#else
    (void)args; (void)q; (void)kv_cache; (void)topk_indices; (void)out;
#endif
}


// Single-pass register-cached dual wide readout + RMSNorm (`num_streams == 3`, `hidden == 3072`).
// Reads `streams` ONCE instead of 4x across pre-mixer `shortcut_normed` + `normed` on all 28 MoE layers!
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) kernel_nemochonk_wide_read_dual_rmsnorm_bf16(
    nc_args_wide_read args,
    const float* __restrict__ streams,
    const u16* __restrict__ read_logit_a,
    const u16* __restrict__ norm_w_a,
    float* __restrict__ out_a,
    const u16* __restrict__ read_logit_b,
    const u16* __restrict__ norm_w_b,
    float* __restrict__ out_b
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_fa[3], s_fb[3];
    __shared__ float s_pa[8], s_pb[8];
    if (tid < 3u) {
        s_fa[tid] = nc_sigmoid(nc_bf16_to_f32(read_logit_a[tid]));
        s_fb[tid] = nc_sigmoid(nc_bf16_to_f32(read_logit_b[tid]));
    }
    __syncthreads();

    const float fa0 = s_fa[0], fa1 = s_fa[1], fa2 = s_fa[2];
    const float fb0 = s_fb[0], fb1 = s_fb[1], fb2 = s_fb[2];
    const u32 h4 = args.hidden >> 2u; // 768 -> 3 iterations per thread!
    const u64 row_base = u64(row) * 3ULL * u64(args.hidden);
    const float4* __restrict__ st0 = reinterpret_cast<const float4*>(streams + row_base);
    const float4* __restrict__ st1 = st0 + h4;
    const float4* __restrict__ st2 = st1 + h4;

    float4 ma[3], mb[3];
    float ssa = 0.0f, ssb = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const float4 a = st0[i];
        const float4 b = st1[i];
        const float4 c = st2[i];
        float4 xa, xb;
        xa.x = fmaf(fa2, c.x, fmaf(fa1, b.x, fa0 * a.x));
        xa.y = fmaf(fa2, c.y, fmaf(fa1, b.y, fa0 * a.y));
        xa.z = fmaf(fa2, c.z, fmaf(fa1, b.z, fa0 * a.z));
        xa.w = fmaf(fa2, c.w, fmaf(fa1, b.w, fa0 * a.w));
        xb.x = fmaf(fb2, c.x, fmaf(fb1, b.x, fb0 * a.x));
        xb.y = fmaf(fb2, c.y, fmaf(fb1, b.y, fb0 * a.y));
        xb.z = fmaf(fb2, c.z, fmaf(fb1, b.z, fb0 * a.z));
        xb.w = fmaf(fb2, c.w, fmaf(fb1, b.w, fb0 * a.w));
        ma[j] = xa;
        mb[j] = xb;
        ssa = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, ssa))));
        ssb = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, ssb))));
    }

    ssa = nc_warp_sum(ssa);
    ssb = nc_warp_sum(ssb);
    if (lane == 0u) { s_pa[warp] = ssa; s_pb[warp] = ssb; }
    __syncthreads();
    if (warp == 0u) {
        float sa = (lane < 8u) ? s_pa[lane] : 0.0f;
        float sb = (lane < 8u) ? s_pb[lane] : 0.0f;
        sa = nc_warp_sum(sa);
        sb = nc_warp_sum(sb);
        if (lane == 0u) {
            s_pa[0] = rsqrtf(sa / float(args.hidden) + args.eps);
            s_pb[0] = rsqrtf(sb / float(args.hidden) + args.eps);
        }
    }
    __syncthreads();

    const float inv_a = s_pa[0];
    const float inv_b = s_pb[0];
    const uint2* __restrict__ wa4 = reinterpret_cast<const uint2*>(norm_w_a);
    const uint2* __restrict__ wb4 = reinterpret_cast<const uint2*>(norm_w_b);
    float4* __restrict__ da4 = reinterpret_cast<float4*>(out_a + u64(row) * u64(args.hidden));
    float4* __restrict__ db4 = reinterpret_cast<float4*>(out_b + u64(row) * u64(args.hidden));

    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const uint2 wa = wa4[i];
        const uint2 wb = wb4[i];
        const float2 wa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
        const float2 wa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
        const float2 wb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
        const float2 wb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
        da4[i] = make_float4(
            ma[j].x * inv_a * wa01.x, ma[j].y * inv_a * wa01.y,
            ma[j].z * inv_a * wa23.x, ma[j].w * inv_a * wa23.y
        );
        db4[i] = make_float4(
            mb[j].x * inv_b * wb01.x, mb[j].y * inv_b * wb01.y,
            mb[j].z * inv_b * wb23.x, mb[j].w * inv_b * wb23.y
        );
    }
}

struct nc_args_wide_wr_rd {
    u32 rows;
    u32 hidden;
    float max_forget;
    float eps;
};
static_assert(sizeof(nc_args_wide_wr_rd) == 16, "nc_args_wide_wr_rd layout");

// Single-pass register-cached wide_write + next wide_read_rmsnorm (`num_streams == 3`, `hidden == 3072`).
// Eliminates BOTH Pass-1 and Pass-2 DRAM reads of `streams` on all 32 `mixer -> FFN` transitions!
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) kernel_nemochonk_wide_write_and_read_rmsnorm_bf16(
    nc_args_wide_wr_rd args,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit,
    const u16* __restrict__ next_read_logit,
    const u16* __restrict__ next_norm_w,
    float* __restrict__ next_out
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_ws[3], s_rs[3], s_fr[3];
    __shared__ float s_p[8];
    if (tid < 3u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[tid]));
        s_rs[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[tid]));
        s_fr[tid] = nc_sigmoid(nc_bf16_to_f32(next_read_logit[tid]));
    }
    __syncthreads();

    const float w0 = s_ws[0], w1 = s_ws[1], w2 = s_ws[2];
    const float r0 = s_rs[0], r1 = s_rs[1], r2 = s_rs[2];
    const float f0 = s_fr[0], f1 = s_fr[1], f2 = s_fr[2];
    const u32 h4 = args.hidden >> 2u; // 768 -> 3 iterations per thread
    const u64 row_base = u64(row) * 3ULL * u64(args.hidden);
    float4* __restrict__ st0 = reinterpret_cast<float4*>(streams + row_base);
    float4* __restrict__ st1 = st0 + h4;
    float4* __restrict__ st2 = st1 + h4;
    const float4* __restrict__ up4 = reinterpret_cast<const float4*>(update + u64(row) * u64(args.hidden));

    float4 mix[3];
    float ss = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const float4 u = up4[i];
        float4 a = st0[i];
        float4 b = st1[i];
        float4 c = st2[i];
        a.x = fmaf(u.x, w0, a.x * r0); a.y = fmaf(u.y, w0, a.y * r0);
        a.z = fmaf(u.z, w0, a.z * r0); a.w = fmaf(u.w, w0, a.w * r0);
        b.x = fmaf(u.x, w1, b.x * r1); b.y = fmaf(u.y, w1, b.y * r1);
        b.z = fmaf(u.z, w1, b.z * r1); b.w = fmaf(u.w, w1, b.w * r1);
        c.x = fmaf(u.x, w2, c.x * r2); c.y = fmaf(u.y, w2, c.y * r2);
        c.z = fmaf(u.z, w2, c.z * r2); c.w = fmaf(u.w, w2, c.w * r2);
        st0[i] = a;
        st1[i] = b;
        st2[i] = c;
        float4 m;
        m.x = fmaf(f2, c.x, fmaf(f1, b.x, f0 * a.x));
        m.y = fmaf(f2, c.y, fmaf(f1, b.y, f0 * a.y));
        m.z = fmaf(f2, c.z, fmaf(f1, b.z, f0 * a.z));
        m.w = fmaf(f2, c.w, fmaf(f1, b.w, f0 * a.w));
        mix[j] = m;
        ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
    }

    ss = nc_warp_sum(ss);
    if (lane == 0u) s_p[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float sum = (lane < 8u) ? s_p[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) s_p[0] = rsqrtf(sum / float(args.hidden) + args.eps);
    }
    __syncthreads();

    const float inv_rms = s_p[0];
    const uint2* __restrict__ nw4 = reinterpret_cast<const uint2*>(next_norm_w);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(next_out + u64(row) * u64(args.hidden));
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const uint2 nw = nw4[i];
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.y));
        dst4[i] = make_float4(
            mix[j].x * inv_rms * w01.x, mix[j].y * inv_rms * w01.y,
            mix[j].z * inv_rms * w23.x, mix[j].w * inv_rms * w23.y
        );
    }
}

struct nc_args_wide_wr_dual_rd {
    u32 rows;
    u32 hidden;
    u32 has_extra;
    u32 has_b;
    float max_forget;
    float eps;
};
static_assert(sizeof(nc_args_wide_wr_dual_rd) == 24, "nc_args_wide_wr_dual_rd layout");

// Single-pass register-cached cross-layer wide_write (+ optional extra_update) + next-layer single or dual
// wide_read_rmsnorm (`num_streams == 3`, `hidden == 3072`). Eliminates ALL 39 cross-layer `streams` DRAM reads!
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_wide_write_and_dual_read_rmsnorm_bf16(
    nc_args_wide_wr_dual_rd args,
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit,
    const u16* __restrict__ next_read_logit_a,
    const u16* __restrict__ next_norm_w_a,
    float* __restrict__ next_out_a,
    const u16* __restrict__ next_read_logit_b,
    const u16* __restrict__ next_norm_w_b,
    float* __restrict__ next_out_b
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    __shared__ float s_ws[3], s_rs[3], s_fa[3], s_fb[3];
    __shared__ float s_pa[8], s_pb[8];
    if (tid < 3u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[tid]));
        s_rs[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[tid]));
        s_fa[tid] = nc_sigmoid(nc_bf16_to_f32(next_read_logit_a[tid]));
        s_fb[tid] = (args.has_b != 0u) ? nc_sigmoid(nc_bf16_to_f32(next_read_logit_b[tid])) : 0.0f;
    }
    __syncthreads();

    const float w0 = s_ws[0], w1 = s_ws[1], w2 = s_ws[2];
    const float r0 = s_rs[0], r1 = s_rs[1], r2 = s_rs[2];
    const float fa0 = s_fa[0], fa1 = s_fa[1], fa2 = s_fa[2];
    const float fb0 = s_fb[0], fb1 = s_fb[1], fb2 = s_fb[2];
    const bool has_extra = (args.has_extra != 0u);
    const bool has_b = (args.has_b != 0u);

    const u32 h4 = args.hidden >> 2u; // 768 -> 3 iterations per thread
    const u64 row_base = u64(row) * 3ULL * u64(args.hidden);
    float4* __restrict__ st0 = reinterpret_cast<float4*>(streams + row_base);
    float4* __restrict__ st1 = st0 + h4;
    float4* __restrict__ st2 = st1 + h4;
    const float4* __restrict__ up4 = reinterpret_cast<const float4*>(update + u64(row) * u64(args.hidden));
    const float4* __restrict__ ex4 = has_extra
        ? reinterpret_cast<const float4*>(extra_update + u64(row) * u64(args.hidden))
        : nullptr;

    float4 ma[3], mb[3];
    float ssa = 0.0f, ssb = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        float4 u = up4[i];
        if (has_extra) {
            const float4 ex = ex4[i];
            u.x += ex.x; u.y += ex.y; u.z += ex.z; u.w += ex.w;
        }
        float4 a = st0[i];
        float4 b = st1[i];
        float4 c = st2[i];
        a.x = fmaf(u.x, w0, a.x * r0); a.y = fmaf(u.y, w0, a.y * r0);
        a.z = fmaf(u.z, w0, a.z * r0); a.w = fmaf(u.w, w0, a.w * r0);
        b.x = fmaf(u.x, w1, b.x * r1); b.y = fmaf(u.y, w1, b.y * r1);
        b.z = fmaf(u.z, w1, b.z * r1); b.w = fmaf(u.w, w1, b.w * r1);
        c.x = fmaf(u.x, w2, c.x * r2); c.y = fmaf(u.y, w2, c.y * r2);
        c.z = fmaf(u.z, w2, c.z * r2); c.w = fmaf(u.w, w2, c.w * r2);
        st0[i] = a;
        st1[i] = b;
        st2[i] = c;

        float4 xa;
        xa.x = fmaf(fa2, c.x, fmaf(fa1, b.x, fa0 * a.x));
        xa.y = fmaf(fa2, c.y, fmaf(fa1, b.y, fa0 * a.y));
        xa.z = fmaf(fa2, c.z, fmaf(fa1, b.z, fa0 * a.z));
        xa.w = fmaf(fa2, c.w, fmaf(fa1, b.w, fa0 * a.w));
        ma[j] = xa;
        ssa = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, ssa))));

        if (has_b) {
            float4 xb;
            xb.x = fmaf(fb2, c.x, fmaf(fb1, b.x, fb0 * a.x));
            xb.y = fmaf(fb2, c.y, fmaf(fb1, b.y, fb0 * a.y));
            xb.z = fmaf(fb2, c.z, fmaf(fb1, b.z, fb0 * a.z));
            xb.w = fmaf(fb2, c.w, fmaf(fb1, b.w, fb0 * a.w));
            mb[j] = xb;
            ssb = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, ssb))));
        }
    }

    ssa = nc_warp_sum(ssa);
    if (has_b) ssb = nc_warp_sum(ssb);
    if (lane == 0u) {
        s_pa[warp] = ssa;
        if (has_b) s_pb[warp] = ssb;
    }
    __syncthreads();
    if (warp == 0u) {
        float sa = (lane < 8u) ? s_pa[lane] : 0.0f;
        sa = nc_warp_sum(sa);
        if (lane == 0u) s_pa[0] = rsqrtf(sa / float(args.hidden) + args.eps);
        if (has_b) {
            float sb = (lane < 8u) ? s_pb[lane] : 0.0f;
            sb = nc_warp_sum(sb);
            if (lane == 0u) s_pb[0] = rsqrtf(sb / float(args.hidden) + args.eps);
        }
    }
    __syncthreads();

    const float inv_a = s_pa[0];
    const uint2* __restrict__ wa4 = reinterpret_cast<const uint2*>(next_norm_w_a);
    float4* __restrict__ da4 = reinterpret_cast<float4*>(next_out_a + u64(row) * u64(args.hidden));
    const float inv_b = has_b ? s_pb[0] : 0.0f;
    const uint2* __restrict__ wb4 = has_b ? reinterpret_cast<const uint2*>(next_norm_w_b) : nullptr;
    float4* __restrict__ db4 = has_b ? reinterpret_cast<float4*>(next_out_b + u64(row) * u64(args.hidden)) : nullptr;

    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const uint2 wa = wa4[i];
        const float2 wa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
        const float2 wa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
        da4[i] = make_float4(
            ma[j].x * inv_a * wa01.x, ma[j].y * inv_a * wa01.y,
            ma[j].z * inv_a * wa23.x, ma[j].w * inv_a * wa23.y
        );
        if (has_b) {
            const uint2 wb = wb4[i];
            const float2 wb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 wb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            db4[i] = make_float4(
                mb[j].x * inv_b * wb01.x, mb[j].y * inv_b * wb01.y,
                mb[j].z * inv_b * wb23.x, mb[j].w * inv_b * wb23.y
            );
        }
    }
}

// ============================================================================
// Phase 2 Prefill QMMA MoE v2: L2-Cohorted 2x4 W1 (TRANS_SC) + BN=128 W2
// (is_all_bk_live fast path, BF16 o_grouped) + Parallel Glue + Vec8 Combine
// ============================================================================

struct nc_moe_cohort_tile {
    u32 expert_id;
    u32 global_row; // row offset in gather_tok (W1 in) & o_grouped_bf16 (W2 out)
    u32 inter_row;  // cohort-local row offset in act_fp8 / act_scale
    u32 m_cnt;      // 1..BM
};
static_assert(sizeof(nc_moe_cohort_tile) == 16, "nc_moe_cohort_tile layout");

struct nc_args_moe_pf_hist {
    u32 total_slots;
    u32 n_experts;
};
static_assert(sizeof(nc_args_moe_pf_hist) == 8, "nc_args_moe_pf_hist layout");

// 48-CTA parallel expert histogram into pre-zeroed `d_hist[n_experts]`.
// Grid: (48, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_pf_bucket_hist(
    nc_args_moe_pf_hist args,
    const u32* __restrict__ topk_ids,
    u32* __restrict__ d_hist
) {
    __shared__ u32 s_h[512];
    const u32 tid = threadIdx.x;
    for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
        s_h[e] = 0u;
    }
    __syncthreads();
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + tid; i < args.total_slots; i += stride) {
        const u32 e = topk_ids[i];
        if (e < args.n_experts) {
            atomicAdd(&s_h[e], 1u);
        }
    }
    __syncthreads();
    for (u32 e = tid; e < args.n_experts; e += blockDim.x) {
        const u32 v = s_h[e];
        if (v != 0u) {
            atomicAdd(&d_hist[e], v);
        }
    }
}

struct nc_args_moe_pf_emit {
    u32 n_experts;
    u32 bm;
    u32 cohort_rows;
    u32 n_cohorts;
};
static_assert(sizeof(nc_args_moe_pf_emit) == 16, "nc_args_moe_pf_emit layout");

// Single-CTA parallel warp-scan tile emitter; zeroes `d_hist` on read.
// Supports up to 512 experts (2 experts per thread, 256 threads).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_pf_bucket_emit_par(
    nc_args_moe_pf_emit args,
    u32* __restrict__ d_hist,
    u32* __restrict__ d_cur,
    u32* __restrict__ d_counts,
    nc_moe_cohort_tile* __restrict__ d_tiles,
    u32* __restrict__ d_cohort_start,
    u32* __restrict__ d_cohort_cnt
) {
    __shared__ u32 sw_c[8];
    __shared__ u32 sw_t[8];
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;

    auto wscan_inc = [&](u32 v) -> u32 {
        #pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1u) {
            const u32 n = __shfl_up_sync(0xFFFFFFFFu, v, int(off));
            if (lane >= off) v += n;
        }
        return v;
    };

    for (u32 c = tid; c < args.n_cohorts; c += blockDim.x) {
        d_cohort_start[c] = (args.cohort_rows > 0u) ? 0x7FFFFFFFu : 0u;
        d_cohort_cnt[c] = 0u;
    }

    const u32 e0 = tid * 2u;
    const u32 e1 = e0 + 1u;
    const u32 c0 = (e0 < args.n_experts) ? d_hist[e0] : 0u;
    if (e0 < args.n_experts) d_hist[e0] = 0u;
    const u32 c1 = (e1 < args.n_experts) ? d_hist[e1] : 0u;
    if (e1 < args.n_experts) d_hist[e1] = 0u;

    const u32 t0 = (c0 > 0u) ? ((c0 + args.bm - 1u) / args.bm) : 0u;
    const u32 t1 = (c1 > 0u) ? ((c1 + args.bm - 1u) / args.bm) : 0u;

    const u32 ic = wscan_inc(c0 + c1);
    const u32 it = wscan_inc(t0 + t1);
    if (lane == 31u) {
        sw_c[warp] = ic;
        sw_t[warp] = it;
    }
    __syncthreads();

    if (warp == 0u) {
        const u32 vc = (lane < 8u) ? sw_c[lane] : 0u;
        const u32 vt = (lane < 8u) ? sw_t[lane] : 0u;
        const u32 pc = wscan_inc(vc);
        const u32 pt = wscan_inc(vt);
        if (lane < 8u) {
            sw_c[lane] = pc - vc;
            sw_t[lane] = pt - vt;
        }
        if (lane == 7u) {
            d_counts[0] = pt;
        }
    }
    __syncthreads();

    const u32 off0 = sw_c[warp] + ic - (c0 + c1);
    const u32 tp0 = sw_t[warp] + it - (t0 + t1);

    auto emit_one = [&](u32 e, u32 c, u32 off, u32 tp) {
        if (e >= args.n_experts) return;
        d_cur[e] = off;
        if (c > 0u) {
            u32 j = 0u;
            for (u32 sub = 0u; sub < c; sub += args.bm, ++j) {
                const u32 g_row = off + sub;
                const u32 rem = c - sub;
                const u32 m_cnt = (rem > args.bm) ? args.bm : rem;
                u32 cid = (args.cohort_rows > 0u) ? (g_row / args.cohort_rows) : 0u;
                if (cid >= args.n_cohorts) cid = args.n_cohorts - 1u;
                const u32 i_row = (args.cohort_rows > 0u) ? (g_row - cid * args.cohort_rows) : g_row;
                const u32 tidx = tp + j;
                d_tiles[tidx] = nc_moe_cohort_tile{e, g_row, i_row, m_cnt};
                atomicAdd(&d_cohort_cnt[cid], 1u);
                if (args.cohort_rows > 0u) {
                    atomicMin(&d_cohort_start[cid], tidx);
                }
            }
        }
    };
    emit_one(e0, c0, off0, tp0);
    emit_one(e1, c1, off0 + c0, tp0 + t0);

    if (args.cohort_rows > 0u) {
        __syncthreads();
        for (u32 c = tid; c < args.n_cohorts; c += blockDim.x) {
            if (d_cohort_cnt[c] == 0u) {
                d_cohort_start[c] = 0u;
            }
        }
    }
}

struct nc_args_moe_pf_scatter {
    u32 total_slots;
    u32 top_k;
    u32 n_experts;
    u32 _pad;
};
static_assert(sizeof(nc_args_moe_pf_scatter) == 16, "nc_args_moe_pf_scatter layout");

// Scatters `(slot -> grouped_pos)` and `(grouped_pos -> token_idx)` in parallel.
// Grid: (total_slots.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_pf_scatter(
    nc_args_moe_pf_scatter args,
    const u32* __restrict__ topk_ids,
    u32* __restrict__ d_cur,
    u32* __restrict__ gather_tok,
    u32* __restrict__ slot_to_pos
) {
    const u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= args.total_slots) return;
    const u32 e = topk_ids[s];
    if (e < args.n_experts) {
        const u32 dst = atomicAdd(&d_cur[e], 1u);
        gather_tok[dst] = s / args.top_k;
        slot_to_pos[s] = dst;
    } else {
        slot_to_pos[s] = 0xFFFFFFFFu;
    }
}

struct nc_args_moe_w1_2x4 {
    u32 rows;
    u32 top_k;
    u32 in_dim;
    u32 max_out_dim;
    u32 inter_rows_cap;
    u32 cohort_idx;
    u32 use_cohort;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1_2x4) == 32, "nc_args_moe_w1_2x4 layout");

__device__ __forceinline__ u8 nc_f32_to_e4m3_fast(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return u8(nc_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
#else
    return nc_f32_to_e4m3(v);
#endif
}

// 2x4 warp-layout Blackwell QMMA.SF W1 over compacted experts with L2 cohorting
// and transposed `[K/128][inter_rows_cap][4]` UE8M0 scale output (`TRANS_SC`).
// Each warp owns a full 32-col MXFP8 group -> zero `s_amax`, 1 epilogue barrier.
// SMEM (BM=96): 49,952 B -> 2 CTAs/SM at 100% SMEM carveout.
template <u32 BM>
__device__ __forceinline__ void nc_moe_mxfp4_w1_qmma_2x4_impl(
    nc_args_moe_w1_2x4 args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ gather_tok,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr u32 BN = 128u;
    constexpr u32 BK = 128u;
    constexpr u32 THREADS = 256u;
    constexpr u32 M_FRAGS = BM / 16u;
    constexpr u32 MF_W = M_FRAGS / 2u;
    constexpr u32 E2M1_MASK = 0x3C3C3C3Cu;

    const u32 tile_cnt = (args.use_cohort != 0u) ? d_cohort_cnt[args.cohort_idx] : d_counts[0];
    if (blockIdx.y >= tile_cnt) return;
    const u32 tile_base = (args.use_cohort != 0u) ? d_cohort_start[args.cohort_idx] : 0u;
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile * BN;
    if (n_base >= args.max_out_dim) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 wm = warp >> 2u; // 0..1
    const u32 wn = warp & 3u;  // 0..3

    __align__(16) __shared__ union {
        struct {
            u8 s_A[2][BM][BK + 16];
            u8 s_W[2][BN][BK / 2 + 16];
            u8 s_SA[2][BM][BK / 32];
            u8 s_SW[2][BN][BK / 32];
        } ml;
        struct {
            u8 s_q[BM][BN + 16];
            u8 s_sc[BM][4];
        } epi;
    } smem;
    __shared__ u32 s_wmask[8];

    const u32 K = args.in_dim;
    const u32 num_blocks_k = K >> 5u;
    const u32 num_slabs = K >> 7u;
    const u32 w1_row_bytes = K >> 1u;
    const u32 n_col_base = wn * 32u + g;
    const u32 num_n_blks = args.max_out_dim >> 5u;
    const u32 n_blk_base = n_base >> 5u;
    const u32 inter_cap = args.inter_rows_cap;

    for (u32 ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        const nc_moe_cohort_tile tile = tiles[tile_base + ti];
        const nc_expert_meta em = meta[tile.expert_id];
        const u32 m_cnt = tile.m_cnt;
        if (n_base >= em.n_live || m_cnt == 0u) continue;

        const u32 in_row_off = tile.global_row;
        const u32 out_row_off = tile.inter_row;
        const u32 active_frags = (m_cnt + 15u) >> 4u;

        auto issue_W_and_SW = [&](u32 st, u32 k_slab) {
            const u32 bk0 = k_slab >> 5u;
            constexpr u32 W_VECS = BN * 4u;
            #pragma unroll
            for (u32 idx = tid; idx < W_VECS; idx += THREADS) {
                const u32 r = idx >> 2u;
                const u32 wc = idx & 3u;
                const u32 n_abs = n_base + r;
                const bool pred = (n_abs < em.n_live) && (((k_slab >> 1u) + wc * 16u) < w1_row_bytes);
                const u64 abs_row = u64(em.offset) + u64(n_abs);
                const void* src = pred
                    ? static_cast<const void*>(w1_compact + abs_row * u64(w1_row_bytes) + (k_slab >> 1u) + wc * 16u)
                    : static_cast<const void*>(w1_compact);
                nc_cp_async_cg_16_l2_256(&smem.ml.s_W[st][r][wc * 16u], src, pred);
            }
            if (tid < BN) {
                const u32 n_abs = n_base + tid;
                const bool pred = (n_abs < em.n_live) && (bk0 + 3u < num_blocks_k);
                const u64 abs_row = u64(em.offset) + u64(n_abs);
                const void* src = pred
                    ? static_cast<const void*>(s1_compact + abs_row * u64(num_blocks_k) + bk0)
                    : static_cast<const void*>(s1_compact);
                nc_cp_async_ca_4(&smem.ml.s_SW[st][tid][0], src, pred);
            }
        };

        auto issue_A_and_SA = [&](u32 st, u32 k_slab) {
            const u32 bk0 = k_slab >> 5u;
            constexpr u32 A_VECS = BM * 8u;
            #pragma unroll
            for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
                const u32 am = idx >> 3u;
                const u32 ac = idx & 7u;
                const bool pred = (am < m_cnt) && ((k_slab + ac * 16u) < K);
                const u32 src_row = pred ? __ldg(&gather_tok[in_row_off + am]) : 0u;
                const void* src = pred
                    ? static_cast<const void*>(x_fp8_perm + u64(src_row) * u64(K) + k_slab + ac * 16u)
                    : static_cast<const void*>(x_fp8_perm);
                nc_cp_async_cg_16_l2_256(&smem.ml.s_A[st][am][ac * 16u], src, pred);
            }
            if (tid < BM) {
                const bool pred = (tid < m_cnt) && (bk0 + 3u < num_blocks_k);
                const u32 src_row = pred ? __ldg(&gather_tok[in_row_off + tid]) : 0u;
                const void* src = pred
                    ? static_cast<const void*>(x_scale + u64(src_row) * u64(num_blocks_k) + bk0)
                    : static_cast<const void*>(x_scale);
                nc_cp_async_ca_4(&smem.ml.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[MF_W][4][4];
        #pragma unroll
        for (u32 mf = 0u; mf < MF_W; ++mf) {
            #pragma unroll
            for (u32 ns = 0u; ns < 4u; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        issue_A_and_SA(0u, 0u);
        issue_W_and_SW(0u, 0u);
        nc_cp_async_commit();
        if (num_slabs > 1u) {
            issue_A_and_SA(1u, BK);
            issue_W_and_SW(1u, BK);
            nc_cp_async_commit();
        }

        for (u32 slab = 0u; slab < num_slabs; ++slab) {
            if (slab + 1u < num_slabs) nc_cp_async_wait<1>();
            else                       nc_cp_async_wait<0>();
            __syncthreads();

            const u32 st = slab & 1u;
            u32 sfB[4];
            #pragma unroll
            for (u32 ns = 0u; ns < 4u; ++ns) {
                sfB[ns] = (t == 0u)
                    ? *reinterpret_cast<const u32*>(&smem.ml.s_SW[st][n_col_base + ns * 8u][0])
                    : 0x7F7F7F7Fu;
            }
            u32 sfA[MF_W];
            #pragma unroll
            for (u32 mf = 0u; mf < MF_W; ++mf) {
                const u32 m0 = (mf * 2u + wm) * 16u;
                if (t == 0u)      sfA[mf] = *reinterpret_cast<const u32*>(&smem.ml.s_SA[st][m0 + g     ][0]);
                else if (t == 1u) sfA[mf] = *reinterpret_cast<const u32*>(&smem.ml.s_SA[st][m0 + g + 8u][0]);
                else              sfA[mf] = 0x7F7F7F7Fu;
            }

            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value;
                const u32 wb = u32(ks) * 16u + 4u * t;
                const u32 ka = u32(ks) * 32u + 4u * t;
                u32 b0[4], b1[4];
                #pragma unroll
                for (u32 ns = 0u; ns < 4u; ++ns) {
                    const u32 x = *reinterpret_cast<const u32*>(&smem.ml.s_W[st][n_col_base + ns * 8u][wb]);
                    b0[ns] = (x << 2u) & E2M1_MASK;
                    b1[ns] = (x >> 2u) & E2M1_MASK;
                }
                #pragma unroll
                for (u32 mf = 0u; mf < MF_W; ++mf) {
                    const u32 m_f = mf * 2u + wm;
                    if (m_f < active_frags) {
                        const u32 m0 = m_f * 16u;
                        const u32 a0 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g     ][ka      ]);
                        const u32 a1 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g + 8u][ka      ]);
                        const u32 a2 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g     ][ka + 16u]);
                        const u32 a3 = *reinterpret_cast<const u32*>(&smem.ml.s_A[st][m0 + g + 8u][ka + 16u]);
                        #pragma unroll
                        for (u32 ns = 0u; ns < 4u; ++ns) {
                            nc_mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(
                                acc[mf][ns], a0, a1, a2, a3, b0[ns], b1[ns], sfA[mf], sfB[ns]
                            );
                        }
                    }
                }
            };
            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2u < num_slabs) {
                const u32 nxt = slab + 2u;
                issue_A_and_SA(nxt & 1u, nxt * BK);
                issue_W_and_SW(nxt & 1u, nxt * BK);
                nc_cp_async_commit();
            }
        }

        // `em.n_live` is block-aligned to 32 columns, so each warp's 32-col group is wholly live or dead.
        const bool grp_live = (n_base + wn * 32u) < em.n_live;
        u32 local_nz = 0u;
        #pragma unroll
        for (u32 mf = 0u; mf < MF_W; ++mf) {
            const u32 m_f = mf * 2u + wm;
            if (m_f < active_frags) {
                const u32 r0 = m_f * 16u + g;
                const u32 r1 = r0 + 8u;
                if (grp_live) {
                    #pragma unroll
                    for (u32 ns = 0u; ns < 4u; ++ns) {
                        acc[mf][ns][0] = nc_clamped_relu2(acc[mf][ns][0], args.clamp_scale);
                        acc[mf][ns][1] = nc_clamped_relu2(acc[mf][ns][1], args.clamp_scale);
                        acc[mf][ns][2] = nc_clamped_relu2(acc[mf][ns][2], args.clamp_scale);
                        acc[mf][ns][3] = nc_clamped_relu2(acc[mf][ns][3], args.clamp_scale);
                    }
                    float mx0 = fmaxf(fmaxf(acc[mf][0][0], acc[mf][0][1]),
                                      fmaxf(acc[mf][1][0], acc[mf][1][1]));
                    mx0 = fmaxf(mx0, fmaxf(fmaxf(acc[mf][2][0], acc[mf][2][1]),
                                           fmaxf(acc[mf][3][0], acc[mf][3][1])));
                    float mx1 = fmaxf(fmaxf(acc[mf][0][2], acc[mf][0][3]),
                                      fmaxf(acc[mf][1][2], acc[mf][1][3]));
                    mx1 = fmaxf(mx1, fmaxf(fmaxf(acc[mf][2][2], acc[mf][2][3]),
                                           fmaxf(acc[mf][3][2], acc[mf][3][3])));
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
                    if (r0 < m_cnt) {
                        u8 e0 = 127u;
                        float inv0 = 1.0f;
                        nc_ue8m0_from_amax_e4m3(mx0, e0, inv0);
                        if (t == 0u) smem.epi.s_sc[r0][wn] = e0;
                        #pragma unroll
                        for (u32 ns = 0u; ns < 4u; ++ns) {
                            const u32 lc0 = ns * 8u + 2u * t;
                            const u16 q01 = nc_f32x2_to_e4m3x2(
                                fminf(acc[mf][ns][0] * inv0, 448.0f),
                                fminf(acc[mf][ns][1] * inv0, 448.0f)
                            );
                            const u8 q0 = u8(q01 & 0xFFu);
                            const u8 q1 = u8(q01 >> 8u);
                            smem.epi.s_q[r0][wn * 32u + (lc0 >> 1u)]       = q0;
                            smem.epi.s_q[r0][wn * 32u + 16u + (lc0 >> 1u)] = q1;
                            if ((q0 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                            if ((q1 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1u));
                        }
                    }
                    if (r1 < m_cnt) {
                        u8 e1 = 127u;
                        float inv1 = 1.0f;
                        nc_ue8m0_from_amax_e4m3(mx1, e1, inv1);
                        if (t == 0u) smem.epi.s_sc[r1][wn] = e1;
                        #pragma unroll
                        for (u32 ns = 0u; ns < 4u; ++ns) {
                            const u32 lc0 = ns * 8u + 2u * t;
                            const u16 q23 = nc_f32x2_to_e4m3x2(
                                fminf(acc[mf][ns][2] * inv1, 448.0f),
                                fminf(acc[mf][ns][3] * inv1, 448.0f)
                            );
                            const u8 q2 = u8(q23 & 0xFFu);
                            const u8 q3 = u8(q23 >> 8u);
                            smem.epi.s_q[r1][wn * 32u + (lc0 >> 1u)]       = q2;
                            smem.epi.s_q[r1][wn * 32u + 16u + (lc0 >> 1u)] = q3;
                            if ((q2 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                            if ((q3 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1u));
                        }
                    }
                } else {
                    if (r0 < m_cnt && t == 0u) smem.epi.s_sc[r0][wn] = 127u;
                    if (r1 < m_cnt && t == 0u) smem.epi.s_sc[r1][wn] = 127u;
                }
            }
        }

        local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 16);
        local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 8);
        local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 4);
        local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 2);
        local_nz |= __shfl_xor_sync(0xFFFFFFFFu, local_nz, 1);
        if (lane == 0u) s_wmask[warp] = local_nz;
        __syncthreads(); // SINGLE epilogue barrier!

        if (tid < 4u && (n_blk_base + tid) < num_n_blks) {
            tile_col_mask[u64(tile_base + ti) * u64(num_n_blks) + n_blk_base + tid] =
                s_wmask[tid] | s_wmask[tid + 4u];
        }
        if (tid < m_cnt) {
            reinterpret_cast<u32*>(act_scale)[u64(n_tile) * u64(inter_cap) + out_row_off + tid] =
                *reinterpret_cast<const u32*>(smem.epi.s_sc[tid]);
        }
        const u32 total_u4 = m_cnt * 8u;
        for (u32 idx = tid; idx < total_u4; idx += THREADS) {
            const u32 rr = idx >> 3u;
            const u32 vc = idx & 7u;
            if ((n_base + vc * 16u) < em.n_live) {
                *reinterpret_cast<uint4*>(
                    act_fp8 + u64(out_row_off + rr) * u64(args.max_out_dim) + n_base + vc * 16u
                ) = *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16u]);
            }
        }
        __syncthreads();
    }
#else
    (void)args; (void)x_fp8_perm; (void)x_scale; (void)w1_compact; (void)s1_compact;
    (void)meta; (void)gather_tok; (void)tiles; (void)d_counts; (void)d_cohort_start;
    (void)d_cohort_cnt; (void)act_fp8; (void)act_scale; (void)tile_col_mask;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm64(
    nc_args_moe_w1_2x4 args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ gather_tok,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
    nc_moe_mxfp4_w1_qmma_2x4_impl<64u>(
        args, x_fp8_perm, x_scale, w1_compact, s1_compact, meta, gather_tok, tiles,
        d_counts, d_cohort_start, d_cohort_cnt, act_fp8, act_scale, tile_col_mask
    );
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm96(
    nc_args_moe_w1_2x4 args,
    const u8* __restrict__ x_fp8_perm,
    const u8* __restrict__ x_scale,
    const u8* __restrict__ w1_compact,
    const u8* __restrict__ s1_compact,
    const nc_expert_meta* __restrict__ meta,
    const u32* __restrict__ gather_tok,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u8* __restrict__ act_fp8,
    u8* __restrict__ act_scale,
    u32* __restrict__ tile_col_mask
) {
    nc_moe_mxfp4_w1_qmma_2x4_impl<96u>(
        args, x_fp8_perm, x_scale, w1_compact, s1_compact, meta, gather_tok, tiles,
        d_counts, d_cohort_start, d_cohort_cnt, act_fp8, act_scale, tile_col_mask
    );
}

struct nc_args_moe_w2_bn128 {
    u32 rows;
    u32 top_k;
    u32 max_in_dim;
    u32 out_dim;
    u32 orig_k_blocks;
    u32 inter_rows_cap;
    u32 cohort_idx;
    u32 use_cohort;
};
static_assert(sizeof(nc_args_moe_w2_bn128) == 32, "nc_args_moe_w2_bn128 layout");

// BN=128 (256T, 6 N-tiles for L=768) Blackwell QMMA.SF W2 over compacted column-major `w2_col`
// with L2 cohorting, `TRANS_SC` `cp.async.ca.4`, parallel ballot compaction + `is_all_bk_live`
// unpredicated fast loop, and contiguous BF16 `o_grouped_bf16` output.
// SMEM (BM=96): 46,628 B -> 2 CTAs/SM at 100% SMEM carveout.
template <u32 BM>
__device__ __forceinline__ void nc_moe_mxfp4_w2_qmma_bn128_impl(
    nc_args_moe_w2_bn128 args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale, // [K/128][inter_rows_cap][4]
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u16* __restrict__ o_grouped_bf16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr u32 BM_HALF = BM / 2u;
    constexpr u32 M_FRAGS_HALF = BM_HALF / 16u;
    constexpr u32 THREADS = 256u;
    constexpr u32 E2M1_MASK = 0x3C3C3C3Cu;

    const u32 tile_cnt = (args.use_cohort != 0u) ? d_cohort_cnt[args.cohort_idx] : d_counts[0];
    if (blockIdx.y >= tile_cnt) return;
    const u32 tile_base = (args.use_cohort != 0u) ? d_cohort_start[args.cohort_idx] : 0u;
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile << 7u;
    if (n_base >= args.out_dim) return;

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 mg = warp >> 2u; // 0..1
    const u32 wn = warp & 3u;  // 0..3
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;

    __align__(16) __shared__ u8 s_A[2][BM][144];
    __align__(16) __shared__ u8 s_SA[2][BM][4];
    __align__(16) __shared__ u8 s_W[2][4][32][64];
    __align__(16) __shared__ u8 s_SW[2][4][128];
    __shared__ u16 s_live_bk[128];
    __shared__ u32 s_live_msk[128];
    __shared__ u32 s_n_live;
    __shared__ u32 s_wc_b[8];

    const u32 num_bk = args.max_in_dim >> 5u;
    const u32 col_bytes = args.out_dim >> 1u;
    const u32 n_byte_base = n_base >> 1u;
    const u32 k_phys = 2u * (lane & 15u) + (lane >> 4u);
    const u32 p_warp = wn * 16u;
    const u32 m_grp0 = mg * BM_HALF;
    const u32 inter_cap = args.inter_rows_cap;

    for (u32 ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        const nc_moe_cohort_tile tile = tiles[tile_base + ti];
        const nc_expert_meta em = meta[tile.expert_id];
        const u32 m_cnt = tile.m_cnt;
        if (m_cnt == 0u) continue;

        const u32 in_row_off = tile.inter_row;
        const u32 out_row_off = tile.global_row;
        const u32 live_blks = (em.n_live >> 5u) < num_bk ? (em.n_live >> 5u) : num_bk;

        const u32 my_m = (tid < live_blks)
            ? __ldg(tile_col_mask + u64(tile_base + ti) * u64(num_bk) + tid)
            : 0u;
        const bool is_all_bk_live = __syncthreads_and((tid < live_blks) ? (my_m != 0u) : true);
        u32 n_live = live_blks;
        if (!is_all_bk_live) {
            const u32 my_b = __ballot_sync(0xFFFFFFFFu, my_m != 0u);
            if (lane == 0u) s_wc_b[warp] = __popc(my_b);
            __syncthreads();
            u32 woff = 0u;
            for (u32 w = 0u; w < warp; ++w) woff += s_wc_b[w];
            if (my_m != 0u) {
                const u32 pos = woff + __popc(my_b & ((1u << lane) - 1u));
                s_live_bk[pos] = u16(tid);
                s_live_msk[pos] = my_m;
            }
            if (tid == 0u) {
                u32 tot = 0u;
                for (u32 w = 0u; w < 8u; ++w) tot += s_wc_b[w];
                s_n_live = tot;
            }
            __syncthreads();
            n_live = s_n_live;
        }

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (u32 ns = 0u; ns < 4u; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        if (n_live > 0u) {
            const u64 exp_s2_base = u64(tile.expert_id) * u64(args.orig_k_blocks) * u64(args.out_dim);
            const u32 active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15u) >> 4u) : 0u;

            if (is_all_bk_live && ((live_blks & 3u) == 0u)) {
                const u32 n_quads_full = live_blks >> 2u;
                const bool full_m = (m_cnt == BM);
                auto issue_128 = [&](u32 st, u32 qi) {
                    const u32 li_base = qi << 2u;
                    const u32 k_base = li_base << 5u;
                    constexpr u32 A_VECS = BM * 8u;
                    if (full_m) {
                        #pragma unroll
                        for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
                            const u32 am = idx >> 3u;
                            const u32 ac = idx & 7u;
                            nc_cp_async_cg_16_u(
                                &s_A[st][am][ac << 4u],
                                act_fp8 + u64(in_row_off + am) * u64(args.max_in_dim) + k_base + (ac << 4u)
                            );
                        }
                        if (tid < BM) {
                            nc_cp_async_ca_4_u(
                                &s_SA[st][tid][0],
                                reinterpret_cast<const u32*>(act_scale) + u64(qi) * u64(inter_cap) + in_row_off + tid
                            );
                        }
                    } else {
                        #pragma unroll
                        for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
                            const u32 am = idx >> 3u;
                            const u32 ac = idx & 7u;
                            const bool pred = (am < m_cnt);
                            const void* src = pred
                                ? static_cast<const void*>(act_fp8 + u64(in_row_off + am) * u64(args.max_in_dim) + k_base + (ac << 4u))
                                : static_cast<const void*>(act_fp8);
                            nc_cp_async_cg_16(&s_A[st][am][ac << 4u], src, pred);
                        }
                        if (tid < BM) {
                            if (tid < m_cnt) {
                                nc_cp_async_ca_4_u(
                                    &s_SA[st][tid][0],
                                    reinterpret_cast<const u32*>(act_scale) + u64(qi) * u64(inter_cap) + in_row_off + tid
                                );
                            } else {
                                *reinterpret_cast<u32*>(&s_SA[st][tid][0]) = 0x7F7F7F7Fu;
                            }
                        }
                    }
                    if (tid < 32u) {
                        const u32 sub = tid >> 3u;
                        const u32 c16 = tid & 7u;
                        const u32 orig_blk = u32(__ldg(live_blk_idx + u64(em.offset) + (u64(li_base + sub) << 5u)));
                        nc_cp_async_cg_16_u(
                            &s_SW[st][sub][c16 << 4u],
                            s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + n_base + (c16 << 4u)
                        );
                    }
                    #pragma unroll
                    for (u32 idx = tid; idx < 512u; idx += THREADS) {
                        const u32 sub = idx >> 7u;
                        const u32 rem = idx & 127u;
                        const u32 k_in = rem >> 2u;
                        const u32 c16 = rem & 3u;
                        const u64 abs_col = u64(em.offset) + (u64(li_base + sub) << 5u) + u64(k_in);
                        nc_cp_async_cg_16_l2_256_u(
                            &s_W[st][sub][k_in][c16 << 4u],
                            w2_col + abs_col * u64(col_bytes) + n_byte_base + (c16 << 4u)
                        );
                    }
                    nc_cp_async_commit();
                };

                issue_128(0u, 0u);
                if (n_quads_full > 1u) issue_128(1u, 1u);
                for (u32 qi = 0u; qi < n_quads_full; ++qi) {
                    if (qi + 1u < n_quads_full) nc_cp_async_wait<1>();
                    else                        nc_cp_async_wait<0>();
                    __syncthreads();

                    const u32 cur = qi & 1u;
                    u32 sfA_f[M_FRAGS_HALF];
                    #pragma unroll
                    for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                        const u32 m0 = m_grp0 + mf * 16u;
                        if (t == 0u)      sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g     ][0]);
                        else if (t == 1u) sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g + 8u][0]);
                        else              sfA_f[mf] = 0x7F7F7F7Fu;
                    }

                    auto run_sub_f = [&](auto sub_tag) {
                        constexpr int sub = decltype(sub_tag)::value;
                        u32 r0, r1, r2, r3;
                        nc_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                        const u32 b0_0 = (r0 << 2u) & E2M1_MASK;
                        const u32 b1_0 = (r2 << 2u) & E2M1_MASK;
                        const u32 b0_1 = (r0 >> 2u) & E2M1_MASK;
                        const u32 b1_1 = (r2 >> 2u) & E2M1_MASK;
                        const u32 b0_2 = (r1 << 2u) & E2M1_MASK;
                        const u32 b1_2 = (r3 << 2u) & E2M1_MASK;
                        const u32 b0_3 = (r1 >> 2u) & E2M1_MASK;
                        const u32 b1_3 = (r3 >> 2u) & E2M1_MASK;

                        const u32 sfB0 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g     ]) : 0x7Fu;
                        const u32 sfB1 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g + 1u]) : 0x7Fu;
                        const u32 sfB2 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g     ]) : 0x7Fu;
                        const u32 sfB3 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g + 1u]) : 0x7Fu;

                        const u32 ka = (u32(sub) << 5u) + 4u * t;
                        #pragma unroll
                        for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                const u32 m0 = m_grp0 + mf * 16u;
                                const u32 a0 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka      ]);
                                const u32 a1 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka      ]);
                                const u32 a2 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka + 16u]);
                                const u32 a3 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka + 16u]);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                            }
                        }
                    };
                    run_sub_f(std::integral_constant<int, 0>{});
                    run_sub_f(std::integral_constant<int, 1>{});
                    run_sub_f(std::integral_constant<int, 2>{});
                    run_sub_f(std::integral_constant<int, 3>{});
                    __syncthreads();
                    if (qi + 2u < n_quads_full) issue_128(cur, qi + 2u);
                }
            } else {
                const u32 n_quads = (n_live + 3u) >> 2u;
                auto issue_sp = [&](u32 st, u32 qi) {
                    const u32 li_base = qi << 2u;
                    constexpr u32 A_VECS = BM * 8u;
                    #pragma unroll
                    for (u32 idx = tid; idx < A_VECS; idx += THREADS) {
                        const u32 am = idx >> 3u;
                        const u32 ac = idx & 7u;
                        const u32 sub = ac >> 1u;
                        const u32 ac_in = ac & 1u;
                        const u32 li = li_base + sub;
                        const bool pred = (am < m_cnt) && (li < n_live);
                        const u32 bk = pred ? (is_all_bk_live ? li : u32(s_live_bk[li])) : 0u;
                        const void* src = pred
                            ? static_cast<const void*>(act_fp8 + u64(in_row_off + am) * u64(args.max_in_dim) + (bk << 5u) + (ac_in << 4u))
                            : static_cast<const void*>(act_fp8);
                        nc_cp_async_cg_16(&s_A[st][am][ac << 4u], src, pred);
                    }
                    #pragma unroll
                    for (u32 idx = tid; idx < BM * 4u; idx += THREADS) {
                        const u32 am = idx >> 2u;
                        const u32 sub = idx & 3u;
                        const u32 li = li_base + sub;
                        const bool pred = (am < m_cnt) && (li < n_live);
                        if (pred) {
                            const u32 bk = is_all_bk_live ? li : u32(s_live_bk[li]);
                            s_SA[st][am][sub] = __ldg(
                                act_scale + (u64(bk >> 2u) * u64(inter_cap) + in_row_off + am) * 4ULL + (bk & 3u)
                            );
                        } else {
                            s_SA[st][am][sub] = 127u;
                        }
                    }
                    if (tid < 32u) {
                        const u32 sub = tid >> 3u;
                        const u32 c16 = tid & 7u;
                        const u32 li = li_base + sub;
                        const bool pred = (li < n_live) && ((n_base + (c16 << 4u)) < args.out_dim);
                        const u32 bk = pred ? (is_all_bk_live ? li : u32(s_live_bk[li])) : 0u;
                        const u32 orig_blk = pred ? u32(__ldg(live_blk_idx + u64(em.offset) + (u64(bk) << 5u))) : 0u;
                        const void* src = pred
                            ? static_cast<const void*>(s2_blk + exp_s2_base + u64(orig_blk) * u64(args.out_dim) + n_base + (c16 << 4u))
                            : static_cast<const void*>(s2_blk);
                        nc_cp_async_cg_16(&s_SW[st][sub][c16 << 4u], src, pred);
                    }
                    #pragma unroll
                    for (u32 idx = tid; idx < 512u; idx += THREADS) {
                        const u32 sub = idx >> 7u;
                        const u32 rem = idx & 127u;
                        const u32 k_in = rem >> 2u;
                        const u32 c16 = rem & 3u;
                        const u32 li = li_base + sub;
                        const bool msk_ok = is_all_bk_live || (((s_live_msk[li] >> k_in) & 1u) != 0u);
                        const bool pred = (li < n_live) && msk_ok && ((n_byte_base + (c16 << 4u)) < col_bytes);
                        const u32 bk = (li < n_live) ? (is_all_bk_live ? li : u32(s_live_bk[li])) : 0u;
                        const u64 abs_col = u64(em.offset) + (u64(bk) << 5u) + u64(k_in);
                        const void* src = pred
                            ? static_cast<const void*>(w2_col + abs_col * u64(col_bytes) + n_byte_base + (c16 << 4u))
                            : static_cast<const void*>(w2_col);
                        nc_cp_async_cg_16_l2_256(&s_W[st][sub][k_in][c16 << 4u], src, pred);
                    }
                    nc_cp_async_commit();
                };

                issue_sp(0u, 0u);
                if (n_quads > 1u) issue_sp(1u, 1u);
                for (u32 qi = 0u; qi < n_quads; ++qi) {
                    if (qi + 1u < n_quads) nc_cp_async_wait<1>();
                    else                   nc_cp_async_wait<0>();
                    __syncthreads();

                    const u32 cur = qi & 1u;
                    u32 sfA_f[M_FRAGS_HALF];
                    #pragma unroll
                    for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                        const u32 m0 = m_grp0 + mf * 16u;
                        if (t == 0u)      sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g     ][0]);
                        else if (t == 1u) sfA_f[mf] = *reinterpret_cast<const u32*>(&s_SA[cur][m0 + g + 8u][0]);
                        else              sfA_f[mf] = 0x7F7F7F7Fu;
                    }

                    auto run_sub_s = [&](auto sub_tag) {
                        constexpr int sub = decltype(sub_tag)::value;
                        if ((qi << 2u) + u32(sub) >= n_live) return;
                        u32 r0, r1, r2, r3;
                        nc_ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                        const u32 b0_0 = (r0 << 2u) & E2M1_MASK;
                        const u32 b1_0 = (r2 << 2u) & E2M1_MASK;
                        const u32 b0_1 = (r0 >> 2u) & E2M1_MASK;
                        const u32 b1_1 = (r2 >> 2u) & E2M1_MASK;
                        const u32 b0_2 = (r1 << 2u) & E2M1_MASK;
                        const u32 b1_2 = (r3 << 2u) & E2M1_MASK;
                        const u32 b0_3 = (r1 >> 2u) & E2M1_MASK;
                        const u32 b1_3 = (r3 >> 2u) & E2M1_MASK;

                        const u32 sfB0 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g     ]) : 0x7Fu;
                        const u32 sfB1 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 2u * g + 1u]) : 0x7Fu;
                        const u32 sfB2 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g     ]) : 0x7Fu;
                        const u32 sfB3 = (t == 0u) ? u32(s_SW[cur][sub][wn * 32u + 16u + 2u * g + 1u]) : 0x7Fu;

                        const u32 ka = (u32(sub) << 5u) + 4u * t;
                        #pragma unroll
                        for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                const u32 m0 = m_grp0 + mf * 16u;
                                const u32 a0 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka      ]);
                                const u32 a1 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka      ]);
                                const u32 a2 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g     ][ka + 16u]);
                                const u32 a3 = *reinterpret_cast<const u32*>(&s_A[cur][m0 + g + 8u][ka + 16u]);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                                nc_mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                            }
                        }
                    };
                    run_sub_s(std::integral_constant<int, 0>{});
                    run_sub_s(std::integral_constant<int, 1>{});
                    run_sub_s(std::integral_constant<int, 2>{});
                    run_sub_s(std::integral_constant<int, 3>{});
                    __syncthreads();
                    if (qi + 2u < n_quads) issue_sp(cur, qi + 2u);
                }
            }
        }

        const u32 col0 = n_base + wn * 32u + 4u * t;
        const u32 col1 = col0 + 16u;
        #pragma unroll
        for (u32 mf = 0u; mf < M_FRAGS_HALF; ++mf) {
            const u32 r0 = m_grp0 + mf * 16u + g;
            const u32 r1 = r0 + 8u;
            if (r0 < m_cnt) {
                u16* dst0 = o_grouped_bf16 + u64(out_row_off + r0) * u64(args.out_dim);
                if (col0 + 3u < args.out_dim) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[mf][0][0], acc[mf][1][0]);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[mf][0][1], acc[mf][1][1]);
                    uint2 v;
                    v.x = *reinterpret_cast<const u32*>(&p0);
                    v.y = *reinterpret_cast<const u32*>(&p1);
                    *reinterpret_cast<uint2*>(dst0 + col0) = v;
                }
                if (col1 + 3u < args.out_dim) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[mf][2][0], acc[mf][3][0]);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[mf][2][1], acc[mf][3][1]);
                    uint2 v;
                    v.x = *reinterpret_cast<const u32*>(&p0);
                    v.y = *reinterpret_cast<const u32*>(&p1);
                    *reinterpret_cast<uint2*>(dst0 + col1) = v;
                }
            }
            if (r1 < m_cnt) {
                u16* dst1 = o_grouped_bf16 + u64(out_row_off + r1) * u64(args.out_dim);
                if (col0 + 3u < args.out_dim) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[mf][0][2], acc[mf][1][2]);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[mf][0][3], acc[mf][1][3]);
                    uint2 v;
                    v.x = *reinterpret_cast<const u32*>(&p0);
                    v.y = *reinterpret_cast<const u32*>(&p1);
                    *reinterpret_cast<uint2*>(dst1 + col0) = v;
                }
                if (col1 + 3u < args.out_dim) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[mf][2][2], acc[mf][3][2]);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[mf][2][3], acc[mf][3][3]);
                    uint2 v;
                    v.x = *reinterpret_cast<const u32*>(&p0);
                    v.y = *reinterpret_cast<const u32*>(&p1);
                    *reinterpret_cast<uint2*>(dst1 + col1) = v;
                }
            }
        }
        __syncthreads();
    }
#else
    (void)args; (void)act_fp8; (void)act_scale; (void)tile_col_mask; (void)w2_col;
    (void)s2_blk; (void)live_blk_idx; (void)meta; (void)tiles; (void)d_counts;
    (void)d_cohort_start; (void)d_cohort_cnt; (void)o_grouped_bf16;
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm64(
    nc_args_moe_w2_bn128 args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale,
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u16* __restrict__ o_grouped_bf16
) {
    nc_moe_mxfp4_w2_qmma_bn128_impl<64u>(
        args, act_fp8, act_scale, tile_col_mask, w2_col, s2_blk, live_blk_idx, meta,
        tiles, d_counts, d_cohort_start, d_cohort_cnt, o_grouped_bf16
    );
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm96(
    nc_args_moe_w2_bn128 args,
    const u8* __restrict__ act_fp8,
    const u8* __restrict__ act_scale,
    const u32* __restrict__ tile_col_mask,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ live_blk_idx,
    const nc_expert_meta* __restrict__ meta,
    const nc_moe_cohort_tile* __restrict__ tiles,
    const u32* __restrict__ d_counts,
    const u32* __restrict__ d_cohort_start,
    const u32* __restrict__ d_cohort_cnt,
    u16* __restrict__ o_grouped_bf16
) {
    nc_moe_mxfp4_w2_qmma_bn128_impl<96u>(
        args, act_fp8, act_scale, tile_col_mask, w2_col, s2_blk, live_blk_idx, meta,
        tiles, d_counts, d_cohort_start, d_cohort_cnt, o_grouped_bf16
    );
}

struct nc_args_moe_combine_bf16 {
    u32 rows;
    u32 top_k;
    u32 dim;
    u32 _pad;
};
static_assert(sizeof(nc_args_moe_combine_bf16) == 16, "nc_args_moe_combine_bf16 layout");

// Vectorized uint4 (8-BF16) top-k combine from contiguous `o_grouped_bf16` -> FP32 `out_latent`.
// For `dim == 768`: 2 tokens/block, 192 threads (96 threads/token * 8 cols = 768).
// Generic for any `dim % 8 == 0`: launch `blockDim.x = cols8 * toks_per_blk`, `grid = rows.div_ceil(toks_per_blk)`.
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_moe_combine_grouped_bf16_vec8(
    nc_args_moe_combine_bf16 args,
    const u16* __restrict__ o_grouped_bf16,
    const u32* __restrict__ slot_to_pos,
    const float* __restrict__ topk_weights,
    float* __restrict__ out_latent
) {
    const u32 cols8 = args.dim >> 3u;
    const u32 toks_per_blk = blockDim.x / cols8;
    const u32 tid = threadIdx.x;
    const u32 lt = tid / cols8;
    const u32 lc = tid - lt * cols8;
    if (lt >= toks_per_blk) return;
    const u32 t = blockIdx.x * toks_per_blk + lt;
    if (t >= args.rows) return;

    const u32 col8 = lc << 3u;
    const u32* sp = slot_to_pos + u64(t) * u64(args.top_k);
    const float* sw = topk_weights + u64(t) * u64(args.top_k);
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k = 0u; k < args.top_k; ++k) {
        const u32 pos = sp[k];
        if (pos != 0xFFFFFFFFu) {
            const float w = sw[k];
            const uint4 v = *reinterpret_cast<const uint4*>(
                o_grouped_bf16 + u64(pos) * u64(args.dim) + col8
            );
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                const float2 vf = __bfloat1622float2(v2[j]);
                s[j * 2u + 0u] = fmaf(w, vf.x, s[j * 2u + 0u]);
                s[j * 2u + 1u] = fmaf(w, vf.y, s[j * 2u + 1u]);
            }
        }
    }
    float* dst = out_latent + u64(t) * u64(args.dim) + col8;
    *reinterpret_cast<float4*>(dst) = make_float4(s[0], s[1], s[2], s[3]);
    *reinterpret_cast<float4*>(dst + 4u) = make_float4(s[4], s[5], s[6], s[7]);
}

// ============================================================================
// Phase 2 Prefill Wide-Residual: BF16 `wide_streams`, Deferred Mixer Write
// (`wide_defer`), and Fused MXFP8-LT Quantization (`D == 3072`, `num_streams == 3`)
// ============================================================================

struct nc_args_embed_wide_bf16s {
    u32 rows;
    u32 hidden;
    u32 num_streams;
    u32 write_embeds_f32;
};
static_assert(sizeof(nc_args_embed_wide_bf16s) == 16, "nc_args_embed_wide_bf16s layout");

// Embeds tokens directly into BF16 `streams [rows, num_streams, hidden]` (and optionally
// FP32 `embeds_f32 [rows, hidden]` when MTP absorb needs it).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) kernel_nemochonk_embed_wide_bf16streams(
    nc_args_embed_wide_bf16s args,
    const u32* __restrict__ tokens,
    const u16* __restrict__ tok_embeddings,
    u16* __restrict__ streams_bf16,
    float* __restrict__ embeds_f32
) {
    const u32 row = blockIdx.x;
    if (row >= args.rows) return;
    const u32 tid = threadIdx.x;
    const u32 tok = tokens[row];
    const u32 h8 = args.hidden >> 3u;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        tok_embeddings + u64(tok) * u64(args.hidden)
    );
    const u64 row_base = u64(row) * u64(args.num_streams) * u64(args.hidden);
    for (u32 i = tid; i < h8; i += blockDim.x) {
        const uint4 v = src[i];
        for (u32 s = 0u; s < args.num_streams; ++s) {
            reinterpret_cast<uint4*>(streams_bf16 + row_base + u64(s) * u64(args.hidden))[i] = v;
        }
        if (args.write_embeds_f32 != 0u) {
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 f0 = __bfloat1622float2(v2[0]);
            const float2 f1 = __bfloat1622float2(v2[1]);
            const float2 f2 = __bfloat1622float2(v2[2]);
            const float2 f3 = __bfloat1622float2(v2[3]);
            float* dst = embeds_f32 + u64(row) * u64(args.hidden) + (i << 3u);
            *reinterpret_cast<float4*>(dst) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
}

struct nc_args_wide_read_bf16s {
    u32 rows;
    u32 sf_rows;
    u32 hidden;
    u32 has_b;
    u32 emit_mxfp8;
    u32 write_a_f32;
    float eps;
    u32 _pad;
};
static_assert(sizeof(nc_args_wide_read_bf16s) == 32, "nc_args_wide_read_bf16s layout");

// Reads BF16 `streams [rows, 3, 3072]`, computes RMSNorm `a` (FP32 and/or MXFP8-LT)
// and optional RMSNorm `b` (FP32). Grid: (emit_mxfp8 ? sf_rows : rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_wide_read_rmsnorm_bf16streams(
    nc_args_wide_read_bf16s args,
    const u16* __restrict__ streams_bf16,
    const u16* __restrict__ read_logit_a,
    const u16* __restrict__ norm_w_a,
    float* __restrict__ out_a_f32,
    u8* __restrict__ out_a_fp8,
    u8* __restrict__ out_a_scale_lt,
    const u16* __restrict__ read_logit_b,
    const u16* __restrict__ norm_w_b,
    float* __restrict__ out_b_f32
) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 D = args.hidden;
    const u32 G = D >> 5u;
    if (args.emit_mxfp8 != 0u) {
        if (row >= args.sf_rows) return;
        if (row >= args.rows) {
            for (u32 g = tid; g < G; g += blockDim.x) {
                out_a_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = 0u;
            }
            return;
        }
    } else if (row >= args.rows) {
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_fa[3], s_fb[3], s_pa[8], s_pb[8];
    __align__(16) __shared__ float s_mix_a[3072];
    if (tid < 3u) {
        s_fa[tid] = nc_sigmoid(nc_bf16_to_f32(read_logit_a[tid]));
        s_fb[tid] = (args.has_b != 0u) ? nc_sigmoid(nc_bf16_to_f32(read_logit_b[tid])) : 0.0f;
    }
    __syncthreads();

    const float fa0 = s_fa[0], fa1 = s_fa[1], fa2 = s_fa[2];
    const float fb0 = s_fb[0], fb1 = s_fb[1], fb2 = s_fb[2];
    const bool has_b = (args.has_b != 0u);
    const u32 h4 = D >> 2u;
    const u64 row_base = u64(row) * 3ULL * u64(D);
    const uint2* __restrict__ st0 = reinterpret_cast<const uint2*>(streams_bf16 + row_base);
    const uint2* __restrict__ st1 = st0 + h4;
    const uint2* __restrict__ st2 = st1 + h4;

    float4 mb[3];
    float ssa = 0.0f, ssb = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const uint2 u0 = st0[i];
        const uint2 u1 = st1[i];
        const uint2 u2 = st2[i];
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));

        float4 xa;
        xa.x = fmaf(fa2, c01.x, fmaf(fa1, b01.x, fa0 * a01.x));
        xa.y = fmaf(fa2, c01.y, fmaf(fa1, b01.y, fa0 * a01.y));
        xa.z = fmaf(fa2, c23.x, fmaf(fa1, b23.x, fa0 * a23.x));
        xa.w = fmaf(fa2, c23.y, fmaf(fa1, b23.y, fa0 * a23.y));
        *reinterpret_cast<float4*>(s_mix_a + (i << 2u)) = xa;
        ssa = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, ssa))));

        if (has_b) {
            float4 xb;
            xb.x = fmaf(fb2, c01.x, fmaf(fb1, b01.x, fb0 * a01.x));
            xb.y = fmaf(fb2, c01.y, fmaf(fb1, b01.y, fb0 * a01.y));
            xb.z = fmaf(fb2, c23.x, fmaf(fb1, b23.x, fb0 * a23.x));
            xb.w = fmaf(fb2, c23.y, fmaf(fb1, b23.y, fb0 * a23.y));
            mb[j] = xb;
            ssb = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, ssb))));
        }
    }

    ssa = nc_warp_sum(ssa);
    if (has_b) ssb = nc_warp_sum(ssb);
    if (lane == 0u) {
        s_pa[warp] = ssa;
        if (has_b) s_pb[warp] = ssb;
    }
    __syncthreads();
    if (warp == 0u) {
        float sa = (lane < 8u) ? s_pa[lane] : 0.0f;
        sa = nc_warp_sum(sa);
        if (lane == 0u) s_pa[0] = rsqrtf(sa / float(D) + args.eps);
        if (has_b) {
            float sb = (lane < 8u) ? s_pb[lane] : 0.0f;
            sb = nc_warp_sum(sb);
            if (lane == 0u) s_pb[0] = rsqrtf(sb / float(D) + args.eps);
        }
    }
    __syncthreads();

    const float inv_a = s_pa[0];
    if (args.emit_mxfp8 != 0u) {
        const u64 row_off = u64(row) * u64(D);
        for (u32 g = warp; g < G; g += 8u) {
            const u32 d_idx = (g << 5u) + lane;
            const float v = s_mix_a[d_idx] * inv_a * nc_bf16_to_f32(norm_w_a[d_idx]);
            if (args.write_a_f32 != 0u) out_a_f32[row_off + d_idx] = v;
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            const float inv_sc = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);
            out_a_fp8[row_off + d_idx] = nc_f32_to_e4m3_fast(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
            if (lane == 0u) out_a_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = e8m0;
        }
    } else if (args.write_a_f32 != 0u) {
        const uint2* __restrict__ wa4 = reinterpret_cast<const uint2*>(norm_w_a);
        float4* __restrict__ da4 = reinterpret_cast<float4*>(out_a_f32 + u64(row) * u64(D));
        #pragma unroll
        for (u32 j = 0u; j < 3u; ++j) {
            const u32 i = j * 256u + tid;
            const float4 xa = *reinterpret_cast<const float4*>(s_mix_a + (i << 2u));
            const uint2 wa = wa4[i];
            const float2 wa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
            const float2 wa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
            da4[i] = make_float4(
                xa.x * inv_a * wa01.x, xa.y * inv_a * wa01.y,
                xa.z * inv_a * wa23.x, xa.w * inv_a * wa23.y
            );
        }
    }

    if (has_b) {
        const float inv_b = s_pb[0];
        const uint2* __restrict__ wb4 = reinterpret_cast<const uint2*>(norm_w_b);
        float4* __restrict__ db4 = reinterpret_cast<float4*>(out_b_f32 + u64(row) * u64(D));
        #pragma unroll
        for (u32 j = 0u; j < 3u; ++j) {
            const u32 i = j * 256u + tid;
            const uint2 wb = wb4[i];
            const float2 wb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 wb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            db4[i] = make_float4(
                mb[j].x * inv_b * wb01.x, mb[j].y * inv_b * wb01.y,
                mb[j].z * inv_b * wb23.x, mb[j].w * inv_b * wb23.y
            );
        }
    }
}

struct nc_args_wide_defer_rd {
    u32 rows;
    u32 sf_rows;
    u32 hidden;
    u32 write_f32;
    float max_forget;
    float eps;
};
static_assert(sizeof(nc_args_wide_defer_rd) == 24, "nc_args_wide_defer_rd layout");

// Deferred mixer wide-residual update (in registers ONLY; no write to `streams_bf16`)
// fused with post-mixer FFN RMSNorm -> MXFP8 E4M3 + 128x4 UE8M0 (and optional FP32 `next_out`).
// Grid: (sf_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_wide_defer_read_rmsnorm_mxfp8_lt_bf16streams(
    nc_args_wide_defer_rd args,
    const u16* __restrict__ streams_bf16,
    const float* __restrict__ mixer_update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit,
    const u16* __restrict__ next_read_logit,
    const u16* __restrict__ next_norm_w,
    float* __restrict__ next_out_f32,
    u8* __restrict__ next_out_fp8,
    u8* __restrict__ next_out_scale_lt
) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 D = args.hidden;
    const u32 G = D >> 5u;
    if (row >= args.sf_rows) return;
    if (row >= args.rows) {
        for (u32 g = tid; g < G; g += blockDim.x) {
            next_out_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = 0u;
        }
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    __shared__ float s_ws[3], s_rs[3], s_fr[3], s_p[8];
    __align__(16) __shared__ float s_mix[3072];
    if (tid < 3u) {
        s_ws[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[tid]));
        s_rs[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[tid]));
        s_fr[tid] = nc_sigmoid(nc_bf16_to_f32(next_read_logit[tid]));
    }
    __syncthreads();

    const float w0 = s_ws[0], w1 = s_ws[1], w2 = s_ws[2];
    const float r0 = s_rs[0], r1 = s_rs[1], r2 = s_rs[2];
    const float f0 = s_fr[0], f1 = s_fr[1], f2 = s_fr[2];
    const u32 h4 = D >> 2u;
    const u64 row_base = u64(row) * 3ULL * u64(D);
    const uint2* __restrict__ st0 = reinterpret_cast<const uint2*>(streams_bf16 + row_base);
    const uint2* __restrict__ st1 = st0 + h4;
    const uint2* __restrict__ st2 = st1 + h4;
    const float4* __restrict__ up4 = reinterpret_cast<const float4*>(mixer_update + u64(row) * u64(D));

    float ss = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        const float4 u = up4[i];
        const uint2 raw0 = st0[i];
        const uint2 raw1 = st1[i];
        const uint2 raw2 = st2[i];

        auto upd_bf16 = [&](uint2 raw, float ws, float rt, float2& o01, float2& o23) {
            const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(u.x, ws, x01.x * rt), fmaf(u.y, ws, x01.y * rt));
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(u.z, ws, x23.x * rt), fmaf(u.w, ws, x23.y * rt));
            o01 = __bfloat1622float2(b01);
            o23 = __bfloat1622float2(b23);
        };
        float2 a01, a23, b01, b23, c01, c23;
        upd_bf16(raw0, w0, r0, a01, a23);
        upd_bf16(raw1, w1, r1, b01, b23);
        upd_bf16(raw2, w2, r2, c01, c23);

        float4 m;
        m.x = fmaf(f2, c01.x, fmaf(f1, b01.x, f0 * a01.x));
        m.y = fmaf(f2, c01.y, fmaf(f1, b01.y, f0 * a01.y));
        m.z = fmaf(f2, c23.x, fmaf(f1, b23.x, f0 * a23.x));
        m.w = fmaf(f2, c23.y, fmaf(f1, b23.y, f0 * a23.y));
        *reinterpret_cast<float4*>(s_mix + (i << 2u)) = m;
        ss = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ss))));
    }

    ss = nc_warp_sum(ss);
    if (lane == 0u) s_p[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float sum = (lane < 8u) ? s_p[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) s_p[0] = rsqrtf(sum / float(D) + args.eps);
    }
    __syncthreads();

    const float inv_rms = s_p[0];
    const u64 row_off = u64(row) * u64(D);
    for (u32 g = warp; g < G; g += 8u) {
        const u32 d_idx = (g << 5u) + lane;
        const float v = s_mix[d_idx] * inv_rms * nc_bf16_to_f32(next_norm_w[d_idx]);
        if (args.write_f32 != 0u) next_out_f32[row_off + d_idx] = v;
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        const float inv_sc = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);
        next_out_fp8[row_off + d_idx] = nc_f32_to_e4m3_fast(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
        if (lane == 0u) next_out_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = e8m0;
    }
}

struct nc_args_wide_wr_deferred {
    u32 rows;
    u32 sf_rows;
    u32 hidden;
    u32 has_deferred_mixer;
    u32 has_extra;
    u32 has_a;
    u32 has_b;
    u32 emit_mxfp8;
    float max_forget;
    float eps;
};
static_assert(sizeof(nc_args_wide_wr_deferred) == 40, "nc_args_wide_wr_deferred layout");

// Applies optional deferred mixer BF16 update + FFN (or mixer-only) BF16 update (+ optional extra_update),
// writes BF16 `streams_bf16` ONCE, and prefetches next block's `out_a_f32` (+ optional MXFP8-LT)
// and optional `out_b_f32`. Grid: (emit_mxfp8 ? sf_rows : rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_wide_write_deferred_dual_read_bf16streams(
    nc_args_wide_wr_deferred args,
    u16* __restrict__ streams_bf16,
    const float* __restrict__ mix_update,
    const u16* __restrict__ mix_write_logit,
    const u16* __restrict__ mix_ret_logit,
    const float* __restrict__ ffn_update,
    const float* __restrict__ ffn_extra,
    const u16* __restrict__ ffn_write_logit,
    const u16* __restrict__ ffn_ret_logit,
    const u16* __restrict__ next_read_logit_a,
    const u16* __restrict__ next_norm_w_a,
    float* __restrict__ next_out_a_f32,
    u8* __restrict__ next_out_a_fp8,
    u8* __restrict__ next_out_a_scale_lt,
    const u16* __restrict__ next_read_logit_b,
    const u16* __restrict__ next_norm_w_b,
    float* __restrict__ next_out_b_f32
) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 D = args.hidden;
    const u32 G = D >> 5u;
    if (args.emit_mxfp8 != 0u && args.has_a != 0u) {
        if (row >= args.sf_rows) return;
        if (row >= args.rows) {
            for (u32 g = tid; g < G; g += blockDim.x) {
                next_out_a_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = 0u;
            }
            return;
        }
    } else if (row >= args.rows) {
        return;
    }

    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const bool has_mix = (args.has_deferred_mixer != 0u);
    const bool has_extra = (args.has_extra != 0u);
    const bool has_a = (args.has_a != 0u);
    const bool has_b = (args.has_b != 0u);
    const bool emit_mx8 = (args.emit_mxfp8 != 0u) && has_a;

    __shared__ float s_mw[3], s_mr[3], s_fw[3], s_fr[3], s_fa[3], s_fb[3];
    __shared__ float s_pa[8], s_pb[8];
    __align__(16) __shared__ float s_mix_a[3072];

    if (tid < 3u) {
        if (has_mix) {
            s_mw[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(mix_write_logit[tid]));
            s_mr[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(mix_ret_logit[tid]));
        }
        s_fw[tid] = 2.0f * nc_sigmoid(nc_bf16_to_f32(ffn_write_logit[tid]));
        s_fr[tid] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(ffn_ret_logit[tid]));
        if (has_a) s_fa[tid] = nc_sigmoid(nc_bf16_to_f32(next_read_logit_a[tid]));
        if (has_b) s_fb[tid] = nc_sigmoid(nc_bf16_to_f32(next_read_logit_b[tid]));
    }
    __syncthreads();

    const u32 h4 = D >> 2u;
    const u64 row_base = u64(row) * 3ULL * u64(D);
    uint2* __restrict__ st0 = reinterpret_cast<uint2*>(streams_bf16 + row_base);
    uint2* __restrict__ st1 = st0 + h4;
    uint2* __restrict__ st2 = st1 + h4;
    const float4* __restrict__ mu4 = has_mix ? reinterpret_cast<const float4*>(mix_update + u64(row) * u64(D)) : nullptr;
    const float4* __restrict__ fu4 = reinterpret_cast<const float4*>(ffn_update + u64(row) * u64(D));
    const float4* __restrict__ ex4 = has_extra ? reinterpret_cast<const float4*>(ffn_extra + u64(row) * u64(D)) : nullptr;

    float4 mb[3];
    float ssa = 0.0f, ssb = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 3u; ++j) {
        const u32 i = j * 256u + tid;
        float4 fu = fu4[i];
        if (has_extra) {
            const float4 ex = ex4[i];
            fu.x += ex.x; fu.y += ex.y; fu.z += ex.z; fu.w += ex.w;
        }
        const float4 mu = has_mix ? mu4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        auto update_stream = [&](uint2* sp, u32 s, float2& o01, float2& o23) {
            const uint2 raw = *sp;
            float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            if (has_mix) {
                const float mw = s_mw[s], mr = s_mr[s];
                const __nv_bfloat162 t01 = __floats2bfloat162_rn(fmaf(mu.x, mw, x01.x * mr), fmaf(mu.y, mw, x01.y * mr));
                const __nv_bfloat162 t23 = __floats2bfloat162_rn(fmaf(mu.z, mw, x23.x * mr), fmaf(mu.w, mw, x23.y * mr));
                x01 = __bfloat1622float2(t01);
                x23 = __bfloat1622float2(t23);
            }
            const float fw = s_fw[s], fr = s_fr[s];
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(fu.x, fw, x01.x * fr), fmaf(fu.y, fw, x01.y * fr));
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(fu.z, fw, x23.x * fr), fmaf(fu.w, fw, x23.y * fr));
            uint2 stu;
            stu.x = *reinterpret_cast<const u32*>(&b01);
            stu.y = *reinterpret_cast<const u32*>(&b23);
            *sp = stu;
            o01 = __bfloat1622float2(b01);
            o23 = __bfloat1622float2(b23);
        };

        float2 a01, a23, b01, b23, c01, c23;
        update_stream(st0 + i, 0u, a01, a23);
        update_stream(st1 + i, 1u, b01, b23);
        update_stream(st2 + i, 2u, c01, c23);

        if (has_a) {
            const float fa0 = s_fa[0], fa1 = s_fa[1], fa2 = s_fa[2];
            float4 xa;
            xa.x = fmaf(fa2, c01.x, fmaf(fa1, b01.x, fa0 * a01.x));
            xa.y = fmaf(fa2, c01.y, fmaf(fa1, b01.y, fa0 * a01.y));
            xa.z = fmaf(fa2, c23.x, fmaf(fa1, b23.x, fa0 * a23.x));
            xa.w = fmaf(fa2, c23.y, fmaf(fa1, b23.y, fa0 * a23.y));
            *reinterpret_cast<float4*>(s_mix_a + (i << 2u)) = xa;
            ssa = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w, ssa))));
        }
        if (has_b) {
            const float fb0 = s_fb[0], fb1 = s_fb[1], fb2 = s_fb[2];
            float4 xb;
            xb.x = fmaf(fb2, c01.x, fmaf(fb1, b01.x, fb0 * a01.x));
            xb.y = fmaf(fb2, c01.y, fmaf(fb1, b01.y, fb0 * a01.y));
            xb.z = fmaf(fb2, c23.x, fmaf(fb1, b23.x, fb0 * a23.x));
            xb.w = fmaf(fb2, c23.y, fmaf(fb1, b23.y, fb0 * a23.y));
            mb[j] = xb;
            ssb = fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, fmaf(xb.w, xb.w, ssb))));
        }
    }

    if (!has_a && !has_b) return;

    if (has_a) ssa = nc_warp_sum(ssa);
    if (has_b) ssb = nc_warp_sum(ssb);
    if (lane == 0u) {
        if (has_a) s_pa[warp] = ssa;
        if (has_b) s_pb[warp] = ssb;
    }
    __syncthreads();
    if (warp == 0u) {
        if (has_a) {
            float sa = (lane < 8u) ? s_pa[lane] : 0.0f;
            sa = nc_warp_sum(sa);
            if (lane == 0u) s_pa[0] = rsqrtf(sa / float(D) + args.eps);
        }
        if (has_b) {
            float sb = (lane < 8u) ? s_pb[lane] : 0.0f;
            sb = nc_warp_sum(sb);
            if (lane == 0u) s_pb[0] = rsqrtf(sb / float(D) + args.eps);
        }
    }
    __syncthreads();

    if (has_a) {
        const float inv_a = s_pa[0];
        if (emit_mx8) {
            const u64 row_off = u64(row) * u64(D);
            for (u32 g = warp; g < G; g += 8u) {
                const u32 d_idx = (g << 5u) + lane;
                const float v = s_mix_a[d_idx] * inv_a * nc_bf16_to_f32(next_norm_w_a[d_idx]);
                next_out_a_f32[row_off + d_idx] = v;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                }
                const u8 e8m0 = nc_f32_to_ue8m0_ceil(amax * (1.0f / 448.0f));
                const float inv_sc = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - u32(e8m0)) << 23u);
                next_out_a_fp8[row_off + d_idx] = nc_f32_to_e4m3_fast(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
                if (lane == 0u) next_out_a_scale_lt[nc_mxfp8_lt_offset(row, g, D)] = e8m0;
            }
        } else {
            const uint2* __restrict__ wa4 = reinterpret_cast<const uint2*>(next_norm_w_a);
            float4* __restrict__ da4 = reinterpret_cast<float4*>(next_out_a_f32 + u64(row) * u64(D));
            #pragma unroll
            for (u32 j = 0u; j < 3u; ++j) {
                const u32 i = j * 256u + tid;
                const float4 xa = *reinterpret_cast<const float4*>(s_mix_a + (i << 2u));
                const uint2 wa = wa4[i];
                const float2 wa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
                const float2 wa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
                da4[i] = make_float4(
                    xa.x * inv_a * wa01.x, xa.y * inv_a * wa01.y,
                    xa.z * inv_a * wa23.x, xa.w * inv_a * wa23.y
                );
            }
        }
    }

    if (has_b) {
        const float inv_b = s_pb[0];
        const uint2* __restrict__ wb4 = reinterpret_cast<const uint2*>(next_norm_w_b);
        float4* __restrict__ db4 = reinterpret_cast<float4*>(next_out_b_f32 + u64(row) * u64(D));
        #pragma unroll
        for (u32 j = 0u; j < 3u; ++j) {
            const u32 i = j * 256u + tid;
            const uint2 wb = wb4[i];
            const float2 wb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 wb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
            db4[i] = make_float4(
                mb[j].x * inv_b * wb01.x, mb[j].y * inv_b * wb01.y,
                mb[j].z * inv_b * wb23.x, mb[j].w * inv_b * wb23.y
            );
        }
    }
}


// ============================================================================
// Phase 3A: Dense causal BQ=4 Flash-MQA Prefill (4 warps = 4 query rows sharing 1 KV tile)
// Dynamic SMEM: 16,896 + 32,768 = 49,664 B -> 2 CTAs/SM on SM120/SM121.
// Grid: (rows.div_ceil(4), 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 2) kernel_nemochonk_mqa_fp8_attn_dense_bq4(
    nc_args_mqa_attn args,
    const float* __restrict__ q,
    const u8* __restrict__ kv_cache,
    float* __restrict__ out
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 BK = 16u;
    constexpr u32 BQ = 4u;
    const float scale_log2 = args.scale * 1.4426950408889634f;

    extern __shared__ __align__(16) u8 smem_raw[];
    u8 (*s_KV)[BK][NC_FP8_KV_ROW_BYTES] =
        reinterpret_cast<u8 (*)[BK][NC_FP8_KV_ROW_BYTES]>(smem_raw); // 16,896 B
    __half (*s_Q)[16][256] =
        reinterpret_cast<__half (*)[16][256]>(smem_raw + 2u * BK * NC_FP8_KV_ROW_BYTES); // 32,768 B

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    const u32 t0 = blockIdx.x * BQ;
    const u32 t_w = t0 + warp;
    const bool t_valid = (t_w < args.rows);
    const u32 max_valid_w = t_valid ? (args.pos0 + t_w) : 0u;
    const u32 last_t = (t0 + BQ - 1u < args.rows) ? (t0 + BQ - 1u) : (args.rows - 1u);
    const u32 n_keys_blk = args.pos0 + last_t + 1u;

    float qk_scale_log2 = 0.0f;
    if (t_valid) {
        const float* q_base = q + u64(t_w) * 4096ULL;
        float local_amax = 0.0f;
        #pragma unroll
        for (u32 idx = lane; idx < 4096u; idx += 32u) {
            local_amax = fmaxf(local_amax, fabsf(q_base[idx]));
        }
        const float q_amax = nc_warp_max_all(local_amax);
        const float q_scale = fmaxf(q_amax * (1.0f / 256.0f), 1e-6f);
        const float inv_q_scale = 1.0f / q_scale;
        qk_scale_log2 = q_scale * scale_log2;
        #pragma unroll
        for (u32 idx = lane; idx < 4096u; idx += 32u) {
            s_Q[warp][idx >> 8u][idx & 255u] = __float2half(q_base[idx] * inv_q_scale);
        }
    }

    auto issue_kv_blk = [&](u32 st, u32 kb) {
        #pragma unroll
        for (u32 ri = 0u; ri < 4u; ++ri) {
            const u32 ki = warp * 4u + ri;
            const u32 pos = kb + ki;
            const bool ok = (pos < n_keys_blk);
            const u8* src_row = ok ? (kv_cache + u64(pos) * u64(NC_FP8_KV_ROW_BYTES)) : kv_cache;
            nc_cp_async_cg_16_l2_256(&s_KV[st][ki][lane * 16u], src_row + lane * 16u, ok);
            if (lane == 0u) {
                nc_cp_async_cg_16(&s_KV[st][ki][512u], src_row + 512u, ok);
            }
        }
    };

    float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f, l0 = 0.0f, l1 = 0.0f;
    float o_acc[32][4];
    #pragma unroll
    for (u32 dt = 0u; dt < 32u; ++dt) {
        o_acc[dt][0] = 0.f; o_acc[dt][1] = 0.f; o_acc[dt][2] = 0.f; o_acc[dt][3] = 0.f;
    }

    if (n_keys_blk > 0u) {
        issue_kv_blk(0u, 0u);
        nc_cp_async_commit();
    }
    __syncthreads();

    for (u32 k_base = 0u; k_base < n_keys_blk; k_base += BK) {
        const u32 cur = (k_base >> 4u) & 1u;
        const u32 nxt = cur ^ 1u;
        if (k_base + BK < n_keys_blk) {
            issue_kv_blk(nxt, k_base + BK);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        if (t_valid && k_base <= max_valid_w) {
            const u32 rem = max_valid_w - k_base + 1u;
            const u32 vmask = (rem >= BK) ? 0xFFFFu : ((1u << rem) - 1u);
            nc_mqa_w1_bk16_step<256>(s_Q[warp], s_KV[cur], vmask, qk_scale_log2, g, r, m0, m1, l0, l1, o_acc);
        }
        __syncthreads();
    }

    if (t_valid) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* o0 = out + (u64(t_w) * 16ULL + u64(g)) * 256ULL;
        float* o1 = o0 + 8u * 256u;
        #pragma unroll
        for (u32 dt = 0u; dt < 32u; ++dt) {
            const u32 col = dt * 8u + 2u * r;
            *reinterpret_cast<float2*>(o0 + col) = make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            *reinterpret_cast<float2*>(o1 + col) = make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
#else
    (void)args; (void)q; (void)kv_cache; (void)out;
#endif
}

// ============================================================================
// Phase 3B: 8-Warp Hoisted Fused Conv1d + WY Prep v2 & 512T 2-V-Tile Pipelined WY Scan
//   - Prep v2: 256T (8 warps), 16-lane parallel decay + concurrent beta, hoisted Q/K & V loads,
//     fused M_attn + strictly-lower L, 3-adjacent-col right-looking inverse (INV3),
//     pre-rounded TF32 bit-pattern outputs (d_W, d_K_end_T, d_Q_dec, d_M_attn),
//     upper-triangular zero-skip (TRIM_TRI), linear [64, 48] d_U_bar_T.
//   - Scan 512T 2-V-tile pipe: 512T (2 warp-groups x 8 warps), 89,856 B dynamic SMEM,
//     double-overlapped cp.async.cg.16, direct TF32 B-operand reads, FP32 out.
// ============================================================================
template <u32 MT>
__device__ __forceinline__ void nc_gdp_wy_w_mt_step(
    const u32 (*s_T_u)[52],
    const u32 (*s_K_u)[132],
    float* w_out,
    u32 warp, u32 g, u32 r
) {
    constexpr u32 K_DIM = 128u;
    constexpr u32 m0 = MT * 16u;
    constexpr u32 KS_END = 2u * (MT + 1u);
    #pragma unroll
    for (u32 ni = 0u; ni < 2u; ++ni) {
        const u32 n0 = (warp * 2u + ni) * 8u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < KS_END; ++ks) {
            const u32 k0 = ks * 8u;
            const u32 a0 = s_T_u[m0 + g     ][k0 + r     ];
            const u32 a1 = s_T_u[m0 + g + 8u][k0 + r     ];
            const u32 a2 = s_T_u[m0 + g     ][k0 + r + 4u];
            const u32 a3 = s_T_u[m0 + g + 8u][k0 + r + 4u];
            const u32 b0 = s_K_u[k0 + r     ][n0 + g];
            const u32 b1 = s_K_u[k0 + r + 4u][n0 + g];
            nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        const u32 col0 = n0 + 2u * r;
        *reinterpret_cast<uint2*>(w_out + (m0 + g     ) * K_DIM + col0) = make_uint2(nc_f32_to_tf32(c0), nc_f32_to_tf32(c1));
        *reinterpret_cast<uint2*>(w_out + (m0 + g + 8u) * K_DIM + col0) = make_uint2(nc_f32_to_tf32(c2), nc_f32_to_tf32(c3));
    }
}

template <u32 MT>
__device__ __forceinline__ void nc_gdp_wy_u_mt_step(
    const u32 (*s_T_u)[52],
    const u32 (*s_K_u)[132],
    float (*u_tile)[8][17],
    float* u_bar_t_out,
    u32 warp, u32 g, u32 r
) {
    constexpr u32 M = 48u;
    constexpr u32 m0 = MT * 16u;
    constexpr u32 KS_END = 2u * (MT + 1u);
    const u32 n0 = warp * 8u;
    const u32 v_out_row = n0 + g;
    const u32 m_sub4 = r * 4u;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    #pragma unroll
    for (u32 ks = 0u; ks < KS_END; ++ks) {
        const u32 k0 = ks * 8u;
        const u32 a0 = s_T_u[m0 + g     ][k0 + r     ];
        const u32 a1 = s_T_u[m0 + g + 8u][k0 + r     ];
        const u32 a2 = s_T_u[m0 + g     ][k0 + r + 4u];
        const u32 a3 = s_T_u[m0 + g + 8u][k0 + r + 4u];
        const u32 b0 = s_K_u[k0 + r     ][n0 + g];
        const u32 b1 = s_K_u[k0 + r + 4u][n0 + g];
        nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
    u_tile[warp][2u * r     ][g     ] = c0;
    u_tile[warp][2u * r + 1u][g     ] = c1;
    u_tile[warp][2u * r     ][g + 8u] = c2;
    u_tile[warp][2u * r + 1u][g + 8u] = c3;
    __syncwarp();
    const float4 out4 = make_float4(
        u_tile[warp][g][m_sub4 + 0u],
        u_tile[warp][g][m_sub4 + 1u],
        u_tile[warp][g][m_sub4 + 2u],
        u_tile[warp][g][m_sub4 + 3u]);
    *reinterpret_cast<float4*>(u_bar_t_out + v_out_row * M + m0 + m_sub4) = out4;
    __syncwarp();
}

extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_v2(
    nc_args_gdp_wy args,
    const u16* __restrict__ qkvg_bf16,    // [total_rows, 18432] BF16
    const u16* __restrict__ q_conv1d,     // [3072, 4] BF16
    const u16* __restrict__ k_conv1d,     // [9216, 4] BF16
    const u16* __restrict__ v_conv1d,     // [4608, 4] BF16
    const float* __restrict__ q_state,    // [3, 3072] FP32
    const float* __restrict__ k_state,    // [3, 9216] FP32
    const float* __restrict__ v_state,    // [3, 4608] FP32
    const float* __restrict__ decay_beta, // [total_rows, 96] FP32
    const u16* __restrict__ a_log,        // [24] BF16
    const u16* __restrict__ dt_bias,      // [24] BF16
    float* __restrict__ d_W,              // [24 * num_chunks, 48, 128] (pre-rounded TF32 bit patterns)
    float* __restrict__ d_K_end_T,        // [24 * num_chunks, 128, 48] (pre-rounded TF32 bit patterns)
    float* __restrict__ d_U_bar_T,        // [24 * num_chunks, 64, 48]  (linear FP32)
    float* __restrict__ d_Q_dec,          // [24 * num_chunks, 16, 128] (pre-rounded TF32 bit patterns)
    float* __restrict__ d_M_attn,         // [24 * num_chunks, 16, 48]  (pre-rounded TF32 bit patterns)
    float* __restrict__ d_g_end           // [24 * num_chunks] FP32
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 N_HEADS   = 24u;
    constexpr u32 K_DIM     = 128u;
    constexpr u32 V_DIM     = 64u;
    constexpr u32 H_STEPS   = 3u;
    constexpr u32 B         = 16u;
    constexpr u32 M         = 48u;
    constexpr u32 IN_STRIDE = 18432u;
    constexpr u32 Q_OFF     = 0u;
    constexpr u32 K_OFF     = 3072u;
    constexpr u32 V_OFF     = 12288u;

    const u32 c = blockIdx.x;
    const u32 head = blockIdx.y;
    if (c >= args.num_chunks || head >= N_HEADS) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    const int t_start = int(args.t_off + c * B);
    const int t_macro_end = int(args.t_off + args.rows);
    const u32 b_act = (args.rows > c * B) ? ((args.rows - c * B < B) ? (args.rows - c * B) : B) : 0u;
    const u64 chunk_id = u64(head) * u64(args.num_chunks) + u64(c);

    __shared__ union {
        float f[M][132];
        u32   u[M][132];
    } s_K;
    __shared__ union {
        float f[M][52];
        u32   u[M][52];
    } s_T;
    __shared__ union {
        u32   Q_tf32[B][132];
        float L_pack[M * (M - 1) / 2];
        float U_tile[8][8][17];
    } s_QL;
    __shared__ float s_gamma[B];
    __shared__ float s_beta[M];

    // 1. 16-lane parallel decay + concurrent warps 1..2 beta.
    if (warp == 0u) {
        const float a_neg_exp = -expf(nc_bf16_to_f32(a_log[head]));
        const float dt_b = nc_bf16_to_f32(dt_bias[head]);
        if (lane < B) {
            float sp = 0.0f;
            if (lane < b_act) {
                const float d_raw = decay_beta[u64(u32(t_start) + lane) * 96ULL + u64(head)] + dt_b;
                sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
            }
            s_gamma[lane] = sp;
        }
        __syncwarp();
        if (lane == 0u) {
            float acc = 0.0f;
            #pragma unroll
            for (u32 tau = 0u; tau < B; ++tau) {
                if (tau < b_act) acc += a_neg_exp * s_gamma[tau];
                s_gamma[tau] = acc;
            }
            d_g_end[chunk_id] = expf(acc);
        }
    } else if (tid >= 32u && tid < 32u + M) {
        const u32 bi  = tid - 32u;
        const u32 tau = bi / 3u;
        const u32 hr  = bi - tau * 3u;
        if (tau < b_act) {
            const float br = decay_beta[u64(u32(t_start) + tau) * 96ULL + 24ULL + u64(head * H_STEPS + hr)];
            s_beta[bi] = nc_sigmoid(br);
        } else {
            s_beta[bi] = 0.0f;
        }
    }
    __syncthreads();

    // 2+3 Fused: 8 warps split into role = warp & 3 (0=Q, 1..3=K0..K2) and half = warp >> 2 (8 timesteps/warp).
    {
        const u32 role = warp & 3u;
        const u32 half = warp >> 2u;
        const u32 tau_beg = half * 8u;
        const u32 ch_off = (role == 0u) ? Q_OFF : K_OFF;
        const u32 ch_total = (role == 0u) ? 3072u : 9216u;
        const u32 ch_local = (role == 0u)
            ? (head * K_DIM + lane * 4u)
            : ((head * H_STEPS + (role - 1u)) * K_DIM + lane * 4u);
        const u16* conv_w = (role == 0u) ? q_conv1d : k_conv1d;
        const float* conv_st = (role == 0u) ? q_state : k_state;

        const uint2* cw_ptr = reinterpret_cast<const uint2*>(conv_w + u64(ch_local) * 4ULL);
        const uint2 cw0 = cw_ptr[0];
        const uint2 cw1 = cw_ptr[1];
        const uint2 cw2 = cw_ptr[2];
        const uint2 cw3 = cw_ptr[3];

        auto load_qk4_f32 = [&](int t_abs) -> float4 {
            if (t_abs < 0) {
                const u32 hi = u32(t_abs + 3);
                return *reinterpret_cast<const float4*>(conv_st + u64(hi) * u64(ch_total) + u64(ch_local));
            }
            if (t_abs >= t_macro_end) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint2 raw = *reinterpret_cast<const uint2*>(
                qkvg_bf16 + u64(u32(t_abs)) * u64(IN_STRIDE) + u64(ch_off + ch_local));
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            return make_float4(a.x, a.y, b.x, b.y);
        };

        auto eval_conv = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return nc_silu(y);
        };

        float4 h0 = load_qk4_f32(t_start + int(tau_beg) - 3);
        float4 h1 = load_qk4_f32(t_start + int(tau_beg) - 2);
        float4 h2 = load_qk4_f32(t_start + int(tau_beg) - 1);
        const u16* row_base = qkvg_bf16 + u64(u32(t_start) + tau_beg) * u64(IN_STRIDE) + u64(ch_off + ch_local);
        const uint2 x0 = (tau_beg + 0u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 0ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x1 = (tau_beg + 1u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 1ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x2 = (tau_beg + 2u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 2ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x3 = (tau_beg + 3u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 3ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x4 = (tau_beg + 4u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 4ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x5 = (tau_beg + 5u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 5ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x6 = (tau_beg + 6u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 6ULL * IN_STRIDE) : make_uint2(0u, 0u);
        const uint2 x7 = (tau_beg + 7u < b_act) ? *reinterpret_cast<const uint2*>(row_base + 7ULL * IN_STRIDE) : make_uint2(0u, 0u);

        float* q_dec_out = d_Q_dec + chunk_id * u64(B * K_DIM);

        auto step_qk = [&](u32 dt, uint2 xr) {
            const u32 tau = tau_beg + dt;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float dec = 0.0f;
            if (tau < b_act) {
                const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
                const float4 xf = make_float4(xa.x, xa.y, xb.x, xb.y);

                v0 = eval_conv(h0.x, h1.x, h2.x, xf.x, cw0);
                v1 = eval_conv(h0.y, h1.y, h2.y, xf.y, cw1);
                v2 = eval_conv(h0.z, h1.z, h2.z, xf.z, cw2);
                v3 = eval_conv(h0.w, h1.w, h2.w, xf.w, cw3);
                h0 = h1; h1 = h2; h2 = xf;

                const float ss = nc_warp_sum_all(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                float inv = rsqrtf(ss + args.eps);
                if (role == 0u) {
                    inv *= args.q_scale;
                    dec = expf(s_gamma[tau]);
                }
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            if (role == 0u) {
                *reinterpret_cast<uint4*>(&s_QL.Q_tf32[tau][lane * 4u]) = make_uint4(
                    nc_f32_to_tf32(v0), nc_f32_to_tf32(v1), nc_f32_to_tf32(v2), nc_f32_to_tf32(v3));
                *reinterpret_cast<uint4*>(q_dec_out + tau * K_DIM + lane * 4u) = make_uint4(
                    nc_f32_to_tf32(v0 * dec), nc_f32_to_tf32(v1 * dec),
                    nc_f32_to_tf32(v2 * dec), nc_f32_to_tf32(v3 * dec));
            } else {
                const u32 i = tau * 3u + (role - 1u);
                *reinterpret_cast<float4*>(&s_K.f[i][lane * 4u]) = make_float4(v0, v1, v2, v3);
            }
        };

        step_qk(0u, x0); step_qk(1u, x1); step_qk(2u, x2); step_qk(3u, x3);
        step_qk(4u, x4); step_qk(5u, x5); step_qk(6u, x6); step_qk(7u, x7);
    }

    // Hoist 11 V-conv loads before Steps 4..9 so DRAM latency hides behind MMA + inverse!
    float2 vh0 = make_float2(0.0f, 0.0f), vh1 = make_float2(0.0f, 0.0f), vh2 = make_float2(0.0f, 0.0f);
    u32 vx0 = 0u, vx1 = 0u, vx2 = 0u, vx3 = 0u, vx4 = 0u, vx5 = 0u, vx6 = 0u, vx7 = 0u;
    if (warp < 6u) {
        const u32 v_hr = warp % 3u;
        const u32 v_half = warp / 3u;
        const u32 v_tau_beg = v_half * 8u;
        const u32 ch_local = (head * H_STEPS + v_hr) * V_DIM + lane * 2u;
        auto load_v2_f32 = [&](int t_abs) -> float2 {
            if (t_abs < 0) {
                const u32 hi = u32(t_abs + 3);
                return *reinterpret_cast<const float2*>(v_state + u64(hi) * 4608ULL + u64(ch_local));
            }
            if (t_abs >= t_macro_end) return make_float2(0.0f, 0.0f);
            const u32 raw = *reinterpret_cast<const u32*>(
                qkvg_bf16 + u64(u32(t_abs)) * u64(IN_STRIDE) + u64(V_OFF + ch_local));
            return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
        };
        vh0 = load_v2_f32(t_start + int(v_tau_beg) - 3);
        vh1 = load_v2_f32(t_start + int(v_tau_beg) - 2);
        vh2 = load_v2_f32(t_start + int(v_tau_beg) - 1);
        const u16* v_row_base = qkvg_bf16 + u64(u32(t_start) + v_tau_beg) * u64(IN_STRIDE) + u64(V_OFF + ch_local);
        if (v_tau_beg + 0u < b_act) vx0 = *reinterpret_cast<const u32*>(v_row_base + 0ULL * IN_STRIDE);
        if (v_tau_beg + 1u < b_act) vx1 = *reinterpret_cast<const u32*>(v_row_base + 1ULL * IN_STRIDE);
        if (v_tau_beg + 2u < b_act) vx2 = *reinterpret_cast<const u32*>(v_row_base + 2ULL * IN_STRIDE);
        if (v_tau_beg + 3u < b_act) vx3 = *reinterpret_cast<const u32*>(v_row_base + 3ULL * IN_STRIDE);
        if (v_tau_beg + 4u < b_act) vx4 = *reinterpret_cast<const u32*>(v_row_base + 4ULL * IN_STRIDE);
        if (v_tau_beg + 5u < b_act) vx5 = *reinterpret_cast<const u32*>(v_row_base + 5ULL * IN_STRIDE);
        if (v_tau_beg + 6u < b_act) vx6 = *reinterpret_cast<const u32*>(v_row_base + 6ULL * IN_STRIDE);
        if (v_tau_beg + 7u < b_act) vx7 = *reinterpret_cast<const u32*>(v_row_base + 7ULL * IN_STRIDE);
    }

    for (u32 idx = tid; idx < M * M; idx += 256u) {
        const u32 i = idx / M;
        const u32 j = idx - i * M;
        if (j >= i) s_T.f[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 4+5 Fused across ALL 8 warps (18 tasks: 0..5 = M_attn TF32_OUT, 6..17 = strictly lower L).
    {
        float* m_attn_out = d_M_attn + chunk_id * u64(B * M);
        static constexpr u8 LT_MT[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
        static constexpr u8 LT_NT[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
        for (u32 task = warp; task < 18u; task += 8u) {
            if (task < 6u) {
                const u32 n0 = task * 8u;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (u32 ks = 0u; ks < 16u; ++ks) {
                    const u32 k0 = ks * 8u;
                    const u32 a0 = s_QL.Q_tf32[g     ][k0 + r     ];
                    const u32 a1 = s_QL.Q_tf32[g + 8u][k0 + r     ];
                    const u32 a2 = s_QL.Q_tf32[g     ][k0 + r + 4u];
                    const u32 a3 = s_QL.Q_tf32[g + 8u][k0 + r + 4u];
                    const u32 b0 = nc_f32_to_tf32(s_K.f[n0 + g][k0 + r     ]);
                    const u32 b1 = nc_f32_to_tf32(s_K.f[n0 + g][k0 + r + 4u]);
                    nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                const u32 col0 = n0 + 2u * r;
                const u32 col1 = col0 + 1u;
                const u32 row0 = g;
                const u32 row1 = g + 8u;
                const float g_c0 = s_gamma[col0 / 3u];
                const float g_c1 = s_gamma[col1 / 3u];
                const float m00 = (col0 <= 3u * row0 + 2u) ? (c0 * expf(s_gamma[row0] - g_c0)) : 0.0f;
                const float m01 = (col1 <= 3u * row0 + 2u) ? (c1 * expf(s_gamma[row0] - g_c1)) : 0.0f;
                const float m10 = (col0 <= 3u * row1 + 2u) ? (c2 * expf(s_gamma[row1] - g_c0)) : 0.0f;
                const float m11 = (col1 <= 3u * row1 + 2u) ? (c3 * expf(s_gamma[row1] - g_c1)) : 0.0f;
                *reinterpret_cast<uint2*>(m_attn_out + row0 * M + col0) = make_uint2(nc_f32_to_tf32(m00), nc_f32_to_tf32(m01));
                *reinterpret_cast<uint2*>(m_attn_out + row1 * M + col0) = make_uint2(nc_f32_to_tf32(m10), nc_f32_to_tf32(m11));
            } else {
                const u32 t_idx = task - 6u;
                const u32 m0 = u32(LT_MT[t_idx]) * 16u;
                const u32 n0 = u32(LT_NT[t_idx]) * 8u;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (u32 ks = 0u; ks < 16u; ++ks) {
                    const u32 k0 = ks * 8u;
                    const u32 a0 = nc_f32_to_tf32(s_K.f[m0 + g     ][k0 + r     ]);
                    const u32 a1 = nc_f32_to_tf32(s_K.f[m0 + g + 8u][k0 + r     ]);
                    const u32 a2 = nc_f32_to_tf32(s_K.f[m0 + g     ][k0 + r + 4u]);
                    const u32 a3 = nc_f32_to_tf32(s_K.f[m0 + g + 8u][k0 + r + 4u]);
                    const u32 b0 = nc_f32_to_tf32(s_K.f[n0 + g     ][k0 + r     ]);
                    const u32 b1 = nc_f32_to_tf32(s_K.f[n0 + g     ][k0 + r + 4u]);
                    nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                const u32 row0 = m0 + g, row1 = m0 + g + 8u;
                const u32 col0 = n0 + 2u * r, col1 = col0 + 1u;
                const float gc0 = s_gamma[col0 / 3u], gc1 = s_gamma[col1 / 3u];
                if (row0 > col0) s_T.f[row0][col0] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc0) * c0;
                if (row0 > col1) s_T.f[row0][col1] = s_beta[row0] * expf(s_gamma[row0 / 3u] - gc1) * c1;
                if (row1 > col0) s_T.f[row1][col0] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc0) * c2;
                if (row1 > col1) s_T.f[row1][col1] = s_beta[row1] * expf(s_gamma[row1 / 3u] - gc1) * c3;
            }
        }
    }
    __syncthreads();

    // 6. Exact 3-adjacent-column right-looking triangular inverse (2 sweeps x 3 cols).
    for (u32 idx = tid; idx < M * M; idx += 256u) {
        const u32 i = idx / M;
        const u32 p = idx - i * M;
        if (p < i) {
            const u32 col_base = (p * (95u - p)) >> 1u;
            s_QL.L_pack[col_base + (i - p - 1u)] = s_T.f[i][p];
        }
    }
    __syncthreads();
    {
        const u32 i0 = lane;
        const u32 i1 = lane + 32u;
        for (u32 sw = 0u; sw < 2u; ++sw) {
            const u32 j0 = sw ? (3u * (15u - warp)) : (3u * warp);
            const u32 j1 = j0 + 1u;
            const u32 j2 = j0 + 2u;
            float a00 = 0.0f, a01 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            u32 col_base = (j0 * (95u - j0)) >> 1u;
            for (u32 p = j0; p < M - 1u; ++p) {
                float pv0 = __shfl_sync(0xFFFFFFFFu, (p < 32u) ? -a00 : -a01, int(p & 31u));
                if (p == j0) pv0 = 1.0f;
                float pv1 = (p >= j1) ? __shfl_sync(0xFFFFFFFFu, (p < 32u) ? -a10 : -a11, int(p & 31u)) : 0.0f;
                if (p == j1) pv1 = 1.0f;
                float pv2 = (p >= j2) ? __shfl_sync(0xFFFFFFFFu, (p < 32u) ? -a20 : -a21, int(p & 31u)) : 0.0f;
                if (p == j2) pv2 = 1.0f;
                const float* lp = s_QL.L_pack + col_base - p - 1u;
                if (i0 > p) {
                    const float lv = lp[i0];
                    a00 = fmaf(lv, pv0, a00);
                    if (p >= j1) a10 = fmaf(lv, pv1, a10);
                    if (p >= j2) a20 = fmaf(lv, pv2, a20);
                }
                if (i1 < M && i1 > p) {
                    const float lv = lp[i1];
                    a01 = fmaf(lv, pv0, a01);
                    if (p >= j1) a11 = fmaf(lv, pv1, a11);
                    if (p >= j2) a21 = fmaf(lv, pv2, a21);
                }
                col_base += (M - 1u - p);
            }
            if (i0 > j0) s_T.f[i0][j0] = -a00;
            if (i1 < M && i1 > j0) s_T.f[i1][j0] = -a01;
            if (j1 < M - 1u) {
                if (i0 > j1) s_T.f[i0][j1] = -a10;
                if (i1 < M && i1 > j1) s_T.f[i1][j1] = -a11;
            }
            if (j2 < M - 1u) {
                if (i0 > j2) s_T.f[i0][j2] = -a20;
                if (i1 < M && i1 > j2) s_T.f[i1][j2] = -a21;
            }
        }
    }

    // 7. Write d_K_end_T[128, 48] as pre-rounded TF32 bit patterns.
    {
        u32* ko = reinterpret_cast<u32*>(d_K_end_T + chunk_id * u64(K_DIM * M));
        const float gamma_end = s_gamma[B - 1u];
        const float k_end_sc0 = expf(gamma_end - s_gamma[lane / 3u]);
        const float k_end_sc1 = (lane < 16u) ? expf(gamma_end - s_gamma[(lane + 32u) / 3u]) : 0.0f;
        const u32 k_base = warp * 16u;
        #pragma unroll
        for (u32 kg = 0u; kg < 4u; ++kg) {
            const u32 k0 = k_base + kg * 4u;
            const float4 v0 = *reinterpret_cast<const float4*>(&s_K.f[lane][k0]);
            ko[(k0 + 0u) * M + lane] = nc_f32_to_tf32(v0.x * k_end_sc0);
            ko[(k0 + 1u) * M + lane] = nc_f32_to_tf32(v0.y * k_end_sc0);
            ko[(k0 + 2u) * M + lane] = nc_f32_to_tf32(v0.z * k_end_sc0);
            ko[(k0 + 3u) * M + lane] = nc_f32_to_tf32(v0.w * k_end_sc0);
            if (lane < 16u) {
                const float4 v1 = *reinterpret_cast<const float4*>(&s_K.f[lane + 32u][k0]);
                ko[(k0 + 0u) * M + lane + 32u] = nc_f32_to_tf32(v1.x * k_end_sc1);
                ko[(k0 + 1u) * M + lane + 32u] = nc_f32_to_tf32(v1.y * k_end_sc1);
                ko[(k0 + 2u) * M + lane + 32u] = nc_f32_to_tf32(v1.z * k_end_sc1);
                ko[(k0 + 3u) * M + lane + 32u] = nc_f32_to_tf32(v1.w * k_end_sc1);
            }
        }
    }
    __syncthreads();

    // 8. Scale s_K -> K_tilde (TF32) & convert s_T -> TF32.
    #pragma unroll
    for (u32 ri = 0u; ri < 6u; ++ri) {
        const u32 i = warp * 6u + ri;
        const float sc = s_beta[i] * expf(s_gamma[i / 3u]);
        const float4 kv = *reinterpret_cast<const float4*>(&s_K.f[i][lane * 4u]);
        *reinterpret_cast<uint4*>(&s_K.u[i][lane * 4u]) = make_uint4(
            nc_f32_to_tf32(kv.x * sc), nc_f32_to_tf32(kv.y * sc),
            nc_f32_to_tf32(kv.z * sc), nc_f32_to_tf32(kv.w * sc));
    }
    for (u32 idx = tid; idx < M * M; idx += 256u) {
        const u32 i = idx / M;
        const u32 j = idx - i * M;
        s_T.u[i][j] = nc_f32_to_tf32(s_T.f[i][j]);
    }
    __syncthreads();

    // 9. Compute d_W[48, 128] (TF32_OUT + TRIM_TRI upper-triangular zero skip).
    {
        float* w_out = d_W + chunk_id * u64(M * K_DIM);
        nc_gdp_wy_w_mt_step<0u>(s_T.u, s_K.u, w_out, warp, g, r);
        nc_gdp_wy_w_mt_step<1u>(s_T.u, s_K.u, w_out, warp, g, r);
        nc_gdp_wy_w_mt_step<2u>(s_T.u, s_K.u, w_out, warp, g, r);
    }
    __syncthreads();

    // 10. V Conv1d consuming hoisted registers vh0..vh2, vx0..vx7.
    if (warp < 6u) {
        const u32 hr = warp % 3u;
        const u32 v_half = warp / 3u;
        const u32 v_tau_beg = v_half * 8u;
        const u32 ch_local = (head * H_STEPS + hr) * V_DIM + lane * 2u;
        const uint2* cw_ptr = reinterpret_cast<const uint2*>(v_conv1d + u64(ch_local) * 4ULL);
        const uint2 vcw0 = cw_ptr[0];
        const uint2 vcw1 = cw_ptr[1];

        auto eval_conv = [](float s0, float s1, float s2, float x, uint2 cw) -> float {
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cw.y));
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x * w23.y)));
            return nc_silu(y);
        };

        auto step_v = [&](u32 dt, u32 xr) {
            const u32 tau = v_tau_beg + dt;
            const u32 i = tau * 3u + hr;
            float v0 = 0.0f, v1 = 0.0f;
            if (tau < b_act) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr));
                const float sc = s_beta[i];
                v0 = eval_conv(vh0.x, vh1.x, vh2.x, xf.x, vcw0) * sc;
                v1 = eval_conv(vh0.y, vh1.y, vh2.y, xf.y, vcw1) * sc;
                vh0 = vh1; vh1 = vh2; vh2 = xf;
            }
            *reinterpret_cast<uint2*>(&s_K.u[i][lane * 2u]) = make_uint2(nc_f32_to_tf32(v0), nc_f32_to_tf32(v1));
        };

        step_v(0u, vx0); step_v(1u, vx1); step_v(2u, vx2); step_v(3u, vx3);
        step_v(4u, vx4); step_v(5u, vx5); step_v(6u, vx6); step_v(7u, vx7);
    }
    __syncthreads();

    // 11. Compute linear d_U_bar_T[64, 48] (TRIM_TRI + coalesced float4 stores).
    {
        float* u_bar_t_out = d_U_bar_T + chunk_id * u64(V_DIM * M);
        nc_gdp_wy_u_mt_step<0u>(s_T.u, s_K.u, s_QL.U_tile, u_bar_t_out, warp, g, r);
        nc_gdp_wy_u_mt_step<1u>(s_T.u, s_K.u, s_QL.U_tile, u_bar_t_out, warp, g, r);
        nc_gdp_wy_u_mt_step<2u>(s_T.u, s_K.u, s_QL.U_tile, u_bar_t_out, warp, g, r);
    }
#else
    (void)args; (void)qkvg_bf16; (void)q_conv1d; (void)k_conv1d; (void)v_conv1d;
    (void)q_state; (void)k_state; (void)v_state; (void)decay_beta; (void)a_log; (void)dt_bias;
    (void)d_W; (void)d_K_end_T; (void)d_U_bar_T; (void)d_Q_dec; (void)d_M_attn; (void)d_g_end;
#endif
}

// 512T 2-V-Tile Pipelined Chunk-16 TF32 WY Scan (`89,856 B` dynamic SMEM, `TF32_IN = true`).
// Grid: (24, 2, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512, 1) kernel_nemochonk_gdp_wy_scan_chunk16_512t_2vt_pipe(
    nc_args_gdp_wy args,
    const float* __restrict__ d_W,
    const float* __restrict__ d_K_end_T,
    const float* __restrict__ d_U_bar_T,
    const float* __restrict__ d_Q_dec,
    const float* __restrict__ d_M_attn,
    const float* __restrict__ d_g_end,
    float* __restrict__ ssm_state,        // [24, 64, 128]
    float* __restrict__ out               // [total_rows, 24, 64] FP32
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr u32 N_HEADS = 24u;
    constexpr u32 K_DIM   = 128u;
    constexpr u32 V_DIM   = 64u;
    constexpr u32 B       = 16u;
    constexpr u32 M       = 48u;

    extern __shared__ __align__(16) u8 smem_raw[];
    float* s_S   = reinterpret_cast<float*>(smem_raw);             // 16,896 B
    u32*   s_U_u = reinterpret_cast<u32*>(smem_raw + 16896u);      //  6,656 B
    float* s_O   = reinterpret_cast<float*>(smem_raw + 23552u);    //  2,560 B
    u32*   s_W   = reinterpret_cast<u32*>(smem_raw + 26112u);      // 25,344 B
    u32*   s_Q   = reinterpret_cast<u32*>(smem_raw + 51456u);      //  8,448 B
    u32*   s_K   = reinterpret_cast<u32*>(smem_raw + 59904u);      // 26,624 B
    u32*   s_M   = reinterpret_cast<u32*>(smem_raw + 86528u);      //  3,328 B -> 89,856 B total

    const u32 head   = blockIdx.x;
    const u32 v_pair = blockIdx.y;
    if (head >= N_HEADS || v_pair >= 2u) return;

    const u32 tid  = threadIdx.x;
    const u32 wg   = tid >> 8u;
    const u32 wtid = tid & 255u;
    const u32 warp = wtid >> 5u;
    const u32 lane = wtid & 31u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;
    const u32 v_base = (v_pair * 2u + wg) * 16u;

    float* my_S = s_S   + wg * (16u * 132u);
    u32*   my_U = s_U_u + wg * (16u * 52u);
    float* my_O = s_O   + wg * (16u * 20u);
    float* s_gmem = ssm_state + (u64(head) * V_DIM + v_base) * K_DIM;

    auto issue_wq = [&](u32 ch) {
        const u64 cid = u64(head) * u64(args.num_chunks) + u64(ch);
        const float* wp = d_W     + cid * u64(M * K_DIM);
        const float* qp = d_Q_dec + cid * u64(B * K_DIM);
        #pragma unroll
        for (u32 ri = 0u; ri < 3u; ++ri) {
            const u32 i = (tid >> 5u) * 3u + ri;
            const u32 sa = static_cast<u32>(__cvta_generic_to_shared(&s_W[i * 132u + lane * 4u]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(wp + i * K_DIM + lane * 4u) : "memory");
        }
        {
            const u32 i = tid >> 5u;
            const u32 sa = static_cast<u32>(__cvta_generic_to_shared(&s_Q[i * 132u + lane * 4u]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(qp + i * K_DIM + lane * 4u) : "memory");
        }
        nc_cp_async_commit();
    };
    auto issue_km = [&](u32 ch) {
        const u64 cid = u64(head) * u64(args.num_chunks) + u64(ch);
        const float* kp = d_K_end_T + cid * u64(K_DIM * M);
        const float* mp = d_M_attn  + cid * u64(B * M);
        #pragma unroll
        for (u32 idx = tid; idx < 128u * 12u; idx += 512u) {
            const u32 k = idx / 12u;
            const u32 c4 = idx - k * 12u;
            const u32 sa = static_cast<u32>(__cvta_generic_to_shared(&s_K[k * 52u + c4 * 4u]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(kp + k * M + c4 * 4u) : "memory");
        }
        if (tid < 16u * 12u) {
            const u32 mr = tid / 12u;
            const u32 mc4 = tid - mr * 12u;
            const u32 sa = static_cast<u32>(__cvta_generic_to_shared(&s_M[mr * 52u + mc4 * 4u]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(mp + mr * M + mc4 * 4u) : "memory");
        }
        nc_cp_async_commit();
    };

    if (args.num_chunks > 0u) issue_wq(0u);
    #pragma unroll
    for (u32 ri = 0u; ri < 2u; ++ri) {
        const u32 vr = warp * 2u + ri;
        const float4 sv = *reinterpret_cast<const float4*>(s_gmem + vr * K_DIM + lane * 4u);
        my_S[vr * 132u + lane * 4u + 0u] = sv.x;
        my_S[vr * 132u + lane * 4u + 1u] = sv.y;
        my_S[vr * 132u + lane * 4u + 2u] = sv.z;
        my_S[vr * 132u + lane * 4u + 3u] = sv.w;
    }
    if (args.num_chunks > 0u) {
        nc_cp_async_wait<0>();
        __syncthreads();
    }

    for (u32 c = 0u; c < args.num_chunks; ++c) {
        const u64 cid = u64(head) * u64(args.num_chunks) + u64(c);
        const float* up = d_U_bar_T + cid * u64(V_DIM * M) + v_base * M;
        const float g_end = d_g_end[cid];

        issue_km(c);

        if (warp < 6u) {
            const u32 n0 = warp * 8u;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll 4
            for (u32 ks = 0u; ks < 16u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(my_S[g        * 132u + k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(my_S[(g + 8u) * 132u + k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(my_S[g        * 132u + k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(my_S[(g + 8u) * 132u + k0 + r + 4u]);
                const u32 b0 = s_W[(n0 + g) * 132u + k0 + r     ];
                const u32 b1 = s_W[(n0 + g) * 132u + k0 + r + 4u];
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            const float2 u0 = *reinterpret_cast<const float2*>(up + g        * M + col0);
            const float2 u1 = *reinterpret_cast<const float2*>(up + (g + 8u) * M + col0);
            my_U[g        * 52u + col0     ] = nc_f32_to_tf32(u0.x - c0);
            my_U[g        * 52u + col0 + 1u] = nc_f32_to_tf32(u0.y - c1);
            my_U[(g + 8u) * 52u + col0     ] = nc_f32_to_tf32(u1.x - c2);
            my_U[(g + 8u) * 52u + col0 + 1u] = nc_f32_to_tf32(u1.y - c3);
        } else {
            const u32 n0 = (warp - 6u) * 8u;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll 4
            for (u32 ks = 0u; ks < 16u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = nc_f32_to_tf32(my_S[g        * 132u + k0 + r     ]);
                const u32 a1 = nc_f32_to_tf32(my_S[(g + 8u) * 132u + k0 + r     ]);
                const u32 a2 = nc_f32_to_tf32(my_S[g        * 132u + k0 + r + 4u]);
                const u32 a3 = nc_f32_to_tf32(my_S[(g + 8u) * 132u + k0 + r + 4u]);
                const u32 b0 = s_Q[(n0 + g) * 132u + k0 + r     ];
                const u32 b1 = s_Q[(n0 + g) * 132u + k0 + r + 4u];
                nc_mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            my_O[g        * 20u + col0     ] = o0;
            my_O[g        * 20u + col0 + 1u] = o1;
            my_O[(g + 8u) * 20u + col0     ] = o2;
            my_O[(g + 8u) * 20u + col0 + 1u] = o3;
        }
        nc_cp_async_wait<0>();
        __syncthreads();

        if (c + 1u < args.num_chunks) issue_wq(c + 1u);

        #pragma unroll
        for (u32 ni = 0u; ni < 2u; ++ni) {
            const u32 n0 = (warp * 2u + ni) * 8u;
            const u32 col0 = n0 + 2u * r;
            const u32 col1 = col0 + 1u;
            float c0 = g_end * my_S[g        * 132u + col0];
            float c1 = g_end * my_S[g        * 132u + col1];
            float c2 = g_end * my_S[(g + 8u) * 132u + col0];
            float c3 = g_end * my_S[(g + 8u) * 132u + col1];
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = my_U[g        * 52u + k0 + r     ];
                const u32 a1 = my_U[(g + 8u) * 52u + k0 + r     ];
                const u32 a2 = my_U[g        * 52u + k0 + r + 4u];
                const u32 a3 = my_U[(g + 8u) * 52u + k0 + r + 4u];
                const u32 b0 = s_K[(n0 + g) * 52u + k0 + r     ];
                const u32 b1 = s_K[(n0 + g) * 52u + k0 + r + 4u];
                nc_mma_m16n8k8_tf32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            my_S[g        * 132u + col0] = c0;
            my_S[g        * 132u + col1] = c1;
            my_S[(g + 8u) * 132u + col0] = c2;
            my_S[(g + 8u) * 132u + col1] = c3;
        }
        if (warp >= 6u) {
            const u32 n0 = (warp - 6u) * 8u;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 6u; ++ks) {
                const u32 k0 = ks * 8u;
                const u32 a0 = my_U[g        * 52u + k0 + r     ];
                const u32 a1 = my_U[(g + 8u) * 52u + k0 + r     ];
                const u32 a2 = my_U[g        * 52u + k0 + r + 4u];
                const u32 a3 = my_U[(g + 8u) * 52u + k0 + r + 4u];
                const u32 b0 = s_M[(n0 + g) * 52u + k0 + r     ];
                const u32 b1 = s_M[(n0 + g) * 52u + k0 + r + 4u];
                nc_mma_m16n8k8_tf32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const u32 col0 = n0 + 2u * r;
            const u32 tau0 = c * B + col0;
            const u32 tau1 = tau0 + 1u;
            const u32 vr0  = v_base + g;
            const u32 vr1  = v_base + g + 8u;
            if (tau0 < args.rows) {
                float* row = out + (u64(args.t_off + tau0) * N_HEADS + head) * V_DIM;
                row[vr0] = my_O[g        * 20u + col0] + o0;
                row[vr1] = my_O[(g + 8u) * 20u + col0] + o2;
            }
            if (tau1 < args.rows) {
                float* row = out + (u64(args.t_off + tau1) * N_HEADS + head) * V_DIM;
                row[vr0] = my_O[g        * 20u + col0 + 1u] + o1;
                row[vr1] = my_O[(g + 8u) * 20u + col0 + 1u] + o3;
            }
        }
        if (c + 1u < args.num_chunks) nc_cp_async_wait<0>();
        __syncthreads();
    }

    #pragma unroll
    for (u32 ri = 0u; ri < 2u; ++ri) {
        const u32 vr = warp * 2u + ri;
        *reinterpret_cast<float4*>(s_gmem + vr * K_DIM + lane * 4u) = make_float4(
            my_S[vr * 132u + lane * 4u + 0u], my_S[vr * 132u + lane * 4u + 1u],
            my_S[vr * 132u + lane * 4u + 2u], my_S[vr * 132u + lane * 4u + 3u]);
    }
#else
    (void)args; (void)d_W; (void)d_K_end_T; (void)d_U_bar_T; (void)d_Q_dec;
    (void)d_M_attn; (void)d_g_end; (void)ssm_state; (void)out;
#endif
}

// ============================================================================
// Phase 3C: Persistent-Q Native FP8 TC DSA Prefill + 512T Register-Resident 3-Pass Radix
//           + 0.625% Pilot + 4-Lane Subgroup Compaction + Certified Top-K + Zero-Sync Repair
//   - Works directly on row-major idx_k_cache [kv_cap, 132] via coalesced 4B cp.async.ca!
//   - Dynamic SMEM = 49,664 B (s_Q[64][4][128] + s_K[2][64][128] + s_ksc[2][64]) -> 2 CTAs/SM!
// ============================================================================
typedef struct {
    u32 rows;       // T_macro (<= 512)
    u32 start_pos;  // pos0 + t0
    u32 topk;       // 2048
    u32 stride;     // dense_stride / pilot_stride / repair_stride
    u32 k_parts;    // k_parts (or tiles_per_part for pilot)
    u32 s_total;    // S_total for pilot (or fast_limit for repair_overflow)
    u32 skip_pilot; // 0 or 1 for pilot_thresh
    u32 _pad;
} nc_args_dsa_pf;

struct __align__(8) nc_dsa_cand {
    float score;
    u32   key;
};

static constexpr u32 NC_DSA_CAND_CAP = 12288u;

__device__ __forceinline__ void nc_mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ u32 nc_float_to_ord(float f) {
    const u32 u = __float_as_uint(f);
    const u32 mask = u32(-int32_t(u >> 31u)) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ u32 nc_dsa_pilot_key(u32 si, u32 t_base, u32 n_common) {
    u64 h = (u64(si) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    h ^= (u64(t_base) + 0x517CC1B727220A95ULL);
    h ^= (h >> 30u);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27u);
    h *= 0x94D049BB133111EBULL;
    h ^= (h >> 31u);
    return u32(h % u64(n_common));
}

__device__ __forceinline__ void nc_hist_add_warp_agg(u32* s_hist, u32 bucket, bool active) {
    const u32 act_mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
    const u32 same = __match_any_sync(act_mask, bucket);
    const int leader = __ffs(int(same)) - 1;
    if (int(threadIdx.x & 31u) == leader) {
        atomicAdd(&s_hist[bucket], u32(__popc(same)));
    }
}

__device__ __forceinline__ void nc_dsa_warp_score_16x32_h4(
    const u8* __restrict__ s_Q_base,
    const u8* __restrict__ s_K_stage,
    u32 q_warp_row0,
    u32 k_warp_col0,
    u32 g, u32 r,
    const float w_reg[4][2],
    float tot[4][4]
) {
    #pragma unroll
    for (u32 nt = 0u; nt < 4u; ++nt) {
        tot[nt][0] = 0.0f; tot[nt][1] = 0.0f; tot[nt][2] = 0.0f; tot[nt][3] = 0.0f;
    }
    const u32 qr0 = q_warp_row0 + g;
    const u32 qr1 = q_warp_row0 + g + 8u;
    const u32 sw_q = g << 4u;

    #pragma unroll 1
    for (u32 h = 0u; h < 4u; ++h) {
        const u8* q0_ptr = s_Q_base + ((qr0 * 4u + h) << 7u);
        const u8* q1_ptr = s_Q_base + ((qr1 * 4u + h) << 7u);
        const float w0 = (h == 0u) ? w_reg[0][0] : ((h == 1u) ? w_reg[1][0] : ((h == 2u) ? w_reg[2][0] : w_reg[3][0]));
        const float w1 = (h == 0u) ? w_reg[0][1] : ((h == 1u) ? w_reg[1][1] : ((h == 2u) ? w_reg[2][1] : w_reg[3][1]));

        #pragma unroll
        for (u32 np = 0u; np < 2u; ++np) {
            float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
            const u32 nt0 = np * 2u;
            const u32 nt1 = nt0 + 1u;
            const u8* k0_ptr = s_K_stage + ((k_warp_col0 + nt0 * 8u + g) << 7u);
            const u8* k1_ptr = s_K_stage + ((k_warp_col0 + nt1 * 8u + g) << 7u);

            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                const u32 off0 = (ks * 32u + 4u * r) ^ sw_q;
                const u32 off1 = (ks * 32u + 16u + 4u * r) ^ sw_q;
                const u32 a0 = *reinterpret_cast<const u32*>(q0_ptr + off0);
                const u32 a1 = *reinterpret_cast<const u32*>(q1_ptr + off0);
                const u32 a2 = *reinterpret_cast<const u32*>(q0_ptr + off1);
                const u32 a3 = *reinterpret_cast<const u32*>(q1_ptr + off1);
                const u32 b0_0 = *reinterpret_cast<const u32*>(k0_ptr + off0);
                const u32 b1_0 = *reinterpret_cast<const u32*>(k0_ptr + off1);
                const u32 b0_1 = *reinterpret_cast<const u32*>(k1_ptr + off0);
                const u32 b1_1 = *reinterpret_cast<const u32*>(k1_ptr + off1);
                nc_mma_m16n8k32_e4m3(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_0, b1_0);
                nc_mma_m16n8k32_e4m3(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            }

            tot[nt0][0] = fmaf(w0, fmaxf(0.0f, d0_0), tot[nt0][0]);
            tot[nt0][1] = fmaf(w0, fmaxf(0.0f, d0_1), tot[nt0][1]);
            tot[nt0][2] = fmaf(w1, fmaxf(0.0f, d0_2), tot[nt0][2]);
            tot[nt0][3] = fmaf(w1, fmaxf(0.0f, d0_3), tot[nt0][3]);
            tot[nt1][0] = fmaf(w0, fmaxf(0.0f, d1_0), tot[nt1][0]);
            tot[nt1][1] = fmaf(w0, fmaxf(0.0f, d1_1), tot[nt1][1]);
            tot[nt1][2] = fmaf(w1, fmaxf(0.0f, d1_2), tot[nt1][2]);
            tot[nt1][3] = fmaf(w1, fmaxf(0.0f, d1_3), tot[nt1][3]);
        }
    }
}

__device__ __forceinline__ void nc_dsa_compact_row_subgroup4(
    u32 q_row, u32 r,
    const float sc[8], const u32 key[8], const bool ok[8],
    float tau, u32 topk,
    nc_dsa_cand* __restrict__ cand_buf,
    u32* __restrict__ eq_keys,
    u32* __restrict__ gt_cnt,
    u32* __restrict__ eq_cnt
) {
    u32 gt_mask = 0u, eq_mask = 0u;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        if (ok[i]) {
            if (sc[i] > tau) gt_mask |= (1u << i);
            else if (sc[i] == tau) eq_mask |= (1u << i);
        }
    }

    const int my_gt = __popc(gt_mask);
    int p_gt = my_gt;
    int t1 = __shfl_up_sync(0xFFFFFFFFu, p_gt, 1, 4);
    if (r >= 1u) p_gt += t1;
    int t2 = __shfl_up_sync(0xFFFFFFFFu, p_gt, 2, 4);
    if (r >= 2u) p_gt += t2;
    const int sub_tot = __shfl_sync(0xFFFFFFFFu, p_gt, 3, 4);

    u32 base_gt = 0u;
    if (r == 0u && sub_tot > 0) {
        base_gt = atomicAdd(&gt_cnt[q_row], u32(sub_tot));
    }
    base_gt = __shfl_sync(0xFFFFFFFFu, base_gt, 0, 4);
    if (gt_mask != 0u) {
        u32 pos = base_gt + u32(p_gt - my_gt);
        nc_dsa_cand* row_cand = cand_buf + u64(q_row) * u64(NC_DSA_CAND_CAP);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            if (gt_mask & (1u << i)) {
                if (pos < NC_DSA_CAND_CAP) {
                    row_cand[pos] = nc_dsa_cand{sc[i], key[i]};
                }
                ++pos;
            }
        }
    }

    const int my_eq = __popc(eq_mask);
    int p_eq = my_eq;
    t1 = __shfl_up_sync(0xFFFFFFFFu, p_eq, 1, 4);
    if (r >= 1u) p_eq += t1;
    t2 = __shfl_up_sync(0xFFFFFFFFu, p_eq, 2, 4);
    if (r >= 2u) p_eq += t2;
    const int sub_eq = __shfl_sync(0xFFFFFFFFu, p_eq, 3, 4);

    u32 base_eq = topk;
    if (r == 0u && sub_eq > 0) {
        const u32 cur_eq = *reinterpret_cast<const volatile u32*>(&eq_cnt[q_row]);
        if (cur_eq < topk) {
            base_eq = atomicAdd(&eq_cnt[q_row], u32(sub_eq));
        }
    }
    base_eq = __shfl_sync(0xFFFFFFFFu, base_eq, 0, 4);
    if (eq_mask != 0u && base_eq < topk) {
        u32 pos = base_eq + u32(p_eq - my_eq);
        u32* row_eq = eq_keys + u64(q_row) * u64(topk);
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            if (eq_mask & (1u << i)) {
                if (pos < topk) {
                    row_eq[pos] = key[i];
                }
                ++pos;
            }
        }
    }
}

// Direct dense FP8 TC scorer (`2048 < max_valid <= 12288`, BQ=64, BK=64, 49,664 B SMEM).
// Grid: (n_qtiles, k_parts, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_dsa_pf_dense_score(
    nc_args_dsa_pf args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ idx_k_cache,
    float* __restrict__ dense_scores
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr u32 BQ = 64u;
    extern __shared__ __align__(16) u8 smem[];
    u8*    s_Q   = smem;                                       // 32,768 B
    u8*    s_K   = s_Q + BQ * 4u * 128u;                       // 16,384 B
    float* s_ksc = reinterpret_cast<float*>(s_K + 2u * 64u * 128u); // 512 B

    const u32 t_base = blockIdx.x * BQ;
    if (t_base >= args.rows) return;
    const u32 t_last = (t_base + BQ - 1u < args.rows) ? (t_base + BQ - 1u) : (args.rows - 1u);
    const u32 max_valid_tile = args.start_pos + t_last + 1u;
    if (max_valid_tile <= args.topk) return;

    const u32 total_k_tiles = (max_valid_tile + 63u) >> 6u;
    const u32 tiles_per_part = (total_k_tiles + args.k_parts - 1u) / args.k_parts;
    const u32 tile_begin = blockIdx.y * tiles_per_part;
    const u32 tile_end = (tile_begin + tiles_per_part < total_k_tiles) ? (tile_begin + tiles_per_part) : total_k_tiles;
    if (tile_begin >= total_k_tiles) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 wq   = warp >> 1u;
    const u32 wk   = warp & 1u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    #pragma unroll
    for (u32 it = 0u; it < 8u; ++it) {
        const u32 chunk  = it * 256u + tid;
        const u32 vec_id = chunk >> 3u;
        const u32 c16    = chunk & 7u;
        const u32 tq     = vec_id >> 2u;
        const u32 h_loc  = vec_id & 3u;
        const u32 t_abs  = t_base + tq;
        const u32 sw_off = (c16 ^ (tq & 7u)) << 4u;
        u8* dst = s_Q + (vec_id << 7u) + sw_off;
        if (t_abs < args.rows) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (u64(t_abs) * 4ULL + u64(h_loc)) * 128ULL + u64(c16 << 4u));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const u32 q0 = t_base + wq * 16u + g;
    const u32 q1 = q0 + 8u;
    const int valid_lim0 = (q0 < args.rows && (args.start_pos + q0 + 1u > args.topk)) ? int(args.start_pos + q0) : -1;
    const int valid_lim1 = (q1 < args.rows && (args.start_pos + q1 + 1u > args.topk)) ? int(args.start_pos + q1) : -1;

    float w_reg[4][2];
    #pragma unroll
    for (u32 h = 0u; h < 4u; ++h) {
        w_reg[h][0] = (q0 < args.rows) ? weights[u64(q0) * 4ULL + u64(h)] : 0.0f;
        w_reg[h][1] = (q1 < args.rows) ? weights[u64(q1) * 4ULL + u64(h)] : 0.0f;
    }

    const u32 c16_k = lane >> 2u;
    const u32 sub4_k = (lane & 3u) << 2u;
    auto issue_k_tile = [&](u32 stage, u32 tile_idx) {
        const u32 j_base = tile_idx << 6u;
        u8*    sk_st = s_K + (stage << 13u);
        float* sc_st = s_ksc + (stage << 6u);
        #pragma unroll
        for (u32 pass = 0u; pass < 8u; ++pass) {
            const u32 ki = pass * 8u + warp;
            const u32 j_abs = j_base + ki;
            const bool ok = (j_abs < max_valid_tile);
            const u8* src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + u64(lane * 4u)) : idx_k_cache;
            u8* dst = sk_st + (ki << 7u) + (((c16_k ^ (ki & 7u)) << 4u) + sub4_k);
            nc_cp_async_ca_4(dst, src, ok);
        }
        if (tid < 64u) {
            const u32 j_abs = j_base + tid;
            const bool ok = (j_abs < max_valid_tile);
            const u8* sc_src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + 128ULL) : idx_k_cache;
            nc_cp_async_ca_4(&sc_st[tid], sc_src, ok);
        }
    };

    issue_k_tile(0u, tile_begin);
    nc_cp_async_commit();
    __syncthreads();

    float* row0 = (valid_lim0 >= 0) ? (dense_scores + u64(q0) * u64(args.stride)) : nullptr;
    float* row1 = (valid_lim1 >= 0) ? (dense_scores + u64(q1) * u64(args.stride)) : nullptr;

    for (u32 tile = tile_begin; tile < tile_end; ++tile) {
        const u32 cur = (tile - tile_begin) & 1u;
        const u32 nxt = cur ^ 1u;
        if (tile + 1u < tile_end) {
            issue_k_tile(nxt, tile + 1u);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        float tot[4][4];
        nc_dsa_warp_score_16x32_h4(s_Q, s_K + (cur << 13u), wq * 16u, wk * 32u, g, r, w_reg, tot);

        const float* sc_cur = s_ksc + (cur << 6u);
        const u32 j_base = tile << 6u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u32 kc0 = wk * 32u + nt * 8u + 2u * r;
            const int j0 = int(j_base + kc0);
            const float ks0 = sc_cur[kc0];
            const float ks1 = sc_cur[kc0 + 1u];
            if (row0 != nullptr) {
                if (j0 + 1 <= valid_lim0) {
                    *reinterpret_cast<float2*>(row0 + j0) = make_float2(tot[nt][0] * ks0, tot[nt][1] * ks1);
                } else if (j0 <= valid_lim0) {
                    row0[j0] = tot[nt][0] * ks0;
                }
            }
            if (row1 != nullptr) {
                if (j0 + 1 <= valid_lim1) {
                    *reinterpret_cast<float2*>(row1 + j0) = make_float2(tot[nt][2] * ks0, tot[nt][3] * ks1);
                } else if (j0 <= valid_lim1) {
                    row1[j0] = tot[nt][2] * ks0;
                }
            }
        }
        __syncthreads();
    }
#else
    (void)args; (void)q_fp8; (void)weights; (void)idx_k_cache; (void)dense_scores;
#endif
}

template <u32 MAX_ITEMS>
__device__ __forceinline__ void nc_dsa_pf_dense_radix_512_impl(
    nc_args_dsa_pf args,
    const float* __restrict__ dense_scores,
    int32_t* __restrict__ topk_indices
) {
    const u32 q = blockIdx.x;
    if (q >= args.rows) return;
    const u32 valid_len = args.start_pos + q + 1u;
    int32_t* dst = topk_indices + u64(q) * u64(args.topk);
    if (valid_len <= args.topk) {
        for (u32 i = threadIdx.x; i < args.topk; i += 512u) dst[i] = (i < valid_len) ? int32_t(i) : -1;
        return;
    }
    constexpr u32 WARPS = 16u;
    constexpr u32 N_VEC4 = MAX_ITEMS >> 2u;
    constexpr u32 VSTR = 512u * 4u;
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;

    __shared__ u32 hist[2048];
    __shared__ u32 warp_sum[WARPS];
    __shared__ u32 s_prefix, s_rem, s_win_warp, s_done, write_cnt;

    u32 reg_ord[MAX_ITEMS];
    const float* row = dense_scores + u64(q) * u64(args.stride);
    #pragma unroll
    for (u32 g = 0u; g < N_VEC4; ++g) {
        const u32 base = g * VSTR + (tid << 2u);
        if (base + 3u < valid_len) {
            const float4 fv = *reinterpret_cast<const float4*>(row + base);
            reg_ord[g * 4u + 0u] = nc_float_to_ord(fv.x);
            reg_ord[g * 4u + 1u] = nc_float_to_ord(fv.y);
            reg_ord[g * 4u + 2u] = nc_float_to_ord(fv.z);
            reg_ord[g * 4u + 3u] = nc_float_to_ord(fv.w);
        } else {
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                reg_ord[g * 4u + c] = (base + c < valid_len) ? nc_float_to_ord(row[base + c]) : 0u;
            }
        }
    }
    if (tid == 0u) { s_prefix = 0u; s_rem = args.topk; s_done = 0u; }

    auto select_bin = [&](u32 nbins, u32 shift) {
        const u32 bpw = nbins / WARPS;
        const u32 b_hi = nbins - 1u - warp * bpw;
        const u32 per_lane = bpw >> 5u;
        const u32 l_hi = b_hi - lane * per_lane;
        u32 ls = 0u;
        for (u32 k = 0u; k < per_lane; ++k) ls += hist[l_hi - k];
        u32 ws = ls;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, off);
        if (lane == 0u) warp_sum[warp] = ws;
        __syncthreads();
        if (tid == 0u) {
            u32 rem = s_rem, ww = WARPS - 1u;
            for (u32 w = 0u; w < WARPS; ++w) {
                const u32 c = warp_sum[w];
                if (c >= rem) { ww = w; break; }
                rem -= c;
            }
            s_win_warp = ww;
            s_rem = rem;
        }
        __syncthreads();
        if (warp == s_win_warp) {
            u32 pref = ls;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                const u32 v = __shfl_up_sync(0xFFFFFFFFu, pref, int(off));
                if (lane >= off) pref += v;
            }
            const u32 rem = s_rem, excl = pref - ls;
            if (excl < rem && pref >= rem) {
                u32 r = rem - excl, chosen = l_hi, cnt_c = 0u;
                for (u32 k = 0u; k < per_lane; ++k) {
                    const u32 c = hist[l_hi - k];
                    if (c >= r) { chosen = l_hi - k; cnt_c = c; break; }
                    r -= c;
                }
                s_prefix |= (chosen << shift);
                s_rem = r;
                if (cnt_c <= 1u) s_done = 1u;
            }
        }
        __syncthreads();
    };

    for (u32 i = tid; i < 2048u; i += 512u) hist[i] = 0u;
    __syncthreads();
    #pragma unroll
    for (u32 g = 0u; g < N_VEC4; ++g) {
        const u32 base = g * VSTR + (tid << 2u);
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) nc_hist_add_warp_agg(hist, reg_ord[g * 4u + c] >> 21u, base + c < valid_len);
    }
    __syncthreads();
    select_bin(2048u, 21u);

    if (!s_done) {
        for (u32 i = tid; i < 2048u; i += 512u) hist[i] = 0u;
        __syncthreads();
        const u32 pfx = s_prefix;
        constexpr u32 M1 = ~((1u << 21u) - 1u);
        #pragma unroll
        for (u32 g = 0u; g < N_VEC4; ++g) {
            const u32 base = g * VSTR + (tid << 2u);
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 o = reg_ord[g * 4u + c];
                if ((base + c < valid_len) && ((o & M1) == pfx)) atomicAdd(&hist[(o >> 10u) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        select_bin(2048u, 10u);
    }
    if (!s_done) {
        for (u32 i = tid; i < 1024u; i += 512u) hist[i] = 0u;
        __syncthreads();
        const u32 pfx = s_prefix;
        constexpr u32 M2 = ~((1u << 10u) - 1u);
        #pragma unroll
        for (u32 g = 0u; g < N_VEC4; ++g) {
            const u32 base = g * VSTR + (tid << 2u);
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 o = reg_ord[g * 4u + c];
                if ((base + c < valid_len) && ((o & M2) == pfx)) atomicAdd(&hist[o & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        select_bin(1024u, 0u);
    }

    const u32 thresh = s_prefix;
    const u32 lmlt = (1u << lane) - 1u;
    if (tid == 0u) write_cnt = 0u;
    __syncthreads();
    auto emit_pass = [&](int pass) {
        #pragma unroll
        for (u32 g = 0u; g < N_VEC4; ++g) {
            const u32 base = g * VSTR + (tid << 2u);
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 o = reg_ord[g * 4u + c];
                const bool ok = (base + c < valid_len) &&
                    (pass == 2 ? (o >= thresh) : (pass == 0 ? (o > thresh) : (o == thresh)));
                const u32 mask = __ballot_sync(0xFFFFFFFFu, ok);
                if (mask != 0u) {
                    u32 wb = 0u;
                    if (lane == 0u) wb = atomicAdd(&write_cnt, u32(__popc(mask)));
                    wb = __shfl_sync(0xFFFFFFFFu, wb, 0);
                    if (ok) {
                        const u32 pos = wb + u32(__popc(mask & lmlt));
                        if (pos < args.topk) dst[pos] = int32_t(base + c);
                    }
                }
            }
        }
    };
    if (s_done) { emit_pass(2); return; }
    emit_pass(0);
    __syncthreads();
    if (write_cnt >= args.topk) return;
    emit_pass(1);
}

extern "C" __global__ void kernel_nemochonk_dsa_pf_dense_radix_512_8(
    nc_args_dsa_pf args, const float* __restrict__ dense_scores, int32_t* __restrict__ topk_indices
) { nc_dsa_pf_dense_radix_512_impl<8u>(args, dense_scores, topk_indices); }

extern "C" __global__ void kernel_nemochonk_dsa_pf_dense_radix_512_16(
    nc_args_dsa_pf args, const float* __restrict__ dense_scores, int32_t* __restrict__ topk_indices
) { nc_dsa_pf_dense_radix_512_impl<16u>(args, dense_scores, topk_indices); }

extern "C" __global__ void kernel_nemochonk_dsa_pf_dense_radix_512_24(
    nc_args_dsa_pf args, const float* __restrict__ dense_scores, int32_t* __restrict__ topk_indices
) { nc_dsa_pf_dense_radix_512_impl<24u>(args, dense_scores, topk_indices); }

// Stage A1: 0.625% uniform individual-key pilot scorer (`max_valid > 12288`, BQ=64, BK=64, 49,664 B SMEM).
// Grid: (n_qtiles, actual_parts, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_dsa_pf_pilot_score(
    nc_args_dsa_pf args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ idx_k_cache,
    float* __restrict__ pilot_scores
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr u32 BQ = 64u;
    extern __shared__ __align__(16) u8 smem[];
    u8*    s_Q   = smem;
    u8*    s_K   = s_Q + BQ * 4u * 128u;
    float* s_ksc = reinterpret_cast<float*>(s_K + 2u * 64u * 128u);

    const u32 t_base = blockIdx.x * BQ;
    if (t_base >= args.rows) return;
    const u32 n_common = args.start_pos + t_base + 1u;
    const u32 total_tiles = (args.s_total + 63u) >> 6u;
    const u32 tile_begin = blockIdx.y * args.k_parts; // k_parts carries tiles_per_part
    const u32 tile_end = (tile_begin + args.k_parts < total_tiles) ? (tile_begin + args.k_parts) : total_tiles;
    if (tile_begin >= total_tiles) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 wq   = warp >> 1u;
    const u32 wk   = warp & 1u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    #pragma unroll
    for (u32 it = 0u; it < 8u; ++it) {
        const u32 chunk  = it * 256u + tid;
        const u32 vec_id = chunk >> 3u;
        const u32 c16    = chunk & 7u;
        const u32 tq     = vec_id >> 2u;
        const u32 h_loc  = vec_id & 3u;
        const u32 t_abs  = t_base + tq;
        const u32 sw_off = (c16 ^ (tq & 7u)) << 4u;
        u8* dst = s_Q + (vec_id << 7u) + sw_off;
        if (t_abs < args.rows) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (u64(t_abs) * 4ULL + u64(h_loc)) * 128ULL + u64(c16 << 4u));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const u32 q0 = t_base + wq * 16u + g;
    const u32 q1 = q0 + 8u;
    float w_reg[4][2];
    #pragma unroll
    for (u32 h = 0u; h < 4u; ++h) {
        w_reg[h][0] = (q0 < args.rows) ? weights[u64(q0) * 4ULL + u64(h)] : 0.0f;
        w_reg[h][1] = (q1 < args.rows) ? weights[u64(q1) * 4ULL + u64(h)] : 0.0f;
    }

    const u32 c16_k = lane >> 2u;
    const u32 sub4_k = (lane & 3u) << 2u;
    auto issue_pilot_k = [&](u32 stage, u32 tile_idx) {
        const u32 s_base = tile_idx << 6u;
        u8*    sk_st = s_K + (stage << 13u);
        float* sc_st = s_ksc + (stage << 6u);
        #pragma unroll
        for (u32 pass = 0u; pass < 8u; ++pass) {
            const u32 ki = pass * 8u + warp;
            const u32 si = s_base + ki;
            const bool ok = (si < args.s_total);
            const u32 j_abs = ok ? nc_dsa_pilot_key(si, t_base, n_common) : 0u;
            const u8* src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + u64(lane * 4u)) : idx_k_cache;
            u8* dst = sk_st + (ki << 7u) + (((c16_k ^ (ki & 7u)) << 4u) + sub4_k);
            nc_cp_async_ca_4(dst, src, ok);
        }
        if (tid < 64u) {
            const u32 si = s_base + tid;
            const bool ok = (si < args.s_total);
            const u32 j_abs = ok ? nc_dsa_pilot_key(si, t_base, n_common) : 0u;
            const u8* sc_src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + 128ULL) : idx_k_cache;
            nc_cp_async_ca_4(&sc_st[tid], sc_src, ok);
        }
    };

    issue_pilot_k(0u, tile_begin);
    nc_cp_async_commit();
    __syncthreads();

    for (u32 tile = tile_begin; tile < tile_end; ++tile) {
        const u32 cur = (tile - tile_begin) & 1u;
        const u32 nxt = cur ^ 1u;
        if (tile + 1u < tile_end) {
            issue_pilot_k(nxt, tile + 1u);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        float tot[4][4];
        nc_dsa_warp_score_16x32_h4(s_Q, s_K + (cur << 13u), wq * 16u, wk * 32u, g, r, w_reg, tot);

        const float* sc_cur = s_ksc + (cur << 6u);
        const u32 s_base = tile << 6u;
        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u32 kc0 = wk * 32u + nt * 8u + 2u * r;
            const u32 s0 = s_base + kc0;
            const u32 s1 = s0 + 1u;
            const float ks0 = sc_cur[kc0];
            const float ks1 = sc_cur[kc0 + 1u];
            if (q0 < args.rows) {
                float* dst = pilot_scores + u64(q0) * u64(args.stride);
                if (s0 < args.s_total) dst[s0] = tot[nt][0] * ks0;
                if (s1 < args.s_total) dst[s1] = tot[nt][1] * ks1;
            }
            if (q1 < args.rows) {
                float* dst = pilot_scores + u64(q1) * u64(args.stride);
                if (s0 < args.s_total) dst[s0] = tot[nt][2] * ks0;
                if (s1 < args.s_total) dst[s1] = tot[nt][3] * ks1;
            }
        }
        __syncthreads();
    }
#else
    (void)args; (void)q_fp8; (void)weights; (void)idx_k_cache; (void)pilot_scores;
#endif
}

// Stage A2: Select rank-r threshold tau[q] from pilot scores + reset counters.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_dsa_pf_pilot_thresh(
    nc_args_dsa_pf args,
    const float* __restrict__ pilot_scores,
    float* __restrict__ d_tau,
    u32* __restrict__ d_gt_cnt,
    u32* __restrict__ d_eq_cnt,
    u32* __restrict__ d_repair_cnt
) {
    const u32 q = blockIdx.x;
    if (q >= args.rows) return;
    if (threadIdx.x == 0u) {
        d_gt_cnt[q] = 0u;
        d_eq_cnt[q] = 0u;
        if (q == 0u) *d_repair_cnt = 0u;
    }

    const u32 valid_len = args.start_pos + q + 1u;
    if (args.skip_pilot != 0u || valid_len <= NC_DSA_CAND_CAP) {
        if (threadIdx.x == 0u) d_tau[q] = __int_as_float(0xFF800000);
        return;
    }

    const u32 t_base = q & ~63u;
    const u32 n_common = args.start_pos + t_base + 1u;
    u32 rank_r = u32((u64(5120u) * u64(args.s_total)) / u64(n_common));
    if (rank_r < 1u) rank_r = 1u;
    if (rank_r > args.s_total) rank_r = args.s_total;

    const float* row = pilot_scores + u64(q) * u64(args.stride);
    __shared__ u32 hist[256];
    __shared__ u32 prefix_bits;
    __shared__ u32 remaining_k;

    if (threadIdx.x == 0u) {
        prefix_bits = 0u;
        remaining_k = rank_r;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256u) hist[threadIdx.x] = 0u;
        __syncthreads();
        const u32 pfx = prefix_bits;
        const u32 pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        const u32 s_round = (args.s_total + 31u) & ~31u;
        for (u32 j = threadIdx.x; j < s_round; j += blockDim.x) {
            const bool in_b = (j < args.s_total);
            const u32 ord = in_b ? nc_float_to_ord(row[j]) : 0u;
            const bool match = in_b && ((ord & pfx_mask) == pfx);
            nc_hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, match);
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            u32 rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 c = hist[b];
                if (c >= rem) { chosen = u32(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        const u32 u = prefix_bits;
        const u32 mask = ((u >> 31u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
        d_tau[q] = __uint_as_float(u ^ mask);
    }
}

// Stage B: Persistent-Q Native FP8 TC Scorer + 4-Lane Subgroup Compaction (`49,664 B` SMEM).
// Grid: (n_qtiles, k_parts, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) kernel_nemochonk_dsa_pf_persist_compact(
    nc_args_dsa_pf args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ idx_k_cache,
    const float* __restrict__ d_tau,
    nc_dsa_cand* __restrict__ cand_buf,
    u32* __restrict__ eq_keys,
    u32* __restrict__ gt_cnt,
    u32* __restrict__ eq_cnt
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr u32 BQ = 64u;
    extern __shared__ __align__(16) u8 smem[];
    u8*    s_Q   = smem;
    u8*    s_K   = s_Q + BQ * 4u * 128u;
    float* s_ksc = reinterpret_cast<float*>(s_K + 2u * 64u * 128u);

    const u32 t_base = blockIdx.x * BQ;
    if (t_base >= args.rows) return;
    const u32 t_last = (t_base + BQ - 1u < args.rows) ? (t_base + BQ - 1u) : (args.rows - 1u);
    const u32 max_valid_tile = args.start_pos + t_last + 1u;
    if (max_valid_tile <= args.topk) return;

    const u32 total_k_tiles = (max_valid_tile + 63u) >> 6u;
    const u32 tiles_per_part = (total_k_tiles + args.k_parts - 1u) / args.k_parts;
    const u32 tile_begin = blockIdx.y * tiles_per_part;
    const u32 tile_end = (tile_begin + tiles_per_part < total_k_tiles) ? (tile_begin + tiles_per_part) : total_k_tiles;
    if (tile_begin >= total_k_tiles) return;

    const u32 tid  = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 wq   = warp >> 1u;
    const u32 wk   = warp & 1u;
    const u32 g    = lane >> 2u;
    const u32 r    = lane & 3u;

    #pragma unroll
    for (u32 it = 0u; it < 8u; ++it) {
        const u32 chunk  = it * 256u + tid;
        const u32 vec_id = chunk >> 3u;
        const u32 c16    = chunk & 7u;
        const u32 tq     = vec_id >> 2u;
        const u32 h_loc  = vec_id & 3u;
        const u32 t_abs  = t_base + tq;
        const u32 sw_off = (c16 ^ (tq & 7u)) << 4u;
        u8* dst = s_Q + (vec_id << 7u) + sw_off;
        if (t_abs < args.rows) {
            *reinterpret_cast<uint4*>(dst) =
                *reinterpret_cast<const uint4*>(q_fp8 + (u64(t_abs) * 4ULL + u64(h_loc)) * 128ULL + u64(c16 << 4u));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const u32 q0 = t_base + wq * 16u + g;
    const u32 q1 = q0 + 8u;
    const int valid_lim0 = (q0 < args.rows && (args.start_pos + q0 + 1u > args.topk)) ? int(args.start_pos + q0) : -1;
    const int valid_lim1 = (q1 < args.rows && (args.start_pos + q1 + 1u > args.topk)) ? int(args.start_pos + q1) : -1;
    const float tau0 = (q0 < args.rows) ? d_tau[q0] : 3.402823466e+38f;
    const float tau1 = (q1 < args.rows) ? d_tau[q1] : 3.402823466e+38f;

    float w_reg[4][2];
    #pragma unroll
    for (u32 h = 0u; h < 4u; ++h) {
        w_reg[h][0] = (q0 < args.rows) ? weights[u64(q0) * 4ULL + u64(h)] : 0.0f;
        w_reg[h][1] = (q1 < args.rows) ? weights[u64(q1) * 4ULL + u64(h)] : 0.0f;
    }

    const u32 c16_k = lane >> 2u;
    const u32 sub4_k = (lane & 3u) << 2u;
    auto issue_k_tile = [&](u32 stage, u32 tile_idx) {
        const u32 j_base = tile_idx << 6u;
        u8*    sk_st = s_K + (stage << 13u);
        float* sc_st = s_ksc + (stage << 6u);
        #pragma unroll
        for (u32 pass = 0u; pass < 8u; ++pass) {
            const u32 ki = pass * 8u + warp;
            const u32 j_abs = j_base + ki;
            const bool ok = (j_abs < max_valid_tile);
            const u8* src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + u64(lane * 4u)) : idx_k_cache;
            u8* dst = sk_st + (ki << 7u) + (((c16_k ^ (ki & 7u)) << 4u) + sub4_k);
            nc_cp_async_ca_4(dst, src, ok);
        }
        if (tid < 64u) {
            const u32 j_abs = j_base + tid;
            const bool ok = (j_abs < max_valid_tile);
            const u8* sc_src = ok ? (idx_k_cache + u64(j_abs) * 132ULL + 128ULL) : idx_k_cache;
            nc_cp_async_ca_4(&sc_st[tid], sc_src, ok);
        }
    };

    issue_k_tile(0u, tile_begin);
    nc_cp_async_commit();
    __syncthreads();

    for (u32 tile = tile_begin; tile < tile_end; ++tile) {
        const u32 cur = (tile - tile_begin) & 1u;
        const u32 nxt = cur ^ 1u;
        if (tile + 1u < tile_end) {
            issue_k_tile(nxt, tile + 1u);
            nc_cp_async_commit();
            nc_cp_async_wait<1>();
        } else {
            nc_cp_async_wait<0>();
        }
        __syncthreads();

        float tot[4][4];
        nc_dsa_warp_score_16x32_h4(s_Q, s_K + (cur << 13u), wq * 16u, wk * 32u, g, r, w_reg, tot);

        const float* sc_cur = s_ksc + (cur << 6u);
        const u32 j_base = tile << 6u;
        float sc0[8], sc1[8];
        u32   keys[8];
        bool  ok0[8], ok1[8];

        #pragma unroll
        for (u32 nt = 0u; nt < 4u; ++nt) {
            const u32 kc0 = wk * 32u + nt * 8u + 2u * r;
            const u32 j0 = j_base + kc0;
            const u32 j1 = j0 + 1u;
            const float ks0 = sc_cur[kc0];
            const float ks1 = sc_cur[kc0 + 1u];
            keys[nt * 2u + 0u] = j0;
            keys[nt * 2u + 1u] = j1;
            sc0[nt * 2u + 0u] = tot[nt][0] * ks0;
            sc0[nt * 2u + 1u] = tot[nt][1] * ks1;
            sc1[nt * 2u + 0u] = tot[nt][2] * ks0;
            sc1[nt * 2u + 1u] = tot[nt][3] * ks1;
            ok0[nt * 2u + 0u] = (int(j0) <= valid_lim0);
            ok0[nt * 2u + 1u] = (int(j1) <= valid_lim0);
            ok1[nt * 2u + 0u] = (int(j0) <= valid_lim1);
            ok1[nt * 2u + 1u] = (int(j1) <= valid_lim1);
        }

        nc_dsa_compact_row_subgroup4(q0, r, sc0, keys, ok0, tau0, args.topk, cand_buf, eq_keys, gt_cnt, eq_cnt);
        nc_dsa_compact_row_subgroup4(q1, r, sc1, keys, ok1, tau1, args.topk, cand_buf, eq_keys, gt_cnt, eq_cnt);
        __syncthreads();
    }
#else
    (void)args; (void)q_fp8; (void)weights; (void)idx_k_cache; (void)d_tau;
    (void)cand_buf; (void)eq_keys; (void)gt_cnt; (void)eq_cnt;
#endif
}

// Stage C1: 512T register-resident certified Top-K consumer over compact DsaCand[512][12288].
// Grid: (rows, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void kernel_nemochonk_dsa_pf_certify_reg_512(
    nc_args_dsa_pf args,
    const nc_dsa_cand* __restrict__ cand_buf,
    const u32* __restrict__ eq_keys,
    const u32* __restrict__ gt_cnt,
    const u32* __restrict__ eq_cnt,
    int32_t* __restrict__ topk_indices,
    int32_t* __restrict__ repair_ids,
    u32* __restrict__ repair_cnt
) {
    const u32 q = blockIdx.x;
    if (q >= args.rows) return;
    const u32 valid_len = args.start_pos + q + 1u;
    int32_t* dst = topk_indices + u64(q) * u64(args.topk);
    if (valid_len <= args.topk) {
        for (u32 i = threadIdx.x; i < args.topk; i += 512u) dst[i] = (i < valid_len) ? int32_t(i) : -1;
        return;
    }
    const u32 gt = gt_cnt[q], eq = eq_cnt[q];
    if (gt > NC_DSA_CAND_CAP || gt + eq < args.topk) {
        if (threadIdx.x == 0u) repair_ids[atomicAdd(repair_cnt, 1u)] = int32_t(q);
        return;
    }
    const nc_dsa_cand* rc = cand_buf + u64(q) * u64(NC_DSA_CAND_CAP);
    if (gt < args.topk) {
        for (u32 i = threadIdx.x; i < gt; i += 512u) dst[i] = int32_t(rc[i].key);
        const u32* re = eq_keys + u64(q) * u64(args.topk);
        const u32 need = args.topk - gt;
        for (u32 i = threadIdx.x; i < need; i += 512u) dst[gt + i] = int32_t(re[i]);
        return;
    }

    constexpr u32 WARPS = 16u, N_VEC2 = 12u, VSTR = 512u * 2u;
    const u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    __shared__ u32 hist[2048];
    __shared__ u32 warp_sum[WARPS];
    __shared__ u32 s_prefix, s_rem, s_win_warp, s_done, write_cnt;

    u32 reg_ord[24];
    const u32 n_vec = (gt + VSTR - 1u) / VSTR;
    #pragma unroll
    for (u32 g = 0u; g < N_VEC2; ++g) {
        const u32 base = g * VSTR + (tid << 1u);
        if (g < n_vec) {
            if (base + 1u < gt) {
                const uint4 v = *reinterpret_cast<const uint4*>(rc + base);
                reg_ord[g * 2u + 0u] = nc_float_to_ord(__uint_as_float(v.x));
                reg_ord[g * 2u + 1u] = nc_float_to_ord(__uint_as_float(v.z));
            } else if (base < gt) {
                reg_ord[g * 2u + 0u] = nc_float_to_ord(rc[base].score);
                reg_ord[g * 2u + 1u] = 0u;
            } else {
                reg_ord[g * 2u + 0u] = 0u;
                reg_ord[g * 2u + 1u] = 0u;
            }
        } else {
            reg_ord[g * 2u + 0u] = 0u;
            reg_ord[g * 2u + 1u] = 0u;
        }
    }
    if (tid == 0u) { s_prefix = 0u; s_rem = args.topk; s_done = 0u; }

    auto select_bin = [&](u32 nbins, u32 shift) {
        const u32 bpw = nbins / WARPS;
        const u32 b_hi = nbins - 1u - warp * bpw;
        const u32 per_lane = bpw >> 5u;
        const u32 l_hi = b_hi - lane * per_lane;
        u32 ls = 0u;
        for (u32 k = 0u; k < per_lane; ++k) ls += hist[l_hi - k];
        u32 ws = ls;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, off);
        if (lane == 0u) warp_sum[warp] = ws;
        __syncthreads();
        if (tid == 0u) {
            u32 rem = s_rem, ww = WARPS - 1u;
            for (u32 w = 0u; w < WARPS; ++w) {
                const u32 c = warp_sum[w];
                if (c >= rem) { ww = w; break; }
                rem -= c;
            }
            s_win_warp = ww;
            s_rem = rem;
        }
        __syncthreads();
        if (warp == s_win_warp) {
            u32 pref = ls;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1u) {
                const u32 v = __shfl_up_sync(0xFFFFFFFFu, pref, int(off));
                if (lane >= off) pref += v;
            }
            const u32 rem = s_rem, excl = pref - ls;
            if (excl < rem && pref >= rem) {
                u32 r = rem - excl, chosen = l_hi, cnt_c = 0u;
                for (u32 k = 0u; k < per_lane; ++k) {
                    const u32 c = hist[l_hi - k];
                    if (c >= r) { chosen = l_hi - k; cnt_c = c; break; }
                    r -= c;
                }
                s_prefix |= (chosen << shift);
                s_rem = r;
                if (cnt_c <= 1u) s_done = 1u;
            }
        }
        __syncthreads();
    };

    for (u32 i = tid; i < 2048u; i += 512u) hist[i] = 0u;
    __syncthreads();
    #pragma unroll
    for (u32 g = 0u; g < N_VEC2; ++g) {
        if (g < n_vec) {
            const u32 base = g * VSTR + (tid << 1u);
            nc_hist_add_warp_agg(hist, reg_ord[g * 2u + 0u] >> 21u, base < gt);
            nc_hist_add_warp_agg(hist, reg_ord[g * 2u + 1u] >> 21u, base + 1u < gt);
        }
    }
    __syncthreads();
    select_bin(2048u, 21u);

    if (!s_done) {
        for (u32 i = tid; i < 2048u; i += 512u) hist[i] = 0u;
        __syncthreads();
        const u32 pfx = s_prefix;
        constexpr u32 M1 = ~((1u << 21u) - 1u);
        #pragma unroll
        for (u32 g = 0u; g < N_VEC2; ++g) {
            if (g < n_vec) {
                const u32 base = g * VSTR + (tid << 1u);
                const u32 o0 = reg_ord[g * 2u + 0u], o1 = reg_ord[g * 2u + 1u];
                if (base < gt && (o0 & M1) == pfx) atomicAdd(&hist[(o0 >> 10u) & 0x7FFu], 1u);
                if (base + 1u < gt && (o1 & M1) == pfx) atomicAdd(&hist[(o1 >> 10u) & 0x7FFu], 1u);
            }
        }
        __syncthreads();
        select_bin(2048u, 10u);
    }
    if (!s_done) {
        for (u32 i = tid; i < 1024u; i += 512u) hist[i] = 0u;
        __syncthreads();
        const u32 pfx = s_prefix;
        constexpr u32 M2 = ~((1u << 10u) - 1u);
        #pragma unroll
        for (u32 g = 0u; g < N_VEC2; ++g) {
            if (g < n_vec) {
                const u32 base = g * VSTR + (tid << 1u);
                const u32 o0 = reg_ord[g * 2u + 0u], o1 = reg_ord[g * 2u + 1u];
                if (base < gt && (o0 & M2) == pfx) atomicAdd(&hist[o0 & 0x3FFu], 1u);
                if (base + 1u < gt && (o1 & M2) == pfx) atomicAdd(&hist[o1 & 0x3FFu], 1u);
            }
        }
        __syncthreads();
        select_bin(1024u, 0u);
    }

    const u32 thresh = s_prefix;
    const u32 lmlt = (1u << lane) - 1u;
    if (tid == 0u) write_cnt = 0u;
    __syncthreads();
    auto emit_pass = [&](int pass) {
        #pragma unroll
        for (u32 g = 0u; g < N_VEC2; ++g) {
            if (g < n_vec) {
                const u32 base = g * VSTR + (tid << 1u);
                #pragma unroll
                for (u32 c = 0u; c < 2u; ++c) {
                    const u32 o = reg_ord[g * 2u + c];
                    const bool ok = (base + c < gt) &&
                        (pass == 2 ? (o >= thresh) : (pass == 0 ? (o > thresh) : (o == thresh)));
                    const u32 mask = __ballot_sync(0xFFFFFFFFu, ok);
                    if (mask != 0u) {
                        u32 wb = 0u;
                        if (lane == 0u) wb = atomicAdd(&write_cnt, u32(__popc(mask)));
                        wb = __shfl_sync(0xFFFFFFFFu, wb, 0);
                        if (ok) {
                            const u32 pos = wb + u32(__popc(mask & lmlt));
                            if (pos < args.topk) dst[pos] = int32_t(rc[base + c].key);
                        }
                    }
                }
            }
        }
    };
    if (s_done) { emit_pass(2); return; }
    emit_pass(0);
    __syncthreads();
    if (write_cnt >= args.topk) return;
    emit_pass(1);
}

// Stage C2: Zero-host-sync exact repair scorer (early exits when *repair_cnt == 0).
// Grid: (sm_count, fast_limit, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_dsa_pf_repair_score(
    nc_args_dsa_pf args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ idx_k_cache,
    const int32_t* __restrict__ repair_ids,
    const u32* __restrict__ repair_cnt,
    float* __restrict__ score_scratch
) {
    const u32 rcnt = *repair_cnt;
    const u32 ri = blockIdx.y;
    if (ri >= rcnt) return;

    const u32 q = u32(repair_ids[ri]);
    const u32 valid_len = args.start_pos + q + 1u;
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps_per_blk = blockDim.x >> 5u;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    for (u32 i = threadIdx.x; i < 4u * 128u; i += blockDim.x) {
        const u8 qv = q_fp8[(u64(q) * 4ULL + u64(i >> 7u)) * 128ULL + u64(i & 127u)];
        s_q[i >> 7u][i & 127u] = nc_e4m3_to_f32(qv);
    }
    if (threadIdx.x < 4u) s_w[threadIdx.x] = weights[u64(q) * 4ULL + u64(threadIdx.x)];
    __syncthreads();

    const u32 stride_j = gridDim.x * warps_per_blk;
    float* dst = score_scratch + u64(ri) * u64(args.stride);
    for (u32 j = blockIdx.x * warps_per_blk + warp; j < valid_len; j += stride_j) {
        const u8* k_row = idx_k_cache + u64(j) * 132ULL;
        const u32 k_pack = *reinterpret_cast<const u32*>(k_row + lane * 4u);
        const float k0 = nc_e4m3_to_f32(u8(k_pack & 0xFFu));
        const float k1 = nc_e4m3_to_f32(u8((k_pack >> 8u) & 0xFFu));
        const float k2 = nc_e4m3_to_f32(u8((k_pack >> 16u) & 0xFFu));
        const float k3 = nc_e4m3_to_f32(u8((k_pack >> 24u) & 0xFFu));
        float total = 0.0f;
        #pragma unroll
        for (u32 h = 0u; h < 4u; ++h) {
            const u32 d = lane * 4u;
            float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1u], k1, fmaf(s_q[h][d + 2u], k2, s_q[h][d + 3u] * k3)));
            dot = nc_warp_sum_all(dot);
            if (lane == 0u) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (lane == 0u) dst[j] = total * (*reinterpret_cast<const float*>(k_row + 128u));
    }
}

extern "C" __global__ void kernel_nemochonk_dsa_pf_repair_select(
    nc_args_dsa_pf args,
    const float* __restrict__ score_scratch,
    const int32_t* __restrict__ repair_ids,
    const u32* __restrict__ repair_cnt,
    int32_t* __restrict__ topk_indices
) {
    const u32 rcnt = *repair_cnt;
    const u32 ri = blockIdx.x;
    if (ri >= rcnt) return;

    const u32 q = u32(repair_ids[ri]);
    const u32 valid_len = args.start_pos + q + 1u;
    const float* row = score_scratch + u64(ri) * u64(args.stride);
    int32_t* dst = topk_indices + u64(q) * u64(args.topk);

    __shared__ u32 hist[256];
    __shared__ u32 prefix_bits, remaining_k, write_cnt;
    if (threadIdx.x == 0u) { prefix_bits = 0u; remaining_k = args.topk; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256u) hist[threadIdx.x] = 0u;
        __syncthreads();
        const u32 pfx = prefix_bits;
        const u32 pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        const u32 vl_round = (valid_len + 31u) & ~31u;
        for (u32 j = threadIdx.x; j < vl_round; j += blockDim.x) {
            const bool in_b = (j < valid_len);
            const u32 ord = in_b ? nc_float_to_ord(row[j]) : 0u;
            nc_hist_add_warp_agg(hist, (ord >> shift) & 0xFFu, in_b && ((ord & pfx_mask) == pfx));
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            u32 rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 c = hist[b];
                if (c >= rem) { chosen = u32(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    const u32 thresh = prefix_bits;
    if (threadIdx.x == 0u) write_cnt = 0u;
    __syncthreads();
    for (u32 j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (nc_float_to_ord(row[j]) > thresh) {
            const u32 pos = atomicAdd(&write_cnt, 1u);
            if (pos < args.topk) dst[pos] = int32_t(j);
        }
    }
    __syncthreads();
    for (u32 j = threadIdx.x; j < valid_len; j += blockDim.x) {
        if (nc_float_to_ord(row[j]) == thresh) {
            const u32 pos = atomicAdd(&write_cnt, 1u);
            if (pos < args.topk) dst[pos] = int32_t(j);
        }
    }
}

extern "C" __global__ void kernel_nemochonk_dsa_pf_repair_overflow(
    nc_args_dsa_pf args,
    const u8* __restrict__ q_fp8,
    const float* __restrict__ weights,
    const u8* __restrict__ idx_k_cache,
    const int32_t* __restrict__ repair_ids,
    const u32* __restrict__ repair_cnt,
    int32_t* __restrict__ topk_indices
) {
    const u32 rcnt = *repair_cnt;
    const u32 ri = args.s_total + blockIdx.x; // s_total carries fast_limit
    if (ri >= rcnt) return;

    const u32 q = u32(repair_ids[ri]);
    const u32 valid_len = args.start_pos + q + 1u;
    int32_t* dst = topk_indices + u64(q) * u64(args.topk);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps_per_blk = blockDim.x >> 5u;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    __shared__ u32 hist[256];
    __shared__ u32 prefix_bits, remaining_k, write_cnt;

    for (u32 i = threadIdx.x; i < 4u * 128u; i += blockDim.x) {
        const u8 qv = q_fp8[(u64(q) * 4ULL + u64(i >> 7u)) * 128ULL + u64(i & 127u)];
        s_q[i >> 7u][i & 127u] = nc_e4m3_to_f32(qv);
    }
    if (threadIdx.x < 4u) s_w[threadIdx.x] = weights[u64(q) * 4ULL + u64(threadIdx.x)];
    if (threadIdx.x == 0u) { prefix_bits = 0u; remaining_k = args.topk; }
    __syncthreads();

    auto score_key = [&](u32 j) -> float {
        const u8* k_row = idx_k_cache + u64(j) * 132ULL;
        const u32 k_pack = *reinterpret_cast<const u32*>(k_row + lane * 4u);
        const float k0 = nc_e4m3_to_f32(u8(k_pack & 0xFFu));
        const float k1 = nc_e4m3_to_f32(u8((k_pack >> 8u) & 0xFFu));
        const float k2 = nc_e4m3_to_f32(u8((k_pack >> 16u) & 0xFFu));
        const float k3 = nc_e4m3_to_f32(u8((k_pack >> 24u) & 0xFFu));
        float total = 0.0f;
        #pragma unroll
        for (u32 h = 0u; h < 4u; ++h) {
            const u32 d = lane * 4u;
            float dot = fmaf(s_q[h][d], k0, fmaf(s_q[h][d + 1u], k1, fmaf(s_q[h][d + 2u], k2, s_q[h][d + 3u] * k3)));
            dot = nc_warp_sum_all(dot);
            if (lane == 0u) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        return total * (*reinterpret_cast<const float*>(k_row + 128u));
    };

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256u) hist[threadIdx.x] = 0u;
        __syncthreads();
        const u32 pfx = prefix_bits;
        const u32 pfx_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        for (u32 j = warp; j < valid_len; j += warps_per_blk) {
            const float sc = score_key(j);
            if (lane == 0u) {
                const u32 ord = nc_float_to_ord(sc);
                if ((ord & pfx_mask) == pfx) atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            u32 rem = remaining_k, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const u32 c = hist[b];
                if (c >= rem) { chosen = u32(b); break; }
                rem -= c;
            }
            prefix_bits = pfx | (chosen << shift);
            remaining_k = rem;
        }
        __syncthreads();
    }

    const u32 thresh = prefix_bits;
    if (threadIdx.x == 0u) write_cnt = 0u;
    __syncthreads();
    for (u32 j = warp; j < valid_len; j += warps_per_blk) {
        const float sc = score_key(j);
        if (lane == 0u && nc_float_to_ord(sc) > thresh) {
            const u32 pos = atomicAdd(&write_cnt, 1u);
            if (pos < args.topk) dst[pos] = int32_t(j);
        }
    }
    __syncthreads();
    for (u32 j = warp; j < valid_len; j += warps_per_blk) {
        const float sc = score_key(j);
        if (lane == 0u && nc_float_to_ord(sc) == thresh) {
            const u32 pos = atomicAdd(&write_cnt, 1u);
            if (pos < args.topk) dst[pos] = int32_t(j);
        }
    }
}


// ============================================================================
// Phase 4: High-Throughput Batched Decode Overhaul
//   4A: Split MoE Decode (2-bit W1 scales + dedup tile planner + 2-neuron/warp W1
//       with paired-row FP4 decode & L2 prefetch + lean128 cp.async W2 directly on w2_col)
//   4B: Lossless 12-bit BF16 SoA (Bf16P12) + fused dual gate+down_proj & up_proj
//   4C: Stage B SbTileK128 lane-native s_W-free MXFP8 TC (b16 + b32) + non-Sb b32
// ============================================================================

__device__ __forceinline__ uint4 nc_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void nc_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void nc_cp_async_ca_16_l2_128(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const u32 sa = static_cast<u32>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_ptr) : "memory");
#else
    (void)smem_ptr; (void)gmem_ptr;
#endif
}

// ============================================================================
// Phase 4A: Split MoE Decode on CompactedExpertBank (dead_neurons == 0, eh=4096, ld=768)
// ============================================================================

typedef struct {
    u32   rows;
    u32   top_k;
    u32   n_experts;
    u32   hidden_dim;
    u32   latent_dim;
    u32   split_k;
    u32   max_tiles;
    float clamp_scale;
} nc_args_moe_split_dec;

// Pack s1_compact [total_rows, 24] UE8M0 -> w1_sc2_u64 [total_rows]:
//   bits [7:0]   = min scale base
//   bits [55:8]  = 24 x 2-bit deltas (0..3)
//   bit  63      = 1 iff (max - min > 3), signalling lossless fallback to s1_compact.
// Grid: (total_rows.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void kernel_nemochonk_moe_pack_w1_sc2(
    u32 total_rows,
    const u8* __restrict__ s1_compact,
    u64* __restrict__ w1_sc2_u64
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_rows) return;
    const u8* sp = s1_compact + u64(r) * 24ULL;
    u32 mn = 255u, mx = 0u;
    u8 s[24];
    #pragma unroll
    for (u32 b = 0u; b < 24u; ++b) {
        const u8 v = sp[b];
        s[b] = v;
        if (u32(v) < mn) mn = u32(v);
        if (u32(v) > mx) mx = u32(v);
    }
    if (mx - mn > 3u) {
        w1_sc2_u64[r] = (1ULL << 63u);
        return;
    }
    u64 pk = u64(mn & 0xFFu);
    #pragma unroll
    for (u32 b = 0u; b < 24u; ++b) {
        pk |= u64((u32(s[b]) - mn) & 3u) << (8u + 2u * b);
    }
    w1_sc2_u64[r] = pk;
}

// Single-CTA 512-thread parallel dedup planner emitting:
//   - Unique expert runs (uniq_ids, uniq_offs, uniq_cnts, d_num_uniq) for W1
//   - 4-token dedup tiles (tile_ids, tile_offs, tile_cnts, d_num_tiles) for W2
//   - Sorted gather_tok / gather_wt
//   - Zeroes moe_latent_out [rows, latent_dim] inline (saves a separate memset launch).
// Uses a 2-level 16-warp parallel prefix sum over up to 512 experts (~4 us vs ~34 us serial).
// Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void __launch_bounds__(512) kernel_nemochonk_moe_plan_dedup_tiles(
    nc_args_moe_split_dec args,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ d_num_uniq,
    int32_t* __restrict__ uniq_ids,
    int32_t* __restrict__ uniq_offs,
    int32_t* __restrict__ uniq_cnts,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ tile_ids,
    int32_t* __restrict__ tile_offs,
    int32_t* __restrict__ tile_cnts,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    float* __restrict__ out_accum_f32
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 total_slots = args.rows * args.top_k;
    const u32 ne = args.n_experts;

    // 1. Zero out_accum_f32 [rows, latent_dim] using vectorized float4 stores across 512 threads.
    const u32 out_f4 = (args.rows * args.latent_dim) >> 2u;
    float4* out4 = reinterpret_cast<float4*>(out_accum_f32);
    for (u32 i = tid; i < out_f4; i += 512u) {
        out4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    __shared__ u32 s_cnt[512];
    __shared__ u32 s_cur[512];
    __shared__ u32 s_wr[16];
    __shared__ u32 s_wu[16];
    __shared__ u32 s_wt[16];

    s_cnt[tid] = 0u;
    __syncthreads();

    for (u32 i = tid; i < total_slots; i += 512u) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && u32(e) < ne) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    // 2. Two-level 16-warp parallel inclusive prefix sum over (run_cnt, has_uniq, tile_cnt).
    const u32 c = (tid < ne) ? s_cnt[tid] : 0u;
    const u32 uf = (c > 0u) ? 1u : 0u;
    const u32 tf = (c + 3u) >> 2u;
    u32 r_inc = c, u_inc = uf, t_inc = tf;
    #pragma unroll
    for (u32 o = 1u; o < 32u; o <<= 1u) {
        const u32 rn = __shfl_up_sync(0xFFFFFFFFu, r_inc, o);
        const u32 un = __shfl_up_sync(0xFFFFFFFFu, u_inc, o);
        const u32 tn = __shfl_up_sync(0xFFFFFFFFu, t_inc, o);
        if (lane >= o) { r_inc += rn; u_inc += un; t_inc += tn; }
    }
    if (lane == 31u) {
        s_wr[warp] = r_inc;
        s_wu[warp] = u_inc;
        s_wt[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0u) {
        u32 wr = (lane < 16u) ? s_wr[lane] : 0u;
        u32 wu = (lane < 16u) ? s_wu[lane] : 0u;
        u32 wt = (lane < 16u) ? s_wt[lane] : 0u;
        #pragma unroll
        for (u32 o = 1u; o < 16u; o <<= 1u) {
            const u32 rn = __shfl_up_sync(0xFFFFFFFFu, wr, o);
            const u32 un = __shfl_up_sync(0xFFFFFFFFu, wu, o);
            const u32 tn = __shfl_up_sync(0xFFFFFFFFu, wt, o);
            if (lane >= o) { wr += rn; wu += un; wt += tn; }
        }
        if (lane < 16u) {
            s_wr[lane] = wr;
            s_wu[lane] = wu;
            s_wt[lane] = wt;
        }
    }
    __syncthreads();

    if (tid < ne) {
        const u32 r_base = (warp > 0u) ? s_wr[warp - 1u] : 0u;
        const u32 u_base = (warp > 0u) ? s_wu[warp - 1u] : 0u;
        const u32 t_base = (warp > 0u) ? s_wt[warp - 1u] : 0u;
        const u32 run_off = r_base + (r_inc - c);
        const u32 u_pos   = u_base + (u_inc - uf);
        const u32 t_pos   = t_base + (t_inc - tf);
        s_cur[tid] = run_off;
        if (c > 0u) {
            uniq_ids[u_pos]  = int32_t(tid);
            uniq_offs[u_pos] = int32_t(run_off);
            uniq_cnts[u_pos] = int32_t(c);
            for (u32 b = 0u, ti = 0u; b < c; b += 4u, ++ti) {
                const u32 dst_t = t_pos + ti;
                if (dst_t < args.max_tiles) {
                    const u32 tc = (c - b < 4u) ? (c - b) : 4u;
                    tile_ids[dst_t]  = int32_t(tid);
                    tile_offs[dst_t] = int32_t(run_off + b);
                    tile_cnts[dst_t] = int32_t(tc);
                }
            }
        }
        if (tid == ne - 1u) {
            const u32 tot_t = t_base + t_inc;
            *d_num_uniq  = int32_t(u_base + u_inc);
            *d_num_tiles = int32_t((tot_t < args.max_tiles) ? tot_t : args.max_tiles);
        }
    }
    __syncthreads();

    for (u32 i = tid; i < total_slots; i += 512u) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && u32(e) < ne) {
            const u32 pos = atomicAdd(&s_cur[e], 1u);
            gather_tok[pos] = int32_t(i / args.top_k);
            gather_wt[pos]  = topk_weights[i];
        }
    }
}

// Pack s2_blk [E, num_bk, latent_dim] -> w2_sc4_pk [E, num_stripes, num_bk, 128] + w2_sc4_meta [E, num_stripes, num_bk].
// Grid: (num_experts * (latent_dim / 256) * num_bk, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_moe_pack_w2_sc4(
    u32 num_experts, u32 num_bk, u32 latent_dim,
    const u8* __restrict__ s2_blk,
    u8* __restrict__ w2_sc4_pk,
    u32* __restrict__ w2_sc4_meta
) {
    const u32 num_stripes = latent_dim >> 8u;
    const u32 total_blks = num_experts * num_stripes * num_bk;
    const u32 gid = blockIdx.x;
    if (gid >= total_blks) return;

    const u32 bk = gid % num_bk;
    const u32 tmp = gid / num_bk;
    const u32 stripe = tmp % num_stripes;
    const u32 eid = tmp / num_stripes;
    const u32 tid = threadIdx.x; // 0..127

    const u8* sp = s2_blk + (u64(eid) * u64(num_bk) + u64(bk)) * u64(latent_dim) + u64(stripe << 8u);
    const u32 s0 = sp[tid * 2u];
    const u32 s1 = sp[tid * 2u + 1u];

    u32 mn = min(s0, s1);
    u32 mx = max(s0, s1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    __shared__ u32 s_mn[4], s_mx[4];
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    if (lane == 0u) { s_mn[warp] = mn; s_mx[warp] = mx; }
    __syncthreads();
    if (tid == 0u) {
        u32 gmn = min(min(s_mn[0], s_mn[1]), min(s_mn[2], s_mn[3]));
        u32 gmx = max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3]));
        s_mn[0] = gmn;
        s_mx[0] = gmx;
        w2_sc4_meta[gid] = (gmx - gmn <= 15u) ? gmn : 0x80000000u;
    }
    __syncthreads();
    if (s_mx[0] - s_mn[0] <= 15u) {
        const u32 base = s_mn[0];
        w2_sc4_pk[u64(gid) * 128ULL + u64(tid)] = u8(((s0 - base) & 0xFu) | (((s1 - base) & 0xFu) << 4u));
    }
}

__device__ __forceinline__ float nc_dot_w4_nano768(u32 w8, const uint4& x8, float acc) {
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(nc_e2m1x2_to_h2((w8 >> (i * 8)) & 0xFFu));
        const float2 xf = __bfloat1622float2(xb[i]);
        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
    }
    return acc;
}

__device__ __forceinline__ void nc_dot_w4_nano768_pair(
    u32 w8, const uint4& x0, const uint4& x1, float& s0, float& s1
) {
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(nc_e2m1x2_to_h2((w8 >> (i * 8)) & 0xFFu));
        const float2 f0 = __bfloat1622float2(xb0[i]);
        const float2 f1 = __bfloat1622float2(xb1[i]);
        s0 = fmaf(wf.x, f0.x, fmaf(wf.y, f0.y, s0));
        s1 = fmaf(wf.x, f1.x, fmaf(wf.y, f1.y, s1));
    }
}

// 2-neuron/warp Nano-768 MXFP4 W1 with paired-row FP4 decode, L2 prefetch, and 2-bit scales.
// Reads FP32 x_latent [rows, 768] -> stages BF16 s_x[4][768] -> writes BF16 inter_out + act_mask_u8.
// Grid: (256, gy, 1) where gy = min(24, total_slots), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4) kernel_nemochonk_moe_w1_n768_2np(
    nc_args_moe_split_dec args,
    const float* __restrict__ x_latent_f32,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_ids,
    const int32_t* __restrict__ uniq_offs,
    const int32_t* __restrict__ uniq_cnts,
    const int32_t* __restrict__ gather_tok,
    const u8* __restrict__ w1_data,
    const u8* __restrict__ s1_compact,
    const u64* __restrict__ w1_sc2_u64,
    __nv_bfloat16* __restrict__ inter_out,
    u8* __restrict__ act_mask_u8
) {
    constexpr int L = 768, NBK = 24, VPR = 96, H = 4096, MC = 4, NPW = 2, NPC = 16;
    const int nu = *d_num_uniq;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = int(blockIdx.x) * NPC + warp * NPW;
    const float clamp_scale = args.clamp_scale;
    const float inv_clamp_scale = 1.0f / clamp_scale;

    __align__(16) __shared__ __nv_bfloat16 s_x[MC * L];
    __shared__ u8 s_nz[MC][NPC];
    uint4* sx = reinterpret_cast<uint4*>(s_x);

    for (int ui = int(blockIdx.y); ui < nu; ui += int(gridDim.y)) {
        const int eid = uniq_ids[ui];
        const int off = uniq_offs[ui];
        const int cnt = uniq_cnts[ui];

        uint4 wv[NPW];
        float sc[NPW];
        #pragma unroll
        for (int p = 0; p < NPW; ++p) { wv[p] = make_uint4(0u, 0u, 0u, 0u); sc[p] = 0.0f; }
        if (lane < NBK) {
            #pragma unroll
            for (int p = 0; p < NPW; ++p) {
                const u64 r = u64(eid) * u64(H) + u64(n_base + p);
                wv[p] = nc_ld_cs_u4(reinterpret_cast<const uint4*>(w1_data + r * (L >> 1)) + lane);
                const uint2 pk = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w1_sc2_u64 + r));
                if ((pk.y & 0x80000000u) != 0u) {
                    sc[p] = nc_ue8m0_to_f32(nc_ld_cs_u8(s1_compact + r * u64(NBK) + u64(lane)));
                } else {
                    const u32 base = pk.x & 0xFFu;
                    const u32 delta = (lane < 12)
                        ? ((pk.x >> (8 + 2 * lane)) & 3u)
                        : ((pk.y >> (2 * (lane - 12))) & 3u);
                    sc[p] = nc_ue8m0_to_f32(base + delta);
                }
            }
        }
        const int un = ui + int(gridDim.y);
        if (un < nu) {
            const u64 nr = u64(uniq_ids[un]) * u64(H) + u64(n_base);
            if (lane == 0 || lane == 8 || lane == 16) {
                #pragma unroll
                for (int p = 0; p < NPW; ++p) nc_prefetch_l2(w1_data + (nr + u64(p)) * (L >> 1) + u64(lane * 16));
            } else if (lane == 24) {
                #pragma unroll
                for (int p = 0; p < NPW; ++p) nc_prefetch_l2(w1_sc2_u64 + nr + u64(p));
            }
        }

        for (int mb = 0; mb < cnt; mb += MC) {
            const int mt = (cnt - mb < MC) ? (cnt - mb) : MC;
            for (int v = tid; v < mt * VPR; v += 256) {
                const int m = v / VPR;
                const int kv = v - m * VPR;
                const float4* xp = reinterpret_cast<const float4*>(
                    x_latent_f32 + u64(gather_tok[off + mb + m]) * u64(L) + u64(kv * 8));
                const float4 f0 = nc_ld_ca_f4(xp);
                const float4 f1 = nc_ld_ca_f4(xp + 1);
                sx[m * VPR + kv] = make_uint4(
                    nc_f2_to_bf162_u32(f0.x, f0.y), nc_f2_to_bf162_u32(f0.z, f0.w),
                    nc_f2_to_bf162_u32(f1.x, f1.y), nc_f2_to_bf162_u32(f1.z, f1.w));
            }
            __syncthreads();

            int m = 0;
            for (; m + 1 < mt; m += 2) {
                float a0[NPW] = {0.0f, 0.0f};
                float a1[NPW] = {0.0f, 0.0f};
                if (lane < NBK) {
                    const int k0 = m * VPR + lane * 4;
                    const int k1 = (m + 1) * VPR + lane * 4;
                    const uint4 x00 = sx[k0 + 0], x01 = sx[k0 + 1], x02 = sx[k0 + 2], x03 = sx[k0 + 3];
                    const uint4 x10 = sx[k1 + 0], x11 = sx[k1 + 1], x12 = sx[k1 + 2], x13 = sx[k1 + 3];
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) {
                        float s0 = 0.0f, s1 = 0.0f;
                        nc_dot_w4_nano768_pair(wv[p].x, x00, x10, s0, s1);
                        nc_dot_w4_nano768_pair(wv[p].y, x01, x11, s0, s1);
                        nc_dot_w4_nano768_pair(wv[p].z, x02, x12, s0, s1);
                        nc_dot_w4_nano768_pair(wv[p].w, x03, x13, s0, s1);
                        a0[p] = s0 * sc[p];
                        a1[p] = s1 * sc[p];
                    }
                }
                #pragma unroll
                for (int p = 0; p < NPW; ++p) {
                    const float sm0 = nc_warp_sum_all(a0[p]);
                    const float sm1 = nc_warp_sum_all(a1[p]);
                    if (lane == 0) {
                        const float r0 = fmaxf(0.0f, clamp_scale * tanhf(sm0 * inv_clamp_scale));
                        const float r1 = fmaxf(0.0f, clamp_scale * tanhf(sm1 * inv_clamp_scale));
                        const __nv_bfloat16 o0 = __float2bfloat16(r0 * r0);
                        const __nv_bfloat16 o1 = __float2bfloat16(r1 * r1);
                        inter_out[u64(off + mb + m    ) * u64(H) + u64(n_base + p)] = o0;
                        inter_out[u64(off + mb + m + 1) * u64(H) + u64(n_base + p)] = o1;
                        s_nz[m    ][warp * NPW + p] = ((__bfloat16_as_ushort(o0) & 0x7FFFu) != 0u) ? 1u : 0u;
                        s_nz[m + 1][warp * NPW + p] = ((__bfloat16_as_ushort(o1) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
            if (m < mt) {
                float a[NPW] = {0.0f, 0.0f};
                if (lane < NBK) {
                    const int k = m * VPR + lane * 4;
                    const uint4 x0 = sx[k + 0], x1 = sx[k + 1], x2 = sx[k + 2], x3 = sx[k + 3];
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) {
                        float s0 = 0.0f;
                        s0 = nc_dot_w4_nano768(wv[p].x, x0, s0);
                        s0 = nc_dot_w4_nano768(wv[p].y, x1, s0);
                        s0 = nc_dot_w4_nano768(wv[p].z, x2, s0);
                        s0 = nc_dot_w4_nano768(wv[p].w, x3, s0);
                        a[p] = s0 * sc[p];
                    }
                }
                #pragma unroll
                for (int p = 0; p < NPW; ++p) {
                    const float sm = nc_warp_sum_all(a[p]);
                    if (lane == 0) {
                        const float r = fmaxf(0.0f, clamp_scale * tanhf(sm * inv_clamp_scale));
                        const __nv_bfloat16 o = __float2bfloat16(r * r);
                        inter_out[u64(off + mb + m) * u64(H) + u64(n_base + p)] = o;
                        s_nz[m][warp * NPW + p] = ((__bfloat16_as_ushort(o) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
            __syncthreads();
            if (tid < mt) {
                #pragma unroll
                for (int p = 0; p < NPW; ++p) {
                    u8 bb = 0u;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) bb |= u8(s_nz[tid][p * 8 + w] << w);
                    act_mask_u8[u64(off + mb + tid) * u64(H >> 3) + u64(int(blockIdx.x) * NPW + p)] = bb;
                }
            }
            if (mb + MC < cnt) __syncthreads();
        }
        if (un < nu) __syncthreads();
    }
}

template <int KU, bool USE_SC4>
__device__ __forceinline__ void nc_w2_lean128_step(
    int rc, int r0, int cnt,
    const u16* s_q,
    const u8 (*s_sc)[256],
    const u8 (*s_sc4)[128],
    const u32* s_sc4_meta,
    const u8* s2_exp_stripe,
    int bk_start, u32 latent_dim,
    const u8 (*s_code_cur)[128],
    const __nv_bfloat16 (*s_x_full)[512],
    int tid, int n_lo, int n_hi,
    int& cur_bk, float& sc_lo, float& sc_hi,
    float acc_lo[4], float acc_hi[4]
) {
    for (int rr = 0; rr < rc; ++rr) {
        const u16 qv = s_q[r0 + rr];
        const int bkl = int(qv >> 5u);
        if (bkl != cur_bk) {
            cur_bk = bkl;
            if (USE_SC4) {
                const u32 mb = s_sc4_meta[bkl];
                if ((mb & 0x80000000u) == 0u) {
                    const u8 pk = s_sc4[bkl][tid];
                    sc_lo = nc_ue8m0_to_f32(mb + u32(pk & 0xFu));
                    sc_hi = nc_ue8m0_to_f32(mb + u32(pk >> 4u));
                } else {
                    const u8* sp = s2_exp_stripe + u64(bk_start + bkl) * u64(latent_dim);
                    sc_lo = nc_ue8m0_to_f32(__ldg(sp + n_lo));
                    sc_hi = nc_ue8m0_to_f32(__ldg(sp + n_hi));
                }
            } else {
                sc_lo = nc_ue8m0_to_f32(s_sc[bkl][n_lo]);
                sc_hi = nc_ue8m0_to_f32(s_sc[bkl][n_hi]);
            }
        }
        const float2 wf = __half22float2(nc_e2m1x2_to_h2(s_code_cur[rr][tid]));
        const float wlo = wf.x * sc_lo;
        const float whi = wf.y * sc_hi;
        #pragma unroll
        for (int m = 0; m < KU; ++m) {
            if (m < cnt) {
                const float xv = __bfloat162float(s_x_full[m][qv]);
                acc_lo[m] = fmaf(wlo, xv, acc_lo[m]);
                acc_hi[m] = fmaf(whi, xv, acc_hi[m]);
            }
        }
    }
}

template <bool USE_SC4>
__device__ __forceinline__ void nc_moe_w2_lean128_impl(
    nc_args_moe_split_dec args,
    const __nv_bfloat16* __restrict__ inter_in,
    const u32* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_offs,
    const int32_t* __restrict__ tile_cnts,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ w2_sc4_pk,
    const u32* __restrict__ w2_sc4_meta,
    float* __restrict__ out_accum_f32
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int M_CAP = 4;
    constexpr int STAGE_ROWS = 16;
    constexpr int MAX_BK_SPAN = 16; // 128 / 8 = 16 blocks = 512 neurons per split

    const int ui = int(blockIdx.y);
    if (ui >= *d_num_tiles) return;
    const int expert_id = tile_ids[ui];
    const int off       = tile_offs[ui];
    const int cnt       = tile_cnts[ui];
    if (cnt <= 0) return;

    const int num_stripes = int(args.latent_dim >> 8u); // 3
    const int sp          = int(blockIdx.x) / num_stripes;
    const int n_stripe    = int(blockIdx.x) - sp * num_stripes;
    const int tid         = int(threadIdx.x); // 0..127
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int n_lo        = tid * 2;
    const int n_hi        = n_lo + 1;
    const int n_abs_lo    = (n_stripe << 8) + n_lo;
    const int n_abs_hi    = n_abs_lo + 1;
    if (n_abs_lo >= int(args.latent_dim)) return;

    const int num_bk   = int(args.hidden_dim >> 5u); // 128
    const int bk_start = (sp * num_bk) / int(args.split_k);
    const int bk_end   = ((sp + 1) * num_bk) / int(args.split_k);
    const int bk_span  = bk_end - bk_start;

    __shared__ u32 s_msk[MAX_BK_SPAN];
    __shared__ u16 s_base[MAX_BK_SPAN];
    __shared__ u16 s_q[MAX_BK_SPAN * 32];
    __shared__ int s_nrows;
    __shared__ int s_tok[M_CAP];
    __shared__ float s_wt[M_CAP];
    __shared__ u32 s_sc4_meta[MAX_BK_SPAN];
    __align__(16) __shared__ union {
        u8 raw[MAX_BK_SPAN][256];
        u8 sc4[MAX_BK_SPAN][128];
    } s_sc_u;
    __align__(16) __shared__ u8 s_code[2][STAGE_ROWS][128];
    __align__(16) __shared__ __nv_bfloat16 s_x_full[M_CAP][MAX_BK_SPAN * 32];

    if (tid < cnt && tid < M_CAP) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }

    const u8* s2_exp_stripe = s2_blk + u64(expert_id) * u64(num_bk) * u64(args.latent_dim) + u64(n_stripe << 8);
    if (USE_SC4) {
        const u64 blk_base = (u64(expert_id) * u64(num_stripes) + u64(n_stripe)) * u64(num_bk) + u64(bk_start);
        if (tid < bk_span) {
            s_sc4_meta[tid] = __ldg(w2_sc4_meta + blk_base + u64(tid));
        }
        const u8* pk_base = w2_sc4_pk + blk_base * 128ULL;
        const int tot_sc16 = bk_span * 8;
        for (int i = tid; i < tot_sc16; i += 128) {
            const int bkl = i >> 3;
            const int c16 = i & 7;
            nc_cp_async_ca_16_l2_128(&s_sc_u.sc4[bkl][c16 << 4], pk_base + u64(bkl) * 128ULL + u64(c16 << 4));
        }
    } else {
        const int tot_sc16 = bk_span * 16;
        for (int i = tid; i < tot_sc16; i += 128) {
            const int bkl = i >> 4;
            const int c16 = i & 15;
            nc_cp_async_ca_16_l2_128(
                &s_sc_u.raw[bkl][c16 << 4],
                s2_exp_stripe + u64(bk_start + bkl) * u64(args.latent_dim) + u64(c16 << 4));
        }
    }
    nc_cp_async_commit();

    if (warp == 0) {
        u32 msk = 0u;
        if (lane < bk_span) {
            const int bk = bk_start + lane;
            for (int m = 0; m < cnt; ++m) {
                msk |= __ldg(act_mask + u64(off + m) * u64(num_bk) + u64(bk));
            }
            s_msk[lane] = msk;
        }
        const int pc = __popc(msk);
        int inc = pc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, inc, o);
            if (lane >= o) inc += n;
        }
        if (lane < bk_span) s_base[lane] = u16(inc - pc);
        if (lane == bk_span - 1) s_nrows = inc;
    }
    __syncthreads();
    const int nrows = s_nrows;
    if (nrows == 0) {
        nc_cp_async_wait<0>();
        return;
    }

    const int n_u4 = cnt * (bk_span << 2);
    for (int i = tid; i < n_u4; i += 128) {
        const int m = i / (bk_span << 2);
        const int c = i - m * (bk_span << 2);
        *reinterpret_cast<uint4*>(&s_x_full[m][c * 8]) =
            nc_ld_ca_u4(reinterpret_cast<const uint4*>(
                inter_in + u64(off + m) * u64(args.hidden_dim) + u64(bk_start << 5)) + c);
    }

    for (int bkl = warp; bkl < bk_span; bkl += 4) {
        const u32 msk = s_msk[bkl];
        if (msk != 0u) {
            const u32 bit = 1u << lane;
            if ((msk & bit) != 0u) {
                s_q[int(s_base[bkl]) + __popc(msk & (bit - 1u))] = u16((bkl << 5) | lane);
            }
        }
    }
    __syncthreads();

    const u8* w2_exp = w2_col + u64(expert_id) * u64(args.hidden_dim) * u64(args.latent_dim >> 1u) + u64(n_stripe << 7);
    const u64 w2_row_stride = u64(args.latent_dim >> 1u);
    const int n_st = (nrows + STAGE_ROWS - 1) / STAGE_ROWS;

    auto iss = [&](int st, int si) {
        const int r0 = si * STAGE_ROWS;
        const int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;
        const int n_vec = rc * 8;
        for (int idx = tid; idx < n_vec; idx += 128) {
            const int rr = idx >> 3;
            const int c16 = idx & 7;
            const u32 k_abs = u32((bk_start << 5) + int(s_q[r0 + rr]));
            nc_cp_async_ca_16_l2_128(
                &s_code[st][rr][c16 << 4],
                w2_exp + u64(k_abs) * w2_row_stride + u64(c16 << 4));
        }
        nc_cp_async_commit();
    };
    iss(0, 0);
    if (n_st > 1) iss(1, 1);

    float acc_lo[M_CAP] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_hi[M_CAP] = {0.0f, 0.0f, 0.0f, 0.0f};

    int cur_bk = -1;
    float sc_lo = 0.0f, sc_hi = 0.0f;
    for (int si = 0; si < n_st; ++si) {
        if (si + 1 < n_st) nc_cp_async_wait<1>();
        else               nc_cp_async_wait<0>();
        __syncthreads();
        const int st = si & 1;
        const int r0 = si * STAGE_ROWS;
        const int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;

        if (cnt == 1)      nc_w2_lean128_step<1, USE_SC4>(rc, r0, cnt, s_q, s_sc_u.raw, s_sc_u.sc4, s_sc4_meta, s2_exp_stripe, bk_start, args.latent_dim, s_code[st], s_x_full, tid, n_lo, n_hi, cur_bk, sc_lo, sc_hi, acc_lo, acc_hi);
        else if (cnt == 2) nc_w2_lean128_step<2, USE_SC4>(rc, r0, cnt, s_q, s_sc_u.raw, s_sc_u.sc4, s_sc4_meta, s2_exp_stripe, bk_start, args.latent_dim, s_code[st], s_x_full, tid, n_lo, n_hi, cur_bk, sc_lo, sc_hi, acc_lo, acc_hi);
        else               nc_w2_lean128_step<4, USE_SC4>(rc, r0, cnt, s_q, s_sc_u.raw, s_sc_u.sc4, s_sc4_meta, s2_exp_stripe, bk_start, args.latent_dim, s_code[st], s_x_full, tid, n_lo, n_hi, cur_bk, sc_lo, sc_hi, acc_lo, acc_hi);

        __syncthreads();
        if (si + 2 < n_st) iss((si + 2) & 1, si + 2);
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < cnt) {
            const float wt = s_wt[m];
            const u64 row_base = u64(s_tok[m]) * u64(args.latent_dim);
            if (acc_lo[m] != 0.0f) atomicAdd(&out_accum_f32[row_base + u64(n_abs_lo)], acc_lo[m] * wt);
            if (acc_hi[m] != 0.0f) atomicAdd(&out_accum_f32[row_base + u64(n_abs_hi)], acc_hi[m] * wt);
        }
    }
#else
    (void)args; (void)inter_in; (void)act_mask; (void)d_num_tiles;
    (void)tile_ids; (void)tile_offs; (void)tile_cnts; (void)gather_tok;
    (void)gather_wt; (void)w2_col; (void)s2_blk; (void)w2_sc4_pk; (void)w2_sc4_meta; (void)out_accum_f32;
#endif
}

// Lean128 K-major sparse dedup W2 directly over existing w2_col [E, 4096, 384] + s2_blk [E, 128, 768]!
// Grid: (3 * split_k, max_tiles, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 6) kernel_nemochonk_moe_w2_lean128(
    nc_args_moe_split_dec args,
    const __nv_bfloat16* __restrict__ inter_in,
    const u32* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_offs,
    const int32_t* __restrict__ tile_cnts,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    float* __restrict__ out_accum_f32
) {
    nc_moe_w2_lean128_impl<false>(
        args, inter_in, act_mask, d_num_tiles, tile_ids, tile_offs, tile_cnts,
        gather_tok, gather_wt, w2_col, s2_blk, nullptr, nullptr, out_accum_f32);
}

// Lean128 sparse dedup W2 with 4-bit packed W2 scales (w2_sc4_pk + w2_sc4_meta, -50% scale DRAM, lossless fallback).
// Grid: (3 * split_k, max_tiles, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128, 6) kernel_nemochonk_moe_w2_lean128_sc4(
    nc_args_moe_split_dec args,
    const __nv_bfloat16* __restrict__ inter_in,
    const u32* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_offs,
    const int32_t* __restrict__ tile_cnts,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const u8* __restrict__ w2_col,
    const u8* __restrict__ s2_blk,
    const u8* __restrict__ w2_sc4_pk,
    const u32* __restrict__ w2_sc4_meta,
    float* __restrict__ out_accum_f32
) {
    nc_moe_w2_lean128_impl<true>(
        args, inter_in, act_mask, d_num_tiles, tile_ids, tile_offs, tile_cnts,
        gather_tok, gather_wt, w2_col, s2_blk, w2_sc4_pk, w2_sc4_meta, out_accum_f32);
}

// ============================================================================
// Phase 4B: Lossless 12-bit BF16 SoA Packing (Bf16P12, -25% DRAM, 0-ULP exact)
// ============================================================================

struct __align__(128) nc_bf16_p12_tile {
    u8 ms[32][128]; // bit 7 = sign, bits [6:0] = mantissa
    u8 e4[32][64];  // packed 2x 4-bit exponent delta from row base_exp
};
static_assert(sizeof(nc_bf16_p12_tile) == 6144, "nc_bf16_p12_tile must be 6144 B");

struct __align__(32) nc_bf16_p12_meta {
    u8  base_exp;
    u8  n_exc; // 0..6, or 255 = raw BF16 fallback
    u16 pad;
    u32 exc_tile_mask;
    u16 exc_pos[6];
    u16 exc_val[6];
};
static_assert(sizeof(nc_bf16_p12_meta) == 32, "nc_bf16_p12_meta must be 32 B");

__device__ __forceinline__ u32 nc_dec_p12_pair(u32 m0, u32 m1, u32 e0, u32 e1, u32 be) {
    const u32 b0 = ((m0 & 0x80u) << 8u) | ((be + e0) << 7u) | (m0 & 0x7Fu);
    const u32 b1 = ((m1 & 0x80u) << 8u) | ((be + e1) << 7u) | (m1 & 0x7Fu);
    return b0 | (b1 << 16u);
}

__device__ __forceinline__ void nc_dec16_p12_u4(uint4 ms, uint2 e4, u32 be, uint4& o0, uint4& o1) {
    const u32 ma[4] = {ms.x, ms.y, ms.z, ms.w};
    const u32 ea[2] = {e4.x, e4.y};
    u32 out[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const u32 mw = (ma[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        const u32 eb = (ea[w >> 2] >> ((w & 3) * 8)) & 0xFFu;
        out[w] = nc_dec_p12_pair(mw & 0xFFu, mw >> 8u, eb & 0xFu, eb >> 4u, be);
    }
    o0 = make_uint4(out[0], out[1], out[2], out[3]);
    o1 = make_uint4(out[4], out[5], out[6], out[7]);
}

// Pack BF16 [N, K] (N % 32 == 0, K % 128 == 0) into lossless Bf16P12 SoA tiles + metadata.
// Grid: (N.div_ceil(4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_build_bf16_p12(
    u32 N, u32 K,
    const u16* __restrict__ w_bf16,
    nc_bf16_p12_tile* __restrict__ w_tiles,
    nc_bf16_p12_meta* __restrict__ w_meta
) {
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 n = blockIdx.x * 4u + warp;
    if (n >= N) return;

    __shared__ u32 s_hist[4][256];
    __shared__ u32 s_exc_cnt[4];
    __shared__ u16 s_epos[4][8];
    __shared__ u16 s_eval[4][8];
    __shared__ u8  s_base[4];
    __shared__ u32 s_tmask[4];

    for (u32 i = lane; i < 256u; i += 32u) s_hist[warp][i] = 0u;
    if (lane == 0u) s_exc_cnt[warp] = 0u;
    __syncwarp();

    const u16* row = w_bf16 + u64(n) * u64(K);
    for (u32 k = lane; k < K; k += 32u) {
        const u16 bits = row[k];
        const u16 mag = bits & 0x7FFFu;
        const u32 e = (mag >> 7u) & 0xFFu;
        if (mag != 0u && e != 255u) {
            atomicAdd(&s_hist[warp][e], 1u);
        }
    }
    __syncwarp();

    if (lane == 0u) {
        u32 best_in = 0u, best_b = 110u, win = 0u;
        for (u32 e = 0u; e <= 254u; ++e) {
            win += s_hist[warp][e];
            if (e >= 16u) win -= s_hist[warp][e - 16u];
            if (e >= 15u && win > best_in) {
                best_in = win;
                best_b = e - 15u;
            }
        }
        s_base[warp] = u8(best_b);
        s_tmask[warp] = 0u;
    }
    __syncwarp();

    const u32 be = s_base[warp];
    for (u32 k = lane; k < K; k += 32u) {
        const u16 bits = row[k];
        const u16 mag = bits & 0x7FFFu;
        const u32 e = (mag >> 7u) & 0xFFu;
        const bool is_exc = (mag == 0u) || (e == 255u) || (e < be) || (e > be + 15u);
        if (is_exc) {
            const u32 slot = atomicAdd(&s_exc_cnt[warp], 1u);
            if (slot < 6u) {
                s_epos[warp][slot] = u16(k);
                s_eval[warp][slot] = bits;
                atomicOr(&s_tmask[warp], 1u << (k >> 7u));
            }
        }
    }
    __syncwarp();

    const u32 n_exc = s_exc_cnt[warp];
    if (lane == 0u) {
        nc_bf16_p12_meta meta{};
        meta.base_exp = u8(be);
        meta.n_exc = (n_exc <= 6u) ? u8(n_exc) : 255u;
        meta.pad = 0u;
        meta.exc_tile_mask = (n_exc <= 6u) ? s_tmask[warp] : 0u;
        for (u32 i = 0u; i < 6u; ++i) {
            meta.exc_pos[i] = (i < n_exc && n_exc <= 6u) ? s_epos[warp][i] : 0u;
            meta.exc_val[i] = (i < n_exc && n_exc <= 6u) ? s_eval[warp][i] : 0u;
        }
        w_meta[n] = meta;
    }
    if (n_exc > 6u) return;

    const u32 ntiles = K >> 7u;
    const u32 n_tile = n >> 5u;
    const u32 r_loc = n & 31u;
    nc_bf16_p12_tile* tbase = w_tiles + u64(n_tile) * u64(ntiles);
    for (u32 ti = 0u; ti < ntiles; ++ti) {
        nc_bf16_p12_tile& tb = tbase[ti];
        const u16* src = row + ti * 128u;
        for (u32 c = lane; c < 128u; c += 32u) {
            const u16 bits = src[c];
            tb.ms[r_loc][c] = u8(((bits >> 8u) & 0x80u) | (bits & 0x7Fu));
        }
        for (u32 c2 = lane; c2 < 64u; c2 += 32u) {
            const u16 b0 = src[c2 * 2u];
            const u16 b1 = src[c2 * 2u + 1u];
            const u32 e0 = (b0 >> 7u) & 0xFFu;
            const u32 e1 = (b1 >> 7u) & 0xFFu;
            const u32 d0 = (e0 >= be && e0 <= be + 15u) ? (e0 - be) : 0u;
            const u32 d1 = (e1 >= be && e1 <= be + 15u) ? (e1 - be) : 0u;
            tb.e4[r_loc][c2] = u8(d0 | (d1 << 4u));
        }
    }
}

template <int M_TILES, int K_CONST>
__device__ __forceinline__ void nc_bf16_p12_soa_tc_dot(
    const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ W_tiles,
    const nc_bf16_p12_meta* __restrict__ W_meta,
    const u16* __restrict__ W_raw_fb,
    u32 M, u32 n_tile, u32 n_base,
    float d0[M_TILES], float d1[M_TILES], float d2[M_TILES], float d3[M_TILES]
) {
    constexpr int NTILES = K_CONST / 128;
    constexpr int BN = 32;
    constexpr int THREADS = 128;
    constexpr int M_MAX = M_TILES * 16;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ __align__(16) __nv_bfloat16 s_W[2][BN][136];
    __shared__ u8  s_base[BN];
    __shared__ u8  s_nexc[BN];
    __shared__ u32 s_tmask[BN];

    if (tid < BN) {
        const nc_bf16_p12_meta& m = W_meta[n_base + u32(tid)];
        s_base[tid]  = m.base_exp;
        s_nexc[tid]  = m.n_exc;
        s_tmask[tid] = m.exc_tile_mask;
    }
    __syncthreads();

    const nc_bf16_p12_tile* wbase = W_tiles + u64(n_tile) * u64(NTILES);
    constexpr int A_U4 = M_MAX * 16;
    constexpr int A_PT = (A_U4 + THREADS - 1) / THREADS;

    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            const int idx = tid + i * THREADS;
            if (idx < A_U4) {
                const int mr = idx >> 4;
                const int c8 = idx & 15;
                if (mr < int(M)) {
                    const float4* xp = reinterpret_cast<const float4*>(
                        X_f32 + u64(mr) * u64(K_CONST) + u64(k0 + c8 * 8));
                    const float4 f0 = nc_ld_ca_f4(xp);
                    const float4 f1 = nc_ld_ca_f4(xp + 1);
                    ra[i] = make_uint4(
                        nc_f2_to_bf162_u32(f0.x, f0.y), nc_f2_to_bf162_u32(f0.z, f0.w),
                        nc_f2_to_bf162_u32(f1.x, f1.y), nc_f2_to_bf162_u32(f1.z, f1.w));
                } else {
                    ra[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    auto pref_w = [&](int ti, uint4 rm[2], uint2 re[2]) {
        const nc_bf16_p12_tile& tb = wbase[ti];
        const uint4* mp = reinterpret_cast<const uint4*>(tb.ms);
        const uint2* ep = reinterpret_cast<const uint2*>(tb.e4);
        rm[0] = nc_ld_cs_u4(mp + tid);
        rm[1] = nc_ld_cs_u4(mp + tid + 128);
        re[0] = nc_ld_cs_u2(ep + tid);
        re[1] = nc_ld_cs_u2(ep + tid + 128);
    };
    auto store_aw = [&](int b, int ti, const uint4 ra[A_PT], const uint4 rm[2], const uint2 re[2]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            const int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&s_A[b][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int wr = idx >> 3;
            const int c16 = idx & 7;
            uint4 o0, o1;
            if (s_nexc[wr] == 255u) {
                const uint4* rp = reinterpret_cast<const uint4*>(W_raw_fb + u64(n_base + u32(wr)) * u64(K_CONST) + u64(ti * 128));
                o0 = nc_ld_cs_u4(rp + c16 * 2);
                o1 = nc_ld_cs_u4(rp + c16 * 2 + 1);
            } else {
                nc_dec16_p12_u4(rm[i], re[i], s_base[wr], o0, o1);
                if ((s_tmask[wr] & (1u << ti)) != 0u) {
                    const nc_bf16_p12_meta& meta = W_meta[n_base + u32(wr)];
                    u16* o16 = reinterpret_cast<u16*>(&o0);
                    u16* o17 = reinterpret_cast<u16*>(&o1);
                    const int col_lo = ti * 128 + c16 * 16;
                    for (int e = 0; e < int(meta.n_exc); ++e) {
                        const int rel = int(meta.exc_pos[e]) - col_lo;
                        if (rel >= 0 && rel < 16) {
                            if (rel < 8) o16[rel] = meta.exc_val[e];
                            else         o17[rel - 8] = meta.exc_val[e];
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 0]) = o0;
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 8]) = o1;
        }
    };

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    uint4 ra[A_PT], rm[2];
    uint2 re[2];
    pref_a(0, ra); pref_w(0, rm, re); store_aw(0, 0, ra, rm, re);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int ti = 0; ti < NTILES; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1;
        if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); pref_w(ti + 1, rm, re); }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ks = s * 16;
            const u32 b0 = *reinterpret_cast<const u32*>(&s_W[cur][n_loc][ks + 2 * t]);
            const u32 b1 = *reinterpret_cast<const u32*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mb = mt * 16;
                const u32 a0 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g    ][ks + 2 * t]);
                const u32 a1 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8][ks + 2 * t]);
                const u32 a2 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g    ][ks + 2 * t + 8]);
                const u32 a3 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (ti + 1 < NTILES) { store_aw(nxt, ti + 1, ra, rm, re); __syncthreads(); }
    }
}

template <int M_TILES>
__device__ __forceinline__ void nc_bf16_p12_dual_impl(
    u32 M, u32 Ng, u32 Nd,
    const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ Wg_tiles, const nc_bf16_p12_meta* __restrict__ Wg_meta, const u16* __restrict__ Wg_fb, float* __restrict__ Yg,
    const nc_bf16_p12_tile* __restrict__ Wd_tiles, const nc_bf16_p12_meta* __restrict__ Wd_meta, const u16* __restrict__ Wd_fb, float* __restrict__ Yd
) {
    const u32 gtiles = Ng >> 5u;
    const u32 bid = blockIdx.x;
    const bool is_gate = (bid < gtiles);
    const u32 n_tile = is_gate ? bid : (bid - gtiles);
    const u32 N = is_gate ? Ng : Nd;
    const u32 n_base = n_tile * 32u;
    if (n_base >= N) return;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    nc_bf16_p12_soa_tc_dot<M_TILES, 3072>(
        X_f32,
        is_gate ? Wg_tiles : Wd_tiles,
        is_gate ? Wg_meta  : Wd_meta,
        is_gate ? Wg_fb    : Wd_fb,
        M, n_tile, n_base, d0, d1, d2, d3);

    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    float* Y = is_gate ? Yg : Yd;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        if (r0 < M) *reinterpret_cast<float2*>(&Y[u64(r0) * u64(N) + col]) = make_float2(d0[mt], d1[mt]);
        if (r1 < M) *reinterpret_cast<float2*>(&Y[u64(r1) * u64(N) + col]) = make_float2(d2[mt], d3[mt]);
    }
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_bf16_p12_soa_tc_dual_b16(
    u32 M, u32 Ng, u32 Nd,
    const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ Wg_tiles, const nc_bf16_p12_meta* __restrict__ Wg_meta, const u16* __restrict__ Wg_fb, float* __restrict__ Yg,
    const nc_bf16_p12_tile* __restrict__ Wd_tiles, const nc_bf16_p12_meta* __restrict__ Wd_meta, const u16* __restrict__ Wd_fb, float* __restrict__ Yd
) { nc_bf16_p12_dual_impl<1>(M, Ng, Nd, X_f32, Wg_tiles, Wg_meta, Wg_fb, Yg, Wd_tiles, Wd_meta, Wd_fb, Yd); }

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_bf16_p12_soa_tc_dual_b32(
    u32 M, u32 Ng, u32 Nd,
    const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ Wg_tiles, const nc_bf16_p12_meta* __restrict__ Wg_meta, const u16* __restrict__ Wg_fb, float* __restrict__ Yg,
    const nc_bf16_p12_tile* __restrict__ Wd_tiles, const nc_bf16_p12_meta* __restrict__ Wd_meta, const u16* __restrict__ Wd_fb, float* __restrict__ Yd
) { nc_bf16_p12_dual_impl<2>(M, Ng, Nd, X_f32, Wg_tiles, Wg_meta, Wg_fb, Yg, Wd_tiles, Wd_meta, Wd_fb, Yd); }

template <int M_TILES>
__device__ __forceinline__ void nc_bf16_p12_k768_impl(
    u32 M, u32 N,
    const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ W_tiles,
    const nc_bf16_p12_meta* __restrict__ W_meta,
    const u16* __restrict__ W_fb,
    float* __restrict__ Y
) {
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile * 32u;
    if (n_base >= N) return;
    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    nc_bf16_p12_soa_tc_dot<M_TILES, 768>(X_f32, W_tiles, W_meta, W_fb, M, n_tile, n_base, d0, d1, d2, d3);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        if (r0 < M) *reinterpret_cast<float2*>(&Y[u64(r0) * u64(N) + col]) = make_float2(d0[mt], d1[mt]);
        if (r1 < M) *reinterpret_cast<float2*>(&Y[u64(r1) * u64(N) + col]) = make_float2(d2[mt], d3[mt]);
    }
}

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_bf16_p12_soa_tc_k768_b16(
    u32 M, u32 N, const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ W_tiles, const nc_bf16_p12_meta* __restrict__ W_meta,
    const u16* __restrict__ W_fb, float* __restrict__ Y
) { nc_bf16_p12_k768_impl<1>(M, N, X_f32, W_tiles, W_meta, W_fb, Y); }

extern "C" __global__ void __launch_bounds__(128) kernel_nemochonk_bf16_p12_soa_tc_k768_b32(
    u32 M, u32 N, const float* __restrict__ X_f32,
    const nc_bf16_p12_tile* __restrict__ W_tiles, const nc_bf16_p12_meta* __restrict__ W_meta,
    const u16* __restrict__ W_fb, float* __restrict__ Y
) { nc_bf16_p12_k768_impl<2>(M, N, X_f32, W_tiles, W_meta, W_fb, Y); }

// ============================================================================
// Phase 4C: Stage B SbTileK128 Lane-Native s_W-Free MXFP8 TC (b16 + b32) + non-Sb b32
// ============================================================================

struct __align__(128) nc_sb_tile_k128 {
    uint4 lo4[32][4]; // 2048 B: bits [3:0]
    uint2 hi2[32][4]; // 1024 B: bits [5:4]
    u32   sgn[32][4]; //  512 B: bit 7 (sign)
};
static_assert(sizeof(nc_sb_tile_k128) == 3584, "nc_sb_tile_k128 must be 3584 B");

__device__ __forceinline__ uint2 nc_dec8_u8_sb_fast(u32 lw, u32 hw16, u32 sw, u32 bw) {
    u32 h0 = hw16 & 0xFFu;
    h0 = (h0 | (h0 << 12u)) & 0x000F000Fu;
    h0 = (h0 | (h0 << 6u)) & 0x03030303u;
    u32 h1 = (hw16 >> 8u) & 0xFFu;
    h1 = (h1 | (h1 << 12u)) & 0x000F000Fu;
    h1 = (h1 | (h1 << 6u)) & 0x03030303u;
    const u32 s0 = ((sw & 0xFu) * 0x10204080u) & 0x80808080u;
    const u32 s1 = (((sw >> 4u) & 0xFu) * 0x10204080u) & 0x80808080u;
    const u32 b0 = (((bw & 0xFu) * 0x10204080u) & 0x80808080u) >> 1u;
    const u32 b1 = ((((bw >> 4u) & 0xFu) * 0x10204080u) & 0x80808080u) >> 1u;
    return make_uint2((lw & 0x0F0F0F0Fu) | (h0 << 4u) | s0 | b0, ((lw >> 4u) & 0x0F0F0F0Fu) | (h1 << 4u) | s1 | b1);
}

__device__ __forceinline__ void nc_dec8_lane_to_mma_b(
    u32 lw, u32 hw16, u32 sw, u32 bw, u8 e8,
    u32& b0l, u32& b1l, u32& b0h, u32& b1h
) {
    const uint2 p = nc_dec8_u8_sb_fast(lw, hw16, sw, bw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (e8 <= 142u) {
        const u32 s_bf = nc_ue8m0_to_bf162_rebased(e8);
        b0l = nc_decode_mx8_pair_rebase(u16(p.x & 0xFFFFu), s_bf);
        b1l = nc_decode_mx8_pair_rebase(u16(p.x >> 16u), s_bf);
        b0h = nc_decode_mx8_pair_rebase(u16(p.y & 0xFFFFu), s_bf);
        b1h = nc_decode_mx8_pair_rebase(u16(p.y >> 16u), s_bf);
        return;
    }
#endif
    const float sc = nc_mxfp8_scale_to_f32(e8);
    b0l = nc_decode_fp8x2_to_bf162_u32(u16(p.x & 0xFFFFu), sc);
    b1l = nc_decode_fp8x2_to_bf162_u32(u16(p.x >> 16u), sc);
    b0h = nc_decode_fp8x2_to_bf162_u32(u16(p.y & 0xFFFFu), sc);
    b1h = nc_decode_fp8x2_to_bf162_u32(u16(p.y >> 16u), sc);
}

// GPU packer: raw MXFP8 [N, 3072] + [N, 96] -> lane-native SbTileK128 [N/32, 24] + meta [N, 128].
// Grid: (N.div_ceil(4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void kernel_nemochonk_build_mx8_sb3072_ln(
    u32 N,
    const u8* __restrict__ w_data,
    const u8* __restrict__ w_scale,
    nc_sb_tile_k128* __restrict__ w_tiles,
    u8* __restrict__ w_meta
) {
    constexpr int K = 3072, NB = 96, NTILES = 24, WARPS = 4;
    const int warp = int(threadIdx.x >> 5u);
    const int lane = int(threadIdx.x & 31u);
    const u32 n = blockIdx.x * u32(WARPS) + u32(warp);
    if (n >= N) return;

    __shared__ u8  s_sc[WARPS][NB];
    __shared__ u16 s_ex[WARPS][72];
    __shared__ u8  s_mb[WARPS][128];

    const u8* wr = w_data + u64(n) * u64(K);
    const u8* sr = w_scale + u64(n) * u64(NB);
    u8* mb_out = w_meta + u64(n) * 128ULL;

    u32 mn = 255u, mx = 0u;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int bk = it * 32 + lane;
        const u8 s = sr[bk];
        s_sc[warp][bk] = s;
        mn = min(mn, u32(s));
        mx = max(mx, u32(s));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    const bool span_ok = (mx - mn <= 3u);
    int tot = 0;
    for (int it = 0; it < 3; ++it) {
        const int bk = it * 32 + lane;
        const u8* bp = wr + bk * 32;
        u32 bm = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            if ((bp[i] & 0x40u) == 0u) bm |= (1u << i);
        }
        const int pc = __popc(bm);
        int inc = pc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += v;
        }
        const int base = tot + (inc - pc);
        const int it_tot = __shfl_sync(0xFFFFFFFFu, inc, 31);
        if (tot + it_tot <= 68) {
            int d = base;
            while (bm != 0u) {
                const int bit = __ffs(int(bm)) - 1;
                bm &= bm - 1u;
                const int p = bit >> 3, t = (bit >> 1) & 3, s = bit & 1;
                s_ex[warp][d++] = u16(bk * 32 + ((t << 3) | (p << 1) | s));
            }
        }
        tot += it_tot;
        if (tot > 68) break;
    }
    __syncwarp();
    s_mb[warp][lane * 4 + 0] = 0u;
    s_mb[warp][lane * 4 + 1] = 0u;
    s_mb[warp][lane * 4 + 2] = 0u;
    s_mb[warp][lane * 4 + 3] = 0u;
    __syncwarp();
    if (tot > 68) {
        if (lane == 0) s_mb[warp][25] = 255u;
        __syncwarp();
        *reinterpret_cast<u32*>(mb_out + lane * 4) = *reinterpret_cast<const u32*>(&s_mb[warp][lane * 4]);
        return;
    }
    if (lane == 0) {
        s_mb[warp][0]  = span_ok ? u8(mn) : u8(tot);
        s_mb[warp][25] = span_ok ? u8(tot) : 254u;
    }
    if (span_ok && lane < 24) {
        const int b0 = lane * 4;
        s_mb[warp][1 + lane] = u8(
            ((s_sc[warp][b0 + 0] - mn) << 0u) | ((s_sc[warp][b0 + 1] - mn) << 2u) |
            ((s_sc[warp][b0 + 2] - mn) << 4u) | ((s_sc[warp][b0 + 3] - mn) << 6u));
    }
    __syncwarp();
    const int np = (tot + 1) >> 1;
    for (int pi = lane; pi < np; pi += 32) {
        const u32 p0 = s_ex[warp][pi * 2];
        const u32 p1 = (pi * 2 + 1 < tot) ? s_ex[warp][pi * 2 + 1] : 0u;
        const int bo = 26 + pi * 3;
        s_mb[warp][bo + 0] = u8(p0 & 0xFFu);
        s_mb[warp][bo + 1] = u8(((p0 >> 8u) & 0xFu) | ((p1 & 0xFu) << 4u));
        s_mb[warp][bo + 2] = u8((p1 >> 4u) & 0xFFu);
    }
    __syncwarp();
    *reinterpret_cast<u32*>(mb_out + lane * 4) = *reinterpret_cast<const u32*>(&s_mb[warp][lane * 4]);

    const u32 nt = n >> 5u;
    const u32 rl = n & 31u;
    nc_sb_tile_k128* tb0 = w_tiles + u64(nt) * u64(NTILES);
    for (int ti = 0; ti < NTILES; ++ti) {
        if (lane < 16) {
            const int b = lane & 3, t = lane >> 2;
            const u8* bp = wr + (ti * 4 + b) * 32;
            u8 v[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) { v[p * 2] = bp[p * 8 + 2 * t]; v[p * 2 + 1] = bp[p * 8 + 2 * t + 1]; }
            u32 lw = 0u, hw = 0u, sg = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lw |= u32(v[i] & 0xFu) << (i * 8);
                lw |= u32(v[i + 4] & 0xFu) << (i * 8 + 4);
                hw |= u32((v[i] >> 4u) & 3u) << (i * 2);
                hw |= u32((v[i + 4] >> 4u) & 3u) << (i * 2 + 8);
                sg |= u32((v[i] >> 7u) & 1u) << i;
                sg |= u32((v[i + 4] >> 7u) & 1u) << (i + 4);
            }
            nc_sb_tile_k128& tb = tb0[ti];
            reinterpret_cast<u32*>(&tb.lo4[rl][t])[b] = lw;
            reinterpret_cast<u16*>(&tb.hi2[rl][t])[b] = u16(hw);
            reinterpret_cast<u8*>(&tb.sgn[rl][t])[b]  = u8(sg);
        }
    }
}

// Lane-native s_W-free SbTileK128 TC dot product for K=3072, UNIFORM_SC4 + EXC4, M_TILES in {1, 2}.
template <int M_TILES>
__device__ __forceinline__ void nc_tc_mxfp8_sb_ln_dot(
    const float* __restrict__ X_f32,
    const nc_sb_tile_k128* __restrict__ W_tiles,
    const u8* __restrict__ W_meta,
    const u8* __restrict__ W_data_fb,
    const u8* __restrict__ W_scale_fb,
    u32 M, u32 n_tile, u32 n_base,
    float d0[M_TILES], float d1[M_TILES], float d2[M_TILES], float d3[M_TILES]
) {
    constexpr int K = 3072, NB = 96, BN = 32, NTILES = 24, THREADS = 128;
    constexpr int M_CAP = M_TILES * 16;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) union {
        __nv_bfloat16 s_A[2][M_CAP][136];
        u32           s_meta[BN][32];
    } smem;
    __shared__ u32 s_exc[NTILES][BN][4];
    __shared__ u8  s_sc[NTILES][BN * 4];
    __shared__ u8  s_fb[BN];
    __shared__ u32 s_any_fb;

    const u8* tm = W_meta + u64(n_tile) * 32ULL * 128ULL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 128;
        reinterpret_cast<u32*>(smem.s_meta)[idx] = nc_ld_cs_u32(reinterpret_cast<const u32*>(tm + idx * 4));
    }
    #pragma unroll
    for (int i = tid; i < BN * NB; i += THREADS) reinterpret_cast<u32*>(s_exc)[i] = 0xFFFFFFFFu;
    if (tid == 0) s_any_fb = 0u;
    __syncthreads();

    {
        const int r = tid >> 2, sub = tid & 3;
        const u8* mb = reinterpret_cast<const u8*>(smem.s_meta[r]);
        const u8 tag = mb[25];
        if (sub == 0) {
            s_fb[r] = (tag == 255u) ? 1u : 0u;
            if (tag == 255u) atomicOr(&s_any_fb, 1u);
        }
        if (tag == 254u) {
            for (int ti = sub; ti < 24; ti += 4) {
                const u8* sp = W_scale_fb + u64(n_base + u32(r)) * u64(NB) + u64(ti * 4);
                const u32 v = u32(nc_ld_cs_u8(sp + 0)) | (u32(nc_ld_cs_u8(sp + 1)) << 8u)
                            | (u32(nc_ld_cs_u8(sp + 2)) << 16u) | (u32(nc_ld_cs_u8(sp + 3)) << 24u);
                reinterpret_cast<u32*>(s_sc[ti])[r] = v;
            }
        } else if (tag != 255u) {
            const u32 bs = mb[0];
            for (int ti = sub; ti < 24; ti += 4) {
                const u32 pk = mb[1 + ti];
                const u32 b0 = bs + ((pk >> 0u) & 3u), b1 = bs + ((pk >> 2u) & 3u);
                const u32 b2 = bs + ((pk >> 4u) & 3u), b3 = bs + ((pk >> 6u) & 3u);
                reinterpret_cast<u32*>(s_sc[ti])[r] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }
        if (tag != 255u) {
            const u8 n_exc = (tag == 254u) ? mb[0] : tag;
            const int np = (int(n_exc) + 1) >> 1;
            auto put_exc = [&](u32 p) {
                const u32 ti = p >> 7u, b = (p >> 5u) & 3u, tx = (p >> 3u) & 3u, bit = (b << 3u) | (p & 7u);
                atomicAnd(&s_exc[ti][r][tx], ~(1u << bit));
            };
            for (int pi = sub; pi < np; pi += 4) {
                const int bo = 26 + pi * 3;
                const u32 b0 = mb[bo], b1 = mb[bo + 1], b2 = mb[bo + 2];
                put_exc(b0 | ((b1 & 0xFu) << 8u));
                if (pi * 2 + 1 < int(n_exc)) put_exc((b1 >> 4u) | (b2 << 4u));
            }
        }
    }
    __syncthreads();

    const nc_sb_tile_k128* wbase = W_tiles + u64(n_tile) * u64(NTILES);
    const int n_loc = warp * 8 + g;
    const u32 n_abs = n_base + u32(n_loc);
    const bool n_fb = (s_fb[n_loc] != 0u);
    const bool any_fb = (s_any_fb != 0u);
    constexpr int A_U4 = M_CAP * 16;
    constexpr int A_PT = (A_U4 + THREADS - 1) / THREADS;

    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            const int idx = tid + i * THREADS;
            if (idx < A_U4) {
                const int mr = idx >> 4;
                const int c8 = idx & 15;
                if (mr < int(M)) {
                    const float4* xp = reinterpret_cast<const float4*>(
                        X_f32 + u64(mr) * u64(K) + u64(k0 + c8 * 8));
                    const float4 f0 = nc_ld_ca_f4(xp);
                    const float4 f1 = nc_ld_ca_f4(xp + 1);
                    ra[i] = make_uint4(
                        nc_f2_to_bf162_u32(f0.x, f0.y), nc_f2_to_bf162_u32(f0.z, f0.w),
                        nc_f2_to_bf162_u32(f1.x, f1.y), nc_f2_to_bf162_u32(f1.z, f1.w));
                } else {
                    ra[i] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };
    auto store_a = [&](int buf, const uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            const int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&smem.s_A[buf][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
    };
    auto load_w = [&](int ti, uint4& lo, uint2& hi, u32& sg) {
        if (!n_fb) {
            const nc_sb_tile_k128& tb = wbase[ti];
            lo = nc_ld_cs_u4(&tb.lo4[n_loc][t]);
            hi = nc_ld_cs_u2(&tb.hi2[n_loc][t]);
            sg = nc_ld_cs_u32(&tb.sgn[n_loc][t]);
        } else {
            lo = make_uint4(0u, 0u, 0u, 0u); hi = make_uint2(0u, 0u); sg = 0u;
        }
    };

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    auto do_mma = [&](int cur, int kb, u32 b0l, u32 b1l, u32 b0h, u32 b1h) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mb = mt * 16;
            const u32 a0l = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g    ][kb + 2 * t     ]);
            const u32 a1l = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t     ]);
            const u32 a2l = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g    ][kb + 2 * t +  8]);
            const u32 a3l = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t +  8]);
            nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0l, a1l, a2l, a3l, b0l, b1l);
            const u32 a0h = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g    ][kb + 2 * t + 16]);
            const u32 a1h = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t + 16]);
            const u32 a2h = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g    ][kb + 2 * t + 24]);
            const u32 a3h = *reinterpret_cast<const u32*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t + 24]);
            nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0h, a1h, a2h, a3h, b0h, b1h);
        }
    };

    uint4 ra[A_PT], lo, nlo;
    uint2 hi, nhi;
    u32 sg, nsg;
    load_w(0, lo, hi, sg);
    pref_a(0, ra);
    store_a(0, ra);
    __syncthreads();

    if (!any_fb) {
        for (int ti = 0; ti < NTILES; ++ti) {
            const int cur = ti & 1, nxt = cur ^ 1;
            if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); load_w(ti + 1, nlo, nhi, nsg); }
            const u32 lw[4] = {lo.x, lo.y, lo.z, lo.w};
            const u32 hw[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
            const u32 sc4 = reinterpret_cast<const u32*>(s_sc[ti])[n_loc];
            const u32 exc4 = s_exc[ti][n_loc][t];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const u8 e8 = u8((sc4 >> (b * 8)) & 0xFFu);
                const u32 b6 = (exc4 >> (b * 8)) & 0xFFu;
                u32 b0l, b1l, b0h, b1h;
                nc_dec8_lane_to_mma_b(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6, e8, b0l, b1l, b0h, b1h);
                do_mma(cur, b * 32, b0l, b1l, b0h, b1h);
            }
            if (ti + 1 < NTILES) { lo = nlo; hi = nhi; sg = nsg; store_a(nxt, ra); __syncthreads(); }
        }
    } else {
        for (int ti = 0; ti < NTILES; ++ti) {
            const int cur = ti & 1, nxt = cur ^ 1, bk0 = ti * 4;
            if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); load_w(ti + 1, nlo, nhi, nsg); }
            const u32 lw[4] = {lo.x, lo.y, lo.z, lo.w};
            const u32 hw[4] = {hi.x & 0xFFFFu, hi.x >> 16u, hi.y & 0xFFFFu, hi.y >> 16u};
            const u32 sc4 = !n_fb ? reinterpret_cast<const u32*>(s_sc[ti])[n_loc] : 0u;
            const u32 exc4 = !n_fb ? s_exc[ti][n_loc][t] : 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const u8 e8 = !n_fb ? u8((sc4 >> (b * 8)) & 0xFFu)
                                    : nc_ld_cs_u8(W_scale_fb + u64(n_abs) * u64(NB) + u64(bk0 + b));
                u32 b0l, b1l, b0h, b1h;
                if (!n_fb) {
                    const u32 b6 = (exc4 >> (b * 8)) & 0xFFu;
                    nc_dec8_lane_to_mma_b(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6, e8, b0l, b1l, b0h, b1h);
                } else {
                    const u8* rawp = W_data_fb + u64(n_abs) * u64(K) + u64((bk0 + b) * 32);
                    const float sc = nc_mxfp8_scale_to_f32(e8);
                    b0l = nc_decode_fp8x2_to_bf162_u32(*reinterpret_cast<const u16*>(rawp + 2 * t     ), sc);
                    b1l = nc_decode_fp8x2_to_bf162_u32(*reinterpret_cast<const u16*>(rawp + 2 * t +  8), sc);
                    b0h = nc_decode_fp8x2_to_bf162_u32(*reinterpret_cast<const u16*>(rawp + 2 * t + 16), sc);
                    b1h = nc_decode_fp8x2_to_bf162_u32(*reinterpret_cast<const u16*>(rawp + 2 * t + 24), sc);
                }
                do_mma(cur, b * 32, b0l, b1l, b0h, b1h);
            }
            if (ti + 1 < NTILES) { lo = nlo; hi = nhi; sg = nsg; store_a(nxt, ra); __syncthreads(); }
        }
    }
}

template <int M_TILES, bool RELU2>
__device__ __forceinline__ void nc_linear_mxfp8_sb_tc_impl(
    u32 rows, u32 out_dim, float clamp_scale,
    const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles,
    const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    float* __restrict__ out
) {
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile * 32u;
    if (n_base >= out_dim) return;
    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    nc_tc_mxfp8_sb_ln_dot<M_TILES>(x, w_tiles, w_meta, w_fp8, w_scale, rows, n_tile, n_base, d0, d1, d2, d3);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    auto act = [&](float v) -> float {
        if (!RELU2) return v;
        const float r = fmaxf(0.0f, clamp_scale * tanhf(v / clamp_scale));
        return r * r;
    };
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        if (r0 < rows) *reinterpret_cast<float2*>(&out[u64(r0) * u64(out_dim) + col]) = make_float2(act(d0[mt]), act(d1[mt]));
        if (r1 < rows) *reinterpret_cast<float2*>(&out[u64(r1) * u64(out_dim) + col]) = make_float2(act(d2[mt]), act(d3[mt]));
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_linear_mxfp8_sb_tc_b16(
    nc_args_linear args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) { nc_linear_mxfp8_sb_tc_impl<1, false>(args.rows, args.out_dim, 16.0f, x, w_tiles, w_meta, w_fp8, w_scale, out); }

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_sb_tc_b32(
    nc_args_linear args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) { nc_linear_mxfp8_sb_tc_impl<2, false>(args.rows, args.out_dim, 16.0f, x, w_tiles, w_meta, w_fp8, w_scale, out); }

extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b16(
    nc_args_linear_relu2 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) { nc_linear_mxfp8_sb_tc_impl<1, true>(args.rows, args.out_dim, args.clamp_scale, x, w_tiles, w_meta, w_fp8, w_scale, out); }

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b32(
    nc_args_linear_relu2 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) { nc_linear_mxfp8_sb_tc_impl<2, true>(args.rows, args.out_dim, args.clamp_scale, x, w_tiles, w_meta, w_fp8, w_scale, out); }

// Split6 & Split4 with SbTileK128 for MXFP8 prefix rows + BF16 TC for exact tail rows (M <= 16 or M <= 32).
template <int M_TILES>
__device__ __forceinline__ void nc_tc_bf16_tail_mt_dot(
    const float* __restrict__ x_base,
    const u16* __restrict__ w_bf16,
    u32 nr, u32 N, u32 K, u32 n_base,
    float d0[M_TILES], float d1[M_TILES], float d2[M_TILES], float d3[M_TILES]
) {
    constexpr int M_CAP = M_TILES * 16;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    __shared__ __align__(16) __nv_bfloat16 s_A[2][M_CAP][72];
    __shared__ __align__(16) __nv_bfloat16 s_W[2][32][72];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    auto pref_aw = [&](u32 k0, uint4 ra[M_TILES], uint4 rw[2]) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const u32 am = u32(mt * 16) + (tid >> 3u);
            const u32 col8 = tid & 7u;
            const u32 k_off = k0 + (col8 << 3u);
            if (am < nr && k_off < K) {
                const float4* xp = reinterpret_cast<const float4*>(x_base + u64(am) * u64(K) + k_off);
                const float4 f0 = nc_ld_ca_f4(xp);
                const float4 f1 = nc_ld_ca_f4(xp + 1);
                ra[mt] = make_uint4(
                    nc_f2_to_bf162_u32(f0.x, f0.y), nc_f2_to_bf162_u32(f0.z, f0.w),
                    nc_f2_to_bf162_u32(f1.x, f1.y), nc_f2_to_bf162_u32(f1.z, f1.w));
            } else {
                ra[mt] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 wn = idx >> 3u;
            const u32 wcol8 = idx & 7u;
            const u32 n_abs = n_base + wn;
            const u32 wk_off = k0 + (wcol8 << 3u);
            rw[i] = (n_abs < N && wk_off < K)
                ? nc_ld_cs_u4(reinterpret_cast<const uint4*>(w_bf16 + u64(n_abs) * u64(K) + wk_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_aw = [&](u32 buf, const uint4 ra[M_TILES], const uint4 rw[2]) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            *reinterpret_cast<uint4*>(&s_A[buf][u32(mt * 16) + (tid >> 3u)][(tid & 7u) << 3u]) = ra[mt];
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3u][(idx & 7u) << 3u]) = rw[i];
        }
    };

    uint4 ra[M_TILES], rw[2];
    pref_aw(0u, ra, rw); store_aw(0u, ra, rw);
    __syncthreads();

    const u32 n_loc = warp * 8u + g;
    for (u32 k0 = 0u, ti = 0u; k0 < K; k0 += 64u, ++ti) {
        const u32 cur = ti & 1u, nxt = cur ^ 1u;
        if (k0 + 64u < K) pref_aw(k0 + 64u, ra, rw);
        #pragma unroll
        for (u32 s = 0u; s < 4u; ++s) {
            const u32 ks = s << 4u;
            const u32 b0 = *reinterpret_cast<const u32*>(&s_W[cur][n_loc][ks + 2u * t]);
            const u32 b1 = *reinterpret_cast<const u32*>(&s_W[cur][n_loc][ks + 2u * t + 8u]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const u32 mb = u32(mt * 16);
                const u32 a0 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][ks + 2u * t]);
                const u32 a1 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][ks + 2u * t]);
                const u32 a2 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][ks + 2u * t + 8u]);
                const u32 a3 = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][ks + 2u * t + 8u]);
                nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (k0 + 64u < K) { store_aw(nxt, ra, rw); __syncthreads(); }
    }
}

template <int M_TILES>
__device__ __forceinline__ void nc_linear_mxfp8_sb_split6_impl(
    nc_args_linear_split6 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) {
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile * 32u;
    const u32 mx_rows = args.d0 + args.d1 + args.d2 + args.d3;
    const u32 total_out = mx_rows + args.d4 + args.d5;
    if (n_base >= total_out) return;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    if (n_base + 32u <= mx_rows) {
        nc_tc_mxfp8_sb_ln_dot<M_TILES>(x, w_tiles, w_meta, w_fp8, w_scale, args.rows, n_tile, n_base, d0, d1, d2, d3);
    } else {
        nc_tc_bf16_tail_mt_dot<M_TILES>(x, w_bf16, args.rows, total_out, args.in_dim, n_base, d0, d1, d2, d3);
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 c0 = n_base + warp * 8u + 2u * t;
    auto store_col = [&](u32 out_col, u32 row, float val) {
        if (out_col >= total_out || row >= args.rows) return;
        float* dst; u32 stride; u32 col = out_col;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else if ((col -= args.d2) < args.d3) { dst = o3; stride = args.d3; }
        else if ((col -= args.d3) < args.d4) { dst = o4; stride = args.d4; }
        else { col -= args.d4; dst = o5; stride = args.d5; }
        dst[u64(row) * u64(stride) + col] = val;
    };
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        store_col(c0, r0, d0[mt]); store_col(c0 + 1u, r0, d1[mt]);
        store_col(c0, r1, d2[mt]); store_col(c0 + 1u, r1, d3[mt]);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_linear_mxfp8_sb_tc_split6_b16(
    nc_args_linear_split6 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) { nc_linear_mxfp8_sb_split6_impl<1>(args, x, w_tiles, w_meta, w_fp8, w_scale, w_bf16, o0, o1, o2, o3, o4, o5); }

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_sb_tc_split6_b32(
    nc_args_linear_split6 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2,
    float* __restrict__ o3, float* __restrict__ o4, float* __restrict__ o5
) { nc_linear_mxfp8_sb_split6_impl<2>(args, x, w_tiles, w_meta, w_fp8, w_scale, w_bf16, o0, o1, o2, o3, o4, o5); }

template <int M_TILES>
__device__ __forceinline__ void nc_linear_mxfp8_sb_split4_impl(
    nc_args_linear_split4 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3
) {
    const u32 n_tile = blockIdx.x;
    const u32 n_base = n_tile * 32u;
    const u32 mx_rows = args.d0 + args.d1 + args.d2;
    const u32 total_out = mx_rows + args.d3;
    if (n_base >= total_out) return;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    if (n_base + 32u <= mx_rows) {
        nc_tc_mxfp8_sb_ln_dot<M_TILES>(x, w_tiles, w_meta, w_fp8, w_scale, args.rows, n_tile, n_base, d0, d1, d2, d3);
    } else {
        nc_tc_bf16_tail_mt_dot<M_TILES>(x, w_bf16, args.rows, total_out, args.in_dim, n_base, d0, d1, d2, d3);
    }
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 c0 = n_base + warp * 8u + 2u * t;
    auto store_col = [&](u32 out_col, u32 row, float val) {
        if (out_col >= total_out || row >= args.rows) return;
        float* dst; u32 stride; u32 col = out_col;
        if (col < args.d0) { dst = o0; stride = args.d0; }
        else if ((col -= args.d0) < args.d1) { dst = o1; stride = args.d1; }
        else if ((col -= args.d1) < args.d2) { dst = o2; stride = args.d2; }
        else { col -= args.d2; dst = o3; stride = args.d3; }
        dst[u64(row) * u64(stride) + col] = val;
    };
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        store_col(c0, r0, d0[mt]); store_col(c0 + 1u, r0, d1[mt]);
        store_col(c0, r1, d2[mt]); store_col(c0 + 1u, r1, d3[mt]);
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) kernel_nemochonk_linear_mxfp8_sb_tc_split4_b16(
    nc_args_linear_split4 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3
) { nc_linear_mxfp8_sb_split4_impl<1>(args, x, w_tiles, w_meta, w_fp8, w_scale, w_bf16, o0, o1, o2, o3); }

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_sb_tc_split4_b32(
    nc_args_linear_split4 args, const float* __restrict__ x,
    const nc_sb_tile_k128* __restrict__ w_tiles, const u8* __restrict__ w_meta,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, const u16* __restrict__ w_bf16,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3
) { nc_linear_mxfp8_sb_split4_impl<2>(args, x, w_tiles, w_meta, w_fp8, w_scale, w_bf16, o0, o1, o2, o3); }

// Non-Sb M_TILES=2 (M <= 32) MXFP8 TC dot for K != 3072 (gdp.wo, smqa.wo, dense_w2, shared_w2).
__device__ __forceinline__ void nc_tc_mxfp8_b32_dot(
    const float* __restrict__ x_base,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    u32 nr, u32 N, u32 K, u32 n_base,
    float d0[2], float d1[2], float d2[2], float d3[2]
) {
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 num_blocks_k = K >> 5u;

    __shared__ __align__(16) __nv_bfloat16 s_A[2][32][136];
    __shared__ __align__(16) u8 s_W[2][32][128];
    __shared__ u32 s_S[2][8][32];

    d0[0] = d1[0] = d2[0] = d3[0] = 0.0f;
    d0[1] = d1[1] = d2[1] = d3[1] = 0.0f;

    auto pref_aw = [&](u32 k0, uint4 ra[4], uint4 rw[2]) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 am = idx >> 4u;
            const u32 c8 = idx & 15u;
            const u32 k_off = k0 + (c8 << 3u);
            if (am < nr && k_off < K) {
                const float4* xp = reinterpret_cast<const float4*>(x_base + u64(am) * u64(K) + k_off);
                const float4 f0 = nc_ld_ca_f4(xp);
                const float4 f1 = nc_ld_ca_f4(xp + 1);
                ra[i] = make_uint4(
                    nc_f2_to_bf162_u32(f0.x, f0.y), nc_f2_to_bf162_u32(f0.z, f0.w),
                    nc_f2_to_bf162_u32(f1.x, f1.y), nc_f2_to_bf162_u32(f1.z, f1.w));
            } else {
                ra[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            const u32 wn = idx >> 3u;
            const u32 c16 = idx & 7u;
            const u32 n_abs = n_base + wn;
            const u32 wk = k0 + (c16 << 4u);
            rw[i] = (n_abs < N && wk < K)
                ? nc_ld_cs_u4(reinterpret_cast<const uint4*>(w_fp8 + u64(n_abs) * u64(K) + wk))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_aw = [&](u32 buf, const uint4 ra[4], const uint4 rw[2]) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&s_A[buf][idx >> 4u][(idx & 15u) << 3u]) = ra[i];
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 idx = tid + i * 128u;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3u][(idx & 7u) << 4u]) = rw[i];
        }
    };
    auto pref_s = [&](u32 bk_base, uint2 sv[2]) {
        const u32 sn = tid >> 2u;
        const u32 sc = tid & 3u;
        const u32 n_abs = n_base + sn;
        const u32 bk0 = bk_base + sc * 8u;
        if (n_abs < N && bk0 + 8u <= num_blocks_k) {
            sv[0] = nc_ld_cs_u2(reinterpret_cast<const uint2*>(w_scale + u64(n_abs) * u64(num_blocks_k) + bk0));
        } else if (n_abs < N) {
            u32 w0 = 0u, w1 = 0u;
            for (u32 j = 0u; j < 4u; ++j) {
                if (bk0 + j < num_blocks_k) w0 |= u32(nc_ld_cs_u8(w_scale + u64(n_abs) * u64(num_blocks_k) + bk0 + j)) << (j * 8u);
                if (bk0 + 4u + j < num_blocks_k) w1 |= u32(nc_ld_cs_u8(w_scale + u64(n_abs) * u64(num_blocks_k) + bk0 + 4u + j)) << (j * 8u);
            }
            sv[0] = make_uint2(w0, w1);
        } else {
            sv[0] = make_uint2(0u, 0u);
        }
        sv[1] = make_uint2(0u, 0u);
    };
    auto store_s = [&](u32 sbuf, const uint2 sv[2]) {
        const u32 sn = tid >> 2u;
        const u32 sc = tid & 3u;
        s_S[sbuf][sc * 2u + 0u][sn] = sv[0].x;
        s_S[sbuf][sc * 2u + 1u][sn] = sv[0].y;
    };

    uint4 ra[4], rw[2];
    uint2 rsv[2];
    pref_aw(0u, ra, rw); pref_s(0u, rsv);
    store_aw(0u, ra, rw); store_s(0u, rsv);
    __syncthreads();

    const u32 n_loc = warp * 8u + g;
    for (u32 k0 = 0u, ti = 0u; k0 < K; k0 += 128u, ++ti) {
        const u32 cur = ti & 1u, nxt = cur ^ 1u;
        const u32 sub = ti & 7u, sbuf = (ti >> 3u) & 1u;
        const u32 k_next = k0 + 128u;
        if (k_next < K) {
            pref_aw(k_next, ra, rw);
            if (sub == 7u) pref_s(k_next >> 5u, rsv);
        }
        const u32 bk0 = k0 >> 5u;
        const u32 n_blocks = (bk0 + 4u <= num_blocks_k) ? 4u : (num_blocks_k - bk0);
        const u32 sc_pack = s_S[sbuf][sub][n_loc];
        #pragma unroll
        for (u32 b = 0u; b < 4u; ++b) {
            if (b < n_blocks) {
                const u32 kb = b << 5u;
                const u16* w16 = reinterpret_cast<const u16*>(&s_W[cur][n_loc][kb]);
                const u8 e8 = u8((sc_pack >> (b * 8u)) & 0xFFu);
                u32 b0l, b1l, b0h, b1h;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                if (e8 <= 142u) {
                    const u32 s_bf = nc_ue8m0_to_bf162_rebased(e8);
                    b0l = nc_decode_mx8_pair_rebase(w16[t     ], s_bf);
                    b1l = nc_decode_mx8_pair_rebase(w16[t + 4u], s_bf);
                    b0h = nc_decode_mx8_pair_rebase(w16[t + 8u], s_bf);
                    b1h = nc_decode_mx8_pair_rebase(w16[t + 12u], s_bf);
                } else
#endif
                {
                    const float sc = nc_mxfp8_scale_to_f32(e8);
                    b0l = nc_decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                    b1l = nc_decode_fp8x2_to_bf162_u32(w16[t + 4u], sc);
                    b0h = nc_decode_fp8x2_to_bf162_u32(w16[t + 8u], sc);
                    b1h = nc_decode_fp8x2_to_bf162_u32(w16[t + 12u], sc);
                }
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const u32 mb = u32(mt * 16);
                    const u32 a0l = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][kb + 2u * t     ]);
                    const u32 a1l = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][kb + 2u * t     ]);
                    const u32 a2l = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][kb + 2u * t +  8u]);
                    const u32 a3l = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][kb + 2u * t +  8u]);
                    nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0l, a1l, a2l, a3l, b0l, b1l);
                    const u32 a0h = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][kb + 2u * t + 16u]);
                    const u32 a1h = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][kb + 2u * t + 16u]);
                    const u32 a2h = *reinterpret_cast<const u32*>(&s_A[cur][mb + g     ][kb + 2u * t + 24u]);
                    const u32 a3h = *reinterpret_cast<const u32*>(&s_A[cur][mb + g + 8u][kb + 2u * t + 24u]);
                    nc_mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0h, a1h, a2h, a3h, b0h, b1h);
                }
            }
        }
        if (k_next < K) {
            store_aw(nxt, ra, rw);
            if (sub == 7u) store_s(sbuf ^ 1u, rsv);
            __syncthreads();
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_b32(
    nc_args_linear args, const float* __restrict__ x,
    const u8* __restrict__ w_fp8, const u8* __restrict__ w_scale, float* __restrict__ out
) {
    const u32 n_base = blockIdx.x * 32u;
    if (n_base >= args.out_dim) return;
    float d0[2], d1[2], d2[2], d3[2];
    nc_tc_mxfp8_b32_dot(x, w_fp8, w_scale, args.rows, args.out_dim, args.in_dim, n_base, d0, d1, d2, d3);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        if (col + 1u < args.out_dim) {
            if (r0 < args.rows) *reinterpret_cast<float2*>(&out[u64(r0) * u64(args.out_dim) + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < args.rows) *reinterpret_cast<float2*>(&out[u64(r1) * u64(args.out_dim) + col]) = make_float2(d2[mt], d3[mt]);
        } else if (col < args.out_dim) {
            if (r0 < args.rows) out[u64(r0) * u64(args.out_dim) + col] = d0[mt];
            if (r1 < args.rows) out[u64(r1) * u64(args.out_dim) + col] = d2[mt];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) kernel_nemochonk_linear_mxfp8_wide_write_b32(
    nc_args_linear_wide_write args,
    const float* __restrict__ x,
    const u8* __restrict__ w_fp8,
    const u8* __restrict__ w_scale,
    float* __restrict__ streams,
    const float* __restrict__ extra_update,
    const u16* __restrict__ write_logit,
    const u16* __restrict__ retention_logit
) {
    const u32 n_base = blockIdx.x * 32u;
    if (n_base >= args.out_dim) return;
    float d0[2], d1[2], d2[2], d3[2];
    nc_tc_mxfp8_b32_dot(x, w_fp8, w_scale, args.rows, args.out_dim, args.in_dim, n_base, d0, d1, d2, d3);
    const u32 warp = threadIdx.x >> 5u;
    const u32 lane = threadIdx.x & 31u;
    const u32 g = lane >> 2u;
    const u32 t = lane & 3u;
    const u32 col = n_base + warp * 8u + 2u * t;
    const u32 S = args.num_streams;
    const u32 D = args.out_dim;
    float wf[16], ret[16];
    for (u32 s = 0u; s < S && s < 16u; ++s) {
        wf[s] = 2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s)));
        ret[s] = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s)));
    }
    auto apply_wide = [&](u32 row, u32 c, float val) {
        if (row >= args.rows || c >= D) return;
        float upd = val;
        if (args.has_extra != 0u) upd += __ldg(extra_update + u64(row) * u64(D) + c);
        const u64 base = u64(row) * u64(S) * u64(D) + u64(c);
        for (u32 s = 0u; s < S; ++s) {
            const float ws = (s < 16u) ? wf[s] : (2.0f * nc_sigmoid(nc_bf16_to_f32(__ldg(write_logit + s))));
            const float rs = (s < 16u) ? ret[s] : (1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(__ldg(retention_logit + s))));
            const u64 idx = base + u64(s) * u64(D);
            streams[idx] = fmaf(ws, upd, streams[idx] * rs);
        }
    };
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const u32 r0 = u32(mt * 16) + g;
        const u32 r1 = r0 + 8u;
        apply_wide(r0, col, d0[mt]);
        apply_wide(r0, col + 1u, d1[mt]);
        apply_wide(r1, col, d2[mt]);
        apply_wide(r1, col + 1u, d3[mt]);
    }
}
