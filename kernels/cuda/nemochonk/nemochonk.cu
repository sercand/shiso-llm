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
    const u32 e = (b >> 3u) & 0xFu;
    const u32 m = b & 7u;
    float v;
    if (e == 0u) {
        v = float(m) * 0.001953125f; // m * 2^-9
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        v = (1.0f + float(m) * 0.125f) * exp2f(float(e) - 7.0f);
    }
    return (b & 0x80u) ? -v : v;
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
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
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
        const float w_s = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[s]));
        const float r_s = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[s]));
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

// Deterministic expert grouping planner for prefill passes (`rows >= 32`).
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
    if (threadIdx.x == 0u) {
        const u32 seq_len = args.pos0 + row + 1u;
        if (seq_len > args.topk) {
            const u32 need = (args.stage == 0u) ? args.topk : (args.topk - m_row[1]);
            u32 gt = 0u;
            u32 chosen = 0u;
            for (int b = 2047; b >= 0; --b) {
                const u32 cnt = h_row[b];
                if (gt + cnt < need) {
                    gt += cnt;
                } else {
                    chosen = u32(b);
                    break;
                }
            }
            if (args.stage == 0u) {
                m_row[0] = chosen;
                m_row[1] = gt;
            } else {
                m_row[2] = chosen;
                m_row[3] = gt;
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
