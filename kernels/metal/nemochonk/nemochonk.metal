// NemoChonk. Argument layouts and threadgroup sizes match nemochonk/ops.rs.
// Each 32-lane SIMD group owns the same reduction as the sibling device kernels.
static inline float nc_erf(float x) {
    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float p = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                - 0.284496736f)*t + 0.254829592f)*t;
    return copysign(1.0f - p*exp(-x*x), x);
}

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

static inline float nc_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline ushort nc_f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    uint lsb = (bits >> 16u) & 1u;
    uint rounded = bits + (0x7FFFu + lsb);
    return ushort(rounded >> 16u);
}

static inline float nc_e4m3_to_f32(uint b) {
    const uint e = (b >> 3u) & 0xFu;
    const uint m = b & 7u;
    float v;
    if (e == 0u) {
        v = float(m) * 0.001953125f; // m * 2^-9
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        v = (1.0f + float(m) * 0.125f) * exp2(float(e) - 7.0f);
    }
    return (b & 0x80u) ? -v : v;
}

static inline uchar nc_f32_to_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 24u) & 0x80u;
    float ax = fabs(x);
    if (!(ax > 0.0f)) {
        return uchar(sign);
    }
    if (ax > 448.0f) {
        ax = 448.0f;
    }
    uint abits = as_type<uint>(ax);
    int exp_f32 = int((abits >> 23u) & 0xFFu) - 127;
    uint mant_f32 = abits & 0x7FFFFFu;
    if (exp_f32 < -6) {
        int m = int(rint(ax * 512.0f));
        if (m <= 0) {
            return uchar(sign);
        }
        if (m >= 8) {
            return uchar(sign | 0x08u);
        }
        return uchar(sign | uint(m));
    }
    int e4 = exp_f32 + 7;
    uint lsb = (mant_f32 >> 20u) & 1u;
    uint rounded = mant_f32 + (0x7FFFFu + lsb);
    uint m3 = rounded >> 20u;
    if (m3 == 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        e4 = 15;
        m3 = 6u;
    }
    return uchar(sign | (uint(e4) << 3u) | m3);
}

static inline float nc_ue8m0_to_f32(uint b) {
    if (b == 255u) {
        return 0.0f;
    }
    if (b == 0u) {
        return as_type<float>(0x00400000u); // 2^-127
    }
    return as_type<float>(b << 23u);
}

static inline float nc_pow2_ceil_scale(float amax, float amax_floor) {
    float m = fmax(amax, amax_floor);
    float raw = m * (1.0f / 448.0f);
    if (!(raw > 0.0f)) {
        return 0.0f;
    }
    uint bits = (as_type<uint>(raw) + 0x007FFFFFu) & 0x7F800000u;
    return as_type<float>(bits);
}

static inline float nc_e2m1_to_f32(uint nib) {
    constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
}

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float nc_softplus(float x) {
    return (x > 20.0f) ? x : (x < -9.0f ? exp(x) : log(1.0f + exp(x)));
}

static inline float nc_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanh(x / clamp_scale);
    float r = fmax(0.0f, c);
    return r * r;
}

static inline uint nc_f32_to_ord(float v) {
    if (isnan(v)) {
        return 0u;
    }
    if (v == 0.0f) {
        return 0x80000000u;
    }
    uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static inline float nc_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += simd_shuffle_down(v, offset);
    }
    return v;
}

static inline float nc_warp_sum_all(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += simd_shuffle_xor(v, offset);
    }
    return v;
}

static inline float nc_warp_max_all(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmax(v, simd_shuffle_xor(v, offset));
    }
    return v;
}

// ---- argument blocks -------------------------------------------------------

struct nc_args_embed_wide {
    uint rows;
    uint hidden;
    uint num_streams;
};
static_assert(sizeof(nc_args_embed_wide) == 12, "nc_args_embed_wide layout");

struct nc_args_wide_read {
    uint rows;
    uint hidden;
    uint num_streams;
    float eps;
};
static_assert(sizeof(nc_args_wide_read) == 16, "nc_args_wide_read layout");

struct nc_args_wide_write {
    uint rows;
    uint hidden;
    uint num_streams;
    uint has_extra;
    float max_forget;
};
static_assert(sizeof(nc_args_wide_write) == 20, "nc_args_wide_write layout");

struct nc_args_norm {
    uint rows;
    uint dim;
    float eps;
};
static_assert(sizeof(nc_args_norm) == 12, "nc_args_norm layout");

struct nc_args_count {
    uint count;
};
static_assert(sizeof(nc_args_count) == 4, "nc_args_count layout");

struct nc_args_linear {
    uint rows;
    uint in_dim;
    uint out_dim;
};
static_assert(sizeof(nc_args_linear) == 12, "nc_args_linear layout");

struct nc_args_clamped_relu2 {
    uint count;
    float clamp_scale;
};
static_assert(sizeof(nc_args_clamped_relu2) == 8, "nc_args_clamped_relu2 layout");

struct nc_args_gdp_conv {
    uint rows;
    uint channels;
    uint kernel_size;
};
static_assert(sizeof(nc_args_gdp_conv) == 12, "nc_args_gdp_conv layout");

struct nc_args_gdp_recurrence {
    uint rows;
    uint n_heads;
    uint qk_dim;
    uint v_dim;
    uint num_householder;
    float eps;
    float q_scale;
};
static_assert(sizeof(nc_args_gdp_recurrence) == 28, "nc_args_gdp_recurrence layout");

struct nc_args_gated_norm {
    uint rows;
    uint n_heads;
    uint v_dim;
    float eps;
};
static_assert(sizeof(nc_args_gated_norm) == 16, "nc_args_gated_norm layout");

struct nc_args_idx_q_quant {
    uint rows;
    uint n_heads;
    uint head_dim;
    float weights_scale;
    float amax_floor;
};
static_assert(sizeof(nc_args_idx_q_quant) == 20, "nc_args_idx_q_quant layout");

struct nc_args_idx_k_cache {
    uint rows;
    uint head_dim;
    uint pos0;
    uint kv_cap;
    float eps;
    float amax_floor;
};
static_assert(sizeof(nc_args_idx_k_cache) == 24, "nc_args_idx_k_cache layout");

struct nc_args_idx_scores {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos0;
    uint score_stride;
};
static_assert(sizeof(nc_args_idx_scores) == 20, "nc_args_idx_scores layout");

struct nc_args_idx_topk {
    uint rows;
    uint pos0;
    uint score_stride;
    uint topk;
};
static_assert(sizeof(nc_args_idx_topk) == 16, "nc_args_idx_topk layout");

struct nc_args_mqa_kv_write {
    uint rows;
    uint head_dim;
    uint pos0;
    uint kv_cap;
    float amax_floor;
};
static_assert(sizeof(nc_args_mqa_kv_write) == 20, "nc_args_mqa_kv_write layout");

struct nc_args_mqa_attn {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos0;
    uint topk;
    float scale;
};
static_assert(sizeof(nc_args_mqa_attn) == 24, "nc_args_mqa_attn layout");

struct nc_args_moe_route {
    uint rows;
    uint n_experts;
    uint top_k;
    float routed_scale;
};
static_assert(sizeof(nc_args_moe_route) == 16, "nc_args_moe_route layout");

struct nc_args_moe_plan {
    uint rows;
    uint top_k;
    uint n_experts;
    uint max_items;
};
static_assert(sizeof(nc_args_moe_plan) == 16, "nc_args_moe_plan layout");

struct nc_moe_work_item {
    uint expert;
    uint start;
    uint count;
    uint pad;
};
static_assert(sizeof(nc_moe_work_item) == 16, "nc_moe_work_item layout");

struct nc_args_moe_w1 {
    uint rows;
    uint top_k;
    uint in_dim;
    uint out_dim;
    float clamp_scale;
};
static_assert(sizeof(nc_args_moe_w1) == 20, "nc_args_moe_w1 layout");

struct nc_args_moe_w2 {
    uint rows;
    uint top_k;
    uint in_dim;
    uint out_dim;
};
static_assert(sizeof(nc_args_moe_w2) == 16, "nc_args_moe_w2 layout");

struct nc_args_argmax {
    uint rows;
    uint vocab;
};
static_assert(sizeof(nc_args_argmax) == 8, "nc_args_argmax layout");

struct nc_args_embed_f32 {
    uint rows;
    uint hidden;
};
static_assert(sizeof(nc_args_embed_f32) == 8, "nc_args_embed_f32 layout");

struct nc_args_suppress {
    uint rows;
    uint vocab;
    uint n_suppressed;
};
static_assert(sizeof(nc_args_suppress) == 12, "nc_args_suppress layout");

struct nc_args_mqa_attn_splitk {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos0;
    uint topk;
    uint splits;
    float scale;
};
static_assert(sizeof(nc_args_mqa_attn_splitk) == 28, "nc_args_mqa_attn_splitk layout");

struct nc_args_mqa_splitk_reduce {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint splits;
};
static_assert(sizeof(nc_args_mqa_splitk_reduce) == 16, "nc_args_mqa_splitk_reduce layout");

struct nc_args_idx_topk_mb {
    uint rows;
    uint pos0;
    uint score_stride;
    uint topk;
    uint stage;
};
static_assert(sizeof(nc_args_idx_topk_mb) == 20, "nc_args_idx_topk_mb layout");

struct nc_args_vit_rope2d {
    uint grid_h;
    uint grid_w;
    uint n_heads;
    uint head_dim;
    float theta;
};
static_assert(sizeof(nc_args_vit_rope2d) == 20, "nc_args_vit_rope2d layout");

struct nc_args_vit_attn {
    uint rows;
    uint n_heads;
    uint head_dim;
    float scale;
};
static_assert(sizeof(nc_args_vit_attn) == 16, "nc_args_vit_attn layout");

struct nc_args_vit_merge {
    uint grid_h;
    uint grid_w;
    uint dim;
    uint merge;
};
static_assert(sizeof(nc_args_vit_merge) == 16, "nc_args_vit_merge layout");

struct nc_args_vit_gelu {
    uint count;
    uint tanh_approx;
};
static_assert(sizeof(nc_args_vit_gelu) == 8, "nc_args_vit_gelu layout");

// ---- 1. embedding & wide residual streams ----------------------------------

kernel void kernel_nemochonk_embed_wide_bf16(
    constant nc_args_embed_wide& args [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const ushort* embed [[buffer(2)]],
    device float* streams [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const ulong tok = ulong(tokens[row]);
    const float val = nc_bf16_to_f32(embed[tok * ulong(args.hidden) + d]);
    const ulong row_base = ulong(row) * ulong(args.num_streams) * ulong(args.hidden);
    for (uint s = 0u; s < args.num_streams; ++s) {
        streams[row_base + ulong(s) * ulong(args.hidden) + d] = val;
    }
}

kernel void kernel_nemochonk_wide_read_rmsnorm_bf16(
    constant nc_args_wide_read& args [[buffer(0)]],
    device const float* streams [[buffer(1)]],
    device const ushort* read_logit [[buffer(2)]],
    device const ushort* norm_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    threadgroup float s_factors[NC_MAX_STREAMS];
    threadgroup float s_partial[8];
    if (tid < args.num_streams && tid < NC_MAX_STREAMS) {
        s_factors[tid] = nc_sigmoid(nc_bf16_to_f32(read_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row_base = ulong(row) * ulong(args.num_streams) * ulong(args.hidden);
    float ss = 0.0f;
    for (uint d = tid; d < args.hidden; d += blockDim.x) {
        float mix = 0.0f;
        for (uint s = 0u; s < args.num_streams; ++s) {
            mix = fma(s_factors[s], streams[row_base + ulong(s) * ulong(args.hidden) + d], mix);
        }
        ss = fma(mix, mix, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_partial[warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        float sum = (lane < (blockDim.x >> 5u)) ? s_partial[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) {
            s_partial[0] = rsqrt(sum / float(args.hidden) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_partial[0];

    device float* dst = out + ulong(row) * ulong(args.hidden);
    for (uint d = tid; d < args.hidden; d += blockDim.x) {
        float mix = 0.0f;
        for (uint s = 0u; s < args.num_streams; ++s) {
            mix = fma(s_factors[s], streams[row_base + ulong(s) * ulong(args.hidden) + d], mix);
        }
        dst[d] = mix * inv_rms * nc_bf16_to_f32(norm_w[d]);
    }
}

kernel void kernel_nemochonk_wide_write_f32(
    constant nc_args_wide_write& args [[buffer(0)]],
    device float* streams [[buffer(1)]],
    device const float* update [[buffer(2)]],
    device const float* extra_update [[buffer(3)]],
    device const ushort* write_logit [[buffer(4)]],
    device const ushort* retention_logit [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const ulong idx = ulong(row) * ulong(args.hidden) + d;
    float u = update[idx];
    if (args.has_extra != 0u) {
        u += extra_update[idx];
    }
    const ulong row_base = ulong(row) * ulong(args.num_streams) * ulong(args.hidden);
    for (uint s = 0u; s < args.num_streams; ++s) {
        const float w_s = 2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[s]));
        const float r_s = 1.0f - args.max_forget * nc_sigmoid(-nc_bf16_to_f32(retention_logit[s]));
        device float* ptr = streams + row_base + ulong(s) * ulong(args.hidden) + d;
        *ptr = fma(u, w_s, (*ptr) * r_s);
    }
}

// ---- 2. standalone norms, casts, activations -------------------------------

kernel void kernel_nemochonk_rmsnorm_bf16(
    constant nc_args_norm& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_partial[8];

    device const float* src = x + ulong(row) * ulong(args.dim);
    float ss = 0.0f;
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        float v = src[d];
        ss = fma(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_partial[warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float sum = (lane < (blockDim.x >> 5u)) ? s_partial[lane] : 0.0f;
        sum = nc_warp_sum(sum);
        if (lane == 0u) {
            s_partial[0] = rsqrt(sum / float(args.dim) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_partial[0];

    device float* dst = out + ulong(row) * ulong(args.dim);
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = src[d] * inv_rms * nc_bf16_to_f32(w[d]);
    }
}

kernel void kernel_nemochonk_layernorm_bf16(
    constant nc_args_norm& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device const ushort* b [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];

    device const float* src = x + ulong(row) * ulong(args.dim);
    float sum_local = 0.0f;
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        sum_local += src[d];
    }
    sum_local = nc_warp_sum(sum_local);
    if (lane == 0u) {
        s_sum[warp] = sum_local;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float total = (lane < (blockDim.x >> 5u)) ? s_sum[lane] : 0.0f;
        total = nc_warp_sum(total);
        if (lane == 0u) {
            s_sum[0] = total / float(args.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_sum[0];

    float var_local = 0.0f;
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        float diff = src[d] - mean;
        var_local = fma(diff, diff, var_local);
    }
    var_local = nc_warp_sum(var_local);
    if (lane == 0u) {
        s_sq[warp] = var_local;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float total = (lane < (blockDim.x >> 5u)) ? s_sq[lane] : 0.0f;
        total = nc_warp_sum(total);
        if (lane == 0u) {
            s_sq[0] = rsqrt(total / float(args.dim) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = s_sq[0];

    device float* dst = out + ulong(row) * ulong(args.dim);
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = (src[d] - mean) * rstd * nc_bf16_to_f32(w[d]) + nc_bf16_to_f32(b[d]);
    }
}

kernel void kernel_nemochonk_f32_to_bf16(
    constant nc_args_count& args [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device ushort* dst [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        dst[i] = nc_f32_to_bf16(src[i]);
    }
}

kernel void kernel_nemochonk_clamped_relu2_f32(
    constant nc_args_clamped_relu2& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = nc_clamped_relu2(x[i], args.clamp_scale);
    }
}

// ---- 3. vectorized BF16 linear projection ----------------------------------
// 4 warps/block, 1 output row per warp, up to 4 activation rows per block.
// Vectorized 128-bit weight loads (8 BF16 elements per lane per step) when
// `in_dim % 8 == 0`, with exact scalar tail fallback for arbitrary test widths.

kernel void kernel_nemochonk_linear_bf16(
    constant nc_args_linear& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint out_row = blockIdx.x * NC_MV_WARPS + warp;
    const uint row0 = blockIdx.y * 4u;
    if (out_row >= args.out_dim || row0 >= args.rows) {
        return;
    }
    const uint nr = (args.rows - row0 < 4u) ? (args.rows - row0) : 4u;

    device const ushort* w_row = w + ulong(out_row) * ulong(args.in_dim);
    device const float* x0 = x + ulong(row0) * ulong(args.in_dim);
    device const float* x1 = (nr > 1u) ? (x0 + ulong(args.in_dim)) : x0;
    device const float* x2 = (nr > 2u) ? (x0 + ulong(2u) * ulong(args.in_dim)) : x0;
    device const float* x3 = (nr > 3u) ? (x0 + ulong(3u) * ulong(args.in_dim)) : x0;

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;

    const uint vec_end = args.in_dim & ~7u;
    if ((args.in_dim & 7u) == 0u) {
        for (uint k = lane * 8u; k < vec_end; k += 256u) {
            const uint4 wv = *reinterpret_cast<device const uint4*>(w_row + k);
            const float w0 = nc_bf16_to_f32(ushort(wv.x & 0xFFFFu));
            const float w1 = nc_bf16_to_f32(ushort(wv.x >> 16u));
            const float w2 = nc_bf16_to_f32(ushort(wv.y & 0xFFFFu));
            const float w3 = nc_bf16_to_f32(ushort(wv.y >> 16u));
            const float w4 = nc_bf16_to_f32(ushort(wv.z & 0xFFFFu));
            const float w5 = nc_bf16_to_f32(ushort(wv.z >> 16u));
            const float w6 = nc_bf16_to_f32(ushort(wv.w & 0xFFFFu));
            const float w7 = nc_bf16_to_f32(ushort(wv.w >> 16u));

            {
                const float4 v0 = *reinterpret_cast<device const float4*>(x0 + k);
                const float4 v1 = *reinterpret_cast<device const float4*>(x0 + k + 4u);
                a0 = fma(v0.x, w0, a0);
                a0 = fma(v0.y, w1, a0);
                a0 = fma(v0.z, w2, a0);
                a0 = fma(v0.w, w3, a0);
                a0 = fma(v1.x, w4, a0);
                a0 = fma(v1.y, w5, a0);
                a0 = fma(v1.z, w6, a0);
                a0 = fma(v1.w, w7, a0);
            }
            if (nr > 1u) {
                const float4 v0 = *reinterpret_cast<device const float4*>(x1 + k);
                const float4 v1 = *reinterpret_cast<device const float4*>(x1 + k + 4u);
                a1 = fma(v0.x, w0, a1);
                a1 = fma(v0.y, w1, a1);
                a1 = fma(v0.z, w2, a1);
                a1 = fma(v0.w, w3, a1);
                a1 = fma(v1.x, w4, a1);
                a1 = fma(v1.y, w5, a1);
                a1 = fma(v1.z, w6, a1);
                a1 = fma(v1.w, w7, a1);
            }
            if (nr > 2u) {
                const float4 v0 = *reinterpret_cast<device const float4*>(x2 + k);
                const float4 v1 = *reinterpret_cast<device const float4*>(x2 + k + 4u);
                a2 = fma(v0.x, w0, a2);
                a2 = fma(v0.y, w1, a2);
                a2 = fma(v0.z, w2, a2);
                a2 = fma(v0.w, w3, a2);
                a2 = fma(v1.x, w4, a2);
                a2 = fma(v1.y, w5, a2);
                a2 = fma(v1.z, w6, a2);
                a2 = fma(v1.w, w7, a2);
            }
            if (nr > 3u) {
                const float4 v0 = *reinterpret_cast<device const float4*>(x3 + k);
                const float4 v1 = *reinterpret_cast<device const float4*>(x3 + k + 4u);
                a3 = fma(v0.x, w0, a3);
                a3 = fma(v0.y, w1, a3);
                a3 = fma(v0.z, w2, a3);
                a3 = fma(v0.w, w3, a3);
                a3 = fma(v1.x, w4, a3);
                a3 = fma(v1.y, w5, a3);
                a3 = fma(v1.z, w6, a3);
                a3 = fma(v1.w, w7, a3);
            }
        }
        for (uint k = vec_end + lane; k < args.in_dim; k += 32u) {
            const float wv = nc_bf16_to_f32(w_row[k]);
            a0 = fma(x0[k], wv, a0);
            if (nr > 1u) a1 = fma(x1[k], wv, a1);
            if (nr > 2u) a2 = fma(x2[k], wv, a2);
            if (nr > 3u) a3 = fma(x3[k], wv, a3);
        }
    } else {
        for (uint k = lane; k < args.in_dim; k += 32u) {
            const float wv = nc_bf16_to_f32(w_row[k]);
            a0 = fma(x0[k], wv, a0);
            if (nr > 1u) a1 = fma(x1[k], wv, a1);
            if (nr > 2u) a2 = fma(x2[k], wv, a2);
            if (nr > 3u) a3 = fma(x3[k], wv, a3);
        }
    }

    a0 = nc_warp_sum(a0);
    if (nr > 1u) a1 = nc_warp_sum(a1);
    if (nr > 2u) a2 = nc_warp_sum(a2);
    if (nr > 3u) a3 = nc_warp_sum(a3);

    if (lane == 0u) {
        out[ulong(row0) * ulong(args.out_dim) + out_row] = a0;
        if (nr > 1u) out[ulong(row0 + 1u) * ulong(args.out_dim) + out_row] = a1;
        if (nr > 2u) out[ulong(row0 + 2u) * ulong(args.out_dim) + out_row] = a2;
        if (nr > 3u) out[ulong(row0 + 3u) * ulong(args.out_dim) + out_row] = a3;
    }
}

// ---- 4. Gated DeltaProduct (GDP) kernels -----------------------------------

kernel void kernel_nemochonk_gdp_conv1d_silu(
    constant nc_args_gdp_conv& args [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* dst [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= args.channels) {
        return;
    }
    const uint k = args.kernel_size;
    const uint lags = k - 1u;

    // Load weights and lags into registers (k <= NC_MAX_CONV_K).
    float wt[NC_MAX_CONV_K];
    float st[NC_MAX_CONV_K];
    device const ushort* w_row = w + ulong(c) * ulong(k);
    for (uint j = 0u; j < NC_MAX_CONV_K; ++j) {
        wt[j] = (j < k) ? nc_bf16_to_f32(w_row[j]) : 0.0f;
        st[j] = (j < lags) ? state[ulong(j) * ulong(args.channels) + c] : 0.0f;
    }

    for (uint t = 0u; t < args.rows; ++t) {
        const float xv = src[ulong(t) * ulong(args.channels) + c];
        float acc = 0.0f;
        for (uint j = 0u; j < NC_MAX_CONV_K; ++j) {
            if (j < lags) {
                acc = fma(st[j], wt[j], acc);
            } else if (j == lags) {
                acc = fma(xv, wt[j], acc);
            }
        }
        dst[ulong(t) * ulong(args.channels) + c] = nc_silu(acc);

        // Shift lag window left and append current raw input xv.
        for (uint j = 0u; j < NC_MAX_CONV_K - 1u; ++j) {
            if (j + 1u < lags) {
                st[j] = st[j + 1u];
            } else if (j + 1u == lags) {
                st[j] = xv;
            }
        }
    }

    for (uint j = 0u; j < NC_MAX_CONV_K; ++j) {
        if (j < lags) {
            state[ulong(j) * ulong(args.channels) + c] = st[j];
        }
    }
}

// One warp owns one `(head, v_row)` row of the `[n_heads, v_dim, qk_dim]` f32
// recurrent state (up to qk_dim = 256 -> 8 floats/lane in registers).
// Grid: (v_dim.div_ceil(4), n_heads, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_gdp_recurrence(
    constant nc_args_gdp_recurrence& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* decay_in [[buffer(4)]],
    device const float* beta_in [[buffer(5)]],
    device const ushort* a_log [[buffer(6)]],
    device const ushort* dt_bias [[buffer(7)]],
    device float* state [[buffer(8)]],
    device float* out [[buffer(9)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint v_row = blockIdx.x * 4u + warp;
    const uint h = blockIdx.y;
    if (h >= args.n_heads || v_row >= args.v_dim) {
        return;
    }

    const uint K = args.qk_dim;
    const uint V = args.v_dim;
    const uint H = args.n_heads;
    const uint U = args.num_householder;
    const float neg_exp_a = -exp(nc_bf16_to_f32(a_log[h]));
    const float bias_h = nc_bf16_to_f32(dt_bias[h]);

    device float* s_ptr = state + (ulong(h) * ulong(V) + ulong(v_row)) * ulong(K);

    // Up to 256 key dims = 8 elements per warp lane in registers.
    float s_reg[8];
    for (uint c = 0u; c < 8u; ++c) {
        const uint idx = c * 32u + lane;
        s_reg[c] = (idx < K) ? s_ptr[idx] : 0.0f;
    }

    for (uint t = 0u; t < args.rows; ++t) {
        const float d_logit = decay_in[ulong(t) * ulong(H) + h];
        const float log_g = neg_exp_a * nc_softplus(d_logit + bias_h);
        const float decay = exp(log_g);

        // Apply decay ONCE at the start of token t (Householder step u == 0).
        for (uint c = 0u; c < 8u; ++c) {
            s_reg[c] *= decay;
        }

        // Apply num_householder delta-rule updates sequentially.
        const ulong kv_tok_h = ulong(t) * ulong(H) + ulong(h);
        for (uint u = 0u; u < U; ++u) {
            device const float* k_ptr = k + (kv_tok_h * ulong(U) + ulong(u)) * ulong(K);
            float k_reg[8];
            float k_ss = 0.0f;
            for (uint c = 0u; c < 8u; ++c) {
                const uint idx = c * 32u + lane;
                float kv = (idx < K) ? k_ptr[idx] : 0.0f;
                k_reg[c] = kv;
                k_ss = fma(kv, kv, k_ss);
            }
            const float k_inv = rsqrt(nc_warp_sum_all(k_ss) + args.eps);

            float pred_v = 0.0f;
            for (uint c = 0u; c < 8u; ++c) {
                k_reg[c] *= k_inv;
                pred_v = fma(s_reg[c], k_reg[c], pred_v);
            }
            pred_v = nc_warp_sum_all(pred_v);

            const float v_val = v[(kv_tok_h * ulong(U) + ulong(u)) * ulong(V) + v_row];
            const float beta = nc_sigmoid(beta_in[kv_tok_h * ulong(U) + ulong(u)]);
            const float delta = beta * (v_val - pred_v);

            for (uint c = 0u; c < 8u; ++c) {
                s_reg[c] = fma(delta, k_reg[c], s_reg[c]);
            }
        }

        // Read state with L2-normalized, scaled query q[t, h, :].
        device const float* q_ptr = q + kv_tok_h * ulong(K);
        float q_reg[8];
        float q_ss = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            const uint idx = c * 32u + lane;
            float qv = (idx < K) ? q_ptr[idx] : 0.0f;
            q_reg[c] = qv;
            q_ss = fma(qv, qv, q_ss);
        }
        const float q_inv = rsqrt(nc_warp_sum_all(q_ss) + args.eps) * args.q_scale;

        float o_val = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            o_val = fma(s_reg[c], q_reg[c] * q_inv, o_val);
        }
        o_val = nc_warp_sum(o_val);
        if (lane == 0u) {
            out[kv_tok_h * ulong(V) + v_row] = o_val;
        }
    }

    for (uint c = 0u; c < 8u; ++c) {
        const uint idx = c * 32u + lane;
        if (idx < K) {
            s_ptr[idx] = s_reg[c];
        }
    }
}

// Grouped RMSNorm with `norm_before_gate = false` and SiLU gate:
// y[g] = RMSNorm(x[g] * silu(gate[g])) * w[g]
// Grid: (n_heads.div_ceil(4), rows, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_gdp_gated_rmsnorm_bf16(
    constant nc_args_gated_norm& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const ushort* w [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint h = blockIdx.x * 4u + warp;
    const uint row = blockIdx.y;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }

    const ulong base = (ulong(row) * ulong(args.n_heads) + ulong(h)) * ulong(args.v_dim);
    const uint w_base = h * args.v_dim;
    float ss = 0.0f;
    for (uint d = lane; d < args.v_dim; d += 32u) {
        const float xg = x[base + d] * nc_silu(gate[base + d]);
        ss = fma(xg, xg, ss);
    }
    const float inv_rms = rsqrt(nc_warp_sum_all(ss) / float(args.v_dim) + args.eps);
    for (uint d = lane; d < args.v_dim; d += 32u) {
        const float xg = x[base + d] * nc_silu(gate[base + d]);
        out[base + d] = xg * inv_rms * nc_bf16_to_f32(w[w_base + d]);
    }
}

// ---- 5. DSA FP8 indexer & Sparse MQA FP8 attention -------------------------

// Grid: (n_heads, rows, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_idx_q_quant(
    constant nc_args_idx_q_quant& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device uchar* q_fp8 [[buffer(3)]],
    device float* weights_out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_max[4];

    const ulong base = (ulong(row) * ulong(args.n_heads) + ulong(h)) * ulong(args.head_dim);
    float amax = 0.0f;
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        amax = fmax(amax, fabs(q[base + d]));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) {
        s_max[warp] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_max[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) {
            s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = s_max[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        q_fp8[base + d] = nc_f32_to_e4m3(q[base + d] * inv_scale);
    }
    if (tid == 0u) {
        const ulong w_idx = ulong(row) * ulong(args.n_heads) + ulong(h);
        weights_out[w_idx] = weights[w_idx] * scale * args.weights_scale;
    }
}

// LayerNorm(k) -> BF16 rounding -> UE8M0 FP8 quant -> store into [kv_cap, head_dim + 4].
// Grid: (rows, 1, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_idx_k_cache_write(
    constant nc_args_idx_k_cache& args [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const ushort* norm_w [[buffer(2)]],
    device const ushort* norm_b [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_buf[4];
    threadgroup float s_norm[256];

    device const float* src = k + ulong(row) * ulong(args.head_dim);
    float sum_v = 0.0f;
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        sum_v += src[d];
    }
    sum_v = nc_warp_sum(sum_v);
    if (lane == 0u) {
        s_buf[warp] = sum_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_buf[0] = tot / float(args.head_dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_buf[0];

    float var_v = 0.0f;
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        float diff = src[d] - mean;
        var_v = fma(diff, diff, var_v);
    }
    var_v = nc_warp_sum(var_v);
    if (lane == 0u) {
        s_buf[warp] = var_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_buf[0] = rsqrt(tot / float(args.head_dim) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = s_buf[0];

    float amax = 0.0f;
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        float y = (src[d] - mean) * rstd * nc_bf16_to_f32(norm_w[d]) + nc_bf16_to_f32(norm_b[d]);
        // Match the reference BF16 rounding before FP8 cache quantization.
        y = nc_bf16_to_f32(nc_f32_to_bf16(y));
        s_norm[d] = y;
        amax = fmax(amax, fabs(y));
    }
    amax = nc_warp_max_all(amax);
    if (lane == 0u) {
        s_buf[warp] = amax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float m = (lane < (blockDim.x >> 5u)) ? s_buf[lane] : 0.0f;
        m = nc_warp_max_all(m);
        if (lane == 0u) {
            s_buf[0] = nc_pow2_ceil_scale(m, args.amax_floor);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = s_buf[0];
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    const ulong row_stride = ulong(args.head_dim) + 4u;
    device uchar* dst = k_cache + ulong(slot) * row_stride;
    for (uint d = tid; d < args.head_dim; d += blockDim.x) {
        dst[d] = nc_f32_to_e4m3(s_norm[d] * inv_scale);
    }
    if (tid == 0u) {
        *reinterpret_cast<device float*>(dst + args.head_dim) = scale;
    }
}

// Compute causal FP8 indexer scores:
// score(row, j) = sum_{h=0..n_heads-1} weights[row, h] * relu(dot(q_fp8[row, h], k_fp8[j])) * k_scale[j]
// Fast path for `head_dim == 128 && n_heads <= 16`: caches `q_fp8` and `weights` in shared memory
// and processes 16 keys per block (4 warps x 4 keys/warp) using aligned 32-bit loads.
// Grid: (score_stride.div_ceil(16), rows, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_idx_scores(
    constant nc_args_idx_scores& args [[buffer(0)]],
    device const uchar* q_fp8 [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const uchar* k_cache [[buffer(3)]],
    device float* scores [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const uint seq_len = args.pos0 + row + 1u;
    const uint D = args.head_dim;
    const uint H = args.n_heads;
    const ulong k_stride = ulong(D) + 4u;
    device const uchar* q_row = q_fp8 + ulong(row) * ulong(H) * ulong(D);
    device const float* w_row = weights + ulong(row) * ulong(H);
    const uint block_key0 = blockIdx.x * 16u;
    if (block_key0 >= seq_len) {
        return;
    }

    if (D == 128u && H <= NC_MAX_IDX_HEADS) {
        threadgroup uint s_q32[NC_MAX_IDX_HEADS * 32u];
        threadgroup float s_w[NC_MAX_IDX_HEADS];
        const uint total_q32 = H * 32u;
        for (uint i = tid; i < total_q32; i += blockDim.x) {
            s_q32[i] = *reinterpret_cast<device const uint*>(q_row + ulong(i) * 4u);
        }
        if (tid < H) {
            s_w[tid] = w_row[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rep = 0u; rep < 4u; ++rep) {
            const uint key_idx = block_key0 + rep * 4u + warp;
            if (key_idx >= seq_len) {
                continue;
            }
            device const uchar* k_row = k_cache + ulong(key_idx) * k_stride;
            const float k_scale = *reinterpret_cast<device const float*>(k_row + 128u);
            const uint k4 = *reinterpret_cast<device const uint*>(k_row + lane * 4u);
            const float k0 = nc_e4m3_to_f32(k4 & 0xFFu);
            const float k1 = nc_e4m3_to_f32((k4 >> 8u) & 0xFFu);
            const float k2 = nc_e4m3_to_f32((k4 >> 16u) & 0xFFu);
            const float k3 = nc_e4m3_to_f32(k4 >> 24u);

            float total = 0.0f;
            for (uint h = 0u; h < H; ++h) {
                const uint q4 = s_q32[h * 32u + lane];
                float dot = nc_e4m3_to_f32(q4 & 0xFFu) * k0;
                dot = fma(nc_e4m3_to_f32((q4 >> 8u) & 0xFFu), k1, dot);
                dot = fma(nc_e4m3_to_f32((q4 >> 16u) & 0xFFu), k2, dot);
                dot = fma(nc_e4m3_to_f32(q4 >> 24u), k3, dot);
                dot = nc_warp_sum(dot);
                if (lane == 0u) {
                    total = fma(s_w[h], fmax(0.0f, dot) * k_scale, total);
                }
            }
            if (lane == 0u) {
                scores[ulong(row) * ulong(args.score_stride) + key_idx] = total;
            }
        }
        return;
    }

    // Generic fallback for arbitrary head_dim / n_heads.
    for (uint rep = 0u; rep < 4u; ++rep) {
        const uint key_idx = block_key0 + rep * 4u + warp;
        if (key_idx >= seq_len) {
            continue;
        }
        device const uchar* k_row = k_cache + ulong(key_idx) * k_stride;
        const float k_scale = *reinterpret_cast<device const float*>(k_row + D);
        float k_reg[8];
        for (uint c = 0u; c < 8u; ++c) {
            const uint idx = c * 32u + lane;
            k_reg[c] = (idx < D) ? nc_e4m3_to_f32(k_row[idx]) : 0.0f;
        }
        float total = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            device const uchar* qh = q_row + ulong(h) * ulong(D);
            float dot = 0.0f;
            for (uint c = 0u; c < 8u; ++c) {
                const uint idx = c * 32u + lane;
                if (idx < D) {
                    dot = fma(nc_e4m3_to_f32(qh[idx]), k_reg[c], dot);
                }
            }
            dot = nc_warp_sum(dot);
            if (lane == 0u) {
                total = fma(w_row[h], fmax(0.0f, dot) * k_scale, total);
            }
        }
        if (lane == 0u) {
            scores[ulong(row) * ulong(args.score_stride) + key_idx] = total;
        }
    }
}

// Deterministic 4-pass 8-bit radix top-k selection over `scores[row, 0..seq_len]`.
// Ties are broken strictly by lowest key index `j`.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_select(
    constant nc_args_idx_topk& args [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device int* topk_out [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint seq_len = args.pos0 + row + 1u;
    device int* dst = topk_out + ulong(row) * ulong(args.topk);

    if (seq_len <= args.topk) {
        for (uint j = tid; j < args.topk; j += blockDim.x) {
            dst[j] = (j < seq_len) ? int(j) : -1;
        }
        return;
    }

    device const float* row_scores = scores + ulong(row) * ulong(args.score_stride);
    threadgroup uint hist[256];
    threadgroup uint s_prefix;
    threadgroup uint s_remaining;

    if (tid == 0u) {
        s_prefix = 0u;
        s_remaining = args.topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint prefix_mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        const uint cur_prefix = s_prefix;

        hist[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = tid; j < seq_len; j += blockDim.x) {
            const uint ord = nc_f32_to_ord(row_scores[j]);
            if ((ord & prefix_mask) == cur_prefix) {
                atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&hist[(ord >> shift) & 0xFFu]), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = s_remaining;
            uint chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint cnt = hist[b];
                if (cnt < rem) {
                    rem -= cnt;
                } else {
                    chosen = uint(b);
                    break;
                }
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thresh = s_prefix;
    const uint eq_keep = s_remaining;
    const uint total_gt = args.topk - eq_keep;

    // Deterministic chunked block-prefix scan for output emission (no atomics).
    threadgroup uint s_gt_warp[8];
    threadgroup uint s_eq_warp[8];
    threadgroup uint s_gt_base;
    threadgroup uint s_eq_base;
    if (tid == 0u) {
        s_gt_base = 0u;
        s_eq_base = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);

    for (uint base = 0u; base < seq_len; base += blockDim.x) {
        const uint j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < seq_len) {
            const uint ord = nc_f32_to_ord(row_scores[j]);
            is_gt = (ord > thresh);
            is_eq = (ord == thresh);
        }

        const uint gt_ballot = uint(ulong(simd_vote::vote_t(simd_ballot(is_gt))));
        const uint eq_ballot = uint(ulong(simd_vote::vote_t(simd_ballot(is_eq))));
        const uint gt_in_warp = popcount(gt_ballot & lower_mask);
        const uint eq_in_warp = popcount(eq_ballot & lower_mask);
        if (lane == 31u) {
            s_gt_warp[warp] = popcount(gt_ballot);
            s_eq_warp[warp] = popcount(eq_ballot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint g_sum = 0u;
            uint e_sum = 0u;
            for (uint w = 0u; w < 8u; ++w) {
                uint gc = s_gt_warp[w];
                uint ec = s_eq_warp[w];
                s_gt_warp[w] = g_sum;
                s_eq_warp[w] = e_sum;
                g_sum += gc;
                e_sum += ec;
            }
            hist[0] = g_sum;
            hist[1] = e_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gt_pos = s_gt_base + s_gt_warp[warp] + gt_in_warp;
        const uint eq_pos = s_eq_base + s_eq_warp[warp] + eq_in_warp;
        if (is_gt && gt_pos < total_gt) {
            dst[gt_pos] = int(j);
        } else if (is_eq && eq_pos < eq_keep) {
            dst[total_gt + eq_pos] = int(j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            s_gt_base += hist[0];
            s_eq_base += hist[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Write 528-byte FP8 MQA KV cache rows:
// `[K0 e4m3(128) | K1 e4m3(128) | V0 e4m3(128) | V1 e4m3(128) | 4 f32 scales]`
// Grid: (rows, 1, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_mqa_fp8_kv_write(
    constant nc_args_mqa_kv_write& args [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device uchar* kv_cache [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const uint tid = threadIdx.x; // 0..127 = group size 128
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_max[4];

    const uint D = args.head_dim; // 256
    const uint G = 128u;
    device uchar* dst = kv_cache + ulong(slot) * ulong(NC_FP8_KV_ROW_BYTES);
    device float* scales = reinterpret_cast<device float*>(dst + 2u * D);

    for (uint part = 0u; part < 2u; ++part) {
        device const float* src = (part == 0u ? k : v) + ulong(row) * ulong(D);
        for (uint g = 0u; g < 2u; ++g) {
            const float val = src[g * G + tid];
            float amax = nc_warp_max_all(fabs(val));
            if (lane == 0u) {
                s_max[warp] = amax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float m = (lane < 4u) ? s_max[lane] : 0.0f;
                m = nc_warp_max_all(m);
                if (lane == 0u) {
                    s_max[0] = nc_pow2_ceil_scale(m, args.amax_floor);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float scale = s_max[0];
            const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
            dst[part * D + g * G + tid] = nc_f32_to_e4m3(val * inv_scale);
            if (tid == 0u) {
                scales[part * 2u + g] = scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Sparse MQA attention over 528-byte FP8 KV cache rows (head_dim = 256, 1 KV head).
// When `seq_len <= topk`, attends to all causal keys `0..seq_len` directly;
// otherwise attends to `topk_indices[row, 0..topk]`.
// One warp per (row, head) -> 8 floats/lane in registers.
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
kernel void kernel_nemochonk_mqa_fp8_attn(
    constant nc_args_mqa_attn& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const uchar* kv_cache [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    const uint lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }

    const uint seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const uint n_steps = dense ? seq_len : args.topk;

    device const float* q_ptr = q + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    device const int* idx_row = topk_indices + ulong(row) * ulong(args.topk);

    float q0[4];
    float q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = 0u; c < 4u; ++c) {
        q0[c] = q_ptr[c * 32u + lane];
        q1[c] = q_ptr[128u + c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint step = 0u; step < n_steps; ++step) {
        const int key_idx = dense ? int(step) : idx_row[step];
        if (key_idx < 0 || uint(key_idx) >= seq_len) {
            continue;
        }
        device const uchar* kv_row = kv_cache + ulong(key_idx) * ulong(NC_FP8_KV_ROW_BYTES);
        device const float* sc = reinterpret_cast<device const float*>(kv_row + 512u);
        const float sk0 = sc[0];
        const float sk1 = sc[1];
        const float sv0 = sc[2];
        const float sv1 = sc[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint o = c * 32u + lane;
            dot0 = fma(q0[c], nc_e4m3_to_f32(kv_row[o]), dot0);
            dot1 = fma(q1[c], nc_e4m3_to_f32(kv_row[128u + o]), dot1);
        }
        dot0 = nc_warp_sum_all(dot0);
        dot1 = nc_warp_sum_all(dot1);
        const float score = (dot0 * sk0 + dot1 * sk1) * args.scale;

        const float m_new = fmax(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float pv0 = p * sv0;
        const float pv1 = p * sv1;
        for (uint c = 0u; c < 4u; ++c) {
            const uint o = c * 32u + lane;
            acc0[c] = fma(pv0, nc_e4m3_to_f32(kv_row[256u + o]), acc0[c] * alpha);
            acc1[c] = fma(pv1, nc_e4m3_to_f32(kv_row[384u + o]), acc1[c] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* out_ptr = out + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    for (uint c = 0u; c < 4u; ++c) {
        const uint o = c * 32u + lane;
        out_ptr[o] = acc0[c] * inv_l;
        out_ptr[128u + o] = acc1[c] * inv_l;
    }
}

// ---- 6. MoE routing & MXFP4 routed experts ---------------------------------

// Normalized-sigmoid routing with score-space load-balancing bias.
// Ties break by lowest expert index.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_moe_route_sigmoid_bias(
    constant nc_args_moe_route& args [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device int* topk_ids [[buffer(3)]],
    device float* topk_weights [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    threadgroup float s_scores[NC_MAX_EXPERTS];
    threadgroup float s_keys[NC_MAX_EXPERTS];
    threadgroup float s_wval[8];
    threadgroup int s_widx[8];
    threadgroup int s_chosen[NC_MAX_TOPK];

    device const float* row_logits = logits + ulong(row) * ulong(args.n_experts);
    for (uint e = tid; e < args.n_experts; e += blockDim.x) {
        const float sc = nc_sigmoid(row_logits[e]);
        const float k = sc + bias[e];
        s_scores[e] = sc;
        s_keys[e] = isnan(k) ? INFINITY : k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < args.top_k; ++k) {
        float best_v = -INFINITY;
        int best_i = int(args.n_experts);
        for (uint e = tid; e < args.n_experts; e += blockDim.x) {
            const float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && int(e) < best_i)) {
                best_v = kv;
                best_i = int(e);
            }
        }
        // Warp reduction with deterministic lower-index tie break.
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = simd_shuffle_down(best_v, offset);
            const int oi = simd_shuffle_down(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = best_v;
            s_widx[warp] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float fv = -INFINITY;
            int fi = int(args.n_experts);
            for (uint w = 0u; w < 8u; ++w) {
                if (s_wval[w] > fv || (s_wval[w] == fv && s_widx[w] < fi)) {
                    fv = s_wval[w];
                    fi = s_widx[w];
                }
            }
            s_chosen[k] = fi;
            if (fi >= 0 && uint(fi) < args.n_experts) {
                s_keys[fi] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) {
            w_sum += s_scores[s_chosen[k]];
        }
        const float inv = (w_sum > 0.0f) ? (args.routed_scale / w_sum) : 0.0f;
        device int* id_dst = topk_ids + ulong(row) * ulong(args.top_k);
        device float* w_dst = topk_weights + ulong(row) * ulong(args.top_k);
        for (uint k = 0u; k < args.top_k; ++k) {
            const int eid = s_chosen[k];
            id_dst[k] = eid;
            w_dst[k] = s_scores[eid] * inv;
        }
    }
}

// Deterministic expert grouping planner for prefill passes (`rows >= 32`).
// Grid: (1, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_moe_plan_groups(
    constant nc_args_moe_plan& args [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device uint* sorted_pairs [[buffer(2)]],
    device nc_moe_work_item* items [[buffer(3)]],
    device uint* num_items_out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint tid = threadIdx.x;
    const uint total_pairs = args.rows * args.top_k;
    threadgroup uint counts[NC_MAX_EXPERTS];

    for (uint e = tid; e < args.n_experts; e += blockDim.x) {
        counts[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < total_pairs; p += blockDim.x) {
        const int e = topk_ids[p];
        if (e >= 0 && uint(e) < args.n_experts) {
            atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&counts[uint(e)]), 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u;
        uint n_items = 0u;
        for (uint e = 0u; e < args.n_experts; ++e) {
            const uint c = counts[e];
            counts[e] = off; // reuse counts[] as write cursor
            uint pos = 0u;
            while (pos < c && n_items < args.max_items) {
                const uint take = (c - pos < NC_MOE_GROUP_ROWS) ? (c - pos) : NC_MOE_GROUP_ROWS;
                items[n_items] = nc_moe_work_item{e, off + pos, take, 0u};
                n_items += 1u;
                pos += take;
            }
            off += c;
        }
        *num_items_out = n_items;
        // Fill sorted_pairs in strictly ascending pair order -> 100% deterministic.
        for (uint p = 0u; p < total_pairs; ++p) {
            const int e = topk_ids[p];
            if (e >= 0 && uint(e) < args.n_experts) {
                const uint dst = counts[uint(e)]++;
                sorted_pairs[dst] = p;
            }
        }
    }
}

// Direct MXFP4 W1 + clamped squared-ReLU for decode / small passes.
// Grid: (out_dim.div_ceil(4), rows * top_k, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_moe_mxfp4_w1(
    constant nc_args_moe_w1& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* topk_ids [[buffer(4)]],
    device float* act_out [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint out_row = blockIdx.x * NC_MV_WARPS + warp;
    const uint pair = blockIdx.y;
    const uint total_pairs = args.rows * args.top_k;
    if (out_row >= args.out_dim || pair >= total_pairs) {
        return;
    }

    const uint row = pair / args.top_k;
    const int eid = topk_ids[pair];
    if (eid < 0) {
        if (lane == 0u) {
            act_out[ulong(pair) * ulong(args.out_dim) + out_row] = 0.0f;
        }
        return;
    }

    const uint k_blocks = args.in_dim >> 5u; // in_dim / 32
    const ulong w_stride = ulong(args.in_dim >> 1u);
    device const uchar* w_row =
        w + (ulong(eid) * ulong(args.out_dim) + ulong(out_row)) * w_stride;
    device const uchar* s_row =
        scales + (ulong(eid) * ulong(args.out_dim) + ulong(out_row)) * ulong(k_blocks);
    device const float* x_row = x + ulong(row) * ulong(args.in_dim);

    float acc = 0.0f;
    for (uint b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const uchar packed = w_row[ulong(b) * 16u + (lane >> 1u)];
        const uint nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        acc = fma(x_row[b * 32u + lane], wv, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) {
        act_out[ulong(pair) * ulong(args.out_dim) + out_row] =
            nc_clamped_relu2(acc, args.clamp_scale);
    }
}

// Expert-grouped MXFP4 W1 + clamped squared-ReLU (bit-identical to direct).
// Grid: (out_dim.div_ceil(4), max_items, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_moe_mxfp4_w1_grouped(
    constant nc_args_moe_w1& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const uint* sorted_pairs [[buffer(4)]],
    device const nc_moe_work_item* items [[buffer(5)]],
    device const uint* num_items [[buffer(6)]],
    device float* act_out [[buffer(7)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint out_row = blockIdx.x * NC_MV_WARPS + warp;
    if (out_row >= args.out_dim) {
        return;
    }

    const nc_moe_work_item item = items[item_idx];
    const uint cnt = item.count;
    uint pairs[NC_MOE_GROUP_ROWS];
    uint tok_rows[NC_MOE_GROUP_ROWS];
    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        const uint p = (r < cnt) ? sorted_pairs[item.start + r] : 0u;
        pairs[r] = p;
        tok_rows[r] = p / args.top_k;
    }

    const uint k_blocks = args.in_dim >> 5u;
    const ulong w_stride = ulong(args.in_dim >> 1u);
    device const uchar* w_row =
        w + (ulong(item.expert) * ulong(args.out_dim) + ulong(out_row)) * w_stride;
    device const uchar* s_row =
        scales + (ulong(item.expert) * ulong(args.out_dim) + ulong(out_row)) * ulong(k_blocks);

    float acc[NC_MOE_GROUP_ROWS];
    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const uchar packed = w_row[ulong(b) * 16u + (lane >> 1u)];
        const uint nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        const uint col = b * 32u + lane;
        for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
            if (r < cnt) {
                acc[r] = fma(x[ulong(tok_rows[r]) * ulong(args.in_dim) + col], wv, acc[r]);
            }
        }
    }

    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        if (r < cnt) {
            const float sum = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                act_out[ulong(pairs[r]) * ulong(args.out_dim) + out_row] =
                    nc_clamped_relu2(sum, args.clamp_scale);
            }
        }
    }
}

// Direct MXFP4 W2 for decode / small passes.
// Grid: (out_dim.div_ceil(4), rows * top_k, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_moe_mxfp4_w2(
    constant nc_args_moe_w2& args [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const int* topk_ids [[buffer(4)]],
    device float* slots_out [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint out_row = blockIdx.x * NC_MV_WARPS + warp;
    const uint pair = blockIdx.y;
    const uint total_pairs = args.rows * args.top_k;
    if (out_row >= args.out_dim || pair >= total_pairs) {
        return;
    }

    const int eid = topk_ids[pair];
    if (eid < 0) {
        if (lane == 0u) {
            slots_out[ulong(pair) * ulong(args.out_dim) + out_row] = 0.0f;
        }
        return;
    }

    const uint k_blocks = args.in_dim >> 5u;
    const ulong w_stride = ulong(args.in_dim >> 1u);
    device const uchar* w_row =
        w + (ulong(eid) * ulong(args.out_dim) + ulong(out_row)) * w_stride;
    device const uchar* s_row =
        scales + (ulong(eid) * ulong(args.out_dim) + ulong(out_row)) * ulong(k_blocks);
    device const float* a_row = act + ulong(pair) * ulong(args.in_dim);

    float acc = 0.0f;
    for (uint b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const uchar packed = w_row[ulong(b) * 16u + (lane >> 1u)];
        const uint nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        acc = fma(a_row[b * 32u + lane], wv, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) {
        slots_out[ulong(pair) * ulong(args.out_dim) + out_row] = acc;
    }
}

// Expert-grouped MXFP4 W2 (bit-identical to direct).
// Grid: (out_dim.div_ceil(4), max_items, 1), Block: (128, 1, 1).
kernel void kernel_nemochonk_moe_mxfp4_w2_grouped(
    constant nc_args_moe_w2& args [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const uchar* scales [[buffer(3)]],
    device const uint* sorted_pairs [[buffer(4)]],
    device const nc_moe_work_item* items [[buffer(5)]],
    device const uint* num_items [[buffer(6)]],
    device float* slots_out [[buffer(7)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint item_idx = blockIdx.y;
    if (item_idx >= *num_items) {
        return;
    }
    const uint warp = threadIdx.x >> 5u;
    const uint lane = threadIdx.x & 31u;
    const uint out_row = blockIdx.x * NC_MV_WARPS + warp;
    if (out_row >= args.out_dim) {
        return;
    }

    const nc_moe_work_item item = items[item_idx];
    const uint cnt = item.count;
    uint pairs[NC_MOE_GROUP_ROWS];
    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        pairs[r] = (r < cnt) ? sorted_pairs[item.start + r] : 0u;
    }

    const uint k_blocks = args.in_dim >> 5u;
    const ulong w_stride = ulong(args.in_dim >> 1u);
    device const uchar* w_row =
        w + (ulong(item.expert) * ulong(args.out_dim) + ulong(out_row)) * w_stride;
    device const uchar* s_row =
        scales + (ulong(item.expert) * ulong(args.out_dim) + ulong(out_row)) * ulong(k_blocks);

    float acc[NC_MOE_GROUP_ROWS];
    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        acc[r] = 0.0f;
    }

    for (uint b = 0u; b < k_blocks; ++b) {
        const float sc = nc_ue8m0_to_f32(s_row[b]);
        const uchar packed = w_row[ulong(b) * 16u + (lane >> 1u)];
        const uint nib = (lane & 1u) ? (packed >> 4u) : (packed & 0xFu);
        const float wv = nc_e2m1_to_f32(nib) * sc;
        const uint col = b * 32u + lane;
        for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
            if (r < cnt) {
                acc[r] = fma(act[ulong(pairs[r]) * ulong(args.in_dim) + col], wv, acc[r]);
            }
        }
    }

    for (uint r = 0u; r < NC_MOE_GROUP_ROWS; ++r) {
        if (r < cnt) {
            const float sum = nc_warp_sum(acc[r]);
            if (lane == 0u) {
                slots_out[ulong(pairs[r]) * ulong(args.out_dim) + out_row] = sum;
            }
        }
    }
}

// Deterministic weighted reduction over `slot = 0..top_k`.
// Grid: ((rows * out_dim).div_ceil(256), 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_moe_reduce_topk(
    constant nc_args_moe_w2& args [[buffer(0)]],
    device const float* slots_in [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint total = args.rows * args.out_dim;
    if (idx >= total) {
        return;
    }
    const uint row = idx / args.out_dim;
    const uint col = idx % args.out_dim;
    device const float* w_row = topk_weights + ulong(row) * ulong(args.top_k);
    float sum = 0.0f;
    for (uint k = 0u; k < args.top_k; ++k) {
        const ulong slot_idx = ulong(row) * ulong(args.top_k) + ulong(k);
        sum = fma(w_row[k], slots_in[slot_idx * ulong(args.out_dim) + col], sum);
    }
    out[idx] = sum;
}

// Greedy argmax over `[rows, vocab]` f32 logits (lowest index on tie; -1 if no finite logit).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_argmax_f32(
    constant nc_args_argmax& args [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device int* picks [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_val[8];
    threadgroup int s_idx[8];

    device const float* src = logits + ulong(row) * ulong(args.vocab);
    float best_v = -INFINITY;
    int best_i = -1;
    for (uint i = tid; i < args.vocab; i += blockDim.x) {
        const float v = src[i];
        if (isfinite(v) && (best_i < 0 || v > best_v || (v == best_v && int(i) < best_i))) {
            best_v = v;
            best_i = int(i);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const int oi = simd_shuffle_down(best_i, offset);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = -INFINITY;
        int fi = -1;
        for (uint w = 0u; w < 8u; ++w) {
            const float ov = s_val[w];
            const int oi = s_idx[w];
            if (oi >= 0 && (fi < 0 || ov > fv || (ov == fv && oi < fi))) {
                fv = ov;
                fi = oi;
            }
        }
        picks[row] = fi;
    }
}

// ---- 7. Embedded MTP, Split-K MQA, Multi-Block Top-K, & Vision Kernels -----

// Embed `tokens[rows]` (uint) from BF16 `embed[vocab, hidden]` -> F32 `out[rows, hidden]`.
// Grid: (hidden.div_ceil(256), rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_embed_f32(
    constant nc_args_embed_f32& args [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const ushort* embed [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const uint tok = tokens[row];
    out[ulong(row) * ulong(args.hidden) + d] = nc_bf16_to_f32(embed[ulong(tok) * ulong(args.hidden) + d]);
}

// Broadcast F32 `src[rows, hidden]` into `streams[rows, num_streams, hidden]`.
// Grid: (hidden.div_ceil(256), rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_repeat_wide_streams(
    constant nc_args_embed_wide& args [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device float* streams [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= args.rows || d >= args.hidden) {
        return;
    }
    const float v = src[ulong(row) * ulong(args.hidden) + d];
    device float* dst = streams + ulong(row) * ulong(args.num_streams) * ulong(args.hidden);
    for (uint s = 0u; s < args.num_streams; ++s) {
        dst[ulong(s) * ulong(args.hidden) + d] = v;
    }
}

// Fused MTP input fusion:
// blockIdx.y == 0 -> out[row, 0..dim]       = RMSNorm(embed[row], norm_e, eps)
// blockIdx.y == 1 -> out[row, dim..2*dim]   = RMSNorm(hidden[row], norm_h, eps)
// Grid: (rows, 2, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_mtp_fuse_norm(
    constant nc_args_norm& args [[buffer(0)]],
    device const float* embed [[buffer(1)]],
    device const float* hidden [[buffer(2)]],
    device const ushort* norm_e [[buffer(3)]],
    device const ushort* norm_h [[buffer(4)]],
    device float* out [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    const uint side = blockIdx.y;
    if (row >= args.rows || side > 1u) {
        return;
    }
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    threadgroup float s_sum[8];

    device const float* src = (side == 0u ? embed : hidden) + ulong(row) * ulong(args.dim);
    device const ushort* w = (side == 0u) ? norm_e : norm_h;
    device float* dst = out + (ulong(row) * 2u + ulong(side)) * ulong(args.dim);

    float ss = 0.0f;
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        const float v = src[d];
        ss = fma(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    if (lane == 0u) {
        s_sum[warp] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float tot = (lane < (blockDim.x >> 5u)) ? s_sum[lane] : 0.0f;
        tot = nc_warp_sum(tot);
        if (lane == 0u) {
            s_sum[0] = rsqrt(tot / float(args.dim) + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_sum[0];
    for (uint d = tid; d < args.dim; d += blockDim.x) {
        dst[d] = src[d] * inv_rms * nc_bf16_to_f32(w[d]);
    }
}

// Elementwise residual sum: `out[i] = a[i] + b[i]` (safe in-place when `out == a`).
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_add_f32(
    constant nc_args_count& args [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = a[i] + b[i];
    }
}

// Elementwise 3-way residual sum: `out[i] = a[i] + b[i] + c[i]`.
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_add3_f32(
    constant nc_args_count& args [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const float* c [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = a[i] + b[i] + c[i];
    }
}

// Mask suppressed control tokens in `logits[rows, vocab]` to `-INFINITY`.
// Grid: (n_suppressed.div_ceil(256), rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_suppress_logits_f32(
    constant nc_args_suppress& args [[buffer(0)]],
    device const uint* suppressed [[buffer(1)]],
    device float* logits [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= args.rows || i >= args.n_suppressed) {
        return;
    }
    const uint tok = suppressed[i];
    if (tok < args.vocab) {
        logits[ulong(row) * ulong(args.vocab) + tok] = -INFINITY;
    }
}

// Write BF16 MQA KV cache rows (used by MTP where `fp8_kv_cache == false`):
// Layout per slot: `[K bf16(head_dim) | V bf16(head_dim)]`.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_mqa_bf16_kv_write(
    constant nc_args_mqa_kv_write& args [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device ushort* kv_cache [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    const uint slot = args.pos0 + row;
    if (slot >= args.kv_cap) {
        return;
    }
    const uint D = args.head_dim;
    device ushort* dst = kv_cache + ulong(slot) * ulong(2u * D);
    device const float* k_row = k + ulong(row) * ulong(D);
    device const float* v_row = v + ulong(row) * ulong(D);
    for (uint d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = nc_f32_to_bf16(k_row[d]);
        dst[D + d] = nc_f32_to_bf16(v_row[d]);
    }
}

// Sparse MQA attention over BF16 KV cache rows (`head_dim == 256`, 1 KV head).
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
kernel void kernel_nemochonk_mqa_bf16_attn(
    constant nc_args_mqa_attn& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const ushort* kv_cache [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    const uint lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const uint seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const uint n_steps = dense ? seq_len : args.topk;

    device const float* q_ptr = q + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    device const int* idx_row = topk_indices + ulong(row) * ulong(args.topk);

    float qr[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = 0u; c < 8u; ++c) {
        qr[c] = q_ptr[c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint step = 0u; step < n_steps; ++step) {
        const int key_idx = dense ? int(step) : idx_row[step];
        if (key_idx < 0 || uint(key_idx) >= seq_len) {
            continue;
        }
        device const ushort* kv_row = kv_cache + ulong(key_idx) * 512u;
        float dot = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            dot = fma(qr[c], nc_bf16_to_f32(kv_row[c * 32u + lane]), dot);
        }
        const float score = nc_warp_sum_all(dot) * args.scale;
        const float m_new = fmax(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        for (uint c = 0u; c < 8u; ++c) {
            acc[c] = fma(p, nc_bf16_to_f32(kv_row[256u + c * 32u + lane]), acc[c] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float* out_ptr = out + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    for (uint c = 0u; c < 8u; ++c) {
        out_ptr[c * 32u + lane] = acc[c] * inv_l;
    }
}

// Split-K Sparse MQA FP8 attention pass 1: distributes keys across `args.splits` blocks per head.
// Grid: (n_heads, rows, splits), Block: (32, 1, 1).
kernel void kernel_nemochonk_mqa_fp8_attn_splitk(
    constant nc_args_mqa_attn_splitk& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const uchar* kv_cache [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device float* partial_acc [[buffer(4)]],
    device float* partial_ml [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    const uint split = blockIdx.z;
    const uint lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows || split >= args.splits) {
        return;
    }

    const uint seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const uint n_steps = dense ? seq_len : args.topk;
    const uint chunk = (n_steps + args.splits - 1u) / args.splits;
    const uint step_start = split * chunk;
    const uint step_end = (step_start + chunk < n_steps) ? (step_start + chunk) : n_steps;

    const ulong slot_idx = (ulong(row) * ulong(args.n_heads) + ulong(h)) * ulong(args.splits) + ulong(split);
    device float* p_acc = partial_acc + slot_idx * 256u;
    device float* p_ml = partial_ml + slot_idx * 2u;

    if (step_start >= step_end) {
        for (uint c = 0u; c < 8u; ++c) {
            p_acc[c * 32u + lane] = 0.0f;
        }
        if (lane == 0u) {
            p_ml[0] = -INFINITY;
            p_ml[1] = 0.0f;
        }
        return;
    }

    device const float* q_ptr = q + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    device const int* idx_row = topk_indices + ulong(row) * ulong(args.topk);

    float q0[4];
    float q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = 0u; c < 4u; ++c) {
        q0[c] = q_ptr[c * 32u + lane];
        q1[c] = q_ptr[128u + c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint step = step_start; step < step_end; ++step) {
        const int key_idx = dense ? int(step) : idx_row[step];
        if (key_idx < 0 || uint(key_idx) >= seq_len) {
            continue;
        }
        device const uchar* kv_row = kv_cache + ulong(key_idx) * ulong(NC_FP8_KV_ROW_BYTES);
        device const float* sc = reinterpret_cast<device const float*>(kv_row + 512u);
        const float sk0 = sc[0];
        const float sk1 = sc[1];
        const float sv0 = sc[2];
        const float sv1 = sc[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint o = c * 32u + lane;
            dot0 = fma(q0[c], nc_e4m3_to_f32(kv_row[o]), dot0);
            dot1 = fma(q1[c], nc_e4m3_to_f32(kv_row[128u + o]), dot1);
        }
        const float score = (nc_warp_sum_all(dot0) * sk0 + nc_warp_sum_all(dot1) * sk1) * args.scale;

        const float m_new = fmax(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float pv0 = p * sv0;
        const float pv1 = p * sv1;
        for (uint c = 0u; c < 4u; ++c) {
            const uint o = c * 32u + lane;
            acc0[c] = fma(pv0, nc_e4m3_to_f32(kv_row[256u + o]), acc0[c] * alpha);
            acc1[c] = fma(pv1, nc_e4m3_to_f32(kv_row[384u + o]), acc1[c] * alpha);
        }
    }

    for (uint c = 0u; c < 4u; ++c) {
        const uint o = c * 32u + lane;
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
kernel void kernel_nemochonk_mqa_bf16_attn_splitk(
    constant nc_args_mqa_attn_splitk& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const ushort* kv_cache [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device float* partial_acc [[buffer(4)]],
    device float* partial_ml [[buffer(5)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    const uint split = blockIdx.z;
    const uint lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows || split >= args.splits) {
        return;
    }

    const uint seq_len = args.pos0 + row + 1u;
    const bool dense = (seq_len <= args.topk);
    const uint n_steps = dense ? seq_len : args.topk;
    const uint chunk = (n_steps + args.splits - 1u) / args.splits;
    const uint step_start = split * chunk;
    const uint step_end = (step_start + chunk < n_steps) ? (step_start + chunk) : n_steps;

    const ulong slot_idx = (ulong(row) * ulong(args.n_heads) + ulong(h)) * ulong(args.splits) + ulong(split);
    device float* p_acc = partial_acc + slot_idx * 256u;
    device float* p_ml = partial_ml + slot_idx * 2u;

    if (step_start >= step_end) {
        for (uint c = 0u; c < 8u; ++c) {
            p_acc[c * 32u + lane] = 0.0f;
        }
        if (lane == 0u) {
            p_ml[0] = -INFINITY;
            p_ml[1] = 0.0f;
        }
        return;
    }

    device const float* q_ptr = q + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    device const int* idx_row = topk_indices + ulong(row) * ulong(args.topk);

    float qr[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = 0u; c < 8u; ++c) {
        qr[c] = q_ptr[c * 32u + lane];
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint step = step_start; step < step_end; ++step) {
        const int key_idx = dense ? int(step) : idx_row[step];
        if (key_idx < 0 || uint(key_idx) >= seq_len) {
            continue;
        }
        device const ushort* kv_row = kv_cache + ulong(key_idx) * 512u;
        float dot = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            dot = fma(qr[c], nc_bf16_to_f32(kv_row[c * 32u + lane]), dot);
        }
        const float score = nc_warp_sum_all(dot) * args.scale;
        const float m_new = fmax(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        for (uint c = 0u; c < 8u; ++c) {
            acc[c] = fma(p, nc_bf16_to_f32(kv_row[256u + c * 32u + lane]), acc[c] * alpha);
        }
    }

    for (uint c = 0u; c < 8u; ++c) {
        p_acc[c * 32u + lane] = acc[c];
    }
    if (lane == 0u) {
        p_ml[0] = m_max;
        p_ml[1] = l_sum;
    }
}

// Split-K reduction pass 2 (shared by FP8 and BF16 MQA attention).
// Grid: (n_heads, rows, 1), Block: (32, 1, 1).
kernel void kernel_nemochonk_mqa_splitk_reduce(
    constant nc_args_mqa_splitk_reduce& args [[buffer(0)]],
    device const float* partial_acc [[buffer(1)]],
    device const float* partial_ml [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint h = blockIdx.x;
    const uint row = blockIdx.y;
    const uint lane = threadIdx.x;
    if (h >= args.n_heads || row >= args.rows) {
        return;
    }
    const ulong base_slot = (ulong(row) * ulong(args.n_heads) + ulong(h)) * ulong(args.splits);
    float m_global = -INFINITY;
    for (uint s = 0u; s < args.splits; ++s) {
        const float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            m_global = fmax(m_global, partial_ml[(base_slot + s) * 2u]);
        }
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_global = 0.0f;
    for (uint s = 0u; s < args.splits; ++s) {
        const float m_s = partial_ml[(base_slot + s) * 2u];
        const float l_s = partial_ml[(base_slot + s) * 2u + 1u];
        if (l_s > 0.0f) {
            const float w = exp(m_s - m_global);
            l_global = fma(l_s, w, l_global);
            device const float* pa = partial_acc + (base_slot + s) * 256u;
            for (uint c = 0u; c < 8u; ++c) {
                acc[c] = fma(pa[c * 32u + lane], w, acc[c]);
            }
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    device float* out_ptr = out + (ulong(row) * ulong(args.n_heads) + ulong(h)) * 256u;
    for (uint c = 0u; c < 8u; ++c) {
        out_ptr[c * 32u + lane] = acc[c] * inv_l;
    }
}

// Multi-block 2-stage (11+11-bit) radix top-k for long contexts (`seq_len > 16384`, up to 1M+).
// `hist`: U32 [rows, 2048], `meta`: U32 [rows, 8].
// Init: Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_mb_init(
    constant nc_args_idx_topk_mb& args [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    device uint* meta [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    device uint* h_row = hist + ulong(row) * 2048u;
    for (uint b = threadIdx.x; b < 2048u; b += blockDim.x) {
        h_row[b] = 0u;
    }
    if (threadIdx.x < 8u) {
        meta[ulong(row) * 8u + threadIdx.x] = 0u;
    }
}

// Stage 1 histogram (top 11 bits of ordered f32).
// Grid: (48, rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_mb_hist1(
    constant nc_args_idx_topk_mb& args [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device uint* hist [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const uint seq_len = args.pos0 + row + 1u;
    if (seq_len <= args.topk) {
        return;
    }
    const uint tid = threadIdx.x;
    threadgroup uint s_hist[2048];
    for (uint b = tid; b < 2048u; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* row_scores = scores + ulong(row) * ulong(args.score_stride);
    const uint stride = gridDim.x * blockDim.x;
    for (uint k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const uint b1 = nc_f32_to_ord(row_scores[k]) >> 21u;
        atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_hist[b1]), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* h_row = hist + ulong(row) * 2048u;
    for (uint b = tid; b < 2048u; b += blockDim.x) {
        const uint cnt = s_hist[b];
        if (cnt > 0u) {
            atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&h_row[b]), cnt, memory_order_relaxed);
        }
    }
}

// Threshold scan + histogram reset (stage == 0 -> bucket1/gt1; stage == 1 -> bucket2/gt2).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_mb_thresh(
    constant nc_args_idx_topk_mb& args [[buffer(0)]],
    device uint* hist [[buffer(1)]],
    device uint* meta [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.x;
    if (row >= args.rows) {
        return;
    }
    device uint* h_row = hist + ulong(row) * 2048u;
    device uint* m_row = meta + ulong(row) * 8u;
    if (threadIdx.x == 0u) {
        const uint seq_len = args.pos0 + row + 1u;
        if (seq_len > args.topk) {
            const uint need = (args.stage == 0u) ? args.topk : (args.topk - m_row[1]);
            uint gt = 0u;
            uint chosen = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint cnt = h_row[b];
                if (gt + cnt < need) {
                    gt += cnt;
                } else {
                    chosen = uint(b);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = threadIdx.x; b < 2048u; b += blockDim.x) {
        h_row[b] = 0u;
    }
}

// Pass 2: scatter `b1 > bucket1` into `[0..gt1)` and build stage-2 histogram for `b1 == bucket1`.
// Grid: (48, rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_mb_pass2(
    constant nc_args_idx_topk_mb& args [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device uint* hist [[buffer(2)]],
    device uint* meta [[buffer(3)]],
    device int* topk_out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const uint seq_len = args.pos0 + row + 1u;
    if (seq_len <= args.topk) {
        return;
    }
    const uint tid = threadIdx.x;
    threadgroup uint s_hist[2048];
    for (uint b = tid; b < 2048u; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* m_row = meta + ulong(row) * 8u;
    const uint b1_thresh = m_row[0];
    const uint gt1 = m_row[1];
    device const float* row_scores = scores + ulong(row) * ulong(args.score_stride);
    device int* dst = topk_out + ulong(row) * ulong(args.topk);
    const uint stride = gridDim.x * blockDim.x;

    for (uint k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const uint ord = nc_f32_to_ord(row_scores[k]);
        const uint b1 = ord >> 21u;
        if (b1 > b1_thresh) {
            const uint pos = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&m_row[4]), 1u, memory_order_relaxed);
            if (pos < gt1) {
                dst[pos] = int(k);
            }
        } else if (b1 == b1_thresh) {
            atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_hist[(ord >> 10u) & 0x7FFu]), 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* h_row = hist + ulong(row) * 2048u;
    for (uint b = tid; b < 2048u; b += blockDim.x) {
        const uint cnt = s_hist[b];
        if (cnt > 0u) {
            atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&h_row[b]), cnt, memory_order_relaxed);
        }
    }
}

// Pass 3: scatter `b1 == bucket1 && b2 > bucket2` into `[gt1..gt1+gt2)` and
// `b1 == bucket1 && b2 == bucket2` into `[gt1+gt2..topk)`.
// Grid: (48, rows, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_idx_topk_mb_pass3(
    constant nc_args_idx_topk_mb& args [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device uint* meta [[buffer(2)]],
    device int* topk_out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint row = blockIdx.y;
    if (row >= args.rows) {
        return;
    }
    const uint seq_len = args.pos0 + row + 1u;
    device int* dst = topk_out + ulong(row) * ulong(args.topk);
    const uint tid = threadIdx.x;
    if (seq_len <= args.topk) {
        if (blockIdx.x == 0u) {
            for (uint j = tid; j < args.topk; j += blockDim.x) {
                dst[j] = (j < seq_len) ? int(j) : -1;
            }
        }
        return;
    }
    device uint* m_row = meta + ulong(row) * 8u;
    const uint b1_thresh = m_row[0];
    const uint gt1 = m_row[1];
    const uint b2_thresh = m_row[2];
    const uint gt2 = m_row[3];
    const uint eq_cap = args.topk - gt1 - gt2;

    device const float* row_scores = scores + ulong(row) * ulong(args.score_stride);
    const uint stride = gridDim.x * blockDim.x;
    for (uint k = blockIdx.x * blockDim.x + tid; k < seq_len; k += stride) {
        const uint ord = nc_f32_to_ord(row_scores[k]);
        const uint b1 = ord >> 21u;
        if (b1 == b1_thresh) {
            const uint b2 = (ord >> 10u) & 0x7FFu;
            if (b2 > b2_thresh) {
                const uint pos = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&m_row[5]), 1u, memory_order_relaxed);
                if (pos < gt2) {
                    dst[gt1 + pos] = int(k);
                }
            } else if (b2 == b2_thresh) {
                const uint pos = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&m_row[6]), 1u, memory_order_relaxed);
                if (pos < eq_cap) {
                    dst[gt1 + gt2 + pos] = int(k);
                }
            }
        }
    }
}

// 2D interleaved complex RoPE for the vision transformer (in-place on Q and K):
// `freqs[j] = theta^(-2*j / head_dim)` for `j in 0..head_dim/2`.
// First side of pairs (`p in 0..head_dim/4`) rotate by `row * freqs[2*p]`;
// second side (`p in head_dim/4..head_dim/2`) rotate by `col * freqs[2*(p - quarter) + 1]`.
// Grid: (grid_h * grid_w, n_heads, 1), Block: (head_dim / 2, 1, 1).
kernel void kernel_nemochonk_vit_rope2d(
    constant nc_args_vit_rope2d& args [[buffer(0)]],
    device float* q [[buffer(1)]],
    device float* k [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint tok = blockIdx.x;
    const uint h = blockIdx.y;
    const uint p = threadIdx.x;
    const uint side = args.head_dim >> 1u;
    const uint quarter = side >> 1u;
    const uint n_tok = args.grid_h * args.grid_w;
    if (tok >= n_tok || h >= args.n_heads || p >= side) {
        return;
    }
    const uint row = tok / args.grid_w;
    const uint col = tok % args.grid_w;
    const uint freq_idx = (p < quarter) ? (2u * p) : (2u * (p - quarter) + 1u);
    const float pos = float((p < quarter) ? row : col);
    const float inv_freq = exp2((-float(2u * freq_idx) / float(args.head_dim)) * log2(args.theta));
    float s;
    float c;
    s = sincos(pos * inv_freq, c);

    const ulong base = (ulong(tok) * ulong(args.n_heads) + ulong(h)) * ulong(args.head_dim) + ulong(2u * p);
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
kernel void kernel_nemochonk_vit_attn(
    constant nc_args_vit_attn& args [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device float* out [[buffer(4)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint q_row = blockIdx.x * 4u + warp;
    const uint h = blockIdx.y;
    const uint D = args.head_dim;
    if (h >= args.n_heads || D > 128u) {
        return;
    }

    threadgroup float s_k[16][128];
    threadgroup float s_v[16][128];

    const ulong stride = ulong(args.n_heads) * ulong(D);
    const ulong head_off = ulong(h) * ulong(D);

    float qr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_row < args.rows) {
        device const float* qp = q + ulong(q_row) * stride + head_off;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = c * 32u + lane;
            qr[c] = (d < D) ? qp[d] : 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint k0 = 0u; k0 < args.rows; k0 += 16u) {
        const uint tile = (args.rows - k0 < 16u) ? (args.rows - k0) : 16u;
        // 4 warps cooperatively load `tile` rows of K and V into shared memory.
        for (uint r = warp; r < tile; r += 4u) {
            device const float* kp = k + ulong(k0 + r) * stride + head_off;
            device const float* vp = v + ulong(k0 + r) * stride + head_off;
            for (uint c = 0u; c < 4u; ++c) {
                const uint d = c * 32u + lane;
                s_k[r][d] = (d < D) ? kp[d] : 0.0f;
                s_v[r][d] = (d < D) ? vp[d] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < args.rows) {
            for (uint r = 0u; r < tile; ++r) {
                float dot = 0.0f;
                for (uint c = 0u; c < 4u; ++c) {
                    const uint d = c * 32u + lane;
                    dot = fma(qr[c], s_k[r][d], dot);
                }
                const float score = nc_warp_sum_all(dot) * args.scale;
                const float m_new = fmax(m_max, score);
                const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
                const float p = exp(score - m_new);
                l_sum = l_sum * alpha + p;
                m_max = m_new;
                for (uint c = 0u; c < 4u; ++c) {
                    const uint d = c * 32u + lane;
                    acc[c] = fma(p, s_v[r][d], acc[c] * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < args.rows) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device float* op = out + ulong(q_row) * stride + head_off;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = c * 32u + lane;
            if (d < D) {
                op[d] = acc[c] * inv_l;
            }
        }
    }
}

// Vision FFN SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_vit_swiglu(
    constant nc_args_count& args [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* up [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        out[i] = nc_silu(gate[i]) * up[i];
    }
}

// Channel-major 2D spatial patch merger gather:
// `src[grid_h * grid_w, dim]` -> `dst[(grid_h/m) * (grid_w/m), dim * m * m]`.
// Output column order matches `unfold(k=m, s=m)`: `col = c * (m*m) + sy * m + sx`.
// Grid: ((dim * merge * merge).div_ceil(256), (grid_h / merge) * (grid_w / merge), 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_vit_patch_merge(
    constant nc_args_vit_merge& args [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device float* dst [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint m = args.merge;
    const uint m2 = m * m;
    const uint out_dim = args.dim * m2;
    const uint col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint out_tok = blockIdx.y;
    const uint out_h = args.grid_h / m;
    const uint out_w = args.grid_w / m;
    if (out_tok >= out_h * out_w || col >= out_dim) {
        return;
    }
    const uint mh = out_tok / out_w;
    const uint mw = out_tok % out_w;
    const uint c = col / m2;
    const uint sub = col % m2;
    const uint sy = sub / m;
    const uint sx = sub % m;
    const uint src_tok = (mh * m + sy) * args.grid_w + (mw * m + sx);
    dst[ulong(out_tok) * ulong(out_dim) + col] = src[ulong(src_tok) * ulong(args.dim) + c];
}

// Vision adapter GELU (tanh approximation when `tanh_approx != 0`, exact erf otherwise).
// Grid: (count.div_ceil(256), 1, 1), Block: (256, 1, 1).
kernel void kernel_nemochonk_vit_gelu(
    constant nc_args_vit_gelu& args [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < args.count) {
        const float v = x[i];
        if (args.tanh_approx != 0u) {
            const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
            out[i] = 0.5f * v * (1.0f + tanh(inner));
        } else {
            out[i] = 0.5f * v * (1.0f + nc_erf(v * 0.7071067811865475f));
        }
    }
}
