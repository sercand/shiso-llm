//! Device kernel launch wrappers and ABI argument structs for NemoChonk.
//!
//! Every `#[repr(C)]` struct here mirrors the exact field order and size of the
//! corresponding struct in `kernels/cuda/nemochonk/nemochonk.cu`.

#![expect(
    clippy::doc_markdown,
    reason = "kernel argument structs mirror device-side CUDA ABI"
)]

use bytemuck::{Pod, Zeroable, bytes_of};
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceView, Extent3, GemmDType, GemmDesc, GemmOp,
    GemmReduction, KernelArg, KernelRef, LaunchArgs,
};

/// Kernel module name in `shiso-kernels`.
pub const MODULE: &str = "nemochonk";

/// Threshold above which BF16 linear projections dispatch to device BLAS when available.
pub const BLAS_MIN_ROWS: u32 = 5;

/// Row width in bytes of one FP8 Sparse MQA KV cache slot.
pub const FP8_MQA_KV_ROW_BYTES: u64 = 528;

/// Row width in bytes of one BF16 Sparse MQA KV cache slot (`2 * head_dim * 2` for `head_dim = 256`).
pub const BF16_MQA_KV_ROW_BYTES: u64 = 1024;

/// Default split-K factor used for long-context Sparse MQA decode passes.
pub const MQA_SPLITK_SPLITS: u32 = 8;

/// Sequence length threshold above which multi-block parallel radix top-k is used.
pub const IDX_TOPK_MULTIBLOCK_MIN_SEQ: u32 = 16_384;

// ---- ABI structs -----------------------------------------------------------

/// Arguments for `kernel_nemochonk_embed_wide_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EmbedWideArgs {
    /// Token rows.
    pub rows: u32,
    /// Residual width.
    pub hidden: u32,
    /// Number of wide residual streams.
    pub num_streams: u32,
}
const _: () = assert!(size_of::<EmbedWideArgs>() == 12);

/// Arguments for `kernel_nemochonk_wide_read_rmsnorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WideReadArgs {
    /// Token rows.
    pub rows: u32,
    /// Residual width.
    pub hidden: u32,
    /// Number of wide residual streams.
    pub num_streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}
const _: () = assert!(size_of::<WideReadArgs>() == 16);

/// Arguments for `kernel_nemochonk_wide_write_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WideWriteArgs {
    /// Token rows.
    pub rows: u32,
    /// Residual width.
    pub hidden: u32,
    /// Number of wide residual streams.
    pub num_streams: u32,
    /// Non-zero when `extra_update` should be summed with `update`.
    pub has_extra: u32,
    /// Retention maximum forget fraction (`0.1`).
    pub max_forget: f32,
}
const _: () = assert!(size_of::<WideWriteArgs>() == 20);

/// Arguments for `kernel_nemochonk_rmsnorm_bf16` and `kernel_nemochonk_layernorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NormArgs {
    /// Token rows.
    pub rows: u32,
    /// Feature width.
    pub dim: u32,
    /// Normalization epsilon.
    pub eps: f32,
}
const _: () = assert!(size_of::<NormArgs>() == 12);

/// Arguments for `kernel_nemochonk_f32_to_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CountArgs {
    /// Element count.
    pub count: u32,
}
const _: () = assert!(size_of::<CountArgs>() == 4);

/// Arguments for `kernel_nemochonk_linear_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearArgs {
    /// Activation rows.
    pub rows: u32,
    /// Input width.
    pub in_dim: u32,
    /// Output width.
    pub out_dim: u32,
}
const _: () = assert!(size_of::<LinearArgs>() == 12);

/// Arguments for `kernel_nemochonk_clamped_relu2_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ClampedRelu2Args {
    /// Element count.
    pub count: u32,
    /// Tanh clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<ClampedRelu2Args>() == 8);

/// Arguments for `kernel_nemochonk_gdp_conv1d_silu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpConvArgs {
    /// Token rows.
    pub rows: u32,
    /// Channel count.
    pub channels: u32,
    /// Causal convolution width (`4`).
    pub kernel_size: u32,
}
const _: () = assert!(size_of::<GdpConvArgs>() == 12);

/// Arguments for `kernel_nemochonk_gdp_recurrence`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpRecurrenceArgs {
    /// Token rows.
    pub rows: u32,
    /// Head count (`n_qk_heads == n_v_heads`).
    pub n_heads: u32,
    /// Query/key head dim (`128`).
    pub qk_dim: u32,
    /// Value head dim (`64`).
    pub v_dim: u32,
    /// Householder updates per token (`3`).
    pub num_householder: u32,
    /// L2 norm epsilon (`1e-6`).
    pub eps: f32,
    /// Query scale (`qk_dim^-0.5`).
    pub q_scale: f32,
}
const _: () = assert!(size_of::<GdpRecurrenceArgs>() == 28);

/// Arguments for `kernel_nemochonk_gdp_gated_rmsnorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedNormArgs {
    /// Token rows.
    pub rows: u32,
    /// Value head count.
    pub n_heads: u32,
    /// Value head dim.
    pub v_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}
const _: () = assert!(size_of::<GatedNormArgs>() == 16);

/// Arguments for `kernel_nemochonk_idx_q_quant`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxQQuantArgs {
    /// Token rows.
    pub rows: u32,
    /// Indexer head count.
    pub n_heads: u32,
    /// Indexer head dim (`128`).
    pub head_dim: u32,
    /// `head_dim^-0.5 * n_heads^-0.5`.
    pub weights_scale: f32,
    /// Minimum amax floor (`1e-10`).
    pub amax_floor: f32,
}
const _: () = assert!(size_of::<IdxQQuantArgs>() == 20);

/// Arguments for `kernel_nemochonk_idx_k_cache_write`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxKCacheArgs {
    /// Token rows.
    pub rows: u32,
    /// Indexer head dim (`128`).
    pub head_dim: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Cache slot capacity.
    pub kv_cap: u32,
    /// LayerNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Minimum amax floor (`1e-10`).
    pub amax_floor: f32,
}
const _: () = assert!(size_of::<IdxKCacheArgs>() == 24);

/// Arguments for `kernel_nemochonk_idx_scores`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxScoresArgs {
    /// Token rows.
    pub rows: u32,
    /// Indexer head count.
    pub n_heads: u32,
    /// Indexer head dim (`128`).
    pub head_dim: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Row stride of `scores` (`pos0 + rows`).
    pub score_stride: u32,
}
const _: () = assert!(size_of::<IdxScoresArgs>() == 20);

/// Arguments for `kernel_nemochonk_idx_topk_select`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxTopkArgs {
    /// Token rows.
    pub rows: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Row stride of `scores`.
    pub score_stride: u32,
    /// Selected key count (`2048`).
    pub topk: u32,
}
const _: () = assert!(size_of::<IdxTopkArgs>() == 16);

/// Arguments for `kernel_nemochonk_mqa_fp8_kv_write`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaKvWriteArgs {
    /// Token rows.
    pub rows: u32,
    /// Head dim (`256`).
    pub head_dim: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Cache slot capacity.
    pub kv_cap: u32,
    /// Minimum amax floor (`0.0`).
    pub amax_floor: f32,
}
const _: () = assert!(size_of::<MqaKvWriteArgs>() == 20);

/// Arguments for `kernel_nemochonk_mqa_fp8_attn`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaAttnArgs {
    /// Token rows.
    pub rows: u32,
    /// Query head count (`16`).
    pub n_heads: u32,
    /// Head dim (`256`).
    pub head_dim: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Sparse top-k width (`2048`).
    pub topk: u32,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
}
const _: () = assert!(size_of::<MqaAttnArgs>() == 24);

/// Arguments for `kernel_nemochonk_moe_route_sigmoid_bias`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeRouteArgs {
    /// Token rows.
    pub rows: u32,
    /// Expert count (`512`).
    pub n_experts: u32,
    /// Active experts per token (`10`).
    pub top_k: u32,
    /// Post-normalization weight scale (`3.16`).
    pub routed_scale: f32,
}
const _: () = assert!(size_of::<MoeRouteArgs>() == 16);

/// Arguments for `kernel_nemochonk_moe_plan_groups`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoePlanArgs {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token.
    pub top_k: u32,
    /// Total expert count.
    pub n_experts: u32,
    /// Capacity of work-item buffer.
    pub max_items: u32,
}
const _: () = assert!(size_of::<MoePlanArgs>() == 16);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w1` and `..._w1_grouped`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW1Args {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token.
    pub top_k: u32,
    /// Latent input dim (`768`).
    pub in_dim: u32,
    /// Expert hidden dim (`4096`).
    pub out_dim: u32,
    /// Clamped squared-ReLU clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1Args>() == 20);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w2`, `..._w2_grouped`, and `..._reduce_topk`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW2Args {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token.
    pub top_k: u32,
    /// Expert hidden dim (`4096`).
    pub in_dim: u32,
    /// Latent output dim (`768`).
    pub out_dim: u32,
}
const _: () = assert!(size_of::<MoeW2Args>() == 16);

/// Arguments for `kernel_nemochonk_argmax_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ArgmaxArgs {
    /// Logit rows.
    pub rows: u32,
    /// Vocabulary width.
    pub vocab: u32,
}
const _: () = assert!(size_of::<ArgmaxArgs>() == 8);

/// Arguments for `kernel_nemochonk_embed_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct EmbedF32Args {
    /// Token rows.
    pub rows: u32,
    /// Residual width.
    pub hidden: u32,
}
const _: () = assert!(size_of::<EmbedF32Args>() == 8);

/// Arguments for `kernel_nemochonk_suppress_logits_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SuppressArgs {
    /// Logit rows.
    pub rows: u32,
    /// Vocabulary width.
    pub vocab: u32,
    /// Number of suppressed token IDs.
    pub n_suppressed: u32,
}
const _: () = assert!(size_of::<SuppressArgs>() == 12);

/// Arguments for `kernel_nemochonk_mqa_{fp8,bf16}_attn_splitk`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaAttnSplitkArgs {
    /// Query token rows.
    pub rows: u32,
    /// Query head count (`16`).
    pub n_heads: u32,
    /// Head dim (`256`).
    pub head_dim: u32,
    /// Starting sequence position.
    pub pos0: u32,
    /// Sparse top-k width (`2048`).
    pub topk: u32,
    /// Number of key splits across blocks.
    pub splits: u32,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
}
const _: () = assert!(size_of::<MqaAttnSplitkArgs>() == 28);

/// Arguments for `kernel_nemochonk_mqa_splitk_reduce`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaSplitkReduceArgs {
    /// Query token rows.
    pub rows: u32,
    /// Query head count (`16`).
    pub n_heads: u32,
    /// Head dim (`256`).
    pub head_dim: u32,
    /// Number of key splits to combine.
    pub splits: u32,
}
const _: () = assert!(size_of::<MqaSplitkReduceArgs>() == 16);

/// Arguments for `kernel_nemochonk_idx_topk_mb_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxTopkMbArgs {
    /// Token rows in the current chunk.
    pub rows: u32,
    /// Starting sequence position of the current chunk.
    pub pos0: u32,
    /// Row stride of `scores`.
    pub score_stride: u32,
    /// Number of selected keys (`2048`).
    pub topk: u32,
    /// Histogram stage (`0` for top 11 bits, `1` for next 11 bits).
    pub stage: u32,
}
const _: () = assert!(size_of::<IdxTopkMbArgs>() == 20);

/// Arguments for `kernel_nemochonk_vit_rope2d`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VitRope2dArgs {
    /// Patch grid height.
    pub grid_h: u32,
    /// Patch grid width.
    pub grid_w: u32,
    /// Attention head count (`16`).
    pub n_heads: u32,
    /// Per-head width (`128`).
    pub head_dim: u32,
    /// RoPE base frequency (`10000.0`).
    pub theta: f32,
}
const _: () = assert!(size_of::<VitRope2dArgs>() == 20);

/// Arguments for `kernel_nemochonk_vit_attn`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VitAttnArgs {
    /// Total patch tokens (`grid_h * grid_w`).
    pub rows: u32,
    /// Attention head count (`16`).
    pub n_heads: u32,
    /// Per-head width (`<= 128`).
    pub head_dim: u32,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
}
const _: () = assert!(size_of::<VitAttnArgs>() == 16);

/// Arguments for `kernel_nemochonk_vit_patch_merge`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VitMergeArgs {
    /// Pre-merge patch grid height.
    pub grid_h: u32,
    /// Pre-merge patch grid width.
    pub grid_w: u32,
    /// Vision hidden width (`2048`).
    pub dim: u32,
    /// Spatial merge factor (`2`).
    pub merge: u32,
}
const _: () = assert!(size_of::<VitMergeArgs>() == 16);

/// Arguments for `kernel_nemochonk_vit_gelu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VitGeluArgs {
    /// Element count.
    pub count: u32,
    /// Non-zero for tanh approximation, zero for exact `erf`.
    pub tanh_approx: u32,
}
const _: () = assert!(size_of::<VitGeluArgs>() == 8);

// ---- grouped view descriptors ----------------------------------------------

/// Buffer views for [`wide_write_f32`].
#[derive(Debug)]
pub struct WideWriteViews<'a> {
    /// Wide residual streams (`F32 [rows, num_streams, hidden]`).
    pub streams: DeviceView<'a>,
    /// Primary update (`F32 [rows, hidden]`).
    pub update: DeviceView<'a>,
    /// Optional second update summed before writing.
    pub extra_update: Option<DeviceView<'a>>,
    /// Per-stream write logits (`BF16 [num_streams]`).
    pub write_logit: DeviceView<'a>,
    /// Per-stream retention logits (`BF16 [num_streams]`).
    pub retention_logit: DeviceView<'a>,
}

/// Buffer views for [`gdp_recurrence`].
#[derive(Debug)]
pub struct GdpRecurrenceViews<'a> {
    /// Convolved queries (`F32 [rows, n_heads, qk_dim]`).
    pub q: DeviceView<'a>,
    /// Convolved keys (`F32 [rows, n_heads, num_householder, qk_dim]`).
    pub k: DeviceView<'a>,
    /// Convolved values (`F32 [rows, n_heads, num_householder, v_dim]`).
    pub v: DeviceView<'a>,
    /// Decay logits (`F32 [rows, n_heads]`).
    pub decay_in: DeviceView<'a>,
    /// Beta logits (`F32 [rows, n_heads, num_householder]`).
    pub beta_in: DeviceView<'a>,
    /// Log decay base (`BF16 [n_heads]`).
    pub a_log: DeviceView<'a>,
    /// Decay bias (`BF16 [n_heads]`).
    pub dt_bias: DeviceView<'a>,
    /// Recurrent state (`F32 [n_heads, v_dim, qk_dim]`, updated in place).
    pub state: DeviceView<'a>,
    /// Output (`F32 [rows, n_heads, v_dim]`).
    pub out: DeviceView<'a>,
}

/// Buffer views for [`moe_mxfp4_w1_grouped`] / [`moe_mxfp4_w2_grouped`].
#[derive(Debug)]
pub struct MoeGroupedViews<'a> {
    /// Input activations (`x` for W1 or `act` for W2).
    pub input: DeviceView<'a>,
    /// Packed MXFP4 weights (`U8`).
    pub weight: DeviceView<'a>,
    /// UE8M0 scales (`U8`).
    pub scales: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Work item array (`16 B * max_items`).
    pub items: DeviceView<'a>,
    /// Work item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Output buffer (`act_out` for W1 or `slots_out` for W2).
    pub output: DeviceView<'a>,
}

/// Buffer views for [`mtp_fuse_norm`].
#[derive(Debug)]
pub struct MtpFuseNormViews<'a> {
    /// Token embeddings (`F32 [rows, dim]`).
    pub embed: DeviceView<'a>,
    /// Target or previous draft hidden states (`F32 [rows, dim]`).
    pub hidden: DeviceView<'a>,
    /// Embedding RMSNorm weight (`BF16 [dim]`).
    pub norm_e: DeviceView<'a>,
    /// Hidden-state RMSNorm weight (`BF16 [dim]`).
    pub norm_h: DeviceView<'a>,
    /// Concatenated output (`F32 [rows, 2 * dim]`).
    pub out: DeviceView<'a>,
}

/// Buffer views for [`mqa_fp8_attn_splitk`] and [`mqa_bf16_attn_splitk`].
#[derive(Debug)]
pub struct MqaSplitkViews<'a> {
    /// Query activations (`F32 [rows, n_heads, head_dim]`).
    pub q: DeviceView<'a>,
    /// KV cache (`U8` for FP8 or `BF16` for BF16).
    pub kv_cache: DeviceView<'a>,
    /// Top-k key indices (`I32 [rows, topk]`).
    pub topk_indices: DeviceView<'a>,
    /// Per-split accumulators (`F32 [rows, n_heads, splits, head_dim]`).
    pub partial_acc: DeviceView<'a>,
    /// Per-split `(m_max, l_sum)` pairs (`F32 [rows, n_heads, splits, 2]`).
    pub partial_ml: DeviceView<'a>,
    /// Final attention output (`F32 [rows, n_heads, head_dim]`).
    pub out: DeviceView<'a>,
}

/// Buffer views for [`idx_topk_multiblock`].
#[derive(Debug)]
pub struct IdxTopkMbViews<'a> {
    /// Causal indexer scores (`F32 [rows, score_stride]`).
    pub scores: DeviceView<'a>,
    /// Histogram scratch (`U32 [rows, 2048]`).
    pub hist: DeviceView<'a>,
    /// Metadata & atomic counters (`U32 [rows, 8]`).
    pub meta: DeviceView<'a>,
    /// Selected key indices (`I32 [rows, topk]`).
    pub topk_out: DeviceView<'a>,
}

// ---- launch wrappers -------------------------------------------------------

/// Embeds token IDs into all wide residual streams.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn embed_wide_bf16(
    backend: &dyn Backend,
    args: EmbedWideArgs,
    tokens: DeviceView<'_>,
    embed: DeviceView<'_>,
    streams: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_embed_wide_bf16"),
        &LaunchArgs::new(
            Extent3::new(args.hidden.div_ceil(256), args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(tokens),
                KernelArg::Buffer(embed),
                KernelArg::Buffer(streams),
            ],
        ),
    )
}

/// Fused wide-stream sigmoid readout + RMSNorm.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn wide_read_rmsnorm_bf16(
    backend: &dyn Backend,
    args: WideReadArgs,
    streams: DeviceView<'_>,
    read_logit: DeviceView<'_>,
    norm_w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_wide_read_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(streams),
                KernelArg::Buffer(read_logit),
                KernelArg::Buffer(norm_w),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Updates all wide residual streams in place with retention and write scale.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn wide_write_f32(
    backend: &dyn Backend,
    rows: u32,
    hidden: u32,
    num_streams: u32,
    max_forget: f32,
    views: &WideWriteViews<'_>,
) -> CoreResult<()> {
    let args = WideWriteArgs {
        rows,
        hidden,
        num_streams,
        has_extra: u32::from(views.extra_update.is_some()),
        max_forget,
    };
    let extra = views.extra_update.unwrap_or(views.update);
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_wide_write_f32"),
        &LaunchArgs::new(
            Extent3::new(hidden.div_ceil(256), rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.streams),
                KernelArg::Buffer(views.update),
                KernelArg::Buffer(extra),
                KernelArg::Buffer(views.write_logit),
                KernelArg::Buffer(views.retention_logit),
            ],
        ),
    )
}

/// Standalone RMSNorm with BF16 weights.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn rmsnorm_bf16(
    backend: &dyn Backend,
    args: NormArgs,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Standalone LayerNorm with BF16 weights and bias.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn layernorm_bf16(
    backend: &dyn Backend,
    args: NormArgs,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    b: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_layernorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(b),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Elementwise clamped squared-ReLU (`max(0, scale * tanh(x / scale))^2`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn clamped_relu2_f32(
    backend: &dyn Backend,
    count: u32,
    clamp_scale: f32,
    x: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let args = ClampedRelu2Args { count, clamp_scale };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_clamped_relu2_f32"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Direct BF16 linear projection keeping `x` in FP32 (used for decode and exact FP32 router).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_direct(
    backend: &dyn Backend,
    args: LinearArgs,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_linear_bf16"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(4), args.rows.div_ceil(4), 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// BF16 linear projection that dispatches to device BLAS BF16 GEMM for prefill
/// (`rows >= BLAS_MIN_ROWS`) and falls back cleanly to [`linear_bf16_direct`].
///
/// # Errors
///
/// Propagates backend launch or BLAS errors.
pub fn linear_bf16(
    backend: &dyn Backend,
    args: LinearArgs,
    x_f32: DeviceView<'_>,
    x_bf16_scratch: DeviceView<'_>,
    w_bf16: DeviceView<'_>,
    out_f32: DeviceView<'_>,
) -> CoreResult<()> {
    let elems = u64::from(args.rows) * u64::from(args.in_dim);
    let x_bf16_bytes = elems * 2;
    if args.rows >= BLAS_MIN_ROWS
        && x_bf16_scratch.len() >= x_bf16_bytes
        && let Some(blas) = backend.as_blas()
    {
        let count_args = CountArgs {
            count: u32::try_from(elems).map_err(|_| CoreError::InvalidValue {
                key: "linear_bf16",
                value: "element count exceeds u32".to_owned(),
            })?,
        };
        let x_bf16 = x_bf16_scratch.slice(0, x_bf16_bytes)?;
        let out_slice = out_f32.slice(0, u64::from(args.rows) * u64::from(args.out_dim) * 4)?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_f32_to_bf16"),
            &LaunchArgs::new(
                Extent3::linear(count_args.count.div_ceil(256)),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&count_args)),
                    KernelArg::Buffer(x_f32),
                    KernelArg::Buffer(x_bf16),
                ],
            ),
        )?;
        let desc = GemmDesc {
            op_a: GemmOp::Transposed,
            op_b: GemmOp::AsStored,
            m: args.out_dim,
            n: args.rows,
            k: args.in_dim,
            lda: args.in_dim,
            ldb: args.in_dim,
            ldc: args.out_dim,
            a: w_bf16,
            b: x_bf16,
            c: out_slice,
            alpha: 1.0,
            beta: 0.0,
            dtype: GemmDType::BF16,
            reduction: GemmReduction::Fastest,
        };
        match blas.gemm(&desc) {
            Ok(()) => return Ok(()),
            Err(CoreError::Unsupported { .. }) => {}
            Err(other) => return Err(other),
        }
    }
    linear_bf16_direct(backend, args, x_f32, w_bf16, out_f32)
}

/// Causal depthwise conv1d + SiLU updating lag state in place.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_conv1d_silu(
    backend: &dyn Backend,
    args: GdpConvArgs,
    src: DeviceView<'_>,
    w: DeviceView<'_>,
    state: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu"),
        &LaunchArgs::new(
            Extent3::linear(args.channels.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(w),
                KernelArg::Buffer(state),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Multi-Householder Gated DeltaProduct recurrence over `rows` tokens.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_recurrence(
    backend: &dyn Backend,
    args: GdpRecurrenceArgs,
    views: &GdpRecurrenceViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(4), args.n_heads, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.decay_in),
                KernelArg::Buffer(views.beta_in),
                KernelArg::Buffer(views.a_log),
                KernelArg::Buffer(views.dt_bias),
                KernelArg::Buffer(views.state),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Grouped gated RMSNorm with `norm_before_gate = false` and SiLU gate.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_gated_rmsnorm_bf16(
    backend: &dyn Backend,
    args: GatedNormArgs,
    x: DeviceView<'_>,
    gate: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_gated_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads.div_ceil(4), args.rows, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(gate),
                KernelArg::Buffer(w),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Quantizes indexer queries to FP8 E4M3 and scales per-head weights.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_q_quant(
    backend: &dyn Backend,
    args: IdxQQuantArgs,
    q: DeviceView<'_>,
    weights: DeviceView<'_>,
    q_fp8: DeviceView<'_>,
    weights_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_q_quant"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(weights),
                KernelArg::Buffer(q_fp8),
                KernelArg::Buffer(weights_out),
            ],
        ),
    )
}

/// LayerNorm + BF16 rounding + FP8 quantization into the indexer key cache.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_k_cache_write(
    backend: &dyn Backend,
    args: IdxKCacheArgs,
    k: DeviceView<'_>,
    norm_w: DeviceView<'_>,
    norm_b: DeviceView<'_>,
    k_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_k_cache_write"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(norm_w),
                KernelArg::Buffer(norm_b),
                KernelArg::Buffer(k_cache),
            ],
        ),
    )
}

/// Computes causal FP8 indexer ReLU scores over `0..pos0 + row + 1`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_scores(
    backend: &dyn Backend,
    args: IdxScoresArgs,
    q_fp8: DeviceView<'_>,
    weights: DeviceView<'_>,
    k_cache: DeviceView<'_>,
    scores: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores"),
        &LaunchArgs::new(
            Extent3::new(args.score_stride.div_ceil(16), args.rows, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q_fp8),
                KernelArg::Buffer(weights),
                KernelArg::Buffer(k_cache),
                KernelArg::Buffer(scores),
            ],
        ),
    )
}

/// Deterministic 4-pass radix top-k selection over indexer scores.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_topk_select(
    backend: &dyn Backend,
    args: IdxTopkArgs,
    scores: DeviceView<'_>,
    topk_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_select"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(scores),
                KernelArg::Buffer(topk_out),
            ],
        ),
    )
}

/// Writes 528-byte FP8 rows into the Sparse MQA KV cache.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_kv_write(
    backend: &dyn Backend,
    args: MqaKvWriteArgs,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(kv_cache),
            ],
        ),
    )
}

/// Sparse/dense MQA attention over 528-byte FP8 KV cache rows.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Score-biased normalized-sigmoid MoE routing.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_route_sigmoid_bias(
    backend: &dyn Backend,
    args: MoeRouteArgs,
    logits: DeviceView<'_>,
    bias: DeviceView<'_>,
    topk_ids: DeviceView<'_>,
    topk_weights: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_route_sigmoid_bias"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(logits),
                KernelArg::Buffer(bias),
                KernelArg::Buffer(topk_ids),
                KernelArg::Buffer(topk_weights),
            ],
        ),
    )
}

/// Plans deterministic expert-grouped work items for prefill passes.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_plan_groups(
    backend: &dyn Backend,
    args: MoePlanArgs,
    topk_ids: DeviceView<'_>,
    sorted_pairs: DeviceView<'_>,
    items: DeviceView<'_>,
    num_items_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_plan_groups"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(topk_ids),
                KernelArg::Buffer(sorted_pairs),
                KernelArg::Buffer(items),
                KernelArg::Buffer(num_items_out),
            ],
        ),
    )
}

/// Direct MXFP4 W1 + clamped squared-ReLU for decode / small passes.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w1(
    backend: &dyn Backend,
    args: MoeW1Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    scales: DeviceView<'_>,
    topk_ids: DeviceView<'_>,
    act_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(4), args.rows * args.top_k, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(scales),
                KernelArg::Buffer(topk_ids),
                KernelArg::Buffer(act_out),
            ],
        ),
    )
}

/// Expert-grouped MXFP4 W1 + clamped squared-ReLU for prefill passes.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w1_grouped(
    backend: &dyn Backend,
    args: MoeW1Args,
    max_items: u32,
    views: &MoeGroupedViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1_grouped"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(4), max_items, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.input),
                KernelArg::Buffer(views.weight),
                KernelArg::Buffer(views.scales),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.output),
            ],
        ),
    )
}

/// Direct MXFP4 W2 for decode / small passes.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w2(
    backend: &dyn Backend,
    args: MoeW2Args,
    act: DeviceView<'_>,
    w: DeviceView<'_>,
    scales: DeviceView<'_>,
    topk_ids: DeviceView<'_>,
    slots_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(4), args.rows * args.top_k, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(act),
                KernelArg::Buffer(w),
                KernelArg::Buffer(scales),
                KernelArg::Buffer(topk_ids),
                KernelArg::Buffer(slots_out),
            ],
        ),
    )
}

/// Expert-grouped MXFP4 W2 for prefill passes.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w2_grouped(
    backend: &dyn Backend,
    args: MoeW2Args,
    max_items: u32,
    views: &MoeGroupedViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2_grouped"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(4), max_items, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.input),
                KernelArg::Buffer(views.weight),
                KernelArg::Buffer(views.scales),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.output),
            ],
        ),
    )
}

/// Deterministic weighted sum over top-k expert outputs.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_reduce_topk(
    backend: &dyn Backend,
    args: MoeW2Args,
    slots_in: DeviceView<'_>,
    topk_weights: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let total = args.rows * args.out_dim;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_reduce_topk"),
        &LaunchArgs::new(
            Extent3::linear(total.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(slots_in),
                KernelArg::Buffer(topk_weights),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Computes deterministic greedy argmax over FP32 logits.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn argmax_f32(
    backend: &dyn Backend,
    args: ArgmaxArgs,
    logits: DeviceView<'_>,
    picks: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_argmax_f32"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(logits),
                KernelArg::Buffer(picks),
            ],
        ),
    )
}

/// Embeds token IDs into a single FP32 tensor `[rows, hidden]`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn embed_f32(
    backend: &dyn Backend,
    args: EmbedF32Args,
    tokens: DeviceView<'_>,
    embed: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_embed_f32"),
        &LaunchArgs::new(
            Extent3::new(args.hidden.div_ceil(256), args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(tokens),
                KernelArg::Buffer(embed),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Broadcasts an FP32 embedding matrix `[rows, hidden]` across all wide residual streams.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn repeat_wide_streams(
    backend: &dyn Backend,
    args: EmbedWideArgs,
    src: DeviceView<'_>,
    streams: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_repeat_wide_streams"),
        &LaunchArgs::new(
            Extent3::new(args.hidden.div_ceil(256), args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(streams),
            ],
        ),
    )
}

/// Fused MTP input RMSNorm + concatenation: `[RMSNorm(embed, norm_e), RMSNorm(hidden, norm_h)]`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mtp_fuse_norm(
    backend: &dyn Backend,
    args: NormArgs,
    views: &MtpFuseNormViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mtp_fuse_norm"),
        &LaunchArgs::new(
            Extent3::new(args.rows, 2, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.embed),
                KernelArg::Buffer(views.hidden),
                KernelArg::Buffer(views.norm_e),
                KernelArg::Buffer(views.norm_h),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Elementwise FP32 residual addition `out = a + b` (safe when `out == a`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn add_f32(
    backend: &dyn Backend,
    count: u32,
    a: DeviceView<'_>,
    b: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_add_f32"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(a),
                KernelArg::Buffer(b),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Elementwise 3-way FP32 residual addition `out = a + b + c`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn add3_f32(
    backend: &dyn Backend,
    count: u32,
    a: DeviceView<'_>,
    b: DeviceView<'_>,
    c: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_add3_f32"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(a),
                KernelArg::Buffer(b),
                KernelArg::Buffer(c),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Masks suppressed control tokens to `-INFINITY` across `[rows, vocab]` FP32 logits.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn suppress_logits_f32(
    backend: &dyn Backend,
    args: SuppressArgs,
    suppressed: DeviceView<'_>,
    logits: DeviceView<'_>,
) -> CoreResult<()> {
    if args.n_suppressed == 0 || args.rows == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_suppress_logits_f32"),
        &LaunchArgs::new(
            Extent3::new(args.n_suppressed.div_ceil(256), args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(suppressed),
                KernelArg::Buffer(logits),
            ],
        ),
    )
}

/// Writes BF16 K/V rows (`[K(head_dim), V(head_dim)]`) into an MQA KV cache.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_kv_write(
    backend: &dyn Backend,
    args: MqaKvWriteArgs,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_kv_write"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(kv_cache),
            ],
        ),
    )
}

/// Sparse/dense MQA attention over BF16 KV cache rows.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_attn(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Split-K Sparse/dense MQA attention over 528-byte FP8 KV cache rows + reduction.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn_splitk(
    backend: &dyn Backend,
    args: MqaAttnSplitkArgs,
    views: &MqaSplitkViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, args.splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.kv_cache),
                KernelArg::Buffer(views.topk_indices),
                KernelArg::Buffer(views.partial_acc),
                KernelArg::Buffer(views.partial_ml),
            ],
        ),
    )?;
    mqa_splitk_reduce(
        backend,
        MqaSplitkReduceArgs {
            rows: args.rows,
            n_heads: args.n_heads,
            head_dim: args.head_dim,
            splits: args.splits,
        },
        views.partial_acc,
        views.partial_ml,
        views.out,
    )
}

/// Split-K Sparse/dense MQA attention over BF16 KV cache rows + reduction.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_attn_splitk(
    backend: &dyn Backend,
    args: MqaAttnSplitkArgs,
    views: &MqaSplitkViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, args.splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.kv_cache),
                KernelArg::Buffer(views.topk_indices),
                KernelArg::Buffer(views.partial_acc),
                KernelArg::Buffer(views.partial_ml),
            ],
        ),
    )?;
    mqa_splitk_reduce(
        backend,
        MqaSplitkReduceArgs {
            rows: args.rows,
            n_heads: args.n_heads,
            head_dim: args.head_dim,
            splits: args.splits,
        },
        views.partial_acc,
        views.partial_ml,
        views.out,
    )
}

/// Reduces split-K attention accumulators into final `[rows, n_heads, head_dim]` output.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_splitk_reduce(
    backend: &dyn Backend,
    args: MqaSplitkReduceArgs,
    partial_acc: DeviceView<'_>,
    partial_ml: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(partial_acc),
                KernelArg::Buffer(partial_ml),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Multi-block 2-stage (11+11-bit) radix top-k selection for long contexts (`seq_len > 16384`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_topk_multiblock(
    backend: &dyn Backend,
    args: IdxTopkArgs,
    views: &IdxTopkMbViews<'_>,
) -> CoreResult<()> {
    const BLOCKS_PER_ROW: u32 = 48;
    let stage0 = IdxTopkMbArgs {
        rows: args.rows,
        pos0: args.pos0,
        score_stride: args.score_stride,
        topk: args.topk,
        stage: 0,
    };
    let stage1 = IdxTopkMbArgs { stage: 1, ..stage0 };

    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_init"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage0)),
                KernelArg::Buffer(views.hist),
                KernelArg::Buffer(views.meta),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_hist1"),
        &LaunchArgs::new(
            Extent3::new(BLOCKS_PER_ROW, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage0)),
                KernelArg::Buffer(views.scores),
                KernelArg::Buffer(views.hist),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_thresh"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage0)),
                KernelArg::Buffer(views.hist),
                KernelArg::Buffer(views.meta),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_pass2"),
        &LaunchArgs::new(
            Extent3::new(BLOCKS_PER_ROW, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage0)),
                KernelArg::Buffer(views.scores),
                KernelArg::Buffer(views.hist),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.topk_out),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_thresh"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage1)),
                KernelArg::Buffer(views.hist),
                KernelArg::Buffer(views.meta),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_pass3"),
        &LaunchArgs::new(
            Extent3::new(BLOCKS_PER_ROW, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&stage1)),
                KernelArg::Buffer(views.scores),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.topk_out),
            ],
        ),
    )
}

/// Applies 2D interleaved complex RoPE in place to vision transformer `q` and `k`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn vit_rope2d(
    backend: &dyn Backend,
    args: VitRope2dArgs,
    q: DeviceView<'_>,
    k: DeviceView<'_>,
) -> CoreResult<()> {
    let n_tok = args.grid_h * args.grid_w;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_vit_rope2d"),
        &LaunchArgs::new(
            Extent3::new(n_tok, args.n_heads, 1),
            Extent3::linear((args.head_dim / 2).max(1)),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(k),
            ],
        ),
    )
}

/// Full bidirectional tiled multi-head attention for the vision transformer (`head_dim <= 128`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn vit_attn(
    backend: &dyn Backend,
    args: VitAttnArgs,
    q: DeviceView<'_>,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_vit_attn"),
        &LaunchArgs::new(
            Extent3::new(args.rows.div_ceil(4), args.n_heads, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Vision FFN SwiGLU activation: `out = silu(gate) * up`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn vit_swiglu(
    backend: &dyn Backend,
    count: u32,
    gate: DeviceView<'_>,
    up: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_vit_swiglu"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(gate),
                KernelArg::Buffer(up),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Channel-major 2D spatial patch merger gather (`[H*W, D] -> [(H/m)*(W/m), D*m*m]`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn vit_patch_merge(
    backend: &dyn Backend,
    args: VitMergeArgs,
    src: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    let out_dim = args.dim * args.merge * args.merge;
    let out_toks = (args.grid_h / args.merge) * (args.grid_w / args.merge);
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_vit_patch_merge"),
        &LaunchArgs::new(
            Extent3::new(out_dim.div_ceil(256), out_toks, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Vision adapter GELU (exact `erf` or tanh approximation).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn vit_gelu(
    backend: &dyn Backend,
    count: u32,
    tanh_approx: bool,
    x: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let args = VitGeluArgs {
        count,
        tanh_approx: u32::from(tanh_approx),
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_vit_gelu"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(out),
            ],
        ),
    )
}
