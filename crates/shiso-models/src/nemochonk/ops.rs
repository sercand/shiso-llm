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
    GemmReduction, KernelArg, KernelRef, LaunchArgs, Mxfp8GemmDesc,
};

/// Kernel module name in `shiso-kernels`.
pub const MODULE: &str = "nemochonk";

/// Runtime capability flags probed from the active [`Backend`].
///
/// Allows the NemoChonk loader and forward pass to use optional high-throughput
/// kernels (streaming BF16 GEMV, fused stacked projections, compacted sparse
/// MXFP4 MoE, shared-KV attention, two-stage LM head screening, and fused GDP
/// verification snapshots) without naming any backend crate or breaking backends
/// that ship only the baseline kernel set.
#[derive(Debug, Clone, Copy, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag tracks one independent probed optional kernel family"
)]
pub struct FastCaps {
    /// Streaming 8-warp BF16 GEMV and fused stacked projection splitters.
    pub linear_v8: bool,
    /// Cooperative 16-head shared-KV Sparse MQA attention and device-position KV writes.
    pub mqa_sharedkv: bool,
    /// Two-stage multi-block parallel argmax.
    pub argmax_2stage: bool,
    /// Two-stage Cauchy-Schwarz Q4 target LM head and Q2 draft screening head.
    pub lm_head_screen: bool,
    /// Bit-exact dead-weight compacted MXFP4 W1 + column-major dynamic-sparse W2.
    pub moe_compact_sparse: bool,
    /// Fused 3-in-1 QKV conv1d + single-launch GDP recurrence with inline snapshots.
    pub gdp_fused_snap: bool,
    /// Fused mega-kernels (single-launch W1+ReLU²+W2 MoE, fused layer-boundary BF16
    /// linear+ReLU²/wide-write/RMSNorm-up-wide-write).
    pub fused_mega: bool,
    /// Cross-session batched stateful kernels (GDP, Sparse MQA, DSA indexer, and
    /// batched Q4/Q1 LM head screening).
    pub batched_sessions: bool,
    /// High-throughput Tensor-Core prefill kernels (grouped BF16 MMA MXFP4 MoE,
    /// shared-KV TC FP8 MQA attention, parallel GDP conv1d + Gram-staged scan,
    /// TC DSA indexer scoring, vectorized wide-write, and 2-pass exact BF16 cast).
    pub prefill_fast: bool,
    /// Runtime per-row directional-ablation projection kernel.
    pub abliterate: bool,
    /// SM121-optimized MXFP8 (E4M3 + UE8M0 block-32) decode GEMV & fused variants.
    pub mxfp8_linear: bool,
    /// Two-stage PCA-256 draft head + 3-kernel FP64 Optimal Block Verification.
    pub pca_block_verify: bool,
    /// Anchored Deferred B1 zero-copy GDP rollback (Conv1d + Rank-1 SSM replay).
    pub gdp_b1_replay: bool,
    /// Device-position DSA indexer scoring & radix top-k for unbounded >2K CUDA graphs.
    pub idx_dpos: bool,
    /// Track B cuBLASLt MXFP8 dense prefill kernels (`pack_scales_lt`, `quantize_f32_to_mxfp8_lt`, `bf16_to_f32`).
    pub prefill_mx8: bool,
    /// Dense causal BQ=3 Flash-MQA prefill kernel (`cp.async L2::256B` + `exp2f` + `m16n8k16.f16`).
    pub mqa_dense_bq3: bool,
    /// FP16 Tensor-Core Split-K Decode MQA (`cp.async L2::256B` + `exp2f` + `m16n8k16.f16`).
    pub mqa_tc_splitk: bool,
    /// Chunk-16 TF32 WY GDP prefill (`gdp_wy_prep_chunk16` + `gdp_wy_scan_chunk16_8w`).
    pub gdp_wy_prefill: bool,
    /// Fused Track B BF16 Conv1d + WY GDP prefill + gated RMSNorm->MXFP8.
    pub gdp_wy_fused_conv: bool,
    /// Fused BF16 Clamped-ReLU² -> MXFP8 E4M3 + 128x4 UE8M0 for Dense & Shared FFNs.
    pub ffn_relu2_mx8: bool,
    /// Upgraded FP16 TC + `cp.async.cg.L2::256B` + `exp2f` sparse MQA prefill attention.
    pub mqa_prefill_tc_v2: bool,
    /// Single-pass register-cached dual wide readout and fused write+readout (`num_streams == 3`, `hidden == 3072`).
    pub wide_fused_rw: bool,
    /// Blackwell native `QMMA.SF` MoE W1 + single-copy `w2_col` W2 prefill.
    pub moe_prefill_qmma: bool,
    /// Phase 2 L2-cohorted 2x4 `TRANS_SC` QMMA MoE W1 + `BN=128` BF16 `o_grouped` W2 + parallel glue.
    pub moe_prefill_qmma_v2: bool,
    /// Phase 2 BF16 `wide_streams` + deferred mixer write + fused MXFP8-LT prefill kernels.
    pub wide_prefill_bf16: bool,
    /// Dense causal BQ=4 Flash-MQA prefill kernel (`49,664 B` dynamic SMEM, 2 CTAs/SM).
    pub mqa_dense_bq4: bool,
    /// 8-warp hoisted fused Conv1d+WY prep v2 (`TF32_OUT`, `INV3`, `TRIM_TRI`) + 512T 2-V-tile pipelined WY scan.
    pub gdp_wy_v2: bool,
    /// Persistent-Q native FP8 TC DSA prefill (`BQ=64xBK=64`, 512T 3-pass register radix, pilot+compact+certify+repair).
    pub dsa_prefill_v2: bool,
    /// Split MoE decode (`moe_w1_n768_2np` 2-bit scales + `moe_w2_lean128` `cp.async` sparse dedup) on `CompactedExpertBank`.
    pub moe_split_dec: bool,
    /// Lossless 12-bit BF16 SoA (`Bf16P12`) Tensor-Core projections for MoE `gate+down_proj` and `up_proj`.
    pub bf16_p12: bool,
    /// Lane-native `s_W`-free `SbTileK128` MXFP8 TC decode kernels (`b16` + `b32`) and non-Sb `b32`.
    pub mxfp8_sb_tc: bool,
}

impl FastCaps {
    /// Probes `backend` for each optional fast kernel family.
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "kernel capability probe table")]
    pub fn probe(backend: &dyn Backend) -> Self {
        let has = |name: &'static str| {
            backend
                .max_block_threads(KernelRef::new(MODULE, name))
                .is_some()
        };
        Self {
            linear_v8: has("kernel_nemochonk_linear_bf16_v8")
                && has("kernel_nemochonk_linear_bf16_split6")
                && has("kernel_nemochonk_linear_bf16_split4")
                && has("kernel_nemochonk_linear_bf16_split2"),
            mqa_sharedkv: has("kernel_nemochonk_mqa_sharedkv_splitk")
                && has("kernel_nemochonk_mqa_splitk_reduce")
                && has("kernel_nemochonk_mqa_fp8_attn_sharedkv")
                && has("kernel_nemochonk_mqa_bf16_attn_sharedkv")
                && has("kernel_nemochonk_mqa_fp8_kv_write_dpos")
                && has("kernel_nemochonk_mqa_bf16_kv_write_dpos")
                && has("kernel_nemochonk_idx_k_cache_write_dpos"),
            argmax_2stage: has("kernel_nemochonk_argmax_f32_stage1")
                && has("kernel_nemochonk_argmax_f32_stage2"),
            lm_head_screen: has("kernel_nemochonk_lm_head_pack_shadows")
                && has("kernel_nemochonk_lm_draw_max")
                && has("kernel_nemochonk_lm_draw_collect")
                && has("kernel_nemochonk_lm_head_prep_rows")
                && has("kernel_nemochonk_lm_head_q4_screen")
                && has("kernel_nemochonk_lm_head_q4_anchor")
                && has("kernel_nemochonk_lm_head_q4_collect")
                && has("kernel_nemochonk_lm_head_q4_refine_p1")
                && has("kernel_nemochonk_lm_head_q4_refine_p2")
                && has("kernel_nemochonk_lm_head_q1_screen")
                && has("kernel_nemochonk_lm_head_q2_refine_p1")
                && has("kernel_nemochonk_lm_head_q2_refine_p2"),
            moe_compact_sparse: has("kernel_nemochonk_moe_mxfp4_w1_compact_grouped")
                && has("kernel_nemochonk_moe_mxfp4_w2_colmajor_sparse"),
            gdp_fused_snap: has("kernel_nemochonk_gdp_conv1d_silu_qkv_snap")
                && has("kernel_nemochonk_gdp_recurrence_snap"),
            fused_mega: has("kernel_nemochonk_linear_bf16_v8_relu2")
                && has("kernel_nemochonk_linear_bf16_v8_wide_write")
                && has("kernel_nemochonk_moe_mxfp4_w1w2_fused")
                && has("kernel_nemochonk_moe_reduce_topk_split"),
            batched_sessions: backend.as_pointers().is_some()
                && has("kernel_nemochonk_gdp_conv1d_silu_qkv_batch")
                && has("kernel_nemochonk_gdp_recurrence_batch")
                && has("kernel_nemochonk_mqa_fp8_kv_write_batch")
                && has("kernel_nemochonk_mqa_bf16_kv_write_batch")
                && has("kernel_nemochonk_idx_k_cache_write_batch")
                && has("kernel_nemochonk_idx_scores_batch")
                && has("kernel_nemochonk_idx_topk_select_batch")
                && has("kernel_nemochonk_mqa_fp8_attn_sharedkv_batch")
                && has("kernel_nemochonk_mqa_bf16_attn_sharedkv_batch")
                && has("kernel_nemochonk_lm_head_q4_screen_batch")
                && has("kernel_nemochonk_lm_head_q1_screen_batch")
                && has("kernel_nemochonk_lm_head_q2_refine_p1_batch")
                && has("kernel_nemochonk_lm_head_q2_refine_p2_batch")
                && has("kernel_nemochonk_linear_bf16_v8_b16")
                && has("kernel_nemochonk_linear_bf16_split6_b16")
                && has("kernel_nemochonk_linear_bf16_split4_b16")
                && has("kernel_nemochonk_linear_bf16_split2_b16")
                && has("kernel_nemochonk_linear_bf16_v8_relu2_b16")
                && has("kernel_nemochonk_linear_bf16_v8_wide_write_b16"),
            prefill_fast: has("kernel_nemochonk_f32_to_bf16_lo")
                && has("kernel_nemochonk_wide_write_f32_vec4")
                && has("kernel_nemochonk_moe_plan_groups_prefill")
                && has("kernel_nemochonk_moe_mxfp4_w1_tc_grouped")
                && has("kernel_nemochonk_moe_mxfp4_w2_tc_grouped")
                && has("kernel_nemochonk_mqa_fp8_attn_tc_prefill")
                && has("kernel_nemochonk_mqa_fp8_attn_tc_batch")
                && has("kernel_nemochonk_gdp_conv1d_silu_qkv_prefill")
                && has("kernel_nemochonk_gdp_conv1d_qkv_state_update")
                && has("kernel_nemochonk_gdp_prefill_prep")
                && has("kernel_nemochonk_gdp_prefill_scan")
                && has("kernel_nemochonk_gdp_prefill_scan_batch")
                && has("kernel_nemochonk_idx_scores_tc"),
            abliterate: has("kernel_nemochonk_abliterate_project_f32"),
            mxfp8_linear: has("kernel_nemochonk_quantize_bf16_to_mxfp8")
                && has("kernel_nemochonk_linear_mxfp8")
                && has("kernel_nemochonk_linear_mxfp8_b16")
                && has("kernel_nemochonk_linear_mxfp8_split6")
                && has("kernel_nemochonk_linear_mxfp8_split6_b16")
                && has("kernel_nemochonk_linear_mxfp8_split4")
                && has("kernel_nemochonk_linear_mxfp8_split4_b16")
                && has("kernel_nemochonk_linear_mxfp8_relu2")
                && has("kernel_nemochonk_linear_mxfp8_relu2_b16")
                && has("kernel_nemochonk_linear_mxfp8_wide_write")
                && has("kernel_nemochonk_linear_mxfp8_wide_write_b16"),
            pca_block_verify: has("kernel_nemochonk_pca_pack_u_fp8")
                && has("kernel_nemochonk_gather_strided_u32")
                && has("kernel_nemochonk_pca_project_h")
                && has("kernel_nemochonk_pca_shortlist_r256_b1")
                && has("kernel_nemochonk_pca_shortlist_r256_b4")
                && has("kernel_nemochonk_pca_rerank_mxfp8")
                && has("kernel_nemochonk_pca_rerank_bf16")
                && has("kernel_nemochonk_pca_finalize_sparse_draft")
                && has("kernel_nemochonk_pv_k1_tile_max")
                && has("kernel_nemochonk_pv_k2_norm_race")
                && has("kernel_nemochonk_pv_k3_block_verify"),
            gdp_b1_replay: has("kernel_nemochonk_gdp_conv1d_silu_qkv_b1")
                && has("kernel_nemochonk_gdp_recurrence_b1")
                && has("kernel_nemochonk_gdp_conv1d_silu_qkv_b1_batch")
                && has("kernel_nemochonk_gdp_recurrence_b1_batch")
                && has("kernel_nemochonk_gdp_flush_conv_b1")
                && has("kernel_nemochonk_gdp_flush_ssm_b1"),
            idx_dpos: has("kernel_nemochonk_idx_scores_dpos")
                && has("kernel_nemochonk_idx_topk_dpos"),
            prefill_mx8: has("kernel_nemochonk_pack_mxfp8_scales_lt")
                && has("kernel_nemochonk_quantize_f32_to_mxfp8_lt")
                && has("kernel_nemochonk_bf16_to_f32"),
            mqa_dense_bq3: has("kernel_nemochonk_mqa_fp8_attn_dense_bq3"),
            mqa_tc_splitk: has("kernel_nemochonk_mqa_sharedkv_fp8_tc_splitk"),
            gdp_wy_prefill: has("kernel_nemochonk_gdp_wy_prep_chunk16")
                && has("kernel_nemochonk_gdp_wy_scan_chunk16_8w"),
            gdp_wy_fused_conv: has("kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_bf16")
                && has("kernel_nemochonk_gdp_conv1d_qkv_state_update_bf16")
                && has("kernel_nemochonk_gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt")
                && has("kernel_nemochonk_gdp_wy_scan_chunk16_8w"),
            ffn_relu2_mx8: has("kernel_nemochonk_bf16_clamped_relu2_to_mxfp8_lt"),
            mqa_prefill_tc_v2: has("kernel_nemochonk_mqa_fp8_attn_tc_prefill_v2"),
            wide_fused_rw: has("kernel_nemochonk_wide_read_dual_rmsnorm_bf16")
                && has("kernel_nemochonk_wide_write_and_read_rmsnorm_bf16")
                && has("kernel_nemochonk_wide_write_and_dual_read_rmsnorm_bf16"),
            moe_prefill_qmma: has("kernel_nemochonk_quantize_f32_to_mxfp8_perm")
                && has("kernel_nemochonk_moe_mxfp4_w1_qmma_grouped")
                && has("kernel_nemochonk_moe_mxfp4_w1_qmma_bm96_grouped")
                && has("kernel_nemochonk_moe_mxfp4_w2_qmma_grouped")
                && has("kernel_nemochonk_moe_mxfp4_w2_qmma_bm96_grouped"),
            moe_prefill_qmma_v2: has("kernel_nemochonk_quantize_f32_to_mxfp8_perm")
                && has("kernel_nemochonk_moe_pf_bucket_hist")
                && has("kernel_nemochonk_moe_pf_bucket_emit_par")
                && has("kernel_nemochonk_moe_pf_scatter")
                && has("kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm64")
                && has("kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm96")
                && has("kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm64")
                && has("kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm96")
                && has("kernel_nemochonk_moe_combine_grouped_bf16_vec8"),
            wide_prefill_bf16: has("kernel_nemochonk_embed_wide_bf16streams")
                && has("kernel_nemochonk_wide_read_rmsnorm_bf16streams")
                && has("kernel_nemochonk_wide_defer_read_rmsnorm_mxfp8_lt_bf16streams")
                && has("kernel_nemochonk_wide_write_deferred_dual_read_bf16streams"),
            mqa_dense_bq4: has("kernel_nemochonk_mqa_fp8_attn_dense_bq4"),
            gdp_wy_v2: has("kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_v2")
                && has("kernel_nemochonk_gdp_wy_scan_chunk16_512t_2vt_pipe")
                && has("kernel_nemochonk_gdp_conv1d_qkv_state_update_bf16")
                && has("kernel_nemochonk_gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt"),
            dsa_prefill_v2: has("kernel_nemochonk_dsa_pf_dense_score")
                && has("kernel_nemochonk_dsa_pf_dense_radix_512_8")
                && has("kernel_nemochonk_dsa_pf_dense_radix_512_16")
                && has("kernel_nemochonk_dsa_pf_dense_radix_512_24")
                && has("kernel_nemochonk_dsa_pf_pilot_score")
                && has("kernel_nemochonk_dsa_pf_pilot_thresh")
                && has("kernel_nemochonk_dsa_pf_persist_compact")
                && has("kernel_nemochonk_dsa_pf_certify_reg_512")
                && has("kernel_nemochonk_dsa_pf_repair_score")
                && has("kernel_nemochonk_dsa_pf_repair_select")
                && has("kernel_nemochonk_dsa_pf_repair_overflow"),
            moe_split_dec: has("kernel_nemochonk_moe_pack_w1_sc2")
                && has("kernel_nemochonk_moe_plan_dedup_tiles")
                && has("kernel_nemochonk_moe_w1_n768_2np")
                && has("kernel_nemochonk_moe_w2_lean128"),
            bf16_p12: has("kernel_nemochonk_build_bf16_p12")
                && has("kernel_nemochonk_bf16_p12_soa_tc_dual_b16")
                && has("kernel_nemochonk_bf16_p12_soa_tc_dual_b32")
                && has("kernel_nemochonk_bf16_p12_soa_tc_k768_b16")
                && has("kernel_nemochonk_bf16_p12_soa_tc_k768_b32"),
            mxfp8_sb_tc: has("kernel_nemochonk_build_mx8_sb3072_ln")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_b16")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_b32")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b16")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b32")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_split6_b16")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_split6_b32")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_split4_b16")
                && has("kernel_nemochonk_linear_mxfp8_sb_tc_split4_b32")
                && has("kernel_nemochonk_linear_mxfp8_b32")
                && has("kernel_nemochonk_linear_mxfp8_wide_write_b32"),
        }
    }
}

/// Number of partial blocks used by two-stage parallel argmax.
pub const ARGMAX_STAGE1_BLOCKS: u32 = 64;

/// Number of screening blocks used by the 1-bit MTP draft LM head (`1` candidate per block, `8 × 48 SMs`).
pub const DRAFT_Q2_SCREEN_BLOCKS: u32 = 384;

/// Number of parallel refinement blocks per row used by `lm_head_q4_greedy`.
pub const Q4_REFINE_STAGE1_BLOCKS: u32 = 16;

/// Maximum split-K factor used by `moe_mxfp4_w1w2_fused`.
pub const MOE_W1W2_K_SPLITS_MAX: u32 = 8;

/// Per-row packed int8 activation stride (in `u32` words) used by `lm_head_q4_greedy`.
pub const LM_XPACK_STRIDE_U32: u32 = 1280;

/// Maximum per-row survivor capacity for exact Q4 Cauchy-Schwarz LM head refinement.
pub const TARGET_Q4_SURVIVOR_CAP: u32 = 32_768;

/// Maximum rows handled by the batched decode Tensor-Core linear kernels (`b16`/`b32`).
pub const V8_BATCH_MAX_ROWS: u32 = 32;

/// Threshold above which BF16 linear projections dispatch to device BLAS when available.
pub const BLAS_MIN_ROWS: u32 = 5;

/// Row width in bytes of one FP8 Sparse MQA KV cache slot.
pub const FP8_MQA_KV_ROW_BYTES: u64 = 528;

/// Row width in bytes of one BF16 Sparse MQA KV cache slot (`2 * head_dim * 2` for `head_dim = 256`).
pub const BF16_MQA_KV_ROW_BYTES: u64 = 1024;

/// Default split-K factor used for long-context Sparse MQA decode passes.
pub const MQA_SPLITK_SPLITS: u32 = 32;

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
    if hidden.is_multiple_of(4)
        && backend
            .max_block_threads(KernelRef::new(
                MODULE,
                "kernel_nemochonk_wide_write_f32_vec4",
            ))
            .is_some()
    {
        return backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_wide_write_f32_vec4"),
            &LaunchArgs::new(
                Extent3::new((hidden / 4).div_ceil(256), rows, 1),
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
        );
    }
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

/// Position source for a cooperative split-K attention pass.
#[derive(Clone, Copy, Debug)]
pub enum MqaPositions<'a> {
    /// Single session. Graph replay can read the start position from this scalar.
    Single(DeviceView<'a>),
    /// Per-row session indices and absolute positions. The KV view is a
    /// table of device pointers, one per session.
    Batch(DeviceView<'a>),
}

/// Share each key across heads and reduce independent ranges of the key list.
///
/// # Errors
/// Returns an error for an unsupported launch shape or backend failure.
pub fn mqa_sharedkv_splitk(
    backend: &dyn Backend,
    args: MqaSharedKvArgs,
    positions: MqaPositions<'_>,
    fp8: bool,
    views: &MqaSplitkViews<'_>,
) -> CoreResult<()> {
    if !(1..=32).contains(&args.rows) || !(1..=16).contains(&args.n_heads) || args.head_dim != 256 {
        return Err(CoreError::InvalidValue {
            key: "mqa_sharedkv_splitk",
            value: format!("unsupported shape {args:?}"),
        });
    }
    let (batch, pos) = match positions {
        MqaPositions::Single(view) => (0u32, view),
        MqaPositions::Batch(view) => (1u32, view),
    };
    let use_fp8_tc = fp8
        && args.n_heads == 16
        && args.head_dim == 256
        && backend
            .max_block_threads(KernelRef::new(
                MODULE,
                "kernel_nemochonk_mqa_sharedkv_fp8_tc_splitk",
            ))
            .is_some();
    let splits = if use_fp8_tc {
        if args.rows <= 4 { 12 } else { 8 }
    } else {
        MQA_SPLITK_SPLITS
    };
    if use_fp8_tc {
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_mqa_sharedkv_fp8_tc_splitk"),
            &LaunchArgs::new(
                Extent3::new(args.rows, splits, 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Bytes(bytes_of(&batch)),
                    KernelArg::Buffer(pos),
                    KernelArg::Buffer(views.q),
                    KernelArg::Buffer(views.kv_cache),
                    KernelArg::Buffer(views.topk_indices),
                    KernelArg::Buffer(views.partial_acc),
                    KernelArg::Buffer(views.partial_ml),
                ],
            ),
        )?;
    } else {
        let format = u32::from(fp8);
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_mqa_sharedkv_splitk"),
            &LaunchArgs::new(
                Extent3::new(args.rows, splits, 1),
                Extent3::linear(512),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Bytes(bytes_of(&format)),
                    KernelArg::Bytes(bytes_of(&batch)),
                    KernelArg::Buffer(pos),
                    KernelArg::Buffer(views.q),
                    KernelArg::Buffer(views.kv_cache),
                    KernelArg::Buffer(views.topk_indices),
                    KernelArg::Buffer(views.partial_acc),
                    KernelArg::Buffer(views.partial_ml),
                ],
            ),
        )?;
    }
    mqa_splitk_reduce(
        backend,
        MqaSplitkReduceArgs {
            rows: args.rows,
            n_heads: args.n_heads,
            head_dim: args.head_dim,
            splits,
        },
        views.partial_acc,
        views.partial_ml,
        views.out,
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

// ---- fast decode, compacted sparse MoE, and screened LM head ABI -----------

/// Arguments for `kernel_nemochonk_linear_bf16_split6`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearSplit6Args {
    /// Activation rows (`1..=4`).
    pub rows: u32,
    /// Shared input width.
    pub in_dim: u32,
    /// Output width 0 (`q`).
    pub d0: u32,
    /// Output width 1 (`k`).
    pub d1: u32,
    /// Output width 2 (`v`).
    pub d2: u32,
    /// Output width 3 (`gate`).
    pub d3: u32,
    /// Output width 4 (`decay`).
    pub d4: u32,
    /// Output width 5 (`beta`).
    pub d5: u32,
}
const _: () = assert!(size_of::<LinearSplit6Args>() == 32);

/// Arguments for `kernel_nemochonk_linear_bf16_split4`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearSplit4Args {
    /// Activation rows (`1..=4`).
    pub rows: u32,
    /// Shared input width.
    pub in_dim: u32,
    /// Output width 0 (`q`).
    pub d0: u32,
    /// Output width 1 (`k`).
    pub d1: u32,
    /// Output width 2 (`v`).
    pub d2: u32,
    /// Output width 3 (`idx_k`).
    pub d3: u32,
}
const _: () = assert!(size_of::<LinearSplit4Args>() == 24);

/// Arguments for `kernel_nemochonk_linear_bf16_split2`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearSplit2Args {
    /// Activation rows (`1..=4`).
    pub rows: u32,
    /// Shared input width.
    pub in_dim: u32,
    /// Output width 0 (`gate`).
    pub d0: u32,
    /// Output width 1 (`down_proj`).
    pub d1: u32,
}
const _: () = assert!(size_of::<LinearSplit2Args>() == 16);

/// Arguments for `kernel_nemochonk_mqa_{fp8,bf16}_attn_sharedkv`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaSharedKvArgs {
    /// Query rows.
    pub rows: u32,
    /// Query head count (`16`).
    pub n_heads: u32,
    /// Head width (`256`).
    pub head_dim: u32,
    /// Host starting position (used when `use_pos_dev == 0`).
    pub pos0: u32,
    /// Sparse top-k key limit (`2048`).
    pub topk: u32,
    /// Non-zero to read `pos0` from device `pos_dev[0] + pos_offset`.
    pub use_pos_dev: u32,
    /// Constant step offset added to `pos_dev[0]`.
    pub pos_offset: u32,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
}
const _: () = assert!(size_of::<MqaSharedKvArgs>() == 32);

/// Arguments for `kernel_nemochonk_*_kv_write_dpos` and `..._idx_k_cache_write_dpos`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct KvWriteDposArgs {
    /// Token rows.
    pub rows: u32,
    /// Head width (`256` for MQA, `128` for indexer).
    pub head_dim: u32,
    /// Allocated cache slot capacity.
    pub kv_cap: u32,
    /// Constant step offset added to `pos_dev[0]`.
    pub pos_offset: u32,
    /// LayerNorm epsilon (indexer K write only).
    pub eps: f32,
    /// FP8 amax floor.
    pub amax_floor: f32,
}
const _: () = assert!(size_of::<KvWriteDposArgs>() == 24);

/// Arguments for `kernel_nemochonk_lm_head_pack_shadows`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmPackArgs {
    /// Vocabulary row count.
    pub vocab: u32,
    /// Hidden width (`% 64 == 0`).
    pub in_dim: u32,
}
const _: () = assert!(size_of::<LmPackArgs>() == 8);

/// Arguments for `kernel_nemochonk_lm_head_{prep_rows,q4_screen,q4_anchor,q2_screen}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmScreenArgs {
    /// Query rows (`1..=4`).
    pub rows: u32,
    /// Vocabulary row count.
    pub vocab: u32,
    /// Hidden width (`% 64 == 0`).
    pub in_dim: u32,
    /// Non-zero when `suppressed_mask` bitset should mask suppressed IDs.
    pub has_suppressed: u32,
}
const _: () = assert!(size_of::<LmScreenArgs>() == 16);

/// Arguments for `kernel_nemochonk_lm_head_q4_{collect,refine}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmCollectArgs {
    /// Query rows (`1..=4`).
    pub rows: u32,
    /// Vocabulary row count.
    pub vocab: u32,
    /// Maximum survivor slots per row.
    pub cap: u32,
    /// Hidden width.
    pub in_dim: u32,
}
const _: () = assert!(size_of::<LmCollectArgs>() == 16);

/// Arguments for `kernel_nemochonk_lm_head_q2_refine`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmQ2RefineArgs {
    /// Vocabulary row count.
    pub vocab: u32,
    /// Hidden width.
    pub in_dim: u32,
    /// Candidate count to refine in exact BF16.
    pub n_cand: u32,
    /// Output slot index written into `step_tokens`.
    pub out_slot: u32,
}
const _: () = assert!(size_of::<LmQ2RefineArgs>() == 16);

/// Per-expert compaction metadata (`offset` in live neurons, `n_live` live neurons).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ExpertMeta {
    /// Starting live-neuron offset in the layer's compacted arrays.
    pub offset: u32,
    /// Number of live (non-dead) neurons for this expert (`<= 4096`).
    pub n_live: u32,
}
const _: () = assert!(size_of::<ExpertMeta>() == 8);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w1_compact_grouped`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW1CompactArgs {
    /// Token rows.
    pub rows: u32,
    /// Experts per token.
    pub top_k: u32,
    /// Latent input width (`768`).
    pub in_dim: u32,
    /// Stride of `act_out` per pair (`expert_hidden_dim`, `4096`).
    pub max_out_dim: u32,
    /// Number of 32-bit words per pair in `act_mask` (`max_out_dim.div_ceil(32)`).
    pub mask_words: u32,
    /// Clamped squared-ReLU clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1CompactArgs>() == 24);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w2_colmajor_sparse`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW2SparseArgs {
    /// Token rows.
    pub rows: u32,
    /// Experts per token.
    pub top_k: u32,
    /// Stride of `act` per pair (`expert_hidden_dim`, `4096`).
    pub max_in_dim: u32,
    /// Latent output width (`768`).
    pub out_dim: u32,
    /// Original 32-column block count (`expert_hidden_dim / 32`, `128`).
    pub orig_k_blocks: u32,
    /// Number of 32-bit words per pair in `act_mask`.
    pub mask_words: u32,
}
const _: () = assert!(size_of::<MoeW2SparseArgs>() == 24);

/// Arguments for `kernel_nemochonk_gdp_conv1d_silu_qkv_snap`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpConvQkvSnapArgs {
    /// Token rows.
    pub rows: u32,
    /// Q channel count.
    pub q_channels: u32,
    /// K channel count.
    pub k_channels: u32,
    /// V channel count.
    pub v_channels: u32,
    /// Causal convolution width (`4`).
    pub kernel_size: u32,
    /// Non-zero to write post-row `0..rows-2` lag snapshots.
    pub save_snaps: u32,
}
const _: () = assert!(size_of::<GdpConvQkvSnapArgs>() == 24);

/// Arguments for `kernel_nemochonk_gdp_recurrence_snap`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpRecSnapArgs {
    /// Token rows.
    pub rows: u32,
    /// Value head count.
    pub n_heads: u32,
    /// Q/K head width (`128`).
    pub qk_dim: u32,
    /// V head width (`64`).
    pub v_dim: u32,
    /// Householder updates per token (`3`).
    pub num_householder: u32,
    /// Non-zero to write post-row `0..rows-2` state snapshots.
    pub save_snaps: u32,
    /// L2 norm epsilon (`1e-6`).
    pub eps: f32,
    /// Query scale (`qk_dim^-0.5`).
    pub q_scale: f32,
}
const _: () = assert!(size_of::<GdpRecSnapArgs>() == 32);

/// Arguments for `kernel_nemochonk_argmax_f32_stage{1,2}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ArgmaxStageArgs {
    /// Logit rows.
    pub rows: u32,
    /// Vocabulary width.
    pub vocab: u32,
    /// Stage-1 block count per row.
    pub n_blocks: u32,
}
const _: () = assert!(size_of::<ArgmaxStageArgs>() == 12);

/// Output buffer views for [`linear_bf16_split6`].
#[derive(Debug)]
pub struct Split6Views<'a> {
    /// Output 0 (`q`).
    pub o0: DeviceView<'a>,
    /// Output 1 (`k`).
    pub o1: DeviceView<'a>,
    /// Output 2 (`v`).
    pub o2: DeviceView<'a>,
    /// Output 3 (`gate`).
    pub o3: DeviceView<'a>,
    /// Output 4 (`decay`).
    pub o4: DeviceView<'a>,
    /// Output 5 (`beta`).
    pub o5: DeviceView<'a>,
}

/// Output buffer views for [`linear_bf16_split4`].
#[derive(Debug)]
pub struct Split4Views<'a> {
    /// Output 0 (`q`).
    pub o0: DeviceView<'a>,
    /// Output 1 (`k`).
    pub o1: DeviceView<'a>,
    /// Output 2 (`v`).
    pub o2: DeviceView<'a>,
    /// Output 3 (`idx_k`).
    pub o3: DeviceView<'a>,
}

/// Buffer views for [`gdp_conv1d_silu_qkv_snap`].
#[derive(Debug)]
pub struct GdpConvQkvSnapViews<'a> {
    /// Raw Q input.
    pub q_src: DeviceView<'a>,
    /// Raw K input.
    pub k_src: DeviceView<'a>,
    /// Raw V input.
    pub v_src: DeviceView<'a>,
    /// Q conv1d weights.
    pub q_w: DeviceView<'a>,
    /// K conv1d weights.
    pub k_w: DeviceView<'a>,
    /// V conv1d weights.
    pub v_w: DeviceView<'a>,
    /// Q lag state (in place).
    pub q_state: DeviceView<'a>,
    /// K lag state (in place).
    pub k_state: DeviceView<'a>,
    /// V lag state (in place).
    pub v_state: DeviceView<'a>,
    /// Convolved Q output.
    pub q_dst: DeviceView<'a>,
    /// Convolved K output.
    pub k_dst: DeviceView<'a>,
    /// Convolved V output.
    pub v_dst: DeviceView<'a>,
    /// Contiguous Q lag snapshot array (`[max_depth, lags, q_ch]`).
    pub q_snaps: DeviceView<'a>,
    /// Contiguous K lag snapshot array (`[max_depth, lags, k_ch]`).
    pub k_snaps: DeviceView<'a>,
    /// Contiguous V lag snapshot array (`[max_depth, lags, v_ch]`).
    pub v_snaps: DeviceView<'a>,
}

/// Buffer views for [`moe_mxfp4_w1_compact_grouped`].
#[derive(Debug)]
pub struct MoeW1CompactViews<'a> {
    /// Latent input activations (`F32 [rows, in_dim]`).
    pub input: DeviceView<'a>,
    /// Compacted MXFP4 W1 weights (`U8 [total_live, in_dim / 2]`).
    pub w1_compact: DeviceView<'a>,
    /// Compacted MXFP4 W1 scales (`U8 [total_live, in_dim / 32]`).
    pub s1_compact: DeviceView<'a>,
    /// Per-expert `(offset, n_live)` table (`[n_experts]`).
    pub meta: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Grouped work items.
    pub items: DeviceView<'a>,
    /// Active work-item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Activation output (`F32 [rows * top_k, max_out_dim]`).
    pub act_out: DeviceView<'a>,
    /// Zero-atomic 32-bit active neuron bitmask (`U32 [rows * top_k, mask_words]`).
    pub act_mask: DeviceView<'a>,
}

/// Buffer views for [`moe_mxfp4_w2_colmajor_sparse`].
#[derive(Debug)]
pub struct MoeW2SparseViews<'a> {
    /// Clamped-ReLU² activations (`F32 [rows * top_k, max_in_dim]`).
    pub act: DeviceView<'a>,
    /// Active neuron bitmask from W1 (`U32 [rows * top_k, mask_words]`).
    pub act_mask: DeviceView<'a>,
    /// Compacted column-major MXFP4 W2 weights (`U8 [total_live, out_dim / 2]`).
    pub w2_col: DeviceView<'a>,
    /// Block-major UE8M0 W2 scales (`U8 [n_experts, orig_k_blocks, out_dim]`).
    pub s2_blk: DeviceView<'a>,
    /// Per-live-column original 32-col block index (`U8 [total_live]`).
    pub live_blk_idx: DeviceView<'a>,
    /// Per-expert `(offset, n_live)` table (`[n_experts]`).
    pub meta: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Grouped work items.
    pub items: DeviceView<'a>,
    /// Active work-item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Per-slot latent outputs (`F32 [rows * top_k, out_dim]`).
    pub slots_out: DeviceView<'a>,
}

/// Buffer views for [`lm_head_pack_shadows`].
#[derive(Debug)]
pub struct LmHeadPackViews<'a> {
    /// Source BF16 LM head (`[vocab, in_dim]`).
    pub w_bf16: DeviceView<'a>,
    /// Destination 4-bit shadow weights (`[vocab, in_dim / 2]`).
    pub q4_out: DeviceView<'a>,
    /// Destination 4-bit FP16 block scales (`[vocab, in_dim / 64]`).
    pub s4_out: DeviceView<'a>,
    /// Destination exact per-row `(||w - w_hat||_2, ||w_hat||_2)` norms (`F32 [vocab, 2]`).
    pub err_norm_out: DeviceView<'a>,
    /// Destination 1-bit draft shadow weights (`[vocab, in_dim / 8]`).
    pub q2_out: DeviceView<'a>,
    /// Destination FP16 draft row scales (`[vocab]`).
    pub s2_out: DeviceView<'a>,
}

/// Buffer views for [`lm_head_q4_greedy`].
#[derive(Debug)]
pub struct LmHeadQ4GreedyViews<'a> {
    /// Input hidden rows (`F32 [rows, in_dim]`).
    pub x: DeviceView<'a>,
    /// Exact BF16 LM head (`BF16 [vocab, in_dim]`).
    pub w_bf16: DeviceView<'a>,
    /// 4-bit shadow weights (`U8 [vocab, in_dim / 2]`).
    pub q4: DeviceView<'a>,
    /// 4-bit FP16 scales (`U16 [vocab, in_dim / 64]`).
    pub s4: DeviceView<'a>,
    /// Per-row `(||w - w_hat||_2, ||w_hat||_2)` norms (`F32 [vocab, 2]`).
    pub err_norm: DeviceView<'a>,
    /// Optional suppressed-token bitmask (`U32 [vocab.div_ceil(32)]`).
    pub suppressed_mask: DeviceView<'a>,
    /// Scratch: per-row packed int8 activation buffer (`U32 [rows, LM_XPACK_STRIDE_U32]`).
    pub norm_x: DeviceView<'a>,
    /// Scratch: per-row best lower-bound ordered f32 (`U32 [rows]`).
    pub best_lb_ord: DeviceView<'a>,
    /// Scratch: per-row packed `(approx_ord << 32) | vocab_id` (`U64 [rows]`).
    pub best_approx_pair: DeviceView<'a>,
    /// Scratch: per-row upper bounds (`F32 [rows, vocab]`).
    pub ub: DeviceView<'a>,
    /// Scratch: per-row survivor IDs (`U32 [rows, cap]`).
    pub survivors: DeviceView<'a>,
    /// Scratch: per-row survivor counts (`U32 [rows]`).
    pub surv_count: DeviceView<'a>,
    /// Scratch: stage-2b partial max values (`F32 [rows, Q4_REFINE_STAGE1_BLOCKS]`).
    pub part_val: DeviceView<'a>,
    /// Scratch: stage-2b partial winning indices (`I32 [rows, Q4_REFINE_STAGE1_BLOCKS]`).
    pub part_idx: DeviceView<'a>,
    /// Output exact greedy token IDs (`I32 [rows]`; `-2` signals rare overflow fallback).
    pub picks: DeviceView<'a>,
}

/// Buffer views for [`lm_head_q2_draft`].
#[derive(Debug)]
pub struct LmHeadQ2DraftViews<'a> {
    /// Per-row keyed draw hint (key low/high words, position, temperature bits).
    pub noise: DeviceView<'a>,
    /// Input hidden row (`F32 [1, in_dim]`).
    pub x: DeviceView<'a>,
    /// Exact BF16 LM head (`BF16 [vocab, in_dim]`).
    pub w_bf16: DeviceView<'a>,
    /// 1-bit shadow weights (`U8 [vocab, in_dim / 8]`).
    pub q2: DeviceView<'a>,
    /// FP16 row scales (`U16 [vocab]`).
    pub s2: DeviceView<'a>,
    /// Optional suppressed-token bitmask (`U32 [vocab.div_ceil(32)]`).
    pub suppressed_mask: DeviceView<'a>,
    /// Scratch candidate buffer (`U32 [DRAFT_Q2_SCREEN_BLOCKS]`).
    pub cand_ids: DeviceView<'a>,
    /// Scratch stage-2a block winner logits (`F32 [32]`).
    pub part_val: DeviceView<'a>,
    /// Scratch stage-2a block winner token IDs (`I32 [32]`).
    pub part_idx: DeviceView<'a>,
    /// Device draft token array (`U32 [depth + 1]`); writes slot `out_slot`.
    pub step_tokens: DeviceView<'a>,
}

/// 8-warp streaming BF16 linear projection (`rows <= 16`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_v8(
    backend: &dyn Backend,
    args: LinearArgs,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_v8", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_v8_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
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

/// Fused 6-way stacked BF16 linear projection (GDP `q, k, v, gate, decay, beta`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_split6(
    backend: &dyn Backend,
    args: LinearSplit6Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    outs: &Split6Views<'_>,
) -> CoreResult<()> {
    let total_out = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_split6", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_split6_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(total_out.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(outs.o0),
                KernelArg::Buffer(outs.o1),
                KernelArg::Buffer(outs.o2),
                KernelArg::Buffer(outs.o3),
                KernelArg::Buffer(outs.o4),
                KernelArg::Buffer(outs.o5),
            ],
        ),
    )
}

/// Fused 4-way stacked BF16 linear projection (Sparse MQA `q, k, v, idx_k`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_split4(
    backend: &dyn Backend,
    args: LinearSplit4Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    outs: &Split4Views<'_>,
) -> CoreResult<()> {
    let total_out = args.d0 + args.d1 + args.d2 + args.d3;
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_split4", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_split4_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(total_out.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(outs.o0),
                KernelArg::Buffer(outs.o1),
                KernelArg::Buffer(outs.o2),
                KernelArg::Buffer(outs.o3),
            ],
        ),
    )
}

/// Fused 2-way stacked BF16 linear projection (Shortcut MoE `gate, down_proj`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_split2(
    backend: &dyn Backend,
    args: LinearSplit2Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    o0: DeviceView<'_>,
    o1: DeviceView<'_>,
) -> CoreResult<()> {
    let total_out = args.d0 + args.d1;
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_split2", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_split2_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(total_out.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w),
                KernelArg::Buffer(o0),
                KernelArg::Buffer(o1),
            ],
        ),
    )
}

/// Two-stage multi-block parallel deterministic argmax over `[rows, vocab]` FP32 logits.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn argmax_f32_2stage(
    backend: &dyn Backend,
    args: ArgmaxArgs,
    logits: DeviceView<'_>,
    part_val: DeviceView<'_>,
    part_idx: DeviceView<'_>,
    picks: DeviceView<'_>,
) -> CoreResult<()> {
    let s_args = ArgmaxStageArgs {
        rows: args.rows,
        vocab: args.vocab,
        n_blocks: ARGMAX_STAGE1_BLOCKS,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_argmax_f32_stage1"),
        &LaunchArgs::new(
            Extent3::new(ARGMAX_STAGE1_BLOCKS, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s_args)),
                KernelArg::Buffer(logits),
                KernelArg::Buffer(part_val),
                KernelArg::Buffer(part_idx),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_argmax_f32_stage2"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(64),
            &[
                KernelArg::Bytes(bytes_of(&s_args)),
                KernelArg::Buffer(part_val),
                KernelArg::Buffer(part_idx),
                KernelArg::Buffer(picks),
            ],
        ),
    )
}

/// Cooperative 16-head shared-KV FP8 Sparse MQA attention.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn_sharedkv(
    backend: &dyn Backend,
    args: MqaSharedKvArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    pos_dev: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_sharedkv"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(pos_dev),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Cooperative 16-head shared-KV BF16 Sparse MQA attention.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_attn_sharedkv(
    backend: &dyn Backend,
    args: MqaSharedKvArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    pos_dev: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn_sharedkv"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(pos_dev),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Device-position FP8 MQA KV cache write for graph capture.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_kv_write_dpos(
    backend: &dyn Backend,
    args: KvWriteDposArgs,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    pos_dev: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write_dpos"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(pos_dev),
                KernelArg::Buffer(kv_cache),
            ],
        ),
    )
}

/// Device-position BF16 MQA KV cache write for graph capture.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_kv_write_dpos(
    backend: &dyn Backend,
    args: KvWriteDposArgs,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    pos_dev: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_kv_write_dpos"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(pos_dev),
                KernelArg::Buffer(kv_cache),
            ],
        ),
    )
}

/// Device-position FP8 indexer K cache write for graph capture.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_k_cache_write_dpos(
    backend: &dyn Backend,
    args: KvWriteDposArgs,
    k: DeviceView<'_>,
    norm_w: DeviceView<'_>,
    norm_b: DeviceView<'_>,
    pos_dev: DeviceView<'_>,
    k_cache: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_k_cache_write_dpos"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(k),
                KernelArg::Buffer(norm_w),
                KernelArg::Buffer(norm_b),
                KernelArg::Buffer(pos_dev),
                KernelArg::Buffer(k_cache),
            ],
        ),
    )
}

/// Single-launch 3-in-1 Q/K/V GDP conv1d + SiLU with optional inline lag snapshots.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_conv1d_silu_qkv_snap(
    backend: &dyn Backend,
    args: GdpConvQkvSnapArgs,
    views: &GdpConvQkvSnapViews<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu_qkv_snap"),
        &LaunchArgs::new(
            Extent3::linear(total.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_w),
                KernelArg::Buffer(views.k_w),
                KernelArg::Buffer(views.v_w),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
                KernelArg::Buffer(views.q_dst),
                KernelArg::Buffer(views.k_dst),
                KernelArg::Buffer(views.v_dst),
                KernelArg::Buffer(views.q_snaps),
                KernelArg::Buffer(views.k_snaps),
                KernelArg::Buffer(views.v_snaps),
            ],
        ),
    )
}

/// Single-launch multi-Householder GDP recurrence with optional inline state snapshots.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_recurrence_snap(
    backend: &dyn Backend,
    args: GdpRecSnapArgs,
    views: &GdpRecurrenceViews<'_>,
    state_snaps: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence_snap"),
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
                KernelArg::Buffer(state_snaps),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Compacted grouped MXFP4 W1 + Clamped-ReLU² + zero-atomic active bitmask.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w1_compact_grouped(
    backend: &dyn Backend,
    args: MoeW1CompactArgs,
    max_live: u32,
    max_items: u32,
    views: &MoeW1CompactViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1_compact_grouped"),
        &LaunchArgs::new(
            Extent3::new(max_live.div_ceil(32).max(1), max_items.max(1), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.input),
                KernelArg::Buffer(views.w1_compact),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.act_out),
                KernelArg::Buffer(views.act_mask),
            ],
        ),
    )
}

/// Compacted column-major dynamic-sparse grouped MXFP4 W2.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w2_colmajor_sparse(
    backend: &dyn Backend,
    args: MoeW2SparseArgs,
    max_items: u32,
    views: &MoeW2SparseViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2_colmajor_sparse"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(256).max(1), max_items.max(1), 1),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.act),
                KernelArg::Buffer(views.act_mask),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.live_blk_idx),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.slots_out),
            ],
        ),
    )
}

/// Packs 4-bit Cauchy-Schwarz and 1-bit draft LM head shadows from BF16 `output.weight`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn lm_head_pack_shadows(
    backend: &dyn Backend,
    args: LmPackArgs,
    views: &LmHeadPackViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_pack_shadows"),
        &LaunchArgs::new(
            Extent3::linear(args.vocab.div_ceil(4)),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.w_bf16),
                KernelArg::Buffer(views.q4_out),
                KernelArg::Buffer(views.s4_out),
                KernelArg::Buffer(views.err_norm_out),
                KernelArg::Buffer(views.q2_out),
                KernelArg::Buffer(views.s2_out),
            ],
        ),
    )
}

/// Exact 2-stage Cauchy-Schwarz Q4 target LM head + exact BF16 survivor refinement.
///
/// Writes exact greedy picks into `views.picks` (or `-2` on rare survivor-cap overflow,
/// signalling the caller to fall back to full BF16 for that row).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn lm_head_q4_greedy(
    backend: &dyn Backend,
    args: LmScreenArgs,
    cap: u32,
    views: &LmHeadQ4GreedyViews<'_>,
) -> CoreResult<()> {
    lm_head_q4_greedy_with_screen(
        backend,
        "kernel_nemochonk_lm_head_q4_screen",
        args,
        cap,
        views,
    )
}

fn lm_head_q4_greedy_with_screen(
    backend: &dyn Backend,
    screen_kernel: &'static str,
    args: LmScreenArgs,
    cap: u32,
    views: &LmHeadQ4GreedyViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_prep_rows"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.norm_x),
                KernelArg::Buffer(views.best_lb_ord),
                KernelArg::Buffer(views.best_approx_pair),
                KernelArg::Buffer(views.surv_count),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, screen_kernel),
        &LaunchArgs::new(
            Extent3::linear(args.vocab.div_ceil(8)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.norm_x),
                KernelArg::Buffer(views.q4),
                KernelArg::Buffer(views.s4),
                KernelArg::Buffer(views.err_norm),
                KernelArg::Buffer(views.suppressed_mask),
                KernelArg::Buffer(views.ub),
                KernelArg::Buffer(views.best_lb_ord),
                KernelArg::Buffer(views.best_approx_pair),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q4_anchor"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.w_bf16),
                KernelArg::Buffer(views.best_approx_pair),
                KernelArg::Buffer(views.best_lb_ord),
            ],
        ),
    )?;
    let c_args = LmCollectArgs {
        rows: args.rows,
        vocab: args.vocab,
        cap,
        in_dim: args.in_dim,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q4_collect"),
        &LaunchArgs::new(
            Extent3::new(64, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&c_args)),
                KernelArg::Buffer(views.ub),
                KernelArg::Buffer(views.best_lb_ord),
                KernelArg::Buffer(views.survivors),
                KernelArg::Buffer(views.surv_count),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q4_refine_p1"),
        &LaunchArgs::new(
            Extent3::new(Q4_REFINE_STAGE1_BLOCKS, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&c_args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.w_bf16),
                KernelArg::Buffer(views.survivors),
                KernelArg::Buffer(views.surv_count),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q4_refine_p2"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&c_args)),
                KernelArg::Buffer(views.surv_count),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
                KernelArg::Buffer(views.picks),
            ],
        ),
    )
}

/// Fast 1-bit binary-sign MTP draft LM head screening + exact BF16 candidate refinement,
/// writing the winning token ID directly into `views.step_tokens[out_slot]`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn lm_head_q2_draft(
    backend: &dyn Backend,
    args: LmScreenArgs,
    out_slot: u32,
    views: &LmHeadQ2DraftViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q1_screen"),
        &LaunchArgs::new(
            Extent3::linear(DRAFT_Q2_SCREEN_BLOCKS),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.q2),
                KernelArg::Buffer(views.s2),
                KernelArg::Buffer(views.suppressed_mask),
                KernelArg::Buffer(views.cand_ids),
            ],
        ),
    )?;
    let r_args = LmQ2RefineArgs {
        vocab: args.vocab,
        in_dim: args.in_dim,
        n_cand: DRAFT_Q2_SCREEN_BLOCKS,
        out_slot,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q2_refine_p1"),
        &LaunchArgs::new(
            Extent3::linear(32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&r_args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.w_bf16),
                KernelArg::Buffer(views.cand_ids),
                KernelArg::Buffer(views.noise),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q2_refine_p2"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&r_args)),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
                KernelArg::Buffer(views.step_tokens),
            ],
        ),
    )
}

// ---- Fused Layer-Boundary & Single-Launch MoE Mega-Kernels -----------------

/// Arguments for `kernel_nemochonk_linear_bf16_v8_relu2`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearRelu2Args {
    /// Activation rows (`<= 4`).
    pub rows: u32,
    /// Input width.
    pub in_dim: u32,
    /// Output width.
    pub out_dim: u32,
    /// Clamped squared-ReLU clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<LinearRelu2Args>() == 16);

/// Arguments for `kernel_nemochonk_linear_bf16_v8_wide_write`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinearWideWriteArgs {
    /// Activation rows (`<= 4`).
    pub rows: u32,
    /// Input width.
    pub in_dim: u32,
    /// Output width (residual hidden dim).
    pub out_dim: u32,
    /// Number of wide residual streams.
    pub num_streams: u32,
    /// Non-zero when `extra_update` should be summed before writing.
    pub has_extra: u32,
    /// Retention maximum forget fraction (`0.1`).
    pub max_forget: f32,
}
const _: () = assert!(size_of::<LinearWideWriteArgs>() == 24);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w1w2_fused`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW1W2FusedArgs {
    /// Token rows (`<= 4`).
    pub rows: u32,
    /// Active experts per token.
    pub top_k: u32,
    /// Latent input dim (`<= 768`, multiple of 32).
    pub in_dim: u32,
    /// Latent output dim (`<= 768`, multiple of 8).
    pub out_dim: u32,
    /// Original uncompacted W2 K-block count (`expert_hidden_dim / 32`).
    pub orig_k_blocks: u32,
    /// Number of parallel K splits across blocks (`1..=MOE_W1W2_K_SPLITS_MAX`).
    pub k_splits: u32,
    /// Clamped squared-ReLU clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1W2FusedArgs>() == 28);

/// Arguments for `kernel_nemochonk_moe_reduce_topk_split`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeReduceSplitArgs {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token.
    pub top_k: u32,
    /// Latent output dim.
    pub dim: u32,
    /// Number of K splits produced by [`moe_mxfp4_w1w2_fused`].
    pub k_splits: u32,
}
const _: () = assert!(size_of::<MoeReduceSplitArgs>() == 16);

/// Buffer views for [`linear_bf16_v8_wide_write`].
#[derive(Debug)]
pub struct LinearWideWriteViews<'a> {
    /// Input activations (`F32 [rows, in_dim]`).
    pub x: DeviceView<'a>,
    /// BF16 linear weights (`BF16 [out_dim, in_dim]`).
    pub w: DeviceView<'a>,
    /// Wide residual streams updated in place (`F32 [rows, num_streams, out_dim]`).
    pub streams: DeviceView<'a>,
    /// Optional second update summed before writing (`F32 [rows, out_dim]`).
    pub extra_update: Option<DeviceView<'a>>,
    /// Per-stream write logits (`BF16 [num_streams]`).
    pub write_logit: DeviceView<'a>,
    /// Per-stream retention logits (`BF16 [num_streams]`).
    pub retention_logit: DeviceView<'a>,
}

/// Buffer views for [`moe_mxfp4_w1w2_fused`].
#[derive(Debug)]
pub struct MoeW1W2FusedViews<'a> {
    /// Latent input activations (`F32 [rows, in_dim]`).
    pub input: DeviceView<'a>,
    /// Compacted MXFP4 W1 weights (`U8 [total_live, in_dim / 2]`).
    pub w1_compact: DeviceView<'a>,
    /// Compacted MXFP4 W1 scales (`U8 [total_live, in_dim / 32]`).
    pub s1_compact: DeviceView<'a>,
    /// Compacted column-major MXFP4 W2 weights (`U8 [total_live, out_dim / 2]`).
    pub w2_col: DeviceView<'a>,
    /// Block-major UE8M0 W2 scales (`U8 [n_experts, orig_k_blocks, out_dim]`).
    pub s2_blk: DeviceView<'a>,
    /// Per-live-column original 32-col block index (`U8 [total_live]`).
    pub live_blk_idx: DeviceView<'a>,
    /// Per-expert `(offset, n_live)` table (`[n_experts]`).
    pub meta: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Grouped work items.
    pub items: DeviceView<'a>,
    /// Active work-item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Split partial latent outputs (`F32 [rows * top_k, k_splits, out_dim]`).
    pub slots_part: DeviceView<'a>,
}

/// 8-warp streaming BF16 linear projection + fused Clamped-ReLU² (`rows <= 4`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_v8_relu2(
    backend: &dyn Backend,
    args: LinearRelu2Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_v8_relu2", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_v8_relu2_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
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

/// 8-warp streaming BF16 linear projection + coalesced in-place wide residual stream write (`rows <= 16`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn linear_bf16_v8_wide_write(
    backend: &dyn Backend,
    mut args: LinearWideWriteArgs,
    views: &LinearWideWriteViews<'_>,
) -> CoreResult<()> {
    args.has_extra = u32::from(views.extra_update.is_some());
    let extra = views.extra_update.unwrap_or(views.x);
    let (kernel, tile_rows) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_bf16_v8_wide_write", 4)
    } else {
        ("kernel_nemochonk_linear_bf16_v8_wide_write_b16", 16)
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(8), args.rows.div_ceil(tile_rows), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.w),
                KernelArg::Buffer(views.streams),
                KernelArg::Buffer(extra),
                KernelArg::Buffer(views.write_logit),
                KernelArg::Buffer(views.retention_logit),
            ],
        ),
    )
}

/// Single-launch double-buffered MXFP4 W1 + Clamped-ReLU² + Dynamic-Sparse W2 mega-kernel.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w1w2_fused(
    backend: &dyn Backend,
    args: MoeW1W2FusedArgs,
    max_items: u32,
    views: &MoeW1W2FusedViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1w2_fused"),
        &LaunchArgs::new(
            Extent3::new(args.k_splits.max(1), max_items.max(1), 1),
            Extent3::linear(192),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.input),
                KernelArg::Buffer(views.w1_compact),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.live_blk_idx),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.slots_part),
            ],
        ),
    )
}

/// Deterministic weighted sum over split partial slots produced by [`moe_mxfp4_w1w2_fused`].
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_reduce_topk_split(
    backend: &dyn Backend,
    args: MoeReduceSplitArgs,
    slots_part: DeviceView<'_>,
    topk_weights: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_reduce_topk_split"),
        &LaunchArgs::new(
            Extent3::new(args.dim.div_ceil(32).max(1), args.rows, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(slots_part),
                KernelArg::Buffer(topk_weights),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

// ---- Cross-Session Batched Stateful & Screened LM Head ABI -----------------

/// Maximum rows screened per launch by [`lm_head_q4_greedy_batch`].
pub const Q4_BATCH_MAX_ROWS: u32 = 16;

/// Maximum rows screened per launch by [`lm_head_q1_draft_batch`].
pub const Q1_BATCH_MAX_ROWS: u32 = 4;

/// Per-session span metadata for cross-session batched kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchSessMeta {
    /// First row index belonging to this session inside packed `[total_rows, ...]` buffers.
    pub row_start: u32,
    /// Number of consecutive rows belonging to this session.
    pub row_len: u32,
    /// Starting sequence position of `row_start`.
    pub pos0: u32,
    /// Allocated KV/indexer slot capacity for this session.
    pub kv_cap: u32,
}
const _: () = assert!(size_of::<BatchSessMeta>() == 16);

/// Per-row metadata for cross-session batched MQA and DSA indexer kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchRowMeta {
    /// Session ordinal (`0..n_sessions`).
    pub sess_idx: u32,
    /// Absolute sequence position of this row (`pos0 + row_in_sess`).
    pub pos: u32,
    /// Allocated KV/indexer slot capacity for this row's session.
    pub kv_cap: u32,
    /// Row index within its session (`0..row_len`).
    pub row_in_sess: u32,
}
const _: () = assert!(size_of::<BatchRowMeta>() == 16);

/// Arguments for `kernel_nemochonk_gdp_conv1d_silu_qkv_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpConvQkvBatchArgs {
    /// Number of active sessions in the batch.
    pub n_sessions: u32,
    /// Q channel count.
    pub q_channels: u32,
    /// K channel count.
    pub k_channels: u32,
    /// V channel count.
    pub v_channels: u32,
    /// Causal convolution width (`4`).
    pub kernel_size: u32,
    /// Non-zero to write post-row `0..row_len-2` lag snapshots per session.
    pub save_snaps: u32,
    /// Snapshot slot stride per session (`max_depth`).
    pub snap_depth: u32,
}
const _: () = assert!(size_of::<GdpConvQkvBatchArgs>() == 28);

/// Arguments for `kernel_nemochonk_gdp_recurrence_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpRecBatchArgs {
    /// Number of active sessions in the batch.
    pub n_sessions: u32,
    /// Value head count.
    pub n_heads: u32,
    /// Q/K head width (`128`).
    pub qk_dim: u32,
    /// V head width (`64`).
    pub v_dim: u32,
    /// Householder updates per token (`3`).
    pub num_householder: u32,
    /// Non-zero to write post-row `0..row_len-2` state snapshots per session.
    pub save_snaps: u32,
    /// Snapshot slot stride per session (`max_depth`).
    pub snap_depth: u32,
    /// L2 norm epsilon (`1e-6`).
    pub eps: f32,
    /// Query scale (`qk_dim^-0.5`).
    pub q_scale: f32,
}
const _: () = assert!(size_of::<GdpRecBatchArgs>() == 36);

/// Arguments for batched KV and indexer K cache writes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct KvWriteBatchArgs {
    /// Total packed rows across all sessions.
    pub rows: u32,
    /// Head width (`256` for MQA, `128` for indexer).
    pub head_dim: u32,
    /// LayerNorm epsilon (indexer K write only).
    pub eps: f32,
    /// FP8 amax floor.
    pub amax_floor: f32,
}
const _: () = assert!(size_of::<KvWriteBatchArgs>() == 16);

/// Arguments for `kernel_nemochonk_idx_scores_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxScoresBatchArgs {
    /// Total packed rows across all sessions.
    pub rows: u32,
    /// Indexer head count.
    pub n_heads: u32,
    /// Indexer head dim (`128`).
    pub head_dim: u32,
    /// Sparse top-k threshold (`2048`); rows with `seq_len <= topk` are skipped.
    pub topk: u32,
    /// Row stride of `scores` (`max_seq_len` across the batch).
    pub score_stride: u32,
}
const _: () = assert!(size_of::<IdxScoresBatchArgs>() == 20);

/// Arguments for `kernel_nemochonk_idx_topk_select_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IdxTopkBatchArgs {
    /// Total packed rows across all sessions.
    pub rows: u32,
    /// Row stride of `scores`.
    pub score_stride: u32,
    /// Number of selected keys (`2048`).
    pub topk: u32,
}
const _: () = assert!(size_of::<IdxTopkBatchArgs>() == 12);

/// Arguments for `kernel_nemochonk_mqa_{fp8,bf16}_attn_sharedkv_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MqaAttnBatchArgs {
    /// Total packed rows across all sessions.
    pub rows: u32,
    /// Query head count (`<= 16`).
    pub n_heads: u32,
    /// Head dim (`256`).
    pub head_dim: u32,
    /// Sparse top-k key limit (`2048`).
    pub topk: u32,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
}
const _: () = assert!(size_of::<MqaAttnBatchArgs>() == 20);

/// Arguments for `kernel_nemochonk_lm_head_q2_refine_p{1,2}_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LmQ1RefineBatchArgs {
    /// Number of rows in this batch.
    pub rows: u32,
    /// Vocabulary width.
    pub vocab: u32,
    /// Hidden width.
    pub in_dim: u32,
    /// Candidate count per row (`DRAFT_Q2_SCREEN_BLOCKS`).
    pub n_cand: u32,
    /// Starting element offset written in `step_tokens` (`step_tokens[out_row_offset + row]`).
    pub out_row_offset: u32,
}
const _: () = assert!(size_of::<LmQ1RefineBatchArgs>() == 20);

/// Buffer views for [`gdp_conv1d_silu_qkv_batch`].
#[derive(Debug)]
pub struct GdpConvQkvBatchViews<'a> {
    /// Per-session span metadata (`BatchSessMeta [n_sessions]`).
    pub sess_meta: DeviceView<'a>,
    /// Raw Q input (`F32 [total_rows, q_channels]`).
    pub q_src: DeviceView<'a>,
    /// Raw K input (`F32 [total_rows, k_channels]`).
    pub k_src: DeviceView<'a>,
    /// Raw V input (`F32 [total_rows, v_channels]`).
    pub v_src: DeviceView<'a>,
    /// Q conv1d weights.
    pub q_w: DeviceView<'a>,
    /// K conv1d weights.
    pub k_w: DeviceView<'a>,
    /// V conv1d weights.
    pub v_w: DeviceView<'a>,
    /// Pointer table of per-session Q lag states (`U64 [n_sessions]`).
    pub q_state_ptrs: DeviceView<'a>,
    /// Pointer table of per-session K lag states (`U64 [n_sessions]`).
    pub k_state_ptrs: DeviceView<'a>,
    /// Pointer table of per-session V lag states (`U64 [n_sessions]`).
    pub v_state_ptrs: DeviceView<'a>,
    /// Convolved Q output (`F32 [total_rows, q_channels]`).
    pub q_dst: DeviceView<'a>,
    /// Convolved K output (`F32 [total_rows, k_channels]`).
    pub k_dst: DeviceView<'a>,
    /// Convolved V output (`F32 [total_rows, v_channels]`).
    pub v_dst: DeviceView<'a>,
    /// Contiguous Q lag snapshot array (`[n_sessions * snap_depth, lags, q_ch]`).
    pub q_snaps: DeviceView<'a>,
    /// Contiguous K lag snapshot array (`[n_sessions * snap_depth, lags, k_ch]`).
    pub k_snaps: DeviceView<'a>,
    /// Contiguous V lag snapshot array (`[n_sessions * snap_depth, lags, v_ch]`).
    pub v_snaps: DeviceView<'a>,
}

/// Buffer views for [`gdp_recurrence_batch`].
#[derive(Debug)]
pub struct GdpRecBatchViews<'a> {
    /// Per-session span metadata (`BatchSessMeta [n_sessions]`).
    pub sess_meta: DeviceView<'a>,
    /// Convolved queries (`F32 [total_rows, n_heads, qk_dim]`).
    pub q: DeviceView<'a>,
    /// Convolved keys (`F32 [total_rows, n_heads, num_householder, qk_dim]`).
    pub k: DeviceView<'a>,
    /// Convolved values (`F32 [total_rows, n_heads, num_householder, v_dim]`).
    pub v: DeviceView<'a>,
    /// Decay logits (`F32 [total_rows, n_heads]`).
    pub decay_in: DeviceView<'a>,
    /// Beta logits (`F32 [total_rows, n_heads, num_householder]`).
    pub beta_in: DeviceView<'a>,
    /// Log decay base (`BF16 [n_heads]`).
    pub a_log: DeviceView<'a>,
    /// Decay bias (`BF16 [n_heads]`).
    pub dt_bias: DeviceView<'a>,
    /// Pointer table of per-session recurrent states (`U64 [n_sessions]`).
    pub state_ptrs: DeviceView<'a>,
    /// Contiguous state snapshot array (`[n_sessions * snap_depth, n_heads, v_dim, qk_dim]`).
    pub state_snaps: DeviceView<'a>,
    /// Output (`F32 [total_rows, n_heads, v_dim]`).
    pub out: DeviceView<'a>,
}

/// Buffer views for [`lm_head_q1_draft_batch`].
#[derive(Debug)]
pub struct LmHeadQ1DraftBatchViews<'a> {
    /// Per-row keyed draw hint (key low/high words, position, temperature bits).
    pub noise: DeviceView<'a>,
    /// Input hidden rows (`F32 [rows, in_dim]`).
    pub x: DeviceView<'a>,
    /// Exact BF16 LM head (`BF16 [vocab, in_dim]`).
    pub w_bf16: DeviceView<'a>,
    /// 1-bit shadow weights (`U8 [vocab, in_dim / 8]`, stored in `shadows.q2`).
    pub q1: DeviceView<'a>,
    /// 1-bit per-row FP16 mean-abs scales (`U16 [vocab]`, stored in `shadows.s2`).
    pub s1_row: DeviceView<'a>,
    /// Optional suppressed-token bitmask (`U32 [vocab.div_ceil(32)]`).
    pub suppressed_mask: DeviceView<'a>,
    /// Scratch candidate buffer (`U32 [rows, DRAFT_Q2_SCREEN_BLOCKS]`).
    pub cand_ids: DeviceView<'a>,
    /// Scratch stage-2a block winner logits (`F32 [rows, 32]`).
    pub part_val: DeviceView<'a>,
    /// Scratch stage-2a block winner token IDs (`I32 [rows, 32]`).
    pub part_idx: DeviceView<'a>,
    /// Output token buffer; writes `step_tokens[out_row_offset..out_row_offset + rows]`.
    pub step_tokens: DeviceView<'a>,
}

/// Cross-session batched 3-in-1 Q/K/V GDP conv1d + SiLU with optional per-session snapshots.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_conv1d_silu_qkv_batch(
    backend: &dyn Backend,
    args: GdpConvQkvBatchArgs,
    views: &GdpConvQkvBatchViews<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu_qkv_batch"),
        &LaunchArgs::new(
            Extent3::new(total.div_ceil(256), args.n_sessions, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.sess_meta),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_w),
                KernelArg::Buffer(views.k_w),
                KernelArg::Buffer(views.v_w),
                KernelArg::Buffer(views.q_state_ptrs),
                KernelArg::Buffer(views.k_state_ptrs),
                KernelArg::Buffer(views.v_state_ptrs),
                KernelArg::Buffer(views.q_dst),
                KernelArg::Buffer(views.k_dst),
                KernelArg::Buffer(views.v_dst),
                KernelArg::Buffer(views.q_snaps),
                KernelArg::Buffer(views.k_snaps),
                KernelArg::Buffer(views.v_snaps),
            ],
        ),
    )
}

/// Cross-session batched multi-Householder GDP recurrence with optional per-session snapshots.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_recurrence_batch(
    backend: &dyn Backend,
    args: GdpRecBatchArgs,
    views: &GdpRecBatchViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence_batch"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(4), args.n_heads, args.n_sessions),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.sess_meta),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.decay_in),
                KernelArg::Buffer(views.beta_in),
                KernelArg::Buffer(views.a_log),
                KernelArg::Buffer(views.dt_bias),
                KernelArg::Buffer(views.state_ptrs),
                KernelArg::Buffer(views.state_snaps),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Cross-session batched 528-byte FP8 MQA KV cache write.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_kv_write_batch(
    backend: &dyn Backend,
    args: KvWriteBatchArgs,
    row_meta: DeviceView<'_>,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    kv_ptrs: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(kv_ptrs),
            ],
        ),
    )
}

/// Cross-session batched BF16 MQA KV cache write.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_kv_write_batch(
    backend: &dyn Backend,
    args: KvWriteBatchArgs,
    row_meta: DeviceView<'_>,
    k: DeviceView<'_>,
    v: DeviceView<'_>,
    kv_ptrs: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_kv_write_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(k),
                KernelArg::Buffer(v),
                KernelArg::Buffer(kv_ptrs),
            ],
        ),
    )
}

/// Cross-session batched FP8 DSA indexer K cache write.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_k_cache_write_batch(
    backend: &dyn Backend,
    args: KvWriteBatchArgs,
    row_meta: DeviceView<'_>,
    k: DeviceView<'_>,
    norm_w: DeviceView<'_>,
    norm_b: DeviceView<'_>,
    idx_k_ptrs: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_k_cache_write_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(k),
                KernelArg::Buffer(norm_w),
                KernelArg::Buffer(norm_b),
                KernelArg::Buffer(idx_k_ptrs),
            ],
        ),
    )
}

/// Cross-session batched causal FP8 indexer ReLU scoring.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_scores_batch(
    backend: &dyn Backend,
    args: IdxScoresBatchArgs,
    row_meta: DeviceView<'_>,
    q_fp8: DeviceView<'_>,
    weights: DeviceView<'_>,
    idx_k_ptrs: DeviceView<'_>,
    scores: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores_batch"),
        &LaunchArgs::new(
            Extent3::new(args.score_stride.div_ceil(16), args.rows, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(q_fp8),
                KernelArg::Buffer(weights),
                KernelArg::Buffer(idx_k_ptrs),
                KernelArg::Buffer(scores),
            ],
        ),
    )
}

/// Cross-session batched deterministic 4-pass radix top-k selection.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_topk_select_batch(
    backend: &dyn Backend,
    args: IdxTopkBatchArgs,
    row_meta: DeviceView<'_>,
    scores: DeviceView<'_>,
    topk_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_select_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(scores),
                KernelArg::Buffer(topk_out),
            ],
        ),
    )
}

/// Cross-session batched cooperative shared-KV FP8 Sparse MQA attention.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn_sharedkv_batch(
    backend: &dyn Backend,
    args: MqaAttnBatchArgs,
    row_meta: DeviceView<'_>,
    q: DeviceView<'_>,
    kv_ptrs: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_sharedkv_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_ptrs),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Cross-session batched cooperative shared-KV BF16 Sparse MQA attention.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_bf16_attn_sharedkv_batch(
    backend: &dyn Backend,
    args: MqaAttnBatchArgs,
    row_meta: DeviceView<'_>,
    q: DeviceView<'_>,
    kv_ptrs: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn_sharedkv_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_ptrs),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Exact 2-stage Cauchy-Schwarz Q4 target LM head + exact BF16 survivor refinement for
/// `1..=Q4_BATCH_MAX_ROWS` (16) rows in one single pass over `q4`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn lm_head_q4_greedy_batch(
    backend: &dyn Backend,
    args: LmScreenArgs,
    cap: u32,
    views: &LmHeadQ4GreedyViews<'_>,
) -> CoreResult<()> {
    let screen = if args.rows <= 4 {
        "kernel_nemochonk_lm_head_q4_screen"
    } else {
        "kernel_nemochonk_lm_head_q4_screen_batch"
    };
    lm_head_q4_greedy_with_screen(backend, screen, args, cap, views)
}

/// Cross-session batched 1-bit MTP draft LM head screening + exact BF16 candidate
/// refinement for `1..=Q1_BATCH_MAX_ROWS` (4) rows in one pass over `q1`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn lm_head_q1_draft_batch(
    backend: &dyn Backend,
    args: LmScreenArgs,
    out_row_offset: u32,
    views: &LmHeadQ1DraftBatchViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q1_screen_batch"),
        &LaunchArgs::new(
            Extent3::linear(DRAFT_Q2_SCREEN_BLOCKS),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.q1),
                KernelArg::Buffer(views.s1_row),
                KernelArg::Buffer(views.suppressed_mask),
                KernelArg::Buffer(views.cand_ids),
            ],
        ),
    )?;
    let r_args = LmQ1RefineBatchArgs {
        rows: args.rows,
        vocab: args.vocab,
        in_dim: args.in_dim,
        n_cand: DRAFT_Q2_SCREEN_BLOCKS,
        out_row_offset,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q2_refine_p1_batch"),
        &LaunchArgs::new(
            Extent3::new(32, args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&r_args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.w_bf16),
                KernelArg::Buffer(views.cand_ids),
                KernelArg::Buffer(views.noise),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_lm_head_q2_refine_p2_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&r_args)),
                KernelArg::Buffer(views.part_val),
                KernelArg::Buffer(views.part_idx),
                KernelArg::Buffer(views.step_tokens),
            ],
        ),
    )
}

// ---- High-Throughput Prefill Kernels (Single & Cross-Session Batched) ------

/// Maximum token rows per expert work item in [`moe_plan_groups_prefill`].
pub const MOE_PREFILL_GROUP_ROWS: u32 = 64;

/// Arguments for `kernel_nemochonk_moe_plan_groups_prefill`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoePlanPrefillArgs {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token (`10`).
    pub top_k: u32,
    /// Total expert count (`512`).
    pub n_experts: u32,
    /// Capacity of work-item buffer.
    pub max_items: u32,
    /// Maximum token pairs packed into one expert work item (`<= 64`).
    pub group_rows: u32,
}
const _: () = assert!(size_of::<MoePlanPrefillArgs>() == 20);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w1_tc_grouped`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW1TcArgs {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token (`10`).
    pub top_k: u32,
    /// Latent input width (`768`).
    pub in_dim: u32,
    /// Stride between pairs in `act_bf16` (`expert_hidden_dim`, `4096`).
    pub max_out_dim: u32,
    /// Clamped squared-ReLU clamp scale (`16.0`).
    pub clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1TcArgs>() == 20);

/// Arguments for `kernel_nemochonk_moe_mxfp4_w2_tc_grouped`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MoeW2TcArgs {
    /// Token rows.
    pub rows: u32,
    /// Active experts per token (`10`).
    pub top_k: u32,
    /// Stride between pairs in `act_bf16` (`expert_hidden_dim`, `4096`).
    pub max_in_dim: u32,
    /// Latent output width (`768`).
    pub out_dim: u32,
    /// Original uncompacted 32-element K-block count (`expert_hidden_dim / 32`).
    pub orig_k_blocks: u32,
}
const _: () = assert!(size_of::<MoeW2TcArgs>() == 20);

/// Arguments for `kernel_nemochonk_gdp_prefill_prep`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpPrefillPrepArgs {
    /// Token rows.
    pub rows: u32,
    /// Head count (`n_v_heads`).
    pub n_heads: u32,
    /// L2 normalization epsilon (`1e-6`).
    pub eps: f32,
    /// Query scale (`qk_dim^-0.5`).
    pub q_scale: f32,
}
const _: () = assert!(size_of::<GdpPrefillPrepArgs>() == 16);

/// Arguments for `kernel_nemochonk_gdp_prefill_scan`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpPrefillScanArgs {
    /// Token rows.
    pub rows: u32,
    /// Head count (`n_v_heads`).
    pub n_heads: u32,
    /// Value head width (`64`).
    pub v_dim: u32,
}
const _: () = assert!(size_of::<GdpPrefillScanArgs>() == 12);

/// Arguments for `kernel_nemochonk_gdp_prefill_scan_batch`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdpPrefillScanBatchArgs {
    /// Active sessions in the batch.
    pub n_sessions: u32,
    /// Head count (`n_v_heads`).
    pub n_heads: u32,
    /// Value head width (`64`).
    pub v_dim: u32,
}
const _: () = assert!(size_of::<GdpPrefillScanBatchArgs>() == 12);

/// Buffer views for [`moe_mxfp4_w1_tc_grouped`].
#[derive(Debug)]
pub struct MoeW1TcViews<'a> {
    /// Pre-cast BF16 latent inputs (`BF16 [rows, in_dim]`).
    pub x_bf16: DeviceView<'a>,
    /// Compacted MXFP4 W1 weights (`U8`).
    pub w1_compact: DeviceView<'a>,
    /// Compacted UE8M0 W1 scales (`U8`).
    pub s1_compact: DeviceView<'a>,
    /// Per-expert compaction metadata (`ExpertMeta [n_experts]`).
    pub meta: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Work item array (`16 B * max_items`).
    pub items: DeviceView<'a>,
    /// Work item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Output BF16 post-activation buffer (`BF16 [rows * top_k, max_out_dim]`).
    pub act_bf16: DeviceView<'a>,
}

/// Buffer views for [`moe_mxfp4_w2_tc_grouped`].
#[derive(Debug)]
pub struct MoeW2TcViews<'a> {
    /// BF16 post-activation inputs from W1 (`BF16 [rows * top_k, max_in_dim]`).
    pub act_bf16: DeviceView<'a>,
    /// Compacted column-major MXFP4 W2 weights (`U8`).
    pub w2_col: DeviceView<'a>,
    /// Uncompacted block-major UE8M0 W2 scales (`U8`).
    pub s2_blk: DeviceView<'a>,
    /// Live column -> original 32-element block index (`U8`).
    pub live_blk_idx: DeviceView<'a>,
    /// Per-expert compaction metadata (`ExpertMeta [n_experts]`).
    pub meta: DeviceView<'a>,
    /// Sorted pair indices (`U32 [rows * top_k]`).
    pub sorted_pairs: DeviceView<'a>,
    /// Work item array (`16 B * max_items`).
    pub items: DeviceView<'a>,
    /// Work item count (`U32 [1]`).
    pub num_items: DeviceView<'a>,
    /// Output per-slot latent projections (`F32 [rows * top_k, out_dim]`).
    pub slots_out: DeviceView<'a>,
}

/// Buffer views for [`gdp_conv1d_silu_qkv_prefill`].
#[derive(Debug)]
pub struct GdpConvQkvPrefillViews<'a> {
    /// Raw Q input (`F32 [rows, q_channels]`).
    pub q_src: DeviceView<'a>,
    /// Raw K input (`F32 [rows, k_channels]`).
    pub k_src: DeviceView<'a>,
    /// Raw V input (`F32 [rows, v_channels]`).
    pub v_src: DeviceView<'a>,
    /// Q conv1d weights (`BF16 [q_channels, kernel_size]`).
    pub q_w: DeviceView<'a>,
    /// K conv1d weights (`BF16 [k_channels, kernel_size]`).
    pub k_w: DeviceView<'a>,
    /// V conv1d weights (`BF16 [v_channels, kernel_size]`).
    pub v_w: DeviceView<'a>,
    /// Q lag state (`F32 [lags, q_channels]`, updated in place).
    pub q_state: DeviceView<'a>,
    /// K lag state (`F32 [lags, k_channels]`, updated in place).
    pub k_state: DeviceView<'a>,
    /// V lag state (`F32 [lags, v_channels]`, updated in place).
    pub v_state: DeviceView<'a>,
    /// Convolved Q output (`F32 [rows, q_channels]`).
    pub q_dst: DeviceView<'a>,
    /// Convolved K output (`F32 [rows, k_channels]`).
    pub k_dst: DeviceView<'a>,
    /// Convolved V output (`F32 [rows, v_channels]`).
    pub v_dst: DeviceView<'a>,
}

/// Buffer views for [`gdp_prefill_prep`].
#[derive(Debug)]
pub struct GdpPrefillPrepViews<'a> {
    /// Convolved queries (`F32 [rows, n_heads, 128]`, normalized & scaled in place).
    pub q: DeviceView<'a>,
    /// Convolved keys (`F32 [rows, n_heads, 3, 128]`, normalized in place).
    pub k: DeviceView<'a>,
    /// Decay logits (`F32 [rows, n_heads]`).
    pub decay_in: DeviceView<'a>,
    /// Beta logits (`F32 [rows, n_heads, 3]`).
    pub beta_in: DeviceView<'a>,
    /// Log decay base (`BF16 [n_heads]`).
    pub a_log: DeviceView<'a>,
    /// Decay bias (`BF16 [n_heads]`).
    pub dt_bias: DeviceView<'a>,
    /// Output Gram & gate table (`F32 [rows, n_heads, 16]`).
    pub gram_out: DeviceView<'a>,
}

/// Buffer views for [`gdp_prefill_scan`].
#[derive(Debug)]
pub struct GdpPrefillScanViews<'a> {
    /// Normalized queries (`F32 [rows, n_heads, 128]`).
    pub q: DeviceView<'a>,
    /// Normalized keys (`F32 [rows, n_heads, 3, 128]`).
    pub k: DeviceView<'a>,
    /// Convolved values (`F32 [rows, n_heads, 3, v_dim]`).
    pub v: DeviceView<'a>,
    /// Precomputed Gram & gate table (`F32 [rows, n_heads, 16]`).
    pub gram: DeviceView<'a>,
    /// Recurrent state (`F32 [n_heads, v_dim, 128]`, updated in place).
    pub state: DeviceView<'a>,
    /// Output (`F32 [rows, n_heads, v_dim]`).
    pub out: DeviceView<'a>,
}

/// Buffer views for [`gdp_prefill_scan_batch`].
#[derive(Debug)]
pub struct GdpPrefillScanBatchViews<'a> {
    /// Per-session span metadata (`BatchSessMeta [n_sessions]`).
    pub sess_meta: DeviceView<'a>,
    /// Normalized queries (`F32 [total_rows, n_heads, 128]`).
    pub q: DeviceView<'a>,
    /// Normalized keys (`F32 [total_rows, n_heads, 3, 128]`).
    pub k: DeviceView<'a>,
    /// Convolved values (`F32 [total_rows, n_heads, 3, v_dim]`).
    pub v: DeviceView<'a>,
    /// Precomputed Gram & gate table (`F32 [total_rows, n_heads, 16]`).
    pub gram: DeviceView<'a>,
    /// Pointer table of per-session recurrent states (`U64 [n_sessions]`).
    pub state_ptrs: DeviceView<'a>,
    /// Output (`F32 [total_rows, n_heads, v_dim]`).
    pub out: DeviceView<'a>,
}

/// Casts `count` FP32 elements to BF16 in `dst`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn f32_to_bf16(
    backend: &dyn Backend,
    count: u32,
    src: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_f32_to_bf16"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Casts `count` FP32 residual elements `x - f32(bf16(x))` to BF16 in `dst`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn f32_to_bf16_lo(
    backend: &dyn Backend,
    count: u32,
    src: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_f32_to_bf16_lo"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(4 * 256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Runs a device BLAS BF16 GEMM (`out = beta * out + x_bf16 * w_bf16^T`) using
/// activations already cast to BF16 in `x_bf16`.
///
/// Returns `Ok(true)` if BLAS executed the GEMM, or `Ok(false)` if the backend
/// has no BLAS provider or returned `CoreError::Unsupported`.
///
/// # Errors
///
/// Propagates non-unsupported BLAS or slice errors.
pub fn linear_bf16_precast(
    backend: &dyn Backend,
    args: LinearArgs,
    x_bf16: DeviceView<'_>,
    w_bf16: DeviceView<'_>,
    out_f32: DeviceView<'_>,
    beta: f32,
) -> CoreResult<bool> {
    let x_bytes = u64::from(args.rows) * u64::from(args.in_dim) * 2;
    let Some(blas) = backend.as_blas() else {
        return Ok(false);
    };
    if x_bf16.len() < x_bytes {
        return Ok(false);
    }
    let out_slice = out_f32.slice(0, u64::from(args.rows) * u64::from(args.out_dim) * 4)?;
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
        b: x_bf16.slice(0, x_bytes)?,
        c: out_slice,
        alpha: 1.0,
        beta,
        dtype: GemmDType::BF16,
        reduction: GemmReduction::Fastest,
    };
    match blas.gemm(&desc) {
        Ok(()) => Ok(true),
        Err(CoreError::Unsupported { .. }) => Ok(false),
        Err(other) => Err(other),
    }
}

/// Parallel 256-thread counting sort & expert work-item planner for large prefill batches.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_plan_groups_prefill(
    backend: &dyn Backend,
    args: MoePlanPrefillArgs,
    topk_ids: DeviceView<'_>,
    sorted_pairs: DeviceView<'_>,
    items: DeviceView<'_>,
    num_items: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_plan_groups_prefill"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(topk_ids),
                KernelArg::Buffer(sorted_pairs),
                KernelArg::Buffer(items),
                KernelArg::Buffer(num_items),
            ],
        ),
    )
}

/// BF16 Tensor-Core grouped compacted MXFP4 W1 + clamped-ReLU² -> BF16 `act_bf16`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w1_tc_grouped(
    backend: &dyn Backend,
    args: MoeW1TcArgs,
    max_live: u32,
    max_items: u32,
    views: &MoeW1TcViews<'_>,
) -> CoreResult<()> {
    if max_live == 0 || max_items == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1_tc_grouped"),
        &LaunchArgs::new(
            Extent3::new(max_live.div_ceil(64), max_items, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x_bf16),
                KernelArg::Buffer(views.w1_compact),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.act_bf16),
            ],
        ),
    )
}

/// BF16 Tensor-Core grouped compacted column-major MXFP4 W2 -> FP32 `slots_out`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn moe_mxfp4_w2_tc_grouped(
    backend: &dyn Backend,
    args: MoeW2TcArgs,
    max_items: u32,
    views: &MoeW2TcViews<'_>,
) -> CoreResult<()> {
    if args.out_dim == 0 || max_items == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2_tc_grouped"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(64), max_items, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.act_bf16),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.live_blk_idx),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.slots_out),
            ],
        ),
    )
}

/// Shared-KV BF16 Tensor-Core FP8 Sparse MQA prefill attention (`n_heads == 16`, `head_dim == 256`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn_tc_prefill(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_tc_prefill"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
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

/// Cross-session batched shared-KV BF16 Tensor-Core FP8 Sparse MQA prefill attention.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn mqa_fp8_attn_tc_batch(
    backend: &dyn Backend,
    args: MqaAttnBatchArgs,
    row_meta: DeviceView<'_>,
    q: DeviceView<'_>,
    kv_ptrs: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_tc_batch"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(row_meta),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_ptrs),
                KernelArg::Buffer(topk_indices),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Token-parallel 3-in-1 Q/K/V GDP causal conv1d + SiLU followed by race-free lag state update.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_conv1d_silu_qkv_prefill(
    backend: &dyn Backend,
    args: GdpConvQkvSnapArgs,
    views: &GdpConvQkvPrefillViews<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu_qkv_prefill"),
        &LaunchArgs::new(
            Extent3::new(total.div_ceil(256), args.rows.div_ceil(32), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_w),
                KernelArg::Buffer(views.k_w),
                KernelArg::Buffer(views.v_w),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
                KernelArg::Buffer(views.q_dst),
                KernelArg::Buffer(views.k_dst),
                KernelArg::Buffer(views.v_dst),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_qkv_state_update"),
        &LaunchArgs::new(
            Extent3::linear(total.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
            ],
        ),
    )
}

/// Exact FP32 per-`(token, head)` GDP prefill normalization and intra-token Gram precomputation.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_prefill_prep(
    backend: &dyn Backend,
    args: GdpPrefillPrepArgs,
    views: &GdpPrefillPrepViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_prefill_prep"),
        &LaunchArgs::new(
            Extent3::new(args.n_heads, args.rows, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.decay_in),
                KernelArg::Buffer(views.beta_in),
                KernelArg::Buffer(views.a_log),
                KernelArg::Buffer(views.dt_bias),
                KernelArg::Buffer(views.gram_out),
            ],
        ),
    )
}

/// Exact FP32 SMEM-staged multi-`v_row` GDP recurrence scan for single-session prefill.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_prefill_scan(
    backend: &dyn Backend,
    args: GdpPrefillScanArgs,
    views: &GdpPrefillScanViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_prefill_scan"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(16), args.n_heads, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.gram),
                KernelArg::Buffer(views.state),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Exact FP32 SMEM-staged multi-`v_row` GDP recurrence scan for cross-session batched prefill.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn gdp_prefill_scan_batch(
    backend: &dyn Backend,
    args: GdpPrefillScanBatchArgs,
    views: &GdpPrefillScanBatchViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_prefill_scan_batch"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(16), args.n_heads, args.n_sessions),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.sess_meta),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.gram),
                KernelArg::Buffer(views.state_ptrs),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

/// Tensor-Core tiled exact E4M3 DSA indexer scoring (`head_dim == 128`, `n_heads <= 16`).
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn idx_scores_tc(
    backend: &dyn Backend,
    args: IdxScoresArgs,
    q_fp8: DeviceView<'_>,
    weights: DeviceView<'_>,
    k_cache: DeviceView<'_>,
    scores: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores_tc"),
        &LaunchArgs::new(
            Extent3::new(args.score_stride.div_ceil(32), args.rows.div_ceil(16), 1),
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

/// Arguments for `kernel_nemochonk_abliterate_project_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AbliterateProjectArgs {
    /// Number of token rows.
    pub rows: u32,
    /// Residual stream width (`dim`).
    pub dim: u32,
    /// Orthonormal basis rank (`k`).
    pub rank: u32,
    /// Non-zero when `extra` should be added into `y` before projection.
    pub has_extra: u32,
    /// Non-zero when `row_mask[r]` gates whether row `r` is abliterated.
    pub has_mask: u32,
}

/// Buffer views for [`abliterate_project_f32`].
#[derive(Debug)]
pub struct AbliterateProjectViews<'a> {
    /// Primary residual-writer output (`F32 [rows, dim]`), updated in place.
    pub y: DeviceView<'a>,
    /// Optional second residual-writer output summed into `y` before projection (`F32 [rows, dim]`).
    pub extra: Option<DeviceView<'a>>,
    /// Per-block orthonormal basis (`F32 [dim, rank]`).
    pub basis: DeviceView<'a>,
    /// Per-block ablation strength vector (`F32 [rank]`).
    pub strength: DeviceView<'a>,
    /// Optional per-row activation mask (`U8 [rows]`; non-zero enables projection).
    pub row_mask: Option<DeviceView<'a>>,
}

/// Applies the per-block runtime directional-ablation projection
/// `y <- (y + extra) - B diag(s) (B^T (y + extra))` in place on `y`.
///
/// # Errors
///
/// Propagates backend launch errors.
pub fn abliterate_project_f32(
    backend: &dyn Backend,
    args: AbliterateProjectArgs,
    views: &AbliterateProjectViews<'_>,
) -> CoreResult<()> {
    if args.rows == 0 {
        return Ok(());
    }
    let extra = views.extra.unwrap_or(views.y);
    let mask = views.row_mask.unwrap_or(views.strength);
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_abliterate_project_f32"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.y),
                KernelArg::Buffer(extra),
                KernelArg::Buffer(views.basis),
                KernelArg::Buffer(views.strength),
                KernelArg::Buffer(mask),
            ],
        ),
    )
}

pub(crate) fn lm_draw_candidates(
    backend: &dyn Backend,
    args: LmCollectArgs,
    logits: DeviceView<'_>,
    hints: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.fill_zero(out)?;
    let params = [
        KernelArg::Bytes(bytes_of(&args)),
        KernelArg::Buffer(logits),
        KernelArg::Buffer(hints),
        KernelArg::Buffer(out),
    ];
    for (name, blocks) in [
        ("kernel_nemochonk_lm_draw_max", 128),
        ("kernel_nemochonk_lm_draw_collect", args.vocab.div_ceil(256)),
    ] {
        backend.run(
            KernelRef::new(MODULE, name),
            &LaunchArgs::new(
                Extent3::new(blocks, args.rows, 1),
                Extent3::linear(256),
                &params,
            ),
        )?;
    }
    Ok(())
}

/// Projection storage for small decode and verification passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodePacking {
    /// Use the original BF16 matrices for every pass.
    Original,
    /// Accelerate small passes with a bit-exact twelve-bit shadow when memory permits.
    Lossless,
    /// Quantize recurrent input projections to signed eight-bit weights for decode.
    Int8,
    /// Quantize dense trunk, MTP, and target LM-head weights to block-32 MXFP8
    /// (`E4M3` + `UE8M0`) for decode and verification, matching Blackwell native format.
    Mxfp8,
}

/// Arguments for `kernel_nemochonk_quantize_bf16_to_mxfp8`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QuantMxfp8Args {
    /// Output rows to quantize.
    pub out_dim: u32,
    /// Input width (must be a multiple of 32).
    pub in_dim: u32,
    /// Non-zero when `opt_qscale_f32` supplies checkpoint FP32 block scales.
    pub has_qscale: u32,
}
const _: () = assert!(size_of::<QuantMxfp8Args>() == 12);

/// Block-32 MXFP8 (`E4M3` data + `UE8M0` scales) weight matrix for decode and Track B prefill.
#[derive(Debug)]
pub struct Mxfp8Weight {
    /// `U8 [out_dim, in_dim]` FP8 E4M3FN elements.
    pub data: shiso_core::DeviceBuffer,
    /// `U8 [out_dim, in_dim / 32]` UE8M0 power-of-two block scales.
    pub scale: shiso_core::DeviceBuffer,
    /// Optional `128x4` swizzled UE8M0 scales (`[ceil128(out_dim), in_dim / 32]`) for cuBLASLt Track B prefill.
    pub(crate) scale_lt: Option<shiso_core::DeviceBuffer>,
    /// Optional lane-native `SbTileK128` tiles (`[out_dim / 32, 24] * 3584 B`) for `K == 3072` decode TC.
    pub(crate) sb_tiles: Option<shiso_core::DeviceBuffer>,
    /// Optional per-row `SbTileK128` metadata (`[out_dim, 128 B]`) for `K == 3072` decode TC.
    pub(crate) sb_meta: Option<shiso_core::DeviceBuffer>,
    /// Input feature width (multiple of 32).
    pub in_dim: u32,
    /// Output row count.
    pub out_dim: u32,
}

/// Whether lane-native `SbTileK128` decode packing is enabled (default `true`; opt-out `SHISO_NC_DISABLE_SB=1`).
pub(crate) fn sb_tile_pack_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_DISABLE_SB").as_deref() != Ok("1"))
}

/// Arguments for `kernel_nemochonk_pack_mxfp8_scales_lt` and `kernel_nemochonk_quantize_f32_to_mxfp8_lt`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct Mxfp8LtArgs {
    pub(crate) rows: u32,
    pub(crate) k: u32,
    pub(crate) sf_rows: u32,
}
const _: () = assert!(size_of::<Mxfp8LtArgs>() == 12);

/// Whether Track B cuBLASLt MXFP8 dense prefill is enabled (default `true`; opt-out `SHISO_NC_DENSE_PREFILL_MX8=0`).
pub(crate) fn dense_prefill_mx8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_DENSE_PREFILL_MX8").as_deref() != Ok("0"))
}

impl Mxfp8Weight {
    /// Quantizes BF16 `[out_dim, in_dim]` on device to MXFP8 (`E4M3` + `UE8M0`),
    /// optionally using checkpoint FP32 `qscale_weight` (`[out_dim, in_dim / 32]`),
    /// and packs `128x4` swizzled cuBLASLt scales when `in_dim % 128 == 0` and Track B is enabled.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions, allocation failure, or kernel error.
    #[expect(
        clippy::too_many_lines,
        reason = "MXFP8 quantization plus Lt and SbTileK128 packing pipeline"
    )]
    pub fn quantize(
        backend: &std::sync::Arc<dyn Backend>,
        tag: shiso_core::MemTag,
        w_bf16: DeviceView<'_>,
        opt_qscale_f32: Option<DeviceView<'_>>,
        in_dim: u32,
        out_dim: u32,
    ) -> CoreResult<Self> {
        if in_dim == 0 || !in_dim.is_multiple_of(32) || out_dim == 0 {
            return Err(CoreError::InvalidValue {
                key: "mxfp8_weight",
                value: format!("invalid MXFP8 shape [{out_dim}, {in_dim}]"),
            });
        }
        let want_bf16 = u64::from(out_dim) * u64::from(in_dim) * 2;
        if w_bf16.len() < want_bf16 {
            return Err(CoreError::OutOfBounds {
                offset: w_bf16.offset(),
                len: want_bf16,
                buffer_bytes: w_bf16.len(),
            });
        }
        let blocks_per_row = u64::from(in_dim / 32);
        let total_blocks = u64::from(out_dim) * blocks_per_row;
        let data = shiso_core::alloc_tagged(backend, tag, u64::from(out_dim) * u64::from(in_dim))?;
        let scale = shiso_core::alloc_tagged(backend, tag, total_blocks)?;
        let (qscale_view, has_qscale) = match opt_qscale_f32 {
            Some(q) => (q, 1u32),
            None => (w_bf16, 0u32),
        };
        let args = QuantMxfp8Args {
            out_dim,
            in_dim,
            has_qscale,
        };
        let grid_x =
            u32::try_from(total_blocks.div_ceil(8)).map_err(|_| CoreError::InvalidValue {
                key: "mxfp8_weight",
                value: format!("block count overflow for [{out_dim}, {in_dim}]"),
            })?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_quantize_bf16_to_mxfp8"),
            &LaunchArgs::new(
                Extent3::linear(grid_x),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(w_bf16),
                    KernelArg::Buffer(qscale_view),
                    KernelArg::Buffer(data.view()),
                    KernelArg::Buffer(scale.view()),
                ],
            ),
        )?;
        let scale_lt = if dense_prefill_mx8_enabled()
            && in_dim.is_multiple_of(128)
            && backend
                .max_block_threads(KernelRef::new(
                    MODULE,
                    "kernel_nemochonk_pack_mxfp8_scales_lt",
                ))
                .is_some()
        {
            let sf_rows = out_dim.div_ceil(128) * 128;
            let lt_bytes = u64::from(sf_rows) * blocks_per_row;
            let lt_buf = shiso_core::alloc_tagged(backend, tag, lt_bytes)?;
            let lt_args = Mxfp8LtArgs {
                rows: out_dim,
                k: in_dim,
                sf_rows,
            };
            let lt_grid =
                u32::try_from(lt_bytes.div_ceil(256)).map_err(|_| CoreError::InvalidValue {
                    key: "mxfp8_weight",
                    value: format!("scale_lt count overflow for [{out_dim}, {in_dim}]"),
                })?;
            backend.run(
                KernelRef::new(MODULE, "kernel_nemochonk_pack_mxfp8_scales_lt"),
                &LaunchArgs::new(
                    Extent3::linear(lt_grid),
                    Extent3::linear(256),
                    &[
                        KernelArg::Bytes(bytes_of(&lt_args)),
                        KernelArg::Buffer(scale.view()),
                        KernelArg::Buffer(lt_buf.view()),
                    ],
                ),
            )?;
            Some(lt_buf)
        } else {
            None
        };
        let (sb_tiles, sb_meta) = if sb_tile_pack_enabled()
            && in_dim == 3072
            && out_dim >= 3072
            && out_dim.is_multiple_of(32)
            && backend
                .max_block_threads(KernelRef::new(
                    MODULE,
                    "kernel_nemochonk_build_mx8_sb3072_ln",
                ))
                .is_some()
        {
            let tile_bytes = u64::from(out_dim / 32) * 24 * 3584;
            let meta_bytes = u64::from(out_dim) * 128;
            let tiles_buf = shiso_core::alloc_tagged(backend, tag, tile_bytes)?;
            let meta_buf = shiso_core::alloc_tagged(backend, tag, meta_bytes)?;
            backend.run(
                KernelRef::new(MODULE, "kernel_nemochonk_build_mx8_sb3072_ln"),
                &LaunchArgs::new(
                    Extent3::linear(out_dim.div_ceil(4)),
                    Extent3::linear(128),
                    &[
                        KernelArg::Bytes(bytes_of(&out_dim)),
                        KernelArg::Buffer(data.view()),
                        KernelArg::Buffer(scale.view()),
                        KernelArg::Buffer(tiles_buf.view()),
                        KernelArg::Buffer(meta_buf.view()),
                    ],
                ),
            )?;
            (Some(tiles_buf), Some(meta_buf))
        } else {
            (None, None)
        };
        Ok(Self {
            data,
            scale,
            scale_lt,
            sb_tiles,
            sb_meta,
            in_dim,
            out_dim,
        })
    }

    /// Returns `(sb_tiles, sb_meta)` views when this weight has lane-native `SbTileK128` packing.
    #[must_use]
    pub(crate) fn sb_views(&self) -> Option<(DeviceView<'_>, DeviceView<'_>)> {
        Some((
            self.sb_tiles.as_ref()?.view(),
            self.sb_meta.as_ref()?.view(),
        ))
    }

    /// Returns a zero-copy `(w_fp8, w_scale_lt)` sub-matrix slice for `[row_off..row_off+rows, :]`.
    ///
    /// Returns `None` when the weight lacks a cuBLASLt swizzled scale table or when `row_off`/`rows`
    /// do not align on exact `128x4` tile boundaries.
    pub(crate) fn slice_lt(
        &self,
        row_off: u32,
        rows: u32,
    ) -> CoreResult<Option<(DeviceView<'_>, DeviceView<'_>)>> {
        let Some(ref lt) = self.scale_lt else {
            return Ok(None);
        };
        if !row_off.is_multiple_of(128)
            || rows == 0
            || row_off.saturating_add(rows) > self.out_dim
            || (!rows.is_multiple_of(128) && row_off + rows != self.out_dim)
        {
            return Ok(None);
        }
        let d_off = u64::from(row_off) * u64::from(self.in_dim);
        let d_len = u64::from(rows) * u64::from(self.in_dim);
        let g = u64::from(self.in_dim / 32);
        let s_off = u64::from(row_off) * g;
        let s_len = u64::from(rows.div_ceil(128) * 128) * g;
        Ok(Some((
            self.data.slice(d_off, d_len)?,
            lt.slice(s_off, s_len)?,
        )))
    }
}

/// Streaming MXFP8 linear projection (`1..=32` rows).
///
/// Uses scalar 8-warp GEMV for `rows <= 3` (`<= 4` when `out_dim < 65536`),
/// lane-native `s_W`-free `SbTileK128` Tensor-Core `_b16`/`_b32` when packed (`K == 3072`),
/// and double-buffered Tensor-Core `_b16`/`_b32` otherwise.
///
/// # Errors
/// Propagates kernel launch errors.
pub fn linear_mxfp8(
    backend: &dyn Backend,
    args: LinearArgs,
    x: DeviceView<'_>,
    w: &Mxfp8Weight,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    if args.rows >= 2
        && args.rows <= 32
        && w.in_dim == 3072
        && let Some((sb_tiles, sb_meta)) = w.sb_views()
    {
        let kernel = if args.rows <= 16 {
            "kernel_nemochonk_linear_mxfp8_sb_tc_b16"
        } else {
            "kernel_nemochonk_linear_mxfp8_sb_tc_b32"
        };
        return backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(args.out_dim.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(sb_tiles),
                    KernelArg::Buffer(sb_meta),
                    KernelArg::Buffer(w.data.view()),
                    KernelArg::Buffer(w.scale.view()),
                    KernelArg::Buffer(out),
                ],
            ),
        );
    }
    if args.rows < 4 || (args.rows == 4 && args.out_dim < 65_536) {
        return backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_linear_mxfp8"),
            &LaunchArgs::new(
                Extent3::new(args.out_dim.div_ceil(8), args.rows.div_ceil(4), 1),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(w.data.view()),
                    KernelArg::Buffer(w.scale.view()),
                    KernelArg::Buffer(out),
                ],
            ),
        );
    }
    if args.rows > 16
        && args.rows <= 32
        && backend
            .max_block_threads(KernelRef::new(MODULE, "kernel_nemochonk_linear_mxfp8_b32"))
            .is_some()
    {
        return backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_linear_mxfp8_b32"),
            &LaunchArgs::new(
                Extent3::linear(args.out_dim.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(w.data.view()),
                    KernelArg::Buffer(w.scale.view()),
                    KernelArg::Buffer(out),
                ],
            ),
        );
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_linear_mxfp8_b16"),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(32), args.rows.div_ceil(16), 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w.data.view()),
                KernelArg::Buffer(w.scale.view()),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Fused 6-way GDP `w_in` projection: `q,k,v,gate` from MXFP8 (`SbTileK128` for `2..=32` rows),
/// `decay,beta` from exact BF16.
///
/// # Errors
/// Propagates kernel launch errors.
pub fn linear_mxfp8_split6(
    backend: &dyn Backend,
    args: LinearSplit6Args,
    x: DeviceView<'_>,
    w_mx8: &Mxfp8Weight,
    w_bf16: DeviceView<'_>,
    outs: &Split6Views<'_>,
) -> CoreResult<()> {
    let total = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
    if args.rows >= 2
        && args.rows <= 32
        && w_mx8.in_dim == 3072
        && let Some((sb_tiles, sb_meta)) = w_mx8.sb_views()
    {
        let kernel = if args.rows <= 16 {
            "kernel_nemochonk_linear_mxfp8_sb_tc_split6_b16"
        } else {
            "kernel_nemochonk_linear_mxfp8_sb_tc_split6_b32"
        };
        return backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(total.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(sb_tiles),
                    KernelArg::Buffer(sb_meta),
                    KernelArg::Buffer(w_mx8.data.view()),
                    KernelArg::Buffer(w_mx8.scale.view()),
                    KernelArg::Buffer(w_bf16),
                    KernelArg::Buffer(outs.o0),
                    KernelArg::Buffer(outs.o1),
                    KernelArg::Buffer(outs.o2),
                    KernelArg::Buffer(outs.o3),
                    KernelArg::Buffer(outs.o4),
                    KernelArg::Buffer(outs.o5),
                ],
            ),
        );
    }
    let (kernel, bn, threads, max_m) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_mxfp8_split6", 8u32, 256u32, 4u32)
    } else {
        (
            "kernel_nemochonk_linear_mxfp8_split6_b16",
            32u32,
            128u32,
            16u32,
        )
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(total.div_ceil(bn), args.rows.div_ceil(max_m), 1),
            Extent3::linear(threads),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w_mx8.data.view()),
                KernelArg::Buffer(w_mx8.scale.view()),
                KernelArg::Buffer(w_bf16),
                KernelArg::Buffer(outs.o0),
                KernelArg::Buffer(outs.o1),
                KernelArg::Buffer(outs.o2),
                KernelArg::Buffer(outs.o3),
                KernelArg::Buffer(outs.o4),
                KernelArg::Buffer(outs.o5),
            ],
        ),
    )
}

/// Fused 4-way SMQA `w_in` projection: `q,k,v` from MXFP8 (`SbTileK128` for `2..=32` rows),
/// `idx_k` from exact BF16.
///
/// # Errors
/// Propagates kernel launch errors.
pub fn linear_mxfp8_split4(
    backend: &dyn Backend,
    args: LinearSplit4Args,
    x: DeviceView<'_>,
    w_mx8: &Mxfp8Weight,
    w_bf16: DeviceView<'_>,
    outs: &Split4Views<'_>,
) -> CoreResult<()> {
    let total = args.d0 + args.d1 + args.d2 + args.d3;
    if args.rows >= 2
        && args.rows <= 32
        && w_mx8.in_dim == 3072
        && let Some((sb_tiles, sb_meta)) = w_mx8.sb_views()
    {
        let kernel = if args.rows <= 16 {
            "kernel_nemochonk_linear_mxfp8_sb_tc_split4_b16"
        } else {
            "kernel_nemochonk_linear_mxfp8_sb_tc_split4_b32"
        };
        return backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(total.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(sb_tiles),
                    KernelArg::Buffer(sb_meta),
                    KernelArg::Buffer(w_mx8.data.view()),
                    KernelArg::Buffer(w_mx8.scale.view()),
                    KernelArg::Buffer(w_bf16),
                    KernelArg::Buffer(outs.o0),
                    KernelArg::Buffer(outs.o1),
                    KernelArg::Buffer(outs.o2),
                    KernelArg::Buffer(outs.o3),
                ],
            ),
        );
    }
    linear_mxfp8_split4_views(
        backend,
        args,
        x,
        w_mx8.data.view(),
        w_mx8.scale.view(),
        w_bf16,
        outs,
    )
}

/// Fused 4-way MXFP8+BF16 projection using explicit weight views (supports `d0 = 0` row-sliced
/// cache-only projections).
///
/// # Errors
/// Propagates kernel launch errors.
pub(crate) fn linear_mxfp8_split4_views(
    backend: &dyn Backend,
    args: LinearSplit4Args,
    x: DeviceView<'_>,
    w_fp8: DeviceView<'_>,
    w_scale: DeviceView<'_>,
    w_bf16: DeviceView<'_>,
    outs: &Split4Views<'_>,
) -> CoreResult<()> {
    let total = args.d0 + args.d1 + args.d2 + args.d3;
    let (kernel, bn, threads, max_m) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_mxfp8_split4", 8u32, 256u32, 4u32)
    } else {
        (
            "kernel_nemochonk_linear_mxfp8_split4_b16",
            32u32,
            128u32,
            16u32,
        )
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(total.div_ceil(bn), args.rows.div_ceil(max_m), 1),
            Extent3::linear(threads),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w_fp8),
                KernelArg::Buffer(w_scale),
                KernelArg::Buffer(w_bf16),
                KernelArg::Buffer(outs.o0),
                KernelArg::Buffer(outs.o1),
                KernelArg::Buffer(outs.o2),
                KernelArg::Buffer(outs.o3),
            ],
        ),
    )
}

/// Fused MXFP8 linear + Clamped-ReLU² (`1..=32` rows; `SbTileK128` for `5..=32` rows when packed).
///
/// # Errors
/// Propagates kernel launch errors.
pub fn linear_mxfp8_relu2(
    backend: &dyn Backend,
    args: LinearRelu2Args,
    x: DeviceView<'_>,
    w: &Mxfp8Weight,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    if args.rows >= 2
        && args.rows <= 32
        && w.in_dim == 3072
        && let Some((sb_tiles, sb_meta)) = w.sb_views()
    {
        let kernel = if args.rows <= 16 {
            "kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b16"
        } else {
            "kernel_nemochonk_linear_mxfp8_sb_tc_relu2_b32"
        };
        return backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(args.out_dim.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(sb_tiles),
                    KernelArg::Buffer(sb_meta),
                    KernelArg::Buffer(w.data.view()),
                    KernelArg::Buffer(w.scale.view()),
                    KernelArg::Buffer(out),
                ],
            ),
        );
    }
    let (kernel, bn, threads, max_m) = if args.rows <= 4 {
        ("kernel_nemochonk_linear_mxfp8_relu2", 8u32, 256u32, 4u32)
    } else {
        (
            "kernel_nemochonk_linear_mxfp8_relu2_b16",
            32u32,
            128u32,
            16u32,
        )
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(bn), args.rows.div_ceil(max_m), 1),
            Extent3::linear(threads),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w.data.view()),
                KernelArg::Buffer(w.scale.view()),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

/// Fused MXFP8 linear + coalesced wide residual stream write (`1..=32` rows).
///
/// # Errors
/// Propagates kernel launch errors.
pub fn linear_mxfp8_wide_write(
    backend: &dyn Backend,
    args: LinearWideWriteArgs,
    w: &Mxfp8Weight,
    views: &LinearWideWriteViews<'_>,
) -> CoreResult<()> {
    let extra_view = views.extra_update.unwrap_or(views.streams);
    if args.rows > 16
        && args.rows <= 32
        && backend
            .max_block_threads(KernelRef::new(
                MODULE,
                "kernel_nemochonk_linear_mxfp8_wide_write_b32",
            ))
            .is_some()
    {
        return backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_linear_mxfp8_wide_write_b32"),
            &LaunchArgs::new(
                Extent3::linear(args.out_dim.div_ceil(32)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(views.x),
                    KernelArg::Buffer(w.data.view()),
                    KernelArg::Buffer(w.scale.view()),
                    KernelArg::Buffer(views.streams),
                    KernelArg::Buffer(extra_view),
                    KernelArg::Buffer(views.write_logit),
                    KernelArg::Buffer(views.retention_logit),
                ],
            ),
        );
    }
    let (kernel, bn, threads, max_m) = if args.rows <= 4 {
        (
            "kernel_nemochonk_linear_mxfp8_wide_write",
            8u32,
            256u32,
            4u32,
        )
    } else {
        (
            "kernel_nemochonk_linear_mxfp8_wide_write_b16",
            32u32,
            128u32,
            16u32,
        )
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(bn), args.rows.div_ceil(max_m), 1),
            Extent3::linear(threads),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(w.data.view()),
                KernelArg::Buffer(w.scale.view()),
                KernelArg::Buffer(views.streams),
                KernelArg::Buffer(extra_view),
                KernelArg::Buffer(views.write_logit),
                KernelArg::Buffer(views.retention_logit),
            ],
        ),
    )
}

/// A decode-only projection, paired with the BF16 matrix retained for prefill.
#[derive(Debug)]
pub(crate) struct DecodeProjection {
    buffer: shiso_core::DeviceBuffer,
    int8: bool,
}

impl DecodeProjection {
    /// Packs a matrix whose rows contain a whole number of 256-element tiles.
    ///
    /// # Errors
    /// Returns an error for invalid dimensions, insufficient memory or kernel failure.
    pub(crate) fn pack(
        backend: &std::sync::Arc<dyn Backend>,
        tag: shiso_core::MemTag,
        w: DeviceView<'_>,
        dim: u32,
        int8: bool,
    ) -> CoreResult<Self> {
        let invalid = || CoreError::InvalidValue {
            key: "decode_projection",
            value: format!("invalid input width {dim} for {} bytes", w.len()),
        };
        if dim == 0
            || !dim.is_multiple_of(256)
            || w.is_empty()
            || !w.len().is_multiple_of(u64::from(dim) * 2)
        {
            return Err(invalid());
        }
        let elements = u32::try_from(w.len() / 2).map_err(|_| invalid())?;
        let rows = elements / dim;
        let tiles = elements / 256;
        let (kernel, count, grid, bytes) = if int8 {
            (
                "kernel_nemochonk_pack8",
                dim,
                rows,
                u64::from(elements) + 4 * u64::from(rows),
            )
        } else {
            (
                "kernel_nemochonk_pack12",
                tiles,
                tiles.div_ceil(8),
                u64::from(tiles) * 388,
            )
        };
        let buffer = shiso_core::alloc_tagged(backend, tag, bytes)?;
        backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(grid),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&count)),
                    KernelArg::Buffer(w),
                    KernelArg::Buffer(buffer.view()),
                ],
            ),
        )?;
        Ok(Self { buffer, int8 })
    }

    fn kernel(&self, rows: u32) -> Option<&'static str> {
        match (self.int8, rows) {
            (false, 1..=4) => Some("kernel_nemochonk_linear_p12"),
            (false, 5..=16) => Some("kernel_nemochonk_linear_p12_b16"),
            (true, 1..=4) => Some("kernel_nemochonk_linear_i8"),
            (true, 5..=16) => Some("kernel_nemochonk_linear_i8_b16"),
            _ => None,
        }
    }
}

/// Projects into six views using the packed matrix for supported row counts.
///
/// # Errors
/// Propagates kernel launch errors.
pub(crate) fn decode_split6(
    backend: &dyn Backend,
    args: LinearSplit6Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    pack: Option<&DecodeProjection>,
    outs: &Split6Views<'_>,
) -> CoreResult<()> {
    if let Some(pack) = pack
        && let Some(kernel) = pack.kernel(args.rows)
    {
        let total = args.d0 + args.d1 + args.d2 + args.d3 + args.d4 + args.d5;
        return backend.run(
            KernelRef::new(MODULE, kernel),
            &LaunchArgs::new(
                Extent3::linear(total.div_ceil(8)),
                Extent3::linear(if args.rows <= 4 { 256 } else { 128 }),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(x),
                    KernelArg::Buffer(w),
                    KernelArg::Buffer(pack.buffer.view()),
                    KernelArg::Buffer(outs.o0),
                    KernelArg::Buffer(outs.o1),
                    KernelArg::Buffer(outs.o2),
                    KernelArg::Buffer(outs.o3),
                    KernelArg::Buffer(outs.o4),
                    KernelArg::Buffer(outs.o5),
                ],
            ),
        );
    }
    linear_bf16_split6(backend, args, x, w, outs)
}

// ---- Phase 2: PCA-256 Draft Head & FP64 Optimal Block Verification ---------

/// Maximum sparse draft candidates stored per proposal slot.
pub(crate) const PCA_SPARSE_MAX_K: u32 = 4096;

/// Number of vocabulary tiles used by parallel block verification.
pub(crate) const PV_TILES: u32 = 64;

/// Arguments for `kernel_nemochonk_pca_pack_u_fp8`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PcaPackUArgs {
    pub(crate) row0: u32,
    pub(crate) nr: u32,
    pub(crate) rank: u32,
    pub(crate) num_tiles: u32,
    pub(crate) strided_tiles: u32,
}
const _: () = assert!(size_of::<PcaPackUArgs>() == 20);

/// Arguments for `kernel_nemochonk_gather_strided_u32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GatherStridedU32Args {
    pub(crate) count: u32,
    pub(crate) stride: u32,
    pub(crate) offset: u32,
}
const _: () = assert!(size_of::<GatherStridedU32Args>() == 12);

/// Arguments for `kernel_nemochonk_pca_project_h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PcaProjectArgs {
    pub(crate) batch: u32,
    pub(crate) rank: u32,
    pub(crate) dim: u32,
}
const _: () = assert!(size_of::<PcaProjectArgs>() == 12);

/// Arguments for `kernel_nemochonk_pca_shortlist_r256_b{1..4}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PcaShortlistArgs {
    pub(crate) vocab_size: u32,
    pub(crate) num_tiles: u32,
    pub(crate) strided_tiles: u32,
}
const _: () = assert!(size_of::<PcaShortlistArgs>() == 12);

/// Arguments for `kernel_nemochonk_pca_rerank_{mxfp8,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PcaRerankArgs {
    pub(crate) k_short: u32,
    pub(crate) dim: u32,
    pub(crate) has_suppressed: u32,
}
const _: () = assert!(size_of::<PcaRerankArgs>() == 12);

/// Per-lane draft proposal descriptor for `kernel_nemochonk_pca_finalize_sparse_draft`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct DraftLaneDesc {
    pub(crate) rng_key: u64,
    pub(crate) rng_step: u64,
    pub(crate) temperature: f32,
    pub(crate) min_p: f32,
    pub(crate) prop_slot: i32,
    pub(crate) out_win_idx: u32,
    pub(crate) logical_lane: u32,
    pub(crate) draft_depth: u32,
    pub(crate) greedy: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<DraftLaneDesc>() == 48);

/// Arguments for `kernel_nemochonk_pca_finalize_sparse_draft`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PcaFinalizeArgs {
    pub(crate) k_short: u32,
    pub(crate) bitset_u32: u32,
    pub(crate) emit_stats: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<PcaFinalizeArgs>() == 16);

/// Arguments for `kernel_nemochonk_gather_rows_f32_ptrs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GatherRowsPtrsArgs {
    pub(crate) n_rows: u32,
    pub(crate) dim: u32,
}
const _: () = assert!(size_of::<GatherRowsPtrsArgs>() == 8);

/// Arguments for `kernel_nemochonk_pack_var_tokens`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PackVarTokensArgs {
    pub(crate) n_lanes: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<PackVarTokensArgs>() == 8);

/// Arguments for `kernel_nemochonk_pack_pv_readback`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PackPvReadbackArgs {
    pub(crate) n_lanes: u32,
    pub(crate) total_rows: u32,
}
const _: () = assert!(size_of::<PackPvReadbackArgs>() == 8);

/// Per-row descriptor for `kernel_nemochonk_pv_k2_norm_race`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PvRowDesc {
    pub(crate) rng_key: u64,
    pub(crate) rng_step: u64,
    pub(crate) temperature: f32,
    pub(crate) min_p: f32,
    pub(crate) lane_idx: u32,
    pub(crate) row_pos: u32,
    pub(crate) prop_mode: u32,
    pub(crate) prop_slot: i32,
    pub(crate) draft_win_idx: u32,
    pub(crate) greedy: u32,
}
const _: () = assert!(size_of::<PvRowDesc>() == 48);

/// Per-lane descriptor for `kernel_nemochonk_pv_k3_block_verify`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PvLaneDesc {
    pub(crate) rng_key: u64,
    pub(crate) rng_step: u64,
    pub(crate) temperature: f32,
    pub(crate) min_p: f32,
    pub(crate) row0: u32,
    pub(crate) win_base: u32,
    pub(crate) k: u32,
    pub(crate) prop_mode: u32,
    pub(crate) prop_base: u32,
    pub(crate) greedy: u32,
}
const _: () = assert!(size_of::<PvLaneDesc>() == 48);

/// Shared arguments for `pv_k1_tile_max`, `pv_k2_norm_race`, and `pv_k3_block_verify`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct PvArgs {
    pub(crate) vocab_size: u32,
    pub(crate) bitset_u32: u32,
    pub(crate) use_block_verify: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<PvArgs>() == 16);

/// Computes the FP64-accumulated column mean `out_mean[c] = (1/vocab) * sum_v w_bf16[v, c]`.
pub(crate) fn bf16_col_mean(
    backend: &dyn Backend,
    vocab: u32,
    dim: u32,
    w_bf16: DeviceView<'_>,
    out_mean: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_bf16_col_mean"),
        &LaunchArgs::new(
            Extent3::linear(dim),
            Extent3::linear(256),
            &[
                KernelArg::U32(vocab),
                KernelArg::U32(dim),
                KernelArg::Buffer(w_bf16),
                KernelArg::Buffer(out_mean),
            ],
        ),
    )
}

/// Quantizes centered FP32 `(U_chunk[r, c] - mu_proj[c])` into strided-tile FP8 E4M3 + FP32 row scales.
pub(crate) fn pca_pack_u_fp8(
    backend: &dyn Backend,
    args: PcaPackUArgs,
    src_u: DeviceView<'_>,
    mu_proj: DeviceView<'_>,
    dst_fp8: DeviceView<'_>,
    dst_scale: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pca_pack_u_fp8"),
        &LaunchArgs::new(
            Extent3::linear(args.nr),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src_u),
                KernelArg::Buffer(mu_proj),
                KernelArg::Buffer(dst_fp8),
                KernelArg::Buffer(dst_scale),
            ],
        ),
    )
}

/// Gathers `dst[i] = src[i * stride + offset]` on device.
pub(crate) fn gather_strided_u32(
    backend: &dyn Backend,
    args: GatherStridedU32Args,
    src: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    if args.count == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gather_strided_u32"),
        &LaunchArgs::new(
            Extent3::linear(args.count.div_ceil(32)),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Stage 1 PCA projection: `h_proj[batch, rank] = h_batch[batch, dim] @ V_r[rank, dim]^T`.
pub(crate) fn pca_project_h(
    backend: &dyn Backend,
    args: PcaProjectArgs,
    h_batch: DeviceView<'_>,
    v_r: DeviceView<'_>,
    h_proj: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pca_project_h"),
        &LaunchArgs::new(
            Extent3::linear(args.rank.div_ceil(4)),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(h_batch),
                KernelArg::Buffer(v_r),
                KernelArg::Buffer(h_proj),
            ],
        ),
    )
}

/// Stage 2 fused multi-lane Rank-256 PCA shortlist (`1..=8` lanes, top-8 per 1024-row tile).
/// Uses cross-group `grid=(2, num_tiles, 1)` for `5..=8` lanes so both groups share each
/// 260 KiB vocab tile in L2.
pub(crate) fn pca_shortlist_r256(
    backend: &dyn Backend,
    batch: u32,
    args: PcaShortlistArgs,
    h_proj: DeviceView<'_>,
    u_r_fp8: DeviceView<'_>,
    u_r_scale: DeviceView<'_>,
    shortlist_ids: DeviceView<'_>,
) -> CoreResult<()> {
    let (kernel, grid) = match batch {
        1 => (
            "kernel_nemochonk_pca_shortlist_r256_b1",
            Extent3::linear(args.num_tiles),
        ),
        2 => (
            "kernel_nemochonk_pca_shortlist_r256_b2",
            Extent3::linear(args.num_tiles),
        ),
        3 => (
            "kernel_nemochonk_pca_shortlist_r256_b3",
            Extent3::linear(args.num_tiles),
        ),
        4 => (
            "kernel_nemochonk_pca_shortlist_r256_b4",
            Extent3::linear(args.num_tiles),
        ),
        5 => (
            "kernel_nemochonk_pca_shortlist_r256_xgroup_b5",
            Extent3::new(2, args.num_tiles, 1),
        ),
        6 => (
            "kernel_nemochonk_pca_shortlist_r256_xgroup_b6",
            Extent3::new(2, args.num_tiles, 1),
        ),
        7 => (
            "kernel_nemochonk_pca_shortlist_r256_xgroup_b7",
            Extent3::new(2, args.num_tiles, 1),
        ),
        8 => (
            "kernel_nemochonk_pca_shortlist_r256_xgroup_b8",
            Extent3::new(2, args.num_tiles, 1),
        ),
        _ => {
            return Err(CoreError::InvalidValue {
                key: "pca_shortlist_r256",
                value: format!("unsupported batch size {batch}"),
            });
        }
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            grid,
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(h_proj),
                KernelArg::Buffer(u_r_fp8),
                KernelArg::Buffer(u_r_scale),
                KernelArg::Buffer(shortlist_ids),
            ],
        ),
    )
}

/// Stage 3 exact MXFP8 LM-head rerank over shortlisted candidates.
#[expect(
    clippy::too_many_arguments,
    reason = "device buffer views for PCA rerank"
)]
pub(crate) fn pca_rerank_mxfp8(
    backend: &dyn Backend,
    batch: u32,
    args: PcaRerankArgs,
    h_batch: DeviceView<'_>,
    lm_mx8: &Mxfp8Weight,
    suppressed_mask: DeviceView<'_>,
    shortlist_ids: DeviceView<'_>,
    shortlist_logits: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pca_rerank_mxfp8"),
        &LaunchArgs::new(
            Extent3::new(args.k_short.div_ceil(8), batch, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(h_batch),
                KernelArg::Buffer(lm_mx8.data.view()),
                KernelArg::Buffer(lm_mx8.scale.view()),
                KernelArg::Buffer(suppressed_mask),
                KernelArg::Buffer(shortlist_ids),
                KernelArg::Buffer(shortlist_logits),
            ],
        ),
    )
}

/// Stage 3 exact BF16 LM-head rerank fallback.
#[expect(
    clippy::too_many_arguments,
    reason = "device buffer views for PCA rerank"
)]
pub(crate) fn pca_rerank_bf16(
    backend: &dyn Backend,
    batch: u32,
    args: PcaRerankArgs,
    h_batch: DeviceView<'_>,
    lm_bf16: DeviceView<'_>,
    suppressed_mask: DeviceView<'_>,
    shortlist_ids: DeviceView<'_>,
    shortlist_logits: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pca_rerank_bf16"),
        &LaunchArgs::new(
            Extent3::new(args.k_short.div_ceil(8), batch, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(h_batch),
                KernelArg::Buffer(lm_bf16),
                KernelArg::Buffer(suppressed_mask),
                KernelArg::Buffer(shortlist_ids),
                KernelArg::Buffer(shortlist_logits),
            ],
        ),
    )
}

/// Buffer views for [`pca_finalize_sparse_draft`].
#[derive(Debug)]
pub(crate) struct PcaFinalizeViews<'a> {
    pub(crate) shortlist_ids: DeviceView<'a>,
    pub(crate) shortlist_logits: DeviceView<'a>,
    pub(crate) descs: DeviceView<'a>,
    pub(crate) arena_ids: DeviceView<'a>,
    pub(crate) arena_probs: DeviceView<'a>,
    pub(crate) arena_counts: DeviceView<'a>,
    pub(crate) arena_sampled_q: DeviceView<'a>,
    pub(crate) arena_bitsets: DeviceView<'a>,
    pub(crate) verify_window: DeviceView<'a>,
    pub(crate) out_stats: DeviceView<'a>,
}

/// Stage 4 sparse draft proposal finalization (FP64 softmax, bitset, Philox draw).
pub(crate) fn pca_finalize_sparse_draft(
    backend: &dyn Backend,
    batch: u32,
    args: PcaFinalizeArgs,
    views: &PcaFinalizeViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pca_finalize_sparse_draft"),
        &LaunchArgs::new(
            Extent3::linear(batch),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.shortlist_ids),
                KernelArg::Buffer(views.shortlist_logits),
                KernelArg::Buffer(views.descs),
                KernelArg::Buffer(views.arena_ids),
                KernelArg::Buffer(views.arena_probs),
                KernelArg::Buffer(views.arena_counts),
                KernelArg::Buffer(views.arena_sampled_q),
                KernelArg::Buffer(views.arena_bitsets),
                KernelArg::Buffer(views.verify_window),
                KernelArg::Buffer(views.out_stats),
            ],
        ),
    )
}

/// Gathers `n_rows` FP32 rows of width `dim` from device pointer array `src_ptrs`.
pub(crate) fn gather_rows_f32_ptrs(
    backend: &dyn Backend,
    args: GatherRowsPtrsArgs,
    src_ptrs: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    if args.n_rows == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gather_rows_f32_ptrs"),
        &LaunchArgs::new(
            Extent3::new(args.n_rows, args.dim.div_ceil(256), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src_ptrs),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Packs variable-length per-lane verify tokens into contiguous `dst_tokens`.
pub(crate) fn pack_var_tokens(
    backend: &dyn Backend,
    args: PackVarTokensArgs,
    lane_descs: DeviceView<'_>,
    verify_window: DeviceView<'_>,
    dst_tokens: DeviceView<'_>,
) -> CoreResult<()> {
    if args.n_lanes == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pack_var_tokens"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(lane_descs),
                KernelArg::Buffer(verify_window),
                KernelArg::Buffer(dst_tokens),
            ],
        ),
    )
}

/// Packs `out_accepted`, `out_next_tok`, and `tokens` into one contiguous readback buffer.
pub(crate) fn pack_pv_readback(
    backend: &dyn Backend,
    args: PackPvReadbackArgs,
    out_accepted: DeviceView<'_>,
    out_next_tok: DeviceView<'_>,
    tokens: DeviceView<'_>,
    packed_out: DeviceView<'_>,
) -> CoreResult<()> {
    if args.n_lanes == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pack_pv_readback"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(out_accepted),
                KernelArg::Buffer(out_next_tok),
                KernelArg::Buffer(tokens),
                KernelArg::Buffer(packed_out),
            ],
        ),
    )
}

/// Buffer views for the 3-kernel FP64 Optimal Block Verifier.
#[derive(Debug)]
pub(crate) struct ParallelVerifyViews<'a> {
    pub(crate) logits_f32: DeviceView<'a>,
    pub(crate) row_descs: DeviceView<'a>,
    pub(crate) lane_descs: DeviceView<'a>,
    pub(crate) arena_ids: DeviceView<'a>,
    pub(crate) arena_probs: DeviceView<'a>,
    pub(crate) arena_counts: DeviceView<'a>,
    pub(crate) arena_sampled_q: DeviceView<'a>,
    pub(crate) arena_bitsets: DeviceView<'a>,
    pub(crate) verify_window: DeviceView<'a>,
    pub(crate) tile_max: DeviceView<'a>,
    pub(crate) tile_argmax: DeviceView<'a>,
    pub(crate) tile_z_in: DeviceView<'a>,
    pub(crate) tile_z_out: DeviceView<'a>,
    pub(crate) tile_best_key: DeviceView<'a>,
    pub(crate) tile_best_id: DeviceView<'a>,
    pub(crate) out_accepted: DeviceView<'a>,
    pub(crate) out_next_tok: DeviceView<'a>,
}

/// Runs the 3-kernel FP64 Optimal Block Verification pipeline (`pv_k1 -> pv_k2 -> pv_k3`).
pub(crate) fn parallel_block_verify(
    backend: &dyn Backend,
    rows: u32,
    batch: u32,
    args: PvArgs,
    views: &ParallelVerifyViews<'_>,
) -> CoreResult<()> {
    if rows == 0 || batch == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pv_k1_tile_max"),
        &LaunchArgs::new(
            Extent3::new(PV_TILES, rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.logits_f32),
                KernelArg::Buffer(views.tile_max),
                KernelArg::Buffer(views.tile_argmax),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pv_k2_norm_race"),
        &LaunchArgs::new(
            Extent3::new(PV_TILES, rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.logits_f32),
                KernelArg::Buffer(views.row_descs),
                KernelArg::Buffer(views.arena_bitsets),
                KernelArg::Buffer(views.verify_window),
                KernelArg::Buffer(views.tile_max),
                KernelArg::Buffer(views.tile_z_in),
                KernelArg::Buffer(views.tile_z_out),
                KernelArg::Buffer(views.tile_best_key),
                KernelArg::Buffer(views.tile_best_id),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_pv_k3_block_verify"),
        &LaunchArgs::new(
            Extent3::linear(batch),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.logits_f32),
                KernelArg::Buffer(views.lane_descs),
                KernelArg::Buffer(views.arena_ids),
                KernelArg::Buffer(views.arena_probs),
                KernelArg::Buffer(views.arena_counts),
                KernelArg::Buffer(views.arena_sampled_q),
                KernelArg::Buffer(views.verify_window),
                KernelArg::Buffer(views.tile_max),
                KernelArg::Buffer(views.tile_argmax),
                KernelArg::Buffer(views.tile_z_in),
                KernelArg::Buffer(views.tile_z_out),
                KernelArg::Buffer(views.tile_best_key),
                KernelArg::Buffer(views.tile_best_id),
                KernelArg::Buffer(views.out_accepted),
                KernelArg::Buffer(views.out_next_tok),
            ],
        ),
    )
}

// ---- Phase 3: Unified Anchored Deferred B1 GDP Rollback & Unbounded DSA ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GdpB1Ctrl {
    pub(crate) pending_tau: u32,
    pub(crate) read_bank: u32,
}
const _: () = assert!(size_of::<GdpB1Ctrl>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GdpConvB1Args {
    pub(crate) rows: u32,
    pub(crate) q_channels: u32,
    pub(crate) k_channels: u32,
    pub(crate) v_channels: u32,
    pub(crate) kernel_size: u32,
    pub(crate) gdp_idx: u32,
    pub(crate) num_gdp_blocks: u32,
    pub(crate) max_depth: u32,
    pub(crate) layer_floats: u32,
}
const _: () = assert!(size_of::<GdpConvB1Args>() == 36);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GdpRecB1Args {
    pub(crate) rows: u32,
    pub(crate) n_heads: u32,
    pub(crate) qk_dim: u32,
    pub(crate) v_dim: u32,
    pub(crate) num_householder: u32,
    pub(crate) gdp_idx: u32,
    pub(crate) num_gdp_blocks: u32,
    pub(crate) max_depth: u32,
    pub(crate) conv_total: u32,
    pub(crate) layer_floats: u32,
    pub(crate) eps: f32,
    pub(crate) q_scale: f32,
}
const _: () = assert!(size_of::<GdpRecB1Args>() == 48);

#[derive(Debug)]
pub(crate) struct GdpConvB1Views<'a> {
    pub(crate) ctrl: DeviceView<'a>,
    pub(crate) q_src: DeviceView<'a>,
    pub(crate) k_src: DeviceView<'a>,
    pub(crate) v_src: DeviceView<'a>,
    pub(crate) q_w: DeviceView<'a>,
    pub(crate) k_w: DeviceView<'a>,
    pub(crate) v_w: DeviceView<'a>,
    pub(crate) q_state: DeviceView<'a>,
    pub(crate) k_state: DeviceView<'a>,
    pub(crate) v_state: DeviceView<'a>,
    pub(crate) q_dst: DeviceView<'a>,
    pub(crate) k_dst: DeviceView<'a>,
    pub(crate) v_dst: DeviceView<'a>,
    pub(crate) b1_buf: DeviceView<'a>,
}

pub(crate) fn gdp_conv1d_silu_qkv_b1(
    backend: &dyn Backend,
    args: GdpConvB1Args,
    views: &GdpConvB1Views<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu_qkv_b1"),
        &LaunchArgs::new(
            Extent3::linear(total.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.ctrl),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_w),
                KernelArg::Buffer(views.k_w),
                KernelArg::Buffer(views.v_w),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
                KernelArg::Buffer(views.q_dst),
                KernelArg::Buffer(views.k_dst),
                KernelArg::Buffer(views.v_dst),
                KernelArg::Buffer(views.b1_buf),
            ],
        ),
    )
}

#[derive(Debug)]
pub(crate) struct GdpRecB1Views<'a> {
    pub(crate) ctrl: DeviceView<'a>,
    pub(crate) q: DeviceView<'a>,
    pub(crate) k: DeviceView<'a>,
    pub(crate) v: DeviceView<'a>,
    pub(crate) decay_in: DeviceView<'a>,
    pub(crate) beta_in: DeviceView<'a>,
    pub(crate) a_log: DeviceView<'a>,
    pub(crate) dt_bias: DeviceView<'a>,
    pub(crate) state: DeviceView<'a>,
    pub(crate) b1_buf: DeviceView<'a>,
    pub(crate) out: DeviceView<'a>,
}

pub(crate) fn gdp_recurrence_b1(
    backend: &dyn Backend,
    args: GdpRecB1Args,
    views: &GdpRecB1Views<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence_b1"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(16), args.n_heads, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.ctrl),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.decay_in),
                KernelArg::Buffer(views.beta_in),
                KernelArg::Buffer(views.a_log),
                KernelArg::Buffer(views.dt_bias),
                KernelArg::Buffer(views.state),
                KernelArg::Buffer(views.b1_buf),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

#[derive(Debug)]
pub(crate) struct GdpConvB1BatchViews<'a> {
    pub(crate) sess_meta: DeviceView<'a>,
    pub(crate) ctrl: DeviceView<'a>,
    pub(crate) q_src: DeviceView<'a>,
    pub(crate) k_src: DeviceView<'a>,
    pub(crate) v_src: DeviceView<'a>,
    pub(crate) q_w: DeviceView<'a>,
    pub(crate) k_w: DeviceView<'a>,
    pub(crate) v_w: DeviceView<'a>,
    pub(crate) q_state_ptrs: DeviceView<'a>,
    pub(crate) k_state_ptrs: DeviceView<'a>,
    pub(crate) v_state_ptrs: DeviceView<'a>,
    pub(crate) b1_buf_ptrs: DeviceView<'a>,
    pub(crate) q_dst: DeviceView<'a>,
    pub(crate) k_dst: DeviceView<'a>,
    pub(crate) v_dst: DeviceView<'a>,
}

pub(crate) fn gdp_conv1d_silu_qkv_b1_batch(
    backend: &dyn Backend,
    args: GdpConvB1Args,
    views: &GdpConvB1BatchViews<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu_qkv_b1_batch"),
        &LaunchArgs::new(
            Extent3::new(total.div_ceil(256), args.rows, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.sess_meta),
                KernelArg::Buffer(views.ctrl),
                KernelArg::Buffer(views.q_src),
                KernelArg::Buffer(views.k_src),
                KernelArg::Buffer(views.v_src),
                KernelArg::Buffer(views.q_w),
                KernelArg::Buffer(views.k_w),
                KernelArg::Buffer(views.v_w),
                KernelArg::Buffer(views.q_state_ptrs),
                KernelArg::Buffer(views.k_state_ptrs),
                KernelArg::Buffer(views.v_state_ptrs),
                KernelArg::Buffer(views.b1_buf_ptrs),
                KernelArg::Buffer(views.q_dst),
                KernelArg::Buffer(views.k_dst),
                KernelArg::Buffer(views.v_dst),
            ],
        ),
    )
}

#[derive(Debug)]
pub(crate) struct GdpRecB1BatchViews<'a> {
    pub(crate) sess_meta: DeviceView<'a>,
    pub(crate) ctrl: DeviceView<'a>,
    pub(crate) q: DeviceView<'a>,
    pub(crate) k: DeviceView<'a>,
    pub(crate) v: DeviceView<'a>,
    pub(crate) decay_in: DeviceView<'a>,
    pub(crate) beta_in: DeviceView<'a>,
    pub(crate) a_log: DeviceView<'a>,
    pub(crate) dt_bias: DeviceView<'a>,
    pub(crate) state_ptrs: DeviceView<'a>,
    pub(crate) b1_buf_ptrs: DeviceView<'a>,
    pub(crate) out: DeviceView<'a>,
}

pub(crate) fn gdp_recurrence_b1_batch(
    backend: &dyn Backend,
    args: GdpRecB1Args,
    views: &GdpRecB1BatchViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence_b1_batch"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(16), args.n_heads, args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.sess_meta),
                KernelArg::Buffer(views.ctrl),
                KernelArg::Buffer(views.q),
                KernelArg::Buffer(views.k),
                KernelArg::Buffer(views.v),
                KernelArg::Buffer(views.decay_in),
                KernelArg::Buffer(views.beta_in),
                KernelArg::Buffer(views.a_log),
                KernelArg::Buffer(views.dt_bias),
                KernelArg::Buffer(views.state_ptrs),
                KernelArg::Buffer(views.b1_buf_ptrs),
                KernelArg::Buffer(views.out),
            ],
        ),
    )
}

pub(crate) fn gdp_flush_conv_b1(
    backend: &dyn Backend,
    args: GdpConvB1Args,
    q_state: DeviceView<'_>,
    k_state: DeviceView<'_>,
    v_state: DeviceView<'_>,
    b1_buf: DeviceView<'_>,
) -> CoreResult<()> {
    let total = args.q_channels + args.k_channels + args.v_channels;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_flush_conv_b1"),
        &LaunchArgs::new(
            Extent3::linear(total.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q_state),
                KernelArg::Buffer(k_state),
                KernelArg::Buffer(v_state),
                KernelArg::Buffer(b1_buf),
            ],
        ),
    )
}

pub(crate) fn gdp_flush_ssm_b1(
    backend: &dyn Backend,
    args: GdpRecB1Args,
    read_bank: u32,
    state: DeviceView<'_>,
    b1_buf: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_flush_ssm_b1"),
        &LaunchArgs::new(
            Extent3::new(args.v_dim.div_ceil(4), args.n_heads, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Bytes(bytes_of(&read_bank)),
                KernelArg::Buffer(state),
                KernelArg::Buffer(b1_buf),
            ],
        ),
    )
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct IdxDposArgs {
    pub(crate) rows: u32,
    pub(crate) n_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) topk: u32,
    pub(crate) score_stride: u32,
}
const _: () = assert!(size_of::<IdxDposArgs>() == 20);

/// Buffer views for [`idx_scores_and_topk_dpos`].
#[derive(Debug)]
pub(crate) struct IdxDposViews<'a> {
    pub(crate) pos_dev: DeviceView<'a>,
    pub(crate) q_fp8: DeviceView<'a>,
    pub(crate) weights: DeviceView<'a>,
    pub(crate) k_cache: DeviceView<'a>,
    pub(crate) scores: DeviceView<'a>,
    pub(crate) topk_out: DeviceView<'a>,
}

pub(crate) fn idx_scores_and_topk_dpos(
    backend: &dyn Backend,
    args: IdxDposArgs,
    views: &IdxDposViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores_dpos"),
        &LaunchArgs::new(
            Extent3::new(64, args.rows, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.pos_dev),
                KernelArg::Buffer(views.q_fp8),
                KernelArg::Buffer(views.weights),
                KernelArg::Buffer(views.k_cache),
                KernelArg::Buffer(views.scores),
            ],
        ),
    )?;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_dpos"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.pos_dev),
                KernelArg::Buffer(views.scores),
                KernelArg::Buffer(views.topk_out),
            ],
        ),
    )
}

// ---- Phase 4A: Track B cuBLASLt MXFP8 Dense Prefill & BQ=3 Dense Flash-MQA -

/// Quantizes FP32 `src [rows, k]` to E4M3 `dst_fp8` and `128x4` swizzled UE8M0 `dst_scale_lt`.
pub(crate) fn quantize_f32_to_mxfp8_lt(
    backend: &dyn Backend,
    rows: u32,
    k: u32,
    src: DeviceView<'_>,
    dst_fp8: DeviceView<'_>,
    dst_scale_lt: DeviceView<'_>,
) -> CoreResult<()> {
    let sf_rows = rows.div_ceil(128) * 128;
    let total_blks = u64::from(sf_rows) * u64::from(k / 32);
    let grid_x = u32::try_from(total_blks.div_ceil(64)).map_err(|_| CoreError::InvalidValue {
        key: "quantize_f32_to_mxfp8_lt",
        value: format!("block count overflow for [{rows}, {k}]"),
    })?;
    let args = Mxfp8LtArgs { rows, k, sf_rows };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_quantize_f32_to_mxfp8_lt"),
        &LaunchArgs::new(
            Extent3::linear(grid_x),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst_fp8),
                KernelArg::Buffer(dst_scale_lt),
            ],
        ),
    )
}

/// Vectorized BF16 -> FP32 conversion (`8` elements/thread).
pub(crate) fn bf16_to_f32(
    backend: &dyn Backend,
    count: u32,
    src: DeviceView<'_>,
    dst: DeviceView<'_>,
) -> CoreResult<()> {
    if count == 0 {
        return Ok(());
    }
    let args = CountArgs { count };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_bf16_to_f32"),
        &LaunchArgs::new(
            Extent3::linear(count.div_ceil(256 * 8)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst),
            ],
        ),
    )
}

/// Executes one Track B cuBLASLt MXFP8 GEMM from pre-quantized `(x_fp8, x_scale_lt)`.
///
/// Returns `Ok(true)` if executed via cuBLASLt MXFP8, `Ok(false)` to fall back to BF16.
#[expect(clippy::too_many_arguments, reason = "prequantized MXFP8 GEMM views")]
pub(crate) fn linear_mxfp8_prefill_prequant(
    backend: &dyn Backend,
    args: LinearArgs,
    x_fp8: DeviceView<'_>,
    x_scale_lt: DeviceView<'_>,
    w_fp8: DeviceView<'_>,
    w_scale_lt: DeviceView<'_>,
    y_bf16: DeviceView<'_>,
    out_f32: DeviceView<'_>,
) -> CoreResult<bool> {
    if !dense_prefill_mx8_enabled()
        || args.rows == 0
        || args.out_dim == 0
        || !args.in_dim.is_multiple_of(128)
        || !args.out_dim.is_multiple_of(8)
    {
        return Ok(false);
    }
    let Some(blas) = backend.as_blas() else {
        return Ok(false);
    };
    let out_elems = u64::from(args.rows) * u64::from(args.out_dim);
    // Try direct FP32 output first (zero BF16 rounding + zero extra conversion kernel).
    if args.out_dim.is_multiple_of(4)
        && blas.gemm_mxfp8(&Mxfp8GemmDesc {
            m: args.rows,
            n: args.out_dim,
            k: args.in_dim,
            w_fp8,
            w_scale_lt,
            x_fp8,
            x_scale_lt,
            y: out_f32,
            ldy: args.out_dim,
            beta: 0.0,
            out_f32: true,
        })?
    {
        return Ok(true);
    }
    // Otherwise use BF16 output (proven native Blackwell cuBLASLt MXFP8 path) + vectorized BF16->F32.
    if y_bf16.len() < out_elems * 2 {
        return Ok(false);
    }
    if blas.gemm_mxfp8(&Mxfp8GemmDesc {
        m: args.rows,
        n: args.out_dim,
        k: args.in_dim,
        w_fp8,
        w_scale_lt,
        x_fp8,
        x_scale_lt,
        y: y_bf16,
        ldy: args.out_dim,
        beta: 0.0,
        out_f32: false,
    })? {
        let out_n = u32::try_from(out_elems).map_err(|_| CoreError::InvalidValue {
            key: "linear_mxfp8_prefill_prequant",
            value: format!("element count overflow: {out_elems}"),
        })?;
        bf16_to_f32(backend, out_n, y_bf16, out_f32)?;
        return Ok(true);
    }
    Ok(false)
}

/// Quantizes `x` to MXFP8 (`128x4` scales) and runs Track B cuBLASLt MXFP8 GEMM against `w`.
#[expect(clippy::too_many_arguments, reason = "MXFP8 prefill scratch views")]
pub(crate) fn linear_mxfp8_prefill(
    backend: &dyn Backend,
    args: LinearArgs,
    x: DeviceView<'_>,
    x_fp8: DeviceView<'_>,
    x_scale_lt: DeviceView<'_>,
    y_bf16: DeviceView<'_>,
    w: &Mxfp8Weight,
    out_f32: DeviceView<'_>,
) -> CoreResult<bool> {
    if !dense_prefill_mx8_enabled() || !args.in_dim.is_multiple_of(128) {
        return Ok(false);
    }
    let Some(ref w_scale_lt) = w.scale_lt else {
        return Ok(false);
    };
    let sf_rows = args.rows.div_ceil(128) * 128;
    let need_x_fp8 = u64::from(args.rows) * u64::from(args.in_dim);
    let need_x_sf = u64::from(sf_rows) * u64::from(args.in_dim / 32);
    if x_fp8.len() < need_x_fp8 || x_scale_lt.len() < need_x_sf {
        return Ok(false);
    }
    quantize_f32_to_mxfp8_lt(backend, args.rows, args.in_dim, x, x_fp8, x_scale_lt)?;
    linear_mxfp8_prefill_prequant(
        backend,
        args,
        x_fp8,
        x_scale_lt,
        w.data.view(),
        w_scale_lt.view(),
        y_bf16,
        out_f32,
    )
}

/// Dense causal `BQ=3` Flash-MQA prefill (`n_heads == 16`, `head_dim == 256`, `pos0 + rows <= topk`).
pub(crate) fn mqa_fp8_attn_dense_bq3(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_dense_bq3"),
        &LaunchArgs::new(
            Extent3::linear(args.rows.div_ceil(3)),
            Extent3::linear(96),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(out),
            ],
        ),
    )
}

// ---- Phase 4B: Chunk-16 TF32 WY GDP Prefill & Blackwell QMMA.SF Sparse MoE -

/// Whether Chunk-16 TF32 WY GDP prefill is enabled (default `true`; opt-out `SHISO_NC_GDP_WY=0`).
pub(crate) fn gdp_wy_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_GDP_WY").as_deref() != Ok("0"))
}

/// Whether Blackwell `QMMA.SF` MoE prefill is enabled (default `true`; opt-out `SHISO_NC_MOE_PREFILL_QMMA=0`).
pub(crate) fn moe_prefill_qmma_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_MOE_PREFILL_QMMA").as_deref() != Ok("0"))
}

/// Queries the compiled SM architecture (e.g. `1210` for `sm_121a`) via `kernel_nemochonk_query_arch`.
pub(crate) fn query_device_arch(backend: &std::sync::Arc<dyn Backend>) -> u32 {
    if backend
        .max_block_threads(KernelRef::new(MODULE, "kernel_nemochonk_query_arch"))
        .is_none()
    {
        return 0;
    }
    let Ok(buf) = shiso_core::alloc_tagged(backend, shiso_core::MemTag::Activations, 4) else {
        return 0;
    };
    if backend
        .run(
            KernelRef::new(MODULE, "kernel_nemochonk_query_arch"),
            &LaunchArgs::new(
                Extent3::linear(1),
                Extent3::linear(1),
                &[KernelArg::Buffer(buf.view())],
            ),
        )
        .is_err()
    {
        return 0;
    }
    let mut bytes = [0u8; 4];
    if backend.copy_d2h(buf.view(), &mut bytes).is_err() {
        return 0;
    }
    u32::from_le_bytes(bytes)
}

/// Maximum macro-chunks allocated for L2-resident Chunk-16 GDP WY scratch (`8 * 16 = 128` tokens, ~14 MiB).
pub(crate) const GDP_WY_MAX_MACRO_CHUNKS: u32 = 8;

/// Returns the L2-resident macro-chunk count for Chunk-16 GDP WY prefill (default `4` = 64 tokens = ~7 MiB).
pub(crate) fn gdp_wy_macro_chunks() -> u32 {
    static MACRO_CHUNKS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MACRO_CHUNKS.get_or_init(|| {
        std::env::var("SHISO_NC_GDP_MACRO_CHUNKS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(4, |v| v.clamp(1, GDP_WY_MAX_MACRO_CHUNKS))
    })
}

/// Arguments for `kernel_nemochonk_gdp_wy_prep_chunk16` and `..._scan_chunk16_8w`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GdpWyArgs {
    pub(crate) rows: u32,
    pub(crate) num_chunks: u32,
    pub(crate) eps: f32,
    pub(crate) q_scale: f32,
    pub(crate) t_off: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<GdpWyArgs>() == 24);

/// Buffer views for Chunk-16 TF32 WY GDP prefill.
#[derive(Debug)]
pub(crate) struct GdpWyViews<'a> {
    pub(crate) q: DeviceView<'a>,
    pub(crate) k: DeviceView<'a>,
    pub(crate) v: DeviceView<'a>,
    pub(crate) decay_in: DeviceView<'a>,
    pub(crate) beta_in: DeviceView<'a>,
    pub(crate) a_log: DeviceView<'a>,
    pub(crate) dt_bias: DeviceView<'a>,
    pub(crate) d_w: DeviceView<'a>,
    pub(crate) d_k_end_t: DeviceView<'a>,
    pub(crate) d_u_bar_t: DeviceView<'a>,
    pub(crate) d_q_dec: DeviceView<'a>,
    pub(crate) d_m_attn: DeviceView<'a>,
    pub(crate) d_g_end: DeviceView<'a>,
    pub(crate) state: DeviceView<'a>,
    pub(crate) out: DeviceView<'a>,
}

/// Executes L2-resident macro-chunked Chunk-16 TF32 WY GDP prefill (`prep` -> `8-warp scan`).
pub(crate) fn gdp_wy_chunk16(
    backend: &dyn Backend,
    args: GdpWyArgs,
    views: &GdpWyViews<'_>,
) -> CoreResult<()> {
    let total_rows = args.rows;
    if total_rows == 0 {
        return Ok(());
    }
    let macro_rows = gdp_wy_macro_chunks() * 16;
    let mut t_off = 0u32;
    while t_off < total_rows {
        let t_macro = (total_rows - t_off).min(macro_rows);
        let n_chunks = t_macro.div_ceil(16);
        let sub_args = GdpWyArgs {
            rows: t_macro,
            num_chunks: n_chunks,
            eps: args.eps,
            q_scale: args.q_scale,
            t_off: args.t_off + t_off,
            _pad: 0,
        };
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_wy_prep_chunk16"),
            &LaunchArgs::new(
                Extent3::new(n_chunks, 24, 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.q),
                    KernelArg::Buffer(views.k),
                    KernelArg::Buffer(views.v),
                    KernelArg::Buffer(views.decay_in),
                    KernelArg::Buffer(views.beta_in),
                    KernelArg::Buffer(views.a_log),
                    KernelArg::Buffer(views.dt_bias),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                ],
            ),
        )?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_wy_scan_chunk16_8w"),
            &LaunchArgs::new(
                Extent3::new(24, 4, 1),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                    KernelArg::Buffer(views.state),
                    KernelArg::Buffer(views.out),
                ],
            ),
        )?;
        t_off += t_macro;
    }
    Ok(())
}

/// Quantizes FP32 `[rows, k]` to permuted E4M3 (`[even0..15, odd0..15]` per 32-blk) + UE8M0 scales.
pub(crate) fn quantize_f32_to_mxfp8_perm(
    backend: &dyn Backend,
    rows: u32,
    k: u32,
    src: DeviceView<'_>,
    dst_fp8_perm: DeviceView<'_>,
    dst_scale: DeviceView<'_>,
) -> CoreResult<()> {
    let total_blks = u64::from(rows) * u64::from(k / 32);
    let grid_x = u32::try_from(total_blks.div_ceil(64)).map_err(|_| CoreError::InvalidValue {
        key: "quantize_f32_to_mxfp8_perm",
        value: format!("block count overflow for [{rows}, {k}]"),
    })?;
    let args = Mxfp8LtArgs {
        rows,
        k,
        sf_rows: rows,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_quantize_f32_to_mxfp8_perm"),
        &LaunchArgs::new(
            Extent3::linear(grid_x),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src),
                KernelArg::Buffer(dst_fp8_perm),
                KernelArg::Buffer(dst_scale),
            ],
        ),
    )
}

/// Buffer views for [`moe_mxfp4_w1_qmma_grouped`].
#[derive(Debug)]
pub(crate) struct MoeW1QmmaViews<'a> {
    pub(crate) x_fp8_perm: DeviceView<'a>,
    pub(crate) x_scale: DeviceView<'a>,
    pub(crate) w1_compact: DeviceView<'a>,
    pub(crate) s1_compact: DeviceView<'a>,
    pub(crate) meta: DeviceView<'a>,
    pub(crate) sorted_pairs: DeviceView<'a>,
    pub(crate) items: DeviceView<'a>,
    pub(crate) num_items: DeviceView<'a>,
    pub(crate) act_fp8: DeviceView<'a>,
    pub(crate) act_scale: DeviceView<'a>,
    pub(crate) tile_col_mask: DeviceView<'a>,
}

/// Blackwell native `QMMA.SF` grouped compacted MXFP4 W1 + Clamped-ReLU²
/// outputting contiguous permuted E4M3 `act_fp8` + UE8M0 `act_scale` + `tile_col_mask`.
pub(crate) fn moe_mxfp4_w1_qmma_grouped(
    backend: &dyn Backend,
    args: MoeW1TcArgs,
    max_live: u32,
    max_items: u32,
    use_bm96: bool,
    views: &MoeW1QmmaViews<'_>,
) -> CoreResult<()> {
    if max_live == 0 || max_items == 0 {
        return Ok(());
    }
    let name = if use_bm96 {
        "kernel_nemochonk_moe_mxfp4_w1_qmma_bm96_grouped"
    } else {
        "kernel_nemochonk_moe_mxfp4_w1_qmma_grouped"
    };
    backend.run(
        KernelRef::new(MODULE, name),
        &LaunchArgs::new(
            Extent3::new(max_live.div_ceil(128), max_items, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x_fp8_perm),
                KernelArg::Buffer(views.x_scale),
                KernelArg::Buffer(views.w1_compact),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.act_fp8),
                KernelArg::Buffer(views.act_scale),
                KernelArg::Buffer(views.tile_col_mask),
            ],
        ),
    )
}

/// Buffer views for [`moe_mxfp4_w2_qmma_grouped`].
#[derive(Debug)]
pub(crate) struct MoeW2QmmaViews<'a> {
    pub(crate) act_fp8: DeviceView<'a>,
    pub(crate) act_scale: DeviceView<'a>,
    pub(crate) tile_col_mask: DeviceView<'a>,
    pub(crate) w2_col: DeviceView<'a>,
    pub(crate) s2_blk: DeviceView<'a>,
    pub(crate) live_blk_idx: DeviceView<'a>,
    pub(crate) meta: DeviceView<'a>,
    pub(crate) sorted_pairs: DeviceView<'a>,
    pub(crate) items: DeviceView<'a>,
    pub(crate) num_items: DeviceView<'a>,
    pub(crate) slots_out: DeviceView<'a>,
}

/// Blackwell native `QMMA.SF` single-copy compacted MXFP4 W2 (`m16n8k32.e4m3.e2m1`).
pub(crate) fn moe_mxfp4_w2_qmma_grouped(
    backend: &dyn Backend,
    args: MoeW2TcArgs,
    max_items: u32,
    use_bm96: bool,
    views: &MoeW2QmmaViews<'_>,
) -> CoreResult<()> {
    if max_items == 0 {
        return Ok(());
    }
    let name = if use_bm96 {
        "kernel_nemochonk_moe_mxfp4_w2_qmma_bm96_grouped"
    } else {
        "kernel_nemochonk_moe_mxfp4_w2_qmma_grouped"
    };
    backend.run(
        KernelRef::new(MODULE, name),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(64), max_items, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.act_fp8),
                KernelArg::Buffer(views.act_scale),
                KernelArg::Buffer(views.tile_col_mask),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.live_blk_idx),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.sorted_pairs),
                KernelArg::Buffer(views.items),
                KernelArg::Buffer(views.num_items),
                KernelArg::Buffer(views.slots_out),
            ],
        ),
    )
}

/// Executes one Track B cuBLASLt MXFP8 GEMM writing BF16 directly to `out_bf16` (no `bf16_to_f32`).
pub(crate) fn linear_mxfp8_prefill_bf16_out(
    backend: &dyn Backend,
    args: LinearArgs,
    x_fp8: DeviceView<'_>,
    x_scale_lt: DeviceView<'_>,
    w_fp8: DeviceView<'_>,
    w_scale_lt: DeviceView<'_>,
    out_bf16: DeviceView<'_>,
) -> CoreResult<bool> {
    if !dense_prefill_mx8_enabled()
        || args.rows == 0
        || args.out_dim == 0
        || !args.in_dim.is_multiple_of(128)
        || !args.out_dim.is_multiple_of(8)
    {
        return Ok(false);
    }
    let Some(blas) = backend.as_blas() else {
        return Ok(false);
    };
    let out_elems = u64::from(args.rows) * u64::from(args.out_dim);
    if out_bf16.len() < out_elems * 2 {
        return Ok(false);
    }
    blas.gemm_mxfp8(&Mxfp8GemmDesc {
        m: args.rows,
        n: args.out_dim,
        k: args.in_dim,
        w_fp8,
        w_scale_lt,
        x_fp8,
        x_scale_lt,
        y: out_bf16,
        ldy: args.out_dim,
        beta: 0.0,
        out_f32: false,
    })
}

/// Arguments for `kernel_nemochonk_bf16_clamped_relu2_to_mxfp8_lt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Bf16Relu2Mx8Args {
    pub(crate) rows: u32,
    pub(crate) k: u32,
    pub(crate) sf_rows: u32,
    pub(crate) clamp_scale: f32,
}

/// Fused BF16 Clamped-ReLU² -> MXFP8 E4M3 + 128x4 swizzled UE8M0 scales.
pub(crate) fn bf16_clamped_relu2_to_mxfp8_lt(
    backend: &dyn Backend,
    rows: u32,
    k: u32,
    clamp_scale: f32,
    src_bf16: DeviceView<'_>,
    dst_fp8: DeviceView<'_>,
    dst_scale_lt: DeviceView<'_>,
) -> CoreResult<()> {
    let sf_rows = rows.div_ceil(128) * 128;
    let total_blks = u64::from(sf_rows) * u64::from(k / 32);
    let grid_x = u32::try_from(total_blks.div_ceil(64)).map_err(|_| CoreError::InvalidValue {
        key: "bf16_clamped_relu2_to_mxfp8_lt",
        value: format!("block count overflow for [{rows}, {k}]"),
    })?;
    let args = Bf16Relu2Mx8Args {
        rows,
        k,
        sf_rows,
        clamp_scale,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_bf16_clamped_relu2_to_mxfp8_lt"),
        &LaunchArgs::new(
            Extent3::linear(grid_x),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(src_bf16),
                KernelArg::Buffer(dst_fp8),
                KernelArg::Buffer(dst_scale_lt),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GdpGatedMx8Args {
    pub(crate) rows: u32,
    pub(crate) sf_rows: u32,
    pub(crate) in_stride: u32,
    pub(crate) gate_off: u32,
    pub(crate) eps: f32,
}

/// Buffer views for [`gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt`].
#[derive(Debug)]
pub(crate) struct GdpGatedMx8Views<'a> {
    pub(crate) rec_out: DeviceView<'a>,
    pub(crate) qkvg_bf16: DeviceView<'a>,
    pub(crate) o_norm: DeviceView<'a>,
    pub(crate) dst_fp8: DeviceView<'a>,
    pub(crate) dst_scale_lt: DeviceView<'a>,
}

/// Fused GDP Gated RMSNorm (reading BF16 gate from `qkvg_bf16`) -> MXFP8 E4M3 + 128x4 UE8M0 scales.
pub(crate) fn gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt(
    backend: &dyn Backend,
    rows: u32,
    in_stride: u32,
    gate_off: u32,
    eps: f32,
    views: &GdpGatedMx8Views<'_>,
) -> CoreResult<()> {
    let sf_rows = rows.div_ceil(128) * 128;
    let args = GdpGatedMx8Args {
        rows,
        sf_rows,
        in_stride,
        gate_off,
        eps,
    };
    backend.run(
        KernelRef::new(
            MODULE,
            "kernel_nemochonk_gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt",
        ),
        &LaunchArgs::new(
            Extent3::new(24, sf_rows, 1),
            Extent3::linear(64),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.rec_out),
                KernelArg::Buffer(views.qkvg_bf16),
                KernelArg::Buffer(views.o_norm),
                KernelArg::Buffer(views.dst_fp8),
                KernelArg::Buffer(views.dst_scale_lt),
            ],
        ),
    )
}

/// Buffer views for [`gdp_wy_chunk16_fused_conv_bf16`].
#[derive(Debug)]
pub(crate) struct GdpWyFusedConvViews<'a> {
    pub(crate) qkvg_bf16: DeviceView<'a>,
    pub(crate) q_conv1d: DeviceView<'a>,
    pub(crate) k_conv1d: DeviceView<'a>,
    pub(crate) v_conv1d: DeviceView<'a>,
    pub(crate) q_state: DeviceView<'a>,
    pub(crate) k_state: DeviceView<'a>,
    pub(crate) v_state: DeviceView<'a>,
    pub(crate) decay_beta: DeviceView<'a>,
    pub(crate) a_log: DeviceView<'a>,
    pub(crate) dt_bias: DeviceView<'a>,
    pub(crate) d_w: DeviceView<'a>,
    pub(crate) d_k_end_t: DeviceView<'a>,
    pub(crate) d_u_bar_t: DeviceView<'a>,
    pub(crate) d_q_dec: DeviceView<'a>,
    pub(crate) d_m_attn: DeviceView<'a>,
    pub(crate) d_g_end: DeviceView<'a>,
    pub(crate) state: DeviceView<'a>,
    pub(crate) out: DeviceView<'a>,
}

/// L2-resident macro-chunked Fused Conv1d+SiLU + Chunk-16 TF32 WY GDP prefill from BF16 `qkvg_bf16`.
pub(crate) fn gdp_wy_chunk16_fused_conv_bf16(
    backend: &dyn Backend,
    args: GdpWyArgs,
    views: &GdpWyFusedConvViews<'_>,
) -> CoreResult<()> {
    let total_rows = args.rows;
    if total_rows == 0 {
        return Ok(());
    }
    let macro_rows = gdp_wy_macro_chunks() * 16;
    let mut t_off = 0u32;
    while t_off < total_rows {
        let t_macro = (total_rows - t_off).min(macro_rows);
        let n_chunks = t_macro.div_ceil(16);
        let sub_args = GdpWyArgs {
            rows: t_macro,
            num_chunks: n_chunks,
            eps: args.eps,
            q_scale: args.q_scale,
            t_off: args.t_off + t_off,
            _pad: 0,
        };
        backend.run(
            KernelRef::new(
                MODULE,
                "kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_bf16",
            ),
            &LaunchArgs::new(
                Extent3::new(n_chunks, 24, 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.qkvg_bf16),
                    KernelArg::Buffer(views.q_conv1d),
                    KernelArg::Buffer(views.k_conv1d),
                    KernelArg::Buffer(views.v_conv1d),
                    KernelArg::Buffer(views.q_state),
                    KernelArg::Buffer(views.k_state),
                    KernelArg::Buffer(views.v_state),
                    KernelArg::Buffer(views.decay_beta),
                    KernelArg::Buffer(views.a_log),
                    KernelArg::Buffer(views.dt_bias),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                ],
            ),
        )?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_wy_scan_chunk16_8w"),
            &LaunchArgs::new(
                Extent3::new(24, 4, 1),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                    KernelArg::Buffer(views.state),
                    KernelArg::Buffer(views.out),
                ],
            ),
        )?;
        t_off += t_macro;
    }
    // Update persistent conv1d states ONCE after all macro-chunks have finished reading them.
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_qkv_state_update_bf16"),
        &LaunchArgs::new(
            Extent3::linear(16896u32.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.qkvg_bf16),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
            ],
        ),
    )
}

/// Upgraded FP16 TC + `cp.async.cg.L2::256B` + `exp2f` sparse/dense FP8 MQA prefill attention.
pub(crate) fn mqa_fp8_attn_tc_prefill_v2(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    topk_indices: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_tc_prefill_v2"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(128),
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

/// Single-pass register-cached dual wide readout + RMSNorm (`num_streams == 3`, `hidden == 3072`).
#[expect(clippy::too_many_arguments, reason = "dual wide readout buffers")]
pub(crate) fn wide_read_dual_rmsnorm_bf16(
    backend: &dyn Backend,
    args: WideReadArgs,
    streams: DeviceView<'_>,
    read_logit_a: DeviceView<'_>,
    norm_w_a: DeviceView<'_>,
    out_a: DeviceView<'_>,
    read_logit_b: DeviceView<'_>,
    norm_w_b: DeviceView<'_>,
    out_b: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_wide_read_dual_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(streams),
                KernelArg::Buffer(read_logit_a),
                KernelArg::Buffer(norm_w_a),
                KernelArg::Buffer(out_a),
                KernelArg::Buffer(read_logit_b),
                KernelArg::Buffer(norm_w_b),
                KernelArg::Buffer(out_b),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_wide_write_and_read_rmsnorm_bf16`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WideWrRdArgs {
    pub(crate) rows: u32,
    pub(crate) hidden: u32,
    pub(crate) max_forget: f32,
    pub(crate) eps: f32,
}

/// Single-pass register-cached wide write + next wide readout + RMSNorm (`num_streams == 3`, `hidden == 3072`).
#[expect(
    clippy::too_many_arguments,
    reason = "fused wide write and next readout buffers"
)]
pub(crate) fn wide_write_and_read_rmsnorm_bf16(
    backend: &dyn Backend,
    args: WideWrRdArgs,
    streams: DeviceView<'_>,
    update: DeviceView<'_>,
    write_logit: DeviceView<'_>,
    retention_logit: DeviceView<'_>,
    next_read_logit: DeviceView<'_>,
    next_norm_w: DeviceView<'_>,
    next_out: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_wide_write_and_read_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(streams),
                KernelArg::Buffer(update),
                KernelArg::Buffer(write_logit),
                KernelArg::Buffer(retention_logit),
                KernelArg::Buffer(next_read_logit),
                KernelArg::Buffer(next_norm_w),
                KernelArg::Buffer(next_out),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_wide_write_and_dual_read_rmsnorm_bf16`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WideWrDualRdArgs {
    pub(crate) rows: u32,
    pub(crate) hidden: u32,
    pub(crate) has_extra: u32,
    pub(crate) has_b: u32,
    pub(crate) max_forget: f32,
    pub(crate) eps: f32,
}
const _: () = assert!(size_of::<WideWrDualRdArgs>() == 24);

/// Buffer views for cross-layer fused wide write (+ optional extra_update) + next single/dual readout.
#[derive(Debug)]
pub(crate) struct WideWrDualRdViews<'a> {
    pub(crate) streams: DeviceView<'a>,
    pub(crate) update: DeviceView<'a>,
    pub(crate) extra_update: Option<DeviceView<'a>>,
    pub(crate) write_logit: DeviceView<'a>,
    pub(crate) retention_logit: DeviceView<'a>,
    pub(crate) next_read_logit_a: DeviceView<'a>,
    pub(crate) next_norm_w_a: DeviceView<'a>,
    pub(crate) next_out_a: DeviceView<'a>,
    pub(crate) next_read_logit_b: Option<DeviceView<'a>>,
    pub(crate) next_norm_w_b: Option<DeviceView<'a>>,
    pub(crate) next_out_b: Option<DeviceView<'a>>,
}

/// Single-pass cross-layer wide write (+ optional extra) + next-layer single or dual readout + RMSNorm.
pub(crate) fn wide_write_and_dual_read_rmsnorm_bf16(
    backend: &dyn Backend,
    args: WideWrDualRdArgs,
    views: &WideWrDualRdViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(
            MODULE,
            "kernel_nemochonk_wide_write_and_dual_read_rmsnorm_bf16",
        ),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.streams),
                KernelArg::Buffer(views.update),
                KernelArg::Buffer(views.extra_update.unwrap_or(views.update)),
                KernelArg::Buffer(views.write_logit),
                KernelArg::Buffer(views.retention_logit),
                KernelArg::Buffer(views.next_read_logit_a),
                KernelArg::Buffer(views.next_norm_w_a),
                KernelArg::Buffer(views.next_out_a),
                KernelArg::Buffer(views.next_read_logit_b.unwrap_or(views.next_read_logit_a)),
                KernelArg::Buffer(views.next_norm_w_b.unwrap_or(views.next_norm_w_a)),
                KernelArg::Buffer(views.next_out_b.unwrap_or(views.next_out_a)),
            ],
        ),
    )
}

// ---- Phase 2: L2-Cohorted QMMA MoE v2 & BF16 Deferred Wide-Residual ----

/// Whether BF16 `wide_streams` + deferred mixer write is enabled on prefill
/// (default `true`; opt-out `SHISO_NC_WIDE_DEFER=0`).
pub(crate) fn wide_defer_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_WIDE_DEFER").as_deref() != Ok("0"))
}

/// Arguments for `kernel_nemochonk_moe_pf_bucket_hist`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoePfHistArgs {
    pub(crate) total_slots: u32,
    pub(crate) n_experts: u32,
}

/// Arguments for `kernel_nemochonk_moe_pf_bucket_emit_par`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoePfEmitArgs {
    pub(crate) n_experts: u32,
    pub(crate) bm: u32,
    pub(crate) cohort_rows: u32,
    pub(crate) n_cohorts: u32,
}

/// Arguments for `kernel_nemochonk_moe_pf_scatter`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoePfScatterArgs {
    pub(crate) total_slots: u32,
    pub(crate) top_k: u32,
    pub(crate) n_experts: u32,
    pub(crate) _pad: u32,
}

/// Buffer views for parallel cohort planning + scatter.
#[derive(Debug)]
pub(crate) struct MoePfPlanViews<'a> {
    pub(crate) topk_ids: DeviceView<'a>,
    pub(crate) d_hist: DeviceView<'a>,
    pub(crate) d_cur: DeviceView<'a>,
    pub(crate) d_counts: DeviceView<'a>,
    pub(crate) d_tiles: DeviceView<'a>,
    pub(crate) d_cohort_start: DeviceView<'a>,
    pub(crate) d_cohort_cnt: DeviceView<'a>,
    pub(crate) gather_tok: DeviceView<'a>,
    pub(crate) slot_to_pos: DeviceView<'a>,
}

/// Launch parameters for [`moe_pf_plan_and_scatter`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoePfPlanDesc {
    pub(crate) total_slots: u32,
    pub(crate) top_k: u32,
    pub(crate) n_experts: u32,
    pub(crate) bm: u32,
    pub(crate) cohort_rows: u32,
    pub(crate) n_cohorts: u32,
}

/// Runs the 3-kernel parallel prefill MoE cohort planner (`bucket_hist` -> `bucket_emit_par` -> `scatter`).
pub(crate) fn moe_pf_plan_and_scatter(
    backend: &dyn Backend,
    desc: MoePfPlanDesc,
    views: &MoePfPlanViews<'_>,
) -> CoreResult<()> {
    let hist_args = MoePfHistArgs {
        total_slots: desc.total_slots,
        n_experts: desc.n_experts,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_pf_bucket_hist"),
        &LaunchArgs::new(
            Extent3::linear(48),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&hist_args)),
                KernelArg::Buffer(views.topk_ids),
                KernelArg::Buffer(views.d_hist),
            ],
        ),
    )?;
    let emit_args = MoePfEmitArgs {
        n_experts: desc.n_experts,
        bm: desc.bm,
        cohort_rows: desc.cohort_rows,
        n_cohorts: desc.n_cohorts,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_pf_bucket_emit_par"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&emit_args)),
                KernelArg::Buffer(views.d_hist),
                KernelArg::Buffer(views.d_cur),
                KernelArg::Buffer(views.d_counts),
                KernelArg::Buffer(views.d_tiles),
                KernelArg::Buffer(views.d_cohort_start),
                KernelArg::Buffer(views.d_cohort_cnt),
            ],
        ),
    )?;
    let scatter_args = MoePfScatterArgs {
        total_slots: desc.total_slots,
        top_k: desc.top_k,
        n_experts: desc.n_experts,
        _pad: 0,
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_pf_scatter"),
        &LaunchArgs::new(
            Extent3::linear(desc.total_slots.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&scatter_args)),
                KernelArg::Buffer(views.topk_ids),
                KernelArg::Buffer(views.d_cur),
                KernelArg::Buffer(views.gather_tok),
                KernelArg::Buffer(views.slot_to_pos),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm{64,96}`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoeW1Qmma2x4Args {
    pub(crate) rows: u32,
    pub(crate) top_k: u32,
    pub(crate) in_dim: u32,
    pub(crate) max_out_dim: u32,
    pub(crate) inter_rows_cap: u32,
    pub(crate) cohort_idx: u32,
    pub(crate) use_cohort: u32,
    pub(crate) clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1Qmma2x4Args>() == 32);

/// Buffer views for `moe_mxfp4_w1_qmma_2x4`.
#[derive(Debug)]
pub(crate) struct MoeW1Qmma2x4Views<'a> {
    pub(crate) x_fp8_perm: DeviceView<'a>,
    pub(crate) x_scale: DeviceView<'a>,
    pub(crate) w1_compact: DeviceView<'a>,
    pub(crate) s1_compact: DeviceView<'a>,
    pub(crate) meta: DeviceView<'a>,
    pub(crate) gather_tok: DeviceView<'a>,
    pub(crate) tiles: DeviceView<'a>,
    pub(crate) d_counts: DeviceView<'a>,
    pub(crate) d_cohort_start: DeviceView<'a>,
    pub(crate) d_cohort_cnt: DeviceView<'a>,
    pub(crate) act_fp8: DeviceView<'a>,
    pub(crate) act_scale: DeviceView<'a>,
    pub(crate) tile_col_mask: DeviceView<'a>,
}

/// Launches 2x4 warp-layout QMMA.SF W1 (`TRANS_SC`, L2-cohorted).
pub(crate) fn moe_mxfp4_w1_qmma_2x4(
    backend: &dyn Backend,
    args: MoeW1Qmma2x4Args,
    max_live: u32,
    grid_y: u32,
    use_bm96: bool,
    views: &MoeW1Qmma2x4Views<'_>,
) -> CoreResult<()> {
    let kernel = if use_bm96 {
        "kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm96"
    } else {
        "kernel_nemochonk_moe_mxfp4_w1_qmma_2x4_bm64"
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(max_live.div_ceil(128).max(1), grid_y.max(1), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x_fp8_perm),
                KernelArg::Buffer(views.x_scale),
                KernelArg::Buffer(views.w1_compact),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.gather_tok),
                KernelArg::Buffer(views.tiles),
                KernelArg::Buffer(views.d_counts),
                KernelArg::Buffer(views.d_cohort_start),
                KernelArg::Buffer(views.d_cohort_cnt),
                KernelArg::Buffer(views.act_fp8),
                KernelArg::Buffer(views.act_scale),
                KernelArg::Buffer(views.tile_col_mask),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm{64,96}`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoeW2QmmaBn128Args {
    pub(crate) rows: u32,
    pub(crate) top_k: u32,
    pub(crate) max_in_dim: u32,
    pub(crate) out_dim: u32,
    pub(crate) orig_k_blocks: u32,
    pub(crate) inter_rows_cap: u32,
    pub(crate) cohort_idx: u32,
    pub(crate) use_cohort: u32,
}
const _: () = assert!(size_of::<MoeW2QmmaBn128Args>() == 32);

/// Buffer views for `moe_mxfp4_w2_qmma_bn128`.
#[derive(Debug)]
pub(crate) struct MoeW2QmmaBn128Views<'a> {
    pub(crate) act_fp8: DeviceView<'a>,
    pub(crate) act_scale: DeviceView<'a>,
    pub(crate) tile_col_mask: DeviceView<'a>,
    pub(crate) w2_col: DeviceView<'a>,
    pub(crate) s2_blk: DeviceView<'a>,
    pub(crate) live_blk_idx: DeviceView<'a>,
    pub(crate) meta: DeviceView<'a>,
    pub(crate) tiles: DeviceView<'a>,
    pub(crate) d_counts: DeviceView<'a>,
    pub(crate) d_cohort_start: DeviceView<'a>,
    pub(crate) d_cohort_cnt: DeviceView<'a>,
    pub(crate) o_grouped_bf16: DeviceView<'a>,
}

/// Launches BN=128 QMMA.SF W2 (`TRANS_SC`, `is_all_bk_live` fast path, BF16 `o_grouped`).
pub(crate) fn moe_mxfp4_w2_qmma_bn128(
    backend: &dyn Backend,
    args: MoeW2QmmaBn128Args,
    grid_y: u32,
    use_bm96: bool,
    views: &MoeW2QmmaBn128Views<'_>,
) -> CoreResult<()> {
    let kernel = if use_bm96 {
        "kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm96"
    } else {
        "kernel_nemochonk_moe_mxfp4_w2_qmma_bn128_bm64"
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::new(args.out_dim.div_ceil(128).max(1), grid_y.max(1), 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.act_fp8),
                KernelArg::Buffer(views.act_scale),
                KernelArg::Buffer(views.tile_col_mask),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.live_blk_idx),
                KernelArg::Buffer(views.meta),
                KernelArg::Buffer(views.tiles),
                KernelArg::Buffer(views.d_counts),
                KernelArg::Buffer(views.d_cohort_start),
                KernelArg::Buffer(views.d_cohort_cnt),
                KernelArg::Buffer(views.o_grouped_bf16),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_moe_combine_grouped_bf16_vec8`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MoeCombineBf16Args {
    pub(crate) rows: u32,
    pub(crate) top_k: u32,
    pub(crate) dim: u32,
    pub(crate) _pad: u32,
}

/// Vectorized 8-BF16 top-k weighted reduction from contiguous `o_grouped_bf16` -> FP32 `out_latent`.
pub(crate) fn moe_combine_grouped_bf16_vec8(
    backend: &dyn Backend,
    args: MoeCombineBf16Args,
    o_grouped_bf16: DeviceView<'_>,
    slot_to_pos: DeviceView<'_>,
    topk_weights: DeviceView<'_>,
    out_latent: DeviceView<'_>,
) -> CoreResult<()> {
    let cols8 = (args.dim / 8).max(1);
    let toks_per_blk = (256 / cols8).clamp(1, 2);
    let block_x = cols8 * toks_per_blk;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_combine_grouped_bf16_vec8"),
        &LaunchArgs::new(
            Extent3::linear(args.rows.div_ceil(toks_per_blk)),
            Extent3::linear(block_x),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(o_grouped_bf16),
                KernelArg::Buffer(slot_to_pos),
                KernelArg::Buffer(topk_weights),
                KernelArg::Buffer(out_latent),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_embed_wide_bf16streams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct EmbedWideBf16StreamsArgs {
    pub(crate) rows: u32,
    pub(crate) hidden: u32,
    pub(crate) num_streams: u32,
    pub(crate) write_embeds_f32: u32,
}

/// Embeds tokens into BF16 wide streams (and optionally FP32 `embeds_f32`).
pub(crate) fn embed_wide_bf16streams(
    backend: &dyn Backend,
    args: EmbedWideBf16StreamsArgs,
    tokens: DeviceView<'_>,
    tok_embeddings: DeviceView<'_>,
    streams_bf16: DeviceView<'_>,
    embeds_f32: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_embed_wide_bf16streams"),
        &LaunchArgs::new(
            Extent3::linear(args.rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(tokens),
                KernelArg::Buffer(tok_embeddings),
                KernelArg::Buffer(streams_bf16),
                KernelArg::Buffer(embeds_f32),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_wide_read_rmsnorm_bf16streams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WideReadBf16StreamsArgs {
    pub(crate) rows: u32,
    pub(crate) sf_rows: u32,
    pub(crate) hidden: u32,
    pub(crate) has_b: u32,
    pub(crate) emit_mxfp8: u32,
    pub(crate) write_a_f32: u32,
    pub(crate) eps: f32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<WideReadBf16StreamsArgs>() == 32);

/// Buffer views for `wide_read_rmsnorm_bf16streams`.
#[derive(Debug)]
pub(crate) struct WideReadBf16StreamsViews<'a> {
    pub(crate) streams_bf16: DeviceView<'a>,
    pub(crate) read_logit_a: DeviceView<'a>,
    pub(crate) norm_w_a: DeviceView<'a>,
    pub(crate) out_a_f32: DeviceView<'a>,
    pub(crate) out_a_fp8: DeviceView<'a>,
    pub(crate) out_a_scale_lt: DeviceView<'a>,
    pub(crate) read_logit_b: Option<DeviceView<'a>>,
    pub(crate) norm_w_b: Option<DeviceView<'a>>,
    pub(crate) out_b_f32: Option<DeviceView<'a>>,
}

/// Reads BF16 `streams`, computing RMSNorm `a` (FP32 and/or MXFP8-LT) and optional `b`.
pub(crate) fn wide_read_rmsnorm_bf16streams(
    backend: &dyn Backend,
    args: WideReadBf16StreamsArgs,
    views: &WideReadBf16StreamsViews<'_>,
) -> CoreResult<()> {
    let grid = if args.emit_mxfp8 != 0 {
        args.sf_rows
    } else {
        args.rows
    };
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_wide_read_rmsnorm_bf16streams"),
        &LaunchArgs::new(
            Extent3::linear(grid),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.streams_bf16),
                KernelArg::Buffer(views.read_logit_a),
                KernelArg::Buffer(views.norm_w_a),
                KernelArg::Buffer(views.out_a_f32),
                KernelArg::Buffer(views.out_a_fp8),
                KernelArg::Buffer(views.out_a_scale_lt),
                KernelArg::Buffer(views.read_logit_b.unwrap_or(views.read_logit_a)),
                KernelArg::Buffer(views.norm_w_b.unwrap_or(views.norm_w_a)),
                KernelArg::Buffer(views.out_b_f32.unwrap_or(views.out_a_f32)),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_wide_defer_read_rmsnorm_mxfp8_lt_bf16streams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WideDeferRdBf16StreamsArgs {
    pub(crate) rows: u32,
    pub(crate) sf_rows: u32,
    pub(crate) hidden: u32,
    pub(crate) write_f32: u32,
    pub(crate) max_forget: f32,
    pub(crate) eps: f32,
}
const _: () = assert!(size_of::<WideDeferRdBf16StreamsArgs>() == 24);

/// Buffer views for `wide_defer_read_rmsnorm_mxfp8_lt_bf16streams`.
#[derive(Debug)]
pub(crate) struct WideDeferRdBf16StreamsViews<'a> {
    pub(crate) streams_bf16: DeviceView<'a>,
    pub(crate) mixer_update: DeviceView<'a>,
    pub(crate) write_logit: DeviceView<'a>,
    pub(crate) retention_logit: DeviceView<'a>,
    pub(crate) next_read_logit: DeviceView<'a>,
    pub(crate) next_norm_w: DeviceView<'a>,
    pub(crate) next_out_f32: DeviceView<'a>,
    pub(crate) next_out_fp8: DeviceView<'a>,
    pub(crate) next_out_scale_lt: DeviceView<'a>,
}

/// Deferred mixer update (registers only, no write to `streams_bf16`) + FFN RMSNorm -> MXFP8-LT.
pub(crate) fn wide_defer_read_rmsnorm_mxfp8_lt_bf16streams(
    backend: &dyn Backend,
    args: WideDeferRdBf16StreamsArgs,
    views: &WideDeferRdBf16StreamsViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(
            MODULE,
            "kernel_nemochonk_wide_defer_read_rmsnorm_mxfp8_lt_bf16streams",
        ),
        &LaunchArgs::new(
            Extent3::linear(args.sf_rows),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.streams_bf16),
                KernelArg::Buffer(views.mixer_update),
                KernelArg::Buffer(views.write_logit),
                KernelArg::Buffer(views.retention_logit),
                KernelArg::Buffer(views.next_read_logit),
                KernelArg::Buffer(views.next_norm_w),
                KernelArg::Buffer(views.next_out_f32),
                KernelArg::Buffer(views.next_out_fp8),
                KernelArg::Buffer(views.next_out_scale_lt),
            ],
        ),
    )
}

/// Arguments for `kernel_nemochonk_wide_write_deferred_dual_read_bf16streams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct WideWrDeferredBf16StreamsArgs {
    pub(crate) rows: u32,
    pub(crate) sf_rows: u32,
    pub(crate) hidden: u32,
    pub(crate) has_deferred_mixer: u32,
    pub(crate) has_extra: u32,
    pub(crate) has_a: u32,
    pub(crate) has_b: u32,
    pub(crate) emit_mxfp8: u32,
    pub(crate) max_forget: f32,
    pub(crate) eps: f32,
}
const _: () = assert!(size_of::<WideWrDeferredBf16StreamsArgs>() == 40);

/// Buffer views for `wide_write_deferred_dual_read_bf16streams`.
#[derive(Debug)]
pub(crate) struct WideWrDeferredBf16StreamsViews<'a> {
    pub(crate) streams_bf16: DeviceView<'a>,
    pub(crate) mix_update: DeviceView<'a>,
    pub(crate) mix_write_logit: DeviceView<'a>,
    pub(crate) mix_ret_logit: DeviceView<'a>,
    pub(crate) ffn_update: DeviceView<'a>,
    pub(crate) ffn_extra: Option<DeviceView<'a>>,
    pub(crate) ffn_write_logit: DeviceView<'a>,
    pub(crate) ffn_ret_logit: DeviceView<'a>,
    pub(crate) next_read_logit_a: Option<DeviceView<'a>>,
    pub(crate) next_norm_w_a: Option<DeviceView<'a>>,
    pub(crate) next_out_a_f32: DeviceView<'a>,
    pub(crate) next_out_a_fp8: DeviceView<'a>,
    pub(crate) next_out_a_scale_lt: DeviceView<'a>,
    pub(crate) next_read_logit_b: Option<DeviceView<'a>>,
    pub(crate) next_norm_w_b: Option<DeviceView<'a>>,
    pub(crate) next_out_b_f32: Option<DeviceView<'a>>,
}

/// Applies optional deferred mixer + FFN (or mixer-only) update to BF16 `streams` in one pass
/// and prefetches next block's `normed` (+ optional MXFP8-LT) and optional `shortcut_normed`.
pub(crate) fn wide_write_deferred_dual_read_bf16streams(
    backend: &dyn Backend,
    args: WideWrDeferredBf16StreamsArgs,
    views: &WideWrDeferredBf16StreamsViews<'_>,
) -> CoreResult<()> {
    let grid = if args.emit_mxfp8 != 0 && args.has_a != 0 {
        args.sf_rows
    } else {
        args.rows
    };
    backend.run(
        KernelRef::new(
            MODULE,
            "kernel_nemochonk_wide_write_deferred_dual_read_bf16streams",
        ),
        &LaunchArgs::new(
            Extent3::linear(grid),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.streams_bf16),
                KernelArg::Buffer(views.mix_update),
                KernelArg::Buffer(views.mix_write_logit),
                KernelArg::Buffer(views.mix_ret_logit),
                KernelArg::Buffer(views.ffn_update),
                KernelArg::Buffer(views.ffn_extra.unwrap_or(views.ffn_update)),
                KernelArg::Buffer(views.ffn_write_logit),
                KernelArg::Buffer(views.ffn_ret_logit),
                KernelArg::Buffer(views.next_read_logit_a.unwrap_or(views.ffn_write_logit)),
                KernelArg::Buffer(views.next_norm_w_a.unwrap_or(views.ffn_write_logit)),
                KernelArg::Buffer(views.next_out_a_f32),
                KernelArg::Buffer(views.next_out_a_fp8),
                KernelArg::Buffer(views.next_out_a_scale_lt),
                KernelArg::Buffer(views.next_read_logit_b.unwrap_or(views.ffn_write_logit)),
                KernelArg::Buffer(views.next_norm_w_b.unwrap_or(views.ffn_write_logit)),
                KernelArg::Buffer(views.next_out_b_f32.unwrap_or(views.next_out_a_f32)),
            ],
        ),
    )
}

/// Dense causal BQ=4 Flash-MQA prefill (`49,664 B` dynamic SMEM, 4 warps sharing 1 KV tile).
pub(crate) fn mqa_fp8_attn_dense_bq4(
    backend: &dyn Backend,
    args: MqaAttnArgs,
    q: DeviceView<'_>,
    kv_cache: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    const BQ4_SMEM_BYTES: u32 = 49_664;
    if args.rows == 0 {
        return Ok(());
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_dense_bq4"),
        &LaunchArgs {
            grid: Extent3::linear(args.rows.div_ceil(4)),
            block: Extent3::linear(128),
            smem_bytes: BQ4_SMEM_BYTES,
            args: &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(q),
                KernelArg::Buffer(kv_cache),
                KernelArg::Buffer(out),
            ],
        },
    )
}

/// L2-resident macro-chunked 8-warp hoisted Conv1d + WY prep v2 + 512T 2-V-tile pipelined WY scan.
pub(crate) fn gdp_wy_chunk16_fused_conv_v2(
    backend: &dyn Backend,
    args: GdpWyArgs,
    views: &GdpWyFusedConvViews<'_>,
) -> CoreResult<()> {
    const SCAN_PIPE_SMEM_BYTES: u32 = 89_856;
    let total_rows = args.rows;
    if total_rows == 0 {
        return Ok(());
    }
    let macro_rows = gdp_wy_macro_chunks() * 16;
    let mut t_off = 0u32;
    while t_off < total_rows {
        let t_macro = (total_rows - t_off).min(macro_rows);
        let n_chunks = t_macro.div_ceil(16);
        let sub_args = GdpWyArgs {
            rows: t_macro,
            num_chunks: n_chunks,
            eps: args.eps,
            q_scale: args.q_scale,
            t_off: args.t_off + t_off,
            _pad: 0,
        };
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_wy_prep_chunk16_fused_conv_v2"),
            &LaunchArgs::new(
                Extent3::new(n_chunks, 24, 1),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.qkvg_bf16),
                    KernelArg::Buffer(views.q_conv1d),
                    KernelArg::Buffer(views.k_conv1d),
                    KernelArg::Buffer(views.v_conv1d),
                    KernelArg::Buffer(views.q_state),
                    KernelArg::Buffer(views.k_state),
                    KernelArg::Buffer(views.v_state),
                    KernelArg::Buffer(views.decay_beta),
                    KernelArg::Buffer(views.a_log),
                    KernelArg::Buffer(views.dt_bias),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                ],
            ),
        )?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_wy_scan_chunk16_512t_2vt_pipe"),
            &LaunchArgs {
                grid: Extent3::new(24, 2, 1),
                block: Extent3::linear(512),
                smem_bytes: SCAN_PIPE_SMEM_BYTES,
                args: &[
                    KernelArg::Bytes(bytes_of(&sub_args)),
                    KernelArg::Buffer(views.d_w),
                    KernelArg::Buffer(views.d_k_end_t),
                    KernelArg::Buffer(views.d_u_bar_t),
                    KernelArg::Buffer(views.d_q_dec),
                    KernelArg::Buffer(views.d_m_attn),
                    KernelArg::Buffer(views.d_g_end),
                    KernelArg::Buffer(views.state),
                    KernelArg::Buffer(views.out),
                ],
            },
        )?;
        t_off += t_macro;
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_qkv_state_update_bf16"),
        &LaunchArgs::new(
            Extent3::linear(16896u32.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.qkvg_bf16),
                KernelArg::Buffer(views.q_state),
                KernelArg::Buffer(views.k_state),
                KernelArg::Buffer(views.v_state),
            ],
        ),
    )
}

/// Macro-chunk row cap for persistent-Q FP8 TC DSA prefill.
pub(crate) const DSA_PF_MACRO_ROWS: u32 = 512;
/// Compact candidate cap per query row for DSA prefill (`12,288` pairs = `48 MiB` for 512 rows).
pub(crate) const DSA_PF_CAND_CAP: u32 = 12_288;
/// Dynamic shared memory bytes for `BQ=64xBK=64` FP8 TC DSA prefill scorers.
const DSA_PF_PERSIST_SMEM_BYTES: u32 = 49_664;
/// Maximum repair rows handled via the fast parallel score buffer.
const DSA_PF_REPAIR_FAST_MAX: u32 = 8;

/// ABI argument struct for `kernel_nemochonk_dsa_pf_*`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct DsaPfArgs {
    pub(crate) rows: u32,
    pub(crate) start_pos: u32,
    pub(crate) topk: u32,
    pub(crate) stride: u32,
    pub(crate) k_parts: u32,
    pub(crate) s_total: u32,
    pub(crate) skip_pilot: u32,
    pub(crate) _pad: u32,
}
const _: () = assert!(size_of::<DsaPfArgs>() == 32);

/// Buffer views for [`dsa_prefill_score_topk_v2`].
#[derive(Debug)]
pub(crate) struct DsaPfViews<'a> {
    pub(crate) q_fp8: DeviceView<'a>,
    pub(crate) weights: DeviceView<'a>,
    pub(crate) idx_k_cache: DeviceView<'a>,
    pub(crate) score_scratch: DeviceView<'a>,
    pub(crate) cand_buf: DeviceView<'a>,
    pub(crate) eq_keys: DeviceView<'a>,
    pub(crate) meta_buf: DeviceView<'a>,
    pub(crate) topk_out: DeviceView<'a>,
}

/// Persistent-Q native FP8 TC DSA prefill scorer + 512T register-resident 3-pass radix
/// (`<= 12,288`) or 0.625% pilot + 4-lane compaction + certified top-k + zero-sync repair (`> 12,288`).
#[expect(
    clippy::too_many_lines,
    reason = "multi-stage dense/pilot/certify/repair DSA prefill dispatch"
)]
pub(crate) fn dsa_prefill_score_topk_v2(
    backend: &dyn Backend,
    rows: u32,
    pos0: u32,
    topk: u32,
    views: &DsaPfViews<'_>,
) -> CoreResult<()> {
    if rows == 0 {
        return Ok(());
    }
    let dense_k = KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_dense_score");
    let target_ctas = backend
        .as_coop()
        .and_then(|c| {
            c.max_co_resident_blocks(dense_k, Extent3::linear(256), DSA_PF_PERSIST_SMEM_BYTES)
                .ok()
        })
        .unwrap_or(96)
        .max(48);
    let sm_est = (target_ctas / 2).max(16);
    let score_cap_floats = views.score_scratch.len() / 4;

    // Slices inside packed `meta_buf` (8,448 B total).
    let d_tau = views.meta_buf.slice(0, 2048)?;
    let d_gt_cnt = views.meta_buf.slice(2048, 2048)?;
    let d_eq_cnt = views.meta_buf.slice(4096, 2048)?;
    let d_repair_ids = views.meta_buf.slice(6144, 2048)?;
    let d_repair_cnt = views.meta_buf.slice(8192, 256)?;

    let mut done = topk.saturating_sub(pos0);
    while done < rows {
        let tb = (rows - done).min(DSA_PF_MACRO_ROWS);
        let sp = pos0 + done;
        let max_valid = sp + tb;
        let n_qtiles = tb.div_ceil(64);

        let q_sub = views
            .q_fp8
            .slice(u64::from(done) * 4 * 128, u64::from(tb) * 4 * 128)?;
        let w_sub = views
            .weights
            .slice(u64::from(done) * 4 * 4, u64::from(tb) * 4 * 4)?;
        let topk_sub = views.topk_out.slice(
            u64::from(done) * u64::from(topk) * 4,
            u64::from(tb) * u64::from(topk) * 4,
        )?;

        if max_valid <= DSA_PF_CAND_CAP {
            let dense_stride = (max_valid + 31) & !31;
            let total_k_tiles = max_valid.div_ceil(64);
            let k_parts = target_ctas.div_ceil(n_qtiles).min(total_k_tiles).max(1);
            let d_args = DsaPfArgs {
                rows: tb,
                start_pos: sp,
                topk,
                stride: dense_stride,
                k_parts,
                s_total: 0,
                skip_pilot: 0,
                _pad: 0,
            };
            backend.run(
                dense_k,
                &LaunchArgs {
                    grid: Extent3::new(n_qtiles, k_parts, 1),
                    block: Extent3::linear(256),
                    smem_bytes: DSA_PF_PERSIST_SMEM_BYTES,
                    args: &[
                        KernelArg::Bytes(bytes_of(&d_args)),
                        KernelArg::Buffer(q_sub),
                        KernelArg::Buffer(w_sub),
                        KernelArg::Buffer(views.idx_k_cache),
                        KernelArg::Buffer(views.cand_buf),
                    ],
                },
            )?;
            let radix_name = if max_valid <= 4096 {
                "kernel_nemochonk_dsa_pf_dense_radix_512_8"
            } else if max_valid <= 8192 {
                "kernel_nemochonk_dsa_pf_dense_radix_512_16"
            } else {
                "kernel_nemochonk_dsa_pf_dense_radix_512_24"
            };
            backend.run(
                KernelRef::new(MODULE, radix_name),
                &LaunchArgs::new(
                    Extent3::linear(tb),
                    Extent3::linear(512),
                    &[
                        KernelArg::Bytes(bytes_of(&d_args)),
                        KernelArg::Buffer(views.cand_buf),
                        KernelArg::Buffer(topk_sub),
                    ],
                ),
            )?;
            done += tb;
            continue;
        }

        // Stage A: 0.625% uniform individual-key pilot + rank-r threshold tau[q].
        let max_pilot_per_row =
            u32::try_from(score_cap_floats / u64::from(tb)).unwrap_or(u32::MAX) & !63u32;
        let mut s_total = (max_valid / 160).max(256).div_ceil(64) * 64;
        s_total = s_total
            .min(max_pilot_per_row)
            .min((sp + 1) & !63u32)
            .max(256);
        let pilot_stride = s_total;
        let s_tiles = s_total.div_ceil(64);
        let s_parts = target_ctas.div_ceil(n_qtiles).min(s_tiles).max(1);
        let tiles_per_part = s_tiles.div_ceil(s_parts);
        let actual_parts = s_tiles.div_ceil(tiles_per_part);
        let p_args = DsaPfArgs {
            rows: tb,
            start_pos: sp,
            topk,
            stride: pilot_stride,
            k_parts: tiles_per_part,
            s_total,
            skip_pilot: 0,
            _pad: 0,
        };
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_pilot_score"),
            &LaunchArgs {
                grid: Extent3::new(n_qtiles, actual_parts, 1),
                block: Extent3::linear(256),
                smem_bytes: DSA_PF_PERSIST_SMEM_BYTES,
                args: &[
                    KernelArg::Bytes(bytes_of(&p_args)),
                    KernelArg::Buffer(q_sub),
                    KernelArg::Buffer(w_sub),
                    KernelArg::Buffer(views.idx_k_cache),
                    KernelArg::Buffer(views.score_scratch),
                ],
            },
        )?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_pilot_thresh"),
            &LaunchArgs::new(
                Extent3::linear(tb),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&p_args)),
                    KernelArg::Buffer(views.score_scratch),
                    KernelArg::Buffer(d_tau),
                    KernelArg::Buffer(d_gt_cnt),
                    KernelArg::Buffer(d_eq_cnt),
                    KernelArg::Buffer(d_repair_cnt),
                ],
            ),
        )?;

        // Stage B: Persistent-Q FP8 TC scorer + 4-lane subgroup compaction.
        let total_k_tiles = max_valid.div_ceil(64);
        let k_parts = target_ctas.div_ceil(n_qtiles).min(total_k_tiles).max(1);
        let b_args = DsaPfArgs {
            rows: tb,
            start_pos: sp,
            topk,
            stride: 0,
            k_parts,
            s_total: 0,
            skip_pilot: 0,
            _pad: 0,
        };
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_persist_compact"),
            &LaunchArgs {
                grid: Extent3::new(n_qtiles, k_parts, 1),
                block: Extent3::linear(256),
                smem_bytes: DSA_PF_PERSIST_SMEM_BYTES,
                args: &[
                    KernelArg::Bytes(bytes_of(&b_args)),
                    KernelArg::Buffer(q_sub),
                    KernelArg::Buffer(w_sub),
                    KernelArg::Buffer(views.idx_k_cache),
                    KernelArg::Buffer(d_tau),
                    KernelArg::Buffer(views.cand_buf),
                    KernelArg::Buffer(views.eq_keys),
                    KernelArg::Buffer(d_gt_cnt),
                    KernelArg::Buffer(d_eq_cnt),
                ],
            },
        )?;

        // Stage C: 512T register-resident certified Top-K + zero-sync exact repair.
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_certify_reg_512"),
            &LaunchArgs::new(
                Extent3::linear(tb),
                Extent3::linear(512),
                &[
                    KernelArg::Bytes(bytes_of(&b_args)),
                    KernelArg::Buffer(views.cand_buf),
                    KernelArg::Buffer(views.eq_keys),
                    KernelArg::Buffer(d_gt_cnt),
                    KernelArg::Buffer(d_eq_cnt),
                    KernelArg::Buffer(topk_sub),
                    KernelArg::Buffer(d_repair_ids),
                    KernelArg::Buffer(d_repair_cnt),
                ],
            ),
        )?;

        let repair_stride = max_valid.div_ceil(16) * 16;
        let fast_limit = u32::try_from(score_cap_floats / u64::from(repair_stride.max(1)))
            .unwrap_or(DSA_PF_REPAIR_FAST_MAX)
            .min(DSA_PF_REPAIR_FAST_MAX)
            .min(tb);
        let r_args = DsaPfArgs {
            rows: tb,
            start_pos: sp,
            topk,
            stride: repair_stride,
            k_parts: 0,
            s_total: fast_limit,
            skip_pilot: 0,
            _pad: 0,
        };
        if fast_limit > 0 {
            backend.run(
                KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_repair_score"),
                &LaunchArgs::new(
                    Extent3::new(sm_est, fast_limit, 1),
                    Extent3::linear(256),
                    &[
                        KernelArg::Bytes(bytes_of(&r_args)),
                        KernelArg::Buffer(q_sub),
                        KernelArg::Buffer(w_sub),
                        KernelArg::Buffer(views.idx_k_cache),
                        KernelArg::Buffer(d_repair_ids),
                        KernelArg::Buffer(d_repair_cnt),
                        KernelArg::Buffer(views.score_scratch),
                    ],
                ),
            )?;
            backend.run(
                KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_repair_select"),
                &LaunchArgs::new(
                    Extent3::linear(fast_limit),
                    Extent3::linear(256),
                    &[
                        KernelArg::Bytes(bytes_of(&r_args)),
                        KernelArg::Buffer(views.score_scratch),
                        KernelArg::Buffer(d_repair_ids),
                        KernelArg::Buffer(d_repair_cnt),
                        KernelArg::Buffer(topk_sub),
                    ],
                ),
            )?;
        }
        if tb > fast_limit {
            backend.run(
                KernelRef::new(MODULE, "kernel_nemochonk_dsa_pf_repair_overflow"),
                &LaunchArgs::new(
                    Extent3::linear(tb - fast_limit),
                    Extent3::linear(256),
                    &[
                        KernelArg::Bytes(bytes_of(&r_args)),
                        KernelArg::Buffer(q_sub),
                        KernelArg::Buffer(w_sub),
                        KernelArg::Buffer(views.idx_k_cache),
                        KernelArg::Buffer(d_repair_ids),
                        KernelArg::Buffer(d_repair_cnt),
                        KernelArg::Buffer(topk_sub),
                    ],
                ),
            )?;
        }

        done += tb;
    }
    Ok(())
}

// ---- Phase 4: Lossless Bf16P12 & Split MoE Decode --------------------------

/// Lossless 12-bit BF16 SoA packed weight (`-25%` DRAM, 0-ULP bit-exact via per-row exception list).
#[derive(Debug)]
pub(crate) struct Bf16P12Weight {
    pub(crate) tiles: shiso_core::DeviceBuffer,
    pub(crate) meta: shiso_core::DeviceBuffer,
}

/// Whether lossless `Bf16P12` packing is enabled (default `true`; opt-out `SHISO_NC_DISABLE_P12=1`).
pub(crate) fn bf16_p12_pack_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_DISABLE_P12").as_deref() != Ok("1"))
}

impl Bf16P12Weight {
    /// Packs BF16 `[out_dim, in_dim]` (`out_dim % 32 == 0`, `in_dim % 128 == 0`, `in_dim <= 4096`)
    /// into lossless `Bf16P12` SoA tiles (`6144 B` per `[32, 128]` tile) and `32 B/row` metadata.
    pub(crate) fn pack(
        backend: &std::sync::Arc<dyn Backend>,
        tag: shiso_core::MemTag,
        w_bf16: DeviceView<'_>,
        in_dim: u32,
        out_dim: u32,
    ) -> CoreResult<Self> {
        let tile_bytes = u64::from(out_dim / 32) * u64::from(in_dim / 128) * 6144;
        let meta_bytes = u64::from(out_dim) * 32;
        let tiles = shiso_core::alloc_tagged(backend, tag, tile_bytes)?;
        let meta = shiso_core::alloc_tagged(backend, tag, meta_bytes)?;
        backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_build_bf16_p12"),
            &LaunchArgs::new(
                Extent3::linear(out_dim.div_ceil(4)),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&out_dim)),
                    KernelArg::Bytes(bytes_of(&in_dim)),
                    KernelArg::Buffer(w_bf16),
                    KernelArg::Buffer(tiles.view()),
                    KernelArg::Buffer(meta.view()),
                ],
            ),
        )?;
        Ok(Self { tiles, meta })
    }
}

/// Views for fused lossless `Bf16P12` `gate + down_proj` projection (`K == 3072`, `rows <= 32`).
#[derive(Debug)]
pub(crate) struct Bf16P12DualViews<'a> {
    pub(crate) x: DeviceView<'a>,
    pub(crate) wg_tiles: DeviceView<'a>,
    pub(crate) wg_meta: DeviceView<'a>,
    pub(crate) wg_fb: DeviceView<'a>,
    pub(crate) yg: DeviceView<'a>,
    pub(crate) wd_tiles: DeviceView<'a>,
    pub(crate) wd_meta: DeviceView<'a>,
    pub(crate) wd_fb: DeviceView<'a>,
    pub(crate) yd: DeviceView<'a>,
}

/// Launches fused `Bf16P12` SoA Tensor-Core dual projection (`gate` + `down_proj`, `K == 3072`).
pub(crate) fn bf16_p12_soa_tc_dual(
    backend: &dyn Backend,
    rows: u32,
    ng: u32,
    nd: u32,
    views: &Bf16P12DualViews<'_>,
) -> CoreResult<()> {
    let kernel = if rows <= 16 {
        "kernel_nemochonk_bf16_p12_soa_tc_dual_b16"
    } else {
        "kernel_nemochonk_bf16_p12_soa_tc_dual_b32"
    };
    let tiles = ng / 32 + nd / 32;
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::linear(tiles),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&rows)),
                KernelArg::Bytes(bytes_of(&ng)),
                KernelArg::Bytes(bytes_of(&nd)),
                KernelArg::Buffer(views.x),
                KernelArg::Buffer(views.wg_tiles),
                KernelArg::Buffer(views.wg_meta),
                KernelArg::Buffer(views.wg_fb),
                KernelArg::Buffer(views.yg),
                KernelArg::Buffer(views.wd_tiles),
                KernelArg::Buffer(views.wd_meta),
                KernelArg::Buffer(views.wd_fb),
                KernelArg::Buffer(views.yd),
            ],
        ),
    )
}

/// Launches `Bf16P12` SoA Tensor-Core projection for `K == 768` (`up_proj [3072, 768]`).
pub(crate) fn bf16_p12_soa_tc_k768(
    backend: &dyn Backend,
    rows: u32,
    out_dim: u32,
    x: DeviceView<'_>,
    w_p12: &Bf16P12Weight,
    w_fb: DeviceView<'_>,
    y: DeviceView<'_>,
) -> CoreResult<()> {
    let kernel = if rows <= 16 {
        "kernel_nemochonk_bf16_p12_soa_tc_k768_b16"
    } else {
        "kernel_nemochonk_bf16_p12_soa_tc_k768_b32"
    };
    backend.run(
        KernelRef::new(MODULE, kernel),
        &LaunchArgs::new(
            Extent3::linear(out_dim / 32),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&rows)),
                KernelArg::Bytes(bytes_of(&out_dim)),
                KernelArg::Buffer(x),
                KernelArg::Buffer(w_p12.tiles.view()),
                KernelArg::Buffer(w_p12.meta.view()),
                KernelArg::Buffer(w_fb),
                KernelArg::Buffer(y),
            ],
        ),
    )
}

/// Arguments for the Phase 4 split MoE decode pipeline (`plan_dedup_tiles`, `w1_n768_2np`, `w2_lean128`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct MoeSplitDecArgs {
    pub(crate) rows: u32,
    pub(crate) top_k: u32,
    pub(crate) n_experts: u32,
    pub(crate) hidden_dim: u32,
    pub(crate) latent_dim: u32,
    pub(crate) split_k: u32,
    pub(crate) max_tiles: u32,
    pub(crate) clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeSplitDecArgs>() == 32);

/// Packs `s1_compact [total_rows, 24]` UE8M0 scales into 2-bit-delta `u64` words (`bit 63 = raw fallback`).
pub(crate) fn moe_pack_w1_sc2(
    backend: &dyn Backend,
    total_rows: u32,
    s1_compact: DeviceView<'_>,
    w1_sc2_u64: DeviceView<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_pack_w1_sc2"),
        &LaunchArgs::new(
            Extent3::linear(total_rows.div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&total_rows)),
                KernelArg::Buffer(s1_compact),
                KernelArg::Buffer(w1_sc2_u64),
            ],
        ),
    )
}

/// Packs `s2_blk [E, num_bk, latent_dim]` UE8M0 scales into 4-bit deltas (`w2_sc4_pk` + `w2_sc4_meta`).
pub(crate) fn moe_pack_w2_sc4(
    backend: &dyn Backend,
    num_experts: u32,
    num_bk: u32,
    latent_dim: u32,
    s2_blk: DeviceView<'_>,
    w2_sc4_pk: DeviceView<'_>,
    w2_sc4_meta: DeviceView<'_>,
) -> CoreResult<()> {
    let num_stripes = latent_dim / 256;
    let total_blks = num_experts * num_stripes * num_bk;
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_pack_w2_sc4"),
        &LaunchArgs::new(
            Extent3::linear(total_blks),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&num_experts)),
                KernelArg::Bytes(bytes_of(&num_bk)),
                KernelArg::Bytes(bytes_of(&latent_dim)),
                KernelArg::Buffer(s2_blk),
                KernelArg::Buffer(w2_sc4_pk),
                KernelArg::Buffer(w2_sc4_meta),
            ],
        ),
    )
}

/// Views for `kernel_nemochonk_moe_plan_dedup_tiles`.
#[derive(Debug)]
pub(crate) struct MoePlanDedupViews<'a> {
    pub(crate) topk_ids: DeviceView<'a>,
    pub(crate) topk_weights: DeviceView<'a>,
    pub(crate) d_num_uniq: DeviceView<'a>,
    pub(crate) uniq_ids: DeviceView<'a>,
    pub(crate) uniq_offs: DeviceView<'a>,
    pub(crate) uniq_cnts: DeviceView<'a>,
    pub(crate) d_num_tiles: DeviceView<'a>,
    pub(crate) tile_ids: DeviceView<'a>,
    pub(crate) tile_offs: DeviceView<'a>,
    pub(crate) tile_cnts: DeviceView<'a>,
    pub(crate) gather_tok: DeviceView<'a>,
    pub(crate) gather_wt: DeviceView<'a>,
    pub(crate) out_accum_f32: DeviceView<'a>,
}

/// Single-CTA 512-thread parallel dedup planner emitting unique expert runs, 4-token W2 tiles, and zeroing `out_accum_f32`.
pub(crate) fn moe_plan_dedup_tiles(
    backend: &dyn Backend,
    args: MoeSplitDecArgs,
    views: &MoePlanDedupViews<'_>,
) -> CoreResult<()> {
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_plan_dedup_tiles"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(512),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.topk_ids),
                KernelArg::Buffer(views.topk_weights),
                KernelArg::Buffer(views.d_num_uniq),
                KernelArg::Buffer(views.uniq_ids),
                KernelArg::Buffer(views.uniq_offs),
                KernelArg::Buffer(views.uniq_cnts),
                KernelArg::Buffer(views.d_num_tiles),
                KernelArg::Buffer(views.tile_ids),
                KernelArg::Buffer(views.tile_offs),
                KernelArg::Buffer(views.tile_cnts),
                KernelArg::Buffer(views.gather_tok),
                KernelArg::Buffer(views.gather_wt),
                KernelArg::Buffer(views.out_accum_f32),
            ],
        ),
    )
}

/// Views for `kernel_nemochonk_moe_w1_n768_2np`.
#[derive(Debug)]
pub(crate) struct MoeW1N768Views<'a> {
    pub(crate) x_latent_f32: DeviceView<'a>,
    pub(crate) d_num_uniq: DeviceView<'a>,
    pub(crate) uniq_ids: DeviceView<'a>,
    pub(crate) uniq_offs: DeviceView<'a>,
    pub(crate) uniq_cnts: DeviceView<'a>,
    pub(crate) gather_tok: DeviceView<'a>,
    pub(crate) w1_data: DeviceView<'a>,
    pub(crate) s1_compact: DeviceView<'a>,
    pub(crate) w1_sc2_u64: DeviceView<'a>,
    pub(crate) inter_out: DeviceView<'a>,
    pub(crate) act_mask_u8: DeviceView<'a>,
}

/// 2-neuron/warp MXFP4 W1 with paired-row FP4 decode, L2 prefetch, and 2-bit-delta scales.
pub(crate) fn moe_w1_n768_2np(
    backend: &dyn Backend,
    args: MoeSplitDecArgs,
    views: &MoeW1N768Views<'_>,
) -> CoreResult<()> {
    let gy = (args.rows * args.top_k).clamp(1, 24);
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_w1_n768_2np"),
        &LaunchArgs::new(
            Extent3::new(args.hidden_dim / 16, gy, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.x_latent_f32),
                KernelArg::Buffer(views.d_num_uniq),
                KernelArg::Buffer(views.uniq_ids),
                KernelArg::Buffer(views.uniq_offs),
                KernelArg::Buffer(views.uniq_cnts),
                KernelArg::Buffer(views.gather_tok),
                KernelArg::Buffer(views.w1_data),
                KernelArg::Buffer(views.s1_compact),
                KernelArg::Buffer(views.w1_sc2_u64),
                KernelArg::Buffer(views.inter_out),
                KernelArg::Buffer(views.act_mask_u8),
            ],
        ),
    )
}

/// Views for `kernel_nemochonk_moe_w2_lean128` / `kernel_nemochonk_moe_w2_lean128_sc4`.
#[derive(Debug)]
pub(crate) struct MoeW2Lean128Views<'a> {
    pub(crate) inter_in: DeviceView<'a>,
    pub(crate) act_mask: DeviceView<'a>,
    pub(crate) d_num_tiles: DeviceView<'a>,
    pub(crate) tile_ids: DeviceView<'a>,
    pub(crate) tile_offs: DeviceView<'a>,
    pub(crate) tile_cnts: DeviceView<'a>,
    pub(crate) gather_tok: DeviceView<'a>,
    pub(crate) gather_wt: DeviceView<'a>,
    pub(crate) w2_col: DeviceView<'a>,
    pub(crate) s2_blk: DeviceView<'a>,
    pub(crate) w2_sc4_pk: Option<DeviceView<'a>>,
    pub(crate) w2_sc4_meta: Option<DeviceView<'a>>,
    pub(crate) out_accum_f32: DeviceView<'a>,
}

/// Lean128 `cp.async.ca.16.L2::128B` sparse dedup MXFP4 W2 directly over `w2_col` + `s2_blk`
/// (uses 4-bit packed `w2_sc4_pk` + `w2_sc4_meta` when supplied).
pub(crate) fn moe_w2_lean128(
    backend: &dyn Backend,
    args: MoeSplitDecArgs,
    views: &MoeW2Lean128Views<'_>,
) -> CoreResult<()> {
    let num_stripes = args.latent_dim / 256;
    if let (Some(pk), Some(meta)) = (views.w2_sc4_pk, views.w2_sc4_meta) {
        return backend.run(
            KernelRef::new(MODULE, "kernel_nemochonk_moe_w2_lean128_sc4"),
            &LaunchArgs::new(
                Extent3::new(num_stripes * args.split_k, args.max_tiles, 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&args)),
                    KernelArg::Buffer(views.inter_in),
                    KernelArg::Buffer(views.act_mask),
                    KernelArg::Buffer(views.d_num_tiles),
                    KernelArg::Buffer(views.tile_ids),
                    KernelArg::Buffer(views.tile_offs),
                    KernelArg::Buffer(views.tile_cnts),
                    KernelArg::Buffer(views.gather_tok),
                    KernelArg::Buffer(views.gather_wt),
                    KernelArg::Buffer(views.w2_col),
                    KernelArg::Buffer(views.s2_blk),
                    KernelArg::Buffer(pk),
                    KernelArg::Buffer(meta),
                    KernelArg::Buffer(views.out_accum_f32),
                ],
            ),
        );
    }
    backend.run(
        KernelRef::new(MODULE, "kernel_nemochonk_moe_w2_lean128"),
        &LaunchArgs::new(
            Extent3::new(num_stripes * args.split_k, args.max_tiles, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&args)),
                KernelArg::Buffer(views.inter_in),
                KernelArg::Buffer(views.act_mask),
                KernelArg::Buffer(views.d_num_tiles),
                KernelArg::Buffer(views.tile_ids),
                KernelArg::Buffer(views.tile_offs),
                KernelArg::Buffer(views.tile_cnts),
                KernelArg::Buffer(views.gather_tok),
                KernelArg::Buffer(views.gather_wt),
                KernelArg::Buffer(views.w2_col),
                KernelArg::Buffer(views.s2_blk),
                KernelArg::Buffer(views.out_accum_f32),
            ],
        ),
    )
}
