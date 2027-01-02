//! Embedded sequential Multi-Token Prediction (MTP) drafter for NemoChonk.
//!
//! Matches the checkpoint's single-layer (`mtp_layers.0`) sequential drafter:
//! - Megatron-style input fusion: `mtp_linear(cat(RMSNorm(embed, mtp_norm_e), RMSNorm(hidden, mtp_norm_h)))`
//! - Single residual stream with Sparse MQA (BF16 or FP8 KV cache + FP8 DSA lightning indexer)
//! - Pre-attention shortcut latent MXFP4 MoE + dense shared expert
//! - Final `mtp_norm` followed by the target model's shared `output.weight` LM head.
//!
//! Per-session KV and indexer caches grow on demand up to `context_capacity`
//! (`1,048,576` tokens), keeping short sessions lightweight while scaling to
//! full 1M context on unified-memory GPUs.

#![expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    reason = "MTP drafter mirrors exact checkpoint tensor shapes and multi-stage device dispatch"
)]

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::cast_slice;
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, GraphKey, MemTag, SessionId, TokenId,
    alloc_tagged,
};
use shiso_modelfile::st_header::StDType;

use super::config::{DsaConfig, MoeConfig, MtpConfig, NemoChonkConfig};
use super::ops::{
    self, ARGMAX_STAGE1_BLOCKS, ArgmaxArgs, BF16_MQA_KV_ROW_BYTES, BatchRowMeta, Bf16P12DualViews,
    Bf16P12Weight, DRAFT_Q2_SCREEN_BLOCKS, DraftLaneDesc, EmbedF32Args, FP8_MQA_KV_ROW_BYTES,
    FastCaps, GatherRowsPtrsArgs, GatherStridedU32Args, IDX_TOPK_MULTIBLOCK_MIN_SEQ, IdxKCacheArgs,
    IdxQQuantArgs, IdxScoresArgs, IdxScoresBatchArgs, IdxTopkArgs, IdxTopkBatchArgs,
    IdxTopkMbViews, KvWriteBatchArgs, KvWriteDposArgs, LinearArgs, LinearRelu2Args,
    LinearSplit2Args, LinearSplit4Args, LmHeadQ1DraftBatchViews, LmHeadQ2DraftViews, LmScreenArgs,
    MOE_W1W2_K_SPLITS_MAX, MQA_SPLITK_SPLITS, MoeGroupedViews, MoePlanArgs, MoePlanDedupViews,
    MoeReduceSplitArgs, MoeRouteArgs, MoeSplitDecArgs, MoeW1Args, MoeW1CompactArgs,
    MoeW1CompactViews, MoeW1N768Views, MoeW1W2FusedArgs, MoeW1W2FusedViews, MoeW2Args,
    MoeW2Lean128Views, MoeW2SparseArgs, MoeW2SparseViews, MqaAttnArgs, MqaAttnBatchArgs,
    MqaAttnSplitkArgs, MqaKvWriteArgs, MqaSharedKvArgs, MqaSplitkViews, MtpFuseNormViews,
    Mxfp8Weight, NormArgs, PCA_SPARSE_MAX_K, PcaFinalizeArgs, PcaFinalizeViews, PcaProjectArgs,
    PcaRerankArgs, PcaShortlistArgs, Q1_BATCH_MAX_ROWS, Split4Views, SuppressArgs,
};
use super::weights::{
    ConsolidatedDir, DenseFfnWeights, ExpertStackDesc, IndexerWeights, LmHeadShadows, PcaDraftHead,
    SparseMqaWeights,
};

/// Initial per-session KV cache allocation before growing on demand.
const INITIAL_KV_CAP: u32 = 8192;

/// Maximum rows passed to one MTP absorb forward chunk.
const MAX_MTP_PASS_ROWS: u32 = 512;

/// Sub-chunk size for DSA indexer scoring so scratch stays <= 128 MiB at 1M context.
const IDX_SCORE_CHUNK_ROWS: u32 = 32;

/// Minimum rows that switch MXFP4 expert projections to expert-grouped kernels.
const MOE_GROUP_MIN_ROWS: u32 = 32;

/// Default FP8 DSA indexer amax floor.
const DSA_IDX_AMAX_FLOOR: f32 = 1e-10;

/// Single-stream shortcut latent MXFP4 MoE + shared expert weights for an MTP layer.
#[derive(Debug)]
struct MtpMoeWeights {
    shortcut_pre_norm: Option<DeviceBuffer>,
    w_gate_down: DeviceBuffer,
    w_gate_down_slices: [(u64, u64); 2],
    p12_gate: Option<Bf16P12Weight>,
    p12_down: Option<Bf16P12Weight>,
    router_biases: DeviceBuffer,
    routed_expert_norm: DeviceBuffer,
    up_proj: DeviceBuffer,
    p12_up: Option<Bf16P12Weight>,
    shared_w1: DeviceBuffer,
    mx8_shared_w1: Option<Mxfp8Weight>,
    shared_w2: DeviceBuffer,
    mx8_shared_w2: Option<Mxfp8Weight>,
    bank: super::stream::Bank,
}

impl MtpMoeWeights {
    fn gate_down_slice(&self, idx: usize) -> CoreResult<DeviceView<'_>> {
        let (off, len) = self.w_gate_down_slices[idx];
        self.w_gate_down.slice(off, len)
    }
}

#[derive(Debug)]
enum MtpFfnWeights {
    Dense(Box<DenseFfnWeights>),
    Moe(Box<MtpMoeWeights>),
}

#[derive(Debug)]
struct MtpLayerWeights {
    attn_norm: DeviceBuffer,
    attn: SparseMqaWeights,
    ffn_norm: DeviceBuffer,
    ffn: MtpFfnWeights,
}

#[derive(Debug)]
struct MtpWeights {
    norm_e: Option<DeviceBuffer>,
    norm_h: Option<DeviceBuffer>,
    linear: DeviceBuffer,
    mx8_linear: Option<Mxfp8Weight>,
    layers: Vec<MtpLayerWeights>,
    final_norm: DeviceBuffer,
}

#[derive(Debug)]
struct MtpLayerKv {
    kv_cache: DeviceBuffer,
    idx_k_cache: DeviceBuffer,
}

#[derive(Debug)]
struct MtpSessionState {
    /// Committed MTP KV positions (`0..pos` hold ground-truth target-derived entries).
    pos: u32,
    /// Currently allocated KV/indexer slot count.
    kv_cap: u32,
    /// Hard upper bound (`context_capacity`).
    max_kv_cap: u32,
    /// Per-MTP-layer KV + indexer K caches.
    layers: Vec<MtpLayerKv>,
    /// Last target `final_hidden` waiting to pair with the next token (`F32 [dim]`).
    pending_h: DeviceBuffer,
    /// Whether `pending_h` has been populated (true once `target.pos > 0`).
    has_pending_h: bool,
}

#[derive(Debug)]
struct MtpScratch {
    cap_rows: u32,
    fused: DeviceBuffer,
    x_bf16: DeviceBuffer,
    residual: DeviceBuffer,
    shortcut_in: DeviceBuffer,
    normed: DeviceBuffer,
    routed_in: DeviceBuffer,
    // Attention + DSA indexer
    mqa_q: DeviceBuffer,
    mqa_k: DeviceBuffer,
    mqa_v: DeviceBuffer,
    mqa_attn_out: DeviceBuffer,
    mqa_proj_out: DeviceBuffer,
    mqa_splitk_acc: DeviceBuffer,
    mqa_splitk_ml: DeviceBuffer,
    idx_q_in: DeviceBuffer,
    idx_q: DeviceBuffer,
    idx_k: DeviceBuffer,
    idx_w_raw: DeviceBuffer,
    idx_q_fp8: DeviceBuffer,
    idx_w_scaled: DeviceBuffer,
    idx_topk: DeviceBuffer,
    idx_scores: Option<DeviceBuffer>,
    idx_mb_hist: Option<DeviceBuffer>,
    idx_mb_meta: Option<DeviceBuffer>,
    // FFN / MoE
    ffn_hidden: DeviceBuffer,
    ffn_out: DeviceBuffer,
    router_logits: DeviceBuffer,
    topk_ids: DeviceBuffer,
    topk_weights: DeviceBuffer,
    moe_latent_in: DeviceBuffer,
    moe_act: DeviceBuffer,
    moe_w2_slots: DeviceBuffer,
    moe_latent_out: DeviceBuffer,
    moe_latent_normed: DeviceBuffer,
    moe_routed_out: DeviceBuffer,
    moe_sorted_pairs: DeviceBuffer,
    moe_work_items: DeviceBuffer,
    moe_num_items: DeviceBuffer,
    moe_act_mask: DeviceBuffer,
    moe_dec_meta: DeviceBuffer,
    moe_dec_inter: DeviceBuffer,
    moe_dec_mask: DeviceBuffer,
    // Absorb & single-step / GPU-chained draft staging
    absorb_tokens: DeviceBuffer,
    absorb_embeds: DeviceBuffer,
    absorb_hiddens: DeviceBuffer,
    step_token: DeviceBuffer,
    draft_noise: DeviceBuffer,
    step_tokens: DeviceBuffer,
    pos_dev: DeviceBuffer,
    dummy_mask: DeviceBuffer,
    step_embed: DeviceBuffer,
    step_hidden: DeviceBuffer,
    step_out_h: DeviceBuffer,
    step_logits: DeviceBuffer,
    step_pick: DeviceBuffer,
    argmax_part_val: DeviceBuffer,
    argmax_part_idx: DeviceBuffer,
    draft_cand_ids: DeviceBuffer,
    // Lazily grown cross-session batched MTP scratch
    batch_sess_cap: u32,
    batch_row_cap: u32,
    batch_step_tokens: Option<DeviceBuffer>,
    batch_cand_ids: Option<DeviceBuffer>,
    batch_part_val: Option<DeviceBuffer>,
    batch_part_idx: Option<DeviceBuffer>,
    batch_ptrs: Option<DeviceBuffer>,
    batch_row_meta: Option<DeviceBuffer>,
    // PCA-256 sparse draft arena & verify window (GPU-chained 1-sync path)
    pca_arena: Option<SparseDraftArena>,
    pca_scratch: Option<PcaDraftScratch>,
}

/// Device-resident sparse FP64 draft proposal arena shared between MTP PCA-256
/// drafting and Target 3-kernel Optimal Block Verification.
#[derive(Debug)]
pub(crate) struct SparseDraftArena {
    pub(crate) max_prop: u32,
    pub(crate) bitset_u32: u32,
    pub(crate) ids: DeviceBuffer,
    pub(crate) probs: DeviceBuffer,
    pub(crate) counts: DeviceBuffer,
    pub(crate) sampled_q: DeviceBuffer,
    pub(crate) bitsets: DeviceBuffer,
}

impl SparseDraftArena {
    fn alloc(backend: &Arc<dyn Backend>, max_prop: u32, vocab_size: u32) -> CoreResult<Self> {
        let tag = MemTag::Activations;
        let mp = u64::from(max_prop.max(1));
        let max_k = u64::from(PCA_SPARSE_MAX_K);
        let bitset_u32 = vocab_size.div_ceil(32);
        Ok(Self {
            max_prop: max_prop.max(1),
            bitset_u32,
            ids: alloc_tagged(backend, tag, mp * max_k * 4)?,
            probs: alloc_tagged(backend, tag, mp * max_k * 8)?,
            counts: alloc_tagged(backend, tag, mp * 4)?,
            sampled_q: alloc_tagged(backend, tag, mp * 8)?,
            bitsets: alloc_tagged(backend, tag, mp * u64::from(bitset_u32) * 4)?,
        })
    }
}

#[derive(Debug)]
struct PcaDraftScratch {
    cap_lanes: u32,
    cap_depth: u32,
    h_proj: DeviceBuffer,
    shortlist_ids: DeviceBuffer,
    shortlist_logits: DeviceBuffer,
    draft_descs: DeviceBuffer,
    draft_stats: DeviceBuffer,
    pending_h_ptrs: DeviceBuffer,
    verify_window: DeviceBuffer,
}

impl PcaDraftScratch {
    fn alloc(
        backend: &Arc<dyn Backend>,
        cap_lanes: u32,
        cap_depth: u32,
        rank: u32,
        k_short: u32,
    ) -> CoreResult<Self> {
        let tag = MemTag::Activations;
        let lanes = cap_lanes.max(8);
        let depth = cap_depth.max(3);
        Ok(Self {
            cap_lanes: lanes,
            cap_depth: depth,
            h_proj: alloc_tagged(backend, tag, u64::from(lanes) * u64::from(rank) * 4)?,
            shortlist_ids: alloc_tagged(backend, tag, u64::from(lanes) * u64::from(k_short) * 4)?,
            shortlist_logits: alloc_tagged(
                backend,
                tag,
                u64::from(lanes) * u64::from(k_short) * 4,
            )?,
            draft_descs: alloc_tagged(
                backend,
                tag,
                u64::from(depth) * u64::from(lanes) * (size_of::<DraftLaneDesc>() as u64),
            )?,
            draft_stats: alloc_tagged(backend, tag, u64::from(lanes) * 8)?,
            pending_h_ptrs: alloc_tagged(
                backend,
                tag,
                (u64::from(lanes) * shiso_core::DEVICE_POINTER_BYTES).max(8),
            )?,
            verify_window: alloc_tagged(backend, tag, u64::from(lanes) * u64::from(depth + 1) * 4)?,
        })
    }
}

impl MtpScratch {
    fn alloc_for(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        mtp: &MtpConfig,
        cap_rows: u32,
    ) -> CoreResult<Self> {
        let r = u64::from(cap_rows);
        let d = u64::from(cfg.dim);
        let f32b = 4u64;
        let mqa_q_dim = u64::from(cfg.n_heads) * u64::from(cfg.head_dim);
        let mqa_kv_dim = u64::from(cfg.n_kv_heads) * u64::from(cfg.head_dim);
        let idx_h = u64::from(mtp.dsa.n_heads);
        let idx_d = u64::from(mtp.dsa.head_dim);
        let idx_topk = u64::from(mtp.dsa.topk);
        let (ne, top_k, latent_d, expert_h) =
            cfg.moe.as_ref().map_or((1u64, 1u64, 32u64, 32u64), |m| {
                (
                    u64::from(m.num_experts),
                    u64::from(m.num_experts_per_tok),
                    u64::from(m.expert_latent_dim),
                    u64::from(m.expert_hidden_dim),
                )
            });
        let ffn_max_h = u64::from(cfg.hidden_dim).max(expert_h);
        let max_in_dim = (2 * d).max(ffn_max_h).max(mqa_q_dim);
        let total_pairs = r * top_k;
        let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
        let mask_words = expert_h.div_ceil(32);
        let vocab = u64::from(cfg.vocab_size);
        let splitk_rows = r.min(32);
        let splits = u64::from(MQA_SPLITK_SPLITS);

        let tag = MemTag::Activations;
        let dummy_mask = alloc_tagged(backend, tag, 4)?;
        backend.fill_zero(dummy_mask.view())?;
        Ok(Self {
            cap_rows,
            fused: alloc_tagged(backend, tag, r * 2 * d * f32b)?,
            x_bf16: alloc_tagged(backend, tag, r * max_in_dim * 2)?,
            residual: alloc_tagged(backend, tag, r * d * f32b)?,
            shortcut_in: alloc_tagged(backend, tag, r * d * f32b)?,
            normed: alloc_tagged(backend, tag, r * d * f32b)?,
            routed_in: alloc_tagged(backend, tag, r * d * f32b)?,
            mqa_q: alloc_tagged(backend, tag, r * mqa_q_dim * f32b)?,
            mqa_k: alloc_tagged(backend, tag, r * mqa_kv_dim * f32b)?,
            mqa_v: alloc_tagged(backend, tag, r * mqa_kv_dim * f32b)?,
            mqa_attn_out: alloc_tagged(backend, tag, r * mqa_q_dim * f32b)?,
            mqa_proj_out: alloc_tagged(backend, tag, r * d * f32b)?,
            mqa_splitk_acc: alloc_tagged(
                backend,
                tag,
                splitk_rows * u64::from(cfg.n_heads) * splits * u64::from(cfg.head_dim) * f32b,
            )?,
            mqa_splitk_ml: alloc_tagged(
                backend,
                tag,
                splitk_rows * u64::from(cfg.n_heads) * splits * 2 * f32b,
            )?,
            idx_q_in: alloc_tagged(backend, tag, r * d * f32b)?,
            idx_q: alloc_tagged(backend, tag, r * idx_h * idx_d * f32b)?,
            idx_k: alloc_tagged(backend, tag, r * idx_d * f32b)?,
            idx_w_raw: alloc_tagged(backend, tag, r * idx_h * f32b)?,
            idx_q_fp8: alloc_tagged(backend, tag, (r * idx_h * idx_d).max(4))?,
            idx_w_scaled: alloc_tagged(backend, tag, r * idx_h * f32b)?,
            idx_topk: alloc_tagged(backend, tag, r * idx_topk * 4)?,
            idx_scores: None,
            idx_mb_hist: None,
            idx_mb_meta: None,
            ffn_hidden: alloc_tagged(backend, tag, r * ffn_max_h * f32b)?,
            ffn_out: alloc_tagged(backend, tag, r * d * f32b)?,
            router_logits: alloc_tagged(backend, tag, r * ne * f32b)?,
            topk_ids: alloc_tagged(backend, tag, total_pairs * 4)?,
            topk_weights: alloc_tagged(backend, tag, total_pairs * f32b)?,
            moe_latent_in: alloc_tagged(backend, tag, r * latent_d * f32b)?,
            moe_act: alloc_tagged(backend, tag, total_pairs * expert_h * f32b)?,
            moe_w2_slots: alloc_tagged(
                backend,
                tag,
                (total_pairs * latent_d * f32b)
                    .max(4 * top_k * u64::from(MOE_W1W2_K_SPLITS_MAX) * latent_d * f32b),
            )?,
            moe_latent_out: alloc_tagged(backend, tag, r * latent_d * f32b)?,
            moe_latent_normed: alloc_tagged(backend, tag, r * latent_d * f32b)?,
            moe_routed_out: alloc_tagged(backend, tag, r * d * f32b)?,
            moe_sorted_pairs: alloc_tagged(backend, tag, total_pairs * 4)?,
            moe_work_items: alloc_tagged(backend, tag, max_items * 16)?,
            moe_num_items: alloc_tagged(backend, tag, 4)?,
            moe_act_mask: alloc_tagged(backend, tag, total_pairs * mask_words * 4)?,
            moe_dec_meta: alloc_tagged(backend, tag, 8704)?,
            moe_dec_inter: alloc_tagged(backend, tag, 256 * expert_h * 2)?,
            moe_dec_mask: alloc_tagged(backend, tag, 256 * expert_h.div_ceil(8).max(4))?,
            absorb_tokens: alloc_tagged(backend, tag, r * 4)?,
            absorb_embeds: alloc_tagged(backend, tag, r * d * f32b)?,
            absorb_hiddens: alloc_tagged(backend, tag, r * d * f32b)?,
            step_token: alloc_tagged(backend, tag, 4)?,
            draft_noise: alloc_tagged(backend, tag, r * u64::from(mtp.depth) * 16)?,
            step_tokens: alloc_tagged(backend, tag, u64::from(mtp.depth + 2) * 4)?,
            pos_dev: alloc_tagged(backend, tag, 4)?,
            dummy_mask,
            step_embed: alloc_tagged(backend, tag, r * d * f32b)?,
            step_hidden: alloc_tagged(backend, tag, r * d * f32b)?,
            step_out_h: alloc_tagged(backend, tag, r * d * f32b)?,
            step_logits: alloc_tagged(backend, tag, vocab * f32b)?,
            step_pick: alloc_tagged(backend, tag, 4)?,
            argmax_part_val: alloc_tagged(backend, tag, u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            argmax_part_idx: alloc_tagged(backend, tag, u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            draft_cand_ids: alloc_tagged(backend, tag, u64::from(DRAFT_Q2_SCREEN_BLOCKS) * 4)?,
            batch_sess_cap: 0,
            batch_row_cap: 0,
            batch_step_tokens: None,
            batch_cand_ids: None,
            batch_part_val: None,
            batch_part_idx: None,
            batch_ptrs: None,
            batch_row_meta: None,
            pca_arena: None,
            pca_scratch: None,
        })
    }

    fn ensure_batch_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        mtp: &MtpConfig,
        n_layers: usize,
        n_sessions: u32,
        total_rows: u32,
    ) -> CoreResult<()> {
        let tag = MemTag::Activations;
        if n_sessions > self.batch_sess_cap {
            let cap = n_sessions.next_power_of_two().max(4);
            let slots = u64::from(mtp.depth + 2) * u64::from(cap);
            self.batch_step_tokens = Some(alloc_tagged(backend, tag, slots * 4)?);
            self.batch_cand_ids = Some(alloc_tagged(
                backend,
                tag,
                u64::from(cap) * u64::from(DRAFT_Q2_SCREEN_BLOCKS) * 4,
            )?);
            self.batch_part_val = Some(alloc_tagged(
                backend,
                tag,
                u64::from(cap) * u64::from(ARGMAX_STAGE1_BLOCKS) * 4,
            )?);
            self.batch_part_idx = Some(alloc_tagged(
                backend,
                tag,
                u64::from(cap) * u64::from(ARGMAX_STAGE1_BLOCKS) * 4,
            )?);
            let ptr_count = (n_layers as u64) * 2 * u64::from(cap);
            self.batch_ptrs = Some(alloc_tagged(
                backend,
                tag,
                (ptr_count * shiso_core::DEVICE_POINTER_BYTES).max(8),
            )?);
            self.batch_sess_cap = cap;
        }
        if total_rows > self.batch_row_cap {
            let cap = total_rows.next_power_of_two().max(16);
            self.batch_row_meta = Some(alloc_tagged(
                backend,
                tag,
                u64::from(cap) * (size_of::<BatchRowMeta>() as u64),
            )?);
            self.batch_row_cap = cap;
        }
        Ok(())
    }

    fn ensure_pca_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        n_sessions: u32,
        depth: u32,
        vocab_size: u32,
        rank: u32,
        k_short: u32,
    ) -> CoreResult<bool> {
        let need_prop = n_sessions.saturating_mul(depth).max(12);
        let mut reallocated = false;
        if self
            .pca_arena
            .as_ref()
            .is_none_or(|a| a.max_prop < need_prop)
        {
            let cap = need_prop.next_power_of_two().max(12);
            self.pca_arena = Some(SparseDraftArena::alloc(backend, cap, vocab_size)?);
            reallocated = true;
        }
        if self
            .pca_scratch
            .as_ref()
            .is_none_or(|s| s.cap_lanes < n_sessions || s.cap_depth < depth)
        {
            let lanes = n_sessions.next_power_of_two().max(4);
            let cap_d = depth.max(3);
            self.pca_scratch = Some(PcaDraftScratch::alloc(
                backend, lanes, cap_d, rank, k_short,
            )?);
            reallocated = true;
        }
        Ok(reallocated)
    }

    fn ensure_idx_scores(&mut self, backend: &Arc<dyn Backend>, bytes: u64) -> CoreResult<()> {
        let need = bytes.max(4);
        if self.idx_scores.as_ref().is_none_or(|b| b.len() < need) {
            self.idx_scores = Some(alloc_tagged(backend, MemTag::IndexerScratch, need)?);
        }
        Ok(())
    }

    fn ensure_idx_mb(&mut self, backend: &Arc<dyn Backend>, rows: u32) -> CoreResult<()> {
        let hist_need = u64::from(rows) * 2048 * 4;
        let meta_need = u64::from(rows) * 8 * 4;
        if self
            .idx_mb_hist
            .as_ref()
            .is_none_or(|b| b.len() < hist_need)
        {
            self.idx_mb_hist = Some(alloc_tagged(backend, MemTag::IndexerScratch, hist_need)?);
        }
        if self
            .idx_mb_meta
            .as_ref()
            .is_none_or(|b| b.len() < meta_need)
        {
            self.idx_mb_meta = Some(alloc_tagged(backend, MemTag::IndexerScratch, meta_need)?);
        }
        Ok(())
    }
}

/// Embedded NemoChonk MTP drafter owning draft weights, scratch, and per-session KV caches.
#[derive(Debug)]
pub(crate) struct NemoChonkMtpDrafter {
    backend: Arc<dyn Backend>,
    caps: FastCaps,
    has_streaming_bank: bool,
    cfg: NemoChonkConfig,
    mtp: MtpConfig,
    weights: MtpWeights,
    scratch: MtpScratch,
    sessions: HashMap<SessionId, MtpSessionState>,
}

// The MTP cache trails the target by one slot, and the scheduler has already
// emitted `first`. Its next keyed draw is therefore at MTP position + 2.
fn draft_noise(hint: shiso_core::DraftHint, pos: u32) -> [u32; 4] {
    let key = hint.key.to_le_bytes();
    let temperature = if hint.sampling.top_k.is_some_and(|k| k.get() == 1) {
        0.0
    } else {
        hint.sampling.temperature
    };
    [
        u32::from_le_bytes(key[..4].try_into().expect("low word")),
        u32::from_le_bytes(key[4..].try_into().expect("high word")),
        pos + 2,
        temperature.to_bits(),
    ]
}

/// Arguments for [`NemoChonkMtpDrafter::draft_block`].
pub(crate) struct DraftBlockDesc<'a> {
    pub(crate) hint: shiso_core::DraftHint,
    pub(crate) session: SessionId,
    pub(crate) first: TokenId,
    pub(crate) depth: u32,
    pub(crate) tok_embeddings: DeviceView<'a>,
    pub(crate) lm_head: DeviceView<'a>,
    pub(crate) lm_mx8: Option<&'a Mxfp8Weight>,
    pub(crate) lm_shadows: Option<&'a LmHeadShadows>,
    pub(crate) pca_head: Option<&'a PcaDraftHead>,
    pub(crate) suppressed: Option<(DeviceView<'a>, u32)>,
    pub(crate) suppressed_mask: Option<DeviceView<'a>>,
}

/// Arguments for [`NemoChonkMtpDrafter::draft_blocks_batch`].
pub(crate) struct DraftBlocksBatchDesc<'a> {
    pub(crate) hints: Option<&'a [shiso_core::model::BlockStep<'a>]>,
    pub(crate) sessions: &'a [(SessionId, TokenId)],
    pub(crate) depth: u32,
    pub(crate) tok_embeddings: DeviceView<'a>,
    pub(crate) lm_head: DeviceView<'a>,
    pub(crate) lm_mx8: Option<&'a Mxfp8Weight>,
    pub(crate) lm_shadows: Option<&'a LmHeadShadows>,
    pub(crate) pca_head: Option<&'a PcaDraftHead>,
    pub(crate) suppressed: Option<(DeviceView<'a>, u32)>,
    pub(crate) suppressed_mask: Option<DeviceView<'a>>,
}

/// Arguments for GPU-chained zero-mid-sync PCA-256 drafting into `verify_window` + `SparseDraftArena`.
pub(crate) struct DraftPcaWindowDesc<'a> {
    pub(crate) steps: &'a [shiso_core::model::BlockStep<'a>],
    pub(crate) positions: &'a [u32],
    pub(crate) depth: u32,
    pub(crate) draft_temp_scale: f32,
    pub(crate) tok_embeddings: DeviceView<'a>,
    pub(crate) lm_head: DeviceView<'a>,
    pub(crate) lm_mx8: Option<&'a Mxfp8Weight>,
    pub(crate) pca_head: &'a PcaDraftHead,
    pub(crate) suppressed_mask: Option<DeviceView<'a>>,
}

/// Outcome of GPU-chained PCA-256 drafting into `verify_window` + `SparseDraftArena`.
pub(crate) struct DraftPcaOutcome {
    /// Per-lane selected draft depth `K_b` (`1..=ran_steps`) for target verification.
    pub(crate) lane_ks: Vec<u32>,
    /// Number of MTP draft steps actually executed on GPU (all lanes wrote slots `0..ran_steps`).
    pub(crate) ran_steps: u32,
    /// Stride in `verify_window` per lane (`stride = alloc_depth + 1`).
    pub(crate) stride: u32,
}

/// Per-session settle metadata for [`NemoChonkMtpDrafter::settle_after_verify_batch`].
pub(crate) struct MtpSettleEntry<'a> {
    pub(crate) session: SessionId,
    pub(crate) row_start: u32,
    pub(crate) verified_drafts: &'a [TokenId],
    pub(crate) accepted: u32,
    /// Number of MTP draft steps already written to MTP KV during GPU drafting (`0` if none).
    pub(crate) drafted_steps: u32,
}

#[derive(Clone, Copy)]
struct MtpStepWindow {
    session: SessionId,
    rows: u32,
    pos0: u32,
    kv_cap: u32,
    single_step: bool,
    use_pos_dev: bool,
    pos_offset: u32,
}

impl NemoChonkMtpDrafter {
    /// Loads embedded `mtp_*` weights from `dir` onto `backend`, reusing
    /// `scratch` and leaving upload staging open for the caller to finish.
    pub(crate) fn load_with_scratch(
        backend: Arc<dyn Backend>,
        dir: &ConsolidatedDir,
        cfg: &NemoChonkConfig,
        scratch: &mut super::stream::LoadScratch,
    ) -> CoreResult<Self> {
        let mtp = cfg.mtp.clone().ok_or_else(|| CoreError::ConfigMissing {
            key: "mtp".to_owned(),
        })?;
        let d = u64::from(cfg.dim);
        let tag = MemTag::DraftWeights;

        let (norm_e, norm_h) = if mtp.megatron_norm {
            (
                Some(dir.upload(&backend, tag, "mtp_norm_e.weight", StDType::Bf16, &[d])?),
                Some(dir.upload(&backend, tag, "mtp_norm_h.weight", StDType::Bf16, &[d])?),
            )
        } else {
            (None, None)
        };
        let linear = dir.upload(
            &backend,
            tag,
            "mtp_linear.weight",
            StDType::Bf16,
            &[d, 2 * d],
        )?;
        let final_norm = dir.upload(&backend, tag, "mtp_norm.weight", StDType::Bf16, &[d])?;

        let caps = FastCaps::probe(backend.as_ref());
        let mut layers = Vec::with_capacity(mtp.n_layers as usize);
        for idx in 0..mtp.n_layers {
            layers.push(load_mtp_layer(
                dir, &backend, cfg, &mtp, idx, caps, scratch,
            )?);
        }

        let has_streaming_bank = layers
            .iter()
            .any(|l| matches!(&l.ffn, MtpFfnWeights::Moe(m) if m.bank.is_streaming()));
        let scratch = MtpScratch::alloc_for(&backend, cfg, &mtp, 16)?;
        tracing::info!(
            mtp_layers = mtp.n_layers,
            mtp_depth = mtp.depth,
            is_moe = mtp.is_moe,
            fp8_kv = mtp.dsa.fp8_kv_cache,
            compact_moe = caps.moe_compact_sparse,
            lm_head_screen = caps.lm_head_screen,
            "nemochonk embedded MTP drafter loaded"
        );
        Ok(Self {
            backend,
            caps,
            has_streaming_bank,
            cfg: cfg.clone(),
            mtp,
            weights: MtpWeights {
                norm_e,
                norm_h,
                linear,
                mx8_linear: None,
                layers,
                final_norm,
            },
            scratch,
            sessions: HashMap::new(),
        })
    }

    /// Opens per-session MTP KV + indexer caches (grow-on-demand up to `max_kv_cap`).
    pub(crate) fn open_session(&mut self, session: SessionId, max_kv_cap: u32) -> CoreResult<()> {
        let kv_cap = max_kv_cap.clamp(1, INITIAL_KV_CAP);
        let kv_row = self.kv_row_bytes();
        let idx_row = u64::from(self.mtp.dsa.head_dim) + 4;
        let mut layers = Vec::with_capacity(self.weights.layers.len());
        for _ in 0..self.weights.layers.len() {
            layers.push(MtpLayerKv {
                kv_cache: alloc_tagged(&self.backend, MemTag::KvDraft, u64::from(kv_cap) * kv_row)?,
                idx_k_cache: alloc_tagged(
                    &self.backend,
                    MemTag::KvDraft,
                    u64::from(kv_cap) * idx_row,
                )?,
            });
        }
        let pending_h = alloc_tagged(&self.backend, MemTag::KvDraft, u64::from(self.cfg.dim) * 4)?;
        self.sessions.insert(
            session,
            MtpSessionState {
                pos: 0,
                kv_cap,
                max_kv_cap,
                layers,
                pending_h,
                has_pending_h: false,
            },
        );
        Ok(())
    }

    /// Releases per-session MTP KV caches.
    pub(crate) fn close_session(&mut self, session: SessionId) {
        self.invalidate_graphs();
        self.sessions.remove(&session);
    }

    /// Drops all sessions (called from model `teardown`).
    pub(crate) fn clear_sessions(&mut self) {
        self.invalidate_graphs();
        self.sessions.clear();
    }

    fn invalidate_graphs(&self) {
        if let Some(g) = self.backend.as_graph() {
            g.invalidate_all();
        }
    }

    /// Quantizes MTP dense projections (`mtp_linear`, SMQA, shared experts) to
    /// MXFP8 (`E4M3` + `UE8M0`) when `packing == DecodePacking::Mxfp8`.
    pub(crate) fn pack_decode_mxfp8(
        &mut self,
        dir: &ConsolidatedDir,
        packing: ops::DecodePacking,
    ) -> CoreResult<()> {
        if packing != ops::DecodePacking::Mxfp8
            || !self.caps.mxfp8_linear
            || !self.cfg.dim.is_multiple_of(32)
        {
            return Ok(());
        }
        let d = self.cfg.dim;
        let d64 = u64::from(d);
        let blocks_k = d64 / 32;
        let tag = MemTag::DraftWeights;

        let qs_lin = dir.try_upload_stacked_qscale(
            &self.backend,
            &[("mtp_linear.qscale_weight", [d64, (2 * d64) / 32])],
        )?;
        self.weights.mx8_linear = Some(Mxfp8Weight::quantize(
            &self.backend,
            tag,
            self.weights.linear.view(),
            qs_lin.as_ref().map(DeviceBuffer::view),
            2 * d,
            d,
        )?);

        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let idx_rows = self.mtp.dsa.n_heads * self.mtp.dsa.head_dim;
        for (idx, layer) in self.weights.layers.iter_mut().enumerate() {
            let p = format!("mtp_layers.{idx}");
            let mx_rows = q_dim + 2 * kv_dim;
            let q_in_names = [
                format!("{p}.attention.wq.qscale_weight"),
                format!("{p}.attention.wk.qscale_weight"),
                format!("{p}.attention.wv.qscale_weight"),
            ];
            let qscale_in = dir.try_upload_stacked_qscale(
                &self.backend,
                &[
                    (&q_in_names[0], [u64::from(q_dim), blocks_k]),
                    (&q_in_names[1], [u64::from(kv_dim), blocks_k]),
                    (&q_in_names[2], [u64::from(kv_dim), blocks_k]),
                ],
            )?;
            let w_slice = layer.attn.w_in.slice(0, u64::from(mx_rows) * d64 * 2)?;
            layer.attn.mx8_in = Some(Mxfp8Weight::quantize(
                &self.backend,
                tag,
                w_slice,
                qscale_in.as_ref().map(DeviceBuffer::view),
                d,
                mx_rows,
            )?);

            let wo_qs = format!("{p}.attention.wo.qscale_weight");
            let qs_wo = dir.try_upload_stacked_qscale(
                &self.backend,
                &[(&wo_qs, [d64, u64::from(q_dim) / 32])],
            )?;
            layer.attn.mx8_wo = Some(Mxfp8Weight::quantize(
                &self.backend,
                tag,
                layer.attn.wo.view(),
                qs_wo.as_ref().map(DeviceBuffer::view),
                q_dim,
                d,
            )?);

            let wqb_qs = format!("{p}.attention.indexer.wq_b.qscale_weight");
            let qs_wqb = dir.try_upload_stacked_qscale(
                &self.backend,
                &[(&wqb_qs, [u64::from(idx_rows), blocks_k])],
            )?;
            layer.attn.indexer.mx8_wq_b = Some(Mxfp8Weight::quantize(
                &self.backend,
                tag,
                layer.attn.indexer.wq_b.view(),
                qs_wqb.as_ref().map(DeviceBuffer::view),
                d,
                idx_rows,
            )?);

            match &mut layer.ffn {
                MtpFfnWeights::Moe(m) => {
                    let eh = self.cfg.moe.as_ref().expect("mtp moe").expert_hidden_dim;
                    let sw1_qs = format!("{p}.shared_experts.w1.qscale_weight");
                    let qs_sw1 = dir.try_upload_stacked_qscale(
                        &self.backend,
                        &[(&sw1_qs, [u64::from(eh), blocks_k])],
                    )?;
                    m.mx8_shared_w1 = Some(Mxfp8Weight::quantize(
                        &self.backend,
                        tag,
                        m.shared_w1.view(),
                        qs_sw1.as_ref().map(DeviceBuffer::view),
                        d,
                        eh,
                    )?);
                    let sw2_qs = format!("{p}.shared_experts.w2.qscale_weight");
                    let qs_sw2 = dir.try_upload_stacked_qscale(
                        &self.backend,
                        &[(&sw2_qs, [d64, u64::from(eh) / 32])],
                    )?;
                    m.mx8_shared_w2 = Some(Mxfp8Weight::quantize(
                        &self.backend,
                        tag,
                        m.shared_w2.view(),
                        qs_sw2.as_ref().map(DeviceBuffer::view),
                        eh,
                        d,
                    )?);
                    let moe_cfg = self.cfg.moe.as_ref().expect("mtp moe");
                    let ld = moe_cfg.expert_latent_dim;
                    if ops::bf16_p12_pack_enabled()
                        && d == 3072
                        && ld == 768
                        && moe_cfg.num_experts.is_multiple_of(32)
                        && self
                            .backend
                            .max_block_threads(shiso_core::KernelRef::new(
                                ops::MODULE,
                                "kernel_nemochonk_build_bf16_p12",
                            ))
                            .is_some()
                    {
                        m.p12_gate = Some(Bf16P12Weight::pack(
                            &self.backend,
                            tag,
                            m.gate_down_slice(0)?,
                            d,
                            moe_cfg.num_experts,
                        )?);
                        m.p12_down = Some(Bf16P12Weight::pack(
                            &self.backend,
                            tag,
                            m.gate_down_slice(1)?,
                            d,
                            ld,
                        )?);
                        m.p12_up = Some(Bf16P12Weight::pack(
                            &self.backend,
                            tag,
                            m.up_proj.view(),
                            ld,
                            d,
                        )?);
                    }
                }
                MtpFfnWeights::Dense(df) => {
                    let h = self.cfg.hidden_dim;
                    df.mx8_w1 = Some(Mxfp8Weight::quantize(
                        &self.backend,
                        tag,
                        df.w1.view(),
                        None,
                        d,
                        h,
                    )?);
                    df.mx8_w2 = Some(Mxfp8Weight::quantize(
                        &self.backend,
                        tag,
                        df.w2.view(),
                        None,
                        h,
                        d,
                    )?);
                }
            }
        }
        self.backend.sync()?;
        Ok(())
    }

    fn mtp_linear(
        &self,
        args: LinearArgs,
        x: DeviceView<'_>,
        w: DeviceView<'_>,
        out: DeviceView<'_>,
    ) -> CoreResult<()> {
        self.mtp_linear_opt_mx8(args, x, w, None, out)
    }

    fn mtp_linear_opt_mx8(
        &self,
        args: LinearArgs,
        x: DeviceView<'_>,
        w: DeviceView<'_>,
        mx8: Option<&Mxfp8Weight>,
        out: DeviceView<'_>,
    ) -> CoreResult<()> {
        if args.rows <= ops::V8_BATCH_MAX_ROWS
            && let Some(mw) = mx8
        {
            ops::linear_mxfp8(self.backend.as_ref(), args, x, mw, out)
        } else if args.rows <= 4 && self.caps.linear_v8 {
            ops::linear_bf16_v8(self.backend.as_ref(), args, x, w, out)
        } else {
            ops::linear_bf16(
                self.backend.as_ref(),
                args,
                x,
                self.scratch.x_bf16.view(),
                w,
                out,
            )
        }
    }

    pub(crate) const fn kv_row_bytes(&self) -> u64 {
        if self.mtp.dsa.fp8_kv_cache {
            FP8_MQA_KV_ROW_BYTES
        } else {
            BF16_MQA_KV_ROW_BYTES
        }
    }

    pub(crate) const fn idx_row_bytes(&self) -> u64 {
        self.mtp.dsa.head_dim as u64 + 4
    }

    pub(crate) fn n_layers(&self) -> usize {
        self.weights.layers.len()
    }

    pub(crate) const fn fp8_kv(&self) -> bool {
        self.mtp.dsa.fp8_kv_cache
    }

    pub(crate) const fn pending_h_bytes(&self) -> u64 {
        self.cfg.dim as u64 * 4
    }

    pub(crate) fn session_has_pending_h(&self, session: SessionId) -> bool {
        self.sessions.get(&session).is_some_and(|s| s.has_pending_h)
    }

    /// Reads `session`'s `pending_h` row (`F32 [dim]`) into `dst` on the host.
    pub(crate) fn snapshot_pending_h(&self, session: SessionId, dst: &mut [u8]) -> CoreResult<()> {
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let want = self.pending_h_bytes();
        if dst.len() as u64 != want {
            return Err(CoreError::ShapeMismatch {
                field: "mtp pending_h snapshot",
                expected: want,
                got: dst.len() as u64,
            });
        }
        self.backend
            .copy_d2h(sess.pending_h.view().slice(0, want)?, dst)
    }

    /// Ensures `session` has room for `target_pos.saturating_sub(1)` MTP slots,
    /// restores `pending_h` from `src`, and sets `pos` / `has_pending_h`.
    pub(crate) fn restore_pending_h(
        &mut self,
        session: SessionId,
        target_pos: u32,
        src: &[u8],
    ) -> CoreResult<()> {
        let want = self.pending_h_bytes();
        if src.len() as u64 != want {
            return Err(CoreError::ShapeMismatch {
                field: "mtp pending_h restore",
                expected: want,
                got: src.len() as u64,
            });
        }
        let mtp_pos = target_pos.saturating_sub(1);
        if mtp_pos > 0 {
            let _ = self.ensure_session_kv(session, mtp_pos)?;
        }
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        self.backend
            .copy_h2d(sess.pending_h.view().slice(0, want)?, src)?;
        sess.pos = mtp_pos;
        sess.has_pending_h = target_pos > 0;
        Ok(())
    }

    /// Copies `count` MTP KV + indexer rows starting at `mtp_slot_start` from
    /// `session`'s contiguous layer `layer_idx` into `dst_kv` and `dst_idx`.
    pub(crate) fn copy_kv_range_to(
        &self,
        session: SessionId,
        layer_idx: usize,
        mtp_slot_start: u32,
        count: u32,
        dst_kv: DeviceView<'_>,
        dst_idx: DeviceView<'_>,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let layer = sess
            .layers
            .get(layer_idx)
            .ok_or_else(|| CoreError::InvalidValue {
                key: "mtp_layer",
                value: layer_idx.to_string(),
            })?;
        let kv_row = self.kv_row_bytes();
        let idx_row = self.idx_row_bytes();
        let kv_off = u64::from(mtp_slot_start) * kv_row;
        let kv_len = u64::from(count) * kv_row;
        let idx_off = u64::from(mtp_slot_start) * idx_row;
        let idx_len = u64::from(count) * idx_row;
        self.backend
            .copy_d2d(dst_kv, layer.kv_cache.view().slice(kv_off, kv_len)?)?;
        self.backend
            .copy_d2d(dst_idx, layer.idx_k_cache.view().slice(idx_off, idx_len)?)
    }

    /// Copies `count` MTP KV + indexer rows starting at `mtp_slot_start` from
    /// `src_kv` and `src_idx` into `session`'s contiguous layer `layer_idx`.
    pub(crate) fn copy_kv_range_from(
        &mut self,
        session: SessionId,
        layer_idx: usize,
        mtp_slot_start: u32,
        count: u32,
        src_kv: DeviceView<'_>,
        src_idx: DeviceView<'_>,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let _ = self.ensure_session_kv(session, mtp_slot_start.saturating_add(count))?;
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let layer = sess
            .layers
            .get(layer_idx)
            .ok_or_else(|| CoreError::InvalidValue {
                key: "mtp_layer",
                value: layer_idx.to_string(),
            })?;
        let kv_row = self.kv_row_bytes();
        let idx_row = self.idx_row_bytes();
        let kv_off = u64::from(mtp_slot_start) * kv_row;
        let kv_len = u64::from(count) * kv_row;
        let idx_off = u64::from(mtp_slot_start) * idx_row;
        let idx_len = u64::from(count) * idx_row;
        self.backend
            .copy_d2d(layer.kv_cache.view().slice(kv_off, kv_len)?, src_kv)?;
        self.backend
            .copy_d2d(layer.idx_k_cache.view().slice(idx_off, idx_len)?, src_idx)
    }

    fn ensure_scratch(&mut self, rows: u32) -> CoreResult<()> {
        if rows > self.scratch.cap_rows {
            self.invalidate_graphs();
            let new_cap = rows.next_power_of_two().min(MAX_MTP_PASS_ROWS);
            self.scratch = MtpScratch::alloc_for(&self.backend, &self.cfg, &self.mtp, new_cap)?;
        }
        Ok(())
    }

    fn ensure_session_kv(&mut self, session: SessionId, required_slots: u32) -> CoreResult<u32> {
        let kv_row = self.kv_row_bytes();
        let idx_row = u64::from(self.mtp.dsa.head_dim) + 4;
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        if required_slots > sess.max_kv_cap {
            return Err(CoreError::ContextOverflow {
                session,
                cap: sess.max_kv_cap,
            });
        }
        if required_slots <= sess.kv_cap {
            return Ok(sess.kv_cap);
        }
        let new_cap = required_slots
            .checked_next_power_of_two()
            .unwrap_or(sess.max_kv_cap)
            .min(sess.max_kv_cap);
        let active = u64::from(sess.pos);
        for layer in &mut sess.layers {
            let new_kv = alloc_tagged(&self.backend, MemTag::KvDraft, u64::from(new_cap) * kv_row)?;
            if active > 0 {
                let bytes = active * kv_row;
                self.backend.copy_d2d(
                    new_kv.view().slice(0, bytes)?,
                    layer.kv_cache.view().slice(0, bytes)?,
                )?;
            }
            let new_idx =
                alloc_tagged(&self.backend, MemTag::KvDraft, u64::from(new_cap) * idx_row)?;
            if active > 0 {
                let bytes = active * idx_row;
                self.backend.copy_d2d(
                    new_idx.view().slice(0, bytes)?,
                    layer.idx_k_cache.view().slice(0, bytes)?,
                )?;
            }
            self.backend.sync()?;
            layer.kv_cache = new_kv;
            layer.idx_k_cache = new_idx;
        }
        sess.kv_cap = new_cap;
        self.invalidate_graphs();
        Ok(new_cap)
    }

    /// Absorbs one target prefill or decode chunk into the MTP KV cache.
    ///
    /// `embeds_f32` (`[rows, dim]`) are the target's exact input embeddings for
    /// this chunk (text embeddings or spliced vision+text embeddings), and
    /// `target_hiddens_f32` (`[rows, dim]`) are the target's post-norm final
    /// hidden states for the same rows.
    ///
    /// Maintains the sequential MTP alignment invariant:
    /// - Slot `p` stores `(embed[p + 1], target_hidden[p])`.
    /// - `pending_h` stores `target_hidden[target_pos - 1]`.
    pub(crate) fn absorb_after_target_pass(
        &mut self,
        session: SessionId,
        embeds_f32: DeviceView<'_>,
        target_hiddens_f32: DeviceView<'_>,
        rows: u32,
    ) -> CoreResult<()> {
        if rows == 0 {
            return Ok(());
        }
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        if rows > MAX_MTP_PASS_ROWS {
            let mut done = 0u32;
            while done < rows {
                let take = (rows - done).min(MAX_MTP_PASS_ROWS);
                let off = u64::from(done) * row_bytes;
                let len = u64::from(take) * row_bytes;
                self.absorb_after_target_pass(
                    session,
                    embeds_f32.slice(off, len)?,
                    target_hiddens_f32.slice(off, len)?,
                    take,
                )?;
                done += take;
            }
            return Ok(());
        }
        let (has_pending, cur_pos) = {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (s.has_pending_h, s.pos)
        };

        let absorb_rows = if has_pending {
            rows
        } else {
            rows.saturating_sub(1)
        };

        if absorb_rows > 0 {
            let kv_cap = self.ensure_session_kv(session, cur_pos + absorb_rows)?;
            self.ensure_scratch(absorb_rows)?;

            // Build contiguous `[absorb_rows, dim]` embed and hidden pairs.
            if has_pending {
                let total_bytes = u64::from(absorb_rows) * row_bytes;
                self.backend.copy_d2d(
                    self.scratch.absorb_embeds.view().slice(0, total_bytes)?,
                    embeds_f32.slice(0, total_bytes)?,
                )?;
                // Row 0 pairs with `pending_h`; rows 1..rows pair with `target_hiddens[0..rows-1]`.
                let pending_view = self
                    .sessions
                    .get(&session)
                    .ok_or(CoreError::UnknownSession(session))?
                    .pending_h
                    .view();
                self.backend.copy_d2d(
                    self.scratch.absorb_hiddens.view().slice(0, row_bytes)?,
                    pending_view.slice(0, row_bytes)?,
                )?;
                if rows > 1 {
                    let tail_bytes = u64::from(rows - 1) * row_bytes;
                    self.backend.copy_d2d(
                        self.scratch
                            .absorb_hiddens
                            .view()
                            .slice(row_bytes, tail_bytes)?,
                        target_hiddens_f32.slice(0, tail_bytes)?,
                    )?;
                }
            } else {
                // First chunk of session (`pos0 == 0`): pair `embeds[1..rows]` with `target_hiddens[0..rows-1]`.
                let pair_bytes = u64::from(absorb_rows) * row_bytes;
                self.backend.copy_d2d(
                    self.scratch.absorb_embeds.view().slice(0, pair_bytes)?,
                    embeds_f32.slice(row_bytes, pair_bytes)?,
                )?;
                self.backend.copy_d2d(
                    self.scratch.absorb_hiddens.view().slice(0, pair_bytes)?,
                    target_hiddens_f32.slice(0, pair_bytes)?,
                )?;
            }

            let e_bytes = u64::from(absorb_rows) * row_bytes;
            let e_buf = self.scratch.absorb_embeds.view().slice(0, e_bytes)?;
            let h_buf = self.scratch.absorb_hiddens.view().slice(0, e_bytes)?;
            // Note: `run_mtp_forward` takes buffer handles from `self.scratch`; pass flags to use `absorb_*`.
            let _ = (e_buf, h_buf);
            self.run_forward_from_absorb(session, absorb_rows, cur_pos, kv_cap)?;
            if let Some(sess) = self.sessions.get_mut(&session) {
                sess.pos = cur_pos + absorb_rows;
            }
        }

        // Save `target_hiddens[rows - 1]` as the next `pending_h`.
        let last_off = u64::from(rows - 1) * row_bytes;
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        self.backend.copy_d2d(
            sess.pending_h.view().slice(0, row_bytes)?,
            target_hiddens_f32.slice(last_off, row_bytes)?,
        )?;
        sess.has_pending_h = true;
        Ok(())
    }

    /// Runs sequential MTP drafting behind `first`, committing step 0's KV slot
    /// (which uses ground-truth `(first, pending_h)`) and returning `depth`
    /// drafted tokens (clamped to remaining session capacity).
    pub(crate) fn draft_block(&mut self, desc: &DraftBlockDesc<'_>) -> CoreResult<Vec<TokenId>> {
        let (has_pending, start_pos, max_kv_cap) = {
            let s = self
                .sessions
                .get(&desc.session)
                .ok_or(CoreError::UnknownSession(desc.session))?;
            (s.has_pending_h, s.pos, s.max_kv_cap)
        };
        if !has_pending {
            return Err(CoreError::Unsupported {
                what: "MTP draft before prefill",
                backend: "nemochonk",
            });
        }
        // Target will verify `[first, drafts...]` at `target_pos = start_pos + 1`.
        // Ensure `target_pos + 1 + effective_depth <= max_kv_cap`.
        let target_pos = start_pos + 1;
        let room = max_kv_cap.saturating_sub(target_pos + 1);
        let effective_depth = desc.depth.min(self.mtp.depth).min(room);
        if effective_depth == 0 {
            // Still commit slot `start_pos` for `first` so MTP stays aligned with target!
            let kv_cap = self.ensure_session_kv(desc.session, start_pos + 1)?;
            self.run_single_draft_step(desc, start_pos, kv_cap, desc.first, true)?;
            if let Some(sess) = self.sessions.get_mut(&desc.session) {
                sess.pos = start_pos + 1;
            }
            return Ok(Vec::new());
        }

        let kv_cap = self.ensure_session_kv(desc.session, start_pos + effective_depth)?;

        // Fast zero-mid-sync GPU-chained PCA-256 greedy draft path (higher acceptance
        // and lower bandwidth than 1-bit Q2 screening!).
        if desc.hint.sampling.is_greedy()
            && self.caps.pca_block_verify
            && let Some(pca) = desc.pca_head
        {
            let step_one = [shiso_core::model::BlockStep {
                session: desc.session,
                first: desc.first,
                hint: desc.hint,
                proposal: &[],
            }];
            let pos_one = [start_pos];
            if let Some(outcome) = self.draft_pca_to_window(&DraftPcaWindowDesc {
                steps: &step_one,
                positions: &pos_one,
                depth: effective_depth,
                draft_temp_scale: 1.0,
                tok_embeddings: desc.tok_embeddings,
                lm_head: desc.lm_head,
                lm_mx8: desc.lm_mx8,
                pca_head: pca,
                suppressed_mask: desc.suppressed_mask,
            })? {
                let drafted = outcome.lane_ks[0];
                let win_view = self.pca_verify_window_view()?;
                let out_bytes = u64::from(drafted) * 4;
                let mut tok_bytes = vec![0u8; (drafted as usize) * 4];
                self.backend
                    .copy_d2h(win_view.slice(4, out_bytes)?, &mut tok_bytes)?;
                let raw_drafts: &[u32] = cast_slice(&tok_bytes);
                let mut drafts = Vec::with_capacity(drafted as usize);
                for &id in raw_drafts {
                    if id >= self.cfg.vocab_size {
                        return Err(CoreError::InvalidValue {
                            key: "mtp_draft_pick",
                            value: format!("out-of-range PCA draft pick {id}"),
                        });
                    }
                    drafts.push(TokenId::new(id));
                }
                return Ok(drafts);
            }
        }

        // Fast zero-mid-sync GPU-chained draft path using the 1-bit draft LM head
        // (and full CUDA Graph capture when sequence fits within `dsa.topk`).
        if self.caps.lm_head_screen
            && let Some(shadows) = desc.lm_shadows
        {
            // Device data keeps graph replays independent of the request seed.
            let noise: Vec<_> = (0..effective_depth)
                .map(|step| draft_noise(desc.hint, start_pos + step))
                .collect();
            self.backend.copy_h2d(
                self.scratch
                    .draft_noise
                    .slice(0, u64::from(effective_depth) * 16)?,
                cast_slice(&noise),
            )?;
            let first_raw = [desc.first.get()];
            self.backend.copy_h2d(
                self.scratch.step_tokens.view().slice(0, 4)?,
                cast_slice(&first_raw),
            )?;
            let can_graph = !self.has_streaming_bank
                && self.caps.mqa_sharedkv
                && self.cfg.n_heads == 16
                && self.cfg.head_dim == 256
                && start_pos + effective_depth <= self.mtp.dsa.topk
                && self.backend.as_graph().is_some();

            if can_graph {
                let pos_raw = [start_pos];
                self.backend.copy_h2d(
                    self.scratch.pos_dev.view().slice(0, 4)?,
                    cast_slice(&pos_raw),
                )?;
                let key = GraphKey::new(
                    (1u64 << 63)
                        | ((desc.session.get().get() & 0xFFFF_FFFF_FFFF) << 16)
                        | (u64::from(effective_depth) << 8)
                        | u64::from(desc.suppressed_mask.is_some()),
                );
                let backend_arc = Arc::clone(&self.backend);
                let graphs = backend_arc.as_graph().expect("checked above");
                if !graphs.replay(key)? {
                    let guard = graphs.capture(key)?;
                    self.enqueue_q2_draft_chain(
                        desc,
                        shadows,
                        start_pos,
                        kv_cap,
                        effective_depth,
                        true,
                    )?;
                    guard.finish()?;
                    let _ = graphs.replay(key)?;
                }
            } else {
                self.enqueue_q2_draft_chain(
                    desc,
                    shadows,
                    start_pos,
                    kv_cap,
                    effective_depth,
                    false,
                )?;
            }

            let out_bytes = u64::from(effective_depth) * 4;
            let mut tok_bytes = vec![0u8; (effective_depth as usize) * 4];
            self.backend.copy_d2h(
                self.scratch.step_tokens.view().slice(4, out_bytes)?,
                &mut tok_bytes,
            )?;
            let raw_drafts: &[u32] = cast_slice(&tok_bytes);
            let mut drafts = Vec::with_capacity(effective_depth as usize);
            for &id in raw_drafts {
                if id >= self.cfg.vocab_size {
                    return Err(CoreError::InvalidValue {
                        key: "mtp_draft_pick",
                        value: format!("out-of-range Q2 draft pick {id}"),
                    });
                }
                drafts.push(TokenId::new(id));
            }
            if let Some(sess) = self.sessions.get_mut(&desc.session) {
                sess.pos = start_pos + 1;
            }
            return Ok(drafts);
        }

        let mut drafts = Vec::with_capacity(effective_depth as usize);
        let mut cur_tok = desc.first;
        for step in 0..effective_depth {
            let next_tok =
                self.run_single_draft_step(desc, start_pos + step, kv_cap, cur_tok, step == 0)?;
            drafts.push(next_tok);
            cur_tok = next_tok;
        }
        // Only step 0 used real `(first, pending_h)` -> permanently commit `start_pos + 1`.
        // Temporary draft slots `start_pos + 1..start_pos + effective_depth` are overwritten
        // on `settle_after_verify` or the next draft step.
        if let Some(sess) = self.sessions.get_mut(&desc.session) {
            sess.pos = start_pos + 1;
        }
        Ok(drafts)
    }

    /// Commits `accepted` verified draft tokens into the MTP KV cache and updates
    /// `pending_h` to `target_hiddens[accepted]`.
    ///
    /// When `drafted_steps > 0`, GPU drafting already populated MTP KV slots
    /// `start_pos .. start_pos + drafted_steps`, so partial acceptances
    /// (`accepted < drafted_steps`) require zero cache-only catch-up work and
    /// full acceptance (`accepted == drafted_steps`) catches up only the single
    /// un-drafted token `drafted_steps - 1`.
    pub(crate) fn settle_after_verify(
        &mut self,
        session: SessionId,
        verified_drafts: &[TokenId],
        accepted: u32,
        drafted_steps: u32,
        target_hiddens_f32: DeviceView<'_>,
        tok_embeddings: DeviceView<'_>,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let cur_pos = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?
            .pos;

        if accepted > 0 {
            let kept = accepted as usize;
            if kept > verified_drafts.len() {
                return Err(CoreError::ShapeMismatch {
                    field: "mtp accepted drafts",
                    expected: verified_drafts.len() as u64,
                    got: u64::from(accepted),
                });
            }
            // `cur_pos = start_pos + 1`; GPU drafting already wrote slots
            // `[start_pos .. start_pos + drafted_steps)` so slots
            // `[cur_pos .. cur_pos + drafted_steps - 1)` are already present.
            let first_missing = drafted_steps.saturating_sub(1);
            if accepted > first_missing {
                let n_cu = accepted - first_missing;
                let catchup_pos = cur_pos + first_missing;
                let kv_cap = self.ensure_session_kv(session, catchup_pos + n_cu)?;
                self.ensure_scratch(n_cu)?;
                let raw_ids: Vec<u32> = verified_drafts[first_missing as usize..kept]
                    .iter()
                    .map(|t| t.get())
                    .collect();
                self.backend.copy_h2d(
                    self.scratch
                        .absorb_tokens
                        .view()
                        .slice(0, u64::from(n_cu) * 4)?,
                    cast_slice(&raw_ids),
                )?;
                ops::embed_f32(
                    self.backend.as_ref(),
                    EmbedF32Args {
                        rows: n_cu,
                        hidden: dim,
                    },
                    self.scratch.absorb_tokens.view(),
                    tok_embeddings,
                    self.scratch.absorb_embeds.view(),
                )?;
                let pair_bytes = u64::from(n_cu) * row_bytes;
                let h_off = u64::from(first_missing) * row_bytes;
                self.backend.copy_d2d(
                    self.scratch.absorb_hiddens.view().slice(0, pair_bytes)?,
                    target_hiddens_f32.slice(h_off, pair_bytes)?,
                )?;
                self.run_forward_from_absorb(session, n_cu, catchup_pos, kv_cap)?;
            }
            if let Some(sess) = self.sessions.get_mut(&session) {
                sess.pos = cur_pos + accepted;
            }
        }

        // Next `pending_h` is `target_hiddens[accepted]` (the last committed target row).
        let next_off = u64::from(accepted) * row_bytes;
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        self.backend.copy_d2d(
            sess.pending_h.view().slice(0, row_bytes)?,
            target_hiddens_f32.slice(next_off, row_bytes)?,
        )?;
        sess.has_pending_h = true;
        Ok(())
    }

    /// Runs sequential MTP drafting across `desc.sessions` in batched form (`rows = C`
    /// per draft step), reading MTP layer weights and 1-bit LM head shadows once per
    /// draft step across all sessions with zero mid-step host syncs.
    pub(crate) fn draft_blocks_batch(
        &mut self,
        desc: &DraftBlocksBatchDesc<'_>,
    ) -> CoreResult<Vec<Vec<TokenId>>> {
        let n_usize = desc.sessions.len();
        if n_usize == 0 {
            return Ok(Vec::new());
        }
        let n = u32::try_from(n_usize).map_err(|_| CoreError::InvalidValue {
            key: "sessions",
            value: "batch exceeds u32".to_owned(),
        })?;

        let mut start_positions = Vec::with_capacity(n_usize);
        let mut eff_depths = Vec::with_capacity(n_usize);
        for &(session, _first) in desc.sessions {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if !s.has_pending_h {
                return Err(CoreError::Unsupported {
                    what: "MTP draft before prefill",
                    backend: "nemochonk",
                });
            }
            let target_pos = s.pos + 1;
            let room = s.max_kv_cap.saturating_sub(target_pos + 1);
            let eff = desc.depth.min(self.mtp.depth).min(room);
            start_positions.push(s.pos);
            eff_depths.push(eff);
        }

        let first_depth = eff_depths[0];
        let uniform_depth = eff_depths.iter().all(|&d| d == first_depth);

        // Batched greedy PCA-256 draft path when all sessions share depth and are greedy.
        let all_greedy = desc
            .hints
            .is_none_or(|hs| hs.iter().all(|s| s.hint.sampling.is_greedy()));
        if uniform_depth
            && first_depth > 0
            && n_usize > 1
            && all_greedy
            && self.caps.batched_sessions
            && self.caps.pca_block_verify
            && let Some(pca) = desc.pca_head
        {
            let block_steps: Vec<shiso_core::model::BlockStep<'_>> = desc
                .sessions
                .iter()
                .enumerate()
                .map(|(i, &(session, first))| shiso_core::model::BlockStep {
                    session,
                    first,
                    hint: desc
                        .hints
                        .map_or_else(shiso_core::DraftHint::greedy, |hs| hs[i].hint),
                    proposal: &[],
                })
                .collect();
            if let Some(outcome) = self.draft_pca_to_window(&DraftPcaWindowDesc {
                steps: &block_steps,
                positions: &start_positions,
                depth: first_depth,
                draft_temp_scale: 1.0,
                tok_embeddings: desc.tok_embeddings,
                lm_head: desc.lm_head,
                lm_mx8: desc.lm_mx8,
                pca_head: pca,
                suppressed_mask: desc.suppressed_mask,
            })? {
                let stride = outcome.stride as usize;
                let total_u32 = n_usize * stride;
                let win_view = self.pca_verify_window_view()?;
                let mut raw_win = vec![0u32; total_u32];
                self.backend.copy_d2h(
                    win_view.slice(0, (total_u32 * 4) as u64)?,
                    bytemuck::cast_slice_mut(&mut raw_win),
                )?;
                let mut out = Vec::with_capacity(n_usize);
                for (b, &drafted) in outcome.lane_ks.iter().enumerate() {
                    let mut drafts = Vec::with_capacity(drafted as usize);
                    for d in 0..(drafted as usize) {
                        let id = raw_win[b * stride + 1 + d];
                        if id >= self.cfg.vocab_size {
                            return Err(CoreError::InvalidValue {
                                key: "mtp_draft_pick",
                                value: format!("out-of-range PCA batch draft pick {id}"),
                            });
                        }
                        drafts.push(TokenId::new(id));
                    }
                    out.push(drafts);
                }
                return Ok(out);
            }
        }

        if !uniform_depth
            || first_depth == 0
            || n_usize == 1
            || !self.caps.batched_sessions
            || !self.caps.lm_head_screen
            || desc.lm_shadows.is_none()
        {
            let mut out = Vec::with_capacity(n_usize);
            for (i, &(session, first)) in desc.sessions.iter().enumerate() {
                out.push(
                    self.draft_block(&DraftBlockDesc {
                        hint: desc
                            .hints
                            .map_or_else(shiso_core::DraftHint::greedy, |steps| steps[i].hint),
                        session,
                        first,
                        depth: desc.depth,
                        tok_embeddings: desc.tok_embeddings,
                        lm_head: desc.lm_head,
                        lm_mx8: desc.lm_mx8,
                        lm_shadows: desc.lm_shadows,
                        pca_head: desc.pca_head,
                        suppressed: desc.suppressed,
                        suppressed_mask: desc.suppressed_mask,
                    })?,
                );
            }
            return Ok(out);
        }

        let depth = first_depth;
        let shadows = desc.lm_shadows.expect("checked above");
        let mut kv_caps = Vec::with_capacity(n_usize);
        for (&(session, _), &start_pos) in desc.sessions.iter().zip(&start_positions) {
            kv_caps.push(self.ensure_session_kv(session, start_pos + depth)?);
        }
        self.ensure_scratch(n)?;
        self.scratch
            .ensure_batch_cap(&self.backend, &self.mtp, self.weights.layers.len(), n, n)?;

        let mut noise = Vec::new();
        for step in 0..depth {
            for (i, &pos) in start_positions.iter().enumerate() {
                let hint = desc
                    .hints
                    .map_or_else(shiso_core::DraftHint::greedy, |steps| steps[i].hint);
                noise.push(draft_noise(hint, pos + step));
            }
        }
        self.backend.copy_h2d(
            self.scratch
                .draft_noise
                .slice(0, u64::from(depth) * u64::from(n) * 16)?,
            cast_slice(&noise),
        )?;

        // Pack MTP KV + indexer K pointers for all layers and all `n` sessions in one call.
        let session_ids: Vec<SessionId> = desc.sessions.iter().map(|(s, _)| *s).collect();
        self.pack_layer_ptrs(&session_ids)?;

        let first_raw: Vec<u32> = desc.sessions.iter().map(|(_, t)| t.get()).collect();
        let step_tokens = self
            .scratch
            .batch_step_tokens
            .as_ref()
            .expect("allocated by ensure_batch_cap");
        self.backend.copy_h2d(
            step_tokens.slice(0, u64::from(n) * 4)?,
            cast_slice(&first_raw),
        )?;

        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let has_suppressed = u32::from(desc.suppressed_mask.is_some());

        for step in 0..depth {
            let mut row_meta_host = Vec::with_capacity(n_usize);
            for s_idx in 0..n_usize {
                row_meta_host.push(BatchRowMeta {
                    sess_idx: u32::try_from(s_idx).expect("n_usize validated <= u32"),
                    pos: start_positions[s_idx] + step,
                    kv_cap: kv_caps[s_idx],
                    row_in_sess: 0,
                });
            }
            let row_meta_buf = self
                .scratch
                .batch_row_meta
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            self.backend.copy_h2d(
                row_meta_buf.slice(0, (n_usize * size_of::<BatchRowMeta>()) as u64)?,
                cast_slice(&row_meta_host),
            )?;

            let tok_in = self
                .scratch
                .batch_step_tokens
                .as_ref()
                .expect("allocated")
                .slice(u64::from(step) * u64::from(n) * 4, u64::from(n) * 4)?;
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args {
                    rows: n,
                    hidden: dim,
                },
                tok_in,
                desc.tok_embeddings,
                self.scratch.step_embed.view(),
            )?;

            if step == 0 {
                for (s_idx, &(session, _)) in desc.sessions.iter().enumerate() {
                    let pending_view = self
                        .sessions
                        .get(&session)
                        .ok_or(CoreError::UnknownSession(session))?
                        .pending_h
                        .view();
                    self.backend.copy_d2d(
                        self.scratch
                            .step_hidden
                            .view()
                            .slice((s_idx as u64) * row_bytes, row_bytes)?,
                        pending_view.slice(0, row_bytes)?,
                    )?;
                }
            } else {
                self.backend.copy_d2d(
                    self.scratch
                        .step_hidden
                        .view()
                        .slice(0, u64::from(n) * row_bytes)?,
                    self.scratch
                        .step_out_h
                        .view()
                        .slice(0, u64::from(n) * row_bytes)?,
                )?;
            }

            self.run_forward_batched(&session_ids, &row_meta_host, true)?;

            // Screen + refine in chunks of up to `Q1_BATCH_MAX_ROWS` (4) rows per pass over `q1`.
            let mask_view = desc
                .suppressed_mask
                .unwrap_or_else(|| self.scratch.dummy_mask.view());
            let cand_ids = self
                .scratch
                .batch_cand_ids
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            let part_val = self
                .scratch
                .batch_part_val
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            let part_idx = self
                .scratch
                .batch_part_idx
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            let step_tokens = self
                .scratch
                .batch_step_tokens
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            let mut done = 0u32;
            while done < n {
                let cr = (n - done).min(Q1_BATCH_MAX_ROWS);
                let x_slice = self
                    .scratch
                    .step_out_h
                    .slice(u64::from(done) * row_bytes, u64::from(cr) * row_bytes)?;
                ops::lm_head_q1_draft_batch(
                    self.backend.as_ref(),
                    LmScreenArgs {
                        rows: cr,
                        vocab: self.cfg.vocab_size,
                        in_dim: dim,
                        has_suppressed,
                    },
                    (step + 1) * n + done,
                    &LmHeadQ1DraftBatchViews {
                        noise: self
                            .scratch
                            .draft_noise
                            .slice(u64::from(step * n + done) * 16, u64::from(cr) * 16)?,
                        x: x_slice,
                        w_bf16: desc.lm_head,
                        q1: shadows.q2.view(),
                        s1_row: shadows.s2.view(),
                        suppressed_mask: mask_view,
                        cand_ids: cand_ids.view(),
                        part_val: part_val.view(),
                        part_idx: part_idx.view(),
                        step_tokens: step_tokens.view(),
                    },
                )?;
                done += cr;
            }
        }

        let total_drafts = (depth as usize) * n_usize;
        let mut tok_bytes = vec![0u8; total_drafts * 4];
        let step_tokens = self
            .scratch
            .batch_step_tokens
            .as_ref()
            .expect("allocated by ensure_batch_cap");
        self.backend.copy_d2h(
            step_tokens.slice(u64::from(n) * 4, (total_drafts * 4) as u64)?,
            &mut tok_bytes,
        )?;
        let raw_drafts: &[u32] = cast_slice(&tok_bytes);

        let mut per_sess: Vec<Vec<TokenId>> = (0..n_usize)
            .map(|_| Vec::with_capacity(depth as usize))
            .collect();
        for step in 0..(depth as usize) {
            for s_idx in 0..n_usize {
                let id = raw_drafts[step * n_usize + s_idx];
                if id >= self.cfg.vocab_size {
                    return Err(CoreError::InvalidValue {
                        key: "mtp_draft_pick",
                        value: format!("out-of-range batched Q1 draft pick {id}"),
                    });
                }
                per_sess[s_idx].push(TokenId::new(id));
            }
        }

        // Only step 0 used real `(first, pending_h)` -> commit `start_pos + 1` per session.
        for (&(session, _), &start_pos) in desc.sessions.iter().zip(&start_positions) {
            if let Some(sess) = self.sessions.get_mut(&session) {
                sess.pos = start_pos + 1;
            }
        }
        Ok(per_sess)
    }

    /// Commits accepted draft tokens across multiple sessions in one batched MTP absorb pass
    /// and updates every session's `pending_h` to its last committed target hidden row.
    pub(crate) fn settle_after_verify_batch(
        &mut self,
        entries: &[MtpSettleEntry<'_>],
        target_hiddens_f32: DeviceView<'_>,
        tok_embeddings: DeviceView<'_>,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;

        // Tuple: `(entry_idx, session, cur_pos, first_missing, n_cu)`.
        let mut absorbing: Vec<(usize, SessionId, u32, u32, u32)> = Vec::new();
        let mut total_absorb = 0u32;
        for (idx, entry) in entries.iter().enumerate() {
            let s = self
                .sessions
                .get(&entry.session)
                .ok_or(CoreError::UnknownSession(entry.session))?;
            if (entry.accepted as usize) > entry.verified_drafts.len() {
                return Err(CoreError::ShapeMismatch {
                    field: "mtp accepted drafts",
                    expected: entry.verified_drafts.len() as u64,
                    got: u64::from(entry.accepted),
                });
            }
            let first_missing = entry.drafted_steps.saturating_sub(1);
            if entry.accepted > first_missing {
                let n_cu = entry.accepted - first_missing;
                absorbing.push((idx, entry.session, s.pos, first_missing, n_cu));
                total_absorb = total_absorb.saturating_add(n_cu);
            }
        }

        if total_absorb > 0 {
            if self.caps.batched_sessions && absorbing.len() > 1 {
                let n_abs =
                    u32::try_from(absorbing.len()).map_err(|_| CoreError::InvalidValue {
                        key: "absorbing",
                        value: "absorbing session count exceeds u32".to_owned(),
                    })?;
                let mut kv_caps = Vec::with_capacity(absorbing.len());
                let mut abs_sessions = Vec::with_capacity(absorbing.len());
                for &(_entry_idx, session, cur_pos, first_missing, n_cu) in &absorbing {
                    kv_caps.push(self.ensure_session_kv(session, cur_pos + first_missing + n_cu)?);
                    abs_sessions.push(session);
                }
                self.ensure_scratch(total_absorb)?;
                self.scratch.ensure_batch_cap(
                    &self.backend,
                    &self.mtp,
                    self.weights.layers.len(),
                    n_abs,
                    total_absorb,
                )?;
                self.pack_layer_ptrs(&abs_sessions)?;

                let mut raw_ids = Vec::with_capacity(total_absorb as usize);
                let mut row_meta_host = Vec::with_capacity(total_absorb as usize);
                let mut dst_row = 0u32;
                for (s_idx, &(entry_idx, _session, cur_pos, first_missing, n_cu)) in
                    absorbing.iter().enumerate()
                {
                    let entry = &entries[entry_idx];
                    for r in 0..n_cu {
                        let idx_r = first_missing + r;
                        raw_ids.push(entry.verified_drafts[idx_r as usize].get());
                        row_meta_host.push(BatchRowMeta {
                            sess_idx: u32::try_from(s_idx).expect("n_abs validated <= u32"),
                            pos: cur_pos + idx_r,
                            kv_cap: kv_caps[s_idx],
                            row_in_sess: r,
                        });
                    }
                    let copy_bytes = u64::from(n_cu) * row_bytes;
                    self.backend.copy_d2d(
                        self.scratch
                            .absorb_hiddens
                            .view()
                            .slice(u64::from(dst_row) * row_bytes, copy_bytes)?,
                        target_hiddens_f32.slice(
                            u64::from(entry.row_start + first_missing) * row_bytes,
                            copy_bytes,
                        )?,
                    )?;
                    dst_row += n_cu;
                }
                self.backend.copy_h2d(
                    self.scratch
                        .absorb_tokens
                        .view()
                        .slice(0, u64::from(total_absorb) * 4)?,
                    cast_slice(&raw_ids),
                )?;
                let row_meta_buf = self
                    .scratch
                    .batch_row_meta
                    .as_ref()
                    .expect("allocated by ensure_batch_cap");
                self.backend.copy_h2d(
                    row_meta_buf
                        .slice(0, (row_meta_host.len() * size_of::<BatchRowMeta>()) as u64)?,
                    cast_slice(&row_meta_host),
                )?;
                ops::embed_f32(
                    self.backend.as_ref(),
                    EmbedF32Args {
                        rows: total_absorb,
                        hidden: dim,
                    },
                    self.scratch.absorb_tokens.view(),
                    tok_embeddings,
                    self.scratch.absorb_embeds.view(),
                )?;
                self.run_forward_batched(&abs_sessions, &row_meta_host, false)?;
            } else {
                // Single absorbing session or non-batched backend: reuse single-session settle.
                for entry in entries {
                    let block_rows = (entry.verified_drafts.len() as u64) + 1;
                    let h_slice = target_hiddens_f32.slice(
                        u64::from(entry.row_start) * row_bytes,
                        block_rows * row_bytes,
                    )?;
                    self.settle_after_verify(
                        entry.session,
                        entry.verified_drafts,
                        entry.accepted,
                        entry.drafted_steps,
                        h_slice,
                        tok_embeddings,
                    )?;
                }
                return Ok(());
            }
        }

        // Advance every session's MTP `pos` and update `pending_h` to
        // `target_hiddens[row_start + accepted]`.
        for entry in entries {
            let next_off = u64::from(entry.row_start + entry.accepted) * row_bytes;
            let sess = self
                .sessions
                .get_mut(&entry.session)
                .ok_or(CoreError::UnknownSession(entry.session))?;
            sess.pos += entry.accepted;
            self.backend.copy_d2d(
                sess.pending_h.view().slice(0, row_bytes)?,
                target_hiddens_f32.slice(next_off, row_bytes)?,
            )?;
            sess.has_pending_h = true;
        }
        Ok(())
    }

    /// Absorbs one batched 1-token-per-session decode pass into MTP KV caches.
    pub(crate) fn absorb_decode_batch(
        &mut self,
        sessions: &[SessionId],
        embeds_f32: DeviceView<'_>,
        target_hiddens_f32: DeviceView<'_>,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let mut absorbing: Vec<(usize, SessionId, u32)> = Vec::new();
        for (idx, &session) in sessions.iter().enumerate() {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if s.has_pending_h {
                absorbing.push((idx, session, s.pos));
            }
        }

        if !absorbing.is_empty() {
            if self.caps.batched_sessions && absorbing.len() > 1 {
                let n_abs =
                    u32::try_from(absorbing.len()).map_err(|_| CoreError::InvalidValue {
                        key: "absorbing",
                        value: "absorbing session count exceeds u32".to_owned(),
                    })?;
                let mut kv_caps = Vec::with_capacity(absorbing.len());
                let mut abs_sessions = Vec::with_capacity(absorbing.len());
                for &(_idx, session, cur_pos) in &absorbing {
                    kv_caps.push(self.ensure_session_kv(session, cur_pos + 1)?);
                    abs_sessions.push(session);
                }
                self.ensure_scratch(n_abs)?;
                self.scratch.ensure_batch_cap(
                    &self.backend,
                    &self.mtp,
                    self.weights.layers.len(),
                    n_abs,
                    n_abs,
                )?;
                self.pack_layer_ptrs(&abs_sessions)?;

                let mut row_meta_host = Vec::with_capacity(absorbing.len());
                for (s_idx, &(row_idx, session, cur_pos)) in absorbing.iter().enumerate() {
                    let pending_view = self
                        .sessions
                        .get(&session)
                        .ok_or(CoreError::UnknownSession(session))?
                        .pending_h
                        .view();
                    self.backend.copy_d2d(
                        self.scratch
                            .absorb_embeds
                            .view()
                            .slice((s_idx as u64) * row_bytes, row_bytes)?,
                        embeds_f32.slice((row_idx as u64) * row_bytes, row_bytes)?,
                    )?;
                    self.backend.copy_d2d(
                        self.scratch
                            .absorb_hiddens
                            .view()
                            .slice((s_idx as u64) * row_bytes, row_bytes)?,
                        pending_view.slice(0, row_bytes)?,
                    )?;
                    row_meta_host.push(BatchRowMeta {
                        sess_idx: u32::try_from(s_idx).expect("n_abs validated <= u32"),
                        pos: cur_pos,
                        kv_cap: kv_caps[s_idx],
                        row_in_sess: 0,
                    });
                }
                let row_meta_buf = self
                    .scratch
                    .batch_row_meta
                    .as_ref()
                    .expect("allocated by ensure_batch_cap");
                self.backend.copy_h2d(
                    row_meta_buf
                        .slice(0, (row_meta_host.len() * size_of::<BatchRowMeta>()) as u64)?,
                    cast_slice(&row_meta_host),
                )?;
                self.run_forward_batched(&abs_sessions, &row_meta_host, false)?;
                for &(_idx, session, cur_pos) in &absorbing {
                    if let Some(sess) = self.sessions.get_mut(&session) {
                        sess.pos = cur_pos + 1;
                    }
                }
            } else {
                for (row_idx, &session) in sessions.iter().enumerate() {
                    let off = (row_idx as u64) * row_bytes;
                    self.absorb_after_target_pass(
                        session,
                        embeds_f32.slice(off, row_bytes)?,
                        target_hiddens_f32.slice(off, row_bytes)?,
                        1,
                    )?;
                }
                return Ok(());
            }
        }

        for (row_idx, &session) in sessions.iter().enumerate() {
            let off = (row_idx as u64) * row_bytes;
            let sess = self
                .sessions
                .get_mut(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            self.backend.copy_d2d(
                sess.pending_h.view().slice(0, row_bytes)?,
                target_hiddens_f32.slice(off, row_bytes)?,
            )?;
            sess.has_pending_h = true;
        }
        Ok(())
    }

    fn pack_layer_ptrs(&self, sessions: &[SessionId]) -> CoreResult<()> {
        let pack = self.backend.as_pointers().ok_or(CoreError::Unsupported {
            what: "PointerPack for batched MTP",
            backend: "nemochonk",
        })?;
        let n_layers = self.weights.layers.len();
        let n_sess = sessions.len();
        let mut views = Vec::with_capacity(n_layers * 2 * n_sess);
        for layer_idx in 0..n_layers {
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.layers[layer_idx].kv_cache.view());
            }
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.layers[layer_idx].idx_k_cache.view());
            }
        }
        let ptrs_buf = self
            .scratch
            .batch_ptrs
            .as_ref()
            .expect("allocated by ensure_batch_cap");
        let want_bytes = (views.len() as u64) * shiso_core::DEVICE_POINTER_BYTES;
        pack.pack_pointers(ptrs_buf.slice(0, want_bytes)?, &views)
    }

    fn run_forward_batched(
        &mut self,
        sessions: &[SessionId],
        row_meta_host: &[BatchRowMeta],
        draft_step: bool,
    ) -> CoreResult<()> {
        let rows = u32::try_from(row_meta_host.len()).map_err(|_| CoreError::InvalidValue {
            key: "rows",
            value: "row count exceeds u32".to_owned(),
        })?;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;

        let (embed_view, hidden_view) = if draft_step {
            (
                self.scratch.step_embed.view(),
                self.scratch.step_hidden.view(),
            )
        } else {
            (
                self.scratch.absorb_embeds.view(),
                self.scratch.absorb_hiddens.view(),
            )
        };
        if let (Some(norm_e), Some(norm_h)) = (&self.weights.norm_e, &self.weights.norm_h) {
            ops::mtp_fuse_norm(
                self.backend.as_ref(),
                NormArgs { rows, dim: d, eps },
                &MtpFuseNormViews {
                    embed: embed_view,
                    hidden: hidden_view,
                    norm_e: norm_e.view(),
                    norm_h: norm_h.view(),
                    out: self.scratch.fused.view(),
                },
            )?;
        } else {
            let row_bytes = u64::from(d) * 4;
            for r in 0..u64::from(rows) {
                self.backend.copy_d2d(
                    self.scratch
                        .fused
                        .view()
                        .slice(r * 2 * row_bytes, row_bytes)?,
                    embed_view.slice(r * row_bytes, row_bytes)?,
                )?;
                self.backend.copy_d2d(
                    self.scratch
                        .fused
                        .view()
                        .slice((r * 2 + 1) * row_bytes, row_bytes)?,
                    hidden_view.slice(r * row_bytes, row_bytes)?,
                )?;
            }
        }
        self.mtp_linear_opt_mx8(
            LinearArgs {
                rows,
                in_dim: 2 * d,
                out_dim: d,
            },
            self.scratch.fused.view(),
            self.weights.linear.view(),
            self.weights.mx8_linear.as_ref(),
            self.scratch.residual.view(),
        )?;

        let n_layers = self.weights.layers.len();
        for layer_idx in 0..n_layers {
            let need_layer_out = draft_step || layer_idx + 1 < n_layers;
            self.run_mtp_layer_batched(sessions, row_meta_host, layer_idx, need_layer_out)?;
        }

        if draft_step {
            ops::rmsnorm_bf16(
                self.backend.as_ref(),
                NormArgs { rows, dim: d, eps },
                self.scratch.residual.view(),
                self.weights.final_norm.view(),
                self.scratch.step_out_h.view(),
            )?;
        }
        Ok(())
    }

    fn run_mtp_layer_batched(
        &mut self,
        sessions: &[SessionId],
        row_meta_host: &[BatchRowMeta],
        layer_idx: usize,
        need_layer_out: bool,
    ) -> CoreResult<()> {
        let rows = u32::try_from(row_meta_host.len()).map_err(|_| CoreError::InvalidValue {
            key: "rows",
            value: "row count exceeds u32".to_owned(),
        })?;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let count = rows * d;
        let row_bytes = u64::from(d) * 4;

        let mut forked_moe_side = false;
        let mut routed_up_done = false;
        if need_layer_out && self.mtp.shortcut_moe {
            if rows <= ops::V8_BATCH_MAX_ROWS
                && self.caps.fused_mega
                && self.caps.linear_v8
                && let MtpFfnWeights::Moe(moe_w) = &self.weights.layers[layer_idx].ffn
                && let Some(sc_norm) = &moe_w.shortcut_pre_norm
                && let Some(compacted) = moe_w.bank.compacted()
                && let Some(moe_cfg) = &self.cfg.moe
                && moe_cfg.expert_latent_dim <= 768
                && moe_cfg.expert_latent_dim.is_multiple_of(32)
            {
                let ne = moe_cfg.num_experts;
                let top_k = moe_cfg.num_experts_per_tok;
                let ld = moe_cfg.expert_latent_dim;
                let eh = moe_cfg.expert_hidden_dim;
                let total_pairs = rows * top_k;
                let use_split_dec = self.caps.moe_split_dec
                    && (2..=32).contains(&rows)
                    && compacted.w1_sc2_u64.is_some()
                    && ne <= 512
                    && eh == 4096
                    && ld == 768
                    && total_pairs <= 256;
                ops::rmsnorm_bf16(
                    self.backend.as_ref(),
                    NormArgs { rows, dim: d, eps },
                    self.scratch.residual.view(),
                    sc_norm.view(),
                    self.scratch.routed_in.view(),
                )?;
                self.backend.fork()?;
                if use_split_dec {
                    let w1_sc2 = compacted.w1_sc2_u64.as_ref().expect("checked");
                    let max_tiles = total_pairs.clamp(1, 256);
                    self.backend.set_branch_priority_high(true);
                    if self.caps.bf16_p12
                        && let (Some(pg), Some(pd)) =
                            (moe_w.p12_gate.as_ref(), moe_w.p12_down.as_ref())
                    {
                        ops::bf16_p12_soa_tc_dual(
                            self.backend.as_ref(),
                            rows,
                            ne,
                            ld,
                            &Bf16P12DualViews {
                                x: self.scratch.routed_in.view(),
                                wg_tiles: pg.tiles.view(),
                                wg_meta: pg.meta.view(),
                                wg_fb: moe_w.gate_down_slice(0)?,
                                yg: self.scratch.router_logits.view(),
                                wd_tiles: pd.tiles.view(),
                                wd_meta: pd.meta.view(),
                                wd_fb: moe_w.gate_down_slice(1)?,
                                yd: self.scratch.moe_latent_in.view(),
                            },
                        )?;
                    } else {
                        ops::linear_bf16_split2(
                            self.backend.as_ref(),
                            LinearSplit2Args {
                                rows,
                                in_dim: d,
                                d0: ne,
                                d1: ld,
                            },
                            self.scratch.routed_in.view(),
                            moe_w.w_gate_down.view(),
                            self.scratch.router_logits.view(),
                            self.scratch.moe_latent_in.view(),
                        )?;
                    }
                    ops::moe_route_sigmoid_bias(
                        self.backend.as_ref(),
                        MoeRouteArgs {
                            rows,
                            n_experts: ne,
                            top_k,
                            routed_scale: moe_cfg.routed_scale,
                        },
                        self.scratch.router_logits.view(),
                        moe_w.router_biases.view(),
                        self.scratch.topk_ids.view(),
                        self.scratch.topk_weights.view(),
                    )?;
                    let d_num_uniq = self.scratch.moe_dec_meta.slice(0, 256)?;
                    let uniq_ids = self.scratch.moe_dec_meta.slice(256, 1024)?;
                    let uniq_offs = self.scratch.moe_dec_meta.slice(1280, 1024)?;
                    let uniq_cnts = self.scratch.moe_dec_meta.slice(2304, 1024)?;
                    let d_num_tiles = self.scratch.moe_dec_meta.slice(3328, 256)?;
                    let tile_ids = self.scratch.moe_dec_meta.slice(3584, 1024)?;
                    let tile_offs = self.scratch.moe_dec_meta.slice(4608, 1024)?;
                    let tile_cnts = self.scratch.moe_dec_meta.slice(5632, 1024)?;
                    let gather_tok = self.scratch.moe_dec_meta.slice(6656, 1024)?;
                    let gather_wt = self.scratch.moe_dec_meta.slice(7680, 1024)?;
                    let split_args = MoeSplitDecArgs {
                        rows,
                        top_k,
                        n_experts: ne,
                        hidden_dim: eh,
                        latent_dim: ld,
                        split_k: 8,
                        max_tiles,
                        clamp_scale: self.cfg.clamped_relu2_scale,
                    };
                    ops::moe_plan_dedup_tiles(
                        self.backend.as_ref(),
                        split_args,
                        &MoePlanDedupViews {
                            topk_ids: self.scratch.topk_ids.view(),
                            topk_weights: self.scratch.topk_weights.view(),
                            d_num_uniq,
                            uniq_ids,
                            uniq_offs,
                            uniq_cnts,
                            d_num_tiles,
                            tile_ids,
                            tile_offs,
                            tile_cnts,
                            gather_tok,
                            gather_wt,
                            out_accum_f32: self.scratch.moe_latent_out.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(rows >= 15);
                    ops::moe_w1_n768_2np(
                        self.backend.as_ref(),
                        split_args,
                        &MoeW1N768Views {
                            x_latent_f32: self.scratch.moe_latent_in.view(),
                            d_num_uniq,
                            uniq_ids,
                            uniq_offs,
                            uniq_cnts,
                            gather_tok,
                            w1_data: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            w1_sc2_u64: w1_sc2.view(),
                            inter_out: self.scratch.moe_dec_inter.view(),
                            act_mask_u8: self.scratch.moe_dec_mask.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(false);
                    ops::moe_w2_lean128(
                        self.backend.as_ref(),
                        split_args,
                        &MoeW2Lean128Views {
                            inter_in: self.scratch.moe_dec_inter.view(),
                            act_mask: self.scratch.moe_dec_mask.view(),
                            d_num_tiles,
                            tile_ids,
                            tile_offs,
                            tile_cnts,
                            gather_tok,
                            gather_wt,
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            w2_sc4_pk: compacted.w2_sc4_pk.as_ref().map(DeviceBuffer::view),
                            w2_sc4_meta: compacted.w2_sc4_meta.as_ref().map(DeviceBuffer::view),
                            out_accum_f32: self.scratch.moe_latent_out.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(true);
                    ops::rmsnorm_bf16(
                        self.backend.as_ref(),
                        NormArgs { rows, dim: ld, eps },
                        self.scratch.moe_latent_out.view(),
                        moe_w.routed_expert_norm.view(),
                        self.scratch.moe_latent_normed.view(),
                    )?;
                    if self.caps.bf16_p12
                        && let Some(pu) = moe_w.p12_up.as_ref()
                    {
                        ops::bf16_p12_soa_tc_k768(
                            self.backend.as_ref(),
                            rows,
                            d,
                            self.scratch.moe_latent_normed.view(),
                            pu,
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    } else {
                        ops::linear_bf16_v8(
                            self.backend.as_ref(),
                            LinearArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                            },
                            self.scratch.moe_latent_normed.view(),
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    }
                    self.backend.set_branch_priority_high(false);
                    routed_up_done = true;
                } else {
                    let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                    let k_splits = if rows == 1 {
                        MOE_W1W2_K_SPLITS_MAX
                    } else {
                        6u32.min(MOE_W1W2_K_SPLITS_MAX)
                    };
                    ops::linear_bf16_split2(
                        self.backend.as_ref(),
                        LinearSplit2Args {
                            rows,
                            in_dim: d,
                            d0: ne,
                            d1: ld,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.w_gate_down.view(),
                        self.scratch.router_logits.view(),
                        self.scratch.moe_latent_in.view(),
                    )?;
                    ops::moe_route_sigmoid_bias(
                        self.backend.as_ref(),
                        MoeRouteArgs {
                            rows,
                            n_experts: ne,
                            top_k,
                            routed_scale: moe_cfg.routed_scale,
                        },
                        self.scratch.router_logits.view(),
                        moe_w.router_biases.view(),
                        self.scratch.topk_ids.view(),
                        self.scratch.topk_weights.view(),
                    )?;
                    ops::moe_plan_groups(
                        self.backend.as_ref(),
                        MoePlanArgs {
                            rows,
                            top_k,
                            n_experts: ne,
                            max_items,
                        },
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_sorted_pairs.view(),
                        self.scratch.moe_work_items.view(),
                        self.scratch.moe_num_items.view(),
                    )?;
                    ops::moe_mxfp4_w1w2_fused(
                        self.backend.as_ref(),
                        MoeW1W2FusedArgs {
                            rows,
                            top_k,
                            in_dim: ld,
                            out_dim: ld,
                            orig_k_blocks: eh / 32,
                            k_splits,
                            clamp_scale: self.cfg.clamped_relu2_scale,
                        },
                        max_items,
                        &MoeW1W2FusedViews {
                            input: self.scratch.moe_latent_in.view(),
                            w1_compact: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            live_blk_idx: compacted.live_blk_idx.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            slots_part: self.scratch.moe_w2_slots.view(),
                        },
                    )?;
                    ops::moe_reduce_topk_split(
                        self.backend.as_ref(),
                        MoeReduceSplitArgs {
                            rows,
                            top_k,
                            dim: ld,
                            k_splits,
                        },
                        self.scratch.moe_w2_slots.view(),
                        self.scratch.topk_weights.view(),
                        self.scratch.moe_latent_out.view(),
                    )?;
                }
                self.backend.resume()?;
                forked_moe_side = true;
            } else {
                self.backend.copy_d2d(
                    self.scratch
                        .shortcut_in
                        .view()
                        .slice(0, u64::from(rows) * row_bytes)?,
                    self.scratch
                        .residual
                        .view()
                        .slice(0, u64::from(rows) * row_bytes)?,
                )?;
            }
        }

        ops::rmsnorm_bf16(
            self.backend.as_ref(),
            NormArgs { rows, dim: d, eps },
            self.scratch.residual.view(),
            self.weights.layers[layer_idx].attn_norm.view(),
            self.scratch.normed.view(),
        )?;

        self.run_mtp_sparse_mqa_batched(sessions, row_meta_host, layer_idx, need_layer_out)?;

        if !need_layer_out {
            return Ok(());
        }

        ops::add_f32(
            self.backend.as_ref(),
            count,
            self.scratch.residual.view(),
            self.scratch.mqa_proj_out.view(),
            self.scratch.residual.view(),
        )?;
        ops::rmsnorm_bf16(
            self.backend.as_ref(),
            NormArgs { rows, dim: d, eps },
            self.scratch.residual.view(),
            self.weights.layers[layer_idx].ffn_norm.view(),
            self.scratch.normed.view(),
        )?;

        match &self.weights.layers[layer_idx].ffn {
            MtpFfnWeights::Dense(dense) => {
                let h = self.cfg.hidden_dim;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: h,
                    },
                    self.scratch.normed.view(),
                    dense.w1.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                ops::clamped_relu2_f32(
                    self.backend.as_ref(),
                    rows * h,
                    self.cfg.clamped_relu2_scale,
                    self.scratch.ffn_hidden.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: h,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    dense.w2.view(),
                    self.scratch.ffn_out.view(),
                )?;
                ops::add_f32(
                    self.backend.as_ref(),
                    count,
                    self.scratch.residual.view(),
                    self.scratch.ffn_out.view(),
                    self.scratch.residual.view(),
                )?;
            }
            MtpFfnWeights::Moe(moe_w) => {
                let moe_cfg = self
                    .cfg
                    .moe
                    .as_ref()
                    .ok_or_else(|| CoreError::ConfigMissing {
                        key: "moe".to_owned(),
                    })?;
                let eh = moe_cfg.expert_hidden_dim;
                let ld = moe_cfg.expert_latent_dim;
                if forked_moe_side {
                    if let Some(mx8_w1) = &moe_w.mx8_shared_w1 {
                        ops::linear_mxfp8_relu2(
                            self.backend.as_ref(),
                            LinearRelu2Args {
                                rows,
                                in_dim: d,
                                out_dim: eh,
                                clamp_scale: self.cfg.clamped_relu2_scale,
                            },
                            self.scratch.normed.view(),
                            mx8_w1,
                            self.scratch.ffn_hidden.view(),
                        )?;
                    } else {
                        ops::linear_bf16_v8_relu2(
                            self.backend.as_ref(),
                            LinearRelu2Args {
                                rows,
                                in_dim: d,
                                out_dim: eh,
                                clamp_scale: self.cfg.clamped_relu2_scale,
                            },
                            self.scratch.normed.view(),
                            moe_w.shared_w1.view(),
                            self.scratch.ffn_hidden.view(),
                        )?;
                    }
                    self.mtp_linear_opt_mx8(
                        LinearArgs {
                            rows,
                            in_dim: eh,
                            out_dim: d,
                        },
                        self.scratch.ffn_hidden.view(),
                        moe_w.shared_w2.view(),
                        moe_w.mx8_shared_w2.as_ref(),
                        self.scratch.ffn_out.view(),
                    )?;
                    self.backend.join()?;
                    if !routed_up_done {
                        ops::rmsnorm_bf16(
                            self.backend.as_ref(),
                            NormArgs { rows, dim: ld, eps },
                            self.scratch.moe_latent_out.view(),
                            moe_w.routed_expert_norm.view(),
                            self.scratch.moe_latent_normed.view(),
                        )?;
                        self.mtp_linear(
                            LinearArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                            },
                            self.scratch.moe_latent_normed.view(),
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    }
                    ops::add3_f32(
                        self.backend.as_ref(),
                        count,
                        self.scratch.residual.view(),
                        self.scratch.moe_routed_out.view(),
                        self.scratch.ffn_out.view(),
                        self.scratch.residual.view(),
                    )?;
                    return Ok(());
                }
                if let Some(sc_norm) = &moe_w.shortcut_pre_norm {
                    ops::rmsnorm_bf16(
                        self.backend.as_ref(),
                        NormArgs { rows, dim: d, eps },
                        self.scratch.shortcut_in.view(),
                        sc_norm.view(),
                        self.scratch.routed_in.view(),
                    )?;
                } else {
                    self.backend.copy_d2d(
                        self.scratch
                            .routed_in
                            .view()
                            .slice(0, u64::from(rows) * row_bytes)?,
                        self.scratch
                            .normed
                            .view()
                            .slice(0, u64::from(rows) * row_bytes)?,
                    )?;
                }
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: eh,
                    },
                    self.scratch.normed.view(),
                    moe_w.shared_w1.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                ops::clamped_relu2_f32(
                    self.backend.as_ref(),
                    rows * eh,
                    self.cfg.clamped_relu2_scale,
                    self.scratch.ffn_hidden.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: eh,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    moe_w.shared_w2.view(),
                    self.scratch.ffn_out.view(),
                )?;
                let ne = moe_cfg.num_experts;
                let top_k = moe_cfg.num_experts_per_tok;
                if rows <= 4 && self.caps.linear_v8 {
                    ops::linear_bf16_split2(
                        self.backend.as_ref(),
                        LinearSplit2Args {
                            rows,
                            in_dim: d,
                            d0: ne,
                            d1: ld,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.w_gate_down.view(),
                        self.scratch.router_logits.view(),
                        self.scratch.moe_latent_in.view(),
                    )?;
                } else {
                    ops::linear_bf16_direct(
                        self.backend.as_ref(),
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: ne,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.gate_down_slice(0)?,
                        self.scratch.router_logits.view(),
                    )?;
                    self.mtp_linear(
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: ld,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.gate_down_slice(1)?,
                        self.scratch.moe_latent_in.view(),
                    )?;
                }
                ops::moe_route_sigmoid_bias(
                    self.backend.as_ref(),
                    MoeRouteArgs {
                        rows,
                        n_experts: ne,
                        top_k,
                        routed_scale: moe_cfg.routed_scale,
                    },
                    self.scratch.router_logits.view(),
                    moe_w.router_biases.view(),
                    self.scratch.topk_ids.view(),
                    self.scratch.topk_weights.view(),
                )?;
                let w1_args = MoeW1Args {
                    rows,
                    top_k,
                    in_dim: ld,
                    out_dim: eh,
                    clamp_scale: self.cfg.clamped_relu2_scale,
                };
                let w2_args = MoeW2Args {
                    rows,
                    top_k,
                    in_dim: eh,
                    out_dim: ld,
                };
                if let Some(compacted) = moe_w.bank.compacted()
                    && self.caps.moe_compact_sparse
                {
                    let total_pairs = rows * top_k;
                    let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                    let mask_words = eh.div_ceil(32);
                    ops::moe_plan_groups(
                        self.backend.as_ref(),
                        MoePlanArgs {
                            rows,
                            top_k,
                            n_experts: ne,
                            max_items,
                        },
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_sorted_pairs.view(),
                        self.scratch.moe_work_items.view(),
                        self.scratch.moe_num_items.view(),
                    )?;
                    ops::moe_mxfp4_w1_compact_grouped(
                        self.backend.as_ref(),
                        MoeW1CompactArgs {
                            rows,
                            top_k,
                            in_dim: ld,
                            max_out_dim: eh,
                            mask_words,
                            clamp_scale: self.cfg.clamped_relu2_scale,
                        },
                        compacted.max_live,
                        max_items,
                        &MoeW1CompactViews {
                            input: self.scratch.moe_latent_in.view(),
                            w1_compact: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            act_out: self.scratch.moe_act.view(),
                            act_mask: self.scratch.moe_act_mask.view(),
                        },
                    )?;
                    ops::moe_mxfp4_w2_colmajor_sparse(
                        self.backend.as_ref(),
                        MoeW2SparseArgs {
                            rows,
                            top_k,
                            max_in_dim: eh,
                            out_dim: ld,
                            orig_k_blocks: eh / 32,
                            mask_words,
                        },
                        max_items,
                        &MoeW2SparseViews {
                            act: self.scratch.moe_act.view(),
                            act_mask: self.scratch.moe_act_mask.view(),
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            live_blk_idx: compacted.live_blk_idx.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            slots_out: self.scratch.moe_w2_slots.view(),
                        },
                    )?;
                } else {
                    let ([w1, s1, w2, s2], _) = moe_w.bank.prepare(
                        self.backend.as_ref(),
                        self.scratch.topk_ids.view(),
                        rows * top_k,
                        ne,
                    )?;
                    ops::moe_mxfp4_w1(
                        self.backend.as_ref(),
                        w1_args,
                        self.scratch.moe_latent_in.view(),
                        w1,
                        s1,
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_act.view(),
                    )?;
                    ops::moe_mxfp4_w2(
                        self.backend.as_ref(),
                        w2_args,
                        self.scratch.moe_act.view(),
                        w2,
                        s2,
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_w2_slots.view(),
                    )?;
                }
                ops::moe_reduce_topk(
                    self.backend.as_ref(),
                    w2_args,
                    self.scratch.moe_w2_slots.view(),
                    self.scratch.topk_weights.view(),
                    self.scratch.moe_latent_out.view(),
                )?;
                ops::rmsnorm_bf16(
                    self.backend.as_ref(),
                    NormArgs { rows, dim: ld, eps },
                    self.scratch.moe_latent_out.view(),
                    moe_w.routed_expert_norm.view(),
                    self.scratch.moe_latent_normed.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: ld,
                        out_dim: d,
                    },
                    self.scratch.moe_latent_normed.view(),
                    moe_w.up_proj.view(),
                    self.scratch.moe_routed_out.view(),
                )?;
                ops::add3_f32(
                    self.backend.as_ref(),
                    count,
                    self.scratch.residual.view(),
                    self.scratch.moe_routed_out.view(),
                    self.scratch.ffn_out.view(),
                    self.scratch.residual.view(),
                )?;
            }
        }
        Ok(())
    }

    fn run_mtp_sparse_mqa_batched(
        &mut self,
        sessions: &[SessionId],
        row_meta_host: &[BatchRowMeta],
        layer_idx: usize,
        need_attn_out: bool,
    ) -> CoreResult<()> {
        let rows = u32::try_from(row_meta_host.len()).map_err(|_| CoreError::InvalidValue {
            key: "rows",
            value: "row count exceeds u32".to_owned(),
        })?;
        let d = self.cfg.dim;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let dsa = &self.mtp.dsa;
        let idx_h = dsa.n_heads;
        let idx_d = dsa.head_dim;
        let w = &self.weights.layers[layer_idx].attn;

        let fused_qkv = rows <= ops::V8_BATCH_MAX_ROWS && self.caps.linear_v8 && need_attn_out;
        let fused_kv_only = rows <= ops::V8_BATCH_MAX_ROWS && self.caps.linear_v8 && !need_attn_out;
        if fused_qkv {
            let split4_args = LinearSplit4Args {
                rows,
                in_dim: d,
                d0: q_dim,
                d1: kv_dim,
                d2: kv_dim,
                d3: idx_d,
            };
            let split4_views = Split4Views {
                o0: self.scratch.mqa_q.view(),
                o1: self.scratch.mqa_k.view(),
                o2: self.scratch.mqa_v.view(),
                o3: self.scratch.idx_k.view(),
            };
            if let Some(mx8) = &w.mx8_in {
                ops::linear_mxfp8_split4(
                    self.backend.as_ref(),
                    split4_args,
                    self.scratch.normed.view(),
                    mx8,
                    w.w_in.view(),
                    &split4_views,
                )?;
            } else {
                ops::linear_bf16_split4(
                    self.backend.as_ref(),
                    split4_args,
                    self.scratch.normed.view(),
                    w.w_in.view(),
                    &split4_views,
                )?;
            }
        } else if fused_kv_only && let Some(mx8) = &w.mx8_in {
            // Cache-only settle: slice past Q rows (`q_dim`) and compute K, V (MXFP8) + idx_k (BF16)
            // in one fused launch instead of 3 separate BF16 projections.
            let kv_idx_rows = kv_dim + kv_dim + idx_d;
            let data_off = u64::from(q_dim) * u64::from(d);
            let data_len = u64::from(kv_dim + kv_dim) * u64::from(d);
            let scale_off = u64::from(q_dim) * u64::from(d / 32);
            let scale_len = u64::from(kv_dim + kv_dim) * u64::from(d / 32);
            let bf16_off = u64::from(q_dim) * u64::from(d) * 2;
            let bf16_len = u64::from(kv_idx_rows) * u64::from(d) * 2;
            ops::linear_mxfp8_split4_views(
                self.backend.as_ref(),
                LinearSplit4Args {
                    rows,
                    in_dim: d,
                    d0: 0,
                    d1: kv_dim,
                    d2: kv_dim,
                    d3: idx_d,
                },
                self.scratch.normed.view(),
                mx8.data.slice(data_off, data_len)?,
                mx8.scale.slice(scale_off, scale_len)?,
                w.w_in.slice(bf16_off, bf16_len)?,
                &Split4Views {
                    o0: self.scratch.mqa_k.view(),
                    o1: self.scratch.mqa_k.view(),
                    o2: self.scratch.mqa_v.view(),
                    o3: self.scratch.idx_k.view(),
                },
            )?;
        } else {
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: kv_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(1)?,
                self.scratch.mqa_k.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: kv_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(2)?,
                self.scratch.mqa_v.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_d,
                },
                self.scratch.normed.view(),
                w.in_slice(3)?,
                self.scratch.idx_k.view(),
            )?;
        }

        let ptr_stride = (sessions.len() as u64) * shiso_core::DEVICE_POINTER_BYTES;
        let ptrs_buf = self
            .scratch
            .batch_ptrs
            .as_ref()
            .expect("allocated by ensure_batch_cap");
        let kv_ptrs = ptrs_buf.slice((layer_idx as u64) * 2 * ptr_stride, ptr_stride)?;
        let idx_k_ptrs = ptrs_buf.slice(((layer_idx as u64) * 2 + 1) * ptr_stride, ptr_stride)?;
        let row_meta = self
            .scratch
            .batch_row_meta
            .as_ref()
            .expect("allocated by ensure_batch_cap")
            .view();

        let kv_args = KvWriteBatchArgs {
            rows,
            head_dim: self.cfg.head_dim,
            eps: 0.0,
            amax_floor: 0.0,
        };
        if dsa.fp8_kv_cache {
            ops::mqa_fp8_kv_write_batch(
                self.backend.as_ref(),
                kv_args,
                row_meta,
                self.scratch.mqa_k.view(),
                self.scratch.mqa_v.view(),
                kv_ptrs,
            )?;
        } else {
            ops::mqa_bf16_kv_write_batch(
                self.backend.as_ref(),
                kv_args,
                row_meta,
                self.scratch.mqa_k.view(),
                self.scratch.mqa_v.view(),
                kv_ptrs,
            )?;
        }
        ops::idx_k_cache_write_batch(
            self.backend.as_ref(),
            KvWriteBatchArgs {
                rows,
                head_dim: idx_d,
                eps: dsa.norm_eps,
                amax_floor: DSA_IDX_AMAX_FLOOR,
            },
            row_meta,
            self.scratch.idx_k.view(),
            w.indexer.k_norm_w.view(),
            w.indexer.k_norm_b.view(),
            idx_k_ptrs,
        )?;

        if !need_attn_out {
            return Ok(());
        }

        if !fused_qkv {
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(0)?,
                self.scratch.mqa_q.view(),
            )?;
        }

        let max_seq_len = row_meta_host.iter().map(|rm| rm.pos + 1).max().unwrap_or(0);
        if max_seq_len > dsa.topk {
            ops::layernorm_bf16(
                self.backend.as_ref(),
                NormArgs {
                    rows,
                    dim: d,
                    eps: dsa.norm_eps,
                },
                self.scratch.normed.view(),
                w.indexer.q_input_norm_w.view(),
                w.indexer.q_input_norm_b.view(),
                self.scratch.idx_q_in.view(),
            )?;
            self.mtp_linear_opt_mx8(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h * idx_d,
                },
                self.scratch.idx_q_in.view(),
                w.indexer.wq_b.view(),
                w.indexer.mx8_wq_b.as_ref(),
                self.scratch.idx_q.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h,
                },
                self.scratch.normed.view(),
                w.indexer.weights_proj.view(),
                self.scratch.idx_w_raw.view(),
            )?;
            let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
            ops::idx_q_quant(
                self.backend.as_ref(),
                IdxQQuantArgs {
                    rows,
                    n_heads: idx_h,
                    head_dim: idx_d,
                    weights_scale,
                    amax_floor: DSA_IDX_AMAX_FLOOR,
                },
                self.scratch.idx_q.view(),
                self.scratch.idx_w_raw.view(),
                self.scratch.idx_q_fp8.view(),
                self.scratch.idx_w_scaled.view(),
            )?;

            let score_stride = max_seq_len;
            self.scratch
                .ensure_idx_scores(&self.backend, u64::from(rows) * u64::from(score_stride) * 4)?;
            if max_seq_len > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                self.scratch.ensure_idx_mb(&self.backend, 1)?;
            }
            let scores_view = self
                .scratch
                .idx_scores
                .as_ref()
                .expect("allocated by ensure_idx_scores")
                .view();
            let ptrs_buf = self
                .scratch
                .batch_ptrs
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            let idx_k_ptrs =
                ptrs_buf.slice(((layer_idx as u64) * 2 + 1) * ptr_stride, ptr_stride)?;
            let row_meta = self
                .scratch
                .batch_row_meta
                .as_ref()
                .expect("allocated by ensure_batch_cap")
                .view();
            ops::idx_scores_batch(
                self.backend.as_ref(),
                IdxScoresBatchArgs {
                    rows,
                    n_heads: idx_h,
                    head_dim: idx_d,
                    topk: dsa.topk,
                    score_stride,
                },
                row_meta,
                self.scratch.idx_q_fp8.view(),
                self.scratch.idx_w_scaled.view(),
                idx_k_ptrs,
                scores_view,
            )?;
            if max_seq_len <= IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                ops::idx_topk_select_batch(
                    self.backend.as_ref(),
                    IdxTopkBatchArgs {
                        rows,
                        score_stride,
                        topk: dsa.topk,
                    },
                    row_meta,
                    scores_view,
                    self.scratch.idx_topk.view(),
                )?;
            } else {
                let hist_view = self
                    .scratch
                    .idx_mb_hist
                    .as_ref()
                    .expect("allocated by ensure_idx_mb")
                    .view();
                let meta_view = self
                    .scratch
                    .idx_mb_meta
                    .as_ref()
                    .expect("allocated by ensure_idx_mb")
                    .view();
                let score_row_bytes = u64::from(score_stride) * 4;
                let topk_row_bytes = u64::from(dsa.topk) * 4;
                for (r, rm) in row_meta_host.iter().enumerate() {
                    let seq_len = rm.pos + 1;
                    if seq_len <= dsa.topk {
                        continue;
                    }
                    let s_row = scores_view.slice((r as u64) * score_row_bytes, score_row_bytes)?;
                    let t_row = self
                        .scratch
                        .idx_topk
                        .view()
                        .slice((r as u64) * topk_row_bytes, topk_row_bytes)?;
                    let topk_args = IdxTopkArgs {
                        rows: 1,
                        pos0: rm.pos,
                        score_stride,
                        topk: dsa.topk,
                    };
                    if seq_len > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                        ops::idx_topk_multiblock(
                            self.backend.as_ref(),
                            topk_args,
                            &IdxTopkMbViews {
                                scores: s_row,
                                hist: hist_view,
                                meta: meta_view,
                                topk_out: t_row,
                            },
                        )?;
                    } else {
                        ops::idx_topk_select(self.backend.as_ref(), topk_args, s_row, t_row)?;
                    }
                }
            }
        }

        let scale = (self.cfg.head_dim as f32).powf(-0.5);
        let ptrs_buf = self
            .scratch
            .batch_ptrs
            .as_ref()
            .expect("allocated by ensure_batch_cap");
        let kv_ptrs = ptrs_buf.slice((layer_idx as u64) * 2 * ptr_stride, ptr_stride)?;
        let row_meta = self
            .scratch
            .batch_row_meta
            .as_ref()
            .expect("allocated by ensure_batch_cap")
            .view();

        if self.cfg.head_dim == 256 && self.cfg.n_heads <= 16 {
            let attn_args = MqaAttnBatchArgs {
                rows,
                n_heads: self.cfg.n_heads,
                head_dim: self.cfg.head_dim,
                topk: dsa.topk,
                scale,
            };
            if self.caps.mqa_sharedkv && rows <= 32 {
                ops::mqa_sharedkv_splitk(
                    self.backend.as_ref(),
                    MqaSharedKvArgs {
                        rows,
                        n_heads: self.cfg.n_heads,
                        head_dim: self.cfg.head_dim,
                        pos0: 0,
                        topk: dsa.topk,
                        use_pos_dev: 0,
                        pos_offset: 0,
                        scale,
                    },
                    ops::MqaPositions::Batch(row_meta),
                    dsa.fp8_kv_cache,
                    &MqaSplitkViews {
                        q: self.scratch.mqa_q.view(),
                        kv_cache: kv_ptrs,
                        topk_indices: self.scratch.idx_topk.view(),
                        partial_acc: self.scratch.mqa_splitk_acc.view(),
                        partial_ml: self.scratch.mqa_splitk_ml.view(),
                        out: self.scratch.mqa_attn_out.view(),
                    },
                )?;
            } else if dsa.fp8_kv_cache {
                ops::mqa_fp8_attn_sharedkv_batch(
                    self.backend.as_ref(),
                    attn_args,
                    row_meta,
                    self.scratch.mqa_q.view(),
                    kv_ptrs,
                    self.scratch.idx_topk.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            } else {
                ops::mqa_bf16_attn_sharedkv_batch(
                    self.backend.as_ref(),
                    attn_args,
                    row_meta,
                    self.scratch.mqa_q.view(),
                    kv_ptrs,
                    self.scratch.idx_topk.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            }
        } else {
            let q_row_bytes = u64::from(q_dim) * 4;
            let topk_row_bytes = u64::from(dsa.topk) * 4;
            for (r, rm) in row_meta_host.iter().enumerate() {
                let sid = sessions[rm.sess_idx as usize];
                let kv_view = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?
                    .layers[layer_idx]
                    .kv_cache
                    .view();
                let attn_args = MqaAttnArgs {
                    rows: 1,
                    n_heads: self.cfg.n_heads,
                    head_dim: self.cfg.head_dim,
                    pos0: rm.pos,
                    topk: dsa.topk,
                    scale,
                };
                let q_r = self
                    .scratch
                    .mqa_q
                    .slice((r as u64) * q_row_bytes, q_row_bytes)?;
                let t_r = self
                    .scratch
                    .idx_topk
                    .slice((r as u64) * topk_row_bytes, topk_row_bytes)?;
                let o_r = self
                    .scratch
                    .mqa_attn_out
                    .slice((r as u64) * q_row_bytes, q_row_bytes)?;
                if dsa.fp8_kv_cache {
                    ops::mqa_fp8_attn(self.backend.as_ref(), attn_args, q_r, kv_view, t_r, o_r)?;
                } else {
                    ops::mqa_bf16_attn(self.backend.as_ref(), attn_args, q_r, kv_view, t_r, o_r)?;
                }
            }
        }

        self.mtp_linear_opt_mx8(
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            self.scratch.mqa_attn_out.view(),
            w.wo.view(),
            w.mx8_wo.as_ref(),
            self.scratch.mqa_proj_out.view(),
        )
    }

    fn enqueue_q2_draft_chain(
        &mut self,
        desc: &DraftBlockDesc<'_>,
        shadows: &LmHeadShadows,
        start_pos: u32,
        kv_cap: u32,
        effective_depth: u32,
        use_pos_dev: bool,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let has_suppressed = u32::from(desc.suppressed_mask.is_some());
        for step in 0..effective_depth {
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args {
                    rows: 1,
                    hidden: dim,
                },
                self.scratch
                    .step_tokens
                    .view()
                    .slice(u64::from(step) * 4, 4)?,
                desc.tok_embeddings,
                self.scratch.step_embed.view(),
            )?;
            if step == 0 {
                let pending_view = self
                    .sessions
                    .get(&desc.session)
                    .ok_or(CoreError::UnknownSession(desc.session))?
                    .pending_h
                    .view();
                self.backend.copy_d2d(
                    self.scratch.step_hidden.view().slice(0, row_bytes)?,
                    pending_view.slice(0, row_bytes)?,
                )?;
            } else {
                self.backend.copy_d2d(
                    self.scratch.step_hidden.view().slice(0, row_bytes)?,
                    self.scratch.step_out_h.view().slice(0, row_bytes)?,
                )?;
            }

            self.run_forward_core(MtpStepWindow {
                session: desc.session,
                rows: 1,
                pos0: start_pos + step,
                kv_cap,
                single_step: true,
                use_pos_dev,
                pos_offset: step,
            })?;

            let mask_view = desc
                .suppressed_mask
                .unwrap_or_else(|| self.scratch.dummy_mask.view());
            ops::lm_head_q2_draft(
                self.backend.as_ref(),
                LmScreenArgs {
                    rows: 1,
                    vocab: self.cfg.vocab_size,
                    in_dim: dim,
                    has_suppressed,
                },
                step + 1,
                &LmHeadQ2DraftViews {
                    noise: self.scratch.draft_noise.slice(u64::from(step) * 16, 16)?,
                    x: self.scratch.step_out_h.view(),
                    w_bf16: desc.lm_head,
                    q2: shadows.q2.view(),
                    s2: shadows.s2.view(),
                    suppressed_mask: mask_view,
                    cand_ids: self.scratch.draft_cand_ids.view(),
                    part_val: self.scratch.argmax_part_val.view(),
                    part_idx: self.scratch.argmax_part_idx.view(),
                    step_tokens: self.scratch.step_tokens.view(),
                },
            )?;
        }
        Ok(())
    }

    /// Returns the device view of `verify_window` populated by [`Self::draft_pca_to_window`].
    pub(crate) fn pca_verify_window_view(&self) -> CoreResult<DeviceView<'_>> {
        self.scratch
            .pca_scratch
            .as_ref()
            .map(|s| s.verify_window.view())
            .ok_or(CoreError::Unsupported {
                what: "PCA verify_window before draft_pca_to_window",
                backend: "nemochonk",
            })
    }

    /// Returns the sparse FP64 draft proposal arena populated by [`Self::draft_pca_to_window`].
    pub(crate) fn pca_arena(&self) -> CoreResult<&SparseDraftArena> {
        self.scratch
            .pca_arena
            .as_ref()
            .ok_or(CoreError::Unsupported {
                what: "SparseDraftArena before draft_pca_to_window",
                backend: "nemochonk",
            })
    }

    /// Runs 4-stage PCA-256 draft head on `h_batch[0..n, dim]` (`step_out_h`) for one
    /// draft step, using cross-group L2-localized shortlist for `n = 5..=8` and writing
    /// drafted tokens directly into `verify_window` + `SparseDraftArena`.
    #[expect(clippy::too_many_arguments, reason = "internal PCA head launch views")]
    fn enqueue_pca_head_step(
        &self,
        n: u32,
        desc_offset_count: u32,
        emit_stats: bool,
        pca: &PcaDraftHead,
        lm_head: DeviceView<'_>,
        lm_mx8: Option<&Mxfp8Weight>,
        suppressed_mask: Option<DeviceView<'_>>,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let k_short = pca.k_short();
        let has_suppressed = u32::from(suppressed_mask.is_some());
        let mask_view = suppressed_mask.unwrap_or_else(|| self.scratch.dummy_mask.view());
        let pca_s = self
            .scratch
            .pca_scratch
            .as_ref()
            .expect("allocated by ensure_pca_cap");
        let arena = self
            .scratch
            .pca_arena
            .as_ref()
            .expect("allocated by ensure_pca_cap");

        let mut b0 = 0u32;
        while b0 < n {
            let bc = (n - b0).min(8);
            let h_sub = self
                .scratch
                .step_out_h
                .slice(u64::from(b0) * row_bytes, u64::from(bc) * row_bytes)?;
            let proj_sub = pca_s
                .h_proj
                .slice(0, u64::from(bc) * u64::from(pca.rank) * 4)?;
            let ids_sub = pca_s
                .shortlist_ids
                .slice(0, u64::from(bc) * u64::from(k_short) * 4)?;
            let logits_sub = pca_s
                .shortlist_logits
                .slice(0, u64::from(bc) * u64::from(k_short) * 4)?;
            let desc_stride = size_of::<DraftLaneDesc>() as u64;
            let descs_sub = pca_s.draft_descs.slice(
                u64::from(desc_offset_count + b0) * desc_stride,
                u64::from(bc) * desc_stride,
            )?;
            let stats_sub = pca_s
                .draft_stats
                .slice(u64::from(b0) * 8, u64::from(bc) * 8)?;

            ops::pca_project_h(
                self.backend.as_ref(),
                PcaProjectArgs {
                    batch: bc,
                    rank: pca.rank,
                    dim,
                },
                h_sub,
                pca.v_r.view(),
                proj_sub,
            )?;

            ops::pca_shortlist_r256(
                self.backend.as_ref(),
                bc,
                PcaShortlistArgs {
                    vocab_size: pca.vocab_size,
                    num_tiles: pca.num_tiles,
                    strided_tiles: u32::from(pca.strided_tiles),
                },
                proj_sub,
                pca.u_r_fp8.view(),
                pca.u_r_scale.view(),
                ids_sub,
            )?;

            let rerank_args = PcaRerankArgs {
                k_short,
                dim,
                has_suppressed,
            };
            if let Some(mx8) = lm_mx8 {
                ops::pca_rerank_mxfp8(
                    self.backend.as_ref(),
                    bc,
                    rerank_args,
                    h_sub,
                    mx8,
                    mask_view,
                    ids_sub,
                    logits_sub,
                )?;
            } else {
                ops::pca_rerank_bf16(
                    self.backend.as_ref(),
                    bc,
                    rerank_args,
                    h_sub,
                    lm_head,
                    mask_view,
                    ids_sub,
                    logits_sub,
                )?;
            }

            ops::pca_finalize_sparse_draft(
                self.backend.as_ref(),
                bc,
                PcaFinalizeArgs {
                    k_short,
                    bitset_u32: arena.bitset_u32,
                    emit_stats: u32::from(emit_stats),
                    _pad: 0,
                },
                &PcaFinalizeViews {
                    shortlist_ids: ids_sub,
                    shortlist_logits: logits_sub,
                    descs: descs_sub,
                    arena_ids: arena.ids.view(),
                    arena_probs: arena.probs.view(),
                    arena_counts: arena.counts.view(),
                    arena_sampled_q: arena.sampled_q.view(),
                    arena_bitsets: arena.bitsets.view(),
                    verify_window: pca_s.verify_window.view(),
                    out_stats: stats_sub,
                },
            )?;
            b0 += bc;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-session step capture"
    )]
    fn enqueue_pca_draft_step_b1(
        &mut self,
        desc: &DraftPcaWindowDesc<'_>,
        session: SessionId,
        start_pos: u32,
        kv_cap: u32,
        step: u32,
        emit_stats: bool,
        use_pos_dev: bool,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let win_tok = self
            .scratch
            .pca_scratch
            .as_ref()
            .expect("allocated")
            .verify_window
            .slice(u64::from(step) * 4, 4)?;
        ops::embed_f32(
            self.backend.as_ref(),
            EmbedF32Args {
                rows: 1,
                hidden: dim,
            },
            win_tok,
            desc.tok_embeddings,
            self.scratch.step_embed.view(),
        )?;
        if step == 0 {
            let pending_view = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?
                .pending_h
                .view();
            self.backend.copy_d2d(
                self.scratch.step_hidden.view().slice(0, row_bytes)?,
                pending_view.slice(0, row_bytes)?,
            )?;
        } else {
            self.backend.copy_d2d(
                self.scratch.step_hidden.view().slice(0, row_bytes)?,
                self.scratch.step_out_h.view().slice(0, row_bytes)?,
            )?;
        }
        self.run_forward_core(MtpStepWindow {
            session,
            rows: 1,
            pos0: start_pos + step,
            kv_cap,
            single_step: true,
            use_pos_dev,
            pos_offset: step,
        })?;
        self.enqueue_pca_head_step(
            1,
            step,
            emit_stats,
            desc.pca_head,
            desc.lm_head,
            desc.lm_mx8,
            desc.suppressed_mask,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal batched step capture")]
    fn enqueue_pca_draft_step_batched(
        &mut self,
        desc: &DraftPcaWindowDesc<'_>,
        session_ids: &[SessionId],
        row_meta_host: &[BatchRowMeta],
        n: u32,
        step: u32,
        stride: u32,
        emit_stats: bool,
    ) -> CoreResult<()> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let tok_in = self
            .scratch
            .batch_step_tokens
            .as_ref()
            .expect("allocated")
            .slice(0, u64::from(n) * 4)?;
        let win_view = self
            .scratch
            .pca_scratch
            .as_ref()
            .expect("allocated")
            .verify_window
            .view();
        ops::gather_strided_u32(
            self.backend.as_ref(),
            GatherStridedU32Args {
                count: n,
                stride,
                offset: step,
            },
            win_view,
            tok_in,
        )?;
        ops::embed_f32(
            self.backend.as_ref(),
            EmbedF32Args {
                rows: n,
                hidden: dim,
            },
            tok_in,
            desc.tok_embeddings,
            self.scratch.step_embed.view(),
        )?;
        if step == 0 {
            let ptrs_view = self
                .scratch
                .pca_scratch
                .as_ref()
                .expect("allocated")
                .pending_h_ptrs
                .view();
            ops::gather_rows_f32_ptrs(
                self.backend.as_ref(),
                GatherRowsPtrsArgs { n_rows: n, dim },
                ptrs_view,
                self.scratch.step_hidden.view(),
            )?;
        } else {
            self.backend.copy_d2d(
                self.scratch
                    .step_hidden
                    .view()
                    .slice(0, u64::from(n) * row_bytes)?,
                self.scratch
                    .step_out_h
                    .view()
                    .slice(0, u64::from(n) * row_bytes)?,
            )?;
        }
        self.run_forward_batched(session_ids, row_meta_host, true)?;
        self.enqueue_pca_head_step(
            n,
            step * n,
            emit_stats,
            desc.pca_head,
            desc.lm_head,
            desc.lm_mx8,
            desc.suppressed_mask,
        )
    }

    /// Runs per-concurrency entropy-gated sequential MTP + PCA-256 drafting across
    /// `desc.steps` (`B = 1..=8`) directly into `verify_window` and `SparseDraftArena`.
    ///
    /// At `B >= 7`, runs a single zero-sync CUDA-graphed `K = 1` step (`R = 2 * B <= 16`).
    /// At `B = 1..=6`, runs step 0, reads back pre-sample `d = 0` entropy (`8 * B` bytes,
    /// strictly exact `TV = 0`), promotes low-entropy lanes up to `K in {1, 2, 3}` while
    /// keeping `sum(K_b + 1) <= 16`, and executes any needed step 1 / step 2 graphs.
    /// Returns `None` when the batch is empty or the backend lacks PCA block-verify kernels.
    pub(crate) fn draft_pca_to_window(
        &mut self,
        desc: &DraftPcaWindowDesc<'_>,
    ) -> CoreResult<Option<DraftPcaOutcome>> {
        static CONF_K2_B8: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        static CONF_MAX_R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

        let n_usize = desc.steps.len();
        if n_usize == 0 || !self.caps.pca_block_verify {
            return Ok(None);
        }
        let n = u32::try_from(n_usize).map_err(|_| CoreError::InvalidValue {
            key: "sessions",
            value: "batch exceeds u32".to_owned(),
        })?;
        if n > 1 && !self.caps.batched_sessions {
            return Ok(None);
        }

        // Per-concurrency pre-sample entropy thresholds (strictly TV=0 exact).
        let k2_b8 = *CONF_K2_B8.get_or_init(|| {
            std::env::var("SHISO_NC_CONF_K2_B8")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(-1.0)
        });
        let conf_max_r = *CONF_MAX_R.get_or_init(|| {
            std::env::var("SHISO_NC_CONF_MAX_R")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map_or(16, |v| v.clamp(16, 32))
        });
        let (k2_thr, k3_thr, max_r): (f32, f32, u32) = match n {
            1 => (0.55, 0.20, 4),
            2..=3 => (0.40, 0.10, 16),
            4..=6 => (0.20, -1.0, 16),
            _ => (k2_b8, -1.0, conf_max_r),
        };
        let cap_by_concurrency = if k2_thr < 0.0 && k3_thr < 0.0 {
            1u32
        } else if k3_thr < 0.0 {
            2u32
        } else {
            3u32
        };

        let mut start_positions = Vec::with_capacity(n_usize);
        let mut lane_caps = Vec::with_capacity(n_usize);
        for st in desc.steps {
            let s = self
                .sessions
                .get(&st.session)
                .ok_or(CoreError::UnknownSession(st.session))?;
            if !s.has_pending_h {
                return Err(CoreError::Unsupported {
                    what: "MTP draft before prefill",
                    backend: "nemochonk",
                });
            }
            let target_pos = s.pos + 1;
            let room = s.max_kv_cap.saturating_sub(target_pos + 1);
            let eff = desc
                .depth
                .min(self.mtp.depth)
                .min(cap_by_concurrency)
                .min(room);
            start_positions.push(s.pos);
            lane_caps.push(eff);
        }
        let max_depth = lane_caps.iter().copied().max().unwrap_or(0);
        if max_depth == 0 || lane_caps.contains(&0) {
            return Ok(None);
        }
        let force_k1 = max_depth == 1 || (k2_thr < 0.0 && k3_thr < 0.0);
        let emit_stats = !force_k1 && max_depth > 1;
        let stride = max_depth + 1;

        let mut kv_caps = Vec::with_capacity(n_usize);
        for (st, &start_pos) in desc.steps.iter().zip(&start_positions) {
            kv_caps.push(self.ensure_session_kv(st.session, start_pos + max_depth)?);
        }
        self.ensure_scratch(n)?;
        if n > 1 {
            self.scratch.ensure_batch_cap(
                &self.backend,
                &self.mtp,
                self.weights.layers.len(),
                n,
                n,
            )?;
        }
        let reallocated = self.scratch.ensure_pca_cap(
            &self.backend,
            n,
            max_depth,
            self.cfg.vocab_size,
            desc.pca_head.rank,
            desc.pca_head.k_short(),
        )?;
        if reallocated && let Some(graphs) = self.backend.as_graph() {
            graphs.invalidate_all();
        }

        let mut init_win = vec![0u32; (n * stride) as usize];
        for (b, st) in desc.steps.iter().enumerate() {
            init_win[b * (stride as usize)] = st.first.get();
        }
        let mut lane_descs = Vec::with_capacity((max_depth * n) as usize);
        for step in 0..max_depth {
            for (b, st) in desc.steps.iter().enumerate() {
                let p = st.hint.sampling;
                let greedy = p.is_greedy() || p.temperature <= 1e-6;
                let temp = if greedy {
                    0.0
                } else {
                    (p.temperature * desc.draft_temp_scale).max(1e-4)
                };
                let b_u32 = u32::try_from(b).expect("batch fits in u32");
                lane_descs.push(DraftLaneDesc {
                    rng_key: st.hint.key,
                    rng_step: u64::from(desc.positions[b]),
                    temperature: temp,
                    min_p: p.min_p.min(0.002),
                    prop_slot: if greedy {
                        -1
                    } else {
                        (b_u32 * max_depth + step).cast_signed()
                    },
                    out_win_idx: b_u32 * stride + step + 1,
                    logical_lane: b_u32,
                    draft_depth: step,
                    greedy: u32::from(greedy),
                    _pad: 0,
                });
            }
        }
        {
            let pca_s = self
                .scratch
                .pca_scratch
                .as_ref()
                .expect("allocated by ensure_pca_cap");
            self.backend.copy_h2d(
                pca_s.verify_window.slice(0, u64::from(n * stride) * 4)?,
                cast_slice(&init_win),
            )?;
            self.backend.copy_h2d(
                pca_s
                    .draft_descs
                    .slice(0, (lane_descs.len() * size_of::<DraftLaneDesc>()) as u64)?,
                cast_slice(&lane_descs),
            )?;
        }

        let choose_ks = |entropies: &[f32]| -> (Vec<u32>, u32) {
            let mut ks = vec![1u32; n_usize];
            for b in 0..n_usize {
                let ent = entropies[b];
                if lane_caps[b] >= 3 && k3_thr >= 0.0 && ent <= k3_thr {
                    ks[b] = 3;
                } else if lane_caps[b] >= 2 && k2_thr >= 0.0 && ent <= k2_thr {
                    ks[b] = 2;
                }
            }
            let mut total_r: u32 = ks.iter().map(|&k| k + 1).sum();
            while total_r > max_r {
                // Demote the highest-entropy lane with `k > 1` so total verify rows stay <= `max_r`.
                let mut worst_b = None;
                let mut worst_ent = -1.0f32;
                for b in 0..n_usize {
                    if ks[b] > 1 && entropies[b] > worst_ent {
                        worst_ent = entropies[b];
                        worst_b = Some(b);
                    }
                }
                let Some(wb) = worst_b else {
                    break;
                };
                ks[wb] -= 1;
                total_r -= 1;
            }
            let mk = ks.iter().copied().max().unwrap_or(1);
            (ks, mk)
        };

        if n == 1 {
            let session = desc.steps[0].session;
            let start_pos = start_positions[0];
            let kv_cap = kv_caps[0];
            let can_graph = !self.has_streaming_bank
                && self.caps.mqa_sharedkv
                && self.cfg.n_heads == 16
                && self.cfg.head_dim == 256
                && start_pos + max_depth <= self.mtp.dsa.topk
                && self.backend.as_graph().is_some();
            if can_graph {
                let pos_raw = [start_pos];
                self.backend.copy_h2d(
                    self.scratch.pos_dev.view().slice(0, 4)?,
                    cast_slice(&pos_raw),
                )?;
            }
            let run_step_b1 = |this: &mut Self, step: u32, step_emit: bool| -> CoreResult<()> {
                if can_graph {
                    let key = GraphKey::new(
                        (1u64 << 62)
                            | ((session.get().get() & 0x00FF_FFFF_FFFF) << 20)
                            | (u64::from(stride) << 12)
                            | (u64::from(step) << 8)
                            | (u64::from(step_emit) << 2)
                            | (u64::from(desc.lm_mx8.is_some()) << 1)
                            | u64::from(desc.suppressed_mask.is_some()),
                    );
                    let backend_arc = Arc::clone(&this.backend);
                    let graphs = backend_arc.as_graph().expect("checked above");
                    if !graphs.replay(key)? {
                        let guard = graphs.capture(key)?;
                        this.enqueue_pca_draft_step_b1(
                            desc, session, start_pos, kv_cap, step, step_emit, true,
                        )?;
                        guard.finish()?;
                        let _ = graphs.replay(key)?;
                    }
                } else {
                    this.enqueue_pca_draft_step_b1(
                        desc, session, start_pos, kv_cap, step, step_emit, false,
                    )?;
                }
                Ok(())
            };

            run_step_b1(self, 0, emit_stats)?;
            let (lane_ks, max_k) = if emit_stats {
                let mut raw_stats = [0.0f32; 2];
                let stats_view = self
                    .scratch
                    .pca_scratch
                    .as_ref()
                    .expect("allocated")
                    .draft_stats
                    .slice(0, 8)?;
                self.backend
                    .copy_d2h(stats_view, bytemuck::cast_slice_mut(&mut raw_stats))?;
                choose_ks(&[raw_stats[0]])
            } else {
                (vec![1u32], 1u32)
            };
            for step in 1..max_k {
                run_step_b1(self, step, false)?;
            }
            if let Some(sess) = self.sessions.get_mut(&session) {
                sess.pos = start_pos + 1;
            }
            return Ok(Some(DraftPcaOutcome {
                lane_ks,
                ran_steps: max_k,
                stride,
            }));
        }

        let session_ids: Vec<SessionId> = desc.steps.iter().map(|st| st.session).collect();
        self.pack_layer_ptrs(&session_ids)?;
        {
            let pack = self.backend.as_pointers().ok_or(CoreError::Unsupported {
                what: "PointerPack for batched MTP PCA graph",
                backend: "nemochonk",
            })?;
            let mut ph_views = Vec::with_capacity(n_usize);
            for st in desc.steps {
                let s = self
                    .sessions
                    .get(&st.session)
                    .ok_or(CoreError::UnknownSession(st.session))?;
                ph_views.push(s.pending_h.view());
            }
            let ptrs_view = self
                .scratch
                .pca_scratch
                .as_ref()
                .expect("allocated")
                .pending_h_ptrs
                .view();
            pack.pack_pointers(ptrs_view, &ph_views)?;
        }

        let max_end_pos = start_positions
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(max_depth);
        let can_graph_batch = !self.has_streaming_bank
            && self.caps.mqa_sharedkv
            && n <= 8
            && self.cfg.n_heads == 16
            && self.cfg.head_dim == 256
            && max_end_pos <= self.mtp.dsa.topk
            && self.backend.as_graph().is_some();

        let run_step_batch = |this: &mut Self, step: u32, step_emit: bool| -> CoreResult<()> {
            let mut row_meta_host = Vec::with_capacity(n_usize);
            for s_idx in 0..n_usize {
                row_meta_host.push(BatchRowMeta {
                    sess_idx: u32::try_from(s_idx).expect("batch fits in u32"),
                    pos: start_positions[s_idx] + step,
                    kv_cap: kv_caps[s_idx],
                    row_in_sess: 0,
                });
            }
            let row_meta_buf = this
                .scratch
                .batch_row_meta
                .as_ref()
                .expect("allocated by ensure_batch_cap");
            this.backend.copy_h2d(
                row_meta_buf.slice(0, (n_usize * size_of::<BatchRowMeta>()) as u64)?,
                cast_slice(&row_meta_host),
            )?;
            if can_graph_batch {
                let key = GraphKey::new(
                    (1u64 << 63)
                        | (u64::from(n) << 20)
                        | (u64::from(stride) << 12)
                        | (u64::from(step) << 8)
                        | (u64::from(step_emit) << 2)
                        | (u64::from(desc.lm_mx8.is_some()) << 1)
                        | u64::from(desc.suppressed_mask.is_some()),
                );
                let backend_arc = Arc::clone(&this.backend);
                let graphs = backend_arc.as_graph().expect("checked above");
                if !graphs.replay(key)? {
                    let guard = graphs.capture(key)?;
                    this.enqueue_pca_draft_step_batched(
                        desc,
                        &session_ids,
                        &row_meta_host,
                        n,
                        step,
                        stride,
                        step_emit,
                    )?;
                    guard.finish()?;
                    let _ = graphs.replay(key)?;
                }
            } else {
                this.enqueue_pca_draft_step_batched(
                    desc,
                    &session_ids,
                    &row_meta_host,
                    n,
                    step,
                    stride,
                    step_emit,
                )?;
            }
            Ok(())
        };

        run_step_batch(self, 0, emit_stats)?;
        let (lane_ks, max_k) = if emit_stats {
            let mut raw_stats = vec![0.0f32; n_usize * 2];
            let stats_view = self
                .scratch
                .pca_scratch
                .as_ref()
                .expect("allocated")
                .draft_stats
                .slice(0, u64::from(n) * 8)?;
            self.backend
                .copy_d2h(stats_view, bytemuck::cast_slice_mut(&mut raw_stats))?;
            let entropies: Vec<f32> = (0..n_usize).map(|b| raw_stats[b * 2]).collect();
            choose_ks(&entropies)
        } else {
            (vec![1u32; n_usize], 1u32)
        };
        for step in 1..max_k {
            run_step_batch(self, step, false)?;
        }

        for (st, &start_pos) in desc.steps.iter().zip(&start_positions) {
            if let Some(sess) = self.sessions.get_mut(&st.session) {
                sess.pos = start_pos + 1;
            }
        }
        Ok(Some(DraftPcaOutcome {
            lane_ks,
            ran_steps: max_k,
            stride,
        }))
    }

    fn run_single_draft_step(
        &mut self,
        desc: &DraftBlockDesc<'_>,
        pos0: u32,
        kv_cap: u32,
        token: TokenId,
        from_pending_h: bool,
    ) -> CoreResult<TokenId> {
        let dim = self.cfg.dim;
        let row_bytes = u64::from(dim) * 4;
        let raw_tok = [token.get()];
        self.backend.copy_h2d(
            self.scratch.step_token.view().slice(0, 4)?,
            cast_slice(&raw_tok),
        )?;
        ops::embed_f32(
            self.backend.as_ref(),
            EmbedF32Args {
                rows: 1,
                hidden: dim,
            },
            self.scratch.step_token.view(),
            desc.tok_embeddings,
            self.scratch.step_embed.view(),
        )?;
        if from_pending_h {
            let pending_view = self
                .sessions
                .get(&desc.session)
                .ok_or(CoreError::UnknownSession(desc.session))?
                .pending_h
                .view();
            self.backend.copy_d2d(
                self.scratch.step_hidden.view().slice(0, row_bytes)?,
                pending_view.slice(0, row_bytes)?,
            )?;
        } else {
            // Sequential MTP feeds post-`mtp_norm` output `step_out_h` into the next step.
            self.backend.copy_d2d(
                self.scratch.step_hidden.view().slice(0, row_bytes)?,
                self.scratch.step_out_h.view().slice(0, row_bytes)?,
            )?;
        }

        self.run_forward_core(MtpStepWindow {
            session: desc.session,
            rows: 1,
            pos0,
            kv_cap,
            single_step: true,
            use_pos_dev: false,
            pos_offset: 0,
        })?;

        // Project `step_out_h` through shared target LM head -> suppress -> argmax.
        self.mtp_linear(
            LinearArgs {
                rows: 1,
                in_dim: dim,
                out_dim: self.cfg.vocab_size,
            },
            self.scratch.step_out_h.view(),
            desc.lm_head,
            self.scratch.step_logits.view(),
        )?;
        if let Some((sup_view, n_sup)) = desc.suppressed
            && n_sup > 0
        {
            ops::suppress_logits_f32(
                self.backend.as_ref(),
                SuppressArgs {
                    rows: 1,
                    vocab: self.cfg.vocab_size,
                    n_suppressed: n_sup,
                },
                sup_view,
                self.scratch.step_logits.view(),
            )?;
        }
        if self.caps.argmax_2stage {
            ops::argmax_f32_2stage(
                self.backend.as_ref(),
                ArgmaxArgs {
                    rows: 1,
                    vocab: self.cfg.vocab_size,
                },
                self.scratch.step_logits.view(),
                self.scratch.argmax_part_val.view(),
                self.scratch.argmax_part_idx.view(),
                self.scratch.step_pick.view(),
            )?;
        } else {
            ops::argmax_f32(
                self.backend.as_ref(),
                ArgmaxArgs {
                    rows: 1,
                    vocab: self.cfg.vocab_size,
                },
                self.scratch.step_logits.view(),
                self.scratch.step_pick.view(),
            )?;
        }
        self.backend.sync()?;
        let mut pick_bytes = [0u8; 4];
        self.backend
            .copy_d2h(self.scratch.step_pick.view().slice(0, 4)?, &mut pick_bytes)?;
        let pick = i32::from_le_bytes(pick_bytes);
        if pick < 0 || pick.cast_unsigned() >= self.cfg.vocab_size {
            return Err(CoreError::InvalidValue {
                key: "mtp_draft_pick",
                value: format!("non-finite or out-of-range draft pick {pick}"),
            });
        }
        Ok(TokenId::new(pick.cast_unsigned()))
    }

    fn run_forward_from_absorb(
        &mut self,
        session: SessionId,
        rows: u32,
        pos0: u32,
        kv_cap: u32,
    ) -> CoreResult<()> {
        self.run_forward_core(MtpStepWindow {
            session,
            rows,
            pos0,
            kv_cap,
            single_step: false,
            use_pos_dev: false,
            pos_offset: 0,
        })
    }

    fn run_forward_core(&mut self, win: MtpStepWindow) -> CoreResult<()> {
        let rows = win.rows;
        let single_step = win.single_step;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let count = rows * d;

        // 1. Input fusion: `[norm_e(embed), norm_h(hidden)] -> mtp_linear`.
        let (embed_view, hidden_view) = if single_step {
            (
                self.scratch.step_embed.view(),
                self.scratch.step_hidden.view(),
            )
        } else {
            (
                self.scratch.absorb_embeds.view(),
                self.scratch.absorb_hiddens.view(),
            )
        };
        if let (Some(norm_e), Some(norm_h)) = (&self.weights.norm_e, &self.weights.norm_h) {
            ops::mtp_fuse_norm(
                self.backend.as_ref(),
                NormArgs { rows, dim: d, eps },
                &MtpFuseNormViews {
                    embed: embed_view,
                    hidden: hidden_view,
                    norm_e: norm_e.view(),
                    norm_h: norm_h.view(),
                    out: self.scratch.fused.view(),
                },
            )?;
        } else {
            // Eagle fallback without input RMSNorms: copy row-by-row into `[rows, 2 * d]`.
            let row_bytes = u64::from(d) * 4;
            for r in 0..u64::from(rows) {
                self.backend.copy_d2d(
                    self.scratch
                        .fused
                        .view()
                        .slice(r * 2 * row_bytes, row_bytes)?,
                    embed_view.slice(r * row_bytes, row_bytes)?,
                )?;
                self.backend.copy_d2d(
                    self.scratch
                        .fused
                        .view()
                        .slice((r * 2 + 1) * row_bytes, row_bytes)?,
                    hidden_view.slice(r * row_bytes, row_bytes)?,
                )?;
            }
        }
        self.mtp_linear_opt_mx8(
            LinearArgs {
                rows,
                in_dim: 2 * d,
                out_dim: d,
            },
            self.scratch.fused.view(),
            self.weights.linear.view(),
            self.weights.mx8_linear.as_ref(),
            self.scratch.residual.view(),
        )?;

        // 2. Single-stream MTP decoder layer(s).
        let n_layers = self.weights.layers.len();
        for layer_idx in 0..n_layers {
            let need_layer_out = single_step || layer_idx + 1 < n_layers;
            self.run_mtp_layer(win, layer_idx, need_layer_out)?;
        }

        // 3. Final `mtp_norm` (only needed when drafting — absorb only populates KV/indexer caches).
        if single_step {
            ops::rmsnorm_bf16(
                self.backend.as_ref(),
                NormArgs { rows, dim: d, eps },
                self.scratch.residual.view(),
                self.weights.final_norm.view(),
                self.scratch.step_out_h.view(),
            )?;
        }
        let _ = count;
        Ok(())
    }

    fn run_mtp_layer(
        &mut self,
        win: MtpStepWindow,
        layer_idx: usize,
        need_layer_out: bool,
    ) -> CoreResult<()> {
        let rows = win.rows;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let count = rows * d;
        let row_bytes = u64::from(d) * 4;

        // Check if ShortcutMoE routed experts can run overlapped on the side stream
        // while main stream executes Sparse MQA + shared expert.
        let mut forked_moe_side = false;
        let mut routed_up_done = false;
        if need_layer_out && self.mtp.shortcut_moe {
            if rows <= ops::V8_BATCH_MAX_ROWS
                && self.caps.fused_mega
                && self.caps.linear_v8
                && let MtpFfnWeights::Moe(moe_w) = &self.weights.layers[layer_idx].ffn
                && let Some(sc_norm) = &moe_w.shortcut_pre_norm
                && let Some(compacted) = moe_w.bank.compacted()
                && let Some(moe_cfg) = &self.cfg.moe
                && moe_cfg.expert_latent_dim <= 768
                && moe_cfg.expert_latent_dim.is_multiple_of(32)
            {
                let ne = moe_cfg.num_experts;
                let top_k = moe_cfg.num_experts_per_tok;
                let ld = moe_cfg.expert_latent_dim;
                let eh = moe_cfg.expert_hidden_dim;
                let total_pairs = rows * top_k;
                let use_split_dec = self.caps.moe_split_dec
                    && (2..=32).contains(&rows)
                    && compacted.w1_sc2_u64.is_some()
                    && ne <= 512
                    && eh == 4096
                    && ld == 768
                    && total_pairs <= 256;
                ops::rmsnorm_bf16(
                    self.backend.as_ref(),
                    NormArgs { rows, dim: d, eps },
                    self.scratch.residual.view(),
                    sc_norm.view(),
                    self.scratch.routed_in.view(),
                )?;
                self.backend.fork()?;
                if use_split_dec {
                    let w1_sc2 = compacted.w1_sc2_u64.as_ref().expect("checked");
                    let max_tiles = total_pairs.clamp(1, 256);
                    self.backend.set_branch_priority_high(true);
                    if self.caps.bf16_p12
                        && let (Some(pg), Some(pd)) =
                            (moe_w.p12_gate.as_ref(), moe_w.p12_down.as_ref())
                    {
                        ops::bf16_p12_soa_tc_dual(
                            self.backend.as_ref(),
                            rows,
                            ne,
                            ld,
                            &Bf16P12DualViews {
                                x: self.scratch.routed_in.view(),
                                wg_tiles: pg.tiles.view(),
                                wg_meta: pg.meta.view(),
                                wg_fb: moe_w.gate_down_slice(0)?,
                                yg: self.scratch.router_logits.view(),
                                wd_tiles: pd.tiles.view(),
                                wd_meta: pd.meta.view(),
                                wd_fb: moe_w.gate_down_slice(1)?,
                                yd: self.scratch.moe_latent_in.view(),
                            },
                        )?;
                    } else {
                        ops::linear_bf16_split2(
                            self.backend.as_ref(),
                            LinearSplit2Args {
                                rows,
                                in_dim: d,
                                d0: ne,
                                d1: ld,
                            },
                            self.scratch.routed_in.view(),
                            moe_w.w_gate_down.view(),
                            self.scratch.router_logits.view(),
                            self.scratch.moe_latent_in.view(),
                        )?;
                    }
                    ops::moe_route_sigmoid_bias(
                        self.backend.as_ref(),
                        MoeRouteArgs {
                            rows,
                            n_experts: ne,
                            top_k,
                            routed_scale: moe_cfg.routed_scale,
                        },
                        self.scratch.router_logits.view(),
                        moe_w.router_biases.view(),
                        self.scratch.topk_ids.view(),
                        self.scratch.topk_weights.view(),
                    )?;
                    let d_num_uniq = self.scratch.moe_dec_meta.slice(0, 256)?;
                    let uniq_ids = self.scratch.moe_dec_meta.slice(256, 1024)?;
                    let uniq_offs = self.scratch.moe_dec_meta.slice(1280, 1024)?;
                    let uniq_cnts = self.scratch.moe_dec_meta.slice(2304, 1024)?;
                    let d_num_tiles = self.scratch.moe_dec_meta.slice(3328, 256)?;
                    let tile_ids = self.scratch.moe_dec_meta.slice(3584, 1024)?;
                    let tile_offs = self.scratch.moe_dec_meta.slice(4608, 1024)?;
                    let tile_cnts = self.scratch.moe_dec_meta.slice(5632, 1024)?;
                    let gather_tok = self.scratch.moe_dec_meta.slice(6656, 1024)?;
                    let gather_wt = self.scratch.moe_dec_meta.slice(7680, 1024)?;
                    let split_args = MoeSplitDecArgs {
                        rows,
                        top_k,
                        n_experts: ne,
                        hidden_dim: eh,
                        latent_dim: ld,
                        split_k: 8,
                        max_tiles,
                        clamp_scale: self.cfg.clamped_relu2_scale,
                    };
                    ops::moe_plan_dedup_tiles(
                        self.backend.as_ref(),
                        split_args,
                        &MoePlanDedupViews {
                            topk_ids: self.scratch.topk_ids.view(),
                            topk_weights: self.scratch.topk_weights.view(),
                            d_num_uniq,
                            uniq_ids,
                            uniq_offs,
                            uniq_cnts,
                            d_num_tiles,
                            tile_ids,
                            tile_offs,
                            tile_cnts,
                            gather_tok,
                            gather_wt,
                            out_accum_f32: self.scratch.moe_latent_out.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(rows >= 15);
                    ops::moe_w1_n768_2np(
                        self.backend.as_ref(),
                        split_args,
                        &MoeW1N768Views {
                            x_latent_f32: self.scratch.moe_latent_in.view(),
                            d_num_uniq,
                            uniq_ids,
                            uniq_offs,
                            uniq_cnts,
                            gather_tok,
                            w1_data: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            w1_sc2_u64: w1_sc2.view(),
                            inter_out: self.scratch.moe_dec_inter.view(),
                            act_mask_u8: self.scratch.moe_dec_mask.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(false);
                    ops::moe_w2_lean128(
                        self.backend.as_ref(),
                        split_args,
                        &MoeW2Lean128Views {
                            inter_in: self.scratch.moe_dec_inter.view(),
                            act_mask: self.scratch.moe_dec_mask.view(),
                            d_num_tiles,
                            tile_ids,
                            tile_offs,
                            tile_cnts,
                            gather_tok,
                            gather_wt,
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            w2_sc4_pk: compacted.w2_sc4_pk.as_ref().map(DeviceBuffer::view),
                            w2_sc4_meta: compacted.w2_sc4_meta.as_ref().map(DeviceBuffer::view),
                            out_accum_f32: self.scratch.moe_latent_out.view(),
                        },
                    )?;
                    self.backend.set_branch_priority_high(true);
                    ops::rmsnorm_bf16(
                        self.backend.as_ref(),
                        NormArgs { rows, dim: ld, eps },
                        self.scratch.moe_latent_out.view(),
                        moe_w.routed_expert_norm.view(),
                        self.scratch.moe_latent_normed.view(),
                    )?;
                    if self.caps.bf16_p12
                        && let Some(pu) = moe_w.p12_up.as_ref()
                    {
                        ops::bf16_p12_soa_tc_k768(
                            self.backend.as_ref(),
                            rows,
                            d,
                            self.scratch.moe_latent_normed.view(),
                            pu,
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    } else {
                        ops::linear_bf16_v8(
                            self.backend.as_ref(),
                            LinearArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                            },
                            self.scratch.moe_latent_normed.view(),
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    }
                    self.backend.set_branch_priority_high(false);
                    routed_up_done = true;
                } else {
                    let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                    let k_splits = if rows == 1 {
                        MOE_W1W2_K_SPLITS_MAX
                    } else {
                        6u32.min(MOE_W1W2_K_SPLITS_MAX)
                    };
                    ops::linear_bf16_split2(
                        self.backend.as_ref(),
                        LinearSplit2Args {
                            rows,
                            in_dim: d,
                            d0: ne,
                            d1: ld,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.w_gate_down.view(),
                        self.scratch.router_logits.view(),
                        self.scratch.moe_latent_in.view(),
                    )?;
                    ops::moe_route_sigmoid_bias(
                        self.backend.as_ref(),
                        MoeRouteArgs {
                            rows,
                            n_experts: ne,
                            top_k,
                            routed_scale: moe_cfg.routed_scale,
                        },
                        self.scratch.router_logits.view(),
                        moe_w.router_biases.view(),
                        self.scratch.topk_ids.view(),
                        self.scratch.topk_weights.view(),
                    )?;
                    ops::moe_plan_groups(
                        self.backend.as_ref(),
                        MoePlanArgs {
                            rows,
                            top_k,
                            n_experts: ne,
                            max_items,
                        },
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_sorted_pairs.view(),
                        self.scratch.moe_work_items.view(),
                        self.scratch.moe_num_items.view(),
                    )?;
                    ops::moe_mxfp4_w1w2_fused(
                        self.backend.as_ref(),
                        MoeW1W2FusedArgs {
                            rows,
                            top_k,
                            in_dim: ld,
                            out_dim: ld,
                            orig_k_blocks: eh / 32,
                            k_splits,
                            clamp_scale: self.cfg.clamped_relu2_scale,
                        },
                        max_items,
                        &MoeW1W2FusedViews {
                            input: self.scratch.moe_latent_in.view(),
                            w1_compact: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            live_blk_idx: compacted.live_blk_idx.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            slots_part: self.scratch.moe_w2_slots.view(),
                        },
                    )?;
                    ops::moe_reduce_topk_split(
                        self.backend.as_ref(),
                        MoeReduceSplitArgs {
                            rows,
                            top_k,
                            dim: ld,
                            k_splits,
                        },
                        self.scratch.moe_w2_slots.view(),
                        self.scratch.topk_weights.view(),
                        self.scratch.moe_latent_out.view(),
                    )?;
                }
                self.backend.resume()?;
                forked_moe_side = true;
            } else {
                self.backend.copy_d2d(
                    self.scratch
                        .shortcut_in
                        .view()
                        .slice(0, u64::from(rows) * row_bytes)?,
                    self.scratch
                        .residual
                        .view()
                        .slice(0, u64::from(rows) * row_bytes)?,
                )?;
            }
        }

        // Pre-attention RMSNorm.
        ops::rmsnorm_bf16(
            self.backend.as_ref(),
            NormArgs { rows, dim: d, eps },
            self.scratch.residual.view(),
            self.weights.layers[layer_idx].attn_norm.view(),
            self.scratch.normed.view(),
        )?;

        // Sparse MQA + DSA indexer (always writes KV + indexer K cache).
        self.run_mtp_sparse_mqa(win, layer_idx, need_layer_out)?;

        // During absorb on the final MTP layer, only KV + indexer K cache entries are needed.
        if !need_layer_out {
            return Ok(());
        }

        // residual = residual + attn_out
        ops::add_f32(
            self.backend.as_ref(),
            count,
            self.scratch.residual.view(),
            self.scratch.mqa_proj_out.view(),
            self.scratch.residual.view(),
        )?;

        // Post-attention RMSNorm (`ffn_norm`).
        ops::rmsnorm_bf16(
            self.backend.as_ref(),
            NormArgs { rows, dim: d, eps },
            self.scratch.residual.view(),
            self.weights.layers[layer_idx].ffn_norm.view(),
            self.scratch.normed.view(),
        )?;

        match &self.weights.layers[layer_idx].ffn {
            MtpFfnWeights::Dense(dense) => {
                let h = self.cfg.hidden_dim;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: h,
                    },
                    self.scratch.normed.view(),
                    dense.w1.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                ops::clamped_relu2_f32(
                    self.backend.as_ref(),
                    rows * h,
                    self.cfg.clamped_relu2_scale,
                    self.scratch.ffn_hidden.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: h,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    dense.w2.view(),
                    self.scratch.ffn_out.view(),
                )?;
                ops::add_f32(
                    self.backend.as_ref(),
                    count,
                    self.scratch.residual.view(),
                    self.scratch.ffn_out.view(),
                    self.scratch.residual.view(),
                )?;
            }
            MtpFfnWeights::Moe(moe_w) => {
                let moe_cfg = self
                    .cfg
                    .moe
                    .as_ref()
                    .ok_or_else(|| CoreError::ConfigMissing {
                        key: "moe".to_owned(),
                    })?;
                let eh = moe_cfg.expert_hidden_dim;
                let ld = moe_cfg.expert_latent_dim;
                if forked_moe_side {
                    if let Some(mx8_w1) = &moe_w.mx8_shared_w1 {
                        ops::linear_mxfp8_relu2(
                            self.backend.as_ref(),
                            LinearRelu2Args {
                                rows,
                                in_dim: d,
                                out_dim: eh,
                                clamp_scale: self.cfg.clamped_relu2_scale,
                            },
                            self.scratch.normed.view(),
                            mx8_w1,
                            self.scratch.ffn_hidden.view(),
                        )?;
                    } else {
                        ops::linear_bf16_v8_relu2(
                            self.backend.as_ref(),
                            LinearRelu2Args {
                                rows,
                                in_dim: d,
                                out_dim: eh,
                                clamp_scale: self.cfg.clamped_relu2_scale,
                            },
                            self.scratch.normed.view(),
                            moe_w.shared_w1.view(),
                            self.scratch.ffn_hidden.view(),
                        )?;
                    }
                    self.mtp_linear_opt_mx8(
                        LinearArgs {
                            rows,
                            in_dim: eh,
                            out_dim: d,
                        },
                        self.scratch.ffn_hidden.view(),
                        moe_w.shared_w2.view(),
                        moe_w.mx8_shared_w2.as_ref(),
                        self.scratch.ffn_out.view(),
                    )?;
                    self.backend.join()?;
                    if !routed_up_done {
                        ops::rmsnorm_bf16(
                            self.backend.as_ref(),
                            NormArgs { rows, dim: ld, eps },
                            self.scratch.moe_latent_out.view(),
                            moe_w.routed_expert_norm.view(),
                            self.scratch.moe_latent_normed.view(),
                        )?;
                        self.mtp_linear(
                            LinearArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                            },
                            self.scratch.moe_latent_normed.view(),
                            moe_w.up_proj.view(),
                            self.scratch.moe_routed_out.view(),
                        )?;
                    }
                    ops::add3_f32(
                        self.backend.as_ref(),
                        count,
                        self.scratch.residual.view(),
                        self.scratch.moe_routed_out.view(),
                        self.scratch.ffn_out.view(),
                        self.scratch.residual.view(),
                    )?;
                    return Ok(());
                }
                if let Some(sc_norm) = &moe_w.shortcut_pre_norm {
                    ops::rmsnorm_bf16(
                        self.backend.as_ref(),
                        NormArgs { rows, dim: d, eps },
                        self.scratch.shortcut_in.view(),
                        sc_norm.view(),
                        self.scratch.routed_in.view(),
                    )?;
                } else {
                    self.backend.copy_d2d(
                        self.scratch
                            .routed_in
                            .view()
                            .slice(0, u64::from(rows) * row_bytes)?,
                        self.scratch
                            .normed
                            .view()
                            .slice(0, u64::from(rows) * row_bytes)?,
                    )?;
                }
                // Shared expert on `normed`.
                let eh = moe_cfg.expert_hidden_dim;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: eh,
                    },
                    self.scratch.normed.view(),
                    moe_w.shared_w1.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                ops::clamped_relu2_f32(
                    self.backend.as_ref(),
                    rows * eh,
                    self.cfg.clamped_relu2_scale,
                    self.scratch.ffn_hidden.view(),
                    self.scratch.ffn_hidden.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: eh,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    moe_w.shared_w2.view(),
                    self.scratch.ffn_out.view(),
                )?;
                // Routed experts on `routed_in` (exact FP32 router + down_proj).
                let ne = moe_cfg.num_experts;
                let top_k = moe_cfg.num_experts_per_tok;
                let ld = moe_cfg.expert_latent_dim;
                if rows <= 4 && self.caps.linear_v8 {
                    ops::linear_bf16_split2(
                        self.backend.as_ref(),
                        LinearSplit2Args {
                            rows,
                            in_dim: d,
                            d0: ne,
                            d1: ld,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.w_gate_down.view(),
                        self.scratch.router_logits.view(),
                        self.scratch.moe_latent_in.view(),
                    )?;
                } else {
                    ops::linear_bf16_direct(
                        self.backend.as_ref(),
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: ne,
                        },
                        self.scratch.routed_in.view(),
                        moe_w.gate_down_slice(0)?,
                        self.scratch.router_logits.view(),
                    )?;
                    ops::linear_bf16(
                        self.backend.as_ref(),
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: ld,
                        },
                        self.scratch.routed_in.view(),
                        self.scratch.x_bf16.view(),
                        moe_w.gate_down_slice(1)?,
                        self.scratch.moe_latent_in.view(),
                    )?;
                }
                ops::moe_route_sigmoid_bias(
                    self.backend.as_ref(),
                    MoeRouteArgs {
                        rows,
                        n_experts: ne,
                        top_k,
                        routed_scale: moe_cfg.routed_scale,
                    },
                    self.scratch.router_logits.view(),
                    moe_w.router_biases.view(),
                    self.scratch.topk_ids.view(),
                    self.scratch.topk_weights.view(),
                )?;
                let w1_args = MoeW1Args {
                    rows,
                    top_k,
                    in_dim: ld,
                    out_dim: eh,
                    clamp_scale: self.cfg.clamped_relu2_scale,
                };
                let w2_args = MoeW2Args {
                    rows,
                    top_k,
                    in_dim: eh,
                    out_dim: ld,
                };
                if let Some(compacted) = moe_w.bank.compacted()
                    && self.caps.moe_compact_sparse
                {
                    let total_pairs = rows * top_k;
                    let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                    let mask_words = eh.div_ceil(32);
                    ops::moe_plan_groups(
                        self.backend.as_ref(),
                        MoePlanArgs {
                            rows,
                            top_k,
                            n_experts: ne,
                            max_items,
                        },
                        self.scratch.topk_ids.view(),
                        self.scratch.moe_sorted_pairs.view(),
                        self.scratch.moe_work_items.view(),
                        self.scratch.moe_num_items.view(),
                    )?;
                    ops::moe_mxfp4_w1_compact_grouped(
                        self.backend.as_ref(),
                        MoeW1CompactArgs {
                            rows,
                            top_k,
                            in_dim: ld,
                            max_out_dim: eh,
                            mask_words,
                            clamp_scale: self.cfg.clamped_relu2_scale,
                        },
                        compacted.max_live,
                        max_items,
                        &MoeW1CompactViews {
                            input: self.scratch.moe_latent_in.view(),
                            w1_compact: compacted.w1_compact.view(),
                            s1_compact: compacted.s1_compact.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            act_out: self.scratch.moe_act.view(),
                            act_mask: self.scratch.moe_act_mask.view(),
                        },
                    )?;
                    ops::moe_mxfp4_w2_colmajor_sparse(
                        self.backend.as_ref(),
                        MoeW2SparseArgs {
                            rows,
                            top_k,
                            max_in_dim: eh,
                            out_dim: ld,
                            orig_k_blocks: eh / 32,
                            mask_words,
                        },
                        max_items,
                        &MoeW2SparseViews {
                            act: self.scratch.moe_act.view(),
                            act_mask: self.scratch.moe_act_mask.view(),
                            w2_col: compacted.w2_col.view(),
                            s2_blk: compacted.s2_blk.view(),
                            live_blk_idx: compacted.live_blk_idx.view(),
                            meta: compacted.meta.view(),
                            sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                            items: self.scratch.moe_work_items.view(),
                            num_items: self.scratch.moe_num_items.view(),
                            slots_out: self.scratch.moe_w2_slots.view(),
                        },
                    )?;
                } else {
                    let ([w1, s1, w2, s2], grouped) = moe_w.bank.prepare(
                        self.backend.as_ref(),
                        self.scratch.topk_ids.view(),
                        rows * top_k,
                        ne,
                    )?;
                    if grouped && rows >= MOE_GROUP_MIN_ROWS {
                        let total_pairs = rows * top_k;
                        let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                        ops::moe_plan_groups(
                            self.backend.as_ref(),
                            MoePlanArgs {
                                rows,
                                top_k,
                                n_experts: ne,
                                max_items,
                            },
                            self.scratch.topk_ids.view(),
                            self.scratch.moe_sorted_pairs.view(),
                            self.scratch.moe_work_items.view(),
                            self.scratch.moe_num_items.view(),
                        )?;
                        ops::moe_mxfp4_w1_grouped(
                            self.backend.as_ref(),
                            w1_args,
                            max_items,
                            &MoeGroupedViews {
                                input: self.scratch.moe_latent_in.view(),
                                weight: w1,
                                scales: s1,
                                sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                                items: self.scratch.moe_work_items.view(),
                                num_items: self.scratch.moe_num_items.view(),
                                output: self.scratch.moe_act.view(),
                            },
                        )?;
                        ops::moe_mxfp4_w2_grouped(
                            self.backend.as_ref(),
                            w2_args,
                            max_items,
                            &MoeGroupedViews {
                                input: self.scratch.moe_act.view(),
                                weight: w2,
                                scales: s2,
                                sorted_pairs: self.scratch.moe_sorted_pairs.view(),
                                items: self.scratch.moe_work_items.view(),
                                num_items: self.scratch.moe_num_items.view(),
                                output: self.scratch.moe_w2_slots.view(),
                            },
                        )?;
                    } else {
                        ops::moe_mxfp4_w1(
                            self.backend.as_ref(),
                            w1_args,
                            self.scratch.moe_latent_in.view(),
                            w1,
                            s1,
                            self.scratch.topk_ids.view(),
                            self.scratch.moe_act.view(),
                        )?;
                        ops::moe_mxfp4_w2(
                            self.backend.as_ref(),
                            w2_args,
                            self.scratch.moe_act.view(),
                            w2,
                            s2,
                            self.scratch.topk_ids.view(),
                            self.scratch.moe_w2_slots.view(),
                        )?;
                    }
                }
                ops::moe_reduce_topk(
                    self.backend.as_ref(),
                    w2_args,
                    self.scratch.moe_w2_slots.view(),
                    self.scratch.topk_weights.view(),
                    self.scratch.moe_latent_out.view(),
                )?;
                ops::rmsnorm_bf16(
                    self.backend.as_ref(),
                    NormArgs { rows, dim: ld, eps },
                    self.scratch.moe_latent_out.view(),
                    moe_w.routed_expert_norm.view(),
                    self.scratch.moe_latent_normed.view(),
                )?;
                self.mtp_linear(
                    LinearArgs {
                        rows,
                        in_dim: ld,
                        out_dim: d,
                    },
                    self.scratch.moe_latent_normed.view(),
                    moe_w.up_proj.view(),
                    self.scratch.moe_routed_out.view(),
                )?;
                ops::add3_f32(
                    self.backend.as_ref(),
                    count,
                    self.scratch.residual.view(),
                    self.scratch.moe_routed_out.view(),
                    self.scratch.ffn_out.view(),
                    self.scratch.residual.view(),
                )?;
            }
        }
        Ok(())
    }

    fn run_mtp_sparse_mqa(
        &mut self,
        win: MtpStepWindow,
        layer_idx: usize,
        need_attn_out: bool,
    ) -> CoreResult<()> {
        let MtpStepWindow {
            session,
            rows,
            pos0,
            kv_cap,
            use_pos_dev,
            pos_offset,
            ..
        } = win;
        let d = self.cfg.dim;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let dsa = &self.mtp.dsa;
        let idx_h = dsa.n_heads;
        let idx_d = dsa.head_dim;
        let w = &self.weights.layers[layer_idx].attn;

        // Project Q/K/V/idx_k (fused 4-way launch on decode when Q is also needed).
        let fused_qkv = rows <= ops::V8_BATCH_MAX_ROWS && self.caps.linear_v8 && need_attn_out;
        let fused_kv_only = rows <= ops::V8_BATCH_MAX_ROWS && self.caps.linear_v8 && !need_attn_out;
        if fused_qkv {
            let split4_args = LinearSplit4Args {
                rows,
                in_dim: d,
                d0: q_dim,
                d1: kv_dim,
                d2: kv_dim,
                d3: idx_d,
            };
            let split4_views = Split4Views {
                o0: self.scratch.mqa_q.view(),
                o1: self.scratch.mqa_k.view(),
                o2: self.scratch.mqa_v.view(),
                o3: self.scratch.idx_k.view(),
            };
            if let Some(mx8) = &w.mx8_in {
                ops::linear_mxfp8_split4(
                    self.backend.as_ref(),
                    split4_args,
                    self.scratch.normed.view(),
                    mx8,
                    w.w_in.view(),
                    &split4_views,
                )?;
            } else {
                ops::linear_bf16_split4(
                    self.backend.as_ref(),
                    split4_args,
                    self.scratch.normed.view(),
                    w.w_in.view(),
                    &split4_views,
                )?;
            }
        } else if fused_kv_only && let Some(mx8) = &w.mx8_in {
            // Cache-only settle: slice past Q rows (`q_dim`) and compute K, V (MXFP8) + idx_k (BF16)
            // in one fused launch instead of 3 separate BF16 projections.
            let kv_idx_rows = kv_dim + kv_dim + idx_d;
            let data_off = u64::from(q_dim) * u64::from(d);
            let data_len = u64::from(kv_dim + kv_dim) * u64::from(d);
            let scale_off = u64::from(q_dim) * u64::from(d / 32);
            let scale_len = u64::from(kv_dim + kv_dim) * u64::from(d / 32);
            let bf16_off = u64::from(q_dim) * u64::from(d) * 2;
            let bf16_len = u64::from(kv_idx_rows) * u64::from(d) * 2;
            ops::linear_mxfp8_split4_views(
                self.backend.as_ref(),
                LinearSplit4Args {
                    rows,
                    in_dim: d,
                    d0: 0,
                    d1: kv_dim,
                    d2: kv_dim,
                    d3: idx_d,
                },
                self.scratch.normed.view(),
                mx8.data.slice(data_off, data_len)?,
                mx8.scale.slice(scale_off, scale_len)?,
                w.w_in.slice(bf16_off, bf16_len)?,
                &Split4Views {
                    o0: self.scratch.mqa_k.view(),
                    o1: self.scratch.mqa_k.view(),
                    o2: self.scratch.mqa_v.view(),
                    o3: self.scratch.idx_k.view(),
                },
            )?;
        } else {
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: kv_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(1)?,
                self.scratch.mqa_k.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: kv_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(2)?,
                self.scratch.mqa_v.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_d,
                },
                self.scratch.normed.view(),
                w.in_slice(3)?,
                self.scratch.idx_k.view(),
            )?;
        }

        {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let kv = &sess.layers[layer_idx];
            if use_pos_dev {
                let dpos_args = KvWriteDposArgs {
                    rows,
                    head_dim: self.cfg.head_dim,
                    kv_cap,
                    pos_offset,
                    eps: 0.0,
                    amax_floor: 0.0,
                };
                if dsa.fp8_kv_cache {
                    ops::mqa_fp8_kv_write_dpos(
                        self.backend.as_ref(),
                        dpos_args,
                        self.scratch.mqa_k.view(),
                        self.scratch.mqa_v.view(),
                        self.scratch.pos_dev.view(),
                        kv.kv_cache.view(),
                    )?;
                } else {
                    ops::mqa_bf16_kv_write_dpos(
                        self.backend.as_ref(),
                        dpos_args,
                        self.scratch.mqa_k.view(),
                        self.scratch.mqa_v.view(),
                        self.scratch.pos_dev.view(),
                        kv.kv_cache.view(),
                    )?;
                }
                ops::idx_k_cache_write_dpos(
                    self.backend.as_ref(),
                    KvWriteDposArgs {
                        rows,
                        head_dim: idx_d,
                        kv_cap,
                        pos_offset,
                        eps: dsa.norm_eps,
                        amax_floor: DSA_IDX_AMAX_FLOOR,
                    },
                    self.scratch.idx_k.view(),
                    w.indexer.k_norm_w.view(),
                    w.indexer.k_norm_b.view(),
                    self.scratch.pos_dev.view(),
                    kv.idx_k_cache.view(),
                )?;
            } else {
                if dsa.fp8_kv_cache {
                    ops::mqa_fp8_kv_write(
                        self.backend.as_ref(),
                        MqaKvWriteArgs {
                            rows,
                            head_dim: self.cfg.head_dim,
                            pos0,
                            kv_cap,
                            amax_floor: 0.0,
                        },
                        self.scratch.mqa_k.view(),
                        self.scratch.mqa_v.view(),
                        kv.kv_cache.view(),
                    )?;
                } else {
                    ops::mqa_bf16_kv_write(
                        self.backend.as_ref(),
                        MqaKvWriteArgs {
                            rows,
                            head_dim: self.cfg.head_dim,
                            pos0,
                            kv_cap,
                            amax_floor: 0.0,
                        },
                        self.scratch.mqa_k.view(),
                        self.scratch.mqa_v.view(),
                        kv.kv_cache.view(),
                    )?;
                }
                ops::idx_k_cache_write(
                    self.backend.as_ref(),
                    IdxKCacheArgs {
                        rows,
                        head_dim: idx_d,
                        pos0,
                        kv_cap,
                        eps: dsa.norm_eps,
                        amax_floor: DSA_IDX_AMAX_FLOOR,
                    },
                    self.scratch.idx_k.view(),
                    w.indexer.k_norm_w.view(),
                    w.indexer.k_norm_b.view(),
                    kv.idx_k_cache.view(),
                )?;
            }
        }

        // On the final MTP layer during absorb, KV + indexer K are all that's needed.
        if !need_attn_out {
            return Ok(());
        }

        if !fused_qkv {
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                self.scratch.normed.view(),
                w.in_slice(0)?,
                self.scratch.mqa_q.view(),
            )?;
        }

        let seq_len_max = pos0 + rows;
        if !use_pos_dev && seq_len_max > dsa.topk {
            ops::layernorm_bf16(
                self.backend.as_ref(),
                NormArgs {
                    rows,
                    dim: d,
                    eps: dsa.norm_eps,
                },
                self.scratch.normed.view(),
                w.indexer.q_input_norm_w.view(),
                w.indexer.q_input_norm_b.view(),
                self.scratch.idx_q_in.view(),
            )?;
            self.mtp_linear_opt_mx8(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h * idx_d,
                },
                self.scratch.idx_q_in.view(),
                w.indexer.wq_b.view(),
                w.indexer.mx8_wq_b.as_ref(),
                self.scratch.idx_q.view(),
            )?;
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h,
                },
                self.scratch.normed.view(),
                w.indexer.weights_proj.view(),
                self.scratch.idx_w_raw.view(),
            )?;
            let weights_scale = (idx_d as f32).powf(-0.5) * (idx_h as f32).powf(-0.5);
            ops::idx_q_quant(
                self.backend.as_ref(),
                IdxQQuantArgs {
                    rows,
                    n_heads: idx_h,
                    head_dim: idx_d,
                    weights_scale,
                    amax_floor: DSA_IDX_AMAX_FLOOR,
                },
                self.scratch.idx_q.view(),
                self.scratch.idx_w_raw.view(),
                self.scratch.idx_q_fp8.view(),
                self.scratch.idx_w_scaled.view(),
            )?;

            // Sub-chunk scoring so scratch stays <= 128 MiB at 1M context.
            let chunk_cap = rows.min(IDX_SCORE_CHUNK_ROWS);
            let score_stride = seq_len_max;
            let score_bytes = u64::from(chunk_cap) * u64::from(score_stride) * 4;
            self.scratch.ensure_idx_scores(&self.backend, score_bytes)?;
            let use_mb = seq_len_max > IDX_TOPK_MULTIBLOCK_MIN_SEQ;
            if use_mb {
                self.scratch.ensure_idx_mb(&self.backend, chunk_cap)?;
            }

            let idx_k_view = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?
                .layers[layer_idx]
                .idx_k_cache
                .view();
            let scores_view = self
                .scratch
                .idx_scores
                .as_ref()
                .expect("allocated by ensure_idx_scores")
                .view();

            let mut done = 0u32;
            while done < rows {
                let cr = (rows - done).min(IDX_SCORE_CHUNK_ROWS);
                let q_off = u64::from(done) * u64::from(idx_h) * u64::from(idx_d);
                let q_len = u64::from(cr) * u64::from(idx_h) * u64::from(idx_d);
                let w_off = u64::from(done) * u64::from(idx_h) * 4;
                let w_len = u64::from(cr) * u64::from(idx_h) * 4;
                let topk_off = u64::from(done) * u64::from(dsa.topk) * 4;
                let topk_len = u64::from(cr) * u64::from(dsa.topk) * 4;
                let c_stride = pos0 + done + cr;
                ops::idx_scores(
                    self.backend.as_ref(),
                    IdxScoresArgs {
                        rows: cr,
                        n_heads: idx_h,
                        head_dim: idx_d,
                        pos0: pos0 + done,
                        score_stride: c_stride,
                    },
                    self.scratch.idx_q_fp8.view().slice(q_off, q_len)?,
                    self.scratch.idx_w_scaled.view().slice(w_off, w_len)?,
                    idx_k_view,
                    scores_view,
                )?;
                let topk_args = IdxTopkArgs {
                    rows: cr,
                    pos0: pos0 + done,
                    score_stride: c_stride,
                    topk: dsa.topk,
                };
                let topk_dst = self.scratch.idx_topk.view().slice(topk_off, topk_len)?;
                if c_stride > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                    let hist_view = self
                        .scratch
                        .idx_mb_hist
                        .as_ref()
                        .expect("allocated by ensure_idx_mb")
                        .view();
                    let meta_view = self
                        .scratch
                        .idx_mb_meta
                        .as_ref()
                        .expect("allocated by ensure_idx_mb")
                        .view();
                    ops::idx_topk_multiblock(
                        self.backend.as_ref(),
                        topk_args,
                        &IdxTopkMbViews {
                            scores: scores_view,
                            hist: hist_view,
                            meta: meta_view,
                            topk_out: topk_dst,
                        },
                    )?;
                } else {
                    ops::idx_topk_select(self.backend.as_ref(), topk_args, scores_view, topk_dst)?;
                }
                done += cr;
            }
        }

        let kv_view = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?
            .layers[layer_idx]
            .kv_cache
            .view();
        let scale = (self.cfg.head_dim as f32).powf(-0.5);
        let max_keys = seq_len_max.min(dsa.topk);
        if self.caps.mqa_sharedkv && rows <= 4 && self.cfg.n_heads == 16 && self.cfg.head_dim == 256
        {
            let shared_args = MqaSharedKvArgs {
                rows,
                n_heads: self.cfg.n_heads,
                head_dim: self.cfg.head_dim,
                pos0,
                topk: dsa.topk,
                use_pos_dev: u32::from(use_pos_dev),
                pos_offset,
                scale,
            };
            ops::mqa_sharedkv_splitk(
                self.backend.as_ref(),
                shared_args,
                ops::MqaPositions::Single(self.scratch.pos_dev.view()),
                dsa.fp8_kv_cache,
                &MqaSplitkViews {
                    q: self.scratch.mqa_q.view(),
                    kv_cache: kv_view,
                    topk_indices: self.scratch.idx_topk.view(),
                    partial_acc: self.scratch.mqa_splitk_acc.view(),
                    partial_ml: self.scratch.mqa_splitk_ml.view(),
                    out: self.scratch.mqa_attn_out.view(),
                },
            )?;
        } else if rows <= 4 && max_keys >= 256 {
            let split_args = MqaAttnSplitkArgs {
                rows,
                n_heads: self.cfg.n_heads,
                head_dim: self.cfg.head_dim,
                pos0,
                topk: dsa.topk,
                splits: MQA_SPLITK_SPLITS,
                scale,
            };
            let views = MqaSplitkViews {
                q: self.scratch.mqa_q.view(),
                kv_cache: kv_view,
                topk_indices: self.scratch.idx_topk.view(),
                partial_acc: self.scratch.mqa_splitk_acc.view(),
                partial_ml: self.scratch.mqa_splitk_ml.view(),
                out: self.scratch.mqa_attn_out.view(),
            };
            if dsa.fp8_kv_cache {
                ops::mqa_fp8_attn_splitk(self.backend.as_ref(), split_args, &views)?;
            } else {
                ops::mqa_bf16_attn_splitk(self.backend.as_ref(), split_args, &views)?;
            }
        } else {
            let attn_args = MqaAttnArgs {
                rows,
                n_heads: self.cfg.n_heads,
                head_dim: self.cfg.head_dim,
                pos0,
                topk: dsa.topk,
                scale,
            };
            if dsa.fp8_kv_cache {
                ops::mqa_fp8_attn(
                    self.backend.as_ref(),
                    attn_args,
                    self.scratch.mqa_q.view(),
                    kv_view,
                    self.scratch.idx_topk.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            } else {
                ops::mqa_bf16_attn(
                    self.backend.as_ref(),
                    attn_args,
                    self.scratch.mqa_q.view(),
                    kv_view,
                    self.scratch.idx_topk.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            }
        }

        self.mtp_linear_opt_mx8(
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            self.scratch.mqa_attn_out.view(),
            w.wo.view(),
            w.mx8_wo.as_ref(),
            self.scratch.mqa_proj_out.view(),
        )?;
        Ok(())
    }
}

fn compute_bf16_slices<const N: usize>(rows: [u64; N], in_dim: u64) -> [(u64, u64); N] {
    let mut out = [(0u64, 0u64); N];
    let mut off = 0u64;
    for i in 0..N {
        let len = rows[i] * in_dim * 2;
        out[i] = (off, len);
        off += len;
    }
    out
}

fn load_mtp_layer(
    dir: &ConsolidatedDir,
    backend: &Arc<dyn Backend>,
    cfg: &NemoChonkConfig,
    mtp: &MtpConfig,
    idx: u32,
    caps: FastCaps,
    scratch: &mut super::stream::LoadScratch,
) -> CoreResult<MtpLayerWeights> {
    let p = format!("mtp_layers.{idx}");
    let d = u64::from(cfg.dim);
    let q_dim = u64::from(cfg.n_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.n_kv_heads) * u64::from(cfg.head_dim);
    let dsa: &DsaConfig = &mtp.dsa;
    let idx_h = u64::from(dsa.n_heads);
    let idx_d = u64::from(dsa.head_dim);
    let tag = MemTag::DraftWeights;

    let attn_norm = dir.upload(
        backend,
        tag,
        &format!("{p}.attention_norm.weight"),
        StDType::Bf16,
        &[d],
    )?;
    let indexer = IndexerWeights {
        q_input_norm_w: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.q_input_norm.weight"),
            StDType::Bf16,
            &[d],
        )?,
        q_input_norm_b: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.q_input_norm.bias"),
            StDType::Bf16,
            &[d],
        )?,
        wq_b: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.wq_b.weight"),
            StDType::Bf16,
            &[idx_h * idx_d, d],
        )?,
        mx8_wq_b: None,
        k_norm_w: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.k_norm.weight"),
            StDType::Bf16,
            &[idx_d],
        )?,
        k_norm_b: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.k_norm.bias"),
            StDType::Bf16,
            &[idx_d],
        )?,
        weights_proj: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.weights_proj.weight"),
            StDType::Bf16,
            &[idx_h, d],
        )?,
    };
    let query_name = format!("{p}.attention.wq.weight");
    let key_name = format!("{p}.attention.wk.weight");
    let val_name = format!("{p}.attention.wv.weight");
    let idx_key_name = format!("{p}.attention.indexer.wk.weight");
    let w_in = dir.upload_stacked_bf16(
        backend,
        &mut scratch.dense,
        tag,
        &[
            (&query_name, [q_dim, d]),
            (&key_name, [kv_dim, d]),
            (&val_name, [kv_dim, d]),
            (&idx_key_name, [idx_d, d]),
        ],
    )?;
    let attn = SparseMqaWeights {
        w_in,
        mx8_in: None,
        w_in_slices: compute_bf16_slices([q_dim, kv_dim, kv_dim, idx_d], d),
        wo: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.wo.weight"),
            StDType::Bf16,
            &[d, q_dim],
        )?,
        mx8_wo: None,
        indexer,
    };
    let ffn_norm = dir.upload(
        backend,
        tag,
        &format!("{p}.ffn_norm.weight"),
        StDType::Bf16,
        &[d],
    )?;

    let ffn = if mtp.is_moe {
        let moe: &MoeConfig = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
            key: "moe".to_owned(),
        })?;
        let ne = u64::from(moe.num_experts);
        let ld = u64::from(moe.expert_latent_dim);
        let eh = u64::from(moe.expert_hidden_dim);
        let shortcut_pre_norm = if mtp.shortcut_moe {
            Some(dir.upload(
                backend,
                tag,
                &format!("{p}.shortcut_moe_pre_norm.weight"),
                StDType::Bf16,
                &[d],
            )?)
        } else {
            None
        };
        let n_gate = format!("{p}.gate.weight");
        let n_down = format!("{p}.routed_expert_down_proj.weight");
        let w_gate_down = dir.upload_stacked_bf16(
            backend,
            &mut scratch.dense,
            tag,
            &[(&n_gate, [ne, d]), (&n_down, [ld, d])],
        )?;
        let router_biases = dir.upload(
            backend,
            tag,
            &format!("{p}.router_biases"),
            StDType::F32,
            &[ne],
        )?;
        let routed_expert_norm = dir.upload(
            backend,
            tag,
            &format!("{p}.routed_expert_norm.weight"),
            StDType::Bf16,
            &[ld],
        )?;
        let up_proj = dir.upload(
            backend,
            tag,
            &format!("{p}.routed_expert_up_proj.weight"),
            StDType::Bf16,
            &[d, ld],
        )?;
        let shared_w1 = dir.upload(
            backend,
            tag,
            &format!("{p}.shared_experts.w1.weight"),
            StDType::Bf16,
            &[eh, d],
        )?;
        let shared_w2 = dir.upload(
            backend,
            tag,
            &format!("{p}.shared_experts.w2.weight"),
            StDType::Bf16,
            &[d, eh],
        )?;
        let bank = if caps.moe_compact_sparse {
            super::stream::Bank::load_compacted(dir, backend, scratch, tag, &p, [ne, ld, eh])?
        } else {
            super::stream::Bank::load(dir, &p, || {
                let w1_stride = eh * (ld / 2);
                let s1_stride = eh * (ld / 32);
                let w2_stride = ld * (eh / 2);
                let s2_stride = ld * (eh / 32);
                let experts_w1 = dir.upload_stacked_experts(
                    backend,
                    &mut scratch.dense,
                    &ExpertStackDesc {
                        tag,
                        count: ne,
                        stride: w1_stride,
                        dtype: StDType::U8,
                        shape: &[eh, ld / 2],
                    },
                    |e| format!("{p}.experts.{e}.w1.weight"),
                )?;
                let experts_w1_scale = dir.upload_stacked_experts(
                    backend,
                    &mut scratch.dense,
                    &ExpertStackDesc {
                        tag,
                        count: ne,
                        stride: s1_stride,
                        dtype: StDType::U8,
                        shape: &[eh, ld / 32],
                    },
                    |e| format!("{p}.experts.{e}.w1.weight_scale"),
                )?;
                let experts_w2 = dir.upload_stacked_experts(
                    backend,
                    &mut scratch.dense,
                    &ExpertStackDesc {
                        tag,
                        count: ne,
                        stride: w2_stride,
                        dtype: StDType::U8,
                        shape: &[ld, eh / 2],
                    },
                    |e| format!("{p}.experts.{e}.w2.weight"),
                )?;
                let experts_w2_scale = dir.upload_stacked_experts(
                    backend,
                    &mut scratch.dense,
                    &ExpertStackDesc {
                        tag,
                        count: ne,
                        stride: s2_stride,
                        dtype: StDType::U8,
                        shape: &[ld, eh / 32],
                    },
                    |e| format!("{p}.experts.{e}.w2.weight_scale"),
                )?;
                Ok([experts_w1, experts_w1_scale, experts_w2, experts_w2_scale])
            })?
        };
        MtpFfnWeights::Moe(Box::new(MtpMoeWeights {
            shortcut_pre_norm,
            w_gate_down,
            w_gate_down_slices: compute_bf16_slices([ne, ld], d),
            p12_gate: None,
            p12_down: None,
            router_biases,
            routed_expert_norm,
            up_proj,
            p12_up: None,
            shared_w1,
            mx8_shared_w1: None,
            shared_w2,
            mx8_shared_w2: None,
            bank,
        }))
    } else {
        let h = u64::from(cfg.hidden_dim);
        let w1 = dir.upload(
            backend,
            tag,
            &format!("{p}.ffn.ffn.w1.weight"),
            StDType::Bf16,
            &[h, d],
        )?;
        let w2 = dir.upload(
            backend,
            tag,
            &format!("{p}.ffn.ffn.w2.weight"),
            StDType::Bf16,
            &[d, h],
        )?;
        MtpFfnWeights::Dense(Box::new(DenseFfnWeights {
            w1,
            mx8_w1: None,
            w2,
            mx8_w2: None,
        }))
    };

    Ok(MtpLayerWeights {
        attn_norm,
        attn,
        ffn_norm,
        ffn,
    })
}
