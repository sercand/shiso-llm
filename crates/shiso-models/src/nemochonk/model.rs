//! NemoChonk hybrid model execution (`shiso_core::Model`, `MediaModel`,
//! `Speculating`, and `shiso_engine::Checkpointed`).
//!
//! Supports:
//! - 40-block hybrid trunk (32 Gated DeltaProduct + 8 Sparse MQA FP8 + DSA
//!   lightning indexer + 28 shortcut latent MXFP4 MoE + 4 dense clamped-ReLU²
//!   + 3-stream wide residuals).
//! - Grow-on-demand session KV and indexer caches scaling cleanly to 1M tokens
//!   (`--ctx 1048576`) on DGX Spark GB10 with sub-chunked indexer scoring,
//!   multi-block parallel radix top-k, and Split-K Sparse MQA attention.
//! - Embedded sequential MTP speculative decoding (`--spec-k 1..=3`) with
//!   exact per-row GDP state rollback snapshots and two-phase `verify_block` /
//!   `settle_block` for both greedy and sampled decoding.
//! - Native multimodal prefill (`MediaModel::prefill_media`) splicing vision
//!   tower rows into `[IMG]` positions while preserving `[IMG_BREAK]`/`[IMG_END]`
//!   embeddings and feeding spliced embeddings into MTP.

#![expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::similar_names,
    reason = "forward pass walks 40 hybrid GDP/Sparse-MQA + Dense/Shortcut-MoE blocks with explicit tensor shapes"
)]

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::cast_slice;
use shiso_core::{
    Backend, CoreError, CoreResult, DecodeStep, DeviceBuffer, DeviceView, DraftHint, Logits,
    MediaModel, MemTag, Model, ModelInfo, SessionId, Speculated, Speculating, TokenId,
    VerifiedBlock, VisionPrefill, alloc, alloc_tagged,
};

use super::config::{BlockSpec, NemoChonkConfig};
use super::mtp::{DraftBlockDesc, NemoChonkMtpDrafter};
use super::ops::{
    self, ArgmaxArgs, EmbedF32Args, EmbedWideArgs, FP8_MQA_KV_ROW_BYTES, GatedNormArgs,
    GdpConvArgs, GdpRecurrenceArgs, GdpRecurrenceViews, IDX_TOPK_MULTIBLOCK_MIN_SEQ, IdxKCacheArgs,
    IdxQQuantArgs, IdxScoresArgs, IdxTopkArgs, IdxTopkMbViews, LinearArgs, MQA_SPLITK_SPLITS,
    MoeGroupedViews, MoePlanArgs, MoeRouteArgs, MoeW1Args, MoeW2Args, MqaAttnArgs,
    MqaAttnSplitkArgs, MqaKvWriteArgs, MqaSplitkViews, NormArgs, SuppressArgs, WideReadArgs,
    WideWriteViews,
};
use super::weights::{
    BlockWeights, ConsolidatedDir, FfnWeights, GdpWeights, MixerWeights, MoeFfnWeights,
    NemoChonkWeights, SparseMqaWeights, load_weights,
};

/// Per-pass token window metadata passed through block helpers.
#[derive(Clone, Copy)]
struct PassWindow {
    rows: u32,
    pos0: u32,
    kv_cap: u32,
}

/// Output mode for [`NemoChonkModel::forward_already_embedded`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForwardMode {
    /// Prompt chunk without logits (still captures `final_hidden` when MTP is loaded).
    PrefillNoLogits,
    /// Prompt tail or single-token decode computing last-row logits + argmax.
    PrefillLastLogits,
    /// Speculative verification pass computing logits for every row and capturing
    /// per-row GDP rollback snapshots (`mask_suppressed` set for single-phase greedy).
    VerifyAllRows { mask_suppressed: bool },
}

/// Maximum token rows processed in one forward pass chunk.
const MAX_PASS_ROWS: u32 = 512;

/// Initial per-session KV/indexer capacity before growing on demand up to `ctx`.
const INITIAL_KV_CAP: u32 = 8192;

/// Sub-chunk size for DSA indexer scoring so scratch stays <= 128 MiB at 1M context.
const IDX_SCORE_CHUNK_ROWS: u32 = 32;

/// Minimum pass rows that trigger expert-grouped MXFP4 kernels instead of direct launches.
const MOE_GROUP_MIN_ROWS: u32 = 32;

/// Default FP8 DSA indexer amax floor (matches reference indexer defaults).
const DSA_IDX_AMAX_FLOOR: f32 = 1e-10;

/// Per-GDP-block recurrent state for one session (or one rollback snapshot).
#[derive(Debug)]
struct GdpSessionState {
    /// Width-`k-1` lag buffer for Q (`F32 [k - 1, n_qk_heads * qk_head_dim]`).
    q_conv: DeviceBuffer,
    /// Width-`k-1` lag buffer for K (`F32 [k - 1, n_qk_heads * num_hh * qk_head_dim]`).
    k_conv: DeviceBuffer,
    /// Width-`k-1` lag buffer for V (`F32 [k - 1, n_v_heads * num_hh * v_head_dim]`).
    v_conv: DeviceBuffer,
    /// Recurrent state matrix (`F32 [n_v_heads, v_head_dim, qk_head_dim]`).
    state: DeviceBuffer,
}

impl GdpSessionState {
    fn alloc_zeroed(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        tag: MemTag,
    ) -> CoreResult<Self> {
        let g = &cfg.gdp;
        let lags = u64::from(g.conv_kernel_size.saturating_sub(1));
        let q_dim = u64::from(g.n_qk_heads) * u64::from(g.qk_head_dim);
        let k_dim = q_dim * u64::from(g.num_householder);
        let v_dim = u64::from(g.n_v_heads) * u64::from(g.v_head_dim) * u64::from(g.num_householder);
        let state_bytes =
            u64::from(g.n_v_heads) * u64::from(g.v_head_dim) * u64::from(g.qk_head_dim) * 4;
        Ok(Self {
            q_conv: alloc_zeroed(backend, tag, lags * q_dim * 4)?,
            k_conv: alloc_zeroed(backend, tag, lags * k_dim * 4)?,
            v_conv: alloc_zeroed(backend, tag, lags * v_dim * 4)?,
            state: alloc_zeroed(backend, tag, state_bytes)?,
        })
    }

    fn copy_from(&self, backend: &dyn Backend, src: &Self) -> CoreResult<()> {
        backend.copy_d2d(self.q_conv.view(), src.q_conv.view())?;
        backend.copy_d2d(self.k_conv.view(), src.k_conv.view())?;
        backend.copy_d2d(self.v_conv.view(), src.v_conv.view())?;
        backend.copy_d2d(self.state.view(), src.state.view())
    }
}

/// Per-Sparse-MQA-block KV and indexer cache for one session.
#[derive(Debug)]
struct MqaSessionState {
    /// 528-byte FP8 KV rows (`U8 [kv_cap, 528]`).
    kv_cache: DeviceBuffer,
    /// 132-byte FP8 indexer K rows (`U8 [kv_cap, idx_head_dim + 4]`).
    idx_k_cache: DeviceBuffer,
}

/// Per-session state across all 32 GDP blocks and 8 Sparse MQA blocks.
#[derive(Debug)]
struct SessionState {
    /// Tokens committed into this session so far.
    pos: u32,
    /// Currently allocated slot capacity for MQA KV and indexer caches.
    kv_cap: u32,
    /// Maximum token capacity for this session (`info.context_capacity`).
    max_kv_cap: u32,
    /// One entry per GDP block (`0..cfg.num_gdp_blocks`).
    gdp: Vec<GdpSessionState>,
    /// One entry per Sparse MQA block (`0..cfg.num_mqa_blocks`).
    mqa: Vec<MqaSessionState>,
}

/// Per-row GDP rollback snapshots captured during a speculative verify pass.
///
/// For a verify block of `1 + k` tokens, `slots[r]` (`0 <= r < k`) captures the
/// post-token-`r` GDP conv and recurrent state across all 32 GDP blocks. Row `k`
/// is already live in the session, so `accepted == k` needs zero restore copy,
/// and `accepted < k` restores `slots[accepted]` via `copy_d2d`.
#[derive(Debug)]
struct GdpVerifySnapshots {
    /// `slots[row_idx][gdp_block_idx]` for `row_idx in 0..max_depth`.
    slots: Vec<Vec<GdpSessionState>>,
}

impl GdpVerifySnapshots {
    fn alloc(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        max_depth: u32,
    ) -> CoreResult<Self> {
        let mut slots = Vec::with_capacity(max_depth as usize);
        for _ in 0..max_depth {
            let mut per_block = Vec::with_capacity(cfg.num_gdp_blocks);
            for _ in 0..cfg.num_gdp_blocks {
                per_block.push(GdpSessionState::alloc_zeroed(
                    backend,
                    cfg,
                    MemTag::RecurrentRollback,
                )?);
            }
            slots.push(per_block);
        }
        Ok(Self { slots })
    }
}

/// Pending two-phase verification state awaiting [`Speculating::settle_block`].
#[derive(Debug)]
struct PendingVerify {
    session: SessionId,
    pos0: u32,
    drafts: Vec<TokenId>,
}

/// Reusable device scratch grown on demand for up to `cap_rows` rows.
#[derive(Debug)]
struct Scratch {
    cap_rows: u32,
    tokens: DeviceBuffer,
    /// Unbroadcast token/spliced embeddings (`F32 [cap_rows, dim]`) for media & MTP absorb.
    embeds_f32: DeviceBuffer,
    /// Wide residual streams (`F32 [cap_rows, num_streams, dim]`).
    streams: DeviceBuffer,
    /// Reusable BF16 cast buffer for cuBLAS GEMM (`BF16 [cap_rows * max_in_dim]`).
    x_bf16: DeviceBuffer,
    /// Primary normed input (`F32 [cap_rows, dim]`).
    normed: DeviceBuffer,
    /// Pre-mixer shortcut normed input for MoE blocks (`F32 [cap_rows, dim]`).
    shortcut_normed: DeviceBuffer,
    /// Mixer output (`F32 [cap_rows, dim]`).
    mixer_out: DeviceBuffer,
    // GDP scratch
    gdp_q_raw: DeviceBuffer,
    gdp_k_raw: DeviceBuffer,
    gdp_v_raw: DeviceBuffer,
    gdp_q: DeviceBuffer,
    gdp_k: DeviceBuffer,
    gdp_v: DeviceBuffer,
    gdp_gate: DeviceBuffer,
    gdp_decay: DeviceBuffer,
    gdp_beta: DeviceBuffer,
    gdp_rec_out: DeviceBuffer,
    gdp_norm_out: DeviceBuffer,
    // Sparse MQA + DSA indexer scratch
    mqa_q: DeviceBuffer,
    mqa_k: DeviceBuffer,
    mqa_v: DeviceBuffer,
    mqa_attn_out: DeviceBuffer,
    mqa_splitk_acc: DeviceBuffer,
    mqa_splitk_ml: DeviceBuffer,
    idx_q_in: DeviceBuffer,
    idx_q: DeviceBuffer,
    idx_k: DeviceBuffer,
    idx_w_raw: DeviceBuffer,
    idx_q_fp8: DeviceBuffer,
    idx_w_scaled: DeviceBuffer,
    idx_topk: DeviceBuffer,
    /// Lazily grown when `seq_len > topk` (`F32 [chunk_rows * score_stride]`).
    idx_scores: Option<DeviceBuffer>,
    /// Multi-block top-k histogram (`U32 [chunk_rows, 2048]`) when `seq_len > 16384`.
    idx_mb_hist: Option<DeviceBuffer>,
    /// Multi-block top-k metadata (`U32 [chunk_rows, 8]`) when `seq_len > 16384`.
    idx_mb_meta: Option<DeviceBuffer>,
    // Dense FFN / Shared expert scratch
    ffn_hidden: DeviceBuffer,
    ffn_out: DeviceBuffer,
    // Shortcut MoE scratch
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
    // Final readout + logits + greedy picks
    final_hidden_all: DeviceBuffer,
    logits: DeviceBuffer,
    picks: DeviceBuffer,
    /// Speculative verify multi-row logits (`[verify_cap, vocab]`) and picks.
    verify_cap: u32,
    verify_logits: Option<DeviceBuffer>,
    verify_picks: Option<DeviceBuffer>,
    /// Multi-session `decode_batch` staging (`cap_batch_rows` rows).
    batch_cap: u32,
    batch_logits: DeviceBuffer,
    batch_picks: DeviceBuffer,
}

impl Scratch {
    fn alloc_for(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        cap_rows: u32,
    ) -> CoreResult<Self> {
        let r = u64::from(cap_rows);
        let d = u64::from(cfg.dim);
        let s = u64::from(cfg.wide_residual.num_residuals);
        let f32b = 4u64;

        let g = &cfg.gdp;
        let gdp_q_dim = u64::from(g.n_qk_heads) * u64::from(g.qk_head_dim);
        let gdp_k_dim = gdp_q_dim * u64::from(g.num_householder);
        let gdp_v_out = u64::from(g.n_v_heads) * u64::from(g.v_head_dim);
        let gdp_v_dim = gdp_v_out * u64::from(g.num_householder);
        let gdp_nh = u64::from(g.n_v_heads);
        let gdp_nb = gdp_nh * u64::from(g.num_householder);

        let mqa_q_dim = u64::from(cfg.n_heads) * u64::from(cfg.head_dim);
        let mqa_kv_dim = u64::from(cfg.n_kv_heads) * u64::from(cfg.head_dim);
        let (idx_h, idx_d, idx_topk) = cfg.dsa.as_ref().map_or((1u64, 128u64, 1u64), |dsa| {
            (
                u64::from(dsa.n_heads),
                u64::from(dsa.head_dim),
                u64::from(dsa.topk),
            )
        });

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
        let max_in_dim = d.max(ffn_max_h).max(mqa_q_dim).max(gdp_v_out);
        let total_pairs = r * top_k;
        let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
        let vocab = u64::from(cfg.vocab_size);
        let splitk_rows = r.min(4);
        let splits = u64::from(MQA_SPLITK_SPLITS);

        let act = MemTag::Activations;
        let idx_tag = MemTag::IndexerScratch;
        let moe_tag = MemTag::MoeScratch;

        Ok(Self {
            cap_rows,
            tokens: alloc_tagged(backend, act, r * 4)?,
            embeds_f32: alloc_tagged(backend, act, r * d * f32b)?,
            streams: alloc_tagged(backend, act, r * s * d * f32b)?,
            x_bf16: alloc_tagged(backend, act, r * max_in_dim * 2)?,
            normed: alloc_tagged(backend, act, r * d * f32b)?,
            shortcut_normed: alloc_tagged(backend, act, r * d * f32b)?,
            mixer_out: alloc_tagged(backend, act, r * d * f32b)?,
            gdp_q_raw: alloc_tagged(backend, act, r * gdp_q_dim * f32b)?,
            gdp_k_raw: alloc_tagged(backend, act, r * gdp_k_dim * f32b)?,
            gdp_v_raw: alloc_tagged(backend, act, r * gdp_v_dim * f32b)?,
            gdp_q: alloc_tagged(backend, act, r * gdp_q_dim * f32b)?,
            gdp_k: alloc_tagged(backend, act, r * gdp_k_dim * f32b)?,
            gdp_v: alloc_tagged(backend, act, r * gdp_v_dim * f32b)?,
            gdp_gate: alloc_tagged(backend, act, r * gdp_v_out * f32b)?,
            gdp_decay: alloc_tagged(backend, act, r * gdp_nh * f32b)?,
            gdp_beta: alloc_tagged(backend, act, r * gdp_nb * f32b)?,
            gdp_rec_out: alloc_tagged(backend, act, r * gdp_v_out * f32b)?,
            gdp_norm_out: alloc_tagged(backend, act, r * gdp_v_out * f32b)?,
            mqa_q: alloc_tagged(backend, act, r * mqa_q_dim * f32b)?,
            mqa_k: alloc_tagged(backend, act, r * mqa_kv_dim * f32b)?,
            mqa_v: alloc_tagged(backend, act, r * mqa_kv_dim * f32b)?,
            mqa_attn_out: alloc_tagged(backend, act, r * mqa_q_dim * f32b)?,
            mqa_splitk_acc: alloc_tagged(
                backend,
                act,
                splitk_rows * u64::from(cfg.n_heads) * splits * u64::from(cfg.head_dim) * f32b,
            )?,
            mqa_splitk_ml: alloc_tagged(
                backend,
                act,
                splitk_rows * u64::from(cfg.n_heads) * splits * 2 * f32b,
            )?,
            idx_q_in: alloc_tagged(backend, idx_tag, r * d * f32b)?,
            idx_q: alloc_tagged(backend, idx_tag, r * idx_h * idx_d * f32b)?,
            idx_k: alloc_tagged(backend, idx_tag, r * idx_d * f32b)?,
            idx_w_raw: alloc_tagged(backend, idx_tag, r * idx_h * f32b)?,
            idx_q_fp8: alloc_tagged(backend, idx_tag, (r * idx_h * idx_d).max(4))?,
            idx_w_scaled: alloc_tagged(backend, idx_tag, r * idx_h * f32b)?,
            idx_topk: alloc_tagged(backend, idx_tag, r * idx_topk * 4)?,
            idx_scores: None,
            idx_mb_hist: None,
            idx_mb_meta: None,
            ffn_hidden: alloc_tagged(backend, act, r * ffn_max_h * f32b)?,
            ffn_out: alloc_tagged(backend, act, r * d * f32b)?,
            router_logits: alloc_tagged(backend, moe_tag, r * ne * f32b)?,
            topk_ids: alloc_tagged(backend, moe_tag, total_pairs * 4)?,
            topk_weights: alloc_tagged(backend, moe_tag, total_pairs * f32b)?,
            moe_latent_in: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_act: alloc_tagged(backend, moe_tag, total_pairs * expert_h * f32b)?,
            moe_w2_slots: alloc_tagged(backend, moe_tag, total_pairs * latent_d * f32b)?,
            moe_latent_out: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_latent_normed: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_routed_out: alloc_tagged(backend, moe_tag, r * d * f32b)?,
            moe_sorted_pairs: alloc_tagged(backend, moe_tag, total_pairs * 4)?,
            moe_work_items: alloc_tagged(backend, moe_tag, max_items * 16)?,
            moe_num_items: alloc_tagged(backend, moe_tag, 4)?,
            final_hidden_all: alloc_tagged(backend, act, r * d * f32b)?,
            logits: alloc_tagged(backend, act, vocab * f32b)?,
            picks: alloc_tagged(backend, act, 4)?,
            verify_cap: 0,
            verify_logits: None,
            verify_picks: None,
            batch_cap: 1,
            batch_logits: alloc_tagged(backend, act, vocab * f32b)?,
            batch_picks: alloc_tagged(backend, act, 4)?,
        })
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

    fn ensure_verify_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        vocab: u32,
        rows: u32,
    ) -> CoreResult<()> {
        if rows > self.verify_cap {
            self.verify_logits = Some(alloc_tagged(
                backend,
                MemTag::Activations,
                u64::from(rows) * u64::from(vocab) * 4,
            )?);
            self.verify_picks = Some(alloc_tagged(
                backend,
                MemTag::Activations,
                u64::from(rows) * 4,
            )?);
            self.verify_cap = rows;
        }
        Ok(())
    }

    fn ensure_batch_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        vocab: u32,
        n: u32,
    ) -> CoreResult<()> {
        if n > self.batch_cap {
            let new_cap = n.next_power_of_two();
            self.batch_logits = alloc_tagged(
                backend,
                MemTag::Activations,
                u64::from(new_cap) * u64::from(vocab) * 4,
            )?;
            self.batch_picks = alloc_tagged(backend, MemTag::Activations, u64::from(new_cap) * 4)?;
            self.batch_cap = new_cap;
        }
        Ok(())
    }
}

/// Loaded NemoChonk model executing on a [`Backend`].
#[derive(Debug)]
pub struct NemoChonkModel {
    backend: Arc<dyn Backend>,
    config: NemoChonkConfig,
    weights: NemoChonkWeights,
    info: ModelInfo,
    scratch: Scratch,
    sessions: HashMap<SessionId, SessionState>,
    next_session_id: NonZeroU64,
    /// Embedded sequential MTP drafter (loaded when `spec_k > 0`).
    mtp: Option<NemoChonkMtpDrafter>,
    /// Active speculative draft depth (`1..=mtp.max_depth()`, or `0` when off).
    draft_depth: u32,
    /// Per-row GDP rollback snapshots for speculative verify passes.
    gdp_snaps: Option<GdpVerifySnapshots>,
    /// Pending two-phase verify block awaiting `settle_block`.
    pending_verify: Option<PendingVerify>,
    /// Suppressed control token IDs uploaded to device (`(buffer, count)`).
    suppressed: Option<(DeviceBuffer, u32)>,
}

impl NemoChonkModel {
    /// Loads a NemoChonk checkpoint directory onto `backend` without MTP speculation.
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`], [`CoreError::Io`], or [`CoreError::Backend`]
    /// if the checkpoint is invalid, missing required tensors, or cannot fit in
    /// device memory.
    pub fn load(backend: Arc<dyn Backend>, dir: &Path, ctx: u32) -> CoreResult<Self> {
        Self::load_with_options(backend, dir, ctx, 0)
    }

    /// Loads a NemoChonk checkpoint directory onto `backend`; `spec_k > 0` loads
    /// the embedded MTP drafter and enables speculative decoding up to `spec_k`
    /// tokens per step.
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`], [`CoreError::ConfigMissing`], [`CoreError::Io`],
    /// or [`CoreError::Backend`] if the checkpoint lacks MTP weights, `spec_k`
    /// exceeds `mtp.depth`, or allocation fails.
    pub fn load_with_options(
        backend: Arc<dyn Backend>,
        dir: &Path,
        ctx: u32,
        spec_k: u32,
    ) -> CoreResult<Self> {
        let config = NemoChonkConfig::from_dir(dir)?;
        Self::load_with_config_and_options(backend, dir, config, ctx, spec_k)
    }

    /// Loads a NemoChonk checkpoint directory with a pre-parsed [`NemoChonkConfig`].
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`], [`CoreError::Io`], or [`CoreError::Backend`]
    /// on unreadable shards, mismatched shapes, or allocation failure.
    pub fn load_with_config(
        backend: Arc<dyn Backend>,
        dir: &Path,
        config: NemoChonkConfig,
        ctx: u32,
    ) -> CoreResult<Self> {
        Self::load_with_config_and_options(backend, dir, config, ctx, 0)
    }

    /// Loads a NemoChonk checkpoint directory with pre-parsed [`NemoChonkConfig`]
    /// and optional embedded MTP depth `spec_k`.
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`], [`CoreError::ConfigMissing`], [`CoreError::Io`],
    /// or [`CoreError::Backend`] on unreadable shards, invalid `spec_k`, or
    /// allocation failure.
    pub fn load_with_config_and_options(
        backend: Arc<dyn Backend>,
        dir: &Path,
        config: NemoChonkConfig,
        ctx: u32,
        spec_k: u32,
    ) -> CoreResult<Self> {
        Self::load_with_residency(
            backend,
            dir,
            config,
            ctx,
            spec_k,
            super::Residency::Resident,
        )
    }
    /// Loads the decoder and optional drafter with one routed expert policy.
    ///
    /// # Errors
    /// Returns an error for invalid configuration, shard ranges or device allocations.
    pub fn load_with_residency(
        backend: Arc<dyn Backend>,
        dir: &Path,
        config: NemoChonkConfig,
        ctx: u32,
        spec_k: u32,
        policy: super::Residency,
    ) -> CoreResult<Self> {
        if ctx == 0 {
            return Err(CoreError::InvalidValue {
                key: "ctx",
                value: "context length must be > 0".to_owned(),
            });
        }
        if spec_k > 0 {
            let mtp_cfg = config
                .mtp
                .as_ref()
                .ok_or_else(|| CoreError::ConfigMissing {
                    key: "mtp (required for --spec-k > 0)".to_owned(),
                })?;
            if spec_k > mtp_cfg.depth {
                return Err(CoreError::InvalidValue {
                    key: "spec_k",
                    value: format!("{spec_k} exceeds checkpoint mtp.depth ({})", mtp_cfg.depth),
                });
            }
        }
        let t0 = Instant::now();
        let mut st_dir = ConsolidatedDir::open_model(dir)?;
        st_dir.configure(&backend, &config, spec_k > 0, policy)?;
        let weights = load_weights(&backend, &st_dir, &config)?;
        let (mtp, gdp_snaps) = if spec_k > 0 {
            let drafter = NemoChonkMtpDrafter::load(Arc::clone(&backend), &st_dir, &config)?;
            let snaps = GdpVerifySnapshots::alloc(&backend, &config, spec_k)?;
            (Some(drafter), Some(snaps))
        } else {
            (None, None)
        };
        drop(st_dir);

        let context_capacity = ctx.min(config.max_position_embeddings);
        let info = ModelInfo {
            context_capacity,
            vocab: config.vocab_size,
            hidden: config.dim,
            n_layers: u32::try_from(config.blocks.len()).map_err(|_| CoreError::InvalidValue {
                key: "blocks",
                value: "block count exceeds u32".to_owned(),
            })?,
            stop_tokens: config.stop_tokens,
        };
        let scratch = Scratch::alloc_for(&backend, &config, 16)?;
        tracing::info!(
            blocks = config.blocks.len(),
            gdp_blocks = config.num_gdp_blocks,
            mqa_blocks = config.num_mqa_blocks,
            ctx = context_capacity,
            spec_k,
            seconds = t0.elapsed().as_secs_f64(),
            "nemochonk checkpoint loaded"
        );
        Ok(Self {
            backend,
            config,
            weights,
            info,
            scratch,
            sessions: HashMap::new(),
            next_session_id: NonZeroU64::MIN,
            mtp,
            draft_depth: spec_k,
            gdp_snaps,
            pending_verify: None,
            suppressed: None,
        })
    }

    /// Returns the parsed checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &NemoChonkConfig {
        &self.config
    }

    /// Returns the currently allocated MQA KV cache slot capacity for `session`.
    #[must_use]
    pub fn session_kv_capacity(&self, session: SessionId) -> Option<u32> {
        self.sessions.get(&session).map(|s| s.kv_cap)
    }

    fn ensure_scratch(&mut self, rows: u32) -> CoreResult<()> {
        if rows > self.scratch.cap_rows {
            let new_cap = rows.next_power_of_two().min(MAX_PASS_ROWS);
            self.scratch = Scratch::alloc_for(&self.backend, &self.config, new_cap)?;
        }
        Ok(())
    }

    fn ensure_session_kv(&mut self, session: SessionId, required_slots: u32) -> CoreResult<u32> {
        let idx_row_bytes = self
            .config
            .dsa
            .as_ref()
            .map_or(132u64, |dsa| u64::from(dsa.head_dim) + 4);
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
        // Grow one MQA layer at a time so peak temporary RAM stays <= 1 layer (~330 MiB at 1M).
        for layer in &mut sess.mqa {
            let new_kv = alloc_tagged(
                &self.backend,
                MemTag::KvAttention,
                u64::from(new_cap) * FP8_MQA_KV_ROW_BYTES,
            )?;
            if active > 0 {
                let bytes = active * FP8_MQA_KV_ROW_BYTES;
                self.backend.copy_d2d(
                    new_kv.view().slice(0, bytes)?,
                    layer.kv_cache.view().slice(0, bytes)?,
                )?;
            }
            let new_idx = alloc_tagged(
                &self.backend,
                MemTag::KvIndexer,
                u64::from(new_cap) * idx_row_bytes,
            )?;
            if active > 0 {
                let bytes = active * idx_row_bytes;
                self.backend.copy_d2d(
                    new_idx.view().slice(0, bytes)?,
                    layer.idx_k_cache.view().slice(0, bytes)?,
                )?;
            }
            self.backend.sync()?;
            layer.kv_cache = new_kv;
            layer.idx_k_cache = new_idx;
        }
        tracing::debug!(
            old_cap = sess.kv_cap,
            new_cap,
            active_tokens = sess.pos,
            "grew nemochonk session KV/indexer cache"
        );
        sess.kv_cap = new_cap;
        Ok(new_cap)
    }

    fn forward_tokens(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        mode: ForwardMode,
    ) -> CoreResult<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let rows = u32::try_from(tokens.len()).map_err(|_| CoreError::InvalidValue {
            key: "tokens",
            value: "pass exceeds u32".to_owned(),
        })?;
        if rows > MAX_PASS_ROWS {
            return Err(CoreError::InvalidValue {
                key: "tokens",
                value: format!("{rows} exceeds MAX_PASS_ROWS ({MAX_PASS_ROWS})"),
            });
        }

        self.ensure_scratch(rows)?;
        let raw_ids: Vec<u32> = tokens.iter().map(|t| t.get()).collect();
        self.backend.copy_h2d(
            self.scratch.tokens.slice(0, u64::from(rows) * 4)?,
            cast_slice(&raw_ids),
        )?;

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        if self.mtp.is_some() && !matches!(mode, ForwardMode::VerifyAllRows { .. }) {
            // Keep F32 embeddings in `scratch.embeds_f32` for MTP absorb after the trunk pass.
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args { rows, hidden: d },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.embeds_f32.view(),
            )?;
            ops::repeat_wide_streams(
                self.backend.as_ref(),
                EmbedWideArgs {
                    rows,
                    hidden: d,
                    num_streams,
                },
                self.scratch.embeds_f32.view(),
                self.scratch.streams.view(),
            )?;
        } else {
            ops::embed_wide_bf16(
                self.backend.as_ref(),
                EmbedWideArgs {
                    rows,
                    hidden: d,
                    num_streams,
                },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.streams.view(),
            )?;
        }
        self.forward_already_embedded(session, rows, mode)
    }

    fn forward_already_embedded(
        &mut self,
        session: SessionId,
        rows: u32,
        mode: ForwardMode,
    ) -> CoreResult<()> {
        let pos0 = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?
            .pos;
        let required = pos0.saturating_add(rows);
        let kv_cap = self.ensure_session_kv(session, required)?;

        if let Some(dsa) = &self.config.dsa
            && required > dsa.topk
        {
            let chunk_cap = rows.min(IDX_SCORE_CHUNK_ROWS);
            let score_stride = u64::from(required);
            self.scratch
                .ensure_idx_scores(&self.backend, u64::from(chunk_cap) * score_stride * 4)?;
            if required > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                self.scratch.ensure_idx_mb(&self.backend, chunk_cap)?;
            }
        }
        if matches!(mode, ForwardMode::VerifyAllRows { .. }) {
            self.scratch
                .ensure_verify_cap(&self.backend, self.config.vocab_size, rows)?;
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        let capture_snaps = matches!(mode, ForwardMode::VerifyAllRows { .. });

        // Execute all 40 folded blocks.
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let snaps_ref = if capture_snaps {
            self.gdp_snaps.as_ref()
        } else {
            None
        };
        let pass = PassWindow { rows, pos0, kv_cap };
        for (spec, blk) in self.config.blocks.iter().zip(&self.weights.blocks) {
            run_block(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                sess,
                &self.scratch,
                snaps_ref,
                pass,
            )?;
        }

        // Advance session position.
        if let Some(sess_mut) = self.sessions.get_mut(&session) {
            sess_mut.pos = pos0 + rows;
        }

        // Final readout + optional MTP absorb + LM head.
        let row_bytes = u64::from(d) * 4;
        match mode {
            ForwardMode::PrefillNoLogits => {
                if let Some(mtp) = &mut self.mtp {
                    ops::wide_read_rmsnorm_bf16(
                        self.backend.as_ref(),
                        WideReadArgs {
                            rows,
                            hidden: d,
                            num_streams,
                            eps,
                        },
                        self.scratch.streams.view(),
                        self.weights.final_read_logit.view(),
                        self.weights.final_norm.view(),
                        self.scratch.final_hidden_all.view(),
                    )?;
                    mtp.absorb_after_target_pass(
                        session,
                        self.scratch.embeds_f32.view(),
                        self.scratch.final_hidden_all.view(),
                        rows,
                    )?;
                }
            }
            ForwardMode::PrefillLastLogits => {
                let last_hidden_view = if let Some(mtp) = &mut self.mtp {
                    ops::wide_read_rmsnorm_bf16(
                        self.backend.as_ref(),
                        WideReadArgs {
                            rows,
                            hidden: d,
                            num_streams,
                            eps,
                        },
                        self.scratch.streams.view(),
                        self.weights.final_read_logit.view(),
                        self.weights.final_norm.view(),
                        self.scratch.final_hidden_all.view(),
                    )?;
                    mtp.absorb_after_target_pass(
                        session,
                        self.scratch.embeds_f32.view(),
                        self.scratch.final_hidden_all.view(),
                        rows,
                    )?;
                    self.scratch
                        .final_hidden_all
                        .slice(u64::from(rows - 1) * row_bytes, row_bytes)?
                } else {
                    let last_stream_off = u64::from(rows - 1) * u64::from(num_streams) * row_bytes;
                    let last_stream_len = u64::from(num_streams) * row_bytes;
                    ops::wide_read_rmsnorm_bf16(
                        self.backend.as_ref(),
                        WideReadArgs {
                            rows: 1,
                            hidden: d,
                            num_streams,
                            eps,
                        },
                        self.scratch
                            .streams
                            .slice(last_stream_off, last_stream_len)?,
                        self.weights.final_read_logit.view(),
                        self.weights.final_norm.view(),
                        self.scratch.final_hidden_all.view(),
                    )?;
                    self.scratch.final_hidden_all.slice(0, row_bytes)?
                };
                ops::linear_bf16_direct(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows: 1,
                        in_dim: d,
                        out_dim: self.config.vocab_size,
                    },
                    last_hidden_view,
                    self.weights.lm_head(),
                    self.scratch.logits.view(),
                )?;
                if let Some((sup_buf, n_sup)) = &self.suppressed
                    && *n_sup > 0
                {
                    ops::suppress_logits_f32(
                        self.backend.as_ref(),
                        SuppressArgs {
                            rows: 1,
                            vocab: self.config.vocab_size,
                            n_suppressed: *n_sup,
                        },
                        sup_buf.view(),
                        self.scratch.logits.view(),
                    )?;
                }
                ops::argmax_f32(
                    self.backend.as_ref(),
                    ArgmaxArgs {
                        rows: 1,
                        vocab: self.config.vocab_size,
                    },
                    self.scratch.logits.view(),
                    self.scratch.picks.view(),
                )?;
            }
            ForwardMode::VerifyAllRows { mask_suppressed } => {
                ops::wide_read_rmsnorm_bf16(
                    self.backend.as_ref(),
                    WideReadArgs {
                        rows,
                        hidden: d,
                        num_streams,
                        eps,
                    },
                    self.scratch.streams.view(),
                    self.weights.final_read_logit.view(),
                    self.weights.final_norm.view(),
                    self.scratch.final_hidden_all.view(),
                )?;
                let verify_logits = self
                    .scratch
                    .verify_logits
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                let verify_picks = self
                    .scratch
                    .verify_picks
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                ops::linear_bf16_direct(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: self.config.vocab_size,
                    },
                    self.scratch.final_hidden_all.view(),
                    self.weights.lm_head(),
                    verify_logits.view(),
                )?;
                if mask_suppressed
                    && let Some((sup_buf, n_sup)) = &self.suppressed
                    && *n_sup > 0
                {
                    ops::suppress_logits_f32(
                        self.backend.as_ref(),
                        SuppressArgs {
                            rows,
                            vocab: self.config.vocab_size,
                            n_suppressed: *n_sup,
                        },
                        sup_buf.view(),
                        verify_logits.view(),
                    )?;
                }
                ops::argmax_f32(
                    self.backend.as_ref(),
                    ArgmaxArgs {
                        rows,
                        vocab: self.config.vocab_size,
                    },
                    verify_logits.view(),
                    verify_picks.view(),
                )?;
            }
        }
        Ok(())
    }

    /// Rewinds session `pos` and restores GDP conv/recurrent state to `pos0 + 1 + accepted`,
    /// then settles MTP KV + `pending_h`.
    fn commit_verified_prefix(
        &mut self,
        session: SessionId,
        pos0: u32,
        drafts: &[TokenId],
        accepted: u32,
    ) -> CoreResult<()> {
        let kept = accepted as usize;
        if kept > drafts.len() {
            return Err(CoreError::ShapeMismatch {
                field: "accepted drafts",
                expected: drafts.len() as u64,
                got: u64::from(accepted),
            });
        }
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        sess.pos = pos0 + 1 + accepted;
        if kept < drafts.len() {
            let snaps = self.gdp_snaps.as_ref().ok_or(CoreError::Unsupported {
                what: "GDP rollback snapshots not allocated",
                backend: "nemochonk",
            })?;
            let snap_row = &snaps.slots[kept];
            for (live, saved) in sess.gdp.iter().zip(snap_row.iter()) {
                live.copy_from(self.backend.as_ref(), saved)?;
            }
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.settle_after_verify(
                session,
                drafts,
                accepted,
                self.scratch.final_hidden_all.view(),
                self.weights.tok_embeddings.view(),
            )?;
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper forwards borrowed model components across 40 hybrid blocks"
)]
fn run_block(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    spec: &BlockSpec,
    blk: &BlockWeights,
    sess: &SessionState,
    scratch: &Scratch,
    gdp_snaps: Option<&GdpVerifySnapshots>,
    pass: PassWindow,
) -> CoreResult<()> {
    let rows = pass.rows;
    let d = cfg.dim;
    let num_streams = cfg.wide_residual.num_residuals;
    let max_forget = cfg.wide_residual.max_forget;
    let eps = cfg.norm_eps;

    // Pre-mixer shortcut readout for MoE blocks MUST happen BEFORE the mixer writes to streams.
    if let FfnWeights::Moe { weights: moe_w, .. } = &blk.ffn {
        ops::wide_read_rmsnorm_bf16(
            backend,
            WideReadArgs {
                rows,
                hidden: d,
                num_streams,
                eps,
            },
            scratch.streams.view(),
            moe_w.shortcut_read_logit.view(),
            moe_w.shortcut_pre_norm.view(),
            scratch.shortcut_normed.view(),
        )?;
    }

    // Mixer input readout + RMSNorm.
    ops::wide_read_rmsnorm_bf16(
        backend,
        WideReadArgs {
            rows,
            hidden: d,
            num_streams,
            eps,
        },
        scratch.streams.view(),
        blk.attn_conn.read_logit.view(),
        blk.attn_norm.view(),
        scratch.normed.view(),
    )?;

    // Mixer execution.
    match &blk.mixer {
        MixerWeights::Gdp(gdp_w) => {
            let gdp_idx = spec.gdp_index.ok_or_else(|| CoreError::InvalidValue {
                key: "gdp_index",
                value: format!("block {} missing gdp_index", spec.block_index),
            })?;
            run_gdp(
                backend,
                cfg,
                gdp_w,
                &sess.gdp[gdp_idx],
                gdp_snaps.map(|s| (s, gdp_idx)),
                scratch,
                rows,
            )?;
        }
        MixerWeights::SparseMqa(mqa_w) => {
            let mqa_idx = spec.mqa_index.ok_or_else(|| CoreError::InvalidValue {
                key: "mqa_index",
                value: format!("block {} missing mqa_index", spec.block_index),
            })?;
            run_sparse_mqa(backend, cfg, mqa_w, &sess.mqa[mqa_idx], scratch, pass)?;
        }
    }

    // Write mixer output into wide residual streams.
    ops::wide_write_f32(
        backend,
        rows,
        d,
        num_streams,
        max_forget,
        &WideWriteViews {
            streams: scratch.streams.view(),
            update: scratch.mixer_out.view(),
            extra_update: None,
            write_logit: blk.attn_conn.write_logit.view(),
            retention_logit: blk.attn_conn.retention_logit.view(),
        },
    )?;

    // Feed-forward execution.
    match &blk.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense {
            conn,
            norm,
            weights: dense_w,
        } => {
            ops::wide_read_rmsnorm_bf16(
                backend,
                WideReadArgs {
                    rows,
                    hidden: d,
                    num_streams,
                    eps,
                },
                scratch.streams.view(),
                conn.read_logit.view(),
                norm.view(),
                scratch.normed.view(),
            )?;
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: cfg.hidden_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                dense_w.w1.view(),
                scratch.ffn_hidden.view(),
            )?;
            ops::clamped_relu2_f32(
                backend,
                rows * cfg.hidden_dim,
                cfg.clamped_relu2_scale,
                scratch.ffn_hidden.view(),
                scratch.ffn_hidden.view(),
            )?;
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: cfg.hidden_dim,
                    out_dim: d,
                },
                scratch.ffn_hidden.view(),
                scratch.x_bf16.view(),
                dense_w.w2.view(),
                scratch.ffn_out.view(),
            )?;
            ops::wide_write_f32(
                backend,
                rows,
                d,
                num_streams,
                max_forget,
                &WideWriteViews {
                    streams: scratch.streams.view(),
                    update: scratch.ffn_out.view(),
                    extra_update: None,
                    write_logit: conn.write_logit.view(),
                    retention_logit: conn.retention_logit.view(),
                },
            )?;
        }
        FfnWeights::Moe {
            conn,
            norm,
            weights: moe_w,
        } => {
            // Post-mixer FFN readout feeds the shared expert.
            ops::wide_read_rmsnorm_bf16(
                backend,
                WideReadArgs {
                    rows,
                    hidden: d,
                    num_streams,
                    eps,
                },
                scratch.streams.view(),
                conn.read_logit.view(),
                norm.view(),
                scratch.normed.view(),
            )?;
            run_shortcut_moe(backend, cfg, moe_w, scratch, rows)?;
            ops::wide_write_f32(
                backend,
                rows,
                d,
                num_streams,
                max_forget,
                &WideWriteViews {
                    streams: scratch.streams.view(),
                    update: scratch.moe_routed_out.view(),
                    extra_update: Some(scratch.ffn_out.view()),
                    write_logit: conn.write_logit.view(),
                    retention_logit: conn.retention_logit.view(),
                },
            )?;
        }
    }

    Ok(())
}

fn run_gdp(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &GdpWeights,
    st: &GdpSessionState,
    snap_target: Option<(&GdpVerifySnapshots, usize)>,
    scratch: &Scratch,
    rows: u32,
) -> CoreResult<()> {
    let d = cfg.dim;
    let g = &cfg.gdp;
    let q_dim = g.n_qk_heads * g.qk_head_dim;
    let k_dim = q_dim * g.num_householder;
    let v_out = g.n_v_heads * g.v_head_dim;
    let v_dim = v_out * g.num_householder;
    let nh = g.n_v_heads;
    let nb = nh * g.num_householder;

    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: q_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wq.view(),
        scratch.gdp_q_raw.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: k_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wk.view(),
        scratch.gdp_k_raw.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: v_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wv.view(),
        scratch.gdp_v_raw.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: v_out,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wo_gate.view(),
        scratch.gdp_gate.view(),
    )?;
    ops::linear_bf16_direct(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: nh,
        },
        scratch.normed.view(),
        w.w_decay.view(),
        scratch.gdp_decay.view(),
    )?;
    ops::linear_bf16_direct(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: nb,
        },
        scratch.normed.view(),
        w.w_beta.view(),
        scratch.gdp_beta.view(),
    )?;

    if let Some((snaps, gdp_idx)) = snap_target
        && rows > 1
    {
        // During speculative verification (`rows = 1 + k`), step conv + recurrence one token
        // at a time and snapshot the exact state after rows `0..rows-1` for instant rollback.
        let q_bytes = u64::from(q_dim) * 4;
        let k_bytes = u64::from(k_dim) * 4;
        let v_bytes = u64::from(v_dim) * 4;
        let vo_bytes = u64::from(v_out) * 4;
        let nh_bytes = u64::from(nh) * 4;
        let nb_bytes = u64::from(nb) * 4;
        for r in 0..rows {
            let ru = u64::from(r);
            ops::gdp_conv1d_silu(
                backend,
                GdpConvArgs {
                    rows: 1,
                    channels: q_dim,
                    kernel_size: g.conv_kernel_size,
                },
                scratch.gdp_q_raw.slice(ru * q_bytes, q_bytes)?,
                w.q_conv1d.view(),
                st.q_conv.view(),
                scratch.gdp_q.slice(ru * q_bytes, q_bytes)?,
            )?;
            ops::gdp_conv1d_silu(
                backend,
                GdpConvArgs {
                    rows: 1,
                    channels: k_dim,
                    kernel_size: g.conv_kernel_size,
                },
                scratch.gdp_k_raw.slice(ru * k_bytes, k_bytes)?,
                w.k_conv1d.view(),
                st.k_conv.view(),
                scratch.gdp_k.slice(ru * k_bytes, k_bytes)?,
            )?;
            ops::gdp_conv1d_silu(
                backend,
                GdpConvArgs {
                    rows: 1,
                    channels: v_dim,
                    kernel_size: g.conv_kernel_size,
                },
                scratch.gdp_v_raw.slice(ru * v_bytes, v_bytes)?,
                w.v_conv1d.view(),
                st.v_conv.view(),
                scratch.gdp_v.slice(ru * v_bytes, v_bytes)?,
            )?;
            ops::gdp_recurrence(
                backend,
                GdpRecurrenceArgs {
                    rows: 1,
                    n_heads: g.n_v_heads,
                    qk_dim: g.qk_head_dim,
                    v_dim: g.v_head_dim,
                    num_householder: g.num_householder,
                    eps: 1e-6,
                    q_scale: (g.qk_head_dim as f32).powf(-0.5),
                },
                &GdpRecurrenceViews {
                    q: scratch.gdp_q.slice(ru * q_bytes, q_bytes)?,
                    k: scratch.gdp_k.slice(ru * k_bytes, k_bytes)?,
                    v: scratch.gdp_v.slice(ru * v_bytes, v_bytes)?,
                    decay_in: scratch.gdp_decay.slice(ru * nh_bytes, nh_bytes)?,
                    beta_in: scratch.gdp_beta.slice(ru * nb_bytes, nb_bytes)?,
                    a_log: w.a_log.view(),
                    dt_bias: w.dt_bias.view(),
                    state: st.state.view(),
                    out: scratch.gdp_rec_out.slice(ru * vo_bytes, vo_bytes)?,
                },
            )?;
            if r + 1 < rows {
                snaps.slots[r as usize][gdp_idx].copy_from(backend, st)?;
            }
        }
    } else {
        ops::gdp_conv1d_silu(
            backend,
            GdpConvArgs {
                rows,
                channels: q_dim,
                kernel_size: g.conv_kernel_size,
            },
            scratch.gdp_q_raw.view(),
            w.q_conv1d.view(),
            st.q_conv.view(),
            scratch.gdp_q.view(),
        )?;
        ops::gdp_conv1d_silu(
            backend,
            GdpConvArgs {
                rows,
                channels: k_dim,
                kernel_size: g.conv_kernel_size,
            },
            scratch.gdp_k_raw.view(),
            w.k_conv1d.view(),
            st.k_conv.view(),
            scratch.gdp_k.view(),
        )?;
        ops::gdp_conv1d_silu(
            backend,
            GdpConvArgs {
                rows,
                channels: v_dim,
                kernel_size: g.conv_kernel_size,
            },
            scratch.gdp_v_raw.view(),
            w.v_conv1d.view(),
            st.v_conv.view(),
            scratch.gdp_v.view(),
        )?;
        ops::gdp_recurrence(
            backend,
            GdpRecurrenceArgs {
                rows,
                n_heads: g.n_v_heads,
                qk_dim: g.qk_head_dim,
                v_dim: g.v_head_dim,
                num_householder: g.num_householder,
                eps: 1e-6,
                q_scale: (g.qk_head_dim as f32).powf(-0.5),
            },
            &GdpRecurrenceViews {
                q: scratch.gdp_q.view(),
                k: scratch.gdp_k.view(),
                v: scratch.gdp_v.view(),
                decay_in: scratch.gdp_decay.view(),
                beta_in: scratch.gdp_beta.view(),
                a_log: w.a_log.view(),
                dt_bias: w.dt_bias.view(),
                state: st.state.view(),
                out: scratch.gdp_rec_out.view(),
            },
        )?;
    }

    ops::gdp_gated_rmsnorm_bf16(
        backend,
        GatedNormArgs {
            rows,
            n_heads: g.n_v_heads,
            v_dim: g.v_head_dim,
            eps: cfg.norm_eps,
        },
        scratch.gdp_rec_out.view(),
        scratch.gdp_gate.view(),
        w.o_norm.view(),
        scratch.gdp_norm_out.view(),
    )?;

    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: v_out,
            out_dim: d,
        },
        scratch.gdp_norm_out.view(),
        scratch.x_bf16.view(),
        w.wo.view(),
        scratch.mixer_out.view(),
    )
}

fn run_sparse_mqa(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &SparseMqaWeights,
    st: &MqaSessionState,
    scratch: &Scratch,
    pass: PassWindow,
) -> CoreResult<()> {
    let PassWindow { rows, pos0, kv_cap } = pass;
    let dsa = cfg.dsa.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "dsa".to_owned(),
    })?;
    let d = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;

    // 1. Project Q, K, V and append FP8 KV rows to the 528-byte cache.
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: q_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wq.view(),
        scratch.mqa_q.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: kv_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wk.view(),
        scratch.mqa_k.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: kv_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.wv.view(),
        scratch.mqa_v.view(),
    )?;
    ops::mqa_fp8_kv_write(
        backend,
        MqaKvWriteArgs {
            rows,
            head_dim: cfg.head_dim,
            pos0,
            kv_cap,
            amax_floor: 0.0,
        },
        scratch.mqa_k.view(),
        scratch.mqa_v.view(),
        st.kv_cache.view(),
    )?;

    // 2. Always populate the indexer K cache so future tokens past `topk` can query these keys.
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: dsa.head_dim,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.indexer.wk.view(),
        scratch.idx_k.view(),
    )?;
    ops::idx_k_cache_write(
        backend,
        IdxKCacheArgs {
            rows,
            head_dim: dsa.head_dim,
            pos0,
            kv_cap,
            eps: dsa.norm_eps,
            amax_floor: DSA_IDX_AMAX_FLOOR,
        },
        scratch.idx_k.view(),
        w.indexer.k_norm_w.view(),
        w.indexer.k_norm_b.view(),
        st.idx_k_cache.view(),
    )?;

    // 3. Score + top-k select only when at least one row has `seq_len > topk`.
    // Sub-chunked to `IDX_SCORE_CHUNK_ROWS` rows so `idx_scores` never exceeds 128 MiB at 1M context.
    let seq_len_max = pos0 + rows;
    if seq_len_max > dsa.topk {
        let scores = scratch
            .idx_scores
            .as_ref()
            .ok_or_else(|| CoreError::InvalidValue {
                key: "idx_scores",
                value: "indexer score scratch was not allocated".to_owned(),
            })?;
        ops::layernorm_bf16(
            backend,
            NormArgs {
                rows,
                dim: d,
                eps: dsa.norm_eps,
            },
            scratch.normed.view(),
            w.indexer.q_input_norm_w.view(),
            w.indexer.q_input_norm_b.view(),
            scratch.idx_q_in.view(),
        )?;
        ops::linear_bf16(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads * dsa.head_dim,
            },
            scratch.idx_q_in.view(),
            scratch.x_bf16.view(),
            w.indexer.wq_b.view(),
            scratch.idx_q.view(),
        )?;
        ops::linear_bf16_direct(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads,
            },
            scratch.normed.view(),
            w.indexer.weights_proj.view(),
            scratch.idx_w_raw.view(),
        )?;
        let weights_scale = (dsa.head_dim as f32).powf(-0.5) * (dsa.n_heads as f32).powf(-0.5);
        ops::idx_q_quant(
            backend,
            IdxQQuantArgs {
                rows,
                n_heads: dsa.n_heads,
                head_dim: dsa.head_dim,
                weights_scale,
                amax_floor: DSA_IDX_AMAX_FLOOR,
            },
            scratch.idx_q.view(),
            scratch.idx_w_raw.view(),
            scratch.idx_q_fp8.view(),
            scratch.idx_w_scaled.view(),
        )?;

        let mut done = 0u32;
        while done < rows {
            let cr = (rows - done).min(IDX_SCORE_CHUNK_ROWS);
            let q_off = u64::from(done) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
            let q_len = u64::from(cr) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
            let w_off = u64::from(done) * u64::from(dsa.n_heads) * 4;
            let w_len = u64::from(cr) * u64::from(dsa.n_heads) * 4;
            let topk_off = u64::from(done) * u64::from(dsa.topk) * 4;
            let topk_len = u64::from(cr) * u64::from(dsa.topk) * 4;
            let c_stride = pos0 + done + cr;
            ops::idx_scores(
                backend,
                IdxScoresArgs {
                    rows: cr,
                    n_heads: dsa.n_heads,
                    head_dim: dsa.head_dim,
                    pos0: pos0 + done,
                    score_stride: c_stride,
                },
                scratch.idx_q_fp8.slice(q_off, q_len)?,
                scratch.idx_w_scaled.slice(w_off, w_len)?,
                st.idx_k_cache.view(),
                scores.view(),
            )?;
            let topk_args = IdxTopkArgs {
                rows: cr,
                pos0: pos0 + done,
                score_stride: c_stride,
                topk: dsa.topk,
            };
            let topk_dst = scratch.idx_topk.slice(topk_off, topk_len)?;
            if c_stride > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                let hist = scratch
                    .idx_mb_hist
                    .as_ref()
                    .ok_or_else(|| CoreError::InvalidValue {
                        key: "idx_mb_hist",
                        value: "multi-block topk histogram was not allocated".to_owned(),
                    })?;
                let meta = scratch
                    .idx_mb_meta
                    .as_ref()
                    .ok_or_else(|| CoreError::InvalidValue {
                        key: "idx_mb_meta",
                        value: "multi-block topk metadata was not allocated".to_owned(),
                    })?;
                ops::idx_topk_multiblock(
                    backend,
                    topk_args,
                    &IdxTopkMbViews {
                        scores: scores.view(),
                        hist: hist.view(),
                        meta: meta.view(),
                        topk_out: topk_dst,
                    },
                )?;
            } else {
                ops::idx_topk_select(backend, topk_args, scores.view(), topk_dst)?;
            }
            done += cr;
        }
    }

    // 4. Sparse / dense FP8 MQA attention (Split-K on short-row long-context decode) + output projection.
    let scale = (cfg.head_dim as f32).powf(-0.5);
    let max_keys = seq_len_max.min(dsa.topk);
    if rows <= 4 && max_keys >= 256 {
        ops::mqa_fp8_attn_splitk(
            backend,
            MqaAttnSplitkArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                pos0,
                topk: dsa.topk,
                splits: MQA_SPLITK_SPLITS,
                scale,
            },
            &MqaSplitkViews {
                q: scratch.mqa_q.view(),
                kv_cache: st.kv_cache.view(),
                topk_indices: scratch.idx_topk.view(),
                partial_acc: scratch.mqa_splitk_acc.view(),
                partial_ml: scratch.mqa_splitk_ml.view(),
                out: scratch.mqa_attn_out.view(),
            },
        )?;
    } else {
        ops::mqa_fp8_attn(
            backend,
            MqaAttnArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                pos0,
                topk: dsa.topk,
                scale,
            },
            scratch.mqa_q.view(),
            st.kv_cache.view(),
            scratch.idx_topk.view(),
            scratch.mqa_attn_out.view(),
        )?;
    }
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: q_dim,
            out_dim: d,
        },
        scratch.mqa_attn_out.view(),
        scratch.x_bf16.view(),
        w.wo.view(),
        scratch.mixer_out.view(),
    )
}

fn run_shortcut_moe(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &MoeFfnWeights,
    scratch: &Scratch,
    rows: u32,
) -> CoreResult<()> {
    let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "moe".to_owned(),
    })?;
    let d = cfg.dim;
    let eh = moe.expert_hidden_dim;
    let ld = moe.expert_latent_dim;

    // 1. Shared expert on post-mixer `scratch.normed` -> `scratch.ffn_out`.
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: eh,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.shared_w1.view(),
        scratch.ffn_hidden.view(),
    )?;
    ops::clamped_relu2_f32(
        backend,
        rows * eh,
        cfg.clamped_relu2_scale,
        scratch.ffn_hidden.view(),
        scratch.ffn_hidden.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: eh,
            out_dim: d,
        },
        scratch.ffn_hidden.view(),
        scratch.x_bf16.view(),
        w.shared_w2.view(),
        scratch.ffn_out.view(),
    )?;

    // 2. Router (exact FP32 compute) + latent down projection on pre-mixer `scratch.shortcut_normed`.
    ops::linear_bf16_direct(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: moe.num_experts,
        },
        scratch.shortcut_normed.view(),
        w.gate.view(),
        scratch.router_logits.view(),
    )?;
    ops::moe_route_sigmoid_bias(
        backend,
        MoeRouteArgs {
            rows,
            n_experts: moe.num_experts,
            top_k: moe.num_experts_per_tok,
            routed_scale: moe.routed_scale,
        },
        scratch.router_logits.view(),
        w.router_biases.view(),
        scratch.topk_ids.view(),
        scratch.topk_weights.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: ld,
        },
        scratch.shortcut_normed.view(),
        scratch.x_bf16.view(),
        w.down_proj.view(),
        scratch.moe_latent_in.view(),
    )?;

    // 3. Routed MXFP4 experts (grouped on prefill, direct on decode).
    let w1_args = MoeW1Args {
        rows,
        top_k: moe.num_experts_per_tok,
        in_dim: ld,
        out_dim: eh,
        clamp_scale: cfg.clamped_relu2_scale,
    };
    let w2_args = MoeW2Args {
        rows,
        top_k: moe.num_experts_per_tok,
        in_dim: eh,
        out_dim: ld,
    };
    let ([w1, s1, w2, s2], grouped) = w.bank.prepare(
        backend,
        scratch.topk_ids.view(),
        rows * moe.num_experts_per_tok,
        moe.num_experts,
    )?;
    if grouped && rows >= MOE_GROUP_MIN_ROWS {
        let total_pairs = rows * moe.num_experts_per_tok;
        let max_items = total_pairs.min(moe.num_experts + total_pairs / 8).max(1);
        ops::moe_plan_groups(
            backend,
            MoePlanArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                n_experts: moe.num_experts,
                max_items,
            },
            scratch.topk_ids.view(),
            scratch.moe_sorted_pairs.view(),
            scratch.moe_work_items.view(),
            scratch.moe_num_items.view(),
        )?;
        ops::moe_mxfp4_w1_grouped(
            backend,
            w1_args,
            max_items,
            &MoeGroupedViews {
                input: scratch.moe_latent_in.view(),
                weight: w1,
                scales: s1,
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                output: scratch.moe_act.view(),
            },
        )?;
        ops::moe_mxfp4_w2_grouped(
            backend,
            w2_args,
            max_items,
            &MoeGroupedViews {
                input: scratch.moe_act.view(),
                weight: w2,
                scales: s2,
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                output: scratch.moe_w2_slots.view(),
            },
        )?;
    } else {
        ops::moe_mxfp4_w1(
            backend,
            w1_args,
            scratch.moe_latent_in.view(),
            w1,
            s1,
            scratch.topk_ids.view(),
            scratch.moe_act.view(),
        )?;
        ops::moe_mxfp4_w2(
            backend,
            w2_args,
            scratch.moe_act.view(),
            w2,
            s2,
            scratch.topk_ids.view(),
            scratch.moe_w2_slots.view(),
        )?;
    }

    // 4. Deterministic top-k reduction -> latent RMSNorm -> latent up projection.
    ops::moe_reduce_topk(
        backend,
        w2_args,
        scratch.moe_w2_slots.view(),
        scratch.topk_weights.view(),
        scratch.moe_latent_out.view(),
    )?;
    ops::rmsnorm_bf16(
        backend,
        NormArgs {
            rows,
            dim: ld,
            eps: cfg.norm_eps,
        },
        scratch.moe_latent_out.view(),
        w.routed_expert_norm.view(),
        scratch.moe_latent_normed.view(),
    )?;
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: ld,
            out_dim: d,
        },
        scratch.moe_latent_normed.view(),
        scratch.x_bf16.view(),
        w.up_proj.view(),
        scratch.moe_routed_out.view(),
    )
}

fn alloc_zeroed(backend: &Arc<dyn Backend>, tag: MemTag, bytes: u64) -> CoreResult<DeviceBuffer> {
    let size = bytes.max(4);
    let buf = alloc_tagged(backend, tag, size)?;
    backend.fill_zero(buf.view())?;
    Ok(buf)
}

impl NemoChonkModel {
    /// Checks atomically that `session` can accept `rows` more tokens without
    /// exceeding `max_kv_cap`, before mutating chunked prefill or staging state.
    fn check_context_fit(&self, session: SessionId, rows: u32) -> CoreResult<()> {
        let s = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let needed = s.pos.saturating_add(rows);
        if needed > s.max_kv_cap {
            return Err(CoreError::ContextOverflow {
                session,
                cap: s.max_kv_cap,
            });
        }
        Ok(())
    }
}

impl Model for NemoChonkModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn open_session(&mut self) -> CoreResult<SessionId> {
        let id =
            SessionId::next(&mut self.next_session_id).ok_or_else(|| CoreError::InvalidValue {
                key: "session_id",
                value: "session id space exhausted".to_owned(),
            })?;
        let max_kv_cap = self.info.context_capacity;
        let kv_cap = max_kv_cap.clamp(1, INITIAL_KV_CAP);

        let mut gdp = Vec::with_capacity(self.config.num_gdp_blocks);
        for _ in 0..self.config.num_gdp_blocks {
            gdp.push(GdpSessionState::alloc_zeroed(
                &self.backend,
                &self.config,
                MemTag::RecurrentState,
            )?);
        }

        let idx_row_bytes = self
            .config
            .dsa
            .as_ref()
            .map_or(132u64, |dsa| u64::from(dsa.head_dim) + 4);
        let mut mqa = Vec::with_capacity(self.config.num_mqa_blocks);
        for _ in 0..self.config.num_mqa_blocks {
            mqa.push(MqaSessionState {
                kv_cache: alloc_tagged(
                    &self.backend,
                    MemTag::KvAttention,
                    u64::from(kv_cap) * FP8_MQA_KV_ROW_BYTES,
                )?,
                idx_k_cache: alloc_tagged(
                    &self.backend,
                    MemTag::KvIndexer,
                    u64::from(kv_cap) * idx_row_bytes,
                )?,
            });
        }

        if let Some(mtp) = &mut self.mtp {
            mtp.open_session(id, max_kv_cap)?;
        }
        self.sessions.insert(
            id,
            SessionState {
                pos: 0,
                kv_cap,
                max_kv_cap,
                gdp,
                mqa,
            },
        );
        Ok(id)
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        if self
            .pending_verify
            .as_ref()
            .is_some_and(|p| p.session == session)
        {
            self.pending_verify = None;
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.close_session(session);
        }
        self.sessions
            .remove(&session)
            .map(|_| ())
            .ok_or(CoreError::UnknownSession(session))
    }

    fn suppress_tokens(&mut self, ids: &[TokenId]) -> CoreResult<()> {
        if ids.is_empty() {
            self.suppressed = None;
            return Ok(());
        }
        let raw: Vec<u32> = ids.iter().map(|t| t.get()).collect();
        let n = u32::try_from(raw.len()).map_err(|_| CoreError::InvalidValue {
            key: "suppressed_tokens",
            value: "count exceeds u32".to_owned(),
        })?;
        let buf = alloc_tagged(&self.backend, MemTag::Activations, u64::from(n) * 4)?;
        self.backend.copy_h2d(buf.view(), cast_slice(&raw))?;
        self.suppressed = Some((buf, n));
        Ok(())
    }

    fn media_mut(&mut self) -> Option<&mut dyn MediaModel> {
        Some(self)
    }

    fn spec_mut(&mut self) -> Option<&mut dyn Speculating> {
        if self.mtp.is_some() && self.draft_depth > 0 {
            Some(self)
        } else {
            None
        }
    }

    fn prefill_chunk(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        let rows = u32::try_from(tokens.len()).map_err(|_| CoreError::InvalidValue {
            key: "tokens",
            value: "prompt exceeds u32".to_owned(),
        })?;
        self.check_context_fit(session, rows)?;
        for chunk in tokens.chunks(MAX_PASS_ROWS as usize) {
            self.forward_tokens(session, chunk, ForwardMode::PrefillNoLogits)?;
        }
        Ok(())
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        let rows = u32::try_from(tokens.len()).map_err(|_| CoreError::InvalidValue {
            key: "tokens",
            value: "prompt exceeds u32".to_owned(),
        })?;
        self.check_context_fit(session, rows)?;
        let max_chunk = MAX_PASS_ROWS as usize;
        if tokens.len() > max_chunk {
            let split = tokens.len() - max_chunk;
            for chunk in tokens[..split].chunks(max_chunk) {
                self.forward_tokens(session, chunk, ForwardMode::PrefillNoLogits)?;
            }
            self.forward_tokens(session, &tokens[split..], ForwardMode::PrefillLastLogits)?;
        } else {
            self.forward_tokens(session, tokens, ForwardMode::PrefillLastLogits)?;
        }
        let row_bytes = self.info.logits_row_bytes();
        Logits::new(self.scratch.logits.slice(0, row_bytes)?, 1, self.info.vocab)?
            .with_picks(self.scratch.picks.slice(0, 4)?)
    }

    fn decode_batch(&mut self, steps: &[DecodeStep]) -> CoreResult<Logits<'_>> {
        if steps.is_empty() {
            return Logits::new(self.scratch.logits.slice(0, 0)?, 0, self.info.vocab);
        }
        let row_bytes = self.info.logits_row_bytes();
        if steps.len() == 1 {
            self.forward_tokens(
                steps[0].session,
                &[steps[0].token],
                ForwardMode::PrefillLastLogits,
            )?;
            return Logits::new(self.scratch.logits.slice(0, row_bytes)?, 1, self.info.vocab)?
                .with_picks(self.scratch.picks.slice(0, 4)?);
        }
        let n = u32::try_from(steps.len()).map_err(|_| CoreError::InvalidValue {
            key: "steps",
            value: "batch exceeds u32".to_owned(),
        })?;
        self.scratch
            .ensure_batch_cap(&self.backend, self.info.vocab, n)?;
        for (i, step) in steps.iter().enumerate() {
            self.forward_tokens(step.session, &[step.token], ForwardMode::PrefillLastLogits)?;
            self.backend.copy_d2d(
                self.scratch
                    .batch_logits
                    .slice(i as u64 * row_bytes, row_bytes)?,
                self.scratch.logits.slice(0, row_bytes)?,
            )?;
            self.backend.copy_d2d(
                self.scratch.batch_picks.slice(i as u64 * 4, 4)?,
                self.scratch.picks.slice(0, 4)?,
            )?;
        }
        Logits::new(
            self.scratch
                .batch_logits
                .slice(0, u64::from(n) * row_bytes)?,
            n,
            self.info.vocab,
        )?
        .with_picks(self.scratch.batch_picks.slice(0, u64::from(n) * 4)?)
    }

    fn teardown(&mut self) -> CoreResult<()> {
        self.pending_verify = None;
        if let Some(mtp) = &mut self.mtp {
            mtp.clear_sessions();
        }
        self.sessions.clear();
        self.backend.sync()
    }
}

impl MediaModel for NemoChonkModel {
    fn prefill_media(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        media: &VisionPrefill<'_>,
    ) -> CoreResult<Logits<'_>> {
        if media.is_empty() {
            return self.prefill_last(session, tokens);
        }
        let Some(img_pad) = media.pads().image() else {
            return Err(CoreError::Unsupported {
                what: "media prefill without image placeholder token",
                backend: "nemochonk",
            });
        };
        let rows = u32::try_from(tokens.len()).map_err(|_| CoreError::InvalidValue {
            key: "tokens",
            value: "prompt exceeds u32".to_owned(),
        })?;
        self.check_context_fit(session, rows)?;
        let pad_positions: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &tok)| (tok == img_pad).then_some(i))
            .collect();
        if pad_positions.len() as u64 != u64::from(media.row_count()) {
            return Err(CoreError::ShapeMismatch {
                field: "image placeholder count",
                expected: u64::from(media.row_count()),
                got: pad_positions.len() as u64,
            });
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let row_bytes = u64::from(d) * 4;
        let embedded = alloc(&self.backend, u64::from(rows) * row_bytes)?;
        let tokens_dev = alloc(&self.backend, u64::from(rows) * 4)?;
        let raw_ids: Vec<u32> = tokens.iter().map(|t| t.get()).collect();
        self.backend
            .copy_h2d(tokens_dev.view(), cast_slice(&raw_ids))?;
        ops::embed_f32(
            self.backend.as_ref(),
            EmbedF32Args { rows, hidden: d },
            tokens_dev.view(),
            self.weights.tok_embeddings.view(),
            embedded.view(),
        )?;

        // Splice encoded vision rows into every `[IMG]` position; `[IMG_BREAK]` and
        // `[IMG_END]` keep their learned embeddings from `tok_embeddings`.
        for (src_idx, &tok_pos) in pad_positions.iter().enumerate() {
            let src = media.rows().slice(src_idx as u64 * row_bytes, row_bytes)?;
            let dst = embedded.slice(tok_pos as u64 * row_bytes, row_bytes)?;
            self.backend.copy_d2d(dst, src)?;
        }

        self.ensure_scratch(rows.min(MAX_PASS_ROWS))?;
        let mut done = 0u32;
        while done < rows {
            let pass = (rows - done).min(MAX_PASS_ROWS);
            let bytes = u64::from(pass) * row_bytes;
            self.backend.copy_d2d(
                self.scratch.embeds_f32.slice(0, bytes)?,
                embedded.slice(u64::from(done) * row_bytes, bytes)?,
            )?;
            ops::repeat_wide_streams(
                self.backend.as_ref(),
                EmbedWideArgs {
                    rows: pass,
                    hidden: d,
                    num_streams,
                },
                self.scratch.embeds_f32.view(),
                self.scratch.streams.view(),
            )?;
            done += pass;
            let mode = if done == rows {
                ForwardMode::PrefillLastLogits
            } else {
                ForwardMode::PrefillNoLogits
            };
            self.forward_already_embedded(session, pass, mode)?;
        }
        // Sync before dropping staging buffers read by queued launches.
        self.backend.sync()?;
        let logits_bytes = self.info.logits_row_bytes();
        Logits::new(
            self.scratch.logits.slice(0, logits_bytes)?,
            1,
            self.info.vocab,
        )?
        .with_picks(self.scratch.picks.slice(0, 4)?)
    }
}

impl Speculating for NemoChonkModel {
    fn speculate(&mut self, session: SessionId, first: TokenId) -> CoreResult<Speculated> {
        let depth = self.draft_depth;
        if depth == 0 || self.mtp.is_none() {
            return Err(CoreError::Unsupported {
                what: "speculation without loaded embedded MTP drafter",
                backend: "nemochonk",
            });
        }
        let (pos0, max_kv_cap) = {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (s.pos, s.max_kv_cap)
        };
        if pos0 >= max_kv_cap {
            return Err(CoreError::ContextOverflow {
                session,
                cap: max_kv_cap,
            });
        }

        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let drafts = self
            .mtp
            .as_mut()
            .expect("checked above")
            .draft_block(&DraftBlockDesc {
                session,
                first,
                depth,
                tok_embeddings: self.weights.tok_embeddings.view(),
                lm_head: self.weights.lm_head(),
                suppressed: suppressed_view,
            })?;

        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(first);
        block.extend_from_slice(&drafts);
        let block_len = block.len();

        self.forward_tokens(
            session,
            &block,
            ForwardMode::VerifyAllRows {
                mask_suppressed: true,
            },
        )?;

        // Read back the `block_len` greedy GPU picks (only 4 * block_len bytes!).
        let verify_picks = self
            .scratch
            .verify_picks
            .as_ref()
            .expect("allocated by forward_already_embedded");
        let mut pick_bytes = vec![0u8; block_len * 4];
        self.backend.sync()?;
        self.backend.copy_d2h(
            verify_picks.slice(0, (block_len * 4) as u64)?,
            &mut pick_bytes,
        )?;
        let picks: &[i32] = cast_slice(&pick_bytes);

        let mut accepted = 0u32;
        let mut produced = Vec::with_capacity(block_len);
        for (row, &pick) in picks.iter().enumerate() {
            if pick < 0 || pick.cast_unsigned() >= self.info.vocab {
                return Err(CoreError::InvalidValue {
                    key: "verify_pick",
                    value: format!("non-finite or out-of-range target pick {pick}"),
                });
            }
            let target_tok = TokenId::new(pick.cast_unsigned());
            produced.push(target_tok);
            if row < drafts.len()
                && target_tok == drafts[row]
                && !self.info.stop_tokens.contains(target_tok)
            {
                accepted += 1;
            } else {
                break;
            }
        }

        self.commit_verified_prefix(session, pos0, &drafts, accepted)?;
        Ok(Speculated {
            produced,
            drafted: drafts.len() as u32,
            accepted,
        })
    }

    /// `None` when MTP is not loaded (cannot speculate).
    fn verify_block(
        &mut self,
        session: SessionId,
        first: TokenId,
        _hint: DraftHint,
        proposal: &[TokenId],
    ) -> CoreResult<Option<VerifiedBlock>> {
        let depth = self.draft_depth;
        if depth == 0 || self.mtp.is_none() {
            return Ok(None);
        }
        let (pos0, max_kv_cap) = {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (s.pos, s.max_kv_cap)
        };
        if pos0 >= max_kv_cap {
            return Err(CoreError::ContextOverflow {
                session,
                cap: max_kv_cap,
            });
        }
        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let mut drafts =
            self.mtp
                .as_mut()
                .expect("checked above")
                .draft_block(&DraftBlockDesc {
                    session,
                    first,
                    depth,
                    tok_embeddings: self.weights.tok_embeddings.view(),
                    lm_head: self.weights.lm_head(),
                    suppressed: suppressed_view,
                })?;
        // Honor caller-supplied scaffold proposal prefix where provided.
        for (dst, &prop) in drafts.iter_mut().zip(proposal.iter()) {
            *dst = prop;
        }

        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(first);
        block.extend_from_slice(&drafts);
        let block_len = block.len();

        // Leave logits unmasked: the scheduler applies suppression + sampling/logprobs.
        self.forward_tokens(
            session,
            &block,
            ForwardMode::VerifyAllRows {
                mask_suppressed: false,
            },
        )?;

        let vocab = self.info.vocab as usize;
        let total_floats = block_len * vocab;
        let total_bytes = (total_floats * 4) as u64;
        let verify_logits = self
            .scratch
            .verify_logits
            .as_ref()
            .expect("allocated by forward_already_embedded");
        let mut logits = vec![0.0f32; total_floats];
        self.backend.sync()?;
        self.backend.copy_d2h(
            verify_logits.slice(0, total_bytes)?,
            bytemuck::cast_slice_mut(&mut logits),
        )?;

        self.pending_verify = Some(PendingVerify {
            session,
            pos0,
            drafts: drafts.clone(),
        });
        Ok(Some(VerifiedBlock {
            drafts,
            logits,
            vocab,
            tops: Vec::new(),
        }))
    }

    fn settle_block(
        &mut self,
        session: SessionId,
        _block: VerifiedBlock,
        accepted: u32,
    ) -> CoreResult<()> {
        let pending = self.pending_verify.take().ok_or(CoreError::Unsupported {
            what: "settle_block without a preceding verify_block",
            backend: "nemochonk",
        })?;
        if pending.session != session {
            return Err(CoreError::UnknownSession(session));
        }
        self.commit_verified_prefix(session, pending.pos0, &pending.drafts, accepted)
    }
}

impl shiso_engine::Checkpointed for NemoChonkModel {
    fn kv_enable(&mut self, _config: &shiso_engine::CkptConfig) -> CoreResult<()> {
        Err(CoreError::Unsupported {
            what: "disk KV checkpointing",
            backend: "nemochonk",
        })
    }

    fn kv_checkpoint_enabled(&self) -> bool {
        false
    }

    /// `None` means cold start (no stored prefix matched; not a refusal).
    fn kv_resume(
        &mut self,
        session: SessionId,
        _prompt: &[TokenId],
    ) -> CoreResult<Option<shiso_engine::ResumeInfo<'_>>> {
        if !self.sessions.contains_key(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        Ok(None)
    }

    fn kv_save(
        &mut self,
        session: SessionId,
        _reason: shiso_engine::Reason,
    ) -> CoreResult<shiso_engine::SaveOutcome> {
        if !self.sessions.contains_key(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        Ok(shiso_engine::SaveOutcome::Disabled)
    }

    fn kv_shutdown_sweep(&mut self) -> usize {
        0
    }
}
