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
    self, ARGMAX_STAGE1_BLOCKS, ArgmaxArgs, BF16_MQA_KV_ROW_BYTES, DRAFT_Q2_SCREEN_BLOCKS,
    EmbedF32Args, FP8_MQA_KV_ROW_BYTES, FastCaps, IDX_TOPK_MULTIBLOCK_MIN_SEQ, IdxKCacheArgs,
    IdxQQuantArgs, IdxScoresArgs, IdxTopkArgs, IdxTopkMbViews, KvWriteDposArgs, LinearArgs,
    LinearRelu2Args, LinearSplit2Args, LinearSplit4Args, LmHeadQ2DraftViews, LmScreenArgs,
    MOE_W1W2_K_SPLITS_MAX, MQA_SPLITK_SPLITS, MoeGroupedViews, MoePlanArgs, MoeReduceSplitArgs,
    MoeRouteArgs, MoeW1Args, MoeW1CompactArgs, MoeW1CompactViews, MoeW1W2FusedArgs,
    MoeW1W2FusedViews, MoeW2Args, MoeW2SparseArgs, MoeW2SparseViews, MqaAttnArgs,
    MqaAttnSplitkArgs, MqaKvWriteArgs, MqaSharedKvArgs, MqaSplitkViews, MtpFuseNormViews, NormArgs,
    Split4Views, SuppressArgs,
};
use super::weights::{
    ConsolidatedDir, DenseFfnWeights, ExpertStackDesc, IndexerWeights, LmHeadShadows,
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
    router_biases: DeviceBuffer,
    routed_expert_norm: DeviceBuffer,
    up_proj: DeviceBuffer,
    shared_w1: DeviceBuffer,
    shared_w2: DeviceBuffer,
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
    Dense(DenseFfnWeights),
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
    // Absorb & single-step / GPU-chained draft staging
    absorb_tokens: DeviceBuffer,
    absorb_embeds: DeviceBuffer,
    absorb_hiddens: DeviceBuffer,
    step_token: DeviceBuffer,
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
        let splitk_rows = r.min(4);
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
            absorb_tokens: alloc_tagged(backend, tag, r * 4)?,
            absorb_embeds: alloc_tagged(backend, tag, r * d * f32b)?,
            absorb_hiddens: alloc_tagged(backend, tag, r * d * f32b)?,
            step_token: alloc_tagged(backend, tag, 4)?,
            step_tokens: alloc_tagged(backend, tag, u64::from(mtp.depth + 2) * 4)?,
            pos_dev: alloc_tagged(backend, tag, 4)?,
            dummy_mask,
            step_embed: alloc_tagged(backend, tag, d * f32b)?,
            step_hidden: alloc_tagged(backend, tag, d * f32b)?,
            step_out_h: alloc_tagged(backend, tag, d * f32b)?,
            step_logits: alloc_tagged(backend, tag, vocab * f32b)?,
            step_pick: alloc_tagged(backend, tag, 4)?,
            argmax_part_val: alloc_tagged(backend, tag, u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            argmax_part_idx: alloc_tagged(backend, tag, u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            draft_cand_ids: alloc_tagged(backend, tag, u64::from(DRAFT_Q2_SCREEN_BLOCKS) * 4)?,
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

/// Arguments for [`NemoChonkMtpDrafter::draft_block`].
pub(crate) struct DraftBlockDesc<'a> {
    pub(crate) session: SessionId,
    pub(crate) first: TokenId,
    pub(crate) depth: u32,
    pub(crate) tok_embeddings: DeviceView<'a>,
    pub(crate) lm_head: DeviceView<'a>,
    pub(crate) lm_shadows: Option<&'a LmHeadShadows>,
    pub(crate) suppressed: Option<(DeviceView<'a>, u32)>,
    pub(crate) suppressed_mask: Option<DeviceView<'a>>,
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
    /// Loads embedded `mtp_*` weights from `dir` onto `backend`.
    pub(crate) fn load(
        backend: Arc<dyn Backend>,
        dir: &ConsolidatedDir,
        cfg: &NemoChonkConfig,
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
        let mut stage = Vec::new();
        let mut layers = Vec::with_capacity(mtp.n_layers as usize);
        for idx in 0..mtp.n_layers {
            layers.push(load_mtp_layer(
                dir, &backend, cfg, &mtp, idx, caps, &mut stage,
            )?);
        }
        drop(stage);
        if backend.imports_copy() {
            dir.release_all_cached();
        }
        backend.finish_imports();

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

    fn mtp_linear(
        &self,
        args: LinearArgs,
        x: DeviceView<'_>,
        w: DeviceView<'_>,
        out: DeviceView<'_>,
    ) -> CoreResult<()> {
        if args.rows <= 4 && self.caps.linear_v8 {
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

    const fn kv_row_bytes(&self) -> u64 {
        if self.mtp.dsa.fp8_kv_cache {
            FP8_MQA_KV_ROW_BYTES
        } else {
            BF16_MQA_KV_ROW_BYTES
        }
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

        // Fast zero-mid-sync GPU-chained draft path using the 2-bit draft LM head
        // (and full CUDA Graph capture when sequence fits within `dsa.topk`).
        if self.caps.lm_head_screen
            && let Some(shadows) = desc.lm_shadows
        {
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
            self.backend.sync()?;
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
    pub(crate) fn settle_after_verify(
        &mut self,
        session: SessionId,
        verified_drafts: &[TokenId],
        accepted: u32,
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
            let kv_cap = self.ensure_session_kv(session, cur_pos + accepted)?;
            self.ensure_scratch(accepted)?;
            let raw_ids: Vec<u32> = verified_drafts[..kept].iter().map(|t| t.get()).collect();
            self.backend.copy_h2d(
                self.scratch
                    .absorb_tokens
                    .view()
                    .slice(0, u64::from(accepted) * 4)?,
                cast_slice(&raw_ids),
            )?;
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args {
                    rows: accepted,
                    hidden: dim,
                },
                self.scratch.absorb_tokens.view(),
                tok_embeddings,
                self.scratch.absorb_embeds.view(),
            )?;
            let pair_bytes = u64::from(accepted) * row_bytes;
            self.backend.copy_d2d(
                self.scratch.absorb_hiddens.view().slice(0, pair_bytes)?,
                target_hiddens_f32.slice(0, pair_bytes)?,
            )?;
            self.run_forward_from_absorb(session, accepted, cur_pos, kv_cap)?;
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
        self.mtp_linear(
            LinearArgs {
                rows,
                in_dim: 2 * d,
                out_dim: d,
            },
            self.scratch.fused.view(),
            self.weights.linear.view(),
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
        if need_layer_out && self.mtp.shortcut_moe {
            if rows <= 4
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
                let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
                let k_splits = if rows == 1 {
                    MOE_W1W2_K_SPLITS_MAX
                } else {
                    6u32.min(MOE_W1W2_K_SPLITS_MAX)
                };
                ops::rmsnorm_bf16(
                    self.backend.as_ref(),
                    NormArgs { rows, dim: d, eps },
                    self.scratch.residual.view(),
                    sc_norm.view(),
                    self.scratch.routed_in.view(),
                )?;
                self.backend.fork()?;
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
                    self.backend.join()?;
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
        let fused_qkv = rows <= 4 && self.caps.linear_v8 && need_attn_out;
        if fused_qkv {
            ops::linear_bf16_split4(
                self.backend.as_ref(),
                LinearSplit4Args {
                    rows,
                    in_dim: d,
                    d0: q_dim,
                    d1: kv_dim,
                    d2: kv_dim,
                    d3: idx_d,
                },
                self.scratch.normed.view(),
                w.w_in.view(),
                &Split4Views {
                    o0: self.scratch.mqa_q.view(),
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
            self.mtp_linear(
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h * idx_d,
                },
                self.scratch.idx_q_in.view(),
                w.indexer.wq_b.view(),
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
            if dsa.fp8_kv_cache {
                ops::mqa_fp8_attn_sharedkv(
                    self.backend.as_ref(),
                    shared_args,
                    self.scratch.mqa_q.view(),
                    kv_view,
                    self.scratch.idx_topk.view(),
                    self.scratch.pos_dev.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            } else {
                ops::mqa_bf16_attn_sharedkv(
                    self.backend.as_ref(),
                    shared_args,
                    self.scratch.mqa_q.view(),
                    kv_view,
                    self.scratch.idx_topk.view(),
                    self.scratch.pos_dev.view(),
                    self.scratch.mqa_attn_out.view(),
                )?;
            }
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

        self.mtp_linear(
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            self.scratch.mqa_attn_out.view(),
            w.wo.view(),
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
    stage: &mut Vec<u8>,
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
        stage,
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
        w_in_slices: compute_bf16_slices([q_dim, kv_dim, kv_dim, idx_d], d),
        wo: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.wo.weight"),
            StDType::Bf16,
            &[d, q_dim],
        )?,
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
            stage,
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
            super::stream::Bank::load_compacted(dir, backend, tag, &p, ne, ld, eh)?
        } else {
            super::stream::Bank::load(dir, &p, || {
                let w1_stride = eh * (ld / 2);
                let s1_stride = eh * (ld / 32);
                let w2_stride = ld * (eh / 2);
                let s2_stride = ld * (eh / 32);
                let experts_w1 = dir.upload_stacked_experts(
                    backend,
                    stage,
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
                    stage,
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
                    stage,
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
                    stage,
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
            router_biases,
            routed_expert_norm,
            up_proj,
            shared_w1,
            shared_w2,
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
        MtpFfnWeights::Dense(DenseFfnWeights { w1, w2 })
    };

    Ok(MtpLayerWeights {
        attn_norm,
        attn,
        ffn_norm,
        ffn,
    })
}
