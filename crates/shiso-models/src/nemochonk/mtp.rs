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
    Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, MemTag, SessionId, TokenId,
    alloc_tagged,
};
use shiso_modelfile::st_header::StDType;

use super::config::{DsaConfig, MoeConfig, MtpConfig, NemoChonkConfig};
use super::ops::{
    self, ArgmaxArgs, BF16_MQA_KV_ROW_BYTES, EmbedF32Args, FP8_MQA_KV_ROW_BYTES,
    IDX_TOPK_MULTIBLOCK_MIN_SEQ, IdxKCacheArgs, IdxQQuantArgs, IdxScoresArgs, IdxTopkArgs,
    IdxTopkMbViews, LinearArgs, MQA_SPLITK_SPLITS, MoeGroupedViews, MoePlanArgs, MoeRouteArgs,
    MoeW1Args, MoeW2Args, MqaAttnArgs, MqaAttnSplitkArgs, MqaKvWriteArgs, MqaSplitkViews,
    MtpFuseNormViews, NormArgs, SuppressArgs,
};
use super::weights::{
    ConsolidatedDir, DenseFfnWeights, ExpertStackDesc, IndexerWeights, SparseMqaWeights,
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
    gate: DeviceBuffer,
    router_biases: DeviceBuffer,
    down_proj: DeviceBuffer,
    routed_expert_norm: DeviceBuffer,
    up_proj: DeviceBuffer,
    shared_w1: DeviceBuffer,
    shared_w2: DeviceBuffer,
    bank: super::stream::Bank,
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
    // Absorb & single-step draft staging
    absorb_tokens: DeviceBuffer,
    absorb_embeds: DeviceBuffer,
    absorb_hiddens: DeviceBuffer,
    step_token: DeviceBuffer,
    step_embed: DeviceBuffer,
    step_hidden: DeviceBuffer,
    step_out_h: DeviceBuffer,
    step_logits: DeviceBuffer,
    step_pick: DeviceBuffer,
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
        let vocab = u64::from(cfg.vocab_size);
        let splitk_rows = r.min(4);
        let splits = u64::from(MQA_SPLITK_SPLITS);

        let tag = MemTag::Activations;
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
            moe_w2_slots: alloc_tagged(backend, tag, total_pairs * latent_d * f32b)?,
            moe_latent_out: alloc_tagged(backend, tag, r * latent_d * f32b)?,
            moe_latent_normed: alloc_tagged(backend, tag, r * latent_d * f32b)?,
            moe_routed_out: alloc_tagged(backend, tag, r * d * f32b)?,
            moe_sorted_pairs: alloc_tagged(backend, tag, total_pairs * 4)?,
            moe_work_items: alloc_tagged(backend, tag, max_items * 16)?,
            moe_num_items: alloc_tagged(backend, tag, 4)?,
            absorb_tokens: alloc_tagged(backend, tag, r * 4)?,
            absorb_embeds: alloc_tagged(backend, tag, r * d * f32b)?,
            absorb_hiddens: alloc_tagged(backend, tag, r * d * f32b)?,
            step_token: alloc_tagged(backend, tag, 4)?,
            step_embed: alloc_tagged(backend, tag, d * f32b)?,
            step_hidden: alloc_tagged(backend, tag, d * f32b)?,
            step_out_h: alloc_tagged(backend, tag, d * f32b)?,
            step_logits: alloc_tagged(backend, tag, vocab * f32b)?,
            step_pick: alloc_tagged(backend, tag, 4)?,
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
    pub(crate) suppressed: Option<(DeviceView<'a>, u32)>,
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

        let mut stage = Vec::new();
        let mut layers = Vec::with_capacity(mtp.n_layers as usize);
        for idx in 0..mtp.n_layers {
            layers.push(load_mtp_layer(dir, &backend, cfg, &mtp, idx, &mut stage)?);
        }
        drop(stage);
        if backend.imports_copy() {
            dir.release_all_cached();
        }
        backend.finish_imports();

        let scratch = MtpScratch::alloc_for(&backend, cfg, &mtp, 16)?;
        tracing::info!(
            mtp_layers = mtp.n_layers,
            mtp_depth = mtp.depth,
            is_moe = mtp.is_moe,
            fp8_kv = mtp.dsa.fp8_kv_cache,
            "nemochonk embedded MTP drafter loaded"
        );
        Ok(Self {
            backend,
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
        self.sessions.remove(&session);
    }

    /// Drops all sessions (called from model `teardown`).
    pub(crate) fn clear_sessions(&mut self) {
        self.sessions.clear();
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

        self.run_forward_core(desc.session, 1, pos0, kv_cap, true)?;

        // Project `step_out_h` through shared target LM head -> suppress -> argmax.
        ops::linear_bf16_direct(
            self.backend.as_ref(),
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
        ops::argmax_f32(
            self.backend.as_ref(),
            ArgmaxArgs {
                rows: 1,
                vocab: self.cfg.vocab_size,
            },
            self.scratch.step_logits.view(),
            self.scratch.step_pick.view(),
        )?;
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
        self.run_forward_core(session, rows, pos0, kv_cap, false)
    }

    fn run_forward_core(
        &mut self,
        session: SessionId,
        rows: u32,
        pos0: u32,
        kv_cap: u32,
        single_step: bool,
    ) -> CoreResult<()> {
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
        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: 2 * d,
                out_dim: d,
            },
            self.scratch.fused.view(),
            self.scratch.x_bf16.view(),
            self.weights.linear.view(),
            self.scratch.residual.view(),
        )?;

        // 2. Single-stream MTP decoder layer(s).
        let n_layers = self.weights.layers.len();
        for layer_idx in 0..n_layers {
            let need_layer_out = single_step || layer_idx + 1 < n_layers;
            self.run_mtp_layer(session, layer_idx, rows, pos0, kv_cap, need_layer_out)?;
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
        session: SessionId,
        layer_idx: usize,
        rows: u32,
        pos0: u32,
        kv_cap: u32,
        need_layer_out: bool,
    ) -> CoreResult<()> {
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let count = rows * d;
        let row_bytes = u64::from(d) * 4;

        // Save pre-attention residual for `shortcut_moe`.
        if need_layer_out && self.mtp.shortcut_moe {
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

        // Pre-attention RMSNorm.
        ops::rmsnorm_bf16(
            self.backend.as_ref(),
            NormArgs { rows, dim: d, eps },
            self.scratch.residual.view(),
            self.weights.layers[layer_idx].attn_norm.view(),
            self.scratch.normed.view(),
        )?;

        // Sparse MQA + DSA indexer (always writes KV + indexer K cache).
        self.run_mtp_sparse_mqa(session, layer_idx, rows, pos0, kv_cap, need_layer_out)?;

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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: h,
                    },
                    self.scratch.normed.view(),
                    self.scratch.x_bf16.view(),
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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: h,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    self.scratch.x_bf16.view(),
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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: eh,
                    },
                    self.scratch.normed.view(),
                    self.scratch.x_bf16.view(),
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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: eh,
                        out_dim: d,
                    },
                    self.scratch.ffn_hidden.view(),
                    self.scratch.x_bf16.view(),
                    moe_w.shared_w2.view(),
                    self.scratch.ffn_out.view(),
                )?;
                // Routed experts on `routed_in` (exact FP32 router).
                let ne = moe_cfg.num_experts;
                let top_k = moe_cfg.num_experts_per_tok;
                let ld = moe_cfg.expert_latent_dim;
                ops::linear_bf16_direct(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: ne,
                    },
                    self.scratch.routed_in.view(),
                    moe_w.gate.view(),
                    self.scratch.router_logits.view(),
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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: ld,
                    },
                    self.scratch.routed_in.view(),
                    self.scratch.x_bf16.view(),
                    moe_w.down_proj.view(),
                    self.scratch.moe_latent_in.view(),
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
                ops::linear_bf16(
                    self.backend.as_ref(),
                    LinearArgs {
                        rows,
                        in_dim: ld,
                        out_dim: d,
                    },
                    self.scratch.moe_latent_normed.view(),
                    self.scratch.x_bf16.view(),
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
        session: SessionId,
        layer_idx: usize,
        rows: u32,
        pos0: u32,
        kv_cap: u32,
        need_attn_out: bool,
    ) -> CoreResult<()> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let dsa = &self.mtp.dsa;
        let idx_h = dsa.n_heads;
        let idx_d = dsa.head_dim;
        let w = &self.weights.layers[layer_idx].attn;

        // K and V always write into the MTP KV cache.
        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: kv_dim,
            },
            self.scratch.normed.view(),
            self.scratch.x_bf16.view(),
            w.wk.view(),
            self.scratch.mqa_k.view(),
        )?;
        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: kv_dim,
            },
            self.scratch.normed.view(),
            self.scratch.x_bf16.view(),
            w.wv.view(),
            self.scratch.mqa_v.view(),
        )?;
        // Indexer K always writes into the MTP indexer K cache.
        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: idx_d,
            },
            self.scratch.normed.view(),
            self.scratch.x_bf16.view(),
            w.indexer.wk.view(),
            self.scratch.idx_k.view(),
        )?;

        {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let kv = &sess.layers[layer_idx];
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

        // On the final MTP layer during absorb, KV + indexer K are all that's needed.
        if !need_attn_out {
            return Ok(());
        }

        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: q_dim,
            },
            self.scratch.normed.view(),
            self.scratch.x_bf16.view(),
            w.wq.view(),
            self.scratch.mqa_q.view(),
        )?;

        let seq_len_max = pos0 + rows;
        if seq_len_max > dsa.topk {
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
            ops::linear_bf16(
                self.backend.as_ref(),
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h * idx_d,
                },
                self.scratch.idx_q_in.view(),
                self.scratch.x_bf16.view(),
                w.indexer.wq_b.view(),
                self.scratch.idx_q.view(),
            )?;
            ops::linear_bf16(
                self.backend.as_ref(),
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: idx_h,
                },
                self.scratch.normed.view(),
                self.scratch.x_bf16.view(),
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
        if rows <= 4 && max_keys >= 256 {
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

        ops::linear_bf16(
            self.backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            self.scratch.mqa_attn_out.view(),
            self.scratch.x_bf16.view(),
            w.wo.view(),
            self.scratch.mqa_proj_out.view(),
        )?;
        Ok(())
    }
}

fn load_mtp_layer(
    dir: &ConsolidatedDir,
    backend: &Arc<dyn Backend>,
    cfg: &NemoChonkConfig,
    mtp: &MtpConfig,
    idx: u32,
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
        wk: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.indexer.wk.weight"),
            StDType::Bf16,
            &[idx_d, d],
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
    let attn = SparseMqaWeights {
        wq: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.wq.weight"),
            StDType::Bf16,
            &[q_dim, d],
        )?,
        wk: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.wk.weight"),
            StDType::Bf16,
            &[kv_dim, d],
        )?,
        wv: dir.upload(
            backend,
            tag,
            &format!("{p}.attention.wv.weight"),
            StDType::Bf16,
            &[kv_dim, d],
        )?,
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
        let gate = dir.upload(
            backend,
            tag,
            &format!("{p}.gate.weight"),
            StDType::Bf16,
            &[ne, d],
        )?;
        let router_biases = dir.upload(
            backend,
            tag,
            &format!("{p}.router_biases"),
            StDType::F32,
            &[ne],
        )?;
        let down_proj = dir.upload(
            backend,
            tag,
            &format!("{p}.routed_expert_down_proj.weight"),
            StDType::Bf16,
            &[ld, d],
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
        let bank = super::stream::Bank::load(dir, &p, || {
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
        })?;
        MtpFfnWeights::Moe(Box::new(MtpMoeWeights {
            shortcut_pre_norm,
            gate,
            router_biases,
            down_proj,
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
