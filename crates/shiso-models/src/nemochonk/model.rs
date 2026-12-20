//! NemoChonk hybrid model execution (`shiso_core::Model` and `shiso_engine::Checkpointed`).

#![expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    reason = "forward pass walks 40 hybrid GDP/Sparse-MQA + Dense/Shortcut-MoE blocks with explicit tensor shapes"
)]

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::cast_slice;
use shiso_core::{
    Backend, CoreError, CoreResult, DecodeStep, DeviceBuffer, Logits, MemTag, Model, ModelInfo,
    SessionId, TokenId, alloc_tagged,
};

use super::config::{BlockSpec, NemoChonkConfig};
use super::ops::{
    self, ArgmaxArgs, EmbedWideArgs, FP8_MQA_KV_ROW_BYTES, GatedNormArgs, GdpConvArgs,
    GdpRecurrenceArgs, GdpRecurrenceViews, IdxKCacheArgs, IdxQQuantArgs, IdxScoresArgs,
    IdxTopkArgs, LinearArgs, MoeGroupedViews, MoePlanArgs, MoeRouteArgs, MoeW1Args, MoeW2Args,
    MqaAttnArgs, MqaKvWriteArgs, NormArgs, WideReadArgs, WideWriteViews,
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

/// Maximum token rows processed in one forward pass chunk.
const MAX_PASS_ROWS: u32 = 512;

/// Minimum pass rows that trigger expert-grouped MXFP4 kernels instead of direct launches.
const MOE_GROUP_MIN_ROWS: u32 = 32;

/// Default FP8 DSA indexer amax floor (matches reference indexer defaults).
const DSA_IDX_AMAX_FLOOR: f32 = 1e-10;

/// Per-GDP-block recurrent state for one session.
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
    /// Maximum token capacity for this session.
    kv_cap: u32,
    /// One entry per GDP block (`0..cfg.num_gdp_blocks`).
    gdp: Vec<GdpSessionState>,
    /// One entry per Sparse MQA block (`0..cfg.num_mqa_blocks`).
    mqa: Vec<MqaSessionState>,
}

/// Reusable device scratch grown on demand for up to `cap_rows` rows.
#[derive(Debug)]
struct Scratch {
    cap_rows: u32,
    tokens: DeviceBuffer,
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
    idx_q_in: DeviceBuffer,
    idx_q: DeviceBuffer,
    idx_k: DeviceBuffer,
    idx_w_raw: DeviceBuffer,
    idx_q_fp8: DeviceBuffer,
    idx_w_scaled: DeviceBuffer,
    idx_topk: DeviceBuffer,
    /// Lazily grown when `seq_len > topk` (`F32 [rows * score_stride]`).
    idx_scores: Option<DeviceBuffer>,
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
    final_hidden: DeviceBuffer,
    logits: DeviceBuffer,
    picks: DeviceBuffer,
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

        let act = MemTag::Activations;
        let idx_tag = MemTag::IndexerScratch;
        let moe_tag = MemTag::MoeScratch;

        Ok(Self {
            cap_rows,
            tokens: alloc_tagged(backend, act, r * 4)?,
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
            idx_q_in: alloc_tagged(backend, idx_tag, r * d * f32b)?,
            idx_q: alloc_tagged(backend, idx_tag, r * idx_h * idx_d * f32b)?,
            idx_k: alloc_tagged(backend, idx_tag, r * idx_d * f32b)?,
            idx_w_raw: alloc_tagged(backend, idx_tag, r * idx_h * f32b)?,
            idx_q_fp8: alloc_tagged(backend, idx_tag, (r * idx_h * idx_d).max(4))?,
            idx_w_scaled: alloc_tagged(backend, idx_tag, r * idx_h * f32b)?,
            idx_topk: alloc_tagged(backend, idx_tag, r * idx_topk * 4)?,
            idx_scores: None,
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
            final_hidden: alloc_tagged(backend, act, d * f32b)?,
            logits: alloc_tagged(backend, act, vocab * f32b)?,
            picks: alloc_tagged(backend, act, 4)?,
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
}

impl NemoChonkModel {
    /// Loads a NemoChonk checkpoint directory onto `backend`.
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`], [`CoreError::Io`], or [`CoreError::Backend`]
    /// if the checkpoint is invalid, missing required tensors, or cannot fit in
    /// device memory.
    pub fn load(backend: Arc<dyn Backend>, dir: &Path, ctx: u32) -> CoreResult<Self> {
        let config = NemoChonkConfig::from_dir(dir)?;
        Self::load_with_config(backend, dir, config, ctx)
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
        if ctx == 0 {
            return Err(CoreError::InvalidValue {
                key: "ctx",
                value: "context length must be > 0".to_owned(),
            });
        }
        let t0 = Instant::now();
        let st_dir = ConsolidatedDir::open_model(dir)?;
        let weights = load_weights(&backend, &st_dir, &config)?;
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
            seconds = t0.elapsed().as_secs_f64(),
            "nemochonk checkpoint resident"
        );
        Ok(Self {
            backend,
            config,
            weights,
            info,
            scratch,
            sessions: HashMap::new(),
            next_session_id: NonZeroU64::MIN,
        })
    }

    /// Returns the parsed checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &NemoChonkConfig {
        &self.config
    }

    fn ensure_scratch(&mut self, rows: u32) -> CoreResult<()> {
        if rows > self.scratch.cap_rows {
            let new_cap = rows.next_power_of_two().min(MAX_PASS_ROWS);
            self.scratch = Scratch::alloc_for(&self.backend, &self.config, new_cap)?;
        }
        Ok(())
    }

    fn forward_tokens(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        compute_last_logits: bool,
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

        let (pos0, kv_cap) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if sess.pos.saturating_add(rows) > sess.kv_cap {
                return Err(CoreError::ContextOverflow {
                    session,
                    cap: sess.kv_cap,
                });
            }
            (sess.pos, sess.kv_cap)
        };

        self.ensure_scratch(rows)?;
        if let Some(dsa) = &self.config.dsa
            && pos0 + rows > dsa.topk
        {
            let score_stride = u64::from(pos0 + rows);
            self.scratch
                .ensure_idx_scores(&self.backend, u64::from(rows) * score_stride * 4)?;
        }

        let raw_ids: Vec<u32> = tokens.iter().map(|t| t.get()).collect();
        self.backend.copy_h2d(
            self.scratch.tokens.slice(0, u64::from(rows) * 4)?,
            cast_slice(&raw_ids),
        )?;

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let max_forget = self.config.wide_residual.max_forget;
        let eps = self.config.norm_eps;

        // 1. Embed into all wide residual streams.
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

        // 2. Execute all 40 folded blocks.
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;

        let pass = PassWindow { rows, pos0, kv_cap };
        for (spec, blk) in self.config.blocks.iter().zip(&self.weights.blocks) {
            run_block(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                sess,
                &self.scratch,
                pass,
            )?;
        }

        // Advance session position.
        if let Some(sess_mut) = self.sessions.get_mut(&session) {
            sess_mut.pos = pos0 + rows;
        }

        // 3. Final readout + RMSNorm + FP32 LM head + greedy argmax for the last token.
        if compute_last_logits {
            let last_stream_off = u64::from(rows - 1) * u64::from(num_streams) * u64::from(d) * 4;
            let last_stream_len = u64::from(num_streams) * u64::from(d) * 4;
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
                self.scratch.final_hidden.view(),
            )?;
            ops::linear_bf16_direct(
                self.backend.as_ref(),
                LinearArgs {
                    rows: 1,
                    in_dim: d,
                    out_dim: self.config.vocab_size,
                },
                self.scratch.final_hidden.view(),
                self.weights.lm_head(),
                self.scratch.logits.view(),
            )?;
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

        let _ = max_forget;
        Ok(())
    }
}

fn run_block(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    spec: &BlockSpec,
    blk: &BlockWeights,
    sess: &SessionState,
    scratch: &Scratch,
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
            run_gdp(backend, cfg, gdp_w, &sess.gdp[gdp_idx], scratch, rows)?;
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
    if pos0 + rows > dsa.topk {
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
        let score_stride = pos0 + rows;
        ops::idx_scores(
            backend,
            IdxScoresArgs {
                rows,
                n_heads: dsa.n_heads,
                head_dim: dsa.head_dim,
                pos0,
                score_stride,
            },
            scratch.idx_q_fp8.view(),
            scratch.idx_w_scaled.view(),
            st.idx_k_cache.view(),
            scores.view(),
        )?;
        ops::idx_topk_select(
            backend,
            IdxTopkArgs {
                rows,
                pos0,
                score_stride,
                topk: dsa.topk,
            },
            scores.view(),
            scratch.idx_topk.view(),
        )?;
    }

    // 4. Sparse / dense FP8 MQA attention + output projection.
    ops::mqa_fp8_attn(
        backend,
        MqaAttnArgs {
            rows,
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            pos0,
            topk: dsa.topk,
            scale: (cfg.head_dim as f32).powf(-0.5),
        },
        scratch.mqa_q.view(),
        st.kv_cache.view(),
        scratch.idx_topk.view(),
        scratch.mqa_attn_out.view(),
    )?;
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
    if rows >= MOE_GROUP_MIN_ROWS {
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
                weight: w.experts_w1.view(),
                scales: w.experts_w1_scale.view(),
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
                weight: w.experts_w2.view(),
                scales: w.experts_w2_scale.view(),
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
            w.experts_w1.view(),
            w.experts_w1_scale.view(),
            scratch.topk_ids.view(),
            scratch.moe_act.view(),
        )?;
        ops::moe_mxfp4_w2(
            backend,
            w2_args,
            scratch.moe_act.view(),
            w.experts_w2.view(),
            w.experts_w2_scale.view(),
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
        let kv_cap = self.info.context_capacity;

        let g = &self.config.gdp;
        let lags = u64::from(g.conv_kernel_size.saturating_sub(1));
        let q_dim = u64::from(g.n_qk_heads) * u64::from(g.qk_head_dim);
        let k_dim = q_dim * u64::from(g.num_householder);
        let v_dim = u64::from(g.n_v_heads) * u64::from(g.v_head_dim) * u64::from(g.num_householder);
        let state_bytes =
            u64::from(g.n_v_heads) * u64::from(g.v_head_dim) * u64::from(g.qk_head_dim) * 4;

        let mut gdp = Vec::with_capacity(self.config.num_gdp_blocks);
        for _ in 0..self.config.num_gdp_blocks {
            gdp.push(GdpSessionState {
                q_conv: alloc_zeroed(&self.backend, MemTag::RecurrentState, lags * q_dim * 4)?,
                k_conv: alloc_zeroed(&self.backend, MemTag::RecurrentState, lags * k_dim * 4)?,
                v_conv: alloc_zeroed(&self.backend, MemTag::RecurrentState, lags * v_dim * 4)?,
                state: alloc_zeroed(&self.backend, MemTag::RecurrentState, state_bytes)?,
            });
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

        self.sessions.insert(
            id,
            SessionState {
                pos: 0,
                kv_cap,
                gdp,
                mqa,
            },
        );
        Ok(id)
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        self.sessions
            .remove(&session)
            .map(|_| ())
            .ok_or(CoreError::UnknownSession(session))
    }

    fn suppress_tokens(&mut self, _ids: &[TokenId]) -> CoreResult<()> {
        Ok(())
    }

    fn prefill_chunk(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        for chunk in tokens.chunks(MAX_PASS_ROWS as usize) {
            self.forward_tokens(session, chunk, false)?;
        }
        Ok(())
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        let max_chunk = MAX_PASS_ROWS as usize;
        if tokens.len() > max_chunk {
            let split = tokens.len() - max_chunk;
            for chunk in tokens[..split].chunks(max_chunk) {
                self.forward_tokens(session, chunk, false)?;
            }
            self.forward_tokens(session, &tokens[split..], true)?;
        } else {
            self.forward_tokens(session, tokens, true)?;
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
            self.forward_tokens(steps[0].session, &[steps[0].token], true)?;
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
            self.forward_tokens(step.session, &[step.token], true)?;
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
        self.sessions.clear();
        self.backend.sync()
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
