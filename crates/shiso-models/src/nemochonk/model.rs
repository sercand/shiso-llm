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
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Optional step-level profiler enabled via `SHISO_NC_STEP_PROF=1` (outer phases,
/// preserving CUDA graphs) or `SHISO_NC_STEP_PROF=2` (adds eager per-block + LM breakdown).
fn step_prof_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("SHISO_NC_STEP_PROF")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// Optional prefill profiler enabled via `SHISO_NC_PREFILL_PROF=1`.
fn prefill_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SHISO_NC_PREFILL_PROF").as_deref() == Ok("1"))
}

#[derive(Debug, Default)]
struct StepProf {
    key: (&'static str, usize, bool),
    steps: u64,
    total_accepted: u64,
    total_drafted: u64,
    draft_ms: f64,
    verify_gpu_ms: f64,
    readback_ms: f64,
    host_choose_ms: f64,
    gdp_rollback_ms: f64,
    mtp_absorb_ms: f64,
    page_sync_ms: f64,
    blk_gdp_only_ms: f64,
    blk_gdp_dense_ms: f64,
    blk_gdp_moe_ms: f64,
    blk_mqa_moe_ms: f64,
    lm_head_ms: f64,
    wall_ms: f64,
    verify_done_at: Option<Instant>,
    last_step_end: Option<Instant>,
    cur_draft_ms: f64,
    cur_verify_gpu_ms: f64,
    cur_readback_ms: f64,
    cur_host_choose_ms: f64,
    cur_gdp_rollback_ms: f64,
    cur_mtp_absorb_ms: f64,
    cur_page_sync_ms: f64,
    cur_blk_gdp_only_ms: f64,
    cur_blk_gdp_dense_ms: f64,
    cur_blk_gdp_moe_ms: f64,
    cur_blk_mqa_moe_ms: f64,
    cur_lm_head_ms: f64,
    cur_key: (&'static str, usize, bool),
    cur_drafted: u64,
}

impl StepProf {
    fn begin_step(&mut self, tag: &'static str, batch: usize, graphed: bool) {
        let k = (tag, batch, graphed);
        if self.steps > 0 && self.key != k {
            self.flush();
        }
        self.cur_key = k;
        self.cur_draft_ms = 0.0;
        self.cur_verify_gpu_ms = 0.0;
        self.cur_readback_ms = 0.0;
        self.cur_host_choose_ms = 0.0;
        self.cur_gdp_rollback_ms = 0.0;
        self.cur_mtp_absorb_ms = 0.0;
        self.cur_page_sync_ms = 0.0;
        self.cur_blk_gdp_only_ms = 0.0;
        self.cur_blk_gdp_dense_ms = 0.0;
        self.cur_blk_gdp_moe_ms = 0.0;
        self.cur_blk_mqa_moe_ms = 0.0;
        self.cur_lm_head_ms = 0.0;
        self.cur_drafted = 0;
        self.verify_done_at = None;
    }

    fn finish_step(&mut self, accepted: u64, drafted: u64) {
        let now = Instant::now();
        if let Some(prev) = self.last_step_end {
            let dt = now.duration_since(prev).as_secs_f64() * 1000.0;
            if dt < 1000.0 {
                self.wall_ms += dt;
            }
        }
        self.last_step_end = Some(now);
        self.key = self.cur_key;
        self.steps += 1;
        self.total_accepted += accepted;
        self.total_drafted += drafted;
        self.draft_ms += self.cur_draft_ms;
        self.verify_gpu_ms += self.cur_verify_gpu_ms;
        self.readback_ms += self.cur_readback_ms;
        self.host_choose_ms += self.cur_host_choose_ms;
        self.gdp_rollback_ms += self.cur_gdp_rollback_ms;
        self.mtp_absorb_ms += self.cur_mtp_absorb_ms;
        self.page_sync_ms += self.cur_page_sync_ms;
        self.blk_gdp_only_ms += self.cur_blk_gdp_only_ms;
        self.blk_gdp_dense_ms += self.cur_blk_gdp_dense_ms;
        self.blk_gdp_moe_ms += self.cur_blk_gdp_moe_ms;
        self.blk_mqa_moe_ms += self.cur_blk_mqa_moe_ms;
        self.lm_head_ms += self.cur_lm_head_ms;
        if self.steps >= 50 {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.steps == 0 {
            return;
        }
        let n = self.steps as f64;
        let (tag, batch, graphed) = self.key;
        let sum_ms = (self.draft_ms
            + self.verify_gpu_ms
            + self.readback_ms
            + self.host_choose_ms
            + self.gdp_rollback_ms
            + self.mtp_absorb_ms
            + self.page_sync_ms)
            / n;
        let tok_per_step = (self.steps * batch as u64 + self.total_accepted) as f64 / n;
        let accept_pct = if self.total_drafted > 0 {
            100.0 * self.total_accepted as f64 / self.total_drafted as f64
        } else {
            0.0
        };
        if step_prof_level() >= 2 {
            tracing::info!(
                tag,
                batch,
                graphed,
                steps = self.steps,
                sum_ms = format_args!("{sum_ms:.2}"),
                wall_ms = format_args!("{:.2}", self.wall_ms / n),
                draft_ms = format_args!("{:.2}", self.draft_ms / n),
                verify_gpu_ms = format_args!("{:.2}", self.verify_gpu_ms / n),
                readback_ms = format_args!("{:.2}", self.readback_ms / n),
                host_choose_ms = format_args!("{:.2}", self.host_choose_ms / n),
                gdp_rb_ms = format_args!("{:.2}", self.gdp_rollback_ms / n),
                mtp_abs_ms = format_args!("{:.2}", self.mtp_absorb_ms / n),
                page_sync_ms = format_args!("{:.2}", self.page_sync_ms / n),
                blk_gdp_only_ms = format_args!("{:.2}", self.blk_gdp_only_ms / n),
                blk_gdp_dense_ms = format_args!("{:.2}", self.blk_gdp_dense_ms / n),
                blk_gdp_moe_ms = format_args!("{:.2}", self.blk_gdp_moe_ms / n),
                blk_mqa_moe_ms = format_args!("{:.2}", self.blk_mqa_moe_ms / n),
                lm_head_ms = format_args!("{:.2}", self.lm_head_ms / n),
                accept_pct = format_args!("{accept_pct:.1}"),
                tok_per_step = format_args!("{tok_per_step:.2}"),
                "NC_STEP_PROF"
            );
        } else {
            tracing::info!(
                tag,
                batch,
                graphed,
                steps = self.steps,
                sum_ms = format_args!("{sum_ms:.2}"),
                wall_ms = format_args!("{:.2}", self.wall_ms / n),
                draft_ms = format_args!("{:.2}", self.draft_ms / n),
                verify_gpu_ms = format_args!("{:.2}", self.verify_gpu_ms / n),
                readback_ms = format_args!("{:.2}", self.readback_ms / n),
                host_choose_ms = format_args!("{:.2}", self.host_choose_ms / n),
                gdp_rb_ms = format_args!("{:.2}", self.gdp_rollback_ms / n),
                mtp_abs_ms = format_args!("{:.2}", self.mtp_absorb_ms / n),
                page_sync_ms = format_args!("{:.2}", self.page_sync_ms / n),
                accept_pct = format_args!("{accept_pct:.1}"),
                tok_per_step = format_args!("{tok_per_step:.2}"),
                "NC_STEP_PROF"
            );
        }
        self.steps = 0;
        self.total_accepted = 0;
        self.total_drafted = 0;
        self.draft_ms = 0.0;
        self.verify_gpu_ms = 0.0;
        self.readback_ms = 0.0;
        self.host_choose_ms = 0.0;
        self.gdp_rollback_ms = 0.0;
        self.mtp_absorb_ms = 0.0;
        self.page_sync_ms = 0.0;
        self.blk_gdp_only_ms = 0.0;
        self.blk_gdp_dense_ms = 0.0;
        self.blk_gdp_moe_ms = 0.0;
        self.blk_mqa_moe_ms = 0.0;
        self.lm_head_ms = 0.0;
        self.wall_ms = 0.0;
    }
}

impl Drop for StepProf {
    fn drop(&mut self) {
        self.flush();
    }
}

use bytemuck::cast_slice;
use shiso_core::media::MediaKey;
use shiso_core::model::{BlockStep, KeptDrafts, PromptRun};
use shiso_core::{
    Backend, CoreError, CoreResult, DecodeStep, DeviceBuffer, DeviceView, DraftHint, GraphKey,
    Logits, MediaModel, MemTag, Model, ModelInfo, NO_BATCHED_PROMPT_PASS, SessionId, Speculated,
    Speculating, TokenId, VerifiedBlock, VisionPrefill, alloc_tagged,
};
use shiso_engine::ckpt::{CommitOpts, Frontier, PageId, ResumeInfo, SaveOutcome, source_of};
use shiso_engine::{
    CacheStats, CkptConfig, CkptOptions, EngineOptions, KvCache, KvCheck, KvFit, PersistRefusal,
    PoolCost, PumpReport, Reason,
};

use super::ckpt::{
    self, BlobLayout, CacheIdentityDesc, NemoChonkCacheOpts, PAGE_TOKENS, PageArena, PageLayout,
    SessionMediaKey, build_cache_tokens, cache_err, open_kv_cache,
};
use super::config::{BlockSpec, NemoChonkConfig};
use super::mtp::{
    DraftBlockDesc, DraftBlocksBatchDesc, DraftPcaWindowDesc, MtpSettleEntry, NemoChonkMtpDrafter,
};
use super::ops::{
    self, ARGMAX_STAGE1_BLOCKS, AbliterateProjectArgs, AbliterateProjectViews, ArgmaxArgs,
    BatchRowMeta, BatchSessMeta, Bf16P12DualViews, EmbedF32Args, EmbedWideArgs,
    EmbedWideBf16StreamsArgs, FP8_MQA_KV_ROW_BYTES, FastCaps, GDP_WY_MAX_MACRO_CHUNKS,
    GatedNormArgs, GdpB1Ctrl, GdpConvArgs, GdpConvB1Args, GdpConvB1BatchViews, GdpConvB1Views,
    GdpConvQkvBatchArgs, GdpConvQkvBatchViews, GdpConvQkvPrefillViews, GdpConvQkvSnapArgs,
    GdpConvQkvSnapViews, GdpPrefillPrepArgs, GdpPrefillPrepViews, GdpPrefillScanArgs,
    GdpPrefillScanBatchArgs, GdpPrefillScanBatchViews, GdpPrefillScanViews, GdpRecB1Args,
    GdpRecB1BatchViews, GdpRecB1Views, GdpRecBatchArgs, GdpRecBatchViews, GdpRecSnapArgs,
    GdpRecurrenceArgs, GdpRecurrenceViews, GdpWyArgs, GdpWyFusedConvViews, GdpWyViews,
    IDX_TOPK_MULTIBLOCK_MIN_SEQ, IdxDposArgs, IdxKCacheArgs, IdxQQuantArgs, IdxScoresArgs,
    IdxScoresBatchArgs, IdxTopkArgs, IdxTopkBatchArgs, IdxTopkMbViews, KvWriteBatchArgs,
    KvWriteDposArgs, LM_XPACK_STRIDE_U32, LinearArgs, LinearRelu2Args, LinearSplit2Args,
    LinearSplit4Args, LinearSplit6Args, LinearWideWriteArgs, LinearWideWriteViews,
    LmHeadQ4GreedyViews, LmScreenArgs, MOE_PREFILL_GROUP_ROWS, MOE_W1W2_K_SPLITS_MAX,
    MQA_SPLITK_SPLITS, MoeCombineBf16Args, MoeGroupedViews, MoePfPlanDesc, MoePfPlanViews,
    MoePlanArgs, MoePlanDedupViews, MoePlanPrefillArgs, MoeReduceSplitArgs, MoeRouteArgs,
    MoeSplitDecArgs, MoeW1Args, MoeW1CompactArgs, MoeW1CompactViews, MoeW1N768Views,
    MoeW1Qmma2x4Args, MoeW1Qmma2x4Views, MoeW1QmmaViews, MoeW1TcArgs, MoeW1TcViews,
    MoeW1W2FusedArgs, MoeW1W2FusedViews, MoeW2Args, MoeW2Lean128Views, MoeW2QmmaBn128Args,
    MoeW2QmmaBn128Views, MoeW2QmmaViews, MoeW2SparseArgs, MoeW2SparseViews, MoeW2TcArgs,
    MoeW2TcViews, MqaAttnArgs, MqaAttnBatchArgs, MqaAttnSplitkArgs, MqaKvWriteArgs,
    MqaSharedKvArgs, MqaSplitkViews, NormArgs, PV_TILES, PackPvReadbackArgs, PackVarTokensArgs,
    ParallelVerifyViews, PvArgs, PvLaneDesc, PvRowDesc, Q4_BATCH_MAX_ROWS, Split4Views,
    Split6Views, SuppressArgs, TARGET_Q4_SURVIVOR_CAP, V8_BATCH_MAX_ROWS,
    WideDeferRdBf16StreamsArgs, WideDeferRdBf16StreamsViews, WideReadArgs, WideReadBf16StreamsArgs,
    WideReadBf16StreamsViews, WideWrDeferredBf16StreamsArgs, WideWrDeferredBf16StreamsViews,
    WideWrDualRdArgs, WideWrDualRdViews, WideWrRdArgs, WideWriteViews,
};
use super::stream::LoadScratch;
use super::weights::{
    AbliterationSidecar, BlockWeights, ConsolidatedDir, FfnWeights, GdpWeights, MixerWeights,
    MoeFfnWeights, NemoChonkWeights, RuntimeAbliteration, SparseMqaWeights, WideConnWeights,
    load_runtime_abliteration, load_weights_with_scratch,
};

/// Storage format for wide-residual streams during a pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WideStreamMode {
    F32,
    Bf16Deferred,
}

/// Per-pass token window metadata passed through block helpers.
#[derive(Clone, Copy)]
struct PassWindow<'a> {
    rows: u32,
    pos0: u32,
    kv_cap: u32,
    caps: FastCaps,
    use_pos_dev: bool,
    graph_dsa_dpos: bool,
    use_gdp_b1: bool,
    gdp_b1_depth: u32,
    stream_mode: WideStreamMode,
    ablat: Option<&'a RuntimeAbliteration>,
}

/// Computes `(conv_total, layer_floats)` for Unified Anchored Deferred B1 GDP buffers.
const fn gdp_b1_layout(cfg: &NemoChonkConfig) -> (u32, u32) {
    let g = &cfg.gdp;
    let q_dim = g.n_qk_heads * g.qk_head_dim;
    let k_dim = q_dim * g.num_householder;
    let v_dim = g.n_v_heads * g.v_head_dim * g.num_householder;
    let conv_total = q_dim + k_dim + v_dim;
    let ssm_floats = g.n_v_heads
        + g.n_v_heads * g.num_householder * g.qk_head_dim
        + g.n_v_heads * g.num_householder * g.v_head_dim;
    (conv_total, conv_total + ssm_floats)
}

/// Fixed device control slot capacity for `Scratch::gdp_b1_ctrl` (never reallocates).
const GDP_B1_CTRL_CAP: u32 = 64;

/// Maximum context length graphed via `idx_scores_and_topk_dpos` (single-block radix top-k).
const GRAPH_DSA_DPOS_MAX_SEQ: u32 = 65_536;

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
    /// Speculative verification pass folding token packing, control-token suppression,
    /// 3-kernel FP64 Optimal Block Verification, and single-buffer readback packing inside
    /// the captured verify graph.
    VerifyBlockPv { use_block_verify: u32 },
}

/// Target prefill chunk width before tail absorption.
const PREFILL_CHUNK_TARGET: u32 = 16_384;

/// Tail absorption allowance so prompts slightly above a chunk multiple avoid a tiny trailing pass.
const PF_TAIL_ABSORB: u32 = 2_048;

/// Maximum token rows processed in one forward pass chunk (`PREFILL_CHUNK_TARGET + PF_TAIL_ABSORB`).
const MAX_PASS_ROWS: u32 = PREFILL_CHUNK_TARGET + PF_TAIL_ABSORB;

/// Periodic KV checkpoint admission stride during long prefills.
const PERIODIC_CKPT_ROWS: u32 = 4_096;

/// L2-resident cohort row budget for prefill QMMA MoE (`3584 + 96 = 3680` rows -> `14.82 MiB <= 16 MiB` L2 window).
const MOE_PF_COHORT_ROWS: u32 = 3_584;

/// Maximum number of MoE cohorts per pass chunk (`128 * 3584 = 458,752` slots).
const MOE_PF_MAX_COHORTS: u32 = 128;

/// Selects the next prefill chunk length from `remaining` tokens, absorbing tails <= `PF_TAIL_ABSORB`.
const fn choose_prefill_chunk(remaining: usize) -> usize {
    let target = PREFILL_CHUNK_TARGET as usize;
    let absorb = PF_TAIL_ABSORB as usize;
    if remaining <= target + absorb {
        remaining
    } else {
        target
    }
}

/// Initial per-session KV/indexer capacity before growing on demand up to `ctx`.
const INITIAL_KV_CAP: u32 = 8192;

/// Sub-chunk size for DSA indexer scoring at long contexts (>32K) so scratch stays <= 128 MiB at 1M context.
const IDX_SCORE_CHUNK_ROWS: u32 = 32;

/// Indexer score sub-chunk rows bounded by sequence length (`256` up to 32K, `32` beyond).
const fn idx_score_chunk_rows(seq_len_max: u32) -> u32 {
    if seq_len_max <= 32_768 {
        256
    } else {
        IDX_SCORE_CHUNK_ROWS
    }
}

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
}

/// Per-Sparse-MQA-block KV and indexer cache for one session.
#[derive(Debug)]
struct MqaSessionState {
    /// 528-byte FP8 KV rows (`U8 [kv_cap, 528]`).
    kv_cache: DeviceBuffer,
    /// 132-byte FP8 indexer K rows (`U8 [kv_cap, idx_head_dim + 4]`).
    idx_k_cache: DeviceBuffer,
}

/// Source of the frontier logits row copied during a prompt-end commit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsSource {
    None,
    SingleScratch,
    BatchScratch(usize),
}

/// Kind of prefix-cache boundary reached by a committed token span.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CommitBoundary {
    /// Ordinary decode step, settled verify step, or intermediate chunk.
    Step,
    /// Shared message hint or radix-tree branch point.
    Shared,
    /// End of a prompt carrying the frontier logits row.
    PromptEnd,
}

impl CommitBoundary {
    const fn earned(self) -> bool {
        !matches!(self, Self::Step)
    }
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
    /// Whether this session applies a loaded runtime directional-ablation edit.
    abliteration: bool,
    /// One entry per GDP block (`0..cfg.num_gdp_blocks`).
    gdp: Vec<GdpSessionState>,
    /// One entry per Sparse MQA block (`0..cfg.num_mqa_blocks`).
    mqa: Vec<MqaSessionState>,
    /// Raw token history committed into this session (`len == pos`).
    history: Vec<TokenId>,
    /// Domain-keyed cache path committed into `KvCache` (`len == pos`).
    cache_path: Vec<TokenId>,
    /// Live frontier in `KvCache` pinning this session's pages and node.
    frontier: Option<Frontier>,
    /// Token count whose MQA/MTP KV rows are already synced into `frontier`.
    synced_pos: u32,
    /// Position this session resumed from (`0` for a cold start).
    resumed_at: u32,
    /// Message-boundary hints supplied by the scheduler before prefill.
    hints: Vec<u32>,
    /// Scoring-only session (checkpoints only shared boundaries, never disk).
    scoring: bool,
    /// Whether this session has read media rows.
    media: bool,
    /// Validated content-keyed media path when `kv_set_media_key` was called.
    media_key: Option<SessionMediaKey>,
    /// Ping-pong Anchored Deferred B1 buffer for zero-copy GDP rollback across all 32 GDP layers.
    gdp_b1_buf: Option<DeviceBuffer>,
    /// Number of accepted speculative draft rows (`0..=draft_depth`) awaiting in-register replay.
    gdp_pending_tau: u32,
    /// Active ping-pong bank (`0` or `1`) holding `gdp_pending_tau` B1 records to replay.
    gdp_read_bank: u32,
}

impl SessionState {
    fn keyed_at(&self, q: u32) -> bool {
        match &self.media_key {
            None => !self.media,
            Some(mk) => !mk.splits(q),
        }
    }
}

/// Contiguous per-block GDP rollback snapshot buffers across `0..max_depth`.
#[derive(Debug)]
struct GdpBlockSnaps {
    q_conv: DeviceBuffer,
    k_conv: DeviceBuffer,
    v_conv: DeviceBuffer,
    state: DeviceBuffer,
    q_stride: u64,
    k_stride: u64,
    v_stride: u64,
    state_stride: u64,
}

impl GdpBlockSnaps {
    fn alloc_zeroed(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        max_depth: u32,
    ) -> CoreResult<Self> {
        let g = &cfg.gdp;
        let d = u64::from(max_depth);
        let lags = u64::from(g.conv_kernel_size.saturating_sub(1));
        let q_stride = lags * u64::from(g.n_qk_heads) * u64::from(g.qk_head_dim) * 4;
        let k_stride = q_stride * u64::from(g.num_householder);
        let v_stride = lags
            * u64::from(g.n_v_heads)
            * u64::from(g.v_head_dim)
            * u64::from(g.num_householder)
            * 4;
        let state_stride =
            u64::from(g.n_v_heads) * u64::from(g.v_head_dim) * u64::from(g.qk_head_dim) * 4;
        let tag = MemTag::RecurrentRollback;
        Ok(Self {
            q_conv: alloc_zeroed(backend, tag, d * q_stride)?,
            k_conv: alloc_zeroed(backend, tag, d * k_stride)?,
            v_conv: alloc_zeroed(backend, tag, d * v_stride)?,
            state: alloc_zeroed(backend, tag, d * state_stride)?,
            q_stride,
            k_stride,
            v_stride,
            state_stride,
        })
    }

    fn capture_slot(
        &self,
        backend: &dyn Backend,
        slot: usize,
        live: &GdpSessionState,
    ) -> CoreResult<()> {
        let s = slot as u64;
        backend.copy_d2d(
            self.q_conv.slice(s * self.q_stride, self.q_stride)?,
            live.q_conv.view(),
        )?;
        backend.copy_d2d(
            self.k_conv.slice(s * self.k_stride, self.k_stride)?,
            live.k_conv.view(),
        )?;
        backend.copy_d2d(
            self.v_conv.slice(s * self.v_stride, self.v_stride)?,
            live.v_conv.view(),
        )?;
        backend.copy_d2d(
            self.state.slice(s * self.state_stride, self.state_stride)?,
            live.state.view(),
        )
    }

    fn restore_slot(
        &self,
        backend: &dyn Backend,
        slot: usize,
        live: &GdpSessionState,
    ) -> CoreResult<()> {
        let s = slot as u64;
        backend.copy_d2d(
            live.q_conv.view(),
            self.q_conv.slice(s * self.q_stride, self.q_stride)?,
        )?;
        backend.copy_d2d(
            live.k_conv.view(),
            self.k_conv.slice(s * self.k_stride, self.k_stride)?,
        )?;
        backend.copy_d2d(
            live.v_conv.view(),
            self.v_conv.slice(s * self.v_stride, self.v_stride)?,
        )?;
        backend.copy_d2d(
            live.state.view(),
            self.state.slice(s * self.state_stride, self.state_stride)?,
        )
    }
}

/// Output mode for [`NemoChonkModel::forward_blocks_batched`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchedForwardMode {
    /// Cross-session `decode_batch`: writes `[C, vocab]` logits + picks into `batch_*`.
    DecodeLogits,
    /// Cross-session speculative verification using exact Q4 Cauchy-Schwarz greedy screening.
    VerifyGreedyQ4,
    /// Cross-session speculative verification computing full `[total_rows, vocab]` logits.
    VerifyLogits { mask_suppressed: bool },
    /// Cross-session speculative verification folding token packing, control-token
    /// suppression, 3-kernel FP64 Optimal Block Verification, and readback packing inside
    /// the captured verify graph.
    VerifyBlockPv { use_block_verify: u32 },
    /// Cross-session batched prefill chunk; computes `final_hidden_all` when MTP is
    /// active or when `capture_last_hidden` is true so finishing sessions can gather
    /// their last hidden row into `batch_final_hidden`.
    Prefill { capture_last_hidden: bool },
}

/// Per-pass batch metadata forwarded through [`run_block_batched`].
#[derive(Clone, Copy)]
struct BatchedPassCtx<'a> {
    n_sessions: u32,
    total_rows: u32,
    max_seq_len: u32,
    save_snaps: bool,
    snap_depth: u32,
    use_gdp_b1: bool,
    gdp_b1_depth: u32,
    caps: FastCaps,
    sessions: &'a [SessionId],
    row_meta_host: &'a [BatchRowMeta],
    ablat: Option<&'a RuntimeAbliteration>,
    ablat_masked: bool,
}

/// Per-row GDP rollback snapshots captured during a speculative verify pass.
///
/// For a verify block of `1 + k` tokens across `C` sessions, each GDP block stores
/// a contiguous `[batch_cap * depth, ...]` snapshot array so fused conv1d/recurrence
/// kernels write post-row `0..k-1` snapshots inline for session `s` at slot
/// `s * depth + t` with zero extra host copies.
#[derive(Debug)]
struct GdpVerifySnapshots {
    batch_cap: u32,
    depth: u32,
    blocks: Vec<GdpBlockSnaps>,
}

impl GdpVerifySnapshots {
    fn alloc(
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        max_depth: u32,
    ) -> CoreResult<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_gdp_blocks);
        for _ in 0..cfg.num_gdp_blocks {
            blocks.push(GdpBlockSnaps::alloc_zeroed(backend, cfg, max_depth)?);
        }
        Ok(Self {
            batch_cap: 1,
            depth: max_depth,
            blocks,
        })
    }

    fn ensure_batch(
        &mut self,
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        n_sessions: u32,
    ) -> CoreResult<bool> {
        if n_sessions <= self.batch_cap {
            return Ok(false);
        }
        let new_cap = n_sessions.next_power_of_two();
        let total_slots = new_cap * self.depth;
        let mut blocks = Vec::with_capacity(cfg.num_gdp_blocks);
        for _ in 0..cfg.num_gdp_blocks {
            blocks.push(GdpBlockSnaps::alloc_zeroed(backend, cfg, total_slots)?);
        }
        self.batch_cap = new_cap;
        self.blocks = blocks;
        Ok(true)
    }
}

/// Pending two-phase verification state awaiting [`Speculating::settle_block`].
#[derive(Debug)]
struct PendingVerify {
    session: SessionId,
    pos0: u32,
    first: TokenId,
    drafts: Vec<TokenId>,
}

/// One session's entry in a pending batched two-phase verification.
#[derive(Debug)]
struct PendingVerifyBatchEntry {
    session: SessionId,
    pos0: u32,
    row_start: u32,
    first: TokenId,
    drafts: Vec<TokenId>,
    drafted_steps: u32,
}

/// Pending batched two-phase verification state awaiting [`Speculating::settle_blocks`].
#[derive(Debug)]
struct PendingVerifyBatch {
    entries: Vec<PendingVerifyBatchEntry>,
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
    /// Reusable FP8 E4M3 activation buffer for Track B cuBLASLt MXFP8 prefill (`U8 [cap_rows * max_in_dim]`).
    x_fp8: DeviceBuffer,
    /// Reusable `128x4` swizzled UE8M0 activation scales for Track B cuBLASLt MXFP8 prefill.
    x_scale_lt: DeviceBuffer,
    /// Reusable BF16 output buffer for Track B cuBLASLt MXFP8 prefill (`BF16 [cap_rows * max_out_dim]`).
    y_bf16: DeviceBuffer,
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
    gdp_gram: DeviceBuffer,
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
    /// Persistent-Q FP8 TC DSA prefill candidate / dense-score arena (`48 MiB`).
    dsa_pf_cand: Option<DeviceBuffer>,
    /// Persistent-Q FP8 TC DSA prefill tie-key arena (`4 MiB`).
    dsa_pf_eq_keys: Option<DeviceBuffer>,
    /// Packed metadata (`tau`, `gt_cnt`, `eq_cnt`, `repair_ids`, `repair_cnt`; `8,448 B`).
    dsa_pf_meta: Option<DeviceBuffer>,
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
    moe_act_mask: DeviceBuffer,
    // Phase 2 L2-cohorted QMMA MoE v2 prefill scratch
    moe_pf_hist: DeviceBuffer,
    moe_pf_cur: DeviceBuffer,
    moe_pf_counts: DeviceBuffer,
    moe_pf_slot_to_pos: DeviceBuffer,
    moe_pf_tiles: DeviceBuffer,
    moe_pf_cohort_start: DeviceBuffer,
    moe_pf_cohort_cnt: DeviceBuffer,
    moe_pf_tile_mask: DeviceBuffer,
    moe_pf_act: DeviceBuffer,
    // Phase 4 split MoE decode scratch (rows <= 32, top_k <= 8 -> max 256 slots)
    moe_dec_meta: DeviceBuffer,
    moe_dec_inter: DeviceBuffer,
    moe_dec_mask: DeviceBuffer,
    // Device position + dummy mask + 2-stage argmax + Q4 LM head screening scratch
    pos_dev: DeviceBuffer,
    dummy_mask: DeviceBuffer,
    argmax_cap: u32,
    argmax_part_val: DeviceBuffer,
    argmax_part_idx: DeviceBuffer,
    lm_screen_cap: u32,
    lm_norm_x: DeviceBuffer,
    lm_best_lb_ord: DeviceBuffer,
    lm_best_approx_pair: DeviceBuffer,
    lm_ub: DeviceBuffer,
    lm_survivors: DeviceBuffer,
    lm_surv_count: DeviceBuffer,
    // Final readout + logits + greedy picks
    final_hidden_all: DeviceBuffer,
    logits: DeviceBuffer,
    picks: DeviceBuffer,
    /// Speculative verify multi-row logits (`[verify_cap, vocab]`) and picks.
    verify_cap: u32,
    verify_logits: Option<DeviceBuffer>,
    verify_picks: Option<DeviceBuffer>,
    /// Multi-session `decode_batch` / `prefill_last_many` staging (`batch_cap` rows).
    batch_cap: u32,
    batch_final_hidden: DeviceBuffer,
    batch_logits: DeviceBuffer,
    batch_picks: DeviceBuffer,
    /// Lazily grown cross-session pointer & metadata tables.
    batch_sess_cap: u32,
    batch_row_cap: u32,
    batch_ptrs: Option<DeviceBuffer>,
    batch_b1_ptrs: Option<DeviceBuffer>,
    batch_sess_meta: Option<DeviceBuffer>,
    batch_row_meta: Option<DeviceBuffer>,
    /// Fixed device-resident Anchored Deferred B1 control structs (`[GDP_B1_CTRL_CAP]`).
    gdp_b1_ctrl: DeviceBuffer,
    /// Optional per-row abliteration mask (`U8 [batch_row_cap]`) for mixed batches.
    ablat_row_mask: Option<DeviceBuffer>,
    /// Lazily allocated scratch for 3-kernel FP64 Optimal Block Verification.
    pv: Option<ParallelVerifyScratch>,
    /// Chunk-16 TF32 WY GDP prefill workspace (allocated when `cap_rows >= 32`).
    gdp_wy: Option<GdpWyScratch>,
}

#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "device buffer names match the chunked WY equations"
)]
struct GdpWyScratch {
    d_w: DeviceBuffer,
    d_k_end_t: DeviceBuffer,
    d_u_bar_t: DeviceBuffer,
    d_q_dec: DeviceBuffer,
    d_m_attn: DeviceBuffer,
    d_g_end: DeviceBuffer,
}

impl GdpWyScratch {
    fn alloc(backend: &Arc<dyn Backend>, cap_rows: u32) -> CoreResult<Self> {
        let act = MemTag::Activations;
        let nc = u64::from(cap_rows.div_ceil(16).min(GDP_WY_MAX_MACRO_CHUNKS));
        let chunks = 24u64 * nc;
        Ok(Self {
            d_w: alloc_tagged(backend, act, chunks * 48 * 128 * 4)?,
            d_k_end_t: alloc_tagged(backend, act, chunks * 128 * 48 * 4)?,
            d_u_bar_t: alloc_tagged(backend, act, chunks * 64 * 48 * 4)?,
            d_q_dec: alloc_tagged(backend, act, chunks * 16 * 128 * 4)?,
            d_m_attn: alloc_tagged(backend, act, chunks * 16 * 48 * 4)?,
            d_g_end: alloc_tagged(backend, act, chunks * 4)?,
        })
    }
}

#[derive(Debug)]
struct ParallelVerifyScratch {
    cap_rows: u32,
    cap_lanes: u32,
    row_descs: DeviceBuffer,
    lane_descs: DeviceBuffer,
    tile_max: DeviceBuffer,
    tile_argmax: DeviceBuffer,
    tile_z_in: DeviceBuffer,
    tile_z_out: DeviceBuffer,
    tile_best_key: DeviceBuffer,
    tile_best_id: DeviceBuffer,
    out_accepted: DeviceBuffer,
    out_next_tok: DeviceBuffer,
    packed_readback: DeviceBuffer,
}

impl ParallelVerifyScratch {
    fn alloc(backend: &Arc<dyn Backend>, cap_rows: u32, cap_lanes: u32) -> CoreResult<Self> {
        let act = MemTag::Activations;
        let r = u64::from(cap_rows.max(32));
        let l = u64::from(cap_lanes.max(8));
        let tiles = u64::from(PV_TILES);
        Ok(Self {
            cap_rows: cap_rows.max(32),
            cap_lanes: cap_lanes.max(8),
            row_descs: alloc_tagged(backend, act, r * (size_of::<PvRowDesc>() as u64))?,
            lane_descs: alloc_tagged(backend, act, l * (size_of::<PvLaneDesc>() as u64))?,
            tile_max: alloc_tagged(backend, act, r * tiles * 4)?,
            tile_argmax: alloc_tagged(backend, act, r * tiles * 4)?,
            tile_z_in: alloc_tagged(backend, act, r * tiles * 8)?,
            tile_z_out: alloc_tagged(backend, act, r * tiles * 8)?,
            tile_best_key: alloc_tagged(backend, act, r * tiles * 8)?,
            tile_best_id: alloc_tagged(backend, act, r * tiles * 4)?,
            out_accepted: alloc_tagged(backend, act, l * 4)?,
            out_next_tok: alloc_tagged(backend, act, l * 4)?,
            packed_readback: alloc_tagged(backend, act, (2 * l + r) * 4)?,
        })
    }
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
        let max_out_dim = max_in_dim
            .max(gdp_k_dim)
            .max(gdp_q_dim + gdp_k_dim + gdp_v_dim + gdp_v_out);
        let sf_rows_cap = r.div_ceil(128) * 128;
        let total_pairs = r * top_k;
        let max_items = total_pairs.min(ne + total_pairs / 8).max(1);
        let mask_words = expert_h.div_ceil(32);
        let moe_act_pairs_cap = total_pairs.min(4096 * top_k);
        let pf_inter_rows_cap = u64::from(MOE_PF_COHORT_ROWS + 96);
        let pf_act_fp8_bytes = pf_inter_rows_cap * expert_h;
        let pf_act_scale_off = pf_act_fp8_bytes.next_multiple_of(256);
        let pf_act_total_bytes = (pf_act_scale_off
            + expert_h.div_ceil(128) * pf_inter_rows_cap * 4)
            .next_multiple_of(256)
            .max(256);
        let max_pf_tiles = (total_pairs / 64 + ne + 64).max(512);
        let vocab = u64::from(cfg.vocab_size);
        let splitk_rows = r.min(32);
        let splits = u64::from(MQA_SPLITK_SPLITS);

        let act = MemTag::Activations;
        let idx_tag = MemTag::IndexerScratch;
        let moe_tag = MemTag::MoeScratch;
        let dummy_mask = alloc_zeroed(backend, act, 4)?;

        Ok(Self {
            cap_rows,
            tokens: alloc_tagged(backend, act, r * 4)?,
            embeds_f32: alloc_tagged(backend, act, r * d * f32b)?,
            streams: alloc_tagged(backend, act, r * s * d * f32b)?,
            x_bf16: alloc_tagged(backend, act, r * max_in_dim * 2)?,
            x_fp8: alloc_tagged(backend, act, r * max_in_dim)?,
            x_scale_lt: alloc_tagged(backend, act, sf_rows_cap * max_in_dim.div_ceil(32))?,
            y_bf16: alloc_tagged(backend, act, r * max_out_dim * 2)?,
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
            gdp_gram: alloc_tagged(backend, act, r * gdp_nh * 16 * f32b)?,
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
            dsa_pf_cand: None,
            dsa_pf_eq_keys: None,
            dsa_pf_meta: None,
            ffn_hidden: alloc_tagged(backend, act, r * ffn_max_h * f32b)?,
            ffn_out: alloc_tagged(backend, act, r * d * f32b)?,
            router_logits: alloc_tagged(backend, moe_tag, r * ne * f32b)?,
            topk_ids: alloc_tagged(backend, moe_tag, total_pairs * 4)?,
            topk_weights: alloc_tagged(backend, moe_tag, total_pairs * f32b)?,
            moe_latent_in: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_act: alloc_tagged(backend, moe_tag, moe_act_pairs_cap * expert_h * f32b)?,
            moe_w2_slots: alloc_tagged(
                backend,
                moe_tag,
                (total_pairs * latent_d * 2)
                    .max(4096u64.min(r) * top_k * latent_d * f32b)
                    .max(32 * top_k * u64::from(MOE_W1W2_K_SPLITS_MAX) * latent_d * f32b),
            )?,
            moe_latent_out: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_latent_normed: alloc_tagged(backend, moe_tag, r * latent_d * f32b)?,
            moe_routed_out: alloc_tagged(backend, moe_tag, r * d * f32b)?,
            moe_sorted_pairs: alloc_tagged(backend, moe_tag, total_pairs * 4)?,
            moe_work_items: alloc_tagged(backend, moe_tag, max_items * 16)?,
            moe_num_items: alloc_tagged(backend, moe_tag, 4)?,
            moe_act_mask: alloc_tagged(backend, moe_tag, total_pairs * mask_words * 4)?,
            moe_pf_hist: alloc_zeroed(backend, moe_tag, ne.max(512) * 4)?,
            moe_pf_cur: alloc_tagged(backend, moe_tag, ne.max(512) * 4)?,
            moe_pf_counts: alloc_tagged(backend, moe_tag, 16)?,
            moe_pf_slot_to_pos: alloc_tagged(backend, moe_tag, total_pairs * 4)?,
            moe_pf_tiles: alloc_tagged(backend, moe_tag, max_pf_tiles * 16)?,
            moe_pf_cohort_start: alloc_tagged(backend, moe_tag, u64::from(MOE_PF_MAX_COHORTS) * 4)?,
            moe_pf_cohort_cnt: alloc_tagged(backend, moe_tag, u64::from(MOE_PF_MAX_COHORTS) * 4)?,
            moe_pf_tile_mask: alloc_tagged(
                backend,
                moe_tag,
                max_pf_tiles * expert_h.div_ceil(32).max(1) * 4,
            )?,
            moe_pf_act: alloc_tagged(backend, moe_tag, pf_act_total_bytes)?,
            moe_dec_meta: alloc_tagged(backend, moe_tag, 8704)?,
            moe_dec_inter: alloc_tagged(backend, moe_tag, 256 * expert_h * 2)?,
            moe_dec_mask: alloc_tagged(backend, moe_tag, 256 * expert_h.div_ceil(8).max(4))?,
            pos_dev: alloc_tagged(backend, act, 4)?,
            dummy_mask,
            argmax_cap: 4,
            argmax_part_val: alloc_tagged(backend, act, 4 * u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            argmax_part_idx: alloc_tagged(backend, act, 4 * u64::from(ARGMAX_STAGE1_BLOCKS) * 4)?,
            lm_screen_cap: 4,
            lm_norm_x: alloc_tagged(backend, act, 4 * u64::from(LM_XPACK_STRIDE_U32) * 4)?,
            lm_best_lb_ord: alloc_tagged(backend, act, 4 * 4)?,
            lm_best_approx_pair: alloc_tagged(backend, act, 4 * 8)?,
            lm_ub: alloc_tagged(backend, act, 4 * vocab * 4)?,
            lm_survivors: alloc_tagged(backend, act, 4 * u64::from(TARGET_Q4_SURVIVOR_CAP) * 4)?,
            lm_surv_count: alloc_tagged(backend, act, 4 * 4)?,
            final_hidden_all: alloc_tagged(backend, act, r * d * f32b)?,
            logits: alloc_tagged(backend, act, vocab * f32b)?,
            picks: alloc_tagged(backend, act, 4)?,
            verify_cap: 0,
            verify_logits: None,
            verify_picks: None,
            batch_cap: 1,
            batch_final_hidden: alloc_tagged(backend, act, d * f32b)?,
            batch_logits: alloc_tagged(backend, act, vocab * f32b)?,
            batch_picks: alloc_tagged(backend, act, 4)?,
            batch_sess_cap: 0,
            batch_row_cap: 0,
            batch_ptrs: None,
            batch_b1_ptrs: None,
            batch_sess_meta: None,
            batch_row_meta: None,
            gdp_b1_ctrl: alloc_zeroed(
                backend,
                act,
                u64::from(GDP_B1_CTRL_CAP) * (size_of::<GdpB1Ctrl>() as u64),
            )?,
            ablat_row_mask: None,
            pv: None,
            gdp_wy: if cap_rows >= 32
                && g.n_v_heads == 24
                && g.qk_head_dim == 128
                && g.v_head_dim == 64
                && g.num_householder == 3
            {
                Some(GdpWyScratch::alloc(backend, cap_rows)?)
            } else {
                None
            },
        })
    }

    fn ensure_pv_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        rows: u32,
        lanes: u32,
    ) -> CoreResult<bool> {
        if self
            .pv
            .as_ref()
            .is_none_or(|s| s.cap_rows < rows || s.cap_lanes < lanes)
        {
            let cr = rows.next_power_of_two().max(32);
            let cl = lanes.next_power_of_two().max(8);
            self.pv = Some(ParallelVerifyScratch::alloc(backend, cr, cl)?);
            return Ok(true);
        }
        Ok(false)
    }

    fn ensure_argmax_cap(&mut self, backend: &Arc<dyn Backend>, rows: u32) -> CoreResult<bool> {
        if rows <= self.argmax_cap {
            return Ok(false);
        }
        let cap = rows.next_power_of_two();
        let act = MemTag::Activations;
        self.argmax_part_val = alloc_tagged(
            backend,
            act,
            u64::from(cap) * u64::from(ARGMAX_STAGE1_BLOCKS) * 4,
        )?;
        self.argmax_part_idx = alloc_tagged(
            backend,
            act,
            u64::from(cap) * u64::from(ARGMAX_STAGE1_BLOCKS) * 4,
        )?;
        self.argmax_cap = cap;
        Ok(true)
    }

    fn ensure_lm_screen_cap(
        &mut self,
        backend: &Arc<dyn Backend>,
        vocab: u32,
        rows: u32,
    ) -> CoreResult<bool> {
        let want = rows.min(Q4_BATCH_MAX_ROWS);
        let grew_argmax = self.ensure_argmax_cap(backend, want)?;
        if want <= self.lm_screen_cap {
            return Ok(grew_argmax);
        }
        let cap = want.next_power_of_two().min(Q4_BATCH_MAX_ROWS);
        let act = MemTag::Activations;
        self.lm_norm_x = alloc_tagged(
            backend,
            act,
            u64::from(cap) * u64::from(LM_XPACK_STRIDE_U32) * 4,
        )?;
        self.lm_best_lb_ord = alloc_tagged(backend, act, u64::from(cap) * 4)?;
        self.lm_best_approx_pair = alloc_tagged(backend, act, u64::from(cap) * 8)?;
        self.lm_ub = alloc_tagged(backend, act, u64::from(cap) * u64::from(vocab) * 4)?;
        self.lm_survivors = alloc_tagged(
            backend,
            act,
            u64::from(cap) * u64::from(TARGET_Q4_SURVIVOR_CAP) * 4,
        )?;
        self.lm_surv_count = alloc_tagged(backend, act, u64::from(cap) * 4)?;
        self.lm_screen_cap = cap;
        Ok(true)
    }

    fn ensure_moe_w2_slots(
        &mut self,
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        rows: u32,
        k_splits: u32,
    ) -> CoreResult<bool> {
        let Some(moe) = &cfg.moe else {
            return Ok(false);
        };
        let need = u64::from(rows)
            * u64::from(moe.num_experts_per_tok)
            * u64::from(k_splits.max(1))
            * u64::from(moe.expert_latent_dim)
            * 4;
        if self.moe_w2_slots.len() >= need {
            return Ok(false);
        }
        self.moe_w2_slots = alloc_tagged(backend, MemTag::MoeScratch, need)?;
        Ok(true)
    }

    fn ensure_batch_meta(
        &mut self,
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        n_sessions: u32,
        total_rows: u32,
    ) -> CoreResult<bool> {
        let act = MemTag::Activations;
        let mut grew = false;
        if n_sessions > self.batch_sess_cap {
            let cap = n_sessions.next_power_of_two().max(4);
            let ptr_slots = (cfg.num_gdp_blocks * 4 + cfg.num_mqa_blocks * 2) as u64;
            self.batch_ptrs = Some(alloc_tagged(
                backend,
                act,
                (ptr_slots * u64::from(cap) * shiso_core::DEVICE_POINTER_BYTES).max(8),
            )?);
            self.batch_b1_ptrs = Some(alloc_tagged(
                backend,
                act,
                (u64::from(cap) * shiso_core::DEVICE_POINTER_BYTES).max(8),
            )?);
            self.batch_sess_meta = Some(alloc_tagged(
                backend,
                act,
                u64::from(cap) * (size_of::<BatchSessMeta>() as u64),
            )?);
            self.batch_sess_cap = cap;
            grew = true;
        }
        if total_rows > self.batch_row_cap {
            let cap = total_rows.next_power_of_two().max(16);
            self.batch_row_meta = Some(alloc_tagged(
                backend,
                act,
                u64::from(cap) * (size_of::<BatchRowMeta>() as u64),
            )?);
            self.batch_row_cap = cap;
            grew = true;
        }
        Ok(grew)
    }

    fn ensure_ablat_mask(&mut self, backend: &Arc<dyn Backend>, rows: u32) -> CoreResult<()> {
        let need = u64::from(rows).max(4);
        if self.ablat_row_mask.as_ref().is_none_or(|b| b.len() < need) {
            self.ablat_row_mask = Some(alloc_tagged(
                backend,
                MemTag::Activations,
                need.next_power_of_two(),
            )?);
        }
        Ok(())
    }

    fn ensure_idx_scores(&mut self, backend: &Arc<dyn Backend>, bytes: u64) -> CoreResult<bool> {
        let need = bytes.max(4);
        if self.idx_scores.as_ref().is_none_or(|b| b.len() < need) {
            self.idx_scores = Some(alloc_tagged(backend, MemTag::IndexerScratch, need)?);
            return Ok(true);
        }
        Ok(false)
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

    fn ensure_dsa_pf_arena(&mut self, backend: &Arc<dyn Backend>) -> CoreResult<()> {
        let cand_bytes = u64::from(ops::DSA_PF_MACRO_ROWS) * u64::from(ops::DSA_PF_CAND_CAP) * 8;
        let eq_bytes = u64::from(ops::DSA_PF_MACRO_ROWS) * 2048 * 4;
        let meta_bytes = 8448u64;
        if self.dsa_pf_cand.is_none() {
            self.dsa_pf_cand = Some(alloc_tagged(backend, MemTag::IndexerScratch, cand_bytes)?);
        }
        if self.dsa_pf_eq_keys.is_none() {
            self.dsa_pf_eq_keys = Some(alloc_tagged(backend, MemTag::IndexerScratch, eq_bytes)?);
        }
        if self.dsa_pf_meta.is_none() {
            self.dsa_pf_meta = Some(alloc_tagged(backend, MemTag::IndexerScratch, meta_bytes)?);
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
        dim: u32,
        vocab: u32,
        n: u32,
    ) -> CoreResult<()> {
        if n > self.batch_cap {
            let new_cap = n.next_power_of_two();
            self.batch_final_hidden = alloc_tagged(
                backend,
                MemTag::Activations,
                u64::from(new_cap) * u64::from(dim) * 4,
            )?;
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

/// Residency, cache and projection choices at model load.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Routed expert storage.
    pub residency: super::Residency,
    /// Prefix cache sizing.
    pub cache: NemoChonkCacheOpts,
    /// Decode matrix representation.
    pub packing: ops::DecodePacking,
    /// Optional share of device memory to fit the prefix cache pool to once
    /// weights and scratch are resident; overrides [`NemoChonkCacheOpts::pool_pages`].
    pub kv_fit: Option<KvFit>,
    /// Optional memory check for an explicit [`NemoChonkCacheOpts::pool_pages`]
    /// count when [`LoadOptions::kv_fit`] is `None`.
    pub kv_check: Option<KvCheck>,
}

/// Computes the per-page, per-session and fixed checkpoint byte costs used to
/// size or check the prefix-cache pool against device memory.
fn pool_cost(
    page_layout: PageLayout,
    blob_layout: BlobLayout,
    context_capacity: u32,
    ckpt_slots: u32,
) -> PoolCost {
    let initial_kv_cap = u64::from(context_capacity.clamp(1, INITIAL_KV_CAP));
    let row_bytes = page_layout.page_bytes / u64::from(PAGE_TOKENS);
    PoolCost {
        page_bytes: page_layout.page_bytes,
        session_bytes: blob_layout
            .ckpt_bytes
            .saturating_add(initial_kv_cap.saturating_mul(row_bytes)),
        fixed_bytes: u64::from(ckpt_slots).saturating_mul(blob_layout.ckpt_bytes),
    }
}

/// Loaded NemoChonk model executing on a [`Backend`].
#[derive(Debug)]
pub struct NemoChonkModel {
    backend: Arc<dyn Backend>,
    caps: FastCaps,
    has_streaming_bank: bool,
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
    /// Pending batched two-phase verify blocks awaiting `settle_blocks`.
    pending_verify_batch: Option<PendingVerifyBatch>,
    /// Suppressed control token IDs uploaded to device (`(buffer, count)`).
    suppressed: Option<(DeviceBuffer, u32)>,
    /// Bitset view of suppressed control tokens (`U32 [vocab.div_ceil(32)]`) for screened LM heads.
    suppressed_mask: Option<DeviceBuffer>,
    /// Optional runtime directional-ablation edit loaded via `--abliteration-edit`.
    runtime_abliteration: Option<RuntimeAbliteration>,
    /// Prefix/checkpoint KV cache (in-memory tree + optional disk tier).
    cache: Arc<KvCache>,
    /// Lazily allocated device page pool shared with `cache`'s [`Backing`].
    page_arena: Arc<PageArena>,
    /// Deterministic byte offsets inside one cache page.
    page_layout: PageLayout,
    /// Deterministic byte offsets inside one checkpoint state blob.
    blob_layout: BlobLayout,
    /// Configuration identity words and numerics string for `KvCache` disk keys.
    cache_identity: CacheIdentityDesc,
    /// Pool page and checkpoint slot sizing.
    cache_opts: NemoChonkCacheOpts,
    /// Active disk checkpoint tier options once `kv_enable` succeeds.
    ckpt_options: Option<CkptOptions>,
    /// Monotonic origin for `KvCache` utility decay timestamps.
    clock_origin: Instant,
    /// Reusable host staging buffer for GDP + MTP checkpoint blobs.
    staging_ckpt: Vec<u8>,
    /// Reusable host staging buffer for prompt-end frontier logits rows.
    staging_logits: Vec<u8>,
    /// Optional env-gated (`SHISO_NC_STEP_PROF=1|2`) per-phase step profiler.
    step_prof: StepProf,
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
        Self::load_with_cache_opts(
            backend,
            dir,
            config,
            ctx,
            spec_k,
            policy,
            NemoChonkCacheOpts::default(),
        )
    }

    /// Loads the decoder and optional drafter with explicit routed expert
    /// residency and prefix-cache sizing.
    ///
    /// # Errors
    /// Returns an error for invalid configuration, shard ranges, cache
    /// geometry, or device allocations.
    pub fn load_with_cache_opts(
        backend: Arc<dyn Backend>,
        dir: &Path,
        config: NemoChonkConfig,
        ctx: u32,
        spec_k: u32,
        policy: super::Residency,
        cache_opts: NemoChonkCacheOpts,
    ) -> CoreResult<Self> {
        Self::load_configured(
            backend,
            dir,
            config,
            ctx,
            spec_k,
            LoadOptions {
                residency: policy,
                cache: cache_opts,
                packing: ops::DecodePacking::Lossless,
                kv_fit: None,
                kv_check: None,
            },
        )
    }

    /// Loads with explicit cache, residency and decode projection choices.
    ///
    /// # Errors
    /// Returns configuration, checkpoint, allocation or backend errors.
    pub fn load_configured(
        backend: Arc<dyn Backend>,
        dir: &Path,
        config: NemoChonkConfig,
        ctx: u32,
        spec_k: u32,
        options: LoadOptions,
    ) -> CoreResult<Self> {
        let LoadOptions {
            residency: policy,
            cache: mut cache_opts,
            packing,
            kv_fit,
            kv_check,
        } = options;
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
        if let Some(sidecar) = st_dir.abliteration_sidecar() {
            sidecar.validate_for_config(&config)?;
            tracing::info!(
                blocks = sidecar.blocks,
                block_range = format_args!("{}..={}", sidecar.min_block, sidecar.max_block),
                dim = sidecar.dim,
                rank = sidecar.rank,
                tensors = sidecar.tensor_count,
                "validated abliteration_edit.safetensors provenance sidecar; edit is already baked into consolidated shards and is not re-applied"
            );
        }
        let checkpoint_fingerprint = st_dir.checkpoint_fingerprint(&config);
        st_dir.configure(&backend, &config, spec_k > 0, policy)?;
        let mut load_scratch = LoadScratch::default();
        let mut weights = load_weights_with_scratch(&backend, &st_dir, &config, &mut load_scratch)?;
        let (mut mtp, gdp_snaps) = if spec_k > 0 {
            let drafter = NemoChonkMtpDrafter::load_with_scratch(
                Arc::clone(&backend),
                &st_dir,
                &config,
                &mut load_scratch,
            )?;
            let snaps = GdpVerifySnapshots::alloc(&backend, &config, spec_k)?;
            (Some(drafter), Some(snaps))
        } else {
            (None, None)
        };
        drop(load_scratch);
        backend.finish_imports();

        let mut caps = FastCaps::probe(backend.as_ref());
        if caps.moe_prefill_qmma || caps.moe_prefill_qmma_v2 || caps.mqa_prefill_tc_v2 {
            let sm_arch = ops::query_device_arch(&backend);
            caps.moe_prefill_qmma &= sm_arch >= 1200;
            caps.moe_prefill_qmma_v2 &= sm_arch >= 1200;
            caps.mqa_prefill_tc_v2 &= sm_arch >= 890;
            tracing::info!(
                sm_arch,
                prefill_mx8 = caps.prefill_mx8 && ops::dense_prefill_mx8_enabled(),
                gdp_wy = caps.gdp_wy_prefill && ops::gdp_wy_enabled(),
                gdp_wy_fused = caps.gdp_wy_fused_conv && ops::gdp_wy_enabled(),
                ffn_relu2_mx8 = caps.ffn_relu2_mx8 && ops::dense_prefill_mx8_enabled(),
                moe_qmma = caps.moe_prefill_qmma && ops::moe_prefill_qmma_enabled(),
                moe_qmma_v2 = caps.moe_prefill_qmma_v2 && ops::moe_prefill_qmma_enabled(),
                wide_defer_bf16 = caps.wide_prefill_bf16 && ops::wide_defer_prefill_enabled(),
                l2_persist_mib = backend.l2_persist_limit_bytes() >> 20,
                mqa_dense_bq3 = caps.mqa_dense_bq3,
                mqa_tc_v2 = caps.mqa_prefill_tc_v2,
                mqa_tc_splitk = caps.mqa_tc_splitk,
                "probed Blackwell fast prefill and decode capabilities"
            );
        }
        let has_streaming_bank = weights
            .blocks
            .iter()
            .any(|b| matches!(&b.ffn, FfnWeights::Moe { weights: m, .. } if m.bank.is_streaming()));
        let compact_moe = weights
            .blocks
            .iter()
            .any(|b| matches!(&b.ffn, FfnWeights::Moe { weights: m, .. } if m.bank.compacted().is_some()));
        if !has_streaming_bank
            || matches!(
                packing,
                ops::DecodePacking::Int8 | ops::DecodePacking::Mxfp8
            )
        {
            weights.pack_decode_with_dir(&backend, &st_dir, &config, packing)?;
            if let Some(drafter) = &mut mtp {
                drafter.pack_decode_mxfp8(&st_dir, packing)?;
            }
        }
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
        let (num_mtp, mtp_kv_row, mtp_idx_row, mtp_fp8_kv) =
            mtp.as_ref().map_or((0usize, 0u64, 0u64, false), |m| {
                (
                    m.n_layers(),
                    m.kv_row_bytes(),
                    m.idx_row_bytes(),
                    m.fp8_kv(),
                )
            });
        let page_layout = PageLayout::for_model(&config, num_mtp, mtp_kv_row, mtp_idx_row);
        let blob_layout = BlobLayout::for_model(&config, mtp.is_some());
        let cache_identity = CacheIdentityDesc {
            ctx: context_capacity,
            max_pass_rows: MAX_PASS_ROWS,
            spec_k,
            mtp_fp8_kv,
            compact_moe,
            caps,
            checkpoint_fingerprint,
            int8_decode: packing == ops::DecodePacking::Int8,
            mxfp8_decode: weights.mx8_head.is_some(),
            backend_numerics: backend.numerics_id(),
        };
        let scratch = Scratch::alloc_for(&backend, &config, 16)?;
        // Fit or check the KV pool after weights and scratch are resident so
        // `gpu_memory_utilization` sizes the pool from what is actually left.
        let mut engine_opts = EngineOptions::new();
        engine_opts.ctx = context_capacity;
        engine_opts.kv_pool_pages = cache_opts.pool_pages;
        engine_opts.kv_ckpt_slots = cache_opts.ckpt_slots;
        engine_opts.kv_fit = kv_fit;
        engine_opts.kv_check = kv_check;
        engine_opts.fit_pool(
            backend.as_ref(),
            pool_cost(
                page_layout,
                blob_layout,
                context_capacity,
                cache_opts.ckpt_slots,
            ),
        )?;
        cache_opts.pool_pages = engine_opts.kv_pool_pages;
        let (cache, page_arena, ckpt_options) = open_kv_cache(
            &backend,
            &config,
            page_layout,
            blob_layout,
            &cache_identity,
            cache_opts,
            None,
        )?;
        tracing::info!(
            blocks = config.blocks.len(),
            gdp_blocks = config.num_gdp_blocks,
            mqa_blocks = config.num_mqa_blocks,
            ctx = context_capacity,
            spec_k,
            linear_v8 = caps.linear_v8,
            compact_moe = caps.moe_compact_sparse,
            lm_head_screen = caps.lm_head_screen,
            gdp_fused_snap = caps.gdp_fused_snap,
            prefill_fast = caps.prefill_fast,
            seconds = t0.elapsed().as_secs_f64(),
            "nemochonk checkpoint loaded"
        );
        Ok(Self {
            backend,
            caps,
            has_streaming_bank,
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
            pending_verify_batch: None,
            suppressed: None,
            suppressed_mask: None,
            runtime_abliteration: None,
            cache,
            page_arena,
            page_layout,
            blob_layout,
            cache_identity,
            cache_opts,
            ckpt_options,
            clock_origin: Instant::now(),
            staging_ckpt: Vec::new(),
            staging_logits: Vec::new(),
            step_prof: StepProf::default(),
        })
    }

    /// Loads an `abliteration_edit.safetensors` file onto the device for runtime
    /// per-request directional ablation on top of base checkpoint weights.
    ///
    /// When `always` is `true`, every session activates the edit without a
    /// request header; otherwise only sessions toggled via
    /// [`Model::set_session_abliteration`] apply it.
    ///
    /// # Errors
    ///
    /// [`CoreError::Unsupported`] if the active backend lacks the runtime
    /// abliteration projection kernel; [`CoreError::InvalidValue`] if the file
    /// is missing, malformed, or incompatible with this checkpoint's geometry;
    /// [`CoreError::Backend`] on device upload failure.
    pub fn load_runtime_abliteration(
        &mut self,
        edit_path: &Path,
        always: bool,
    ) -> CoreResult<AbliterationSidecar> {
        if !self.caps.abliterate {
            return Err(CoreError::Unsupported {
                what: "runtime abliteration projection kernel",
                backend: "nemochonk",
            });
        }
        let rt = load_runtime_abliteration(&self.backend, edit_path, &self.config, always)?;
        let meta = rt.meta;
        self.runtime_abliteration = Some(rt);
        if always {
            for sess in self.sessions.values_mut() {
                sess.abliteration = true;
            }
        }
        self.invalidate_graphs();
        tracing::info!(
            path = %edit_path.display(),
            blocks = meta.blocks,
            block_range = format_args!("{}..={}", meta.min_block, meta.max_block),
            dim = meta.dim,
            rank = meta.rank,
            always,
            "loaded runtime directional-ablation edit onto device"
        );
        Ok(meta)
    }

    /// Returns whether `session` will apply a loaded runtime directional-ablation edit.
    fn session_abliterates(&self, session: SessionId) -> bool {
        self.runtime_abliteration.is_some()
            && self
                .sessions
                .get(&session)
                .is_some_and(|sess| sess.abliteration)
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

    fn invalidate_graphs(&self) {
        if let Some(g) = self.backend.as_graph() {
            g.invalidate_all();
        }
    }

    fn supports_gdp_b1(&self) -> bool {
        let g = &self.config.gdp;
        self.draft_depth > 0
            && self.caps.gdp_b1_replay
            && g.qk_head_dim == 128
            && g.conv_kernel_size == 4
            && g.n_qk_heads == g.n_v_heads
    }

    /// Canonically flushes any deferred B1 speculative GDP state (`gdp_pending_tau > 0`)
    /// into `sess.gdp[*].{q_conv, k_conv, v_conv, state}` before prefill, decode_batch,
    /// or checkpoint serialization.
    fn flush_gdp_b1(&mut self, session: SessionId) -> CoreResult<()> {
        let (pending_tau, read_bank) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if sess.gdp_pending_tau == 0 || sess.gdp_b1_buf.is_none() {
                return Ok(());
            }
            (sess.gdp_pending_tau, sess.gdp_read_bank)
        };
        let g = &self.config.gdp;
        let q_dim = g.n_qk_heads * g.qk_head_dim;
        let k_dim = q_dim * g.num_householder;
        let v_dim = g.n_v_heads * g.v_head_dim * g.num_householder;
        let (conv_total, layer_floats) = gdp_b1_layout(&self.config);
        let num_gdp = self.config.num_gdp_blocks as u32;
        let max_depth = self.draft_depth;
        {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let b1_buf = sess.gdp_b1_buf.as_ref().expect("checked above").view();
            for (gdp_idx, live) in sess.gdp.iter().enumerate() {
                ops::gdp_flush_conv_b1(
                    self.backend.as_ref(),
                    GdpConvB1Args {
                        rows: pending_tau,
                        q_channels: q_dim,
                        k_channels: k_dim,
                        v_channels: v_dim,
                        kernel_size: read_bank,
                        gdp_idx: gdp_idx as u32,
                        num_gdp_blocks: num_gdp,
                        max_depth,
                        layer_floats,
                    },
                    live.q_conv.view(),
                    live.k_conv.view(),
                    live.v_conv.view(),
                    b1_buf,
                )?;
                ops::gdp_flush_ssm_b1(
                    self.backend.as_ref(),
                    GdpRecB1Args {
                        rows: pending_tau,
                        n_heads: g.n_v_heads,
                        qk_dim: g.qk_head_dim,
                        v_dim: g.v_head_dim,
                        num_householder: g.num_householder,
                        gdp_idx: gdp_idx as u32,
                        num_gdp_blocks: num_gdp,
                        max_depth,
                        conv_total,
                        layer_floats,
                        eps: 1e-6,
                        q_scale: (g.qk_head_dim as f32).powf(-0.5),
                    },
                    read_bank,
                    live.state.view(),
                    b1_buf,
                )?;
            }
        }
        if let Some(sess_mut) = self.sessions.get_mut(&session) {
            sess_mut.gdp_pending_tau = 0;
        }
        Ok(())
    }

    fn ensure_scratch(&mut self, rows: u32) -> CoreResult<()> {
        if rows > self.scratch.cap_rows {
            self.invalidate_graphs();
            let old_batch_cap = self.scratch.batch_cap;
            let new_cap = rows.next_power_of_two().min(MAX_PASS_ROWS);
            self.scratch = Scratch::alloc_for(&self.backend, &self.config, new_cap)?;
            if old_batch_cap > 1 {
                self.scratch.ensure_batch_cap(
                    &self.backend,
                    self.config.dim,
                    self.info.vocab,
                    old_batch_cap,
                )?;
            }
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
        self.invalidate_graphs();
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
        self.forward_tokens_loaded(session, rows, mode)
    }

    fn forward_tokens_loaded(
        &mut self,
        session: SessionId,
        rows: u32,
        mode: ForwardMode,
    ) -> CoreResult<()> {
        // Check if this fixed-shape decode / verify pass can run as a captured device graph.
        let (pos0, has_b1_buf, pending_tau, read_bank) = {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (
                s.pos,
                s.gdp_b1_buf.is_some(),
                s.gdp_pending_tau,
                s.gdp_read_bank,
            )
        };
        let is_verify = matches!(
            mode,
            ForwardMode::VerifyAllRows { .. } | ForwardMode::VerifyBlockPv { .. }
        );
        let use_gdp_b1 = is_verify && self.supports_gdp_b1() && has_b1_buf;
        if !use_gdp_b1 {
            self.flush_gdp_b1(session)?;
        }
        let required = pos0.saturating_add(rows);
        let fits_topk = self
            .config
            .dsa
            .as_ref()
            .is_none_or(|dsa| required <= dsa.topk);
        let graph_dsa_dpos = !fits_topk
            && self.caps.idx_dpos
            && self
                .config
                .dsa
                .as_ref()
                .is_some_and(|dsa| dsa.head_dim == 128)
            && required <= GRAPH_DSA_DPOS_MAX_SEQ;
        let use_q4_verify = matches!(
            mode,
            ForwardMode::VerifyAllRows {
                mask_suppressed: true
            }
        ) && rows <= 4
            && self.caps.lm_head_screen
            && self.weights.lm_shadows.is_some();
        let graph_kind: Option<u64> = if step_prof_level() < 2
            && !self.has_streaming_bank
            && self.caps.mqa_sharedkv
            && self.caps.gdp_fused_snap
            && self.config.n_heads == 16
            && self.config.head_dim == 256
            && rows <= 4
            && (fits_topk || graph_dsa_dpos)
            && self.backend.as_graph().is_some()
        {
            match mode {
                ForwardMode::PrefillLastLogits if self.mtp.is_none() && rows == 1 => Some(1),
                ForwardMode::VerifyAllRows {
                    mask_suppressed: true,
                } => Some(if use_q4_verify { 2 } else { 3 }),
                ForwardMode::VerifyAllRows {
                    mask_suppressed: false,
                } => Some(4),
                ForwardMode::VerifyBlockPv { use_block_verify } => {
                    Some(if use_block_verify != 0 { 5 } else { 6 })
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some(kind) = graph_kind {
            let kv_cap = self.ensure_session_kv(session, required)?;
            if graph_dsa_dpos {
                let score_bytes = u64::from(rows) * u64::from(kv_cap) * 4;
                if self.scratch.ensure_idx_scores(&self.backend, score_bytes)? {
                    self.invalidate_graphs();
                }
            }
            if is_verify {
                if rows > self.scratch.verify_cap {
                    self.invalidate_graphs();
                }
                self.scratch
                    .ensure_verify_cap(&self.backend, self.config.vocab_size, rows)?;
            }
            let pos_raw = [pos0];
            self.backend
                .copy_h2d(self.scratch.pos_dev.slice(0, 4)?, cast_slice(&pos_raw))?;
            if use_gdp_b1 {
                let ctl = [GdpB1Ctrl {
                    pending_tau,
                    read_bank,
                }];
                self.backend.copy_h2d(
                    self.scratch
                        .gdp_b1_ctrl
                        .slice(0, size_of::<GdpB1Ctrl>() as u64)?,
                    cast_slice(&ctl),
                )?;
            }
            let has_sup = u64::from(self.suppressed.as_ref().is_some_and(|(_, n)| *n > 0));
            let ablat_bit = u64::from(self.session_abliterates(session));
            let dpos_bit = u64::from(graph_dsa_dpos);
            let b1_bit = u64::from(use_gdp_b1);
            let key = GraphKey::new(
                ((session.get().get() & 0xFFFF_FFFF_FFFF) << 16)
                    | (kind << 12)
                    | (b1_bit << 11)
                    | (dpos_bit << 10)
                    | (ablat_bit << 9)
                    | (has_sup << 8)
                    | u64::from(rows),
            );
            let backend_arc = Arc::clone(&self.backend);
            let graphs = backend_arc.as_graph().expect("checked above");
            if !graphs.replay(key)? {
                let guard = graphs.capture(key)?;
                self.enqueue_graphed_pass(
                    session,
                    rows,
                    pos0,
                    kv_cap,
                    mode,
                    use_q4_verify,
                    graph_dsa_dpos,
                    use_gdp_b1,
                )?;
                guard.finish()?;
                let _ = graphs.replay(key)?;
            }
            if let Some(sess_mut) = self.sessions.get_mut(&session) {
                sess_mut.pos = pos0 + rows;
            }
            return Ok(());
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        if matches!(mode, ForwardMode::VerifyBlockPv { .. }) {
            self.enqueue_pack_var_tokens(1)?;
        }
        let ablat_on = self
            .sessions
            .get(&session)
            .is_some_and(|s| s.abliteration && self.runtime_abliteration.is_some());
        let use_bf16_streams = !is_verify
            && rows > v8_row_limit(self.caps)
            && self.caps.wide_prefill_bf16
            && ops::wide_defer_prefill_enabled()
            && num_streams == 3
            && d == 3072
            && !ablat_on;
        if use_bf16_streams {
            ops::embed_wide_bf16streams(
                self.backend.as_ref(),
                EmbedWideBf16StreamsArgs {
                    rows,
                    hidden: d,
                    num_streams,
                    write_embeds_f32: u32::from(self.mtp.is_some()),
                },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.streams.view(),
                self.scratch.embeds_f32.view(),
            )?;
        } else if self.mtp.is_some() && !is_verify {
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
        self.forward_already_embedded(session, rows, mode, use_bf16_streams)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal CUDA graph capture helper forwards pass parameters"
    )]
    fn enqueue_graphed_pass(
        &self,
        session: SessionId,
        rows: u32,
        pos0: u32,
        kv_cap: u32,
        mode: ForwardMode,
        use_q4_verify: bool,
        graph_dsa_dpos: bool,
        use_gdp_b1: bool,
    ) -> CoreResult<()> {
        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        let row_bytes = u64::from(d) * 4;

        if matches!(mode, ForwardMode::VerifyBlockPv { .. }) {
            self.enqueue_pack_var_tokens(1)?;
        }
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

        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let capture_snaps = matches!(
            mode,
            ForwardMode::VerifyAllRows { .. } | ForwardMode::VerifyBlockPv { .. }
        );
        let snaps_ref = if capture_snaps && !use_gdp_b1 {
            self.gdp_snaps.as_ref()
        } else {
            None
        };
        let ablat_ref = sess
            .abliteration
            .then_some(self.runtime_abliteration.as_ref())
            .flatten();
        let pass = PassWindow {
            rows,
            pos0,
            kv_cap,
            caps: self.caps,
            use_pos_dev: true,
            graph_dsa_dpos,
            use_gdp_b1,
            gdp_b1_depth: self.draft_depth,
            stream_mode: WideStreamMode::F32,
            ablat: ablat_ref,
        };
        for (spec, blk) in self.config.blocks.iter().zip(&self.weights.blocks) {
            let _ = run_block(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                sess,
                &self.scratch,
                snaps_ref,
                pass,
                false,
                false,
                None,
            )?;
        }

        match mode {
            ForwardMode::PrefillLastLogits => {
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
                        .slice(0, u64::from(num_streams) * row_bytes)?,
                    self.weights.final_read_logit.view(),
                    self.weights.final_norm.view(),
                    self.scratch.final_hidden_all.view(),
                )?;
                fast_linear_opt_mx8(
                    self.backend.as_ref(),
                    self.caps,
                    LinearArgs {
                        rows: 1,
                        in_dim: d,
                        out_dim: self.config.vocab_size,
                    },
                    self.scratch.final_hidden_all.slice(0, row_bytes)?,
                    self.scratch.x_bf16.view(),
                    self.weights.lm_head(),
                    self.weights.mx8_head.as_ref(),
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
                self.run_argmax(1, self.scratch.logits.view(), self.scratch.picks.view())?;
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
                let verify_picks = self
                    .scratch
                    .verify_picks
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                if use_q4_verify {
                    let shadows = self.weights.lm_shadows.as_ref().expect("checked above");
                    let (mask_view, has_sup) = match &self.suppressed_mask {
                        Some(m) => (m.view(), 1u32),
                        None => (self.scratch.dummy_mask.view(), 0u32),
                    };
                    ops::lm_head_q4_greedy(
                        self.backend.as_ref(),
                        LmScreenArgs {
                            rows,
                            vocab: self.config.vocab_size,
                            in_dim: d,
                            has_suppressed: has_sup,
                        },
                        TARGET_Q4_SURVIVOR_CAP,
                        &LmHeadQ4GreedyViews {
                            x: self.scratch.final_hidden_all.view(),
                            w_bf16: self.weights.lm_head(),
                            q4: shadows.q4.view(),
                            s4: shadows.s4.view(),
                            err_norm: shadows.err_norm.view(),
                            suppressed_mask: mask_view,
                            norm_x: self.scratch.lm_norm_x.view(),
                            best_lb_ord: self.scratch.lm_best_lb_ord.view(),
                            best_approx_pair: self.scratch.lm_best_approx_pair.view(),
                            ub: self.scratch.lm_ub.view(),
                            survivors: self.scratch.lm_survivors.view(),
                            surv_count: self.scratch.lm_surv_count.view(),
                            part_val: self.scratch.argmax_part_val.view(),
                            part_idx: self.scratch.argmax_part_idx.view(),
                            picks: verify_picks.view(),
                        },
                    )?;
                } else {
                    let verify_logits = self
                        .scratch
                        .verify_logits
                        .as_ref()
                        .expect("allocated by ensure_verify_cap");
                    self.verify_head(rows, verify_logits.view())?;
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
                    if mask_suppressed {
                        self.run_argmax(rows, verify_logits.view(), verify_picks.view())?;
                    }
                }
            }
            ForwardMode::VerifyBlockPv { use_block_verify } => {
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
                self.verify_head(rows, verify_logits.view())?;
                self.enqueue_pv_tail(1, rows, use_block_verify)?;
            }
            ForwardMode::PrefillNoLogits => {}
        }
        Ok(())
    }

    /// Packs variable-length per-lane verify tokens from MTP `verify_window` into
    /// contiguous `self.scratch.tokens` on device (graph-capturable).
    fn enqueue_pack_var_tokens(&self, n_lanes: u32) -> CoreResult<()> {
        let pv = self
            .scratch
            .pv
            .as_ref()
            .expect("allocated by ensure_pv_cap");
        let win_view = self
            .mtp
            .as_ref()
            .ok_or(CoreError::Unsupported {
                what: "MTP missing for VerifyBlockPv",
                backend: "nemochonk",
            })?
            .pca_verify_window_view()?;
        ops::pack_var_tokens(
            self.backend.as_ref(),
            PackVarTokensArgs { n_lanes, _pad: 0 },
            pv.lane_descs.view(),
            win_view,
            self.scratch.tokens.view(),
        )
    }

    /// Enqueues control-token suppression, 3-kernel FP64 Optimal Block Verification,
    /// and single-buffer readback packing inside the verify pass (graph-capturable).
    fn enqueue_pv_tail(
        &self,
        n_lanes: u32,
        total_rows: u32,
        use_block_verify: u32,
    ) -> CoreResult<()> {
        let verify_logits = self
            .scratch
            .verify_logits
            .as_ref()
            .expect("allocated by ensure_verify_cap")
            .view();
        if let Some((sup_buf, n_sup)) = &self.suppressed
            && *n_sup > 0
        {
            ops::suppress_logits_f32(
                self.backend.as_ref(),
                SuppressArgs {
                    rows: total_rows,
                    vocab: self.config.vocab_size,
                    n_suppressed: *n_sup,
                },
                sup_buf.view(),
                verify_logits,
            )?;
        }
        let pv = self
            .scratch
            .pv
            .as_ref()
            .expect("allocated by ensure_pv_cap");
        let mtp = self.mtp.as_ref().ok_or(CoreError::Unsupported {
            what: "MTP missing for VerifyBlockPv",
            backend: "nemochonk",
        })?;
        let arena = mtp.pca_arena()?;
        let win_view = mtp.pca_verify_window_view()?;
        ops::parallel_block_verify(
            self.backend.as_ref(),
            total_rows,
            n_lanes,
            PvArgs {
                vocab_size: self.config.vocab_size,
                bitset_u32: arena.bitset_u32,
                use_block_verify,
                _pad: 0,
            },
            &ParallelVerifyViews {
                logits_f32: verify_logits,
                row_descs: pv.row_descs.view(),
                lane_descs: pv.lane_descs.view(),
                arena_ids: arena.ids.view(),
                arena_probs: arena.probs.view(),
                arena_counts: arena.counts.view(),
                arena_sampled_q: arena.sampled_q.view(),
                arena_bitsets: arena.bitsets.view(),
                verify_window: win_view,
                tile_max: pv.tile_max.view(),
                tile_argmax: pv.tile_argmax.view(),
                tile_z_in: pv.tile_z_in.view(),
                tile_z_out: pv.tile_z_out.view(),
                tile_best_key: pv.tile_best_key.view(),
                tile_best_id: pv.tile_best_id.view(),
                out_accepted: pv.out_accepted.view(),
                out_next_tok: pv.out_next_tok.view(),
            },
        )?;
        ops::pack_pv_readback(
            self.backend.as_ref(),
            PackPvReadbackArgs {
                n_lanes,
                total_rows,
            },
            pv.out_accepted.view(),
            pv.out_next_tok.view(),
            self.scratch.tokens.view(),
            pv.packed_readback.view(),
        )
    }

    fn verify_head(&self, rows: u32, out: DeviceView<'_>) -> CoreResult<()> {
        let d = self.config.dim;
        let vocab = self.config.vocab_size;
        let x = self.scratch.final_hidden_all.view();
        if rows <= V8_BATCH_MAX_ROWS
            && let Some(mx8) = &self.weights.mx8_head
        {
            return ops::linear_mxfp8(
                self.backend.as_ref(),
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: vocab,
                },
                x,
                mx8,
                out,
            );
        }
        if rows <= V8_BATCH_MAX_ROWS
            && let Some(pack) = &self.weights.decode_head
        {
            return ops::decode_split6(
                self.backend.as_ref(),
                LinearSplit6Args {
                    rows,
                    in_dim: d,
                    d0: vocab,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    d4: 0,
                    d5: 0,
                },
                x,
                self.weights.lm_head(),
                Some(pack),
                &Split6Views {
                    o0: out,
                    o1: out,
                    o2: out,
                    o3: out,
                    o4: out,
                    o5: out,
                },
            );
        }
        fast_linear(
            self.backend.as_ref(),
            self.caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: vocab,
            },
            x,
            self.scratch.x_bf16.view(),
            self.weights.lm_head(),
            out,
        )
    }

    fn run_argmax(
        &self,
        rows: u32,
        logits: DeviceView<'_>,
        picks: DeviceView<'_>,
    ) -> CoreResult<()> {
        let args = ArgmaxArgs {
            rows,
            vocab: self.config.vocab_size,
        };
        if self.caps.argmax_2stage && rows <= self.scratch.argmax_cap {
            ops::argmax_f32_2stage(
                self.backend.as_ref(),
                args,
                logits,
                self.scratch.argmax_part_val.view(),
                self.scratch.argmax_part_idx.view(),
                picks,
            )
        } else {
            ops::argmax_f32(self.backend.as_ref(), args, logits, picks)
        }
    }

    fn forward_already_embedded(
        &mut self,
        session: SessionId,
        rows: u32,
        mode: ForwardMode,
        bf16_streams: bool,
    ) -> CoreResult<()> {
        let (pos0, has_b1_buf, pending_tau, read_bank) = {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (
                s.pos,
                s.gdp_b1_buf.is_some(),
                s.gdp_pending_tau,
                s.gdp_read_bank,
            )
        };
        let is_verify = matches!(
            mode,
            ForwardMode::VerifyAllRows { .. } | ForwardMode::VerifyBlockPv { .. }
        );
        let use_gdp_b1 = is_verify && self.supports_gdp_b1() && has_b1_buf;
        if use_gdp_b1 {
            let ctl = [GdpB1Ctrl {
                pending_tau,
                read_bank,
            }];
            self.backend.copy_h2d(
                self.scratch
                    .gdp_b1_ctrl
                    .slice(0, size_of::<GdpB1Ctrl>() as u64)?,
                cast_slice(&ctl),
            )?;
        } else {
            self.flush_gdp_b1(session)?;
        }
        let required = pos0.saturating_add(rows);
        let kv_cap = self.ensure_session_kv(session, required)?;

        if let Some(dsa) = &self.config.dsa
            && required > dsa.topk
        {
            let use_dsa_v2 = self.caps.dsa_prefill_v2
                && rows > 4
                && dsa.n_heads == 4
                && dsa.head_dim == 128
                && dsa.topk == 2048;
            if use_dsa_v2 {
                self.scratch.ensure_dsa_pf_arena(&self.backend)?;
                let pilot_repair_bytes =
                    (16u64 * 1024 * 1024).max(u64::from(ops::DSA_PF_MACRO_ROWS) * 2048 * 4);
                if self
                    .scratch
                    .ensure_idx_scores(&self.backend, pilot_repair_bytes)?
                {
                    self.invalidate_graphs();
                }
            } else {
                let chunk_cap = rows.min(idx_score_chunk_rows(required));
                let score_stride = u64::from(required);
                if self
                    .scratch
                    .ensure_idx_scores(&self.backend, u64::from(chunk_cap) * score_stride * 4)?
                {
                    self.invalidate_graphs();
                }
                if required > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                    self.scratch.ensure_idx_mb(&self.backend, chunk_cap)?;
                }
            }
        }
        if is_verify {
            if rows > self.scratch.verify_cap {
                self.invalidate_graphs();
            }
            self.scratch
                .ensure_verify_cap(&self.backend, self.config.vocab_size, rows)?;
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        let capture_snaps = is_verify;

        // Execute all 40 folded blocks.
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let snaps_ref = if capture_snaps && !use_gdp_b1 {
            self.gdp_snaps.as_ref()
        } else {
            None
        };
        let ablat_ref = sess
            .abliteration
            .then_some(self.runtime_abliteration.as_ref())
            .flatten();
        let pass = PassWindow {
            rows,
            pos0,
            kv_cap,
            caps: self.caps,
            use_pos_dev: false,
            graph_dsa_dpos: false,
            use_gdp_b1,
            gdp_b1_depth: self.draft_depth,
            stream_mode: if bf16_streams {
                WideStreamMode::Bf16Deferred
            } else {
                WideStreamMode::F32
            },
            ablat: ablat_ref,
        };
        let prof_blocks =
            step_prof_level() >= 2 && matches!(mode, ForwardMode::VerifyAllRows { .. });
        let prof_prefill = prefill_prof_enabled()
            && rows >= 256
            && matches!(
                mode,
                ForwardMode::PrefillNoLogits | ForwardMode::PrefillLastLogits
            );
        let mut pp_gdp_only = 0.0f64;
        let mut pp_gdp_dense = 0.0f64;
        let mut pp_gdp_moe = 0.0f64;
        let mut pp_mqa_moe = 0.0f64;
        let t_pass0 = if prof_prefill {
            self.backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        let mut pre_read_ready = false;
        let mut prequant_ready = false;
        let n_blocks = self.weights.blocks.len();
        let allow_cross_prefetch = rows > v8_row_limit(self.caps);
        for (bi, (spec, blk)) in self
            .config
            .blocks
            .iter()
            .zip(&self.weights.blocks)
            .enumerate()
        {
            let tb = if prof_blocks || prof_prefill {
                self.backend.sync()?;
                Some(Instant::now())
            } else {
                None
            };
            let next_blk = if allow_cross_prefetch && bi + 1 < n_blocks {
                Some(&self.weights.blocks[bi + 1])
            } else {
                None
            };
            (pre_read_ready, prequant_ready) = run_block(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                sess,
                &self.scratch,
                snaps_ref,
                pass,
                pre_read_ready,
                prequant_ready,
                next_blk,
            )?;
            if let Some(t0) = tb {
                self.backend.sync()?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                if prof_blocks {
                    match (&blk.mixer, &blk.ffn) {
                        (MixerWeights::Gdp(_), FfnWeights::None) => {
                            self.step_prof.cur_blk_gdp_only_ms += dt;
                        }
                        (MixerWeights::Gdp(_), FfnWeights::Dense { .. }) => {
                            self.step_prof.cur_blk_gdp_dense_ms += dt;
                        }
                        (MixerWeights::Gdp(_), FfnWeights::Moe { .. }) => {
                            self.step_prof.cur_blk_gdp_moe_ms += dt;
                        }
                        (MixerWeights::SparseMqa(_), _) => {
                            self.step_prof.cur_blk_mqa_moe_ms += dt;
                        }
                    }
                }
                if prof_prefill {
                    match (&blk.mixer, &blk.ffn) {
                        (MixerWeights::Gdp(_), FfnWeights::None) => pp_gdp_only += dt,
                        (MixerWeights::Gdp(_), FfnWeights::Dense { .. }) => pp_gdp_dense += dt,
                        (MixerWeights::Gdp(_), FfnWeights::Moe { .. }) => pp_gdp_moe += dt,
                        (MixerWeights::SparseMqa(_), _) => pp_mqa_moe += dt,
                    }
                }
            }
        }
        let t_mtp0 = if prof_prefill {
            self.backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };

        // Release any context-level persisting L2 partition after prefill chunks so
        // subsequent decode steps keep 100% of L2 capacity.
        if rows >= 256
            && matches!(
                mode,
                ForwardMode::PrefillNoLogits | ForwardMode::PrefillLastLogits
            )
        {
            self.backend.release_l2_persist_cache()?;
        }

        // Advance session position.
        if let Some(sess_mut) = self.sessions.get_mut(&session) {
            sess_mut.pos = pos0 + rows;
        }

        // Final readout + optional MTP absorb + LM head.
        let row_bytes = u64::from(d) * 4;
        let read_final_hidden = |r_count: u32, streams_view: DeviceView<'_>| -> CoreResult<()> {
            if bf16_streams {
                ops::wide_read_rmsnorm_bf16streams(
                    self.backend.as_ref(),
                    WideReadBf16StreamsArgs {
                        rows: r_count,
                        sf_rows: r_count,
                        hidden: d,
                        has_b: 0,
                        emit_mxfp8: 0,
                        write_a_f32: 1,
                        eps,
                        _pad: 0,
                    },
                    &WideReadBf16StreamsViews {
                        streams_bf16: streams_view,
                        read_logit_a: self.weights.final_read_logit.view(),
                        norm_w_a: self.weights.final_norm.view(),
                        out_a_f32: self.scratch.final_hidden_all.view(),
                        out_a_fp8: self.scratch.x_fp8.view(),
                        out_a_scale_lt: self.scratch.x_scale_lt.view(),
                        read_logit_b: None,
                        norm_w_b: None,
                        out_b_f32: None,
                    },
                )
            } else {
                ops::wide_read_rmsnorm_bf16(
                    self.backend.as_ref(),
                    WideReadArgs {
                        rows: r_count,
                        hidden: d,
                        num_streams,
                        eps,
                    },
                    streams_view,
                    self.weights.final_read_logit.view(),
                    self.weights.final_norm.view(),
                    self.scratch.final_hidden_all.view(),
                )
            }
        };
        match mode {
            ForwardMode::PrefillNoLogits => {
                if let Some(mtp) = &mut self.mtp {
                    read_final_hidden(rows, self.scratch.streams.view())?;
                    mtp.absorb_after_target_pass(
                        session,
                        self.scratch.embeds_f32.view(),
                        self.scratch.final_hidden_all.view(),
                        rows,
                    )?;
                }
                if let (Some(tp0), Some(tm0)) = (t_pass0, t_mtp0) {
                    self.backend.sync()?;
                    let mtp_ms = tm0.elapsed().as_secs_f64() * 1000.0;
                    let tot_ms = tp0.elapsed().as_secs_f64() * 1000.0;
                    tracing::info!(
                        rows,
                        pos0,
                        tot_ms = format_args!("{tot_ms:.1}"),
                        gdp_only_ms = format_args!("{pp_gdp_only:.1}"),
                        gdp_dense_ms = format_args!("{pp_gdp_dense:.1}"),
                        gdp_moe_ms = format_args!("{pp_gdp_moe:.1}"),
                        mqa_moe_ms = format_args!("{pp_mqa_moe:.1}"),
                        mtp_abs_ms = format_args!("{mtp_ms:.1}"),
                        "NC_PREFILL_PROF"
                    );
                }
            }
            ForwardMode::PrefillLastLogits => {
                let last_hidden_view = if let Some(mtp) = &mut self.mtp {
                    read_final_hidden(rows, self.scratch.streams.view())?;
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
                    let elem_bytes = if bf16_streams { 2u64 } else { 4u64 };
                    let last_stream_len = u64::from(num_streams) * u64::from(d) * elem_bytes;
                    let last_stream_off = u64::from(rows - 1) * last_stream_len;
                    read_final_hidden(
                        1,
                        self.scratch
                            .streams
                            .slice(last_stream_off, last_stream_len)?,
                    )?;
                    self.scratch.final_hidden_all.slice(0, row_bytes)?
                };
                fast_linear_opt_mx8(
                    self.backend.as_ref(),
                    self.caps,
                    LinearArgs {
                        rows: 1,
                        in_dim: d,
                        out_dim: self.config.vocab_size,
                    },
                    last_hidden_view,
                    self.scratch.x_bf16.view(),
                    self.weights.lm_head(),
                    self.weights.mx8_head.as_ref(),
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
                self.run_argmax(1, self.scratch.logits.view(), self.scratch.picks.view())?;
                if let (Some(tp0), Some(tm0)) = (t_pass0, t_mtp0) {
                    self.backend.sync()?;
                    let mtp_ms = tm0.elapsed().as_secs_f64() * 1000.0;
                    let tot_ms = tp0.elapsed().as_secs_f64() * 1000.0;
                    tracing::info!(
                        rows,
                        pos0,
                        tot_ms = format_args!("{tot_ms:.1}"),
                        gdp_only_ms = format_args!("{pp_gdp_only:.1}"),
                        gdp_dense_ms = format_args!("{pp_gdp_dense:.1}"),
                        gdp_moe_ms = format_args!("{pp_gdp_moe:.1}"),
                        mqa_moe_ms = format_args!("{pp_mqa_moe:.1}"),
                        mtp_abs_ms = format_args!("{mtp_ms:.1}"),
                        "NC_PREFILL_PROF"
                    );
                }
            }
            ForwardMode::VerifyAllRows { mask_suppressed } => {
                let t_lm = if prof_blocks {
                    self.backend.sync()?;
                    Some(Instant::now())
                } else {
                    None
                };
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
                let verify_picks = self
                    .scratch
                    .verify_picks
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                if mask_suppressed
                    && rows <= 4
                    && self.caps.lm_head_screen
                    && let Some(shadows) = &self.weights.lm_shadows
                {
                    let (mask_view, has_sup) = match &self.suppressed_mask {
                        Some(m) => (m.view(), 1u32),
                        None => (self.scratch.dummy_mask.view(), 0u32),
                    };
                    ops::lm_head_q4_greedy(
                        self.backend.as_ref(),
                        LmScreenArgs {
                            rows,
                            vocab: self.config.vocab_size,
                            in_dim: d,
                            has_suppressed: has_sup,
                        },
                        TARGET_Q4_SURVIVOR_CAP,
                        &LmHeadQ4GreedyViews {
                            x: self.scratch.final_hidden_all.view(),
                            w_bf16: self.weights.lm_head(),
                            q4: shadows.q4.view(),
                            s4: shadows.s4.view(),
                            err_norm: shadows.err_norm.view(),
                            suppressed_mask: mask_view,
                            norm_x: self.scratch.lm_norm_x.view(),
                            best_lb_ord: self.scratch.lm_best_lb_ord.view(),
                            best_approx_pair: self.scratch.lm_best_approx_pair.view(),
                            ub: self.scratch.lm_ub.view(),
                            survivors: self.scratch.lm_survivors.view(),
                            surv_count: self.scratch.lm_surv_count.view(),
                            part_val: self.scratch.argmax_part_val.view(),
                            part_idx: self.scratch.argmax_part_idx.view(),
                            picks: verify_picks.view(),
                        },
                    )?;
                } else {
                    let verify_logits = self
                        .scratch
                        .verify_logits
                        .as_ref()
                        .expect("allocated by ensure_verify_cap");
                    self.verify_head(rows, verify_logits.view())?;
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
                    if mask_suppressed {
                        self.run_argmax(rows, verify_logits.view(), verify_picks.view())?;
                    }
                }
                if let Some(t0) = t_lm {
                    self.backend.sync()?;
                    self.step_prof.cur_lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            ForwardMode::VerifyBlockPv { use_block_verify } => {
                let t_lm = if prof_blocks {
                    self.backend.sync()?;
                    Some(Instant::now())
                } else {
                    None
                };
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
                self.verify_head(rows, verify_logits.view())?;
                self.enqueue_pv_tail(1, rows, use_block_verify)?;
                if let Some(t0) = t_lm {
                    self.backend.sync()?;
                    self.step_prof.cur_lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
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
        first: TokenId,
        drafts: &[TokenId],
        accepted: u32,
        drafted_steps: u32,
    ) -> CoreResult<()> {
        let kept = accepted as usize;
        if kept > drafts.len() {
            return Err(CoreError::ShapeMismatch {
                field: "accepted drafts",
                expected: drafts.len() as u64,
                got: u64::from(accepted),
            });
        }
        let prof = step_prof_level() >= 1;
        let t_rb = prof.then(Instant::now);
        let use_b1 = self.supports_gdp_b1();
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        sess.pos = pos0 + 1 + accepted;
        if use_b1 && sess.gdp_b1_buf.is_some() {
            // Unified Anchored Deferred B1: ZERO rollback copies!
            // Next verify step replays `accepted` rows in registers from `gdp_read_bank ^ 1`.
            sess.gdp_pending_tau = accepted;
            sess.gdp_read_bank ^= 1;
        } else if kept < drafts.len() {
            let snaps = self.gdp_snaps.as_ref().ok_or(CoreError::Unsupported {
                what: "GDP rollback snapshots not allocated",
                backend: "nemochonk",
            })?;
            for (live, blk_snap) in sess.gdp.iter().zip(snaps.blocks.iter()) {
                blk_snap.restore_slot(self.backend.as_ref(), kept, live)?;
            }
        }
        if let Some(t0) = t_rb {
            self.backend.sync()?;
            self.step_prof.cur_gdp_rollback_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_abs = prof.then(Instant::now);
        if let Some(mtp) = &mut self.mtp {
            mtp.settle_after_verify(
                session,
                drafts,
                accepted,
                drafted_steps,
                self.scratch.final_hidden_all.view(),
                self.weights.tok_embeddings.view(),
            )?;
        }
        if let Some(t0) = t_abs {
            self.backend.sync()?;
            self.step_prof.cur_mtp_absorb_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_pg = prof.then(Instant::now);
        let mut committed = Vec::with_capacity(1 + kept);
        committed.push(first);
        committed.extend_from_slice(&drafts[..kept]);
        self.append_session_tokens(session, &committed)?;
        self.commit_session_span(session, CommitBoundary::Step, LogitsSource::None)?;
        if let Some(t0) = t_pg {
            self.backend.sync()?;
            self.step_prof.cur_page_sync_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(())
    }

    /// Returns `true` when `sessions` can run through the true cross-session batched path
    /// (CUDA batched kernels + `PointerPack`, `> 1` distinct sessions, non-streaming bank).
    fn can_batch_sessions(&self, sessions: &[SessionId]) -> bool {
        if sessions.len() < 2
            || !self.caps.batched_sessions
            || self.has_streaming_bank
            || self.backend.as_pointers().is_none()
        {
            return false;
        }
        for i in 0..sessions.len() {
            for j in (i + 1)..sessions.len() {
                if sessions[i] == sessions[j] {
                    return false;
                }
            }
        }
        true
    }

    /// Packs all 32 GDP + 8 MQA per-session pointer tables into `scratch.batch_ptrs`
    /// (and optional B1 buffers into `scratch.batch_b1_ptrs`) in single `PointerPack` calls.
    fn pack_trunk_ptrs(&self, sessions: &[SessionId], pack_b1: bool) -> CoreResult<()> {
        let pack = self.backend.as_pointers().ok_or(CoreError::Unsupported {
            what: "PointerPack for batched trunk",
            backend: "nemochonk",
        })?;
        let n_sess = sessions.len();
        let total_ptrs = (self.config.num_gdp_blocks * 4 + self.config.num_mqa_blocks * 2) * n_sess;
        let mut views = Vec::with_capacity(total_ptrs);

        for g_idx in 0..self.config.num_gdp_blocks {
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.gdp[g_idx].q_conv.view());
            }
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.gdp[g_idx].k_conv.view());
            }
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.gdp[g_idx].v_conv.view());
            }
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.gdp[g_idx].state.view());
            }
        }

        for m_idx in 0..self.config.num_mqa_blocks {
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.mqa[m_idx].kv_cache.view());
            }
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                views.push(s.mqa[m_idx].idx_k_cache.view());
            }
        }

        let ptrs_buf = self
            .scratch
            .batch_ptrs
            .as_ref()
            .expect("allocated by ensure_batch_meta");
        let want_bytes = (views.len() as u64) * shiso_core::DEVICE_POINTER_BYTES;
        pack.pack_pointers(ptrs_buf.slice(0, want_bytes)?, &views)?;

        if pack_b1 {
            let mut b1_views = Vec::with_capacity(n_sess);
            for &sid in sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                b1_views.push(
                    s.gdp_b1_buf
                        .as_ref()
                        .expect("checked before pack_b1")
                        .view(),
                );
            }
            let b1_ptrs_buf = self
                .scratch
                .batch_b1_ptrs
                .as_ref()
                .expect("allocated by ensure_batch_meta");
            let b1_bytes = (b1_views.len() as u64) * shiso_core::DEVICE_POINTER_BYTES;
            pack.pack_pointers(b1_ptrs_buf.slice(0, b1_bytes)?, &b1_views)?;
        }
        Ok(())
    }

    /// Executes a true cross-session batched forward pass across `spans` (`(session, tokens)`),
    /// amortizing all 40 trunk blocks, ShortcutMoE experts, and the LM head across all rows.
    fn forward_blocks_batched(
        &mut self,
        spans: &[(SessionId, &[TokenId])],
        mode: BatchedForwardMode,
    ) -> CoreResult<()> {
        if spans.is_empty() {
            return Ok(());
        }
        let mut session_lens = Vec::with_capacity(spans.len());
        let mut raw_ids = Vec::new();
        for &(sid, toks) in spans {
            let r = u32::try_from(toks.len()).map_err(|_| CoreError::InvalidValue {
                key: "tokens",
                value: "span exceeds u32".to_owned(),
            })?;
            session_lens.push((sid, r));
            for &tok in toks {
                raw_ids.push(tok.get());
            }
        }
        self.forward_blocks_batched_core(&session_lens, Some(&raw_ids), None, mode)
    }

    fn forward_blocks_batched_core(
        &mut self,
        session_lens: &[(SessionId, u32)],
        opt_host_ids: Option<&[u32]>,
        opt_dev_ids: Option<DeviceView<'_>>,
        mode: BatchedForwardMode,
    ) -> CoreResult<()> {
        if session_lens.is_empty() {
            return Ok(());
        }
        let n_sessions =
            u32::try_from(session_lens.len()).map_err(|_| CoreError::InvalidValue {
                key: "spans",
                value: "session count exceeds u32".to_owned(),
            })?;

        // 1. Validate every session and check context overflow before mutating any state.
        let mut total_rows = 0u32;
        let mut sessions = Vec::with_capacity(session_lens.len());
        let mut pos0s = Vec::with_capacity(session_lens.len());
        for &(sid, r) in session_lens {
            if r == 0 {
                return Err(CoreError::InvalidValue {
                    key: "tokens",
                    value: "empty token span in batched forward".to_owned(),
                });
            }
            self.check_context_fit(sid, r)?;
            let pos0 = self
                .sessions
                .get(&sid)
                .ok_or(CoreError::UnknownSession(sid))?
                .pos;
            sessions.push(sid);
            pos0s.push(pos0);
            total_rows = total_rows.saturating_add(r);
        }
        if total_rows > MAX_PASS_ROWS {
            return Err(CoreError::InvalidValue {
                key: "tokens",
                value: format!("{total_rows} exceeds MAX_PASS_ROWS ({MAX_PASS_ROWS})"),
            });
        }

        // 2. Grow per-session KV caches upfront so packed pointers remain valid across the pass.
        let mut kv_caps = Vec::with_capacity(session_lens.len());
        let mut max_seq_len = 0u32;
        for (idx, &(sid, r)) in session_lens.iter().enumerate() {
            let req = pos0s[idx] + r;
            max_seq_len = max_seq_len.max(req);
            kv_caps.push(self.ensure_session_kv(sid, req)?);
        }

        // 3. Build host metadata and ensure all device scratch buffers.
        let mut sess_meta_host = Vec::with_capacity(session_lens.len());
        let mut row_meta_host = Vec::with_capacity(total_rows as usize);
        let mut row_cursor = 0u32;
        for (s_idx, &(_sid, len)) in session_lens.iter().enumerate() {
            let pos0 = pos0s[s_idx];
            let kv_cap = kv_caps[s_idx];
            sess_meta_host.push(BatchSessMeta {
                row_start: row_cursor,
                row_len: len,
                pos0,
                kv_cap,
            });
            for r in 0..len {
                row_meta_host.push(BatchRowMeta {
                    sess_idx: s_idx as u32,
                    pos: pos0 + r,
                    kv_cap,
                    row_in_sess: r,
                });
            }
            row_cursor += len;
        }

        self.ensure_scratch(total_rows)?;
        if self
            .scratch
            .ensure_batch_meta(&self.backend, &self.config, n_sessions, total_rows)?
        {
            self.invalidate_graphs();
        }
        let fused_k_splits = fused_moe_k_splits(total_rows);
        if self.scratch.ensure_moe_w2_slots(
            &self.backend,
            &self.config,
            total_rows,
            fused_k_splits,
        )? {
            self.invalidate_graphs();
        }
        if let Some(dsa) = &self.config.dsa
            && max_seq_len > dsa.topk
        {
            let chunk_cap = total_rows.min(idx_score_chunk_rows(max_seq_len));
            let score_bytes = u64::from(chunk_cap) * u64::from(max_seq_len) * 4;
            if self.scratch.ensure_idx_scores(&self.backend, score_bytes)? {
                self.invalidate_graphs();
            }
            if max_seq_len > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                self.scratch.ensure_idx_mb(&self.backend, 1)?;
            }
        }
        match mode {
            BatchedForwardMode::DecodeLogits => {
                self.scratch.ensure_batch_cap(
                    &self.backend,
                    self.config.dim,
                    self.config.vocab_size,
                    total_rows,
                )?;
                if self.scratch.ensure_argmax_cap(&self.backend, total_rows)? {
                    self.invalidate_graphs();
                }
            }
            BatchedForwardMode::Prefill { .. } => {}
            BatchedForwardMode::VerifyGreedyQ4 => {
                if total_rows > self.scratch.verify_cap {
                    self.invalidate_graphs();
                }
                self.scratch.ensure_verify_cap(
                    &self.backend,
                    self.config.vocab_size,
                    total_rows,
                )?;
                if self.scratch.ensure_lm_screen_cap(
                    &self.backend,
                    self.config.vocab_size,
                    total_rows,
                )? {
                    self.invalidate_graphs();
                }
            }
            BatchedForwardMode::VerifyLogits { .. } | BatchedForwardMode::VerifyBlockPv { .. } => {
                if total_rows > self.scratch.verify_cap {
                    self.invalidate_graphs();
                }
                self.scratch.ensure_verify_cap(
                    &self.backend,
                    self.config.vocab_size,
                    total_rows,
                )?;
                if self.scratch.ensure_argmax_cap(&self.backend, total_rows)? {
                    self.invalidate_graphs();
                }
            }
        }

        let save_snaps = matches!(
            mode,
            BatchedForwardMode::VerifyGreedyQ4
                | BatchedForwardMode::VerifyLogits { .. }
                | BatchedForwardMode::VerifyBlockPv { .. }
        );
        let use_gdp_b1 = save_snaps
            && self.supports_gdp_b1()
            && n_sessions <= GDP_B1_CTRL_CAP
            && sessions.iter().all(|sid| {
                self.sessions
                    .get(sid)
                    .is_some_and(|s| s.gdp_b1_buf.is_some())
            });
        if !use_gdp_b1 {
            for &sid in &sessions {
                self.flush_gdp_b1(sid)?;
            }
        }
        let snap_depth = if save_snaps && !use_gdp_b1 {
            let (grew, depth) = {
                let snaps = self.gdp_snaps.as_mut().ok_or(CoreError::Unsupported {
                    what: "GDP rollback snapshots not allocated",
                    backend: "nemochonk",
                })?;
                let grew = snaps.ensure_batch(&self.backend, &self.config, n_sessions)?;
                (grew, snaps.depth)
            };
            if grew {
                self.invalidate_graphs();
            }
            depth
        } else {
            0
        };

        // 4. Upload flat tokens (or copy device-resident window), session/row metadata, and pack pointer tables once.
        let tok_bytes = u64::from(total_rows) * 4;
        if let Some(dev_ids) = opt_dev_ids {
            self.backend.copy_d2d(
                self.scratch.tokens.slice(0, tok_bytes)?,
                dev_ids.slice(0, tok_bytes)?,
            )?;
        } else if let Some(host_ids) = opt_host_ids {
            self.backend.copy_h2d(
                self.scratch.tokens.slice(0, tok_bytes)?,
                cast_slice(host_ids),
            )?;
        }
        let sess_meta_buf = self
            .scratch
            .batch_sess_meta
            .as_ref()
            .expect("allocated by ensure_batch_meta");
        self.backend.copy_h2d(
            sess_meta_buf.slice(
                0,
                (sess_meta_host.len() * size_of::<BatchSessMeta>()) as u64,
            )?,
            cast_slice(&sess_meta_host),
        )?;
        let row_meta_buf = self
            .scratch
            .batch_row_meta
            .as_ref()
            .expect("allocated by ensure_batch_meta");
        self.backend.copy_h2d(
            row_meta_buf.slice(0, (row_meta_host.len() * size_of::<BatchRowMeta>()) as u64)?,
            cast_slice(&row_meta_host),
        )?;
        if use_gdp_b1 {
            let mut ctrl_host = Vec::with_capacity(sessions.len());
            for &sid in &sessions {
                let s = self
                    .sessions
                    .get(&sid)
                    .ok_or(CoreError::UnknownSession(sid))?;
                ctrl_host.push(GdpB1Ctrl {
                    pending_tau: s.gdp_pending_tau,
                    read_bank: s.gdp_read_bank,
                });
            }
            self.backend.copy_h2d(
                self.scratch
                    .gdp_b1_ctrl
                    .slice(0, (ctrl_host.len() * size_of::<GdpB1Ctrl>()) as u64)?,
                cast_slice(&ctrl_host),
            )?;
        }
        self.pack_trunk_ptrs(&sessions, use_gdp_b1)?;

        // Determine abliteration mode before optional Batched CUDA Graph capture/replay.
        let (batch_ablat, batch_ablat_masked) = if let Some(rt) = self.runtime_abliteration.as_ref()
        {
            let mut any_on = false;
            let mut all_on = true;
            for &sid in &sessions {
                let on = self.sessions.get(&sid).is_some_and(|s| s.abliteration);
                any_on |= on;
                all_on &= on;
            }
            if !any_on {
                (None, false)
            } else if all_on {
                (Some(rt), false)
            } else {
                self.scratch.ensure_ablat_mask(&self.backend, total_rows)?;
                let mask_host: Vec<u8> = row_meta_host
                    .iter()
                    .map(|rm| {
                        let sid = sessions[rm.sess_idx as usize];
                        u8::from(self.sessions.get(&sid).is_some_and(|s| s.abliteration))
                    })
                    .collect();
                let mask_buf = self
                    .scratch
                    .ablat_row_mask
                    .as_ref()
                    .expect("allocated by ensure_ablat_mask");
                self.backend
                    .copy_h2d(mask_buf.slice(0, mask_host.len() as u64)?, &mask_host)?;
                (Some(rt), true)
            }
        } else {
            (None, false)
        };

        let ctx = BatchedPassCtx {
            n_sessions,
            total_rows,
            max_seq_len,
            save_snaps,
            snap_depth,
            use_gdp_b1,
            gdp_b1_depth: self.draft_depth,
            caps: self.caps,
            sessions: &sessions,
            row_meta_host: &row_meta_host,
            ablat: batch_ablat,
            ablat_masked: batch_ablat_masked,
        };
        let snaps_ref = if save_snaps && !use_gdp_b1 {
            self.gdp_snaps.as_ref()
        } else {
            None
        };

        // Batched CUDA Graph for `C=2..8` verify passes (`<= 2K` dense MQA): all per-session
        // pointers & metadata are dereferenced from fixed device buffers (`batch_ptrs`,
        // `batch_b1_ptrs`, `batch_sess_meta`, `batch_row_meta`, `gdp_b1_ctrl`), so one graph
        // handles any combination of sessions with matching shape!
        let can_graph_batch = step_prof_level() < 2
            && !self.has_streaming_bank
            && self.backend.as_graph().is_some()
            && n_sessions <= 8
            && total_rows <= 32
            && self.config.n_heads == 16
            && self.config.head_dim == 256
            && self
                .config
                .dsa
                .as_ref()
                .is_none_or(|dsa| max_seq_len <= dsa.topk)
            && !batch_ablat_masked
            && matches!(
                mode,
                BatchedForwardMode::VerifyGreedyQ4
                    | BatchedForwardMode::VerifyLogits { .. }
                    | BatchedForwardMode::VerifyBlockPv { .. }
            );
        if can_graph_batch {
            let mode_tag: u64 =
                match mode {
                    BatchedForwardMode::VerifyGreedyQ4 => 1,
                    BatchedForwardMode::VerifyLogits {
                        mask_suppressed: true,
                    } => 2,
                    BatchedForwardMode::VerifyLogits {
                        mask_suppressed: false,
                    } => 3,
                    BatchedForwardMode::VerifyBlockPv { use_block_verify } => {
                        if use_block_verify != 0 { 4 } else { 5 }
                    }
                    _ => 0,
                };
            let has_sup = u64::from(self.suppressed.as_ref().is_some_and(|(_, n)| *n > 0));
            let ablat_bit = u64::from(batch_ablat.is_some());
            let b1_bit = u64::from(use_gdp_b1);
            let key = GraphKey::new(
                (1u64 << 61)
                    | (u64::from(n_sessions) << 24)
                    | (u64::from(total_rows) << 16)
                    | (mode_tag << 12)
                    | (b1_bit << 11)
                    | (ablat_bit << 9)
                    | (has_sup << 8),
            );
            let backend_arc = Arc::clone(&self.backend);
            let graphs = backend_arc.as_graph().expect("checked above");
            if !graphs.replay(key)? {
                let guard = graphs.capture(key)?;
                self.enqueue_batched_verify_graph(mode, snaps_ref, ctx)?;
                guard.finish()?;
                let _ = graphs.replay(key)?;
            }
            for (idx, &(sid, len)) in session_lens.iter().enumerate() {
                if let Some(sess) = self.sessions.get_mut(&sid) {
                    sess.pos = pos0s[idx] + len;
                }
            }
            return Ok(());
        }

        // 5. Embed all tokens across all sessions.
        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        if matches!(mode, BatchedForwardMode::VerifyBlockPv { .. }) {
            self.enqueue_pack_var_tokens(n_sessions)?;
        }
        if matches!(
            mode,
            BatchedForwardMode::DecodeLogits | BatchedForwardMode::Prefill { .. }
        ) && self.mtp.is_some()
        {
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args {
                    rows: total_rows,
                    hidden: d,
                },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.embeds_f32.view(),
            )?;
            ops::repeat_wide_streams(
                self.backend.as_ref(),
                EmbedWideArgs {
                    rows: total_rows,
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
                    rows: total_rows,
                    hidden: d,
                    num_streams,
                },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.streams.view(),
            )?;
        }

        // 6. Execute all 40 folded hybrid blocks across all `total_rows`.
        let mut pre_read_ready = false;
        let n_blocks = self.config.blocks.len();
        for (i, (spec, blk)) in self
            .config
            .blocks
            .iter()
            .zip(&self.weights.blocks)
            .enumerate()
        {
            let next_blk = (i + 1 < n_blocks).then(|| &self.weights.blocks[i + 1]);
            pre_read_ready = run_block_batched(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                &self.sessions,
                &self.scratch,
                snaps_ref,
                ctx,
                pre_read_ready,
                next_blk,
            )?;
        }

        // 7. Advance every session's position.
        for (idx, &(sid, len)) in session_lens.iter().enumerate() {
            if let Some(sess) = self.sessions.get_mut(&sid) {
                sess.pos = pos0s[idx] + len;
            }
        }

        // 8. Final readout + optional MTP absorb + LM head.
        let need_final_hidden = match mode {
            BatchedForwardMode::Prefill {
                capture_last_hidden,
            } => capture_last_hidden || self.mtp.is_some(),
            _ => true,
        };
        if need_final_hidden {
            ops::wide_read_rmsnorm_bf16(
                self.backend.as_ref(),
                WideReadArgs {
                    rows: total_rows,
                    hidden: d,
                    num_streams,
                    eps,
                },
                self.scratch.streams.view(),
                self.weights.final_read_logit.view(),
                self.weights.final_norm.view(),
                self.scratch.final_hidden_all.view(),
            )?;
        }

        match mode {
            BatchedForwardMode::Prefill { .. } => {
                if let Some(mtp) = &mut self.mtp {
                    let row_bytes = u64::from(d) * 4;
                    for (sm, &(sid, _)) in sess_meta_host.iter().zip(session_lens.iter()) {
                        let off = u64::from(sm.row_start) * row_bytes;
                        let len = u64::from(sm.row_len) * row_bytes;
                        mtp.absorb_after_target_pass(
                            sid,
                            self.scratch.embeds_f32.slice(off, len)?,
                            self.scratch.final_hidden_all.slice(off, len)?,
                            sm.row_len,
                        )?;
                    }
                }
            }
            BatchedForwardMode::DecodeLogits => {
                if let Some(mtp) = &mut self.mtp {
                    mtp.absorb_decode_batch(
                        &sessions,
                        self.scratch.embeds_f32.view(),
                        self.scratch.final_hidden_all.view(),
                    )?;
                }
                fast_linear(
                    self.backend.as_ref(),
                    self.caps,
                    LinearArgs {
                        rows: total_rows,
                        in_dim: d,
                        out_dim: self.config.vocab_size,
                    },
                    self.scratch.final_hidden_all.view(),
                    self.scratch.x_bf16.view(),
                    self.weights.lm_head(),
                    self.scratch.batch_logits.view(),
                )?;
                if let Some((sup_buf, n_sup)) = &self.suppressed
                    && *n_sup > 0
                {
                    ops::suppress_logits_f32(
                        self.backend.as_ref(),
                        SuppressArgs {
                            rows: total_rows,
                            vocab: self.config.vocab_size,
                            n_suppressed: *n_sup,
                        },
                        sup_buf.view(),
                        self.scratch.batch_logits.view(),
                    )?;
                }
                self.run_argmax(
                    total_rows,
                    self.scratch.batch_logits.view(),
                    self.scratch.batch_picks.view(),
                )?;
            }
            BatchedForwardMode::VerifyGreedyQ4 => {
                let shadows = self
                    .weights
                    .lm_shadows
                    .as_ref()
                    .ok_or(CoreError::Unsupported {
                        what: "Q4 LM head shadows not built",
                        backend: "nemochonk",
                    })?;
                let verify_picks = self
                    .scratch
                    .verify_picks
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                let (mask_view, has_sup) = match &self.suppressed_mask {
                    Some(m) => (m.view(), 1u32),
                    None => (self.scratch.dummy_mask.view(), 0u32),
                };
                let row_bytes = u64::from(d) * 4;
                let mut done = 0u32;
                while done < total_rows {
                    let cr = (total_rows - done).min(Q4_BATCH_MAX_ROWS);
                    let x_slice = self
                        .scratch
                        .final_hidden_all
                        .slice(u64::from(done) * row_bytes, u64::from(cr) * row_bytes)?;
                    let picks_slice = verify_picks.slice(u64::from(done) * 4, u64::from(cr) * 4)?;
                    ops::lm_head_q4_greedy_batch(
                        self.backend.as_ref(),
                        LmScreenArgs {
                            rows: cr,
                            vocab: self.config.vocab_size,
                            in_dim: d,
                            has_suppressed: has_sup,
                        },
                        TARGET_Q4_SURVIVOR_CAP,
                        &LmHeadQ4GreedyViews {
                            x: x_slice,
                            w_bf16: self.weights.lm_head(),
                            q4: shadows.q4.view(),
                            s4: shadows.s4.view(),
                            err_norm: shadows.err_norm.view(),
                            suppressed_mask: mask_view,
                            norm_x: self.scratch.lm_norm_x.view(),
                            best_lb_ord: self.scratch.lm_best_lb_ord.view(),
                            best_approx_pair: self.scratch.lm_best_approx_pair.view(),
                            ub: self.scratch.lm_ub.view(),
                            survivors: self.scratch.lm_survivors.view(),
                            surv_count: self.scratch.lm_surv_count.view(),
                            part_val: self.scratch.argmax_part_val.view(),
                            part_idx: self.scratch.argmax_part_idx.view(),
                            picks: picks_slice,
                        },
                    )?;
                    done += cr;
                }
            }
            BatchedForwardMode::VerifyLogits { mask_suppressed } => {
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
                self.verify_head(total_rows, verify_logits.view())?;
                if mask_suppressed
                    && let Some((sup_buf, n_sup)) = &self.suppressed
                    && *n_sup > 0
                {
                    ops::suppress_logits_f32(
                        self.backend.as_ref(),
                        SuppressArgs {
                            rows: total_rows,
                            vocab: self.config.vocab_size,
                            n_suppressed: *n_sup,
                        },
                        sup_buf.view(),
                        verify_logits.view(),
                    )?;
                }
                if mask_suppressed {
                    self.run_argmax(total_rows, verify_logits.view(), verify_picks.view())?;
                }
            }
            BatchedForwardMode::VerifyBlockPv { use_block_verify } => {
                let verify_logits = self
                    .scratch
                    .verify_logits
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                self.verify_head(total_rows, verify_logits.view())?;
                self.enqueue_pv_tail(n_sessions, total_rows, use_block_verify)?;
            }
        }
        Ok(())
    }

    /// Capturable batched verify pass (`embed -> 40 blocks -> final readout -> verify LM head`).
    fn enqueue_batched_verify_graph(
        &self,
        mode: BatchedForwardMode,
        snaps_ref: Option<&GdpVerifySnapshots>,
        ctx: BatchedPassCtx<'_>,
    ) -> CoreResult<()> {
        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        let total_rows = ctx.total_rows;
        if matches!(mode, BatchedForwardMode::VerifyBlockPv { .. }) {
            self.enqueue_pack_var_tokens(ctx.n_sessions)?;
        }
        ops::embed_wide_bf16(
            self.backend.as_ref(),
            EmbedWideArgs {
                rows: total_rows,
                hidden: d,
                num_streams,
            },
            self.scratch.tokens.view(),
            self.weights.tok_embeddings.view(),
            self.scratch.streams.view(),
        )?;
        let mut pre_read_ready = false;
        let n_blocks = self.config.blocks.len();
        for (i, (spec, blk)) in self
            .config
            .blocks
            .iter()
            .zip(&self.weights.blocks)
            .enumerate()
        {
            let next_blk = (i + 1 < n_blocks).then(|| &self.weights.blocks[i + 1]);
            pre_read_ready = run_block_batched(
                self.backend.as_ref(),
                &self.config,
                spec,
                blk,
                &self.sessions,
                &self.scratch,
                snaps_ref,
                ctx,
                pre_read_ready,
                next_blk,
            )?;
        }
        ops::wide_read_rmsnorm_bf16(
            self.backend.as_ref(),
            WideReadArgs {
                rows: total_rows,
                hidden: d,
                num_streams,
                eps,
            },
            self.scratch.streams.view(),
            self.weights.final_read_logit.view(),
            self.weights.final_norm.view(),
            self.scratch.final_hidden_all.view(),
        )?;
        match mode {
            BatchedForwardMode::VerifyGreedyQ4 => {
                let shadows = self
                    .weights
                    .lm_shadows
                    .as_ref()
                    .ok_or(CoreError::Unsupported {
                        what: "Q4 LM head shadows not built",
                        backend: "nemochonk",
                    })?;
                let verify_picks = self
                    .scratch
                    .verify_picks
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                let (mask_view, has_sup) = match &self.suppressed_mask {
                    Some(m) => (m.view(), 1u32),
                    None => (self.scratch.dummy_mask.view(), 0u32),
                };
                let row_bytes = u64::from(d) * 4;
                let mut done = 0u32;
                while done < total_rows {
                    let cr = (total_rows - done).min(Q4_BATCH_MAX_ROWS);
                    let x_slice = self
                        .scratch
                        .final_hidden_all
                        .slice(u64::from(done) * row_bytes, u64::from(cr) * row_bytes)?;
                    let picks_slice = verify_picks.slice(u64::from(done) * 4, u64::from(cr) * 4)?;
                    ops::lm_head_q4_greedy_batch(
                        self.backend.as_ref(),
                        LmScreenArgs {
                            rows: cr,
                            vocab: self.config.vocab_size,
                            in_dim: d,
                            has_suppressed: has_sup,
                        },
                        TARGET_Q4_SURVIVOR_CAP,
                        &LmHeadQ4GreedyViews {
                            x: x_slice,
                            w_bf16: self.weights.lm_head(),
                            q4: shadows.q4.view(),
                            s4: shadows.s4.view(),
                            err_norm: shadows.err_norm.view(),
                            suppressed_mask: mask_view,
                            norm_x: self.scratch.lm_norm_x.view(),
                            best_lb_ord: self.scratch.lm_best_lb_ord.view(),
                            best_approx_pair: self.scratch.lm_best_approx_pair.view(),
                            ub: self.scratch.lm_ub.view(),
                            survivors: self.scratch.lm_survivors.view(),
                            surv_count: self.scratch.lm_surv_count.view(),
                            part_val: self.scratch.argmax_part_val.view(),
                            part_idx: self.scratch.argmax_part_idx.view(),
                            picks: picks_slice,
                        },
                    )?;
                    done += cr;
                }
            }
            BatchedForwardMode::VerifyLogits { mask_suppressed } => {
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
                self.verify_head(total_rows, verify_logits.view())?;
                if mask_suppressed
                    && let Some((sup_buf, n_sup)) = &self.suppressed
                    && *n_sup > 0
                {
                    ops::suppress_logits_f32(
                        self.backend.as_ref(),
                        SuppressArgs {
                            rows: total_rows,
                            vocab: self.config.vocab_size,
                            n_suppressed: *n_sup,
                        },
                        sup_buf.view(),
                        verify_logits.view(),
                    )?;
                }
                if mask_suppressed {
                    self.run_argmax(total_rows, verify_logits.view(), verify_picks.view())?;
                }
            }
            BatchedForwardMode::VerifyBlockPv { use_block_verify } => {
                let verify_logits = self
                    .scratch
                    .verify_logits
                    .as_ref()
                    .expect("allocated by ensure_verify_cap");
                self.verify_head(total_rows, verify_logits.view())?;
                self.enqueue_pv_tail(ctx.n_sessions, total_rows, use_block_verify)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Reads `total_rows` raw greedy verify picks from `scratch.verify_picks` without
    /// resolving `-2` Q4 survivor-cap overflows yet.
    fn read_verify_picks_raw(&self, total_rows: usize) -> CoreResult<Vec<i32>> {
        let verify_picks = self
            .scratch
            .verify_picks
            .as_ref()
            .expect("allocated by forward_blocks_batched");
        let mut pick_bytes = vec![0u8; total_rows * 4];
        self.backend.sync()?;
        self.backend.copy_d2h(
            verify_picks.slice(0, (total_rows * 4) as u64)?,
            &mut pick_bytes,
        )?;
        Ok(cast_slice(&pick_bytes).to_vec())
    }

    /// Resolves a rare Q4 survivor-cap overflow (`pick == -2`) for a single row via exact
    /// BF16 dot + argmax; returns `pick` unchanged otherwise.
    fn resolve_verify_pick_if_needed(&self, row: usize, pick: i32) -> CoreResult<i32> {
        if pick != -2 {
            return Ok(pick);
        }
        let row_bytes = u64::from(self.config.dim) * 4;
        let row_h = self
            .scratch
            .final_hidden_all
            .slice((row as u64) * row_bytes, row_bytes)?;
        fast_linear(
            self.backend.as_ref(),
            self.caps,
            LinearArgs {
                rows: 1,
                in_dim: self.config.dim,
                out_dim: self.config.vocab_size,
            },
            row_h,
            self.scratch.x_bf16.view(),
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
        self.run_argmax(1, self.scratch.logits.view(), self.scratch.picks.view())?;
        self.backend.sync()?;
        let mut fb = [0u8; 4];
        self.backend
            .copy_d2h(self.scratch.picks.slice(0, 4)?, &mut fb)?;
        Ok(i32::from_le_bytes(fb))
    }

    /// Reads `total_rows` greedy verify picks from `scratch.verify_picks` and resolves
    /// any rare Q4 survivor-cap overflow (`pick == -2`) via exact BF16 dot + argmax.
    fn read_verify_picks_with_fallback(&self, total_rows: usize) -> CoreResult<Vec<i32>> {
        let mut picks = self.read_verify_picks_raw(total_rows)?;
        for (row, pick_slot) in picks.iter_mut().enumerate() {
            *pick_slot = self.resolve_verify_pick_if_needed(row, *pick_slot)?;
        }
        Ok(picks)
    }

    /// Rewinds each verified session's `pos`, restores GDP rollback snapshots for
    /// sessions with partial acceptance, and settles all sessions' MTP KV caches in batch.
    fn commit_verified_prefixes_batched(
        &mut self,
        entries: &[PendingVerifyBatchEntry],
        accepted_counts: &[u32],
    ) -> CoreResult<()> {
        if entries.len() != accepted_counts.len() {
            return Err(CoreError::ShapeMismatch {
                field: "accepted counts",
                expected: entries.len() as u64,
                got: accepted_counts.len() as u64,
            });
        }
        for (entry, &accepted) in entries.iter().zip(accepted_counts) {
            if (accepted as usize) > entry.drafts.len() {
                return Err(CoreError::ShapeMismatch {
                    field: "accepted drafts",
                    expected: entry.drafts.len() as u64,
                    got: u64::from(accepted),
                });
            }
            if !self.sessions.contains_key(&entry.session) {
                return Err(CoreError::UnknownSession(entry.session));
            }
        }

        let prof = step_prof_level() >= 1;
        let t_rb = prof.then(Instant::now);
        let use_b1 = self.supports_gdp_b1();
        let snaps = self.gdp_snaps.as_ref();
        for (s_idx, (entry, &accepted)) in entries.iter().zip(accepted_counts).enumerate() {
            let kept = accepted as usize;
            let sess = self
                .sessions
                .get_mut(&entry.session)
                .ok_or(CoreError::UnknownSession(entry.session))?;
            sess.pos = entry.pos0 + 1 + accepted;
            if use_b1 && sess.gdp_b1_buf.is_some() {
                // Unified Anchored Deferred B1: ZERO rollback copies!
                sess.gdp_pending_tau = accepted;
                sess.gdp_read_bank ^= 1;
            } else if kept < entry.drafts.len() {
                let snaps = snaps.ok_or(CoreError::Unsupported {
                    what: "GDP rollback snapshots not allocated",
                    backend: "nemochonk",
                })?;
                let slot = s_idx * (snaps.depth as usize) + kept;
                for (live, blk_snap) in sess.gdp.iter().zip(snaps.blocks.iter()) {
                    blk_snap.restore_slot(self.backend.as_ref(), slot, live)?;
                }
            }
        }
        if let Some(t0) = t_rb {
            self.backend.sync()?;
            self.step_prof.cur_gdp_rollback_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let t_abs = prof.then(Instant::now);
        if let Some(mtp) = &mut self.mtp {
            let settle_entries: Vec<MtpSettleEntry<'_>> = entries
                .iter()
                .zip(accepted_counts)
                .map(|(entry, &accepted)| MtpSettleEntry {
                    session: entry.session,
                    row_start: entry.row_start,
                    verified_drafts: entry.drafts.as_slice(),
                    accepted,
                    drafted_steps: entry.drafted_steps,
                })
                .collect();
            mtp.settle_after_verify_batch(
                &settle_entries,
                self.scratch.final_hidden_all.view(),
                self.weights.tok_embeddings.view(),
            )?;
        }
        if let Some(t0) = t_abs {
            self.backend.sync()?;
            self.step_prof.cur_mtp_absorb_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_pg = prof.then(Instant::now);
        for (entry, &accepted) in entries.iter().zip(accepted_counts) {
            let kept = accepted as usize;
            let mut committed = Vec::with_capacity(1 + kept);
            committed.push(entry.first);
            committed.extend_from_slice(&entry.drafts[..kept]);
            self.append_session_tokens(entry.session, &committed)?;
            self.commit_session_span(entry.session, CommitBoundary::Step, LogitsSource::None)?;
        }
        if let Some(t0) = t_pg {
            self.backend.sync()?;
            self.step_prof.cur_page_sync_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(())
    }
}

/// Split-K factor for `moe_mxfp4_w1w2_fused` balancing SM saturation and partial-slot size.
/// Using `6` for `2..=16` rows matches single-session `MTP=3` (`rows=4`) reduction order
/// bit-exact while keeping wave tail imbalance low across all 48 SMs on GB10.
const fn fused_moe_k_splits(rows: u32) -> u32 {
    if rows <= 1 {
        MOE_W1W2_K_SPLITS_MAX
    } else if rows <= V8_BATCH_MAX_ROWS {
        6
    } else {
        2
    }
}

/// Maximum row count handled by our streaming 8-warp FP32-activation BF16 kernels.
const fn v8_row_limit(caps: FastCaps) -> u32 {
    if caps.batched_sessions {
        V8_BATCH_MAX_ROWS
    } else {
        4
    }
}

fn fast_linear(
    backend: &dyn Backend,
    caps: FastCaps,
    args: LinearArgs,
    x: DeviceView<'_>,
    x_bf16: DeviceView<'_>,
    w: DeviceView<'_>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    fast_linear_opt_mx8(backend, caps, args, x, x_bf16, w, None, out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "optional MXFP8 shadow dispatch mirrors fast_linear"
)]
fn fast_linear_opt_mx8(
    backend: &dyn Backend,
    caps: FastCaps,
    args: LinearArgs,
    x: DeviceView<'_>,
    x_bf16: DeviceView<'_>,
    w: DeviceView<'_>,
    mx8: Option<&ops::Mxfp8Weight>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    if args.rows <= v8_row_limit(caps)
        && let Some(mw) = mx8
    {
        ops::linear_mxfp8(backend, args, x, mw, out)
    } else if args.rows <= v8_row_limit(caps) && caps.linear_v8 {
        ops::linear_bf16_v8(backend, args, x, w, out)
    } else {
        ops::linear_bf16(backend, args, x, x_bf16, w, out)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "optional MXFP8 shadow + Track B prefill dispatch"
)]
fn fast_linear_mx8_scratch(
    backend: &dyn Backend,
    caps: FastCaps,
    args: LinearArgs,
    x: DeviceView<'_>,
    scratch: &Scratch,
    w: DeviceView<'_>,
    mx8: Option<&ops::Mxfp8Weight>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    if args.rows > v8_row_limit(caps)
        && caps.prefill_mx8
        && let Some(mw) = mx8
        && ops::linear_mxfp8_prefill(
            backend,
            args,
            x,
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
            scratch.y_bf16.view(),
            mw,
            out,
        )?
    {
        return Ok(());
    }
    fast_linear_opt_mx8(backend, caps, args, x, scratch.x_bf16.view(), w, mx8, out)
}

/// Fused Track B FFN (`w1_mx8 -> BF16 -> bf16_clamped_relu2_to_mxfp8_lt -> w2_mx8`) eliminating
/// `bf16_to_f32`, `clamped_relu2_f32`, and `ffn_hidden` FP32 DRAM traffic across all 32 Dense/Shared FFNs.
#[expect(
    clippy::too_many_arguments,
    reason = "fused MXFP8 FFN dimensions, weights, and scratch"
)]
fn try_ffn_relu2_mx8_prefill(
    backend: &dyn Backend,
    caps: FastCaps,
    rows: u32,
    in_dim: u32,
    hidden_dim: u32,
    clamp_scale: f32,
    x: DeviceView<'_>,
    prequant_ready: bool,
    scratch: &Scratch,
    mx8_w1: Option<&ops::Mxfp8Weight>,
    mx8_w2: Option<&ops::Mxfp8Weight>,
    out: DeviceView<'_>,
) -> CoreResult<bool> {
    if rows <= v8_row_limit(caps)
        || !caps.prefill_mx8
        || !caps.ffn_relu2_mx8
        || !ops::dense_prefill_mx8_enabled()
        || !in_dim.is_multiple_of(128)
        || !hidden_dim.is_multiple_of(128)
        || backend.as_blas().is_none()
    {
        return Ok(false);
    }
    let (Some(w1), Some(w2)) = (mx8_w1, mx8_w2) else {
        return Ok(false);
    };
    let (Some(w1_sf), Some(w2_sf)) = (w1.scale_lt.as_ref(), w2.scale_lt.as_ref()) else {
        return Ok(false);
    };
    let sf_rows = rows.div_ceil(128) * 128;
    let max_k = in_dim.max(hidden_dim);
    if scratch.x_fp8.len() < u64::from(rows) * u64::from(max_k)
        || scratch.x_scale_lt.len() < u64::from(sf_rows) * u64::from(max_k / 32)
        || scratch.y_bf16.len() < u64::from(rows) * u64::from(hidden_dim) * 2
    {
        return Ok(false);
    }
    if !prequant_ready {
        ops::quantize_f32_to_mxfp8_lt(
            backend,
            rows,
            in_dim,
            x,
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
    }
    if !ops::linear_mxfp8_prefill_bf16_out(
        backend,
        LinearArgs {
            rows,
            in_dim,
            out_dim: hidden_dim,
        },
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
        w1.data.view(),
        w1_sf.view(),
        scratch.y_bf16.view(),
    )? {
        return Ok(false);
    }
    ops::bf16_clamped_relu2_to_mxfp8_lt(
        backend,
        rows,
        hidden_dim,
        clamp_scale,
        scratch.y_bf16.view(),
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
    )?;
    ops::linear_mxfp8_prefill_prequant(
        backend,
        LinearArgs {
            rows,
            in_dim: hidden_dim,
            out_dim: in_dim,
        },
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
        w2.data.view(),
        w2_sf.view(),
        scratch.y_bf16.view(),
        out,
    )
}

/// Fused Track B GDP prefill:
/// 1. Single cuBLASLt MXFP8 GEMM `[q,k,v,gate]` (`18432` cols) -> BF16 `y_bf16` (zero `bf16_to_f32`).
/// 2. Single BF16 cuBLAS GEMM `[decay,beta]` (`96` cols) -> FP32 `gdp_q_raw`.
/// 3. Fused Conv1d+SiLU + Chunk-16 TF32 WY Prep + Conv State Update + 8-Warp WY Scan -> `gdp_rec_out`.
/// 4. Fused Gated RMSNorm (BF16 gate from `y_bf16`) -> MXFP8 E4M3 + 128x4 UE8M0 -> `wo` MXFP8 GEMM.
#[expect(
    clippy::too_many_arguments,
    reason = "fused Track B GDP prefill dimensions, weights, state, and scratch"
)]
fn try_run_gdp_fused_track_b(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    caps: FastCaps,
    rows: u32,
    gdp_idx: usize,
    w: &GdpWeights,
    st: &GdpSessionState,
    scratch: &Scratch,
    prequant_ready: bool,
) -> CoreResult<bool> {
    let d = cfg.dim;
    let g = &cfg.gdp;
    if rows < 32
        || !caps.prefill_mx8
        || !caps.gdp_wy_fused_conv
        || !ops::dense_prefill_mx8_enabled()
        || !ops::gdp_wy_enabled()
        || !d.is_multiple_of(128)
        || g.n_qk_heads != 24
        || g.n_v_heads != 24
        || g.qk_head_dim != 128
        || g.v_head_dim != 64
        || g.num_householder != 3
        || g.conv_kernel_size != 4
        || backend.as_blas().is_none()
    {
        return Ok(false);
    }
    let (Some(mx8_in), Some(mx8_wo), Some(wy)) = (&w.mx8_in, &w.mx8_wo, &scratch.gdp_wy) else {
        return Ok(false);
    };
    let (Some(in_sf), Some(wo_sf)) = (mx8_in.scale_lt.as_ref(), mx8_wo.scale_lt.as_ref()) else {
        return Ok(false);
    };
    // Verify `[decay, beta]` slices are contiguous in `w.w_in` (96 rows total).
    let (dec_off, dec_len) = w.w_in_slices[4];
    let (beta_off, beta_len) = w.w_in_slices[5];
    if dec_off + dec_len != beta_off {
        return Ok(false);
    }
    if scratch.y_bf16.len() < u64::from(rows) * 18432 * 2 {
        return Ok(false);
    }
    // 1. Single fused MXFP8 GEMM `[q,k,v,gate]` -> `y_bf16 [rows, 18432]`.
    if !prequant_ready {
        ops::quantize_f32_to_mxfp8_lt(
            backend,
            rows,
            d,
            scratch.normed.view(),
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
    }
    if !ops::linear_mxfp8_prefill_bf16_out(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: 18432,
        },
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
        mx8_in.data.view(),
        in_sf.view(),
        scratch.y_bf16.view(),
    )? {
        return Ok(false);
    }
    // 2. Single BF16 cuBLAS GEMM `[decay(24), beta(72)]` -> FP32 `gdp_q_raw [rows, 96]`.
    ops::f32_to_bf16(
        backend,
        rows * d,
        scratch.normed.view(),
        scratch.x_bf16.view(),
    )?;
    let w_dec_beta = w.w_in.slice(dec_off, dec_len + beta_len)?;
    if !ops::linear_bf16_precast(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: 96,
        },
        scratch.x_bf16.view(),
        w_dec_beta,
        scratch.gdp_q_raw.view(),
        0.0,
    )? {
        return Ok(false);
    }
    // 3. Fused Conv1d+SiLU + Chunk-16 TF32 WY Prep + State Update + 8-Warp WY Scan -> `gdp_rec_out`.
    let t_g0 = if prefill_prof_enabled() && rows >= 256 && gdp_idx == 0 {
        backend.sync()?;
        Some(Instant::now())
    } else {
        None
    };
    let wy_args = GdpWyArgs {
        rows,
        num_chunks: rows.div_ceil(16),
        eps: 1e-6,
        q_scale: (g.qk_head_dim as f32).powf(-0.5),
        t_off: 0,
        _pad: 0,
    };
    let wy_views = GdpWyFusedConvViews {
        qkvg_bf16: scratch.y_bf16.view(),
        q_conv1d: w.q_conv1d.view(),
        k_conv1d: w.k_conv1d.view(),
        v_conv1d: w.v_conv1d.view(),
        q_state: st.q_conv.view(),
        k_state: st.k_conv.view(),
        v_state: st.v_conv.view(),
        decay_beta: scratch.gdp_q_raw.view(),
        a_log: w.a_log.view(),
        dt_bias: w.dt_bias.view(),
        d_w: wy.d_w.view(),
        d_k_end_t: wy.d_k_end_t.view(),
        d_u_bar_t: wy.d_u_bar_t.view(),
        d_q_dec: wy.d_q_dec.view(),
        d_m_attn: wy.d_m_attn.view(),
        d_g_end: wy.d_g_end.view(),
        state: st.state.view(),
        out: scratch.gdp_rec_out.view(),
    };
    if caps.gdp_wy_v2 {
        ops::gdp_wy_chunk16_fused_conv_v2(backend, wy_args, &wy_views)?;
    } else {
        ops::gdp_wy_chunk16_fused_conv_bf16(backend, wy_args, &wy_views)?;
    }
    if let Some(tg) = t_g0 {
        backend.sync()?;
        tracing::info!(
            rows,
            gdp_wy_fused_ms = format_args!("{:.2}", tg.elapsed().as_secs_f64() * 1000.0),
            "NC_GDP_SCAN_BLK"
        );
    }
    // 4. Fused Gated RMSNorm (reading BF16 gate from `y_bf16`) -> MXFP8 E4M3 + 128x4 UE8M0 -> `wo` GEMM.
    ops::gdp_gated_rmsnorm_bf16gate_to_mxfp8_lt(
        backend,
        rows,
        18432,
        16896,
        cfg.norm_eps,
        &ops::GdpGatedMx8Views {
            rec_out: scratch.gdp_rec_out.view(),
            qkvg_bf16: scratch.y_bf16.view(),
            o_norm: w.o_norm.view(),
            dst_fp8: scratch.x_fp8.view(),
            dst_scale_lt: scratch.x_scale_lt.view(),
        },
    )?;
    if !ops::linear_mxfp8_prefill_prequant(
        backend,
        LinearArgs {
            rows,
            in_dim: 1536,
            out_dim: d,
        },
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
        mx8_wo.data.view(),
        wo_sf.view(),
        scratch.y_bf16.view(),
        scratch.mixer_out.view(),
    )? {
        // Fallback if cuBLASLt declined `wo` (extremely unlikely on Blackwell): recompute norm & BF16 GEMM.
        return Ok(false);
    }
    Ok(true)
}

/// Track B cuBLASLt MXFP8 prefill for GDP `[q, k, v, gate]` (quantizes `normed` once)
/// with exact 2-pass BF16 for `[decay, beta]`. Returns `Ok(true)` if handled.
#[expect(
    clippy::too_many_arguments,
    reason = "GDP input projection dimensions and scratch"
)]
fn try_gdp_in_mx8_prefill(
    backend: &dyn Backend,
    caps: FastCaps,
    rows: u32,
    d: u32,
    q_dim: u32,
    k_dim: u32,
    v_dim: u32,
    v_out: u32,
    nh: u32,
    nb: u32,
    w: &GdpWeights,
    scratch: &Scratch,
    prequant_ready: bool,
) -> CoreResult<bool> {
    if !caps.prefill_mx8
        || !ops::dense_prefill_mx8_enabled()
        || !d.is_multiple_of(128)
        || backend.as_blas().is_none()
    {
        return Ok(false);
    }
    let Some(ref mx8) = w.mx8_in else {
        return Ok(false);
    };
    let Some((wq_f, wq_s)) = mx8.slice_lt(0, q_dim)? else {
        return Ok(false);
    };
    let Some((wk_f, wk_s)) = mx8.slice_lt(q_dim, k_dim)? else {
        return Ok(false);
    };
    let Some((wv_f, wv_s)) = mx8.slice_lt(q_dim + k_dim, v_dim)? else {
        return Ok(false);
    };
    let Some((wg_f, wg_s)) = mx8.slice_lt(q_dim + k_dim + v_dim, v_out)? else {
        return Ok(false);
    };
    if !prequant_ready {
        ops::quantize_f32_to_mxfp8_lt(
            backend,
            rows,
            d,
            scratch.normed.view(),
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
    }
    if !ops::linear_mxfp8_prefill_prequant(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: q_dim,
        },
        scratch.x_fp8.view(),
        scratch.x_scale_lt.view(),
        wq_f,
        wq_s,
        scratch.y_bf16.view(),
        scratch.gdp_q_raw.view(),
    )? {
        return Ok(false);
    }
    for (out_dim, wf, ws, dst) in [
        (k_dim, wk_f, wk_s, scratch.gdp_k_raw.view()),
        (v_dim, wv_f, wv_s, scratch.gdp_v_raw.view()),
        (v_out, wg_f, wg_s, scratch.gdp_gate.view()),
    ] {
        let ok = ops::linear_mxfp8_prefill_prequant(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim,
            },
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
            wf,
            ws,
            scratch.y_bf16.view(),
            dst,
        )?;
        if !ok {
            return Ok(false);
        }
    }
    // Exact 2-pass BF16 (hi + lo residual) for decay & beta gates.
    ops::f32_to_bf16(
        backend,
        rows * d,
        scratch.normed.view(),
        scratch.x_bf16.view(),
    )?;
    if caps.prefill_fast
        && ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: nh,
            },
            scratch.x_bf16.view(),
            w.in_slice(4)?,
            scratch.gdp_decay.view(),
            0.0,
        )?
        && ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: nb,
            },
            scratch.x_bf16.view(),
            w.in_slice(5)?,
            scratch.gdp_beta.view(),
            0.0,
        )?
    {
        ops::f32_to_bf16_lo(
            backend,
            rows * d,
            scratch.normed.view(),
            scratch.x_bf16.view(),
        )?;
        let _ = ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: nh,
            },
            scratch.x_bf16.view(),
            w.in_slice(4)?,
            scratch.gdp_decay.view(),
            1.0,
        )?;
        let _ = ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: nb,
            },
            scratch.x_bf16.view(),
            w.in_slice(5)?,
            scratch.gdp_beta.view(),
            1.0,
        )?;
    } else {
        ops::linear_bf16_direct(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: nh,
            },
            scratch.normed.view(),
            w.in_slice(4)?,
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
            w.in_slice(5)?,
            scratch.gdp_beta.view(),
        )?;
    }
    Ok(true)
}

/// Track B cuBLASLt MXFP8 prefill for Sparse MQA `[q, k, v]` (quantizes `normed` once)
/// with exact BF16 for `idx_k`. Returns `Ok(true)` if handled.
#[expect(
    clippy::too_many_arguments,
    reason = "SMQA input projection dimensions and scratch"
)]
fn try_mqa_in_mx8_prefill(
    backend: &dyn Backend,
    caps: FastCaps,
    rows: u32,
    d: u32,
    q_dim: u32,
    kv_dim: u32,
    idx_d: u32,
    w: &SparseMqaWeights,
    scratch: &Scratch,
    prequant_ready: bool,
) -> CoreResult<bool> {
    if !caps.prefill_mx8
        || !ops::dense_prefill_mx8_enabled()
        || !d.is_multiple_of(128)
        || backend.as_blas().is_none()
    {
        return Ok(false);
    }
    let Some(ref mx8) = w.mx8_in else {
        return Ok(false);
    };
    let Some((wq_f, wq_s)) = mx8.slice_lt(0, q_dim)? else {
        return Ok(false);
    };
    let Some((wk_f, wk_s)) = mx8.slice_lt(q_dim, kv_dim)? else {
        return Ok(false);
    };
    let Some((wv_f, wv_s)) = mx8.slice_lt(q_dim + kv_dim, kv_dim)? else {
        return Ok(false);
    };
    if !prequant_ready {
        ops::quantize_f32_to_mxfp8_lt(
            backend,
            rows,
            d,
            scratch.normed.view(),
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
    }
    for (out_dim, wf, ws, dst) in [
        (q_dim, wq_f, wq_s, scratch.mqa_q.view()),
        (kv_dim, wk_f, wk_s, scratch.mqa_k.view()),
        (kv_dim, wv_f, wv_s, scratch.mqa_v.view()),
    ] {
        if !ops::linear_mxfp8_prefill_prequant(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim,
            },
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
            wf,
            ws,
            scratch.y_bf16.view(),
            dst,
        )? {
            return Ok(false);
        }
    }
    ops::linear_bf16(
        backend,
        LinearArgs {
            rows,
            in_dim: d,
            out_dim: idx_d,
        },
        scratch.normed.view(),
        scratch.x_bf16.view(),
        w.in_slice(3)?,
        scratch.idx_k.view(),
    )?;
    Ok(true)
}

fn fast_relu2_opt_mx8(
    backend: &dyn Backend,
    args: LinearRelu2Args,
    x: DeviceView<'_>,
    w: DeviceView<'_>,
    mx8: Option<&ops::Mxfp8Weight>,
    out: DeviceView<'_>,
) -> CoreResult<()> {
    if let Some(mw) = mx8 {
        ops::linear_mxfp8_relu2(backend, args, x, mw, out)
    } else {
        ops::linear_bf16_v8_relu2(backend, args, x, w, out)
    }
}

fn fast_wide_write_opt_mx8(
    backend: &dyn Backend,
    args: LinearWideWriteArgs,
    mx8: Option<&ops::Mxfp8Weight>,
    views: &LinearWideWriteViews<'_>,
) -> CoreResult<()> {
    if let Some(mw) = mx8 {
        ops::linear_mxfp8_wide_write(backend, args, mw, views)
    } else {
        ops::linear_bf16_v8_wide_write(backend, args, views)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper writes streams and optionally prefetches next block norm inputs in one pass"
)]
fn wide_write_or_prefetch_next(
    backend: &dyn Backend,
    caps: FastCaps,
    rows: u32,
    d: u32,
    num_streams: u32,
    max_forget: f32,
    eps: f32,
    update: DeviceView<'_>,
    extra_update: Option<DeviceView<'_>>,
    conn: &WideConnWeights,
    next_blk: Option<&BlockWeights>,
    scratch: &Scratch,
) -> CoreResult<bool> {
    if caps.wide_fused_rw
        && num_streams == 3
        && d == 3072
        && let Some(next) = next_blk
    {
        let (has_b, ra, na, oa, rb, nb, ob) = if let FfnWeights::Moe {
            weights: next_moe, ..
        } = &next.ffn
        {
            (
                1u32,
                next_moe.shortcut_read_logit.view(),
                next_moe.shortcut_pre_norm.view(),
                scratch.shortcut_normed.view(),
                Some(next.attn_conn.read_logit.view()),
                Some(next.attn_norm.view()),
                Some(scratch.normed.view()),
            )
        } else {
            (
                0u32,
                next.attn_conn.read_logit.view(),
                next.attn_norm.view(),
                scratch.normed.view(),
                None,
                None,
                None,
            )
        };
        ops::wide_write_and_dual_read_rmsnorm_bf16(
            backend,
            WideWrDualRdArgs {
                rows,
                hidden: d,
                has_extra: u32::from(extra_update.is_some()),
                has_b,
                max_forget,
                eps,
            },
            &WideWrDualRdViews {
                streams: scratch.streams.view(),
                update,
                extra_update,
                write_logit: conn.write_logit.view(),
                retention_logit: conn.retention_logit.view(),
                next_read_logit_a: ra,
                next_norm_w_a: na,
                next_out_a: oa,
                next_read_logit_b: rb,
                next_norm_w_b: nb,
                next_out_b: ob,
            },
        )?;
        return Ok(true);
    }
    ops::wide_write_f32(
        backend,
        rows,
        d,
        num_streams,
        max_forget,
        &WideWriteViews {
            streams: scratch.streams.view(),
            update,
            extra_update,
            write_logit: conn.write_logit.view(),
            retention_logit: conn.retention_logit.view(),
        },
    )?;
    Ok(false)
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
    pass: PassWindow<'_>,
    pre_read_ready: bool,
    prequant_ready: bool,
    next_blk: Option<&BlockWeights>,
) -> CoreResult<(bool, bool)> {
    let rows = pass.rows;
    let caps = pass.caps;
    let d = cfg.dim;
    let num_streams = cfg.wide_residual.num_residuals;
    let max_forget = cfg.wide_residual.max_forget;
    let eps = cfg.norm_eps;
    let bf16_streams = pass.stream_mode == WideStreamMode::Bf16Deferred;
    let sf_rows = rows.div_ceil(128) * 128;
    let mut next_pre_read = false;
    let mut next_prequant = false;
    let mut mixer_prequant_ready = prequant_ready;

    let can_mx8_mixer = caps.prefill_mx8
        && ops::dense_prefill_mx8_enabled()
        && d.is_multiple_of(128)
        && backend.as_blas().is_some();

    // Pre-mixer shortcut readout for MoE blocks MUST happen BEFORE the mixer writes to streams.
    // On prefill, `pre_read_ready == true` means the previous block's cross-layer fused wide_write
    // already computed `shortcut_normed` (for MoE) and `normed` (+ optional MXFP8-LT) in registers.
    let mut forked_moe_side = false;
    let mut mixer_normed_ready = pre_read_ready;
    if !pre_read_ready && bf16_streams {
        let (has_b, rb, nb, ob) = if let FfnWeights::Moe { weights: moe_w, .. } = &blk.ffn {
            (
                1u32,
                Some(moe_w.shortcut_read_logit.view()),
                Some(moe_w.shortcut_pre_norm.view()),
                Some(scratch.shortcut_normed.view()),
            )
        } else {
            (0u32, None, None, None)
        };
        let emit_mx8 = can_mx8_mixer
            && match &blk.mixer {
                MixerWeights::Gdp(w) => w.mx8_in.as_ref().is_some_and(|m| m.scale_lt.is_some()),
                MixerWeights::SparseMqa(w) => {
                    w.mx8_in.as_ref().is_some_and(|m| m.scale_lt.is_some())
                }
            };
        ops::wide_read_rmsnorm_bf16streams(
            backend,
            WideReadBf16StreamsArgs {
                rows,
                sf_rows,
                hidden: d,
                has_b,
                emit_mxfp8: u32::from(emit_mx8),
                write_a_f32: 1,
                eps,
                _pad: 0,
            },
            &WideReadBf16StreamsViews {
                streams_bf16: scratch.streams.view(),
                read_logit_a: blk.attn_conn.read_logit.view(),
                norm_w_a: blk.attn_norm.view(),
                out_a_f32: scratch.normed.view(),
                out_a_fp8: scratch.x_fp8.view(),
                out_a_scale_lt: scratch.x_scale_lt.view(),
                read_logit_b: rb,
                norm_w_b: nb,
                out_b_f32: ob,
            },
        )?;
        mixer_normed_ready = true;
        mixer_prequant_ready = emit_mx8;
    } else if !pre_read_ready && let FfnWeights::Moe { weights: moe_w, .. } = &blk.ffn {
        let will_fork = rows <= 4
            && caps.fused_mega
            && caps.linear_v8
            && moe_w.bank.compacted().is_some()
            && cfg.moe.as_ref().is_some_and(|moe| {
                moe.expert_latent_dim <= 768 && moe.expert_latent_dim.is_multiple_of(32)
            });
        if !will_fork && caps.wide_fused_rw && num_streams == 3 && d == 3072 {
            ops::wide_read_dual_rmsnorm_bf16(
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
                blk.attn_conn.read_logit.view(),
                blk.attn_norm.view(),
                scratch.normed.view(),
            )?;
            mixer_normed_ready = true;
        } else {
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
        // Architectural overlap: ShortcutMoE routed path depends ONLY on pre-mixer
        // `shortcut_normed` and uses 100%-disjoint scratch buffers from the mixer + shared
        // expert, so fork it onto the backend's side stream to overlap compute with DRAM reads.
        if will_fork {
            backend.fork()?;
            run_shortcut_moe_routed_fused(backend, cfg, moe_w, scratch, rows)?;
            backend.resume()?;
            forked_moe_side = true;
        }
    }

    // Mixer input readout + RMSNorm (already fused with shortcut readout on prefill MoE blocks).
    if !mixer_normed_ready {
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
    }

    // Mixer execution (fuses `wo` + in-place `wide_write` on decode when `fused_mega` is available
    // and no runtime abliteration edit applies to this block).
    let blk_ablat = pass
        .ablat
        .and_then(|rt| rt.block(spec.block_index).map(|w| (w, rt.meta.rank as u32)));
    let v8_lim = v8_row_limit(caps);
    let fused_mixer_ww = if rows <= v8_lim && caps.fused_mega && blk_ablat.is_none() {
        Some(&blk.attn_conn)
    } else {
        None
    };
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
                gdp_idx,
                &sess.gdp[gdp_idx],
                sess.gdp_b1_buf.as_ref().map(DeviceBuffer::view),
                gdp_snaps.map(|s| &s.blocks[gdp_idx]),
                scratch,
                pass,
                fused_mixer_ww,
                mixer_prequant_ready,
            )?;
        }
        MixerWeights::SparseMqa(mqa_w) => {
            let mqa_idx = spec.mqa_index.ok_or_else(|| CoreError::InvalidValue {
                key: "mqa_index",
                value: format!("block {} missing mqa_index", spec.block_index),
            })?;
            run_sparse_mqa(
                backend,
                cfg,
                mqa_w,
                &sess.mqa[mqa_idx],
                scratch,
                pass,
                SparseMqaOpts {
                    fused_ww: fused_mixer_ww,
                    prequant_ready: mixer_prequant_ready,
                },
            )?;
        }
    }

    let write_bf16_deferred_or_prefetch = |has_deferred_mixer: bool,
                                           ffn_update: DeviceView<'_>,
                                           ffn_extra: Option<DeviceView<'_>>,
                                           ffn_conn: &WideConnWeights|
     -> CoreResult<(bool, bool)> {
        let (has_a, has_b, emit_mx8, ra, na, rb, nb, ob) = if let Some(next) = next_blk {
            let next_mx8 = can_mx8_mixer
                && match &next.mixer {
                    MixerWeights::Gdp(w) => w.mx8_in.as_ref().is_some_and(|m| m.scale_lt.is_some()),
                    MixerWeights::SparseMqa(w) => {
                        w.mx8_in.as_ref().is_some_and(|m| m.scale_lt.is_some())
                    }
                };
            if let FfnWeights::Moe {
                weights: next_moe, ..
            } = &next.ffn
            {
                (
                    1u32,
                    1u32,
                    next_mx8,
                    Some(next.attn_conn.read_logit.view()),
                    Some(next.attn_norm.view()),
                    Some(next_moe.shortcut_read_logit.view()),
                    Some(next_moe.shortcut_pre_norm.view()),
                    Some(scratch.shortcut_normed.view()),
                )
            } else {
                (
                    1u32,
                    0u32,
                    next_mx8,
                    Some(next.attn_conn.read_logit.view()),
                    Some(next.attn_norm.view()),
                    None,
                    None,
                    None,
                )
            }
        } else {
            (0u32, 0u32, false, None, None, None, None, None)
        };
        ops::wide_write_deferred_dual_read_bf16streams(
            backend,
            WideWrDeferredBf16StreamsArgs {
                rows,
                sf_rows,
                hidden: d,
                has_deferred_mixer: u32::from(has_deferred_mixer),
                has_extra: u32::from(ffn_extra.is_some()),
                has_a,
                has_b,
                emit_mxfp8: u32::from(emit_mx8),
                max_forget,
                eps,
            },
            &WideWrDeferredBf16StreamsViews {
                streams_bf16: scratch.streams.view(),
                mix_update: scratch.mixer_out.view(),
                mix_write_logit: blk.attn_conn.write_logit.view(),
                mix_ret_logit: blk.attn_conn.retention_logit.view(),
                ffn_update,
                ffn_extra,
                ffn_write_logit: ffn_conn.write_logit.view(),
                ffn_ret_logit: ffn_conn.retention_logit.view(),
                next_read_logit_a: ra,
                next_norm_w_a: na,
                next_out_a_f32: scratch.normed.view(),
                next_out_a_fp8: scratch.x_fp8.view(),
                next_out_a_scale_lt: scratch.x_scale_lt.view(),
                next_read_logit_b: rb,
                next_norm_w_b: nb,
                next_out_b_f32: ob,
            },
        )?;
        Ok((has_a != 0, emit_mx8))
    };

    // Write mixer output into wide residual streams if not already fused into `wo`.
    // On BF16 prefill (`wide_defer`), skip writing `streams` before FFN: compute FFN input
    // MXFP8-LT directly in registers and combine both updates into a single store after FFN!
    let mut ffn_normed_ready = false;
    let mut ffn_prequant_ready = false;
    let mut mixer_deferred = false;
    if fused_mixer_ww.is_none() {
        if let Some((ab_w, ab_rank)) = blk_ablat {
            ops::abliterate_project_f32(
                backend,
                AbliterateProjectArgs {
                    rows,
                    dim: d,
                    rank: ab_rank,
                    has_extra: 0,
                    has_mask: 0,
                },
                &AbliterateProjectViews {
                    y: scratch.mixer_out.view(),
                    extra: None,
                    basis: ab_w.basis.view(),
                    strength: ab_w.strength.view(),
                    row_mask: None,
                },
            )?;
        }
        let next_ffn_rd = match &blk.ffn {
            FfnWeights::Dense { conn, norm, .. } | FfnWeights::Moe { conn, norm, .. } => {
                Some((conn.read_logit.view(), norm.view()))
            }
            FfnWeights::None => None,
        };
        if bf16_streams {
            if let Some((next_rd, next_norm)) = next_ffn_rd {
                let ffn_mx8_ok = can_mx8_mixer
                    && caps.ffn_relu2_mx8
                    && match &blk.ffn {
                        FfnWeights::Dense { weights, .. } => {
                            weights
                                .mx8_w1
                                .as_ref()
                                .is_some_and(|m| m.scale_lt.is_some())
                                && weights
                                    .mx8_w2
                                    .as_ref()
                                    .is_some_and(|m| m.scale_lt.is_some())
                        }
                        FfnWeights::Moe { weights, .. } => {
                            weights
                                .mx8_shared_w1
                                .as_ref()
                                .is_some_and(|m| m.scale_lt.is_some())
                                && weights
                                    .mx8_shared_w2
                                    .as_ref()
                                    .is_some_and(|m| m.scale_lt.is_some())
                        }
                        FfnWeights::None => false,
                    };
                ops::wide_defer_read_rmsnorm_mxfp8_lt_bf16streams(
                    backend,
                    WideDeferRdBf16StreamsArgs {
                        rows,
                        sf_rows,
                        hidden: d,
                        write_f32: u32::from(!ffn_mx8_ok),
                        max_forget,
                        eps,
                    },
                    &WideDeferRdBf16StreamsViews {
                        streams_bf16: scratch.streams.view(),
                        mixer_update: scratch.mixer_out.view(),
                        write_logit: blk.attn_conn.write_logit.view(),
                        retention_logit: blk.attn_conn.retention_logit.view(),
                        next_read_logit: next_rd,
                        next_norm_w: next_norm,
                        next_out_f32: scratch.normed.view(),
                        next_out_fp8: scratch.x_fp8.view(),
                        next_out_scale_lt: scratch.x_scale_lt.view(),
                    },
                )?;
                mixer_deferred = true;
                ffn_normed_ready = true;
                ffn_prequant_ready = ffn_mx8_ok;
            } else {
                (next_pre_read, next_prequant) = write_bf16_deferred_or_prefetch(
                    false,
                    scratch.mixer_out.view(),
                    None,
                    &blk.attn_conn,
                )?;
            }
        } else if caps.wide_fused_rw
            && num_streams == 3
            && d == 3072
            && let Some((next_rd, next_norm)) = next_ffn_rd
        {
            ops::wide_write_and_read_rmsnorm_bf16(
                backend,
                WideWrRdArgs {
                    rows,
                    hidden: d,
                    max_forget,
                    eps,
                },
                scratch.streams.view(),
                scratch.mixer_out.view(),
                blk.attn_conn.write_logit.view(),
                blk.attn_conn.retention_logit.view(),
                next_rd,
                next_norm,
                scratch.normed.view(),
            )?;
            ffn_normed_ready = true;
        } else {
            let cross_next = if matches!(blk.ffn, FfnWeights::None) {
                next_blk
            } else {
                None
            };
            next_pre_read = wide_write_or_prefetch_next(
                backend,
                caps,
                rows,
                d,
                num_streams,
                max_forget,
                eps,
                scratch.mixer_out.view(),
                None,
                &blk.attn_conn,
                cross_next,
                scratch,
            )?;
        }
    }

    // Feed-forward execution.
    match &blk.ffn {
        FfnWeights::None => {}
        FfnWeights::Dense {
            conn,
            norm,
            weights: dense_w,
        } => {
            if !ffn_normed_ready {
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
            }
            if rows <= v8_lim && caps.fused_mega && blk_ablat.is_none() {
                fast_relu2_opt_mx8(
                    backend,
                    LinearRelu2Args {
                        rows,
                        in_dim: d,
                        out_dim: cfg.hidden_dim,
                        clamp_scale: cfg.clamped_relu2_scale,
                    },
                    scratch.normed.view(),
                    dense_w.w1.view(),
                    dense_w.mx8_w1.as_ref(),
                    scratch.ffn_hidden.view(),
                )?;
                fast_wide_write_opt_mx8(
                    backend,
                    LinearWideWriteArgs {
                        rows,
                        in_dim: cfg.hidden_dim,
                        out_dim: d,
                        num_streams,
                        has_extra: 0,
                        max_forget,
                    },
                    dense_w.mx8_w2.as_ref(),
                    &LinearWideWriteViews {
                        x: scratch.ffn_hidden.view(),
                        w: dense_w.w2.view(),
                        streams: scratch.streams.view(),
                        extra_update: None,
                        write_logit: conn.write_logit.view(),
                        retention_logit: conn.retention_logit.view(),
                    },
                )?;
            } else {
                if !try_ffn_relu2_mx8_prefill(
                    backend,
                    caps,
                    rows,
                    d,
                    cfg.hidden_dim,
                    cfg.clamped_relu2_scale,
                    scratch.normed.view(),
                    ffn_prequant_ready,
                    scratch,
                    dense_w.mx8_w1.as_ref(),
                    dense_w.mx8_w2.as_ref(),
                    scratch.ffn_out.view(),
                )? {
                    fast_linear_mx8_scratch(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: cfg.hidden_dim,
                        },
                        scratch.normed.view(),
                        scratch,
                        dense_w.w1.view(),
                        dense_w.mx8_w1.as_ref(),
                        scratch.ffn_hidden.view(),
                    )?;
                    ops::clamped_relu2_f32(
                        backend,
                        rows * cfg.hidden_dim,
                        cfg.clamped_relu2_scale,
                        scratch.ffn_hidden.view(),
                        scratch.ffn_hidden.view(),
                    )?;
                    fast_linear_mx8_scratch(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: cfg.hidden_dim,
                            out_dim: d,
                        },
                        scratch.ffn_hidden.view(),
                        scratch,
                        dense_w.w2.view(),
                        dense_w.mx8_w2.as_ref(),
                        scratch.ffn_out.view(),
                    )?;
                }
                if let Some((ab_w, ab_rank)) = blk_ablat {
                    ops::abliterate_project_f32(
                        backend,
                        AbliterateProjectArgs {
                            rows,
                            dim: d,
                            rank: ab_rank,
                            has_extra: 0,
                            has_mask: 0,
                        },
                        &AbliterateProjectViews {
                            y: scratch.ffn_out.view(),
                            extra: None,
                            basis: ab_w.basis.view(),
                            strength: ab_w.strength.view(),
                            row_mask: None,
                        },
                    )?;
                }
                if bf16_streams {
                    (next_pre_read, next_prequant) = write_bf16_deferred_or_prefetch(
                        mixer_deferred,
                        scratch.ffn_out.view(),
                        None,
                        conn,
                    )?;
                } else {
                    next_pre_read = wide_write_or_prefetch_next(
                        backend,
                        caps,
                        rows,
                        d,
                        num_streams,
                        max_forget,
                        eps,
                        scratch.ffn_out.view(),
                        None,
                        conn,
                        next_blk,
                        scratch,
                    )?;
                }
            }
        }
        FfnWeights::Moe {
            conn,
            norm,
            weights: moe_w,
        } => {
            // Post-mixer FFN readout feeds the shared expert.
            if !ffn_normed_ready {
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
            }
            if forked_moe_side {
                let moe = cfg.moe.as_ref().expect("checked before fork");
                let eh = moe.expert_hidden_dim;
                let ld = moe.expert_latent_dim;
                // Shared expert on main stream while side stream finishes routed experts.
                fast_relu2_opt_mx8(
                    backend,
                    LinearRelu2Args {
                        rows,
                        in_dim: d,
                        out_dim: eh,
                        clamp_scale: cfg.clamped_relu2_scale,
                    },
                    scratch.normed.view(),
                    moe_w.shared_w1.view(),
                    moe_w.mx8_shared_w1.as_ref(),
                    scratch.ffn_hidden.view(),
                )?;
                fast_linear_opt_mx8(
                    backend,
                    caps,
                    LinearArgs {
                        rows,
                        in_dim: eh,
                        out_dim: d,
                    },
                    scratch.ffn_hidden.view(),
                    scratch.x_bf16.view(),
                    moe_w.shared_w2.view(),
                    moe_w.mx8_shared_w2.as_ref(),
                    scratch.ffn_out.view(),
                )?;
                backend.join()?;
                // L2-hot RMSNorm(moe_latent_out) -> up_proj + wide_write(+shared_out).
                ops::rmsnorm_bf16(
                    backend,
                    NormArgs { rows, dim: ld, eps },
                    scratch.moe_latent_out.view(),
                    moe_w.routed_expert_norm.view(),
                    scratch.moe_latent_normed.view(),
                )?;
                if let Some((ab_w, ab_rank)) = blk_ablat {
                    fast_linear(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: ld,
                            out_dim: d,
                        },
                        scratch.moe_latent_normed.view(),
                        scratch.x_bf16.view(),
                        moe_w.up_proj.view(),
                        scratch.moe_routed_out.view(),
                    )?;
                    ops::abliterate_project_f32(
                        backend,
                        AbliterateProjectArgs {
                            rows,
                            dim: d,
                            rank: ab_rank,
                            has_extra: 1,
                            has_mask: 0,
                        },
                        &AbliterateProjectViews {
                            y: scratch.moe_routed_out.view(),
                            extra: Some(scratch.ffn_out.view()),
                            basis: ab_w.basis.view(),
                            strength: ab_w.strength.view(),
                            row_mask: None,
                        },
                    )?;
                    ops::wide_write_f32(
                        backend,
                        rows,
                        d,
                        num_streams,
                        max_forget,
                        &WideWriteViews {
                            streams: scratch.streams.view(),
                            update: scratch.moe_routed_out.view(),
                            extra_update: None,
                            write_logit: conn.write_logit.view(),
                            retention_logit: conn.retention_logit.view(),
                        },
                    )?;
                } else {
                    ops::linear_bf16_v8_wide_write(
                        backend,
                        LinearWideWriteArgs {
                            rows,
                            in_dim: ld,
                            out_dim: d,
                            num_streams,
                            has_extra: 1,
                            max_forget,
                        },
                        &LinearWideWriteViews {
                            x: scratch.moe_latent_normed.view(),
                            w: moe_w.up_proj.view(),
                            streams: scratch.streams.view(),
                            extra_update: Some(scratch.ffn_out.view()),
                            write_logit: conn.write_logit.view(),
                            retention_logit: conn.retention_logit.view(),
                        },
                    )?;
                }
            } else {
                run_shortcut_moe(backend, cfg, moe_w, scratch, rows, caps, ffn_prequant_ready)?;
                let extra = if let Some((ab_w, ab_rank)) = blk_ablat {
                    ops::abliterate_project_f32(
                        backend,
                        AbliterateProjectArgs {
                            rows,
                            dim: d,
                            rank: ab_rank,
                            has_extra: 1,
                            has_mask: 0,
                        },
                        &AbliterateProjectViews {
                            y: scratch.moe_routed_out.view(),
                            extra: Some(scratch.ffn_out.view()),
                            basis: ab_w.basis.view(),
                            strength: ab_w.strength.view(),
                            row_mask: None,
                        },
                    )?;
                    None
                } else {
                    Some(scratch.ffn_out.view())
                };
                if bf16_streams {
                    (next_pre_read, next_prequant) = write_bf16_deferred_or_prefetch(
                        mixer_deferred,
                        scratch.moe_routed_out.view(),
                        extra,
                        conn,
                    )?;
                } else {
                    next_pre_read = wide_write_or_prefetch_next(
                        backend,
                        caps,
                        rows,
                        d,
                        num_streams,
                        max_forget,
                        eps,
                        scratch.moe_routed_out.view(),
                        extra,
                        conn,
                        next_blk,
                        scratch,
                    )?;
                }
            }
        }
    }

    Ok((next_pre_read, next_prequant))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal mixer helper forwards borrowed weights, state, snapshots, and optional fused wide-write target"
)]
fn run_gdp(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &GdpWeights,
    gdp_idx: usize,
    st: &GdpSessionState,
    b1_buf: Option<DeviceView<'_>>,
    snap_target: Option<&GdpBlockSnaps>,
    scratch: &Scratch,
    pass: PassWindow<'_>,
    fused_ww: Option<&WideConnWeights>,
    prequant_ready: bool,
) -> CoreResult<()> {
    let rows = pass.rows;
    let caps = pass.caps;
    let d = cfg.dim;
    let g = &cfg.gdp;
    let q_dim = g.n_qk_heads * g.qk_head_dim;
    let k_dim = q_dim * g.num_householder;
    let v_out = g.n_v_heads * g.v_head_dim;
    let v_dim = v_out * g.num_householder;
    let nh = g.n_v_heads;
    let nb = nh * g.num_householder;

    if snap_target.is_none()
        && !pass.use_gdp_b1
        && fused_ww.is_none()
        && try_run_gdp_fused_track_b(
            backend,
            cfg,
            caps,
            rows,
            gdp_idx,
            w,
            st,
            scratch,
            prequant_ready,
        )?
    {
        return Ok(());
    }

    if rows <= v8_row_limit(caps) && caps.linear_v8 {
        let split6_args = LinearSplit6Args {
            rows,
            in_dim: d,
            d0: q_dim,
            d1: k_dim,
            d2: v_dim,
            d3: v_out,
            d4: nh,
            d5: nb,
        };
        let split6_views = Split6Views {
            o0: scratch.gdp_q_raw.view(),
            o1: scratch.gdp_k_raw.view(),
            o2: scratch.gdp_v_raw.view(),
            o3: scratch.gdp_gate.view(),
            o4: scratch.gdp_decay.view(),
            o5: scratch.gdp_beta.view(),
        };
        if let Some(mx8) = &w.mx8_in {
            ops::linear_mxfp8_split6(
                backend,
                split6_args,
                scratch.normed.view(),
                mx8,
                w.w_in.view(),
                &split6_views,
            )?;
        } else {
            ops::decode_split6(
                backend,
                split6_args,
                scratch.normed.view(),
                w.w_in.view(),
                w.decode_in.as_ref(),
                &split6_views,
            )?;
        }
    } else if try_gdp_in_mx8_prefill(
        backend,
        caps,
        rows,
        d,
        q_dim,
        k_dim,
        v_dim,
        v_out,
        nh,
        nb,
        w,
        scratch,
        prequant_ready,
    )? {
        // Done via Track B cuBLASLt MXFP8 + exact 2-pass BF16 decay/beta.
    } else {
        let can_precast = rows >= ops::BLAS_MIN_ROWS && backend.as_blas().is_some();
        let mut precast_ok = false;
        if can_precast {
            let elems = rows * d;
            ops::f32_to_bf16(backend, elems, scratch.normed.view(), scratch.x_bf16.view())?;
            precast_ok = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(0)?,
                scratch.gdp_q_raw.view(),
                0.0,
            )?;
        }
        if precast_ok {
            let ok1 = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: k_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(1)?,
                scratch.gdp_k_raw.view(),
                0.0,
            )?;
            let ok2 = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: v_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(2)?,
                scratch.gdp_v_raw.view(),
                0.0,
            )?;
            let ok3 = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: v_out,
                },
                scratch.x_bf16.view(),
                w.in_slice(3)?,
                scratch.gdp_gate.view(),
                0.0,
            )?;
            if !ok1 {
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: k_dim,
                    },
                    scratch.normed.view(),
                    w.in_slice(1)?,
                    scratch.gdp_k_raw.view(),
                )?;
            }
            if !ok2 {
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: v_dim,
                    },
                    scratch.normed.view(),
                    w.in_slice(2)?,
                    scratch.gdp_v_raw.view(),
                )?;
            }
            if !ok3 {
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: v_out,
                    },
                    scratch.normed.view(),
                    w.in_slice(3)?,
                    scratch.gdp_gate.view(),
                )?;
            }
            // Exact 2-pass BF16 (hi + lo residual) cuBLAS GEMM for decay & beta gates.
            if caps.prefill_fast
                && ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(4)?,
                    scratch.gdp_decay.view(),
                    0.0,
                )?
                && ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nb,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                    0.0,
                )?
            {
                ops::f32_to_bf16_lo(
                    backend,
                    rows * d,
                    scratch.normed.view(),
                    scratch.x_bf16.view(),
                )?;
                let _ = ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(4)?,
                    scratch.gdp_decay.view(),
                    1.0,
                )?;
                let _ = ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nb,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                    1.0,
                )?;
            } else {
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.normed.view(),
                    w.in_slice(4)?,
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
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                )?;
            }
        } else {
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(0)?,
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
                w.in_slice(1)?,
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
                w.in_slice(2)?,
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
                w.in_slice(3)?,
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
                w.in_slice(4)?,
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
                w.in_slice(5)?,
                scratch.gdp_beta.view(),
            )?;
        }
    }

    let save_snaps = u32::from(snap_target.is_some() && rows > 1);
    if pass.use_gdp_b1
        && let Some(b1) = b1_buf
    {
        let (conv_total, layer_floats) = gdp_b1_layout(cfg);
        let num_gdp = cfg.num_gdp_blocks as u32;
        ops::gdp_conv1d_silu_qkv_b1(
            backend,
            GdpConvB1Args {
                rows,
                q_channels: q_dim,
                k_channels: k_dim,
                v_channels: v_dim,
                kernel_size: g.conv_kernel_size,
                gdp_idx: gdp_idx as u32,
                num_gdp_blocks: num_gdp,
                max_depth: pass.gdp_b1_depth,
                layer_floats,
            },
            &GdpConvB1Views {
                ctrl: scratch.gdp_b1_ctrl.view(),
                q_src: scratch.gdp_q_raw.view(),
                k_src: scratch.gdp_k_raw.view(),
                v_src: scratch.gdp_v_raw.view(),
                q_w: w.q_conv1d.view(),
                k_w: w.k_conv1d.view(),
                v_w: w.v_conv1d.view(),
                q_state: st.q_conv.view(),
                k_state: st.k_conv.view(),
                v_state: st.v_conv.view(),
                q_dst: scratch.gdp_q.view(),
                k_dst: scratch.gdp_k.view(),
                v_dst: scratch.gdp_v.view(),
                b1_buf: b1,
            },
        )?;
        ops::gdp_recurrence_b1(
            backend,
            GdpRecB1Args {
                rows,
                n_heads: g.n_v_heads,
                qk_dim: g.qk_head_dim,
                v_dim: g.v_head_dim,
                num_householder: g.num_householder,
                gdp_idx: gdp_idx as u32,
                num_gdp_blocks: num_gdp,
                max_depth: pass.gdp_b1_depth,
                conv_total,
                layer_floats,
                eps: 1e-6,
                q_scale: (g.qk_head_dim as f32).powf(-0.5),
            },
            &GdpRecB1Views {
                ctrl: scratch.gdp_b1_ctrl.view(),
                q: scratch.gdp_q.view(),
                k: scratch.gdp_k.view(),
                v: scratch.gdp_v.view(),
                decay_in: scratch.gdp_decay.view(),
                beta_in: scratch.gdp_beta.view(),
                a_log: w.a_log.view(),
                dt_bias: w.dt_bias.view(),
                state: st.state.view(),
                b1_buf: b1,
                out: scratch.gdp_rec_out.view(),
            },
        )?;
    } else if caps.prefill_fast
        && save_snaps == 0
        && rows > v8_row_limit(caps)
        && g.qk_head_dim == 128
        && g.num_householder == 3
    {
        ops::gdp_conv1d_silu_qkv_prefill(
            backend,
            GdpConvQkvSnapArgs {
                rows,
                q_channels: q_dim,
                k_channels: k_dim,
                v_channels: v_dim,
                kernel_size: g.conv_kernel_size,
                save_snaps: 0,
            },
            &GdpConvQkvPrefillViews {
                q_src: scratch.gdp_q_raw.view(),
                k_src: scratch.gdp_k_raw.view(),
                v_src: scratch.gdp_v_raw.view(),
                q_w: w.q_conv1d.view(),
                k_w: w.k_conv1d.view(),
                v_w: w.v_conv1d.view(),
                q_state: st.q_conv.view(),
                k_state: st.k_conv.view(),
                v_state: st.v_conv.view(),
                q_dst: scratch.gdp_q.view(),
                k_dst: scratch.gdp_k.view(),
                v_dst: scratch.gdp_v.view(),
            },
        )?;
        let t_g0 = if prefill_prof_enabled() && rows >= 256 && gdp_idx == 0 {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        if caps.gdp_wy_prefill
            && ops::gdp_wy_enabled()
            && rows >= 32
            && g.n_v_heads == 24
            && g.qk_head_dim == 128
            && g.v_head_dim == 64
            && g.num_householder == 3
            && let Some(wy) = &scratch.gdp_wy
        {
            ops::gdp_wy_chunk16(
                backend,
                GdpWyArgs {
                    rows,
                    num_chunks: rows.div_ceil(16),
                    eps: 1e-6,
                    q_scale: (g.qk_head_dim as f32).powf(-0.5),
                    t_off: 0,
                    _pad: 0,
                },
                &GdpWyViews {
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    v: scratch.gdp_v.view(),
                    decay_in: scratch.gdp_decay.view(),
                    beta_in: scratch.gdp_beta.view(),
                    a_log: w.a_log.view(),
                    dt_bias: w.dt_bias.view(),
                    d_w: wy.d_w.view(),
                    d_k_end_t: wy.d_k_end_t.view(),
                    d_u_bar_t: wy.d_u_bar_t.view(),
                    d_q_dec: wy.d_q_dec.view(),
                    d_m_attn: wy.d_m_attn.view(),
                    d_g_end: wy.d_g_end.view(),
                    state: st.state.view(),
                    out: scratch.gdp_rec_out.view(),
                },
            )?;
            if let Some(tg) = t_g0 {
                backend.sync()?;
                tracing::info!(
                    rows,
                    gdp_wy_ms = format_args!("{:.2}", tg.elapsed().as_secs_f64() * 1000.0),
                    "NC_GDP_SCAN_BLK"
                );
            }
        } else {
            ops::gdp_prefill_prep(
                backend,
                GdpPrefillPrepArgs {
                    rows,
                    n_heads: g.n_v_heads,
                    eps: 1e-6,
                    q_scale: (g.qk_head_dim as f32).powf(-0.5),
                },
                &GdpPrefillPrepViews {
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    decay_in: scratch.gdp_decay.view(),
                    beta_in: scratch.gdp_beta.view(),
                    a_log: w.a_log.view(),
                    dt_bias: w.dt_bias.view(),
                    gram_out: scratch.gdp_gram.view(),
                },
            )?;
            ops::gdp_prefill_scan(
                backend,
                GdpPrefillScanArgs {
                    rows,
                    n_heads: g.n_v_heads,
                    v_dim: g.v_head_dim,
                },
                &GdpPrefillScanViews {
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    v: scratch.gdp_v.view(),
                    gram: scratch.gdp_gram.view(),
                    state: st.state.view(),
                    out: scratch.gdp_rec_out.view(),
                },
            )?;
            if let Some(tg) = t_g0 {
                backend.sync()?;
                tracing::info!(
                    rows,
                    gdp_scalar_ms = format_args!("{:.2}", tg.elapsed().as_secs_f64() * 1000.0),
                    "NC_GDP_SCAN_BLK"
                );
            }
        }
    } else if caps.gdp_fused_snap {
        let (q_snaps, k_snaps, v_snaps, state_snaps) = match snap_target {
            Some(s) if save_snaps != 0 => (
                s.q_conv.view(),
                s.k_conv.view(),
                s.v_conv.view(),
                s.state.view(),
            ),
            _ => (
                st.q_conv.view(),
                st.k_conv.view(),
                st.v_conv.view(),
                st.state.view(),
            ),
        };
        ops::gdp_conv1d_silu_qkv_snap(
            backend,
            GdpConvQkvSnapArgs {
                rows,
                q_channels: q_dim,
                k_channels: k_dim,
                v_channels: v_dim,
                kernel_size: g.conv_kernel_size,
                save_snaps,
            },
            &GdpConvQkvSnapViews {
                q_src: scratch.gdp_q_raw.view(),
                k_src: scratch.gdp_k_raw.view(),
                v_src: scratch.gdp_v_raw.view(),
                q_w: w.q_conv1d.view(),
                k_w: w.k_conv1d.view(),
                v_w: w.v_conv1d.view(),
                q_state: st.q_conv.view(),
                k_state: st.k_conv.view(),
                v_state: st.v_conv.view(),
                q_dst: scratch.gdp_q.view(),
                k_dst: scratch.gdp_k.view(),
                v_dst: scratch.gdp_v.view(),
                q_snaps,
                k_snaps,
                v_snaps,
            },
        )?;
        ops::gdp_recurrence_snap(
            backend,
            GdpRecSnapArgs {
                rows,
                n_heads: g.n_v_heads,
                qk_dim: g.qk_head_dim,
                v_dim: g.v_head_dim,
                num_householder: g.num_householder,
                save_snaps,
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
            state_snaps,
        )?;
    } else if let Some(blk_snap) = snap_target
        && rows > 1
    {
        // Fallback path for backends without fused snapshot kernels.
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
                blk_snap.capture_slot(backend, r as usize, st)?;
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

    if let Some(conn) = fused_ww {
        fast_wide_write_opt_mx8(
            backend,
            LinearWideWriteArgs {
                rows,
                in_dim: v_out,
                out_dim: d,
                num_streams: cfg.wide_residual.num_residuals,
                has_extra: 0,
                max_forget: cfg.wide_residual.max_forget,
            },
            w.mx8_wo.as_ref(),
            &LinearWideWriteViews {
                x: scratch.gdp_norm_out.view(),
                w: w.wo.view(),
                streams: scratch.streams.view(),
                extra_update: None,
                write_logit: conn.write_logit.view(),
                retention_logit: conn.retention_logit.view(),
            },
        )
    } else {
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: v_out,
                out_dim: d,
            },
            scratch.gdp_norm_out.view(),
            scratch,
            w.wo.view(),
            w.mx8_wo.as_ref(),
            scratch.mixer_out.view(),
        )
    }
}

#[derive(Clone, Copy)]
struct SparseMqaOpts<'a> {
    fused_ww: Option<&'a WideConnWeights>,
    prequant_ready: bool,
}

fn run_sparse_mqa(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &SparseMqaWeights,
    st: &MqaSessionState,
    scratch: &Scratch,
    pass: PassWindow<'_>,
    opts: SparseMqaOpts<'_>,
) -> CoreResult<()> {
    let SparseMqaOpts {
        fused_ww,
        prequant_ready,
    } = opts;
    let PassWindow {
        rows,
        pos0,
        kv_cap,
        caps,
        use_pos_dev,
        graph_dsa_dpos,
        use_gdp_b1: _,
        gdp_b1_depth: _,
        stream_mode: _,
        ablat: _,
    } = pass;
    let dsa = cfg.dsa.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "dsa".to_owned(),
    })?;
    let d = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;

    // 1. Project Q, K, V, and indexer K (fused 4-way launch on decode; shared BF16 cast on prefill).
    if rows <= v8_row_limit(caps) && caps.linear_v8 {
        let split4_args = LinearSplit4Args {
            rows,
            in_dim: d,
            d0: q_dim,
            d1: kv_dim,
            d2: kv_dim,
            d3: dsa.head_dim,
        };
        let split4_views = Split4Views {
            o0: scratch.mqa_q.view(),
            o1: scratch.mqa_k.view(),
            o2: scratch.mqa_v.view(),
            o3: scratch.idx_k.view(),
        };
        if let Some(mx8) = &w.mx8_in {
            ops::linear_mxfp8_split4(
                backend,
                split4_args,
                scratch.normed.view(),
                mx8,
                w.w_in.view(),
                &split4_views,
            )?;
        } else {
            ops::linear_bf16_split4(
                backend,
                split4_args,
                scratch.normed.view(),
                w.w_in.view(),
                &split4_views,
            )?;
        }
    } else if try_mqa_in_mx8_prefill(
        backend,
        caps,
        rows,
        d,
        q_dim,
        kv_dim,
        dsa.head_dim,
        w,
        scratch,
        prequant_ready,
    )? {
        // Done via Track B cuBLASLt MXFP8 + exact BF16 idx_k.
    } else {
        let mut precast_ok = false;
        if rows >= ops::BLAS_MIN_ROWS && backend.as_blas().is_some() {
            ops::f32_to_bf16(
                backend,
                rows * d,
                scratch.normed.view(),
                scratch.x_bf16.view(),
            )?;
            precast_ok = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(0)?,
                scratch.mqa_q.view(),
                0.0,
            )?;
        }
        if precast_ok {
            for (slice_idx, out_dim, dst) in [
                (1usize, kv_dim, scratch.mqa_k.view()),
                (2usize, kv_dim, scratch.mqa_v.view()),
                (3usize, dsa.head_dim, scratch.idx_k.view()),
            ] {
                if !ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(slice_idx)?,
                    dst,
                    0.0,
                )? {
                    ops::linear_bf16_direct(
                        backend,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim,
                        },
                        scratch.normed.view(),
                        w.in_slice(slice_idx)?,
                        dst,
                    )?;
                }
            }
        } else {
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(0)?,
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
                w.in_slice(1)?,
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
                w.in_slice(2)?,
                scratch.mqa_v.view(),
            )?;
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: dsa.head_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(3)?,
                scratch.idx_k.view(),
            )?;
        }
    }

    // 2. Append FP8 KV rows and indexer K rows (device-position variants inside graphs).
    if use_pos_dev {
        ops::mqa_fp8_kv_write_dpos(
            backend,
            KvWriteDposArgs {
                rows,
                head_dim: cfg.head_dim,
                kv_cap,
                pos_offset: 0,
                eps: 0.0,
                amax_floor: 0.0,
            },
            scratch.mqa_k.view(),
            scratch.mqa_v.view(),
            scratch.pos_dev.view(),
            st.kv_cache.view(),
        )?;
        ops::idx_k_cache_write_dpos(
            backend,
            KvWriteDposArgs {
                rows,
                head_dim: dsa.head_dim,
                kv_cap,
                pos_offset: 0,
                eps: dsa.norm_eps,
                amax_floor: DSA_IDX_AMAX_FLOOR,
            },
            scratch.idx_k.view(),
            w.indexer.k_norm_w.view(),
            w.indexer.k_norm_b.view(),
            scratch.pos_dev.view(),
            st.idx_k_cache.view(),
        )?;
    } else {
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
    }

    // 3. Score + top-k select only when at least one row has `seq_len > topk`.
    // Sub-chunked to `IDX_SCORE_CHUNK_ROWS` rows so `idx_scores` never exceeds 128 MiB at 1M context.
    let seq_len_max = pos0 + rows;
    if use_pos_dev && graph_dsa_dpos {
        let scores = scratch
            .idx_scores
            .as_ref()
            .ok_or_else(|| CoreError::InvalidValue {
                key: "idx_scores",
                value: "indexer score scratch was not allocated for graphed dpos".to_owned(),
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
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads * dsa.head_dim,
            },
            scratch.idx_q_in.view(),
            scratch,
            w.indexer.wq_b.view(),
            w.indexer.mx8_wq_b.as_ref(),
            scratch.idx_q.view(),
        )?;
        fast_linear(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads,
            },
            scratch.normed.view(),
            scratch.x_bf16.view(),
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
        ops::idx_scores_and_topk_dpos(
            backend,
            IdxDposArgs {
                rows,
                n_heads: dsa.n_heads,
                head_dim: dsa.head_dim,
                topk: dsa.topk,
                score_stride: kv_cap,
            },
            &ops::IdxDposViews {
                pos_dev: scratch.pos_dev.view(),
                q_fp8: scratch.idx_q_fp8.view(),
                weights: scratch.idx_w_scaled.view(),
                k_cache: st.idx_k_cache.view(),
                scores: scores.view(),
                topk_out: scratch.idx_topk.view(),
            },
        )?;
    } else if !use_pos_dev && seq_len_max > dsa.topk {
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
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads * dsa.head_dim,
            },
            scratch.idx_q_in.view(),
            scratch,
            w.indexer.wq_b.view(),
            w.indexer.mx8_wq_b.as_ref(),
            scratch.idx_q.view(),
        )?;
        fast_linear(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads,
            },
            scratch.normed.view(),
            scratch.x_bf16.view(),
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

        if caps.dsa_prefill_v2
            && rows > 4
            && dsa.n_heads == 4
            && dsa.head_dim == 128
            && dsa.topk == 2048
            && let (Some(cand), Some(eq_keys), Some(meta)) = (
                scratch.dsa_pf_cand.as_ref(),
                scratch.dsa_pf_eq_keys.as_ref(),
                scratch.dsa_pf_meta.as_ref(),
            )
        {
            ops::dsa_prefill_score_topk_v2(
                backend,
                rows,
                pos0,
                dsa.topk,
                &ops::DsaPfViews {
                    q_fp8: scratch.idx_q_fp8.view(),
                    weights: scratch.idx_w_scaled.view(),
                    idx_k_cache: st.idx_k_cache.view(),
                    score_scratch: scores.view(),
                    cand_buf: cand.view(),
                    eq_keys: eq_keys.view(),
                    meta_buf: meta.view(),
                    topk_out: scratch.idx_topk.view(),
                },
            )?;
        } else {
            let chunk_rows = idx_score_chunk_rows(seq_len_max);
            let mut done = dsa.topk.saturating_sub(pos0);
            while done < rows {
                let cr = (rows - done).min(chunk_rows);
                let q_off = u64::from(done) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
                let q_len = u64::from(cr) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
                let w_off = u64::from(done) * u64::from(dsa.n_heads) * 4;
                let w_len = u64::from(cr) * u64::from(dsa.n_heads) * 4;
                let topk_off = u64::from(done) * u64::from(dsa.topk) * 4;
                let topk_len = u64::from(cr) * u64::from(dsa.topk) * 4;
                let c_stride = pos0 + done + cr;
                let score_args = IdxScoresArgs {
                    rows: cr,
                    n_heads: dsa.n_heads,
                    head_dim: dsa.head_dim,
                    pos0: pos0 + done,
                    score_stride: c_stride,
                };
                if caps.prefill_fast && cr >= 16 && dsa.head_dim == 128 && dsa.n_heads <= 16 {
                    ops::idx_scores_tc(
                        backend,
                        score_args,
                        scratch.idx_q_fp8.slice(q_off, q_len)?,
                        scratch.idx_w_scaled.slice(w_off, w_len)?,
                        st.idx_k_cache.view(),
                        scores.view(),
                    )?;
                } else {
                    ops::idx_scores(
                        backend,
                        score_args,
                        scratch.idx_q_fp8.slice(q_off, q_len)?,
                        scratch.idx_w_scaled.slice(w_off, w_len)?,
                        st.idx_k_cache.view(),
                        scores.view(),
                    )?;
                }
                let topk_args = IdxTopkArgs {
                    rows: cr,
                    pos0: pos0 + done,
                    score_stride: c_stride,
                    topk: dsa.topk,
                };
                let topk_dst = scratch.idx_topk.slice(topk_off, topk_len)?;
                if c_stride > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                    let hist =
                        scratch
                            .idx_mb_hist
                            .as_ref()
                            .ok_or_else(|| CoreError::InvalidValue {
                                key: "idx_mb_hist",
                                value: "multi-block topk histogram was not allocated".to_owned(),
                            })?;
                    let meta =
                        scratch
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
    }

    // 4. Sparse / dense FP8 MQA attention (shared-KV cooperative decode kernel when supported;
    //    shared-KV BF16 Tensor-Core prefill kernel for multi-token prefill passes).
    let scale = (cfg.head_dim as f32).powf(-0.5);
    let max_keys = seq_len_max.min(dsa.topk);
    if caps.mqa_sharedkv && rows <= 4 && cfg.n_heads == 16 && cfg.head_dim == 256 {
        ops::mqa_sharedkv_splitk(
            backend,
            MqaSharedKvArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                pos0,
                topk: dsa.topk,
                use_pos_dev: u32::from(use_pos_dev),
                pos_offset: 0,
                scale,
            },
            ops::MqaPositions::Single(scratch.pos_dev.view()),
            true,
            &MqaSplitkViews {
                q: scratch.mqa_q.view(),
                kv_cache: st.kv_cache.view(),
                topk_indices: scratch.idx_topk.view(),
                partial_acc: scratch.mqa_splitk_acc.view(),
                partial_ml: scratch.mqa_splitk_ml.view(),
                out: scratch.mqa_attn_out.view(),
            },
        )?;
    } else if (caps.mqa_dense_bq4 || caps.mqa_dense_bq3)
        && rows > 4
        && seq_len_max <= dsa.topk
        && cfg.n_heads == 16
        && cfg.head_dim == 256
    {
        let dense_args = MqaAttnArgs {
            rows,
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            pos0,
            topk: dsa.topk,
            scale,
        };
        if caps.mqa_dense_bq4 {
            ops::mqa_fp8_attn_dense_bq4(
                backend,
                dense_args,
                scratch.mqa_q.view(),
                st.kv_cache.view(),
                scratch.mqa_attn_out.view(),
            )?;
        } else {
            ops::mqa_fp8_attn_dense_bq3(
                backend,
                dense_args,
                scratch.mqa_q.view(),
                st.kv_cache.view(),
                scratch.mqa_attn_out.view(),
            )?;
        }
    } else if caps.mqa_prefill_tc_v2 && rows > 4 && cfg.n_heads == 16 && cfg.head_dim == 256 {
        let dense_rows = if (caps.mqa_dense_bq4 || caps.mqa_dense_bq3) && pos0 < dsa.topk {
            (dsa.topk - pos0).min(rows)
        } else {
            0
        };
        if dense_rows > 0 {
            let dense_args = MqaAttnArgs {
                rows: dense_rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                pos0,
                topk: dsa.topk,
                scale,
            };
            if caps.mqa_dense_bq4 {
                ops::mqa_fp8_attn_dense_bq4(
                    backend,
                    dense_args,
                    scratch.mqa_q.view(),
                    st.kv_cache.view(),
                    scratch.mqa_attn_out.view(),
                )?;
            } else {
                ops::mqa_fp8_attn_dense_bq3(
                    backend,
                    dense_args,
                    scratch.mqa_q.view(),
                    st.kv_cache.view(),
                    scratch.mqa_attn_out.view(),
                )?;
            }
        }
        let sparse_rows = rows - dense_rows;
        if sparse_rows > 0 {
            let q_row_bytes = u64::from(cfg.n_heads) * u64::from(cfg.head_dim) * 4;
            let topk_row_bytes = u64::from(dsa.topk) * 4;
            ops::mqa_fp8_attn_tc_prefill_v2(
                backend,
                MqaAttnArgs {
                    rows: sparse_rows,
                    n_heads: cfg.n_heads,
                    head_dim: cfg.head_dim,
                    pos0: pos0 + dense_rows,
                    topk: dsa.topk,
                    scale,
                },
                scratch.mqa_q.slice(
                    u64::from(dense_rows) * q_row_bytes,
                    u64::from(sparse_rows) * q_row_bytes,
                )?,
                st.kv_cache.view(),
                scratch.idx_topk.slice(
                    u64::from(dense_rows) * topk_row_bytes,
                    u64::from(sparse_rows) * topk_row_bytes,
                )?,
                scratch.mqa_attn_out.slice(
                    u64::from(dense_rows) * q_row_bytes,
                    u64::from(sparse_rows) * q_row_bytes,
                )?,
            )?;
        }
    } else if caps.prefill_fast && rows > 4 && cfg.n_heads == 16 && cfg.head_dim == 256 {
        ops::mqa_fp8_attn_tc_prefill(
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
    } else if rows <= 4 && max_keys >= 256 {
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
    if let Some(conn) = fused_ww {
        fast_wide_write_opt_mx8(
            backend,
            LinearWideWriteArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
                num_streams: cfg.wide_residual.num_residuals,
                has_extra: 0,
                max_forget: cfg.wide_residual.max_forget,
            },
            w.mx8_wo.as_ref(),
            &LinearWideWriteViews {
                x: scratch.mqa_attn_out.view(),
                w: w.wo.view(),
                streams: scratch.streams.view(),
                extra_update: None,
                write_logit: conn.write_logit.view(),
                retention_logit: conn.retention_logit.view(),
            },
        )
    } else {
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            scratch.mqa_attn_out.view(),
            scratch,
            w.wo.view(),
            w.mx8_wo.as_ref(),
            scratch.mixer_out.view(),
        )
    }
}

/// Executes the routed ShortcutMoE path (router + down_proj -> sigmoid routing ->
/// group planning -> single-launch fused W1+ReLU²+W2 -> split top-k reduction)
/// into `scratch.moe_latent_out`. Uses buffers strictly disjoint from mixer & shared expert.
fn run_shortcut_moe_routed_fused(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &MoeFfnWeights,
    scratch: &Scratch,
    rows: u32,
) -> CoreResult<()> {
    let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "moe".to_owned(),
    })?;
    let compacted = w.bank.compacted().ok_or(CoreError::Unsupported {
        what: "compacted MXFP4 bank",
        backend: "nemochonk",
    })?;
    let d = cfg.dim;
    let eh = moe.expert_hidden_dim;
    let ld = moe.expert_latent_dim;
    let total_pairs = rows * moe.num_experts_per_tok;
    let max_items = total_pairs.min(moe.num_experts + total_pairs / 8).max(1);
    let k_splits = fused_moe_k_splits(rows).min(MOE_W1W2_K_SPLITS_MAX);

    ops::linear_bf16_split2(
        backend,
        LinearSplit2Args {
            rows,
            in_dim: d,
            d0: moe.num_experts,
            d1: ld,
        },
        scratch.shortcut_normed.view(),
        w.w_gate_down.view(),
        scratch.router_logits.view(),
        scratch.moe_latent_in.view(),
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
    ops::moe_mxfp4_w1w2_fused(
        backend,
        MoeW1W2FusedArgs {
            rows,
            top_k: moe.num_experts_per_tok,
            in_dim: ld,
            out_dim: ld,
            orig_k_blocks: eh / 32,
            k_splits,
            clamp_scale: cfg.clamped_relu2_scale,
        },
        max_items,
        &MoeW1W2FusedViews {
            input: scratch.moe_latent_in.view(),
            w1_compact: compacted.w1_compact.view(),
            s1_compact: compacted.s1_compact.view(),
            w2_col: compacted.w2_col.view(),
            s2_blk: compacted.s2_blk.view(),
            live_blk_idx: compacted.live_blk_idx.view(),
            meta: compacted.meta.view(),
            sorted_pairs: scratch.moe_sorted_pairs.view(),
            items: scratch.moe_work_items.view(),
            num_items: scratch.moe_num_items.view(),
            slots_part: scratch.moe_w2_slots.view(),
        },
    )?;
    ops::moe_reduce_topk_split(
        backend,
        MoeReduceSplitArgs {
            rows,
            top_k: moe.num_experts_per_tok,
            dim: ld,
            k_splits,
        },
        scratch.moe_w2_slots.view(),
        scratch.topk_weights.view(),
        scratch.moe_latent_out.view(),
    )
}

fn run_shortcut_moe(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &MoeFfnWeights,
    scratch: &Scratch,
    rows: u32,
    caps: FastCaps,
    prequant_ready: bool,
) -> CoreResult<()> {
    let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "moe".to_owned(),
    })?;
    let d = cfg.dim;
    let eh = moe.expert_hidden_dim;
    let ld = moe.expert_latent_dim;

    // 1. Shared expert on post-mixer `scratch.normed` -> `scratch.ffn_out`.
    if !try_ffn_relu2_mx8_prefill(
        backend,
        caps,
        rows,
        d,
        eh,
        cfg.clamped_relu2_scale,
        scratch.normed.view(),
        prequant_ready,
        scratch,
        w.mx8_shared_w1.as_ref(),
        w.mx8_shared_w2.as_ref(),
        scratch.ffn_out.view(),
    )? {
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: eh,
            },
            scratch.normed.view(),
            scratch,
            w.shared_w1.view(),
            w.mx8_shared_w1.as_ref(),
            scratch.ffn_hidden.view(),
        )?;
        ops::clamped_relu2_f32(
            backend,
            rows * eh,
            cfg.clamped_relu2_scale,
            scratch.ffn_hidden.view(),
            scratch.ffn_hidden.view(),
        )?;
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: eh,
                out_dim: d,
            },
            scratch.ffn_hidden.view(),
            scratch,
            w.shared_w2.view(),
            w.mx8_shared_w2.as_ref(),
            scratch.ffn_out.view(),
        )?;
    }

    // 2. Router (exact FP32 compute via 2-pass hi+lo BF16 GEMM on prefill) + latent down projection.
    if rows <= v8_row_limit(caps) && caps.linear_v8 {
        ops::linear_bf16_split2(
            backend,
            LinearSplit2Args {
                rows,
                in_dim: d,
                d0: moe.num_experts,
                d1: ld,
            },
            scratch.shortcut_normed.view(),
            w.w_gate_down.view(),
            scratch.router_logits.view(),
            scratch.moe_latent_in.view(),
        )?;
    } else if caps.prefill_fast && rows >= ops::BLAS_MIN_ROWS && backend.as_blas().is_some() {
        ops::f32_to_bf16(
            backend,
            rows * d,
            scratch.shortcut_normed.view(),
            scratch.x_bf16.view(),
        )?;
        let ok_down = ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: ld,
            },
            scratch.x_bf16.view(),
            w.gate_down_slice(1)?,
            scratch.moe_latent_in.view(),
            0.0,
        )?;
        let ok_r_hi = ops::linear_bf16_precast(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: moe.num_experts,
            },
            scratch.x_bf16.view(),
            w.gate_down_slice(0)?,
            scratch.router_logits.view(),
            0.0,
        )?;
        if ok_r_hi {
            ops::f32_to_bf16_lo(
                backend,
                rows * d,
                scratch.shortcut_normed.view(),
                scratch.x_bf16.view(),
            )?;
            let _ = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: moe.num_experts,
                },
                scratch.x_bf16.view(),
                w.gate_down_slice(0)?,
                scratch.router_logits.view(),
                1.0,
            )?;
        } else {
            ops::linear_bf16_direct(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: moe.num_experts,
                },
                scratch.shortcut_normed.view(),
                w.gate_down_slice(0)?,
                scratch.router_logits.view(),
            )?;
        }
        if !ok_down {
            ops::linear_bf16_direct(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: ld,
                },
                scratch.shortcut_normed.view(),
                w.gate_down_slice(1)?,
                scratch.moe_latent_in.view(),
            )?;
        }
    } else {
        ops::linear_bf16_direct(
            backend,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: moe.num_experts,
            },
            scratch.shortcut_normed.view(),
            w.gate_down_slice(0)?,
            scratch.router_logits.view(),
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
            w.gate_down_slice(1)?,
            scratch.moe_latent_in.view(),
        )?;
    }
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

    // 3. Routed MXFP4 experts (BF16 Tensor-Core grouped on prefill; bit-exact dead-weight
    //    compacted + dynamic ReLU² sparse fallback otherwise).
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
    let mut did_combine = false;
    if let Some(compacted) = w.bank.compacted()
        && caps.moe_prefill_qmma_v2
        && ops::moe_prefill_qmma_enabled()
        && rows > v8_row_limit(caps)
        && ld.is_multiple_of(128)
        && eh <= 4096
        && eh.is_multiple_of(32)
        && moe.num_experts <= 512
    {
        let p_moe = prefill_prof_enabled() && rows >= 256;
        let t0 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        let use_bm96 = rows > 2457;
        let bm_sel = if use_bm96 { 96u32 } else { 64u32 };
        let total_slots = rows * moe.num_experts_per_tok;
        let cohort_rows = if total_slots > MOE_PF_COHORT_ROWS + bm_sel {
            MOE_PF_COHORT_ROWS
        } else {
            0u32
        };
        let n_cohorts = if cohort_rows > 0 {
            total_slots.div_ceil(cohort_rows).min(MOE_PF_MAX_COHORTS)
        } else {
            1u32
        };
        let inter_rows_cap = if cohort_rows > 0 {
            cohort_rows + bm_sel
        } else {
            total_slots.max(1)
        };
        ops::quantize_f32_to_mxfp8_perm(
            backend,
            rows,
            ld,
            scratch.moe_latent_in.view(),
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
        ops::moe_pf_plan_and_scatter(
            backend,
            MoePfPlanDesc {
                total_slots,
                top_k: moe.num_experts_per_tok,
                n_experts: moe.num_experts,
                bm: bm_sel,
                cohort_rows,
                n_cohorts,
            },
            &MoePfPlanViews {
                topk_ids: scratch.topk_ids.view(),
                d_hist: scratch.moe_pf_hist.view(),
                d_cur: scratch.moe_pf_cur.view(),
                d_counts: scratch.moe_pf_counts.view(),
                d_tiles: scratch.moe_pf_tiles.view(),
                d_cohort_start: scratch.moe_pf_cohort_start.view(),
                d_cohort_cnt: scratch.moe_pf_cohort_cnt.view(),
                gather_tok: scratch.moe_sorted_pairs.view(),
                slot_to_pos: scratch.moe_pf_slot_to_pos.view(),
            },
        )?;
        let act_fp8_bytes = u64::from(inter_rows_cap) * u64::from(eh);
        let act_scale_off = act_fp8_bytes.next_multiple_of(256);
        let act_scale_bytes = u64::from(eh.div_ceil(128)) * u64::from(inter_rows_cap) * 4;
        let inter_ws_bytes = (act_scale_off + act_scale_bytes).next_multiple_of(256);
        let act_fp8 = scratch.moe_pf_act.slice(0, act_fp8_bytes)?;
        let act_scale = scratch.moe_pf_act.slice(act_scale_off, act_scale_bytes)?;
        let l2_persist_env = std::env::var("SHISO_NC_L2_PERSIST").as_deref() == Ok("1");
        let persist_active =
            l2_persist_env && cohort_rows > 0 && inter_ws_bytes <= backend.l2_persist_limit_bytes();
        if persist_active {
            backend.set_l2_persist_window(scratch.moe_pf_act.slice(0, inter_ws_bytes)?)?;
        }
        let max_tiles_global = moe.num_experts.min(total_slots) + total_slots / bm_sel + 1;
        let w1_ty = if cohort_rows > 0 {
            max_tiles_global.min((cohort_rows / 48 + 16).max(32))
        } else {
            max_tiles_global
        };
        let w2_ty = if cohort_rows > 0 {
            max_tiles_global.min((cohort_rows / 32 + 24).max(48))
        } else {
            max_tiles_global
        };
        let t1 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        let mut w1_elapsed_s = 0.0f64;
        let mut w2_elapsed_s = 0.0f64;
        for cid in 0..n_cohorts {
            let tw1 = if p_moe { Some(Instant::now()) } else { None };
            ops::moe_mxfp4_w1_qmma_2x4(
                backend,
                MoeW1Qmma2x4Args {
                    rows,
                    top_k: moe.num_experts_per_tok,
                    in_dim: ld,
                    max_out_dim: eh,
                    inter_rows_cap,
                    cohort_idx: cid,
                    use_cohort: u32::from(cohort_rows > 0),
                    clamp_scale: cfg.clamped_relu2_scale,
                },
                compacted.max_live,
                w1_ty,
                use_bm96,
                &MoeW1Qmma2x4Views {
                    x_fp8_perm: scratch.x_fp8.view(),
                    x_scale: scratch.x_scale_lt.view(),
                    w1_compact: compacted.w1_compact.view(),
                    s1_compact: compacted.s1_compact.view(),
                    meta: compacted.meta.view(),
                    gather_tok: scratch.moe_sorted_pairs.view(),
                    tiles: scratch.moe_pf_tiles.view(),
                    d_counts: scratch.moe_pf_counts.view(),
                    d_cohort_start: scratch.moe_pf_cohort_start.view(),
                    d_cohort_cnt: scratch.moe_pf_cohort_cnt.view(),
                    act_fp8,
                    act_scale,
                    tile_col_mask: scratch.moe_pf_tile_mask.view(),
                },
            )?;
            let tw2 = if let Some(t_start) = tw1 {
                backend.sync()?;
                w1_elapsed_s += t_start.elapsed().as_secs_f64();
                Some(Instant::now())
            } else {
                None
            };
            ops::moe_mxfp4_w2_qmma_bn128(
                backend,
                MoeW2QmmaBn128Args {
                    rows,
                    top_k: moe.num_experts_per_tok,
                    max_in_dim: eh,
                    out_dim: ld,
                    orig_k_blocks: eh / 32,
                    inter_rows_cap,
                    cohort_idx: cid,
                    use_cohort: u32::from(cohort_rows > 0),
                },
                w2_ty,
                use_bm96,
                &MoeW2QmmaBn128Views {
                    act_fp8,
                    act_scale,
                    tile_col_mask: scratch.moe_pf_tile_mask.view(),
                    w2_col: compacted.w2_col.view(),
                    s2_blk: compacted.s2_blk.view(),
                    live_blk_idx: compacted.live_blk_idx.view(),
                    meta: compacted.meta.view(),
                    tiles: scratch.moe_pf_tiles.view(),
                    d_counts: scratch.moe_pf_counts.view(),
                    d_cohort_start: scratch.moe_pf_cohort_start.view(),
                    d_cohort_cnt: scratch.moe_pf_cohort_cnt.view(),
                    o_grouped_bf16: scratch.moe_w2_slots.view(),
                },
            )?;
            if let Some(t_start) = tw2 {
                backend.sync()?;
                w2_elapsed_s += t_start.elapsed().as_secs_f64();
            }
        }
        if persist_active {
            backend.reset_l2_persist_window()?;
        }
        ops::moe_combine_grouped_bf16_vec8(
            backend,
            MoeCombineBf16Args {
                rows,
                top_k: moe.num_experts_per_tok,
                dim: ld,
                _pad: 0,
            },
            scratch.moe_w2_slots.view(),
            scratch.moe_pf_slot_to_pos.view(),
            scratch.topk_weights.view(),
            scratch.moe_latent_out.view(),
        )?;
        did_combine = true;
        if let (Some(ta), Some(tb)) = (t0, t1) {
            backend.sync()?;
            tracing::info!(
                rows,
                n_cohorts,
                bm = bm_sel,
                persist_l2 = persist_active,
                qplan_ms = format_args!("{:.2}", tb.duration_since(ta).as_secs_f64() * 1000.0),
                w1_qmma_ms = format_args!("{:.2}", w1_elapsed_s * 1000.0),
                w2_qmma_ms = format_args!("{:.2}", w2_elapsed_s * 1000.0),
                "NC_MOE_QMMA_V2_BLK"
            );
        }
    } else if let Some(compacted) = w.bank.compacted()
        && caps.moe_prefill_qmma
        && ops::moe_prefill_qmma_enabled()
        && rows > v8_row_limit(caps)
        && ld.is_multiple_of(128)
        && eh <= 4096
        && eh.is_multiple_of(32)
    {
        let p_moe = prefill_prof_enabled() && rows >= 256;
        let t0 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        let use_bm96 =
            rows > 2457 && std::env::var("SHISO_NC_MOE_BM96").ok().as_deref() == Some("1");
        let group_rows = if use_bm96 { 96 } else { MOE_PREFILL_GROUP_ROWS };
        let total_pairs = rows * moe.num_experts_per_tok;
        let max_items = total_pairs
            .min(moe.num_experts + total_pairs / group_rows)
            .max(1);
        ops::quantize_f32_to_mxfp8_perm(
            backend,
            rows,
            ld,
            scratch.moe_latent_in.view(),
            scratch.x_fp8.view(),
            scratch.x_scale_lt.view(),
        )?;
        ops::moe_plan_groups_prefill(
            backend,
            MoePlanPrefillArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                n_experts: moe.num_experts,
                max_items,
                group_rows,
            },
            scratch.topk_ids.view(),
            scratch.moe_sorted_pairs.view(),
            scratch.moe_work_items.view(),
            scratch.moe_num_items.view(),
        )?;
        let act_fp8_bytes = u64::from(total_pairs) * u64::from(eh);
        let act_scale_off = act_fp8_bytes.next_multiple_of(256);
        let act_scale_bytes = u64::from(total_pairs) * u64::from(eh / 32);
        let act_fp8 = scratch.moe_act.slice(0, act_fp8_bytes)?;
        let act_scale = scratch.moe_act.slice(act_scale_off, act_scale_bytes)?;
        let t1 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        ops::moe_mxfp4_w1_qmma_grouped(
            backend,
            MoeW1TcArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                in_dim: ld,
                max_out_dim: eh,
                clamp_scale: cfg.clamped_relu2_scale,
            },
            compacted.max_live,
            max_items,
            use_bm96,
            &MoeW1QmmaViews {
                x_fp8_perm: scratch.x_fp8.view(),
                x_scale: scratch.x_scale_lt.view(),
                w1_compact: compacted.w1_compact.view(),
                s1_compact: compacted.s1_compact.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                act_fp8,
                act_scale,
                tile_col_mask: scratch.moe_act_mask.view(),
            },
        )?;
        let t2 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        ops::moe_mxfp4_w2_qmma_grouped(
            backend,
            MoeW2TcArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                max_in_dim: eh,
                out_dim: ld,
                orig_k_blocks: eh / 32,
            },
            max_items,
            use_bm96,
            &MoeW2QmmaViews {
                act_fp8,
                act_scale,
                tile_col_mask: scratch.moe_act_mask.view(),
                w2_col: compacted.w2_col.view(),
                s2_blk: compacted.s2_blk.view(),
                live_blk_idx: compacted.live_blk_idx.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                slots_out: scratch.moe_w2_slots.view(),
            },
        )?;
        if let (Some(ta), Some(tb), Some(tc)) = (t0, t1, t2) {
            backend.sync()?;
            tracing::info!(
                rows,
                max_items,
                qplan_ms = format_args!("{:.2}", tb.duration_since(ta).as_secs_f64() * 1000.0),
                w1_qmma_ms = format_args!("{:.2}", tc.duration_since(tb).as_secs_f64() * 1000.0),
                w2_qmma_ms = format_args!("{:.2}", tc.elapsed().as_secs_f64() * 1000.0),
                "NC_MOE_QMMA_BLK"
            );
        }
    } else if let Some(compacted) = w.bank.compacted()
        && caps.prefill_fast
        && rows > v8_row_limit(caps)
        && ld.is_multiple_of(32)
    {
        let p_moe = prefill_prof_enabled() && rows >= 256;
        let t0 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        let total_pairs = rows * moe.num_experts_per_tok;
        let max_items = total_pairs
            .min(moe.num_experts + total_pairs / MOE_PREFILL_GROUP_ROWS)
            .max(1);
        ops::f32_to_bf16(
            backend,
            rows * ld,
            scratch.moe_latent_in.view(),
            scratch.x_bf16.view(),
        )?;
        ops::moe_plan_groups_prefill(
            backend,
            MoePlanPrefillArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                n_experts: moe.num_experts,
                max_items,
                group_rows: MOE_PREFILL_GROUP_ROWS,
            },
            scratch.topk_ids.view(),
            scratch.moe_sorted_pairs.view(),
            scratch.moe_work_items.view(),
            scratch.moe_num_items.view(),
        )?;
        let t1 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        ops::moe_mxfp4_w1_tc_grouped(
            backend,
            MoeW1TcArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                in_dim: ld,
                max_out_dim: eh,
                clamp_scale: cfg.clamped_relu2_scale,
            },
            compacted.max_live,
            max_items,
            &MoeW1TcViews {
                x_bf16: scratch.x_bf16.view(),
                w1_compact: compacted.w1_compact.view(),
                s1_compact: compacted.s1_compact.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                act_bf16: scratch.moe_act.view(),
            },
        )?;
        let t2 = if p_moe {
            backend.sync()?;
            Some(Instant::now())
        } else {
            None
        };
        ops::moe_mxfp4_w2_tc_grouped(
            backend,
            MoeW2TcArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                max_in_dim: eh,
                out_dim: ld,
                orig_k_blocks: eh / 32,
            },
            max_items,
            &MoeW2TcViews {
                act_bf16: scratch.moe_act.view(),
                w2_col: compacted.w2_col.view(),
                s2_blk: compacted.s2_blk.view(),
                live_blk_idx: compacted.live_blk_idx.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                slots_out: scratch.moe_w2_slots.view(),
            },
        )?;
        if let (Some(ta), Some(tb), Some(tc)) = (t0, t1, t2) {
            backend.sync()?;
            tracing::info!(
                rows,
                max_items,
                qplan_ms = format_args!("{:.2}", tb.duration_since(ta).as_secs_f64() * 1000.0),
                w1_bf16_ms = format_args!("{:.2}", tc.duration_since(tb).as_secs_f64() * 1000.0),
                w2_bf16_ms = format_args!("{:.2}", tc.elapsed().as_secs_f64() * 1000.0),
                "NC_MOE_BF16_BLK"
            );
        }
    } else if let Some(compacted) = w.bank.compacted()
        && caps.moe_compact_sparse
    {
        let total_pairs = rows * moe.num_experts_per_tok;
        let max_items = total_pairs.min(moe.num_experts + total_pairs / 8).max(1);
        let mask_words = eh.div_ceil(32);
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
        ops::moe_mxfp4_w1_compact_grouped(
            backend,
            MoeW1CompactArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                in_dim: ld,
                max_out_dim: eh,
                mask_words,
                clamp_scale: cfg.clamped_relu2_scale,
            },
            compacted.max_live,
            max_items,
            &MoeW1CompactViews {
                input: scratch.moe_latent_in.view(),
                w1_compact: compacted.w1_compact.view(),
                s1_compact: compacted.s1_compact.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                act_out: scratch.moe_act.view(),
                act_mask: scratch.moe_act_mask.view(),
            },
        )?;
        ops::moe_mxfp4_w2_colmajor_sparse(
            backend,
            MoeW2SparseArgs {
                rows,
                top_k: moe.num_experts_per_tok,
                max_in_dim: eh,
                out_dim: ld,
                orig_k_blocks: eh / 32,
                mask_words,
            },
            max_items,
            &MoeW2SparseViews {
                act: scratch.moe_act.view(),
                act_mask: scratch.moe_act_mask.view(),
                w2_col: compacted.w2_col.view(),
                s2_blk: compacted.s2_blk.view(),
                live_blk_idx: compacted.live_blk_idx.view(),
                meta: compacted.meta.view(),
                sorted_pairs: scratch.moe_sorted_pairs.view(),
                items: scratch.moe_work_items.view(),
                num_items: scratch.moe_num_items.view(),
                slots_out: scratch.moe_w2_slots.view(),
            },
        )?;
    } else {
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
    }

    // 4. Deterministic top-k reduction -> latent RMSNorm -> latent up projection.
    if !did_combine {
        ops::moe_reduce_topk(
            backend,
            w2_args,
            scratch.moe_w2_slots.view(),
            scratch.topk_weights.view(),
            scratch.moe_latent_out.view(),
        )?;
    }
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
    fast_linear(
        backend,
        caps,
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

/// Runs the routed ShortcutMoE experts (`route -> plan -> fused W1+ReLU²+W2 -> split reduce`)
/// from already-computed `scratch.router_logits` and `scratch.moe_latent_in` on the side stream.
fn run_shortcut_moe_routed_from_latent(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &MoeFfnWeights,
    scratch: &Scratch,
    rows: u32,
) -> CoreResult<()> {
    let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "moe".to_owned(),
    })?;
    let compacted = w.bank.compacted().ok_or(CoreError::Unsupported {
        what: "compacted MXFP4 bank",
        backend: "nemochonk",
    })?;
    let eh = moe.expert_hidden_dim;
    let ld = moe.expert_latent_dim;
    let total_pairs = rows * moe.num_experts_per_tok;
    let max_items = total_pairs.min(moe.num_experts + total_pairs / 8).max(1);
    let k_splits = fused_moe_k_splits(rows).min(MOE_W1W2_K_SPLITS_MAX);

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
    ops::moe_mxfp4_w1w2_fused(
        backend,
        MoeW1W2FusedArgs {
            rows,
            top_k: moe.num_experts_per_tok,
            in_dim: ld,
            out_dim: ld,
            orig_k_blocks: eh / 32,
            k_splits,
            clamp_scale: cfg.clamped_relu2_scale,
        },
        max_items,
        &MoeW1W2FusedViews {
            input: scratch.moe_latent_in.view(),
            w1_compact: compacted.w1_compact.view(),
            s1_compact: compacted.s1_compact.view(),
            w2_col: compacted.w2_col.view(),
            s2_blk: compacted.s2_blk.view(),
            live_blk_idx: compacted.live_blk_idx.view(),
            meta: compacted.meta.view(),
            sorted_pairs: scratch.moe_sorted_pairs.view(),
            items: scratch.moe_work_items.view(),
            num_items: scratch.moe_num_items.view(),
            slots_part: scratch.moe_w2_slots.view(),
        },
    )?;
    ops::moe_reduce_topk_split(
        backend,
        MoeReduceSplitArgs {
            rows,
            top_k: moe.num_experts_per_tok,
            dim: ld,
            k_splits,
        },
        scratch.moe_w2_slots.view(),
        scratch.topk_weights.view(),
        scratch.moe_latent_out.view(),
    )
}

/// Whether Phase 4 split MoE decode is enabled (default `true`; opt-out `SHISO_NC_DISABLE_SPLIT_MOE=1`).
fn moe_split_dec_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SHISO_NC_DISABLE_SPLIT_MOE").as_deref() != Ok("1"))
}

/// Runs the Phase 4 split MoE routed path (`Bf16P12 gate+down -> route -> plan_dedup_tiles ->
/// w1_n768_2np -> w2_lean128 -> routed_expert_norm -> Bf16P12 up_proj`) entirely on the
/// MoE side stream into `scratch.moe_routed_out`. Uses buffers 100% disjoint from mixer & shared expert.
///
/// Inside captured CUDA graphs, keeps glue/P12 and `W1` (`rows >= 15`) at high priority while
/// marking `W2` (and `W1` for `rows < 15`) low priority so `W2` never starves main-stream
/// mixer epilogue or shared expert projections.
fn run_shortcut_moe_routed_split_dec(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    caps: FastCaps,
    w: &MoeFfnWeights,
    scratch: &Scratch,
    rows: u32,
) -> CoreResult<()> {
    let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "moe".to_owned(),
    })?;
    let compacted = w.bank.compacted().ok_or(CoreError::Unsupported {
        what: "compacted MXFP4 bank",
        backend: "nemochonk",
    })?;
    let w1_sc2 = compacted
        .w1_sc2_u64
        .as_ref()
        .ok_or(CoreError::Unsupported {
            what: "w1_sc2_u64 packed scales",
            backend: "nemochonk",
        })?;
    let d = cfg.dim;
    let eh = moe.expert_hidden_dim;
    let ld = moe.expert_latent_dim;
    let top_k = moe.num_experts_per_tok;
    let max_tiles = (rows * top_k).clamp(1, 256);

    backend.set_branch_priority_high(true);
    if caps.bf16_p12
        && let (Some(pg), Some(pd)) = (w.p12_gate.as_ref(), w.p12_down.as_ref())
    {
        ops::bf16_p12_soa_tc_dual(
            backend,
            rows,
            moe.num_experts,
            ld,
            &Bf16P12DualViews {
                x: scratch.shortcut_normed.view(),
                wg_tiles: pg.tiles.view(),
                wg_meta: pg.meta.view(),
                wg_fb: w.gate_down_slice(0)?,
                yg: scratch.router_logits.view(),
                wd_tiles: pd.tiles.view(),
                wd_meta: pd.meta.view(),
                wd_fb: w.gate_down_slice(1)?,
                yd: scratch.moe_latent_in.view(),
            },
        )?;
    } else {
        ops::linear_bf16_split2(
            backend,
            LinearSplit2Args {
                rows,
                in_dim: d,
                d0: moe.num_experts,
                d1: ld,
            },
            scratch.shortcut_normed.view(),
            w.w_gate_down.view(),
            scratch.router_logits.view(),
            scratch.moe_latent_in.view(),
        )?;
    }

    ops::moe_route_sigmoid_bias(
        backend,
        MoeRouteArgs {
            rows,
            n_experts: moe.num_experts,
            top_k,
            routed_scale: moe.routed_scale,
        },
        scratch.router_logits.view(),
        w.router_biases.view(),
        scratch.topk_ids.view(),
        scratch.topk_weights.view(),
    )?;

    let d_num_uniq = scratch.moe_dec_meta.slice(0, 256)?;
    let uniq_ids = scratch.moe_dec_meta.slice(256, 1024)?;
    let uniq_offs = scratch.moe_dec_meta.slice(1280, 1024)?;
    let uniq_cnts = scratch.moe_dec_meta.slice(2304, 1024)?;
    let d_num_tiles = scratch.moe_dec_meta.slice(3328, 256)?;
    let tile_ids = scratch.moe_dec_meta.slice(3584, 1024)?;
    let tile_offs = scratch.moe_dec_meta.slice(4608, 1024)?;
    let tile_cnts = scratch.moe_dec_meta.slice(5632, 1024)?;
    let gather_tok = scratch.moe_dec_meta.slice(6656, 1024)?;
    let gather_wt = scratch.moe_dec_meta.slice(7680, 1024)?;

    let split_args = MoeSplitDecArgs {
        rows,
        top_k,
        n_experts: moe.num_experts,
        hidden_dim: eh,
        latent_dim: ld,
        split_k: 8,
        max_tiles,
        clamp_scale: cfg.clamped_relu2_scale,
    };
    ops::moe_plan_dedup_tiles(
        backend,
        split_args,
        &MoePlanDedupViews {
            topk_ids: scratch.topk_ids.view(),
            topk_weights: scratch.topk_weights.view(),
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
            out_accum_f32: scratch.moe_latent_out.view(),
        },
    )?;

    backend.set_branch_priority_high(rows >= 15);
    ops::moe_w1_n768_2np(
        backend,
        split_args,
        &MoeW1N768Views {
            x_latent_f32: scratch.moe_latent_in.view(),
            d_num_uniq,
            uniq_ids,
            uniq_offs,
            uniq_cnts,
            gather_tok,
            w1_data: compacted.w1_compact.view(),
            s1_compact: compacted.s1_compact.view(),
            w1_sc2_u64: w1_sc2.view(),
            inter_out: scratch.moe_dec_inter.view(),
            act_mask_u8: scratch.moe_dec_mask.view(),
        },
    )?;

    backend.set_branch_priority_high(false);
    ops::moe_w2_lean128(
        backend,
        split_args,
        &MoeW2Lean128Views {
            inter_in: scratch.moe_dec_inter.view(),
            act_mask: scratch.moe_dec_mask.view(),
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
            out_accum_f32: scratch.moe_latent_out.view(),
        },
    )?;

    backend.set_branch_priority_high(true);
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
    let up_res = if caps.bf16_p12
        && let Some(pu) = w.p12_up.as_ref()
    {
        ops::bf16_p12_soa_tc_k768(
            backend,
            rows,
            d,
            scratch.moe_latent_normed.view(),
            pu,
            w.up_proj.view(),
            scratch.moe_routed_out.view(),
        )
    } else {
        ops::linear_bf16_v8(
            backend,
            LinearArgs {
                rows,
                in_dim: ld,
                out_dim: d,
            },
            scratch.moe_latent_normed.view(),
            w.up_proj.view(),
            scratch.moe_routed_out.view(),
        )
    };
    backend.set_branch_priority_high(false);
    up_res
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal batched block helper forwards borrowed model components across 40 hybrid blocks"
)]
fn run_block_batched(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    spec: &BlockSpec,
    blk: &BlockWeights,
    sessions: &HashMap<SessionId, SessionState>,
    scratch: &Scratch,
    gdp_snaps: Option<&GdpVerifySnapshots>,
    ctx: BatchedPassCtx<'_>,
    pre_read_ready: bool,
    next_blk: Option<&BlockWeights>,
) -> CoreResult<bool> {
    let rows = ctx.total_rows;
    let caps = ctx.caps;
    let d = cfg.dim;
    let num_streams = cfg.wide_residual.num_residuals;
    let max_forget = cfg.wide_residual.max_forget;
    let eps = cfg.norm_eps;
    let mut mixer_normed_ready = pre_read_ready;
    let mut next_pre_read = false;

    let mut forked_moe_side = false;
    let mut routed_up_done = false;
    if let FfnWeights::Moe { weights: moe_w, .. } = &blk.ffn {
        if !pre_read_ready {
            if caps.wide_fused_rw && num_streams == 3 && d == 3072 {
                ops::wide_read_dual_rmsnorm_bf16(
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
                    blk.attn_conn.read_logit.view(),
                    blk.attn_norm.view(),
                    scratch.normed.view(),
                )?;
                mixer_normed_ready = true;
            } else {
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
        }
        let v8_lim = v8_row_limit(caps);
        if let Some(compacted) = moe_w.bank.compacted()
            && let Some(moe) = &cfg.moe
            && moe.expert_latent_dim <= 768
            && moe.expert_latent_dim.is_multiple_of(32)
        {
            let use_split_dec = moe_split_dec_enabled()
                && caps.moe_split_dec
                && (2..=32).contains(&rows)
                && compacted.w1_sc2_u64.is_some()
                && moe.num_experts <= 512
                && moe.expert_hidden_dim == 4096
                && moe.expert_latent_dim == 768
                && rows * moe.num_experts_per_tok <= 256;
            if use_split_dec {
                backend.fork()?;
                run_shortcut_moe_routed_split_dec(backend, cfg, caps, moe_w, scratch, rows)?;
                backend.resume()?;
                forked_moe_side = true;
                routed_up_done = true;
            } else if caps.fused_mega && rows <= v8_lim && caps.linear_v8 {
                backend.fork()?;
                run_shortcut_moe_routed_fused(backend, cfg, moe_w, scratch, rows)?;
                backend.resume()?;
                forked_moe_side = true;
            } else if caps.fused_mega && rows <= 32 {
                // Compute router (exact FP32) and latent down_proj (cuBLAS 1x weight read)
                // on the main stream, then overlap fused MXFP4 W1+ReLU²+W2 on the side stream.
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: moe.num_experts,
                    },
                    scratch.shortcut_normed.view(),
                    moe_w.gate_down_slice(0)?,
                    scratch.router_logits.view(),
                )?;
                ops::linear_bf16(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: moe.expert_latent_dim,
                    },
                    scratch.shortcut_normed.view(),
                    scratch.x_bf16.view(),
                    moe_w.gate_down_slice(1)?,
                    scratch.moe_latent_in.view(),
                )?;
                backend.fork()?;
                run_shortcut_moe_routed_from_latent(backend, cfg, moe_w, scratch, rows)?;
                backend.resume()?;
                forked_moe_side = true;
            }
        }
    }

    if !mixer_normed_ready {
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
    }

    let blk_ablat = ctx
        .ablat
        .and_then(|rt| rt.block(spec.block_index).map(|w| (w, rt.meta.rank as u32)));
    let ablat_mask = ctx
        .ablat_masked
        .then(|| scratch.ablat_row_mask.as_ref().map(DeviceBuffer::view))
        .flatten();
    let has_mask = u32::from(ablat_mask.is_some());

    let v8_lim = v8_row_limit(caps);
    let fused_mixer_ww = if rows <= v8_lim && caps.fused_mega && blk_ablat.is_none() {
        Some(&blk.attn_conn)
    } else {
        None
    };
    match &blk.mixer {
        MixerWeights::Gdp(gdp_w) => {
            let gdp_idx = spec.gdp_index.ok_or_else(|| CoreError::InvalidValue {
                key: "gdp_index",
                value: format!("block {} missing gdp_index", spec.block_index),
            })?;
            run_gdp_batched(
                backend,
                cfg,
                gdp_w,
                gdp_idx,
                gdp_snaps.map(|s| &s.blocks[gdp_idx]),
                scratch,
                ctx,
                fused_mixer_ww,
            )?;
        }
        MixerWeights::SparseMqa(mqa_w) => {
            let mqa_idx = spec.mqa_index.ok_or_else(|| CoreError::InvalidValue {
                key: "mqa_index",
                value: format!("block {} missing mqa_index", spec.block_index),
            })?;
            run_sparse_mqa_batched(
                backend,
                cfg,
                mqa_w,
                mqa_idx,
                sessions,
                scratch,
                ctx,
                fused_mixer_ww,
            )?;
        }
    }

    if fused_mixer_ww.is_none() {
        if let Some((ab_w, ab_rank)) = blk_ablat {
            ops::abliterate_project_f32(
                backend,
                AbliterateProjectArgs {
                    rows,
                    dim: d,
                    rank: ab_rank,
                    has_extra: 0,
                    has_mask,
                },
                &AbliterateProjectViews {
                    y: scratch.mixer_out.view(),
                    extra: None,
                    basis: ab_w.basis.view(),
                    strength: ab_w.strength.view(),
                    row_mask: ablat_mask,
                },
            )?;
        }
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
    }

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
            if rows <= v8_lim && caps.fused_mega && blk_ablat.is_none() {
                fast_relu2_opt_mx8(
                    backend,
                    LinearRelu2Args {
                        rows,
                        in_dim: d,
                        out_dim: cfg.hidden_dim,
                        clamp_scale: cfg.clamped_relu2_scale,
                    },
                    scratch.normed.view(),
                    dense_w.w1.view(),
                    dense_w.mx8_w1.as_ref(),
                    scratch.ffn_hidden.view(),
                )?;
                fast_wide_write_opt_mx8(
                    backend,
                    LinearWideWriteArgs {
                        rows,
                        in_dim: cfg.hidden_dim,
                        out_dim: d,
                        num_streams,
                        has_extra: 0,
                        max_forget,
                    },
                    dense_w.mx8_w2.as_ref(),
                    &LinearWideWriteViews {
                        x: scratch.ffn_hidden.view(),
                        w: dense_w.w2.view(),
                        streams: scratch.streams.view(),
                        extra_update: None,
                        write_logit: conn.write_logit.view(),
                        retention_logit: conn.retention_logit.view(),
                    },
                )?;
            } else {
                if !try_ffn_relu2_mx8_prefill(
                    backend,
                    caps,
                    rows,
                    d,
                    cfg.hidden_dim,
                    cfg.clamped_relu2_scale,
                    scratch.normed.view(),
                    false,
                    scratch,
                    dense_w.mx8_w1.as_ref(),
                    dense_w.mx8_w2.as_ref(),
                    scratch.ffn_out.view(),
                )? {
                    fast_linear_mx8_scratch(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: cfg.hidden_dim,
                        },
                        scratch.normed.view(),
                        scratch,
                        dense_w.w1.view(),
                        dense_w.mx8_w1.as_ref(),
                        scratch.ffn_hidden.view(),
                    )?;
                    ops::clamped_relu2_f32(
                        backend,
                        rows * cfg.hidden_dim,
                        cfg.clamped_relu2_scale,
                        scratch.ffn_hidden.view(),
                        scratch.ffn_hidden.view(),
                    )?;
                    fast_linear_mx8_scratch(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: cfg.hidden_dim,
                            out_dim: d,
                        },
                        scratch.ffn_hidden.view(),
                        scratch,
                        dense_w.w2.view(),
                        dense_w.mx8_w2.as_ref(),
                        scratch.ffn_out.view(),
                    )?;
                }
                if let Some((ab_w, ab_rank)) = blk_ablat {
                    ops::abliterate_project_f32(
                        backend,
                        AbliterateProjectArgs {
                            rows,
                            dim: d,
                            rank: ab_rank,
                            has_extra: 0,
                            has_mask,
                        },
                        &AbliterateProjectViews {
                            y: scratch.ffn_out.view(),
                            extra: None,
                            basis: ab_w.basis.view(),
                            strength: ab_w.strength.view(),
                            row_mask: ablat_mask,
                        },
                    )?;
                }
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
        }
        FfnWeights::Moe {
            conn,
            norm,
            weights: moe_w,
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
            if forked_moe_side {
                let moe = cfg.moe.as_ref().expect("checked before fork");
                let eh = moe.expert_hidden_dim;
                let ld = moe.expert_latent_dim;
                if rows <= v8_lim && caps.fused_mega {
                    fast_relu2_opt_mx8(
                        backend,
                        LinearRelu2Args {
                            rows,
                            in_dim: d,
                            out_dim: eh,
                            clamp_scale: cfg.clamped_relu2_scale,
                        },
                        scratch.normed.view(),
                        moe_w.shared_w1.view(),
                        moe_w.mx8_shared_w1.as_ref(),
                        scratch.ffn_hidden.view(),
                    )?;
                } else {
                    fast_linear_opt_mx8(
                        backend,
                        caps,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim: eh,
                        },
                        scratch.normed.view(),
                        scratch.x_bf16.view(),
                        moe_w.shared_w1.view(),
                        moe_w.mx8_shared_w1.as_ref(),
                        scratch.ffn_hidden.view(),
                    )?;
                    ops::clamped_relu2_f32(
                        backend,
                        rows * eh,
                        cfg.clamped_relu2_scale,
                        scratch.ffn_hidden.view(),
                        scratch.ffn_hidden.view(),
                    )?;
                }
                fast_linear_opt_mx8(
                    backend,
                    caps,
                    LinearArgs {
                        rows,
                        in_dim: eh,
                        out_dim: d,
                    },
                    scratch.ffn_hidden.view(),
                    scratch.x_bf16.view(),
                    moe_w.shared_w2.view(),
                    moe_w.mx8_shared_w2.as_ref(),
                    scratch.ffn_out.view(),
                )?;
                backend.join()?;
                if routed_up_done {
                    let extra = if let Some((ab_w, ab_rank)) = blk_ablat {
                        ops::abliterate_project_f32(
                            backend,
                            AbliterateProjectArgs {
                                rows,
                                dim: d,
                                rank: ab_rank,
                                has_extra: 1,
                                has_mask,
                            },
                            &AbliterateProjectViews {
                                y: scratch.moe_routed_out.view(),
                                extra: Some(scratch.ffn_out.view()),
                                basis: ab_w.basis.view(),
                                strength: ab_w.strength.view(),
                                row_mask: ablat_mask,
                            },
                        )?;
                        None
                    } else {
                        Some(scratch.ffn_out.view())
                    };
                    next_pre_read = wide_write_or_prefetch_next(
                        backend,
                        caps,
                        rows,
                        d,
                        num_streams,
                        max_forget,
                        eps,
                        scratch.moe_routed_out.view(),
                        extra,
                        conn,
                        next_blk,
                        scratch,
                    )?;
                } else {
                    ops::rmsnorm_bf16(
                        backend,
                        NormArgs { rows, dim: ld, eps },
                        scratch.moe_latent_out.view(),
                        moe_w.routed_expert_norm.view(),
                        scratch.moe_latent_normed.view(),
                    )?;
                    if rows <= v8_lim && caps.fused_mega && blk_ablat.is_none() {
                        ops::linear_bf16_v8_wide_write(
                            backend,
                            LinearWideWriteArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                                num_streams,
                                has_extra: 1,
                                max_forget,
                            },
                            &LinearWideWriteViews {
                                x: scratch.moe_latent_normed.view(),
                                w: moe_w.up_proj.view(),
                                streams: scratch.streams.view(),
                                extra_update: Some(scratch.ffn_out.view()),
                                write_logit: conn.write_logit.view(),
                                retention_logit: conn.retention_logit.view(),
                            },
                        )?;
                    } else {
                        fast_linear(
                            backend,
                            caps,
                            LinearArgs {
                                rows,
                                in_dim: ld,
                                out_dim: d,
                            },
                            scratch.moe_latent_normed.view(),
                            scratch.x_bf16.view(),
                            moe_w.up_proj.view(),
                            scratch.moe_routed_out.view(),
                        )?;
                        let extra = if let Some((ab_w, ab_rank)) = blk_ablat {
                            ops::abliterate_project_f32(
                                backend,
                                AbliterateProjectArgs {
                                    rows,
                                    dim: d,
                                    rank: ab_rank,
                                    has_extra: 1,
                                    has_mask,
                                },
                                &AbliterateProjectViews {
                                    y: scratch.moe_routed_out.view(),
                                    extra: Some(scratch.ffn_out.view()),
                                    basis: ab_w.basis.view(),
                                    strength: ab_w.strength.view(),
                                    row_mask: ablat_mask,
                                },
                            )?;
                            None
                        } else {
                            Some(scratch.ffn_out.view())
                        };
                        next_pre_read = wide_write_or_prefetch_next(
                            backend,
                            caps,
                            rows,
                            d,
                            num_streams,
                            max_forget,
                            eps,
                            scratch.moe_routed_out.view(),
                            extra,
                            conn,
                            next_blk,
                            scratch,
                        )?;
                    }
                }
            } else {
                run_shortcut_moe(backend, cfg, moe_w, scratch, rows, caps, false)?;
                let extra = if let Some((ab_w, ab_rank)) = blk_ablat {
                    ops::abliterate_project_f32(
                        backend,
                        AbliterateProjectArgs {
                            rows,
                            dim: d,
                            rank: ab_rank,
                            has_extra: 1,
                            has_mask,
                        },
                        &AbliterateProjectViews {
                            y: scratch.moe_routed_out.view(),
                            extra: Some(scratch.ffn_out.view()),
                            basis: ab_w.basis.view(),
                            strength: ab_w.strength.view(),
                            row_mask: ablat_mask,
                        },
                    )?;
                    None
                } else {
                    Some(scratch.ffn_out.view())
                };
                next_pre_read = wide_write_or_prefetch_next(
                    backend,
                    caps,
                    rows,
                    d,
                    num_streams,
                    max_forget,
                    eps,
                    scratch.moe_routed_out.view(),
                    extra,
                    conn,
                    next_blk,
                    scratch,
                )?;
            }
        }
    }
    Ok(next_pre_read)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal batched GDP helper forwards borrowed weights, snapshots, and batch context"
)]
fn run_gdp_batched(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &GdpWeights,
    gdp_idx: usize,
    snap_target: Option<&GdpBlockSnaps>,
    scratch: &Scratch,
    ctx: BatchedPassCtx<'_>,
    fused_ww: Option<&WideConnWeights>,
) -> CoreResult<()> {
    let rows = ctx.total_rows;
    let caps = ctx.caps;
    let d = cfg.dim;
    let g = &cfg.gdp;
    let q_dim = g.n_qk_heads * g.qk_head_dim;
    let k_dim = q_dim * g.num_householder;
    let v_out = g.n_v_heads * g.v_head_dim;
    let v_dim = v_out * g.num_householder;
    let nh = g.n_v_heads;
    let nb = nh * g.num_householder;

    if rows <= v8_row_limit(caps) && caps.linear_v8 {
        let split6_args = LinearSplit6Args {
            rows,
            in_dim: d,
            d0: q_dim,
            d1: k_dim,
            d2: v_dim,
            d3: v_out,
            d4: nh,
            d5: nb,
        };
        let split6_views = Split6Views {
            o0: scratch.gdp_q_raw.view(),
            o1: scratch.gdp_k_raw.view(),
            o2: scratch.gdp_v_raw.view(),
            o3: scratch.gdp_gate.view(),
            o4: scratch.gdp_decay.view(),
            o5: scratch.gdp_beta.view(),
        };
        if let Some(mx8) = &w.mx8_in {
            ops::linear_mxfp8_split6(
                backend,
                split6_args,
                scratch.normed.view(),
                mx8,
                w.w_in.view(),
                &split6_views,
            )?;
        } else {
            ops::decode_split6(
                backend,
                split6_args,
                scratch.normed.view(),
                w.w_in.view(),
                w.decode_in.as_ref(),
                &split6_views,
            )?;
        }
    } else if try_gdp_in_mx8_prefill(
        backend, caps, rows, d, q_dim, k_dim, v_dim, v_out, nh, nb, w, scratch, false,
    )? {
        // Done via Track B cuBLASLt MXFP8 + exact 2-pass BF16 decay/beta.
    } else {
        let mut precast_ok = false;
        if rows >= ops::BLAS_MIN_ROWS && backend.as_blas().is_some() {
            ops::f32_to_bf16(
                backend,
                rows * d,
                scratch.normed.view(),
                scratch.x_bf16.view(),
            )?;
            precast_ok = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(0)?,
                scratch.gdp_q_raw.view(),
                0.0,
            )?;
        }
        if precast_ok {
            for (slice_idx, out_dim, dst) in [
                (1usize, k_dim, scratch.gdp_k_raw.view()),
                (2usize, v_dim, scratch.gdp_v_raw.view()),
                (3usize, v_out, scratch.gdp_gate.view()),
            ] {
                if !ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(slice_idx)?,
                    dst,
                    0.0,
                )? {
                    ops::linear_bf16_direct(
                        backend,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim,
                        },
                        scratch.normed.view(),
                        w.in_slice(slice_idx)?,
                        dst,
                    )?;
                }
            }
            if caps.prefill_fast
                && ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(4)?,
                    scratch.gdp_decay.view(),
                    0.0,
                )?
                && ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nb,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                    0.0,
                )?
            {
                ops::f32_to_bf16_lo(
                    backend,
                    rows * d,
                    scratch.normed.view(),
                    scratch.x_bf16.view(),
                )?;
                let _ = ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(4)?,
                    scratch.gdp_decay.view(),
                    1.0,
                )?;
                let _ = ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nb,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                    1.0,
                )?;
            } else {
                ops::linear_bf16_direct(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim: nh,
                    },
                    scratch.normed.view(),
                    w.in_slice(4)?,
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
                    w.in_slice(5)?,
                    scratch.gdp_beta.view(),
                )?;
            }
        } else {
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(0)?,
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
                w.in_slice(1)?,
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
                w.in_slice(2)?,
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
                w.in_slice(3)?,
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
                w.in_slice(4)?,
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
                w.in_slice(5)?,
                scratch.gdp_beta.view(),
            )?;
        }
    }

    let ptr_stride = u64::from(ctx.n_sessions) * shiso_core::DEVICE_POINTER_BYTES;
    let ptrs_buf = scratch
        .batch_ptrs
        .as_ref()
        .expect("allocated by ensure_batch_meta");
    let g_base = (gdp_idx as u64) * 4 * ptr_stride;
    let q_state_ptrs = ptrs_buf.slice(g_base, ptr_stride)?;
    let k_state_ptrs = ptrs_buf.slice(g_base + ptr_stride, ptr_stride)?;
    let v_state_ptrs = ptrs_buf.slice(g_base + 2 * ptr_stride, ptr_stride)?;
    let state_ptrs = ptrs_buf.slice(g_base + 3 * ptr_stride, ptr_stride)?;
    let sess_meta = scratch
        .batch_sess_meta
        .as_ref()
        .expect("allocated by ensure_batch_meta")
        .view();

    if ctx.use_gdp_b1 {
        let (conv_total, layer_floats) = gdp_b1_layout(cfg);
        let num_gdp = cfg.num_gdp_blocks as u32;
        let b1_buf_ptrs = scratch
            .batch_b1_ptrs
            .as_ref()
            .expect("allocated by ensure_batch_meta")
            .slice(0, ptr_stride)?;
        ops::gdp_conv1d_silu_qkv_b1_batch(
            backend,
            GdpConvB1Args {
                rows: ctx.n_sessions,
                q_channels: q_dim,
                k_channels: k_dim,
                v_channels: v_dim,
                kernel_size: g.conv_kernel_size,
                gdp_idx: gdp_idx as u32,
                num_gdp_blocks: num_gdp,
                max_depth: ctx.gdp_b1_depth,
                layer_floats,
            },
            &GdpConvB1BatchViews {
                sess_meta,
                ctrl: scratch.gdp_b1_ctrl.view(),
                q_src: scratch.gdp_q_raw.view(),
                k_src: scratch.gdp_k_raw.view(),
                v_src: scratch.gdp_v_raw.view(),
                q_w: w.q_conv1d.view(),
                k_w: w.k_conv1d.view(),
                v_w: w.v_conv1d.view(),
                q_state_ptrs,
                k_state_ptrs,
                v_state_ptrs,
                b1_buf_ptrs,
                q_dst: scratch.gdp_q.view(),
                k_dst: scratch.gdp_k.view(),
                v_dst: scratch.gdp_v.view(),
            },
        )?;
        ops::gdp_recurrence_b1_batch(
            backend,
            GdpRecB1Args {
                rows: ctx.n_sessions,
                n_heads: g.n_v_heads,
                qk_dim: g.qk_head_dim,
                v_dim: g.v_head_dim,
                num_householder: g.num_householder,
                gdp_idx: gdp_idx as u32,
                num_gdp_blocks: num_gdp,
                max_depth: ctx.gdp_b1_depth,
                conv_total,
                layer_floats,
                eps: 1e-6,
                q_scale: (g.qk_head_dim as f32).powf(-0.5),
            },
            &GdpRecB1BatchViews {
                sess_meta,
                ctrl: scratch.gdp_b1_ctrl.view(),
                q: scratch.gdp_q.view(),
                k: scratch.gdp_k.view(),
                v: scratch.gdp_v.view(),
                decay_in: scratch.gdp_decay.view(),
                beta_in: scratch.gdp_beta.view(),
                a_log: w.a_log.view(),
                dt_bias: w.dt_bias.view(),
                state_ptrs,
                b1_buf_ptrs,
                out: scratch.gdp_rec_out.view(),
            },
        )?;
    } else {
        let save_snaps = u32::from(ctx.save_snaps && snap_target.is_some());
        let (q_snaps, k_snaps, v_snaps, state_snaps) = match snap_target {
            Some(s) if save_snaps != 0 => (
                s.q_conv.view(),
                s.k_conv.view(),
                s.v_conv.view(),
                s.state.view(),
            ),
            _ => (
                scratch.gdp_q.view(),
                scratch.gdp_k.view(),
                scratch.gdp_v.view(),
                scratch.gdp_rec_out.view(),
            ),
        };

        ops::gdp_conv1d_silu_qkv_batch(
            backend,
            GdpConvQkvBatchArgs {
                n_sessions: ctx.n_sessions,
                q_channels: q_dim,
                k_channels: k_dim,
                v_channels: v_dim,
                kernel_size: g.conv_kernel_size,
                save_snaps,
                snap_depth: ctx.snap_depth,
            },
            &GdpConvQkvBatchViews {
                sess_meta,
                q_src: scratch.gdp_q_raw.view(),
                k_src: scratch.gdp_k_raw.view(),
                v_src: scratch.gdp_v_raw.view(),
                q_w: w.q_conv1d.view(),
                k_w: w.k_conv1d.view(),
                v_w: w.v_conv1d.view(),
                q_state_ptrs,
                k_state_ptrs,
                v_state_ptrs,
                q_dst: scratch.gdp_q.view(),
                k_dst: scratch.gdp_k.view(),
                v_dst: scratch.gdp_v.view(),
                q_snaps,
                k_snaps,
                v_snaps,
            },
        )?;

        if caps.prefill_fast
            && save_snaps == 0
            && rows > v8_row_limit(caps)
            && g.qk_head_dim == 128
            && g.num_householder == 3
        {
            ops::gdp_prefill_prep(
                backend,
                GdpPrefillPrepArgs {
                    rows,
                    n_heads: g.n_v_heads,
                    eps: 1e-6,
                    q_scale: (g.qk_head_dim as f32).powf(-0.5),
                },
                &GdpPrefillPrepViews {
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    decay_in: scratch.gdp_decay.view(),
                    beta_in: scratch.gdp_beta.view(),
                    a_log: w.a_log.view(),
                    dt_bias: w.dt_bias.view(),
                    gram_out: scratch.gdp_gram.view(),
                },
            )?;
            ops::gdp_prefill_scan_batch(
                backend,
                GdpPrefillScanBatchArgs {
                    n_sessions: ctx.n_sessions,
                    n_heads: g.n_v_heads,
                    v_dim: g.v_head_dim,
                },
                &GdpPrefillScanBatchViews {
                    sess_meta,
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    v: scratch.gdp_v.view(),
                    gram: scratch.gdp_gram.view(),
                    state_ptrs,
                    out: scratch.gdp_rec_out.view(),
                },
            )?;
        } else {
            ops::gdp_recurrence_batch(
                backend,
                GdpRecBatchArgs {
                    n_sessions: ctx.n_sessions,
                    n_heads: g.n_v_heads,
                    qk_dim: g.qk_head_dim,
                    v_dim: g.v_head_dim,
                    num_householder: g.num_householder,
                    save_snaps,
                    snap_depth: ctx.snap_depth,
                    eps: 1e-6,
                    q_scale: (g.qk_head_dim as f32).powf(-0.5),
                },
                &GdpRecBatchViews {
                    sess_meta,
                    q: scratch.gdp_q.view(),
                    k: scratch.gdp_k.view(),
                    v: scratch.gdp_v.view(),
                    decay_in: scratch.gdp_decay.view(),
                    beta_in: scratch.gdp_beta.view(),
                    a_log: w.a_log.view(),
                    dt_bias: w.dt_bias.view(),
                    state_ptrs,
                    state_snaps,
                    out: scratch.gdp_rec_out.view(),
                },
            )?;
        }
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

    if let Some(conn) = fused_ww {
        fast_wide_write_opt_mx8(
            backend,
            LinearWideWriteArgs {
                rows,
                in_dim: v_out,
                out_dim: d,
                num_streams: cfg.wide_residual.num_residuals,
                has_extra: 0,
                max_forget: cfg.wide_residual.max_forget,
            },
            w.mx8_wo.as_ref(),
            &LinearWideWriteViews {
                x: scratch.gdp_norm_out.view(),
                w: w.wo.view(),
                streams: scratch.streams.view(),
                extra_update: None,
                write_logit: conn.write_logit.view(),
                retention_logit: conn.retention_logit.view(),
            },
        )
    } else {
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: v_out,
                out_dim: d,
            },
            scratch.gdp_norm_out.view(),
            scratch,
            w.wo.view(),
            w.mx8_wo.as_ref(),
            scratch.mixer_out.view(),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal batched Sparse MQA helper forwards borrowed weights, sessions, and batch context"
)]
fn run_sparse_mqa_batched(
    backend: &dyn Backend,
    cfg: &NemoChonkConfig,
    w: &SparseMqaWeights,
    mqa_idx: usize,
    sessions: &HashMap<SessionId, SessionState>,
    scratch: &Scratch,
    ctx: BatchedPassCtx<'_>,
    fused_ww: Option<&WideConnWeights>,
) -> CoreResult<()> {
    let rows = ctx.total_rows;
    let caps = ctx.caps;
    let dsa = cfg.dsa.as_ref().ok_or_else(|| CoreError::ConfigMissing {
        key: "dsa".to_owned(),
    })?;
    let d = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;

    if rows <= v8_row_limit(caps) && caps.linear_v8 {
        let split4_args = LinearSplit4Args {
            rows,
            in_dim: d,
            d0: q_dim,
            d1: kv_dim,
            d2: kv_dim,
            d3: dsa.head_dim,
        };
        let split4_views = Split4Views {
            o0: scratch.mqa_q.view(),
            o1: scratch.mqa_k.view(),
            o2: scratch.mqa_v.view(),
            o3: scratch.idx_k.view(),
        };
        if let Some(mx8) = &w.mx8_in {
            ops::linear_mxfp8_split4(
                backend,
                split4_args,
                scratch.normed.view(),
                mx8,
                w.w_in.view(),
                &split4_views,
            )?;
        } else {
            ops::linear_bf16_split4(
                backend,
                split4_args,
                scratch.normed.view(),
                w.w_in.view(),
                &split4_views,
            )?;
        }
    } else if try_mqa_in_mx8_prefill(
        backend,
        caps,
        rows,
        d,
        q_dim,
        kv_dim,
        dsa.head_dim,
        w,
        scratch,
        false,
    )? {
        // Done via Track B cuBLASLt MXFP8 + exact BF16 idx_k.
    } else {
        let mut precast_ok = false;
        if rows >= ops::BLAS_MIN_ROWS && backend.as_blas().is_some() {
            ops::f32_to_bf16(
                backend,
                rows * d,
                scratch.normed.view(),
                scratch.x_bf16.view(),
            )?;
            precast_ok = ops::linear_bf16_precast(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.x_bf16.view(),
                w.in_slice(0)?,
                scratch.mqa_q.view(),
                0.0,
            )?;
        }
        if precast_ok {
            for (slice_idx, out_dim, dst) in [
                (1usize, kv_dim, scratch.mqa_k.view()),
                (2usize, kv_dim, scratch.mqa_v.view()),
                (3usize, dsa.head_dim, scratch.idx_k.view()),
            ] {
                if !ops::linear_bf16_precast(
                    backend,
                    LinearArgs {
                        rows,
                        in_dim: d,
                        out_dim,
                    },
                    scratch.x_bf16.view(),
                    w.in_slice(slice_idx)?,
                    dst,
                    0.0,
                )? {
                    ops::linear_bf16_direct(
                        backend,
                        LinearArgs {
                            rows,
                            in_dim: d,
                            out_dim,
                        },
                        scratch.normed.view(),
                        w.in_slice(slice_idx)?,
                        dst,
                    )?;
                }
            }
        } else {
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: q_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(0)?,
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
                w.in_slice(1)?,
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
                w.in_slice(2)?,
                scratch.mqa_v.view(),
            )?;
            ops::linear_bf16(
                backend,
                LinearArgs {
                    rows,
                    in_dim: d,
                    out_dim: dsa.head_dim,
                },
                scratch.normed.view(),
                scratch.x_bf16.view(),
                w.in_slice(3)?,
                scratch.idx_k.view(),
            )?;
        }
    }

    let ptr_stride = u64::from(ctx.n_sessions) * shiso_core::DEVICE_POINTER_BYTES;
    let ptrs_buf = scratch
        .batch_ptrs
        .as_ref()
        .expect("allocated by ensure_batch_meta");
    let mqa_base = ((cfg.num_gdp_blocks * 4 + mqa_idx * 2) as u64) * ptr_stride;
    let kv_ptrs = ptrs_buf.slice(mqa_base, ptr_stride)?;
    let idx_k_ptrs = ptrs_buf.slice(mqa_base + ptr_stride, ptr_stride)?;
    let row_meta = scratch
        .batch_row_meta
        .as_ref()
        .expect("allocated by ensure_batch_meta")
        .view();

    ops::mqa_fp8_kv_write_batch(
        backend,
        KvWriteBatchArgs {
            rows,
            head_dim: cfg.head_dim,
            eps: 0.0,
            amax_floor: 0.0,
        },
        row_meta,
        scratch.mqa_k.view(),
        scratch.mqa_v.view(),
        kv_ptrs,
    )?;
    ops::idx_k_cache_write_batch(
        backend,
        KvWriteBatchArgs {
            rows,
            head_dim: dsa.head_dim,
            eps: dsa.norm_eps,
            amax_floor: DSA_IDX_AMAX_FLOOR,
        },
        row_meta,
        scratch.idx_k.view(),
        w.indexer.k_norm_w.view(),
        w.indexer.k_norm_b.view(),
        idx_k_ptrs,
    )?;

    if ctx.max_seq_len > dsa.topk {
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
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads * dsa.head_dim,
            },
            scratch.idx_q_in.view(),
            scratch,
            w.indexer.wq_b.view(),
            w.indexer.mx8_wq_b.as_ref(),
            scratch.idx_q.view(),
        )?;
        fast_linear(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: d,
                out_dim: dsa.n_heads,
            },
            scratch.normed.view(),
            scratch.x_bf16.view(),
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
        let score_stride = ctx.max_seq_len;
        let chunk_rows = idx_score_chunk_rows(ctx.max_seq_len);
        let row_meta_bytes = size_of::<BatchRowMeta>() as u64;
        let mut done = 0u32;
        while done < rows {
            let cr = (rows - done).min(chunk_rows);
            let rm_slice = row_meta.slice(
                u64::from(done) * row_meta_bytes,
                u64::from(cr) * row_meta_bytes,
            )?;
            let q_off = u64::from(done) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
            let q_len = u64::from(cr) * u64::from(dsa.n_heads) * u64::from(dsa.head_dim);
            let w_off = u64::from(done) * u64::from(dsa.n_heads) * 4;
            let w_len = u64::from(cr) * u64::from(dsa.n_heads) * 4;
            let topk_off = u64::from(done) * u64::from(dsa.topk) * 4;
            let topk_len = u64::from(cr) * u64::from(dsa.topk) * 4;
            ops::idx_scores_batch(
                backend,
                IdxScoresBatchArgs {
                    rows: cr,
                    n_heads: dsa.n_heads,
                    head_dim: dsa.head_dim,
                    topk: dsa.topk,
                    score_stride,
                },
                rm_slice,
                scratch.idx_q_fp8.slice(q_off, q_len)?,
                scratch.idx_w_scaled.slice(w_off, w_len)?,
                idx_k_ptrs,
                scores.view(),
            )?;
            if ctx.max_seq_len <= IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                ops::idx_topk_select_batch(
                    backend,
                    IdxTopkBatchArgs {
                        rows: cr,
                        score_stride,
                        topk: dsa.topk,
                    },
                    rm_slice,
                    scores.view(),
                    scratch.idx_topk.slice(topk_off, topk_len)?,
                )?;
            } else {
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
                let score_row_bytes = u64::from(score_stride) * 4;
                let topk_row_bytes = u64::from(dsa.topk) * 4;
                for local_r in 0..cr {
                    let global_r = (done + local_r) as usize;
                    let rm = ctx.row_meta_host[global_r];
                    let seq_len = rm.pos + 1;
                    if seq_len <= dsa.topk {
                        continue;
                    }
                    let s_row =
                        scores.slice(u64::from(local_r) * score_row_bytes, score_row_bytes)?;
                    let t_row = scratch
                        .idx_topk
                        .slice((global_r as u64) * topk_row_bytes, topk_row_bytes)?;
                    let topk_args = IdxTopkArgs {
                        rows: 1,
                        pos0: rm.pos,
                        score_stride,
                        topk: dsa.topk,
                    };
                    if seq_len > IDX_TOPK_MULTIBLOCK_MIN_SEQ {
                        ops::idx_topk_multiblock(
                            backend,
                            topk_args,
                            &IdxTopkMbViews {
                                scores: s_row,
                                hist: hist.view(),
                                meta: meta.view(),
                                topk_out: t_row,
                            },
                        )?;
                    } else {
                        ops::idx_topk_select(backend, topk_args, s_row, t_row)?;
                    }
                }
            }
            done += cr;
        }
    }

    let scale = (cfg.head_dim as f32).powf(-0.5);
    if caps.mqa_sharedkv && rows <= 32 && cfg.head_dim == 256 && cfg.n_heads <= 16 {
        ops::mqa_sharedkv_splitk(
            backend,
            MqaSharedKvArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                pos0: 0,
                topk: dsa.topk,
                use_pos_dev: 0,
                pos_offset: 0,
                scale,
            },
            ops::MqaPositions::Batch(row_meta),
            true,
            &MqaSplitkViews {
                q: scratch.mqa_q.view(),
                kv_cache: kv_ptrs,
                topk_indices: scratch.idx_topk.view(),
                partial_acc: scratch.mqa_splitk_acc.view(),
                partial_ml: scratch.mqa_splitk_ml.view(),
                out: scratch.mqa_attn_out.view(),
            },
        )?;
    } else if caps.prefill_fast && rows > 4 && cfg.head_dim == 256 && cfg.n_heads == 16 {
        ops::mqa_fp8_attn_tc_batch(
            backend,
            MqaAttnBatchArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                topk: dsa.topk,
                scale,
            },
            row_meta,
            scratch.mqa_q.view(),
            kv_ptrs,
            scratch.idx_topk.view(),
            scratch.mqa_attn_out.view(),
        )?;
    } else if cfg.head_dim == 256 && cfg.n_heads <= 16 {
        ops::mqa_fp8_attn_sharedkv_batch(
            backend,
            MqaAttnBatchArgs {
                rows,
                n_heads: cfg.n_heads,
                head_dim: cfg.head_dim,
                topk: dsa.topk,
                scale,
            },
            row_meta,
            scratch.mqa_q.view(),
            kv_ptrs,
            scratch.idx_topk.view(),
            scratch.mqa_attn_out.view(),
        )?;
    } else {
        let q_row_bytes = u64::from(q_dim) * 4;
        let topk_row_bytes = u64::from(dsa.topk) * 4;
        for (r, rm) in ctx.row_meta_host.iter().enumerate() {
            let sid = ctx.sessions[rm.sess_idx as usize];
            let kv_view = sessions
                .get(&sid)
                .ok_or(CoreError::UnknownSession(sid))?
                .mqa[mqa_idx]
                .kv_cache
                .view();
            ops::mqa_fp8_attn(
                backend,
                MqaAttnArgs {
                    rows: 1,
                    n_heads: cfg.n_heads,
                    head_dim: cfg.head_dim,
                    pos0: rm.pos,
                    topk: dsa.topk,
                    scale,
                },
                scratch.mqa_q.slice((r as u64) * q_row_bytes, q_row_bytes)?,
                kv_view,
                scratch
                    .idx_topk
                    .slice((r as u64) * topk_row_bytes, topk_row_bytes)?,
                scratch
                    .mqa_attn_out
                    .slice((r as u64) * q_row_bytes, q_row_bytes)?,
            )?;
        }
    }

    if let Some(conn) = fused_ww {
        fast_wide_write_opt_mx8(
            backend,
            LinearWideWriteArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
                num_streams: cfg.wide_residual.num_residuals,
                has_extra: 0,
                max_forget: cfg.wide_residual.max_forget,
            },
            w.mx8_wo.as_ref(),
            &LinearWideWriteViews {
                x: scratch.mqa_attn_out.view(),
                w: w.wo.view(),
                streams: scratch.streams.view(),
                extra_update: None,
                write_logit: conn.write_logit.view(),
                retention_logit: conn.retention_logit.view(),
            },
        )
    } else {
        fast_linear_mx8_scratch(
            backend,
            caps,
            LinearArgs {
                rows,
                in_dim: q_dim,
                out_dim: d,
            },
            scratch.mqa_attn_out.view(),
            scratch,
            w.wo.view(),
            w.mx8_wo.as_ref(),
            scratch.mixer_out.view(),
        )
    }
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

    /// Runs cross-session batched prefill across `runs` in fair water-filled rounds of
    /// up to `MAX_PASS_ROWS` packed rows, sharing all trunk, MoE, and LM head weight
    /// reads across simultaneous sessions.
    fn prefill_runs_batched(
        &mut self,
        runs: &[PromptRun<'_>],
        produce_logits: bool,
    ) -> CoreResult<()> {
        if runs.is_empty() {
            return Ok(());
        }
        let n = u32::try_from(runs.len()).map_err(|_| CoreError::InvalidValue {
            key: "runs",
            value: "batch exceeds u32".to_owned(),
        })?;
        let mut session_ids = Vec::with_capacity(runs.len());
        for run in runs {
            let len = u32::try_from(run.tokens.len()).map_err(|_| CoreError::InvalidValue {
                key: "tokens",
                value: "prompt exceeds u32".to_owned(),
            })?;
            if len == 0 {
                return Err(CoreError::InvalidValue {
                    key: "tokens",
                    value: "empty token run in batched prefill".to_owned(),
                });
            }
            self.check_context_fit(run.session, len)?;
            session_ids.push(run.session);
        }

        if runs.len() == 1 {
            let run = runs[0];
            if produce_logits {
                self.scratch.ensure_batch_cap(
                    &self.backend,
                    self.config.dim,
                    self.info.vocab,
                    1,
                )?;
                let _ = self.prefill_last(run.session, run.tokens)?;
                let row_bytes = self.info.logits_row_bytes();
                self.backend.copy_d2d(
                    self.scratch.batch_logits.slice(0, row_bytes)?,
                    self.scratch.logits.slice(0, row_bytes)?,
                )?;
                self.backend.copy_d2d(
                    self.scratch.batch_picks.slice(0, 4)?,
                    self.scratch.picks.slice(0, 4)?,
                )?;
            } else {
                self.prefill_chunk(run.session, run.tokens)?;
            }
            return Ok(());
        }

        if !self.supports_batched_gen_prefill() {
            return Err(CoreError::Unsupported {
                what: NO_BATCHED_PROMPT_PASS,
                backend: "nemochonk",
            });
        }
        if !self.can_batch_sessions(&session_ids) {
            return Err(CoreError::Unsupported {
                what: "duplicate session in batched prefill",
                backend: "nemochonk",
            });
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let eps = self.config.norm_eps;
        let hidden_row_bytes = u64::from(d) * 4;
        let peak_rows = runs
            .iter()
            .map(|r| r.tokens.len())
            .sum::<usize>()
            .min(MAX_PASS_ROWS as usize) as u32;
        self.ensure_scratch(peak_rows)?;
        if produce_logits {
            self.scratch
                .ensure_batch_cap(&self.backend, d, self.info.vocab, n)?;
            if self.scratch.ensure_argmax_cap(&self.backend, n)? {
                self.invalidate_graphs();
            }
        }

        // Compute interior hint and branch boundaries per session so batched
        // prefill creates the same shared-prefix checkpoints as solo prefill.
        let run_boundaries: Vec<Vec<usize>> = runs
            .iter()
            .map(|r| self.interior_boundaries(r.session, r.tokens))
            .collect::<CoreResult<Vec<_>>>()?;
        let mut cursors = vec![0usize; runs.len()];
        loop {
            let active: Vec<usize> = runs
                .iter()
                .enumerate()
                .filter_map(|(idx, r)| (cursors[idx] < r.tokens.len()).then_some(idx))
                .collect();
            if active.is_empty() {
                break;
            }

            // Cap each session's round limit at its next interior boundary.
            let round_limits: Vec<usize> = active
                .iter()
                .map(|&orig_idx| {
                    let cur = cursors[orig_idx];
                    run_boundaries[orig_idx]
                        .iter()
                        .copied()
                        .find(|&b| b > cur)
                        .unwrap_or(runs[orig_idx].tokens.len())
                })
                .collect();

            // Fair water-filling across active sessions up to `MAX_PASS_ROWS` packed rows.
            let mut takes = vec![0usize; active.len()];
            let mut rem_budget = MAX_PASS_ROWS as usize;
            let mut unfilled = active.len();
            while rem_budget > 0 && unfilled > 0 {
                let share = (rem_budget / unfilled).max(1);
                let mut progress = false;
                let mut next_unfilled = 0usize;
                for (slot_i, &limit) in round_limits.iter().enumerate() {
                    let orig_idx = active[slot_i];
                    let left = (limit - cursors[orig_idx]) - takes[slot_i];
                    if left == 0 {
                        continue;
                    }
                    let add = left.min(share).min(rem_budget);
                    if add > 0 {
                        takes[slot_i] += add;
                        rem_budget -= add;
                        progress = true;
                    }
                    if left > add {
                        next_unfilled += 1;
                    }
                    if rem_budget == 0 {
                        break;
                    }
                }
                if !progress {
                    break;
                }
                unfilled = next_unfilled;
            }

            let mut spans: Vec<(SessionId, &[TokenId])> = Vec::with_capacity(active.len());
            let mut finishing: Vec<(usize, u32)> = Vec::new();
            let mut row_cursor = 0u32;
            for (&orig_idx, &take) in active.iter().zip(&takes) {
                if take == 0 {
                    continue;
                }
                let start = cursors[orig_idx];
                let end = start + take;
                spans.push((runs[orig_idx].session, &runs[orig_idx].tokens[start..end]));
                if end == runs[orig_idx].tokens.len() {
                    finishing.push((orig_idx, row_cursor + (take as u32) - 1));
                }
                row_cursor += take as u32;
            }

            if spans.len() == 1 {
                let (sid, slice) = spans[0];
                self.forward_tokens(sid, slice, ForwardMode::PrefillNoLogits)?;
                if produce_logits && let Some(&(orig_idx, last_row)) = finishing.first() {
                    let dst = self
                        .scratch
                        .batch_final_hidden
                        .slice((orig_idx as u64) * hidden_row_bytes, hidden_row_bytes)?;
                    if self.mtp.is_some() {
                        self.backend.copy_d2d(
                            dst,
                            self.scratch
                                .final_hidden_all
                                .slice(u64::from(last_row) * hidden_row_bytes, hidden_row_bytes)?,
                        )?;
                    } else {
                        let stream_bytes = u64::from(num_streams) * hidden_row_bytes;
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
                                .slice(u64::from(last_row) * stream_bytes, stream_bytes)?,
                            self.weights.final_read_logit.view(),
                            self.weights.final_norm.view(),
                            dst,
                        )?;
                    }
                }
            } else {
                self.forward_blocks_batched(
                    &spans,
                    BatchedForwardMode::Prefill {
                        capture_last_hidden: produce_logits && !finishing.is_empty(),
                    },
                )?;
                if produce_logits {
                    for &(orig_idx, last_row) in &finishing {
                        self.backend.copy_d2d(
                            self.scratch
                                .batch_final_hidden
                                .slice((orig_idx as u64) * hidden_row_bytes, hidden_row_bytes)?,
                            self.scratch
                                .final_hidden_all
                                .slice(u64::from(last_row) * hidden_row_bytes, hidden_row_bytes)?,
                        )?;
                    }
                }
            }

            for (&orig_idx, &take) in active.iter().zip(&takes) {
                if take == 0 {
                    continue;
                }
                let start = cursors[orig_idx];
                let end = start + take;
                let sid = runs[orig_idx].session;
                self.append_session_tokens(sid, &runs[orig_idx].tokens[start..end])?;
                cursors[orig_idx] = end;
                let hit_shared = run_boundaries[orig_idx].binary_search(&end).is_ok();
                if hit_shared && !(produce_logits && end == runs[orig_idx].tokens.len()) {
                    self.commit_session_span(sid, CommitBoundary::Shared, LogitsSource::None)?;
                }
            }
        }

        if produce_logits {
            fast_linear(
                self.backend.as_ref(),
                self.caps,
                LinearArgs {
                    rows: n,
                    in_dim: d,
                    out_dim: self.config.vocab_size,
                },
                self.scratch.batch_final_hidden.view(),
                self.scratch.x_bf16.view(),
                self.weights.lm_head(),
                self.scratch.batch_logits.view(),
            )?;
            if let Some((sup_buf, n_sup)) = &self.suppressed
                && *n_sup > 0
            {
                ops::suppress_logits_f32(
                    self.backend.as_ref(),
                    SuppressArgs {
                        rows: n,
                        vocab: self.config.vocab_size,
                        n_suppressed: *n_sup,
                    },
                    sup_buf.view(),
                    self.scratch.batch_logits.view(),
                )?;
            }
            self.run_argmax(
                n,
                self.scratch.batch_logits.view(),
                self.scratch.batch_picks.view(),
            )?;
            for (i, run) in runs.iter().enumerate() {
                self.commit_session_span(
                    run.session,
                    CommitBoundary::PromptEnd,
                    LogitsSource::BatchScratch(i),
                )?;
            }
        } else {
            for run in runs {
                let needs_commit = self
                    .sessions
                    .get(&run.session)
                    .is_some_and(|s| s.pos > s.synced_pos);
                if needs_commit {
                    self.commit_session_span(
                        run.session,
                        CommitBoundary::Step,
                        LogitsSource::None,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn now_secs(&self) -> f64 {
        self.clock_origin.elapsed().as_secs_f64()
    }

    fn session_ablat_digest(&self, abliteration: bool) -> Option<&[u8; 32]> {
        if abliteration {
            self.runtime_abliteration.as_ref().map(|rt| &rt.edit_digest)
        } else {
            None
        }
    }

    fn append_session_tokens(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        let ablat = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?
            .abliteration;
        let digest = self.session_ablat_digest(ablat).copied();
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let start_pos = sess.history.len();
        sess.history.extend_from_slice(tokens);
        build_cache_tokens(
            start_pos,
            tokens,
            sess.media_key.as_ref(),
            digest.as_ref(),
            &mut sess.cache_path,
        );
        Ok(())
    }

    /// Computes strict interior split offsets (relative to `tokens`, in `1..tokens.len()`)
    /// where prefill should pause and commit a shared checkpoint: message hints and
    /// the radix tree's branch point for this prompt.
    fn interior_boundaries(
        &self,
        session: SessionId,
        tokens: &[TokenId],
    ) -> CoreResult<Vec<usize>> {
        if tokens.len() <= 1 || self.cache_opts.ckpt_slots == 0 {
            return Ok(Vec::new());
        }
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let base_pos = sess.history.len();
        let end_pos = base_pos + tokens.len();
        let digest = self.session_ablat_digest(sess.abliteration);
        let mut full_path = Vec::with_capacity(end_pos);
        full_path.extend_from_slice(&sess.cache_path);
        build_cache_tokens(
            base_pos,
            tokens,
            sess.media_key.as_ref(),
            digest,
            &mut full_path,
        );
        let branch = usize::try_from(self.cache.branch_point(&full_path)).unwrap_or(usize::MAX);

        let mut offsets = Vec::new();
        for &h in &sess.hints {
            let h_usize = usize::try_from(h).unwrap_or(usize::MAX);
            if h_usize > base_pos && h_usize < end_pos && sess.keyed_at(h) {
                offsets.push(h_usize - base_pos);
            }
        }
        if let Some(mk) = sess.media_key.as_ref() {
            for span in &mk.spans {
                for boundary in [span.start(), span.end()] {
                    let b_usize = usize::try_from(boundary).unwrap_or(usize::MAX);
                    if b_usize > base_pos && b_usize < end_pos && sess.keyed_at(boundary) {
                        offsets.push(b_usize - base_pos);
                    }
                }
            }
        }
        if branch > base_pos && branch < end_pos {
            let branch_u32 = u32::try_from(branch).unwrap_or(u32::MAX);
            if sess.keyed_at(branch_u32) {
                offsets.push(branch - base_pos);
            }
        }
        offsets.sort_unstable();
        offsets.dedup();
        Ok(offsets)
    }

    /// Runs `tokens` for `session` split at interior hint/branch boundaries and
    /// `MAX_PASS_ROWS`, committing spans and checkpoints along the way.
    fn prefill_with_boundaries(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        need_logits: bool,
    ) -> CoreResult<()> {
        let boundaries = self.interior_boundaries(session, tokens)?;
        let mut done = 0usize;
        let total = tokens.len();
        while done < total {
            let next_b = boundaries.iter().copied().find(|&b| b > done);
            let limit = next_b.unwrap_or(total);
            let take = choose_prefill_chunk(limit - done);
            let end = done + take;
            let at_end = end == total;
            let mode = if need_logits && at_end {
                ForwardMode::PrefillLastLogits
            } else {
                ForwardMode::PrefillNoLogits
            };
            self.forward_tokens(session, &tokens[done..end], mode)?;
            self.append_session_tokens(session, &tokens[done..end])?;
            if need_logits && at_end {
                self.commit_session_span(
                    session,
                    CommitBoundary::PromptEnd,
                    LogitsSource::SingleScratch,
                )?;
            } else if next_b == Some(end) {
                self.commit_session_span(session, CommitBoundary::Shared, LogitsSource::None)?;
            } else {
                self.commit_session_span(session, CommitBoundary::Step, LogitsSource::None)?;
            }
            done = end;
        }
        Ok(())
    }

    /// Copies newly written MQA + MTP KV/indexer rows `[sess.synced_pos .. sess.pos)`
    /// from `session`'s contiguous device buffers into its `KvCache` frontier pages.
    fn sync_session_pages(&mut self, session: SessionId) -> CoreResult<()> {
        let (pos, synced_pos) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (sess.pos, sess.synced_pos)
        };
        if pos <= synced_pos {
            return Ok(());
        }
        let now = self.now_secs();
        let cache = Arc::clone(&self.cache);
        let needed_pages = pos.div_ceil(PAGE_TOKENS);
        {
            let sess = self
                .sessions
                .get_mut(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let frontier = sess.frontier.as_mut().ok_or(CoreError::Unsupported {
                what: "session without active cache frontier",
                backend: "nemochonk",
            })?;
            if !frontier.grow_to(pos).map_err(cache_err)? {
                let have = u32::try_from(frontier.pages()).unwrap_or(u32::MAX);
                let need = needed_pages.saturating_sub(have).max(1);
                let _ = cache.evict_to(need, now);
                if !frontier.grow_to(pos).map_err(cache_err)? {
                    // Pool is completely pinned by live sessions; leave pages unsynced
                    // for this span (prefix caching degrades gracefully without failing generation).
                    return Ok(());
                }
            }
        }

        let page_ids: Vec<PageId> = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let frontier = sess.frontier.as_ref().expect("checked above");
            frontier.table().as_slice().to_vec()
        };
        let first_page = usize::try_from(synced_pos / PAGE_TOKENS).unwrap_or(0);
        let last_page = usize::try_from((pos - 1) / PAGE_TOKENS).unwrap_or(0);
        let layout = self.page_layout;
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        for (p, &page_id) in page_ids
            .iter()
            .enumerate()
            .take(last_page + 1)
            .skip(first_page)
        {
            let p_u32 = u32::try_from(p).unwrap_or(u32::MAX);
            let p_start = p_u32 * PAGE_TOKENS;
            let from_pos = synced_pos.max(p_start);
            let to_pos = pos.min(p_start + PAGE_TOKENS);
            let row_start = from_pos - p_start;
            let count = to_pos - from_pos;
            self.page_arena.with_page(page_id, true, |page_view| {
                for (m, mqa_state) in sess.mqa.iter().enumerate().take(layout.num_mqa) {
                    let (kv_off, kv_len) = layout.mqa_kv_slice(m, row_start, count);
                    let (idx_off, idx_len) = layout.mqa_idx_slice(m, row_start, count);
                    let src_kv_off = u64::from(from_pos) * layout.mqa_kv_row;
                    let src_idx_off = u64::from(from_pos) * layout.mqa_idx_row;
                    self.backend.copy_d2d(
                        page_view.slice(kv_off, kv_len)?,
                        mqa_state.kv_cache.view().slice(src_kv_off, kv_len)?,
                    )?;
                    self.backend.copy_d2d(
                        page_view.slice(idx_off, idx_len)?,
                        mqa_state.idx_k_cache.view().slice(src_idx_off, idx_len)?,
                    )?;
                }
                if let Some(mtp) = &self.mtp {
                    // Shifted-by-1 alignment: token `k >= 1` stores MTP slot `k - 1`
                    // in page row `k % PAGE_TOKENS` so earlier pages remain immutable.
                    let mtp_from = from_pos.max(1);
                    if mtp_from < to_pos {
                        let mtp_row_start = mtp_from - p_start;
                        let mtp_count = to_pos - mtp_from;
                        let mtp_slot_start = mtp_from - 1;
                        for l in 0..layout.num_mtp {
                            let (kv_off, kv_len) = layout.mtp_kv_slice(l, mtp_row_start, mtp_count);
                            let (idx_off, idx_len) =
                                layout.mtp_idx_slice(l, mtp_row_start, mtp_count);
                            mtp.copy_kv_range_to(
                                session,
                                l,
                                mtp_slot_start,
                                mtp_count,
                                page_view.slice(kv_off, kv_len)?,
                                page_view.slice(idx_off, idx_len)?,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
        }
        if let Some(sess_mut) = self.sessions.get_mut(&session) {
            sess_mut.synced_pos = pos;
        }
        Ok(())
    }

    /// Restores MQA + MTP KV/indexer rows `[0 .. pos)` from `table` pages into
    /// `session`'s contiguous device buffers.
    fn restore_session_pages(
        &mut self,
        session: SessionId,
        table: &[PageId],
        pos: u32,
    ) -> CoreResult<()> {
        if pos == 0 {
            return Ok(());
        }
        let _ = self.ensure_session_kv(session, pos)?;
        let layout = self.page_layout;
        let n_pages = usize::try_from(pos.div_ceil(PAGE_TOKENS)).unwrap_or(0);
        if table.len() < n_pages {
            return Err(CoreError::ShapeMismatch {
                field: "restored page table",
                expected: n_pages as u64,
                got: table.len() as u64,
            });
        }
        for (p, &page_id) in table.iter().enumerate().take(n_pages) {
            let p_u32 = u32::try_from(p).unwrap_or(u32::MAX);
            let p_start = p_u32 * PAGE_TOKENS;
            let to_pos = pos.min(p_start + PAGE_TOKENS);
            let count = to_pos - p_start;
            self.page_arena.with_page(page_id, false, |page_view| {
                let sess = self
                    .sessions
                    .get(&session)
                    .ok_or(CoreError::UnknownSession(session))?;
                for (m, mqa_state) in sess.mqa.iter().enumerate().take(layout.num_mqa) {
                    let (kv_off, kv_len) = layout.mqa_kv_slice(m, 0, count);
                    let (idx_off, idx_len) = layout.mqa_idx_slice(m, 0, count);
                    let dst_kv_off = u64::from(p_start) * layout.mqa_kv_row;
                    let dst_idx_off = u64::from(p_start) * layout.mqa_idx_row;
                    self.backend.copy_d2d(
                        mqa_state.kv_cache.view().slice(dst_kv_off, kv_len)?,
                        page_view.slice(kv_off, kv_len)?,
                    )?;
                    self.backend.copy_d2d(
                        mqa_state.idx_k_cache.view().slice(dst_idx_off, idx_len)?,
                        page_view.slice(idx_off, idx_len)?,
                    )?;
                }
                if let Some(mtp) = &mut self.mtp {
                    let mtp_from = p_start.max(1);
                    if mtp_from < to_pos {
                        let mtp_row_start = mtp_from - p_start;
                        let mtp_count = to_pos - mtp_from;
                        let mtp_slot_start = mtp_from - 1;
                        for l in 0..layout.num_mtp {
                            let (kv_off, kv_len) = layout.mtp_kv_slice(l, mtp_row_start, mtp_count);
                            let (idx_off, idx_len) =
                                layout.mtp_idx_slice(l, mtp_row_start, mtp_count);
                            mtp.copy_kv_range_from(
                                session,
                                l,
                                mtp_slot_start,
                                mtp_count,
                                page_view.slice(kv_off, kv_len)?,
                                page_view.slice(idx_off, idx_len)?,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Snapshots `session`'s 32 GDP recurrent blocks (+ MTP `pending_h` when
    /// active) into `self.staging_ckpt`.
    fn snapshot_session_blob(&mut self, session: SessionId) -> CoreResult<()> {
        self.flush_gdp_b1(session)?;
        let blob = self.blob_layout;
        let total = usize::try_from(blob.ckpt_bytes).unwrap_or(usize::MAX);
        self.staging_ckpt.resize(total, 0);
        self.backend.sync()?;
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let mut off = 0usize;
        let q_len = usize::try_from(blob.q_bytes).unwrap_or(0);
        let k_len = usize::try_from(blob.k_bytes).unwrap_or(0);
        let v_len = usize::try_from(blob.v_bytes).unwrap_or(0);
        let s_len = usize::try_from(blob.state_bytes).unwrap_or(0);
        for g in &sess.gdp {
            self.backend
                .copy_d2h(g.q_conv.view(), &mut self.staging_ckpt[off..off + q_len])?;
            off += q_len;
            self.backend
                .copy_d2h(g.k_conv.view(), &mut self.staging_ckpt[off..off + k_len])?;
            off += k_len;
            self.backend
                .copy_d2h(g.v_conv.view(), &mut self.staging_ckpt[off..off + v_len])?;
            off += v_len;
            self.backend
                .copy_d2h(g.state.view(), &mut self.staging_ckpt[off..off + s_len])?;
            off += s_len;
        }
        if let Some(mtp) = &self.mtp {
            let p_len = usize::try_from(blob.mtp_pending_h_bytes).unwrap_or(0);
            mtp.snapshot_pending_h(session, &mut self.staging_ckpt[off..off + p_len])?;
        }
        Ok(())
    }

    /// Restores `session`'s 32 GDP recurrent blocks (+ MTP `pending_h` when
    /// active) from `blob_bytes`.
    fn restore_session_blob(
        &mut self,
        session: SessionId,
        pos: u32,
        blob_bytes: &[u8],
    ) -> CoreResult<()> {
        let blob = self.blob_layout;
        let total = usize::try_from(blob.ckpt_bytes).unwrap_or(usize::MAX);
        if blob_bytes.len() != total {
            return Err(CoreError::ShapeMismatch {
                field: "nemochonk checkpoint blob",
                expected: blob.ckpt_bytes,
                got: blob_bytes.len() as u64,
            });
        }
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        sess.gdp_pending_tau = 0;
        sess.gdp_read_bank = 0;
        let mut off = 0usize;
        let q_len = usize::try_from(blob.q_bytes).unwrap_or(0);
        let k_len = usize::try_from(blob.k_bytes).unwrap_or(0);
        let v_len = usize::try_from(blob.v_bytes).unwrap_or(0);
        let s_len = usize::try_from(blob.state_bytes).unwrap_or(0);
        for g in &sess.gdp {
            self.backend
                .copy_h2d(g.q_conv.view(), &blob_bytes[off..off + q_len])?;
            off += q_len;
            self.backend
                .copy_h2d(g.k_conv.view(), &blob_bytes[off..off + k_len])?;
            off += k_len;
            self.backend
                .copy_h2d(g.v_conv.view(), &blob_bytes[off..off + v_len])?;
            off += v_len;
            self.backend
                .copy_h2d(g.state.view(), &blob_bytes[off..off + s_len])?;
            off += s_len;
        }
        if let Some(mtp) = &mut self.mtp {
            let p_len = usize::try_from(blob.mtp_pending_h_bytes).unwrap_or(0);
            mtp.restore_pending_h(session, pos, &blob_bytes[off..off + p_len])?;
        }
        Ok(())
    }

    /// Commits `session`'s newly written span to `KvCache`, snapshotting GDP +
    /// MTP state (and optional frontier logits) at earned/periodic boundaries.
    fn commit_session_span(
        &mut self,
        session: SessionId,
        boundary: CommitBoundary,
        logits_src: LogitsSource,
    ) -> CoreResult<()> {
        if boundary == CommitBoundary::Step {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let crossed_page = sess.pos / PAGE_TOKENS > sess.synced_pos / PAGE_TOKENS;
            let periodic = sess.pos > 0 && sess.pos.is_multiple_of(PERIODIC_CKPT_ROWS);
            if !crossed_page && !periodic {
                return Ok(());
            }
        }
        self.sync_session_pages(session)?;
        let now = self.now_secs();
        let (q, synced, scoring, keyed_at, resumed_at, can_admit_periodic) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let q = sess.pos;
            let periodic =
                boundary == CommitBoundary::Step && q > 0 && q.is_multiple_of(PERIODIC_CKPT_ROWS);
            let periodic_ok = periodic
                && sess.frontier.as_ref().is_some_and(|fr| {
                    self.cache
                        .next_admission(fr, &sess.cache_path, &[], PERIODIC_CKPT_ROWS)
                        == Some(q)
                });
            (
                q,
                sess.synced_pos,
                sess.scoring,
                sess.keyed_at(q),
                sess.resumed_at,
                periodic_ok,
            )
        };
        // If the page pool could not grow to cover `q`, skip committing this span.
        if q == 0 || synced < q {
            return Ok(());
        }
        let earned = boundary.earned();
        let wanted = !scoring || boundary == CommitBoundary::Shared;
        let mtp_ready = self
            .mtp
            .as_ref()
            .is_none_or(|m| m.session_has_pending_h(session));
        let admit = (earned || can_admit_periodic)
            && wanted
            && mtp_ready
            && keyed_at
            && self.cache_opts.ckpt_slots > 0;

        let mut has_logits = false;
        if admit {
            self.snapshot_session_blob(session)?;
            let row_u64 = self.info.logits_row_bytes();
            let row_bytes = usize::try_from(row_u64).unwrap_or(0);
            match logits_src {
                LogitsSource::None => {}
                LogitsSource::SingleScratch => {
                    let lv = self.scratch.logits.slice(0, row_u64)?;
                    self.staging_logits.resize(row_bytes, 0);
                    self.backend.copy_d2h(lv, &mut self.staging_logits)?;
                    has_logits = true;
                }
                LogitsSource::BatchScratch(idx) => {
                    let lv = self
                        .scratch
                        .batch_logits
                        .slice((idx as u64) * row_u64, row_u64)?;
                    self.staging_logits.resize(row_bytes, 0);
                    self.backend.copy_d2h(lv, &mut self.staging_logits)?;
                    has_logits = true;
                }
            }
        }
        let reason = match boundary {
            CommitBoundary::Shared => Reason::AgentSystem,
            _ if resumed_at == 0 => Reason::Cold,
            _ => Reason::Continued,
        };
        let mut opts = CommitOpts::span(&[]);
        if admit {
            opts = opts.checkpoint(self.staging_ckpt.as_slice(), earned);
            if scoring {
                opts = opts.scoring();
            }
            if has_logits {
                opts = opts.logits_row(self.staging_logits.as_slice());
            }
            if earned && !scoring {
                opts = opts.persist(reason);
            }
        }
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let Some(frontier) = sess.frontier.as_mut() else {
            return Ok(());
        };
        self.cache
            .commit(frontier, &sess.cache_path, q, opts, now)
            .map_err(cache_err)
    }

    fn has_pending_verify(&self, session: SessionId) -> bool {
        self.pending_verify
            .as_ref()
            .is_some_and(|p| p.session == session)
            || self
                .pending_verify_batch
                .as_ref()
                .is_some_and(|b| b.entries.iter().any(|e| e.session == session))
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
        let default_ablat = self
            .runtime_abliteration
            .as_ref()
            .is_some_and(|rt| rt.always);
        let gdp_b1_buf = if self.supports_gdp_b1() {
            let (_, layer_floats) = gdp_b1_layout(&self.config);
            let bytes = 2u64
                * u64::from(self.draft_depth)
                * (self.config.num_gdp_blocks as u64)
                * u64::from(layer_floats)
                * 4;
            Some(alloc_zeroed(
                &self.backend,
                MemTag::RecurrentRollback,
                bytes,
            )?)
        } else {
            None
        };
        let frontier = self.cache.cold_frontier();
        self.sessions.insert(
            id,
            SessionState {
                pos: 0,
                kv_cap,
                max_kv_cap,
                abliteration: default_ablat,
                gdp,
                mqa,
                history: Vec::new(),
                cache_path: Vec::new(),
                frontier: Some(frontier),
                synced_pos: 0,
                resumed_at: 0,
                hints: Vec::new(),
                scoring: false,
                media: false,
                media_key: None,
                gdp_b1_buf,
                gdp_pending_tau: 0,
                gdp_read_bank: 0,
            },
        );
        Ok(id)
    }

    fn set_session_abliteration(&mut self, session: SessionId, enabled: bool) -> CoreResult<()> {
        let Some(rt) = self.runtime_abliteration.as_ref() else {
            return Ok(());
        };
        let effective = enabled || rt.always;
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        if sess.abliteration != effective {
            if sess.pos > 0 {
                return Err(CoreError::Unsupported {
                    what: "changing session abliteration after tokens have been written",
                    backend: "nemochonk",
                });
            }
            sess.abliteration = effective;
            self.invalidate_graphs();
        }
        Ok(())
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        self.invalidate_graphs();
        if self
            .pending_verify
            .as_ref()
            .is_some_and(|p| p.session == session)
        {
            self.pending_verify = None;
        }
        if self
            .pending_verify_batch
            .as_ref()
            .is_some_and(|p| p.entries.iter().any(|e| e.session == session))
        {
            self.pending_verify_batch = None;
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
        self.invalidate_graphs();
        if ids.is_empty() {
            self.suppressed = None;
            self.suppressed_mask = None;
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

        let mask_words = self.info.vocab.div_ceil(32) as usize;
        let mut mask_host = vec![0u32; mask_words];
        for &id in &raw {
            if id < self.info.vocab {
                mask_host[(id >> 5) as usize] |= 1u32 << (id & 31);
            }
        }
        let mask_buf = alloc_tagged(
            &self.backend,
            MemTag::Activations,
            (mask_words * 4).max(4) as u64,
        )?;
        self.backend
            .copy_h2d(mask_buf.view(), cast_slice(&mask_host))?;
        self.suppressed_mask = Some(mask_buf);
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
        self.prefill_with_boundaries(session, tokens, false)
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        let rows = u32::try_from(tokens.len()).map_err(|_| CoreError::InvalidValue {
            key: "tokens",
            value: "prompt exceeds u32".to_owned(),
        })?;
        self.check_context_fit(session, rows)?;
        self.prefill_with_boundaries(session, tokens, true)?;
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
            self.append_session_tokens(steps[0].session, &[steps[0].token])?;
            self.commit_session_span(steps[0].session, CommitBoundary::Step, LogitsSource::None)?;
            return Logits::new(self.scratch.logits.slice(0, row_bytes)?, 1, self.info.vocab)?
                .with_picks(self.scratch.picks.slice(0, 4)?);
        }
        let n = u32::try_from(steps.len()).map_err(|_| CoreError::InvalidValue {
            key: "steps",
            value: "batch exceeds u32".to_owned(),
        })?;
        let session_ids: Vec<SessionId> = steps.iter().map(|s| s.session).collect();
        if n <= MAX_PASS_ROWS && self.can_batch_sessions(&session_ids) {
            let token_slices: Vec<[TokenId; 1]> = steps.iter().map(|s| [s.token]).collect();
            let spans: Vec<(SessionId, &[TokenId])> = steps
                .iter()
                .zip(&token_slices)
                .map(|(s, tok)| (s.session, tok.as_slice()))
                .collect();
            self.forward_blocks_batched(&spans, BatchedForwardMode::DecodeLogits)?;
            for step in steps {
                self.append_session_tokens(step.session, &[step.token])?;
                self.commit_session_span(step.session, CommitBoundary::Step, LogitsSource::None)?;
            }
            return Logits::new(
                self.scratch
                    .batch_logits
                    .slice(0, u64::from(n) * row_bytes)?,
                n,
                self.info.vocab,
            )?
            .with_picks(self.scratch.batch_picks.slice(0, u64::from(n) * 4)?);
        }

        // Serial fallback for non-batched backends, duplicate sessions, or oversized batches.
        self.scratch
            .ensure_batch_cap(&self.backend, self.config.dim, self.info.vocab, n)?;
        for (i, step) in steps.iter().enumerate() {
            self.forward_tokens(step.session, &[step.token], ForwardMode::PrefillLastLogits)?;
            self.append_session_tokens(step.session, &[step.token])?;
            self.commit_session_span(step.session, CommitBoundary::Step, LogitsSource::None)?;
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

    fn prefill_chunk_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<()> {
        self.prefill_runs_batched(runs, false)
    }

    fn prefill_last_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<Logits<'_>> {
        if runs.is_empty() {
            return Logits::new(self.scratch.batch_logits.slice(0, 0)?, 0, self.info.vocab);
        }
        let n = u32::try_from(runs.len()).map_err(|_| CoreError::InvalidValue {
            key: "runs",
            value: "batch exceeds u32".to_owned(),
        })?;
        self.prefill_runs_batched(runs, true)?;
        let row_bytes = self.info.logits_row_bytes();
        Logits::new(
            self.scratch
                .batch_logits
                .slice(0, u64::from(n) * row_bytes)?,
            n,
            self.info.vocab,
        )?
        .with_picks(self.scratch.batch_picks.slice(0, u64::from(n) * 4)?)
    }

    fn supports_batched_gen_prefill(&self) -> bool {
        self.caps.batched_sessions
            && !self.has_streaming_bank
            && self.backend.as_pointers().is_some()
    }

    fn teardown(&mut self) -> CoreResult<()> {
        self.invalidate_graphs();
        self.pending_verify = None;
        self.pending_verify_batch = None;
        if let Some(mtp) = &mut self.mtp {
            mtp.clear_sessions();
        }
        self.sessions.clear();
        self.page_arena.clear();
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
        if let Some(sess) = self.sessions.get_mut(&session) {
            sess.media = true;
        }

        let d = self.config.dim;
        let num_streams = self.config.wide_residual.num_residuals;
        let row_bytes = u64::from(d) * 4;
        // Split at interior hint / media-span / branch boundaries (matching
        // `prefill_with_boundaries`) and cap each pass at `MAX_PASS_ROWS` so
        // system prompts before an image and images themselves are checkpointed
        // for subsequent requests and multi-turn reuse.
        let boundaries = self.interior_boundaries(session, tokens)?;
        self.ensure_scratch(rows.min(MAX_PASS_ROWS))?;
        let mut pads = pad_positions.into_iter().enumerate().peekable();
        let mut done = 0usize;
        let total = tokens.len();
        while done < total {
            let next_b = boundaries.iter().copied().find(|&b| b > done);
            let limit = next_b.unwrap_or(total);
            let take = choose_prefill_chunk(limit - done);
            let pass = u32::try_from(take).unwrap_or(MAX_PASS_ROWS);
            let end = done + take;
            let raw_ids: Vec<u32> = tokens[done..end].iter().map(|t| t.get()).collect();
            self.backend.copy_h2d(
                self.scratch.tokens.slice(0, u64::from(pass) * 4)?,
                cast_slice(&raw_ids),
            )?;
            ops::embed_f32(
                self.backend.as_ref(),
                EmbedF32Args {
                    rows: pass,
                    hidden: d,
                },
                self.scratch.tokens.view(),
                self.weights.tok_embeddings.view(),
                self.scratch.embeds_f32.view(),
            )?;
            // Vision indices span passes, but scratch starts at row zero each time.
            while let Some((src_idx, pos)) = pads.next_if(|&(_, pos)| pos < end) {
                let src = media.rows().slice(src_idx as u64 * row_bytes, row_bytes)?;
                let offset = (pos - done) as u64 * row_bytes;
                self.backend
                    .copy_d2d(self.scratch.embeds_f32.slice(offset, row_bytes)?, src)?;
            }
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
            let at_end = end == total;
            let mode = if at_end {
                ForwardMode::PrefillLastLogits
            } else {
                ForwardMode::PrefillNoLogits
            };
            self.forward_already_embedded(session, pass, mode, false)?;
            self.append_session_tokens(session, &tokens[done..end])?;
            if at_end {
                self.commit_session_span(
                    session,
                    CommitBoundary::PromptEnd,
                    LogitsSource::SingleScratch,
                )?;
            } else if next_b == Some(end) {
                self.commit_session_span(session, CommitBoundary::Shared, LogitsSource::None)?;
            } else {
                self.commit_session_span(session, CommitBoundary::Step, LogitsSource::None)?;
            }
            done = end;
        }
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

        let prof = step_prof_level() >= 1;
        if prof {
            let fits_topk = self
                .config
                .dsa
                .as_ref()
                .is_none_or(|dsa| pos0 + depth < dsa.topk);
            self.step_prof
                .begin_step("speculate_greedy", 1, fits_topk && step_prof_level() < 2);
        }
        let t_draft = prof.then(Instant::now);
        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let suppressed_mask_view = self.suppressed_mask.as_ref().map(DeviceBuffer::view);
        let drafts = self
            .mtp
            .as_mut()
            .expect("checked above")
            .draft_block(&DraftBlockDesc {
                hint: DraftHint::greedy(),
                session,
                first,
                depth,
                tok_embeddings: self.weights.tok_embeddings.view(),
                lm_head: self.weights.lm_head(),
                lm_mx8: self.weights.mx8_head.as_ref(),
                lm_shadows: self.weights.lm_shadows.as_ref(),
                pca_head: self.weights.pca_draft_head.as_ref(),
                suppressed: suppressed_view,
                suppressed_mask: suppressed_mask_view,
            })?;
        if let Some(t0) = t_draft {
            self.step_prof.cur_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(first);
        block.extend_from_slice(&drafts);
        let block_len = block.len();

        let t_ver = prof.then(Instant::now);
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
        if let Some(t0) = t_ver {
            self.backend.sync()?;
            self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_rb = prof.then(Instant::now);
        self.backend.copy_d2h(
            verify_picks.slice(0, (block_len * 4) as u64)?,
            &mut pick_bytes,
        )?;
        if let Some(t0) = t_rb {
            self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let mut picks: Vec<i32> = cast_slice(&pick_bytes).to_vec();

        // Rare exact fallback if Q4 Cauchy-Schwarz survivor cap overflowed (`pick == -2`).
        let row_bytes = u64::from(self.config.dim) * 4;
        for (row, pick_slot) in picks.iter_mut().enumerate() {
            if *pick_slot == -2 {
                let row_h = self
                    .scratch
                    .final_hidden_all
                    .slice(row as u64 * row_bytes, row_bytes)?;
                fast_linear(
                    self.backend.as_ref(),
                    self.caps,
                    LinearArgs {
                        rows: 1,
                        in_dim: self.config.dim,
                        out_dim: self.config.vocab_size,
                    },
                    row_h,
                    self.scratch.x_bf16.view(),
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
                self.run_argmax(1, self.scratch.logits.view(), self.scratch.picks.view())?;
                self.backend.sync()?;
                let mut fb = [0u8; 4];
                self.backend
                    .copy_d2h(self.scratch.picks.slice(0, 4)?, &mut fb)?;
                *pick_slot = i32::from_le_bytes(fb);
            }
        }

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

        self.commit_verified_prefix(session, pos0, first, &drafts, accepted, 0)?;
        if prof {
            self.step_prof
                .finish_step(u64::from(accepted), drafts.len() as u64);
        }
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
        hint: DraftHint,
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
        let prof = step_prof_level() >= 1;
        if prof {
            let fits_topk = self
                .config
                .dsa
                .as_ref()
                .is_none_or(|dsa| pos0 + depth < dsa.topk);
            let tag = if hint.sampling.is_greedy() {
                "verify_greedy"
            } else {
                "verify_samp_logits"
            };
            self.step_prof
                .begin_step(tag, 1, fits_topk && step_prof_level() < 2);
        }
        let t_draft = prof.then(Instant::now);
        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let suppressed_mask_view = self.suppressed_mask.as_ref().map(DeviceBuffer::view);
        let mut drafts =
            self.mtp
                .as_mut()
                .expect("checked above")
                .draft_block(&DraftBlockDesc {
                    hint,
                    session,
                    first,
                    depth,
                    tok_embeddings: self.weights.tok_embeddings.view(),
                    lm_head: self.weights.lm_head(),
                    lm_mx8: self.weights.mx8_head.as_ref(),
                    lm_shadows: self.weights.lm_shadows.as_ref(),
                    pca_head: self.weights.pca_draft_head.as_ref(),
                    suppressed: suppressed_view,
                    suppressed_mask: suppressed_mask_view,
                })?;
        if let Some(t0) = t_draft {
            self.step_prof.cur_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        // Honor caller-supplied scaffold proposal prefix where provided.
        for (dst, &prop) in drafts.iter_mut().zip(proposal.iter()) {
            *dst = prop;
        }

        let mut block = Vec::with_capacity(1 + drafts.len());
        block.push(first);
        block.extend_from_slice(&drafts);
        let block_len = block.len();
        let vocab = self.info.vocab as usize;

        // Greedy two-phase verification uses exact 2-stage Cauchy-Schwarz Q4 LM head
        // and returns `VerifiedBlock::tops` (16 bytes D2H instead of 2 MiB logits).
        if hint.sampling.is_greedy()
            && block_len <= 4
            && self.caps.lm_head_screen
            && self.weights.lm_shadows.is_some()
        {
            let t_ver = prof.then(Instant::now);
            self.forward_tokens(
                session,
                &block,
                ForwardMode::VerifyAllRows {
                    mask_suppressed: true,
                },
            )?;
            let verify_picks = self
                .scratch
                .verify_picks
                .as_ref()
                .expect("allocated by forward_tokens");
            let mut pick_bytes = vec![0u8; block_len * 4];
            if let Some(t0) = t_ver {
                self.backend.sync()?;
                self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t_rb = prof.then(Instant::now);
            self.backend.copy_d2h(
                verify_picks.slice(0, (block_len * 4) as u64)?,
                &mut pick_bytes,
            )?;
            if let Some(t0) = t_rb {
                self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let mut picks: Vec<i32> = cast_slice(&pick_bytes).to_vec();

            // Rare exact fallback if Q4 Cauchy-Schwarz survivor cap overflowed (`pick == -2`).
            let row_bytes = u64::from(self.config.dim) * 4;
            for (row, pick_slot) in picks.iter_mut().enumerate() {
                if *pick_slot == -2 {
                    let row_h = self
                        .scratch
                        .final_hidden_all
                        .slice(row as u64 * row_bytes, row_bytes)?;
                    fast_linear(
                        self.backend.as_ref(),
                        self.caps,
                        LinearArgs {
                            rows: 1,
                            in_dim: self.config.dim,
                            out_dim: self.config.vocab_size,
                        },
                        row_h,
                        self.scratch.x_bf16.view(),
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
                    self.run_argmax(1, self.scratch.logits.view(), self.scratch.picks.view())?;
                    self.backend.sync()?;
                    let mut fb = [0u8; 4];
                    self.backend
                        .copy_d2h(self.scratch.picks.slice(0, 4)?, &mut fb)?;
                    *pick_slot = i32::from_le_bytes(fb);
                }
            }

            let mut tops = Vec::with_capacity(block_len);
            for &pick in &picks {
                if pick < 0 || pick.cast_unsigned() >= self.info.vocab {
                    return Err(CoreError::InvalidValue {
                        key: "verify_pick",
                        value: format!("non-finite or out-of-range target pick {pick}"),
                    });
                }
                tops.push(shiso_core::model::RowTop {
                    ids: vec![TokenId::new(pick.cast_unsigned())],
                    values: vec![1.0],
                });
            }
            self.pending_verify = Some(PendingVerify {
                session,
                pos0,
                first,
                drafts: drafts.clone(),
            });
            if prof {
                self.step_prof.cur_drafted = drafts.len() as u64;
                self.step_prof.verify_done_at = Some(Instant::now());
            }
            return Ok(Some(VerifiedBlock {
                drafts,
                logits: Vec::new(),
                vocab,
                tops,
            }));
        }

        // Sampled / non-greedy path: leave logits unmasked for the scheduler's sampler.
        let t_ver = prof.then(Instant::now);
        self.forward_tokens(
            session,
            &block,
            ForwardMode::VerifyAllRows {
                mask_suppressed: false,
            },
        )?;

        let total_floats = block_len * vocab;
        let total_bytes = (total_floats * 4) as u64;
        let verify_logits = self
            .scratch
            .verify_logits
            .as_ref()
            .expect("allocated by forward_already_embedded");
        let mut logits = vec![0.0f32; total_floats];
        if let Some(t0) = t_ver {
            self.backend.sync()?;
            self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_rb = prof.then(Instant::now);
        self.backend.copy_d2h(
            verify_logits.slice(0, total_bytes)?,
            bytemuck::cast_slice_mut(&mut logits),
        )?;
        if let Some(t0) = t_rb {
            self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        self.pending_verify = Some(PendingVerify {
            session,
            pos0,
            first,
            drafts: drafts.clone(),
        });
        if prof {
            self.step_prof.cur_drafted = drafts.len() as u64;
            self.step_prof.verify_done_at = Some(Instant::now());
        }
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
        if step_prof_level() >= 1
            && let Some(t0) = self.step_prof.verify_done_at.take()
        {
            self.step_prof.cur_host_choose_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        self.commit_verified_prefix(
            session,
            pending.pos0,
            pending.first,
            &pending.drafts,
            accepted,
            0,
        )?;
        if step_prof_level() >= 1 {
            let drafted = pending.drafts.len() as u64;
            self.step_prof.finish_step(u64::from(accepted), drafted);
        }
        Ok(())
    }

    fn speculate_batch(&mut self, steps: &[(SessionId, TokenId)]) -> CoreResult<Vec<Speculated>> {
        if steps.is_empty() {
            return Ok(Vec::new());
        }
        if steps.len() == 1 {
            return Ok(vec![self.speculate(steps[0].0, steps[0].1)?]);
        }
        let depth = self.draft_depth;
        if depth == 0 || self.mtp.is_none() {
            return Err(CoreError::Unsupported {
                what: "speculation without loaded embedded MTP drafter",
                backend: "nemochonk",
            });
        }
        let session_ids: Vec<SessionId> = steps.iter().map(|(s, _)| *s).collect();
        if !self.can_batch_sessions(&session_ids) {
            return steps
                .iter()
                .map(|&(session, first)| self.speculate(session, first))
                .collect();
        }

        // Validate every session upfront before mutating MTP or trunk state.
        let mut pos0s = Vec::with_capacity(steps.len());
        for &(session, _) in steps {
            let s = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if s.pos >= s.max_kv_cap {
                return Err(CoreError::ContextOverflow {
                    session,
                    cap: s.max_kv_cap,
                });
            }
            pos0s.push(s.pos);
        }

        // 1. Batched MTP drafting across all `C` sessions (`rows = C` per draft step).
        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let suppressed_mask_view = self.suppressed_mask.as_ref().map(DeviceBuffer::view);
        let drafts_per_sess = self
            .mtp
            .as_mut()
            .expect("checked above")
            .draft_blocks_batch(&DraftBlocksBatchDesc {
                hints: None,
                sessions: steps,
                depth,
                tok_embeddings: self.weights.tok_embeddings.view(),
                lm_head: self.weights.lm_head(),
                lm_mx8: self.weights.mx8_head.as_ref(),
                lm_shadows: self.weights.lm_shadows.as_ref(),
                pca_head: self.weights.pca_draft_head.as_ref(),
                suppressed: suppressed_view,
                suppressed_mask: suppressed_mask_view,
            })?;

        // 2. Build `[first_s, drafts_s...]` spans and verify all sessions in ONE trunk pass.
        let mut blocks_storage: Vec<Vec<TokenId>> = Vec::with_capacity(steps.len());
        let mut row_starts = Vec::with_capacity(steps.len());
        let mut total_rows = 0usize;
        for (&(_sid, first), drafts) in steps.iter().zip(&drafts_per_sess) {
            row_starts.push(total_rows as u32);
            let mut blk = Vec::with_capacity(1 + drafts.len());
            blk.push(first);
            blk.extend_from_slice(drafts);
            total_rows += blk.len();
            blocks_storage.push(blk);
        }
        let spans: Vec<(SessionId, &[TokenId])> = steps
            .iter()
            .zip(&blocks_storage)
            .map(|(&(sid, _), blk)| (sid, blk.as_slice()))
            .collect();

        let mode = if self.caps.lm_head_screen && self.weights.lm_shadows.is_some() {
            BatchedForwardMode::VerifyGreedyQ4
        } else {
            BatchedForwardMode::VerifyLogits {
                mask_suppressed: true,
            }
        };
        self.forward_blocks_batched(&spans, mode)?;

        // 3. Read back all `total_rows` raw greedy picks and resolve any rare `-2` Q4
        // survivor-cap overflow lazily only for rows reached before a session's first mismatch.
        let picks = self.read_verify_picks_raw(total_rows)?;
        let mut results = Vec::with_capacity(steps.len());
        let mut entries = Vec::with_capacity(steps.len());
        let mut accepted_counts = Vec::with_capacity(steps.len());
        for (s_idx, (&(session, _), drafts)) in steps.iter().zip(drafts_per_sess).enumerate() {
            let start = row_starts[s_idx] as usize;
            let blk_len = 1 + drafts.len();
            let mut accepted = 0u32;
            let mut produced = Vec::with_capacity(blk_len);
            for row in 0..blk_len {
                let pick = self.resolve_verify_pick_if_needed(start + row, picks[start + row])?;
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
            results.push(Speculated {
                produced,
                drafted: drafts.len() as u32,
                accepted,
            });
            entries.push(PendingVerifyBatchEntry {
                session,
                pos0: pos0s[s_idx],
                row_start: row_starts[s_idx],
                first: steps[s_idx].1,
                drafts,
                drafted_steps: 0,
            });
            accepted_counts.push(accepted);
        }

        // 4. Restore GDP rollback snapshots on partial acceptances & settle MTP KV in batch.
        self.commit_verified_prefixes_batched(&entries, &accepted_counts)?;
        Ok(results)
    }

    /// `None` when MTP is not loaded or the backend lacks cross-session batched kernels.
    fn verify_blocks(&mut self, steps: &[BlockStep<'_>]) -> CoreResult<Option<Vec<VerifiedBlock>>> {
        self.verify_sessions(steps, None)
    }

    /// None leaves ordinary verification in charge of filtered sampling.
    fn verify_keyed_blocks(
        &mut self,
        steps: &[BlockStep<'_>],
        positions: &[u32],
    ) -> CoreResult<Option<Vec<VerifiedBlock>>> {
        if positions.len() != steps.len() {
            return Err(CoreError::ShapeMismatch {
                field: "draw positions",
                expected: steps.len() as u64,
                got: positions.len() as u64,
            });
        }
        if !self.caps.lm_head_screen
            || self.weights.lm_shadows.is_none()
            || self.info.vocab < 4096
            || (self.draft_depth + 1) as usize * steps.len() > Q4_BATCH_MAX_ROWS as usize
            || steps.iter().any(|step| {
                let p = step.hint.sampling;
                !(p.temperature > 0.0
                    && p.temperature.is_finite()
                    && p.temperature.recip().is_finite())
                    || p.top_k.is_some()
                    || p.top_p < 1.0
                    || !p.top_p.is_finite()
                    || p.min_p != 0.0
            })
        {
            return Ok(None);
        }
        self.verify_sessions(steps, Some(positions))
    }

    /// Runs the fused on-GPU PCA MTP draft + block-verify path across `steps`.
    /// Returns `None` when the batch is ineligible (no MTP/PCA head, duplicate sessions,
    /// or unsupported backend capabilities) so the caller falls back to the host path.
    fn speculate_sampled_batch(
        &mut self,
        steps: &[BlockStep<'_>],
        positions: &[u32],
    ) -> CoreResult<Option<Vec<Speculated>>> {
        static DRAFT_TEMP_SCALE: OnceLock<f32> = OnceLock::new();
        static USE_BLOCK_VERIFY: OnceLock<u32> = OnceLock::new();
        static COPY_ENABLED: OnceLock<bool> = OnceLock::new();

        if steps.len() != positions.len() {
            return Err(CoreError::ShapeMismatch {
                field: "draw positions",
                expected: steps.len() as u64,
                got: positions.len() as u64,
            });
        }
        if steps.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let depth = self.draft_depth;
        if depth == 0
            || self.mtp.is_none()
            || !self.caps.pca_block_verify
            || self.weights.pca_draft_head.is_none()
        {
            return Ok(None);
        }
        if steps.iter().any(|st| {
            let p = st.hint.sampling;
            !st.proposal.is_empty()
                || p.top_k.is_some()
                || p.top_p < 1.0
                || !p.top_p.is_finite()
                || p.min_p < 0.0
                || p.min_p >= 1.0
                || !(p.is_greedy() || (p.temperature > 0.0 && p.temperature.is_finite()))
        }) {
            return Ok(None);
        }
        let session_ids: Vec<SessionId> = steps.iter().map(|s| s.session).collect();
        if steps.len() > 1 && !self.can_batch_sessions(&session_ids) {
            return Ok(None);
        }
        let mut pos0s = Vec::with_capacity(steps.len());
        for st in steps {
            let s = self
                .sessions
                .get(&st.session)
                .ok_or(CoreError::UnknownSession(st.session))?;
            if s.pos >= s.max_kv_cap {
                return Err(CoreError::ContextOverflow {
                    session: st.session,
                    cap: s.max_kv_cap,
                });
            }
            pos0s.push(s.pos);
        }

        let draft_temp_scale = *DRAFT_TEMP_SCALE.get_or_init(|| {
            std::env::var("SHISO_NC_DRAFT_TEMP_SCALE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.80)
        });
        let use_block_verify = *USE_BLOCK_VERIFY.get_or_init(|| {
            std::env::var("SHISO_NC_BLOCK_VERIFY")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1)
        });

        let prof = step_prof_level() >= 1;
        if prof {
            let graphed = if steps.len() == 1 {
                let req = pos0s[0] + depth + 1;
                let fits = self.config.dsa.as_ref().is_none_or(|dsa| req <= dsa.topk);
                fits || (self.caps.idx_dpos && req <= GRAPH_DSA_DPOS_MAX_SEQ)
            } else {
                let max_req = pos0s.iter().copied().max().unwrap_or(0) + depth + 1;
                steps.len() <= 8
                    && self
                        .config
                        .dsa
                        .as_ref()
                        .is_none_or(|dsa| max_req <= dsa.topk)
            };
            self.step_prof.begin_step(
                "gpu_block_verify",
                steps.len(),
                graphed && step_prof_level() < 2,
            );
        }

        // 1. Per-concurrency entropy-gated GPU-chained PCA-256 drafting into `verify_window` + `SparseDraftArena`.
        let t_draft = prof.then(Instant::now);
        let suppressed_mask_view = self.suppressed_mask.as_ref().map(DeviceBuffer::view);
        let pca_head = self.weights.pca_draft_head.as_ref().expect("checked above");
        let Some(outcome) = self
            .mtp
            .as_mut()
            .expect("checked above")
            .draft_pca_to_window(&DraftPcaWindowDesc {
                steps,
                positions,
                depth,
                draft_temp_scale,
                tok_embeddings: self.weights.tok_embeddings.view(),
                lm_head: self.weights.lm_head(),
                lm_mx8: self.weights.mx8_head.as_ref(),
                pca_head,
                suppressed_mask: suppressed_mask_view,
            })?
        else {
            return Ok(None);
        };
        if let Some(t0) = t_draft {
            self.step_prof.cur_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let b_usize = steps.len();
        let b_u32 = b_usize as u32;
        let stride = outcome.stride;
        let alloc_depth = stride - 1;

        // 1b. Hierarchical suffix copy-draft overlay (bounded 32K backward scan, <8 us CPU):
        // when a lane's recent suffix matches an earlier n-gram (min_len=6 stochastic, 3 greedy),
        // overwrite its verify_window draft slots with exact Dirac (`prop_mode=1`) copy proposals.
        let mut lane_ks = outcome.lane_ks;
        let mut lane_is_copy = vec![false; b_usize];
        let copy_enabled = *COPY_ENABLED
            .get_or_init(|| std::env::var("SHISO_NC_DISABLE_COPY_DRAFT").as_deref() != Ok("1"));
        if copy_enabled {
            let mut copy_updates: Vec<(u32, Vec<u32>)> = Vec::new();
            for (b, st) in steps.iter().enumerate() {
                let p = st.hint.sampling;
                let greedy = p.is_greedy() || p.temperature <= 1e-6;
                let min_len = if greedy { 3usize } else { 6usize };
                let Some(sess) = self.sessions.get(&st.session) else {
                    continue;
                };
                let hist = &sess.history;
                let n_hist = hist.len();
                if n_hist < 5 {
                    continue;
                }
                let t0 = hist[n_hist - 2];
                let t1 = hist[n_hist - 1];
                let t2 = st.first;
                let min_i = n_hist.saturating_sub(32_768);
                let mut best_mlen = 0usize;
                let mut best_i = 0usize;
                let mut i = n_hist - 3;
                while i > min_i {
                    i -= 1;
                    if hist[i + 2] == t2 && hist[i + 1] == t1 && hist[i] == t0 {
                        let mut mlen = 3usize;
                        while mlen < 12
                            && i >= mlen - 2
                            && n_hist >= mlen
                            && hist[i - (mlen - 2)] == hist[n_hist - mlen]
                        {
                            mlen += 1;
                        }
                        if mlen >= min_len && mlen > best_mlen {
                            best_mlen = mlen;
                            best_i = i;
                            if mlen >= 8 {
                                break;
                            }
                        }
                    }
                }
                if best_mlen >= min_len {
                    let avail = n_hist.saturating_sub(best_i + 3);
                    let max_copy_k = if b_usize == 1 {
                        alloc_depth as usize
                    } else {
                        lane_ks[b] as usize
                    };
                    let k_copy = avail.min(max_copy_k);
                    if k_copy >= 1 {
                        let win_base = (b as u32) * stride;
                        let toks: Vec<u32> = hist[best_i + 3..best_i + 3 + k_copy]
                            .iter()
                            .map(|t| t.get())
                            .collect();
                        lane_ks[b] = k_copy as u32;
                        lane_is_copy[b] = true;
                        copy_updates.push((win_base + 1, toks));
                    }
                }
            }
            if !copy_updates.is_empty()
                && let Some(mtp) = self.mtp.as_ref()
                && let Ok(win_view) = mtp.pca_verify_window_view()
            {
                for (win_off, toks) in &copy_updates {
                    self.backend.copy_h2d(
                        win_view.slice(u64::from(*win_off) * 4, (toks.len() * 4) as u64)?,
                        cast_slice(toks),
                    )?;
                }
            }
        }

        let mut row0s = Vec::with_capacity(b_usize);
        let mut total_rows = 0u32;
        for &k_b in &lane_ks {
            row0s.push(total_rows);
            total_rows += k_b + 1;
        }

        // 2. Build verify descriptors & upload H2D BEFORE the graphed verify+PV pass.
        self.ensure_scratch(total_rows)?;
        if self
            .scratch
            .ensure_pv_cap(&self.backend, total_rows, b_u32)?
        {
            self.invalidate_graphs();
        }
        let mut row_descs = Vec::with_capacity(total_rows as usize);
        let mut lane_descs = Vec::with_capacity(b_usize);
        for (b, st) in steps.iter().enumerate() {
            let b_idx = b as u32;
            let p = st.hint.sampling;
            let greedy = p.is_greedy() || p.temperature <= 1e-6;
            let row0 = row0s[b];
            let win_base = b_idx * stride;
            let prop_base = b_idx * alloc_depth;
            let k_b = lane_ks[b];
            let is_copy = lane_is_copy[b];
            let lane_prop_mode = if greedy {
                0u32
            } else if is_copy {
                1u32
            } else {
                2u32
            };
            let rng_step = u64::from(positions[b]);
            for i in 0..=k_b {
                let is_draft_pos = i < k_b;
                let prop_mode = if is_draft_pos && !greedy {
                    lane_prop_mode
                } else {
                    0u32
                };
                let prop_slot = if is_draft_pos && !greedy && !is_copy {
                    (prop_base + i).cast_signed()
                } else {
                    -1
                };
                row_descs.push(PvRowDesc {
                    rng_key: st.hint.key,
                    rng_step,
                    temperature: if greedy { 0.0 } else { p.temperature },
                    min_p: p.min_p,
                    lane_idx: b_idx,
                    row_pos: i,
                    prop_mode,
                    prop_slot,
                    draft_win_idx: if is_draft_pos {
                        win_base + i + 1
                    } else {
                        win_base
                    },
                    greedy: u32::from(greedy),
                });
            }
            lane_descs.push(PvLaneDesc {
                rng_key: st.hint.key,
                rng_step,
                temperature: if greedy { 0.0 } else { p.temperature },
                min_p: p.min_p,
                row0,
                win_base,
                k: k_b,
                prop_mode: lane_prop_mode,
                prop_base,
                greedy: u32::from(greedy),
            });
        }
        {
            let pv = self.scratch.pv.as_ref().expect("ensured above");
            self.backend.copy_h2d(
                pv.row_descs
                    .slice(0, (row_descs.len() * size_of::<PvRowDesc>()) as u64)?,
                cast_slice(&row_descs),
            )?;
            self.backend.copy_h2d(
                pv.lane_descs
                    .slice(0, (lane_descs.len() * size_of::<PvLaneDesc>()) as u64)?,
                cast_slice(&lane_descs),
            )?;
        }

        // 3. Single graphed pass: pack_var_tokens -> trunk -> LM head -> suppress -> pv_k1/k2/k3 -> pack_readback!
        let t_ver = prof.then(Instant::now);
        if b_usize == 1 {
            self.forward_tokens_loaded(
                steps[0].session,
                total_rows,
                ForwardMode::VerifyBlockPv { use_block_verify },
            )?;
        } else {
            let session_lens: Vec<(SessionId, u32)> = steps
                .iter()
                .zip(&lane_ks)
                .map(|(st, &k_b)| (st.session, k_b + 1))
                .collect();
            self.forward_blocks_batched_core(
                &session_lens,
                None,
                None,
                BatchedForwardMode::VerifyBlockPv { use_block_verify },
            )?;
        }

        // 4. SINGLE tiny D2H sync (`(2 * B + total_rows) * 4` bytes total).
        if let Some(t0) = t_ver {
            self.backend.sync()?;
            self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let t_rb = prof.then(Instant::now);
        let packed_len = (2 * b_usize) + (total_rows as usize);
        let mut packed = vec![0u32; packed_len];
        {
            let pv = self.scratch.pv.as_ref().expect("ensured above");
            self.backend.copy_d2h(
                pv.packed_readback.slice(0, (packed_len * 4) as u64)?,
                bytemuck::cast_slice_mut(&mut packed),
            )?;
        }
        let raw_acc = &packed[0..b_usize];
        let raw_next = &packed[b_usize..2 * b_usize];
        let raw_toks = &packed[2 * b_usize..];
        if let Some(t0) = t_rb {
            self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // 5. Reconstruct produced sequences & commit verified prefixes (handling stop tokens).
        let mut results = Vec::with_capacity(b_usize);
        let mut entries = Vec::with_capacity(b_usize);
        let mut accepted_counts = Vec::with_capacity(b_usize);
        let mut total_drafted = 0u64;
        for (b, st) in steps.iter().enumerate() {
            let k_b = lane_ks[b];
            total_drafted += u64::from(k_b);
            let base = row0s[b] as usize;
            let mut drafts = Vec::with_capacity(k_b as usize);
            for d in 0..(k_b as usize) {
                let id = raw_toks[base + 1 + d];
                if id >= self.info.vocab {
                    return Err(CoreError::InvalidValue {
                        key: "verify_window",
                        value: format!("out-of-range drafted token {id}"),
                    });
                }
                drafts.push(TokenId::new(id));
            }
            let next_id = raw_next[b];
            if next_id >= self.info.vocab {
                return Err(CoreError::InvalidValue {
                    key: "verify_next_tok",
                    value: format!("out-of-range verified token {next_id}"),
                });
            }
            let next_tok = TokenId::new(next_id);
            let gpu_acc = raw_acc[b].min(k_b);
            let mut accepted = 0u32;
            let mut produced = Vec::with_capacity((k_b + 1) as usize);
            let mut hit_stop = false;
            for &dtok in drafts.iter().take(gpu_acc as usize) {
                produced.push(dtok);
                if self.info.stop_tokens.contains(dtok) {
                    hit_stop = true;
                    break;
                }
                accepted += 1;
            }
            if !hit_stop {
                produced.push(next_tok);
            }
            results.push(Speculated {
                produced,
                drafted: k_b,
                accepted,
            });
            entries.push(PendingVerifyBatchEntry {
                session: st.session,
                pos0: pos0s[b],
                row_start: row0s[b],
                first: st.first,
                drafts,
                drafted_steps: if lane_is_copy[b] {
                    1
                } else {
                    outcome.ran_steps
                },
            });
            accepted_counts.push(accepted);
        }

        if b_usize == 1 {
            let e = &entries[0];
            self.commit_verified_prefix(
                e.session,
                e.pos0,
                e.first,
                &e.drafts,
                accepted_counts[0],
                e.drafted_steps,
            )?;
        } else {
            self.commit_verified_prefixes_batched(&entries, &accepted_counts)?;
        }
        if prof {
            let tot_acc: u64 = accepted_counts.iter().map(|&a| u64::from(a)).sum();
            self.step_prof.finish_step(tot_acc, total_drafted);
        }
        Ok(Some(results))
    }

    fn settle_blocks(&mut self, kept: &[KeptDrafts]) -> CoreResult<()> {
        let pending = self
            .pending_verify_batch
            .take()
            .ok_or(CoreError::Unsupported {
                what: "settle_blocks without a preceding verify_blocks",
                backend: "nemochonk",
            })?;
        if kept.len() != pending.entries.len()
            || kept
                .iter()
                .zip(&pending.entries)
                .any(|(k, e)| k.session != e.session)
        {
            return Err(CoreError::Unsupported {
                what: "settle_blocks sessions do not match verify_blocks in order",
                backend: "nemochonk",
            });
        }
        let accepted_counts: Vec<u32> = kept.iter().map(|k| k.accepted).collect();
        if step_prof_level() >= 1
            && let Some(t0) = self.step_prof.verify_done_at.take()
        {
            self.step_prof.cur_host_choose_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        self.commit_verified_prefixes_batched(&pending.entries, &accepted_counts)?;
        if step_prof_level() >= 1 {
            let tot_acc: u64 = accepted_counts.iter().map(|&a| u64::from(a)).sum();
            let tot_drf: u64 = pending.entries.iter().map(|e| e.drafts.len() as u64).sum();
            self.step_prof.finish_step(tot_acc, tot_drf);
        }
        Ok(())
    }
}

impl NemoChonkModel {
    /// None requests the full target logits for an unusually broad set
    /// of candidates. All rows must be available before any are consumed.
    fn keyed_candidates(
        &self,
        steps: &[BlockStep<'_>],
        positions: &[u32],
        drafts: &[Vec<TokenId>],
    ) -> CoreResult<Option<Vec<VerifiedBlock>>> {
        use shiso_core::model::RowTop;
        // Keep the download bounded even when the distribution is diffuse.
        // The full rows are still available in verify_logits.
        const CAP: usize = 128;
        const STRIDE: usize = 2 + 2 * CAP;
        const _: () = assert!(STRIDE <= TARGET_Q4_SURVIVOR_CAP as usize);
        let mut hints = Vec::new();
        for ((step, &pos), tokens) in steps.iter().zip(positions).zip(drafts) {
            let key = step.hint.key.to_le_bytes();
            let inv = step.hint.sampling.temperature.recip();
            for offset in 0..=tokens.len() {
                hints.push([
                    u32::from_le_bytes(key[..4].try_into().expect("low word")),
                    u32::from_le_bytes(key[4..].try_into().expect("high word")),
                    pos.saturating_add(offset as u32),
                    inv.to_bits(),
                ]);
            }
        }
        let rows = hints.len();
        let logits = self
            .scratch
            .verify_logits
            .as_ref()
            .expect("verify scratch")
            .view();
        if let Some((sup_buf, n)) = &self.suppressed
            && *n > 0
        {
            ops::suppress_logits_f32(
                self.backend.as_ref(),
                SuppressArgs {
                    rows: rows as u32,
                    vocab: self.config.vocab_size,
                    n_suppressed: *n,
                },
                sup_buf.view(),
                logits,
            )?;
        }
        // Greedy screening and temperature sampling never run together.
        let hint_buf = self.scratch.lm_ub.slice(0, rows as u64 * 16)?;
        self.backend.copy_h2d(hint_buf, cast_slice(&hints))?;
        let out = self
            .scratch
            .lm_survivors
            .slice(0, (rows * STRIDE * 4) as u64)?;
        ops::lm_draw_candidates(
            self.backend.as_ref(),
            ops::LmCollectArgs {
                rows: rows as u32,
                vocab: self.config.vocab_size,
                cap: CAP as u32,
                in_dim: self.config.dim,
            },
            logits,
            hint_buf,
            out,
        )?;
        let mut compact = vec![0u32; rows * STRIDE];
        self.backend
            .copy_d2h(out, bytemuck::cast_slice_mut(&mut compact))?;
        let mut data = compact.chunks_exact_mut(STRIDE);
        let mut blocks = Vec::with_capacity(steps.len());
        for tokens in drafts {
            let mut tops = Vec::with_capacity(1 + tokens.len());
            for row in data.by_ref().take(1 + tokens.len()) {
                let count = row[0] as usize;
                if !(1..=CAP).contains(&count) {
                    return Ok(None);
                }
                // Collection uses atomics. Restore the sampler's first-ID
                // tie break regardless of the order in which CTAs ran.
                let pairs: &mut [[u32; 2]] = bytemuck::cast_slice_mut(&mut row[2..2 + count * 2]);
                pairs.sort_unstable_by_key(|pair| pair[0]);
                let (ids, values) = pairs
                    .iter()
                    .map(|&[id, bits]| (TokenId::new(id), f32::from_bits(bits)))
                    .unzip();
                tops.push(RowTop { ids, values });
            }
            blocks.push(VerifiedBlock {
                drafts: tokens.clone(),
                logits: Vec::new(),
                vocab: self.config.vocab_size as usize,
                tops,
            });
        }
        Ok(Some(blocks))
    }

    /// None when MTP or a required batched kernel is unavailable.
    fn verify_sessions(
        &mut self,
        steps: &[BlockStep<'_>],
        positions: Option<&[u32]>,
    ) -> CoreResult<Option<Vec<VerifiedBlock>>> {
        let depth = self.draft_depth;
        if depth == 0 || self.mtp.is_none() {
            return Ok(None);
        }
        if steps.is_empty() {
            self.pending_verify_batch = Some(PendingVerifyBatch {
                entries: Vec::new(),
            });
            return Ok(Some(Vec::new()));
        }
        if steps.len() == 1 && positions.is_none() {
            let st = steps[0];
            let Some(block) = self.verify_block(st.session, st.first, st.hint, st.proposal)? else {
                return Ok(None);
            };
            if let Some(single) = self.pending_verify.take() {
                self.pending_verify_batch = Some(PendingVerifyBatch {
                    entries: vec![PendingVerifyBatchEntry {
                        session: single.session,
                        pos0: single.pos0,
                        row_start: 0,
                        first: single.first,
                        drafts: single.drafts,
                        drafted_steps: 0,
                    }],
                });
            }
            return Ok(Some(vec![block]));
        }

        let session_ids: Vec<SessionId> = steps.iter().map(|s| s.session).collect();
        if steps.len() > 1 && !self.can_batch_sessions(&session_ids) {
            return Ok(None);
        }

        let mut pos0s = Vec::with_capacity(steps.len());
        let mut draft_pairs = Vec::with_capacity(steps.len());
        for st in steps {
            let s = self
                .sessions
                .get(&st.session)
                .ok_or(CoreError::UnknownSession(st.session))?;
            if s.pos >= s.max_kv_cap {
                return Err(CoreError::ContextOverflow {
                    session: st.session,
                    cap: s.max_kv_cap,
                });
            }
            pos0s.push(s.pos);
            draft_pairs.push((st.session, st.first));
        }

        let prof = step_prof_level() >= 1;
        let all_greedy_pre = steps.iter().all(|s| s.hint.sampling.is_greedy());
        if prof {
            let fits_topk = steps.len() == 1
                && self
                    .config
                    .dsa
                    .as_ref()
                    .is_none_or(|dsa| pos0s[0] + depth < dsa.topk);
            let tag = if positions.is_some() {
                "batch_keyed"
            } else if all_greedy_pre {
                "batch_greedy"
            } else {
                "batch_samp_logits"
            };
            self.step_prof
                .begin_step(tag, steps.len(), fits_topk && step_prof_level() < 2);
        }
        let t_draft = prof.then(Instant::now);
        let suppressed_view: Option<(DeviceView<'_>, u32)> =
            self.suppressed.as_ref().map(|(buf, n)| (buf.view(), *n));
        let suppressed_mask_view = self.suppressed_mask.as_ref().map(DeviceBuffer::view);
        let mut drafts_per_sess = self
            .mtp
            .as_mut()
            .expect("checked above")
            .draft_blocks_batch(&DraftBlocksBatchDesc {
                hints: Some(steps),
                sessions: &draft_pairs,
                depth,
                tok_embeddings: self.weights.tok_embeddings.view(),
                lm_head: self.weights.lm_head(),
                lm_mx8: self.weights.mx8_head.as_ref(),
                lm_shadows: self.weights.lm_shadows.as_ref(),
                pca_head: self.weights.pca_draft_head.as_ref(),
                suppressed: suppressed_view,
                suppressed_mask: suppressed_mask_view,
            })?;
        if let Some(t0) = t_draft {
            self.step_prof.cur_draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        // Honor caller-supplied scaffold proposal prefixes per session.
        for (drafts, st) in drafts_per_sess.iter_mut().zip(steps) {
            for (dst, &prop) in drafts.iter_mut().zip(st.proposal.iter()) {
                *dst = prop;
            }
        }

        let mut blocks_storage: Vec<Vec<TokenId>> = Vec::with_capacity(steps.len());
        let mut row_starts = Vec::with_capacity(steps.len());
        let mut total_rows = 0usize;
        for (st, drafts) in steps.iter().zip(&drafts_per_sess) {
            row_starts.push(total_rows as u32);
            let mut blk = Vec::with_capacity(1 + drafts.len());
            blk.push(st.first);
            blk.extend_from_slice(drafts);
            total_rows += blk.len();
            blocks_storage.push(blk);
        }
        let spans: Vec<(SessionId, &[TokenId])> = steps
            .iter()
            .zip(&blocks_storage)
            .map(|(st, blk)| (st.session, blk.as_slice()))
            .collect();

        let vocab = self.info.vocab as usize;
        let all_greedy = steps.iter().all(|s| s.hint.sampling.is_greedy());
        let mut verified_blocks = Vec::with_capacity(steps.len());

        let t_ver = prof.then(Instant::now);
        if let Some(positions) = positions {
            if let [(session, block)] = spans.as_slice() {
                self.forward_tokens(
                    *session,
                    block,
                    ForwardMode::VerifyAllRows {
                        mask_suppressed: false,
                    },
                )?;
            } else {
                self.forward_blocks_batched(
                    &spans,
                    BatchedForwardMode::VerifyLogits {
                        mask_suppressed: false,
                    },
                )?;
            }
            if let Some(compact) = self.keyed_candidates(steps, positions, &drafts_per_sess)? {
                verified_blocks = compact;
            }
            if let Some(t0) = t_ver {
                self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        } else if all_greedy && self.caps.lm_head_screen && self.weights.lm_shadows.is_some() {
            self.forward_blocks_batched(&spans, BatchedForwardMode::VerifyGreedyQ4)?;
            if let Some(t0) = t_ver {
                self.backend.sync()?;
                self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let t_rb = prof.then(Instant::now);
            let picks = self.read_verify_picks_with_fallback(total_rows)?;
            if let Some(t0) = t_rb {
                self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            for (s_idx, drafts) in drafts_per_sess.iter().enumerate() {
                let start = row_starts[s_idx] as usize;
                let blk_len = 1 + drafts.len();
                let mut tops = Vec::with_capacity(blk_len);
                for row in 0..blk_len {
                    let pick = picks[start + row];
                    if pick < 0 || pick.cast_unsigned() >= self.info.vocab {
                        return Err(CoreError::InvalidValue {
                            key: "verify_pick",
                            value: format!("non-finite or out-of-range target pick {pick}"),
                        });
                    }
                    tops.push(shiso_core::model::RowTop {
                        ids: vec![TokenId::new(pick.cast_unsigned())],
                        values: vec![1.0],
                    });
                }
                verified_blocks.push(VerifiedBlock {
                    drafts: drafts.clone(),
                    logits: Vec::new(),
                    vocab,
                    tops,
                });
            }
        } else {
            self.forward_blocks_batched(
                &spans,
                BatchedForwardMode::VerifyLogits {
                    mask_suppressed: false,
                },
            )?;
            if let Some(t0) = t_ver {
                self.backend.sync()?;
                self.step_prof.cur_verify_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if verified_blocks.is_empty() {
            let verify_logits = self
                .scratch
                .verify_logits
                .as_ref()
                .expect("allocated by forward_blocks_batched");
            // Read directly into each session's block. At four sessions a
            // second copy would move another 16 MiB every verification.
            let t_rb = prof.then(Instant::now);
            for (s_idx, drafts) in drafts_per_sess.iter().enumerate() {
                let start = (row_starts[s_idx] as usize) * vocab;
                let len = (1 + drafts.len()) * vocab;
                let mut logits = vec![0.0f32; len];
                self.backend.copy_d2h(
                    verify_logits.slice((start * 4) as u64, (len * 4) as u64)?,
                    bytemuck::cast_slice_mut(&mut logits),
                )?;
                verified_blocks.push(VerifiedBlock {
                    drafts: drafts.clone(),
                    logits,
                    vocab,
                    tops: Vec::new(),
                });
            }
            if let Some(t0) = t_rb {
                self.step_prof.cur_readback_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
        }
        if prof {
            self.step_prof.verify_done_at = Some(Instant::now());
        }

        let entries: Vec<PendingVerifyBatchEntry> = steps
            .iter()
            .zip(drafts_per_sess)
            .enumerate()
            .map(|(s_idx, (st, drafts))| PendingVerifyBatchEntry {
                session: st.session,
                pos0: pos0s[s_idx],
                row_start: row_starts[s_idx],
                first: st.first,
                drafts,
                drafted_steps: 0,
            })
            .collect();
        self.pending_verify_batch = Some(PendingVerifyBatch { entries });
        Ok(Some(verified_blocks))
    }
}

impl shiso_engine::Checkpointed for NemoChonkModel {
    fn kv_enable(&mut self, config: &CkptConfig) -> CoreResult<()> {
        if !self.sessions.is_empty() {
            return Err(CoreError::Unsupported {
                what: "opening a checkpoint directory while sessions are already running",
                backend: "nemochonk",
            });
        }
        let (cache, arena, opts) = open_kv_cache(
            &self.backend,
            &self.config,
            self.page_layout,
            self.blob_layout,
            &self.cache_identity,
            self.cache_opts,
            Some(config),
        )?;
        self.page_arena.clear();
        self.cache = cache;
        self.page_arena = arena;
        self.ckpt_options = opts;
        tracing::info!(
            dir = %config.dir.display(),
            model_id = ckpt::NEMOCHONK_MODEL_ID,
            ctx = self.cache_identity.ctx,
            spec_k = self.cache_identity.spec_k,
            pool_pages = self.cache_opts.pool_pages,
            ckpt_slots = self.cache_opts.ckpt_slots,
            "nemochonk checkpoint tier enabled"
        );
        Ok(())
    }

    fn kv_checkpoint_enabled(&self) -> bool {
        self.ckpt_options.is_some()
    }

    fn kv_cache(&self) -> Option<Arc<KvCache>> {
        Some(Arc::clone(&self.cache))
    }

    fn kv_cache_stats(&self) -> Option<CacheStats> {
        Some(self.cache.stats())
    }

    fn kv_set_hints(&mut self, session: SessionId, hints: &[u32]) -> CoreResult<()> {
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        sess.hints.clear();
        sess.hints.extend_from_slice(hints);
        sess.hints.sort_unstable();
        sess.hints.dedup();
        Ok(())
    }

    fn kv_set_scoring(&mut self, session: SessionId) -> CoreResult<()> {
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        sess.scoring = true;
        Ok(())
    }

    fn kv_set_media_key(
        &mut self,
        session: SessionId,
        prompt: &[TokenId],
        key: MediaKey<'_>,
    ) -> CoreResult<()> {
        let sess = self
            .sessions
            .get_mut(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        if sess.pos != 0 {
            return Err(CoreError::Unsupported {
                what: "a media key on a session that has already written",
                backend: "nemochonk",
            });
        }
        let checked = SessionMediaKey::for_prompt(prompt, &key)?;
        sess.media = true;
        sess.media_key = Some(checked);
        Ok(())
    }

    /// `None` means cold start (no stored prefix matched; not a refusal).
    fn kv_resume(
        &mut self,
        session: SessionId,
        prompt: &[TokenId],
    ) -> CoreResult<Option<ResumeInfo<'_>>> {
        if prompt.is_empty() || self.cache_opts.ckpt_slots == 0 {
            if !self.sessions.contains_key(&session) {
                return Err(CoreError::UnknownSession(session));
            }
            return Ok(None);
        }
        let (max_kv_cap, ablat, media_key) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            if sess.pos != 0 {
                return Err(CoreError::Unsupported {
                    what: "resuming a session that has already written tokens",
                    backend: "nemochonk",
                });
            }
            (sess.max_kv_cap, sess.abliteration, sess.media_key.clone())
        };
        if let Some(mk) = media_key.as_ref()
            && mk.prompt.len() != prompt.len()
        {
            return Err(CoreError::InvalidValue {
                key: "media cache key",
                value: "a resume of a prompt other than the one the key was set for".to_owned(),
            });
        }
        let digest = self.session_ablat_digest(ablat).copied();
        let mut lookup_path = Vec::with_capacity(prompt.len());
        build_cache_tokens(
            0,
            prompt,
            media_key.as_ref(),
            digest.as_ref(),
            &mut lookup_path,
        );

        let now = self.now_secs();
        let cache = Arc::clone(&self.cache);
        let Some(resume) = cache.resume(&lookup_path, now).map_err(cache_err)? else {
            return Ok(None);
        };
        let Some(ckpt_ref) = resume.ckpt else {
            return Ok(None);
        };
        let reused = resume.ckpt_pos.min(max_kv_cap);
        if reused == 0 {
            return Ok(None);
        }
        if let Some(mk) = media_key.as_ref()
            && mk.splits(reused)
        {
            tracing::warn!(
                reused,
                "a stored media prefix ends inside a picture; prefilling instead"
            );
            return Ok(None);
        }

        let whole = u32::try_from(prompt.len()).unwrap_or(u32::MAX);
        let want_blob = usize::try_from(self.blob_layout.ckpt_bytes).unwrap_or(usize::MAX);
        let want_logits = usize::try_from(self.info.logits_row_bytes()).unwrap_or(usize::MAX);
        let mut blob = std::mem::take(&mut self.staging_ckpt);
        blob.resize(want_blob, 0);
        if let Err(err) = cache.ckpt_state_into(ckpt_ref, &mut blob) {
            self.staging_ckpt = blob;
            return Err(cache_err(err));
        }

        let need_logits = reused == whole;
        let mut logits_host = if need_logits {
            let mut row = std::mem::take(&mut self.staging_logits);
            row.resize(want_logits, 0);
            if let Err(err) = cache.ckpt_logits_into(ckpt_ref, &mut row) {
                self.staging_ckpt = blob;
                self.staging_logits = row;
                return Err(cache_err(err));
            }
            Some(row)
        } else {
            None
        };

        let table_pages: Vec<PageId> = resume.frontier.table().as_slice().to_vec();
        let page_res = self.restore_session_pages(session, &table_pages, reused);
        let blob_res = page_res.and_then(|()| self.restore_session_blob(session, reused, &blob));
        self.staging_ckpt = blob;
        if let Err(err) = blob_res {
            if let Some(row) = logits_host {
                self.staging_logits = row;
            }
            return Err(err);
        }

        let reused_usize = usize::try_from(reused).unwrap_or(prompt.len());
        let tokens = prompt[..reused_usize].to_vec();
        {
            let sess = self
                .sessions
                .get_mut(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            sess.pos = reused;
            sess.synced_pos = reused;
            sess.resumed_at = reused;
            sess.frontier = Some(resume.frontier);
            sess.history.clear();
            sess.history.extend_from_slice(&tokens);
            sess.cache_path.clear();
            sess.cache_path
                .extend_from_slice(&lookup_path[..reused_usize]);
        }
        self.invalidate_graphs();

        let frontier_logits = if let Some(row) = logits_host.take() {
            let row_u64 = self.info.logits_row_bytes();
            let copied = self
                .scratch
                .logits
                .slice(0, row_u64)
                .and_then(|v| self.backend.copy_h2d(v, &row));
            self.staging_logits = row;
            copied?;
            Some(Logits::new(
                self.scratch.logits.slice(0, row_u64)?,
                1,
                self.info.vocab,
            )?)
        } else {
            None
        };

        Ok(Some(ResumeInfo::new(
            reused,
            tokens,
            frontier_logits,
            source_of(resume.source),
        )))
    }

    fn kv_save(&mut self, session: SessionId, reason: Reason) -> CoreResult<SaveOutcome> {
        let Some(options) = self.ckpt_options else {
            if !self.sessions.contains_key(&session) {
                return Err(CoreError::UnknownSession(session));
            }
            return Ok(SaveOutcome::Disabled);
        };
        if !self.sessions.contains_key(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        if self.has_pending_verify(session) {
            return Ok(SaveOutcome::NoDraftRow);
        }
        let (q, keyed_at) = {
            let sess = self
                .sessions
                .get(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            (sess.pos, sess.keyed_at(sess.pos))
        };
        if !keyed_at {
            return Ok(SaveOutcome::CarriesMedia);
        }
        let min = options.min_tokens;
        if q < min {
            return Ok(SaveOutcome::Refused(PersistRefusal::BelowMinTokens {
                tokens: q,
                min,
            }));
        }
        self.sync_session_pages(session)?;
        let synced = self.sessions.get(&session).map_or(0, |s| s.synced_pos);
        if synced < q {
            return Ok(SaveOutcome::Refused(PersistRefusal::NoCheckpoint));
        }
        let standing = self
            .sessions
            .get(&session)
            .and_then(|s| s.frontier.as_ref())
            .and_then(|fr| self.cache.frontier_ckpt(fr))
            .is_some_and(|c| c.pos == q);
        if !standing {
            if let Some(mtp) = &self.mtp
                && !mtp.session_has_pending_h(session)
            {
                return Ok(SaveOutcome::NoDraftRow);
            }
            self.snapshot_session_blob(session)?;
            let now = self.now_secs();
            let sess = self
                .sessions
                .get_mut(&session)
                .ok_or(CoreError::UnknownSession(session))?;
            let Some(frontier) = sess.frontier.as_mut() else {
                return Ok(SaveOutcome::Refused(PersistRefusal::NoCheckpoint));
            };
            self.cache
                .commit(
                    frontier,
                    &sess.cache_path,
                    q,
                    CommitOpts::span(&[]).checkpoint(self.staging_ckpt.as_slice(), true),
                    now,
                )
                .map_err(cache_err)?;
        }
        let sess = self
            .sessions
            .get(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        let Some(frontier) = sess.frontier.as_ref() else {
            return Ok(SaveOutcome::Refused(PersistRefusal::NoCheckpoint));
        };
        let outcome = self.cache.persist(frontier, reason).map_err(cache_err)?;
        Ok(SaveOutcome::from_persist(outcome))
    }

    fn kv_pump(&mut self, max_bytes: u64) -> CoreResult<PumpReport> {
        self.cache.pump(max_bytes).map_err(cache_err)
    }

    fn kv_drain(&mut self, timeout: std::time::Duration) -> bool {
        self.cache.drain(timeout)
    }

    fn kv_observe_prefill(&mut self, tokens: u32, seconds: f64) {
        self.cache.observe_prefill(tokens, seconds);
    }

    fn kv_shutdown_sweep(&mut self) -> usize {
        if self.ckpt_options.is_none() {
            return 0;
        }
        let ids: Vec<SessionId> = self.sessions.keys().copied().collect();
        let mut stored = 0usize;
        for sid in ids {
            match self.kv_save(sid, Reason::Shutdown) {
                Ok(outcome) if outcome.stored().is_some() => stored += 1,
                Ok(outcome) => {
                    tracing::debug!(%sid, ?outcome, "nemochonk session not stored on shutdown");
                }
                Err(error) => {
                    tracing::warn!(%sid, %error, "could not store nemochonk session on shutdown");
                }
            }
        }
        tracing::info!(stored, "nemochonk shutdown sweep complete");
        stored
    }
}

#[cfg(test)]
mod pool_cost_tests {
    use shiso_core::MemoryInfo;

    use super::*;

    #[test]
    fn kv_fit_fills_remaining_share_past_default_1m_pool() {
        let mut cfg = NemoChonkConfig::from_json_str(super::super::config::tests::MINIMAL_PARAMS)
            .expect("parse minimal config");
        cfg.dim = 3072;
        cfg.num_gdp_blocks = 32;
        cfg.num_mqa_blocks = 8;
        let page_layout = PageLayout::for_model(&cfg, 1, 1024, 132);
        let blob_layout = BlobLayout::for_model(&cfg, true);
        let cost = pool_cost(page_layout, blob_layout, 1_048_576, 16);

        assert_eq!(cost.page_bytes, 1_647_616);
        assert_eq!(cost.fixed_bytes, 16 * blob_layout.ckpt_bytes);
        assert_eq!(
            cost.session_bytes,
            blob_layout.ckpt_bytes + u64::from(INITIAL_KV_CAP) * 6436
        );

        let gib = 1u64 << 30;
        let info = MemoryInfo {
            total: 122 * gib,
            free: 49 * gib,
        };
        // 0.85 * 122 GiB = 103.7 GiB; in_use = 73 GiB; 30.7 GiB left before
        // sessions (~0.31 GiB), ckpts (~0.47 GiB), and reserve (6.11 GiB) =>
        // ~23.8 GiB -> ~15,500 pages (~3.97M tokens, well past the old 4096-page cap).
        let reserve = (3 * gib) + 3_339_231_232;
        let fit = KvFit::new(0.85, 4, reserve).expect("valid fit");
        let pages = fit
            .pool_pages(info, cost, 1_048_576)
            .expect("fits at least one 1M context");
        assert!(
            pages > 15_000,
            "expected ~15.5k pages (~4M tokens), got {pages}"
        );
    }
}
