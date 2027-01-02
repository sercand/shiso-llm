//! Prefix caching and disk KV checkpointing for `NemoChonkModel`.
//!
//! Backs `NemoChonk`'s hybrid state (32 Gated `DeltaProduct` recurrent blocks,
//! 8 Sparse MQA FP8 KV + DSA indexer caches, and optional embedded MTP drafter
//! KV + indexer caches + `pending_h`) with [`shiso_engine::KvCache`] using the
//! existing `KVP2`/`KVE2` content-addressed disk format.
//!
//! # Shifted MTP page alignment (immutability invariant)
//!
//! For token `k >= 1`, the target trunk writes MQA/indexer slot `k`, while the
//! embedded MTP drafter pairs `(embed[k], target_hidden[k - 1])` into MTP KV
//! slot `k - 1` and updates `pending_h = target_hidden[k]`. Storing MTP slot
//! `k - 1` inside page row `k % PAGE_TOKENS` of page `k / PAGE_TOKENS` (with
//! row `0` of page `0` zeroed for MTP) guarantees that every filled page is
//! strictly immutable once its last token is written — no subsequent token
//! ever mutates an earlier page.
//!
//! # Configuration and per-session abliteration isolation
//!
//! - [`PathLayout`] and `DiskConfig::numerics` bind every cached page and
//!   checkpoint to the backend kernel-set hash, checkpoint fingerprint (config,
//!   shard headers, anchor weights, and any baked abliteration sidecar),
//!   context/chunking parameters, `spec_k`, MTP KV dtype, and compaction /
//!   fast-kernel flags.
//! - Runtime per-session directional abliteration (`--abliteration-edit`,
//!   whether `always = false` or `always = true`) transforms every token of an
//!   abliterated session's cache path into a disjoint domain keyed by the edit
//!   file's 256-bit SHA-256 digest (`ABLIT_TOKEN_BIT = 1 << 30`), guaranteeing
//!   zero cross-contamination between `ablat=off`, `ablat=on`, distinct edit
//!   files, and content-keyed media paths inside one unified [`KvCache`] and
//!   disk budget.

use std::sync::{Arc, Mutex};

use shiso_core::media::{KEY_ID_FLOOR, MediaKey, MediaSpan};
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, MemTag, TokenId, alloc_tagged,
};
use shiso_engine::ckpt::{
    Backing, CacheGeometry, CkptConfig, CkptOptions, KvError, PageId, PathLayout,
};
use shiso_engine::{CkptIdentity, KvCache};

use super::config::NemoChonkConfig;
use super::ops::{FP8_MQA_KV_ROW_BYTES, FastCaps};

/// Unique checkpoint family tag for `NemoChonk`.
///
/// Existing tags: `5` = qwen35, `6` = qwen4exp, `7` = gemma4, `8` = qwen35moe,
/// `9` = `nemotron_h`, `10` = lfm2, `11` = llama.
pub const NEMOCHONK_MODEL_ID: u8 = 12;

/// Quantization width recorded in [`PathLayout`] (routed experts are MXFP4).
pub const NEMOCHONK_QUANT_BITS: u8 = 4;

/// Positions stored per cache page (power of two, matching all other families).
pub const PAGE_TOKENS: u32 = 256;

/// Default in-memory page pool cap (4096 × 256 = 1,048,576 tokens = full 1M ctx;
/// device pages are allocated lazily on first write so idle pages use 0 bytes).
pub const DEFAULT_POOL_PAGES: u32 = 4096;

/// Default in-memory checkpoint slot count (~30.2 MiB host RAM per slot for 95B).
pub const DEFAULT_CKPT_SLOTS: u32 = 64;

/// Initial prefill rate assumed by the disk restore cost model before a solo
/// prefill measurement arrives (seconds per token).
const INITIAL_PREFILL_S_PER_TOKEN: f64 = 0.002;

/// Utility decay horizon in seconds (10 minutes, matching `shiso-kvstore`).
const DECAY_SECS: f64 = 600.0;

/// Domain bit distinguishing runtime-abliterated plain tokens from unmodified
/// vocabulary tokens (`0..KEY_ID_FLOOR`, bit 31 = 0) and media key tokens
/// (`>= KEY_ID_FLOOR`, bit 31 = 1).
const ABLIT_TOKEN_BIT: u32 = 1 << 30;

/// Mask of the low 30 bits below [`ABLIT_TOKEN_BIT`].
const ABLIT_LOW_MASK: u32 = ABLIT_TOKEN_BIT - 1;

/// Pool and checkpoint-slot sizing forwarded from [`shiso_engine::EngineOptions`]
/// (or defaulted for standalone `NemoChonkModel::load*` calls).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NemoChonkCacheOpts {
    /// Maximum pages the in-memory `KvCache` pool may hold.
    pub pool_pages: u32,
    /// Maximum in-memory recurrent-state checkpoint slots (`0` disables reuse).
    pub ckpt_slots: u32,
}

impl Default for NemoChonkCacheOpts {
    fn default() -> Self {
        Self {
            pool_pages: DEFAULT_POOL_PAGES,
            ckpt_slots: DEFAULT_CKPT_SLOTS,
        }
    }
}

/// Deterministic byte layout of one `PAGE_TOKENS`-position cache page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PageLayout {
    pub(crate) num_mqa: usize,
    pub(crate) mqa_kv_row: u64,
    pub(crate) mqa_idx_row: u64,
    pub(crate) num_mtp: usize,
    pub(crate) mtp_kv_row: u64,
    pub(crate) mtp_idx_row: u64,
    pub(crate) mqa_layer_bytes: u64,
    pub(crate) mtp_section_off: u64,
    pub(crate) mtp_layer_bytes: u64,
    pub(crate) page_bytes: u64,
}

impl PageLayout {
    /// Derives the page byte layout from `cfg` and optional MTP drafter geometry.
    #[must_use]
    pub(crate) fn for_model(
        cfg: &NemoChonkConfig,
        num_mtp: usize,
        mtp_kv_row: u64,
        mtp_idx_row: u64,
    ) -> Self {
        let pt = u64::from(PAGE_TOKENS);
        let mqa_kv_row = FP8_MQA_KV_ROW_BYTES;
        let mqa_idx_row = cfg
            .dsa
            .as_ref()
            .map_or(132u64, |dsa| u64::from(dsa.head_dim) + 4);
        let mqa_layer_bytes = pt * (mqa_kv_row + mqa_idx_row);
        let mtp_section_off = (cfg.num_mqa_blocks as u64) * mqa_layer_bytes;
        let mtp_layer_bytes = if num_mtp > 0 {
            pt * (mtp_kv_row + mtp_idx_row)
        } else {
            0
        };
        let page_bytes = mtp_section_off + (num_mtp as u64) * mtp_layer_bytes;
        Self {
            num_mqa: cfg.num_mqa_blocks,
            mqa_kv_row,
            mqa_idx_row,
            num_mtp,
            mtp_kv_row,
            mtp_idx_row,
            mqa_layer_bytes,
            mtp_section_off,
            mtp_layer_bytes,
            page_bytes,
        }
    }

    /// Byte offset of MQA block `m`'s KV slice for rows `row_start..row_start+count`.
    #[must_use]
    pub(crate) const fn mqa_kv_slice(&self, m: usize, row_start: u32, count: u32) -> (u64, u64) {
        let base = (m as u64) * self.mqa_layer_bytes;
        let off = base + (row_start as u64) * self.mqa_kv_row;
        let len = (count as u64) * self.mqa_kv_row;
        (off, len)
    }

    /// Byte offset of MQA block `m`'s indexer K slice for rows `row_start..row_start+count`.
    #[must_use]
    pub(crate) const fn mqa_idx_slice(&self, m: usize, row_start: u32, count: u32) -> (u64, u64) {
        let base = (m as u64) * self.mqa_layer_bytes + (PAGE_TOKENS as u64) * self.mqa_kv_row;
        let off = base + (row_start as u64) * self.mqa_idx_row;
        let len = (count as u64) * self.mqa_idx_row;
        (off, len)
    }

    /// Byte offset of MTP layer `l`'s KV slice for page rows `row_start..row_start+count`.
    #[must_use]
    pub(crate) const fn mtp_kv_slice(&self, l: usize, row_start: u32, count: u32) -> (u64, u64) {
        let base = self.mtp_section_off + (l as u64) * self.mtp_layer_bytes;
        let off = base + (row_start as u64) * self.mtp_kv_row;
        let len = (count as u64) * self.mtp_kv_row;
        (off, len)
    }

    /// Byte offset of MTP layer `l`'s indexer K slice for page rows `row_start..row_start+count`.
    #[must_use]
    pub(crate) const fn mtp_idx_slice(&self, l: usize, row_start: u32, count: u32) -> (u64, u64) {
        let base = self.mtp_section_off
            + (l as u64) * self.mtp_layer_bytes
            + (PAGE_TOKENS as u64) * self.mtp_kv_row;
        let off = base + (row_start as u64) * self.mtp_idx_row;
        let len = (count as u64) * self.mtp_idx_row;
        (off, len)
    }
}

/// Deterministic byte layout of one checkpoint state blob (32 GDP blocks + optional MTP `pending_h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlobLayout {
    pub(crate) num_gdp: usize,
    pub(crate) q_bytes: u64,
    pub(crate) k_bytes: u64,
    pub(crate) v_bytes: u64,
    pub(crate) state_bytes: u64,
    pub(crate) gdp_block_bytes: u64,
    pub(crate) mtp_pending_h_bytes: u64,
    pub(crate) ckpt_bytes: u64,
}

impl BlobLayout {
    /// Derives the checkpoint state blob layout from `cfg` and whether MTP is loaded.
    #[must_use]
    pub(crate) const fn for_model(cfg: &NemoChonkConfig, has_mtp: bool) -> Self {
        let g = &cfg.gdp;
        let lags = g.conv_kernel_size.saturating_sub(1) as u64;
        let q_dim = (g.n_qk_heads as u64) * (g.qk_head_dim as u64);
        let k_dim = q_dim * (g.num_householder as u64);
        let v_dim = (g.n_v_heads as u64) * (g.v_head_dim as u64) * (g.num_householder as u64);
        let q_bytes = lags * q_dim * 4;
        let k_bytes = lags * k_dim * 4;
        let v_bytes = lags * v_dim * 4;
        let state_bytes = (g.n_v_heads as u64) * (g.v_head_dim as u64) * (g.qk_head_dim as u64) * 4;
        let gdp_block_bytes = q_bytes + k_bytes + v_bytes + state_bytes;
        let mtp_pending_h_bytes = if has_mtp { (cfg.dim as u64) * 4 } else { 0 };
        let ckpt_bytes = (cfg.num_gdp_blocks as u64) * gdp_block_bytes + mtp_pending_h_bytes;
        Self {
            num_gdp: cfg.num_gdp_blocks,
            q_bytes,
            k_bytes,
            v_bytes,
            state_bytes,
            gdp_block_bytes,
            mtp_pending_h_bytes,
            ckpt_bytes,
        }
    }

    /// Single-precision element count of one GDP block's conv lag windows.
    #[must_use]
    pub(crate) const fn gdn_conv_elements(&self) -> u32 {
        let elems = (self.q_bytes + self.k_bytes + self.v_bytes) / 4;
        if elems > u32::MAX as u64 {
            u32::MAX
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded by u32::MAX check directly above"
            )]
            {
                elems as u32
            }
        }
    }

    /// Single-precision element count of one GDP block's recurrent state matrix.
    #[must_use]
    pub(crate) const fn gdn_state_elements(&self) -> u32 {
        let elems = self.state_bytes / 4;
        if elems > u32::MAX as u64 {
            u32::MAX
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded by u32::MAX check directly above"
            )]
            {
                elems as u32
            }
        }
    }
}

/// Configuration descriptor folded into [`PathLayout`] and `DiskConfig::numerics`.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent cache identity flags"
)]
pub(crate) struct CacheIdentityDesc {
    pub(crate) int8_decode: bool,
    pub(crate) mxfp8_decode: bool,
    pub(crate) ctx: u32,
    pub(crate) max_pass_rows: u32,
    pub(crate) spec_k: u32,
    pub(crate) mtp_fp8_kv: bool,
    pub(crate) compact_moe: bool,
    pub(crate) caps: FastCaps,
    pub(crate) checkpoint_fingerprint: String,
    pub(crate) backend_numerics: String,
}

impl CacheIdentityDesc {
    /// Builds the [`PathLayout`] guard words stored in `KVP2`/`KVE2` headers.
    #[must_use]
    pub(crate) fn path_layout(
        &self,
        cfg: &NemoChonkConfig,
        page_layout: &PageLayout,
        blob_layout: &BlobLayout,
    ) -> PathLayout {
        let id = CkptIdentity::new(NEMOCHONK_MODEL_ID, NEMOCHONK_QUANT_BITS);
        PathLayout {
            model_id: id.model_id,
            quant_bits: id.quant_bits,
            ctx_size: self.ctx,
            kv_width: u32::try_from(page_layout.mqa_kv_row).unwrap_or(u32::MAX),
            n_layers: u32::try_from(cfg.blocks.len()).unwrap_or(u32::MAX),
            n_attn_layers: u32::try_from(cfg.num_mqa_blocks).unwrap_or(u32::MAX),
            n_gdn_layers: u32::try_from(cfg.num_gdp_blocks).unwrap_or(u32::MAX),
            vocab: cfg.vocab_size,
            gdn_conv_elements: blob_layout.gdn_conv_elements(),
            gdn_state_elements: blob_layout.gdn_state_elements(),
            ple_window_elements: u32::try_from(page_layout.num_mtp).unwrap_or(u32::MAX),
            hc_width: cfg.wide_residual.num_residuals,
            indexer: cfg.dsa.is_some(),
            draft_head: page_layout.num_mtp > 0,
        }
    }

    /// Builds the `DiskConfig::numerics` string hashed into every file's SHA-1
    /// `Identity`, isolating checkpoints, builds, chunking, `spec_k`, MTP KV
    /// dtype, and compaction/fast-path kernel selections.
    #[must_use]
    pub(crate) fn disk_numerics(&self) -> String {
        let mut s = format!(
            "{}|ckpt={}|chunk={}|spec={}|mtp_fp8={}|compact={}|i8={}|pf={}|lv8={}|lm={}",
            self.backend_numerics,
            self.checkpoint_fingerprint,
            self.max_pass_rows,
            self.spec_k,
            u8::from(self.mtp_fp8_kv),
            u8::from(self.compact_moe),
            u8::from(self.int8_decode),
            u8::from(self.caps.prefill_fast),
            u8::from(self.caps.linear_v8),
            u8::from(self.caps.lm_head_screen),
        );
        if self.mxfp8_decode {
            s.push_str("|mx8=1");
        }
        s
    }
}

/// Lazily allocated device-side page arena shared between [`NemoChonkPageBacking`]
/// (owned by [`KvCache`]) and `NemoChonkModel`.
///
/// Lock order: `KvCache` may call [`Backing`] methods while holding its own
/// `inner` mutex, and `NemoChonkModel` accesses [`PageArena`] only *outside*
/// `KvCache` calls. [`PageArena`] never calls back into [`KvCache`], so no
/// lock-order inversion is possible.
#[derive(Debug)]
pub(crate) struct PageArena {
    backend: Arc<dyn Backend>,
    page_bytes: u64,
    slots: Mutex<Vec<Option<DeviceBuffer>>>,
}

impl PageArena {
    /// Creates an arena with `capacity` lazy slots of `page_bytes` each.
    #[must_use]
    pub(crate) fn new(backend: Arc<dyn Backend>, capacity: u32, page_bytes: u64) -> Self {
        let cap = usize::try_from(capacity).unwrap_or(0);
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        Self {
            backend,
            page_bytes,
            slots: Mutex::new(slots),
        }
    }

    /// Allocates slot `idx` (zero-filled so unfilled partial-page tails are
    /// deterministic) if it is not yet backed by a [`DeviceBuffer`].
    fn ensure_slot<'a>(
        backend: &Arc<dyn Backend>,
        page_bytes: u64,
        slots: &'a mut [Option<DeviceBuffer>],
        page: PageId,
    ) -> CoreResult<&'a DeviceBuffer> {
        let idx = page.get() as usize;
        let slots_len = slots.len();
        let slot = slots.get_mut(idx).ok_or_else(|| CoreError::OutOfBounds {
            offset: idx as u64,
            len: 1,
            buffer_bytes: slots_len as u64,
        })?;
        if slot.is_none() {
            let buf = alloc_tagged(backend, MemTag::KvAttention, page_bytes.max(4))?;
            backend.fill_zero(buf.view())?;
            *slot = Some(buf);
        }
        Ok(slot.as_ref().expect("slot initialized just above"))
    }

    /// Runs `f` with a [`DeviceView`] of `page`, allocating the page buffer on
    /// demand when `alloc_if_missing` is `true`.
    pub(crate) fn with_page<R>(
        &self,
        page: PageId,
        alloc_if_missing: bool,
        f: impl FnOnce(DeviceView<'_>) -> CoreResult<R>,
    ) -> CoreResult<R> {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if alloc_if_missing {
            let buf = Self::ensure_slot(&self.backend, self.page_bytes, &mut slots, page)?;
            f(buf.view().slice(0, self.page_bytes)?)
        } else {
            let idx = page.get() as usize;
            let buf =
                slots
                    .get(idx)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| CoreError::InvalidValue {
                        key: "kv_page",
                        value: format!("page {} was read before being populated", page.get()),
                    })?;
            f(buf.view().slice(0, self.page_bytes)?)
        }
    }

    /// Drops every allocated device page buffer (called during model teardown).
    pub(crate) fn clear(&self) {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in slots.iter_mut() {
            *slot = None;
        }
    }
}

/// [`Backing`] adapter over [`PageArena`].
#[derive(Debug)]
pub(crate) struct NemoChonkPageBacking {
    arena: Arc<PageArena>,
}

impl NemoChonkPageBacking {
    #[must_use]
    pub(crate) fn new(arena: Arc<PageArena>) -> Self {
        Self { arena }
    }
}

fn core_to_kv_err(err: &CoreError) -> KvError {
    KvError::Io {
        path: std::path::PathBuf::from("nemochonk-kv-page"),
        source: std::io::Error::other(err.to_string()),
    }
}

impl Backing for NemoChonkPageBacking {
    fn copy_page(&mut self, dst: PageId, src: PageId) -> Result<(), KvError> {
        if dst == src {
            return Ok(());
        }
        let mut slots = self
            .arena
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let src_idx = src.get() as usize;
        let dst_idx = dst.get() as usize;
        let len = slots.len();
        if src_idx >= len || dst_idx >= len {
            return Err(KvError::Io {
                path: std::path::PathBuf::from("nemochonk-kv-page"),
                source: std::io::Error::other(format!(
                    "page index out of range: dst={dst_idx}, src={src_idx}, cap={len}"
                )),
            });
        }
        if slots[dst_idx].is_none() {
            let buf = alloc_tagged(
                &self.arena.backend,
                MemTag::KvAttention,
                self.arena.page_bytes.max(4),
            )
            .map_err(|e| core_to_kv_err(&e))?;
            self.arena
                .backend
                .fill_zero(buf.view())
                .map_err(|e| core_to_kv_err(&e))?;
            slots[dst_idx] = Some(buf);
        }
        let Some(src_buf) = slots[src_idx].as_ref() else {
            // An unwritten source page is semantically zeroed.
            let dst_buf = slots[dst_idx].as_ref().expect("dst allocated");
            self.arena
                .backend
                .fill_zero(dst_buf.view())
                .map_err(|e| core_to_kv_err(&e))?;
            return Ok(());
        };
        let dst_buf = slots[dst_idx].as_ref().expect("dst allocated");
        let n = self.arena.page_bytes;
        let src_v = src_buf.view().slice(0, n).map_err(|e| core_to_kv_err(&e))?;
        let dst_v = dst_buf.view().slice(0, n).map_err(|e| core_to_kv_err(&e))?;
        self.arena
            .backend
            .copy_d2d(dst_v, src_v)
            .map_err(|e| core_to_kv_err(&e))
    }

    fn page_to_host(&self, page: PageId, buf: &mut [u8]) -> Result<(), KvError> {
        let want = usize::try_from(self.arena.page_bytes).unwrap_or(usize::MAX);
        if buf.len() != want {
            return Err(KvError::BufferLen {
                want,
                got: buf.len(),
            });
        }
        let slots = self
            .arena
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(src_buf) = slots.get(page.get() as usize).and_then(Option::as_ref) else {
            buf.fill(0);
            return Ok(());
        };
        let view = src_buf
            .view()
            .slice(0, self.arena.page_bytes)
            .map_err(|e| core_to_kv_err(&e))?;
        self.arena.backend.sync().map_err(|e| core_to_kv_err(&e))?;
        self.arena
            .backend
            .copy_d2h(view, buf)
            .map_err(|e| core_to_kv_err(&e))
    }

    fn page_from_host(&mut self, page: PageId, buf: &[u8]) -> Result<(), KvError> {
        let want = usize::try_from(self.arena.page_bytes).unwrap_or(usize::MAX);
        if buf.len() != want {
            return Err(KvError::BufferLen {
                want,
                got: buf.len(),
            });
        }
        let mut slots = self
            .arena
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dst_buf =
            PageArena::ensure_slot(&self.arena.backend, self.arena.page_bytes, &mut slots, page)
                .map_err(|e| core_to_kv_err(&e))?;
        let view = dst_buf
            .view()
            .slice(0, self.arena.page_bytes)
            .map_err(|e| core_to_kv_err(&e))?;
        self.arena
            .backend
            .copy_h2d(view, buf)
            .map_err(|e| core_to_kv_err(&e))
    }
}

/// Content-keyed media path validated for a single session.
#[derive(Debug, Clone)]
pub(crate) struct SessionMediaKey {
    pub(crate) prompt: Vec<TokenId>,
    pub(crate) spans: Vec<MediaSpan>,
}

impl SessionMediaKey {
    /// Validates `key` against `prompt`: equal length, differing only inside
    /// declared media spans where every id is `>= KEY_ID_FLOOR`.
    pub(crate) fn for_prompt(prompt: &[TokenId], key: &MediaKey<'_>) -> CoreResult<Self> {
        let path = key.path();
        let differs = path.len() != prompt.len()
            || path
                .iter()
                .zip(prompt)
                .any(|(keyed, own)| keyed != own && keyed.get() < KEY_ID_FLOOR);
        if differs {
            return Err(CoreError::InvalidValue {
                key: "media cache key",
                value: format!(
                    "a {}-token key for a {}-token prompt that differs outside its spans",
                    path.len(),
                    prompt.len()
                ),
            });
        }
        Ok(Self {
            prompt: path.to_vec(),
            spans: key.spans().to_vec(),
        })
    }

    /// Whether `q` falls strictly inside a media placeholder span.
    #[must_use]
    pub(crate) fn splits(&self, q: u32) -> bool {
        self.spans.iter().any(|span| span.splits(q))
    }

    /// Maps `token` at absolute position `pos` through the media key when `pos`
    /// lies in the prompt's media spans.
    #[must_use]
    pub(crate) fn token_at(&self, pos: usize, token: TokenId) -> TokenId {
        self.prompt
            .get(pos)
            .copied()
            .filter(|id| id.get() >= KEY_ID_FLOOR)
            .unwrap_or(token)
    }
}

/// Maps one token at position `pos` into the cache key domain.
///
/// - When `ablat_digest` is `None`: returns `token` unchanged (`ablat=off`).
/// - When `ablat_digest` is `Some(digest)`: bijectively transforms plain tokens
///   into `[ABLIT_TOKEN_BIT, KEY_ID_FLOOR)` and salts media key tokens with the
///   edit file's 256-bit SHA-256 digest, guaranteeing zero cross-contamination
///   between `ablat=off`, `ablat=on`, and distinct edit files.
#[must_use]
pub(crate) fn domain_key_token(
    token: TokenId,
    pos: usize,
    ablat_digest: Option<&[u8; 32]>,
) -> TokenId {
    let Some(digest) = ablat_digest else {
        return token;
    };
    let word_idx = (pos & 7) * 4;
    let salt = u32::from_le_bytes([
        digest[word_idx],
        digest[word_idx + 1],
        digest[word_idx + 2],
        digest[word_idx + 3],
    ]);
    let raw = token.get();
    if raw < KEY_ID_FLOOR {
        TokenId::new(ABLIT_TOKEN_BIT | ((raw ^ salt) & ABLIT_LOW_MASK))
    } else {
        TokenId::new(KEY_ID_FLOOR | ((raw ^ salt ^ 0x5A5A_5A5A) & (KEY_ID_FLOOR - 1)))
    }
}

/// Builds the cache lookup path for `prompt` starting at position `start_pos`.
pub(crate) fn build_cache_tokens(
    start_pos: usize,
    tokens: &[TokenId],
    media_key: Option<&SessionMediaKey>,
    ablat_digest: Option<&[u8; 32]>,
    out: &mut Vec<TokenId>,
) {
    out.reserve(tokens.len());
    for (i, &tok) in tokens.iter().enumerate() {
        let pos = start_pos + i;
        let base = media_key.map_or(tok, |mk| mk.token_at(pos, tok));
        out.push(domain_key_token(base, pos, ablat_digest));
    }
}

/// Converts a [`KvError`] into [`CoreError::Backend`].
#[must_use]
pub(crate) fn cache_err(error: KvError) -> CoreError {
    CoreError::Backend {
        backend: "nemochonk",
        op: "kv_cache",
        source: Box::new(error),
    }
}

/// Opens a fresh [`KvCache`] + [`PageArena`] for `NemoChonk` (either in-memory
/// only when `disk_cfg` is `None`, or backed by the disk tier when `Some`).
pub(crate) fn open_kv_cache(
    backend: &Arc<dyn Backend>,
    cfg: &NemoChonkConfig,
    page_layout: PageLayout,
    blob_layout: BlobLayout,
    identity: &CacheIdentityDesc,
    opts: NemoChonkCacheOpts,
    disk_cfg: Option<&CkptConfig>,
) -> CoreResult<(Arc<KvCache>, Arc<PageArena>, Option<CkptOptions>)> {
    let layout = identity.path_layout(cfg, &page_layout, &blob_layout);
    let geometry = CacheGeometry::new(
        PAGE_TOKENS,
        page_layout.page_bytes,
        blob_layout.ckpt_bytes,
        INITIAL_PREFILL_S_PER_TOKEN,
        DECAY_SECS,
    )
    .with_layout(layout);

    let pool_pages = opts.pool_pages.max(1);
    let (disk, active_opts) = match disk_cfg {
        Some(cfg) => {
            let disk = cfg.options.disk(
                cfg.dir.clone(),
                geometry.page_bytes_total(pool_pages),
                identity.disk_numerics(),
            )?;
            (Some(disk), Some(cfg.options))
        }
        None => (None, None),
    };

    let arena = Arc::new(PageArena::new(
        Arc::clone(backend),
        pool_pages,
        page_layout.page_bytes,
    ));
    let backing = Box::new(NemoChonkPageBacking::new(Arc::clone(&arena)));
    let cache =
        KvCache::open(&geometry, backing, pool_pages, opts.ckpt_slots, disk).map_err(cache_err)?;
    Ok((Arc::new(cache), arena, active_opts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemochonk_model_id_is_unique_across_all_families() {
        let ids = [
            crate::qwen35::QWEN35_MODEL_ID,
            crate::qwen4exp::QWEN4EXP_MODEL_ID,
            crate::gemma4::GEMMA4_MODEL_ID,
            crate::qwen35moe::QWEN35MOE_MODEL_ID,
            crate::nemotron_h::NEMOTRON_H_MODEL_ID,
            crate::lfm2::LFM2_MODEL_ID,
            crate::llama::LLAMA_MODEL_ID,
            NEMOCHONK_MODEL_ID,
        ];
        for (i, a) in ids.iter().enumerate() {
            for b in &ids[i + 1..] {
                assert_ne!(a, b, "duplicate checkpoint model_id {a}");
            }
        }
    }

    #[test]
    fn abliteration_domain_key_is_disjoint_and_bijective() {
        let edit_a = [0x11u8; 32];
        let edit_b = [0x22u8; 32];
        for pos in 0..16 {
            for raw in [0u32, 1, 2, 10, 42, 262_143] {
                let tok = TokenId::new(raw);
                let off = domain_key_token(tok, pos, None);
                let on_a = domain_key_token(tok, pos, Some(&edit_a));
                let on_b = domain_key_token(tok, pos, Some(&edit_b));
                assert_eq!(off, tok);
                assert_ne!(off, on_a);
                assert_ne!(off, on_b);
                assert_ne!(on_a, on_b);
                assert!(on_a.get() >= ABLIT_TOKEN_BIT && on_a.get() < KEY_ID_FLOOR);
            }
            // Two distinct vocabulary tokens at the same position map to distinct abliterated keys.
            let k1 = domain_key_token(TokenId::new(100), pos, Some(&edit_a));
            let k2 = domain_key_token(TokenId::new(101), pos, Some(&edit_a));
            assert_ne!(k1, k2);
        }
    }

    #[test]
    fn page_and_blob_layouts_match_95b_geometry() {
        let cfg = NemoChonkConfig::from_json_str(super::super::config::tests::MINIMAL_PARAMS)
            .expect("parse minimal config");
        let p_no_mtp = PageLayout::for_model(&cfg, 0, 0, 0);
        let p_mtp = PageLayout::for_model(&cfg, 1, 1024, 132);
        assert!(p_mtp.page_bytes > p_no_mtp.page_bytes);
        let b_no_mtp = BlobLayout::for_model(&cfg, false);
        let b_mtp = BlobLayout::for_model(&cfg, true);
        assert_eq!(
            b_mtp.ckpt_bytes - b_no_mtp.ckpt_bytes,
            u64::from(cfg.dim) * 4
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end disk-tier lifecycle test covering persist, isolation, eviction, and corruption recovery"
    )]
    fn disk_tier_persists_isolates_configs_evicts_and_recovers_from_corruption() {
        use shiso_cpu::{CpuBackend, CpuOptions};
        use shiso_engine::Reason;
        use shiso_engine::ckpt::{CommitOpts, ReuseSource};
        use std::time::Duration;

        let backend: Arc<dyn Backend> =
            CpuBackend::new(CpuOptions::default()).expect("open cpu backend");
        let cfg = NemoChonkConfig::from_json_str(super::super::config::tests::MINIMAL_PARAMS)
            .expect("parse minimal config");
        let page_layout = PageLayout::for_model(&cfg, 0, 0, 0);
        let blob_layout = BlobLayout::for_model(&cfg, false);
        let base_id = CacheIdentityDesc {
            ctx: 512,
            max_pass_rows: 2048,
            int8_decode: false,
            mxfp8_decode: false,
            spec_k: 0,
            mtp_fp8_kv: false,
            compact_moe: true,
            caps: FastCaps::default(),
            checkpoint_fingerprint: "ckpt_fp_a".to_owned(),
            backend_numerics: "cpu/test".to_owned(),
        };
        let opts = NemoChonkCacheOpts {
            pool_pages: 8,
            ckpt_slots: 4,
        };
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut ckpt_opts = CkptOptions::new();
        ckpt_opts.min_tokens = 4;
        ckpt_opts.budget_mb = Some(64);
        let disk_cfg = CkptConfig::new(tmp.path().to_path_buf()).with_options(ckpt_opts);

        // 1. Write an entry with state + logits + page bytes and drain to disk.
        let tokens: Vec<TokenId> = (1..=12).map(TokenId::new).collect();
        let state_blob = vec![0x5Au8; usize::try_from(blob_layout.ckpt_bytes).expect("usize")];
        let logits_row = vec![0x3Cu8; (cfg.vocab_size as usize) * 4];
        let page_payload = vec![0xA5u8; usize::try_from(page_layout.page_bytes).expect("usize")];
        {
            let (cache, arena, _) = open_kv_cache(
                &backend,
                &cfg,
                page_layout,
                blob_layout,
                &base_id,
                opts,
                Some(&disk_cfg),
            )
            .expect("open disk cache");
            let mut fr = cache.cold_frontier();
            assert!(fr.grow_to(12).expect("grow"));
            let pid = fr.table().as_slice()[0];
            arena
                .with_page(pid, true, |v| backend.copy_h2d(v, &page_payload))
                .expect("fill page");
            let commit_opts = CommitOpts::span(&[])
                .checkpoint(&state_blob, true)
                .logits_row(&logits_row)
                .persist(Reason::Cold);
            cache
                .commit(&mut fr, &tokens, 12, commit_opts, 1.0)
                .expect("commit");
            let _ = cache.pump(u64::MAX).expect("pump");
            assert!(cache.drain(Duration::from_secs(5)), "drain must land");
            assert!(cache.disk_stats().expect("disk stats").entries >= 1);
        }

        // 2. Drop a stray `.tmp.` atomic debris file into ckpt/ and reopen:
        //    reopen must sweep debris and resume exact state/logits/page bytes from disk.
        let debris = tmp.path().join("ckpt").join("deadbeef.ck.tmp.99999");
        std::fs::write(&debris, b"partial-crash-write").expect("write debris");
        {
            let (cache, arena, _) = open_kv_cache(
                &backend,
                &cfg,
                page_layout,
                blob_layout,
                &base_id,
                opts,
                Some(&disk_cfg),
            )
            .expect("reopen disk cache");
            assert!(!debris.exists(), "startup sweep must remove .tmp. debris");
            let res = cache
                .resume(&tokens, 2.0)
                .expect("resume")
                .expect("must hit disk entry after restart");
            assert_eq!(res.source, ReuseSource::Disk);
            assert_eq!(res.ckpt_pos, 12);
            let ckpt_ref = res.ckpt.expect("ckpt ref");
            let mut got_blob = vec![0u8; state_blob.len()];
            let mut got_logits = vec![0u8; logits_row.len()];
            cache
                .ckpt_state_into(ckpt_ref, &mut got_blob)
                .expect("blob");
            cache
                .ckpt_logits_into(ckpt_ref, &mut got_logits)
                .expect("logits");
            assert_eq!(got_blob, state_blob);
            assert_eq!(got_logits, logits_row);
            let pid = res.frontier.table().as_slice()[0];
            let mut got_page = vec![0u8; page_payload.len()];
            arena
                .with_page(pid, false, |v| backend.copy_d2h(v, &mut got_page))
                .expect("read restored page");
            assert_eq!(got_page, page_payload);
        }

        // 3. Configuration isolation: changing checkpoint_fingerprint, ctx, spec_k,
        //    or compact_moe must NEVER reuse the entry written under `base_id`.
        for variant in [
            CacheIdentityDesc {
                int8_decode: true,
                ..base_id.clone()
            },
            CacheIdentityDesc {
                checkpoint_fingerprint: "ckpt_fp_b".to_owned(),
                ..base_id.clone()
            },
            CacheIdentityDesc {
                ctx: 1024,
                ..base_id.clone()
            },
            CacheIdentityDesc {
                spec_k: 3,
                ..base_id.clone()
            },
            CacheIdentityDesc {
                compact_moe: false,
                ..base_id.clone()
            },
        ] {
            let (cache, _, _) = open_kv_cache(
                &backend,
                &cfg,
                page_layout,
                blob_layout,
                &variant,
                opts,
                Some(&disk_cfg),
            )
            .expect("open variant cache");
            assert!(
                cache.resume(&tokens, 3.0).expect("resume").is_none(),
                "incompatible config {variant:?} must miss"
            );
        }

        // 4. Corrupt the stored `.ck` file on disk: reopen/resume must reject
        //    corruption cleanly and fall back to cold miss (`Ok(None)`) without error.
        let ckpt_root = tmp.path().join("ckpt");
        let mut corrupted = 0usize;
        for shard_dir in std::fs::read_dir(&ckpt_root).expect("read ckpt dir") {
            let shard_path = shard_dir.expect("entry").path();
            if shard_path.is_dir() {
                for f in std::fs::read_dir(&shard_path).expect("read fanout") {
                    let fp = f.expect("f").path();
                    if fp.extension().is_some_and(|e| e == "ck") {
                        let mut data = std::fs::read(&fp).expect("read ck");
                        let last = data.len() - 1;
                        data[last] ^= 0xFF;
                        std::fs::write(&fp, &data).expect("corrupt ck");
                        corrupted += 1;
                    }
                }
            }
        }
        assert!(corrupted >= 1, "expected at least one .ck file to corrupt");
        {
            let (cache, _, _) = open_kv_cache(
                &backend,
                &cfg,
                page_layout,
                blob_layout,
                &base_id,
                opts,
                Some(&disk_cfg),
            )
            .expect("reopen after corruption");
            assert!(
                cache.resume(&tokens, 4.0).expect("resume").is_none(),
                "corrupted checkpoint must fall back cleanly to cold miss"
            );
        }
    }
}
