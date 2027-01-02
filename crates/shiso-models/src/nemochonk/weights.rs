//! Consolidated safetensors weight loader for NemoChonk checkpoints.
//!
//! Reads `consolidated.safetensors.index.json` (or single-file shards) via
//! [`shiso_modelfile::st_header::Shard`], validates every tensor's dtype and
//! shape, keeps routed experts in native packed MXFP4 (`U8` weights + `U8`
//! UE8M0 scales) either resident or fetched from disk into shared slots,
//! and drops copied pages from the OS page cache via [`Shard::release_cached`]
//! so unified-memory hosts do not double-count resident weights.

#![expect(
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "checkpoint weight loader maps exact tensor names to typed device buffers"
)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, GemmDType, GemmDesc, GemmOp,
    GemmReduction, MemTag, alloc_tagged, import_tagged, upload_staged_tagged,
};
use shiso_modelfile::st_header::{RawTensor, Shard, StDType};

use super::config::{BlockSpec, FfnKind, MixerKind, NemoChonkConfig};
use super::ops::{self, FastCaps, LmHeadPackViews, LmPackArgs};
use super::stream::LoadScratch;

/// Optional directional-ablation provenance sidecar shipped beside consolidated
/// shards in abliterated checkpoints.
///
/// The directional-ablation transform (`W' = W - B diag(s) B^T W`) is already
/// baked into the dense residual writers of the consolidated shards
/// (`attention.wo`, `shared_experts.w2`, `routed_expert_up_proj`,
/// `ffn.ffn.w2`). This sidecar is validated when present and intentionally
/// never opened as a weight shard or re-applied at load time.
pub const ABLITERATION_EDIT_FILE: &str = "abliteration_edit.safetensors";

/// Validated metadata summary of an optional [`ABLITERATION_EDIT_FILE`]
/// provenance sidecar found beside consolidated checkpoint shards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbliterationSidecar {
    /// Total tensor entries stored in the sidecar (`2 * blocks`).
    pub tensor_count: usize,
    /// Number of transformer blocks recorded in the sidecar.
    pub blocks: usize,
    /// Lowest block index covered (inclusive).
    pub min_block: usize,
    /// Highest block index covered (inclusive).
    pub max_block: usize,
    /// Residual stream dimension (`B.<block>` row count).
    pub dim: u64,
    /// Orthonormal basis rank (`B.<block>` column count and `s.<block>` length).
    pub rank: u64,
}

impl AbliterationSidecar {
    /// Verifies that the sidecar's residual dimension and covered block range
    /// fit `cfg`.
    ///
    /// # Errors
    ///
    /// [`CoreError::InvalidValue`] if `dim != cfg.dim` or `max_block >= cfg.blocks.len()`.
    pub fn validate_for_config(&self, cfg: &NemoChonkConfig) -> CoreResult<()> {
        if self.dim != u64::from(cfg.dim) || self.max_block >= cfg.blocks.len() {
            return Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!(
                    "sidecar geometry (dim={}, max_block={}) does not match checkpoint (dim={}, blocks={})",
                    self.dim,
                    self.max_block,
                    cfg.dim,
                    cfg.blocks.len()
                ),
            });
        }
        Ok(())
    }
}

/// Multi-shard safetensors directory reader.
pub struct ConsolidatedDir {
    pub(super) shards: Vec<Arc<Shard>>,
    pub(super) pool: Option<Arc<super::stream::Pool>>,
    index: HashMap<String, (usize, StDType, Vec<u64>, [u64; 2])>,
    abliteration_sidecar: Option<AbliterationSidecar>,
    sidecar_digest: Option<[u8; 32]>,
}

impl std::fmt::Debug for ConsolidatedDir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConsolidatedDir")
            .field("shards", &self.shards.len())
            .field("pool", &self.pool)
            .field("tensors", &self.index.len())
            .field("abliteration_sidecar", &self.abliteration_sidecar)
            .field("has_sidecar_digest", &self.sidecar_digest.is_some())
            .finish()
    }
}

/// Shape and packing descriptor for [`ConsolidatedDir::upload_stacked_experts`].
pub(crate) struct ExpertStackDesc<'a> {
    pub(crate) tag: MemTag,
    pub(crate) count: u64,
    pub(crate) stride: u64,
    pub(crate) dtype: StDType,
    pub(crate) shape: &'a [u64],
}

impl ConsolidatedDir {
    /// Opens a consolidated or HF-indexed safetensors checkpoint directory.
    ///
    /// # Errors
    ///
    /// [`CoreError::Io`] or [`CoreError::InvalidValue`] if shard indices or
    /// shard files are missing or malformed.
    pub fn open_model(dir: &Path) -> CoreResult<Self> {
        let consolidated_idx = dir.join("consolidated.safetensors.index.json");
        let hf_idx = dir.join("model.safetensors.index.json");
        let idx_path = if consolidated_idx.is_file() {
            Some(consolidated_idx)
        } else if hf_idx.is_file() {
            Some(hf_idx)
        } else {
            None
        };

        let shard_paths: Vec<PathBuf> = if let Some(index_path) = idx_path {
            #[derive(Deserialize)]
            struct IndexDoc {
                weight_map: HashMap<String, String>,
            }
            let raw = std::fs::read_to_string(&index_path)?;
            let doc: IndexDoc =
                serde_json::from_str(&raw).map_err(|err| CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    value: err.to_string(),
                })?;
            let mut unique: Vec<String> = doc.weight_map.into_values().collect();
            unique.sort();
            unique.dedup();
            if unique.is_empty() {
                return Err(CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    value: "weight_map is empty".to_owned(),
                });
            }
            if unique.iter().any(|name| name == ABLITERATION_EDIT_FILE) {
                return Err(CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    value: format!(
                        "{ABLITERATION_EDIT_FILE} is a provenance sidecar and must not appear in weight_map"
                    ),
                });
            }
            unique.into_iter().map(|name| dir.join(name)).collect()
        } else {
            let candidates = [
                dir.join("consolidated.safetensors"),
                dir.join("model.safetensors"),
            ];
            let found = candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
                CoreError::InvalidValue {
                    key: "model",
                    value: format!(
                        "no consolidated.safetensors.index.json, consolidated.safetensors, or model.safetensors in {}",
                        dir.display()
                    ),
                }
            })?;
            vec![found]
        };
        let mut opened = Self::open_files(&shard_paths)?;
        if let Some((meta, digest)) = inspect_abliteration_sidecar(dir)? {
            opened.abliteration_sidecar = Some(meta);
            opened.sidecar_digest = Some(digest);
        }
        Ok(opened)
    }

    fn open_files(paths: &[PathBuf]) -> CoreResult<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (shard_idx, path) in paths.iter().enumerate() {
            let (shard, raw_tensors): (Shard, Vec<(String, RawTensor)>) =
                Shard::open_untagged(path).map_err(|err| CoreError::InvalidValue {
                    key: "safetensors",
                    value: format!("{}: {err}", path.display()),
                })?;
            for (name, rt) in raw_tensors {
                let dtype = rt
                    .parsed_dtype(&name)
                    .map_err(|err| CoreError::InvalidValue {
                        key: "safetensors_dtype",
                        value: err.to_string(),
                    })?;
                index.insert(name, (shard_idx, dtype, rt.shape, rt.data_offsets));
            }
            shards.push(Arc::new(shard));
        }
        Ok(Self {
            shards,
            index,
            pool: None,
            abliteration_sidecar: None,
            sidecar_digest: None,
        })
    }

    /// Computes a deterministic fingerprint of this checkpoint directory from
    /// shard lengths, header metadata, key anchor tensor slices, and any baked
    /// abliteration sidecar so distinct checkpoints with identical shapes never
    /// collide in a shared KV cache directory.
    #[must_use]
    pub(crate) fn checkpoint_fingerprint(&self, cfg: &NemoChonkConfig) -> String {
        let mut h = Sha256::new();
        h.update(b"nemochonk-ckpt-fp-v1");
        h.update(cfg.dim.to_le_bytes());
        h.update(cfg.vocab_size.to_le_bytes());
        h.update(cfg.n_heads.to_le_bytes());
        h.update(cfg.n_kv_heads.to_le_bytes());
        h.update(cfg.head_dim.to_le_bytes());
        h.update(cfg.norm_eps.to_le_bytes());
        h.update((self.shards.len() as u64).to_le_bytes());
        for shard in &self.shards {
            h.update((shard.len() as u64).to_le_bytes());
            h.update(shard.payload_base().to_le_bytes());
            // Hash the shard's JSON header bytes (covers every tensor name, shape,
            // dtype, and offset in the shard without faulting weight payload pages).
            let hdr_end = usize::try_from(shard.payload_base())
                .unwrap_or(0)
                .min(shard.len());
            let shard_bytes: &[u8] = AsRef::<[u8]>::as_ref(&**shard);
            h.update(&shard_bytes[..hdr_end]);
        }
        // Hash small anchor weight slices (norm + final_norm + first/last block norms
        // + a tiny prefix of tok_embeddings) so checkpoints with identical layouts
        // but different weights (e.g. base vs baked abliteration or fine-tune) produce
        // distinct fingerprints with <1 MiB read.
        for anchor in [
            "norm.weight",
            "wide_residual_readout.read_logit",
            "tok_embeddings.weight",
            "layers.0.attention_norm.weight",
            "layers.14.attention.wo.weight",
        ] {
            if let Some(&(shard_idx, _, _, [start, end])) = self.index.get(anchor)
                && let Ok(bytes) = self.shards[shard_idx].payload(start, end)
            {
                let sample = bytes.len().min(4096);
                h.update(anchor.as_bytes());
                h.update((bytes.len() as u64).to_le_bytes());
                h.update(&bytes[..sample]);
                if bytes.len() > sample {
                    h.update(&bytes[bytes.len() - sample..]);
                }
            }
        }
        if let Some(digest) = &self.sidecar_digest {
            h.update(b"baked-ablat");
            h.update(digest);
        }
        let digest = h.finalize();
        let mut hex = String::with_capacity(32);
        for b in &digest[..16] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }

    /// Returns the validated [`AbliterationSidecar`] summary when
    /// [`ABLITERATION_EDIT_FILE`] is present in the checkpoint directory.
    #[must_use]
    pub const fn abliteration_sidecar(&self) -> Option<AbliterationSidecar> {
        self.abliteration_sidecar
    }

    /// Returns `true` if `name` is present in the opened shards.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Imports one validated tensor directly into a tagged device buffer, using
    /// zero-copy mmap borrowing where the backend supports it and multi-threaded
    /// pinned import staging on copy-based backends.
    pub(crate) fn upload(
        &self,
        backend: &Arc<dyn Backend>,
        tag: MemTag,
        name: &str,
        expected_dtype: StDType,
        expected_shape: &[u64],
    ) -> CoreResult<DeviceBuffer> {
        let (shard_idx, range, bytes) =
            self.tensor_checked(name, expected_dtype, expected_shape)?;
        if bytes.len() < 4 {
            let buf = alloc_tagged(backend, tag, 4)?;
            backend.copy_h2d(buf.view().slice(0, bytes.len() as u64)?, bytes)?;
            return Ok(buf);
        }
        let shard = Arc::clone(&self.shards[shard_idx]);
        let host: Arc<dyn shiso_core::HostBytes> = shard;
        let buf = import_tagged(backend, tag, host, range.clone())?;
        if backend.imports_copy() && range.len() >= (1 << 20) {
            self.shards[shard_idx].release_cached(range);
        }
        Ok(buf)
    }

    /// Optionally uploads and concatenates FP32 block-32 `qscale_weight` tensors
    /// for MXFP8 quantization. Returns `Ok(None)` when any requested scale tensor
    /// is absent from the checkpoint (falling back cleanly to dynamic scales).
    pub(crate) fn try_upload_stacked_qscale(
        &self,
        backend: &Arc<dyn Backend>,
        specs: &[(&str, [u64; 2])],
    ) -> CoreResult<Option<DeviceBuffer>> {
        for (name, _) in specs {
            if !self.contains(name) {
                return Ok(None);
            }
        }
        let mut total: usize = 0;
        let mut slices = Vec::with_capacity(specs.len());
        let mut ranges = Vec::with_capacity(specs.len());
        for (name, shape) in specs {
            let (shard_idx, range, bytes) = self.tensor_checked(name, StDType::F32, shape)?;
            total = total
                .checked_add(bytes.len())
                .ok_or_else(|| CoreError::InvalidValue {
                    key: "stacked_qscale",
                    value: "byte count overflow".to_owned(),
                })?;
            slices.push(bytes);
            ranges.push((shard_idx, range));
        }
        let mut stage = Vec::with_capacity(total);
        for bytes in slices {
            stage.extend_from_slice(bytes);
        }
        if backend.imports_copy() && total >= (1 << 20) {
            self.release_ranges(&ranges);
        }
        let buf = alloc_tagged(backend, MemTag::WeightsOther, (total as u64).max(4))?;
        backend.copy_h2d(buf.view().slice(0, total as u64)?, &stage)?;
        Ok(Some(buf))
    }

    /// Stacks several validated 2D BF16 projections row-wise into one contiguous
    /// device buffer (zero extra memory, enables single-launch fused GEMV while
    /// preserving zero-copy sub-matrix slices for prefill BLAS).
    pub(crate) fn upload_stacked_bf16(
        &self,
        backend: &Arc<dyn Backend>,
        stage: &mut Vec<u8>,
        tag: MemTag,
        specs: &[(&str, [u64; 2])],
    ) -> CoreResult<DeviceBuffer> {
        let mut total: usize = 0;
        let mut slices = Vec::with_capacity(specs.len());
        let mut ranges = Vec::with_capacity(specs.len());
        for (name, shape) in specs {
            let (shard_idx, range, bytes) = self.tensor_checked(name, StDType::Bf16, shape)?;
            total = total
                .checked_add(bytes.len())
                .ok_or_else(|| CoreError::InvalidValue {
                    key: "stacked_bf16",
                    value: "byte count overflow".to_owned(),
                })?;
            slices.push(bytes);
            ranges.push((shard_idx, range));
        }
        stage.clear();
        stage.reserve(total);
        for bytes in slices {
            stage.extend_from_slice(bytes);
        }
        if backend.imports_copy() && total >= (1 << 20) {
            self.release_ranges(&ranges);
        }
        upload_staged_tagged(backend, tag, stage, 0..total)
    }

    /// Packs `desc.count` per-expert tensors into a contiguous device buffer
    /// using one host staging buffer and one staged DMA transfer instead of
    /// `count` tiny synchronous transfers.
    pub(crate) fn upload_stacked_experts(
        &self,
        backend: &Arc<dyn Backend>,
        stage: &mut Vec<u8>,
        desc: &ExpertStackDesc<'_>,
        mut name_for: impl FnMut(u64) -> String,
    ) -> CoreResult<DeviceBuffer> {
        let total_u64 =
            desc.count
                .checked_mul(desc.stride)
                .ok_or_else(|| CoreError::InvalidValue {
                    key: "stacked_experts",
                    value: "byte count overflow".to_owned(),
                })?;
        let total = usize::try_from(total_u64).map_err(|_| CoreError::InvalidValue {
            key: "stacked_experts",
            value: "byte count exceeds usize".to_owned(),
        })?;
        let stride_usize = usize::try_from(desc.stride).map_err(|_| CoreError::InvalidValue {
            key: "stacked_experts",
            value: "stride exceeds usize".to_owned(),
        })?;
        stage.clear();
        stage.resize(total, 0);
        let count_usize = usize::try_from(desc.count).map_err(|_| CoreError::InvalidValue {
            key: "stacked_experts",
            value: "expert count exceeds usize".to_owned(),
        })?;
        let mut ranges = Vec::with_capacity(count_usize);
        for e in 0..desc.count {
            let name = name_for(e);
            let (shard_idx, range, bytes) = self.tensor_checked(&name, desc.dtype, desc.shape)?;
            let off = usize::try_from(e).map_err(|_| CoreError::InvalidValue {
                key: "expert_index",
                value: e.to_string(),
            })? * stride_usize;
            stage[off..off + stride_usize].copy_from_slice(bytes);
            ranges.push((shard_idx, range));
        }
        if backend.imports_copy() && total >= (1 << 20) {
            self.release_ranges(&ranges);
        }
        upload_staged_tagged(backend, desc.tag, stage, 0..total)
    }

    /// Releases coalesced consumed byte ranges from their owning shards' OS page
    /// cache so unified-memory hosts stay bounded without evicting unread tensors
    /// in other shards (e.g. MTP, vision, or later layers).
    pub(crate) fn release_ranges(&self, ranges: &[(usize, std::ops::Range<usize>)]) {
        // Coalesce adjacent/nearby ranges (within 64 KiB) to minimize madvise/fadvise syscalls.
        const COALESCE_GAP: usize = 64 << 10;
        if ranges.is_empty() {
            return;
        }
        let mut per_shard: Vec<Vec<(usize, usize)>> =
            (0..self.shards.len()).map(|_| Vec::new()).collect();
        for (shard_idx, r) in ranges {
            if let Some(list) = per_shard.get_mut(*shard_idx)
                && r.start < r.end
            {
                list.push((r.start, r.end));
            }
        }
        for (shard_idx, mut spans) in per_shard.into_iter().enumerate() {
            if spans.is_empty() {
                continue;
            }
            spans.sort_unstable_by_key(|&(s, _)| s);
            let mut cur_s = spans[0].0;
            let mut cur_e = spans[0].1;
            for &(s, e) in &spans[1..] {
                if s <= cur_e.saturating_add(COALESCE_GAP) {
                    cur_e = cur_e.max(e);
                } else {
                    self.shards[shard_idx].release_cached(cur_s..cur_e);
                    cur_s = s;
                    cur_e = e;
                }
            }
            self.shards[shard_idx].release_cached(cur_s..cur_e);
        }
    }

    /// Validates dtype and shape (accepting `[C, 1, K]` as equivalent to `[C, K]`
    /// when `squeeze_middle` is enabled) and returns `(shard_idx, file_range, bytes)`.
    pub(crate) fn tensor_checked(
        &self,
        name: &str,
        expected_dtype: StDType,
        expected_shape: &[u64],
    ) -> CoreResult<(usize, std::ops::Range<usize>, &[u8])> {
        let Some((shard_idx, dtype, shape, offsets)) = self.index.get(name) else {
            return Err(CoreError::InvalidValue {
                key: "missing_tensor",
                value: name.to_owned(),
            });
        };
        if *dtype != expected_dtype {
            return Err(CoreError::InvalidValue {
                key: "tensor_dtype",
                value: format!("{name}: expected {expected_dtype:?}, got {dtype:?}"),
            });
        }
        let shape_ok = shape.as_slice() == expected_shape
            || (expected_shape.len() == 2
                && shape.len() == 3
                && shape[0] == expected_shape[0]
                && shape[1] == 1
                && shape[2] == expected_shape[1]);
        if !shape_ok {
            return Err(CoreError::InvalidValue {
                key: "tensor_shape",
                value: format!("{name}: expected {expected_shape:?}, got {shape:?}"),
            });
        }
        let shard = &self.shards[*shard_idx];
        let range =
            shard
                .payload_range(offsets[0], offsets[1])
                .map_err(|err| CoreError::InvalidValue {
                    key: "tensor_payload",
                    value: format!("{name}: {err}"),
                })?;
        let bytes =
            shard
                .payload(offsets[0], offsets[1])
                .map_err(|err| CoreError::InvalidValue {
                    key: "tensor_payload",
                    value: format!("{name}: {err}"),
                })?;
        Ok((*shard_idx, range, bytes))
    }
}

/// Wide residual read/write gate parameters for one sublayer.
#[derive(Debug)]
pub struct WideConnWeights {
    /// `BF16 [num_streams]`
    pub read_logit: DeviceBuffer,
    /// `BF16 [num_streams]`
    pub write_logit: DeviceBuffer,
    /// `BF16 [num_streams]`
    pub retention_logit: DeviceBuffer,
}

/// Gated DeltaProduct mixer weights for one block.
#[derive(Debug)]
pub struct GdpWeights {
    pub(crate) decode_in: Option<ops::DecodeProjection>,
    /// Optional MXFP8 (`E4M3` + `UE8M0`) decode shadow for `[q, k, v, gate]` rows.
    pub(crate) mx8_in: Option<ops::Mxfp8Weight>,
    /// Optional MXFP8 (`E4M3` + `UE8M0`) decode shadow for `wo`.
    pub(crate) mx8_wo: Option<ops::Mxfp8Weight>,
    /// Stacked input projections `BF16 [q_dim + k_dim + v_dim + v_out + nh + nb, dim]`.
    pub w_in: DeviceBuffer,
    /// Byte offsets `(start, len)` for `[wq, wk, wv, wo_gate, w_decay, w_beta]` inside `w_in`.
    pub w_in_slices: [(u64, u64); 6],
    /// `BF16 [n_qk_heads * qk_head_dim, conv_k]`
    pub q_conv1d: DeviceBuffer,
    /// `BF16 [n_qk_heads * num_hh * qk_head_dim, conv_k]`
    pub k_conv1d: DeviceBuffer,
    /// `BF16 [n_v_heads * num_hh * v_head_dim, conv_k]`
    pub v_conv1d: DeviceBuffer,
    /// `BF16 [n_v_heads]`
    pub a_log: DeviceBuffer,
    /// `BF16 [n_v_heads]`
    pub dt_bias: DeviceBuffer,
    /// `BF16 [n_v_heads * v_head_dim]`
    pub o_norm: DeviceBuffer,
    /// `BF16 [dim, n_v_heads * v_head_dim]`
    pub wo: DeviceBuffer,
}

impl GdpWeights {
    /// Returns a zero-copy view of one stacked input projection (`0..6`: `q,k,v,gate,decay,beta`).
    ///
    /// # Errors
    ///
    /// Propagates slice bounds errors.
    pub fn in_slice(&self, idx: usize) -> CoreResult<DeviceView<'_>> {
        let (off, len) = self.w_in_slices[idx];
        self.w_in.slice(off, len)
    }
}

/// DSA FP8 lightning indexer weights for one Sparse MQA block.
#[derive(Debug)]
pub struct IndexerWeights {
    /// `BF16 [dim]`
    pub q_input_norm_w: DeviceBuffer,
    /// `BF16 [dim]`
    pub q_input_norm_b: DeviceBuffer,
    /// `BF16 [idx_n_heads * idx_head_dim, dim]`
    pub wq_b: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `wq_b`.
    pub(crate) mx8_wq_b: Option<ops::Mxfp8Weight>,
    /// `BF16 [idx_head_dim]`
    pub k_norm_w: DeviceBuffer,
    /// `BF16 [idx_head_dim]`
    pub k_norm_b: DeviceBuffer,
    /// `BF16 [idx_n_heads, dim]`
    pub weights_proj: DeviceBuffer,
}

/// Sparse MQA + DSA mixer weights for one block.
#[derive(Debug)]
pub struct SparseMqaWeights {
    /// Stacked input projections `BF16 [q_dim + kv_dim + kv_dim + idx_d, dim]`.
    pub w_in: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `[wq, wk, wv]` rows (`idx_wk` stays BF16).
    pub(crate) mx8_in: Option<ops::Mxfp8Weight>,
    /// Byte offsets `(start, len)` for `[wq, wk, wv, idx_wk]` inside `w_in`.
    pub w_in_slices: [(u64, u64); 4],
    /// `BF16 [dim, n_heads * head_dim]`
    pub wo: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `wo`.
    pub(crate) mx8_wo: Option<ops::Mxfp8Weight>,
    /// Indexer weights (present when `block.has_indexer`).
    pub indexer: IndexerWeights,
}

impl SparseMqaWeights {
    /// Returns a zero-copy view of one stacked input projection (`0..4`: `wq,wk,wv,idx_wk`).
    ///
    /// # Errors
    ///
    /// Propagates slice bounds errors.
    pub fn in_slice(&self, idx: usize) -> CoreResult<DeviceView<'_>> {
        let (off, len) = self.w_in_slices[idx];
        self.w_in.slice(off, len)
    }
}

/// Token mixer weights for one folded block.
#[derive(Debug)]
pub enum MixerWeights {
    /// Gated DeltaProduct block.
    Gdp(Box<GdpWeights>),
    /// Sparse MQA + DSA block.
    SparseMqa(Box<SparseMqaWeights>),
}

/// Dense clamped-ReLU² FFN weights.
#[derive(Debug)]
pub struct DenseFfnWeights {
    /// `BF16 [hidden_dim, dim]`
    pub w1: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `w1`.
    pub(crate) mx8_w1: Option<ops::Mxfp8Weight>,
    /// `BF16 [dim, hidden_dim]`
    pub w2: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `w2`.
    pub(crate) mx8_w2: Option<ops::Mxfp8Weight>,
}

/// Pre-mixer shortcut latent MXFP4 MoE + shared expert weights.
#[derive(Debug)]
pub struct MoeFfnWeights {
    /// Pre-mixer shortcut stream read logits (`BF16 [num_streams]`).
    pub shortcut_read_logit: DeviceBuffer,
    /// Pre-mixer shortcut RMSNorm (`BF16 [dim]`).
    pub shortcut_pre_norm: DeviceBuffer,
    /// Stacked `[gate | down_proj]` (`BF16 [num_experts + latent_dim, dim]`).
    pub w_gate_down: DeviceBuffer,
    /// Byte offsets `(start, len)` for `[gate, down_proj]` inside `w_gate_down`.
    pub w_gate_down_slices: [(u64, u64); 2],
    /// Optional lossless 12-bit BF16 SoA `gate` (`[num_experts, dim]`).
    pub(crate) p12_gate: Option<ops::Bf16P12Weight>,
    /// Optional lossless 12-bit BF16 SoA `down_proj` (`[latent_dim, dim]`).
    pub(crate) p12_down: Option<ops::Bf16P12Weight>,
    /// Score-space router load-balancing bias (`F32 [num_experts]`).
    pub router_biases: DeviceBuffer,
    /// Latent RMSNorm (`BF16 [latent_dim]`).
    pub routed_expert_norm: DeviceBuffer,
    /// Latent up projection (`BF16 [dim, latent_dim]`).
    pub up_proj: DeviceBuffer,
    /// Optional lossless 12-bit BF16 SoA `up_proj` (`[dim, latent_dim]`).
    pub(crate) p12_up: Option<ops::Bf16P12Weight>,
    /// Shared expert W1 (`BF16 [expert_hidden_dim, dim]`).
    pub shared_w1: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `shared_w1`.
    pub(crate) mx8_shared_w1: Option<ops::Mxfp8Weight>,
    /// Shared expert W2 (`BF16 [dim, expert_hidden_dim]`).
    pub shared_w2: DeviceBuffer,
    /// Optional MXFP8 decode shadow for `shared_w2`.
    pub(crate) mx8_shared_w2: Option<ops::Mxfp8Weight>,
    pub(super) bank: super::stream::Bank,
}

impl MoeFfnWeights {
    /// Returns a zero-copy view of `gate` (`0`) or `down_proj` (`1`).
    ///
    /// # Errors
    ///
    /// Propagates slice bounds errors.
    pub fn gate_down_slice(&self, idx: usize) -> CoreResult<DeviceView<'_>> {
        let (off, len) = self.w_gate_down_slices[idx];
        self.w_gate_down.slice(off, len)
    }
}

/// Feed-forward weights for one folded block.
#[derive(Debug)]
pub enum FfnWeights {
    /// No FFN sublayer.
    None,
    /// Dense FFN sublayer.
    Dense {
        /// Wide residual connection for the FFN sublayer.
        conn: WideConnWeights,
        /// FFN RMSNorm (`BF16 [dim]`).
        norm: DeviceBuffer,
        /// Dense projections.
        weights: Box<DenseFfnWeights>,
    },
    /// Shortcut latent MXFP4 MoE sublayer.
    Moe {
        /// Wide residual connection for the FFN sublayer.
        conn: WideConnWeights,
        /// FFN RMSNorm (`BF16 [dim]`).
        norm: DeviceBuffer,
        /// MoE + shared expert projections.
        weights: Box<MoeFfnWeights>,
    },
}

/// All device-resident weights for one folded block.
#[derive(Debug)]
pub struct BlockWeights {
    /// Wide residual connection for the mixer sublayer.
    pub attn_conn: WideConnWeights,
    /// Mixer RMSNorm (`BF16 [dim]`).
    pub attn_norm: DeviceBuffer,
    /// Mixer projections.
    pub mixer: MixerWeights,
    /// Optional FFN projections.
    pub ffn: FfnWeights,
}

/// Compact GPU shadows of `lm_head` built once at load time for exact 2-stage
/// Cauchy-Schwarz target greedy argmax (`q4`/`s4`/`err_norm`) and fast 1-bit
/// speculative draft screening (`q2`/`s2`).
#[derive(Debug)]
pub struct LmHeadShadows {
    /// 4-bit symmetric per-64-block shadow (`U8 [vocab, dim / 2]`).
    pub q4: DeviceBuffer,
    /// 4-bit FP16 block scales (`U16 [vocab, dim / 64]`).
    pub s4: DeviceBuffer,
    /// Exact per-row Cauchy-Schwarz L2 residual error norms (`F32 [vocab]`).
    pub err_norm: DeviceBuffer,
    /// 1-bit draft screening shadow (`U8 [vocab, dim / 8]`).
    pub q2: DeviceBuffer,
    /// FP16 draft row scales (`U16 [vocab]`).
    pub s2: DeviceBuffer,
}

/// Rank-256 PCA fast MTP draft LM head (`V_r [rank, dim]` BF16, strided-tile
/// `U_r_fp8 [vocab, rank]` E4M3, and `U_r_scale [vocab]` FP32).
#[derive(Debug)]
pub(crate) struct PcaDraftHead {
    pub(crate) vocab_size: u32,
    pub(crate) rank: u32,
    pub(crate) num_tiles: u32,
    pub(crate) strided_tiles: bool,
    pub(crate) v_r: DeviceBuffer,
    pub(crate) u_r_fp8: DeviceBuffer,
    pub(crate) u_r_scale: DeviceBuffer,
}

impl PcaDraftHead {
    /// Shortlist candidate count (`num_tiles * 8`, `2048` for `vocab = 262144`).
    #[must_use]
    pub(crate) const fn k_short(&self) -> u32 {
        self.num_tiles * 8
    }

    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "SVD geometry dimensions fit cleanly in usize/u32 and f32/f64"
    )]
    /// Builds a vocab-mean-centered rank-256 PCA draft head on GPU from `lm_head` BF16 weights
    /// (`~1.3s` on Blackwell, `~66.5 MiB` VRAM). Returns `None` when disabled or when the backend
    /// lacks the required BLAS / PCA packing kernels.
    pub(crate) fn build_on_gpu(
        backend: &Arc<dyn Backend>,
        lm_head_bf16: DeviceView<'_>,
        vocab: u32,
        dim: u32,
    ) -> CoreResult<Option<Self>> {
        const RANK: usize = 256;
        const OVERSAMPLE: usize = 16;
        const K: usize = RANK + OVERSAMPLE;
        const CHUNK_ROWS: u32 = 32_768;

        if std::env::var("SHISO_NC_DISABLE_PCA").is_ok_and(|v| v == "1") {
            return Ok(None);
        }
        let Some(blas) = backend.as_blas() else {
            return Ok(None);
        };

        if vocab < 4096 || dim < 512 || !dim.is_multiple_of(32) || (dim as usize) < K {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let d = dim as usize;
        let v_usize = vocab as usize;
        let chunk = CHUNK_ROWS.min(vocab);
        let tag = MemTag::WeightsHead;

        let f32_to_bf16_u16 = |x: f32| -> u16 {
            let u = x.to_bits();
            if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
                return ((u >> 16) | 0x0040) as u16;
            }
            let lsb = (u >> 16) & 1;
            (u.wrapping_add(0x7FFF + lsb) >> 16) as u16
        };

        // Deterministic Box-Muller Gaussian Omega [K, D]
        let mut q_host = vec![0.0f32; K * d];
        let mut rng_state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u64 = || -> u64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for pair in q_host.chunks_mut(2) {
            let u1 = (((next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
            let u2 = (((next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            pair[0] = (r * theta.cos()) as f32;
            if pair.len() > 1 {
                pair[1] = (r * theta.sin()) as f32;
            }
        }

        let mgs_orthonormalize = |rows: &mut [f32], nrows: usize, ncols: usize| {
            for i in 0..nrows {
                for _pass in 0..2 {
                    for j in 0..i {
                        let mut dot = 0.0f64;
                        let rj = j * ncols;
                        let ri = i * ncols;
                        for c in 0..ncols {
                            dot += f64::from(rows[ri + c]) * f64::from(rows[rj + c]);
                        }
                        let dot_f = dot as f32;
                        for c in 0..ncols {
                            rows[ri + c] -= dot_f * rows[rj + c];
                        }
                    }
                }
                let ri = i * ncols;
                let mut norm2 = 0.0f64;
                for c in 0..ncols {
                    let val = f64::from(rows[ri + c]);
                    norm2 += val * val;
                }
                let inv = if norm2 > 1e-30 {
                    (1.0 / norm2.sqrt()) as f32
                } else {
                    0.0
                };
                for c in 0..ncols {
                    rows[ri + c] *= inv;
                }
            }
        };

        mgs_orthonormalize(&mut q_host, K, d);

        // Temporary GPU staging buffers (dropped on return)
        let q_bf16 = alloc_tagged(backend, MemTag::Activations, (K * d * 2) as u64)?;
        let y_f32 = alloc_tagged(
            backend,
            MemTag::Activations,
            u64::from(chunk) * (K as u64) * 4,
        )?;
        let b_f32 = alloc_tagged(backend, MemTag::Activations, (K * d * 4) as u64)?;
        let b_bf16 = alloc_tagged(backend, MemTag::Activations, (K * d * 2) as u64)?;
        let g_f32 = alloc_tagged(backend, MemTag::Activations, (K * K * 4) as u64)?;
        let gram_f32 = alloc_tagged(backend, MemTag::Activations, (d * d * 4) as u64)?;
        let gram_bf16 = alloc_tagged(backend, MemTag::Activations, (d * d * 2) as u64)?;
        let mu_dev = alloc_tagged(backend, MemTag::Activations, (d * 4) as u64)?;
        let mu_proj_dev = alloc_tagged(backend, MemTag::Activations, (RANK * 4) as u64)?;

        // 1. Exact vocab column mean `mu [D]` and raw Gram `W^T W [D, D]` in a single pass over `lm_head`.
        ops::bf16_col_mean(backend.as_ref(), vocab, dim, lm_head_bf16, mu_dev.view())?;
        let mut r0 = 0u32;
        while r0 < vocab {
            let nr = chunk.min(vocab - r0);
            let w_chunk = lm_head_bf16.slice(
                u64::from(r0) * u64::from(dim) * 2,
                u64::from(nr) * u64::from(dim) * 2,
            )?;
            blas.gemm(&GemmDesc {
                op_a: GemmOp::AsStored,
                op_b: GemmOp::Transposed,
                m: dim,
                n: dim,
                k: nr,
                lda: dim,
                ldb: dim,
                ldc: dim,
                a: w_chunk,
                b: w_chunk,
                c: gram_f32.view(),
                alpha: 1.0,
                beta: if r0 == 0 { 0.0 } else { 1.0 },
                dtype: GemmDType::BF16,
                reduction: GemmReduction::Fastest,
            })?;
            r0 += nr;
        }
        let mut mu_host = vec![0.0f32; d];
        let mut gram_host = vec![0.0f32; d * d];
        backend.copy_d2h(mu_dev.view(), bytemuck::cast_slice_mut(&mut mu_host))?;
        backend.copy_d2h(gram_f32.view(), bytemuck::cast_slice_mut(&mut gram_host))?;

        // 2. Centered Gram `G_c = W^T W - V * mu * mu^T` (exact under softmax, cancels vocab mean shift).
        let v_f64 = f64::from(vocab);
        let mut centered_bf16 = vec![0u16; d * d];
        for i in 0..d {
            let mui = f64::from(mu_host[i]);
            for j in 0..d {
                let raw = 0.5 * (f64::from(gram_host[i * d + j]) + f64::from(gram_host[j * d + i]));
                let centered = raw - v_f64 * mui * f64::from(mu_host[j]);
                centered_bf16[i * d + j] = f32_to_bf16_u16(centered as f32);
            }
        }
        backend.copy_h2d(gram_bf16.view(), bytemuck::cast_slice(&centered_bf16))?;

        let mut q_u16 = vec![0u16; K * d];
        let upload_q =
            |host_f32: &[f32], buf_u16: &mut [u16], dst: &DeviceBuffer| -> CoreResult<()> {
                for (dst_u, &v) in buf_u16.iter_mut().zip(host_f32) {
                    *dst_u = f32_to_bf16_u16(v);
                }
                backend.copy_h2d(dst.view(), bytemuck::cast_slice(buf_u16))
            };

        // 3. 6 GPU power iterations on the compact `[D, D]` centered Gram (`~2 ms` total!).
        for _iter in 0..6 {
            upload_q(&q_host, &mut q_u16, &q_bf16)?;
            blas.gemm(&GemmDesc {
                op_a: GemmOp::AsStored,
                op_b: GemmOp::AsStored,
                m: dim,
                n: K as u32,
                k: dim,
                lda: dim,
                ldb: dim,
                ldc: dim,
                a: gram_bf16.view(),
                b: q_bf16.view(),
                c: b_f32.view(),
                alpha: 1.0,
                beta: 0.0,
                dtype: GemmDType::BF16,
                reduction: GemmReduction::Fastest,
            })?;
            backend.copy_d2h(b_f32.view(), bytemuck::cast_slice_mut(&mut q_host))?;
            mgs_orthonormalize(&mut q_host, K, d);
        }

        // 4. Projected small Gram `S[K, K] = Q @ G_c @ Q^T` on GPU (`0.5 ms`).
        upload_q(&q_host, &mut q_u16, &q_bf16)?;
        blas.gemm(&GemmDesc {
            op_a: GemmOp::AsStored,
            op_b: GemmOp::AsStored,
            m: dim,
            n: K as u32,
            k: dim,
            lda: dim,
            ldb: dim,
            ldc: dim,
            a: gram_bf16.view(),
            b: q_bf16.view(),
            c: b_f32.view(),
            alpha: 1.0,
            beta: 0.0,
            dtype: GemmDType::BF16,
            reduction: GemmReduction::Fastest,
        })?;
        ops::f32_to_bf16(
            backend.as_ref(),
            (K * d) as u32,
            b_f32.view(),
            b_bf16.view(),
        )?;
        blas.gemm(&GemmDesc {
            op_a: GemmOp::Transposed,
            op_b: GemmOp::AsStored,
            m: K as u32,
            n: K as u32,
            k: dim,
            lda: dim,
            ldb: dim,
            ldc: K as u32,
            a: q_bf16.view(),
            b: b_bf16.view(),
            c: g_f32.view(),
            alpha: 1.0,
            beta: 0.0,
            dtype: GemmDType::BF16,
            reduction: GemmReduction::Fastest,
        })?;
        let mut g_host_f32 = vec![0.0f32; K * K];
        backend.copy_d2h(g_f32.view(), bytemuck::cast_slice_mut(&mut g_host_f32))?;

        // Symmetrize G in f64 and run cyclic Jacobi eigendecomposition (K = 272 -> ~25 ms)
        let mut a = vec![0.0f64; K * K];
        for i in 0..K {
            for j in 0..K {
                a[i * K + j] =
                    0.5 * (f64::from(g_host_f32[i * K + j]) + f64::from(g_host_f32[j * K + i]));
            }
        }
        let mut eigvecs = vec![0.0f64; K * K];
        for i in 0..K {
            eigvecs[i * K + i] = 1.0;
        }
        for _sweep in 0..12 {
            let mut max_off = 0.0f64;
            for p in 0..K {
                for q in (p + 1)..K {
                    let apq = a[p * K + q];
                    let abs_apq = apq.abs();
                    if abs_apq > max_off {
                        max_off = abs_apq;
                    }
                    if abs_apq < 1e-13 {
                        continue;
                    }
                    let app = a[p * K + p];
                    let aqq = a[q * K + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let tan_theta = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let cos_theta = 1.0 / (1.0 + tan_theta * tan_theta).sqrt();
                    let sin_theta = tan_theta * cos_theta;
                    a[p * K + p] = app - tan_theta * apq;
                    a[q * K + q] = aqq + tan_theta * apq;
                    a[p * K + q] = 0.0;
                    a[q * K + p] = 0.0;
                    for r in 0..K {
                        if r != p && r != q {
                            let arp = a[r * K + p];
                            let arq = a[r * K + q];
                            let nrp = cos_theta * arp - sin_theta * arq;
                            let nrq = sin_theta * arp + cos_theta * arq;
                            a[r * K + p] = nrp;
                            a[p * K + r] = nrp;
                            a[r * K + q] = nrq;
                            a[q * K + r] = nrq;
                        }
                    }
                    for r in 0..K {
                        let vrp = eigvecs[r * K + p];
                        let vrq = eigvecs[r * K + q];
                        eigvecs[r * K + p] = cos_theta * vrp - sin_theta * vrq;
                        eigvecs[r * K + q] = sin_theta * vrp + cos_theta * vrq;
                    }
                }
            }
            if max_off < 1e-11 {
                break;
            }
        }

        let mut order: Vec<usize> = (0..K).collect();
        order.sort_by(|&i, &j| {
            a[j * K + j]
                .partial_cmp(&a[i * K + i])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // V_r[RANK, D] = E_top[RANK, K] @ Q[K, D] and projected mean `mu_proj[RANK] = mu @ V_r^T`
        let mut vr_u16 = vec![0u16; RANK * d];
        let mut mu_proj = vec![0.0f32; RANK];
        for (row_out, &eig_col) in order.iter().take(RANK).enumerate() {
            let mut acc = vec![0.0f64; d];
            for k_i in 0..K {
                let coeff = eigvecs[k_i * K + eig_col];
                let q_row = &q_host[k_i * d..(k_i + 1) * d];
                for c in 0..d {
                    acc[c] += coeff * f64::from(q_row[c]);
                }
            }
            let dst = &mut vr_u16[row_out * d..(row_out + 1) * d];
            let mut mdot = 0.0f64;
            for c in 0..d {
                let bf = f32_to_bf16_u16(acc[c] as f32);
                dst[c] = bf;
                let rounded_f32 = f32::from_bits(u32::from(bf) << 16);
                mdot += f64::from(mu_host[c]) * f64::from(rounded_f32);
            }
            mu_proj[row_out] = mdot as f32;
        }

        let v_r = alloc_tagged(backend, tag, (RANK * d * 2) as u64)?;
        backend.copy_h2d(v_r.view(), bytemuck::cast_slice(&vr_u16))?;
        backend.copy_h2d(mu_proj_dev.view(), bytemuck::cast_slice(&mu_proj))?;

        let strided_tiles = vocab.is_multiple_of(1024);
        let num_tiles = vocab.div_ceil(1024);
        let u_r_fp8 = alloc_tagged(backend, tag, (v_usize * RANK) as u64)?;
        let u_r_scale = alloc_tagged(backend, tag, (v_usize * 4) as u64)?;

        // Project U_r[V, RANK] = W[V, D] @ V_r[RANK, D]^T in chunks and pack strided-tile FP8 on GPU!
        let mut r0 = 0u32;
        while r0 < vocab {
            let nr = chunk.min(vocab - r0);
            let w_chunk = lm_head_bf16.slice(
                u64::from(r0) * u64::from(dim) * 2,
                u64::from(nr) * u64::from(dim) * 2,
            )?;
            let u_chunk = y_f32.slice(0, u64::from(nr) * (RANK as u64) * 4)?;
            blas.gemm(&GemmDesc {
                op_a: GemmOp::Transposed,
                op_b: GemmOp::AsStored,
                m: RANK as u32,
                n: nr,
                k: dim,
                lda: dim,
                ldb: dim,
                ldc: RANK as u32,
                a: v_r.view(),
                b: w_chunk,
                c: u_chunk,
                alpha: 1.0,
                beta: 0.0,
                dtype: GemmDType::BF16,
                reduction: GemmReduction::Fastest,
            })?;
            ops::pca_pack_u_fp8(
                backend.as_ref(),
                ops::PcaPackUArgs {
                    row0: r0,
                    nr,
                    rank: RANK as u32,
                    num_tiles,
                    strided_tiles: u32::from(strided_tiles),
                },
                u_chunk,
                mu_proj_dev.view(),
                u_r_fp8.view(),
                u_r_scale.view(),
            )?;
            r0 += nr;
        }
        backend.sync()?;

        let mib = (v_r.len() + u_r_fp8.len() + u_r_scale.len()) as f64 / (1024.0 * 1024.0);
        tracing::info!(
            rank = RANK,
            vocab,
            dim,
            num_tiles,
            strided_tiles,
            mib = format_args!("{mib:.2}"),
            build_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "built PCA-256 fast MTP draft LM head on GPU"
        );
        Ok(Some(Self {
            vocab_size: vocab,
            rank: RANK as u32,
            num_tiles,
            strided_tiles,
            v_r,
            u_r_fp8,
            u_r_scale,
        }))
    }
}

/// All device-resident weights for the NemoChonk text trunk.
#[derive(Debug)]
pub struct NemoChonkWeights {
    /// Optional lossless 12-bit LM head shadow for sampled verify passes.
    pub(crate) decode_head: Option<ops::DecodeProjection>,
    /// Optional MXFP8 LM head shadow for decode and sampled verify passes.
    pub(crate) mx8_head: Option<ops::Mxfp8Weight>,
    /// Token embedding table (`BF16 [vocab_size, dim]`).
    pub tok_embeddings: DeviceBuffer,
    /// Folded transformer blocks (`0..cfg.blocks.len()`).
    pub blocks: Vec<BlockWeights>,
    /// Final wide-residual readout logits (`BF16 [num_streams]`).
    pub final_read_logit: DeviceBuffer,
    /// Final RMSNorm weight (`BF16 [dim]`).
    pub final_norm: DeviceBuffer,
    /// LM head projection (`BF16 [vocab_size, dim]`), or `None` when tied.
    pub output: Option<DeviceBuffer>,
    /// Optional 4-bit / 1-bit LM head screening shadows packed on device at load.
    pub lm_shadows: Option<LmHeadShadows>,
    /// Optional rank-256 PCA fast MTP draft LM head built on GPU at load.
    pub(crate) pca_draft_head: Option<PcaDraftHead>,
}

impl NemoChonkWeights {
    pub(crate) fn pack_decode_with_dir(
        &mut self,
        backend: &Arc<dyn Backend>,
        dir: &ConsolidatedDir,
        cfg: &NemoChonkConfig,
        packing: ops::DecodePacking,
    ) -> CoreResult<()> {
        use ops::{DecodePacking, DecodeProjection, Mxfp8Weight};
        if packing == DecodePacking::Original {
            return Ok(());
        }
        if packing == DecodePacking::Mxfp8 {
            let caps = FastCaps::probe(backend.as_ref());
            if !caps.mxfp8_linear || !cfg.dim.is_multiple_of(32) {
                return Ok(());
            }
            // Full-trunk MXFP8 shadows are ~4.0 GiB total. Require comfortable headroom
            // for vision, KV pool, and scratch allocations.
            let est_bytes = 4_600_000_000u64;
            if backend
                .memory_info()
                .is_none_or(|m| m.free < est_bytes + (8 << 30))
            {
                return Ok(());
            }
            let d = cfg.dim;
            let d64 = u64::from(d);
            let blocks_k = d64 / 32;
            let mut quant_count = 0u32;
            let mut ckpt_scale_count = 0u32;
            for (spec, blk) in cfg.blocks.iter().zip(&mut self.blocks) {
                let mp = format!("layers.{}", spec.mixer_sublayer);
                match &mut blk.mixer {
                    MixerWeights::Gdp(g) => {
                        let gdp = &cfg.gdp;
                        let q_dim = gdp.n_qk_heads * gdp.qk_head_dim;
                        let k_dim = gdp.n_qk_heads * gdp.num_householder * gdp.qk_head_dim;
                        let v_dim = gdp.n_v_heads * gdp.num_householder * gdp.v_head_dim;
                        let v_out = gdp.n_v_heads * gdp.v_head_dim;
                        let mx_rows = q_dim + k_dim + v_dim + v_out;
                        let w_slice = g.w_in.slice(0, u64::from(mx_rows) * d64 * 2)?;
                        g.mx8_in = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsRecurrent,
                            w_slice,
                            None,
                            d,
                            mx_rows,
                        )?);
                        g.mx8_wo = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsRecurrent,
                            g.wo.view(),
                            None,
                            v_out,
                            d,
                        )?);
                        quant_count += 2;
                    }
                    MixerWeights::SparseMqa(mqa) => {
                        let dsa = cfg.dsa.as_ref().expect("SparseMqa block has dsa config");
                        let q_dim = cfg.n_heads * cfg.head_dim;
                        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
                        let mx_rows = q_dim + 2 * kv_dim;
                        let q_in_names = [
                            format!("{mp}.attention.wq.qscale_weight"),
                            format!("{mp}.attention.wk.qscale_weight"),
                            format!("{mp}.attention.wv.qscale_weight"),
                        ];
                        let qs_in = dir.try_upload_stacked_qscale(
                            backend,
                            &[
                                (&q_in_names[0], [u64::from(q_dim), blocks_k]),
                                (&q_in_names[1], [u64::from(kv_dim), blocks_k]),
                                (&q_in_names[2], [u64::from(kv_dim), blocks_k]),
                            ],
                        )?;
                        if qs_in.is_some() {
                            ckpt_scale_count += 1;
                        }
                        let w_slice = mqa.w_in.slice(0, u64::from(mx_rows) * d64 * 2)?;
                        mqa.mx8_in = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsAttention,
                            w_slice,
                            qs_in.as_ref().map(DeviceBuffer::view),
                            d,
                            mx_rows,
                        )?);

                        let wo_qs_name = format!("{mp}.attention.wo.qscale_weight");
                        let qs_wo = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&wo_qs_name, [d64, u64::from(q_dim) / 32])],
                        )?;
                        if qs_wo.is_some() {
                            ckpt_scale_count += 1;
                        }
                        mqa.mx8_wo = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsAttention,
                            mqa.wo.view(),
                            qs_wo.as_ref().map(DeviceBuffer::view),
                            q_dim,
                            d,
                        )?);

                        let wqb_rows = dsa.n_heads * dsa.head_dim;
                        let wqb_qs_name = format!("{mp}.attention.indexer.wq_b.qscale_weight");
                        let qs_wqb = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&wqb_qs_name, [u64::from(wqb_rows), blocks_k])],
                        )?;
                        if qs_wqb.is_some() {
                            ckpt_scale_count += 1;
                        }
                        mqa.indexer.mx8_wq_b = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsAttention,
                            mqa.indexer.wq_b.view(),
                            qs_wqb.as_ref().map(DeviceBuffer::view),
                            d,
                            wqb_rows,
                        )?);
                        quant_count += 3;
                    }
                }
                match &mut blk.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense { weights: fw, .. } => {
                        let ffn_sub = spec.ffn_sublayer.unwrap_or(spec.mixer_sublayer);
                        let fp = format!("layers.{ffn_sub}");
                        let h = cfg.hidden_dim;
                        let w1_qs_name = format!("{fp}.ffn.ffn.w1.qscale_weight");
                        let qs_w1 = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&w1_qs_name, [u64::from(h), blocks_k])],
                        )?;
                        if qs_w1.is_some() {
                            ckpt_scale_count += 1;
                        }
                        fw.mx8_w1 = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsOther,
                            fw.w1.view(),
                            qs_w1.as_ref().map(DeviceBuffer::view),
                            d,
                            h,
                        )?);

                        let w2_qs_name = format!("{fp}.ffn.ffn.w2.qscale_weight");
                        let qs_w2 = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&w2_qs_name, [d64, u64::from(h) / 32])],
                        )?;
                        if qs_w2.is_some() {
                            ckpt_scale_count += 1;
                        }
                        fw.mx8_w2 = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsOther,
                            fw.w2.view(),
                            qs_w2.as_ref().map(DeviceBuffer::view),
                            h,
                            d,
                        )?);
                        quant_count += 2;
                    }
                    FfnWeights::Moe { weights: mw, .. } => {
                        let moe = cfg.moe.as_ref().expect("MoE block has moe config");
                        let eh = moe.expert_hidden_dim;
                        let fp = if dir.contains(&format!("{mp}.shared_experts.w1.qscale_weight")) {
                            mp.clone()
                        } else if let Some(ffn_sub) = spec.ffn_sublayer {
                            format!("layers.{ffn_sub}")
                        } else {
                            mp.clone()
                        };
                        let sw1_qs_name = format!("{fp}.shared_experts.w1.qscale_weight");
                        let qs_sw1 = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&sw1_qs_name, [u64::from(eh), blocks_k])],
                        )?;
                        if qs_sw1.is_some() {
                            ckpt_scale_count += 1;
                        }
                        mw.mx8_shared_w1 = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsExperts,
                            mw.shared_w1.view(),
                            qs_sw1.as_ref().map(DeviceBuffer::view),
                            d,
                            eh,
                        )?);

                        let sw2_qs_name = format!("{fp}.shared_experts.w2.qscale_weight");
                        let qs_sw2 = dir.try_upload_stacked_qscale(
                            backend,
                            &[(&sw2_qs_name, [d64, u64::from(eh) / 32])],
                        )?;
                        if qs_sw2.is_some() {
                            ckpt_scale_count += 1;
                        }
                        mw.mx8_shared_w2 = Some(Mxfp8Weight::quantize(
                            backend,
                            MemTag::WeightsExperts,
                            mw.shared_w2.view(),
                            qs_sw2.as_ref().map(DeviceBuffer::view),
                            eh,
                            d,
                        )?);
                        quant_count += 2;
                        let ld = moe.expert_latent_dim;
                        if ops::bf16_p12_pack_enabled()
                            && d == 3072
                            && ld == 768
                            && moe.num_experts.is_multiple_of(32)
                            && backend
                                .max_block_threads(shiso_core::KernelRef::new(
                                    ops::MODULE,
                                    "kernel_nemochonk_build_bf16_p12",
                                ))
                                .is_some()
                        {
                            mw.p12_gate = Some(ops::Bf16P12Weight::pack(
                                backend,
                                MemTag::WeightsExperts,
                                mw.gate_down_slice(0)?,
                                d,
                                moe.num_experts,
                            )?);
                            mw.p12_down = Some(ops::Bf16P12Weight::pack(
                                backend,
                                MemTag::WeightsExperts,
                                mw.gate_down_slice(1)?,
                                d,
                                ld,
                            )?);
                            mw.p12_up = Some(ops::Bf16P12Weight::pack(
                                backend,
                                MemTag::WeightsExperts,
                                mw.up_proj.view(),
                                ld,
                                d,
                            )?);
                        }
                    }
                }
            }
            self.mx8_head = Some(Mxfp8Weight::quantize(
                backend,
                MemTag::WeightsHead,
                self.lm_head(),
                None,
                d,
                cfg.vocab_size,
            )?);
            quant_count += 1;
            backend.sync()?;
            tracing::info!(
                matrices = quant_count,
                ckpt_qscales = ckpt_scale_count,
                "quantized full dense trunk and target LM head to MXFP8 for decode"
            );
            return Ok(());
        }
        let dim = cfg.dim;
        let int8 = packing == DecodePacking::Int8;
        let has = |name| {
            backend
                .max_block_threads(shiso_core::KernelRef::new(ops::MODULE, name))
                .is_some()
        };
        if !dim.is_multiple_of(256)
            || !has("kernel_nemochonk_pack12")
            || !has("kernel_nemochonk_linear_p12")
            || !has("kernel_nemochonk_linear_p12_b16")
            || (int8
                && (!has("kernel_nemochonk_pack8")
                    || !has("kernel_nemochonk_linear_i8")
                    || !has("kernel_nemochonk_linear_i8_b16")))
        {
            return if int8 {
                Err(CoreError::Unsupported {
                    what: "INT8 decode projections",
                    backend: "nemochonk",
                })
            } else {
                Ok(())
            };
        }
        let bytes = self
            .blocks
            .iter()
            .filter_map(|b| match &b.mixer {
                MixerWeights::Gdp(g) => Some(g.w_in.len()),
                MixerWeights::SparseMqa(_) => None,
            })
            .sum::<u64>()
            + self.lm_head().len();
        // Keep the original matrices for prefill. Optional shadows must leave
        // room for vision, KV growth, and long-prompt scratch allocations.
        if !int8
            && backend
                .memory_info()
                .is_none_or(|m| m.free < bytes + (16 << 30))
        {
            return Ok(());
        }
        for block in &mut self.blocks {
            if let MixerWeights::Gdp(g) = &mut block.mixer {
                g.decode_in = Some(DecodeProjection::pack(
                    backend,
                    MemTag::WeightsRecurrent,
                    g.w_in.view(),
                    dim,
                    int8,
                )?);
            }
        }
        self.decode_head = Some(DecodeProjection::pack(
            backend,
            MemTag::WeightsHead,
            self.lm_head(),
            dim,
            false,
        )?);
        tracing::info!(
            ?packing,
            "packed recurrent projections and lossless output head for decode"
        );
        Ok(())
    }

    /// Returns the LM head weight view (falling back to `tok_embeddings` if tied).
    #[must_use]
    pub fn lm_head(&self) -> DeviceView<'_> {
        self.output
            .as_ref()
            .map_or_else(|| self.tok_embeddings.view(), DeviceBuffer::view)
    }
}

fn load_conn(
    dir: &ConsolidatedDir,
    backend: &Arc<dyn Backend>,
    prefix: &str,
    s: u64,
) -> CoreResult<WideConnWeights> {
    Ok(WideConnWeights {
        read_logit: dir.upload(
            backend,
            MemTag::WeightsStreamMix,
            &format!("{prefix}.reader.read_logit"),
            StDType::Bf16,
            &[s],
        )?,
        write_logit: dir.upload(
            backend,
            MemTag::WeightsStreamMix,
            &format!("{prefix}.writer.write_logit"),
            StDType::Bf16,
            &[s],
        )?,
        retention_logit: dir.upload(
            backend,
            MemTag::WeightsStreamMix,
            &format!("{prefix}.writer.discount.retention_logit"),
            StDType::Bf16,
            &[s],
        )?,
    })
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

fn load_block(
    dir: &ConsolidatedDir,
    backend: &Arc<dyn Backend>,
    cfg: &NemoChonkConfig,
    spec: &BlockSpec,
    caps: FastCaps,
    scratch: &mut LoadScratch,
) -> CoreResult<BlockWeights> {
    let d = u64::from(cfg.dim);
    let s = u64::from(cfg.wide_residual.num_residuals);
    let mp = format!("layers.{}", spec.mixer_sublayer);

    let attn_conn = load_conn(dir, backend, &format!("{mp}.attention_connection"), s)?;
    let mixer_tag = match spec.mixer {
        MixerKind::Gdp => MemTag::WeightsRecurrent,
        MixerKind::SparseMqa => MemTag::WeightsAttention,
    };
    let attn_norm = dir.upload(
        backend,
        mixer_tag,
        &format!("{mp}.attention_norm.weight"),
        StDType::Bf16,
        &[d],
    )?;

    let mixer = match spec.mixer {
        MixerKind::Gdp => {
            let g = &cfg.gdp;
            let q_dim = u64::from(g.n_qk_heads) * u64::from(g.qk_head_dim);
            let k_dim = q_dim * u64::from(g.num_householder);
            let v_out = u64::from(g.n_v_heads) * u64::from(g.v_head_dim);
            let v_dim = v_out * u64::from(g.num_householder);
            let nh = u64::from(g.n_v_heads);
            let nb = nh * u64::from(g.num_householder);
            let ck = u64::from(g.conv_kernel_size);
            let query_name = format!("{mp}.attention.wq.weight");
            let key_name = format!("{mp}.attention.wk.weight");
            let val_name = format!("{mp}.attention.wv.weight");
            let gate_name = format!("{mp}.attention.wo_gate.weight");
            let decay_name = format!("{mp}.attention.w_decay.weight");
            let beta_name = format!("{mp}.attention.w_beta.weight");
            let w_in = dir.upload_stacked_bf16(
                backend,
                &mut scratch.dense,
                mixer_tag,
                &[
                    (&query_name, [q_dim, d]),
                    (&key_name, [k_dim, d]),
                    (&val_name, [v_dim, d]),
                    (&gate_name, [v_out, d]),
                    (&decay_name, [nh, d]),
                    (&beta_name, [nb, d]),
                ],
            )?;
            let w_in_slices = compute_bf16_slices([q_dim, k_dim, v_dim, v_out, nh, nb], d);
            MixerWeights::Gdp(Box::new(GdpWeights {
                decode_in: None,
                mx8_in: None,
                mx8_wo: None,
                w_in,
                w_in_slices,
                q_conv1d: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.q_conv1d.weight"),
                    StDType::Bf16,
                    &[q_dim, ck],
                )?,
                k_conv1d: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.k_conv1d.weight"),
                    StDType::Bf16,
                    &[k_dim, ck],
                )?,
                v_conv1d: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.v_conv1d.weight"),
                    StDType::Bf16,
                    &[v_dim, ck],
                )?,
                a_log: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.decay.A_log"),
                    StDType::Bf16,
                    &[nh],
                )?,
                dt_bias: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.decay.dt_bias"),
                    StDType::Bf16,
                    &[nh],
                )?,
                o_norm: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.o_norm.weight"),
                    StDType::Bf16,
                    &[v_out],
                )?,
                wo: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.wo.weight"),
                    StDType::Bf16,
                    &[d, v_out],
                )?,
            }))
        }
        MixerKind::SparseMqa => {
            let dsa = cfg.dsa.as_ref().ok_or_else(|| CoreError::ConfigMissing {
                key: "dsa".to_owned(),
            })?;
            let q_dim = u64::from(cfg.n_heads) * u64::from(cfg.head_dim);
            let kv_dim = u64::from(cfg.n_kv_heads) * u64::from(cfg.head_dim);
            let idx_h = u64::from(dsa.n_heads);
            let idx_d = u64::from(dsa.head_dim);
            let query_name = format!("{mp}.attention.wq.weight");
            let key_name = format!("{mp}.attention.wk.weight");
            let val_name = format!("{mp}.attention.wv.weight");
            let idx_key_name = format!("{mp}.attention.indexer.wk.weight");
            let w_in = dir.upload_stacked_bf16(
                backend,
                &mut scratch.dense,
                mixer_tag,
                &[
                    (&query_name, [q_dim, d]),
                    (&key_name, [kv_dim, d]),
                    (&val_name, [kv_dim, d]),
                    (&idx_key_name, [idx_d, d]),
                ],
            )?;
            let w_in_slices = compute_bf16_slices([q_dim, kv_dim, kv_dim, idx_d], d);
            let indexer = IndexerWeights {
                q_input_norm_w: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.q_input_norm.weight"),
                    StDType::Bf16,
                    &[d],
                )?,
                q_input_norm_b: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.q_input_norm.bias"),
                    StDType::Bf16,
                    &[d],
                )?,
                wq_b: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.wq_b.weight"),
                    StDType::Bf16,
                    &[idx_h * idx_d, d],
                )?,
                mx8_wq_b: None,
                k_norm_w: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.k_norm.weight"),
                    StDType::Bf16,
                    &[idx_d],
                )?,
                k_norm_b: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.k_norm.bias"),
                    StDType::Bf16,
                    &[idx_d],
                )?,
                weights_proj: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.indexer.weights_proj.weight"),
                    StDType::Bf16,
                    &[idx_h, d],
                )?,
            };
            MixerWeights::SparseMqa(Box::new(SparseMqaWeights {
                w_in,
                mx8_in: None,
                w_in_slices,
                wo: dir.upload(
                    backend,
                    mixer_tag,
                    &format!("{mp}.attention.wo.weight"),
                    StDType::Bf16,
                    &[d, q_dim],
                )?,
                mx8_wo: None,
                indexer,
            }))
        }
    };

    let ffn = match spec.ffn {
        FfnKind::None => FfnWeights::None,
        FfnKind::Dense => {
            let ffn_sub = spec.ffn_sublayer.ok_or_else(|| CoreError::InvalidValue {
                key: "ffn_sublayer",
                value: format!("dense block {} missing ffn_sublayer", spec.block_index),
            })?;
            let fp = format!("layers.{ffn_sub}");
            let h = u64::from(cfg.hidden_dim);
            let conn = load_conn(dir, backend, &format!("{fp}.ffn_connection"), s)?;
            let norm = dir.upload(
                backend,
                MemTag::WeightsOther,
                &format!("{fp}.ffn_norm.weight"),
                StDType::Bf16,
                &[d],
            )?;
            let w1 = dir.upload(
                backend,
                MemTag::WeightsOther,
                &format!("{fp}.ffn.ffn.w1.weight"),
                StDType::Bf16,
                &[h, d],
            )?;
            let w2 = dir.upload(
                backend,
                MemTag::WeightsOther,
                &format!("{fp}.ffn.ffn.w2.weight"),
                StDType::Bf16,
                &[d, h],
            )?;
            FfnWeights::Dense {
                conn,
                norm,
                weights: Box::new(DenseFfnWeights {
                    w1,
                    mx8_w1: None,
                    w2,
                    mx8_w2: None,
                }),
            }
        }
        FfnKind::Moe => {
            let moe = cfg.moe.as_ref().ok_or_else(|| CoreError::ConfigMissing {
                key: "moe".to_owned(),
            })?;
            // Consolidated checkpoints place MoE tensors under the mixer sublayer;
            // fall back to `ffn_sublayer` if a synthetic checkpoint stores them there.
            let fp = if dir.contains(&format!("{mp}.gate.weight")) {
                mp.clone()
            } else if let Some(ffn_sub) = spec.ffn_sublayer {
                format!("layers.{ffn_sub}")
            } else {
                mp.clone()
            };
            let ne = u64::from(moe.num_experts);
            let ld = u64::from(moe.expert_latent_dim);
            let eh = u64::from(moe.expert_hidden_dim);
            let tag = MemTag::WeightsExperts;

            let conn = load_conn(dir, backend, &format!("{fp}.ffn_connection"), s)?;
            let norm = dir.upload(
                backend,
                tag,
                &format!("{fp}.ffn_norm.weight"),
                StDType::Bf16,
                &[d],
            )?;
            let shortcut_read_logit = dir.upload(
                backend,
                MemTag::WeightsStreamMix,
                &format!("{fp}.shortcut_moe_reader.read_logit"),
                StDType::Bf16,
                &[s],
            )?;
            let shortcut_pre_norm = dir.upload(
                backend,
                tag,
                &format!("{fp}.shortcut_moe_pre_norm.weight"),
                StDType::Bf16,
                &[d],
            )?;
            let n_gate = format!("{fp}.gate.weight");
            let n_down = format!("{fp}.routed_expert_down_proj.weight");
            let w_gate_down = dir.upload_stacked_bf16(
                backend,
                &mut scratch.dense,
                tag,
                &[(&n_gate, [ne, d]), (&n_down, [ld, d])],
            )?;
            let w_gate_down_slices = compute_bf16_slices([ne, ld], d);
            let router_biases = dir.upload(
                backend,
                tag,
                &format!("{fp}.router_biases"),
                StDType::F32,
                &[ne],
            )?;
            let routed_expert_norm = dir.upload(
                backend,
                tag,
                &format!("{fp}.routed_expert_norm.weight"),
                StDType::Bf16,
                &[ld],
            )?;
            let up_proj = dir.upload(
                backend,
                tag,
                &format!("{fp}.routed_expert_up_proj.weight"),
                StDType::Bf16,
                &[d, ld],
            )?;
            let shared_w1 = dir.upload(
                backend,
                tag,
                &format!("{fp}.shared_experts.w1.weight"),
                StDType::Bf16,
                &[eh, d],
            )?;
            let shared_w2 = dir.upload(
                backend,
                tag,
                &format!("{fp}.shared_experts.w2.weight"),
                StDType::Bf16,
                &[d, eh],
            )?;

            let use_compact = caps.moe_compact_sparse
                && eh <= 4096
                && eh.is_multiple_of(32)
                && ld.is_multiple_of(32);
            let bank = if use_compact {
                super::stream::Bank::load_compacted(dir, backend, scratch, tag, &fp, [ne, ld, eh])?
            } else {
                // Stack routed experts into contiguous device buffers via one reusable
                // staging buffer (4 staged DMA calls per layer instead of 2048).
                super::stream::Bank::load(dir, &fp, || {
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
                        |e| format!("{fp}.experts.{e}.w1.weight"),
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
                        |e| format!("{fp}.experts.{e}.w1.weight_scale"),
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
                        |e| format!("{fp}.experts.{e}.w2.weight"),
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
                        |e| format!("{fp}.experts.{e}.w2.weight_scale"),
                    )?;

                    Ok([experts_w1, experts_w1_scale, experts_w2, experts_w2_scale])
                })?
            };
            FfnWeights::Moe {
                conn,
                norm,
                weights: Box::new(MoeFfnWeights {
                    shortcut_read_logit,
                    shortcut_pre_norm,
                    w_gate_down,
                    w_gate_down_slices,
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
                }),
            }
        }
    };

    Ok(BlockWeights {
        attn_conn,
        attn_norm,
        mixer,
        ffn,
    })
}

/// Loads all text-trunk weights of a NemoChonk checkpoint onto `backend`.
///
/// Vision tower and embedded MTP tensors (if present in the shards) are skipped
/// cleanly in text-only v1.
///
/// # Errors
///
/// [`CoreError::Io`], [`CoreError::InvalidValue`], or [`CoreError::Backend`] on
/// missing tensors, shape/dtype mismatches, or device allocation failure.
pub fn load_weights(
    backend: &Arc<dyn Backend>,
    dir: &ConsolidatedDir,
    cfg: &NemoChonkConfig,
) -> CoreResult<NemoChonkWeights> {
    let mut scratch = LoadScratch::default();
    let weights = load_weights_with_scratch(backend, dir, cfg, &mut scratch)?;
    backend.finish_imports();
    Ok(weights)
}

/// Loads all text-trunk weights reusing `scratch` and leaving upload staging
/// open so a following MTP load can share the same pinned slots.
pub(crate) fn load_weights_with_scratch(
    backend: &Arc<dyn Backend>,
    dir: &ConsolidatedDir,
    cfg: &NemoChonkConfig,
    scratch: &mut LoadScratch,
) -> CoreResult<NemoChonkWeights> {
    let v = u64::from(cfg.vocab_size);
    let d = u64::from(cfg.dim);
    let s = u64::from(cfg.wide_residual.num_residuals);

    let tok_embeddings = dir.upload(
        backend,
        MemTag::WeightsEmbedding,
        "tok_embeddings.weight",
        StDType::Bf16,
        &[v, d],
    )?;
    let final_read_logit = dir.upload(
        backend,
        MemTag::WeightsHead,
        "wide_residual_readout.read_logit",
        StDType::Bf16,
        &[s],
    )?;
    let final_norm = dir.upload(
        backend,
        MemTag::WeightsHead,
        "norm.weight",
        StDType::Bf16,
        &[d],
    )?;
    let output = if cfg.tied_embeddings {
        None
    } else {
        Some(dir.upload(
            backend,
            MemTag::WeightsHead,
            "output.weight",
            StDType::Bf16,
            &[v, d],
        )?)
    };

    let caps = FastCaps::probe(backend.as_ref());
    let pca_draft_head = if caps.pca_block_verify {
        let lm_view = output
            .as_ref()
            .map_or_else(|| tok_embeddings.view(), DeviceBuffer::view);
        PcaDraftHead::build_on_gpu(backend, lm_view, cfg.vocab_size, cfg.dim)?
    } else {
        None
    };
    // Skip building the 506.5 MiB Q4/Q2 LM-head shadows when PCA-256 block verify
    // is active: both greedy and sampled verification run through MXFP8 + PCA-256.
    let lm_shadows = if pca_draft_head.is_none()
        && caps.lm_head_screen
        && cfg.dim.is_multiple_of(128)
        && cfg.dim <= 3072
    {
        let lm_view = output
            .as_ref()
            .map_or_else(|| tok_embeddings.view(), DeviceBuffer::view);
        let n_blk = d / 64;
        let q4 = alloc_tagged(backend, MemTag::WeightsHead, (v * (d / 2)).max(4))?;
        let s4 = alloc_tagged(backend, MemTag::WeightsHead, (v * n_blk * 2).max(4))?;
        let err_norm = alloc_tagged(backend, MemTag::WeightsHead, (v * 8).max(8))?;
        let q2 = alloc_tagged(backend, MemTag::WeightsHead, (v * (d / 8)).max(4))?;
        let s2 = alloc_tagged(backend, MemTag::WeightsHead, (v * 2).max(4))?;
        ops::lm_head_pack_shadows(
            backend.as_ref(),
            LmPackArgs {
                vocab: cfg.vocab_size,
                in_dim: cfg.dim,
            },
            &LmHeadPackViews {
                w_bf16: lm_view,
                q4_out: q4.view(),
                s4_out: s4.view(),
                err_norm_out: err_norm.view(),
                q2_out: q2.view(),
                s2_out: s2.view(),
            },
        )?;
        Some(LmHeadShadows {
            q4,
            s4,
            err_norm,
            q2,
            s2,
        })
    } else {
        None
    };

    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    let mut total_dead: u64 = 0;
    let mut total_neurons: u64 = 0;
    for spec in &cfg.blocks {
        let blk = load_block(dir, backend, cfg, spec, caps, scratch)?;
        if let FfnWeights::Moe { weights, .. } = &blk.ffn
            && let Some(c) = weights.bank.compacted()
        {
            total_dead += c.dead_neurons;
            total_neurons += c.total_neurons;
        }
        blocks.push(blk);
    }
    if total_neurons > 0 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "dead neuron percentage is a diagnostic log metric"
        )]
        let dead_pct = (total_dead as f64 * 100.0) / (total_neurons as f64);
        tracing::info!(
            dead_neurons = total_dead,
            total_neurons,
            dead_pct,
            "compacted bit-exact dead routed expert weights"
        );
    }

    Ok(NemoChonkWeights {
        decode_head: None,
        mx8_head: None,
        tok_embeddings,
        blocks,
        final_read_logit,
        final_norm,
        output,
        lm_shadows,
        pca_draft_head,
    })
}

/// Per-block device buffers holding a runtime directional-ablation operator
/// (`B.<block>` and `s.<block>`).
#[derive(Debug)]
pub struct BlockAbliterationWeights {
    /// Orthonormal basis (`F32 [dim, rank]`).
    pub basis: DeviceBuffer,
    /// Ablation strength vector (`F32 [rank]`).
    pub strength: DeviceBuffer,
}

/// Device-resident runtime directional-ablation edit loaded from
/// `--abliteration-edit`.
#[derive(Debug)]
pub struct RuntimeAbliteration {
    /// One entry per folded transformer block (`0..cfg.blocks.len()`).
    pub blocks: Vec<Option<BlockAbliterationWeights>>,
    /// Validated summary metadata (`dim`, `rank`, block range, tensor count).
    pub meta: AbliterationSidecar,
    /// SHA-256 digest of the validated `abliteration_edit.safetensors` file,
    /// folded into abliterated sessions' cache keys to prevent cross-edit hits.
    pub edit_digest: [u8; 32],
    /// Whether every session activates the edit by default without a request header.
    pub always: bool,
}

impl RuntimeAbliteration {
    /// Returns the device-resident basis and strength buffers for `block_index`,
    /// or `None` when that block is outside the edit's block range.
    #[must_use]
    pub fn block(&self, block_index: usize) -> Option<&BlockAbliterationWeights> {
        self.blocks.get(block_index).and_then(Option::as_ref)
    }
}

/// Loads a validated [`ABLITERATION_EDIT_FILE`] onto `backend` for runtime
/// per-request directional ablation (`y' = y - B diag(s) B^T y`).
///
/// # Errors
///
/// [`CoreError::InvalidValue`] if the file is missing, corrupt, has invalid
/// tensor schema, or does not match `cfg` geometry; [`CoreError::Backend`] on
/// device allocation or upload failure.
pub fn load_runtime_abliteration(
    backend: &Arc<dyn Backend>,
    path: &Path,
    cfg: &NemoChonkConfig,
    always: bool,
) -> CoreResult<RuntimeAbliteration> {
    let ParsedAbliterationFile {
        shard,
        raw_tensors,
        meta,
        digest,
    } = parse_abliteration_file(path)?;
    meta.validate_for_config(cfg)?;

    let mut index: HashMap<&str, &RawTensor> = HashMap::with_capacity(raw_tensors.len());
    for (name, rt) in &raw_tensors {
        index.insert(name.as_str(), rt);
    }

    let mut blocks: Vec<Option<BlockAbliterationWeights>> =
        (0..cfg.blocks.len()).map(|_| None).collect();
    for (blk, slot) in blocks
        .iter_mut()
        .enumerate()
        .skip(meta.min_block)
        .take(meta.max_block - meta.min_block + 1)
    {
        let basis_key = format!("B.{blk}");
        let strength_key = format!("s.{blk}");
        let (Some(b_rt), Some(s_rt)) = (
            index.get(basis_key.as_str()),
            index.get(strength_key.as_str()),
        ) else {
            continue;
        };
        let b_bytes = shard
            .payload(b_rt.data_offsets[0], b_rt.data_offsets[1])
            .map_err(|err| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{basis_key}: {err}"),
            })?;
        let s_bytes = shard
            .payload(s_rt.data_offsets[0], s_rt.data_offsets[1])
            .map_err(|err| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{strength_key}: {err}"),
            })?;
        let basis = alloc_tagged(backend, MemTag::WeightsOther, (b_bytes.len() as u64).max(4))?;
        backend.copy_h2d(basis.view().slice(0, b_bytes.len() as u64)?, b_bytes)?;
        let strength = alloc_tagged(backend, MemTag::WeightsOther, (s_bytes.len() as u64).max(4))?;
        backend.copy_h2d(strength.view().slice(0, s_bytes.len() as u64)?, s_bytes)?;
        *slot = Some(BlockAbliterationWeights { basis, strength });
    }
    shard.release_cached(0..shard.len());

    Ok(RuntimeAbliteration {
        blocks,
        meta,
        edit_digest: digest,
        always,
    })
}

/// Validates [`ABLITERATION_EDIT_FILE`] when present beside consolidated
/// shards; returns `Ok(None)` when the checkpoint directory carries no
/// abliteration sidecar.
///
/// The sidecar holds per-block orthonormal basis matrices `B.<block>`
/// (`F32 [dim, rank]`) and ablation strengths `s.<block>` (`F32 [rank]`)
/// describing the directional-ablation edit already baked into the consolidated
/// shards. Validating the schema ensures a corrupt download or an unrecognized
/// sidecar format fails loudly rather than being silently ignored, while the
/// sidecar mapping is dropped immediately and never merged into model weights.
fn inspect_abliteration_sidecar(dir: &Path) -> CoreResult<Option<(AbliterationSidecar, [u8; 32])>> {
    let sidecar_path = dir.join(ABLITERATION_EDIT_FILE);
    if !sidecar_path.is_file() {
        return Ok(None);
    }
    let parsed = parse_abliteration_file(&sidecar_path)?;
    Ok(Some((parsed.meta, parsed.digest)))
}

struct ParsedAbliterationFile {
    shard: Shard,
    raw_tensors: Vec<(String, RawTensor)>,
    meta: AbliterationSidecar,
    digest: [u8; 32],
}

fn parse_abliteration_file(sidecar_path: &Path) -> CoreResult<ParsedAbliterationFile> {
    let (shard, raw_tensors): (Shard, Vec<(String, RawTensor)>) =
        Shard::open_untagged(sidecar_path).map_err(|err| CoreError::InvalidValue {
            key: ABLITERATION_EDIT_FILE,
            value: format!("{}: {err}", sidecar_path.display()),
        })?;
    if raw_tensors.is_empty() {
        return Err(CoreError::InvalidValue {
            key: ABLITERATION_EDIT_FILE,
            value: "sidecar contains no tensors".to_owned(),
        });
    }

    let mut bases: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    let mut strengths: BTreeMap<usize, u64> = BTreeMap::new();

    for (name, rt) in &raw_tensors {
        let dtype = rt
            .parsed_dtype(name)
            .map_err(|err| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: err.to_string(),
            })?;
        if dtype != StDType::F32 {
            return Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{name}: expected F32, got {dtype:?}"),
            });
        }
        let payload = shard
            .payload(rt.data_offsets[0], rt.data_offsets[1])
            .map_err(|err| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{name}: {err}"),
            })?;

        if let Some(rest) = name.strip_prefix("B.") {
            let blk: usize = rest.parse().map_err(|_| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{name}: invalid block index"),
            })?;
            if rt.shape.len() != 2 || rt.shape[0] == 0 || rt.shape[1] == 0 {
                return Err(CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    value: format!("{name}: expected 2D [dim, rank], got {:?}", rt.shape),
                });
            }
            let expected_bytes = rt.shape[0]
                .checked_mul(rt.shape[1])
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    value: format!("{name}: shape byte-size overflow"),
                })?;
            if payload.len() as u64 != expected_bytes {
                return Err(CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    value: format!(
                        "{name}: payload length {} != expected {expected_bytes}",
                        payload.len()
                    ),
                });
            }
            bases.insert(blk, (rt.shape[0], rt.shape[1]));
        } else if let Some(rest) = name.strip_prefix("s.") {
            let blk: usize = rest.parse().map_err(|_| CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("{name}: invalid block index"),
            })?;
            if rt.shape.len() != 1 || rt.shape[0] == 0 {
                return Err(CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    value: format!("{name}: expected 1D [rank], got {:?}", rt.shape),
                });
            }
            let expected_bytes =
                rt.shape[0]
                    .checked_mul(4)
                    .ok_or_else(|| CoreError::InvalidValue {
                        key: ABLITERATION_EDIT_FILE,
                        value: format!("{name}: shape byte-size overflow"),
                    })?;
            if payload.len() as u64 != expected_bytes {
                return Err(CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    value: format!(
                        "{name}: payload length {} != expected {expected_bytes}",
                        payload.len()
                    ),
                });
            }
            for chunk in payload.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return Err(CoreError::InvalidValue {
                        key: ABLITERATION_EDIT_FILE,
                        value: format!("{name}: non-finite ablation strength {v}"),
                    });
                }
            }
            strengths.insert(blk, rt.shape[0]);
        } else {
            return Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("unexpected tensor {name:?} (expected B.<block> or s.<block>)"),
            });
        }
    }

    if bases.is_empty() || bases.len() != strengths.len() {
        return Err(CoreError::InvalidValue {
            key: ABLITERATION_EDIT_FILE,
            value: format!(
                "mismatched B/s tensor counts ({} bases vs {} strengths)",
                bases.len(),
                strengths.len()
            ),
        });
    }

    let (&min_block, &(dim, rank)) =
        bases.iter().next().ok_or_else(|| CoreError::InvalidValue {
            key: ABLITERATION_EDIT_FILE,
            value: "no basis tensors found".to_owned(),
        })?;
    let (&max_block, _) = bases
        .iter()
        .next_back()
        .ok_or_else(|| CoreError::InvalidValue {
            key: ABLITERATION_EDIT_FILE,
            value: "no basis tensors found".to_owned(),
        })?;

    for (&blk, &(b_dim, b_rank)) in &bases {
        let Some(&s_rank) = strengths.get(&blk) else {
            return Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!("missing matching s.{blk} tensor for B.{blk}"),
            });
        };
        if b_dim != dim || b_rank != rank || s_rank != rank {
            return Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                value: format!(
                    "block {blk} shape mismatch: B.{blk}=[{b_dim}, {b_rank}], s.{blk}=[{s_rank}] (expected dim={dim}, rank={rank})"
                ),
            });
        }
    }

    let digest: [u8; 32] = Sha256::digest(shard.as_ref()).into();
    let meta = AbliterationSidecar {
        tensor_count: raw_tensors.len(),
        blocks: bases.len(),
        min_block,
        max_block,
        dim,
        rank,
    };
    Ok(ParsedAbliterationFile {
        shard,
        raw_tensors,
        meta,
        digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_safetensors(path: &Path, entries: &[(&str, &str, &[u64], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in entries {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let mut obj = serde_json::Map::new();
            obj.insert("dtype".to_owned(), serde_json::json!(dtype));
            obj.insert("shape".to_owned(), serde_json::json!(shape));
            obj.insert("data_offsets".to_owned(), serde_json::json!([start, end]));
            header.insert(name.to_owned(), serde_json::Value::Object(obj));
        }
        let header_bytes = serde_json::to_vec(&header).expect("serialize safetensors header");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path, out).expect("write safetensors");
    }

    fn write_minimal_indexed_dir(dir: &Path) -> Vec<u8> {
        let w_bytes: Vec<u8> = [
            0x3F80_u16, 0xBF80, 0x4000, 0xC000, 0x3F00, 0xBF00, 0x4040, 0xC040,
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
        write_safetensors(
            &dir.join("consolidated-00001-of-00001.safetensors"),
            &[("layers.14.attention.wo.weight", "BF16", &[4, 2], &w_bytes)],
        );
        let idx = serde_json::json!({
            "weight_map": {
                "layers.14.attention.wo.weight": "consolidated-00001-of-00001.safetensors"
            }
        });
        std::fs::write(
            dir.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&idx).expect("serialize index"),
        )
        .expect("write index");
        w_bytes
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().copied().flat_map(f32::to_le_bytes).collect()
    }

    #[test]
    fn open_model_validates_abliteration_sidecar_without_loading_or_reapplying() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let w_bytes = write_minimal_indexed_dir(tmp.path());

        let basis = f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        let strength = f32_bytes(&[1.15, 1.15, 1.15]);
        write_safetensors(
            &tmp.path().join(ABLITERATION_EDIT_FILE),
            &[
                ("B.8", "F32", &[4, 3], &basis),
                ("s.8", "F32", &[3], &strength),
            ],
        );

        let dir = ConsolidatedDir::open_model(tmp.path()).expect("open_model with sidecar");
        assert_eq!(
            dir.abliteration_sidecar(),
            Some(AbliterationSidecar {
                tensor_count: 2,
                blocks: 1,
                min_block: 8,
                max_block: 8,
                dim: 4,
                rank: 3,
            })
        );
        assert!(
            !dir.contains("B.8"),
            "sidecar basis must not enter model index"
        );
        assert!(
            !dir.contains("s.8"),
            "sidecar strength must not enter model index"
        );
        let (_, _, loaded_bytes) = dir
            .tensor_checked("layers.14.attention.wo.weight", StDType::Bf16, &[4, 2])
            .expect("weight present");
        assert_eq!(
            loaded_bytes,
            w_bytes.as_slice(),
            "already-baked consolidated weights must be borrowed bit-exact without re-applying the sidecar"
        );
    }

    #[test]
    fn open_model_without_abliteration_sidecar_reports_none() {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_minimal_indexed_dir(tmp.path());
        let dir = ConsolidatedDir::open_model(tmp.path()).expect("open_model");
        assert_eq!(dir.abliteration_sidecar(), None);
        assert!(dir.contains("layers.14.attention.wo.weight"));
    }

    #[test]
    fn open_model_rejects_malformed_or_unexpected_abliteration_sidecar() {
        // 1. Corrupt / truncated safetensors bytes
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            std::fs::write(tmp.path().join(ABLITERATION_EDIT_FILE), b"not-safetensors")
                .expect("write corrupt sidecar");
            let err =
                ConsolidatedDir::open_model(tmp.path()).expect_err("corrupt sidecar must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }

        // 2. Unexpected tensor name (e.g. model weight inside sidecar)
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            let vals = f32_bytes(&[1.0; 8]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[("layers.14.attention.wo.weight", "F32", &[4, 2], &vals)],
            );
            let err =
                ConsolidatedDir::open_model(tmp.path()).expect_err("unexpected tensor must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }

        // 3. Wrong dtype (BF16 instead of F32)
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            let b_bytes = vec![0u8; 4 * 3 * 2];
            let s_bytes = f32_bytes(&[1.15; 3]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[
                    ("B.8", "BF16", &[4, 3], &b_bytes),
                    ("s.8", "F32", &[3], &s_bytes),
                ],
            );
            let err = ConsolidatedDir::open_model(tmp.path()).expect_err("BF16 sidecar must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }

        // 4. Missing paired s.<block>
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            let basis = f32_bytes(&[0.0; 12]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[("B.8", "F32", &[4, 3], &basis)],
            );
            let err = ConsolidatedDir::open_model(tmp.path()).expect_err("unpaired B.8 must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }

        // 5. Rank mismatch between B.<block> and s.<block>
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            let basis = f32_bytes(&[0.0; 12]);
            let strength = f32_bytes(&[1.15, 1.15]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[
                    ("B.8", "F32", &[4, 3], &basis),
                    ("s.8", "F32", &[2], &strength),
                ],
            );
            let err = ConsolidatedDir::open_model(tmp.path()).expect_err("rank mismatch must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }

        // 6. Non-finite ablation strength
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            write_minimal_indexed_dir(tmp.path());
            let basis = f32_bytes(&[0.0; 12]);
            let strength = f32_bytes(&[1.15, f32::NAN, 1.15]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[
                    ("B.8", "F32", &[4, 3], &basis),
                    ("s.8", "F32", &[3], &strength),
                ],
            );
            let err = ConsolidatedDir::open_model(tmp.path()).expect_err("NaN strength must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: ABLITERATION_EDIT_FILE,
                    ..
                }
            ));
        }
    }

    #[test]
    fn open_model_rejects_missing_or_malformed_index_and_shards() {
        // 1. Directory containing only abliteration_edit.safetensors (missing consolidated shards)
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            let basis = f32_bytes(&[0.0; 12]);
            let strength = f32_bytes(&[1.15; 3]);
            write_safetensors(
                &tmp.path().join(ABLITERATION_EDIT_FILE),
                &[
                    ("B.8", "F32", &[4, 3], &basis),
                    ("s.8", "F32", &[3], &strength),
                ],
            );
            let err =
                ConsolidatedDir::open_model(tmp.path()).expect_err("sidecar-only dir must fail");
            assert!(matches!(err, CoreError::InvalidValue { key: "model", .. }));
        }

        // 2. Malformed consolidated.safetensors.index.json
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                tmp.path().join("consolidated.safetensors.index.json"),
                "{bad json",
            )
            .expect("write bad index");
            let err =
                ConsolidatedDir::open_model(tmp.path()).expect_err("malformed index must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    ..
                }
            ));
        }

        // 3. Empty weight_map
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                tmp.path().join("consolidated.safetensors.index.json"),
                r#"{"weight_map":{}}"#,
            )
            .expect("write empty index");
            let err =
                ConsolidatedDir::open_model(tmp.path()).expect_err("empty weight_map must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    ..
                }
            ));
        }

        // 4. Index referencing a missing shard file
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                tmp.path().join("consolidated.safetensors.index.json"),
                r#"{"weight_map":{"tok_embeddings.weight":"consolidated-00001-of-00004.safetensors"}}"#,
            )
            .expect("write missing-shard index");
            let err = ConsolidatedDir::open_model(tmp.path()).expect_err("missing shard must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: "safetensors",
                    ..
                }
            ));
        }

        // 5. Index erroneously referencing abliteration_edit.safetensors
        {
            let tmp = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                tmp.path().join("consolidated.safetensors.index.json"),
                r#"{"weight_map":{"B.8":"abliteration_edit.safetensors"}}"#,
            )
            .expect("write sidecar-in-index");
            let err = ConsolidatedDir::open_model(tmp.path())
                .expect_err("sidecar in weight_map must fail");
            assert!(matches!(
                err,
                CoreError::InvalidValue {
                    key: "safetensors.index.json",
                    ..
                }
            ));
        }
    }

    #[test]
    fn abliteration_sidecar_validates_against_config_geometry() {
        let cfg = NemoChonkConfig::from_json_str(super::super::config::tests::MINIMAL_PARAMS)
            .expect("parse minimal config");
        // MINIMAL_PARAMS has dim=64, blocks.len()=3 (indices 0..=2).
        let ok = AbliterationSidecar {
            tensor_count: 4,
            blocks: 2,
            min_block: 1,
            max_block: 2,
            dim: 64,
            rank: 3,
        };
        ok.validate_for_config(&cfg)
            .expect("matching geometry passes");

        let bad_dim = AbliterationSidecar { dim: 3072, ..ok };
        assert!(matches!(
            bad_dim.validate_for_config(&cfg),
            Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                ..
            })
        ));

        let bad_block = AbliterationSidecar { max_block: 3, ..ok };
        assert!(matches!(
            bad_block.validate_for_config(&cfg),
            Err(CoreError::InvalidValue {
                key: ABLITERATION_EDIT_FILE,
                ..
            })
        ));
    }

    #[test]
    #[ignore = "requires SHISO_TEST_MODEL_NEMOCHONK pointing at a local checkpoint"]
    #[expect(
        clippy::print_stderr,
        reason = "checkpoint test reports skip reason on stderr per AGENTS.md"
    )]
    fn real_checkpoint_opens_consolidated_dir_and_validates_sidecar() {
        let Ok(dir_str) = std::env::var("SHISO_TEST_MODEL_NEMOCHONK") else {
            eprintln!(
                "skipping real_checkpoint_opens_consolidated_dir_and_validates_sidecar: SHISO_TEST_MODEL_NEMOCHONK unset"
            );
            return;
        };
        let path = Path::new(&dir_str);
        if !path.join("consolidated.safetensors.index.json").is_file() {
            eprintln!(
                "skipping real_checkpoint_opens_consolidated_dir_and_validates_sidecar: consolidated.safetensors.index.json missing in {dir_str}"
            );
            return;
        }
        let opened = ConsolidatedDir::open_model(path).expect("open real consolidated checkpoint");
        assert!(opened.contains("tok_embeddings.weight"));
        assert!(opened.contains("layers.14.attention.wo.weight"));
        assert!(!opened.contains("B.8"));
        assert!(!opened.contains("s.8"));
        if path.join(ABLITERATION_EDIT_FILE).is_file() {
            let sidecar = opened
                .abliteration_sidecar()
                .expect("sidecar metadata must be populated when file is present");
            assert_eq!(sidecar.dim, 3072);
            assert!(sidecar.blocks > 0);
            assert!(sidecar.rank > 0);
            assert_eq!(sidecar.tensor_count, sidecar.blocks * 2);
            eprintln!("validated real abliteration sidecar: {sidecar:?}");
        } else {
            assert_eq!(opened.abliteration_sidecar(), None);
        }
    }
}
