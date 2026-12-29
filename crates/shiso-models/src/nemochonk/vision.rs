//! Native Pixtral-architecture Vision Transformer, 2×2 patch merger, and
//! vision-language adapter for NemoChonk checkpoints.
//!
//! Matches the checkpoint's consolidated vision weights (`vision_encoder.*`,
//! `pre_mm_projector_norm.*`, `patch_merger.*`, `vision_language_adapter.*`):
//! - `patch_conv.weight` (`BF16 [2048, 3, 14, 14]`), permuted once at load time
//!   from `[out, C, Y, X]` to `[out, Y, X, C]` to match `shiso-vision`'s
//!   channel-innermost patch packing.
//! - `ln_pre` RMSNorm (`eps = 1e-5`).
//! - 30 bidirectional transformer layers with 2D interleaved complex RoPE
//!   (`theta = 10000.0`), 16 heads × 128 dim, and SwiGLU FFN (`6144` inner).
//! - `pre_mm_projector_norm` RMSNorm (text `norm_eps = 1e-5`).
//! - Channel-major `2×2` `PatchMerger` (`[H*W, 2048] -> [(H/2)*(W/2), 8192] -> 2048`).
//! - `VisionLanguageAdapter`: `w_in [3072, 2048]` -> `GELU(tanh)` -> `w_out [3072, 3072]`.

#![expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    reason = "vision tower executes multi-stage ViT + patch merger + adapter over exact checkpoint tensor shapes"
)]

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytemuck::cast_slice;
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceBuffer, MemTag, VisionGrid, alloc_tagged,
    upload_staged_tagged,
};
use shiso_modelfile::st_header::StDType;
use shiso_vision::{
    EncodedRows, MediaPlacement, PreprocessSpec, VisionError, VisionItem, VisionTower,
};

use super::config::{NemoChonkConfig, VisionConfig};
use super::ops::{self, LinearArgs, NormArgs, VitAttnArgs, VitMergeArgs, VitRope2dArgs};
use super::weights::ConsolidatedDir;

/// RMSNorm epsilon inside the Pixtral vision encoder (`ln_pre`, `attention_norm`, `ffn_norm`).
const VIT_NORM_EPS: f32 = 1e-5;

#[derive(Debug)]
struct VitLayerWeights {
    attn_norm: DeviceBuffer,
    wq: DeviceBuffer,
    wk: DeviceBuffer,
    wv: DeviceBuffer,
    wo: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    w1: DeviceBuffer,
    w3: DeviceBuffer,
    w2: DeviceBuffer,
}

/// Device-resident NemoChonk vision encoder + patch merger + vision-language adapter.
#[derive(Debug)]
pub struct NemoChonkVisionTower {
    config: VisionConfig,
    text_dim: u32,
    text_norm_eps: f32,
    preprocess: PreprocessSpec,
    device_bytes: u64,
    /// Permuted `[hidden_size, patch_size * patch_size * 3]` BF16 patch projection.
    patch_conv: DeviceBuffer,
    ln_pre: DeviceBuffer,
    layers: Vec<VitLayerWeights>,
    pre_mm_norm: Option<DeviceBuffer>,
    merge_proj: DeviceBuffer,
    adapter_w_in: DeviceBuffer,
    adapter_w_out: DeviceBuffer,
}

impl NemoChonkVisionTower {
    /// Device memory the vision tower's resident BF16 weights will occupy, or
    /// `0` when the checkpoint config carries no vision encoder.
    #[must_use]
    pub fn weight_bytes(cfg: &NemoChonkConfig) -> u64 {
        let Some(vis) = cfg.vision.as_ref() else {
            return 0;
        };
        let hidden = u64::from(vis.hidden_size);
        let inter = u64::from(vis.intermediate_size);
        let layers = u64::from(vis.num_hidden_layers);
        let channels = u64::from(vis.num_channels);
        let ps = u64::from(vis.patch_size);
        let merge = u64::from(vis.spatial_merge_size);
        let td = u64::from(cfg.dim);

        let patch_conv = hidden
            .saturating_mul(channels)
            .saturating_mul(ps)
            .saturating_mul(ps);
        let ln_pre = hidden;
        let per_layer = hidden
            .saturating_mul(2)
            .saturating_add(hidden.saturating_mul(hidden).saturating_mul(4))
            .saturating_add(inter.saturating_mul(hidden).saturating_mul(3));
        let pre_mm_norm = if vis.add_pre_mm_projector_layer_norm {
            hidden
        } else {
            0
        };
        let merge_proj = hidden
            .saturating_mul(hidden)
            .saturating_mul(merge)
            .saturating_mul(merge);
        let adapter_w_in = td.saturating_mul(hidden);
        let adapter_w_out = td.saturating_mul(td);

        patch_conv
            .saturating_add(ln_pre)
            .saturating_add(layers.saturating_mul(per_layer))
            .saturating_add(pre_mm_norm)
            .saturating_add(merge_proj)
            .saturating_add(adapter_w_in)
            .saturating_add(adapter_w_out)
            .saturating_mul(2)
    }

    /// Opens and loads the vision tower from a NemoChonk checkpoint directory.
    ///
    /// # Errors
    ///
    /// [`CoreError::ConfigMissing`], [`CoreError::InvalidValue`], [`CoreError::Io`],
    /// or [`CoreError::Backend`] if `vision_encoder` is absent, malformed, or
    /// cannot be uploaded to `backend`.
    pub fn load_from_dir(backend: &Arc<dyn Backend>, dir: &Path) -> CoreResult<Self> {
        let cfg = NemoChonkConfig::from_dir(dir)?;
        let st_dir = ConsolidatedDir::open_model(dir)?;
        Self::load(backend, &st_dir, &cfg)
    }

    /// Loads the vision tower from an already-opened [`ConsolidatedDir`].
    ///
    /// # Errors
    ///
    /// [`CoreError::ConfigMissing`], [`CoreError::InvalidValue`], or
    /// [`CoreError::Backend`] on missing tensors or shape mismatches.
    pub fn load(
        backend: &Arc<dyn Backend>,
        dir: &ConsolidatedDir,
        cfg: &NemoChonkConfig,
    ) -> CoreResult<Self> {
        let t0 = Instant::now();
        let vis = cfg.vision.clone().ok_or_else(|| CoreError::ConfigMissing {
            key: "vision_encoder".to_owned(),
        })?;
        let preprocess = PreprocessSpec::nemochonk(
            vis.patch_size as usize,
            vis.spatial_merge_size as usize,
            vis.max_image_size,
        )
        .map_err(|err| CoreError::InvalidValue {
            key: "vision_encoder",
            value: err.to_string(),
        })?;

        let hidden = u64::from(vis.hidden_size);
        let inter = u64::from(vis.intermediate_size);
        let channels = u64::from(vis.num_channels);
        let ps = u64::from(vis.patch_size);
        let merge = u64::from(vis.spatial_merge_size);
        let td = u64::from(cfg.dim);
        let tag = MemTag::VisionWeights;
        let mut device_bytes = 0u64;

        // Permute `vision_encoder.patch_conv.weight` `[H, C, ps, ps]` -> `[H, ps, ps, C]`
        // once on the host so it aligns with `shiso-vision`'s `[y, x, c]` patch layout.
        let (_shard_idx, _range, raw_conv) = dir.tensor_checked(
            "vision_encoder.patch_conv.weight",
            StDType::Bf16,
            &[hidden, channels, ps, ps],
        )?;
        let patch_conv = upload_permuted_patch_conv(backend, tag, raw_conv, &vis)?;
        device_bytes = device_bytes.saturating_add(patch_conv.len());

        let mut upload_tracked = |name: &str, shape: &[u64]| -> CoreResult<DeviceBuffer> {
            let buf = dir.upload(backend, tag, name, StDType::Bf16, shape)?;
            device_bytes = device_bytes.saturating_add(buf.len());
            Ok(buf)
        };

        let ln_pre = upload_tracked("vision_encoder.ln_pre.weight", &[hidden])?;

        let mut layers = Vec::with_capacity(vis.num_hidden_layers as usize);
        for idx in 0..vis.num_hidden_layers {
            let prefix = format!("vision_encoder.transformer.layers.{idx}");
            let layer = VitLayerWeights {
                attn_norm: upload_tracked(&format!("{prefix}.attention_norm.weight"), &[hidden])?,
                wq: upload_tracked(&format!("{prefix}.attention.wq.weight"), &[hidden, hidden])?,
                wk: upload_tracked(&format!("{prefix}.attention.wk.weight"), &[hidden, hidden])?,
                wv: upload_tracked(&format!("{prefix}.attention.wv.weight"), &[hidden, hidden])?,
                wo: upload_tracked(&format!("{prefix}.attention.wo.weight"), &[hidden, hidden])?,
                ffn_norm: upload_tracked(&format!("{prefix}.ffn_norm.weight"), &[hidden])?,
                w1: upload_tracked(
                    &format!("{prefix}.feed_forward.w1.weight"),
                    &[inter, hidden],
                )?,
                w3: upload_tracked(
                    &format!("{prefix}.feed_forward.w3.weight"),
                    &[inter, hidden],
                )?,
                w2: upload_tracked(
                    &format!("{prefix}.feed_forward.w2.weight"),
                    &[hidden, inter],
                )?,
            };
            layers.push(layer);
        }

        let pre_mm_norm = if vis.add_pre_mm_projector_layer_norm {
            Some(upload_tracked("pre_mm_projector_norm.weight", &[hidden])?)
        } else {
            None
        };
        let merge_proj = upload_tracked(
            "patch_merger.merging_layer.weight",
            &[hidden, hidden * merge * merge],
        )?;
        let adapter_w_in = upload_tracked("vision_language_adapter.w_in.weight", &[td, hidden])?;
        let adapter_w_out = upload_tracked("vision_language_adapter.w_out.weight", &[td, td])?;

        backend.finish_imports();
        tracing::info!(
            layers = vis.num_hidden_layers,
            hidden = vis.hidden_size,
            out_hidden = cfg.dim,
            device_mb = device_bytes >> 20,
            seconds = t0.elapsed().as_secs_f64(),
            "nemochonk vision tower resident"
        );
        Ok(Self {
            config: vis,
            text_dim: cfg.dim,
            text_norm_eps: cfg.norm_eps,
            preprocess,
            device_bytes,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            merge_proj,
            adapter_w_in,
            adapter_w_out,
        })
    }

    fn encode_image_patches(
        &self,
        backend: &Arc<dyn Backend>,
        pixels_f32: &[f32],
        grid_h: u32,
        grid_w: u32,
    ) -> CoreResult<DeviceBuffer> {
        let v = &self.config;
        let m = v.spatial_merge_size;
        if grid_h == 0 || grid_w == 0 || !grid_h.is_multiple_of(m) || !grid_w.is_multiple_of(m) {
            return Err(CoreError::InvalidValue {
                key: "vision_grid",
                value: format!("{grid_h}x{grid_w} is not divisible by merge {m}"),
            });
        }
        let n_patches = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| CoreError::InvalidValue {
                key: "vision_grid",
                value: "patch count overflow".to_owned(),
            })?;
        let patch_dim = v.num_channels * v.patch_size * v.patch_size;
        let expected_floats = (n_patches as usize) * (patch_dim as usize);
        if pixels_f32.len() != expected_floats {
            return Err(CoreError::ShapeMismatch {
                field: "vision_patches",
                expected: expected_floats as u64,
                got: pixels_f32.len() as u64,
            });
        }

        let h = v.hidden_size;
        let inter = v.intermediate_size;
        let n_heads = v.num_attention_heads;
        let head_dim = h / n_heads;
        let out_h = grid_h / m;
        let out_w = grid_w / m;
        let n_merged = out_h * out_w;
        let merge_in_dim = h * m * m;
        let td = self.text_dim;

        let tag = MemTag::Activations;
        let np = u64::from(n_patches);
        let nm = u64::from(n_merged);
        let max_bf16_elems =
            (np * u64::from(h.max(inter).max(patch_dim))).max(nm * u64::from(merge_in_dim.max(td)));

        let d_pixels = alloc_tagged(backend, tag, np * u64::from(patch_dim) * 4)?;
        backend.copy_h2d(d_pixels.view(), cast_slice(pixels_f32))?;
        let d_bf16 = alloc_tagged(backend, tag, max_bf16_elems * 2)?;
        let d_x = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_normed = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_q = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_k = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_v = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_attn = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_proj = alloc_tagged(backend, tag, np * u64::from(h) * 4)?;
        let d_gate = alloc_tagged(backend, tag, np * u64::from(inter) * 4)?;
        let d_up = alloc_tagged(backend, tag, np * u64::from(inter) * 4)?;

        // 1. Patch convolution (as linear projection over packed `[y, x, c]` patches).
        ops::linear_bf16(
            backend.as_ref(),
            LinearArgs {
                rows: n_patches,
                in_dim: patch_dim,
                out_dim: h,
            },
            d_pixels.view(),
            d_bf16.view(),
            self.patch_conv.view(),
            d_x.view(),
        )?;
        // 2. Pre-transformer RMSNorm (`ln_pre`, eps = 1e-5).
        ops::rmsnorm_bf16(
            backend.as_ref(),
            NormArgs {
                rows: n_patches,
                dim: h,
                eps: VIT_NORM_EPS,
            },
            d_x.view(),
            self.ln_pre.view(),
            d_x.view(),
        )?;

        // 3. 30 bidirectional transformer layers with 2D RoPE and SwiGLU.
        let attn_scale = (head_dim as f32).powf(-0.5);
        let x_elems = n_patches * h;
        let ffn_elems = n_patches * inter;
        for layer in &self.layers {
            ops::rmsnorm_bf16(
                backend.as_ref(),
                NormArgs {
                    rows: n_patches,
                    dim: h,
                    eps: VIT_NORM_EPS,
                },
                d_x.view(),
                layer.attn_norm.view(),
                d_normed.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: h,
                },
                d_normed.view(),
                d_bf16.view(),
                layer.wq.view(),
                d_q.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: h,
                },
                d_normed.view(),
                d_bf16.view(),
                layer.wk.view(),
                d_k.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: h,
                },
                d_normed.view(),
                d_bf16.view(),
                layer.wv.view(),
                d_v.view(),
            )?;
            ops::vit_rope2d(
                backend.as_ref(),
                VitRope2dArgs {
                    grid_h,
                    grid_w,
                    n_heads,
                    head_dim,
                    theta: v.rope_theta,
                },
                d_q.view(),
                d_k.view(),
            )?;
            ops::vit_attn(
                backend.as_ref(),
                VitAttnArgs {
                    rows: n_patches,
                    n_heads,
                    head_dim,
                    scale: attn_scale,
                },
                d_q.view(),
                d_k.view(),
                d_v.view(),
                d_attn.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: h,
                },
                d_attn.view(),
                d_bf16.view(),
                layer.wo.view(),
                d_proj.view(),
            )?;
            ops::add_f32(
                backend.as_ref(),
                x_elems,
                d_x.view(),
                d_proj.view(),
                d_x.view(),
            )?;

            ops::rmsnorm_bf16(
                backend.as_ref(),
                NormArgs {
                    rows: n_patches,
                    dim: h,
                    eps: VIT_NORM_EPS,
                },
                d_x.view(),
                layer.ffn_norm.view(),
                d_normed.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: inter,
                },
                d_normed.view(),
                d_bf16.view(),
                layer.w1.view(),
                d_gate.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: h,
                    out_dim: inter,
                },
                d_normed.view(),
                d_bf16.view(),
                layer.w3.view(),
                d_up.view(),
            )?;
            ops::vit_swiglu(
                backend.as_ref(),
                ffn_elems,
                d_gate.view(),
                d_up.view(),
                d_gate.view(),
            )?;
            ops::linear_bf16(
                backend.as_ref(),
                LinearArgs {
                    rows: n_patches,
                    in_dim: inter,
                    out_dim: h,
                },
                d_gate.view(),
                d_bf16.view(),
                layer.w2.view(),
                d_proj.view(),
            )?;
            ops::add_f32(
                backend.as_ref(),
                x_elems,
                d_x.view(),
                d_proj.view(),
                d_x.view(),
            )?;
        }

        // 4. Optional `pre_mm_projector_norm` (using text `norm_eps`).
        if let Some(pre_norm) = &self.pre_mm_norm {
            ops::rmsnorm_bf16(
                backend.as_ref(),
                NormArgs {
                    rows: n_patches,
                    dim: h,
                    eps: self.text_norm_eps,
                },
                d_x.view(),
                pre_norm.view(),
                d_x.view(),
            )?;
        }

        // 5. Channel-major `m x m` patch merger + projection to `h`.
        let d_merged = alloc_tagged(backend, tag, nm * u64::from(merge_in_dim) * 4)?;
        let d_merge_out = alloc_tagged(backend, tag, nm * u64::from(h) * 4)?;
        let d_adapter_h = alloc_tagged(backend, tag, nm * u64::from(td) * 4)?;
        let d_out = alloc_tagged(backend, tag, nm * u64::from(td) * 4)?;

        ops::vit_patch_merge(
            backend.as_ref(),
            VitMergeArgs {
                grid_h,
                grid_w,
                dim: h,
                merge: m,
            },
            d_x.view(),
            d_merged.view(),
        )?;
        ops::linear_bf16(
            backend.as_ref(),
            LinearArgs {
                rows: n_merged,
                in_dim: merge_in_dim,
                out_dim: h,
            },
            d_merged.view(),
            d_bf16.view(),
            self.merge_proj.view(),
            d_merge_out.view(),
        )?;

        // 6. Vision-language adapter (`w_in -> GELU(tanh) -> w_out`).
        ops::linear_bf16(
            backend.as_ref(),
            LinearArgs {
                rows: n_merged,
                in_dim: h,
                out_dim: td,
            },
            d_merge_out.view(),
            d_bf16.view(),
            self.adapter_w_in.view(),
            d_adapter_h.view(),
        )?;
        ops::vit_gelu(
            backend.as_ref(),
            n_merged * td,
            v.projector_gelu_tanh_approximate,
            d_adapter_h.view(),
            d_adapter_h.view(),
        )?;
        ops::linear_bf16(
            backend.as_ref(),
            LinearArgs {
                rows: n_merged,
                in_dim: td,
                out_dim: td,
            },
            d_adapter_h.view(),
            d_bf16.view(),
            self.adapter_w_out.view(),
            d_out.view(),
        )?;

        // Sync before dropping temporary per-image buffers still referenced by queued kernels.
        backend.sync()?;
        Ok(d_out)
    }
}

/// Permutes `patch_conv.weight` from `[out, C, Y, X]` (checkpoint layout) to
/// `[out, Y, X, C]` (`shiso-vision` patch packing layout) in BF16 and uploads it.
fn upload_permuted_patch_conv(
    backend: &Arc<dyn Backend>,
    tag: MemTag,
    raw_bf16: &[u8],
    v: &VisionConfig,
) -> CoreResult<DeviceBuffer> {
    let out_c = v.hidden_size as usize;
    let ch = v.num_channels as usize;
    let ps = v.patch_size as usize;
    let patch_dim = ch * ps * ps;
    let expected = out_c * patch_dim * 2;
    if raw_bf16.len() != expected {
        return Err(CoreError::ShapeMismatch {
            field: "vision_encoder.patch_conv.weight",
            expected: expected as u64,
            got: raw_bf16.len() as u64,
        });
    }
    let mut permuted = vec![0u8; expected];
    for o in 0..out_c {
        for c in 0..ch {
            for y in 0..ps {
                for x in 0..ps {
                    let src_idx = ((o * ch + c) * ps + y) * ps + x;
                    let dst_idx = o * patch_dim + (y * ps + x) * ch + c;
                    permuted[dst_idx * 2] = raw_bf16[src_idx * 2];
                    permuted[dst_idx * 2 + 1] = raw_bf16[src_idx * 2 + 1];
                }
            }
        }
    }
    upload_staged_tagged(backend, tag, &permuted, 0..expected)
}

impl VisionTower for NemoChonkVisionTower {
    fn preprocess(&self) -> &PreprocessSpec {
        &self.preprocess
    }

    fn placement(&self) -> MediaPlacement {
        MediaPlacement::NEMOCHONK
    }

    fn out_hidden(&self) -> u32 {
        self.text_dim
    }

    fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    fn encode(
        &self,
        backend: &Arc<dyn Backend>,
        items: &[VisionItem],
    ) -> Result<EncodedRows, VisionError> {
        let m = self.config.spatial_merge_size;
        let mut parts = Vec::with_capacity(items.len());
        let mut grids = Vec::with_capacity(items.len());
        for item in items {
            let (t, grid_h, grid_w) = item.grid();
            if t != 1 {
                return Err(VisionError::Unsupported {
                    what: "nemochonk vision tower accepts still images only (temporal grid != 1)",
                });
            }
            let gh = u32::try_from(grid_h).map_err(|_| VisionError::Unsupported {
                what: "vision grid height exceeds u32",
            })?;
            let gw = u32::try_from(grid_w).map_err(|_| VisionError::Unsupported {
                what: "vision grid width exceeds u32",
            })?;
            let encoded = self
                .encode_image_patches(backend, item.as_flat(), gh, gw)
                .map_err(|source| VisionError::Encode {
                    step: "nemochonk vision encode",
                    source,
                })?;
            parts.push(encoded);
            grids.push(VisionGrid::new(1, gh / m, gw / m));
        }
        EncodedRows::gather(backend, &parts, grids, u64::from(self.text_dim) * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::VisionConfig;

    #[test]
    fn weight_bytes_matches_resident_bf16_tensors() {
        let mut cfg = NemoChonkConfig::from_json_str(super::super::config::tests::MINIMAL_PARAMS)
            .expect("parse minimal config");
        cfg.dim = 3072;
        cfg.vision = None;
        assert_eq!(NemoChonkVisionTower::weight_bytes(&cfg), 0);

        cfg.vision = Some(VisionConfig {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 30,
            num_attention_heads: 16,
            num_channels: 3,
            max_image_size: 1540,
            patch_size: 14,
            spatial_merge_size: 2,
            rope_theta: 10_000.0,
            add_pre_mm_projector_layer_norm: true,
            adapter_bias: false,
            projector_gelu_tanh_approximate: true,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        });
        assert_eq!(NemoChonkVisionTower::weight_bytes(&cfg), 3_339_231_232);
    }
}
