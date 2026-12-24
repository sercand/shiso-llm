//! Backend-neutral GPU kernel tests for the `nemochonk` kernel pack.
//!
//! Each case launches device kernels through [`shiso_core::Backend`] and
//! grades the output against an independent plain-Rust `f32` oracle.

#![expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::missing_panics_doc,
    reason = "kernel oracle tests compute synthetic reference fixtures over small shapes"
)]

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use shiso_core::{DeviceBuffer, Extent3, KernelArg, KernelRef, LaunchArgs, alloc};

use crate::harness::{Gpu, drain, f32_bytes, run};

/// Module name in the kernel registry.
pub const MODULE: &str = "nemochonk";

/// Every entry point exported by the `nemochonk` module.
pub const ENTRIES: &[&str] = &[
    "kernel_nemochonk_embed_wide_bf16",
    "kernel_nemochonk_wide_read_rmsnorm_bf16",
    "kernel_nemochonk_wide_write_f32",
    "kernel_nemochonk_rmsnorm_bf16",
    "kernel_nemochonk_layernorm_bf16",
    "kernel_nemochonk_f32_to_bf16",
    "kernel_nemochonk_clamped_relu2_f32",
    "kernel_nemochonk_linear_bf16",
    "kernel_nemochonk_gdp_conv1d_silu",
    "kernel_nemochonk_gdp_recurrence",
    "kernel_nemochonk_gdp_gated_rmsnorm_bf16",
    "kernel_nemochonk_idx_q_quant",
    "kernel_nemochonk_idx_k_cache_write",
    "kernel_nemochonk_idx_scores",
    "kernel_nemochonk_idx_topk_select",
    "kernel_nemochonk_mqa_fp8_kv_write",
    "kernel_nemochonk_mqa_fp8_attn",
    "kernel_nemochonk_moe_route_sigmoid_bias",
    "kernel_nemochonk_moe_plan_groups",
    "kernel_nemochonk_moe_mxfp4_w1",
    "kernel_nemochonk_moe_mxfp4_w1_grouped",
    "kernel_nemochonk_moe_mxfp4_w2",
    "kernel_nemochonk_moe_mxfp4_w2_grouped",
    "kernel_nemochonk_moe_reduce_topk",
    "kernel_nemochonk_argmax_f32",
    "kernel_nemochonk_embed_f32",
    "kernel_nemochonk_repeat_wide_streams",
    "kernel_nemochonk_mtp_fuse_norm",
    "kernel_nemochonk_add_f32",
    "kernel_nemochonk_add3_f32",
    "kernel_nemochonk_suppress_logits_f32",
    "kernel_nemochonk_mqa_bf16_kv_write",
    "kernel_nemochonk_mqa_bf16_attn",
    "kernel_nemochonk_mqa_fp8_attn_splitk",
    "kernel_nemochonk_mqa_bf16_attn_splitk",
    "kernel_nemochonk_mqa_splitk_reduce",
    "kernel_nemochonk_mqa_sharedkv_splitk",
    "kernel_nemochonk_pack12",
    "kernel_nemochonk_pack8",
    "kernel_nemochonk_linear_p12",
    "kernel_nemochonk_linear_i8",
    "kernel_nemochonk_linear_p12_b16",
    "kernel_nemochonk_linear_i8_b16",
    "kernel_nemochonk_idx_topk_mb_init",
    "kernel_nemochonk_idx_topk_mb_hist1",
    "kernel_nemochonk_idx_topk_mb_thresh",
    "kernel_nemochonk_idx_topk_mb_pass2",
    "kernel_nemochonk_idx_topk_mb_pass3",
    "kernel_nemochonk_vit_rope2d",
    "kernel_nemochonk_vit_attn",
    "kernel_nemochonk_vit_swiglu",
    "kernel_nemochonk_vit_patch_merge",
    "kernel_nemochonk_vit_gelu",
];

// ---- scalar reference helpers ----------------------------------------------

fn f32_to_bf16_rn(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn e4m3_to_f32(b: u8) -> f32 {
    let e = (b >> 3) & 0xF;
    let m = b & 7;
    let v = if e == 0 {
        f32::from(m) * 0.001_953_125
    } else if e == 15 && m == 7 {
        0.0
    } else {
        (1.0 + f32::from(m) * 0.125) * 2.0_f32.powi(i32::from(e) - 7)
    };
    if (b & 0x80) != 0 { -v } else { v }
}

fn f32_to_e4m3(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mut ax = x.abs();
    if ax <= 0.0 || ax.is_nan() {
        return sign;
    }
    if ax > 448.0 {
        ax = 448.0;
    }
    let abits = ax.to_bits();
    let exp_f32 = ((abits >> 23) & 0xFF) as i32 - 127;
    let mant_f32 = abits & 0x7F_FFFF;
    if exp_f32 < -6 {
        let m = (ax * 512.0).round_ties_even() as i32;
        if m <= 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    let mut e4 = exp_f32 + 7;
    let lsb = (mant_f32 >> 20) & 1;
    let rounded = mant_f32 + (0x7_FFFF + lsb);
    let mut m3 = rounded >> 20;
    if m3 == 8 {
        m3 = 0;
        e4 += 1;
    }
    if e4 > 15 || (e4 == 15 && m3 >= 7) {
        e4 = 15;
        m3 = 6;
    }
    sign | ((e4 as u8) << 3) | (m3 as u8)
}

fn ue8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        0.0
    } else if b == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(b) << 23)
    }
}

fn pow2_ceil_scale(amax: f32, amax_floor: f32) -> f32 {
    let m = amax.max(amax_floor);
    let raw = m / 448.0;
    if raw <= 0.0 || raw.is_nan() {
        return 0.0;
    }
    let bits = (raw.to_bits().wrapping_add(0x007F_FFFF)) & 0x7F80_0000;
    f32::from_bits(bits)
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    let c = clamp_scale * (x / clamp_scale).tanh();
    let r = c.max(0.0);
    r * r
}

fn upload_bytes(gpu: &Gpu, bytes: &[u8]) -> DeviceBuffer {
    let buf = alloc(gpu.device(), bytes.len().max(4) as u64).expect("alloc");
    if !bytes.is_empty() {
        gpu.device().copy_h2d(buf.view(), bytes).expect("upload");
    }
    buf
}

fn read_bytes(gpu: &Gpu, buf: &DeviceBuffer) -> Vec<u8> {
    let mut out = vec![0u8; buf.len() as usize];
    gpu.device().copy_d2h(buf.view(), &mut out).expect("d2h");
    out
}

fn read_u16(gpu: &Gpu, buf: &DeviceBuffer) -> Vec<u16> {
    cast_slice(&read_bytes(gpu, buf)).to_vec()
}

fn read_i32(gpu: &Gpu, buf: &DeviceBuffer) -> Vec<i32> {
    cast_slice(&read_bytes(gpu, buf)).to_vec()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_ratio = 0.0_f32;
    let mut worst = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite value {g} at {i}");
        let allowed = tol + 1e-5 * w.abs();
        let ratio = (g - w).abs() / allowed;
        if ratio > max_ratio {
            max_ratio = ratio;
            worst = i;
        }
    }
    assert!(
        max_ratio <= 1.0,
        "{label}: err={} > allowed={} at index {worst} (got={}, want={})",
        (got[worst] - want[worst]).abs(),
        tol + 1e-5 * want[worst].abs(),
        got[worst],
        want[worst]
    );
}

// ---- ABI argument structs (mirrored in kernels/cuda/nemochonk/nemochonk.cu) -

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedWideArgs {
    rows: u32,
    hidden: u32,
    num_streams: u32,
}
const _: () = assert!(size_of::<EmbedWideArgs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WideReadArgs {
    rows: u32,
    hidden: u32,
    num_streams: u32,
    eps: f32,
}
const _: () = assert!(size_of::<WideReadArgs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WideWriteArgs {
    rows: u32,
    hidden: u32,
    num_streams: u32,
    has_extra: u32,
    max_forget: f32,
}
const _: () = assert!(size_of::<WideWriteArgs>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormArgs {
    rows: u32,
    dim: u32,
    eps: f32,
}
const _: () = assert!(size_of::<NormArgs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CountArgs {
    count: u32,
}
const _: () = assert!(size_of::<CountArgs>() == 4);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearArgs {
    rows: u32,
    in_dim: u32,
    out_dim: u32,
}
const _: () = assert!(size_of::<LinearArgs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClampedRelu2Args {
    count: u32,
    clamp_scale: f32,
}
const _: () = assert!(size_of::<ClampedRelu2Args>() == 8);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpConvArgs {
    rows: u32,
    channels: u32,
    kernel_size: u32,
}
const _: () = assert!(size_of::<GdpConvArgs>() == 12);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GdpRecurrenceArgs {
    rows: u32,
    n_heads: u32,
    qk_dim: u32,
    v_dim: u32,
    num_householder: u32,
    eps: f32,
    q_scale: f32,
}
const _: () = assert!(size_of::<GdpRecurrenceArgs>() == 28);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatedNormArgs {
    rows: u32,
    n_heads: u32,
    v_dim: u32,
    eps: f32,
}
const _: () = assert!(size_of::<GatedNormArgs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdxQQuantArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    weights_scale: f32,
    amax_floor: f32,
}
const _: () = assert!(size_of::<IdxQQuantArgs>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdxKCacheArgs {
    rows: u32,
    head_dim: u32,
    pos0: u32,
    kv_cap: u32,
    eps: f32,
    amax_floor: f32,
}
const _: () = assert!(size_of::<IdxKCacheArgs>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdxScoresArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    pos0: u32,
    score_stride: u32,
}
const _: () = assert!(size_of::<IdxScoresArgs>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdxTopkArgs {
    rows: u32,
    pos0: u32,
    score_stride: u32,
    topk: u32,
}
const _: () = assert!(size_of::<IdxTopkArgs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MqaKvWriteArgs {
    rows: u32,
    head_dim: u32,
    pos0: u32,
    kv_cap: u32,
    amax_floor: f32,
}
const _: () = assert!(size_of::<MqaKvWriteArgs>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MqaAttnArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    pos0: u32,
    topk: u32,
    scale: f32,
}
const _: () = assert!(size_of::<MqaAttnArgs>() == 24);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeRouteArgs {
    rows: u32,
    n_experts: u32,
    top_k: u32,
    routed_scale: f32,
}
const _: () = assert!(size_of::<MoeRouteArgs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoePlanArgs {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    max_items: u32,
}
const _: () = assert!(size_of::<MoePlanArgs>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeW1Args {
    rows: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
    clamp_scale: f32,
}
const _: () = assert!(size_of::<MoeW1Args>() == 20);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeW2Args {
    rows: u32,
    top_k: u32,
    in_dim: u32,
    out_dim: u32,
}
const _: () = assert!(size_of::<MoeW2Args>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgmaxArgs {
    rows: u32,
    vocab: u32,
}
const _: () = assert!(size_of::<ArgmaxArgs>() == 8);

// ---- 1. wide residual stream kernels ---------------------------------------

/// Verifies `embed_wide_bf16`, `wide_read_rmsnorm_bf16`, and `wide_write_f32`
/// (with and without an extra addend) against an exact Rust oracle.
pub fn wide_residual_matches_oracle(gpu: &Gpu) {
    let rows = 3usize;
    let hidden = 96usize;
    let num_streams = 3usize;
    let vocab = 16usize;
    let eps = 1e-5_f32;
    let max_forget = 0.1_f32;

    let tokens = [3u32, 0, 11];
    let embed: Vec<u16> = (0..vocab * hidden)
        .map(|i| f32_to_bf16_rn(((i as f32) * 0.13).sin() * 1.4))
        .collect();
    let read_logit: Vec<u16> = [0.2_f32, -0.7, 1.1]
        .into_iter()
        .map(f32_to_bf16_rn)
        .collect();
    let write_logit: Vec<u16> = [-0.4_f32, 0.8, 0.1]
        .into_iter()
        .map(f32_to_bf16_rn)
        .collect();
    let ret_logit: Vec<u16> = [6.9_f32, 2.0, -0.5]
        .into_iter()
        .map(f32_to_bf16_rn)
        .collect();
    let norm_w: Vec<u16> = (0..hidden)
        .map(|i| f32_to_bf16_rn(0.8 + ((i as f32) * 0.19).cos() * 0.3))
        .collect();
    let update: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i as f32) * 0.23).cos() * 0.7)
        .collect();
    let extra: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i as f32) * 0.11).sin() * 0.4)
        .collect();

    // Oracle: embed -> wide_write (with extra) -> wide_read_rmsnorm -> wide_write (no extra).
    let mut want_streams = vec![0.0_f32; rows * num_streams * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        for s in 0..num_streams {
            for d in 0..hidden {
                want_streams[(r * num_streams + s) * hidden + d] =
                    bf16_to_f32(embed[tok as usize * hidden + d]);
            }
        }
    }
    for r in 0..rows {
        for s in 0..num_streams {
            let ws = 2.0 * sigmoid(bf16_to_f32(write_logit[s]));
            let rs = 1.0 - max_forget * sigmoid(-bf16_to_f32(ret_logit[s]));
            for d in 0..hidden {
                let u = update[r * hidden + d] + extra[r * hidden + d];
                let slot = &mut want_streams[(r * num_streams + s) * hidden + d];
                *slot = *slot * rs + u * ws;
            }
        }
    }
    let mut want_read = vec![0.0_f32; rows * hidden];
    let factors: Vec<f32> = read_logit
        .iter()
        .map(|&b| sigmoid(bf16_to_f32(b)))
        .collect();
    for r in 0..rows {
        let mut mix = vec![0.0_f32; hidden];
        for s in 0..num_streams {
            for d in 0..hidden {
                mix[d] += factors[s] * want_streams[(r * num_streams + s) * hidden + d];
            }
        }
        let inv = 1.0 / (mix.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + eps).sqrt();
        for d in 0..hidden {
            want_read[r * hidden + d] = mix[d] * inv * bf16_to_f32(norm_w[d]);
        }
    }
    let mut want_streams2 = want_streams.clone();
    for r in 0..rows {
        for s in 0..num_streams {
            let ws = 2.0 * sigmoid(bf16_to_f32(write_logit[s]));
            let rs = 1.0 - max_forget * sigmoid(-bf16_to_f32(ret_logit[s]));
            for d in 0..hidden {
                let u = update[r * hidden + d];
                let slot = &mut want_streams2[(r * num_streams + s) * hidden + d];
                *slot = *slot * rs + u * ws;
            }
        }
    }

    let d_tokens = upload_bytes(gpu, cast_slice(&tokens));
    let d_embed = upload_bytes(gpu, cast_slice(&embed));
    let d_rlogit = upload_bytes(gpu, cast_slice(&read_logit));
    let d_wlogit = upload_bytes(gpu, cast_slice(&write_logit));
    let d_retlogit = upload_bytes(gpu, cast_slice(&ret_logit));
    let d_norm_w = upload_bytes(gpu, cast_slice(&norm_w));
    let d_update = upload_bytes(gpu, &f32_bytes(&update));
    let d_extra = upload_bytes(gpu, &f32_bytes(&extra));
    let d_streams = alloc(gpu.device(), (want_streams.len() * 4) as u64).expect("alloc streams");
    let d_read = alloc(gpu.device(), (want_read.len() * 4) as u64).expect("alloc read");

    let e_args = EmbedWideArgs {
        rows: rows as u32,
        hidden: hidden as u32,
        num_streams: num_streams as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_embed_wide_bf16"),
        &LaunchArgs::new(
            Extent3::new((hidden as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&e_args)),
                KernelArg::Buffer(d_tokens.view()),
                KernelArg::Buffer(d_embed.view()),
                KernelArg::Buffer(d_streams.view()),
            ],
        ),
    );
    let w_args = WideWriteArgs {
        rows: rows as u32,
        hidden: hidden as u32,
        num_streams: num_streams as u32,
        has_extra: 1,
        max_forget,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_wide_write_f32"),
        &LaunchArgs::new(
            Extent3::new((hidden as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&w_args)),
                KernelArg::Buffer(d_streams.view()),
                KernelArg::Buffer(d_update.view()),
                KernelArg::Buffer(d_extra.view()),
                KernelArg::Buffer(d_wlogit.view()),
                KernelArg::Buffer(d_retlogit.view()),
            ],
        ),
    );
    let r_args = WideReadArgs {
        rows: rows as u32,
        hidden: hidden as u32,
        num_streams: num_streams as u32,
        eps,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_wide_read_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(rows as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&r_args)),
                KernelArg::Buffer(d_streams.view()),
                KernelArg::Buffer(d_rlogit.view()),
                KernelArg::Buffer(d_norm_w.view()),
                KernelArg::Buffer(d_read.view()),
            ],
        ),
    );
    drain(gpu);
    assert_close(
        &gpu.read_f32(&d_streams),
        &want_streams,
        1e-5,
        "wide_write_extra",
    );
    assert_close(
        &gpu.read_f32(&d_read),
        &want_read,
        1e-5,
        "wide_read_rmsnorm",
    );

    let w_args2 = WideWriteArgs {
        has_extra: 0,
        ..w_args
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_wide_write_f32"),
        &LaunchArgs::new(
            Extent3::new((hidden as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&w_args2)),
                KernelArg::Buffer(d_streams.view()),
                KernelArg::Buffer(d_update.view()),
                KernelArg::Buffer(d_update.view()),
                KernelArg::Buffer(d_wlogit.view()),
                KernelArg::Buffer(d_retlogit.view()),
            ],
        ),
    );
    drain(gpu);
    assert_close(
        &gpu.read_f32(&d_streams),
        &want_streams2,
        1e-5,
        "wide_write_plain",
    );
}

// ---- 2. standalone norms, casts, activations, bf16 linear, argmax ----------

/// Verifies `rmsnorm_bf16`, `layernorm_bf16`, `f32_to_bf16`, `clamped_relu2_f32`,
/// `linear_bf16` (aligned vectorized + odd fallback), and `argmax_f32`.
pub fn norms_linear_and_argmax_match_oracle(gpu: &Gpu) {
    let rows = 5usize;
    let dim = 80usize;
    let eps = 1e-6_f32;
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| ((i as f32) * 0.17).sin() * 3.0 - 0.5)
        .collect();
    let w: Vec<u16> = (0..dim)
        .map(|i| f32_to_bf16_rn(0.9 + ((i as f32) * 0.09).cos() * 0.25))
        .collect();
    let b: Vec<u16> = (0..dim)
        .map(|i| f32_to_bf16_rn(((i as f32) * 0.29).sin() * 0.15))
        .collect();

    let mut want_rms = vec![0.0_f32; rows * dim];
    let mut want_ln = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let inv_rms = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / dim as f32 + eps).sqrt();
        let mean = xr.iter().sum::<f32>() / dim as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let rstd = 1.0 / (var + eps).sqrt();
        for d in 0..dim {
            want_rms[r * dim + d] = xr[d] * inv_rms * bf16_to_f32(w[d]);
            want_ln[r * dim + d] = (xr[d] - mean) * rstd * bf16_to_f32(w[d]) + bf16_to_f32(b[d]);
        }
    }
    let want_bf16: Vec<u16> = x.iter().map(|&v| f32_to_bf16_rn(v)).collect();
    let clamp_scale = 16.0_f32;
    let want_relu2: Vec<f32> = x
        .iter()
        .map(|&v| clamped_relu2(v * 6.0, clamp_scale))
        .collect();

    let d_x = upload_bytes(gpu, &f32_bytes(&x));
    let d_x6 = upload_bytes(
        gpu,
        &f32_bytes(&x.iter().map(|v| v * 6.0).collect::<Vec<_>>()),
    );
    let d_w = upload_bytes(gpu, cast_slice(&w));
    let d_b = upload_bytes(gpu, cast_slice(&b));
    let d_rms = alloc(gpu.device(), (want_rms.len() * 4) as u64).expect("alloc");
    let d_ln = alloc(gpu.device(), (want_ln.len() * 4) as u64).expect("alloc");
    let d_bf16 = alloc(gpu.device(), (want_bf16.len() * 2) as u64).expect("alloc");
    let d_relu2 = alloc(gpu.device(), (want_relu2.len() * 4) as u64).expect("alloc");

    let n_args = NormArgs {
        rows: rows as u32,
        dim: dim as u32,
        eps,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(rows as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&n_args)),
                KernelArg::Buffer(d_x.view()),
                KernelArg::Buffer(d_w.view()),
                KernelArg::Buffer(d_rms.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_layernorm_bf16"),
        &LaunchArgs::new(
            Extent3::linear(rows as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&n_args)),
                KernelArg::Buffer(d_x.view()),
                KernelArg::Buffer(d_w.view()),
                KernelArg::Buffer(d_b.view()),
                KernelArg::Buffer(d_ln.view()),
            ],
        ),
    );
    let c_args = CountArgs {
        count: x.len() as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_f32_to_bf16"),
        &LaunchArgs::new(
            Extent3::linear((x.len() as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&c_args)),
                KernelArg::Buffer(d_x.view()),
                KernelArg::Buffer(d_bf16.view()),
            ],
        ),
    );
    let cr_args = ClampedRelu2Args {
        count: x.len() as u32,
        clamp_scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_clamped_relu2_f32"),
        &LaunchArgs::new(
            Extent3::linear((x.len() as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&cr_args)),
                KernelArg::Buffer(d_x6.view()),
                KernelArg::Buffer(d_relu2.view()),
            ],
        ),
    );
    drain(gpu);
    assert_close(&gpu.read_f32(&d_rms), &want_rms, 1e-5, "rmsnorm_bf16");
    assert_close(&gpu.read_f32(&d_ln), &want_ln, 1e-5, "layernorm_bf16");
    assert_eq!(read_u16(gpu, &d_bf16), want_bf16, "f32_to_bf16 exact bits");
    assert_close(&gpu.read_f32(&d_relu2), &want_relu2, 1e-4, "clamped_relu2");

    // Test linear_bf16 on both 128-bit vectorized shape (in_dim=264, rows=6) and unaligned shape (in_dim=37, rows=3).
    for &(l_rows, in_dim, out_dim, label) in &[
        (6usize, 264usize, 19usize, "linear_bf16_vec"),
        (3usize, 37usize, 13usize, "linear_bf16_scalar"),
    ] {
        let lx: Vec<f32> = (0..l_rows * in_dim)
            .map(|i| ((i as f32) * 0.11).sin() * 0.7)
            .collect();
        let lw: Vec<u16> = (0..out_dim * in_dim)
            .map(|i| f32_to_bf16_rn(((i as f32) * 0.07).cos() * 0.5))
            .collect();
        let mut want = vec![0.0_f32; l_rows * out_dim];
        for r in 0..l_rows {
            for o in 0..out_dim {
                let mut acc = 0.0_f32;
                for k in 0..in_dim {
                    acc += lx[r * in_dim + k] * bf16_to_f32(lw[o * in_dim + k]);
                }
                want[r * out_dim + o] = acc;
            }
        }
        let d_lx = upload_bytes(gpu, &f32_bytes(&lx));
        let d_lw = upload_bytes(gpu, cast_slice(&lw));
        let d_lo = alloc(gpu.device(), (want.len() * 4) as u64).expect("alloc");
        let la = LinearArgs {
            rows: l_rows as u32,
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
        };
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_linear_bf16"),
            &LaunchArgs::new(
                Extent3::new((out_dim as u32).div_ceil(4), (l_rows as u32).div_ceil(4), 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&la)),
                    KernelArg::Buffer(d_lx.view()),
                    KernelArg::Buffer(d_lw.view()),
                    KernelArg::Buffer(d_lo.view()),
                ],
            ),
        );
        drain(gpu);
        assert_close(&gpu.read_f32(&d_lo), &want, 1e-4, label);
    }

    // Argmax with ties (lowest index wins) and NaN/non-finite handling.
    let vocab = 600usize;
    let mut logits = vec![-5.0_f32; 3 * vocab];
    logits[123] = 9.25;
    logits[456] = 9.25; // tie -> 123 must win
    logits[vocab + 511] = f32::NAN;
    logits[vocab + 317] = -100.0; // all others -5.0, so 0 wins on row 1!
    for v in &mut logits[vocab..2 * vocab] {
        *v = -10.0;
    }
    logits[vocab + 511] = f32::NAN;
    logits[vocab + 317] = -2.5;
    for v in &mut logits[2 * vocab..3 * vocab] {
        *v = f32::NAN;
    }
    let d_logits = upload_bytes(gpu, &f32_bytes(&logits));
    let d_picks = alloc(gpu.device(), 3 * 4).expect("alloc");
    let aa = ArgmaxArgs {
        rows: 3,
        vocab: vocab as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_argmax_f32"),
        &LaunchArgs::new(
            Extent3::linear(3),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&aa)),
                KernelArg::Buffer(d_logits.view()),
                KernelArg::Buffer(d_picks.view()),
            ],
        ),
    );
    drain(gpu);
    assert_eq!(read_i32(gpu, &d_picks), vec![123, 317, -1], "argmax_f32");
}

// ---- 3. Gated DeltaProduct (GDP) kernels -----------------------------------

/// Verifies `gdp_conv1d_silu`, `gdp_recurrence` (multi-Householder=3, including
/// prefill vs step-by-step decode equivalence), and `gdp_gated_rmsnorm_bf16`
/// (`norm_before_gate = false`).
pub fn gdp_kernels_match_oracle(gpu: &Gpu) {
    // 3a. Causal width-4 depthwise conv1d + SiLU (prefill 6 tokens vs split 4 + 2).
    let rows = 6usize;
    let channels = 48usize;
    let k_size = 4usize;
    let conv_x: Vec<f32> = (0..rows * channels)
        .map(|i| ((i as f32) * 0.19).sin() * 0.9)
        .collect();
    let conv_w: Vec<u16> = (0..channels * k_size)
        .map(|i| f32_to_bf16_rn(((i as f32) * 0.27).cos() * 0.4))
        .collect();
    let mut want_conv = vec![0.0_f32; rows * channels];
    let mut want_cstate = vec![0.0_f32; (k_size - 1) * channels];
    for c in 0..channels {
        let mut st = [0.0_f32; 3];
        for t in 0..rows {
            let xv = conv_x[t * channels + c];
            let acc = st[0] * bf16_to_f32(conv_w[c * 4])
                + st[1] * bf16_to_f32(conv_w[c * 4 + 1])
                + st[2] * bf16_to_f32(conv_w[c * 4 + 2])
                + xv * bf16_to_f32(conv_w[c * 4 + 3]);
            want_conv[t * channels + c] = silu(acc);
            st[0] = st[1];
            st[1] = st[2];
            st[2] = xv;
        }
        for l in 0..3 {
            want_cstate[l * channels + c] = st[l];
        }
    }

    let d_cx = upload_bytes(gpu, &f32_bytes(&conv_x));
    let d_cw = upload_bytes(gpu, cast_slice(&conv_w));
    let d_cs = upload_bytes(gpu, &f32_bytes(&vec![0.0_f32; 3 * channels]));
    let d_co = alloc(gpu.device(), (want_conv.len() * 4) as u64).expect("alloc");
    let ca = GdpConvArgs {
        rows: rows as u32,
        channels: channels as u32,
        kernel_size: k_size as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu"),
        &LaunchArgs::new(
            Extent3::linear((channels as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca)),
                KernelArg::Buffer(d_cx.view()),
                KernelArg::Buffer(d_cw.view()),
                KernelArg::Buffer(d_cs.view()),
                KernelArg::Buffer(d_co.view()),
            ],
        ),
    );
    drain(gpu);
    assert_close(&gpu.read_f32(&d_co), &want_conv, 1e-5, "gdp_conv1d_silu");
    assert_close(&gpu.read_f32(&d_cs), &want_cstate, 1e-6, "gdp_conv1d_state");

    // Also run split 4 + 2 tokens and confirm exact state continuity.
    let d_cs2 = upload_bytes(gpu, &f32_bytes(&vec![0.0_f32; 3 * channels]));
    let d_co2 = alloc(gpu.device(), (want_conv.len() * 4) as u64).expect("alloc");
    let ca1 = GdpConvArgs { rows: 4, ..ca };
    let ca2 = GdpConvArgs { rows: 2, ..ca };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu"),
        &LaunchArgs::new(
            Extent3::linear((channels as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca1)),
                KernelArg::Buffer(d_cx.slice(0, (4 * channels * 4) as u64).expect("slice")),
                KernelArg::Buffer(d_cw.view()),
                KernelArg::Buffer(d_cs2.view()),
                KernelArg::Buffer(d_co2.slice(0, (4 * channels * 4) as u64).expect("slice")),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_conv1d_silu"),
        &LaunchArgs::new(
            Extent3::linear((channels as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca2)),
                KernelArg::Buffer(
                    d_cx.slice((4 * channels * 4) as u64, (2 * channels * 4) as u64)
                        .expect("slice"),
                ),
                KernelArg::Buffer(d_cw.view()),
                KernelArg::Buffer(d_cs2.view()),
                KernelArg::Buffer(
                    d_co2
                        .slice((4 * channels * 4) as u64, (2 * channels * 4) as u64)
                        .expect("slice"),
                ),
            ],
        ),
    );
    drain(gpu);
    assert_eq!(
        gpu.read_f32(&d_co2),
        gpu.read_f32(&d_co),
        "gdp_conv split bit-exact"
    );
    assert_eq!(
        gpu.read_f32(&d_cs2),
        gpu.read_f32(&d_cs),
        "gdp_conv state bit-exact"
    );

    // 3b. Multi-Householder (U=3) delta-rule recurrence.
    let n_heads = 3usize;
    let qk_dim = 128usize;
    let v_dim = 64usize;
    let num_hh = 3usize;
    let eps = 1e-6_f32;
    let q_scale = (qk_dim as f32).powf(-0.5);

    let q: Vec<f32> = (0..rows * n_heads * qk_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 0.6)
        .collect();
    let k: Vec<f32> = (0..rows * n_heads * num_hh * qk_dim)
        .map(|i| ((i as f32) * 0.17).cos() * 0.6)
        .collect();
    let v: Vec<f32> = (0..rows * n_heads * num_hh * v_dim)
        .map(|i| ((i as f32) * 0.23).sin() * 0.8)
        .collect();
    let decay_in: Vec<f32> = (0..rows * n_heads)
        .map(|i| ((i as f32) * 0.31).cos() * 0.5)
        .collect();
    let beta_in: Vec<f32> = (0..rows * n_heads * num_hh)
        .map(|i| ((i as f32) * 0.43).sin() * 1.2)
        .collect();
    let a_log: Vec<u16> = [-1.5_f32, -0.8, -2.1]
        .into_iter()
        .map(f32_to_bf16_rn)
        .collect();
    let dt_bias: Vec<u16> = [0.3_f32, -0.2, 0.7]
        .into_iter()
        .map(f32_to_bf16_rn)
        .collect();

    let mut want_state = vec![0.0_f32; n_heads * v_dim * qk_dim];
    let mut want_out = vec![0.0_f32; rows * n_heads * v_dim];
    for h in 0..n_heads {
        let neg_exp_a = -bf16_to_f32(a_log[h]).exp();
        let bias_h = bf16_to_f32(dt_bias[h]);
        for t in 0..rows {
            let decay = (neg_exp_a * softplus(decay_in[t * n_heads + h] + bias_h)).exp();
            for vr in 0..v_dim {
                let s_off = (h * v_dim + vr) * qk_dim;
                for c in 0..qk_dim {
                    want_state[s_off + c] *= decay;
                }
            }
            for u in 0..num_hh {
                let k_off = ((t * n_heads + h) * num_hh + u) * qk_dim;
                let kr = &k[k_off..k_off + qk_dim];
                let k_inv = 1.0 / (kr.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                let beta = sigmoid(beta_in[(t * n_heads + h) * num_hh + u]);
                for vr in 0..v_dim {
                    let s_off = (h * v_dim + vr) * qk_dim;
                    let mut pred = 0.0_f32;
                    for c in 0..qk_dim {
                        pred += want_state[s_off + c] * (kr[c] * k_inv);
                    }
                    let v_val = v[((t * n_heads + h) * num_hh + u) * v_dim + vr];
                    let delta = beta * (v_val - pred);
                    for c in 0..qk_dim {
                        want_state[s_off + c] += delta * (kr[c] * k_inv);
                    }
                }
            }
            let q_off = (t * n_heads + h) * qk_dim;
            let qr = &q[q_off..q_off + qk_dim];
            let q_inv = (1.0 / (qr.iter().map(|x| x * x).sum::<f32>() + eps).sqrt()) * q_scale;
            for vr in 0..v_dim {
                let s_off = (h * v_dim + vr) * qk_dim;
                let mut o = 0.0_f32;
                for c in 0..qk_dim {
                    o += want_state[s_off + c] * (qr[c] * q_inv);
                }
                want_out[(t * n_heads + h) * v_dim + vr] = o;
            }
        }
    }

    let d_q = upload_bytes(gpu, &f32_bytes(&q));
    let d_k = upload_bytes(gpu, &f32_bytes(&k));
    let d_v = upload_bytes(gpu, &f32_bytes(&v));
    let d_dec = upload_bytes(gpu, &f32_bytes(&decay_in));
    let d_beta = upload_bytes(gpu, &f32_bytes(&beta_in));
    let d_alog = upload_bytes(gpu, cast_slice(&a_log));
    let d_dt = upload_bytes(gpu, cast_slice(&dt_bias));
    let d_state = upload_bytes(gpu, &f32_bytes(&vec![0.0_f32; want_state.len()]));
    let d_out = alloc(gpu.device(), (want_out.len() * 4) as u64).expect("alloc");

    let ra = GdpRecurrenceArgs {
        rows: rows as u32,
        n_heads: n_heads as u32,
        qk_dim: qk_dim as u32,
        v_dim: v_dim as u32,
        num_householder: num_hh as u32,
        eps,
        q_scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence"),
        &LaunchArgs::new(
            Extent3::new((v_dim as u32).div_ceil(4), n_heads as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&ra)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_k.view()),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_dec.view()),
                KernelArg::Buffer(d_beta.view()),
                KernelArg::Buffer(d_alog.view()),
                KernelArg::Buffer(d_dt.view()),
                KernelArg::Buffer(d_state.view()),
                KernelArg::Buffer(d_out.view()),
            ],
        ),
    );
    drain(gpu);
    let prefill_out = gpu.read_f32(&d_out);
    let prefill_state = gpu.read_f32(&d_state);
    assert_close(&prefill_out, &want_out, 1e-4, "gdp_recurrence_out");
    assert_close(&prefill_state, &want_state, 1e-4, "gdp_recurrence_state");

    // Step-by-step decode (rows=1 x 6) must match prefill bit-for-bit!
    let d_state_step = upload_bytes(gpu, &f32_bytes(&vec![0.0_f32; want_state.len()]));
    let d_out_step = alloc(gpu.device(), (want_out.len() * 4) as u64).expect("alloc");
    let ra1 = GdpRecurrenceArgs { rows: 1, ..ra };
    for t in 0..rows {
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_gdp_recurrence"),
            &LaunchArgs::new(
                Extent3::new((v_dim as u32).div_ceil(4), n_heads as u32, 1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&ra1)),
                    KernelArg::Buffer(
                        d_q.slice(
                            (t * n_heads * qk_dim * 4) as u64,
                            (n_heads * qk_dim * 4) as u64,
                        )
                        .expect("slice"),
                    ),
                    KernelArg::Buffer(
                        d_k.slice(
                            (t * n_heads * num_hh * qk_dim * 4) as u64,
                            (n_heads * num_hh * qk_dim * 4) as u64,
                        )
                        .expect("slice"),
                    ),
                    KernelArg::Buffer(
                        d_v.slice(
                            (t * n_heads * num_hh * v_dim * 4) as u64,
                            (n_heads * num_hh * v_dim * 4) as u64,
                        )
                        .expect("slice"),
                    ),
                    KernelArg::Buffer(
                        d_dec
                            .slice((t * n_heads * 4) as u64, (n_heads * 4) as u64)
                            .expect("slice"),
                    ),
                    KernelArg::Buffer(
                        d_beta
                            .slice(
                                (t * n_heads * num_hh * 4) as u64,
                                (n_heads * num_hh * 4) as u64,
                            )
                            .expect("slice"),
                    ),
                    KernelArg::Buffer(d_alog.view()),
                    KernelArg::Buffer(d_dt.view()),
                    KernelArg::Buffer(d_state_step.view()),
                    KernelArg::Buffer(
                        d_out_step
                            .slice(
                                (t * n_heads * v_dim * 4) as u64,
                                (n_heads * v_dim * 4) as u64,
                            )
                            .expect("slice"),
                    ),
                ],
            ),
        );
    }
    drain(gpu);
    assert_eq!(
        gpu.read_f32(&d_out_step),
        prefill_out,
        "gdp step vs prefill out"
    );
    assert_eq!(
        gpu.read_f32(&d_state_step),
        prefill_state,
        "gdp step vs prefill state"
    );

    // 3c. Gated grouped RMSNorm (norm_before_gate = false: RMSNorm(x * silu(gate)) * w).
    let gate: Vec<f32> = (0..rows * n_heads * v_dim)
        .map(|i| ((i as f32) * 0.29).cos() * 1.3)
        .collect();
    let gw: Vec<u16> = (0..n_heads * v_dim)
        .map(|i| f32_to_bf16_rn(0.75 + ((i as f32) * 0.11).sin() * 0.3))
        .collect();
    let mut want_gn = vec![0.0_f32; rows * n_heads * v_dim];
    for r in 0..rows {
        for h in 0..n_heads {
            let base = (r * n_heads + h) * v_dim;
            let mut ss = 0.0_f32;
            let mut xg = vec![0.0_f32; v_dim];
            for d in 0..v_dim {
                xg[d] = want_out[base + d] * silu(gate[base + d]);
                ss += xg[d] * xg[d];
            }
            let inv = 1.0 / (ss / v_dim as f32 + 1e-5_f32).sqrt();
            for d in 0..v_dim {
                want_gn[base + d] = xg[d] * inv * bf16_to_f32(gw[h * v_dim + d]);
            }
        }
    }
    let d_gate = upload_bytes(gpu, &f32_bytes(&gate));
    let d_gw = upload_bytes(gpu, cast_slice(&gw));
    let d_gn = alloc(gpu.device(), (want_gn.len() * 4) as u64).expect("alloc");
    let ga = GatedNormArgs {
        rows: rows as u32,
        n_heads: n_heads as u32,
        v_dim: v_dim as u32,
        eps: 1e-5,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_gdp_gated_rmsnorm_bf16"),
        &LaunchArgs::new(
            Extent3::new((n_heads as u32).div_ceil(4), rows as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&ga)),
                KernelArg::Buffer(d_out.view()),
                KernelArg::Buffer(d_gate.view()),
                KernelArg::Buffer(d_gw.view()),
                KernelArg::Buffer(d_gn.view()),
            ],
        ),
    );
    drain(gpu);
    assert_close(&gpu.read_f32(&d_gn), &want_gn, 1e-4, "gdp_gated_rmsnorm");
}

// ---- 4. DSA FP8 indexer & Sparse MQA FP8 attention -------------------------

/// Verifies `idx_q_quant`, `idx_k_cache_write`, `idx_scores`, `idx_topk_select`
/// (including dense `seq_len <= topk`, sparse `seq_len > topk`, and exact
/// lowest-index tie-breaking), `mqa_fp8_kv_write`, and `mqa_fp8_attn`.
pub fn dsa_indexer_and_sparse_mqa_match_oracle(gpu: &Gpu) {
    let total_seq = 24usize;
    let topk = 10usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let mqa_heads = 4usize;
    let head_dim = 256usize;
    let eps = 1e-6_f32;
    let amax_floor = 1e-10_f32;
    let weights_scale = (idx_dim as f32).powf(-0.5) * (idx_heads as f32).powf(-0.5);
    let attn_scale = (head_dim as f32).powf(-0.5);

    // 4a. Indexer K cache write (in two chunks: 16 + 8) + Q quant + causal scores + top-k.
    let idx_k: Vec<f32> = (0..total_seq * idx_dim)
        .map(|i| ((i as f32) * 0.13).sin() * 2.0)
        .collect();
    let idx_kn_w: Vec<u16> = (0..idx_dim)
        .map(|i| f32_to_bf16_rn(0.9 + ((i as f32) * 0.05).cos() * 0.2))
        .collect();
    let idx_kn_b: Vec<u16> = (0..idx_dim)
        .map(|i| f32_to_bf16_rn(((i as f32) * 0.11).sin() * 0.1))
        .collect();
    let idx_q: Vec<f32> = (0..total_seq * idx_heads * idx_dim)
        .map(|i| ((i as f32) * 0.19).cos() * 1.8)
        .collect();
    let idx_w: Vec<f32> = (0..total_seq * idx_heads)
        .map(|i| 0.5 + ((i as f32) * 0.29).sin() * 0.4)
        .collect();

    // Reference K cache.
    let k_stride = idx_dim + 4;
    let mut want_k_cache = vec![0u8; total_seq * k_stride];
    for t in 0..total_seq {
        let src = &idx_k[t * idx_dim..(t + 1) * idx_dim];
        let mean = src.iter().sum::<f32>() / idx_dim as f32;
        let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / idx_dim as f32;
        let rstd = 1.0 / (var + eps).sqrt();
        let mut normed = vec![0.0_f32; idx_dim];
        let mut amax = 0.0_f32;
        for d in 0..idx_dim {
            let y = (src[d] - mean) * rstd * bf16_to_f32(idx_kn_w[d]) + bf16_to_f32(idx_kn_b[d]);
            let y_bf16 = bf16_to_f32(f32_to_bf16_rn(y));
            normed[d] = y_bf16;
            amax = amax.max(y_bf16.abs());
        }
        let scale = pow2_ceil_scale(amax, amax_floor);
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        let dst = &mut want_k_cache[t * k_stride..(t + 1) * k_stride];
        for d in 0..idx_dim {
            dst[d] = f32_to_e4m3(normed[d] * inv);
        }
        dst[idx_dim..idx_dim + 4].copy_from_slice(&scale.to_le_bytes());
    }

    // Reference Q quant + scaled weights for the second chunk (pos0 = 16, rows = 8 -> seq_len 17..24 > topk=10).
    let pos0 = 16usize;
    let q_rows = total_seq - pos0;
    let q_slice = &idx_q[pos0 * idx_heads * idx_dim..];
    let w_slice = &idx_w[pos0 * idx_heads..];
    let mut want_q_fp8 = vec![0u8; q_rows * idx_heads * idx_dim];
    let mut want_w_out = vec![0.0_f32; q_rows * idx_heads];
    for r in 0..q_rows {
        for h in 0..idx_heads {
            let base = (r * idx_heads + h) * idx_dim;
            let amax = q_slice[base..base + idx_dim]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            let scale = pow2_ceil_scale(amax, amax_floor);
            let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            for d in 0..idx_dim {
                want_q_fp8[base + d] = f32_to_e4m3(q_slice[base + d] * inv);
            }
            want_w_out[r * idx_heads + h] = w_slice[r * idx_heads + h] * scale * weights_scale;
        }
    }

    // Reference causal scores and top-k indices.
    let mut want_scores = vec![0.0_f32; q_rows * total_seq];
    let mut want_topk = vec![-1i32; q_rows * topk];
    for r in 0..q_rows {
        let seq_len = pos0 + r + 1;
        for j in 0..seq_len {
            let kr = &want_k_cache[j * k_stride..(j + 1) * k_stride];
            let k_scale = f32::from_le_bytes(kr[idx_dim..idx_dim + 4].try_into().expect("4 bytes"));
            let mut tot = 0.0_f32;
            for h in 0..idx_heads {
                let qh = &want_q_fp8[(r * idx_heads + h) * idx_dim..][..idx_dim];
                let mut dot = 0.0_f32;
                for d in 0..idx_dim {
                    dot += e4m3_to_f32(qh[d]) * e4m3_to_f32(kr[d]);
                }
                tot += want_w_out[r * idx_heads + h] * dot.max(0.0) * k_scale;
            }
            want_scores[r * total_seq + j] = tot;
        }
        let mut pairs: Vec<(f32, usize)> = (0..seq_len)
            .map(|j| (want_scores[r * total_seq + j], j))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen: Vec<i32> = pairs
            .into_iter()
            .take(topk)
            .map(|(_, j)| j as i32)
            .collect();
        chosen.sort_unstable();
        want_topk[r * topk..(r + 1) * topk].copy_from_slice(&chosen);
    }

    let d_idx_k = upload_bytes(gpu, &f32_bytes(&idx_k));
    let d_kn_w = upload_bytes(gpu, cast_slice(&idx_kn_w));
    let d_kn_b = upload_bytes(gpu, cast_slice(&idx_kn_b));
    let d_k_cache = upload_bytes(gpu, &vec![0u8; total_seq * k_stride]);
    let d_q_slice = upload_bytes(gpu, &f32_bytes(q_slice));
    let d_w_slice = upload_bytes(gpu, &f32_bytes(w_slice));
    let d_q_fp8 = alloc(gpu.device(), want_q_fp8.len() as u64).expect("alloc");
    let d_w_out = alloc(gpu.device(), (want_w_out.len() * 4) as u64).expect("alloc");
    let d_scores = upload_bytes(gpu, &f32_bytes(&vec![0.0_f32; q_rows * total_seq]));
    let d_topk = alloc(gpu.device(), (q_rows * topk * 4) as u64).expect("alloc");

    // Write K cache in two passes (0..16, then 16..24).
    for &(start, count) in &[(0usize, 16usize), (16usize, 8usize)] {
        let ka = IdxKCacheArgs {
            rows: count as u32,
            head_dim: idx_dim as u32,
            pos0: start as u32,
            kv_cap: total_seq as u32,
            eps,
            amax_floor,
        };
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_idx_k_cache_write"),
            &LaunchArgs::new(
                Extent3::linear(count as u32),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&ka)),
                    KernelArg::Buffer(
                        d_idx_k
                            .slice((start * idx_dim * 4) as u64, (count * idx_dim * 4) as u64)
                            .expect("slice"),
                    ),
                    KernelArg::Buffer(d_kn_w.view()),
                    KernelArg::Buffer(d_kn_b.view()),
                    KernelArg::Buffer(d_k_cache.view()),
                ],
            ),
        );
    }
    let qa = IdxQQuantArgs {
        rows: q_rows as u32,
        n_heads: idx_heads as u32,
        head_dim: idx_dim as u32,
        weights_scale,
        amax_floor,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_q_quant"),
        &LaunchArgs::new(
            Extent3::new(idx_heads as u32, q_rows as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&qa)),
                KernelArg::Buffer(d_q_slice.view()),
                KernelArg::Buffer(d_w_slice.view()),
                KernelArg::Buffer(d_q_fp8.view()),
                KernelArg::Buffer(d_w_out.view()),
            ],
        ),
    );
    let sa = IdxScoresArgs {
        rows: q_rows as u32,
        n_heads: idx_heads as u32,
        head_dim: idx_dim as u32,
        pos0: pos0 as u32,
        score_stride: total_seq as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores"),
        &LaunchArgs::new(
            Extent3::new((total_seq as u32).div_ceil(16), q_rows as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&sa)),
                KernelArg::Buffer(d_q_fp8.view()),
                KernelArg::Buffer(d_w_out.view()),
                KernelArg::Buffer(d_k_cache.view()),
                KernelArg::Buffer(d_scores.view()),
            ],
        ),
    );
    let ta = IdxTopkArgs {
        rows: q_rows as u32,
        pos0: pos0 as u32,
        score_stride: total_seq as u32,
        topk: topk as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_select"),
        &LaunchArgs::new(
            Extent3::linear(q_rows as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ta)),
                KernelArg::Buffer(d_scores.view()),
                KernelArg::Buffer(d_topk.view()),
            ],
        ),
    );
    drain(gpu);

    assert_eq!(
        read_bytes(gpu, &d_q_fp8),
        want_q_fp8,
        "idx_q_quant fp8 bytes"
    );
    assert_close(
        &gpu.read_f32(&d_w_out),
        &want_w_out,
        1e-5,
        "idx_q_quant weights",
    );
    assert_close(&gpu.read_f32(&d_scores), &want_scores, 1e-4, "idx_scores");
    let got_topk = read_i32(gpu, &d_topk);
    for r in 0..q_rows {
        let mut g: Vec<i32> = got_topk[r * topk..(r + 1) * topk].to_vec();
        g.sort_unstable();
        assert_eq!(g, &want_topk[r * topk..(r + 1) * topk], "idx_topk row {r}");
    }

    // Dedicated tie-breaking + negative/zero/equal scores stress test for radix top-k.
    let tie_scores: Vec<f32> = vec![
        -0.0, 0.0, 2.0, 2.0, 2.0, -3.5, 5.0, 2.0, 5.0, 2.0, -1.0, 0.0, 2.0, 2.0,
    ];
    let d_ts = upload_bytes(gpu, &f32_bytes(&tie_scores));
    let d_tk = alloc(gpu.device(), 5 * 4).expect("alloc");
    let ta_tie = IdxTopkArgs {
        rows: 1,
        pos0: (tie_scores.len() - 1) as u32,
        score_stride: tie_scores.len() as u32,
        topk: 5,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_select"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ta_tie)),
                KernelArg::Buffer(d_ts.view()),
                KernelArg::Buffer(d_tk.view()),
            ],
        ),
    );
    drain(gpu);
    // Two 5.0s at [6, 8], then lowest three 2.0s at [2, 3, 4].
    assert_eq!(
        read_i32(gpu, &d_tk),
        vec![6, 8, 2, 3, 4],
        "idx_topk exact tie break"
    );

    // 4b. Sparse MQA FP8 KV cache write + attention (both dense seq<=topk and sparse seq>topk).
    let mqa_k: Vec<f32> = (0..total_seq * head_dim)
        .map(|i| ((i as f32) * 0.09).sin() * 1.5)
        .collect();
    let mqa_v: Vec<f32> = (0..total_seq * head_dim)
        .map(|i| ((i as f32) * 0.15).cos() * 1.2)
        .collect();
    let mqa_q: Vec<f32> = (0..total_seq * mqa_heads * head_dim)
        .map(|i| ((i as f32) * 0.21).sin() * 0.8)
        .collect();

    let row_bytes = 528usize;
    let mut want_kv = vec![0u8; total_seq * row_bytes];
    for t in 0..total_seq {
        let dst = &mut want_kv[t * row_bytes..(t + 1) * row_bytes];
        for (part, src_all) in [&mqa_k, &mqa_v].into_iter().enumerate() {
            let src = &src_all[t * head_dim..(t + 1) * head_dim];
            for g in 0..2 {
                let slice = &src[g * 128..(g + 1) * 128];
                let amax = slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                let sc = pow2_ceil_scale(amax, 0.0);
                let inv = if sc == 0.0 { 0.0 } else { 1.0 / sc };
                for d in 0..128 {
                    dst[part * head_dim + g * 128 + d] = f32_to_e4m3(slice[d] * inv);
                }
                let s_off = 512 + (part * 2 + g) * 4;
                dst[s_off..s_off + 4].copy_from_slice(&sc.to_le_bytes());
            }
        }
    }

    let d_mk = upload_bytes(gpu, &f32_bytes(&mqa_k));
    let d_mv = upload_bytes(gpu, &f32_bytes(&mqa_v));
    let d_mq = upload_bytes(gpu, &f32_bytes(&mqa_q));
    let d_kv = upload_bytes(gpu, &vec![0u8; total_seq * row_bytes]);
    let kva = MqaKvWriteArgs {
        rows: total_seq as u32,
        head_dim: head_dim as u32,
        pos0: 0,
        kv_cap: total_seq as u32,
        amax_floor: 0.0,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write"),
        &LaunchArgs::new(
            Extent3::linear(total_seq as u32),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&kva)),
                KernelArg::Buffer(d_mk.view()),
                KernelArg::Buffer(d_mv.view()),
                KernelArg::Buffer(d_kv.view()),
            ],
        ),
    );
    drain(gpu);
    assert_eq!(
        read_bytes(gpu, &d_kv),
        want_kv,
        "mqa_fp8_kv_write exact bytes"
    );

    let oracle_attn = |q_start: usize, n_rows: usize, indices: &[i32]| -> Vec<f32> {
        let mut out = vec![0.0_f32; n_rows * mqa_heads * head_dim];
        for r in 0..n_rows {
            let seq_len = q_start + r + 1;
            let dense = seq_len <= topk;
            let keys: Vec<usize> = if dense {
                (0..seq_len).collect()
            } else {
                indices[r * topk..(r + 1) * topk]
                    .iter()
                    .filter_map(|&idx| {
                        (idx >= 0 && (idx as usize) < seq_len).then_some(idx as usize)
                    })
                    .collect()
            };
            for h in 0..mqa_heads {
                let qr = &mqa_q[((q_start + r) * mqa_heads + h) * head_dim..][..head_dim];
                let mut scores = Vec::with_capacity(keys.len());
                for &j in &keys {
                    let kr = &want_kv[j * row_bytes..(j + 1) * row_bytes];
                    let sk0 = f32::from_le_bytes(kr[512..516].try_into().expect("4b"));
                    let sk1 = f32::from_le_bytes(kr[516..520].try_into().expect("4b"));
                    let d0: f32 = (0..128).map(|d| qr[d] * e4m3_to_f32(kr[d])).sum();
                    let d1: f32 = (0..128)
                        .map(|d| qr[128 + d] * e4m3_to_f32(kr[128 + d]))
                        .sum();
                    scores.push((d0 * sk0 + d1 * sk1) * attn_scale);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let dst = &mut out[(r * mqa_heads + h) * head_dim..][..head_dim];
                for (&j, &e) in keys.iter().zip(&exps) {
                    let p = e / sum;
                    let kr = &want_kv[j * row_bytes..(j + 1) * row_bytes];
                    let sv0 = f32::from_le_bytes(kr[520..524].try_into().expect("4b"));
                    let sv1 = f32::from_le_bytes(kr[524..528].try_into().expect("4b"));
                    for d in 0..128 {
                        dst[d] += p * sv0 * e4m3_to_f32(kr[256 + d]);
                        dst[128 + d] += p * sv1 * e4m3_to_f32(kr[384 + d]);
                    }
                }
            }
        }
        out
    };

    // Dense path: pos0 = 0, rows = 6 (seq_len 1..6 <= topk=10).
    let d_ao_dense = alloc(gpu.device(), (6 * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let aa_dense = MqaAttnArgs {
        rows: 6,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        pos0: 0,
        topk: topk as u32,
        scale: attn_scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, 6, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&aa_dense)),
                KernelArg::Buffer(d_mq.view()),
                KernelArg::Buffer(d_kv.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_ao_dense.view()),
            ],
        ),
    );
    // Sparse path: pos0 = 16, rows = 8 (seq_len 17..24 > topk=10) using GPU-selected `d_topk`.
    let d_ao_sparse =
        alloc(gpu.device(), (q_rows * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let aa_sparse = MqaAttnArgs {
        rows: q_rows as u32,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        pos0: pos0 as u32,
        topk: topk as u32,
        scale: attn_scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&aa_sparse)),
                KernelArg::Buffer(
                    d_mq.slice(
                        (pos0 * mqa_heads * head_dim * 4) as u64,
                        (q_rows * mqa_heads * head_dim * 4) as u64,
                    )
                    .expect("slice"),
                ),
                KernelArg::Buffer(d_kv.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_ao_sparse.view()),
            ],
        ),
    );
    drain(gpu);

    assert_close(
        &gpu.read_f32(&d_ao_dense),
        &oracle_attn(0, 6, &[]),
        1e-4,
        "mqa_fp8_attn_dense",
    );
    assert_close(
        &gpu.read_f32(&d_ao_sparse),
        &oracle_attn(pos0, q_rows, &got_topk),
        1e-4,
        "mqa_fp8_attn_sparse",
    );
}

// ---- 5. MoE routing & native packed MXFP4 routed experts -------------------

/// Verifies `moe_route_sigmoid_bias`, `moe_plan_groups`, direct and grouped
/// `moe_mxfp4_w1`/`moe_mxfp4_w2` (including bit-identity between direct and
/// grouped paths), and `moe_reduce_topk`.
pub fn moe_routing_and_mxfp4_experts_match_oracle(gpu: &Gpu) {
    let rows = 40usize;
    let n_experts = 16usize;
    let top_k = 4usize;
    let routed_scale = 3.16_f32;
    let in_dim = 64usize;
    let inter_dim = 96usize;
    let out_dim = 64usize;
    let clamp_scale = 16.0_f32;

    // Include an explicit tie on row 0 to verify lowest-expert-index tie-breaking.
    let mut router_logits: Vec<f32> = (0..rows * n_experts)
        .map(|i| ((i as f32) * 0.23).sin() * 2.5)
        .collect();
    let router_bias: Vec<f32> = (0..n_experts)
        .map(|e| ((e as f32) * 0.37).cos() * 0.2)
        .collect();
    // Force experts 2 and 7 on row 0 to tie at the top.
    router_logits[2] = 3.0;
    router_logits[7] = 3.0;
    let mut bias_tied = router_bias.clone();
    bias_tied[2] = 0.5;
    bias_tied[7] = 0.5;

    let mut want_ids = vec![0i32; rows * top_k];
    let mut want_wts = vec![0.0_f32; rows * top_k];
    for r in 0..rows {
        let mut cands: Vec<(f32, usize, f32)> = (0..n_experts)
            .map(|e| {
                let sc = sigmoid(router_logits[r * n_experts + e]);
                (sc + bias_tied[e], e, sc)
            })
            .collect();
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let sum: f32 = cands.iter().take(top_k).map(|x| x.2).sum();
        for k in 0..top_k {
            want_ids[r * top_k + k] = cands[k].1 as i32;
            want_wts[r * top_k + k] = cands[k].2 / sum * routed_scale;
        }
    }

    let d_rlogits = upload_bytes(gpu, &f32_bytes(&router_logits));
    let d_rbias = upload_bytes(gpu, &f32_bytes(&bias_tied));
    let d_ids = alloc(gpu.device(), (rows * top_k * 4) as u64).expect("alloc");
    let d_wts = alloc(gpu.device(), (rows * top_k * 4) as u64).expect("alloc");
    let rargs = MoeRouteArgs {
        rows: rows as u32,
        n_experts: n_experts as u32,
        top_k: top_k as u32,
        routed_scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_route_sigmoid_bias"),
        &LaunchArgs::new(
            Extent3::linear(rows as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&rargs)),
                KernelArg::Buffer(d_rlogits.view()),
                KernelArg::Buffer(d_rbias.view()),
                KernelArg::Buffer(d_ids.view()),
                KernelArg::Buffer(d_wts.view()),
            ],
        ),
    );
    drain(gpu);
    assert_eq!(read_i32(gpu, &d_ids), want_ids, "moe_route topk_ids");
    assert_close(
        &gpu.read_f32(&d_wts),
        &want_wts,
        1e-5,
        "moe_route topk_weights",
    );
    assert_eq!(
        want_ids[0], 2,
        "row 0 tie winner should be lower expert id 2"
    );
    assert_eq!(want_ids[1], 7, "row 0 tie runner-up should be expert id 7");

    // Synthetic MXFP4 weights + UE8M0 scales (including special exponents 0 and 255).
    let x: Vec<f32> = (0..rows * in_dim)
        .map(|i| ((i as f32) * 0.17).sin() * 0.8)
        .collect();
    let w1: Vec<u8> = (0..n_experts * inter_dim * (in_dim / 2))
        .map(|i| (((i * 7 + 3) & 0xF) | (((i * 11 + 5) & 0xF) << 4)) as u8)
        .collect();
    let s1: Vec<u8> = (0..n_experts * inter_dim * (in_dim / 32))
        .map(|i| match i % 19 {
            0 => 255, // NaN -> 0
            1 => 0,   // 2^-127
            _ => 124 + (i % 5) as u8,
        })
        .collect();
    let w2: Vec<u8> = (0..n_experts * out_dim * (inter_dim / 2))
        .map(|i| (((i * 5 + 1) & 0xF) | (((i * 13 + 2) & 0xF) << 4)) as u8)
        .collect();
    let s2: Vec<u8> = (0..n_experts * out_dim * (inter_dim / 32))
        .map(|i| 124 + (i % 5) as u8)
        .collect();

    let mxfp4_dot = |wr: &[u8], sr: &[u8], xr: &[f32]| -> f32 {
        let mut acc = 0.0_f32;
        for (b, &sb) in sr.iter().enumerate() {
            let sc = ue8m0_to_f32(sb);
            for i in 0..16 {
                let byte = wr[b * 16 + i];
                acc += xr[b * 32 + i * 2] * (E2M1_LUT[(byte & 0xF) as usize] * sc);
                acc += xr[b * 32 + i * 2 + 1] * (E2M1_LUT[(byte >> 4) as usize] * sc);
            }
        }
        acc
    };

    let total_pairs = rows * top_k;
    let mut want_act = vec![0.0_f32; total_pairs * inter_dim];
    let mut want_slots = vec![0.0_f32; total_pairs * out_dim];
    let mut want_out = vec![0.0_f32; rows * out_dim];
    for p in 0..total_pairs {
        let r = p / top_k;
        let e = want_ids[p] as usize;
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..inter_dim {
            let w_off = (e * inter_dim + o) * (in_dim / 2);
            let s_off = (e * inter_dim + o) * (in_dim / 32);
            let dot = mxfp4_dot(
                &w1[w_off..w_off + in_dim / 2],
                &s1[s_off..s_off + in_dim / 32],
                xr,
            );
            want_act[p * inter_dim + o] = clamped_relu2(dot, clamp_scale);
        }
        let ar = &want_act[p * inter_dim..(p + 1) * inter_dim];
        for o in 0..out_dim {
            let w_off = (e * out_dim + o) * (inter_dim / 2);
            let s_off = (e * out_dim + o) * (inter_dim / 32);
            want_slots[p * out_dim + o] = mxfp4_dot(
                &w2[w_off..w_off + inter_dim / 2],
                &s2[s_off..s_off + inter_dim / 32],
                ar,
            );
        }
    }
    for r in 0..rows {
        for o in 0..out_dim {
            let mut sum = 0.0_f32;
            for k in 0..top_k {
                sum += want_wts[r * top_k + k] * want_slots[(r * top_k + k) * out_dim + o];
            }
            want_out[r * out_dim + o] = sum;
        }
    }

    let d_x = upload_bytes(gpu, &f32_bytes(&x));
    let d_w1 = upload_bytes(gpu, &w1);
    let d_s1 = upload_bytes(gpu, &s1);
    let d_w2 = upload_bytes(gpu, &w2);
    let d_s2 = upload_bytes(gpu, &s2);
    let d_act_direct = alloc(gpu.device(), (want_act.len() * 4) as u64).expect("alloc");
    let d_slots_direct = alloc(gpu.device(), (want_slots.len() * 4) as u64).expect("alloc");
    let d_out_direct = alloc(gpu.device(), (want_out.len() * 4) as u64).expect("alloc");

    let w1_args = MoeW1Args {
        rows: rows as u32,
        top_k: top_k as u32,
        in_dim: in_dim as u32,
        out_dim: inter_dim as u32,
        clamp_scale,
    };
    let w2_args = MoeW2Args {
        rows: rows as u32,
        top_k: top_k as u32,
        in_dim: inter_dim as u32,
        out_dim: out_dim as u32,
    };

    // Direct path.
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1"),
        &LaunchArgs::new(
            Extent3::new((inter_dim as u32).div_ceil(4), total_pairs as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&w1_args)),
                KernelArg::Buffer(d_x.view()),
                KernelArg::Buffer(d_w1.view()),
                KernelArg::Buffer(d_s1.view()),
                KernelArg::Buffer(d_ids.view()),
                KernelArg::Buffer(d_act_direct.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2"),
        &LaunchArgs::new(
            Extent3::new((out_dim as u32).div_ceil(4), total_pairs as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&w2_args)),
                KernelArg::Buffer(d_act_direct.view()),
                KernelArg::Buffer(d_w2.view()),
                KernelArg::Buffer(d_s2.view()),
                KernelArg::Buffer(d_ids.view()),
                KernelArg::Buffer(d_slots_direct.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_reduce_topk"),
        &LaunchArgs::new(
            Extent3::linear(((rows * out_dim) as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&w2_args)),
                KernelArg::Buffer(d_slots_direct.view()),
                KernelArg::Buffer(d_wts.view()),
                KernelArg::Buffer(d_out_direct.view()),
            ],
        ),
    );

    // Grouped path: plan -> w1_grouped -> w2_grouped -> reduce.
    let max_items = total_pairs.min(n_experts + total_pairs / 8);
    let d_sorted = alloc(gpu.device(), (total_pairs * 4) as u64).expect("alloc");
    let d_items = alloc(gpu.device(), (max_items * 16) as u64).expect("alloc");
    let d_num_items = alloc(gpu.device(), 4).expect("alloc");
    let d_act_grouped = alloc(gpu.device(), (want_act.len() * 4) as u64).expect("alloc");
    let d_slots_grouped = alloc(gpu.device(), (want_slots.len() * 4) as u64).expect("alloc");
    let d_out_grouped = alloc(gpu.device(), (want_out.len() * 4) as u64).expect("alloc");

    let pargs = MoePlanArgs {
        rows: rows as u32,
        top_k: top_k as u32,
        n_experts: n_experts as u32,
        max_items: max_items as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_plan_groups"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&pargs)),
                KernelArg::Buffer(d_ids.view()),
                KernelArg::Buffer(d_sorted.view()),
                KernelArg::Buffer(d_items.view()),
                KernelArg::Buffer(d_num_items.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w1_grouped"),
        &LaunchArgs::new(
            Extent3::new((inter_dim as u32).div_ceil(4), max_items as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&w1_args)),
                KernelArg::Buffer(d_x.view()),
                KernelArg::Buffer(d_w1.view()),
                KernelArg::Buffer(d_s1.view()),
                KernelArg::Buffer(d_sorted.view()),
                KernelArg::Buffer(d_items.view()),
                KernelArg::Buffer(d_num_items.view()),
                KernelArg::Buffer(d_act_grouped.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_mxfp4_w2_grouped"),
        &LaunchArgs::new(
            Extent3::new((out_dim as u32).div_ceil(4), max_items as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&w2_args)),
                KernelArg::Buffer(d_act_grouped.view()),
                KernelArg::Buffer(d_w2.view()),
                KernelArg::Buffer(d_s2.view()),
                KernelArg::Buffer(d_sorted.view()),
                KernelArg::Buffer(d_items.view()),
                KernelArg::Buffer(d_num_items.view()),
                KernelArg::Buffer(d_slots_grouped.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_moe_reduce_topk"),
        &LaunchArgs::new(
            Extent3::linear(((rows * out_dim) as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&w2_args)),
                KernelArg::Buffer(d_slots_grouped.view()),
                KernelArg::Buffer(d_wts.view()),
                KernelArg::Buffer(d_out_grouped.view()),
            ],
        ),
    );
    drain(gpu);

    let act_direct = gpu.read_f32(&d_act_direct);
    let act_grouped = gpu.read_f32(&d_act_grouped);
    let slots_direct = gpu.read_f32(&d_slots_direct);
    let slots_grouped = gpu.read_f32(&d_slots_grouped);
    let out_direct = gpu.read_f32(&d_out_direct);
    let out_grouped = gpu.read_f32(&d_out_grouped);

    assert_close(&act_direct, &want_act, 1e-3, "moe_mxfp4_w1_direct");
    assert_close(&slots_direct, &want_slots, 1e-2, "moe_mxfp4_w2_direct");
    assert_close(&out_direct, &want_out, 5e-2, "moe_reduce_direct");
    assert_eq!(
        act_grouped, act_direct,
        "moe_mxfp4_w1 grouped == direct bit-exact"
    );
    assert_eq!(
        slots_grouped, slots_direct,
        "moe_mxfp4_w2 grouped == direct bit-exact"
    );
    assert_eq!(
        out_grouped, out_direct,
        "moe_reduce grouped == direct bit-exact"
    );
}

// ---- 6. MTP helpers, BF16 MQA KV, and Split-K attention --------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedF32Args {
    rows: u32,
    hidden: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SuppressArgs {
    rows: u32,
    vocab: u32,
    n_suppressed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MqaAttnSplitkArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    pos0: u32,
    topk: u32,
    splits: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MqaSplitkReduceArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    splits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IdxTopkMbArgs {
    rows: u32,
    pos0: u32,
    score_stride: u32,
    topk: u32,
    stage: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VitRope2dArgs {
    grid_h: u32,
    grid_w: u32,
    n_heads: u32,
    head_dim: u32,
    theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VitAttnArgs {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VitMergeArgs {
    grid_h: u32,
    grid_w: u32,
    dim: u32,
    merge: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VitGeluArgs {
    count: u32,
    tanh_approx: u32,
}

/// Verifies `embed_f32`, `repeat_wide_streams`, `mtp_fuse_norm`, `add_f32`,
/// `add3_f32`, `suppress_logits_f32`, `mqa_bf16_kv_write`, `mqa_bf16_attn`,
/// `mqa_fp8_attn_splitk`, and `mqa_bf16_attn_splitk` against CPU oracles.
pub fn mtp_and_splitk_mqa_match_oracle(gpu: &Gpu) {
    let rows = 3usize;
    let dim = 64usize;
    let vocab = 32usize;
    let num_streams = 3usize;
    let eps = 1e-5_f32;

    let embed_f32: Vec<f32> = (0..vocab * dim)
        .map(|i| ((i as f32) * 0.19).sin() * 0.7)
        .collect();
    let embed_bf16: Vec<u16> = embed_f32.iter().map(|&v| f32_to_bf16_rn(v)).collect();
    let tokens: Vec<u32> = vec![3, 17, 29];
    let hidden: Vec<f32> = (0..rows * dim)
        .map(|i| ((i as f32) * 0.13).cos() * 0.9)
        .collect();
    let norm_e_bf16: Vec<u16> = (0..dim)
        .map(|i| f32_to_bf16_rn(1.0 + 0.1 * ((i as f32) * 0.2).sin()))
        .collect();
    let norm_h_bf16: Vec<u16> = (0..dim)
        .map(|i| f32_to_bf16_rn(1.0 + 0.1 * ((i as f32) * 0.3).cos()))
        .collect();

    let mut want_emb = vec![0.0_f32; rows * dim];
    let mut want_streams = vec![0.0_f32; rows * num_streams * dim];
    for r in 0..rows {
        let tok = tokens[r] as usize;
        for d in 0..dim {
            let v = bf16_to_f32(embed_bf16[tok * dim + d]);
            want_emb[r * dim + d] = v;
            for s in 0..num_streams {
                want_streams[(r * num_streams + s) * dim + d] = v;
            }
        }
    }

    let rms_norm_ref = |x: &[f32], w: &[u16]| -> Vec<f32> {
        let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = (ss + eps).sqrt().recip();
        x.iter()
            .zip(w)
            .map(|(&v, &wb)| v * inv * bf16_to_f32(wb))
            .collect()
    };
    let mut want_fused = vec![0.0_f32; rows * 2 * dim];
    for r in 0..rows {
        let ne = rms_norm_ref(&want_emb[r * dim..(r + 1) * dim], &norm_e_bf16);
        let nh = rms_norm_ref(&hidden[r * dim..(r + 1) * dim], &norm_h_bf16);
        want_fused[r * 2 * dim..r * 2 * dim + dim].copy_from_slice(&ne);
        want_fused[r * 2 * dim + dim..(r + 1) * 2 * dim].copy_from_slice(&nh);
    }

    let d_toks = upload_bytes(gpu, cast_slice(&tokens));
    let d_emb_tbl = upload_bytes(gpu, cast_slice(&embed_bf16));
    let d_emb = alloc(gpu.device(), (rows * dim * 4) as u64).expect("alloc");
    let d_streams = alloc(gpu.device(), (rows * num_streams * dim * 4) as u64).expect("alloc");
    let d_hid = upload_bytes(gpu, &f32_bytes(&hidden));
    let d_ne = upload_bytes(gpu, cast_slice(&norm_e_bf16));
    let d_nh = upload_bytes(gpu, cast_slice(&norm_h_bf16));
    let d_fused = alloc(gpu.device(), (rows * 2 * dim * 4) as u64).expect("alloc");

    let ea = EmbedF32Args {
        rows: rows as u32,
        hidden: dim as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_embed_f32"),
        &LaunchArgs::new(
            Extent3::new((dim as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ea)),
                KernelArg::Buffer(d_toks.view()),
                KernelArg::Buffer(d_emb_tbl.view()),
                KernelArg::Buffer(d_emb.view()),
            ],
        ),
    );
    let rwa = EmbedWideArgs {
        rows: rows as u32,
        hidden: dim as u32,
        num_streams: num_streams as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_repeat_wide_streams"),
        &LaunchArgs::new(
            Extent3::new((dim as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&rwa)),
                KernelArg::Buffer(d_emb.view()),
                KernelArg::Buffer(d_streams.view()),
            ],
        ),
    );
    let na = NormArgs {
        rows: rows as u32,
        dim: dim as u32,
        eps,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mtp_fuse_norm"),
        &LaunchArgs::new(
            Extent3::new(rows as u32, 2, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&na)),
                KernelArg::Buffer(d_emb.view()),
                KernelArg::Buffer(d_hid.view()),
                KernelArg::Buffer(d_ne.view()),
                KernelArg::Buffer(d_nh.view()),
                KernelArg::Buffer(d_fused.view()),
            ],
        ),
    );

    // `add_f32`, `add3_f32`, and `suppress_logits_f32`.
    let count = rows * dim;
    let c_vec: Vec<f32> = (0..count).map(|i| ((i as f32) * 0.27).sin()).collect();
    let d_c = upload_bytes(gpu, &f32_bytes(&c_vec));
    let d_add2 = alloc(gpu.device(), (count * 4) as u64).expect("alloc");
    let d_add3 = alloc(gpu.device(), (count * 4) as u64).expect("alloc");
    let ca = CountArgs {
        count: count as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_add_f32"),
        &LaunchArgs::new(
            Extent3::linear((count as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca)),
                KernelArg::Buffer(d_emb.view()),
                KernelArg::Buffer(d_hid.view()),
                KernelArg::Buffer(d_add2.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_add3_f32"),
        &LaunchArgs::new(
            Extent3::linear((count as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca)),
                KernelArg::Buffer(d_emb.view()),
                KernelArg::Buffer(d_hid.view()),
                KernelArg::Buffer(d_c.view()),
                KernelArg::Buffer(d_add3.view()),
            ],
        ),
    );

    let logits_in: Vec<f32> = (0..rows * vocab)
        .map(|i| (i % vocab) as f32 * 0.25)
        .collect();
    let suppressed: Vec<u32> = vec![vocab as u32 - 1, vocab as u32 - 2, 0];
    let d_logits = upload_bytes(gpu, &f32_bytes(&logits_in));
    let d_sup = upload_bytes(gpu, cast_slice(&suppressed));
    let sa = SuppressArgs {
        rows: rows as u32,
        vocab: vocab as u32,
        n_suppressed: suppressed.len() as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_suppress_logits_f32"),
        &LaunchArgs::new(
            Extent3::new((suppressed.len() as u32).div_ceil(256), rows as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&sa)),
                KernelArg::Buffer(d_sup.view()),
                KernelArg::Buffer(d_logits.view()),
            ],
        ),
    );
    drain(gpu);

    assert_eq!(gpu.read_f32(&d_emb), want_emb, "embed_f32");
    assert_eq!(
        gpu.read_f32(&d_streams),
        want_streams,
        "repeat_wide_streams"
    );
    assert_close(&gpu.read_f32(&d_fused), &want_fused, 1e-5, "mtp_fuse_norm");
    let want_add2: Vec<f32> = want_emb.iter().zip(&hidden).map(|(a, b)| a + b).collect();
    let want_add3: Vec<f32> = want_add2.iter().zip(&c_vec).map(|(a, c)| a + c).collect();
    assert_close(&gpu.read_f32(&d_add2), &want_add2, 1e-6, "add_f32");
    assert_close(&gpu.read_f32(&d_add3), &want_add3, 1e-6, "add3_f32");
    let got_logits = gpu.read_f32(&d_logits);
    for r in 0..rows {
        for &s in &suppressed {
            assert_eq!(got_logits[r * vocab + s as usize], f32::NEG_INFINITY);
        }
        assert!((got_logits[r * vocab + 5] - 1.25).abs() < 1e-6);
    }

    // BF16 MQA KV write + BF16 attention + Split-K FP8 & BF16 parity (320 keys, 8 splits).
    let seq = 320usize;
    let mqa_heads = 4usize;
    let head_dim = 256usize;
    let q_rows = 2usize;
    let pos0 = seq - q_rows;
    let topk = 320usize;
    let splits = 8u32;
    let scale = (head_dim as f32).powf(-0.5);

    let k_data: Vec<f32> = (0..seq * head_dim)
        .map(|i| ((i as f32) * 0.053).sin() * 0.7)
        .collect();
    let v_data: Vec<f32> = (0..seq * head_dim)
        .map(|i| ((i as f32) * 0.041).cos() * 0.7)
        .collect();
    let q_data: Vec<f32> = (0..q_rows * mqa_heads * head_dim)
        .map(|i| ((i as f32) * 0.077).sin() * 0.8)
        .collect();

    let d_k = upload_bytes(gpu, &f32_bytes(&k_data));
    let d_v = upload_bytes(gpu, &f32_bytes(&v_data));
    let d_q = upload_bytes(gpu, &f32_bytes(&q_data));
    let d_kv_fp8 = alloc(gpu.device(), (seq * 528) as u64).expect("alloc");
    let d_kv_bf16 = alloc(gpu.device(), (seq * 1024) as u64).expect("alloc");
    let d_topk = alloc(gpu.device(), (q_rows * topk * 4) as u64).expect("alloc");
    let d_out_fp8 = alloc(gpu.device(), (q_rows * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let d_out_fp8_sk =
        alloc(gpu.device(), (q_rows * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let d_out_bf16 =
        alloc(gpu.device(), (q_rows * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let d_out_bf16_sk =
        alloc(gpu.device(), (q_rows * mqa_heads * head_dim * 4) as u64).expect("alloc");
    let d_p_acc = alloc(
        gpu.device(),
        (q_rows * mqa_heads * (splits as usize) * head_dim * 4) as u64,
    )
    .expect("alloc");
    let d_p_ml = alloc(
        gpu.device(),
        (q_rows * mqa_heads * (splits as usize) * 2 * 4) as u64,
    )
    .expect("alloc");

    let kva = MqaKvWriteArgs {
        rows: seq as u32,
        head_dim: head_dim as u32,
        pos0: 0,
        kv_cap: seq as u32,
        amax_floor: 0.0,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write"),
        &LaunchArgs::new(
            Extent3::linear(seq as u32),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&kva)),
                KernelArg::Buffer(d_k.view()),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_kv_fp8.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_kv_write"),
        &LaunchArgs::new(
            Extent3::linear(seq as u32),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&kva)),
                KernelArg::Buffer(d_k.view()),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_kv_bf16.view()),
            ],
        ),
    );

    let aa = MqaAttnArgs {
        rows: q_rows as u32,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        pos0: pos0 as u32,
        topk: topk as u32,
        scale,
    };
    let ask = MqaAttnSplitkArgs {
        rows: q_rows as u32,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        pos0: pos0 as u32,
        topk: topk as u32,
        splits,
        scale,
    };
    let red = MqaSplitkReduceArgs {
        rows: q_rows as u32,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        splits,
    };

    // Single-pass vs Split-K FP8 MQA.
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&aa)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_kv_fp8.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_out_fp8.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&ask)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_kv_fp8.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&red)),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
                KernelArg::Buffer(d_out_fp8_sk.view()),
            ],
        ),
    );

    // Single-pass vs Split-K BF16 MQA.
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&aa)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_kv_bf16.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_out_bf16.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&ask)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_kv_bf16.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, q_rows as u32, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&red)),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
                KernelArg::Buffer(d_out_bf16_sk.view()),
            ],
        ),
    );
    drain(gpu);

    // CPU oracle for BF16 MQA attention.
    let mut want_bf16 = vec![0.0_f32; q_rows * mqa_heads * head_dim];
    for r in 0..q_rows {
        let sl = pos0 + r + 1;
        for h in 0..mqa_heads {
            let qr = &q_data[(r * mqa_heads + h) * head_dim..][..head_dim];
            let mut sc = Vec::with_capacity(sl);
            for j in 0..sl {
                let dot: f32 = (0..head_dim)
                    .map(|d| qr[d] * bf16_to_f32(f32_to_bf16_rn(k_data[j * head_dim + d])))
                    .sum();
                sc.push(dot * scale);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let dst = &mut want_bf16[(r * mqa_heads + h) * head_dim..][..head_dim];
            for (j, &e) in exps.iter().enumerate() {
                let p = e / sum;
                for d in 0..head_dim {
                    dst[d] += p * bf16_to_f32(f32_to_bf16_rn(v_data[j * head_dim + d]));
                }
            }
        }
    }

    assert_close(
        &gpu.read_f32(&d_out_fp8_sk),
        &gpu.read_f32(&d_out_fp8),
        1e-5,
        "mqa_fp8_splitk_vs_single",
    );
    assert_close(
        &gpu.read_f32(&d_out_bf16),
        &want_bf16,
        1e-4,
        "mqa_bf16_attn_oracle",
    );
    assert_close(
        &gpu.read_f32(&d_out_bf16_sk),
        &gpu.read_f32(&d_out_bf16),
        1e-5,
        "mqa_bf16_splitk_vs_single",
    );

    // Graphs take their position from a device scalar. The batched kernel
    // instead resolves each position and KV base from the row metadata.
    let shared = [
        q_rows as u32,
        mqa_heads as u32,
        head_dim as u32,
        0,
        topk as u32,
        1,
        2,
        scale.to_bits(),
    ];
    let pos = upload_bytes(gpu, bytes_of(&(pos0 as u32 - 2)));
    let meta: Vec<_> = (0..q_rows as u32)
        .map(|row| [0, pos0 as u32 + row, seq as u32, row])
        .collect();
    let rows = upload_bytes(gpu, cast_slice(&meta));
    let table = alloc(gpu.device(), 8).expect("KV pointer");
    for (fp8, kv, reference, out) in [
        (1u32, d_kv_fp8.view(), &d_out_fp8, &d_out_fp8_sk),
        (0u32, d_kv_bf16.view(), &d_out_bf16, &d_out_bf16_sk),
    ] {
        for batched in [0u32, 1] {
            let (positions, cache) = if batched == 0 {
                (pos.view(), kv)
            } else if let Some(pack) = gpu.device().as_pointers() {
                pack.pack_pointers(table.view(), &[kv]).expect("pack KV");
                (rows.view(), table.view())
            } else {
                continue;
            };
            run(
                gpu,
                KernelRef::new(MODULE, "kernel_nemochonk_mqa_sharedkv_splitk"),
                &LaunchArgs::new(
                    Extent3::new(q_rows as u32, splits, 1),
                    Extent3::linear(512),
                    &[
                        KernelArg::Bytes(cast_slice(&shared)),
                        KernelArg::Bytes(bytes_of(&fp8)),
                        KernelArg::Bytes(bytes_of(&batched)),
                        KernelArg::Buffer(positions),
                        KernelArg::Buffer(d_q.view()),
                        KernelArg::Buffer(cache),
                        KernelArg::Buffer(d_topk.view()),
                        KernelArg::Buffer(d_p_acc.view()),
                        KernelArg::Buffer(d_p_ml.view()),
                    ],
                ),
            );
            run(
                gpu,
                KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
                &LaunchArgs::new(
                    Extent3::new(mqa_heads as u32, q_rows as u32, 1),
                    Extent3::linear(32),
                    &[
                        KernelArg::Bytes(bytes_of(&red)),
                        KernelArg::Buffer(d_p_acc.view()),
                        KernelArg::Buffer(d_p_ml.view()),
                        KernelArg::Buffer(out.view()),
                    ],
                ),
            );
            drain(gpu);
            assert_close(
                &gpu.read_f32(out),
                &gpu.read_f32(reference),
                1e-5,
                "shared split-K versus single",
            );
        }
    }
}

// ---- 7. Multi-block parallel radix top-k at 1M context ---------------------

/// Verifies `idx_topk_mb_*` on a full 1,048,576-key row (`topk = 2048`),
/// checking all 2048 returned indices are unique, in-bounds, and strictly meet
/// the true top-2048 score threshold.
pub fn multiblock_topk_matches_oracle_at_long_context(gpu: &Gpu) {
    let seq_len = 1_048_576usize;
    let topk = 2048usize;
    // Place 2048 planted needle scores > 10.0 across the full 1M span (including start,
    // middle, and very last token 1_048_575) with background scores in [0.0, 5.0].
    let mut scores: Vec<f32> = (0..seq_len)
        .map(|i| ((i as f32) * 0.001_237).sin().abs() * 5.0)
        .collect();
    let mut planted = std::collections::HashSet::with_capacity(topk);
    for n in 0..topk {
        // Spread needles evenly across `[0, 1_048_575]`, guaranteeing index `seq_len - 1`.
        let idx = if n + 1 == topk {
            seq_len - 1
        } else {
            (n * 511 + 17) % (seq_len - 1)
        };
        scores[idx] = 10.0 + (n as f32) * 0.01;
        planted.insert(idx as i32);
    }
    assert_eq!(planted.len(), topk);

    let d_scores = upload_bytes(gpu, &f32_bytes(&scores));
    let d_hist = alloc(gpu.device(), 2048 * 4).expect("alloc hist");
    let d_meta = alloc(gpu.device(), 8 * 4).expect("alloc meta");
    let d_topk = alloc(gpu.device(), (topk * 4) as u64).expect("alloc topk");

    let s0 = IdxTopkMbArgs {
        rows: 1,
        pos0: (seq_len - 1) as u32,
        score_stride: seq_len as u32,
        topk: topk as u32,
        stage: 0,
    };
    let s1 = IdxTopkMbArgs { stage: 1, ..s0 };

    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_init"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s0)),
                KernelArg::Buffer(d_hist.view()),
                KernelArg::Buffer(d_meta.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_hist1"),
        &LaunchArgs::new(
            Extent3::new(48, 1, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s0)),
                KernelArg::Buffer(d_scores.view()),
                KernelArg::Buffer(d_hist.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_thresh"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s0)),
                KernelArg::Buffer(d_hist.view()),
                KernelArg::Buffer(d_meta.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_pass2"),
        &LaunchArgs::new(
            Extent3::new(48, 1, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s0)),
                KernelArg::Buffer(d_scores.view()),
                KernelArg::Buffer(d_hist.view()),
                KernelArg::Buffer(d_meta.view()),
                KernelArg::Buffer(d_topk.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_thresh"),
        &LaunchArgs::new(
            Extent3::linear(1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s1)),
                KernelArg::Buffer(d_hist.view()),
                KernelArg::Buffer(d_meta.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_topk_mb_pass3"),
        &LaunchArgs::new(
            Extent3::new(48, 1, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&s1)),
                KernelArg::Buffer(d_scores.view()),
                KernelArg::Buffer(d_meta.view()),
                KernelArg::Buffer(d_topk.view()),
            ],
        ),
    );
    drain(gpu);

    let got = read_i32(gpu, &d_topk);
    assert_eq!(got.len(), topk);
    let got_set: std::collections::HashSet<i32> = got.iter().copied().collect();
    assert_eq!(got_set.len(), topk, "duplicate indices in 1M topk output");
    assert_eq!(
        got_set, planted,
        "1M multi-block topk missed planted needles"
    );

    // Full 1,048,576-slot device addressing test for FP8 MQA KV (528 MiB),
    // BF16 MTP KV (1,024 MiB), and FP8 indexer K (132 MiB) at pos0 = 1_048_575.
    let head_dim = 256usize;
    let mqa_heads = 4usize;
    let idx_h = 4usize;
    let idx_d = 128usize;
    let splits = 8u32;
    let scale = (head_dim as f32).powf(-0.5);

    let d_kv_fp8 = alloc(gpu.device(), (seq_len * 528) as u64).expect("alloc 1M fp8 kv");
    let d_kv_bf16 = alloc(gpu.device(), (seq_len * 1024) as u64).expect("alloc 1M bf16 kv");
    let d_idx_k = alloc(gpu.device(), (seq_len * (idx_d + 4)) as u64).expect("alloc 1M idx k");
    gpu.device().fill_zero(d_kv_fp8.view()).expect("zero fp8");
    gpu.device().fill_zero(d_kv_bf16.view()).expect("zero bf16");
    gpu.device().fill_zero(d_idx_k.view()).expect("zero idx k");

    let one_k: Vec<f32> = (0..head_dim)
        .map(|d| ((d as f32) * 0.05).sin() * 0.6)
        .collect();
    let one_v: Vec<f32> = (0..head_dim)
        .map(|d| ((d as f32) * 0.07).cos() * 0.9)
        .collect();
    let one_ik: Vec<f32> = (0..idx_d)
        .map(|d| ((d as f32) * 0.09).sin() + 0.2)
        .collect();
    let norm_w: Vec<u16> = vec![f32_to_bf16_rn(1.0); idx_d];
    let norm_b: Vec<u16> = vec![f32_to_bf16_rn(0.0); idx_d];
    let q_1m: Vec<f32> = (0..mqa_heads * head_dim)
        .map(|d| ((d as f32) * 0.05).sin() * 0.6)
        .collect();
    let iq_fp8 = vec![f32_to_e4m3(1.0); idx_h * idx_d];
    let iw_s = vec![1.0_f32; idx_h];

    let d_ok = upload_bytes(gpu, &f32_bytes(&one_k));
    let d_ov = upload_bytes(gpu, &f32_bytes(&one_v));
    let d_oik = upload_bytes(gpu, &f32_bytes(&one_ik));
    let d_nw = upload_bytes(gpu, cast_slice(&norm_w));
    let d_nb = upload_bytes(gpu, cast_slice(&norm_b));
    let d_q1m = upload_bytes(gpu, &f32_bytes(&q_1m));
    let d_iq1m = upload_bytes(gpu, &iq_fp8);
    let d_iw1m = upload_bytes(gpu, &f32_bytes(&iw_s));
    let d_p_acc = alloc(
        gpu.device(),
        (mqa_heads * (splits as usize) * head_dim * 4) as u64,
    )
    .expect("alloc p_acc");
    let d_p_ml =
        alloc(gpu.device(), (mqa_heads * (splits as usize) * 2 * 4) as u64).expect("alloc p_ml");
    let d_out_fp8 = alloc(gpu.device(), (mqa_heads * head_dim * 4) as u64).expect("alloc out");
    let d_out_bf16 = alloc(gpu.device(), (mqa_heads * head_dim * 4) as u64).expect("alloc out");

    // Populate slots 0, 524_288, and 1_048_575 (tests 64-bit offsets > 1 GiB!).
    for &slot in &[0u32, 524_288u32, (seq_len - 1) as u32] {
        let kva = MqaKvWriteArgs {
            rows: 1,
            head_dim: head_dim as u32,
            pos0: slot,
            kv_cap: seq_len as u32,
            amax_floor: 0.0,
        };
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_kv_write"),
            &LaunchArgs::new(
                Extent3::linear(1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&kva)),
                    KernelArg::Buffer(d_ok.view()),
                    KernelArg::Buffer(d_ov.view()),
                    KernelArg::Buffer(d_kv_fp8.view()),
                ],
            ),
        );
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_kv_write"),
            &LaunchArgs::new(
                Extent3::linear(1),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&kva)),
                    KernelArg::Buffer(d_ok.view()),
                    KernelArg::Buffer(d_ov.view()),
                    KernelArg::Buffer(d_kv_bf16.view()),
                ],
            ),
        );
        let ika = IdxKCacheArgs {
            rows: 1,
            head_dim: idx_d as u32,
            pos0: slot,
            kv_cap: seq_len as u32,
            eps: 1e-6,
            amax_floor: 1e-10,
        };
        run(
            gpu,
            KernelRef::new(MODULE, "kernel_nemochonk_idx_k_cache_write"),
            &LaunchArgs::new(
                Extent3::linear(1),
                Extent3::linear(128),
                &[
                    KernelArg::Bytes(bytes_of(&ika)),
                    KernelArg::Buffer(d_oik.view()),
                    KernelArg::Buffer(d_nw.view()),
                    KernelArg::Buffer(d_nb.view()),
                    KernelArg::Buffer(d_idx_k.view()),
                ],
            ),
        );
    }

    // Score all 1,048,576 indexer keys at pos0 = 1_048_575.
    let sc_args = IdxScoresArgs {
        rows: 1,
        n_heads: idx_h as u32,
        head_dim: idx_d as u32,
        pos0: (seq_len - 1) as u32,
        score_stride: seq_len as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_idx_scores"),
        &LaunchArgs::new(
            Extent3::new((seq_len as u32).div_ceil(16), 1, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&sc_args)),
                KernelArg::Buffer(d_iq1m.view()),
                KernelArg::Buffer(d_iw1m.view()),
                KernelArg::Buffer(d_idx_k.view()),
                KernelArg::Buffer(d_scores.view()),
            ],
        ),
    );
    // Run Split-K FP8 and BF16 attention at pos0 = 1_048_575 using `d_topk` (which includes slot 1_048_575!).
    let ask = MqaAttnSplitkArgs {
        rows: 1,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        pos0: (seq_len - 1) as u32,
        topk: topk as u32,
        splits,
        scale,
    };
    let red = MqaSplitkReduceArgs {
        rows: 1,
        n_heads: mqa_heads as u32,
        head_dim: head_dim as u32,
        splits,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_fp8_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, 1, splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&ask)),
                KernelArg::Buffer(d_q1m.view()),
                KernelArg::Buffer(d_kv_fp8.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, 1, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&red)),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
                KernelArg::Buffer(d_out_fp8.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_bf16_attn_splitk"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, 1, splits),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&ask)),
                KernelArg::Buffer(d_q1m.view()),
                KernelArg::Buffer(d_kv_bf16.view()),
                KernelArg::Buffer(d_topk.view()),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_mqa_splitk_reduce"),
        &LaunchArgs::new(
            Extent3::new(mqa_heads as u32, 1, 1),
            Extent3::linear(32),
            &[
                KernelArg::Bytes(bytes_of(&red)),
                KernelArg::Buffer(d_p_acc.view()),
                KernelArg::Buffer(d_p_ml.view()),
                KernelArg::Buffer(d_out_bf16.view()),
            ],
        ),
    );
    drain(gpu);

    let out_fp8 = gpu.read_f32(&d_out_fp8);
    let out_bf16 = gpu.read_f32(&d_out_bf16);
    assert!(out_fp8.iter().all(|v| v.is_finite()));
    assert!(out_bf16.iter().all(|v| v.is_finite()));
    // At least one non-zero value attended from the populated slots (0, 524288, 1048575).
    assert!(out_fp8.iter().any(|v| v.abs() > 1e-4));
    assert!(out_bf16.iter().any(|v| v.abs() > 1e-4));
}

// ---- 8. Vision transformer kernels -----------------------------------------

/// Verifies `vit_rope2d`, `vit_attn`, `vit_swiglu`, `vit_patch_merge`, and
/// `vit_gelu` (both tanh-approx and exact erf) against CPU oracles.
pub fn vit_kernels_match_oracle(gpu: &Gpu) {
    let grid_h = 4usize;
    let grid_w = 6usize;
    let n_tok = grid_h * grid_w;
    let n_heads = 4usize;
    let head_dim = 64usize;
    let dim = n_heads * head_dim;
    let theta = 10_000.0_f32;
    let merge = 2usize;

    let q_in: Vec<f32> = (0..n_tok * dim)
        .map(|i| ((i as f32) * 0.071).sin() * 0.8)
        .collect();
    let k_in: Vec<f32> = (0..n_tok * dim)
        .map(|i| ((i as f32) * 0.059).cos() * 0.8)
        .collect();
    let v_in: Vec<f32> = (0..n_tok * dim)
        .map(|i| ((i as f32) * 0.043).sin() * 0.7)
        .collect();

    // CPU oracle for Pixtral 2D complex RoPE.
    let mut want_q = q_in.clone();
    let mut want_k = k_in.clone();
    let half = head_dim / 2;
    let quarter = half / 2;
    for tok in 0..n_tok {
        let r = tok / grid_w;
        let c = tok % grid_w;
        for h in 0..n_heads {
            for p in 0..half {
                let freq_idx = if p < quarter {
                    2 * p
                } else {
                    2 * (p - quarter) + 1
                };
                let pos = if p < quarter { r as f32 } else { c as f32 };
                let inv_freq = theta.powf(-((2 * freq_idx) as f32) / (head_dim as f32));
                let (s, cs) = (pos * inv_freq).sin_cos();
                let base = (tok * n_heads + h) * head_dim + 2 * p;
                let (q0, q1) = (want_q[base], want_q[base + 1]);
                want_q[base] = q0 * cs - q1 * s;
                want_q[base + 1] = q0 * s + q1 * cs;
                let (k0, k1) = (want_k[base], want_k[base + 1]);
                want_k[base] = k0 * cs - k1 * s;
                want_k[base + 1] = k0 * s + k1 * cs;
            }
        }
    }

    // CPU oracle for full bidirectional MHA.
    let scale = (head_dim as f32).powf(-0.5);
    let mut want_attn = vec![0.0_f32; n_tok * dim];
    for qr in 0..n_tok {
        for h in 0..n_heads {
            let qp = &want_q[(qr * n_heads + h) * head_dim..][..head_dim];
            let mut sc = Vec::with_capacity(n_tok);
            for kr in 0..n_tok {
                let kp = &want_k[(kr * n_heads + h) * head_dim..][..head_dim];
                let dot: f32 = qp.iter().zip(kp).map(|(a, b)| a * b).sum();
                sc.push(dot * scale);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let dst = &mut want_attn[(qr * n_heads + h) * head_dim..][..head_dim];
            for (kr, &e) in exps.iter().enumerate() {
                let p = e / sum;
                let vp = &v_in[(kr * n_heads + h) * head_dim..][..head_dim];
                for d in 0..head_dim {
                    dst[d] += p * vp[d];
                }
            }
        }
    }

    // CPU oracle for channel-major 2x2 patch merge.
    let out_h = grid_h / merge;
    let out_w = grid_w / merge;
    let m2 = merge * merge;
    let mut want_merged = vec![0.0_f32; out_h * out_w * dim * m2];
    for mh in 0..out_h {
        for mw in 0..out_w {
            let ot = mh * out_w + mw;
            for c in 0..dim {
                for sy in 0..merge {
                    for sx in 0..merge {
                        let st = (mh * merge + sy) * grid_w + (mw * merge + sx);
                        want_merged[ot * (dim * m2) + c * m2 + sy * merge + sx] =
                            want_attn[st * dim + c];
                    }
                }
            }
        }
    }

    let d_q = upload_bytes(gpu, &f32_bytes(&q_in));
    let d_k = upload_bytes(gpu, &f32_bytes(&k_in));
    let d_v = upload_bytes(gpu, &f32_bytes(&v_in));
    let d_attn = alloc(gpu.device(), (n_tok * dim * 4) as u64).expect("alloc");
    let d_merged = alloc(gpu.device(), (want_merged.len() * 4) as u64).expect("alloc");
    let d_swiglu = alloc(gpu.device(), (n_tok * dim * 4) as u64).expect("alloc");
    let d_gelu_t = alloc(gpu.device(), (n_tok * dim * 4) as u64).expect("alloc");
    let d_gelu_e = alloc(gpu.device(), (n_tok * dim * 4) as u64).expect("alloc");

    let ra = VitRope2dArgs {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        n_heads: n_heads as u32,
        head_dim: head_dim as u32,
        theta,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_rope2d"),
        &LaunchArgs::new(
            Extent3::new(n_tok as u32, n_heads as u32, 1),
            Extent3::linear(half as u32),
            &[
                KernelArg::Bytes(bytes_of(&ra)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_k.view()),
            ],
        ),
    );
    let aa = VitAttnArgs {
        rows: n_tok as u32,
        n_heads: n_heads as u32,
        head_dim: head_dim as u32,
        scale,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_attn"),
        &LaunchArgs::new(
            Extent3::new((n_tok as u32).div_ceil(4), n_heads as u32, 1),
            Extent3::linear(128),
            &[
                KernelArg::Bytes(bytes_of(&aa)),
                KernelArg::Buffer(d_q.view()),
                KernelArg::Buffer(d_k.view()),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_attn.view()),
            ],
        ),
    );
    let ma = VitMergeArgs {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        dim: dim as u32,
        merge: merge as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_patch_merge"),
        &LaunchArgs::new(
            Extent3::new(((dim * m2) as u32).div_ceil(256), (out_h * out_w) as u32, 1),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ma)),
                KernelArg::Buffer(d_attn.view()),
                KernelArg::Buffer(d_merged.view()),
            ],
        ),
    );
    let ca = CountArgs {
        count: (n_tok * dim) as u32,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_swiglu"),
        &LaunchArgs::new(
            Extent3::linear(((n_tok * dim) as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ca)),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_attn.view()),
                KernelArg::Buffer(d_swiglu.view()),
            ],
        ),
    );
    let gt = VitGeluArgs {
        count: (n_tok * dim) as u32,
        tanh_approx: 1,
    };
    let ge = VitGeluArgs {
        count: (n_tok * dim) as u32,
        tanh_approx: 0,
    };
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_gelu"),
        &LaunchArgs::new(
            Extent3::linear(((n_tok * dim) as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&gt)),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_gelu_t.view()),
            ],
        ),
    );
    run(
        gpu,
        KernelRef::new(MODULE, "kernel_nemochonk_vit_gelu"),
        &LaunchArgs::new(
            Extent3::linear(((n_tok * dim) as u32).div_ceil(256)),
            Extent3::linear(256),
            &[
                KernelArg::Bytes(bytes_of(&ge)),
                KernelArg::Buffer(d_v.view()),
                KernelArg::Buffer(d_gelu_e.view()),
            ],
        ),
    );
    drain(gpu);

    assert_close(&gpu.read_f32(&d_q), &want_q, 1e-5, "vit_rope2d_q");
    assert_close(&gpu.read_f32(&d_k), &want_k, 1e-5, "vit_rope2d_k");
    assert_close(&gpu.read_f32(&d_attn), &want_attn, 1e-5, "vit_attn");
    assert_close(
        &gpu.read_f32(&d_merged),
        &want_merged,
        1e-5,
        "vit_patch_merge",
    );

    let want_swiglu: Vec<f32> = v_in
        .iter()
        .zip(&want_attn)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert_close(&gpu.read_f32(&d_swiglu), &want_swiglu, 1e-5, "vit_swiglu");

    let want_gelu_t: Vec<f32> = v_in
        .iter()
        .map(|&x| {
            let inner = 0.797_884_6_f32 * (x + 0.044_715_f32 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        })
        .collect();
    assert_close(
        &gpu.read_f32(&d_gelu_t),
        &want_gelu_t,
        1e-5,
        "vit_gelu_tanh",
    );
    // Exact GELU stays within 5e-4 of tanh GELU on [-1, 1].
    assert_close(&gpu.read_f32(&d_gelu_e), &want_gelu_t, 5e-4, "vit_gelu_erf");
}

/// Checks the lossless decode shadow (including tiles with outliers) bit
/// for bit against the original projection, and INT8 against a scalar oracle.
pub fn decode_projection_packing(gpu: &Gpu) {
    let dim = 768u32;
    let width = 17u32;
    let mut w: Vec<u16> = (0..dim * width)
        .map(|i| {
            let bits = (i * 173 + 213) % 2048;
            u16::from(i % 3 == 0) << 15 | (0x3600 + bits as u16)
        })
        .collect();
    // A zero and a distant exponent must invalidate just their own tiles.
    w[..dim as usize].fill(0);
    w[dim as usize + 39] = 0x3f80;
    let weights = upload_bytes(gpu, cast_slice(&w));
    let x: Vec<f32> = (0..16 * dim)
        .map(|i| ((i * 97) % 997) as f32 / 500.0 - 1.0)
        .collect();
    let input = upload_bytes(gpu, cast_slice(&x));
    let tiles = dim * width / 256;
    for int8 in [false, true] {
        let (packer, grid, arg, bytes) = if int8 {
            ("kernel_nemochonk_pack8", width, dim, width * (dim + 4))
        } else {
            (
                "kernel_nemochonk_pack12",
                tiles.div_ceil(8),
                tiles,
                tiles * 388,
            )
        };
        let pack = alloc(gpu.device(), u64::from(bytes)).expect("packed weights");
        run(
            gpu,
            KernelRef::new(MODULE, packer),
            &LaunchArgs::new(
                Extent3::linear(grid),
                Extent3::linear(256),
                &[
                    KernelArg::Bytes(bytes_of(&arg)),
                    KernelArg::Buffer(weights.view()),
                    KernelArg::Buffer(pack.view()),
                ],
            ),
        );
        for rows in [1u32, 3, 4, 5, 8, 9, 12, 16] {
            let args = [rows, dim, width, 0, 0, 0, 0, 0];
            let out = alloc(gpu.device(), u64::from(rows * width) * 4).expect("output");
            let kernel = match (int8, rows <= 4) {
                (false, true) => "kernel_nemochonk_linear_p12",
                (false, false) => "kernel_nemochonk_linear_p12_b16",
                (true, true) => "kernel_nemochonk_linear_i8",
                (true, false) => "kernel_nemochonk_linear_i8_b16",
            };
            let mut params = vec![
                KernelArg::Bytes(cast_slice(&args)),
                KernelArg::Buffer(input.view()),
                KernelArg::Buffer(weights.view()),
                KernelArg::Buffer(pack.view()),
            ];
            params.extend((0..6).map(|_| KernelArg::Buffer(out.view())));
            run(
                gpu,
                KernelRef::new(MODULE, kernel),
                &LaunchArgs::new(
                    Extent3::linear(width.div_ceil(8)),
                    Extent3::linear(if rows <= 4 { 256 } else { 128 }),
                    &params,
                ),
            );
            drain(gpu);
            let got = gpu.read_f32(&out);
            if int8 {
                for (r, activations) in x.chunks_exact(dim as usize).take(rows as usize).enumerate()
                {
                    for (c, channel) in w.chunks_exact(dim as usize).enumerate() {
                        let scale = channel
                            .iter()
                            .map(|&v| bf16_to_f32(v).abs())
                            .fold(0.0f32, f32::max)
                            / 127.0;
                        let want = if scale > 0.0 {
                            channel
                                .iter()
                                .zip(activations)
                                .map(|(&v, a)| (bf16_to_f32(v) / scale).round_ties_even() * a)
                                .sum::<f32>()
                                * scale
                        } else {
                            0.0
                        };
                        assert!(
                            (got[r * width as usize + c] - want).abs() < 1e-4,
                            "INT8 row {r} channel {c}"
                        );
                    }
                }
            } else {
                run(
                    gpu,
                    KernelRef::new(MODULE, "kernel_nemochonk_linear_bf16_v8"),
                    &LaunchArgs::new(
                        Extent3::new(width.div_ceil(8), rows.div_ceil(4), 1),
                        Extent3::linear(256),
                        &[
                            KernelArg::Bytes(cast_slice(&args[..3])),
                            KernelArg::Buffer(input.view()),
                            KernelArg::Buffer(weights.view()),
                            KernelArg::Buffer(out.view()),
                        ],
                    ),
                );
                drain(gpu);
                assert_eq!(got, gpu.read_f32(&out), "lossless row count {rows}");
            }
        }
    }
}
