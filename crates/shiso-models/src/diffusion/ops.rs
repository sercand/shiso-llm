//! The diffusion kernel driver: every device operation a `DiT` image pipeline issues.
//!
//! One funnel, like the vision encoder's `Run` and the audio family's `Ops`:
//! argument blocks are `#[repr(C)]` `Pod` structs marshalled with
//! `bytemuck::bytes_of`, so their layout comes from the struct definition and
//! is asserted against the kernel headers at compile time. Every launch names
//! the `diffusion` module, and [`Ops::new`] probes the device for every entry in
//! [`REQUIRED_KERNELS`] before a driver exists: a backend whose module table
//! does not carry the full diffusion set is refused at load, naming the missing
//! entries, rather than silently running the same arithmetic on the host
//! orders of magnitude slower. The host twins of the fused-row attention and
//! `RoPE` seams remain as `#[cfg(test)]` entry points for the oracle tests,
//! which call them directly; no production path reaches a host twin.

#![expect(
    clippy::cast_possible_truncation,
    reason = "kernel argument dimensions are element counts bounded by the generation contract (images up to 2048x2048); they fit u32 with orders of magnitude to spare"
)]

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use shiso_core::{
    Backend, DeviceBuffer, DeviceView, Extent3, KernelArg, KernelRef, LaunchArgs, alloc,
};
use shiso_vision::generator::ImageGenError;

use super::quant::RotGroup;

mod vae;
pub(crate) use vae::{
    AvgDownCall, ChannelRmsCall, DupUpCall, VaeConvCall, VaeConvInput, avg_down_group, dup_up_map,
};

/// The kernel module every diffusion entry point lives under.
pub(crate) const MODULE: &str = "diffusion";

/// Threads per elementwise block.
const BLOCK: u32 = 64;
/// Group-norm elements per slice threadgroup: enough work per group to
/// hide its launch, small enough that a decoder field fills the GPU.
const GN_SLICE: usize = 16_384;
/// Upper bound on a group's slices; pass 2 folds every slice's statistics
/// in every thread, so this bounds that serial loop.
const GN_MAX_SLICES: usize = 1024;
/// Tile edge of the scalar GEMM kernels.
const GEMM_TILE: u32 = 16;
/// Output tile edge of the simdgroup GEMM and convolution kernels.
const G64_TILE: u32 = 64;
/// The simdgroup tile's k slice: a reduction length that is not a multiple
/// of it goes to the scalar kernels.
pub(crate) const G64_K: usize = 16;
/// The smallest projection, in multiply-adds, the host is given a share of.
/// Sharing costs a wait that orders the device ahead of the host's reads
/// and wakes the matrix library's threads; below about 6 ms of device work
/// (2^33 products at the M4's 1.5e12 a second) that is not repaid.
const HOST_MIN_PRODUCTS: usize = 1 << 33;
/// Threads per simdgroup-tile threadgroup (four simdgroups).
const G64_THREADS: u32 = 128;
/// Query rows per fused-attention threadgroup.
const FA_QROWS: u32 = 64;
/// Threads per fused-attention threadgroup (eight simdgroups).
const FA_THREADS: u32 = 256;
/// Widest head the fused attention takes; wider heads (the VAE's single
/// 512-wide head) go to the per-row kernel.
const FA_MAX_D: usize = 128;

/// Threads per rotation threadgroup: one (row, group) each, four elements
/// per thread per butterfly stage.
const ROT_THREADS: u32 = 64;

fn grid_for(total: u32, tile: u32) -> u32 {
    total.div_ceil(tile).max(1)
}

fn fail(step: &'static str) -> impl Fn(shiso_core::CoreError) -> ImageGenError {
    move |source| ImageGenError::Backend(format!("{step}: {source}"))
}

/// The epilogue-scale binding a GEMM entry of `kind` takes: the per-row
/// vector for [`WeightKind::Int8Row`], the scalar for every other kind. A
/// mismatch is a loader bug, refused rather than run with a scale of one.
///
/// A rotation on any kind but [`WeightKind::Int8Row`] is refused the same
/// way: only the INT8 export stores a rotated weight, so rotating the input
/// of a BF16/FP8/F32 product would silently change its answer.
fn scale_binding<'a>(
    step: &'static str,
    weight: &LinWeight<'a>,
) -> Result<KernelArg<'a>, ImageGenError> {
    let kind = weight.kind;
    if weight.rotate.is_some() && kind != WeightKind::Int8Row {
        return Err(ImageGenError::Backend(format!(
            "{step}: an input rotation was passed with a {kind:?} weight; only per-row INT8 weights are stored rotated"
        )));
    }
    match (kind, weight.row_scale) {
        (WeightKind::Int8Row, Some(rows)) => Ok(KernelArg::Buffer(rows)),
        (WeightKind::Int8Row, None) => Err(ImageGenError::Backend(format!(
            "{step}: a per-row INT8 weight was passed without its row scales"
        ))),
        (_, Some(_)) => Err(ImageGenError::Backend(format!(
            "{step}: row scales were passed with a {kind:?} weight, which takes a tensor scale"
        ))),
        (_, None) => Ok(KernelArg::F32(weight.scale)),
    }
}

/// The host's share of one split projection: columns `device_cols..n` of
/// `out`, overwritten, or added into it through `gate`.
struct HostColumns<'a> {
    step: &'static str,
    device_cols: usize,
    /// `(m, n, k)` of the whole projection.
    shape: (usize, usize, usize),
    /// The packed `(m, k)` rows both shares read.
    input: DeviceView<'a>,
    weight: &'a LinWeight<'a>,
    gate: Option<DeviceView<'a>>,
    out: DeviceView<'a>,
}

/// How many leading columns of an `n`-column, `k`-deep tiled projection the
/// device keeps when the host is given `per_mille` thousandths of them,
/// rounded to whole 64-column tiles.
///
/// `None` means the projection is not split: no share was asked for, the
/// shape does not cut into whole tiles (the device share is launched over a
/// narrower tile grid, which only whole tiles allow), or the rounding leaves
/// one side with nothing.
pub(crate) fn split_columns(per_mille: u32, n: usize, k: usize) -> Option<usize> {
    let tile = G64_TILE as usize;
    if per_mille == 0 || !k.is_multiple_of(G64_K) || !n.is_multiple_of(tile) {
        return None;
    }
    let tiles = n / tile;
    let host_tiles = (tiles * per_mille as usize + 500) / 1000;
    (host_tiles > 0 && host_tiles < tiles).then(|| (tiles - host_tiles) * tile)
}

/// `DeviceView::slice` answers a core error; the family's drivers speak
/// [`ImageGenError`], so every sub-range goes through this instead.
pub(crate) trait SliceExt<'a> {
    /// Borrows `[offset, offset + length)` bytes, in family error terms.
    fn cut(&self, offset: u64, length: u64) -> Result<DeviceView<'a>, ImageGenError>;
}

impl<'a> SliceExt<'a> for DeviceView<'a> {
    fn cut(&self, offset: u64, length: u64) -> Result<DeviceView<'a>, ImageGenError> {
        self.slice(offset, length)
            .map_err(|e| ImageGenError::Backend(format!("slicing device range: {e}")))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GemmArgs {
    m: u32,
    n: u32,
    k: u32,
    // 1 when the bias binding is a real vector, 0 when the dummy stands in.
    // MSL has no device-side query for a bound buffer's length, so absence
    // must be a flag: a value sentinel (bit-exact +0.0 first word) would
    // silently drop a real bias whose first element is exactly +0.0.
    has_bias: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UnaryArgs {
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SwigluArgs {
    rows: u32,
    inner: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ModulateArgs {
    count: u32,
    period: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AddGatedArgs {
    count: u32,
    period: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct UpsampleArgs {
    batch: u32,
    channels: u32,
    h: u32,
    w: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct NormArgs {
    rows: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SoftmaxArgs {
    rows: u32,
    cols: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QkNormArgs {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    /// Elements per fused qkv row; q and k are head sections of it.
    row_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct QkNormRopeArgs {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    q_stride: u32,
    k_stride: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ConcatArgs {
    rows: u32,
    cols_a: u32,
    cols_b: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GroupNormArgs {
    batch: u32,
    num_groups: u32,
    channels_per_group: u32,
    spatial: u32,
    eps: f32,
    chunks: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Rope4dArgs {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    freqs_per_axis: u32,
    /// Elements per token row: packed tensors pass `heads * head_dim`, a fused
    /// qkv row passes its full width, so `RoPE` runs in place on fused rows.
    row_stride: u32,
    /// Where the q and k head sections start inside a row (elements).
    q_offset: u32,
    k_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RopeHalfArgs {
    tokens: u32,
    heads: u32,
    head_dim: u32,
    pinned_from: u32,
    pinned_pos: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RopeHalfTableArgs {
    tokens: u32,
    heads: u32,
    head_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SdpaArgs {
    txt_tokens: u32,
    img_tokens: u32,
    cache_tokens: u32,
    heads: u32,
    head_dim: u32,
    txt_stride: u32,
    img_stride: u32,
    /// Elements per cached row (a cached fused-qkv row is wider than a head).
    cache_stride: u32,
    /// Where the q/k/v head sections start inside a row (elements); zero for
    /// packed (non-fused) bindings.
    q_offset: u32,
    k_offset: u32,
    v_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GqaArgs {
    tokens: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    valid_keys: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct Conv2dArgs {
    batch: u32,
    in_c: u32,
    in_h: u32,
    in_w: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    k_h: u32,
    k_w: u32,
    stride: u32,
    pad: u32,
    // Presence flag, as in `GemmArgs`: the flag, not the bias values,
    // tells the kernel whether the binding is real.
    has_bias: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GemmFusedArgs {
    m: u32,
    n: u32,
    cols_a: u32,
    inner: u32,
    gu_stride: u32,
    gu_offset: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct HadamardArgs {
    rows: u32,
    cols_a: u32,
    inner: u32,
    gu_stride: u32,
    gu_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AxpyArgs {
    count: u32,
    dt: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct EmbedArgs {
    tokens: u32,
    hidden: u32,
}

// The argument blocks and the kernel headers are edited together; a drift is
// a wrong number under load, so it is a compile error here instead.
const _: () = assert!(size_of::<GemmArgs>() == 16);
const _: () = assert!(size_of::<UnaryArgs>() == 4);
const _: () = assert!(size_of::<SwigluArgs>() == 12);
const _: () = assert!(size_of::<ModulateArgs>() == 8);
const _: () = assert!(size_of::<AddGatedArgs>() == 8);
const _: () = assert!(size_of::<UpsampleArgs>() == 16);
const _: () = assert!(size_of::<NormArgs>() == 12);
const _: () = assert!(size_of::<SoftmaxArgs>() == 12);
const _: () = assert!(size_of::<QkNormArgs>() == 20);
const _: () = assert!(size_of::<QkNormRopeArgs>() == 24);
const _: () = assert!(size_of::<ConcatArgs>() == 12);
const _: () = assert!(size_of::<GroupNormArgs>() == 24);
const _: () = assert!(size_of::<Rope4dArgs>() == 28);
const _: () = assert!(size_of::<RopeHalfArgs>() == 20);
const _: () = assert!(size_of::<SdpaArgs>() == 44);
const _: () = assert!(size_of::<GqaArgs>() == 20);
const _: () = assert!(size_of::<Conv2dArgs>() == 48);
const _: () = assert!(size_of::<AxpyArgs>() == 8);
const _: () = assert!(size_of::<GemmFusedArgs>() == 28);
const _: () = assert!(size_of::<HadamardArgs>() == 20);
const _: () = assert!(size_of::<EmbedArgs>() == 8);

/// The stored format of a linear weight, taken from the tensor header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightKind {
    /// Brain float, executed natively.
    Bf16,
    /// FP8 E4M3, executed natively with the per-tensor scale in the epilogue.
    Fp8,
    /// IEEE single, executed natively.
    F32,
    /// Signed byte codes with one `f32` scale per weight row, executed
    /// natively: the codes are widened while the tile stages them and the
    /// row's scale multiplies the accumulator in the epilogue.
    Int8Row,
    /// GGUF `Q2_K` blocks along each row, decoded while the tile stages
    /// them; the reduction length must be a multiple of 256.
    Q2K,
    /// GGUF `Q3_K` blocks, as [`WeightKind::Q2K`].
    Q3K,
    /// GGUF `Q4_K` blocks, as [`WeightKind::Q2K`].
    Q4K,
    /// GGUF `Q5_K` blocks, as [`WeightKind::Q2K`].
    Q5K,
    /// GGUF `Q6_K` blocks, as [`WeightKind::Q2K`].
    Q6K,
    /// GGUF `Q8_0` blocks, as [`WeightKind::Q2K`] but 32 weights wide: the
    /// reduction length must be a multiple of 32.
    Q8_0,
}

impl WeightKind {
    /// The weights one stored block covers, which the reduction length of a
    /// product against this kind must be a multiple of; `None` for the kinds
    /// that are not stored in blocks.
    pub(crate) const fn block_elems(self) -> Option<usize> {
        match self {
            Self::Q8_0 => Some(32),
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K => Some(256),
            Self::Bf16 | Self::Fp8 | Self::F32 | Self::Int8Row => None,
        }
    }
}

/// Refuses a reduction length `k` a block-stored weight cannot hold whole
/// blocks of: a partial block would read its neighbour row's bytes.
pub(crate) fn check_reduction(
    step: &'static str,
    kind: WeightKind,
    k: usize,
) -> Result<(), ImageGenError> {
    match kind.block_elems() {
        Some(block) if !k.is_multiple_of(block) => Err(ImageGenError::Backend(format!(
            "{step}: a {kind:?} weight needs a reduction length that is a multiple of {block}, \
             got {k}"
        ))),
        _ => Ok(()),
    }
}

/// The tiled GEMM entry for a block-stored kind: the plain one, or the fused
/// residual one. `None` for a kind that is not stored in blocks.
fn block_gemm_entry(kind: WeightKind, fused: bool) -> Option<&'static str> {
    match (kind, fused) {
        (WeightKind::Q2K, false) => Some("kernel_dit_gemm64_q2k"),
        (WeightKind::Q3K, false) => Some("kernel_dit_gemm64_q3k"),
        (WeightKind::Q4K, false) => Some("kernel_dit_gemm64_q4k"),
        (WeightKind::Q5K, false) => Some("kernel_dit_gemm64_q5k"),
        (WeightKind::Q6K, false) => Some("kernel_dit_gemm64_q6k"),
        (WeightKind::Q8_0, false) => Some("kernel_dit_gemm64_q8_0"),
        (WeightKind::Q2K, true) => Some("kernel_dit_gemm64_fused_q2k"),
        (WeightKind::Q3K, true) => Some("kernel_dit_gemm64_fused_q3k"),
        (WeightKind::Q4K, true) => Some("kernel_dit_gemm64_fused_q4k"),
        (WeightKind::Q5K, true) => Some("kernel_dit_gemm64_fused_q5k"),
        (WeightKind::Q6K, true) => Some("kernel_dit_gemm64_fused_q6k"),
        (WeightKind::Q8_0, true) => Some("kernel_dit_gemm64_fused_q8_0"),
        _ => None,
    }
}

fn no_block_entry(step: &'static str, kind: WeightKind) -> ImageGenError {
    ImageGenError::Backend(format!(
        "{step}: {kind:?} is not a block-stored weight kind with a tiled GEMM entry"
    ))
}

/// Everything a GEMM entry needs to know about the weight side of a product,
/// as one value.
///
/// The fields are private and there are exactly two ways to build one:
/// [`Lin::weight`](super::lin::Lin::weight), which copies every fact the
/// loader read (format, scale, per-row scales, bias, input rotation), and
/// [`LinWeight::f32`] for a raw F32 operand that is not a checkpoint linear
/// (the VAE attention's products), which has no scale, bias or rotation to
/// forget. A call site holding a [`super::lin::Lin`] therefore cannot drop
/// its `ConvRot` rotation or its row scales: there is no field to leave out.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinWeight<'a> {
    /// BF16, `F8_E4M3`, F32 or I8 weight rows, (n, k), exactly as the
    /// checkpoint stored them.
    w: DeviceView<'a>,
    kind: WeightKind,
    /// Multiplier applied to the accumulated dot product: the FP8 tensor's
    /// `weight_scale`, or 1.0 otherwise. It rides the epilogue, so the weight
    /// is never rescaled in memory.
    scale: f32,
    /// The `n` per-row scales of an [`WeightKind::Int8Row`] weight (and of
    /// no other kind), riding the epilogue in place of `scale`.
    row_scale: Option<DeviceView<'a>>,
    /// The rotation the weight was stored under; the driver rotates the
    /// input into a scratch buffer first, never the caller's buffer.
    rotate: Option<RotGroup>,
    bias: Option<DeviceView<'a>>,
}

impl<'a> LinWeight<'a> {
    /// The same weight for an input the caller has already rotated
    /// ([`Ops::rotate`]) under the weight's own group: the driver multiplies
    /// it as given. For several weights stored under one rotation that read
    /// the same rows, so the rows are rotated once instead of once each.
    pub(crate) fn over_rotated_input(mut self) -> Self {
        self.rotate = None;
        self
    }

    /// A raw F32 `(n, k)` operand with no scale, bias or rotation.
    pub(crate) fn f32(w: DeviceView<'a>) -> Self {
        Self {
            w,
            kind: WeightKind::F32,
            scale: 1.0,
            row_scale: None,
            rotate: None,
            bias: None,
        }
    }

    /// Forces a rotation onto any weight: the refusal tests' way to build
    /// the mismatch no production constructor can.
    #[cfg(test)]
    pub(crate) fn with_rotation(mut self, rotate: Option<RotGroup>) -> Self {
        self.rotate = rotate;
        self
    }

    /// Every fact of a loaded linear. Reached through
    /// [`Lin::weight`](super::lin::Lin::weight).
    pub(super) fn of(lin: &'a super::lin::Lin) -> Self {
        Self {
            w: lin.w.view(),
            kind: lin.kind,
            scale: lin.scale,
            row_scale: lin.row_scale.as_ref().map(DeviceBuffer::view),
            rotate: lin.rotate,
            bias: lin.bias.as_ref().map(DeviceBuffer::view),
        }
    }
}

/// One matrix multiply against a linear weight stored in its native format.
pub(crate) struct GemmCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    /// The weight side: format, scales, bias and input rotation together.
    pub weight: LinWeight<'a>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// The gated half of a fused row pair: `silu(rows[r, offset + i]) *
/// rows[r, offset + inner + i]` for `i < inner`, rows `stride` wide.
#[derive(Clone, Copy)]
pub(crate) struct SwigluInput<'a> {
    pub rows: DeviceView<'a>,
    pub stride: usize,
    pub offset: usize,
    pub inner: usize,
}

/// A block's output linear with its gated residual:
/// `residual[m, n] += gate[n] * linear(x)` where `x` is the row
/// `[dense (dense_cols) | swiglu (inner)]`. Either input part may be absent,
/// not both.
pub(crate) struct LinearResidualCall<'a> {
    pub step: &'static str,
    /// The stream, `(m, n)`, updated in place.
    pub residual: DeviceView<'a>,
    /// Per-column gate, `n` values.
    pub gate: DeviceView<'a>,
    /// Packed `(m, dense_cols)` rows, the leading part of the input.
    pub dense: Option<DeviceView<'a>>,
    pub dense_cols: usize,
    /// The trailing part of the input, formed from a gate/up row pair.
    pub swiglu: Option<SwigluInput<'a>>,
    /// As [`GemmCall::weight`]; a rotation applies to the formed
    /// `[dense | swiglu]` row.
    pub weight: LinWeight<'a>,
    pub m: usize,
    pub n: usize,
}

/// The `ConvRot` rotation of a linear's input rows: `out[r] = rot(x[r])` with
/// `x = [dense (dense_cols) | swiglu (inner)]` formed as the fused linear
/// forms it, `rot` multiplying each 256-wide group by `H`. `out` is packed,
/// `dense_cols + inner` wide, and must not alias either input.
pub(crate) struct RotateCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub dense: Option<DeviceView<'a>>,
    pub dense_cols: usize,
    pub swiglu: Option<SwigluInput<'a>>,
    pub rows: usize,
    pub group: RotGroup,
}

/// Joint-sequence scaled dot-product attention (the transformer's blocks).
///
/// Fused-row contract (Task 3): every q/k/v binding is a buffer of token rows
/// `stride` elements wide, and `q_offset`/`k_offset`/`v_offset` give where the
/// q, k and v head sections start inside a row. The transformer passes one
/// fused qkv view three times with offsets `0`, `heads * head_dim` and
/// `2 * heads * head_dim`; the VAE passes separate packed tensors with all
/// offsets zero. Head `h` of a row starts at `row * stride + offset +
/// h * head_dim`. The cached rows carry the same layout as the live rows.
pub(crate) struct SdpaCall<'a> {
    pub step: &'static str,
    pub out_txt: DeviceView<'a>,
    pub out_img: DeviceView<'a>,
    pub q_txt: DeviceView<'a>,
    pub k_txt: DeviceView<'a>,
    pub v_txt: DeviceView<'a>,
    pub q_img: DeviceView<'a>,
    pub k_img: DeviceView<'a>,
    pub v_img: DeviceView<'a>,
    /// Where the q/k/v head sections start inside a row (elements).
    pub q_offset: usize,
    pub k_offset: usize,
    pub v_offset: usize,
    /// Cached reference-token keys/values, attended between the txt and img
    /// rows (the reference's `[txt, cached_ref, img]` key order);
    /// `cache_tokens == 0` binds the dummy. Softmax is order-invariant, so
    /// the host twin scores cache rows last without changing the result.
    pub cache_k: DeviceView<'a>,
    pub cache_v: DeviceView<'a>,
    /// Elements per cached row (a cached fused-qkv row is wider than a head).
    pub cache_stride: usize,
    pub txt_tokens: usize,
    pub img_tokens: usize,
    pub cache_tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Elements per token row in the strided q/k/v buffers (a fused qkv row).
    pub txt_stride: usize,
    pub img_stride: usize,
    /// Mask every live key after the query's own joint row (`s > t`): a
    /// prefix whose rows never see later ones. Cached rows are never
    /// masked: they stand for the sequence before the live rows, so a
    /// later segment of a causal prefix can run on its own.
    pub causal: bool,
}

/// Keys and values narrowed to packed half rows (see [`Ops::narrow_kv`]).
pub(crate) struct NarrowKvCall<'a> {
    pub step: &'static str,
    /// `(rows, heads * head_dim)` halves out.
    pub k_half: DeviceView<'a>,
    pub v_half: DeviceView<'a>,
    /// `(rows, heads * head_dim)` f32 in.
    pub k: DeviceView<'a>,
    pub v: DeviceView<'a>,
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// Grouped-query causal attention (the text encoder's prefill).
pub(crate) struct GqaCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub q: DeviceView<'a>,
    pub k: DeviceView<'a>,
    pub v: DeviceView<'a>,
    pub tokens: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Keys at or beyond this index are masked for every row; `tokens`
    /// masks nothing (the plain causal answer). A padded prompt passes its
    /// real length so the pad rows attend the real keys and no pad key.
    pub valid_keys: usize,
}

/// One rotate-half rotation of a (tokens, heads, `head_dim`) tensor.
pub(crate) struct RopeHalfCall<'a> {
    pub step: &'static str,
    pub tensor: DeviceView<'a>,
    pub freqs: DeviceView<'a>,
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Rows from this one on turn by `pinned_pos` instead of their own
    /// index; `tokens` pins nothing.
    pub pinned_from: usize,
    /// The position the pinned rows turn by.
    pub pinned_pos: u32,
}

/// One rotate-half rotation of a (tokens, heads, `head_dim`) tensor by a
/// per-token angle table.
pub(crate) struct RopeHalfTableCall<'a> {
    pub step: &'static str,
    pub tensor: DeviceView<'a>,
    /// `(tokens, head_dim / 2)` cosines.
    pub cos: DeviceView<'a>,
    /// `(tokens, head_dim / 2)` sines.
    pub sin: DeviceView<'a>,
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
}

/// One 2D convolution of the VAE decoder.
pub(crate) struct Conv2dCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    pub weight: DeviceView<'a>,
    pub bias: Option<DeviceView<'a>>,
    pub batch: usize,
    pub in_c: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub out_c: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub k_h: usize,
    pub k_w: usize,
    pub stride: usize,
    pub pad: usize,
}

/// Group normalization of the VAE decoder.
pub(crate) struct GroupNormCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    pub weight: DeviceView<'a>,
    pub bias: DeviceView<'a>,
    pub batch: usize,
    pub groups: usize,
    pub channels_per_group: usize,
    pub spatial: usize,
    pub eps: f32,
}

/// RMS normalization over rows of `dim`.
pub(crate) struct NormCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    pub weight: DeviceView<'a>,
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
}

/// Weightless `LayerNorm` over rows of `dim`: mean-subtracting, with no
/// affine parameters (the transformer blocks' `elementwise_affine=False`
/// norms, which are *not* the `RMSNorm` the text encoder uses).
pub(crate) struct LayerNormCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
}

/// QK-norm: RMS normalization with a per-dimension scale over the q and k
/// head sections of fused qkv rows, applied in place before `RoPE`.
pub(crate) struct QkNormCall<'a> {
    pub step: &'static str,
    /// Fused qkv rows; q occupies `[0, heads * head_dim)`, k the next
    /// `heads * head_dim` elements of the row.
    pub qkv: DeviceView<'a>,
    pub q_scale: DeviceView<'a>,
    pub k_scale: DeviceView<'a>,
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub row_stride: usize,
    pub eps: f32,
}

/// QK-norm then interleaved `RoPE` from a per-token angle table, in place,
/// over separate packed q and k buffers (a block whose q, k and v come from
/// three separate linears). Pair `i` of a head, `(x[2i], x[2i+1])`, turns
/// by the angle whose cosine and sine are column `i` of `cos`/`sin`, each
/// `(tokens, head_dim / 2)`.
pub(crate) struct QkNormRopeCall<'a> {
    pub step: &'static str,
    pub q: DeviceView<'a>,
    pub k: DeviceView<'a>,
    pub q_scale: DeviceView<'a>,
    pub k_scale: DeviceView<'a>,
    pub cos: DeviceView<'a>,
    pub sin: DeviceView<'a>,
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Elements per token row of each buffer.
    pub q_stride: usize,
    pub k_stride: usize,
    pub eps: f32,
}

/// Row-wise concatenation: `out[r] = [a[r], b[r]]` (the single block's
/// `linear2` input, the reference's concatenation of attention and MLP
/// output).
pub(crate) struct ConcatCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub a: DeviceView<'a>,
    pub b: DeviceView<'a>,
    pub rows: usize,
    pub cols_a: usize,
    pub cols_b: usize,
}

/// `AdaLN` modulation: `out = x * (1 + scale) + shift`, with the per-dimension
/// `scale`/`shift` vectors of `period` elements broadcast over the rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModulateCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub x: DeviceView<'a>,
    pub scale: DeviceView<'a>,
    pub shift: DeviceView<'a>,
    pub count: usize,
    pub period: usize,
}

/// Gated residual add: `out = a + gate * b`, with `gate` a per-dimension
/// vector of `period` elements broadcast over the rows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AddGatedCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub a: DeviceView<'a>,
    pub gate: DeviceView<'a>,
    pub b: DeviceView<'a>,
    pub count: usize,
    pub period: usize,
}

/// Nearest-neighbour 2x spatial upsampling of an NCHW f32 field.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UpsampleCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub input: DeviceView<'a>,
    pub batch: usize,
    pub channels: usize,
    pub h: usize,
    pub w: usize,
}

/// 4-axis interleaved `RoPE` applied to Q and K in one launch.
///
/// Fused-row contract (Task 3): the q and k bindings are token-row buffers
/// `row_stride` elements wide, and `q_offset`/`k_offset` give where the q and
/// k head sections start inside a row. The transformer binds the same fused
/// qkv buffer twice with offsets `0` and `heads * head_dim`, so one launch
/// rotates each section exactly once and the v section (which no offset
/// points at) is never touched; packed separate q/k tensors pass zero for
/// both. Head `h` of a row starts at `row * row_stride + offset +
/// h * head_dim`.
pub(crate) struct Rope4dCall<'a> {
    pub step: &'static str,
    pub q: DeviceView<'a>,
    pub k: DeviceView<'a>,
    /// (tokens, 4) axis positions as f32.
    pub positions: DeviceView<'a>,
    pub freqs: DeviceView<'a>,
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub freqs_per_axis: usize,
    /// Elements per token row of the q/k buffers.
    pub row_stride: usize,
    /// Where the q and k head sections start inside a row (elements).
    pub q_offset: usize,
    pub k_offset: usize,
}

/// Embedding gather: `tokens` rows of a BF16 table, widened to f32 on write.
pub(crate) struct EmbedCall<'a> {
    pub step: &'static str,
    pub out: DeviceView<'a>,
    pub table: DeviceView<'a>,
    pub ids: DeviceView<'a>,
    pub tokens: usize,
    pub hidden: usize,
}

/// The driver every image-family component shares.
#[derive(Debug)]
pub(crate) struct Ops {
    backend: Arc<dyn Backend>,
    /// A zero-filled 4-byte buffer bound wherever an optional bias is absent,
    /// so every launch of an entry point binds the same buffer count.
    dummy: DeviceBuffer,
    /// Released [`Scratch`] buffers by byte length, handed out again before
    /// the device is asked for fresh memory. See [`Ops::alloc_f32`].
    pool: Mutex<HashMap<u64, Vec<DeviceBuffer>>>,
    /// Whether the module carries [`HALF_KV_KERNELS`], so [`Ops::sdpa`]
    /// narrows K and V once instead of in every query tile.
    half_kv: bool,
    /// Thousandths of a large per-row INT8 projection's columns the host
    /// computes while the device computes the rest; 0 keeps every column on
    /// the device. See [`Ops::with_host_share`].
    host_share: u32,
    /// The smallest projection, in multiply-adds, the host is given a share
    /// of: [`HOST_MIN_PRODUCTS`] outside the tests that split a small one.
    host_min_products: usize,
    /// The fewest rows [`Ops::gqa`] sends to the fused tile
    /// ([`FUSED_GQA_KERNEL`]); `usize::MAX` on a device without it.
    gqa_fused_min: usize,
}

/// A pooled working buffer: derefs to the [`DeviceBuffer`] it holds and goes
/// back to its [`Ops`]'s pool when dropped, not to the device.
///
/// Reuse while earlier launches are still queued is safe because every
/// launch lands, in issue order, in the backend's one serial queue: a launch
/// that writes a recycled buffer runs after every launch that read it.
#[derive(Debug)]
pub(crate) struct Scratch<'o> {
    buffer: Option<DeviceBuffer>,
    pool: &'o Mutex<HashMap<u64, Vec<DeviceBuffer>>>,
}

impl Deref for Scratch<'_> {
    type Target = DeviceBuffer;

    fn deref(&self) -> &DeviceBuffer {
        self.buffer
            .as_ref()
            .expect("a scratch buffer is only taken by its own drop")
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(buffer.len())
                .or_default()
                .push(buffer);
        }
    }
}

/// Speed-only entries [`Ops::sdpa`] uses when the module carries both: K
/// and V narrowed to half once (`kernel_dit_kv_half_f32`), then the 128-wide
/// bidirectional attention reading those rows. The values are the ones the
/// f32 entry stages, so the output is the same bits either way; a module
/// without them (the CUDA set today) keeps the f32 entry rather than being
/// refused.
///
/// The third entry reads a cache that is *stored* as half
/// ([`Ops::sdpa_half_cache`]): the cached rows are narrowed once, when the
/// cache is written, instead of on every call.
pub(crate) const HALF_KV_KERNELS: [&str; 3] = [
    "kernel_dit_kv_half_f32",
    "kernel_dit_flash_sdpa_d128_kvh",
    "kernel_dit_flash_sdpa_d128_kvhc",
];

/// The fused causal grouped-query tile for 128-wide heads. Optional, like
/// [`HALF_KV_KERNELS`]: a device without it keeps the per-row kernel.
pub(crate) const FUSED_GQA_KERNEL: &str = "kernel_dit_flash_gqa_d128_f32";
/// Query rows per threadgroup of the fused grouped-query tile.
const FUSED_GQA_ROWS: u32 = 64;
/// Threads per threadgroup of the fused grouped-query tile.
const FUSED_GQA_THREADS: u32 = 256;
/// The head width the fused grouped-query tile is instantiated for.
const FUSED_GQA_HEAD_DIM: usize = 128;
/// The fewest rows sent to the fused grouped-query tile. A prompt without a
/// picture is tens of rows and its attention is not worth moving: below this
/// the per-row kernel keeps its own summation order, so a text-only prompt's
/// features - and the picture they condition - stay bit for bit what they
/// were. A prompt carrying a picture is a thousand rows and up.
const GQA_FUSED_MIN_TOKENS: usize = 768;

/// Every diffusion kernel entry this driver launches: the module's full
/// registration in `metal/diffusion/diffusion.metal`. [`Ops::new`] probes the device
/// for all of them, so a build or device without the set is refused at load
/// naming what is missing, and a launch can never fall back to a host twin
/// unnoticed. A name launched here but absent from this list is a driver bug.
pub(crate) const REQUIRED_KERNELS: &[&str] = &[
    "kernel_dit_silu_f32",
    "kernel_dit_swiglu_f32",
    "kernel_dit_swiglu2_f32",
    "kernel_dit_modulate_f32",
    "kernel_dit_add_gated_f32",
    "kernel_dit_add_f32",
    "kernel_dit_axpy_f32",
    "kernel_dit_gemm_bf16",
    "kernel_dit_gemm_fp8",
    "kernel_dit_gemm_f32",
    "kernel_dit_rmsnorm_f32",
    "kernel_dit_layer_norm_f32",
    "kernel_dit_softmax_rows_f32",
    "kernel_dit_qk_norm_f32",
    "kernel_dit_concat_rows_f32",
    "kernel_dit_sdpa_f32",
    "kernel_dit_gqa_f32",
    "kernel_dit_rope_4d",
    "kernel_dit_rope_half",
    "kernel_dit_rope_half_table",
    "kernel_dit_conv2d_f32",
    "kernel_dit_group_norm_stats_f32",
    "kernel_dit_group_norm_apply_f32",
    "kernel_dit_upsample_nearest_f32",
    "kernel_dit_transpose_f32",
    "kernel_dit_embed_bf16_f32",
    "kernel_dit_gemm64_f32",
    "kernel_dit_gemm64_bf16",
    "kernel_dit_gemm64_fp8",
    "kernel_dit_conv2d_gemm_f32",
    "kernel_dit_flash_sdpa_f32",
    "kernel_dit_flash_sdpa_causal_f32",
    "kernel_dit_flash_sdpa_d128_f32",
    "kernel_dit_flash_sdpa_causal_d128_f32",
    "kernel_dit_tanh_f32",
    "kernel_dit_gelu_tanh_f32",
    "kernel_dit_qk_norm_rope_f32",
    "kernel_dit_gemm64_fused_f32",
    "kernel_dit_gemm64_fused_bf16",
    "kernel_dit_gemm64_fused_fp8",
    "kernel_dit_gemm_i8",
    "kernel_dit_gemm64_i8",
    "kernel_dit_gemm64_fused_i8",
    "kernel_dit_gemm64_q4k",
    "kernel_dit_gemm64_q6k",
    "kernel_dit_gemm64_fused_q4k",
    "kernel_dit_gemm64_fused_q6k",
    "kernel_dit_gemm64_q2k",
    "kernel_dit_gemm64_q3k",
    "kernel_dit_gemm64_q5k",
    "kernel_dit_gemm64_q8_0",
    "kernel_dit_gemm64_fused_q2k",
    "kernel_dit_gemm64_fused_q3k",
    "kernel_dit_gemm64_fused_q5k",
    "kernel_dit_gemm64_fused_q8_0",
    "kernel_dit_hadamard256_f32",
    "kernel_dit_channel_rms_inv_f32",
    "kernel_dit_conv2d_rms_gemm_f32",
    "kernel_dit_conv2d_up2_gemm_f32",
    "kernel_dit_dup_up_add_f32",
    "kernel_dit_avg_down_add_f32",
];

impl Ops {
    /// Wraps `backend`, probing it for every entry in [`REQUIRED_KERNELS`].
    ///
    /// The probe resolves each entry without launching it
    /// ([`Backend::max_block_threads`] answers `None` for an entry the built
    /// module does not export - the same existence probe the engine's kernel
    /// variant tuner relies on), so a device carrying only part of the set
    /// fails here, naming every missing entry, instead of failing mid-
    /// generation on the first launch of the one nobody checked.
    ///
    /// # Errors
    /// [`ImageGenError::Backend`] naming the backend and every missing entry.
    pub(crate) fn new(backend: &Arc<dyn Backend>) -> Result<Self, ImageGenError> {
        let missing: Vec<&str> = REQUIRED_KERNELS
            .iter()
            .copied()
            .filter(|entry| {
                backend
                    .max_block_threads(KernelRef::new(MODULE, entry))
                    .is_none()
            })
            .collect();
        if !missing.is_empty() {
            return Err(ImageGenError::Backend(format!(
                "the {} backend does not expose the diffusion kernel module: missing [{}]",
                backend.backend_name(),
                missing.join(", ")
            )));
        }
        let half_kv = HALF_KV_KERNELS.iter().all(|entry| {
            backend
                .max_block_threads(KernelRef::new(MODULE, entry))
                .is_some()
        });
        // The tile needs its full threadgroup: a pipeline the device caps
        // below it (the cap follows register use) keeps the per-row kernel.
        let fused_gqa = backend
            .max_block_threads(KernelRef::new(MODULE, FUSED_GQA_KERNEL))
            .is_some_and(|threads| threads >= FUSED_GQA_THREADS);
        let dummy = alloc(backend, 4).map_err(|e| ImageGenError::Backend(e.to_string()))?;
        backend
            .fill_zero(dummy.view())
            .map_err(|e| ImageGenError::Backend(e.to_string()))?;
        Ok(Self {
            backend: Arc::clone(backend),
            dummy,
            pool: Mutex::default(),
            half_kv,
            host_share: 0,
            host_min_products: HOST_MIN_PRODUCTS,
            gqa_fused_min: if fused_gqa {
                GQA_FUSED_MIN_TOKENS
            } else {
                usize::MAX
            },
        })
    }

    /// The oracle seam's driver: wraps `backend` without probing the kernel
    /// set, because the oracle tests call the host twins directly and never
    /// launch. Production has exactly one constructor, [`Ops::new`], and it
    /// refuses a device that does not carry the full set.
    #[cfg(test)]
    pub(crate) fn for_host_twins(backend: &Arc<dyn Backend>) -> Result<Self, ImageGenError> {
        let dummy = alloc(backend, 4).map_err(|e| ImageGenError::Backend(e.to_string()))?;
        backend
            .fill_zero(dummy.view())
            .map_err(|e| ImageGenError::Backend(e.to_string()))?;
        Ok(Self {
            backend: Arc::clone(backend),
            dummy,
            pool: Mutex::default(),
            half_kv: false,
            host_share: 0,
            host_min_products: HOST_MIN_PRODUCTS,
            gqa_fused_min: usize::MAX,
        })
    }

    /// Splits every large per-row INT8 projection between the device and the
    /// host's matrix library: `per_mille` thousandths of the columns (rounded
    /// to whole 64-column tiles) are multiplied on the host, in the device's
    /// own buffers, while the device multiplies the rest.
    ///
    /// The split is a function of the projection's shape and this share
    /// alone, so a job's answer does not depend on timing; but the host's
    /// columns are summed in the matrix library's order, not the tile's, so
    /// a different share is a different (equally valid) rounding of the same
    /// product. Zero is the device-only path, bit for bit.
    ///
    /// # Errors
    /// [`ImageGenError::Backend`] for a share of 1000 or more, or a nonzero
    /// share on a device whose buffers the host cannot multiply into.
    pub(crate) fn with_host_share(mut self, per_mille: u32) -> Result<Self, ImageGenError> {
        if per_mille >= 1000 {
            return Err(ImageGenError::Backend(format!(
                "a host share of {per_mille}/1000 leaves the device nothing to compute"
            )));
        }
        if per_mille > 0 && self.backend.as_host_gemm().is_none() {
            return Err(ImageGenError::Backend(format!(
                "the {} backend has no host multiplier, so no share of a projection can be given to the host",
                self.backend.backend_name()
            )));
        }
        self.host_share = per_mille;
        Ok(self)
    }

    /// Sends every grouped-query attention the fused tile can take to it,
    /// whatever its row count, so a test can grade the tile on a prompt
    /// short enough to have a reference. A device without the tile keeps
    /// the per-row kernel.
    #[cfg(test)]
    pub(crate) fn fusing_short_prompts(mut self) -> Self {
        if self.gqa_fused_min != usize::MAX {
            self.gqa_fused_min = 0;
        }
        self
    }

    /// Whether [`Ops::gqa`] runs `tokens` rows of `head_dim`-wide heads on
    /// the fused tile.
    #[cfg(test)]
    pub(crate) fn fuses_gqa(&self, tokens: usize, head_dim: usize) -> bool {
        head_dim == FUSED_GQA_HEAD_DIM && tokens >= self.gqa_fused_min
    }

    /// Shares projections of every size, so a test can split one that is
    /// small enough to grade against a reference.
    #[cfg(test)]
    pub(crate) fn sharing_small_projections(mut self) -> Self {
        self.host_min_products = 0;
        self
    }

    /// How many leading columns the device keeps of an `(m, n, k)` projection
    /// the host shares, having waited for the device when it is shared: the
    /// host reads the projection's input, and its own columns of a stream it
    /// adds into, which the device may still be writing. `None` when the
    /// device computes all of it.
    fn device_cols(
        &self,
        step: &'static str,
        kind: WeightKind,
        (m, n, k): (usize, usize, usize),
    ) -> Result<Option<usize>, ImageGenError> {
        if kind != WeightKind::Int8Row
            || m.saturating_mul(n).saturating_mul(k) < self.host_min_products
        {
            return Ok(None);
        }
        let split = split_columns(self.host_share, n, k);
        if split.is_some() {
            self.backend.sync().map_err(fail(step))?;
        }
        Ok(split)
    }

    /// Runs the host's columns of a split projection whose device share was
    /// just launched: hands the device its share without waiting, then
    /// multiplies on this thread.
    fn host_columns(&self, share: &HostColumns<'_>) -> Result<(), ImageGenError> {
        let step = share.step;
        let (m, n, k) = share.shape;
        let (Some(host), Some(row_scale)) = (self.backend.as_host_gemm(), share.weight.row_scale)
        else {
            return Err(ImageGenError::Backend(format!(
                "{step}: a projection was split without a host multiplier or row scales"
            )));
        };
        self.backend.submit().map_err(fail(step))?;
        host.gemm_i8_rows(&shiso_core::HostGemmDesc {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            col_start: share.device_cols as u32,
            col_end: n as u32,
            input: share.input,
            weight: share.weight.w,
            row_scale,
            bias: share.weight.bias,
            gate: share.gate,
            out: share.out,
        })
        .map_err(fail(step))
    }

    /// Whether a 128-wide-head attention cache can be kept as packed half
    /// rows ([`Ops::narrow_kv`], [`Ops::sdpa_half_cache`]): true when the
    /// module carries [`HALF_KV_KERNELS`]. A device without them keeps its
    /// cache in f32 and attends it through [`Ops::sdpa`].
    pub(crate) fn half_cache(&self) -> bool {
        self.half_kv
    }

    /// The wrapped device, for direct copies and imports.
    pub(crate) fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }

    /// A zero-filled 4-byte view, bound wherever an optional operand is absent.
    pub(crate) fn dummy_view(&self) -> DeviceView<'_> {
        self.dummy.view()
    }

    /// An uninitialized f32 working buffer of `count` elements, from the pool
    /// when a released one has the same length.
    ///
    /// A 1024x1024 step allocates ~12 GB of activations, layer after layer of
    /// the same few shapes. Fresh, every one is new pages the GPU faults in
    /// on first touch - ~3.3 GB/s on an M1 Max, which made a 160 ms linear
    /// take 300 ms - and the step's one command buffer holds every released
    /// one until it completes. Pooled, a step touches one layer's worth.
    /// [`Ops::trim_pool`] gives the memory back after a generation.
    pub(crate) fn alloc_f32(
        &self,
        step: &'static str,
        count: usize,
    ) -> Result<Scratch<'_>, ImageGenError> {
        let bytes = u64::try_from(count).unwrap_or(u64::MAX).saturating_mul(4);
        let reused = self
            .pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(&bytes)
            .and_then(Vec::pop);
        let buffer = match reused {
            Some(buffer) => buffer,
            None => alloc(&self.backend, bytes).map_err(fail(step))?,
        };
        Ok(Scratch {
            buffer: Some(buffer),
            pool: &self.pool,
        })
    }

    /// An uninitialized f32 buffer of `count` elements outside the pool, for
    /// a value that outlives the forward pass that made it.
    pub(crate) fn alloc_owned_f32(
        &self,
        step: &'static str,
        count: usize,
    ) -> Result<DeviceBuffer, ImageGenError> {
        alloc(
            &self.backend,
            u64::try_from(count).unwrap_or(u64::MAX).saturating_mul(4),
        )
        .map_err(fail(step))
    }

    /// Frees every pooled buffer.
    pub(crate) fn trim_pool(&self) {
        self.pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Uploads f32 values into a buffer of their own, outside the pool:
    /// weights and other values that live as long as the model.
    pub(crate) fn upload_f32(
        &self,
        step: &'static str,
        values: &[f32],
    ) -> Result<DeviceBuffer, ImageGenError> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = alloc(&self.backend, bytes.len() as u64).map_err(fail(step))?;
        self.backend
            .copy_h2d(buffer.view(), &bytes)
            .map_err(fail(step))?;
        Ok(buffer)
    }

    /// Uploads f32 values into a pooled working buffer.
    pub(crate) fn upload_scratch(
        &self,
        step: &'static str,
        values: &[f32],
    ) -> Result<Scratch<'_>, ImageGenError> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = self.alloc_f32(step, values.len())?;
        self.backend
            .copy_h2d(buffer.view(), &bytes)
            .map_err(fail(step))?;
        Ok(buffer)
    }

    /// Uploads token ids.
    pub(crate) fn upload_u32(
        &self,
        step: &'static str,
        values: &[u32],
    ) -> Result<DeviceBuffer, ImageGenError> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = alloc(&self.backend, bytes.len() as u64).map_err(fail(step))?;
        self.backend
            .copy_h2d(buffer.view(), &bytes)
            .map_err(fail(step))?;
        Ok(buffer)
    }

    /// Reads back `count` f32 elements.
    pub(crate) fn download(
        &self,
        step: &'static str,
        view: DeviceView<'_>,
        count: usize,
    ) -> Result<Vec<f32>, ImageGenError> {
        let mut bytes = vec![0u8; count * 4];
        self.backend
            .copy_d2h(view, &mut bytes)
            .map_err(fail(step))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect())
    }

    /// Device-to-device contiguous copy.
    pub(crate) fn copy(
        &self,
        step: &'static str,
        dst: DeviceView<'_>,
        src: DeviceView<'_>,
    ) -> Result<(), ImageGenError> {
        self.backend.copy_d2d(dst, src).map_err(fail(step))
    }

    fn launch(
        &self,
        step: &'static str,
        entry: &'static str,
        grid: Extent3,
        block: Extent3,
        args: &[KernelArg<'_>],
    ) -> Result<(), ImageGenError> {
        self.backend
            .run(
                KernelRef::new(MODULE, entry),
                &LaunchArgs {
                    grid,
                    block,
                    smem_bytes: 0,
                    args,
                },
            )
            .map_err(fail(step))
    }

    fn elementwise(
        &self,
        step: &'static str,
        entry: &'static str,
        count: usize,
        buffers: &[DeviceView<'_>],
    ) -> Result<(), ImageGenError> {
        let count = count as u32;
        let args = UnaryArgs { count };
        let mut kernel_args: Vec<KernelArg<'_>> = vec![KernelArg::Bytes(bytemuck::bytes_of(&args))];
        kernel_args.extend(buffers.iter().copied().map(KernelArg::Buffer));
        self.launch(
            step,
            entry,
            Extent3::linear(grid_for(count, BLOCK)),
            Extent3::linear(BLOCK),
            &kernel_args,
        )
    }

    /// out[i] = silu(input[i]).
    pub(crate) fn silu(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        input: DeviceView<'_>,
        count: usize,
    ) -> Result<(), ImageGenError> {
        self.elementwise(step, "kernel_dit_silu_f32", count, &[out, input])
    }

    /// out[i] = tanh(input[i]).
    pub(crate) fn tanh(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        input: DeviceView<'_>,
        count: usize,
    ) -> Result<(), ImageGenError> {
        self.elementwise(step, "kernel_dit_tanh_f32", count, &[out, input])
    }

    /// out[i] = gelu(input[i]), tanh approximation.
    pub(crate) fn gelu_tanh(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        input: DeviceView<'_>,
        count: usize,
    ) -> Result<(), ImageGenError> {
        self.elementwise(step, "kernel_dit_gelu_tanh_f32", count, &[out, input])
    }

    /// `SwiGLU` over a fused row: out[r, i] = silu(in[r, i]) * in[r, inner + i].
    ///
    /// The reference's activation gates with the *first* half of the row
    /// (the reference chunks the row in two and applies `silu` to the first
    /// chunk), so the double-block MLP and the single-block `linear1` both
    /// emit (gate, value) in that order. The kernel reads one strided buffer
    /// (the single block's halves start mid-row) and writes a packed
    /// (rows, inner) result.
    pub(crate) fn swiglu(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        input: DeviceView<'_>,
        rows: usize,
        inner: usize,
        stride: usize,
    ) -> Result<(), ImageGenError> {
        let args = SwigluArgs {
            rows: rows as u32,
            inner: inner as u32,
            stride: stride as u32,
        };
        self.launch(
            step,
            "kernel_dit_swiglu_f32",
            Extent3::new(grid_for(inner as u32, BLOCK), rows as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(input),
            ],
        )
    }

    /// out[i] = silu(a[i]) * b[i] over two packed buffers (the text encoder's
    /// separate gate/up projections, where `a` is the gate: the same
    /// first-half gating the fused-row `swiglu` applies).
    pub(crate) fn swiglu2(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        a: DeviceView<'_>,
        b: DeviceView<'_>,
        count: usize,
    ) -> Result<(), ImageGenError> {
        self.elementwise(step, "kernel_dit_swiglu2_f32", count, &[out, a, b])
    }

    /// out = x * (1 + scale) + shift, with `scale`/`shift` a per-dimension
    /// vector of `period` elements broadcast over rows (the `AdaLN` modulation).
    pub(crate) fn modulate(&self, call: &ModulateCall<'_>) -> Result<(), ImageGenError> {
        let ModulateCall {
            step,
            out,
            x,
            scale,
            shift,
            count,
            period,
        } = *call;
        let args = ModulateArgs {
            count: count as u32,
            period: period as u32,
        };
        self.launch(
            step,
            "kernel_dit_modulate_f32",
            Extent3::linear(grid_for(count as u32, BLOCK)),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(x),
                KernelArg::Buffer(scale),
                KernelArg::Buffer(shift),
            ],
        )
    }

    /// out = a + gate * b, with `gate` a per-dimension vector of `period`
    /// elements broadcast over rows (the gated residual add).
    pub(crate) fn add_gated(&self, call: &AddGatedCall<'_>) -> Result<(), ImageGenError> {
        let AddGatedCall {
            step,
            out,
            a,
            gate,
            b,
            count,
            period,
        } = *call;
        let args = AddGatedArgs {
            count: count as u32,
            period: period as u32,
        };
        self.launch(
            step,
            "kernel_dit_add_gated_f32",
            Extent3::linear(grid_for(count as u32, BLOCK)),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(a),
                KernelArg::Buffer(gate),
                KernelArg::Buffer(b),
            ],
        )
    }

    /// out = a + b, elementwise.
    pub(crate) fn add(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        a: DeviceView<'_>,
        b: DeviceView<'_>,
        count: usize,
    ) -> Result<(), ImageGenError> {
        self.elementwise(step, "kernel_dit_add_f32", count, &[out, a, b])
    }

    /// out = x + dt * v (the Euler latent update).
    pub(crate) fn axpy(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        x: DeviceView<'_>,
        v: DeviceView<'_>,
        count: usize,
        dt: f32,
    ) -> Result<(), ImageGenError> {
        let args = AxpyArgs {
            count: count as u32,
            dt,
        };
        self.launch(
            step,
            "kernel_dit_axpy_f32",
            Extent3::linear(grid_for(count as u32, BLOCK)),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(x),
                KernelArg::Buffer(v),
            ],
        )
    }

    /// Uploads f32 values over a device range. Only the host twins need it:
    /// every kernel writes its own output.
    #[cfg(test)]
    fn write_back(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        values: &[f32],
    ) -> Result<(), ImageGenError> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.backend.copy_h2d(out, &bytes).map_err(fail(step))
    }

    /// out[m,n] = input[m,k] @ weight[n,k]^T * `weight_scale` + bias[n].
    ///
    /// The weight is read in its stored format - BF16 or `F8_E4M3` bytes - and
    /// the scale multiplies the accumulator, never the weight in memory.
    ///
    /// A rotated weight's input is rotated into a pooled scratch buffer here,
    /// the one place every linear passes through, so no call site can forget
    /// it and the caller's input is never written.
    pub(crate) fn gemm(&self, call: &GemmCall<'_>) -> Result<(), ImageGenError> {
        let lw = &call.weight;
        let scale_arg = scale_binding(call.step, lw)?;
        let rotated;
        let input = match lw.rotate {
            Some(group) => {
                rotated = self.alloc_f32(call.step, call.m * call.k)?;
                self.rotate(&RotateCall {
                    step: call.step,
                    out: rotated.view(),
                    dense: Some(call.input),
                    dense_cols: call.k,
                    swiglu: None,
                    rows: call.m,
                    group,
                })?;
                rotated.view()
            }
            None => call.input,
        };
        let args = GemmArgs {
            m: call.m as u32,
            n: call.n as u32,
            k: call.k as u32,
            has_bias: u32::from(lw.bias.is_some()),
        };
        let bias = lw.bias.unwrap_or(self.dummy.view());
        // The simdgroup tile stages whole 16-wide k slices; every linear in
        // the family qualifies, and the scalar kernels keep any other shape.
        let tiled = call.k.is_multiple_of(G64_K);
        check_reduction(call.step, lw.kind, call.k)?;
        let entry = match (lw.kind, tiled) {
            (WeightKind::Fp8, true) => "kernel_dit_gemm64_fp8",
            (WeightKind::Bf16, true) => "kernel_dit_gemm64_bf16",
            (WeightKind::F32, true) => "kernel_dit_gemm64_f32",
            (WeightKind::Int8Row, true) => "kernel_dit_gemm64_i8",
            (
                kind @ (WeightKind::Q2K
                | WeightKind::Q3K
                | WeightKind::Q4K
                | WeightKind::Q5K
                | WeightKind::Q6K
                | WeightKind::Q8_0),
                _,
            ) => block_gemm_entry(kind, false).ok_or_else(|| no_block_entry(call.step, kind))?,
            (WeightKind::Fp8, false) => "kernel_dit_gemm_fp8",
            (WeightKind::Bf16, false) => "kernel_dit_gemm_bf16",
            (WeightKind::F32, false) => "kernel_dit_gemm_f32",
            (WeightKind::Int8Row, false) => "kernel_dit_gemm_i8",
        };
        // A shared projection launches the device over its leading tiles
        // only; the entry and its arguments are the whole projection's, so
        // each device column is the value the unsplit launch computes.
        let shape = (call.m, call.n, call.k);
        let split = self.device_cols(call.step, lw.kind, shape)?;
        let (grid, block) = if tiled {
            (
                Extent3::new(
                    grid_for(split.unwrap_or(call.n) as u32, G64_TILE),
                    grid_for(call.m as u32, G64_TILE),
                    1,
                ),
                Extent3::linear(G64_THREADS),
            )
        } else {
            (
                Extent3::new(
                    grid_for(call.n as u32, GEMM_TILE),
                    grid_for(call.m as u32, GEMM_TILE),
                    1,
                ),
                Extent3::new(GEMM_TILE, GEMM_TILE, 1),
            )
        };
        self.launch(
            call.step,
            entry,
            grid,
            block,
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(input),
                KernelArg::Buffer(lw.w),
                scale_arg,
                KernelArg::Buffer(bias),
            ],
        )?;
        match split {
            Some(device_cols) => self.host_columns(&HostColumns {
                step: call.step,
                device_cols,
                shape,
                input,
                weight: lw,
                gate: None,
                out: call.out,
            }),
            None => Ok(()),
        }
    }

    /// `residual += gate * linear([dense | swiglu])` in one launch: the
    /// input row is formed while the tile stages it and the gated add rides
    /// the epilogue, so neither the activation, the concatenation nor the
    /// projection is ever written out. A shape the tile cannot stage (part
    /// widths not multiples of four, a total not a multiple of 16) runs as
    /// the separate passes instead, with the same result.
    pub(crate) fn linear_residual(
        &self,
        call: &LinearResidualCall<'_>,
    ) -> Result<(), ImageGenError> {
        let inner = call.swiglu.map_or(0, |s| s.inner);
        let dense_cols = if call.dense.is_some() {
            call.dense_cols
        } else {
            0
        };
        let k = dense_cols + inner;
        if k == 0 {
            return Err(ImageGenError::Backend(format!(
                "{}: a linear with neither a dense nor a swiglu input",
                call.step
            )));
        }
        let lw = &call.weight;
        let scale_arg = scale_binding(call.step, lw)?;
        // A rotated weight takes the formed row rotated: the rotation pass
        // forms `[dense | swiglu]` itself and writes it packed, and the fused
        // tile then reads that as a dense-only row. The group divides k, so
        // the shape always suits the tile.
        let rotated;
        let (dense, dense_cols, swiglu, inner) = match lw.rotate {
            Some(group) => {
                rotated = self.alloc_f32(call.step, call.m * k)?;
                self.rotate(&RotateCall {
                    step: call.step,
                    out: rotated.view(),
                    dense: call.dense,
                    dense_cols,
                    swiglu: call.swiglu,
                    rows: call.m,
                    group,
                })?;
                (Some(rotated.view()), k, None, 0)
            }
            None => (call.dense, dense_cols, call.swiglu, inner),
        };
        if !dense_cols.is_multiple_of(4) || !inner.is_multiple_of(4) || !k.is_multiple_of(G64_K) {
            return self.linear_residual_unfused(call, dense_cols, inner);
        }
        let args = GemmFusedArgs {
            m: call.m as u32,
            n: call.n as u32,
            cols_a: dense_cols as u32,
            inner: inner as u32,
            gu_stride: swiglu.map_or(0, |s| s.stride) as u32,
            gu_offset: swiglu.map_or(0, |s| s.offset) as u32,
            has_bias: u32::from(lw.bias.is_some()),
        };
        check_reduction(call.step, lw.kind, k)?;
        let entry = match lw.kind {
            WeightKind::Fp8 => "kernel_dit_gemm64_fused_fp8",
            WeightKind::Bf16 => "kernel_dit_gemm64_fused_bf16",
            WeightKind::F32 => "kernel_dit_gemm64_fused_f32",
            WeightKind::Int8Row => "kernel_dit_gemm64_fused_i8",
            kind @ (WeightKind::Q2K
            | WeightKind::Q3K
            | WeightKind::Q4K
            | WeightKind::Q5K
            | WeightKind::Q6K
            | WeightKind::Q8_0) => {
                block_gemm_entry(kind, true).ok_or_else(|| no_block_entry(call.step, kind))?
            }
        };
        // The host has no swiglu reader, so only a projection whose input is
        // already a packed row - every rotated one - is shared.
        let shape = (call.m, call.n, k);
        let shared = match (dense, swiglu) {
            (Some(input), None) => self
                .device_cols(call.step, lw.kind, shape)?
                .map(|device_cols| (device_cols, input)),
            _ => None,
        };
        let split = shared.map(|(device_cols, _)| device_cols);
        self.launch(
            call.step,
            entry,
            Extent3::new(
                grid_for(split.unwrap_or(call.n) as u32, G64_TILE),
                grid_for(call.m as u32, G64_TILE),
                1,
            ),
            Extent3::linear(G64_THREADS),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.residual),
                KernelArg::Buffer(dense.unwrap_or(self.dummy.view())),
                KernelArg::Buffer(swiglu.map_or(self.dummy.view(), |s| s.rows)),
                KernelArg::Buffer(lw.w),
                scale_arg,
                KernelArg::Buffer(lw.bias.unwrap_or(self.dummy.view())),
                KernelArg::Buffer(call.gate),
            ],
        )?;
        match shared {
            Some((device_cols, input)) => self.host_columns(&HostColumns {
                step: call.step,
                device_cols,
                shape,
                input,
                weight: lw,
                gate: Some(call.gate),
                out: call.residual,
            }),
            None => Ok(()),
        }
    }

    /// [`Ops::linear_residual`] as separate passes, for shapes the fused
    /// tile does not stage.
    fn linear_residual_unfused(
        &self,
        call: &LinearResidualCall<'_>,
        dense_cols: usize,
        inner: usize,
    ) -> Result<(), ImageGenError> {
        let m = call.m;
        let act = match call.swiglu {
            Some(sw) => {
                let act = self.alloc_f32(call.step, m * inner)?;
                let start = sw.offset as u64 * 4;
                let rows = sw.rows.cut(start, sw.rows.len() - start)?;
                self.swiglu(call.step, act.view(), rows, m, inner, sw.stride)?;
                Some(act)
            }
            None => None,
        };
        let joined;
        let input = match (call.dense, &act) {
            (Some(dense), Some(act)) => {
                joined = self.alloc_f32(call.step, m * (dense_cols + inner))?;
                self.concat_rows(&ConcatCall {
                    step: call.step,
                    out: joined.view(),
                    a: dense,
                    b: act.view(),
                    rows: m,
                    cols_a: dense_cols,
                    cols_b: inner,
                })?;
                joined.view()
            }
            (Some(dense), None) => dense,
            (None, Some(act)) => act.view(),
            (None, None) => {
                return Err(ImageGenError::Backend(format!(
                    "{}: a linear with neither a dense nor a swiglu input",
                    call.step
                )));
            }
        };
        let tmp = self.alloc_f32(call.step, m * call.n)?;
        self.gemm(&GemmCall {
            step: call.step,
            out: tmp.view(),
            input,
            // Only an unrotated linear reaches the separate passes (a rotated
            // one always suits the fused tile), so the weight is passed on
            // whole and its rotation, were there one, would still run.
            weight: call.weight,
            m,
            n: call.n,
            k: dense_cols + inner,
        })?;
        self.add_gated(&AddGatedCall {
            step: call.step,
            out: call.residual,
            a: call.residual,
            gate: call.gate,
            b: tmp.view(),
            count: m * call.n,
            period: call.n,
        })
    }

    /// `out[r] = rot([dense | swiglu][r])`, each 256-wide group of the row
    /// multiplied by `H` (see [`RotateCall`]).
    ///
    /// # Errors
    /// [`ImageGenError::Backend`] when the row width is not a whole number of
    /// groups, or the launch fails.
    pub(crate) fn rotate(&self, call: &RotateCall<'_>) -> Result<(), ImageGenError> {
        let dense_cols = if call.dense.is_some() {
            call.dense_cols
        } else {
            0
        };
        let inner = call.swiglu.map_or(0, |s| s.inner);
        let width = dense_cols + inner;
        let group = call.group.width();
        if width == 0 || !width.is_multiple_of(group) {
            return Err(ImageGenError::Backend(format!(
                "{}: a {width}-wide row is not a whole number of {group}-wide rotation groups",
                call.step
            )));
        }
        let entry = match call.group {
            RotGroup::Hadamard256 => "kernel_dit_hadamard256_f32",
        };
        let args = HadamardArgs {
            rows: call.rows as u32,
            cols_a: dense_cols as u32,
            inner: inner as u32,
            gu_stride: call.swiglu.map_or(0, |s| s.stride) as u32,
            gu_offset: call.swiglu.map_or(0, |s| s.offset) as u32,
        };
        self.launch(
            call.step,
            entry,
            Extent3::new((width / group) as u32, call.rows as u32, 1),
            Extent3::linear(ROT_THREADS),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.dense.unwrap_or(self.dummy.view())),
                KernelArg::Buffer(call.swiglu.map_or(self.dummy.view(), |s| s.rows)),
            ],
        )
    }

    /// `RMSNorm` each row: out = x * rsqrt(mean(x^2) + eps) * weight.
    pub(crate) fn rmsnorm(&self, call: &NormCall<'_>) -> Result<(), ImageGenError> {
        let args = NormArgs {
            rows: call.rows as u32,
            dim: call.dim as u32,
            eps: call.eps,
        };
        self.launch(
            call.step,
            "kernel_dit_rmsnorm_f32",
            Extent3::linear(call.rows as u32),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.input),
                KernelArg::Buffer(call.weight),
            ],
        )
    }

    /// Weightless `LayerNorm` each row: out = (x - mean) / sqrt(var + eps).
    ///
    /// Mean-subtracting, unlike `rmsnorm`, and with no affine parameters:
    /// the transformer's block norms are `LayerNorm(affine=False)`, whose
    /// shift/scale come from the `AdaLN` modulation instead.
    pub(crate) fn layer_norm(&self, call: &LayerNormCall<'_>) -> Result<(), ImageGenError> {
        let args = NormArgs {
            rows: call.rows as u32,
            dim: call.dim as u32,
            eps: call.eps,
        };
        self.launch(
            call.step,
            "kernel_dit_layer_norm_f32",
            Extent3::linear(call.rows as u32),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.input),
            ],
        )
    }

    /// QK-norm the reference applies before `RoPE`: per-head RMS
    /// normalization with a per-dimension scale, in place on the q and k
    /// head sections of fused qkv rows (`x * rsqrt(mean(x^2) + eps) * scale`).
    pub(crate) fn qk_norm(&self, call: &QkNormCall<'_>) -> Result<(), ImageGenError> {
        let args = QkNormArgs {
            tokens: call.tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            row_stride: call.row_stride as u32,
            eps: call.eps,
        };
        self.launch(
            call.step,
            "kernel_dit_qk_norm_f32",
            Extent3::new(call.tokens as u32, call.heads as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.qkv),
                KernelArg::Buffer(call.q_scale),
                KernelArg::Buffer(call.k_scale),
            ],
        )
    }

    /// QK-norm then table `RoPE` on separate q and k buffers, in place (see
    /// [`QkNormRopeCall`]).
    pub(crate) fn qk_norm_rope(&self, call: &QkNormRopeCall<'_>) -> Result<(), ImageGenError> {
        if !call.head_dim.is_multiple_of(2) {
            return Err(ImageGenError::Backend(format!(
                "{}: a {}-wide head has no whole rotation pairs",
                call.step, call.head_dim
            )));
        }
        let args = QkNormRopeArgs {
            tokens: call.tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            q_stride: call.q_stride as u32,
            k_stride: call.k_stride as u32,
            eps: call.eps,
        };
        self.launch(
            call.step,
            "kernel_dit_qk_norm_rope_f32",
            Extent3::new(call.tokens as u32, call.heads as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.q),
                KernelArg::Buffer(call.k),
                KernelArg::Buffer(call.q_scale),
                KernelArg::Buffer(call.k_scale),
                KernelArg::Buffer(call.cos),
                KernelArg::Buffer(call.sin),
            ],
        )
    }

    /// Row-wise concatenation: out[r] = [a[r], b[r]], both sides packed.
    pub(crate) fn concat_rows(&self, call: &ConcatCall<'_>) -> Result<(), ImageGenError> {
        let args = ConcatArgs {
            rows: call.rows as u32,
            cols_a: call.cols_a as u32,
            cols_b: call.cols_b as u32,
        };
        self.launch(
            call.step,
            "kernel_dit_concat_rows_f32",
            Extent3::linear(call.rows as u32),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.a),
                KernelArg::Buffer(call.b),
            ],
        )
    }

    /// Joint non-causal attention over [text; image] with optional cached
    /// reference keys/values, reading strided fused-qkv rows where asked.
    ///
    /// The launch layout (three q/k/v bindings per stream plus the cache, and
    /// `SdpaArgs` with the section offsets) is the Task-3 kernel contract: a
    /// kernel must read head `h` of a row at `row * stride + offset +
    /// h * head_dim` for each operand's own offset.
    pub(crate) fn sdpa(&self, call: &SdpaCall<'_>) -> Result<(), ImageGenError> {
        let args = SdpaArgs {
            txt_tokens: call.txt_tokens as u32,
            img_tokens: call.img_tokens as u32,
            cache_tokens: call.cache_tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            txt_stride: call.txt_stride as u32,
            img_stride: call.img_stride as u32,
            cache_stride: call.cache_stride as u32,
            q_offset: call.q_offset as u32,
            k_offset: call.k_offset as u32,
            v_offset: call.v_offset as u32,
        };
        let cache_k = if call.cache_tokens == 0 {
            self.dummy.view()
        } else {
            call.cache_k
        };
        let cache_v = if call.cache_tokens == 0 {
            self.dummy.view()
        } else {
            call.cache_v
        };
        let rows = (call.txt_tokens + call.img_tokens) as u32;
        // The fused kernel holds a head as 8x8 fragments in registers; the
        // transformer's 128-wide heads qualify, the VAE's 512-wide one does not.
        let flash = call.head_dim.is_multiple_of(8) && call.head_dim <= FA_MAX_D;

        if call.causal && !flash {
            return Err(ImageGenError::Backend(format!(
                "{}: causal attention needs a head of at most {FA_MAX_D} in multiples of 8 (got {})",
                call.step, call.head_dim
            )));
        }
        if flash && !call.causal && call.head_dim == 128 && self.half_kv {
            return self.sdpa_half_kv(call, &args, rows);
        }
        let (entry, grid, block) = if flash {
            (
                // The 128-wide entries fix the head width at compile time so
                // every head loop unrolls and the fragments stay in
                // registers: 98 ms against 136 ms per layer at a 1024x1024
                // Qwen-Image-2.1 step on an M4.
                match (call.causal, call.head_dim == 128) {
                    (true, true) => "kernel_dit_flash_sdpa_causal_d128_f32",
                    (true, false) => "kernel_dit_flash_sdpa_causal_f32",
                    (false, true) => "kernel_dit_flash_sdpa_d128_f32",
                    (false, false) => "kernel_dit_flash_sdpa_f32",
                },
                Extent3::new(grid_for(rows, FA_QROWS), call.heads as u32, 1),
                Extent3::linear(FA_THREADS),
            )
        } else {
            (
                "kernel_dit_sdpa_f32",
                Extent3::new(rows, call.heads as u32, 1),
                Extent3::linear(BLOCK),
            )
        };
        self.launch(
            call.step,
            entry,
            grid,
            block,
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out_txt),
                KernelArg::Buffer(call.out_img),
                KernelArg::Buffer(call.q_txt),
                KernelArg::Buffer(call.k_txt),
                KernelArg::Buffer(call.v_txt),
                KernelArg::Buffer(call.q_img),
                KernelArg::Buffer(call.k_img),
                KernelArg::Buffer(call.v_img),
                KernelArg::Buffer(cache_k),
                KernelArg::Buffer(cache_v),
            ],
        )
    }

    /// [`Ops::sdpa`] through [`HALF_KV_KERNELS`]: K and V (live and cached
    /// rows) narrowed into packed half scratch, then the attention reading
    /// them. Bit-identical to the f32 entry; measured on an M4 at a FLUX.3
    /// single block (4176 rows, 24 heads of 128) 65 + ~1 ms against 77 ms.
    fn sdpa_half_kv(
        &self,
        call: &SdpaCall<'_>,
        args: &SdpaArgs,
        rows: u32,
    ) -> Result<(), ImageGenError> {
        let width = call.heads * call.head_dim;
        let all_rows = call.txt_tokens + call.img_tokens + call.cache_tokens;
        // Halves, two per f32 slot; the width is a multiple of eight.
        let k_half = self.alloc_f32(call.step, all_rows * width / 2)?;
        let v_half = self.alloc_f32(call.step, all_rows * width / 2)?;
        let (cache_k, cache_v) = if call.cache_tokens == 0 {
            (self.dummy.view(), self.dummy.view())
        } else {
            (call.cache_k, call.cache_v)
        };
        self.launch(
            call.step,
            HALF_KV_KERNELS[0],
            Extent3::new(grid_for((width / 4) as u32, BLOCK), all_rows as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(args)),
                KernelArg::Buffer(k_half.view()),
                KernelArg::Buffer(v_half.view()),
                KernelArg::Buffer(call.k_txt),
                KernelArg::Buffer(call.v_txt),
                KernelArg::Buffer(call.k_img),
                KernelArg::Buffer(call.v_img),
                KernelArg::Buffer(cache_k),
                KernelArg::Buffer(cache_v),
            ],
        )?;
        self.launch(
            call.step,
            HALF_KV_KERNELS[1],
            Extent3::new(grid_for(rows, FA_QROWS), call.heads as u32, 1),
            Extent3::linear(FA_THREADS),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(args)),
                KernelArg::Buffer(call.out_txt),
                KernelArg::Buffer(call.out_img),
                KernelArg::Buffer(call.q_txt),
                KernelArg::Buffer(k_half.view()),
                KernelArg::Buffer(v_half.view()),
                KernelArg::Buffer(call.q_img),
                KernelArg::Buffer(self.dummy.view()),
                KernelArg::Buffer(self.dummy.view()),
                KernelArg::Buffer(self.dummy.view()),
                KernelArg::Buffer(self.dummy.view()),
            ],
        )
    }

    /// Narrows `rows` packed `(rows, heads * head_dim)` f32 keys and values
    /// into packed half rows of the same shape: the conversion the fused
    /// attention applies to every key and value it stages (saturating), so
    /// rows stored this way attend exactly as their f32 originals do.
    ///
    /// # Errors
    /// [`ImageGenError::Backend`] on a device without [`HALF_KV_KERNELS`] or
    /// a failed launch.
    pub(crate) fn narrow_kv(&self, call: &NarrowKvCall<'_>) -> Result<(), ImageGenError> {
        if !self.half_kv {
            return Err(ImageGenError::Backend(format!(
                "{}: this device's kernel set has no half key/value entries",
                call.step
            )));
        }
        let width = call.heads * call.head_dim;
        let args = SdpaArgs {
            txt_tokens: call.rows as u32,
            img_tokens: 0,
            cache_tokens: 0,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            txt_stride: width as u32,
            img_stride: width as u32,
            cache_stride: width as u32,
            q_offset: 0,
            k_offset: 0,
            v_offset: 0,
        };
        let dummy = self.dummy.view();
        self.launch(
            call.step,
            HALF_KV_KERNELS[0],
            Extent3::new(grid_for((width / 4) as u32, BLOCK), call.rows as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.k_half),
                KernelArg::Buffer(call.v_half),
                KernelArg::Buffer(call.k),
                KernelArg::Buffer(call.v),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(dummy),
            ],
        )
    }

    /// [`Ops::sdpa`] over a cache stored as packed half rows
    /// ([`Ops::narrow_kv`]): `call.cache_k` and `call.cache_v` are
    /// `(cache_tokens, heads * head_dim)` halves. The live rows' keys and
    /// values are narrowed per call, the cached ones are read as they are,
    /// so a cache kept across the steps of a job is never narrowed again.
    /// Bit-identical to [`Ops::sdpa`] over the same cache in f32.
    ///
    /// # Errors
    /// [`ImageGenError::Backend`] for a causal call, a head other than 128
    /// wide, a device without [`HALF_KV_KERNELS`], or a failed launch.
    pub(crate) fn sdpa_half_cache(&self, call: &SdpaCall<'_>) -> Result<(), ImageGenError> {
        if call.causal || call.head_dim != 128 || !self.half_kv {
            return Err(ImageGenError::Backend(format!(
                "{}: a half cache is attended bidirectionally by 128-wide heads on a device \
                 with the half key/value entries (causal {}, head {}, entries {})",
                call.step, call.causal, call.head_dim, self.half_kv
            )));
        }
        let args = SdpaArgs {
            txt_tokens: call.txt_tokens as u32,
            img_tokens: call.img_tokens as u32,
            cache_tokens: call.cache_tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            txt_stride: call.txt_stride as u32,
            img_stride: call.img_stride as u32,
            cache_stride: call.cache_stride as u32,
            q_offset: call.q_offset as u32,
            k_offset: call.k_offset as u32,
            v_offset: call.v_offset as u32,
        };
        let live_args = SdpaArgs {
            cache_tokens: 0,
            ..args
        };
        let width = call.heads * call.head_dim;
        let live = call.txt_tokens + call.img_tokens;
        // Halves, two per f32 slot; the width is a multiple of eight.
        let k_half = self.alloc_f32(call.step, live * width / 2)?;
        let v_half = self.alloc_f32(call.step, live * width / 2)?;
        let dummy = self.dummy.view();
        self.launch(
            call.step,
            HALF_KV_KERNELS[0],
            Extent3::new(grid_for((width / 4) as u32, BLOCK), live as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&live_args)),
                KernelArg::Buffer(k_half.view()),
                KernelArg::Buffer(v_half.view()),
                KernelArg::Buffer(call.k_txt),
                KernelArg::Buffer(call.v_txt),
                KernelArg::Buffer(call.k_img),
                KernelArg::Buffer(call.v_img),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(dummy),
            ],
        )?;
        let (cache_k, cache_v) = if call.cache_tokens == 0 {
            (dummy, dummy)
        } else {
            (call.cache_k, call.cache_v)
        };
        self.launch(
            call.step,
            HALF_KV_KERNELS[2],
            Extent3::new(grid_for(live as u32, FA_QROWS), call.heads as u32, 1),
            Extent3::linear(FA_THREADS),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out_txt),
                KernelArg::Buffer(call.out_img),
                KernelArg::Buffer(call.q_txt),
                KernelArg::Buffer(k_half.view()),
                KernelArg::Buffer(v_half.view()),
                KernelArg::Buffer(call.q_img),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(dummy),
                KernelArg::Buffer(cache_k),
                KernelArg::Buffer(cache_v),
            ],
        )
    }

    /// Host twin of [`Ops::sdpa`], called directly by the oracle tests; the
    /// production `Ops` path never falls back to it.
    #[cfg(test)]
    #[expect(
        clippy::cast_precision_loss,
        reason = "dimensions converted for attention math are small tensor extents, far below f32's exact-integer range"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "the oracle's one straight-line pass over every row, head and key, kept whole so it reads against the kernel"
    )]
    pub(crate) fn sdpa_host(&self, call: &SdpaCall<'_>) -> Result<(), ImageGenError> {
        let txt = call.txt_tokens;
        let img = call.img_tokens;
        let hd = call.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let q_txt = self.download(call.step, call.q_txt, txt * call.txt_stride)?;
        let k_txt = self.download(call.step, call.k_txt, txt * call.txt_stride)?;
        let v_txt = self.download(call.step, call.v_txt, txt * call.txt_stride)?;
        let q_img = self.download(call.step, call.q_img, img * call.img_stride)?;
        let k_img = self.download(call.step, call.k_img, img * call.img_stride)?;
        let v_img = self.download(call.step, call.v_img, img * call.img_stride)?;
        let (cache_k, cache_v) = if call.cache_tokens == 0 {
            (Vec::new(), Vec::new())
        } else {
            (
                self.download(
                    call.step,
                    call.cache_k,
                    call.cache_tokens * call.cache_stride,
                )?,
                self.download(
                    call.step,
                    call.cache_v,
                    call.cache_tokens * call.cache_stride,
                )?,
            )
        };
        // Row accessor: strided fused rows for txt/img, packed rows for cache.
        // Each operand reads its own head section at its binding's offset -
        // the transformer binds one fused buffer three times, and reading k
        // or v from the q offset would silently compute `softmax(q q^T) q`.
        // The outputs accumulate host-side and go back in one upload each:
        // a copy per (token, head) is millions of round-trips per generation.
        let width = call.heads * hd;
        let mut out_txt = vec![0f32; txt * width];
        let mut out_img = vec![0f32; img * width];
        for h in 0..call.heads {
            for t in 0..(txt + img) {
                let (qsrc, qrow) = if t < txt {
                    (&q_txt, t * call.txt_stride + call.q_offset + h * hd)
                } else {
                    (&q_img, (t - txt) * call.img_stride + call.q_offset + h * hd)
                };
                let mut scores = Vec::with_capacity(txt + img + call.cache_tokens);
                // A causal key past the query's own row scores -inf, which
                // the max-subtracted exponent turns into an exact zero.
                for s in 0..(txt + img) {
                    if call.causal && s > t {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let (ksrc, krow) = if s < txt {
                        (&k_txt, s * call.txt_stride + call.k_offset + h * hd)
                    } else {
                        (&k_img, (s - txt) * call.img_stride + call.k_offset + h * hd)
                    };
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += qsrc[qrow + d] * ksrc[krow + d];
                    }
                    scores.push(dot * scale);
                }
                for s in 0..call.cache_tokens {
                    let krow = s * call.cache_stride + call.k_offset + h * hd;
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += qsrc[qrow + d] * cache_k[krow + d];
                    }
                    scores.push(dot * scale);
                }
                let max = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mut sum = 0f32;
                for v in &mut scores {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                let inv = 1.0 / sum;
                let mut acc = vec![0f32; hd];
                for (s, &p) in scores.iter().enumerate().take(txt + img) {
                    let (vsrc, vrow) = if s < txt {
                        (&v_txt, s * call.txt_stride + call.v_offset + h * hd)
                    } else {
                        (&v_img, (s - txt) * call.img_stride + call.v_offset + h * hd)
                    };
                    for d in 0..hd {
                        acc[d] += p * vsrc[vrow + d];
                    }
                }
                for (s, &p) in scores.iter().enumerate().skip(txt + img) {
                    let vrow = (s - (txt + img)) * call.cache_stride + call.v_offset + h * hd;
                    for d in 0..hd {
                        acc[d] += p * cache_v[vrow + d];
                    }
                }
                for v in &mut acc {
                    *v *= inv;
                }
                if t < txt {
                    out_txt[t * width + h * hd..t * width + h * hd + hd].copy_from_slice(&acc);
                } else {
                    let row = t - txt;
                    out_img[row * width + h * hd..row * width + h * hd + hd].copy_from_slice(&acc);
                }
            }
        }
        if txt > 0 {
            self.write_back(call.step, call.out_txt, &out_txt)?;
        }
        if img > 0 {
            self.write_back(call.step, call.out_img, &out_img)?;
        }
        Ok(())
    }

    /// Causal grouped-query attention (text encoder prefill).
    pub(crate) fn gqa(&self, call: &GqaCall<'_>) -> Result<(), ImageGenError> {
        if call.valid_keys == 0 || call.valid_keys > call.tokens {
            return Err(ImageGenError::Backend(format!(
                "{}: valid_keys {} is outside 1..={} (a row with no key to attend has no answer)",
                call.step, call.valid_keys, call.tokens
            )));
        }
        let args = GqaArgs {
            tokens: call.tokens as u32,
            q_heads: call.q_heads as u32,
            kv_heads: call.kv_heads as u32,
            head_dim: call.head_dim as u32,
            valid_keys: call.valid_keys as u32,
        };
        // The fused tile is the same attention summed in another order, six
        // to seven times faster on a long prompt; see `GQA_FUSED_MIN_TOKENS`.
        let fused = call.head_dim == FUSED_GQA_HEAD_DIM && call.tokens >= self.gqa_fused_min;
        let (entry, grid, block) = if fused {
            (
                FUSED_GQA_KERNEL,
                Extent3::new(
                    grid_for(call.tokens as u32, FUSED_GQA_ROWS),
                    call.q_heads as u32,
                    1,
                ),
                Extent3::linear(FUSED_GQA_THREADS),
            )
        } else {
            (
                "kernel_dit_gqa_f32",
                Extent3::new(call.tokens as u32, call.q_heads as u32, 1),
                Extent3::linear(BLOCK),
            )
        };
        self.launch(
            call.step,
            entry,
            grid,
            block,
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.q),
                KernelArg::Buffer(call.k),
                KernelArg::Buffer(call.v),
            ],
        )
    }

    /// 4-axis interleaved `RoPE` on Q and K in one launch, in place, on rows of
    /// `row_stride` elements (packed or fused-qkv).
    pub(crate) fn rope_4d(&self, call: &Rope4dCall<'_>) -> Result<(), ImageGenError> {
        let args = Rope4dArgs {
            tokens: call.tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            freqs_per_axis: call.freqs_per_axis as u32,
            row_stride: call.row_stride as u32,
            q_offset: call.q_offset as u32,
            k_offset: call.k_offset as u32,
        };
        self.launch(
            call.step,
            "kernel_dit_rope_4d",
            Extent3::new(call.tokens as u32, call.heads as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.q),
                KernelArg::Buffer(call.k),
                KernelArg::Buffer(call.positions),
                KernelArg::Buffer(call.freqs),
            ],
        )
    }

    /// Host twin of [`Ops::rope_4d`], called directly by the oracle tests;
    /// the production `Ops` path never falls back to it.
    #[cfg(test)]
    pub(crate) fn rope_4d_host(&self, call: &Rope4dCall<'_>) -> Result<(), ImageGenError> {
        let freqs = self.download(call.step, call.freqs, call.freqs_per_axis * 4)?;
        let positions = self.download(call.step, call.positions, call.tokens * 4)?;
        // Rotate the q section from the q binding and the k section from
        // the k binding, each exactly once. The transformer binds the same
        // fused buffer to both with different offsets, so the second pass
        // re-reads the buffer the first wrote and rotates only the k
        // section - q is never rotated twice and v is never touched.
        for (tensor, offset) in [(call.q, call.q_offset), (call.k, call.k_offset)] {
            let mut x = self.download(call.step, tensor, call.tokens * call.row_stride)?;
            rope_4d_rotate_in_place(&mut x, &positions, &freqs, call, offset);
            self.write_back(call.step, tensor, &x)?;
        }
        Ok(())
    }

    /// Rotate-half 1-axis `RoPE` on one (tokens, heads, `head_dim`) tensor,
    /// with the token index as the position, except that the rows from
    /// `pinned_from` on turn by one fixed position (a padded prompt's pad rows).
    pub(crate) fn rope_half(&self, call: &RopeHalfCall<'_>) -> Result<(), ImageGenError> {
        let args = RopeHalfArgs {
            tokens: call.tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
            pinned_from: call.pinned_from.min(call.tokens) as u32,
            pinned_pos: call.pinned_pos,
        };
        self.launch(
            call.step,
            "kernel_dit_rope_half",
            Extent3::new(call.tokens as u32, call.heads as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.tensor),
                KernelArg::Buffer(call.freqs),
            ],
        )
    }

    /// Rotate-half `RoPE` on one (tokens, heads, `head_dim`) tensor from a
    /// per-token angle table: pair `(i, i + head_dim/2)` of token `t` turns
    /// by the angle at `[t][i]`. A multi-axis decoder's pairs read different
    /// position axes, which the token index of [`Self::rope_half`] cannot
    /// express.
    pub(crate) fn rope_half_table(
        &self,
        call: &RopeHalfTableCall<'_>,
    ) -> Result<(), ImageGenError> {
        let args = RopeHalfTableArgs {
            tokens: call.tokens as u32,
            heads: call.heads as u32,
            head_dim: call.head_dim as u32,
        };
        self.launch(
            call.step,
            "kernel_dit_rope_half_table",
            Extent3::new(call.tokens as u32, call.heads as u32, 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.tensor),
                KernelArg::Buffer(call.cos),
                KernelArg::Buffer(call.sin),
            ],
        )
    }

    /// 2D convolution, NCHW, f32 throughout (the VAE stores f32).
    pub(crate) fn conv2d(&self, call: &Conv2dCall<'_>) -> Result<(), ImageGenError> {
        let args = Conv2dArgs {
            batch: call.batch as u32,
            in_c: call.in_c as u32,
            in_h: call.in_h as u32,
            in_w: call.in_w as u32,
            out_c: call.out_c as u32,
            out_h: call.out_h as u32,
            out_w: call.out_w as u32,
            k_h: call.k_h as u32,
            k_w: call.k_w as u32,
            stride: call.stride as u32,
            pad: call.pad as u32,
            has_bias: u32::from(call.bias.is_some()),
        };
        let bias = call.bias.unwrap_or(self.dummy.view());
        // As an implicit GEMM the reduction is the taps; every VAE conv has
        // a multiple of 16 of them, and the per-pixel kernel keeps the rest.
        let (entry, grid, block) = if (call.in_c * call.k_h * call.k_w).is_multiple_of(G64_K) {
            (
                "kernel_dit_conv2d_gemm_f32",
                Extent3::new(
                    grid_for(call.out_c as u32, G64_TILE),
                    grid_for((call.out_h * call.out_w) as u32, G64_TILE),
                    call.batch as u32,
                ),
                Extent3::linear(G64_THREADS),
            )
        } else {
            (
                "kernel_dit_conv2d_f32",
                Extent3::new(
                    call.out_w as u32,
                    call.out_c as u32,
                    (call.batch * call.out_h) as u32,
                ),
                Extent3::linear(BLOCK),
            )
        };
        self.launch(
            call.step,
            entry,
            grid,
            block,
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.input),
                KernelArg::Buffer(call.weight),
                KernelArg::Buffer(bias),
            ],
        )
    }

    /// Softmax of `scale * x` over each of `rows` rows of `cols`, in place.
    /// `scale` must be positive.
    pub(crate) fn softmax_rows(
        &self,
        step: &'static str,
        x: DeviceView<'_>,
        rows: usize,
        cols: usize,
        scale: f32,
    ) -> Result<(), ImageGenError> {
        let args = SoftmaxArgs {
            rows: rows as u32,
            cols: cols as u32,
            scale,
        };
        self.launch(
            step,
            "kernel_dit_softmax_rows_f32",
            Extent3::linear(rows as u32),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(x),
            ],
        )
    }

    /// Group normalization with affine weight and bias: slice statistics,
    /// then one combine-and-apply pass (see the kernels).
    pub(crate) fn group_norm(&self, call: &GroupNormCall<'_>) -> Result<(), ImageGenError> {
        let per_group = call.channels_per_group * call.spatial;
        let chunks = per_group.div_ceil(GN_SLICE).clamp(1, GN_MAX_SLICES);
        let groups = call.batch * call.groups;
        let partials = self.alloc_f32(call.step, groups * chunks * 2)?;
        let args = GroupNormArgs {
            batch: call.batch as u32,
            num_groups: call.groups as u32,
            channels_per_group: call.channels_per_group as u32,
            spatial: call.spatial as u32,
            eps: call.eps,
            chunks: chunks as u32,
        };
        let grid = Extent3::new(groups as u32, chunks as u32, 1);
        self.launch(
            call.step,
            "kernel_dit_group_norm_stats_f32",
            grid,
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(partials.view()),
                KernelArg::Buffer(call.input),
            ],
        )?;
        self.launch(
            call.step,
            "kernel_dit_group_norm_apply_f32",
            grid,
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.input),
                KernelArg::Buffer(call.weight),
                KernelArg::Buffer(call.bias),
                KernelArg::Buffer(partials.view()),
            ],
        )
    }

    /// Nearest-neighbour 2x spatial upsampling: (batch, channels, h, w) to
    /// (batch, channels, 2h, 2w), f32.
    pub(crate) fn upsample_nearest(&self, call: &UpsampleCall<'_>) -> Result<(), ImageGenError> {
        let UpsampleCall {
            step,
            out,
            input,
            batch,
            channels,
            h,
            w,
        } = *call;
        let args = UpsampleArgs {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
        };
        self.launch(
            step,
            "kernel_dit_upsample_nearest_f32",
            Extent3::new(w as u32, h as u32, (batch * channels) as u32),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(input),
            ],
        )
    }

    /// Transpose a (rows, cols) f32 matrix.
    pub(crate) fn transpose(
        &self,
        step: &'static str,
        out: DeviceView<'_>,
        input: DeviceView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(), ImageGenError> {
        let args = NormArgs {
            rows: rows as u32,
            dim: cols as u32,
            eps: 0.0,
        };
        self.launch(
            step,
            "kernel_dit_transpose_f32",
            Extent3::linear(grid_for((rows * cols) as u32, BLOCK)),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(out),
                KernelArg::Buffer(input),
            ],
        )
    }

    /// Gathers `tokens` rows of a BF16 embedding table into f32 rows.
    pub(crate) fn embed(&self, call: &EmbedCall<'_>) -> Result<(), ImageGenError> {
        let args = EmbedArgs {
            tokens: call.tokens as u32,
            hidden: call.hidden as u32,
        };
        self.launch(
            call.step,
            "kernel_dit_embed_bf16_f32",
            Extent3::new(call.tokens as u32, grid_for(call.hidden as u32, BLOCK), 1),
            Extent3::linear(BLOCK),
            &[
                KernelArg::Bytes(bytemuck::bytes_of(&args)),
                KernelArg::Buffer(call.out),
                KernelArg::Buffer(call.table),
                KernelArg::Buffer(call.ids),
            ],
        )
    }
}

/// Host twin of `kernel_dit_rope_4d`: interleaved pairs within each axis,
/// rotated in place on the `heads * head_dim` head section that starts
/// `section_offset` elements into each row (the q or k section of a fused
/// qkv row, or offset 0 of a packed tensor).
#[cfg(test)]
fn rope_4d_rotate_in_place(
    x: &mut [f32],
    positions: &[f32],
    freqs: &[f32],
    geom: &Rope4dCall<'_>,
    section_offset: usize,
) {
    let axes = 4;
    let axis_dim = geom.head_dim / axes;
    for t in 0..geom.tokens {
        for h in 0..geom.heads {
            let row = t * geom.row_stride + section_offset + h * geom.head_dim;
            for a in 0..axes {
                let pos = positions[t * 4 + a];
                for j in 0..geom.freqs_per_axis {
                    let angle = pos * freqs[a * geom.freqs_per_axis + j];
                    let (cos, sin) = (angle.cos(), angle.sin());
                    let i0 = row + a * axis_dim + j * 2;
                    let i1 = i0 + 1;
                    let (x0, x1) = (x[i0], x[i1]);
                    x[i0] = x0 * cos - x1 * sin;
                    x[i1] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}
