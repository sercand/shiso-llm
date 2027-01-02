//! One bounded pool shared by decoder and speculative layers, plus lossless
//! dead-weight compacted resident expert banks.
use super::ops::ExpertMeta;
use super::{FfnKind, NemoChonkConfig, weights::ConsolidatedDir};
use bytemuck::cast_slice;
use shiso_core::{
    Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, MemTag, upload_staged_tagged,
};
use shiso_engine::sparse::{ExpertSource, ExpertStream, weights::WeightPart};
use shiso_modelfile::st_header::{StDType, open_uncached};
use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, sync::Arc};

/// Device storage policy for routed weights.
#[derive(Clone, Copy, Debug)]
pub enum Residency {
    /// Keep all banks on device.
    Resident,
    /// Stream when the checkpoint plus reserve exceeds free memory.
    Auto {
        /// Bytes to leave for cache and scratch.
        reserve: u64,
        /// Read predicted experts ahead.
        prefetch: bool,
    },
    /// Fetch routed experts from the consolidated shards.
    Stream {
        /// Pool size. Zero selects one full layer.
        slots: u32,
        /// Read predicted experts ahead.
        prefetch: bool,
    },
}

#[derive(Debug)]
struct Source {
    files: Vec<File>,
    ranges: Vec<Vec<[(usize, u64); 4]>>,
    sizes: [u64; 4],
}

impl ExpertSource for Source {
    fn parts(&self) -> &'static [WeightPart] {
        &[WeightPart::Whole, WeightPart::GroupScales]
    }
    fn matrices(&self) -> usize {
        2
    }
    fn layout(&self) -> Vec<u64> {
        self.sizes.to_vec()
    }
    fn read(&self, layer: u32, expert: u32, array: usize, dst: &mut [u8]) -> CoreResult<()> {
        let &(file, offset) = self
            .ranges
            .get(layer as usize)
            .and_then(|l| l.get(expert as usize))
            .and_then(|e| e.get(array))
            .ok_or_else(|| CoreError::InvalidValue {
                key: "expert range",
                value: format!("{layer}/{expert}/{array}"),
            })?;
        if dst.len() as u64 != self.sizes[array] {
            return Err(CoreError::ShapeMismatch {
                field: "expert bytes",
                expected: self.sizes[array],
                got: dst.len() as u64,
            });
        }
        self.files[file].read_exact_at(dst, offset)?;
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Pool {
    stream: ExpertStream,
    layers: HashMap<String, u32>,
    prefetch: bool,
    slots: u32,
}

impl ConsolidatedDir {
    pub(super) fn configure(
        &mut self,
        backend: &Arc<dyn Backend>,
        cfg: &NemoChonkConfig,
        draft: bool,
        policy: Residency,
    ) -> CoreResult<()> {
        let Some(m) = &cfg.moe else { return Ok(()) };
        let (slots, prefetch) = match policy {
            Residency::Resident => return Ok(()),
            Residency::Auto { reserve, prefetch } => {
                let bytes = self.shards.iter().map(|s| s.len() as u64).sum::<u64>();
                let available = backend.memory_info().map(|info| info.free);
                let required = bytes.saturating_add(reserve);
                if available.is_some_and(|free| free >= required) {
                    return Ok(());
                }
                tracing::warn!(
                    available_mib = ?available.map(|free| free >> 20),
                    required_mib = required >> 20,
                    "insufficient confirmed memory for resident experts, streaming from disk will slow prefill and decode"
                );
                (m.num_experts, prefetch)
            }
            Residency::Stream { slots, prefetch } => {
                (if slots == 0 { m.num_experts } else { slots }, prefetch)
            }
        };
        let mut names = Vec::new();
        for b in &cfg.blocks {
            if b.ffn == FfnKind::Moe {
                let mut p = format!("layers.{}", b.mixer_sublayer);
                if !self.contains(&format!("{p}.gate.weight"))
                    && let Some(i) = b.ffn_sublayer
                {
                    p = format!("layers.{i}");
                }
                names.push(p);
            }
        }
        if draft
            && let Some(mtp) = &cfg.mtp
            && mtp.is_moe
        {
            names.extend((0..mtp.n_layers).map(|i| format!("mtp_layers.{i}")));
        }
        let h = u64::from(m.expert_hidden_dim);
        let d = u64::from(m.expert_latent_dim);
        let specs = [
            ("w1.weight", [h, d / 2]),
            ("w1.weight_scale", [h, d / 32]),
            ("w2.weight", [d, h / 2]),
            ("w2.weight_scale", [d, h / 32]),
        ];
        let sizes = specs.map(|(_, shape)| shape[0] * shape[1]);
        let mut ranges = Vec::new();
        for p in &names {
            let mut layer = Vec::new();
            for e in 0..m.num_experts {
                let mut entry = [(0, 0); 4];
                for (i, (suffix, shape)) in specs.iter().enumerate() {
                    let name = format!("{p}.experts.{e}.{suffix}");
                    let (file, range, _) = self.tensor_checked(&name, StDType::U8, shape)?;
                    if range.len() as u64 != sizes[i] {
                        return Err(CoreError::InvalidValue {
                            key: "expert byte count",
                            value: name,
                        });
                    }
                    entry[i] = (file, range.start as u64);
                }
                layer.push(entry);
            }
            ranges.push(layer);
        }
        let files = self
            .shards
            .iter()
            .map(|s| open_uncached(s.path()))
            .collect::<std::io::Result<_>>()?;
        let source = Source {
            files,
            ranges,
            sizes,
        };
        // A prefill batch can select every expert of one layer.
        let stream = ExpertStream::open(
            backend,
            Arc::new(source),
            u32::try_from(names.len()).map_err(|_| CoreError::InvalidValue {
                key: "expert layers",
                value: names.len().to_string(),
            })?,
            m.num_experts,
            slots,
            m.num_experts,
        )?;
        let layers = names.into_iter().zip(0..).collect();
        self.pool = Some(Arc::new(Pool {
            stream,
            layers,
            prefetch,
            slots,
        }));
        Ok(())
    }
}

/// Device-resident MXFP4 expert bank compacted by removing provably bit-exact
/// dead `w2` columns and their paired `w1` rows, with `w2` stored column-major
/// so dynamic exact-zero `clamped_relu2` activations are also skipped.
#[derive(Debug)]
pub(super) struct CompactedExpertBank {
    pub(super) w1_compact: DeviceBuffer,
    pub(super) s1_compact: DeviceBuffer,
    pub(super) w1_sc2_u64: Option<DeviceBuffer>,
    pub(super) w2_col: DeviceBuffer,
    pub(super) s2_blk: DeviceBuffer,
    pub(super) w2_sc4_pk: Option<DeviceBuffer>,
    pub(super) w2_sc4_meta: Option<DeviceBuffer>,
    pub(super) live_blk_idx: DeviceBuffer,
    pub(super) meta: DeviceBuffer,
    pub(super) max_live: u32,
    pub(super) dead_neurons: u64,
    pub(super) total_neurons: u64,
}

/// Reusable flat host staging buffers for [`Bank::load_compacted`] and
/// stacked projection uploads so multi-gigabyte staging memory is faulted once
/// and reused across all 28 `MoE` layers + MTP instead of reallocating per layer.
#[derive(Debug, Default)]
pub(crate) struct LoadScratch {
    pub(crate) dense: Vec<u8>,
    pub(crate) w1: Vec<u8>,
    pub(crate) s1: Vec<u8>,
    pub(crate) w2: Vec<u8>,
    pub(crate) s2: Vec<u8>,
    pub(crate) blk: Vec<u8>,
}

/// Pure host-side 32-column block-aligned dead-column scan for one MXFP4 expert.
///
/// Emits all 32 columns of every 32-column scale block `blk` that contains at
/// least one nonzero E2M1 nibble or a NaN UE8M0 scale, skipping only whole dead
/// 32-column blocks. This keeps every compacted 32-column block mapped to a
/// single `orig_blk`, unlocking native Blackwell `QMMA.SF` (`m16n8k32.e4m3.e2m1`)
/// directly on `w2_col` with zero extra weight memory.
pub(crate) fn find_live_w2_block_columns(w2: &[u8], s2: &[u8], ld: usize, eh: usize) -> Vec<u16> {
    let half_eh = eh / 2;
    let n_blks = eh / 32;
    let mut col_or = vec![0u8; half_eh];
    let mut blk_has_nan = vec![false; n_blks];
    let n_u64 = half_eh / 8;
    let mut col_or_u64 = vec![0u64; n_u64];
    let tail_off = n_u64 * 8;
    for r in 0..ld {
        let row = &w2[r * half_eh..(r + 1) * half_eh];
        let (head, tail) = row.split_at(tail_off);
        for (dst, chunk) in col_or_u64.iter_mut().zip(head.chunks_exact(8)) {
            let w = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            *dst |= w;
        }
        for (dst, &b) in col_or[tail_off..].iter_mut().zip(tail.iter()) {
            *dst |= b;
        }
        let srow = &s2[r * n_blks..(r + 1) * n_blks];
        for (flag, &sv) in blk_has_nan.iter_mut().zip(srow.iter()) {
            if sv == 255 {
                *flag = true;
            }
        }
    }
    for (i, &w) in col_or_u64.iter().enumerate() {
        col_or[i * 8..(i + 1) * 8].copy_from_slice(&w.to_ne_bytes());
    }
    let mut live = Vec::with_capacity(eh);
    for blk in 0..n_blks {
        let blk_live = blk_has_nan[blk]
            || col_or[blk * 16..(blk + 1) * 16]
                .iter()
                .any(|&b| (b & 0x77) != 0);
        if blk_live {
            let base = blk * 32;
            for c in base..base + 32 {
                live.push(u16::try_from(c).expect("expert_hidden_dim fits in u16"));
            }
        }
    }
    live
}

/// Pure host-side exact dead-column scan for one MXFP4 expert (`w2 [ld, eh/2]`,
/// `s2 [ld, eh/32]`).
///
/// A column `c in 0..eh` is marked dead ONLY when EVERY row `r in 0..ld` has
/// an exact `±0.0` E2M1 nibble (`(nib & 0x7) == 0`) AND its UE8M0 block scale
/// `s2[r, c / 32]` is finite (`!= 255`). Because `clamped_relu2(z, 16.0)` is
/// bounded in `[0, 256]`, every finite `act[c] * (±0.0 * finite_scale)` equals
/// exact `±0.0`, so omitting `c` from both `w1` and `w2` is lossless.
#[cfg(test)]
pub(crate) fn find_live_w2_columns(w2: &[u8], s2: &[u8], ld: usize, eh: usize) -> Vec<u16> {
    let half_eh = eh / 2;
    let n_blks = eh / 32;
    let mut col_or = vec![0u8; half_eh];
    let mut blk_has_nan = vec![false; n_blks];
    let n_u64 = half_eh / 8;
    let mut col_or_u64 = vec![0u64; n_u64];
    let tail_off = n_u64 * 8;
    for r in 0..ld {
        let row = &w2[r * half_eh..(r + 1) * half_eh];
        let (head, tail) = row.split_at(tail_off);
        for (dst, chunk) in col_or_u64.iter_mut().zip(head.chunks_exact(8)) {
            let w = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            *dst |= w;
        }
        for (dst, &b) in col_or[tail_off..].iter_mut().zip(tail.iter()) {
            *dst |= b;
        }
        let srow = &s2[r * n_blks..(r + 1) * n_blks];
        for (flag, &sv) in blk_has_nan.iter_mut().zip(srow.iter()) {
            if sv == 255 {
                *flag = true;
            }
        }
    }
    for (i, &w) in col_or_u64.iter().enumerate() {
        col_or[i * 8..(i + 1) * 8].copy_from_slice(&w.to_ne_bytes());
    }
    let mut live = Vec::with_capacity(eh);
    for (c_byte, &b) in col_or.iter().enumerate() {
        let blk = (c_byte * 2) >> 5;
        let nan_blk = blk_has_nan[blk];
        if nan_blk || (b & 0x07) != 0 {
            live.push(u16::try_from(c_byte * 2).expect("expert_hidden_dim fits in u16"));
        }
        if nan_blk || (b & 0x70) != 0 {
            live.push(u16::try_from(c_byte * 2 + 1).expect("expert_hidden_dim fits in u16"));
        }
    }
    live
}

/// Writes one expert's compacted `w1`, `s1`, column-major `w2`, transposed `s2`,
/// and live-block index slices directly into disjoint flat staging buffers.
///
/// Uses a row-major outer tile over `w2` (`32` rows at a time, `16` output bytes)
/// so reads walk `w2` sequentially in L1 cache instead of striding `eh / 2` bytes
/// per nibble; output bytes are bit-exact with the column-major reference loop.
#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-scatter helper over disjoint expert staging slices"
)]
fn scatter_one_expert(
    w1: &[u8],
    s1: &[u8],
    w2: &[u8],
    s2: &[u8],
    live_cols: &[u16],
    ld: usize,
    eh: usize,
    w1_out: &mut [u8],
    s1_out: &mut [u8],
    w2_out: &mut [u8],
    s2_out: &mut [u8],
    blk_out: &mut [u8],
) {
    let w1_row_bytes = ld / 2;
    let s1_row_bytes = ld / 32;
    let half_eh = eh / 2;
    let n_blks = eh / 32;

    for (j, &c_u16) in live_cols.iter().enumerate() {
        let c = usize::from(c_u16);
        w1_out[j * w1_row_bytes..(j + 1) * w1_row_bytes]
            .copy_from_slice(&w1[c * w1_row_bytes..(c + 1) * w1_row_bytes]);
        s1_out[j * s1_row_bytes..(j + 1) * s1_row_bytes]
            .copy_from_slice(&s1[c * s1_row_bytes..(c + 1) * s1_row_bytes]);
        blk_out[j] = u8::try_from(c >> 5).expect("expert_hidden_dim / 32 fits in u8");
    }

    // Tile over pairs of rows `(r0, r1) = (2k, 2k+1)` in blocks of 32 output
    // bytes (`64` rows) so `w2` rows stay resident in L1 cache while scattering
    // each live column into `w2_out[j * w1_row_bytes + k]`.
    let k_tile = 32usize;
    let mut k0 = 0usize;
    while k0 < w1_row_bytes {
        let k_end = (k0 + k_tile).min(w1_row_bytes);
        for (j, &c_u16) in live_cols.iter().enumerate() {
            let c = usize::from(c_u16);
            let c_byte = c >> 1;
            let shift = (c & 1) * 4;
            let dst = &mut w2_out[j * w1_row_bytes + k0..j * w1_row_bytes + k_end];
            for (tk, dst_byte) in dst.iter_mut().enumerate() {
                let k = k0 + tk;
                let r0 = 2 * k;
                let r1 = r0 + 1;
                let n0 = (w2[r0 * half_eh + c_byte] >> shift) & 0x0F;
                let n1 = (w2[r1 * half_eh + c_byte] >> shift) & 0x0F;
                *dst_byte = n0 | (n1 << 4);
            }
        }
        k0 = k_end;
    }

    for r in 0..ld {
        let srow = &s2[r * n_blks..(r + 1) * n_blks];
        for (b, &sv) in srow.iter().enumerate() {
            s2_out[b * ld + r] = sv;
        }
    }
}

#[derive(Debug)]
pub(super) enum Bank {
    Resident(Box<[DeviceBuffer; 4]>),
    ResidentCompacted(Box<CompactedExpertBank>),
    Stream(Arc<Pool>, u32),
}

impl Bank {
    pub(super) fn load(
        dir: &ConsolidatedDir,
        p: &str,
        resident: impl FnOnce() -> CoreResult<[DeviceBuffer; 4]>,
    ) -> CoreResult<Self> {
        if let Some(pool) = &dir.pool {
            let layer = *pool.layers.get(p).ok_or_else(|| CoreError::InvalidValue {
                key: "expert layer",
                value: p.to_owned(),
            })?;
            Ok(Self::Stream(Arc::clone(pool), layer))
        } else {
            Ok(Self::Resident(Box::new(resident()?)))
        }
    }

    /// Loads all `ne` experts of layer `p`, stripping provably bit-exact dead `w2`
    /// columns and their paired `w1` rows in parallel across host CPU cores directly
    /// into reusable flat staging buffers and uploading via staged DMA.
    #[expect(
        clippy::too_many_lines,
        reason = "parallel host compaction and staged upload across 512 MXFP4 experts"
    )]
    pub(super) fn load_compacted(
        dir: &ConsolidatedDir,
        backend: &Arc<dyn Backend>,
        scratch: &mut LoadScratch,
        tag: MemTag,
        p: &str,
        dims: [u64; 3],
    ) -> CoreResult<Self> {
        let [ne, ld, eh] = dims;
        if let Some(pool) = &dir.pool {
            let layer = *pool.layers.get(p).ok_or_else(|| CoreError::InvalidValue {
                key: "expert layer",
                value: p.to_owned(),
            })?;
            return Ok(Self::Stream(Arc::clone(pool), layer));
        }

        let ne_usize = usize::try_from(ne).map_err(|_| CoreError::InvalidValue {
            key: "num_experts",
            value: ne.to_string(),
        })?;
        let ld_usize = usize::try_from(ld).map_err(|_| CoreError::InvalidValue {
            key: "expert_latent_dim",
            value: ld.to_string(),
        })?;
        let eh_usize = usize::try_from(eh).map_err(|_| CoreError::InvalidValue {
            key: "expert_hidden_dim",
            value: eh.to_string(),
        })?;

        // Validate and collect borrowed mmap slices + consumed byte ranges.
        let mut raw_slices: Vec<[&[u8]; 4]> = Vec::with_capacity(ne_usize);
        let mut consumed_ranges: Vec<(usize, std::ops::Range<usize>)> =
            Vec::with_capacity(ne_usize * 4);
        for e in 0..ne {
            let (shard_w1, span_w1, w1) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w1.weight"),
                StDType::U8,
                &[eh, ld / 2],
            )?;
            let (shard_sc1, span_sc1, sc1) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w1.weight_scale"),
                StDType::U8,
                &[eh, ld / 32],
            )?;
            let (shard_w2, span_w2, w2) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w2.weight"),
                StDType::U8,
                &[ld, eh / 2],
            )?;
            let (shard_sc2, span_sc2, sc2) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w2.weight_scale"),
                StDType::U8,
                &[ld, eh / 32],
            )?;
            raw_slices.push([w1, sc1, w2, sc2]);
            consumed_ranges.push((shard_w1, span_w1));
            consumed_ranges.push((shard_sc1, span_sc1));
            consumed_ranges.push((shard_w2, span_w2));
            consumed_ranges.push((shard_sc2, span_sc2));
        }

        // Pass 1: find live columns for every expert in parallel.
        let n_workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(16)
            .min(ne_usize.max(1));
        let chunk_sz = ne_usize.div_ceil(n_workers);
        let mut live_per_expert: Vec<Vec<u16>> = Vec::with_capacity(ne_usize);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in raw_slices.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&[_, _, w2, s2]| {
                            find_live_w2_block_columns(w2, s2, ld_usize, eh_usize)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                live_per_expert.extend(h.join().expect("expert dead-column worker panicked"));
            }
        });

        let w1_row_bytes = ld_usize / 2;
        let s1_row_bytes = ld_usize / 32;
        let s2_exp_bytes = (eh_usize / 32) * ld_usize;

        let mut total_live: usize = 0;
        let mut max_live: u32 = 0;
        let mut meta_host = Vec::with_capacity(ne_usize);
        for live_cols in &live_per_expert {
            let n_live = u32::try_from(live_cols.len()).map_err(|_| CoreError::InvalidValue {
                key: "n_live",
                value: live_cols.len().to_string(),
            })?;
            let offset = u32::try_from(total_live).map_err(|_| CoreError::InvalidValue {
                key: "live_offset",
                value: total_live.to_string(),
            })?;
            meta_host.push(ExpertMeta { offset, n_live });
            total_live += live_cols.len();
            max_live = max_live.max(n_live);
        }

        // Resize reusable flat staging buffers in place (avoiding fresh page faults per layer).
        let w1_total = total_live * w1_row_bytes;
        let s1_total = total_live * s1_row_bytes;
        let w2_total = total_live * w1_row_bytes;
        let s2_total = ne_usize * s2_exp_bytes;
        scratch.w1.resize(w1_total, 0);
        scratch.s1.resize(s1_total, 0);
        scratch.w2.resize(w2_total, 0);
        scratch.s2.resize(s2_total, 0);
        scratch.blk.resize(total_live, 0);

        // Pass 2: scatter directly into disjoint worker slices of the flat staging buffers.
        let mut worker_ranges: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_workers);
        let mut e_start = 0usize;
        while e_start < ne_usize {
            let e_end = (e_start + chunk_sz).min(ne_usize);
            let live_start = meta_host[e_start].offset as usize;
            let live_end = if e_end < ne_usize {
                meta_host[e_end].offset as usize
            } else {
                total_live
            };
            worker_ranges.push((e_start, e_end, live_start, live_end));
            e_start = e_end;
        }

        std::thread::scope(|scope| {
            let mut w1_rem = scratch.w1.as_mut_slice();
            let mut sc1_rem = scratch.s1.as_mut_slice();
            let mut w2_rem = scratch.w2.as_mut_slice();
            let mut sc2_rem = scratch.s2.as_mut_slice();
            let mut blk_rem = scratch.blk.as_mut_slice();

            let mut handles = Vec::with_capacity(worker_ranges.len());
            for &(es, ee, ls, le) in &worker_ranges {
                let n_live_chunk = le - ls;
                let n_exp_chunk = ee - es;
                let (w1_chunk, tail_w1) = w1_rem.split_at_mut(n_live_chunk * w1_row_bytes);
                let (sc1_chunk, tail_sc1) = sc1_rem.split_at_mut(n_live_chunk * s1_row_bytes);
                let (w2_chunk, tail_w2) = w2_rem.split_at_mut(n_live_chunk * w1_row_bytes);
                let (sc2_chunk, tail_sc2) = sc2_rem.split_at_mut(n_exp_chunk * s2_exp_bytes);
                let (blk_chunk, tail_blk) = blk_rem.split_at_mut(n_live_chunk);
                w1_rem = tail_w1;
                sc1_rem = tail_sc1;
                w2_rem = tail_w2;
                sc2_rem = tail_sc2;
                blk_rem = tail_blk;

                let raw_chunk = &raw_slices[es..ee];
                let live_chunk = &live_per_expert[es..ee];
                handles.push(scope.spawn(move || {
                    let mut live_off = 0usize;
                    for (local_e, (&[w1, s1, w2, s2], live_cols)) in
                        raw_chunk.iter().zip(live_chunk.iter()).enumerate()
                    {
                        let n_live = live_cols.len();
                        let w1_slice = &mut w1_chunk
                            [live_off * w1_row_bytes..(live_off + n_live) * w1_row_bytes];
                        let s1_slice = &mut sc1_chunk
                            [live_off * s1_row_bytes..(live_off + n_live) * s1_row_bytes];
                        let w2_slice = &mut w2_chunk
                            [live_off * w1_row_bytes..(live_off + n_live) * w1_row_bytes];
                        let s2_slice =
                            &mut sc2_chunk[local_e * s2_exp_bytes..(local_e + 1) * s2_exp_bytes];
                        let blk_slice = &mut blk_chunk[live_off..live_off + n_live];
                        scatter_one_expert(
                            w1, s1, w2, s2, live_cols, ld_usize, eh_usize, w1_slice, s1_slice,
                            w2_slice, s2_slice, blk_slice,
                        );
                        live_off += n_live;
                    }
                }));
            }
            for h in handles {
                h.join().expect("expert compaction scatter worker panicked");
            }
        });

        // Release only the exact mmap ranges we just compacted so unified-memory
        // page cache stays bounded without evicting unread shards (MTP, vision, later layers).
        if backend.imports_copy() {
            dir.release_ranges(&consumed_ranges);
        }

        let w1_compact = upload_staged_tagged(backend, tag, &scratch.w1, 0..w1_total)?;
        let s1_compact = upload_staged_tagged(backend, tag, &scratch.s1, 0..s1_total)?;
        let w2_col = upload_staged_tagged(backend, tag, &scratch.w2, 0..w2_total)?;
        let s2_blk = upload_staged_tagged(backend, tag, &scratch.s2, 0..s2_total)?;
        let live_blk_idx = upload_staged_tagged(backend, tag, &scratch.blk, 0..total_live)?;
        let meta_bytes: Vec<u8> = cast_slice(&meta_host).to_vec();
        let meta = upload_staged_tagged(backend, tag, &meta_bytes, 0..meta_bytes.len())?;

        let total_neurons = ne * eh;
        let dead_neurons = total_neurons.saturating_sub(total_live as u64);
        let w1_sc2_u64 = if dead_neurons == 0
            && eh == 4096
            && ld == 768
            && backend
                .max_block_threads(shiso_core::KernelRef::new(
                    super::ops::MODULE,
                    "kernel_nemochonk_moe_pack_w1_sc2",
                ))
                .is_some()
        {
            let total_rows = u32::try_from(total_live).map_err(|_| CoreError::InvalidValue {
                key: "total_live",
                value: total_live.to_string(),
            })?;
            let sc2_buf = shiso_core::alloc_tagged(backend, tag, u64::from(total_rows) * 8)?;
            super::ops::moe_pack_w1_sc2(
                backend.as_ref(),
                total_rows,
                s1_compact.view(),
                sc2_buf.view(),
            )?;
            Some(sc2_buf)
        } else {
            None
        };
        let (w2_sc4_pk, w2_sc4_meta) = if dead_neurons == 0
            && eh == 4096
            && ld == 768
            && backend
                .max_block_threads(shiso_core::KernelRef::new(
                    super::ops::MODULE,
                    "kernel_nemochonk_moe_pack_w2_sc4",
                ))
                .is_some()
        {
            let ne_u32 = u32::try_from(ne).expect("num_experts fits u32");
            let num_bk = u32::try_from(eh / 32).expect("num_bk fits u32");
            let ld_u32 = u32::try_from(ld).expect("ld fits u32");
            let num_stripes = u64::from(ld_u32 / 256);
            let total_blks = u64::from(ne_u32) * num_stripes * u64::from(num_bk);
            let pk_buf = shiso_core::alloc_tagged(backend, tag, total_blks * 128)?;
            let meta_buf = shiso_core::alloc_tagged(backend, tag, total_blks * 4)?;
            super::ops::moe_pack_w2_sc4(
                backend.as_ref(),
                ne_u32,
                num_bk,
                ld_u32,
                s2_blk.view(),
                pk_buf.view(),
                meta_buf.view(),
            )?;
            (Some(pk_buf), Some(meta_buf))
        } else {
            (None, None)
        };
        Ok(Self::ResidentCompacted(Box::new(CompactedExpertBank {
            w1_compact,
            s1_compact,
            w1_sc2_u64,
            w2_col,
            s2_blk,
            w2_sc4_pk,
            w2_sc4_meta,
            live_blk_idx,
            meta,
            max_live,
            dead_neurons,
            total_neurons,
        })))
    }

    pub(super) const fn compacted(&self) -> Option<&CompactedExpertBank> {
        match self {
            Self::ResidentCompacted(bank) => Some(bank),
            Self::Resident(_) | Self::Stream(_, _) => None,
        }
    }

    pub(super) const fn is_streaming(&self) -> bool {
        matches!(self, Self::Stream(_, _))
    }

    pub(super) fn prepare(
        &self,
        backend: &dyn Backend,
        ids: DeviceView<'_>,
        count: u32,
        experts: u32,
    ) -> CoreResult<([DeviceView<'_>; 4], bool)> {
        let (pool, layer) = match self {
            Self::Resident(buffers) => {
                return Ok((buffers.each_ref().map(DeviceBuffer::view), true));
            }
            Self::ResidentCompacted(_) => {
                return Err(CoreError::InvalidValue {
                    key: "expert_bank",
                    value: "compacted expert bank must dispatch through compacted sparse kernels"
                        .to_owned(),
                });
            }
            Self::Stream(pool, layer) => (pool, layer),
        };
        let stream = &pool.stream;
        let mut plan = stream.plan(backend, *layer, ids, count)?;
        stream.complete(backend, &plan)?;
        // A batch can route many tokens to one expert. Prefetch reserves one
        // slot per guess, so use the plan's unique IDs, never the raw pairs.
        if pool.prefetch && (*layer as usize + 1) < pool.layers.len() {
            plan.ready.append(&mut plan.missing);
            stream.prefetch(*layer + 1, &plan.ready);
        }
        let mut map = vec![0u32; experts as usize];
        backend.copy_d2h(stream.map(*layer)?, bytemuck::cast_slice_mut(&mut map))?;
        let mut routed = vec![0u32; count as usize];
        let active = ids.slice(0, u64::from(count) * 4)?;
        backend.copy_d2h(active, bytemuck::cast_slice_mut(&mut routed))?;
        for id in &mut routed {
            *id = map
                .get(*id as usize)
                .copied()
                .filter(|slot| *slot < pool.slots)
                .ok_or_else(|| CoreError::InvalidValue {
                    key: "expert slot",
                    value: id.to_string(),
                })?;
        }
        backend.copy_h2d(active, cast_slice(&routed))?;
        // The grouped planner indexes its histogram by ID and has only one layer of bins.
        Ok((
            [
                stream.pool(0, WeightPart::Whole)?,
                stream.pool(0, WeightPart::GroupScales)?,
                stream.pool(1, WeightPart::Whole)?,
                stream.pool(1, WeightPart::GroupScales)?,
            ],
            pool.slots == experts,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::config::tests::MINIMAL_PARAMS;
    use shiso_cpu::{CpuBackend, CpuOptions};

    fn fixture(backend: &Arc<dyn Backend>, bad: bool) -> CoreResult<ConsolidatedDir> {
        let tmp = tempfile::tempdir()?;
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for layer in [4, 6] {
            for e in 0..8u8 {
                for (index, (name, shape)) in (0u8..).zip([
                    ("w1.weight", [64, 16]),
                    ("w1.weight_scale", [64, 1]),
                    ("w2.weight", [32, 32]),
                    ("w2.weight_scale", [32, 2]),
                ]) {
                    let start = payload.len();
                    let len = shape[0] * shape[1];
                    payload.resize(start + len, e * 4 + index);
                    let shape = if bad && e == 7 { [1, len] } else { shape };
                    header.insert(
                   format!("layers.{layer}.experts.{e}.{name}"),
                   serde_json::json!({"dtype":"U8","shape":shape,"data_offsets":[start,payload.len()]}),
                );
                }
            }
        }
        let json = serde_json::Value::Object(header).to_string();
        let mut data = (json.len() as u64).to_le_bytes().to_vec();
        data.extend(json.as_bytes());
        data.extend(payload);
        std::fs::write(tmp.path().join("model.safetensors"), data)?;
        let mut dir = ConsolidatedDir::open_model(tmp.path())?;
        let mut cfg = NemoChonkConfig::from_json_str(MINIMAL_PARAMS)?;
        let mut next = cfg.blocks[2];
        next.mixer_sublayer = 5;
        next.ffn_sublayer = Some(6);
        cfg.blocks.push(next);
        dir.configure(
            backend,
            &cfg,
            false,
            Residency::Stream {
                slots: 8,
                prefetch: true,
            },
        )?;
        Ok(dir)
    }

    #[test]
    fn rejects_wrong_shape_before_routing() {
        let backend: Arc<dyn Backend> = CpuBackend::new(CpuOptions::default()).expect("CPU");
        assert!(matches!(
            fixture(&backend, true),
            Err(CoreError::InvalidValue {
                key: "tensor_shape",
                ..
            })
        ));
    }

    #[test]
    fn fetch_preserves_both_packed_matrices_and_scales() -> CoreResult<()> {
        let backend: Arc<dyn Backend> = CpuBackend::new(CpuOptions::default())?;
        let dir = fixture(&backend, false)?;
        let bank = Bank::load(&dir, "layers.4", || {
            panic!("must not upload resident banks")
        })?;
        drop(dir);
        let ids = shiso_core::alloc(&backend, 12)?;
        backend.copy_h2d(ids.view(), cast_slice(&[7u32, 2, 7]))?;
        let (arrays, grouped) = bank.prepare(backend.as_ref(), ids.view(), 3, 8)?;
        assert!(grouped);
        let mut mapped = [0u32; 3];
        backend.copy_d2h(ids.view(), bytemuck::cast_slice_mut(&mut mapped))?;
        assert_eq!(mapped[0], mapped[2]);
        for (array, view) in (0u8..).zip(arrays) {
            let stride = view.len() / 8;
            for (slot, e) in mapped.into_iter().zip([7u8, 2, 7]) {
                let mut bytes = vec![0; usize::try_from(stride).expect("tiny fixture")];
                backend.copy_d2h(view.slice(u64::from(slot) * stride, stride)?, &mut bytes)?;
                assert!(bytes.iter().all(|b| *b == e * 4 + array));
            }
        }
        Ok(())
    }

    #[test]
    fn repeated_prefetch_ids_leave_room_for_a_full_layer() -> CoreResult<()> {
        let backend: Arc<dyn Backend> = CpuBackend::new(CpuOptions::default())?;
        let dir = fixture(&backend, false)?;
        let ids = shiso_core::alloc(&backend, 32)?;
        for (name, routes) in [
            ("layers.4", [2u32; 8]),
            ("layers.6", [0, 1, 2, 3, 4, 5, 6, 7]),
        ] {
            let bank = Bank::load(&dir, name, || panic!("resident load"))?;
            backend.copy_h2d(ids.view(), cast_slice(&routes))?;
            bank.prepare(backend.as_ref(), ids.view(), 8, 8)?;
        }
        Ok(())
    }

    #[test]
    fn find_live_w2_columns_skips_exact_pm_zero_and_keeps_nan_blocks() {
        let ld = 4;
        let eh = 64;
        // Start with all nibbles set to alternating +0.0 (0x0) and -0.0 (0x8).
        let mut w2 = vec![0x80u8; ld * (eh / 2)];
        let mut s2 = vec![127u8; ld * (eh / 32)];
        // Make column 3 live in row 2 (high nibble of byte 1 = 0x10 -> +0.5).
        w2[2 * (eh / 2) + 1] |= 0x10;
        // Make column 10 live in row 0 (low nibble of byte 5 = 0x09 -> -0.5).
        w2[5] |= 0x09;
        // Make block 1 (cols 32..64) contain a NaN UE8M0 scale (255) in row 3:
        // even though all nibbles in cols 32..64 are ±0.0, 0 * NaN is NaN so all
        // 32 columns of block 1 MUST remain live.
        s2[3 * (eh / 32) + 1] = 255;

        let live = find_live_w2_columns(&w2, &s2, ld, eh);
        let mut expected = vec![3u16, 10u16];
        expected.extend(32u16..64u16);
        assert_eq!(live, expected);
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::similar_names,
        reason = "fixture fills masked byte patterns and compares paired reference/output w1/s1/w2/s2 buffers"
    )]
    fn tiled_scatter_matches_naive_reference_bit_exact() {
        let ld = 96; // > 64 so multiple K_TILE iterations run
        let eh = 128;
        let w1_row_bytes = ld / 2;
        let s1_row_bytes = ld / 32;
        let half_eh = eh / 2;
        let n_blks = eh / 32;

        let mut w1 = vec![0u8; eh * w1_row_bytes];
        let mut s1 = vec![0u8; eh * s1_row_bytes];
        let mut w2 = vec![0x80u8; ld * half_eh]; // start with ±0.0 nibbles
        let mut s2 = vec![127u8; ld * n_blks];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        for (i, b) in s1.iter_mut().enumerate() {
            *b = ((i * 19 + 5) & 0x7F) as u8;
        }
        // Populate scattered non-zero nibbles across columns and rows.
        for r in 0..ld {
            for cb in (0..half_eh).step_by(3) {
                let lo = if (r + cb) % 5 == 0 {
                    ((r + cb) & 0x0F) as u8
                } else {
                    0
                };
                let hi = if (r * 3 + cb) % 7 == 0 {
                    ((r + 2 * cb) & 0x0F) as u8
                } else {
                    0x08
                };
                w2[r * half_eh + cb] = lo | (hi << 4);
            }
            for b in 0..n_blks {
                s2[r * n_blks + b] = 120 + ((r + b * 7) % 15) as u8;
            }
        }
        s2[5 * n_blks + 2] = 255; // NaN block keeps all 32 cols in block 2 live

        let live_cols = find_live_w2_columns(&w2, &s2, ld, eh);
        let n_live = live_cols.len();
        assert!(n_live > 0 && n_live < eh);

        // Naive reference loop
        let mut ref_w1 = Vec::with_capacity(n_live * w1_row_bytes);
        let mut ref_s1 = Vec::with_capacity(n_live * s1_row_bytes);
        let mut ref_w2 = vec![0u8; n_live * w1_row_bytes];
        let mut ref_s2 = vec![0u8; n_blks * ld];
        let mut ref_blk = Vec::with_capacity(n_live);
        for (j, &c_u16) in live_cols.iter().enumerate() {
            let c = usize::from(c_u16);
            ref_w1.extend_from_slice(&w1[c * w1_row_bytes..(c + 1) * w1_row_bytes]);
            ref_s1.extend_from_slice(&s1[c * s1_row_bytes..(c + 1) * s1_row_bytes]);
            ref_blk.push(u8::try_from(c >> 5).expect("u8"));
            let c_byte = c >> 1;
            let shift = (c & 1) * 4;
            for k in 0..w1_row_bytes {
                let n0 = (w2[(2 * k) * half_eh + c_byte] >> shift) & 0x0F;
                let n1 = (w2[(2 * k + 1) * half_eh + c_byte] >> shift) & 0x0F;
                ref_w2[j * w1_row_bytes + k] = n0 | (n1 << 4);
            }
        }
        for r in 0..ld {
            for b in 0..n_blks {
                ref_s2[b * ld + r] = s2[r * n_blks + b];
            }
        }

        let mut got_w1 = vec![0u8; n_live * w1_row_bytes];
        let mut got_s1 = vec![0u8; n_live * s1_row_bytes];
        let mut got_w2 = vec![0u8; n_live * w1_row_bytes];
        let mut got_s2 = vec![0u8; n_blks * ld];
        let mut got_blk = vec![0u8; n_live];
        scatter_one_expert(
            &w1,
            &s1,
            &w2,
            &s2,
            &live_cols,
            ld,
            eh,
            &mut got_w1,
            &mut got_s1,
            &mut got_w2,
            &mut got_s2,
            &mut got_blk,
        );
        assert_eq!(got_w1, ref_w1);
        assert_eq!(got_s1, ref_s1);
        assert_eq!(got_w2, ref_w2);
        assert_eq!(got_s2, ref_s2);
        assert_eq!(got_blk, ref_blk);
    }
}
