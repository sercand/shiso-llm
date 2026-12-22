//! One bounded pool shared by decoder and speculative layers, plus lossless
//! dead-weight compacted resident expert banks.
use super::ops::ExpertMeta;
use super::{FfnKind, NemoChonkConfig, weights::ConsolidatedDir};
use bytemuck::cast_slice;
use shiso_core::{Backend, CoreError, CoreResult, DeviceBuffer, DeviceView, MemTag, alloc_tagged};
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
                if backend
                    .memory_info()
                    .is_some_and(|info| info.free >= bytes.saturating_add(reserve))
                {
                    return Ok(());
                }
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
    pub(super) w2_col: DeviceBuffer,
    pub(super) s2_blk: DeviceBuffer,
    pub(super) live_blk_idx: DeviceBuffer,
    pub(super) meta: DeviceBuffer,
    pub(super) max_live: u32,
    pub(super) dead_neurons: u64,
    pub(super) total_neurons: u64,
}

/// Pure host-side exact dead-column scan for one MXFP4 expert (`w2 [ld, eh/2]`,
/// `s2 [ld, eh/32]`).
///
/// A column `c in 0..eh` is marked dead ONLY when EVERY row `r in 0..ld` has
/// an exact `±0.0` E2M1 nibble (`(nib & 0x7) == 0`) AND its UE8M0 block scale
/// `s2[r, c / 32]` is finite (`!= 255`). Because `clamped_relu2(z, 16.0)` is
/// bounded in `[0, 256]`, every finite `act[c] * (±0.0 * finite_scale)` equals
/// exact `±0.0`, so omitting `c` from both `w1` and `w2` is lossless.
pub(crate) fn find_live_w2_columns(w2: &[u8], s2: &[u8], ld: usize, eh: usize) -> Vec<u16> {
    let half_eh = eh / 2;
    let n_blks = eh / 32;
    let mut col_or = vec![0u8; half_eh];
    let mut blk_has_nan = vec![false; n_blks];
    for r in 0..ld {
        let row = &w2[r * half_eh..(r + 1) * half_eh];
        for (dst, &b) in col_or.iter_mut().zip(row.iter()) {
            *dst |= b;
        }
        let srow = &s2[r * n_blks..(r + 1) * n_blks];
        for (flag, &sv) in blk_has_nan.iter_mut().zip(srow.iter()) {
            if sv == 255 {
                *flag = true;
            }
        }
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

struct CompactedHostExpert {
    live_cols: Vec<u16>,
    w1_rows: Vec<u8>,
    s1_rows: Vec<u8>,
    w2_cols: Vec<u8>,
    s2_blk: Vec<u8>,
}

fn compact_one_expert(
    w1: &[u8],
    s1: &[u8],
    w2: &[u8],
    s2: &[u8],
    ld: usize,
    eh: usize,
) -> CompactedHostExpert {
    let live_cols = find_live_w2_columns(w2, s2, ld, eh);
    let n_live = live_cols.len();
    let w1_row_bytes = ld / 2;
    let s1_row_bytes = ld / 32;
    let half_eh = eh / 2;
    let n_blks = eh / 32;

    let mut w1_rows = Vec::with_capacity(n_live * w1_row_bytes);
    let mut s1_rows = Vec::with_capacity(n_live * s1_row_bytes);
    let mut w2_cols = vec![0u8; n_live * w1_row_bytes];

    for (j, &c_u16) in live_cols.iter().enumerate() {
        let c = usize::from(c_u16);
        w1_rows.extend_from_slice(&w1[c * w1_row_bytes..(c + 1) * w1_row_bytes]);
        s1_rows.extend_from_slice(&s1[c * s1_row_bytes..(c + 1) * s1_row_bytes]);

        let c_byte = c >> 1;
        let shift = (c & 1) * 4;
        let dst_col = &mut w2_cols[j * w1_row_bytes..(j + 1) * w1_row_bytes];
        for (k, dst_byte) in dst_col.iter_mut().enumerate() {
            let r0 = 2 * k;
            let r1 = r0 + 1;
            let n0 = (w2[r0 * half_eh + c_byte] >> shift) & 0x0F;
            let n1 = (w2[r1 * half_eh + c_byte] >> shift) & 0x0F;
            *dst_byte = n0 | (n1 << 4);
        }
    }

    let mut s2_blk = vec![0u8; n_blks * ld];
    for r in 0..ld {
        let srow = &s2[r * n_blks..(r + 1) * n_blks];
        for (b, &sv) in srow.iter().enumerate() {
            s2_blk[b * ld + r] = sv;
        }
    }

    CompactedHostExpert {
        live_cols,
        w1_rows,
        s1_rows,
        w2_cols,
        s2_blk,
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
    /// columns and their paired `w1` rows in parallel across host CPU cores and
    /// storing `w2` in column-major layout for dynamic `ReLU²` sparsity.
    #[expect(
        clippy::too_many_lines,
        reason = "parallel host compaction and staging upload across 512 MXFP4 experts"
    )]
    pub(super) fn load_compacted(
        dir: &ConsolidatedDir,
        backend: &Arc<dyn Backend>,
        tag: MemTag,
        p: &str,
        ne: u64,
        ld: u64,
        eh: u64,
    ) -> CoreResult<Self> {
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

        // Validate and collect borrowed mmap slices on the main thread first.
        let mut raw_slices: Vec<[&[u8]; 4]> = Vec::with_capacity(ne_usize);
        for e in 0..ne {
            let (_, _, w1) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w1.weight"),
                StDType::U8,
                &[eh, ld / 2],
            )?;
            let (_, _, s1) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w1.weight_scale"),
                StDType::U8,
                &[eh, ld / 32],
            )?;
            let (_, _, w2) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w2.weight"),
                StDType::U8,
                &[ld, eh / 2],
            )?;
            let (_, _, s2) = dir.tensor_checked(
                &format!("{p}.experts.{e}.w2.weight_scale"),
                StDType::U8,
                &[ld, eh / 32],
            )?;
            raw_slices.push([w1, s1, w2, s2]);
        }

        // Compact and transpose all experts in parallel across available host threads.
        let n_workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(16)
            .min(ne_usize.max(1));
        let chunk_sz = ne_usize.div_ceil(n_workers);
        let mut per_worker: Vec<Vec<CompactedHostExpert>> = Vec::with_capacity(n_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in raw_slices.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&[w1, s1, w2, s2]| {
                            compact_one_expert(w1, s1, w2, s2, ld_usize, eh_usize)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for h in handles {
                per_worker.push(h.join().expect("expert compaction worker panicked"));
            }
        });

        let experts: Vec<CompactedHostExpert> = per_worker.into_iter().flatten().collect();
        let w1_row_bytes = ld_usize / 2;
        let s1_row_bytes = ld_usize / 32;
        let s2_exp_bytes = (eh_usize / 32) * ld_usize;

        let mut total_live: usize = 0;
        let mut max_live: u32 = 0;
        let mut meta_host = Vec::with_capacity(ne_usize);
        for ex in &experts {
            let n_live =
                u32::try_from(ex.live_cols.len()).map_err(|_| CoreError::InvalidValue {
                    key: "n_live",
                    value: ex.live_cols.len().to_string(),
                })?;
            let offset = u32::try_from(total_live).map_err(|_| CoreError::InvalidValue {
                key: "live_offset",
                value: total_live.to_string(),
            })?;
            meta_host.push(ExpertMeta { offset, n_live });
            total_live += ex.live_cols.len();
            max_live = max_live.max(n_live);
        }

        let mut w1_stage = Vec::with_capacity(total_live * w1_row_bytes);
        let mut s1_stage = Vec::with_capacity(total_live * s1_row_bytes);
        let mut w2_stage = Vec::with_capacity(total_live * w1_row_bytes);
        let mut s2_stage = Vec::with_capacity(ne_usize * s2_exp_bytes);
        let mut blk_stage = Vec::with_capacity(total_live);

        for ex in &experts {
            w1_stage.extend_from_slice(&ex.w1_rows);
            s1_stage.extend_from_slice(&ex.s1_rows);
            w2_stage.extend_from_slice(&ex.w2_cols);
            s2_stage.extend_from_slice(&ex.s2_blk);
            for &c in &ex.live_cols {
                blk_stage.push(u8::try_from(c >> 5).expect("expert_hidden_dim / 32 fits in u8"));
            }
        }
        drop(experts);

        let upload_bytes = |bytes: &[u8]| -> CoreResult<DeviceBuffer> {
            let len = bytes.len() as u64;
            let buf = alloc_tagged(backend, tag, len.max(4))?;
            if len > 0 {
                backend.copy_h2d(buf.view().slice(0, len)?, bytes)?;
            }
            Ok(buf)
        };

        let w1_compact = upload_bytes(&w1_stage)?;
        let s1_compact = upload_bytes(&s1_stage)?;
        let w2_col = upload_bytes(&w2_stage)?;
        let s2_blk = upload_bytes(&s2_stage)?;
        let live_blk_idx = upload_bytes(&blk_stage)?;
        let meta = upload_bytes(cast_slice(&meta_host))?;

        let total_neurons = ne * eh;
        let dead_neurons = total_neurons.saturating_sub(total_live as u64);
        Ok(Self::ResidentCompacted(Box::new(CompactedExpertBank {
            w1_compact,
            s1_compact,
            w2_col,
            s2_blk,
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
}
