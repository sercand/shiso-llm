//! One bounded pool shared by decoder and speculative layers.
use super::{FfnKind, NemoChonkConfig, weights::ConsolidatedDir};
use shiso_core::{Backend, CoreError, CoreResult, DeviceBuffer, DeviceView};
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

#[derive(Debug)]
pub(super) enum Bank {
    Resident(Box<[DeviceBuffer; 4]>),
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
        backend.copy_h2d(active, bytemuck::cast_slice(&routed))?;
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
        backend.copy_h2d(ids.view(), bytemuck::cast_slice(&[7u32, 2, 7]))?;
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
            backend.copy_h2d(ids.view(), bytemuck::cast_slice(&routes))?;
            bank.prepare(backend.as_ref(), ids.view(), 8, 8)?;
        }
        Ok(())
    }
}
