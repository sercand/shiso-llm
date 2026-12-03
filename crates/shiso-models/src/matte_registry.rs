//! Opens a background remover.
//!
//! The removers that serve today are two checkpoints of one
//! dichotomous-segmentation network, whose port lives with the splat family
//! because it is built on that family's device operations (deformable
//! convolution, shifted-window attention). This opener is the family-neutral
//! door the image route uses, so nothing above this crate names where the
//! network lives.
//!
//! The two checkpoints carry the same tensor names and shapes, and nothing in
//! their files tells them apart, yet they read pictures differently (see
//! [`MatteKind`]). So the kind is named by whoever names the file: the recipe
//! beside it, or the operator.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use shiso_core::Backend;
use shiso_vision::generator::ImageGenError;
use shiso_vision::matte::BackgroundRemover;

use crate::diffusion::ops::Ops;
use crate::diffusion::weights::StStore;
use crate::idol::birefnet::{BiRefNet, FIXED_SIDE, InputSize, PatchOrder};
use shiso_modelfile::st_header::StDType;

/// The weight file names a remover directory may hold, in the order they are
/// looked for: the hub repository's layout, then the name it ships under
/// beside a splat checkpoint.
const WEIGHT_FILES: [&str; 2] = ["model.safetensors", crate::splat_registry::MATTE_FILE];

/// Which remover checkpoint a path holds, and so how it reads a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatteKind {
    /// The dynamic-resolution checkpoint (MIT): trained on any shape from
    /// 256 to 2304 a side, so a picture is read at its own aspect, scaled
    /// into that range. The default: the first remover the hub shipped, so a
    /// recipe or a path that names no kind keeps meaning it.
    #[default]
    BiRefNetDynamic,
    /// The fixed-square checkpoint (CC BY-NC 4.0): trained on 1024 x 1024
    /// only, so every picture is squashed to that square and its matte
    /// stretched back to the picture's own size; its decoder stacks the
    /// picture's patches grid-major.
    Rmbg2,
}

impl MatteKind {
    /// Every kind, in the order an error lists them.
    pub const ALL: [Self; 2] = [Self::BiRefNetDynamic, Self::Rmbg2];

    /// The kind's name, as a recipe and `--image-matte-kind` spell it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BiRefNetDynamic => "birefnet-dynamic",
            Self::Rmbg2 => "rmbg-2.0",
        }
    }

    /// The working size and patch order the checkpoint was trained on.
    const fn layout(self) -> (InputSize, PatchOrder) {
        match self {
            Self::BiRefNetDynamic => (InputSize::Native, PatchOrder::ChannelMajor),
            Self::Rmbg2 => (InputSize::Fixed(FIXED_SIDE), PatchOrder::GridMajor),
        }
    }

    /// The most device memory one picture's forward takes beyond the
    /// weights, at the largest working size this kind reads. Not part of
    /// [`resident_bytes`]: see there.
    #[must_use]
    pub const fn peak_bytes(self) -> u64 {
        match self {
            Self::BiRefNetDynamic => NATIVE_PEAK_BYTES,
            Self::Rmbg2 => FIXED_PEAK_BYTES,
        }
    }
}

impl fmt::Display for MatteKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A remover kind this build does not know.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "unknown background remover kind '{given}'; expected one of {}",
    known_kinds()
)]
pub struct UnknownMatteKind {
    /// The name as given.
    pub given: String,
}

fn known_kinds() -> String {
    MatteKind::ALL
        .iter()
        .map(|k| k.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

impl FromStr for MatteKind {
    type Err = UnknownMatteKind;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| UnknownMatteKind {
                given: s.to_owned(),
            })
    }
}

/// Opens the background remover at `path` on `backend` as `kind` reads it: a
/// `.safetensors` file, or a directory holding one of the known weight file
/// names.
///
/// # Errors
///
/// [`ImageGenError::Checkpoint`] for a path with no weights or weights of
/// another shape, and [`ImageGenError::Backend`] for a device without the
/// kernels the remover runs on.
pub fn open_background_remover(
    path: &Path,
    kind: MatteKind,
    backend: &Arc<dyn Backend>,
) -> Result<Arc<dyn BackgroundRemover>, ImageGenError> {
    let weights = weights_file(path)?;
    let ops = Arc::new(Ops::new(backend)?);
    let (input, order) = kind.layout();
    Ok(Arc::new(BiRefNet::load(&weights, ops, input, order)?))
}

/// The most device memory one native-size picture's forward takes beyond the
/// weights, at the trained ceiling (2304 x 2304). Not part of
/// [`resident_bytes`]: see there.
///
/// Measured on an M1 Max (64 GB), 2026-11-30, by sampling the device's
/// allocated size every millisecond through one forward
/// (`the_native_remover_peak_at_the_trained_ceiling_fits_the_reservation`):
/// 5481 to 7222 MiB over five runs, the spread being the pool and the
/// driver's deferred frees. The largest reading plus headroom. For scale,
/// 1024 x 1024 takes about 1.3 GiB and 1536 x 1536 about 3.3 GiB.
pub(crate) const NATIVE_PEAK_BYTES: u64 = 8 << 30;

/// The most device memory one 1024 x 1024 forward takes beyond the weights.
///
/// Measured on an M1 Max (64 GB), 2026-12-03, as [`NATIVE_PEAK_BYTES`] was
/// (`the_fixed_remover_peak_fits_the_reservation`): the largest of five
/// runs plus headroom.
pub(crate) const FIXED_PEAK_BYTES: u64 = 2 << 30;

/// The device bytes the remover at `path` holds once loaded: every float
/// tensor runs as f32, so four bytes an element whatever the file stores
/// (the dynamic checkpoint ships fp16, the fixed-square one f32). Read off
/// the header, before any weight loads, so an image model sharing the device
/// can leave the room.
///
/// One picture's forward ([`MatteKind::peak_bytes`]) is not counted: the
/// remover runs on the image worker between generations, never beside one,
/// and its working buffers are handed back when the cut-out ends, so it
/// reuses the room the image model's own working buffers leave free between
/// jobs.
///
/// # Errors
///
/// [`ImageGenError::Checkpoint`] for a path with no weights or a header that
/// does not parse.
pub fn resident_bytes(path: &Path) -> Result<u64, ImageGenError> {
    let weights = weights_file(path)?;
    let store = StStore::open_files(&[weights])?;
    let mut elements = 0u64;
    for name in store.names() {
        let entry = store.require(name)?;
        // The norms' step counters are integers the port never reads.
        if matches!(entry.dtype, StDType::F32 | StDType::F16 | StDType::Bf16) {
            elements = elements.saturating_add(entry.elements());
        }
    }
    Ok(elements.saturating_mul(4))
}

/// The weights file `path` names: itself when it is a file, else the first
/// known weight file inside it.
fn weights_file(path: &Path) -> Result<PathBuf, ImageGenError> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    WEIGHT_FILES
        .iter()
        .map(|name| path.join(name))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| {
            ImageGenError::Checkpoint(format!(
                "no background remover weights at {}: expected a .safetensors file or a \
                 directory holding {}",
                path.display(),
                WEIGHT_FILES.join(" or ")
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::{MatteKind, resident_bytes, weights_file};

    /// A safetensors file of the given `(name, dtype, elements)` tensors.
    fn safetensors(tensors: &[(&str, &str, usize)]) -> Vec<u8> {
        let width = |dtype: &str| match dtype {
            "F32" => 4,
            "I64" => 8,
            _ => 2,
        };
        let mut header = serde_json::Map::new();
        let mut at = 0usize;
        for (name, dtype, n) in tensors {
            let end = at + n * width(dtype);
            header.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": dtype, "shape": [n], "data_offsets": [at, end]}),
            );
            at = end;
        }
        let mut text = serde_json::Value::Object(header).to_string().into_bytes();
        while !text.len().is_multiple_of(8) {
            text.push(b' ');
        }
        let mut file = (text.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&text);
        file.resize(file.len() + at, 0);
        file
    }

    #[test]
    fn the_resident_size_is_every_float_at_four_bytes() {
        let root = tempfile::tempdir().expect("a temp dir");
        let file = root.path().join("model.safetensors");
        std::fs::write(
            &file,
            safetensors(&[("a", "F16", 100), ("b", "F32", 50), ("n", "I64", 7)]),
        )
        .expect("write");
        // fp16 widens, f32 stays, the integer counter is not loaded.
        assert_eq!(resident_bytes(root.path()).expect("sized"), 600);
    }

    #[test]
    fn kinds_parse_by_their_names_and_an_unknown_one_lists_them() {
        for kind in MatteKind::ALL {
            assert_eq!(kind.as_str().parse::<MatteKind>(), Ok(kind));
        }
        assert_eq!(MatteKind::default(), MatteKind::BiRefNetDynamic);
        let err = "rmbg".parse::<MatteKind>().expect_err("unknown");
        let text = err.to_string();
        assert!(
            text.contains("'rmbg'") && text.contains("birefnet-dynamic, rmbg-2.0"),
            "{text}"
        );
    }

    #[test]
    fn a_directory_resolves_to_its_weights_file() {
        let root = tempfile::tempdir().expect("a temp dir");
        assert!(weights_file(root.path()).is_err(), "an empty directory");
        std::fs::write(root.path().join("birefnet.safetensors"), b"x").expect("write");
        assert_eq!(
            weights_file(root.path()).expect("found"),
            root.path().join("birefnet.safetensors")
        );
        // The hub layout's file name wins when both are present.
        std::fs::write(root.path().join("model.safetensors"), b"x").expect("write");
        assert_eq!(
            weights_file(root.path()).expect("found"),
            root.path().join("model.safetensors")
        );
        // A file is taken as given.
        let file = root.path().join("birefnet.safetensors");
        assert_eq!(weights_file(&file).expect("a file"), file);
        let missing = weights_file(&root.path().join("nope")).expect_err("missing");
        assert!(missing.to_string().contains("nope"), "{missing}");
    }
}
