//! `NemoChonk` hybrid Gated `DeltaProduct` + Sparse MQA DSA + Shortcut Latent MXFP4
//! Mixture-of-Experts language model family.
//!
//! Supports consolidated checkpoints described by `params.json` (`n_layers = 72`
//! sublayers folded via `hybrid_layer_pattern` into 40 transformer blocks:
//! 32 Gated `DeltaProduct` blocks, 8 Sparse MQA blocks with FP8 DSA indexers and
//! 528-byte FP8 KV caches, 28 pre-mixer shortcut latent MXFP4 `MoE` blocks, 4
//! dense clamped-ReLU² FFN blocks, 8 no-FFN blocks, and 3-stream wide residual
//! connections).

pub mod ckpt;
pub mod config;
pub mod model;
pub mod mtp;
pub mod ops;
pub mod vision;
pub mod weights;

pub use ckpt::{NEMOCHONK_MODEL_ID, NemoChonkCacheOpts};
pub use config::{
    BlockSpec, DsaConfig, FfnKind, GdpConfig, MixerKind, MoeConfig, MtpConfig, NemoChonkConfig,
    VisionConfig, WideResidualConfig,
};
pub use model::NemoChonkModel;
pub use vision::NemoChonkVisionTower;
pub use weights::AbliterationSidecar;

use crate::catalog::FamilyFacts;

/// Catalog entry for the `NemoChonk` family.
pub const FACTS: FamilyFacts = FamilyFacts { name: "nemochonk" };

mod stream;
pub use stream::Residency;
