//! Configuration parser and validator for NemoChonk checkpoints (`params.json`).

#![expect(
    clippy::doc_markdown,
    reason = "config parser mirrors checkpoint JSON field names"
)]

use std::path::Path;

use serde::Deserialize;
use shiso_core::{CoreError, CoreResult, HfConfig, StopTokens, TokenId};

/// Token mixer type for one folded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated DeltaProduct linear attention (`M`).
    Gdp,
    /// Multi-query attention with DSA FP8 lightning indexer (`*`).
    SparseMqa,
}

/// Feed-forward sublayer attached to a folded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    /// No FFN sublayer follows this mixer.
    None,
    /// Dense clamped squared-ReLU FFN (`-`).
    Dense,
    /// Shortcut latent MXFP4 Mixture-of-Experts with shared expert (`E`).
    Moe,
}

/// One folded transformer block produced from `hybrid_layer_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    /// Zero-based block index (`0..blocks.len()`).
    pub block_index: usize,
    /// Token mixer executed by this block.
    pub mixer: MixerKind,
    /// Sublayer index in `hybrid_layer_pattern` for the mixer (`layers.<n>.*`).
    pub mixer_sublayer: usize,
    /// Feed-forward kind following the mixer.
    pub ffn: FfnKind,
    /// Sublayer index in `hybrid_layer_pattern` for the FFN, when present.
    pub ffn_sublayer: Option<usize>,
    /// Index among GDP blocks (`0..num_gdp_blocks`) when `mixer == MixerKind::Gdp`.
    pub gdp_index: Option<usize>,
    /// Index among Sparse MQA blocks (`0..num_mqa_blocks`) when `mixer == MixerKind::SparseMqa`.
    pub mqa_index: Option<usize>,
    /// Whether this Sparse MQA block owns a DSA indexer (`sharing == "full"`).
    pub has_indexer: bool,
}

/// Gated DeltaProduct configuration (`gdp`).
#[derive(Debug, Clone, PartialEq)]
pub struct GdpConfig {
    /// Number of query/key heads (`24`).
    pub n_qk_heads: u32,
    /// Number of value heads (`24`).
    pub n_v_heads: u32,
    /// Query/key head width (`128`).
    pub qk_head_dim: u32,
    /// Value head width (`64`).
    pub v_head_dim: u32,
    /// Causal depthwise convolution width (`4`).
    pub conv_kernel_size: u32,
    /// Number of Householder updates per token (`3`).
    pub num_householder: u32,
}

/// Sparse MQA DSA indexer configuration (`dsa`).
#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    /// Maximum attended causal keys selected per token (`2048`).
    pub topk: u32,
    /// Indexer query heads (`4`).
    pub n_heads: u32,
    /// Indexer head width (`128`).
    pub head_dim: u32,
    /// Indexer LayerNorm epsilon (`1e-6`).
    pub norm_eps: f32,
    /// Whether the indexer stores FP8 E4M3 keys + FP32 scales.
    pub fp8_indexer: bool,
    /// Whether the Sparse MQA KV cache stores 528-byte FP8 rows.
    pub fp8_kv_cache: bool,
}

/// Shortcut latent MoE configuration (`moe`).
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    /// Total routed experts per MoE block (`512`).
    pub num_experts: u32,
    /// Active routed experts selected per token (`10`).
    pub num_experts_per_tok: u32,
    /// Scale multiplied onto normalized top-k router weights (`3.16`).
    pub routed_scale: f32,
    /// Per-expert hidden width (`4096`).
    pub expert_hidden_dim: u32,
    /// Shared dense experts per MoE block (`1`).
    pub num_shared_experts: u32,
    /// Latent bottleneck width around routed experts (`768`).
    pub expert_latent_dim: u32,
    /// Whether routed experts are RMS-normalized in latent space before `up_proj`.
    pub expert_latent_rms_norm: bool,
    /// Whether router + routed experts read the pre-mixer residual state.
    pub shortcut_moe_pos1: bool,
    /// Whether score-space load-balancing bias is added before top-k selection.
    pub use_load_balancing_bias: bool,
}

/// Wide residual stream configuration (`residual.wide_residual`).
#[derive(Debug, Clone, PartialEq)]
pub struct WideResidualConfig {
    /// Number of parallel residual streams (`3`).
    pub num_residuals: u32,
    /// Whether `tok_embeddings` already spans all streams (must be `false`).
    pub wide_embedding: bool,
    /// Maximum per-step forget fraction (`0.1`).
    pub max_forget: f32,
}

/// Embedded Multi-Token Prediction (MTP) drafter configuration (`mtp`).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    /// Number of sequential MTP decoder layers (`1`).
    pub n_layers: u32,
    /// Maximum speculative draft depth (`3`).
    pub depth: u32,
    /// Whether MTP layers use Shortcut Latent MoE (`true`) or dense FFN (`false`).
    pub is_moe: bool,
    /// Whether routed experts take the pre-attention shortcut residual (`true`).
    pub shortcut_moe: bool,
    /// Whether `mtp_norm_e` / `mtp_norm_h` Megatron-style input norms are applied (`true`).
    pub megatron_norm: bool,
    /// DSA indexer & KV cache config for the MTP attention layers.
    pub dsa: DsaConfig,
}

/// Native vision encoder configuration (`vision_encoder`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// Vision transformer hidden width (`2048`).
    pub hidden_size: u32,
    /// Vision FFN intermediate width (`6144`).
    pub intermediate_size: u32,
    /// Vision transformer layer count (`30`).
    pub num_hidden_layers: u32,
    /// Vision attention head count (`16`).
    pub num_attention_heads: u32,
    /// Input color channels (`3`).
    pub num_channels: u32,
    /// Maximum input image edge in pixels (`1540`).
    pub max_image_size: u32,
    /// Patch edge in pixels (`14`).
    pub patch_size: u32,
    /// Spatial merge factor per side (`2`).
    pub spatial_merge_size: u32,
    /// 2D RoPE base frequency (`10000.0`).
    pub rope_theta: f32,
    /// Whether `pre_mm_projector_norm` RMSNorm runs before patch merging (`true`).
    pub add_pre_mm_projector_layer_norm: bool,
    /// Whether vision-language adapter linear layers have bias (`false`).
    pub adapter_bias: bool,
    /// Whether vision-language adapter uses tanh-approximate GELU (`true`).
    pub projector_gelu_tanh_approximate: bool,
    /// Placeholder token ID for each merged image patch (`[IMG]`, 10).
    pub image_token_id: u32,
    /// Row-break token ID between patch rows (`[IMG_BREAK]`, 12).
    pub image_break_token_id: u32,
    /// End-of-image token ID after the final patch row (`[IMG_END]`, 13).
    pub image_end_token_id: u32,
}

/// Validated NemoChonk checkpoint configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkConfig {
    /// Residual / hidden width (`3072`).
    pub dim: u32,
    /// Raw sublayer count (`72`).
    pub n_sublayers: u32,
    /// Dense FFN inner width (`12288`).
    pub hidden_dim: u32,
    /// Sparse MQA query head count (`16`).
    pub n_heads: u32,
    /// Sparse MQA key/value head count (`1`).
    pub n_kv_heads: u32,
    /// Sparse MQA head width (`256`).
    pub head_dim: u32,
    /// Trunk RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// Vocabulary size (`262144`).
    pub vocab_size: u32,
    /// Whether `output.weight` shares `tok_embeddings.weight`.
    pub tied_embeddings: bool,
    /// Maximum context length declared by the checkpoint (`1048576`).
    pub max_position_embeddings: u32,
    /// Tanh clamp scale for clamped squared-ReLU (`16.0`).
    pub clamped_relu2_scale: f32,
    /// Whether LM head logits are materialized in FP32.
    pub unemb_logits_in_fp32: bool,
    /// Folded transformer blocks (`40`).
    pub blocks: Vec<BlockSpec>,
    /// Number of GDP blocks (`32`).
    pub num_gdp_blocks: usize,
    /// Number of Sparse MQA blocks (`8`).
    pub num_mqa_blocks: usize,
    /// Gated DeltaProduct configuration.
    pub gdp: GdpConfig,
    /// DSA indexer configuration (present whenever `num_mqa_blocks > 0`).
    pub dsa: Option<DsaConfig>,
    /// Latent shortcut MoE configuration (present whenever any block has `FfnKind::Moe`).
    pub moe: Option<MoeConfig>,
    /// Wide residual configuration.
    pub wide_residual: WideResidualConfig,
    /// Embedded MTP drafter configuration, when present in `params.json`.
    pub mtp: Option<MtpConfig>,
    /// Native vision encoder configuration, when present in `params.json`.
    pub vision: Option<VisionConfig>,
    /// Stop token set (`</s>` = 2 in Tekken v15).
    pub stop_tokens: StopTokens,
}

// ---- raw serde structs -----------------------------------------------------

#[derive(Debug, Deserialize)]
struct RawParams {
    dim: u32,
    n_layers: u32,
    head_dim: u32,
    hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    norm_eps: f32,
    vocab_size: u32,
    #[serde(default)]
    tied_embeddings: bool,
    max_position_embeddings: u32,
    #[serde(default)]
    nope: Option<String>,
    #[serde(default)]
    ffn_type: Option<String>,
    #[serde(default = "default_clamp_scale")]
    squared_relu_tanh_clamp_scale: f32,
    #[serde(default = "default_true")]
    unemb_logits_in_fp32: bool,
    hybrid_layer_pattern: String,
    gdp: RawGdp,
    dsa: Option<RawDsa>,
    moe: Option<RawMoe>,
    residual: RawResidual,
    #[serde(default)]
    mtp: Option<RawMtp>,
    #[serde(default)]
    vision_encoder: Option<RawVisionEncoder>,
    #[serde(default)]
    eos_token_id: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct RawMtp {
    n_layers: u32,
    depth: u32,
    #[serde(default)]
    target_activation_layers: Option<String>,
    #[serde(default = "default_mtp_norm")]
    norm_strategy: String,
    #[serde(default)]
    is_moe: bool,
    #[serde(default)]
    nope: Option<String>,
    #[serde(default)]
    shortcut_moe: bool,
    dsa: Option<RawDsa>,
}

fn default_mtp_norm() -> String {
    "megatron".to_owned()
}

#[derive(Debug, Deserialize)]
struct RawVisionEncoder {
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    #[serde(default = "default_channels")]
    num_channels: u32,
    #[serde(default)]
    image_size: Option<u32>,
    #[serde(default)]
    max_image_size: Option<u32>,
    patch_size: u32,
    #[serde(default = "default_spatial_merge")]
    spatial_merge_size: u32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    mm_projector_id: Option<String>,
    #[serde(default)]
    add_pre_mm_projector_layer_norm: bool,
    #[serde(default)]
    adapter_bias: bool,
    #[serde(default)]
    projector_gelu_tanh_approximate: bool,
    #[serde(default = "default_img_tok")]
    image_token_id: u32,
    #[serde(default = "default_img_brk")]
    image_break_token_id: u32,
    #[serde(default = "default_img_end")]
    image_end_token_id: u32,
}

const fn default_channels() -> u32 {
    3
}

const fn default_spatial_merge() -> u32 {
    2
}

const fn default_rope_theta() -> f32 {
    10_000.0
}

const fn default_img_tok() -> u32 {
    10
}

const fn default_img_brk() -> u32 {
    12
}

const fn default_img_end() -> u32 {
    13
}

const fn default_clamp_scale() -> f32 {
    16.0
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct RawGdp {
    n_qk_heads: u32,
    n_v_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    conv_kernel_size: u32,
    output_gate: String,
    decay: RawGdpDecay,
    num_householder: u32,
}

#[derive(Debug, Deserialize)]
struct RawGdpDecay {
    activation: String,
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDsa {
    topk: u32,
    n_heads: u32,
    head_dim: u32,
    #[serde(default)]
    rope_head_dim: u32,
    #[serde(default)]
    ssmax_scaling: bool,
    #[serde(default = "default_idx_eps")]
    norm_eps: f32,
    #[serde(default)]
    sharing: Option<String>,
    #[serde(default = "default_true")]
    fp8_indexer: bool,
    #[serde(default = "default_true")]
    fp8_kv_cache: bool,
}

const fn default_idx_eps() -> f32 {
    1e-6
}

#[derive(Debug, Deserialize)]
struct RawMoe {
    num_experts: u32,
    num_experts_per_tok: u32,
    routed_scale: f32,
    expert_hidden_dim: u32,
    num_shared_experts: u32,
    expert_latent_dim: u32,
    #[serde(default)]
    expert_latent_rms_norm: bool,
    #[serde(default)]
    shortcut_moe_pos1: bool,
    experts_fake_quant: String,
    renorm_strategy: String,
    #[serde(default)]
    use_load_balancing_bias: bool,
    router_bias_space: String,
}

#[derive(Debug, Deserialize)]
struct RawResidual {
    #[serde(default)]
    residual_discount: Option<serde_json::Value>,
    wide_residual: Option<RawWideResidual>,
}

#[derive(Debug, Deserialize)]
struct RawWideResidual {
    num_residuals: u32,
    #[serde(default)]
    wide_embedding: bool,
    retention: RawRetention,
}

#[derive(Debug, Deserialize)]
struct RawRetention {
    max_forget: f32,
}

impl NemoChonkConfig {
    /// Returns `true` when `config` describes a NemoChonk / `mistral_large5`
    /// checkpoint (`params.json` or `config.json`).
    #[must_use]
    pub fn describes(config: &HfConfig) -> bool {
        if config.model_type() == "mistral_large5" {
            return true;
        }
        config.section("hybrid_layer_pattern").is_ok()
            && config.section("gdp").is_ok()
            && config.section("residual").is_ok()
    }

    /// Reads and validates `params.json` (or `config.json`) from a checkpoint directory.
    ///
    /// # Errors
    ///
    /// [`CoreError::Io`], [`CoreError::Json`], or [`CoreError::InvalidValue`]
    /// if the file is missing, malformed, or declares an unsupported variant.
    pub fn from_dir(dir: &Path) -> CoreResult<Self> {
        let params = dir.join("params.json");
        let path = if params.is_file() {
            params
        } else {
            dir.join("config.json")
        };
        let text = std::fs::read_to_string(&path)?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a NemoChonk `params.json` document from a string.
    ///
    /// # Errors
    ///
    /// [`CoreError::Json`] or [`CoreError::InvalidValue`] if the document
    /// fails schema validation or violates kernel invariants.
    pub fn from_json_str(text: &str) -> CoreResult<Self> {
        let raw: RawParams = serde_json::from_str(text)?;
        Self::from_raw(raw)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates all trunk, MTP, and vision params.json sections in one pass"
    )]
    fn from_raw(raw: RawParams) -> CoreResult<Self> {
        if raw.dim == 0 || !raw.dim.is_multiple_of(32) {
            return Err(CoreError::InvalidValue {
                key: "dim",
                value: format!("{} must be a positive multiple of 32", raw.dim),
            });
        }
        if raw.hybrid_layer_pattern.len() != raw.n_layers as usize {
            return Err(CoreError::InvalidValue {
                key: "hybrid_layer_pattern",
                value: format!(
                    "length {} does not match n_layers {}",
                    raw.hybrid_layer_pattern.len(),
                    raw.n_layers
                ),
            });
        }
        if raw.nope.as_deref() != Some("nope") {
            return Err(CoreError::InvalidValue {
                key: "nope",
                value: format!(
                    "{:?} is unsupported (expected \"nope\")",
                    raw.nope.as_deref()
                ),
            });
        }
        if raw.ffn_type.as_deref() != Some("squared_relu") {
            return Err(CoreError::InvalidValue {
                key: "ffn_type",
                value: format!(
                    "{:?} is unsupported (expected \"squared_relu\")",
                    raw.ffn_type.as_deref()
                ),
            });
        }
        if !(raw.squared_relu_tanh_clamp_scale.is_finite()
            && raw.squared_relu_tanh_clamp_scale > 0.0)
        {
            return Err(CoreError::InvalidValue {
                key: "squared_relu_tanh_clamp_scale",
                value: raw.squared_relu_tanh_clamp_scale.to_string(),
            });
        }

        // Validate wide residual.
        if raw.residual.residual_discount.is_some() {
            return Err(CoreError::InvalidValue {
                key: "residual.residual_discount",
                value: "non-null residual_discount is unsupported".to_owned(),
            });
        }
        let wr = raw
            .residual
            .wide_residual
            .ok_or_else(|| CoreError::ConfigMissing {
                key: "residual.wide_residual".to_owned(),
            })?;
        if wr.num_residuals == 0 || wr.num_residuals > 8 {
            return Err(CoreError::InvalidValue {
                key: "residual.wide_residual.num_residuals",
                value: format!("{} must be in 1..=8", wr.num_residuals),
            });
        }
        if wr.wide_embedding {
            return Err(CoreError::InvalidValue {
                key: "residual.wide_residual.wide_embedding",
                value: "true is unsupported".to_owned(),
            });
        }

        // Validate GDP.
        let gdp_raw = &raw.gdp;
        if gdp_raw.n_qk_heads == 0 || gdp_raw.n_qk_heads != gdp_raw.n_v_heads {
            return Err(CoreError::InvalidValue {
                key: "gdp.n_qk_heads",
                value: format!(
                    "n_qk_heads={} must equal n_v_heads={} and be > 0",
                    gdp_raw.n_qk_heads, gdp_raw.n_v_heads
                ),
            });
        }
        if gdp_raw.qk_head_dim == 0 || gdp_raw.qk_head_dim > 256 {
            return Err(CoreError::InvalidValue {
                key: "gdp.qk_head_dim",
                value: format!("{} must be in 1..=256", gdp_raw.qk_head_dim),
            });
        }
        if gdp_raw.v_head_dim == 0 {
            return Err(CoreError::InvalidValue {
                key: "gdp.v_head_dim",
                value: "0".to_owned(),
            });
        }
        if gdp_raw.conv_kernel_size < 2 || gdp_raw.conv_kernel_size > 8 {
            return Err(CoreError::InvalidValue {
                key: "gdp.conv_kernel_size",
                value: format!("{} must be in 2..=8", gdp_raw.conv_kernel_size),
            });
        }
        if gdp_raw.num_householder == 0 || gdp_raw.num_householder > 8 {
            return Err(CoreError::InvalidValue {
                key: "gdp.num_householder",
                value: format!("{} must be in 1..=8", gdp_raw.num_householder),
            });
        }
        if gdp_raw.output_gate != "mamba2" {
            return Err(CoreError::InvalidValue {
                key: "gdp.output_gate",
                value: format!("{} (expected \"mamba2\")", gdp_raw.output_gate),
            });
        }
        if gdp_raw.decay.activation != "softplus" || gdp_raw.decay.lower_bound.is_some() {
            return Err(CoreError::InvalidValue {
                key: "gdp.decay",
                value: format!(
                    "activation={}, lower_bound={:?} unsupported",
                    gdp_raw.decay.activation, gdp_raw.decay.lower_bound
                ),
            });
        }

        // Parse DSA sharing mask per sublayer (when present).
        let dsa_sharing: Option<Vec<&str>> = raw
            .dsa
            .as_ref()
            .and_then(|d| d.sharing.as_deref())
            .map(|s| s.split(',').map(str::trim).collect());
        if let Some(ref tags) = dsa_sharing
            && tags.len() != raw.n_layers as usize
        {
            return Err(CoreError::InvalidValue {
                key: "dsa.sharing",
                value: format!("{} entries for {} sublayers", tags.len(), raw.n_layers),
            });
        }

        // Fold hybrid_layer_pattern into transformer blocks.
        let mut blocks: Vec<BlockSpec> = Vec::new();
        let mut num_gdp_blocks = 0usize;
        let mut num_mqa_blocks = 0usize;
        let mut has_moe = false;

        for (sub_idx, ch) in raw.hybrid_layer_pattern.chars().enumerate() {
            match ch {
                'M' => {
                    let block_index = blocks.len();
                    blocks.push(BlockSpec {
                        block_index,
                        mixer: MixerKind::Gdp,
                        mixer_sublayer: sub_idx,
                        ffn: FfnKind::None,
                        ffn_sublayer: None,
                        gdp_index: Some(num_gdp_blocks),
                        mqa_index: None,
                        has_indexer: false,
                    });
                    num_gdp_blocks += 1;
                }
                '*' => {
                    let has_indexer = match &dsa_sharing {
                        Some(tags) => match tags[sub_idx] {
                            "full" => true,
                            other => {
                                return Err(CoreError::InvalidValue {
                                    key: "dsa.sharing",
                                    value: format!(
                                        "sublayer {sub_idx} has unsupported sharing mode {other:?} (expected \"full\")"
                                    ),
                                });
                            }
                        },
                        None => raw.dsa.is_some(),
                    };
                    let block_index = blocks.len();
                    blocks.push(BlockSpec {
                        block_index,
                        mixer: MixerKind::SparseMqa,
                        mixer_sublayer: sub_idx,
                        ffn: FfnKind::None,
                        ffn_sublayer: None,
                        gdp_index: None,
                        mqa_index: Some(num_mqa_blocks),
                        has_indexer,
                    });
                    num_mqa_blocks += 1;
                }
                '-' | 'E' => {
                    let Some(last) = blocks.last_mut() else {
                        return Err(CoreError::InvalidValue {
                            key: "hybrid_layer_pattern",
                            value: format!(
                                "FFN sublayer '{ch}' at {sub_idx} has no preceding mixer"
                            ),
                        });
                    };
                    if last.ffn != FfnKind::None {
                        return Err(CoreError::InvalidValue {
                            key: "hybrid_layer_pattern",
                            value: format!("duplicate FFN sublayer '{ch}' at {sub_idx}"),
                        });
                    }
                    last.ffn = if ch == '-' {
                        FfnKind::Dense
                    } else {
                        has_moe = true;
                        FfnKind::Moe
                    };
                    last.ffn_sublayer = Some(sub_idx);
                }
                other => {
                    return Err(CoreError::InvalidValue {
                        key: "hybrid_layer_pattern",
                        value: format!("unknown sublayer symbol '{other}' at {sub_idx}"),
                    });
                }
            }
        }

        // Validate Sparse MQA + DSA.
        let dsa = if num_mqa_blocks > 0 {
            if raw.n_kv_heads != 1 || raw.head_dim != 256 {
                return Err(CoreError::InvalidValue {
                    key: "head_dim",
                    value: format!(
                        "Sparse MQA requires n_kv_heads=1 and head_dim=256, got n_kv_heads={}, head_dim={}",
                        raw.n_kv_heads, raw.head_dim
                    ),
                });
            }
            let d = raw.dsa.ok_or_else(|| CoreError::ConfigMissing {
                key: "dsa".to_owned(),
            })?;
            if d.head_dim != 128 || d.n_heads == 0 || d.n_heads > 16 || d.topk == 0 {
                return Err(CoreError::InvalidValue {
                    key: "dsa",
                    value: format!(
                        "unsupported indexer geometry head_dim={}, n_heads={}, topk={}",
                        d.head_dim, d.n_heads, d.topk
                    ),
                });
            }
            if d.rope_head_dim != 0 || d.ssmax_scaling || !d.fp8_indexer || !d.fp8_kv_cache {
                return Err(CoreError::InvalidValue {
                    key: "dsa",
                    value: format!(
                        "unsupported DSA flags rope_head_dim={}, ssmax={}, fp8_indexer={}, fp8_kv_cache={}",
                        d.rope_head_dim, d.ssmax_scaling, d.fp8_indexer, d.fp8_kv_cache
                    ),
                });
            }
            Some(DsaConfig {
                topk: d.topk,
                n_heads: d.n_heads,
                head_dim: d.head_dim,
                norm_eps: d.norm_eps,
                fp8_indexer: d.fp8_indexer,
                fp8_kv_cache: d.fp8_kv_cache,
            })
        } else {
            None
        };

        // Validate MoE.
        let moe = if has_moe {
            let m = raw.moe.ok_or_else(|| CoreError::ConfigMissing {
                key: "moe".to_owned(),
            })?;
            if m.num_experts == 0 || m.num_experts > 1024 {
                return Err(CoreError::InvalidValue {
                    key: "moe.num_experts",
                    value: format!("{} must be in 1..=1024", m.num_experts),
                });
            }
            if m.num_experts_per_tok == 0
                || m.num_experts_per_tok > 32
                || m.num_experts_per_tok > m.num_experts
            {
                return Err(CoreError::InvalidValue {
                    key: "moe.num_experts_per_tok",
                    value: format!(
                        "{} invalid for {} experts",
                        m.num_experts_per_tok, m.num_experts
                    ),
                });
            }
            if m.expert_latent_dim == 0
                || !m.expert_latent_dim.is_multiple_of(32)
                || m.expert_hidden_dim == 0
                || !m.expert_hidden_dim.is_multiple_of(32)
            {
                return Err(CoreError::InvalidValue {
                    key: "moe",
                    value: format!(
                        "latent={} and hidden={} must be positive multiples of 32",
                        m.expert_latent_dim, m.expert_hidden_dim
                    ),
                });
            }
            if !m.expert_latent_rms_norm
                || !m.shortcut_moe_pos1
                || !m.use_load_balancing_bias
                || m.num_shared_experts != 1
                || m.experts_fake_quant != "mxfp4"
                || m.renorm_strategy != "NORMALIZED_SIGMOID"
                || m.router_bias_space != "score"
            {
                return Err(CoreError::InvalidValue {
                    key: "moe",
                    value: format!(
                        "unsupported MoE options quant={}, renorm={}, bias_space={}, shared={}, shortcut={}, latent_norm={}",
                        m.experts_fake_quant,
                        m.renorm_strategy,
                        m.router_bias_space,
                        m.num_shared_experts,
                        m.shortcut_moe_pos1,
                        m.expert_latent_rms_norm
                    ),
                });
            }
            Some(MoeConfig {
                num_experts: m.num_experts,
                num_experts_per_tok: m.num_experts_per_tok,
                routed_scale: m.routed_scale,
                expert_hidden_dim: m.expert_hidden_dim,
                num_shared_experts: m.num_shared_experts,
                expert_latent_dim: m.expert_latent_dim,
                expert_latent_rms_norm: m.expert_latent_rms_norm,
                shortcut_moe_pos1: m.shortcut_moe_pos1,
                use_load_balancing_bias: m.use_load_balancing_bias,
            })
        } else {
            None
        };

        let mtp = if let Some(m) = raw.mtp {
            if m.n_layers == 0 || m.depth == 0 {
                return Err(CoreError::InvalidValue {
                    key: "mtp",
                    value: format!("n_layers={} and depth={} must be > 0", m.n_layers, m.depth),
                });
            }
            if m.target_activation_layers
                .as_deref()
                .is_some_and(|s| s.trim() != "-1")
            {
                return Err(CoreError::InvalidValue {
                    key: "mtp.target_activation_layers",
                    value: format!(
                        "{:?} is unsupported (expected \"-1\")",
                        m.target_activation_layers
                    ),
                });
            }
            if m.nope.as_deref().is_some_and(|s| s != "nope") {
                return Err(CoreError::InvalidValue {
                    key: "mtp.nope",
                    value: format!("{:?} is unsupported (expected \"nope\")", m.nope),
                });
            }
            let megatron_norm = match m.norm_strategy.as_str() {
                "megatron" => true,
                "eagle" => false,
                other => {
                    return Err(CoreError::InvalidValue {
                        key: "mtp.norm_strategy",
                        value: format!("{other:?} is unsupported"),
                    });
                }
            };
            let d = m.dsa.ok_or_else(|| CoreError::ConfigMissing {
                key: "mtp.dsa".to_owned(),
            })?;
            if d.head_dim != 128 || d.n_heads == 0 || d.n_heads > 16 || d.topk == 0 {
                return Err(CoreError::InvalidValue {
                    key: "mtp.dsa",
                    value: format!(
                        "unsupported indexer geometry head_dim={}, n_heads={}, topk={}",
                        d.head_dim, d.n_heads, d.topk
                    ),
                });
            }
            if d.rope_head_dim != 0 || d.ssmax_scaling || !d.fp8_indexer {
                return Err(CoreError::InvalidValue {
                    key: "mtp.dsa",
                    value: format!(
                        "unsupported MTP DSA flags rope_head_dim={}, ssmax={}, fp8_indexer={}",
                        d.rope_head_dim, d.ssmax_scaling, d.fp8_indexer
                    ),
                });
            }
            Some(MtpConfig {
                n_layers: m.n_layers,
                depth: m.depth,
                is_moe: m.is_moe,
                shortcut_moe: m.shortcut_moe,
                megatron_norm,
                dsa: DsaConfig {
                    topk: d.topk,
                    n_heads: d.n_heads,
                    head_dim: d.head_dim,
                    norm_eps: d.norm_eps,
                    fp8_indexer: d.fp8_indexer,
                    fp8_kv_cache: d.fp8_kv_cache,
                },
            })
        } else {
            None
        };

        let vision = if let Some(v) = raw.vision_encoder {
            if v.hidden_size == 0
                || v.num_attention_heads == 0
                || !v.hidden_size.is_multiple_of(v.num_attention_heads)
            {
                return Err(CoreError::InvalidValue {
                    key: "vision_encoder",
                    value: format!(
                        "hidden_size={} not divisible by num_attention_heads={}",
                        v.hidden_size, v.num_attention_heads
                    ),
                });
            }
            let head_dim = v.hidden_size / v.num_attention_heads;
            if head_dim > 128 || !head_dim.is_multiple_of(4) {
                return Err(CoreError::InvalidValue {
                    key: "vision_encoder.head_dim",
                    value: format!("{head_dim} must be a multiple of 4 and <= 128"),
                });
            }
            if v.num_channels != 3 || v.patch_size == 0 || v.spatial_merge_size == 0 {
                return Err(CoreError::InvalidValue {
                    key: "vision_encoder",
                    value: format!(
                        "invalid channels={}, patch_size={}, spatial_merge_size={}",
                        v.num_channels, v.patch_size, v.spatial_merge_size
                    ),
                });
            }
            if v.adapter_bias {
                return Err(CoreError::InvalidValue {
                    key: "vision_encoder.adapter_bias",
                    value: "true is unsupported".to_owned(),
                });
            }
            if v.mm_projector_id
                .as_deref()
                .is_some_and(|id| id != "patch_merge")
            {
                return Err(CoreError::InvalidValue {
                    key: "vision_encoder.mm_projector_id",
                    value: format!("{:?} is unsupported", v.mm_projector_id),
                });
            }
            let max_image_size = v.max_image_size.or(v.image_size).unwrap_or(1540);
            Some(VisionConfig {
                hidden_size: v.hidden_size,
                intermediate_size: v.intermediate_size,
                num_hidden_layers: v.num_hidden_layers,
                num_attention_heads: v.num_attention_heads,
                num_channels: v.num_channels,
                max_image_size,
                patch_size: v.patch_size,
                spatial_merge_size: v.spatial_merge_size,
                rope_theta: v.rope_theta,
                add_pre_mm_projector_layer_norm: v.add_pre_mm_projector_layer_norm,
                adapter_bias: v.adapter_bias,
                projector_gelu_tanh_approximate: v.projector_gelu_tanh_approximate,
                image_token_id: v.image_token_id,
                image_break_token_id: v.image_break_token_id,
                image_end_token_id: v.image_end_token_id,
            })
        } else {
            None
        };

        let eos = TokenId::new(raw.eos_token_id.unwrap_or(2));
        Ok(Self {
            dim: raw.dim,
            n_sublayers: raw.n_layers,
            hidden_dim: raw.hidden_dim,
            n_heads: raw.n_heads,
            n_kv_heads: raw.n_kv_heads,
            head_dim: raw.head_dim,
            norm_eps: raw.norm_eps,
            vocab_size: raw.vocab_size,
            tied_embeddings: raw.tied_embeddings,
            max_position_embeddings: raw.max_position_embeddings,
            clamped_relu2_scale: raw.squared_relu_tanh_clamp_scale,
            unemb_logits_in_fp32: raw.unemb_logits_in_fp32,
            blocks,
            num_gdp_blocks,
            num_mqa_blocks,
            gdp: GdpConfig {
                n_qk_heads: gdp_raw.n_qk_heads,
                n_v_heads: gdp_raw.n_v_heads,
                qk_head_dim: gdp_raw.qk_head_dim,
                v_head_dim: gdp_raw.v_head_dim,
                conv_kernel_size: gdp_raw.conv_kernel_size,
                num_householder: gdp_raw.num_householder,
            },
            dsa,
            moe,
            wide_residual: WideResidualConfig {
                num_residuals: wr.num_residuals,
                wide_embedding: wr.wide_embedding,
                max_forget: wr.retention.max_forget,
            },
            mtp,
            vision,
            stop_tokens: StopTokens::one(eos),
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::nemochonk) const MINIMAL_PARAMS: &str = r#"{
        "dim": 64,
        "n_layers": 5,
        "head_dim": 256,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "tied_embeddings": false,
        "max_position_embeddings": 4096,
        "nope": "nope",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "hybrid_layer_pattern": "M-M*E",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 3
        },
        "dsa": {
            "topk": 16,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "ssmax_scaling": false,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off",
            "fp8_indexer": true,
            "fp8_kv_cache": true
        },
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": false,
                "retention": { "max_forget": 0.1 }
            }
        }
    }"#;

    #[test]
    fn parses_synthetic_pattern_and_describes_document() {
        let hf = HfConfig::from_json_str(MINIMAL_PARAMS).expect("hf parse");
        assert!(NemoChonkConfig::describes(&hf));
        let cfg = NemoChonkConfig::from_json_str(MINIMAL_PARAMS).expect("parse");
        assert_eq!(cfg.blocks.len(), 3);
        assert_eq!(cfg.num_gdp_blocks, 2);
        assert_eq!(cfg.num_mqa_blocks, 1);
        assert_eq!(cfg.blocks[0].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[0].ffn, FfnKind::Dense);
        assert_eq!(cfg.blocks[0].ffn_sublayer, Some(1));
        assert_eq!(cfg.blocks[1].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[1].ffn, FfnKind::None);
        assert_eq!(cfg.blocks[2].mixer, MixerKind::SparseMqa);
        assert_eq!(cfg.blocks[2].mixer_sublayer, 3);
        assert_eq!(cfg.blocks[2].ffn, FfnKind::Moe);
        assert_eq!(cfg.blocks[2].ffn_sublayer, Some(4));
        assert!(cfg.blocks[2].has_indexer);
    }

    #[test]
    #[ignore = "requires SHISO_TEST_MODEL_NEMOCHONK pointing at a local checkpoint"]
    #[expect(
        clippy::print_stderr,
        reason = "checkpoint test reports skip reason on stderr per AGENTS.md"
    )]
    fn real_checkpoint_params_parses_into_40_blocks() {
        let Ok(dir) = std::env::var("SHISO_TEST_MODEL_NEMOCHONK") else {
            eprintln!(
                "skipping real_checkpoint_params_parses_into_40_blocks: SHISO_TEST_MODEL_NEMOCHONK unset"
            );
            return;
        };
        let path = Path::new(&dir);
        if !path.join("params.json").is_file() {
            eprintln!(
                "skipping real_checkpoint_params_parses_into_40_blocks: params.json missing in {dir}"
            );
            return;
        }
        let cfg = NemoChonkConfig::from_dir(path).expect("real params.json");
        assert_eq!(cfg.dim, 3072);
        assert_eq!(cfg.n_sublayers, 72);
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.num_gdp_blocks, 32);
        assert_eq!(cfg.num_mqa_blocks, 8);
        let dense = cfg
            .blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::Dense)
            .count();
        let moe = cfg.blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count();
        let none = cfg.blocks.iter().filter(|b| b.ffn == FfnKind::None).count();
        assert_eq!((dense, moe, none), (4, 28, 8));
        assert_eq!(cfg.vocab_size, 262_144);
        let mtp = cfg.mtp.as_ref().expect("real params.json has mtp");
        assert_eq!((mtp.n_layers, mtp.depth), (1, 3));
        assert!(mtp.is_moe && mtp.shortcut_moe && mtp.megatron_norm);
        assert!(!mtp.dsa.fp8_kv_cache);
        assert_eq!(mtp.dsa.topk, 2048);
        let vis = cfg
            .vision
            .as_ref()
            .expect("real params.json has vision_encoder");
        assert_eq!(
            (
                vis.hidden_size,
                vis.num_hidden_layers,
                vis.patch_size,
                vis.spatial_merge_size,
                vis.max_image_size
            ),
            (2048, 30, 14, 2, 1540)
        );
        assert!(vis.add_pre_mm_projector_layer_norm && vis.projector_gelu_tanh_approximate);
    }
}
