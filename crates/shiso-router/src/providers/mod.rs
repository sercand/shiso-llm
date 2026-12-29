//! Typed upstream provider drivers, configuration, and error classification.
//!
//! Each backend in the catalog declares a
//! [`ProviderType`](crate::providers::ProviderType) (defaulting to
//! [`ProviderType::Generic`](crate::providers::ProviderType::Generic)) and an
//! optional typed [`ProviderConfig`](crate::providers::ProviderConfig). The
//! corresponding [`ProviderDriver`](crate::providers::ProviderDriver) owns
//! provider-specific outbound authentication headers, request body decoration,
//! error classification, and optional budget polling.

pub mod anthropic;
pub mod fal;
pub mod generic;
pub mod mistral;
pub mod mistral_login;
pub mod openai;
pub mod opencode_go;
pub mod openrouter;
pub mod runtime;
pub mod runware;

pub use runtime::{
    AuthStatus, BackendRuntimeView, Eligibility, LoginState, LoginStatusView, ProviderRuntime,
    next_reset_ms, poll_backend_budget, spawn_budget_poller,
};

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;
use uuid::Uuid;

use crate::catalog::BackendKind;

/// Minimum allowed background budget polling interval in seconds.
pub const MIN_BUDGET_POLL_INTERVAL_SECS: u64 = 10;

/// Upper bound on parsed `Retry-After` durations (24 hours) so a malicious or
/// malformed upstream header cannot overflow `Instant` or `SystemTime` addition.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(86_400);

/// Domain separation tag for deterministic session UUID derivation.
const SESSION_UUID_DOMAIN: &[u8] = b"shiso-router:session-uuid:v1:";

/// Supported upstream provider types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderType {
    /// OpenRouter multi-provider gateway.
    Openrouter,
    /// Mistral AI (API key or Mistral Vibe OAuth login).
    Mistral,
    /// OpenCode Go coding subscription.
    #[serde(rename = "opencode-go")]
    OpencodeGo,
    /// fal.ai media generation endpoints.
    Fal,
    /// Runware image inference task API.
    Runware,
    /// Anthropic Messages API.
    Anthropic,
    /// OpenAI API.
    Openai,
    /// Generic OpenAI- or Anthropic-compatible endpoint.
    #[default]
    Generic,
}

impl ProviderType {
    /// Returns the canonical lowercase identifier for this provider type.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Openrouter => "openrouter",
            Self::Mistral => "mistral",
            Self::OpencodeGo => "opencode-go",
            Self::Fal => "fal",
            Self::Runware => "runware",
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
            Self::Generic => "generic",
        }
    }

    /// Parses a provider type from its canonical lowercase identifier.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "openrouter" => Some(Self::Openrouter),
            "mistral" => Some(Self::Mistral),
            "opencode-go" => Some(Self::OpencodeGo),
            "fal" => Some(Self::Fal),
            "runware" => Some(Self::Runware),
            "anthropic" => Some(Self::Anthropic),
            "openai" => Some(Self::Openai),
            "generic" => Some(Self::Generic),
            _ => None,
        }
    }

    /// Returns all supported provider types in display order.
    pub fn all() -> &'static [Self] {
        &[
            Self::Openrouter,
            Self::Mistral,
            Self::OpencodeGo,
            Self::Fal,
            Self::Runware,
            Self::Anthropic,
            Self::Openai,
            Self::Generic,
        ]
    }

    /// Returns the static driver implementation for this provider type.
    pub fn driver(self) -> &'static dyn ProviderDriver {
        match self {
            Self::Openrouter => &openrouter::OpenRouterDriver,
            Self::Mistral => &mistral::MistralDriver,
            Self::OpencodeGo => &opencode_go::OpencodeGoDriver,
            Self::Fal => &fal::FalDriver,
            Self::Runware => &runware::RunwareDriver,
            Self::Anthropic => &anthropic::AnthropicDriver,
            Self::Openai => &openai::OpenAiDriver,
            Self::Generic => &generic::GenericDriver,
        }
    }
}

impl fmt::Display for ProviderType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Authentication mode for Mistral backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MistralAuthMode {
    /// Standard Mistral API key (`Authorization: Bearer <key>`).
    #[default]
    ApiKey,
    /// Mistral Vibe OAuth login with Vibe client metadata and user-agent.
    VibeLogin,
}

/// Provider-specific configuration for Mistral backends.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MistralConfig {
    /// Authentication mode (`api_key` or `vibe_login`).
    #[serde(default)]
    pub auth_mode: MistralAuthMode,
    /// Override for `metadata.call_source` when `auth_mode` is `vibe_login`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_source: Option<String>,
    /// Override for the outbound `User-Agent` header when `auth_mode` is `vibe_login`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_agent: Option<String>,
    /// Additional key-value pairs merged into `metadata` on Vibe requests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_metadata: BTreeMap<String, serde_json::Value>,
    /// Interval in seconds between background budget polls (minimum 10s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_poll_interval_secs: Option<u64>,
}

/// Provider-specific configuration for OpenRouter backends.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenRouterConfig {
    /// Interval in seconds between background budget polls (minimum 10s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_poll_interval_secs: Option<u64>,
}

/// Provider-specific configuration for OpenCode Go backends.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpencodeGoConfig {
    /// Keep routing here once a usage limit is reached.
    ///
    /// Only useful with the account's own "Use balance" setting on: requests
    /// past the limit are then paid from its pay-as-you-go balance. Off by
    /// default, so that reaching a limit fails over instead of spending.
    #[serde(default)]
    pub use_balance: bool,
    /// Interval in seconds between background usage polls (minimum 10s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_poll_interval_secs: Option<u64>,
}

/// Typed provider configuration discriminated by [`ProviderType`].
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ProviderConfig {
    /// Generic backend with no provider-specific settings.
    #[default]
    Generic,
    /// OpenRouter backend configuration.
    Openrouter(OpenRouterConfig),
    /// Mistral backend configuration.
    Mistral(MistralConfig),
    /// OpenCode Go backend configuration.
    OpencodeGo(OpencodeGoConfig),
    /// fal.ai backend with no extra provider settings.
    Fal,
    /// Runware backend with no extra provider settings.
    Runware,
    /// Anthropic backend with no extra provider settings.
    Anthropic,
    /// OpenAI backend with no extra provider settings.
    Openai,
}

impl ProviderConfig {
    /// Returns the default configuration for the given [`ProviderType`].
    pub fn default_for(provider_type: ProviderType) -> Self {
        match provider_type {
            ProviderType::Generic => Self::Generic,
            ProviderType::Openrouter => Self::Openrouter(OpenRouterConfig::default()),
            ProviderType::Mistral => Self::Mistral(MistralConfig::default()),
            ProviderType::OpencodeGo => Self::OpencodeGo(OpencodeGoConfig::default()),
            ProviderType::Fal => Self::Fal,
            ProviderType::Runware => Self::Runware,
            ProviderType::Anthropic => Self::Anthropic,
            ProviderType::Openai => Self::Openai,
        }
    }

    /// Parses and validates a JSON configuration object for `provider_type`.
    ///
    /// # Errors
    ///
    /// Returns an error message if the JSON contains unknown fields, invalid
    /// types, or out-of-range values (such as `budget_poll_interval_secs < 10`).
    pub fn from_json(
        provider_type: ProviderType,
        value: &serde_json::Value,
    ) -> Result<Self, String> {
        let normalized = match value {
            serde_json::Value::Null => serde_json::json!({}),
            serde_json::Value::Object(_) => value.clone(),
            _ => return Err("provider_config must be a JSON object".to_string()),
        };

        match provider_type {
            ProviderType::Generic => {
                ensure_empty_object(&normalized)?;
                Ok(Self::Generic)
            }
            ProviderType::Fal => {
                ensure_empty_object(&normalized)?;
                Ok(Self::Fal)
            }
            ProviderType::Runware => {
                ensure_empty_object(&normalized)?;
                Ok(Self::Runware)
            }
            ProviderType::Anthropic => {
                ensure_empty_object(&normalized)?;
                Ok(Self::Anthropic)
            }
            ProviderType::Openai => {
                ensure_empty_object(&normalized)?;
                Ok(Self::Openai)
            }
            ProviderType::Openrouter => {
                let cfg: OpenRouterConfig = serde_json::from_value(normalized)
                    .map_err(|e| format!("invalid openrouter provider_config: {e}"))?;
                validate_poll_interval(cfg.budget_poll_interval_secs)?;
                Ok(Self::Openrouter(cfg))
            }
            ProviderType::OpencodeGo => {
                let cfg: OpencodeGoConfig = serde_json::from_value(normalized)
                    .map_err(|e| format!("invalid opencode-go provider_config: {e}"))?;
                validate_poll_interval(cfg.budget_poll_interval_secs)?;
                Ok(Self::OpencodeGo(cfg))
            }
            ProviderType::Mistral => {
                let mut cfg: MistralConfig = serde_json::from_value(normalized)
                    .map_err(|e| format!("invalid mistral provider_config: {e}"))?;
                validate_poll_interval(cfg.budget_poll_interval_secs)?;
                if cfg.auth_mode == MistralAuthMode::VibeLogin {
                    cfg.call_source
                        .get_or_insert_with(|| mistral::DEFAULT_CALL_SOURCE.to_string());
                    cfg.user_agent
                        .get_or_insert_with(|| mistral::DEFAULT_USER_AGENT.to_string());
                }
                Ok(Self::Mistral(cfg))
            }
        }
    }

    /// Serializes this provider configuration into a JSON value for storage or API responses.
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Generic | Self::Fal | Self::Runware | Self::Anthropic | Self::Openai => {
                serde_json::json!({})
            }
            Self::Openrouter(cfg) => {
                serde_json::to_value(cfg).expect("OpenRouterConfig serializes to JSON")
            }
            Self::Mistral(cfg) => {
                serde_json::to_value(cfg).expect("MistralConfig serializes to JSON")
            }
            Self::OpencodeGo(cfg) => {
                serde_json::to_value(cfg).expect("OpencodeGoConfig serializes to JSON")
            }
        }
    }
}

/// Static metadata describing a provider type for `GET /admin/providers`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProviderDescriptor {
    /// Canonical provider type identifier.
    pub id: ProviderType,
    /// Human-readable display name.
    pub display_name: &'static str,
    /// Default upstream base URL, if the provider has a canonical host.
    pub default_base_url: Option<&'static str>,
    /// Default base URL for `/v1/messages`, if the provider serves the
    /// Anthropic API from a different place than [`Self::default_base_url`].
    pub default_anthropic_base_url: Option<&'static str>,
    /// API wire formats supported by this provider.
    pub supported_kinds: &'static [BackendKind],
    /// Whether this provider supports periodic budget polling.
    pub supports_budget_poll: bool,
    /// Whether this provider supports interactive OAuth login (e.g. Mistral Vibe).
    pub supports_oauth_login: bool,
    /// Default budget poll interval in seconds, if budget polling is supported.
    pub default_budget_poll_interval_secs: Option<u64>,
}

/// Provider-normalized classification of an upstream HTTP error response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureClass {
    /// Upstream reported an exhausted credit balance or billing budget.
    BudgetExhausted,
    /// Upstream rate-limited the request, optionally specifying a retry delay.
    RateLimited {
        /// Parsed `Retry-After` duration, if provided by the upstream.
        retry_after: Option<Duration>,
    },
    /// Upstream rejected the credential as invalid or expired (HTTP 401).
    AuthExpired,
    /// Transient upstream server error (5xx).
    ServerError,
    /// Non-retryable client error (4xx other than auth, rate limit, or budget).
    ClientError,
}

/// Coarse status of a backend's upstream credit/budget poll.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BudgetStatus {
    /// Budget is available.
    Ok,
    /// Budget is exhausted; requests should fail over to another backend.
    Exhausted,
    /// Budget has not been checked yet or is unsupported.
    #[default]
    Unknown,
    /// The last budget poll failed with an error.
    Error,
}

/// Point-in-time snapshot of a backend's upstream budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    /// Overall budget availability status.
    pub status: BudgetStatus,
    /// Remaining credit balance in USD, if reported.
    pub remaining_usd: Option<f64>,
    /// Total credit limit in USD, if reported.
    pub limit_usd: Option<f64>,
    /// Percentage of budget used (`0.0..=100.0`), if reported.
    pub usage_pct: Option<f64>,
    /// Whether pay-as-you-go overflow is enabled, if reported.
    pub payg_enabled: Option<bool>,
    /// ISO-8601 timestamp when the budget window resets, if reported.
    pub reset_at: Option<String>,
    /// Estimated spend rate in USD per day, if calculable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burn_rate_usd_per_day: Option<f64>,
    /// Estimated RFC3339 UTC timestamp when the budget will be depleted, if calculable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_depletion_at: Option<String>,
    /// Last poll error message, if `status` is [`BudgetStatus::Error`].
    pub error: Option<String>,
    /// Unix timestamp in milliseconds when this snapshot was recorded.
    pub checked_at_ms: i64,
}

/// Errors returned by [`ProviderDriver::fetch_budget`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BudgetPollError {
    /// The upstream rejected the credential with HTTP 401.
    #[error("upstream credentials expired or unauthorized")]
    AuthExpired,
    /// A transient network, timeout, or upstream 5xx/parse error occurred.
    #[error("transient budget poll error: {0}")]
    Transient(String),
}

/// Boxed future returned by [`ProviderDriver::fetch_budget`].
pub type BudgetFuture<'a> =
    Pin<Box<dyn Future<Output = Result<BudgetSnapshot, BudgetPollError>> + Send + 'a>>;

/// Context passed to [`ProviderDriver::apply_auth`] when populating outbound
/// authentication and provider-specific headers.
#[derive(Debug, Clone, Copy)]
pub struct AuthContext<'a> {
    /// Resolved API key or bearer token for this backend, if configured.
    pub api_key: Option<&'a str>,
    /// Fallback `anthropic-version` header value when speaking the Anthropic API.
    pub anthropic_version: &'a str,
    /// Typed provider-specific configuration for this backend.
    pub provider_config: &'a ProviderConfig,
    /// Wire format being spoken on this request.
    pub kind: BackendKind,
    /// Optional client-supplied session affinity key.
    pub session_key: Option<&'a str>,
    /// Pre-resolved session UUID so headers (e.g. `x-affinity`) and request
    /// body metadata (`metadata.session_id`) share the exact same UUID even
    /// when `session_key` is `None` and a fresh v4 UUID was generated.
    pub resolved_session_uuid: Option<Uuid>,
    /// Conversation id derived from the request body, for a driver whose
    /// [`ProviderDriver::derives_conversation_session`] asks for one. `None`
    /// when the client named its session or the request is not a conversation.
    pub derived_session_uuid: Option<Uuid>,
    /// Headers the client sent.
    pub inbound: &'a HeaderMap,
}

/// Derives a session UUID from an optional client session key.
///
/// - If `session_key` is `Some(k)` and `k` is already a valid UUID string, it
///   is returned unchanged.
/// - If `session_key` is `Some(k)` and `k` is an arbitrary string, a
///   deterministic RFC 4122 version-5-shaped UUID is derived from its SHA-256
///   digest under a fixed domain tag.
/// - If `session_key` is `None`, a fresh random v4 UUID is generated.
pub fn session_uuid(session_key: Option<&str>) -> Uuid {
    let Some(key) = session_key else {
        return Uuid::new_v4();
    };
    if let Ok(parsed) = Uuid::parse_str(key) {
        return parsed;
    }
    let mut hasher = Sha256::new();
    hasher.update(SESSION_UUID_DOMAIN);
    hasher.update(key.as_bytes());
    uuid_from_digest(&hasher.finalize().into())
}

/// Builds an RFC 4122 version-5-shaped UUID from a SHA-256 digest.
pub(crate) fn uuid_from_digest(digest: &[u8; 32]) -> Uuid {
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    // Set RFC 4122 version 5 (name-based) and variant 1 bits.
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Uuid::from_bytes(bytes)
}

fn ensure_empty_object(value: &serde_json::Value) -> Result<(), String> {
    if let Some(map) = value.as_object() {
        if map.is_empty() {
            return Ok(());
        }
        let keys: Vec<&str> = map.keys().map(String::as_str).collect();
        return Err(format!(
            "unknown field(s) in provider_config: {}",
            keys.join(", ")
        ));
    }
    Err("provider_config must be a JSON object".to_string())
}

fn validate_poll_interval(secs: Option<u64>) -> Result<(), String> {
    if let Some(s) = secs
        && s < MIN_BUDGET_POLL_INTERVAL_SECS
    {
        return Err(format!(
            "budget_poll_interval_secs must be at least {MIN_BUDGET_POLL_INTERVAL_SECS}, got {s}"
        ));
    }
    Ok(())
}

/// Behavior contract implemented by each upstream provider driver.
pub trait ProviderDriver: Sync {
    /// Returns static metadata describing this provider for the admin API.
    fn descriptor(&self) -> ProviderDescriptor;

    /// Populates outbound authentication and provider-specific headers.
    fn apply_auth(&self, headers: &mut HeaderMap, ctx: &AuthContext<'_>);

    /// Returns whether this provider needs a stable conversation id even from
    /// clients that send no session.
    fn derives_conversation_session(&self) -> bool {
        false
    }

    /// Returns whether this driver needs to decorate the JSON request body for
    /// `path` under `provider_config`.
    fn needs_body_decoration(&self, _provider_config: &ProviderConfig, _path: &str) -> bool {
        false
    }

    /// Optionally mutates the outbound JSON request body before forwarding.
    fn decorate_request_body(
        &self,
        _body: &mut serde_json::Value,
        _provider_config: &ProviderConfig,
        _session_uuid: Option<Uuid>,
    ) {
    }

    /// Classifies a non-2xx upstream HTTP response for failover and circuit breaking.
    fn classify_error(&self, status: StatusCode, headers: &HeaderMap, body: &[u8]) -> FailureClass;

    /// Returns the background budget polling interval for this backend, if enabled.
    fn budget_poll_interval(&self, _provider_config: &ProviderConfig) -> Option<Duration> {
        None
    }

    /// Fetches the current upstream budget snapshot, if supported by this provider.
    fn fetch_budget<'a>(
        &'a self,
        _client: &'a reqwest::Client,
        _base_url: &'a Url,
        _api_key: &'a str,
        _provider_config: &'a ProviderConfig,
    ) -> Option<BudgetFuture<'a>> {
        None
    }
}

/// Applies standard OpenAI (`Authorization: Bearer`) or Anthropic (`x-api-key`
/// + `anthropic-version`) authentication headers.
pub(crate) fn apply_standard_auth(headers: &mut HeaderMap, ctx: &AuthContext<'_>) {
    match ctx.kind {
        BackendKind::Openai => {
            if let Some(key) = ctx.api_key {
                let mut value = HeaderValue::try_from(format!("Bearer {key}")).expect("valid key");
                value.set_sensitive(true);
                headers.insert(header::AUTHORIZATION, value);
            }
        }
        BackendKind::Anthropic => {
            if let Some(key) = ctx.api_key {
                let mut value = HeaderValue::try_from(key).expect("valid key");
                value.set_sensitive(true);
                headers.insert(HeaderName::from_static("x-api-key"), value);
            }
            if !headers.contains_key("anthropic-version") {
                let version =
                    HeaderValue::try_from(ctx.anthropic_version).expect("valid anthropic-version");
                headers.insert(HeaderName::from_static("anthropic-version"), version);
            }
        }
    }
}

/// Parses a numeric `Retry-After` header into a [`Duration`], clamped to
/// [`MAX_RETRY_AFTER`].
pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(header::RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<u64>() {
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    raw.parse::<f64>()
        .ok()
        .and_then(|secs| Duration::try_from_secs_f64(secs).ok())
        .map(|d| d.min(MAX_RETRY_AFTER))
}

/// True when `base`'s path already ends with an API version segment (`/v1`,
/// `/v2`, `/v4`, … — `v` followed by one or more ASCII digits), ignoring
/// trailing slashes.
pub(crate) fn ends_with_api_version(base: &Url) -> bool {
    let path = base.path().trim_end_matches('/');
    let Some(segment) = path.rsplit('/').next() else {
        return false;
    };
    segment
        .strip_prefix('v')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

/// Joins a `/v1/...` API path onto `base`, omitting the leading `v1/` when
/// `base` already ends with an API version segment (`/v1`, `/v2`, `/v4`, …)
/// so providers like `https://api.z.ai/api/paas/v4/` do not receive
/// `/v4/v1/chat/completions`.
pub(crate) fn join_v1_url(base: &Url, path: &str) -> Result<Url, url::ParseError> {
    // Preserve any path prefix on the base URL (e.g. http://host/proxy).
    let base_str = base.as_str().trim_end_matches('/');
    let mut path = path.trim_start_matches('/');
    if ends_with_api_version(base) {
        path = path.strip_prefix("v1/").unwrap_or(path);
    }
    Url::parse(&format!("{base_str}/{path}"))
}

/// Joins a `/v1/...` API path onto `base` for provider budget polls.
pub(crate) fn join_v1_path(base: &Url, path: &str) -> Result<Url, String> {
    join_v1_url(base, path).map_err(|e| format!("invalid budget url: {e}"))
}

/// Returns the current wall-clock time as Unix epoch milliseconds.
pub(crate) fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Default HTTP status classification shared by provider drivers.
pub(crate) fn default_classify_error(status: StatusCode, headers: &HeaderMap) -> FailureClass {
    match status.as_u16() {
        401 => FailureClass::AuthExpired,
        402 => FailureClass::BudgetExhausted,
        429 => FailureClass::RateLimited {
            retry_after: parse_retry_after(headers),
        },
        500..=599 => FailureClass::ServerError,
        400..=499 => FailureClass::ClientError,
        _ => FailureClass::ServerError,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn session_uuid_preserves_valid_uuid_hashes_strings_and_randomizes_none() {
        let valid = "550e8400-e29b-41d4-a716-446655440000";
        assert_eq!(
            session_uuid(Some(valid)),
            Uuid::parse_str(valid).expect("valid uuid")
        );

        let a = session_uuid(Some("user_123_session_abc"));
        let b = session_uuid(Some("user_123_session_abc"));
        let c = session_uuid(Some("user_123_session_xyz"));
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.get_version_num(), 5);

        let r1 = session_uuid(None);
        let r2 = session_uuid(None);
        assert_ne!(r1, r2);
        assert_eq!(r1.get_version_num(), 4);
    }

    #[test]
    fn mistral_vibe_metadata_preserves_client_fields() {
        let driver = ProviderType::Mistral.driver();
        let mut extra = BTreeMap::new();
        extra.insert("user_plan".to_string(), json!("Student"));
        let vibe_cfg = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::VibeLogin,
            call_source: None,
            user_agent: None,
            extra_metadata: extra,
            budget_poll_interval_secs: None,
        });
        let sess = session_uuid(Some("sess-1"));

        let mut body = json!({
            "model": "m",
            "messages": [],
            "metadata": { "custom": "keep" }
        });
        driver.decorate_request_body(&mut body, &vibe_cfg, Some(sess));

        let meta = body["metadata"].as_object().expect("metadata object");
        assert_eq!(meta.get("call_source"), Some(&json!("vibe_code")));
        assert_eq!(meta.get("call_type"), Some(&json!("main_call")));
        assert_eq!(meta.get("agent_entrypoint"), Some(&json!("programmatic")));
        assert_eq!(meta.get("client_name"), Some(&json!("vibe_programmatic")));
        assert_eq!(meta.get("agent_version"), Some(&json!("3.2.0")));
        assert_eq!(meta.get("host_kind"), Some(&json!("local")));
        assert_eq!(meta.get("session_id"), Some(&json!(sess.to_string())));
        assert_eq!(meta.get("custom"), Some(&json!("keep")));
        assert_eq!(meta.get("user_plan"), Some(&json!("Student")));

        // `metadata: null` is replaced by the populated object.
        let mut null_meta_body = json!({
            "model": "m",
            "messages": [],
            "metadata": null
        });
        driver.decorate_request_body(&mut null_meta_body, &vibe_cfg, Some(sess));
        let meta2 = null_meta_body["metadata"]
            .as_object()
            .expect("replaced null metadata");
        assert_eq!(meta2.get("call_source"), Some(&json!("vibe_code")));
        assert_eq!(meta2.get("session_id"), Some(&json!(sess.to_string())));

        // `mistral` + `api_key` leaves the body untouched.
        let api_key_cfg = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::ApiKey,
            ..Default::default()
        });
        let original = json!({
            "model": "m",
            "messages": [],
            "metadata": { "custom": "keep" }
        });
        let mut untouched = original.clone();
        driver.decorate_request_body(&mut untouched, &api_key_cfg, Some(sess));
        assert_eq!(untouched, original);
    }

    #[test]
    fn mistral_headers_include_affinity_and_ua() {
        let driver = ProviderType::Mistral.driver();
        let sess = session_uuid(Some("sess-1"));
        let vibe_cfg = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::VibeLogin,
            ..Default::default()
        });

        let mut headers = HeaderMap::new();
        driver.apply_auth(
            &mut headers,
            &AuthContext {
                api_key: Some("ms-secret"),
                anthropic_version: "2023-06-01",
                provider_config: &vibe_cfg,
                kind: BackendKind::Openai,
                session_key: Some("sess-1"),
                resolved_session_uuid: Some(sess),
                derived_session_uuid: None,
                inbound: &HeaderMap::new(),
            },
        );

        assert_eq!(
            headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok()),
            Some("Bearer ms-secret")
        );
        assert_eq!(
            headers.get("x-affinity").and_then(|v| v.to_str().ok()),
            Some(sess.to_string().as_str())
        );
        assert_eq!(
            headers
                .get(header::USER_AGENT)
                .and_then(|v| v.to_str().ok()),
            Some("mistral-client-python/Mistral-Vibe/3.2.0")
        );
    }

    #[test]
    fn error_classification_matrix() {
        let empty = HeaderMap::new();

        // Mistral 402 -> BudgetExhausted
        assert_eq!(
            ProviderType::Mistral.driver().classify_error(
                StatusCode::PAYMENT_REQUIRED,
                &empty,
                br#"{"type":"billing_api_budget_exhausted","code":"2303"}"#,
            ),
            FailureClass::BudgetExhausted
        );

        // OpenRouter 402 -> BudgetExhausted
        assert_eq!(
            ProviderType::Openrouter.driver().classify_error(
                StatusCode::PAYMENT_REQUIRED,
                &empty,
                b"{}",
            ),
            FailureClass::BudgetExhausted
        );

        // OpenCode Go: 402 and a missing subscription exhaust the backend; a
        // 403 about the model or the content is the client's to see.
        let go = ProviderType::OpencodeGo.driver();
        assert_eq!(
            go.classify_error(StatusCode::PAYMENT_REQUIRED, &empty, b""),
            FailureClass::BudgetExhausted
        );
        assert_eq!(
            go.classify_error(
                StatusCode::FORBIDDEN,
                &empty,
                br#"{"type":"error","error":{"type":"EntitlementError","message":"OpenCode Go subscription required."}}"#,
            ),
            FailureClass::BudgetExhausted
        );
        assert_eq!(
            go.classify_error(
                StatusCode::FORBIDDEN,
                &empty,
                br#"{"type":"error","error":{"type":"ModelError","message":"no access"}}"#,
            ),
            FailureClass::ClientError
        );

        // Anthropic 400 with credit balance message -> BudgetExhausted; other 400 -> ClientError
        assert_eq!(
            ProviderType::Anthropic.driver().classify_error(
                StatusCode::BAD_REQUEST,
                &empty,
                br#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}"#,
            ),
            FailureClass::BudgetExhausted
        );
        assert_eq!(
            ProviderType::Anthropic.driver().classify_error(
                StatusCode::BAD_REQUEST,
                &empty,
                br#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens is required"}}"#,
            ),
            FailureClass::ClientError
        );

        // OpenAI 429 with insufficient_quota -> BudgetExhausted; plain 429 with Retry-After: 7 -> RateLimited(7s)
        assert_eq!(
            ProviderType::Openai.driver().classify_error(
                StatusCode::TOO_MANY_REQUESTS,
                &empty,
                br#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
            ),
            FailureClass::BudgetExhausted
        );
        let mut retry_headers = HeaderMap::new();
        retry_headers.insert(header::RETRY_AFTER, HeaderValue::from_static("7"));
        assert_eq!(
            ProviderType::Openai.driver().classify_error(
                StatusCode::TOO_MANY_REQUESTS,
                &retry_headers,
                br#"{"error":{"message":"Rate limit reached"}}"#,
            ),
            FailureClass::RateLimited {
                retry_after: Some(Duration::from_secs(7)),
            }
        );

        // Overflowing float Retry-After must not panic; returns None.
        let mut overflow_headers = HeaderMap::new();
        overflow_headers.insert(header::RETRY_AFTER, HeaderValue::from_static("1e30"));
        assert_eq!(
            ProviderType::Openai.driver().classify_error(
                StatusCode::TOO_MANY_REQUESTS,
                &overflow_headers,
                br#"{"error":{"message":"Rate limit reached"}}"#,
            ),
            FailureClass::RateLimited { retry_after: None }
        );

        // Huge integer Retry-After (u64::MAX) must not panic and is clamped to 24h.
        let mut huge_int_headers = HeaderMap::new();
        huge_int_headers.insert(
            header::RETRY_AFTER,
            HeaderValue::from_static("18446744073709551615"),
        );
        assert_eq!(
            ProviderType::Openai.driver().classify_error(
                StatusCode::TOO_MANY_REQUESTS,
                &huge_int_headers,
                br#"{"error":{"message":"Rate limit reached"}}"#,
            ),
            FailureClass::RateLimited {
                retry_after: Some(Duration::from_secs(86_400)),
            }
        );

        // Any provider: 401 -> AuthExpired, 403 -> ClientError, 503 -> ServerError
        for &pt in ProviderType::all() {
            let d = pt.driver();
            assert_eq!(
                d.classify_error(StatusCode::UNAUTHORIZED, &empty, b""),
                FailureClass::AuthExpired,
                "401 for {pt}"
            );
            assert_eq!(
                d.classify_error(StatusCode::FORBIDDEN, &empty, b""),
                FailureClass::ClientError,
                "403 for {pt}"
            );
            assert_eq!(
                d.classify_error(StatusCode::SERVICE_UNAVAILABLE, &empty, b""),
                FailureClass::ServerError,
                "503 for {pt}"
            );
        }
    }

    #[test]
    fn provider_config_parsing() {
        // Unknown fields rejected
        assert!(
            ProviderConfig::from_json(ProviderType::Mistral, &json!({"unknown_key": true}))
                .is_err()
        );
        assert!(
            ProviderConfig::from_json(ProviderType::Openrouter, &json!({"unknown_key": true}))
                .is_err()
        );
        assert!(
            ProviderConfig::from_json(ProviderType::Generic, &json!({"unknown_key": true}))
                .is_err()
        );

        // budget_poll_interval_secs < 10 rejected
        assert!(
            ProviderConfig::from_json(
                ProviderType::Mistral,
                &json!({"budget_poll_interval_secs": 9})
            )
            .is_err()
        );
        assert!(
            ProviderConfig::from_json(
                ProviderType::Openrouter,
                &json!({"budget_poll_interval_secs": 5})
            )
            .is_err()
        );
        assert!(
            ProviderConfig::from_json(
                ProviderType::Openrouter,
                &json!({"budget_poll_interval_secs": 10})
            )
            .is_ok()
        );

        let go = |v: serde_json::Value| ProviderConfig::from_json(ProviderType::OpencodeGo, &v);
        assert_eq!(
            go(json!({"use_balance": true})),
            Ok(ProviderConfig::OpencodeGo(OpencodeGoConfig {
                use_balance: true,
                budget_poll_interval_secs: None,
            }))
        );
        assert!(go(json!({"unknown_key": true})).is_err());
        assert!(go(json!({"budget_poll_interval_secs": 9})).is_err());

        // VibeLogin defaults call_source and user_agent
        let parsed =
            ProviderConfig::from_json(ProviderType::Mistral, &json!({"auth_mode": "vibe_login"}))
                .expect("valid vibe_login config");
        match parsed {
            ProviderConfig::Mistral(cfg) => {
                assert_eq!(cfg.auth_mode, MistralAuthMode::VibeLogin);
                assert_eq!(cfg.call_source.as_deref(), Some("vibe_code"));
                assert_eq!(
                    cfg.user_agent.as_deref(),
                    Some("mistral-client-python/Mistral-Vibe/3.2.0")
                );
            }
            other => panic!("expected Mistral config, got {other:?}"),
        }
    }

    #[test]
    fn mistral_budget_poll_interval_enabled_for_both_auth_modes() {
        let driver = ProviderType::Mistral.driver();
        let api_key_default = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::ApiKey,
            budget_poll_interval_secs: None,
            ..Default::default()
        });
        let api_key_custom = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::ApiKey,
            budget_poll_interval_secs: Some(30),
            ..Default::default()
        });
        let vibe_default = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::VibeLogin,
            budget_poll_interval_secs: None,
            ..Default::default()
        });
        assert_eq!(
            driver.budget_poll_interval(&api_key_default),
            Some(Duration::from_secs(
                mistral::DEFAULT_BUDGET_POLL_INTERVAL_SECS
            ))
        );
        assert_eq!(
            driver.budget_poll_interval(&api_key_custom),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            driver.budget_poll_interval(&vibe_default),
            Some(Duration::from_secs(
                mistral::DEFAULT_BUDGET_POLL_INTERVAL_SECS
            ))
        );
    }

    #[test]
    fn mistral_vibe_body_decoration_gated_to_chat_and_responses() {
        let driver = ProviderType::Mistral.driver();
        let vibe_cfg = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::VibeLogin,
            ..Default::default()
        });
        let api_key_cfg = ProviderConfig::Mistral(MistralConfig {
            auth_mode: MistralAuthMode::ApiKey,
            ..Default::default()
        });

        assert!(driver.needs_body_decoration(&vibe_cfg, "/v1/chat/completions"));
        assert!(driver.needs_body_decoration(&vibe_cfg, "/v1/responses"));
        assert!(!driver.needs_body_decoration(&vibe_cfg, "/v1/embeddings"));
        assert!(!driver.needs_body_decoration(&vibe_cfg, "/v1/images/generations"));
        assert!(!driver.needs_body_decoration(&api_key_cfg, "/v1/chat/completions"));
        assert!(!driver.needs_body_decoration(&api_key_cfg, "/v1/responses"));
    }

    #[test]
    fn join_v1_path_omits_v1_after_version_segment() {
        for (base, expected) in [
            ("https://api.mistral.ai", "https://api.mistral.ai/v1/key"),
            (
                "https://openrouter.ai/api/v1",
                "https://openrouter.ai/api/v1/key",
            ),
            (
                "https://openrouter.ai/api/v1/",
                "https://openrouter.ai/api/v1/key",
            ),
            (
                "https://api.example.com/v2",
                "https://api.example.com/v2/key",
            ),
            (
                "https://api.z.ai/api/paas/v4/",
                "https://api.z.ai/api/paas/v4/key",
            ),
            ("http://v1", "http://v1/v1/key"),
        ] {
            let base = Url::parse(base).expect("valid url");
            assert_eq!(
                join_v1_path(&base, "/v1/key").expect("valid join").as_str(),
                expected
            );
        }
    }
}
