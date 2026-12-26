//! OpenCode Go provider driver.
//!
//! Go is a subscription for coding agents. It serves every model over both
//! the OpenAI and the Anthropic wire format, each from its own base URL.

use std::time::Duration;

use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde::Deserialize;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use url::Url;

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, BudgetFuture, BudgetPollError, BudgetSnapshot, BudgetStatus, FailureClass,
    ProviderConfig, ProviderDescriptor, ProviderDriver, ProviderType, apply_standard_auth,
    default_classify_error, now_epoch_ms,
};

/// Per-request timeout for usage polls.
const BUDGET_POLL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Deserialize)]
struct UsageResponse {
    usage: UsageMeters,
}

/// The three limits, each absent if the plan does not report it.
#[derive(Debug, Deserialize)]
struct UsageMeters {
    rolling: Option<UsageMeter>,
    weekly: Option<UsageMeter>,
    monthly: Option<UsageMeter>,
}

#[derive(Debug, Deserialize)]
struct UsageMeter {
    status: String,
    percent: f64,
    #[serde(rename = "resetsAt")]
    resets_at: Option<String>,
}

impl UsageMeter {
    fn is_limited(&self) -> bool {
        self.status == "rate-limited"
    }

    fn resets_at(&self) -> Option<OffsetDateTime> {
        OffsetDateTime::parse(self.resets_at.as_deref()?, &Rfc3339).ok()
    }
}

impl UsageMeters {
    /// The meter that decides whether requests are served. Every limit has to
    /// be clear, so of several reached ones it is the last to reset; below
    /// all limits it is the fullest.
    fn binding(self) -> Option<UsageMeter> {
        [self.rolling, self.weekly, self.monthly]
            .into_iter()
            .flatten()
            .max_by(|a, b| {
                a.is_limited().cmp(&b.is_limited()).then_with(|| {
                    if a.is_limited() && b.is_limited() {
                        a.resets_at().cmp(&b.resets_at())
                    } else {
                        a.percent.total_cmp(&b.percent)
                    }
                })
            })
    }
}

#[derive(Deserialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Deserialize)]
struct ErrorDetail {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    message: String,
}

/// The message of a 403 that means the key's account has no Go subscription.
/// `None` means the 403 is about something else, such as the model or the
/// content of one request.
fn missing_subscription(status: StatusCode, body: &[u8]) -> Option<String> {
    if status != StatusCode::FORBIDDEN {
        return None;
    }
    let body: ErrorResponse = serde_json::from_slice(body).ok()?;
    (body.error.kind == "EntitlementError").then_some(body.error.message)
}

/// The usage endpoint belongs to the subscription, not to either wire format,
/// so it sits beside the `/openai` base URL rather than under it.
fn usage_url(base_url: &Url) -> Result<Url, BudgetPollError> {
    let base = base_url.as_str().trim_end_matches('/');
    let base = base.strip_suffix("/v1").unwrap_or(base);
    let base = base.strip_suffix("/openai").unwrap_or(base);
    Url::parse(&format!("{base}/v1/usage"))
        .map_err(|e| BudgetPollError::Transient(format!("invalid usage url: {e}")))
}

/// Default background usage poll interval in seconds for OpenCode Go backends.
pub const DEFAULT_BUDGET_POLL_INTERVAL_SECS: u64 = 60;

/// Host of the default base URLs.
pub(crate) const HOST: &str = "opencode.ai";

/// Header naming the conversation. Go routes and caches prompts by it, and
/// requires it on conversation requests.
const SESSION_HEADER: &str = "x-opencode-session";

/// Agent sent for clients that do not name themselves.
const ROUTER_USER_AGENT: &str = concat!("shiso-router/", env!("CARGO_PKG_VERSION"));

/// Lowercased product names, up to the first `/`, that identify an SDK, HTTP
/// library or browser rather than an agent. Go asks clients not to send these.
const GENERIC_AGENTS: [&str; 24] = [
    "ai",
    "ai-sdk",
    "aiohttp",
    "anthropic",
    "asyncanthropic",
    "asyncopenai",
    "axios",
    "bun",
    "curl",
    "deno",
    "go-http-client",
    "mozilla",
    "node",
    "node-fetch",
    "okhttp",
    "openai",
    "postmanruntime",
    "python",
    "python-httpx",
    "python-requests",
    "python-urllib",
    "reqwest",
    "undici",
    "wget",
];

/// Whether `agent` is missing, unreadable, or names only a library.
fn is_generic_agent(agent: Option<&HeaderValue>) -> bool {
    let Some(agent) = agent.and_then(|v| v.to_str().ok()) else {
        return true;
    };
    let product = agent.split('/').next().unwrap_or_default().trim();
    product.is_empty() || GENERIC_AGENTS.contains(&product.to_ascii_lowercase().as_str())
}

/// Provider driver for OpenCode Go.
#[derive(Debug)]
pub struct OpencodeGoDriver;

impl ProviderDriver for OpencodeGoDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::OpencodeGo,
            display_name: "OpenCode Go",
            default_base_url: Some("https://opencode.ai/inference/go/openai"),
            default_anthropic_base_url: Some("https://opencode.ai/inference/go/anthropic"),
            supported_kinds: &[BackendKind::Openai, BackendKind::Anthropic],
            supports_budget_poll: true,
            supports_oauth_login: false,
            default_budget_poll_interval_secs: Some(DEFAULT_BUDGET_POLL_INTERVAL_SECS),
        }
    }

    fn apply_auth(&self, headers: &mut HeaderMap, ctx: &AuthContext<'_>) {
        apply_standard_auth(headers, ctx);

        let own = ctx.inbound.get(SESSION_HEADER);
        let own = own.filter(|v| !v.as_bytes().trim_ascii().is_empty());
        let session = own.cloned().or_else(|| {
            // `resolved_session_uuid` is random without a session key, and a
            // random id would name a conversation that does not exist.
            let id = match ctx.session_key {
                Some(_) => ctx.resolved_session_uuid,
                None => ctx.derived_session_uuid,
            }?;
            Some(HeaderValue::try_from(format!("ses_{id}")).expect("uuid is a valid header value"))
        });
        if let Some(session) = session {
            headers.insert(HeaderName::from_static(SESSION_HEADER), session);
        }

        if is_generic_agent(headers.get(header::USER_AGENT)) {
            headers.insert(
                header::USER_AGENT,
                HeaderValue::from_static(ROUTER_USER_AGENT),
            );
        }
    }

    fn derives_conversation_session(&self) -> bool {
        true
    }

    fn classify_error(&self, status: StatusCode, headers: &HeaderMap, body: &[u8]) -> FailureClass {
        // Not `AuthExpired`: that stops polling until an admin edits the
        // key, and a renewed subscription works with the same key.
        if missing_subscription(status, body).is_some() {
            return FailureClass::BudgetExhausted;
        }
        default_classify_error(status, headers)
    }

    fn budget_poll_interval(&self, provider_config: &ProviderConfig) -> Option<Duration> {
        let secs = match provider_config {
            ProviderConfig::OpencodeGo(cfg) => cfg.budget_poll_interval_secs,
            _ => None,
        };
        Some(Duration::from_secs(
            secs.unwrap_or(DEFAULT_BUDGET_POLL_INTERVAL_SECS),
        ))
    }

    fn fetch_budget<'a>(
        &'a self,
        client: &'a reqwest::Client,
        base_url: &'a Url,
        api_key: &'a str,
        provider_config: &'a ProviderConfig,
    ) -> Option<BudgetFuture<'a>> {
        let use_balance = matches!(
            provider_config,
            ProviderConfig::OpencodeGo(cfg) if cfg.use_balance
        );
        Some(Box::pin(async move {
            let failed = |what: &str, e: reqwest::Error| {
                BudgetPollError::Transient(format!("opencode-go usage {what} failed: {e}"))
            };
            let resp = client
                .get(usage_url(base_url)?)
                .header(header::AUTHORIZATION, format!("Bearer {api_key}"))
                .header(header::USER_AGENT, ROUTER_USER_AGENT)
                .timeout(BUDGET_POLL_TIMEOUT)
                .send()
                .await
                .map_err(|e| failed("request", e))?;
            let status = resp.status();
            if status == StatusCode::UNAUTHORIZED {
                return Err(BudgetPollError::AuthExpired);
            }
            let body = resp.bytes().await.map_err(|e| failed("response", e))?;

            // Go reports shares of an allowance, never dollar amounts.
            let mut snapshot = BudgetSnapshot {
                status: BudgetStatus::Unknown,
                remaining_usd: None,
                limit_usd: None,
                usage_pct: None,
                payg_enabled: Some(use_balance),
                reset_at: None,
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
                error: None,
                checked_at_ms: now_epoch_ms(),
            };
            if let Some(message) = missing_subscription(status, &body) {
                snapshot.status = BudgetStatus::Exhausted;
                snapshot.error = Some(message);
                return Ok(snapshot);
            }
            if !status.is_success() {
                return Err(BudgetPollError::Transient(format!(
                    "opencode-go usage endpoint returned HTTP {}",
                    status.as_u16()
                )));
            }
            let payload: UsageResponse = serde_json::from_slice(&body).map_err(|e| {
                BudgetPollError::Transient(format!("failed to parse opencode-go usage: {e}"))
            })?;
            if let Some(meter) = payload.usage.binding() {
                snapshot.status = if meter.is_limited() && !use_balance {
                    BudgetStatus::Exhausted
                } else {
                    BudgetStatus::Ok
                };
                snapshot.usage_pct = Some(meter.percent);
                snapshot.reset_at = meter.resets_at;
            }
            Ok(snapshot)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    use crate::providers::{OpencodeGoConfig, ProviderConfig};

    /// Headers the driver sends for a client that sent `inbound`.
    fn sent(inbound: &HeaderMap, key: Option<&str>, derived: Option<Uuid>) -> HeaderMap {
        let config = ProviderConfig::OpencodeGo(OpencodeGoConfig::default());
        let mut out = HeaderMap::new();
        // The proxy forwards the client's agent before the driver runs.
        if let Some(ua) = inbound.get(header::USER_AGENT) {
            out.insert(header::USER_AGENT, ua.clone());
        }
        OpencodeGoDriver.apply_auth(
            &mut out,
            &AuthContext {
                api_key: Some("k"),
                anthropic_version: "2023-06-01",
                provider_config: &config,
                kind: BackendKind::Openai,
                session_key: key,
                resolved_session_uuid: Some(Uuid::from_u128(1)),
                derived_session_uuid: derived,
                inbound,
            },
        );
        out
    }

    fn session(headers: &HeaderMap) -> Option<&str> {
        headers.get("x-opencode-session")?.to_str().ok()
    }

    #[test]
    fn session_header_precedence() {
        let derived = Some(Uuid::from_u128(2));
        let mut inbound = HeaderMap::new();
        inbound.insert("x-session-id", HeaderValue::from_static("other"));
        inbound.insert("x-opencode-session", HeaderValue::from_static("ses_abc"));
        assert_eq!(
            session(&sent(&inbound, Some("other"), derived)),
            Some("ses_abc")
        );

        // Blank is the same as absent, as it is for every session header.
        let mut blank = HeaderMap::new();
        blank.insert("x-opencode-session", HeaderValue::from_static(" "));
        assert_eq!(
            session(&sent(&blank, None, derived)),
            Some("ses_00000000-0000-0000-0000-000000000002")
        );

        let none = HeaderMap::new();
        assert_eq!(
            session(&sent(&none, Some("other"), derived)),
            Some("ses_00000000-0000-0000-0000-000000000001")
        );
        assert_eq!(
            session(&sent(&none, None, derived)),
            Some("ses_00000000-0000-0000-0000-000000000002")
        );
        // A random id would claim a conversation that does not exist.
        assert_eq!(session(&sent(&none, None, None)), None);
    }

    #[test]
    fn generic_user_agents_are_replaced() {
        let ours = concat!("shiso-router/", env!("CARGO_PKG_VERSION"));
        let agent = |ua: Option<&'static str>| {
            let mut inbound = HeaderMap::new();
            if let Some(ua) = ua {
                inbound.insert(header::USER_AGENT, HeaderValue::from_static(ua));
            }
            let out = sent(&inbound, None, None);
            out[header::USER_AGENT].to_str().unwrap().to_string()
        };
        for own in [
            "claude-cli/2.1 (external, cli)",
            "my-agent/1.0",
            "opencode/1.2",
        ] {
            assert_eq!(agent(Some(own)), own);
        }
        for generic in [
            "OpenAI/Python 1.2",
            "AsyncOpenAI/Python 1.2",
            "Anthropic/JS 0.5",
            "python-requests/2",
            "curl/8",
            "Python/3.13 aiohttp/3.11",
            "ai/5.0.1 ai-sdk/provider-utils/3.0.0",
            "node",
            "Mozilla/5.0 (Macintosh)",
        ] {
            assert_eq!(agent(Some(generic)), ours, "{generic}");
        }
        assert_eq!(agent(None), ours);
    }
}
