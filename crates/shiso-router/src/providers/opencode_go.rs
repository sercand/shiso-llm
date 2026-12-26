//! OpenCode Go provider driver.
//!
//! Go is a subscription for coding agents. It serves every model over both
//! the OpenAI and the Anthropic wire format, each from its own base URL.

use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Default background usage poll interval in seconds for OpenCode Go backends.
pub const DEFAULT_BUDGET_POLL_INTERVAL_SECS: u64 = 60;

/// Header naming the conversation. Go routes and caches prompts by it, and
/// requires it on conversation requests.
const SESSION_HEADER: &str = "x-opencode-session";

/// Agent sent for clients that do not name themselves.
const ROUTER_USER_AGENT: &str = concat!("shiso-router/", env!("CARGO_PKG_VERSION"));

/// Lowercased product names, up to the first `/`, that identify an SDK, HTTP
/// library or browser rather than an agent. Go asks clients not to send these.
const GENERIC_AGENTS: [&str; 22] = [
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

        let session = ctx.inbound.get(SESSION_HEADER).cloned().or_else(|| {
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

    fn classify_error(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
        _body: &[u8],
    ) -> FailureClass {
        default_classify_error(status, headers)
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
            "node",
            "Mozilla/5.0 (Macintosh)",
        ] {
            assert_eq!(agent(Some(generic)), ours, "{generic}");
        }
        assert_eq!(agent(None), ours);
    }
}
