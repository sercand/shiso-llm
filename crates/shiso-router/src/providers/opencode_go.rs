//! OpenCode Go provider driver.
//!
//! Go is a subscription for coding agents. It serves every model over both
//! the OpenAI and the Anthropic wire format, each from its own base URL.

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Default background usage poll interval in seconds for OpenCode Go backends.
pub const DEFAULT_BUDGET_POLL_INTERVAL_SECS: u64 = 60;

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
