//! Runware provider driver.

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Provider driver for Runware's task API. Its status codes already mean
/// what the defaults assume (402 low balance, 429 with `Retry-After`, 5xx
/// provider failure), so only the auth and the host are its own.
#[derive(Debug)]
pub struct RunwareDriver;

impl ProviderDriver for RunwareDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Runware,
            display_name: "Runware",
            // One endpoint serves every task; image requests POST to the
            // base URL itself, not to a path under it.
            default_base_url: Some("https://api.runware.ai/v1"),
            default_anthropic_base_url: None,
            supported_kinds: &[BackendKind::Openai],
            supports_budget_poll: false,
            supports_oauth_login: false,
            default_budget_poll_interval_secs: None,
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
