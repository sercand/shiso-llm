//! Generic OpenAI/Anthropic-compatible provider driver.

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Provider driver for generic OpenAI- or Anthropic-compatible backends.
#[derive(Debug)]
pub struct GenericDriver;

impl ProviderDriver for GenericDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Generic,
            display_name: "Generic",
            default_base_url: None,
            default_anthropic_base_url: None,
            supported_kinds: &[BackendKind::Openai, BackendKind::Anthropic],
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
