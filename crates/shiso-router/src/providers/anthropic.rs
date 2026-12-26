//! Anthropic provider driver.

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Provider driver for Anthropic.
#[derive(Debug)]
pub struct AnthropicDriver;

impl ProviderDriver for AnthropicDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Anthropic,
            display_name: "Anthropic",
            default_base_url: Some("https://api.anthropic.com"),
            default_anthropic_base_url: None,
            supported_kinds: &[BackendKind::Anthropic],
            supports_budget_poll: false,
            supports_oauth_login: false,
            default_budget_poll_interval_secs: None,
        }
    }

    fn apply_auth(&self, headers: &mut HeaderMap, ctx: &AuthContext<'_>) {
        apply_standard_auth(headers, ctx);
    }

    fn classify_error(&self, status: StatusCode, headers: &HeaderMap, body: &[u8]) -> FailureClass {
        if status == StatusCode::BAD_REQUEST {
            let text = String::from_utf8_lossy(body);
            if text
                .to_ascii_lowercase()
                .contains("credit balance is too low")
            {
                return FailureClass::BudgetExhausted;
            }
            return FailureClass::ClientError;
        }
        default_classify_error(status, headers)
    }
}
