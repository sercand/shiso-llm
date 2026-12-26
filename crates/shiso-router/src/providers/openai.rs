//! OpenAI provider driver.

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error, parse_retry_after,
};

/// Provider driver for OpenAI.
#[derive(Debug)]
pub struct OpenAiDriver;

impl ProviderDriver for OpenAiDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Openai,
            display_name: "OpenAI",
            default_base_url: Some("https://api.openai.com"),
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

    fn classify_error(&self, status: StatusCode, headers: &HeaderMap, body: &[u8]) -> FailureClass {
        if status == StatusCode::TOO_MANY_REQUESTS {
            if is_insufficient_quota(body) {
                return FailureClass::BudgetExhausted;
            }
            return FailureClass::RateLimited {
                retry_after: parse_retry_after(headers),
            };
        }
        default_classify_error(status, headers)
    }
}

fn is_insufficient_quota(body: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    let Some(err) = val.get("error").and_then(serde_json::Value::as_object) else {
        return false;
    };
    err.get("code").and_then(serde_json::Value::as_str) == Some("insufficient_quota")
        || err.get("type").and_then(serde_json::Value::as_str) == Some("insufficient_quota")
}
