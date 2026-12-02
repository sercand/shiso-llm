//! OpenRouter provider driver.

use std::time::Duration;

use axum::http::{HeaderMap, StatusCode};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderConfig, ProviderDescriptor, ProviderDriver, ProviderType,
    apply_standard_auth, default_classify_error,
};

/// Default background budget poll interval in seconds for OpenRouter backends.
pub const DEFAULT_BUDGET_POLL_INTERVAL_SECS: u64 = 60;

/// Provider driver for OpenRouter.
#[derive(Debug)]
pub struct OpenRouterDriver;

impl ProviderDriver for OpenRouterDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Openrouter,
            display_name: "OpenRouter",
            default_base_url: Some("https://openrouter.ai/api"),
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
        if status == StatusCode::PAYMENT_REQUIRED {
            return FailureClass::BudgetExhausted;
        }
        default_classify_error(status, headers)
    }

    fn budget_poll_interval(&self, provider_config: &ProviderConfig) -> Option<Duration> {
        let secs = match provider_config {
            ProviderConfig::Openrouter(cfg) => cfg
                .budget_poll_interval_secs
                .unwrap_or(DEFAULT_BUDGET_POLL_INTERVAL_SECS),
            _ => DEFAULT_BUDGET_POLL_INTERVAL_SECS,
        };
        Some(Duration::from_secs(secs))
    }
}
