//! fal.ai provider driver.

use axum::http::{HeaderMap, HeaderValue, StatusCode, header};

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, FailureClass, ProviderDescriptor, ProviderDriver, ProviderType,
    default_classify_error,
};

/// Provider driver for fal.ai media endpoints.
#[derive(Debug)]
pub struct FalDriver;

impl ProviderDriver for FalDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Fal,
            display_name: "fal.ai",
            default_base_url: Some("https://fal.run"),
            default_anthropic_base_url: None,
            supported_kinds: &[BackendKind::Openai],
            supports_budget_poll: false,
            supports_oauth_login: false,
            default_budget_poll_interval_secs: None,
        }
    }

    fn apply_auth(&self, headers: &mut HeaderMap, ctx: &AuthContext<'_>) {
        // fal authenticates with `Key <secret>`, not a bearer token.
        if let Some(key) = ctx.api_key {
            let mut value = HeaderValue::try_from(format!("Key {key}")).expect("valid key");
            value.set_sensitive(true);
            headers.insert(header::AUTHORIZATION, value);
        }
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
