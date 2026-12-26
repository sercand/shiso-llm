//! Mistral provider driver.

use std::time::Duration;

use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use serde::Deserialize;
use serde_json::{Map, Value};
use url::Url;
use uuid::Uuid;

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, BudgetFuture, BudgetPollError, BudgetSnapshot, BudgetStatus, FailureClass,
    MistralAuthMode, ProviderConfig, ProviderDescriptor, ProviderDriver, ProviderType,
    default_classify_error, join_v1_path, now_epoch_ms, session_uuid,
};

/// Per-request timeout for Mistral budget polls.
const BUDGET_POLL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Deserialize)]
struct MistralBudgetResponse {
    #[serde(default)]
    api_budget: Option<MistralBudgetMeter>,
    #[serde(default)]
    vibe_budget: Option<MistralBudgetMeter>,
}

#[derive(Debug, Deserialize)]
struct MistralBudgetMeter {
    initial_budget: f64,
    usage_percentage: f64,
    #[serde(default)]
    reset_at: Option<String>,
    #[serde(default)]
    payg_enabled: Option<bool>,
}

/// Default `metadata.call_source` value sent for Mistral Vibe requests.
pub const DEFAULT_CALL_SOURCE: &str = "vibe_code";

/// Default `User-Agent` header sent for Mistral Vibe requests.
pub const DEFAULT_USER_AGENT: &str = "mistral-client-python/Mistral-Vibe/3.2.0";

/// Default background budget poll interval in seconds for Mistral backends.
pub const DEFAULT_BUDGET_POLL_INTERVAL_SECS: u64 = 60;

/// Provider driver for Mistral AI.
#[derive(Debug)]
pub struct MistralDriver;

impl ProviderDriver for MistralDriver {
    fn descriptor(&self) -> ProviderDescriptor {
        ProviderDescriptor {
            id: ProviderType::Mistral,
            display_name: "Mistral",
            default_base_url: Some("https://api.mistral.ai"),
            default_anthropic_base_url: None,
            supported_kinds: &[BackendKind::Openai],
            supports_budget_poll: true,
            supports_oauth_login: true,
            default_budget_poll_interval_secs: Some(DEFAULT_BUDGET_POLL_INTERVAL_SECS),
        }
    }

    fn apply_auth(&self, headers: &mut HeaderMap, ctx: &AuthContext<'_>) {
        if let Some(key) = ctx.api_key {
            let mut value = HeaderValue::try_from(format!("Bearer {key}")).expect("valid key");
            value.set_sensitive(true);
            headers.insert(header::AUTHORIZATION, value);
        }

        let affinity = ctx
            .resolved_session_uuid
            .unwrap_or_else(|| session_uuid(ctx.session_key));
        let affinity_val =
            HeaderValue::try_from(affinity.to_string()).expect("uuid is valid header value");
        headers.insert(HeaderName::from_static("x-affinity"), affinity_val);

        if let ProviderConfig::Mistral(cfg) = ctx.provider_config
            && cfg.auth_mode == MistralAuthMode::VibeLogin
        {
            let ua = cfg.user_agent.as_deref().unwrap_or(DEFAULT_USER_AGENT);
            if let Ok(ua_val) = HeaderValue::try_from(ua) {
                headers.insert(header::USER_AGENT, ua_val);
            }
        }
    }

    fn needs_body_decoration(&self, provider_config: &ProviderConfig, path: &str) -> bool {
        matches!(
            provider_config,
            ProviderConfig::Mistral(cfg) if cfg.auth_mode == MistralAuthMode::VibeLogin
        ) && matches!(path, "/v1/chat/completions" | "/v1/responses")
    }

    fn decorate_request_body(
        &self,
        body: &mut Value,
        provider_config: &ProviderConfig,
        resolved_session_uuid: Option<Uuid>,
    ) {
        let ProviderConfig::Mistral(cfg) = provider_config else {
            return;
        };
        if cfg.auth_mode != MistralAuthMode::VibeLogin {
            return;
        }
        let Some(root) = body.as_object_mut() else {
            return;
        };

        if !root.get("metadata").is_some_and(Value::is_object) {
            root.insert("metadata".to_string(), Value::Object(Map::new()));
        }
        let Some(meta) = root.get_mut("metadata").and_then(Value::as_object_mut) else {
            return;
        };

        let call_source = cfg.call_source.as_deref().unwrap_or(DEFAULT_CALL_SOURCE);
        let sess_id = resolved_session_uuid
            .unwrap_or_else(|| session_uuid(None))
            .to_string();

        meta.insert(
            "call_source".to_string(),
            Value::String(call_source.to_string()),
        );
        meta.insert(
            "call_type".to_string(),
            Value::String("main_call".to_string()),
        );
        meta.insert(
            "agent_entrypoint".to_string(),
            Value::String("programmatic".to_string()),
        );
        meta.insert(
            "client_name".to_string(),
            Value::String("vibe_programmatic".to_string()),
        );
        meta.insert(
            "agent_version".to_string(),
            Value::String("3.2.0".to_string()),
        );
        meta.insert("host_kind".to_string(), Value::String("local".to_string()));
        meta.insert("session_id".to_string(), Value::String(sess_id));

        for (k, v) in &cfg.extra_metadata {
            meta.insert(k.clone(), v.clone());
        }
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
        let ProviderConfig::Mistral(cfg) = provider_config else {
            return None;
        };
        Some(Duration::from_secs(
            cfg.budget_poll_interval_secs
                .unwrap_or(DEFAULT_BUDGET_POLL_INTERVAL_SECS),
        ))
    }

    fn fetch_budget<'a>(
        &'a self,
        client: &'a reqwest::Client,
        base_url: &'a Url,
        api_key: &'a str,
        provider_config: &'a ProviderConfig,
    ) -> Option<BudgetFuture<'a>> {
        let auth_mode = match provider_config {
            ProviderConfig::Mistral(cfg) => cfg.auth_mode,
            _ => MistralAuthMode::ApiKey,
        };
        Some(Box::pin(async move {
            let url =
                join_v1_path(base_url, "/v1/billing/budget").map_err(BudgetPollError::Transient)?;
            let resp = client
                .get(url)
                .header(header::AUTHORIZATION, format!("Bearer {api_key}"))
                .header("api-key", api_key)
                .timeout(BUDGET_POLL_TIMEOUT)
                .send()
                .await
                .map_err(|e| {
                    BudgetPollError::Transient(format!("mistral budget request failed: {e}"))
                })?;

            let status = resp.status();
            if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
                return Err(BudgetPollError::AuthExpired);
            }
            if !status.is_success() {
                return Err(BudgetPollError::Transient(format!(
                    "mistral budget endpoint returned HTTP {}",
                    status.as_u16()
                )));
            }

            let payload: MistralBudgetResponse = resp.json().await.map_err(|e| {
                BudgetPollError::Transient(format!("failed to parse mistral budget response: {e}"))
            })?;

            let meter = match auth_mode {
                MistralAuthMode::VibeLogin => payload.vibe_budget,
                MistralAuthMode::ApiKey => payload.api_budget,
            };

            let checked_at_ms = now_epoch_ms();
            let Some(meter) = meter else {
                return Ok(BudgetSnapshot {
                    status: BudgetStatus::Unknown,
                    remaining_usd: None,
                    limit_usd: None,
                    usage_pct: None,
                    payg_enabled: None,
                    reset_at: None,
                    burn_rate_usd_per_day: None,
                    estimated_depletion_at: None,
                    error: None,
                    checked_at_ms,
                });
            };

            let remaining_usd =
                meter.initial_budget * (1.0 - meter.usage_percentage / 100.0).max(0.0);
            let budget_status =
                if meter.usage_percentage >= 100.0 && meter.payg_enabled != Some(true) {
                    BudgetStatus::Exhausted
                } else {
                    BudgetStatus::Ok
                };

            Ok(BudgetSnapshot {
                status: budget_status,
                remaining_usd: Some(remaining_usd),
                limit_usd: Some(meter.initial_budget),
                usage_pct: Some(meter.usage_percentage),
                payg_enabled: meter.payg_enabled,
                reset_at: meter.reset_at,
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
                error: None,
                checked_at_ms,
            })
        }))
    }
}
