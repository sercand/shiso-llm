//! OpenRouter provider driver.

use std::time::Duration;

use axum::http::{HeaderMap, StatusCode, header};
use serde::Deserialize;
use url::Url;

use crate::catalog::BackendKind;
use crate::providers::{
    AuthContext, BudgetFuture, BudgetPollError, BudgetSnapshot, BudgetStatus, FailureClass,
    ProviderConfig, ProviderDescriptor, ProviderDriver, ProviderType, apply_standard_auth,
    default_classify_error, join_v1_path, now_epoch_ms,
};

/// Per-request timeout for OpenRouter budget polls.
const BUDGET_POLL_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Deserialize)]
struct OpenRouterKeyResponse {
    data: OpenRouterKeyData,
}

#[derive(Debug, Deserialize)]
struct OpenRouterKeyData {
    #[serde(default)]
    limit: Option<f64>,
    #[serde(default)]
    limit_remaining: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterCreditsResponse {
    data: OpenRouterCreditsData,
}

#[derive(Debug, Deserialize)]
struct OpenRouterCreditsData {
    #[serde(default)]
    total_credits: Option<f64>,
    #[serde(default)]
    total_usage: Option<f64>,
}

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
            default_anthropic_base_url: None,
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

    fn fetch_budget<'a>(
        &'a self,
        client: &'a reqwest::Client,
        base_url: &'a Url,
        api_key: &'a str,
        _provider_config: &'a ProviderConfig,
    ) -> Option<BudgetFuture<'a>> {
        Some(Box::pin(async move {
            let key_url = join_v1_path(base_url, "/v1/key").map_err(BudgetPollError::Transient)?;
            let credits_url =
                join_v1_path(base_url, "/v1/credits").map_err(BudgetPollError::Transient)?;
            let auth_header = format!("Bearer {api_key}");

            let key_resp = client
                .get(key_url)
                .header(header::AUTHORIZATION, &auth_header)
                .timeout(BUDGET_POLL_TIMEOUT)
                .send()
                .await
                .map_err(|e| {
                    BudgetPollError::Transient(format!("openrouter /key request failed: {e}"))
                })?;

            let key_status = key_resp.status();
            if key_status == StatusCode::UNAUTHORIZED {
                return Err(BudgetPollError::AuthExpired);
            }
            if !key_status.is_success() {
                return Err(BudgetPollError::Transient(format!(
                    "openrouter /key returned HTTP {}",
                    key_status.as_u16()
                )));
            }

            let key_payload: OpenRouterKeyResponse = key_resp.json().await.map_err(|e| {
                BudgetPollError::Transient(format!("failed to parse openrouter /key response: {e}"))
            })?;

            let credits_resp = client
                .get(credits_url)
                .header(header::AUTHORIZATION, &auth_header)
                .timeout(BUDGET_POLL_TIMEOUT)
                .send()
                .await
                .map_err(|e| {
                    BudgetPollError::Transient(format!("openrouter /credits request failed: {e}"))
                })?;

            let credits_status = credits_resp.status();
            let (credits_total, account_remaining) = if credits_status == StatusCode::FORBIDDEN {
                // Inference-only keys are forbidden on /credits; rely on /key alone.
                (None, None)
            } else if credits_status == StatusCode::UNAUTHORIZED {
                return Err(BudgetPollError::AuthExpired);
            } else if !credits_status.is_success() {
                return Err(BudgetPollError::Transient(format!(
                    "openrouter /credits returned HTTP {}",
                    credits_status.as_u16()
                )));
            } else {
                let credits_payload: OpenRouterCreditsResponse =
                    credits_resp.json().await.map_err(|e| {
                        BudgetPollError::Transient(format!(
                            "failed to parse openrouter /credits response: {e}"
                        ))
                    })?;
                let rem = match (
                    credits_payload.data.total_credits,
                    credits_payload.data.total_usage,
                ) {
                    (Some(total), Some(usage)) => Some((total - usage).max(0.0)),
                    _ => None,
                };
                (credits_payload.data.total_credits, rem)
            };

            let remaining_usd = match (key_payload.data.limit_remaining, account_remaining) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };

            let status = match remaining_usd {
                None => BudgetStatus::Unknown,
                Some(r) if r <= 0.0 => BudgetStatus::Exhausted,
                Some(_) => BudgetStatus::Ok,
            };

            let limit_usd = key_payload.data.limit.or(credits_total);
            let usage_pct = match (limit_usd, remaining_usd) {
                (Some(limit), Some(rem)) if limit > 0.0 => {
                    Some(((1.0 - rem / limit) * 100.0).clamp(0.0, 100.0))
                }
                _ => None,
            };

            Ok(BudgetSnapshot {
                status,
                remaining_usd,
                limit_usd,
                usage_pct,
                payg_enabled: None,
                reset_at: None,
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
                error: None,
                checked_at_ms: now_epoch_ms(),
            })
        }))
    }
}
