//! Mistral Vibe PKCE browser sign-in flow.
//!
//! Implements the four-step OAuth-like PKCE flow used by Mistral Vibe backends.
//! The sign-in API lives on the Mistral console, not the inference API: the
//! vibe CLI calls it `browser_auth_api_base_url` (default
//! `https://console.mistral.ai/api`), and its `sign_in_url` pages are served
//! from `https://console.mistral.ai` (`/codestral/cli/authenticate`).
//! 1. Generate a 64-byte random `code_verifier` (unpadded URL-safe base64) and
//!    its S256 `code_challenge`.
//! 2. `POST {SIGN_IN_API_BASE}/vibe/sign-in` to obtain `process_id`,
//!    `sign_in_url`, `poll_url`, and `expires_at`, strictly validating the
//!    origins of both returned URLs.
//! 3. Poll `GET <poll_url>` on a background task until completion, expiry,
//!    denial, error, or cancellation.
//! 4. Exchange the returned `exchange_token` + `code_verifier` at
//!    `POST {SIGN_IN_API_BASE}/vibe/sign-in/{process_id}/exchange`, persist
//!    the resulting API key via [`crate::catalog::set_backend_api_key`],
//!    reload routing, clear stale runtime state, and trigger a budget refresh.

use std::time::Duration;

use axum::http::StatusCode;
use base64::Engine;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use url::Url;

use crate::catalog::{self, BackendDef};
use crate::error::AppError;
use crate::providers::ProviderConfig;
use crate::providers::runtime::{LoginStatusView, poll_backend_budget};
use crate::state::AppState;

/// Base URL of the Mistral console sign-in API (vibe's
/// `browser_auth_api_base_url` default). The inference API at
/// `api.mistral.ai` does not serve `/vibe/sign-in`.
pub const DEFAULT_SIGN_IN_API_BASE: &str = "https://console.mistral.ai/api";

/// Strict production origin required for Mistral browser `sign_in_url` values
/// (the console serves the `/codestral/cli/authenticate` consent page).
pub const DEFAULT_SIGN_IN_ORIGIN: &str = "https://console.mistral.ai";

/// Per-request timeout for Mistral sign-in, poll, and exchange HTTP calls.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Number of cryptographically random bytes used to construct the PKCE verifier.
const PKCE_VERIFIER_BYTES: usize = 64;

/// Generated PKCE verifier and S256 challenge pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PkcePair {
    pub(crate) verifier: String,
    pub(crate) challenge: String,
}

/// Generates a fresh 64-byte random PKCE verifier and its S256 challenge, both
/// encoded with unpadded URL-safe base64.
pub(crate) fn generate_pkce_pair() -> PkcePair {
    let mut raw = [0u8; PKCE_VERIFIER_BYTES];
    rand::rng().fill_bytes(&mut raw);
    let verifier = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw);
    let digest = Sha256::digest(verifier.as_bytes());
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest);
    PkcePair {
        verifier,
        challenge,
    }
}

#[derive(Serialize)]
struct SignInInitRequest<'a> {
    code_challenge: &'a str,
    code_challenge_method: &'static str,
}

#[derive(Deserialize)]
struct SignInInitResponse {
    process_id: String,
    sign_in_url: String,
    poll_url: String,
    expires_at: String,
}

#[derive(Deserialize)]
struct PollResponse {
    status: String,
    #[serde(default)]
    exchange_token: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(Serialize)]
struct ExchangeRequest<'a> {
    exchange_token: &'a str,
    code_verifier: &'a str,
}

#[derive(Deserialize)]
struct ExchangeResponse {
    api_key: String,
}

struct PollTaskParams {
    state: AppState,
    backend_name: String,
    generation: u64,
    sign_in_api_base: String,
    process_id: String,
    poll_url: Url,
    code_verifier: String,
    expires_at: OffsetDateTime,
}

/// Resolves the effective sign-in API base and expected `sign_in_url` origin
/// for `backend`, honoring `MistralConfig` overrides (mirroring vibe's own
/// `browser_auth_api_base_url` / `browser_auth_base_url` pair).
///
/// Returns the API base (trailing-slash-trimmed) and the strict origin URL.
fn login_endpoints(backend: &BackendDef) -> Result<(String, Url), AppError> {
    let (api_base, origin) = match &backend.provider_config {
        ProviderConfig::Mistral(cfg) => (
            cfg.login_api_base
                .clone()
                .unwrap_or_else(|| DEFAULT_SIGN_IN_API_BASE.to_string()),
            cfg.login_sign_in_origin
                .clone()
                .unwrap_or_else(|| DEFAULT_SIGN_IN_ORIGIN.to_string()),
        ),
        _ => (
            DEFAULT_SIGN_IN_API_BASE.to_string(),
            DEFAULT_SIGN_IN_ORIGIN.to_string(),
        ),
    };
    let origin_url = Url::parse(origin.trim_end_matches('/')).map_err(|e| {
        AppError::BadRequest(format!("invalid login_sign_in_origin {origin:?}: {e}"))
    })?;
    Ok((api_base.trim_end_matches('/').to_string(), origin_url))
}

/// Starts a Mistral Vibe PKCE browser login session for `backend`, cancelling
/// any previously active login for the same backend.
///
/// # Errors
///
/// Returns [`AppError::BadRequest`] if the provider's login overrides are not
/// valid URLs, or [`AppError::BadGateway`] if the sign-in endpoint fails or
/// returns an unexpected/untrusted payload.
pub(crate) async fn start_login(
    state: &AppState,
    backend: &BackendDef,
) -> Result<LoginStatusView, AppError> {
    let (sign_in_api_base, sign_in_origin) = login_endpoints(backend)?;
    let sign_in_api_origin = Url::parse(&sign_in_api_base)
        .map_err(|e| AppError::BadRequest(format!("invalid login_api_base: {e}")))?;

    let pkce = generate_pkce_pair();
    let init_url = format!("{sign_in_api_base}/vibe/sign-in");
    let resp = state
        .http
        .post(&init_url)
        .json(&SignInInitRequest {
            code_challenge: &pkce.challenge,
            code_challenge_method: "S256",
        })
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .map_err(|e| AppError::BadGateway(format!("mistral sign-in request failed: {e}")))?;

    let status = resp.status();
    if !status.is_success() {
        return Err(AppError::BadGateway(format!(
            "mistral sign-in returned HTTP {}",
            status.as_u16()
        )));
    }

    let init: SignInInitResponse = resp
        .json()
        .await
        .map_err(|e| AppError::BadGateway(format!("invalid mistral sign-in response: {e}")))?;

    validate_process_id(&init.process_id).map_err(AppError::BadGateway)?;
    validate_origin(&init.sign_in_url, &sign_in_origin, "sign_in_url")
        .map_err(AppError::BadGateway)?;
    // `poll_url` must be served by the same sign-in API we started on.
    let poll_url = validate_origin(&init.poll_url, &sign_in_api_origin, "poll_url")
        .map_err(AppError::BadGateway)?;
    let expires_at = OffsetDateTime::parse(&init.expires_at, &Rfc3339)
        .map_err(|e| AppError::BadGateway(format!("invalid expires_at timestamp: {e}")))?;

    let generation = state.runtime.begin_login(
        &backend.name,
        init.sign_in_url.clone(),
        init.expires_at.clone(),
    );
    let initial_view = LoginStatusView::pending(init.sign_in_url, init.expires_at);

    let params = PollTaskParams {
        state: state.clone(),
        backend_name: backend.name.clone(),
        generation,
        sign_in_api_base,
        process_id: init.process_id,
        poll_url,
        code_verifier: pkce.verifier,
        expires_at,
    };
    let handle = tokio::spawn(run_login_poll_loop(params));
    state
        .runtime
        .attach_login_handle(&backend.name, generation, handle.abort_handle());

    Ok(initial_view)
}

async fn run_login_poll_loop(params: PollTaskParams) {
    let PollTaskParams {
        state,
        backend_name,
        generation,
        sign_in_api_base,
        process_id,
        poll_url,
        code_verifier,
        expires_at,
    } = params;

    let exchange_token = loop {
        if OffsetDateTime::now_utc() >= expires_at {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::expired(Some("login session expired".to_string())),
            );
            return;
        }

        let resp = match state
            .http
            .get(poll_url.clone())
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => {
                tracing::warn!(
                    backend = %backend_name,
                    error = %err,
                    "transient error polling mistral sign-in status"
                );
                tokio::time::sleep(state.runtime.login_poll_interval()).await;
                continue;
            }
        };

        let status = resp.status();
        if status == StatusCode::GONE {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::expired(Some("login session expired".to_string())),
            );
            return;
        }
        if status.is_server_error() {
            tracing::warn!(
                backend = %backend_name,
                status = status.as_u16(),
                "transient 5xx polling mistral sign-in status"
            );
            tokio::time::sleep(state.runtime.login_poll_interval()).await;
            continue;
        }
        if !status.is_success() {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::error(format!(
                    "mistral sign-in poll returned HTTP {}",
                    status.as_u16()
                )),
            );
            return;
        }

        let poll: PollResponse = match resp.json().await {
            Ok(p) => p,
            Err(err) => {
                state.runtime.finish_login(
                    &backend_name,
                    generation,
                    LoginStatusView::error(format!("invalid mistral poll response: {err}")),
                );
                return;
            }
        };

        match poll.status.as_str() {
            "pending" => {
                tokio::time::sleep(state.runtime.login_poll_interval()).await;
            }
            "completed" => match poll.exchange_token.filter(|t| !t.trim().is_empty()) {
                Some(tok) => break tok,
                None => {
                    state.runtime.finish_login(
                        &backend_name,
                        generation,
                        LoginStatusView::error(
                            "mistral sign-in completed without exchange_token".to_string(),
                        ),
                    );
                    return;
                }
            },
            "expired" => {
                state.runtime.finish_login(
                    &backend_name,
                    generation,
                    LoginStatusView::expired(poll.message),
                );
                return;
            }
            "denied" => {
                state.runtime.finish_login(
                    &backend_name,
                    generation,
                    LoginStatusView::denied(poll.message),
                );
                return;
            }
            "error" => {
                state.runtime.finish_login(
                    &backend_name,
                    generation,
                    LoginStatusView::error(
                        poll.message
                            .unwrap_or_else(|| "mistral sign-in failed".to_string()),
                    ),
                );
                return;
            }
            other => {
                state.runtime.finish_login(
                    &backend_name,
                    generation,
                    LoginStatusView::error(format!("unexpected mistral poll status: {other:?}")),
                );
                return;
            }
        }
    };

    // Step 4: Exchange the token and code_verifier for the API key.
    let exchange_url = format!("{sign_in_api_base}/vibe/sign-in/{process_id}/exchange");
    let exchange_resp = match state
        .http
        .post(&exchange_url)
        .json(&ExchangeRequest {
            exchange_token: &exchange_token,
            code_verifier: &code_verifier,
        })
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::error(format!("mistral token exchange failed: {err}")),
            );
            return;
        }
    };

    if !exchange_resp.status().is_success() {
        state.runtime.finish_login(
            &backend_name,
            generation,
            LoginStatusView::error(format!(
                "mistral token exchange returned HTTP {}",
                exchange_resp.status().as_u16()
            )),
        );
        return;
    }

    let exchanged: ExchangeResponse = match exchange_resp.json().await {
        Ok(e) => e,
        Err(err) => {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::error(format!("invalid mistral exchange response: {err}")),
            );
            return;
        }
    };

    let api_key = exchanged.api_key.trim().to_string();
    if api_key.is_empty() {
        state.runtime.finish_login(
            &backend_name,
            generation,
            LoginStatusView::error("mistral token exchange returned empty api_key".to_string()),
        );
        return;
    }

    let db = state.db.clone();
    let name_for_db = backend_name.clone();
    let persisted = tokio::task::spawn_blocking(move || {
        catalog::set_backend_api_key(&db, &name_for_db, &api_key)
    })
    .await;

    match persisted {
        Ok(Ok(true)) => {
            let state_for_reload = state.clone();
            let reloaded =
                tokio::task::spawn_blocking(move || state_for_reload.reload_routing()).await;
            match reloaded {
                Ok(Ok(())) => {
                    state.runtime.clear_backend_state(&backend_name);
                    state.runtime.finish_login(
                        &backend_name,
                        generation,
                        LoginStatusView::completed(),
                    );
                    if let Some(resolved) = state.routing().resolved_backend(&backend_name).cloned()
                    {
                        let state_for_budget = state.clone();
                        tokio::spawn(async move {
                            let _ = poll_backend_budget(&state_for_budget, &resolved).await;
                        });
                    }
                }
                Ok(Err(err)) => {
                    state.runtime.finish_login(
                        &backend_name,
                        generation,
                        LoginStatusView::error(format!(
                            "failed to reload routing after login: {err}"
                        )),
                    );
                }
                Err(err) => {
                    state.runtime.finish_login(
                        &backend_name,
                        generation,
                        LoginStatusView::error(format!("routing reload task panicked: {err}")),
                    );
                }
            }
        }
        Ok(Ok(false)) => {
            // Backend was deleted while login was in flight; do not reload or
            // touch runtime state.
            tracing::info!(
                backend = %backend_name,
                "discarding mistral login result because backend was deleted"
            );
        }
        Ok(Err(err)) => {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::error(format!("failed to persist api key: {err}")),
            );
        }
        Err(err) => {
            state.runtime.finish_login(
                &backend_name,
                generation,
                LoginStatusView::error(format!("database write task panicked: {err}")),
            );
        }
    }
}

/// Validates that `url_str` parses as a URL and shares the exact scheme, host,
/// and port (`Origin`) of `expected_origin`.
pub(crate) fn validate_origin(
    url_str: &str,
    expected_origin: &Url,
    label: &str,
) -> Result<Url, String> {
    let parsed = Url::parse(url_str).map_err(|e| format!("invalid {label}: {e}"))?;
    if parsed.origin() != expected_origin.origin() {
        return Err(format!(
            "{label} origin {} does not match expected origin {}",
            parsed.origin().ascii_serialization(),
            expected_origin.origin().ascii_serialization(),
        ));
    }
    Ok(parsed)
}

/// Ensures `process_id` is non-empty and safe to interpolate as a single URL
/// path segment.
pub(crate) fn validate_process_id(process_id: &str) -> Result<(), String> {
    if process_id.is_empty()
        || process_id.contains('/')
        || process_id.contains('\\')
        || process_id.contains('?')
        || process_id.contains('#')
        || process_id.contains("..")
    {
        return Err(format!("invalid mistral process_id: {process_id:?}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_pair_generates_valid_s256_challenge() {
        let pair = generate_pkce_pair();
        // 64 bytes encoded as unpadded base64url is ceil(64 * 4 / 3) = 86 chars.
        assert_eq!(pair.verifier.len(), 86);
        assert!(!pair.verifier.contains('='));
        assert!(!pair.challenge.contains('='));

        let expected =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(&pair.verifier));
        assert_eq!(pair.challenge, expected);

        let pair2 = generate_pkce_pair();
        assert_ne!(pair.verifier, pair2.verifier);
    }

    #[test]
    fn origin_validation_rejects_mismatched_hosts_and_schemes() {
        let sign_in_origin = Url::parse(DEFAULT_SIGN_IN_ORIGIN).unwrap();
        assert!(
            validate_origin(
                "https://console.mistral.ai/codestral/cli/authenticate?process_id=1",
                &sign_in_origin,
                "sign_in_url"
            )
            .is_ok()
        );
        assert!(
            validate_origin(
                "http://console.mistral.ai/codestral/cli/authenticate",
                &sign_in_origin,
                "sign_in_url"
            )
            .is_err()
        );
        assert!(
            validate_origin(
                "https://api.mistral.ai/vibe/sign-in",
                &sign_in_origin,
                "sign_in_url"
            )
            .is_err()
        );
        assert!(
            validate_origin(
                "https://console.mistral.ai.evil.example/codestral/cli/authenticate",
                &sign_in_origin,
                "sign_in_url"
            )
            .is_err()
        );

        // `poll_url` is validated against the console sign-in API origin.
        let sign_in_api = Url::parse(DEFAULT_SIGN_IN_API_BASE).unwrap();
        assert!(
            validate_origin(
                "https://console.mistral.ai/api/vibe/sign-in/poll/abc",
                &sign_in_api,
                "poll_url"
            )
            .is_ok()
        );
        assert!(
            validate_origin("https://api.mistral.ai/vibe/poll", &sign_in_api, "poll_url").is_err()
        );
    }

    #[test]
    fn process_id_validation_rejects_path_traversal() {
        assert!(validate_process_id("proc-123_abc").is_ok());
        assert!(validate_process_id("").is_err());
        assert!(validate_process_id("../other").is_err());
        assert!(validate_process_id("a/b").is_err());
        assert!(validate_process_id("a?b=c").is_err());
    }
}
