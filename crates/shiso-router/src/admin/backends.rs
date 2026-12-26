//! Backend CRUD. Every mutation writes the database and then rebuilds the
//! routing snapshot, so changes take effect without a restart. Stored API
//! keys are never echoed back — responses carry `has_api_key` instead.

use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use serde::{Deserialize, Deserializer};

use crate::catalog::{
    self, BackendDef, BackendView, DeleteBackend, SchedulingClass, default_budget_reset_interval,
    default_inject_usage,
};
use crate::config::BackendKind;
use crate::error::AppError;
use crate::limits::ResetInterval;
use crate::providers::{
    BudgetSnapshot, LoginStatusView, MistralAuthMode, ProviderConfig, ProviderDescriptor,
    ProviderType, mistral_login, poll_backend_budget,
};
use crate::state::AppState;

use super::keys::blocking;

fn default_provider_config_json() -> serde_json::Value {
    serde_json::json!({})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateBackendRequest {
    pub name: String,
    #[serde(default)]
    pub kinds: Option<Vec<BackendKind>>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub anthropic_base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub anthropic_version: Option<String>,
    #[serde(default = "default_inject_usage")]
    pub inject_usage: bool,
    #[serde(default)]
    pub scheduling_class: SchedulingClass,
    #[serde(default)]
    pub exclusive_group_id: Option<String>,
    #[serde(default)]
    pub max_concurrency: Option<u32>,
    #[serde(default)]
    pub max_tokens_cap: Option<i64>,
    #[serde(default)]
    pub tok_s_estimate: Option<f64>,
    #[serde(default)]
    pub provider_type: ProviderType,
    #[serde(default = "default_provider_config_json")]
    pub provider_config: serde_json::Value,
    #[serde(default)]
    pub budget_limit_usd: Option<f64>,
    #[serde(default = "default_budget_reset_interval")]
    pub budget_reset_interval: ResetInterval,
}

/// PATCH body: absent field = leave unchanged, `null` = clear (for the
/// nullable fields), value = set. Setting one key source clears the other,
/// keeping the at-most-one-of invariant.
#[expect(
    clippy::option_option,
    reason = "outer None is absent field, inner None is explicit null"
)]
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct UpdateBackendRequest {
    pub kinds: Option<Vec<BackendKind>>,
    pub base_url: Option<String>,
    #[serde(deserialize_with = "some_option")]
    pub anthropic_base_url: Option<Option<String>>,
    #[serde(deserialize_with = "some_option")]
    pub api_key: Option<Option<String>>,
    #[serde(deserialize_with = "some_option")]
    pub api_key_env: Option<Option<String>>,
    #[serde(deserialize_with = "some_option")]
    pub anthropic_version: Option<Option<String>>,
    pub inject_usage: Option<bool>,
    pub scheduling_class: Option<SchedulingClass>,
    #[serde(deserialize_with = "some_option")]
    pub exclusive_group_id: Option<Option<String>>,
    #[serde(deserialize_with = "some_option")]
    pub max_concurrency: Option<Option<u32>>,
    #[serde(deserialize_with = "some_option")]
    pub max_tokens_cap: Option<Option<i64>>,
    #[serde(deserialize_with = "some_option")]
    pub tok_s_estimate: Option<Option<f64>>,
    /// Provider type. Immutable once set to a non-`generic` provider; a
    /// `generic` backend may be migrated one-way to a typed provider.
    pub provider_type: Option<ProviderType>,
    pub provider_config: Option<serde_json::Value>,
    #[serde(deserialize_with = "some_option")]
    pub budget_limit_usd: Option<Option<f64>>,
    pub budget_reset_interval: Option<ResetInterval>,
}

#[expect(
    clippy::option_option,
    reason = "outer None is absent field, inner None is explicit null"
)]
/// Distinguishes an absent field (outer None) from an explicit null (inner None).
fn some_option<'de, D, T>(d: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Some(Option::<T>::deserialize(d)?))
}

fn backend_view(state: &AppState, def: &BackendDef) -> BackendView {
    def.view_with_runtime(state.runtime.view(def, Instant::now()))
}

/// Whether an OpenCode Go backend is used past its limits; `None` for any
/// other provider.
fn opencode_go_use_balance(cfg: &ProviderConfig) -> Option<bool> {
    match cfg {
        ProviderConfig::OpencodeGo(go) => Some(go.use_balance),
        _ => None,
    }
}

fn mistral_auth_mode(cfg: &ProviderConfig) -> Option<MistralAuthMode> {
    match cfg {
        ProviderConfig::Mistral(m) => Some(m.auth_mode),
        _ => None,
    }
}

pub(crate) async fn list_providers() -> Json<Vec<ProviderDescriptor>> {
    Json(
        ProviderType::all()
            .iter()
            .map(|pt| pt.driver().descriptor())
            .collect(),
    )
}

pub(crate) async fn list_backends(State(state): State<AppState>) -> Json<Vec<BackendView>> {
    let now = Instant::now();
    Json(
        state
            .routing()
            .backends
            .iter()
            .map(|b| b.view_with_runtime(state.runtime.view(b, now)))
            .collect(),
    )
}

pub(crate) async fn get_backend(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<BackendView>, AppError> {
    state
        .routing()
        .backends
        .iter()
        .find(|b| b.name == name)
        .map(|b| Json(backend_view(&state, b)))
        .ok_or(AppError::NotFound)
}

pub(crate) async fn create_backend(
    State(state): State<AppState>,
    Json(req): Json<CreateBackendRequest>,
) -> Result<(StatusCode, Json<BackendView>), AppError> {
    let provider_config = ProviderConfig::from_json(req.provider_type, &req.provider_config)
        .map_err(AppError::BadRequest)?;
    let descriptor = req.provider_type.driver().descriptor();

    let custom_base_url = blank_to_none(req.base_url);
    let uses_default_host = custom_base_url.is_none();
    let base_url = match custom_base_url {
        Some(url) => url,
        None => descriptor
            .default_base_url
            .map(str::to_string)
            .ok_or_else(|| {
                AppError::BadRequest("base_url is required for generic backends".to_string())
            })?,
    };

    let kinds = match req.kinds {
        Some(kinds) => kinds,
        None if req.provider_type != ProviderType::Generic => descriptor.supported_kinds.to_vec(),
        None => {
            return Err(AppError::BadRequest(
                "kinds is required for generic backends".to_string(),
            ));
        }
    };

    // Only alongside the default `base_url`: a backend pointed at another
    // host must not have its key sent to the provider's production URL.
    let anthropic_base_url = blank_to_none(req.anthropic_base_url).or_else(|| {
        (uses_default_host && kinds.contains(&BackendKind::Anthropic))
            .then_some(descriptor.default_anthropic_base_url)
            .flatten()
            .map(str::to_string)
    });

    let def = BackendDef {
        name: req.name.trim().to_string(),
        kinds,
        base_url,
        anthropic_base_url,
        api_key: blank_to_none(req.api_key),
        api_key_env: blank_to_none(req.api_key_env),
        anthropic_version: blank_to_none(req.anthropic_version),
        inject_usage: req.inject_usage,
        scheduling_class: req.scheduling_class,
        exclusive_group_id: blank_to_none(req.exclusive_group_id),
        max_concurrency: req.max_concurrency,
        max_tokens_cap: req.max_tokens_cap,
        tok_s_estimate: req.tok_s_estimate,
        provider_type: req.provider_type,
        provider_config,
        budget_limit_usd: req.budget_limit_usd,
        budget_reset_interval: req.budget_reset_interval,
    };
    validate(&state, &def)?;

    let db = state.db.clone();
    let def_clone = def.clone();
    if !blocking(move || catalog::insert_backend(&db, &def_clone)).await? {
        return Err(AppError::Conflict(format!(
            "backend {:?} already exists",
            def.name
        )));
    }
    reload(&state).await?;
    if def.budget_limit_usd.is_some() {
        let db = state.db.clone();
        let runtime = Arc::clone(&state.runtime);
        let def_seed = def.clone();
        blocking(move || {
            runtime.seed_local_budgets(&db, &[def_seed], time::OffsetDateTime::now_utc())
        })
        .await?;
    }
    Ok((StatusCode::CREATED, Json(backend_view(&state, &def))))
}

pub(crate) async fn update_backend(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(req): Json<UpdateBackendRequest>,
) -> Result<Json<BackendView>, AppError> {
    let mut def = state
        .routing()
        .backends
        .iter()
        .find(|b| b.name == name)
        .cloned()
        .ok_or(AppError::NotFound)?;

    let mut auth_changed = false;
    let mut budget_changed = false;
    let mut limit_policy_changed = false;
    let mut provider_migrated = false;

    if let Some(requested_type) = req.provider_type
        && requested_type != def.provider_type
    {
        if def.provider_type != ProviderType::Generic {
            return Err(AppError::BadRequest(format!(
                "backend {name:?}: provider_type can only be migrated from generic (cannot change from {} to {})",
                def.provider_type, requested_type
            )));
        }
        def.provider_type = requested_type;
        def.provider_config = ProviderConfig::default_for(requested_type);
        auth_changed = true;
        provider_migrated = true;
    }

    if let Some(kinds) = req.kinds {
        def.kinds = kinds;
    }
    if let Some(base_url) = req.base_url {
        def.base_url = base_url.trim().to_string();
    }
    if let Some(url) = req.anthropic_base_url {
        def.anthropic_base_url = blank_to_none(url);
    }
    if let Some(api_key) = req.api_key {
        def.api_key = blank_to_none(api_key);
        if def.api_key.is_some() {
            def.api_key_env = None;
        }
        auth_changed = true;
    }
    if let Some(api_key_env) = req.api_key_env {
        def.api_key_env = blank_to_none(api_key_env);
        if def.api_key_env.is_some() {
            def.api_key = None;
        }
        auth_changed = true;
    }
    if let Some(version) = req.anthropic_version {
        def.anthropic_version = blank_to_none(version);
    }
    if let Some(inject) = req.inject_usage {
        def.inject_usage = inject;
    }
    if let Some(class) = req.scheduling_class {
        def.scheduling_class = class;
    }
    if let Some(group) = req.exclusive_group_id {
        def.exclusive_group_id = blank_to_none(group);
    }
    if let Some(v) = req.max_concurrency {
        def.max_concurrency = v;
    }
    if let Some(v) = req.max_tokens_cap {
        def.max_tokens_cap = v;
    }
    if let Some(v) = req.tok_s_estimate {
        def.tok_s_estimate = v;
    }
    if let Some(raw_config) = req.provider_config {
        let new_config = ProviderConfig::from_json(def.provider_type, &raw_config)
            .map_err(AppError::BadRequest)?;
        if mistral_auth_mode(&def.provider_config) != mistral_auth_mode(&new_config) {
            auth_changed = true;
        }
        limit_policy_changed =
            opencode_go_use_balance(&def.provider_config) != opencode_go_use_balance(&new_config);
        def.provider_config = new_config;
    }
    if let Some(limit) = req.budget_limit_usd
        && def.budget_limit_usd != limit
    {
        def.budget_limit_usd = limit;
        budget_changed = true;
    }
    if let Some(interval) = req.budget_reset_interval
        && def.budget_reset_interval != interval
    {
        def.budget_reset_interval = interval;
        budget_changed = true;
    }
    validate(&state, &def)?;
    if provider_migrated {
        let routing = state.routing();
        let updated_backends: Vec<BackendDef> = routing
            .backends
            .iter()
            .map(|b| {
                if b.name == def.name {
                    def.clone()
                } else {
                    b.clone()
                }
            })
            .collect();
        for model in &routing.models {
            if model.targets.iter().any(|t| t.backend == def.name) {
                catalog::validate_model(model, &updated_backends).map_err(AppError::BadRequest)?;
            }
        }
    }

    let db = state.db.clone();
    let def_clone = def.clone();
    if !blocking(move || catalog::update_backend(&db, &def_clone)).await? {
        return Err(AppError::NotFound);
    }
    reload(&state).await?;
    if auth_changed {
        state.runtime.cancel_login(&name);
        state.runtime.clear_backend_state(&name);
    }
    // The snapshot's status was decided under the old limit policy. Waiting
    // for the next poll would go on spending balance after an opt-out.
    if (auth_changed || limit_policy_changed)
        && let Some(resolved) = state.routing().resolved_backend(&name).cloned()
        && resolved.api_key.as_deref().is_some_and(|k| !k.is_empty())
        && resolved
            .provider_type
            .driver()
            .descriptor()
            .supports_budget_poll
    {
        let state_for_budget = state.clone();
        tokio::spawn(async move {
            let _ = poll_backend_budget(&state_for_budget, &resolved).await;
        });
    }
    if budget_changed {
        let db = state.db.clone();
        let runtime = Arc::clone(&state.runtime);
        let def_seed = def.clone();
        blocking(move || {
            runtime.seed_local_budgets(&db, &[def_seed], time::OffsetDateTime::now_utc())
        })
        .await?;
    }
    Ok(Json(backend_view(&state, &def)))
}

pub(crate) async fn delete_backend(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<StatusCode, AppError> {
    let db = state.db.clone();
    let name_clone = name.clone();
    match blocking(move || catalog::delete_backend(&db, &name_clone)).await? {
        DeleteBackend::Deleted => {
            state.runtime.cancel_login(&name);
            reload(&state).await?;
            Ok(StatusCode::NO_CONTENT)
        }
        DeleteBackend::Missing => Err(AppError::NotFound),
        DeleteBackend::InUse(models) => Err(AppError::Conflict(format!(
            "backend {name:?} is still used by model(s): {}",
            models.join(", ")
        ))),
    }
}

pub(crate) async fn start_backend_login(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<LoginStatusView>, AppError> {
    let def = state
        .routing()
        .backends
        .iter()
        .find(|b| b.name == name)
        .cloned()
        .ok_or(AppError::NotFound)?;

    let is_vibe_login = def.provider_type == ProviderType::Mistral
        && matches!(
            def.provider_config,
            ProviderConfig::Mistral(ref cfg) if cfg.auth_mode == MistralAuthMode::VibeLogin
        );
    if !is_vibe_login {
        return Err(AppError::BadRequest(format!(
            "backend {name:?} does not use mistral vibe_login auth mode"
        )));
    }

    let view = mistral_login::start_login(&state, &def).await?;
    Ok(Json(view))
}

pub(crate) async fn get_backend_login_status(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<LoginStatusView>, AppError> {
    if !state.routing().backends.iter().any(|b| b.name == name) {
        return Err(AppError::NotFound);
    }
    Ok(Json(state.runtime.login_status(&name)))
}

pub(crate) async fn cancel_backend_login(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<LoginStatusView>, AppError> {
    if !state.routing().backends.iter().any(|b| b.name == name) {
        return Err(AppError::NotFound);
    }
    Ok(Json(state.runtime.cancel_login(&name)))
}

pub(crate) async fn refresh_backend_budget(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<BudgetSnapshot>, AppError> {
    let backend = state
        .routing()
        .resolved_backend(&name)
        .cloned()
        .ok_or(AppError::NotFound)?;

    if !backend
        .provider_type
        .driver()
        .descriptor()
        .supports_budget_poll
    {
        return Err(AppError::BadRequest(format!(
            "provider {} does not support budget polling",
            backend.provider_type
        )));
    }
    if backend.api_key.as_deref().is_none_or(str::is_empty) {
        return Err(AppError::BadRequest(format!(
            "backend {name:?} has no API key configured"
        )));
    }

    let snapshot = poll_backend_budget(&state, &backend).await.ok_or_else(|| {
        AppError::BadRequest(format!(
            "budget polling is unavailable for backend {name:?}"
        ))
    })?;
    Ok(Json(snapshot))
}

/// Structural validation plus an eager check that a referenced environment
/// variable actually exists — a typo there would only surface as a broken
/// route later.
fn validate(state: &AppState, def: &BackendDef) -> Result<(), AppError> {
    catalog::validate_backend(def, &state.routing().group_ids()).map_err(AppError::BadRequest)?;
    def.resolved_api_key()
        .map_err(|e| AppError::BadRequest(e.to_string()))?;
    Ok(())
}

fn blank_to_none(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

pub(crate) async fn reload(state: &AppState) -> Result<(), AppError> {
    let state = state.clone();
    blocking(move || state.reload_routing()).await
}
