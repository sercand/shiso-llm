//! HTTP router that proxies LLM API requests to third-party or local backends.

#![expect(
    clippy::pedantic,
    clippy::unwrap_used,
    reason = "imported router crate uses standard idioms and internal lock unwraps"
)]

/// Access log for every inbound request.
pub(crate) mod access;
/// Active in-flight requests.
pub(crate) mod active;
/// Admin API and UI endpoints.
pub(crate) mod admin;
/// Client authentication middleware.
pub(crate) mod auth;
/// Smooth weighted round-robin load balancing.
pub(crate) mod balancer;
/// Catalog definitions and SQLite persistence.
pub mod catalog;
/// Command line interface.
pub mod cli;
/// Client-authenticated child key management (`/v1/keys/*`).
pub(crate) mod client_keys;
/// Configuration file format and loading.
pub mod config;
/// Conversation identity for requests whose client names no session.
pub(crate) mod conversation;
/// Application error types.
pub(crate) mod error;
/// fal.ai image request and response conversion.
pub(crate) mod fal;
/// The pictures, mask and markup of an image request, for converting targets.
pub(crate) mod image_inputs;
/// Serialized API-key changes, shared by the admin and client routes.
pub(crate) mod key_changes;
/// Rate and usage limits.
pub(crate) mod limits;
/// Request logging and analytics sink.
pub mod logging;
/// Model listing endpoint.
pub(crate) mod models_endpoint;
/// Multipart body parser for transcription requests.
pub(crate) mod multipart;
/// Typed upstream provider drivers and configuration.
pub mod providers;
/// Request proxy handler and upstream dispatch.
pub(crate) mod proxy;
/// Runware image request and response conversion.
pub(crate) mod runware;
/// Fair queuing and gang scheduling.
pub(crate) mod sched;
/// Shared application state.
pub mod state;
/// Tee stream observing upstream response bytes.
pub(crate) mod tee;
/// API key database and token cache.
pub mod tokens;
/// Request tracing.
pub(crate) mod trace;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{get, post};

use crate::state::AppState;

/// The main listener: proxy routes, plus the admin surface when no
/// separate `admin_listen` is configured.
pub fn build_router(state: AppState) -> Router {
    // route_layer (not layer) keeps auth off the router's fallback, so
    // unmatched paths are a plain 404 rather than 401.
    // Each endpoint is also served without the `/v1` prefix, for clients
    // configured with a base URL that already ends in `/v1`; the handler
    // canonicalizes the path back to the `/v1` form.
    let proxy_routes = Router::new()
        .route("/v1/chat/completions", post(proxy::proxy_handler))
        .route("/v1/responses", post(proxy::proxy_handler))
        .route("/v1/v1/responses", post(proxy::proxy_handler))
        .route("/v1/responses/input_tokens", post(proxy::proxy_handler))
        .route("/v1/v1/responses/input_tokens", post(proxy::proxy_handler))
        .route("/v1/embeddings", post(proxy::proxy_handler))
        .route("/v1/audio/transcriptions", post(proxy::proxy_handler))
        .route("/v1/messages", post(proxy::proxy_handler))
        .route("/v1/v1/messages", post(proxy::proxy_handler))
        .route("/v1/messages/count_tokens", post(proxy::proxy_handler))
        .route("/v1/v1/messages/count_tokens", post(proxy::proxy_handler))
        .route("/v1/decisions", post(proxy::proxy_handler))
        .route("/v1/systemone", post(proxy::proxy_handler))
        .route("/v1/images/generations", post(proxy::proxy_handler))
        .route("/v1/images", post(proxy::proxy_handler))
        .route("/v1/images/edits", post(proxy::proxy_handler))
        .route("/v1/3d/generations", post(proxy::proxy_handler))
        .route("/v1/models", get(models_endpoint::list_models))
        .route("/v1/v1/models", get(models_endpoint::list_models))
        .route("/chat/completions", post(proxy::proxy_handler))
        .route("/responses", post(proxy::proxy_handler))
        .route("/responses/input_tokens", post(proxy::proxy_handler))
        .route("/embeddings", post(proxy::proxy_handler))
        .route("/audio/transcriptions", post(proxy::proxy_handler))
        .route("/messages", post(proxy::proxy_handler))
        .route("/messages/count_tokens", post(proxy::proxy_handler))
        .route("/decisions", post(proxy::proxy_handler))
        .route("/systemone", post(proxy::proxy_handler))
        .route("/images/generations", post(proxy::proxy_handler))
        .route("/images", post(proxy::proxy_handler))
        .route("/images/edits", post(proxy::proxy_handler))
        .route("/3d/generations", post(proxy::proxy_handler))
        .route("/models", get(models_endpoint::list_models))
        .route(
            "/v1/keys",
            post(client_keys::create_child_key).get(client_keys::list_child_keys),
        )
        .route("/v1/keys/usage", get(client_keys::keys_usage))
        .route("/v1/keys/models", get(client_keys::keys_models))
        .route(
            "/v1/keys/{id}",
            get(client_keys::get_child_key)
                .patch(client_keys::update_child_key)
                .delete(client_keys::delete_child_key),
        )
        // `self` cannot shadow a key: ids are UUIDs.
        .route(
            "/v1/keys/self/regenerate",
            post(client_keys::regenerate_self),
        )
        .route(
            "/v1/keys/{id}/regenerate",
            post(client_keys::regenerate_child_key),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_client_token,
        ));

    let mut app = Router::new().merge(proxy_routes);
    if state.admin_on_main {
        app = app
            .merge(admin_routes(state.clone()))
            .merge(admin_ui_routes());
    }
    app.route("/healthz", get(|| async { "ok" }))
        .fallback(access::unknown_endpoint)
        .layer(DefaultBodyLimit::max(state.max_body_bytes))
        .layer(middleware::from_fn(access::log_request))
        .with_state(state)
}

/// The dedicated admin listener used when `admin_listen` is configured;
/// serves only the admin surface (plus its own healthz). The merge into a
/// fresh Router keeps the auth layer off the fallback, so unknown paths
/// get a plain 404 instead of 401.
pub fn build_admin_router(state: AppState) -> Router {
    Router::new()
        .merge(admin_routes(state.clone()))
        .merge(admin_ui_routes())
        .route("/healthz", get(|| async { "ok" }))
        .fallback(access::unknown_endpoint)
        .layer(DefaultBodyLimit::max(state.max_body_bytes))
        .layer(middleware::from_fn(access::log_request))
        .with_state(state)
}

/// The UI page itself is unauthenticated (it contains no data); everything
/// it renders comes from the Bearer-authenticated API.
fn admin_ui_routes() -> Router<AppState> {
    Router::new()
        .route("/admin", get(admin::ui_redirect))
        .route("/admin/ui", get(admin::ui_page))
        .route("/admin/ui/{*path}", get(admin::ui_asset))
}

/// Runs the router with the given command-line arguments.
///
/// # Errors
///
/// Fails if the configuration cannot be loaded, the database cannot be opened,
/// or a network listener cannot be bound.
pub async fn run(args: cli::RouterArgs) -> anyhow::Result<()> {
    let cfg = config::Config::load_with(&args.config, &args.overrides())
        .map_err(|e| anyhow::anyhow!("loading config from {}: {e}", args.config.display()))?;

    let db = tokens::Db::open(&cfg.sqlite_path)?;
    let (log_sink, log_writer) = logging::start_writer(db.clone());
    let state = AppState::from_config(&cfg, db, log_sink)?;
    let app = build_router(state.clone());

    let listener = tokio::net::TcpListener::bind(cfg.listen)
        .await
        .map_err(|e| anyhow::anyhow!("failed to bind {}: {e}", cfg.listen))?;
    let routing = state.routing();
    tracing::info!(
        listen = %cfg.listen,
        models = routing.models.len(),
        backends = routing.backends.len(),
        admin = %cfg.admin_listen.map_or_else(|| "shared".to_string(), |a| a.to_string()),
        "shiso-router listening"
    );

    let main_srv = axum::serve(listener, app).with_graceful_shutdown(async {
        shutdown_signal().await;
        tracing::info!("shutting down");
    });

    let serve_result = if let Some(admin_addr) = cfg.admin_listen {
        let admin_app = build_admin_router(state.clone());
        let admin_listener = tokio::net::TcpListener::bind(admin_addr)
            .await
            .map_err(|e| anyhow::anyhow!("failed to bind admin listener {admin_addr}: {e}"))?;
        let budget_poller = providers::runtime::spawn_budget_poller(state.clone());
        let admin_srv =
            axum::serve(admin_listener, admin_app).with_graceful_shutdown(shutdown_signal());
        let res = tokio::try_join!(main_srv, admin_srv)
            .map(|_| ())
            .map_err(|e| anyhow::anyhow!("server error: {e}"));
        budget_poller.abort();
        res
    } else {
        let budget_poller = providers::runtime::spawn_budget_poller(state.clone());
        let res = main_srv
            .await
            .map_err(|e| anyhow::anyhow!("server error: {e}"));
        budget_poller.abort();
        res
    };

    drop(state);
    let _ = log_writer.await;

    serve_result
}

/// Resolves on the first interrupt or termination signal.
///
/// Service managers and container runtimes stop a process with SIGTERM. Both
/// signals have to drain the same way, or a routine stop would skip the log
/// writer's flush and lose the rows still buffered in it.
#[cfg(unix)]
async fn shutdown_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = match signal(SignalKind::terminate()) {
        Ok(stream) => stream,
        Err(error) => {
            tracing::warn!(%error, "SIGTERM could not be listened for; interrupt still works");
            let _ = tokio::signal::ctrl_c().await;
            return;
        }
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
    }
}

/// Resolves on the first interrupt.
#[cfg(not(unix))]
async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
fn admin_routes(state: AppState) -> Router<AppState> {
    Router::new()
        .route(
            "/admin/tokens",
            post(admin::create_token).get(admin::list_tokens),
        )
        .route(
            "/admin/tokens/{id}",
            get(admin::get_token)
                .patch(admin::update_token)
                .delete(admin::delete_token),
        )
        .route(
            "/admin/tokens/{id}/regenerate",
            post(admin::regenerate_token),
        )
        .route(
            "/admin/models",
            get(admin::list_models).post(admin::create_model),
        )
        .route(
            "/admin/models/{name}",
            get(admin::get_model)
                .put(admin::replace_model)
                .delete(admin::delete_model),
        )
        .route("/admin/models/{name}/usage", get(admin::model_usage))
        .route("/admin/providers", get(admin::list_providers))
        .route(
            "/admin/backends",
            get(admin::list_backends).post(admin::create_backend),
        )
        .route(
            "/admin/backends/{name}",
            get(admin::get_backend)
                .patch(admin::update_backend)
                .delete(admin::delete_backend),
        )
        .route(
            "/admin/backends/{name}/login/start",
            post(admin::start_backend_login),
        )
        .route(
            "/admin/backends/{name}/login/status",
            get(admin::get_backend_login_status),
        )
        .route(
            "/admin/backends/{name}/login/cancel",
            post(admin::cancel_backend_login),
        )
        .route(
            "/admin/backends/{name}/refresh-budget",
            post(admin::refresh_backend_budget),
        )
        .route("/admin/backends/{name}/usage", get(admin::backend_usage))
        .route(
            "/admin/groups",
            get(admin::list_groups).post(admin::create_group),
        )
        .route(
            "/admin/groups/{id}",
            get(admin::get_group)
                .put(admin::replace_group)
                .delete(admin::delete_group),
        )
        .route("/admin/playground", post(admin::playground))
        .route("/admin/active", get(admin::list_active))
        .route("/admin/logs", get(admin::list_logs))
        .route("/admin/logs/{id}", get(admin::get_log))
        .route("/admin/usage", get(admin::usage_summary))
        .route_layer(middleware::from_fn_with_state(
            state,
            auth::require_admin_token,
        ))
}
