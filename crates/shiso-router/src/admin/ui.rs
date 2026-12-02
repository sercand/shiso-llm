use axum::extract::Path;
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Redirect, Response};

/// Embedded admin UI assets. Served without auth — every piece of data shown
/// comes from the Bearer-authenticated JSON API.
const INDEX_HTML: &str = include_str!("../../assets/admin/index.html");
const SHISO_CSS: &str = include_str!("../../assets/admin/shiso.css");
const APP_CSS: &str = include_str!("../../assets/admin/app.css");
const APP_JS: &str = include_str!("../../assets/admin/app.js");
const API_JS: &str = include_str!("../../assets/admin/api.js");
const STATE_JS: &str = include_str!("../../assets/admin/state.js");
const UI_JS: &str = include_str!("../../assets/admin/ui.js");
const VIEW_BACKENDS_JS: &str = include_str!("../../assets/admin/views/backends.js");
const VIEW_MODELS_JS: &str = include_str!("../../assets/admin/views/models.js");
const VIEW_GROUPS_JS: &str = include_str!("../../assets/admin/views/groups.js");
const VIEW_KEYS_JS: &str = include_str!("../../assets/admin/views/keys.js");
const VIEW_ANALYTICS_JS: &str = include_str!("../../assets/admin/views/analytics.js");
const VIEW_LOGS_JS: &str = include_str!("../../assets/admin/views/logs.js");
const VIEW_CHAT_JS: &str = include_str!("../../assets/admin/views/chat.js");

/// Served with `no-store`, which matters because the UI is embedded at
/// build time: the response otherwise carries no `Cache-Control`, `ETag`
/// or `Last-Modified`, so a browser applies its heuristic cache and can
/// keep serving the previous deploy's assets against the new binary's API.
pub(crate) async fn ui_page() -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Html(INDEX_HTML)).into_response()
}

/// Serves embedded CSS and ES module assets under `/admin/ui/{*path}`.
pub(crate) async fn ui_asset(Path(path): Path<String>) -> Response {
    let (content_type, body) = match path.as_str() {
        "shiso.css" => ("text/css; charset=utf-8", SHISO_CSS),
        "app.css" => ("text/css; charset=utf-8", APP_CSS),
        "app.js" => ("text/javascript; charset=utf-8", APP_JS),
        "api.js" => ("text/javascript; charset=utf-8", API_JS),
        "state.js" => ("text/javascript; charset=utf-8", STATE_JS),
        "ui.js" => ("text/javascript; charset=utf-8", UI_JS),
        "views/backends.js" => ("text/javascript; charset=utf-8", VIEW_BACKENDS_JS),
        "views/models.js" => ("text/javascript; charset=utf-8", VIEW_MODELS_JS),
        "views/groups.js" => ("text/javascript; charset=utf-8", VIEW_GROUPS_JS),
        "views/keys.js" => ("text/javascript; charset=utf-8", VIEW_KEYS_JS),
        "views/analytics.js" => ("text/javascript; charset=utf-8", VIEW_ANALYTICS_JS),
        "views/logs.js" => ("text/javascript; charset=utf-8", VIEW_LOGS_JS),
        "views/chat.js" => ("text/javascript; charset=utf-8", VIEW_CHAT_JS),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };

    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response()
}

pub(crate) async fn ui_redirect() -> Redirect {
    Redirect::temporary("/admin/ui")
}
