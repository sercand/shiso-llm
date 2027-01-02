//! Admin API handlers. Everything here sits behind
//! `auth::require_admin_token`; the JSON surface is complete enough to
//! power an external UI (see also `assets/admin/`).

mod active;
mod backends;
mod groups;
pub(crate) mod keys;
pub(crate) mod logs;
mod models;
mod playground;
mod ui;
pub(crate) mod usage;

pub(crate) use active::list_active;
pub(crate) use backends::{
    cancel_backend_login, create_backend, delete_backend, get_backend, get_backend_login_status,
    list_backends, list_providers, refresh_backend_budget, start_backend_login, update_backend,
};
pub(crate) use groups::{create_group, delete_group, get_group, list_groups, replace_group};
pub(crate) use keys::{
    create_token, delete_token, get_token, list_tokens, regenerate_token, update_token,
};
/// Shared with `active`, which formats the same epoch-millis clock.
pub(crate) use logs::ms_to_rfc3339;
pub(crate) use logs::{get_log, list_logs};
pub(crate) use models::{create_model, delete_model, get_model, list_models, replace_model};
pub(crate) use playground::playground;
pub(crate) use ui::{ui_asset, ui_page, ui_redirect};
pub(crate) use usage::{backend_usage, model_usage, usage_summary};
