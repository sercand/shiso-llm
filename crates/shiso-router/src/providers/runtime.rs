//! Per-backend mutable runtime state (auth status, budget snapshots, rate-limit
//! cooldowns) and in-memory session/response affinity pinning.

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::balancer::Backend;
use crate::catalog::BackendDef;
use crate::providers::{BudgetPollError, BudgetSnapshot, BudgetStatus, ProviderType, now_epoch_ms};
use crate::state::AppState;

/// Interval at which the background budget poller wakes to check due backends.
const BUDGET_POLLER_TICK: Duration = Duration::from_secs(5);

/// Maximum number of entries retained in each affinity map before evicting the
/// oldest entry.
const MAX_AFFINITY_ENTRIES: usize = 10_000;

/// Initial rate-limit backoff duration in seconds on the first HTTP 429.
const BASE_RATE_LIMIT_BACKOFF_SECS: u64 = 15;

/// Ceiling for exponential rate-limit backoff in seconds.
const MAX_RATE_LIMIT_BACKOFF_SECS: u64 = 60;

/// Default interval between Mistral PKCE login status polls in milliseconds.
const DEFAULT_LOGIN_POLL_INTERVAL_MS: u64 = 3_000;

/// Lifecycle state of an interactive OAuth login flow for a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoginState {
    /// No login flow is active.
    #[default]
    Idle,
    /// Login flow is awaiting user approval in the browser.
    Pending,
    /// Login flow succeeded and credentials were persisted.
    Completed,
    /// Login flow expired before the user completed sign-in.
    Expired,
    /// User or upstream denied the login request.
    Denied,
    /// Login flow terminated due to an error.
    Error,
}

/// Admin API snapshot of a backend's interactive OAuth login flow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginStatusView {
    /// Current login lifecycle state.
    pub status: LoginState,
    /// Browser URL the operator should open to approve sign-in, when pending.
    pub sign_in_url: Option<String>,
    /// RFC3339 UTC timestamp when the sign-in session expires, when pending.
    pub expires_at: Option<String>,
    /// Error or failure detail, if any.
    pub error: Option<String>,
}

impl LoginStatusView {
    /// Returns the default idle status view.
    pub fn idle() -> Self {
        Self {
            status: LoginState::Idle,
            sign_in_url: None,
            expires_at: None,
            error: None,
        }
    }

    /// Returns a pending status view with the browser sign-in URL and expiry.
    pub fn pending(sign_in_url: String, expires_at: String) -> Self {
        Self {
            status: LoginState::Pending,
            sign_in_url: Some(sign_in_url),
            expires_at: Some(expires_at),
            error: None,
        }
    }

    /// Returns a completed status view.
    pub fn completed() -> Self {
        Self {
            status: LoginState::Completed,
            sign_in_url: None,
            expires_at: None,
            error: None,
        }
    }

    /// Returns an expired status view with an optional detail message.
    pub fn expired(error: Option<String>) -> Self {
        Self {
            status: LoginState::Expired,
            sign_in_url: None,
            expires_at: None,
            error,
        }
    }

    /// Returns a denied status view with an optional detail message.
    pub fn denied(error: Option<String>) -> Self {
        Self {
            status: LoginState::Denied,
            sign_in_url: None,
            expires_at: None,
            error,
        }
    }

    /// Returns an error status view with a detail message.
    pub fn error(message: String) -> Self {
        Self {
            status: LoginState::Error,
            sign_in_url: None,
            expires_at: None,
            error: Some(message),
        }
    }
}

#[derive(Debug)]
struct LoginSession {
    generation: u64,
    status: LoginStatusView,
    cancel_handle: Option<tokio::task::AbortHandle>,
}

#[derive(Debug, Default)]
struct LoginStore {
    next_gen: u64,
    sessions: HashMap<String, LoginSession>,
}

/// Authentication health of a backend as reported by the admin API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthStatus {
    /// Credentials are present (or not required) and have not been rejected.
    Ok,
    /// Provider requires credentials, but none are configured.
    MissingKey,
    /// Upstream rejected the configured credentials with HTTP 401.
    Expired,
}

/// Admin API snapshot of a backend's live runtime state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendRuntimeView {
    /// Current authentication status.
    pub auth_status: AuthStatus,
    /// Most recent budget snapshot, if any.
    pub budget: Option<BudgetSnapshot>,
    /// RFC3339 UTC timestamp when an active rate-limit cooldown ends, if any.
    pub cooldown_until: Option<String>,
}

/// Whether a backend can currently serve a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eligibility {
    /// Backend is healthy and eligible for routing.
    Eligible,
    /// Backend is temporarily rate-limited until the given instant.
    Cooldown(Instant),
    /// Backend is excluded from routing for the given static reason.
    Excluded(&'static str),
}

#[derive(Debug, Default)]
struct BackendRuntimeState {
    auth_expired: bool,
    budget: Option<BudgetSnapshot>,
    cooldown_until: Option<Instant>,
    consecutive_429s: u32,
}

#[derive(Debug)]
struct AffinityEntry<V> {
    value: V,
    expires_at: Instant,
    seq: u64,
}

/// Bounded FIFO-evicting map with per-entry TTL.
///
/// Re-pinning an existing key refreshes both its TTL and its recency sequence
/// number so eviction always drops the oldest (least-recently-pinned) entry.
#[derive(Debug)]
struct BoundedTtlMap<K, V> {
    ttl: Duration,
    capacity: usize,
    next_seq: u64,
    entries: HashMap<K, AffinityEntry<V>>,
    order: VecDeque<(u64, K)>,
}

impl<K: Eq + Hash + Clone, V: Clone> BoundedTtlMap<K, V> {
    fn new(ttl: Duration, capacity: usize) -> Self {
        Self {
            ttl,
            capacity,
            next_seq: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn insert(&mut self, key: K, value: V, now: Instant) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.entries.insert(
            key.clone(),
            AffinityEntry {
                value,
                expires_at: now + self.ttl,
                seq,
            },
        );
        self.order.push_back((seq, key));

        while self.entries.len() > self.capacity {
            let Some((old_seq, old_key)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&old_key).is_some_and(|e| e.seq == old_seq) {
                self.entries.remove(&old_key);
            }
        }

        // Prevent stale re-pin markers from growing `order` without bound.
        if self.order.len() > self.capacity.saturating_mul(2) {
            self.order
                .retain(|(s, k)| self.entries.get(k).is_some_and(|e| e.seq == *s));
        }
    }

    fn get(&mut self, key: &K, now: Instant) -> Option<V> {
        let valid = self.entries.get(key).is_some_and(|e| e.expires_at > now);
        if valid {
            self.entries.get(key).map(|e| e.value.clone())
        } else {
            self.entries.remove(key);
            None
        }
    }

    fn retain_values(&mut self, mut predicate: impl FnMut(&V) -> bool) {
        self.entries.retain(|_, entry| predicate(&entry.value));
    }
}

#[derive(Debug)]
struct SessionAffinity {
    sessions: BoundedTtlMap<(String, String), String>,
    responses: BoundedTtlMap<String, (String, Option<String>)>,
}

impl SessionAffinity {
    fn new(ttl: Duration) -> Self {
        Self {
            sessions: BoundedTtlMap::new(ttl, MAX_AFFINITY_ENTRIES),
            responses: BoundedTtlMap::new(ttl, MAX_AFFINITY_ENTRIES),
        }
    }
}

/// Mutable per-backend health, budget, cooldown, login, and session affinity state.
#[derive(Debug)]
pub struct ProviderRuntime {
    backends: RwLock<HashMap<String, BackendRuntimeState>>,
    affinity: Mutex<SessionAffinity>,
    logins: Mutex<LoginStore>,
    login_poll_interval_ms: AtomicU64,
}

impl ProviderRuntime {
    /// Creates a new runtime store with the given session affinity TTL.
    pub fn new(session_ttl: Duration) -> Self {
        Self {
            backends: RwLock::new(HashMap::new()),
            affinity: Mutex::new(SessionAffinity::new(session_ttl)),
            logins: Mutex::new(LoginStore::default()),
            login_poll_interval_ms: AtomicU64::new(DEFAULT_LOGIN_POLL_INTERVAL_MS),
        }
    }

    /// Returns the configured polling interval for Mistral PKCE login flows.
    pub fn login_poll_interval(&self) -> Duration {
        Duration::from_millis(self.login_poll_interval_ms.load(Ordering::Relaxed))
    }

    /// Overrides the polling interval for Mistral PKCE login flows (primarily for tests).
    pub fn set_login_poll_interval(&self, interval: Duration) {
        let ms = interval.as_millis().clamp(1, u128::from(u64::MAX)) as u64;
        self.login_poll_interval_ms.store(ms, Ordering::Relaxed);
    }

    /// Returns the current interactive login status for `backend`.
    pub fn login_status(&self, backend: &str) -> LoginStatusView {
        self.logins
            .lock()
            .expect("runtime logins lock poisoned")
            .sessions
            .get(backend)
            .map_or_else(LoginStatusView::idle, |s| s.status.clone())
    }

    /// Starts a new pending login session for `backend`, aborting any prior
    /// in-flight login task, and returns its monotonic generation token.
    pub fn begin_login(&self, backend: &str, sign_in_url: String, expires_at: String) -> u64 {
        let mut store = self.logins.lock().expect("runtime logins lock poisoned");
        if let Some(prev) = store.sessions.remove(backend)
            && let Some(handle) = prev.cancel_handle
        {
            handle.abort();
        }
        store.next_gen = store.next_gen.wrapping_add(1);
        let generation = store.next_gen;
        store.sessions.insert(
            backend.to_string(),
            LoginSession {
                generation,
                status: LoginStatusView::pending(sign_in_url, expires_at),
                cancel_handle: None,
            },
        );
        generation
    }

    /// Attaches the background polling task's abort handle to an active login
    /// session if it still matches `generation`; otherwise aborts `handle`.
    pub fn attach_login_handle(
        &self,
        backend: &str,
        generation: u64,
        handle: tokio::task::AbortHandle,
    ) {
        let mut store = self.logins.lock().expect("runtime logins lock poisoned");
        if let Some(session) = store.sessions.get_mut(backend)
            && session.generation == generation
        {
            session.cancel_handle = Some(handle);
            return;
        }
        handle.abort();
    }

    /// Records the terminal status of a login session if it still matches `generation`.
    pub fn finish_login(&self, backend: &str, generation: u64, status: LoginStatusView) {
        let mut store = self.logins.lock().expect("runtime logins lock poisoned");
        if let Some(session) = store.sessions.get_mut(backend)
            && session.generation == generation
        {
            session.status = status;
            session.cancel_handle = None;
        }
    }

    /// Cancels any active login session for `backend`, aborting its polling task,
    /// and returns [`LoginStatusView::idle`].
    pub fn cancel_login(&self, backend: &str) -> LoginStatusView {
        let mut store = self.logins.lock().expect("runtime logins lock poisoned");
        if let Some(prev) = store.sessions.remove(backend)
            && let Some(handle) = prev.cancel_handle
        {
            handle.abort();
        }
        LoginStatusView::idle()
    }

    /// Evaluates whether `backend` is eligible to serve a request at `now`.
    pub fn eligibility(&self, backend: &Backend, now: Instant) -> Eligibility {
        let has_key = backend.api_key.as_deref().is_some_and(|k| !k.is_empty());
        if requires_key(backend.provider_type) && !has_key {
            return Eligibility::Excluded("missing key");
        }

        let map = self
            .backends
            .read()
            .expect("runtime backends lock poisoned");
        let Some(state) = map.get(&backend.name) else {
            return Eligibility::Eligible;
        };

        if state.auth_expired {
            return Eligibility::Excluded("auth expired");
        }
        if state
            .budget
            .as_ref()
            .is_some_and(|b| b.status == BudgetStatus::Exhausted)
        {
            return Eligibility::Excluded("budget exhausted");
        }
        if let Some(until) = state.cooldown_until
            && until > now
        {
            return Eligibility::Cooldown(until);
        }

        Eligibility::Eligible
    }

    /// Builds the admin API runtime view for `backend` at `now`.
    pub fn view(&self, backend: &BackendDef, now: Instant) -> BackendRuntimeView {
        let has_key = backend.api_key.as_deref().is_some_and(|k| !k.is_empty())
            || backend
                .api_key_env
                .as_deref()
                .is_some_and(|e| !e.is_empty());

        let map = self
            .backends
            .read()
            .expect("runtime backends lock poisoned");
        let state = map.get(&backend.name);

        let auth_status = if requires_key(backend.provider_type) && !has_key {
            AuthStatus::MissingKey
        } else if state.is_some_and(|s| s.auth_expired) {
            AuthStatus::Expired
        } else {
            AuthStatus::Ok
        };

        let budget = state.and_then(|s| s.budget.clone());
        let cooldown_until = state
            .and_then(|s| s.cooldown_until)
            .filter(|&until| until > now)
            .map(|until| format_cooldown_until(until, now));

        BackendRuntimeView {
            auth_status,
            budget,
            cooldown_until,
        }
    }

    /// Records a successful response from `backend`, clearing consecutive 429
    /// counts and any active cooldown.
    pub fn record_success(&self, backend: &str) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        if let Some(state) = map.get_mut(backend) {
            state.consecutive_429s = 0;
            state.cooldown_until = None;
        }
    }

    /// Records an upstream rate-limit (HTTP 429) for `backend` and returns the
    /// applied cooldown duration.
    ///
    /// Uses exponential backoff (`15s * 2^(n-1)`, capped at `60s`), overridden
    /// by `retry_after` when provided by the upstream.
    pub fn record_rate_limit(
        &self,
        backend: &str,
        retry_after: Option<Duration>,
        now: Instant,
    ) -> Duration {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        let state = map.entry(backend.to_string()).or_default();
        state.consecutive_429s = state.consecutive_429s.saturating_add(1);
        let shift = state.consecutive_429s.saturating_sub(1).min(2);
        let backoff = Duration::from_secs(
            (BASE_RATE_LIMIT_BACKOFF_SECS << shift).min(MAX_RATE_LIMIT_BACKOFF_SECS),
        );
        let delay = retry_after.unwrap_or(backoff);
        state.cooldown_until = Some(now + delay);
        delay
    }

    /// Marks `backend` as having an exhausted budget.
    pub fn record_budget_exhausted(&self, backend: &str) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        let state = map.entry(backend.to_string()).or_default();
        let checked_at_ms = now_epoch_ms();
        match &mut state.budget {
            Some(snap) => {
                snap.status = BudgetStatus::Exhausted;
                snap.checked_at_ms = checked_at_ms;
            }
            None => {
                state.budget = Some(BudgetSnapshot {
                    status: BudgetStatus::Exhausted,
                    remaining_usd: None,
                    limit_usd: None,
                    usage_pct: None,
                    payg_enabled: None,
                    reset_at: None,
                    error: None,
                    checked_at_ms,
                });
            }
        }
    }

    /// Replaces the stored budget snapshot for `backend`.
    pub fn set_budget(&self, backend: &str, snapshot: BudgetSnapshot) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        map.entry(backend.to_string()).or_default().budget = Some(snapshot);
    }

    /// Marks `backend`'s credentials as expired after an upstream HTTP 401.
    pub fn mark_auth_expired(&self, backend: &str) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        map.entry(backend.to_string()).or_default().auth_expired = true;
    }

    /// Returns whether `backend` is currently marked as having expired credentials.
    pub fn is_auth_expired(&self, backend: &str) -> bool {
        self.backends
            .read()
            .expect("runtime backends lock poisoned")
            .get(backend)
            .is_some_and(|s| s.auth_expired)
    }

    /// Returns the most recent budget snapshot recorded for `backend`, if any.
    pub fn budget(&self, backend: &str) -> Option<BudgetSnapshot> {
        self.backends
            .read()
            .expect("runtime backends lock poisoned")
            .get(backend)
            .and_then(|s| s.budget.clone())
    }

    /// Clears all mutable runtime state for `backend` (e.g. after credential
    /// rotation or OAuth login completion).
    pub fn clear_backend_state(&self, backend: &str) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        map.remove(backend);
    }

    /// Removes runtime state, login sessions, and affinity pins for any backend not present in `keep`.
    pub fn prune_backends(&self, keep: &HashSet<String>) {
        self.backends
            .write()
            .expect("runtime backends lock poisoned")
            .retain(|name, _| keep.contains(name));

        {
            let mut store = self.logins.lock().expect("runtime logins lock poisoned");
            let removed: Vec<String> = store
                .sessions
                .keys()
                .filter(|name| !keep.contains(*name))
                .cloned()
                .collect();
            for name in removed {
                if let Some(session) = store.sessions.remove(&name)
                    && let Some(handle) = session.cancel_handle
                {
                    handle.abort();
                }
            }
        }

        let mut affinity = self
            .affinity
            .lock()
            .expect("runtime affinity lock poisoned");
        affinity.sessions.retain_values(|b| keep.contains(b));
        affinity.responses.retain_values(|(b, _)| keep.contains(b));
    }

    /// Looks up a pinned backend for `(model, session_key)` if still within TTL.
    pub fn lookup_session(&self, model: &str, session_key: &str, now: Instant) -> Option<String> {
        let key = (model.to_string(), session_key.to_string());
        self.affinity
            .lock()
            .expect("runtime affinity lock poisoned")
            .sessions
            .get(&key, now)
    }

    /// Looks up a pinned `(backend_name, optional_session_key)` for `response_id`
    /// if still within TTL.
    pub fn lookup_response(
        &self,
        response_id: &str,
        now: Instant,
    ) -> Option<(String, Option<String>)> {
        let key = response_id.to_string();
        self.affinity
            .lock()
            .expect("runtime affinity lock poisoned")
            .responses
            .get(&key, now)
    }

    /// Pins `(model, session_key)` to `backend` starting at `now`.
    pub fn pin_session(&self, model: &str, session_key: &str, backend: &str, now: Instant) {
        self.affinity
            .lock()
            .expect("runtime affinity lock poisoned")
            .sessions
            .insert(
                (model.to_string(), session_key.to_string()),
                backend.to_string(),
                now,
            );
    }

    /// Pins `response_id` to `backend` (and optional `session_key`) starting at `now`.
    pub fn pin_response(
        &self,
        response_id: &str,
        backend: &str,
        session_key: Option<&str>,
        now: Instant,
    ) {
        self.affinity
            .lock()
            .expect("runtime affinity lock poisoned")
            .responses
            .insert(
                response_id.to_string(),
                (backend.to_string(), session_key.map(str::to_string)),
                now,
            );
    }
}

/// Polls the upstream budget for `backend`, updates `state.runtime`, and
/// returns the recorded [`BudgetSnapshot`].
///
/// Returns `None` if `backend` has no configured API key or its provider driver
/// does not support budget polling.
pub async fn poll_backend_budget(state: &AppState, backend: &Backend) -> Option<BudgetSnapshot> {
    let api_key = backend.api_key.as_deref().filter(|k| !k.is_empty())?;
    let fut = backend.provider_type.driver().fetch_budget(
        &state.http,
        &backend.base_url,
        api_key,
        &backend.provider_config,
    )?;

    let snapshot = match fut.await {
        Ok(snap) => snap,
        Err(BudgetPollError::AuthExpired) => {
            tracing::warn!(
                backend = %backend.name,
                provider = %backend.provider_type,
                "budget poll rejected credentials; marking backend auth_expired"
            );
            state.runtime.mark_auth_expired(&backend.name);
            BudgetSnapshot {
                status: BudgetStatus::Error,
                remaining_usd: None,
                limit_usd: None,
                usage_pct: None,
                payg_enabled: None,
                reset_at: None,
                error: Some(BudgetPollError::AuthExpired.to_string()),
                checked_at_ms: now_epoch_ms(),
            }
        }
        Err(BudgetPollError::Transient(msg)) => {
            tracing::warn!(
                backend = %backend.name,
                provider = %backend.provider_type,
                error = %msg,
                "transient budget poll error"
            );
            // Preserve an existing `Exhausted` status (e.g. set immediately on
            // an upstream 402) so a transient poll failure does not re-enable
            // an exhausted backend.
            let was_exhausted = state
                .runtime
                .budget(&backend.name)
                .is_some_and(|b| b.status == BudgetStatus::Exhausted);
            BudgetSnapshot {
                status: if was_exhausted {
                    BudgetStatus::Exhausted
                } else {
                    BudgetStatus::Error
                },
                remaining_usd: None,
                limit_usd: None,
                usage_pct: None,
                payg_enabled: None,
                reset_at: None,
                error: Some(msg),
                checked_at_ms: now_epoch_ms(),
            }
        }
    };

    state.runtime.set_budget(&backend.name, snapshot.clone());
    Some(snapshot)
}

/// Spawns the background budget polling task that periodically refreshes
/// budgets for all budget-capable backends with configured credentials.
///
/// The caller should abort the returned handle during graceful shutdown.
pub fn spawn_budget_poller(state: AppState) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut last_polled: HashMap<String, Instant> = HashMap::new();
        let mut ticker = tokio::time::interval(BUDGET_POLLER_TICK);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            ticker.tick().await;
            let routing = state.routing();
            let now = Instant::now();

            let live_names: HashSet<&str> = routing
                .resolved_backends()
                .map(|b| b.name.as_str())
                .collect();
            last_polled.retain(|name, _| live_names.contains(name.as_str()));

            let mut due = Vec::new();
            for backend in routing.resolved_backends() {
                let Some(interval) = backend
                    .provider_type
                    .driver()
                    .budget_poll_interval(&backend.provider_config)
                else {
                    continue;
                };
                let has_key = backend.api_key.as_deref().is_some_and(|k| !k.is_empty());
                if !has_key || state.runtime.is_auth_expired(&backend.name) {
                    continue;
                }
                let is_due = last_polled
                    .get(&backend.name)
                    .is_none_or(|prev| now.saturating_duration_since(*prev) >= interval);
                if is_due {
                    due.push(Arc::clone(backend));
                }
            }

            for backend in due {
                last_polled.insert(backend.name.clone(), Instant::now());
                let _ = poll_backend_budget(&state, &backend).await;
            }
        }
    })
}

fn requires_key(provider_type: ProviderType) -> bool {
    provider_type != ProviderType::Generic
}

fn format_cooldown_until(until: Instant, now: Instant) -> String {
    let remaining = until.saturating_duration_since(now);
    let wall = SystemTime::now() + remaining;
    let ms = wall
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64;
    crate::admin::logs::ms_to_rfc3339(ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use url::Url;

    use crate::catalog::{BackendKind, SchedulingClass};
    use crate::providers::{
        BudgetStatus, MistralAuthMode, MistralConfig, ProviderConfig, ProviderType,
    };

    fn test_backend(
        name: &str,
        provider_type: ProviderType,
        provider_config: ProviderConfig,
        api_key: Option<&str>,
    ) -> Backend {
        Backend {
            name: name.to_string(),
            kinds: vec![BackendKind::Openai],
            base_url: Url::parse("https://example.com").expect("valid url"),
            anthropic_base_url: None,
            api_key: api_key.map(str::to_string),
            anthropic_version: "2023-06-01".to_string(),
            inject_usage: true,
            class: SchedulingClass::Unrestricted,
            group: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type,
            provider_config,
        }
    }

    fn test_backend_def(
        name: &str,
        provider_type: ProviderType,
        provider_config: ProviderConfig,
        api_key: Option<&str>,
    ) -> BackendDef {
        BackendDef {
            name: name.to_string(),
            kinds: vec![BackendKind::Openai],
            base_url: "https://example.com".to_string(),
            anthropic_base_url: None,
            api_key: api_key.map(str::to_string),
            api_key_env: None,
            anthropic_version: None,
            inject_usage: true,
            scheduling_class: SchedulingClass::Unrestricted,
            exclusive_group_id: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type,
            provider_config,
        }
    }

    #[test]
    fn eligibility_rules() {
        let rt = ProviderRuntime::new(Duration::from_secs(3600));
        let now = Instant::now();

        // missing_key on mistral vibe_login -> Excluded("missing key")
        let mistral_vibe_no_key = test_backend(
            "mistral-vibe",
            ProviderType::Mistral,
            ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            None,
        );
        assert_eq!(
            rt.eligibility(&mistral_vibe_no_key, now),
            Eligibility::Excluded("missing key")
        );
        let mistral_vibe_def_no_key = test_backend_def(
            "mistral-vibe",
            ProviderType::Mistral,
            ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            None,
        );
        assert_eq!(
            rt.view(&mistral_vibe_def_no_key, now).auth_status,
            AuthStatus::MissingKey
        );

        // generic with no key -> Eligible
        let generic_no_key = test_backend(
            "local",
            ProviderType::Generic,
            ProviderConfig::Generic,
            None,
        );
        assert_eq!(rt.eligibility(&generic_no_key, now), Eligibility::Eligible);

        // auth_expired -> Excluded("auth expired")
        let mistral_with_key = test_backend(
            "mistral-ok",
            ProviderType::Mistral,
            ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            Some("secret-token"),
        );
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Eligible
        );
        rt.mark_auth_expired("mistral-ok");
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Excluded("auth expired")
        );
        let mistral_def_with_key = test_backend_def(
            "mistral-ok",
            ProviderType::Mistral,
            ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            Some("secret-token"),
        );
        assert_eq!(
            rt.view(&mistral_def_with_key, now).auth_status,
            AuthStatus::Expired
        );
        rt.clear_backend_state("mistral-ok");
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Eligible
        );

        // BudgetStatus::Exhausted -> Excluded("budget exhausted")
        rt.set_budget(
            "mistral-ok",
            BudgetSnapshot {
                status: BudgetStatus::Exhausted,
                remaining_usd: Some(0.0),
                limit_usd: Some(10.0),
                usage_pct: Some(100.0),
                payg_enabled: Some(false),
                reset_at: None,
                error: None,
                checked_at_ms: 1_700_000_000_000,
            },
        );
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Excluded("budget exhausted")
        );
        rt.clear_backend_state("mistral-ok");
        rt.record_budget_exhausted("mistral-ok");
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Excluded("budget exhausted")
        );
        rt.clear_backend_state("mistral-ok");

        // active cooldown -> Cooldown(until); after cooldown passes -> Eligible
        let delay = rt.record_rate_limit("mistral-ok", None, now);
        let expected_until = now + delay;
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Cooldown(expected_until)
        );
        assert!(rt.view(&mistral_def_with_key, now).cooldown_until.is_some());
        assert_eq!(
            rt.eligibility(&mistral_with_key, expected_until),
            Eligibility::Eligible
        );
        assert!(
            rt.view(&mistral_def_with_key, expected_until)
                .cooldown_until
                .is_none()
        );

        // prune_backends removes entries not in keep set
        rt.mark_auth_expired("mistral-ok");
        let keep: HashSet<String> = ["other".to_string()].into_iter().collect();
        rt.prune_backends(&keep);
        assert_eq!(
            rt.eligibility(&mistral_with_key, now),
            Eligibility::Eligible
        );
    }

    #[test]
    fn rate_limit_backoff_and_reset() {
        let rt = ProviderRuntime::new(Duration::from_secs(3600));
        let now = Instant::now();

        assert_eq!(
            rt.record_rate_limit("b", None, now),
            Duration::from_secs(15)
        );
        assert_eq!(
            rt.record_rate_limit("b", None, now),
            Duration::from_secs(30)
        );
        assert_eq!(
            rt.record_rate_limit("b", None, now),
            Duration::from_secs(60)
        );
        assert_eq!(
            rt.record_rate_limit("b", None, now),
            Duration::from_secs(60)
        );

        // retry_after overrides exponential backoff
        assert_eq!(
            rt.record_rate_limit("b", Some(Duration::from_secs(5)), now),
            Duration::from_secs(5)
        );

        // record_success resets backoff to 15s
        rt.record_success("b");
        assert_eq!(
            rt.record_rate_limit("b", None, now),
            Duration::from_secs(15)
        );
    }

    #[test]
    fn session_affinity_ttl_and_capacity() {
        let ttl = Duration::from_secs(60);
        let rt = ProviderRuntime::new(ttl);
        let t0 = Instant::now();

        // Pin persists within TTL
        rt.pin_session("m", "sess-1", "backend-a", t0);
        assert_eq!(
            rt.lookup_session("m", "sess-1", t0 + Duration::from_secs(30)),
            Some("backend-a".to_string())
        );

        // Updates to latest backend on re-pin
        rt.pin_session("m", "sess-1", "backend-b", t0 + Duration::from_secs(30));
        assert_eq!(
            rt.lookup_session("m", "sess-1", t0 + Duration::from_secs(59)),
            Some("backend-b".to_string())
        );

        // Expires after TTL from last pin
        assert_eq!(
            rt.lookup_session("m", "sess-1", t0 + Duration::from_secs(90)),
            None
        );

        // pin_response / lookup_response returns (backend, session_key)
        rt.pin_response("resp-1", "backend-a", Some("sess-1"), t0);
        assert_eq!(
            rt.lookup_response("resp-1", t0 + Duration::from_secs(10)),
            Some(("backend-a".to_string(), Some("sess-1".to_string())))
        );
        rt.pin_response("resp-2", "backend-b", None, t0);
        assert_eq!(
            rt.lookup_response("resp-2", t0 + Duration::from_secs(10)),
            Some(("backend-b".to_string(), None))
        );
        assert_eq!(
            rt.lookup_response("resp-1", t0 + Duration::from_secs(60)),
            None
        );

        // Evicts oldest entry when capacity (10,000) is exceeded
        let rt_cap = ProviderRuntime::new(ttl);
        for i in 0..10_000usize {
            rt_cap.pin_session("m", &format!("k-{i}"), "backend-a", t0);
        }
        assert_eq!(
            rt_cap.lookup_session("m", "k-0", t0),
            Some("backend-a".to_string())
        );
        rt_cap.pin_session("m", "k-10000", "backend-a", t0);
        assert_eq!(rt_cap.lookup_session("m", "k-0", t0), None);
        assert_eq!(
            rt_cap.lookup_session("m", "k-1", t0),
            Some("backend-a".to_string())
        );
        assert_eq!(
            rt_cap.lookup_session("m", "k-10000", t0),
            Some("backend-a".to_string())
        );
    }
}
