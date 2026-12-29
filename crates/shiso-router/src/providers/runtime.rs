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
use crate::limits::{ResetInterval, window_start_ms};
use crate::providers::{BudgetPollError, BudgetSnapshot, BudgetStatus, ProviderType, now_epoch_ms};
use crate::state::AppState;
use crate::tokens::Db;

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

#[derive(Debug, Clone, Copy)]
struct LocalBudgetState {
    window_start_ms: i64,
    spent_usd: f64,
    first_spend_ms: Option<i64>,
}

#[derive(Debug, Default)]
struct BackendRuntimeState {
    auth_expired: bool,
    budget: Option<BudgetSnapshot>,
    local_budget: Option<LocalBudgetState>,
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
    mistral_sign_in_api_base: RwLock<Option<String>>,
}

impl ProviderRuntime {
    /// Creates a new runtime store with the given session affinity TTL.
    pub fn new(session_ttl: Duration) -> Self {
        Self {
            backends: RwLock::new(HashMap::new()),
            affinity: Mutex::new(SessionAffinity::new(session_ttl)),
            logins: Mutex::new(LoginStore::default()),
            login_poll_interval_ms: AtomicU64::new(DEFAULT_LOGIN_POLL_INTERVAL_MS),
            mistral_sign_in_api_base: RwLock::new(None),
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

    /// Returns the configured Mistral console sign-in API base URL, falling
    /// back to [`crate::providers::mistral_login::DEFAULT_SIGN_IN_API_BASE`].
    pub fn mistral_sign_in_api_base(&self) -> String {
        self.mistral_sign_in_api_base
            .read()
            .expect("mistral sign-in base lock poisoned")
            .clone()
            .unwrap_or_else(|| {
                crate::providers::mistral_login::DEFAULT_SIGN_IN_API_BASE.to_string()
            })
    }

    /// Overrides the Mistral console sign-in API base URL (primarily for tests).
    pub fn set_mistral_sign_in_api_base(&self, base_url: impl Into<String>) {
        *self
            .mistral_sign_in_api_base
            .write()
            .expect("mistral sign-in base lock poisoned") = Some(base_url.into());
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
        self.eligibility_at(backend, now, time::OffsetDateTime::now_utc())
    }

    /// Evaluates whether `backend` is eligible to serve a request at monotonic
    /// instant `now` and UTC wall-clock time `wall_now`.
    pub fn eligibility_at(
        &self,
        backend: &Backend,
        now: Instant,
        wall_now: time::OffsetDateTime,
    ) -> Eligibility {
        let has_key = backend.api_key.as_deref().is_some_and(|k| !k.is_empty());
        if requires_key(backend.provider_type) && !has_key {
            return Eligibility::Excluded("missing key");
        }

        let map = self
            .backends
            .read()
            .expect("runtime backends lock poisoned");
        let state = map.get(&backend.name);

        if state.is_some_and(|s| s.auth_expired) {
            return Eligibility::Excluded("auth expired");
        }
        let local = backend.budget_limit_usd.map(|limit| {
            local_budget_snapshot(
                limit,
                backend.budget_reset_interval,
                state.and_then(|s| s.local_budget.as_ref()),
                wall_now,
            )
        });
        let effective = combine_budgets(state.and_then(|s| s.budget.as_ref()), local);
        if effective.is_some_and(|b| b.status == BudgetStatus::Exhausted) {
            return Eligibility::Excluded("budget exhausted");
        }
        if let Some(until) = state.and_then(|s| s.cooldown_until)
            && until > now
        {
            return Eligibility::Cooldown(until);
        }

        Eligibility::Eligible
    }

    /// Builds the admin API runtime view for `backend` at `now`.
    pub fn view(&self, backend: &BackendDef, now: Instant) -> BackendRuntimeView {
        self.view_at(backend, now, time::OffsetDateTime::now_utc())
    }

    /// Builds the admin API runtime view for `backend` at monotonic instant
    /// `now` and UTC wall-clock time `wall_now`.
    pub fn view_at(
        &self,
        backend: &BackendDef,
        now: Instant,
        wall_now: time::OffsetDateTime,
    ) -> BackendRuntimeView {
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

        let local = backend.budget_limit_usd.map(|limit| {
            local_budget_snapshot(
                limit,
                backend.budget_reset_interval,
                state.and_then(|s| s.local_budget.as_ref()),
                wall_now,
            )
        });
        let budget = combine_budgets(state.and_then(|s| s.budget.as_ref()), local);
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

    /// Seeds current-window local spend from `request_logs` for every backend
    /// in `backends` that has `budget_limit_usd` configured, and clears local
    /// spend state for any backend in `backends` without a local limit.
    ///
    /// # Errors
    ///
    /// Returns an error if querying SQLite fails.
    pub fn seed_local_budgets(
        &self,
        db: &Db,
        backends: &[BackendDef],
        now: time::OffsetDateTime,
    ) -> anyhow::Result<()> {
        let mut seeded: Vec<(String, Option<LocalBudgetState>)> =
            Vec::with_capacity(backends.len());
        for b in backends {
            if b.budget_limit_usd.is_some() {
                let start_ms = window_start_ms(b.budget_reset_interval, now);
                let (spent_usd, first_spend_ms): (f64, Option<i64>) = db.with_read(|conn| {
                    let row = conn.query_row(
                        "SELECT COALESCE(SUM(cost), 0.0), MIN(created_at)
                         FROM request_logs
                         WHERE backend = ?1 AND created_at >= ?2 AND cost IS NOT NULL",
                        rusqlite::params![b.name, start_ms],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )?;
                    Ok(row)
                })?;
                seeded.push((
                    b.name.clone(),
                    Some(LocalBudgetState {
                        window_start_ms: start_ms,
                        spent_usd,
                        first_spend_ms,
                    }),
                ));
            } else {
                seeded.push((b.name.clone(), None));
            }
        }

        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        for (name, local) in seeded {
            match local {
                Some(state) => {
                    map.entry(name).or_default().local_budget = Some(state);
                }
                None => {
                    if let Some(entry) = map.get_mut(&name) {
                        entry.local_budget = None;
                    }
                }
            }
        }
        Ok(())
    }

    /// Records `cost_usd` of completed spend for `backend` in the UTC window
    /// containing `now`, rolling over to `0.0` when `now` enters a new window.
    pub fn record_spend(
        &self,
        backend: &str,
        cost_usd: f64,
        interval: ResetInterval,
        now: time::OffsetDateTime,
    ) {
        if !cost_usd.is_finite() || cost_usd <= 0.0 {
            return;
        }
        let now_ms = offset_datetime_ms(now);
        let current_start = window_start_ms(interval, now);
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        let entry = map.entry(backend.to_string()).or_default();
        match &mut entry.local_budget {
            Some(local) => {
                if current_start > local.window_start_ms {
                    local.window_start_ms = current_start;
                    local.spent_usd = 0.0;
                    local.first_spend_ms = None;
                }
                local.spent_usd += cost_usd;
                local.first_spend_ms.get_or_insert(now_ms);
            }
            None => {
                entry.local_budget = Some(LocalBudgetState {
                    window_start_ms: current_start,
                    spent_usd: cost_usd,
                    first_spend_ms: Some(now_ms),
                });
            }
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
        state.cooldown_until = now
            .checked_add(delay)
            .or_else(|| now.checked_add(Duration::from_secs(86_400)));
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
                    burn_rate_usd_per_day: None,
                    estimated_depletion_at: None,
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

    /// Clears volatile upstream runtime state for `backend` (e.g. after
    /// credential rotation or OAuth login completion) while preserving
    /// accumulated local USD budget spend.
    pub fn clear_backend_state(&self, backend: &str) {
        let mut map = self
            .backends
            .write()
            .expect("runtime backends lock poisoned");
        if let Some(state) = map.get_mut(backend) {
            state.auth_expired = false;
            state.budget = None;
            state.cooldown_until = None;
            state.consecutive_429s = 0;
        }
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
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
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
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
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

/// Returns the start of the next UTC reset window after `now` as Unix epoch
/// milliseconds, or `None` for [`ResetInterval::Never`].
pub fn next_reset_ms(interval: ResetInterval, now: time::OffsetDateTime) -> Option<i64> {
    let next_date = match interval {
        ResetInterval::Never => return None,
        ResetInterval::Daily => now.date() + time::Duration::days(1),
        ResetInterval::Weekly => {
            let days_from_monday = now.date().weekday().number_days_from_monday() as i64;
            now.date() + time::Duration::days(7 - days_from_monday)
        }
        ResetInterval::Monthly => {
            let date = now.date();
            let (year, month) = if date.month() == time::Month::December {
                (date.year() + 1, time::Month::January)
            } else {
                (date.year(), date.month().next())
            };
            time::Date::from_calendar_date(year, month, 1)
                .expect("1st of next month is always a valid date")
        }
    };
    Some(next_date.midnight().assume_utc().unix_timestamp() * 1000)
}

fn offset_datetime_ms(dt: time::OffsetDateTime) -> i64 {
    dt.unix_timestamp() * 1000 + i64::from(dt.millisecond())
}

fn local_budget_snapshot(
    limit_usd: f64,
    interval: ResetInterval,
    local: Option<&LocalBudgetState>,
    now: time::OffsetDateTime,
) -> BudgetSnapshot {
    let now_ms = offset_datetime_ms(now);
    let current_start = window_start_ms(interval, now);
    let (spent, first_spend_ms) = match local {
        Some(l) if current_start <= l.window_start_ms => (l.spent_usd.max(0.0), l.first_spend_ms),
        _ => (0.0, None),
    };

    let remaining_usd = (limit_usd - spent).max(0.0);
    let usage_pct = ((spent / limit_usd) * 100.0).clamp(0.0, 100.0);
    let status = if remaining_usd <= 0.0 {
        BudgetStatus::Exhausted
    } else {
        BudgetStatus::Ok
    };
    let reset_at = next_reset_ms(interval, now).map(crate::admin::logs::ms_to_rfc3339);

    let (burn_rate_usd_per_day, estimated_depletion_at) = if spent > 0.0 {
        let origin_ms = match interval {
            ResetInterval::Never => first_spend_ms.unwrap_or(now_ms),
            _ => current_start,
        };
        let elapsed_ms = (now_ms - origin_ms).max(0);
        // 1-hour floor prevents initial bursts from producing absurd burn rates.
        let elapsed_days = (elapsed_ms as f64 / 86_400_000.0).max(1.0 / 24.0);
        let burn_rate = spent / elapsed_days;
        let depletion = if remaining_usd > 0.0 && burn_rate > 0.0 {
            let days_left = remaining_usd / burn_rate;
            if days_left.is_finite() && days_left <= 3650.0 {
                let dep_ms = now_ms.saturating_add((days_left * 86_400_000.0) as i64);
                Some(crate::admin::logs::ms_to_rfc3339(dep_ms))
            } else {
                None
            }
        } else {
            None
        };
        (Some(burn_rate), depletion)
    } else {
        (None, None)
    };

    BudgetSnapshot {
        status,
        remaining_usd: Some(remaining_usd),
        limit_usd: Some(limit_usd),
        usage_pct: Some(usage_pct),
        payg_enabled: None,
        reset_at,
        burn_rate_usd_per_day,
        estimated_depletion_at,
        error: None,
        checked_at_ms: now_ms,
    }
}

fn combine_budgets(
    remote: Option<&BudgetSnapshot>,
    local: Option<BudgetSnapshot>,
) -> Option<BudgetSnapshot> {
    match (remote, local) {
        (None, None) => None,
        (Some(r), None) => Some(r.clone()),
        (None, Some(l)) => Some(l),
        (Some(r), Some(l)) => {
            let pick_local = if l.status == BudgetStatus::Exhausted
                && r.status != BudgetStatus::Exhausted
            {
                true
            } else if r.status == BudgetStatus::Exhausted && l.status != BudgetStatus::Exhausted {
                false
            } else {
                match (r.remaining_usd, l.remaining_usd) {
                    (Some(rr), Some(lr)) => lr <= rr,
                    (None, Some(_)) => true,
                    (Some(_), None) => false,
                    (None, None) => true,
                }
            };
            let mut chosen = if pick_local {
                l
            } else {
                let mut r_clone = r.clone();
                if r_clone.burn_rate_usd_per_day.is_none() {
                    r_clone.burn_rate_usd_per_day = l.burn_rate_usd_per_day;
                    if let (Some(rem), Some(rate)) =
                        (r_clone.remaining_usd, r_clone.burn_rate_usd_per_day)
                        && rem > 0.0
                        && rate > 0.0
                    {
                        let days_left = rem / rate;
                        if days_left.is_finite() && days_left <= 3650.0 {
                            let dep_ms = l
                                .checked_at_ms
                                .saturating_add((days_left * 86_400_000.0) as i64);
                            r_clone.estimated_depletion_at =
                                Some(crate::admin::logs::ms_to_rfc3339(dep_ms));
                        }
                    }
                }
                r_clone
            };
            if r.status == BudgetStatus::Exhausted {
                chosen.status = BudgetStatus::Exhausted;
            }
            Some(chosen)
        }
    }
}

fn requires_key(provider_type: ProviderType) -> bool {
    provider_type != ProviderType::Generic
}

fn format_cooldown_until(until: Instant, now: Instant) -> String {
    let remaining = until.saturating_duration_since(now);
    let wall_now = SystemTime::now();
    let wall = wall_now.checked_add(remaining).unwrap_or(wall_now);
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
            budget_limit_usd: None,
            budget_reset_interval: ResetInterval::Monthly,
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
            budget_limit_usd: None,
            budget_reset_interval: ResetInterval::Monthly,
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
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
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

    fn utc(s: &str) -> time::OffsetDateTime {
        time::OffsetDateTime::parse(s, &time::format_description::well_known::Rfc3339)
            .expect("valid rfc3339")
    }

    fn utc_ms(s: &str) -> i64 {
        utc(s).unix_timestamp() * 1000
    }

    #[test]
    fn next_reset_ms_computes_utc_boundaries() {
        use crate::limits::ResetInterval;

        assert_eq!(
            next_reset_ms(ResetInterval::Never, utc("2026-07-19T10:30:00Z")),
            None
        );
        assert_eq!(
            next_reset_ms(ResetInterval::Daily, utc("2026-07-19T23:59:59Z")),
            Some(utc_ms("2026-07-20T00:00:00Z"))
        );
        // 2026-07-13 is Monday -> next reset is Monday 2026-07-20.
        assert_eq!(
            next_reset_ms(ResetInterval::Weekly, utc("2026-07-13T00:00:00Z")),
            Some(utc_ms("2026-07-20T00:00:00Z"))
        );
        // 2026-07-19 is Sunday -> next reset is Monday 2026-07-20.
        assert_eq!(
            next_reset_ms(ResetInterval::Weekly, utc("2026-07-19T12:00:00Z")),
            Some(utc_ms("2026-07-20T00:00:00Z"))
        );
        // Monthly mid-month, December->January, and leap-year February.
        assert_eq!(
            next_reset_ms(ResetInterval::Monthly, utc("2026-07-19T10:00:00Z")),
            Some(utc_ms("2026-08-01T00:00:00Z"))
        );
        assert_eq!(
            next_reset_ms(ResetInterval::Monthly, utc("2026-12-31T23:59:59Z")),
            Some(utc_ms("2027-01-01T00:00:00Z"))
        );
        assert_eq!(
            next_reset_ms(ResetInterval::Monthly, utc("2028-02-29T12:00:00Z")),
            Some(utc_ms("2028-03-01T00:00:00Z"))
        );
    }

    #[test]
    fn local_budget_exhaustion_and_window_rollover_recovery() {
        use crate::limits::ResetInterval;

        let rt = ProviderRuntime::new(Duration::from_secs(60));
        let now_inst = Instant::now();
        let t1 = utc("2026-07-19T10:00:00Z");

        let mut backend = test_backend(
            "anth",
            ProviderType::Anthropic,
            ProviderConfig::Anthropic,
            Some("k"),
        );
        backend.budget_limit_usd = Some(10.0);
        backend.budget_reset_interval = ResetInterval::Daily;

        let mut def = test_backend_def(
            "anth",
            ProviderType::Anthropic,
            ProviderConfig::Anthropic,
            Some("k"),
        );
        def.budget_limit_usd = Some(10.0);
        def.budget_reset_interval = ResetInterval::Daily;

        // Initially eligible with full budget.
        assert_eq!(
            rt.eligibility_at(&backend, now_inst, t1),
            Eligibility::Eligible
        );
        let v0 = rt.view_at(&def, now_inst, t1);
        let b0 = v0.budget.expect("local budget snapshot");
        assert_eq!(b0.status, BudgetStatus::Ok);
        assert_eq!(b0.remaining_usd, Some(10.0));
        assert_eq!(b0.limit_usd, Some(10.0));
        assert_eq!(b0.usage_pct, Some(0.0));
        assert_eq!(b0.burn_rate_usd_per_day, None);
        assert_eq!(b0.estimated_depletion_at, None);

        // Spend $4 -> still eligible, $6 remaining.
        rt.record_spend("anth", 4.0, ResetInterval::Daily, t1);
        assert_eq!(
            rt.eligibility_at(&backend, now_inst, t1),
            Eligibility::Eligible
        );
        let b1 = rt.view_at(&def, now_inst, t1).budget.expect("budget");
        assert_eq!(b1.status, BudgetStatus::Ok);
        assert!((b1.remaining_usd.unwrap() - 6.0).abs() < 1e-9);
        assert!((b1.usage_pct.unwrap() - 40.0).abs() < 1e-9);

        // Spend another $7 (total $11 >= $10) -> exhausted and hard-skipped.
        rt.record_spend(
            "anth",
            7.0,
            ResetInterval::Daily,
            utc("2026-07-19T11:00:00Z"),
        );
        assert_eq!(
            rt.eligibility_at(&backend, now_inst, utc("2026-07-19T11:00:00Z")),
            Eligibility::Excluded("budget exhausted")
        );
        let b2 = rt
            .view_at(&def, now_inst, utc("2026-07-19T11:00:00Z"))
            .budget
            .expect("budget");
        assert_eq!(b2.status, BudgetStatus::Exhausted);
        assert_eq!(b2.remaining_usd, Some(0.0));
        assert_eq!(b2.usage_pct, Some(100.0));

        // Next UTC day -> window rolls over and backend automatically recovers.
        let t_next = utc("2026-07-20T00:00:00Z");
        assert_eq!(
            rt.eligibility_at(&backend, now_inst, t_next),
            Eligibility::Eligible
        );
        let b3 = rt.view_at(&def, now_inst, t_next).budget.expect("budget");
        assert_eq!(b3.status, BudgetStatus::Ok);
        assert_eq!(b3.remaining_usd, Some(10.0));
        assert_eq!(b3.usage_pct, Some(0.0));

        // New spend in the new day starts from 0, not 11.
        rt.record_spend(
            "anth",
            2.0,
            ResetInterval::Daily,
            utc("2026-07-20T02:00:00Z"),
        );
        let b4 = rt
            .view_at(&def, now_inst, utc("2026-07-20T02:00:00Z"))
            .budget
            .expect("budget");
        assert!((b4.remaining_usd.unwrap() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn local_budget_burn_rate_and_depletion_prediction() {
        use crate::limits::ResetInterval;

        let rt = ProviderRuntime::new(Duration::from_secs(60));
        let now_inst = Instant::now();

        let mut def = test_backend_def(
            "anth",
            ProviderType::Anthropic,
            ProviderConfig::Anthropic,
            Some("k"),
        );
        def.budget_limit_usd = Some(100.0);
        def.budget_reset_interval = ResetInterval::Monthly;

        // 10 minutes into the month: 1-hour floor (1/24 day) applies.
        let t_early = utc("2026-07-01T00:10:00Z");
        rt.record_spend("anth", 1.0, ResetInterval::Monthly, t_early);
        let b_early = rt.view_at(&def, now_inst, t_early).budget.expect("budget");
        // $1 / (1/24 day) = $24/day
        assert!((b_early.burn_rate_usd_per_day.unwrap() - 24.0).abs() < 1e-6);
        assert!(b_early.estimated_depletion_at.is_some());

        // 4 days into the month with $20 total spent -> $5/day, $80 left -> 16 days left (July 21).
        let t_day4 = utc("2026-07-05T00:00:00Z");
        rt.record_spend("anth", 19.0, ResetInterval::Monthly, t_day4);
        let b_day4 = rt.view_at(&def, now_inst, t_day4).budget.expect("budget");
        assert!((b_day4.burn_rate_usd_per_day.unwrap() - 5.0).abs() < 1e-6);
        assert_eq!(
            b_day4.estimated_depletion_at.as_deref(),
            Some("2026-07-21T00:00:00Z")
        );

        // `Never` interval uses `first_spend_ms` as origin.
        let mut never_def = test_backend_def(
            "never-b",
            ProviderType::Openai,
            ProviderConfig::Openai,
            Some("k"),
        );
        never_def.budget_limit_usd = Some(50.0);
        never_def.budget_reset_interval = ResetInterval::Never;
        rt.record_spend(
            "never-b",
            10.0,
            ResetInterval::Never,
            utc("2026-07-01T00:00:00Z"),
        );
        let b_never = rt
            .view_at(&never_def, now_inst, utc("2026-07-03T00:00:00Z"))
            .budget
            .expect("budget");
        // $10 over 2 days = $5/day, $40 left = 8 days -> 2026-07-11.
        assert!((b_never.burn_rate_usd_per_day.unwrap() - 5.0).abs() < 1e-6);
        assert_eq!(
            b_never.estimated_depletion_at.as_deref(),
            Some("2026-07-11T00:00:00Z")
        );
        assert_eq!(b_never.reset_at, None);
    }

    #[test]
    fn seed_local_budgets_loads_window_spend_from_request_logs() {
        use crate::limits::ResetInterval;
        use crate::tokens::Db;

        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("seed.db")).unwrap();
        let now = utc("2026-07-15T12:00:00Z");

        db.with_write(|conn| {
            // In current monthly window
            conn.execute(
                "INSERT INTO request_logs (id, created_at, token_id, model, backend, path, cost)
                 VALUES ('r1', ?1, 'k1', 'm', 'anth', '/v1/messages', 3.5),
                        ('r2', ?2, 'k1', 'm', 'anth', '/v1/messages', 1.5),
                        ('r3', ?3, 'k1', 'm', 'anth', '/v1/messages', NULL),
                        ('r4', ?4, 'k1', 'm', 'other', '/v1/messages', 99.0),
                        ('r5', ?5, 'k1', 'm', 'anth', '/v1/messages', 50.0)",
                rusqlite::params![
                    utc_ms("2026-07-02T00:00:00Z"),
                    utc_ms("2026-07-10T00:00:00Z"),
                    utc_ms("2026-07-11T00:00:00Z"),
                    utc_ms("2026-07-12T00:00:00Z"),
                    utc_ms("2026-06-30T23:59:59Z"), // prior month
                ],
            )?;
            Ok(())
        })
        .unwrap();

        let mut def = test_backend_def(
            "anth",
            ProviderType::Anthropic,
            ProviderConfig::Anthropic,
            Some("k"),
        );
        def.budget_limit_usd = Some(20.0);
        def.budget_reset_interval = ResetInterval::Monthly;

        let rt = ProviderRuntime::new(Duration::from_secs(60));
        rt.seed_local_budgets(&db, &[def.clone()], now).unwrap();

        let snap = rt
            .view_at(&def, Instant::now(), now)
            .budget
            .expect("budget");
        assert_eq!(snap.status, BudgetStatus::Ok);
        assert!((snap.remaining_usd.unwrap() - 15.0).abs() < 1e-9);
        assert!((snap.usage_pct.unwrap() - 25.0).abs() < 1e-9);
    }

    #[test]
    fn local_budget_composes_with_remote_budget_stricter_wins() {
        use crate::limits::ResetInterval;

        let rt = ProviderRuntime::new(Duration::from_secs(60));
        let now_inst = Instant::now();
        let t = utc("2026-07-15T12:00:00Z");

        let mut backend = test_backend(
            "or",
            ProviderType::Openrouter,
            ProviderConfig::Openrouter(Default::default()),
            Some("k"),
        );
        backend.budget_limit_usd = Some(10.0);
        backend.budget_reset_interval = ResetInterval::Monthly;

        let mut def = test_backend_def(
            "or",
            ProviderType::Openrouter,
            ProviderConfig::Openrouter(Default::default()),
            Some("k"),
        );
        def.budget_limit_usd = Some(10.0);
        def.budget_reset_interval = ResetInterval::Monthly;

        // Remote has $50 remaining, local has $10 remaining -> local ($10) is stricter.
        rt.set_budget(
            "or",
            BudgetSnapshot {
                status: BudgetStatus::Ok,
                remaining_usd: Some(50.0),
                limit_usd: Some(100.0),
                usage_pct: Some(50.0),
                payg_enabled: Some(false),
                reset_at: None,
                burn_rate_usd_per_day: None,
                estimated_depletion_at: None,
                error: None,
                checked_at_ms: utc_ms("2026-07-15T12:00:00Z"),
            },
        );
        let snap1 = rt.view_at(&def, now_inst, t).budget.expect("budget");
        assert_eq!(snap1.status, BudgetStatus::Ok);
        assert!((snap1.remaining_usd.unwrap() - 10.0).abs() < 1e-9);

        // Exhaust local -> effective is Exhausted even though remote is Ok.
        rt.record_spend("or", 10.0, ResetInterval::Monthly, t);
        assert_eq!(
            rt.eligibility_at(&backend, now_inst, t),
            Eligibility::Excluded("budget exhausted")
        );
        let snap2 = rt.view_at(&def, now_inst, t).budget.expect("budget");
        assert_eq!(snap2.status, BudgetStatus::Exhausted);
    }

    #[test]
    fn clear_backend_state_preserves_local_budget() {
        use crate::limits::ResetInterval;

        let rt = ProviderRuntime::new(Duration::from_secs(60));
        let now_inst = Instant::now();
        let t = utc("2026-07-15T12:00:00Z");

        let mut def = test_backend_def(
            "mistral-vibe",
            ProviderType::Mistral,
            ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            Some("k"),
        );
        def.budget_limit_usd = Some(10.0);
        def.budget_reset_interval = ResetInterval::Monthly;

        rt.record_spend("mistral-vibe", 4.0, ResetInterval::Monthly, t);
        rt.mark_auth_expired("mistral-vibe");
        rt.record_rate_limit("mistral-vibe", Some(Duration::from_secs(30)), now_inst);
        rt.record_budget_exhausted("mistral-vibe");

        rt.clear_backend_state("mistral-vibe");

        assert!(!rt.is_auth_expired("mistral-vibe"));
        assert!(rt.budget("mistral-vibe").is_none());
        let view = rt.view_at(&def, now_inst, t);
        assert_eq!(view.auth_status, AuthStatus::Ok);
        assert!(view.cooldown_until.is_none());
        let snap = view.budget.expect("local budget preserved");
        assert_eq!(snap.status, BudgetStatus::Ok);
        assert!((snap.remaining_usd.unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn record_rate_limit_handles_huge_duration_without_panic() {
        let rt = ProviderRuntime::new(Duration::from_secs(60));
        let now = Instant::now();
        let _ = rt.record_rate_limit("b", Some(Duration::MAX), now);
        let def = test_backend_def("b", ProviderType::Openai, ProviderConfig::Openai, Some("k"));
        let view = rt.view(&def, now);
        assert!(view.cooldown_until.is_some());
    }
}
