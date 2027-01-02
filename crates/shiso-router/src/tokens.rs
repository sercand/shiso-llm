use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockWriteGuard};

use anyhow::{Context, Result};
use rand::RngCore;
use rusqlite::Connection;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::limits::ResetInterval;

/// Prefix prepended to generated API tokens.
pub const TOKEN_PREFIX: &str = "sk-";

/// Identity the admin chat console dispatches under. It has no row in
/// `tokens` and no token hash, so it can never authenticate anything — it
/// exists only to give console traffic a name in the logs and analytics.
/// Real key ids are UUIDs, so this can never collide with one.
pub const ADMIN_KEY_ID: &str = "admin";
/// Synthetic display name for the admin console key.
pub const ADMIN_KEY_NAME: &str = "admin console";

/// Display name for a token id with no `tokens` row. Only the console's
/// synthetic id has one; a genuinely deleted key stays null.
pub fn synthetic_key_name(token_id: &str) -> Option<&'static str> {
    (token_id == ADMIN_KEY_ID).then_some(ADMIN_KEY_NAME)
}

/// Current schema version, tracked via `PRAGMA user_version`. Version 2
/// added key limits/controls columns and the `request_logs` table; version 3
/// moved the backend/model catalog out of the config file into the
/// `backends` / `models` / `model_targets` tables; version 4 added
/// `models.aliases` (extra inbound names for a route); version 5 added
/// `idx_logs_backend_time`, which the per-provider analytics queries need;
/// version 6 added device-aware scheduling — the `exclusive_groups` table
/// plus the per-backend scheduling class / concurrency / token-cap columns,
/// the per-model QoS deadline columns, and `model_targets.fallback_only`;
/// version 7 added `request_logs.service_tier`, the client's
/// `x-service-tier` hint as it was forwarded; version 8 added private model
/// routes (`models.private`), per-key forced-flex model lists
/// (`tokens.flex_models`), and a separate Anthropic endpoint per backend
/// (`backends.anthropic_base_url`); version 9 added 1-level parent/child API
/// keys (`tokens.parent_id`, `tokens.can_create_children`) and denormalized
/// `request_logs.parent_token_id` so parent rollups survive child deletion;
/// version 10 added `request_logs.image_count`, the pictures an image
/// response carried, which a per-image price bills; version 11 added model
/// organization metadata (`models.model_type`, `models.tags`) and per-target
/// full URL overrides (`model_targets.url`); version 12 added per-target
/// OpenAI image API conversion (`model_targets.convert_to_openai_image_api`);
/// version 13 replaced that flag with `model_targets.image_api`
/// (`none`/`openai`/`fal`) and added `model_targets.edit_url` for fal;
/// version 14 added `models.upstream_timeout_ms`, the bound on waiting for a
/// streaming target's response head; version 15 added typed provider columns
/// (`backends.provider_type`, `backends.provider_config`) and per-target
/// failover priority (`model_targets.priority`); version 16 added optional
/// local per-backend USD credit limits (`backends.budget_limit_usd`,
/// `backends.budget_reset_interval`); version 17 added
/// `tokens.secret_regenerated_at`, when a key last got a new secret.
const SCHEMA_VERSION: i64 = 17;

/// A client API key as stored — everything except the secret, which exists
/// only as a SHA-256 hash. Records are immutable snapshots: admin updates
/// build a new record and swap the cache entry wholesale.
#[derive(Debug, Clone, Serialize)]
pub struct KeyRecord {
    /// Unique key identifier.
    pub id: String,
    /// Human-readable key name.
    pub name: String,
    /// Creation timestamp in RFC3339 format.
    pub created_at: String,
    /// Whether key is disabled.
    pub disabled: bool,
    /// USD budget per reset window; `None` = unlimited.
    pub credit_limit: Option<f64>,
    /// Reset interval for credit budget.
    pub credit_limit_reset: ResetInterval,
    /// Total-token budget per reset window; `None` = unlimited.
    pub token_limit: Option<i64>,
    /// Reset interval for token budget.
    pub token_limit_reset: ResetInterval,
    /// Models this key may call; `None` = all public models. Private models
    /// always need an explicit entry.
    pub allowed_models: Option<Vec<String>>,
    /// Canonical models for which this key's requests are forced to the
    /// `flex` service tier, overriding whatever the client asked for.
    pub flex_models: Option<Vec<String>>,
    /// Parent key identifier for child keys; `None` for top-level keys.
    pub parent_id: Option<String>,
    /// Whether this top-level key may create child keys via `/v1/keys`.
    pub can_create_children: bool,
    /// When the secret was last replaced, in RFC3339 format; `None` = the
    /// key still has the secret it was created with.
    pub secret_regenerated_at: Option<String>,
}

impl KeyRecord {
    /// Constructs a new key record with the given name.
    pub fn new(name: String) -> Self {
        KeyRecord {
            id: uuid::Uuid::new_v4().to_string(),
            name,
            created_at: now_rfc3339(),
            disabled: false,
            credit_limit: None,
            credit_limit_reset: ResetInterval::Never,
            token_limit: None,
            token_limit_reset: ResetInterval::Never,
            allowed_models: None,
            flex_models: None,
            parent_id: None,
            can_create_children: false,
            secret_regenerated_at: None,
        }
    }

    /// The record the admin console runs as: unlimited and unrestricted,
    /// because the admin token already authorizes it and a setup test must
    /// not be blocked by a quota it does not own.
    pub fn admin_console() -> Self {
        KeyRecord {
            id: ADMIN_KEY_ID.to_string(),
            ..KeyRecord::new(ADMIN_KEY_NAME.to_string())
        }
    }

    /// Checks whether the key permits calling the specified model.
    ///
    /// An absent allowlist grants every *public* model, not every model: a
    /// private route is reachable only when the key names it explicitly.
    /// The synthetic admin-console key is exempt, because the admin token
    /// already authorizes it and a setup test must not be blocked by a
    /// privacy rule it cannot edit.
    pub fn allows_model(&self, model: &str, private: bool) -> bool {
        if self.id == ADMIN_KEY_ID {
            return true;
        }
        match &self.allowed_models {
            None => !private,
            Some(list) => list.iter().any(|m| m == model),
        }
    }

    /// Whether this key forces `model`'s requests to the flex tier.
    /// Matching is on the canonical name, like `allows_model`.
    pub fn forces_flex(&self, model: &str) -> bool {
        self.flex_models
            .as_ref()
            .is_some_and(|list| list.iter().any(|m| m == model))
    }

    /// Checks whether the key has credit or token limits configured.
    pub fn has_limits(&self) -> bool {
        self.credit_limit.is_some() || self.token_limit.is_some()
    }
}

/// Computes the SHA-256 hash of a plaintext token.
pub fn hash_token(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

/// Generates a cryptographically random plaintext API token.
pub fn generate_token() -> String {
    let mut buf = [0u8; 32];
    rand::rng().fill_bytes(&mut buf);
    format!("{TOKEN_PREFIX}{}", hex::encode(buf))
}

/// SQLite-backed store for keys and request logs. Key writes only happen on
/// admin operations and log writes go through one batching task, so a
/// single write connection behind a mutex (used via `spawn_blocking`) is
/// plenty. A second read-only connection serves admin analytics queries so
/// they never contend with the writer (WAL allows concurrent readers).
#[derive(Debug, Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
    read_conn: Arc<Mutex<Connection>>,
}

impl Db {
    /// Opens or creates the SQLite database at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open sqlite database at {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        migrate(&conn)?;
        let read_conn =
            Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .with_context(|| format!("failed to open read connection at {}", path.display()))?;
        Ok(Db {
            conn: Arc::new(Mutex::new(conn)),
            read_conn: Arc::new(Mutex::new(read_conn)),
        })
    }

    /// The write connection. A panic elsewhere must not end every later key
    /// change, so a poisoned lock is recovered: a multi-statement write is a
    /// transaction, which rolls back as the panic unwinds.
    fn writer(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs a closure with the write connection locked.
    pub fn with_write<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let conn = self.writer();
        f(&conn)
    }

    /// Runs a closure with the read-only connection locked.
    pub fn with_read<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let conn = self
            .read_conn
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        f(&conn)
    }

    /// Inserts a new key record and its token hash.
    pub fn insert(&self, record: &KeyRecord, token_hash: &[u8; 32]) -> Result<()> {
        let conn = self.writer();
        conn.execute(
            "INSERT INTO tokens (id, name, token_hash, created_at, disabled,
                                 credit_limit, credit_limit_reset,
                                 token_limit, token_limit_reset, allowed_models, flex_models,
                                 parent_id, can_create_children)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            rusqlite::params![
                record.id,
                record.name,
                hex::encode(token_hash),
                record.created_at,
                record.disabled,
                record.credit_limit,
                record.credit_limit_reset.as_str(),
                record.token_limit,
                record.token_limit_reset.as_str(),
                allowed_models_to_sql(&record.allowed_models)?,
                flex_models_to_sql(&record.flex_models)?,
                record.parent_id,
                record.can_create_children,
            ],
        )?;
        Ok(())
    }

    /// Lists all stored key records.
    pub fn list(&self) -> Result<Vec<KeyRecord>> {
        let conn = self.writer();
        let mut stmt = conn.prepare(&format!(
            "SELECT {RECORD_COLUMNS} FROM tokens ORDER BY created_at, id"
        ))?;
        let rows = stmt
            .query_map([], record_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Lists all child keys belonging to `parent_id`.
    pub fn list_children(&self, parent_id: &str) -> Result<Vec<KeyRecord>> {
        let conn = self.writer();
        let mut stmt = conn.prepare(&format!(
            "SELECT {RECORD_COLUMNS} FROM tokens WHERE parent_id = ?1 ORDER BY created_at, id"
        ))?;
        let rows = stmt
            .query_map([parent_id], record_from_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetches a key record by id.
    ///
    /// Returns `Ok(None)` if no key with the given id exists.
    pub fn get(&self, id: &str) -> Result<Option<KeyRecord>> {
        let conn = self.writer();
        let record = conn
            .query_row(
                &format!("SELECT {RECORD_COLUMNS} FROM tokens WHERE id = ?1"),
                [id],
                record_from_row,
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                e => Err(e),
            })?;
        Ok(record)
    }

    /// Overwrites the mutable columns of a key. The secret's hash and
    /// `secret_regenerated_at` are not among them: only
    /// [`Self::replace_hash`] writes those.
    ///
    /// Returns `Ok(None)` if the row did not exist.
    pub fn update(&self, record: &KeyRecord) -> Result<Option<[u8; 32]>> {
        let conn = self.writer();
        let hash = lookup_hash(&conn, &record.id)?;
        let Some(hash) = hash else { return Ok(None) };
        conn.execute(
            "UPDATE tokens SET name = ?2, disabled = ?3,
                    credit_limit = ?4, credit_limit_reset = ?5,
                    token_limit = ?6, token_limit_reset = ?7,
                    allowed_models = ?8, flex_models = ?9,
                    can_create_children = ?10
             WHERE id = ?1",
            rusqlite::params![
                record.id,
                record.name,
                record.disabled,
                record.credit_limit,
                record.credit_limit_reset.as_str(),
                record.token_limit,
                record.token_limit_reset.as_str(),
                allowed_models_to_sql(&record.allowed_models)?,
                flex_models_to_sql(&record.flex_models)?,
                record.can_create_children,
            ],
        )?;
        Ok(Some(hash))
    }

    /// Gives a key a new token hash and records when, leaving every other
    /// column (and so its limits, children and logs, which all hang off the
    /// id) untouched. Call it inside `AppState::with_key_changes` and hand the returned old
    /// hash to [`TokenCache::replace`] before leaving it.
    ///
    /// Returns `Ok(None)` if the key did not exist.
    pub fn replace_hash(
        &self,
        id: &str,
        new_hash: &[u8; 32],
        regenerated_at: &str,
    ) -> Result<Option<[u8; 32]>> {
        let conn = self.writer();
        let Some(old_hash) = lookup_hash(&conn, id)? else {
            return Ok(None);
        };
        conn.execute(
            "UPDATE tokens SET token_hash = ?2, secret_regenerated_at = ?3 WHERE id = ?1",
            rusqlite::params![id, hex::encode(new_hash), regenerated_at],
        )?;
        Ok(Some(old_hash))
    }

    /// Deletes a key by id.
    ///
    /// Returns `Ok(None)` if the key did not exist.
    pub fn delete(&self, id: &str) -> Result<Option<[u8; 32]>> {
        let conn = self.writer();
        let hash = lookup_hash(&conn, id)?;
        let Some(hash) = hash else { return Ok(None) };
        conn.execute("DELETE FROM tokens WHERE id = ?1", [id])?;
        Ok(Some(hash))
    }

    /// Deletes a key and any child keys referencing it as their parent,
    /// returning every deleted `(id, token_hash)` pair so the caller can
    /// evict them all from in-memory caches.
    pub fn delete_cascade(&self, id: &str) -> Result<Vec<(String, [u8; 32])>> {
        let conn = self.writer();
        let tx = conn.unchecked_transaction()?;
        let rows = {
            let mut stmt =
                tx.prepare("SELECT id, token_hash FROM tokens WHERE id = ?1 OR parent_id = ?1")?;
            let raw = stmt
                .query_map([id], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            raw.into_iter()
                .map(|(k_id, hash)| Ok((k_id, decode_hash(&hash)?)))
                .collect::<Result<Vec<_>>>()?
        };
        if !rows.is_empty() {
            tx.execute("DELETE FROM tokens WHERE id = ?1 OR parent_id = ?1", [id])?;
        }
        tx.commit()?;
        Ok(rows)
    }

    /// Loads all key hashes and records into memory.
    pub fn load_all(&self) -> Result<Vec<([u8; 32], KeyRecord)>> {
        let conn = self.writer();
        let mut stmt = conn.prepare(&format!("SELECT token_hash, {RECORD_COLUMNS} FROM tokens"))?;
        let rows = stmt
            .query_map([], |row| {
                let hash: String = row.get(0)?;
                let record = record_from_offset_row(row, 1)?;
                Ok((hash, record))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.into_iter()
            .map(|(hash, record)| Ok((decode_hash(&hash)?, record)))
            .collect()
    }
}

const RECORD_COLUMNS: &str = "id, name, created_at, disabled, credit_limit, \
     credit_limit_reset, token_limit, token_limit_reset, allowed_models, flex_models, \
     parent_id, can_create_children, secret_regenerated_at";

fn migrate(conn: &Connection) -> Result<()> {
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version >= SCHEMA_VERSION {
        return Ok(());
    }

    // Fresh databases get the full current schema; databases created before
    // schema versioning existed (version 0 with a populated tokens table)
    // are brought up additively — ALTERs below only run for columns that
    // are actually missing, so this block is idempotent either way.
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS tokens (
            id                  TEXT PRIMARY KEY,
            name                TEXT NOT NULL,
            token_hash          TEXT NOT NULL UNIQUE,
            created_at          TEXT NOT NULL,
            disabled            INTEGER NOT NULL DEFAULT 0,
            credit_limit        REAL,
            credit_limit_reset  TEXT NOT NULL DEFAULT 'never',
            token_limit         INTEGER,
            token_limit_reset   TEXT NOT NULL DEFAULT 'never',
            allowed_models      TEXT,
            flex_models         TEXT,
            parent_id           TEXT,
            can_create_children INTEGER NOT NULL DEFAULT 0,
            secret_regenerated_at TEXT
        );",
    )?;

    let existing = table_columns(conn, "tokens")?;
    for (col, ddl) in [
        (
            "disabled",
            "ALTER TABLE tokens ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "credit_limit",
            "ALTER TABLE tokens ADD COLUMN credit_limit REAL",
        ),
        (
            "credit_limit_reset",
            "ALTER TABLE tokens ADD COLUMN credit_limit_reset TEXT NOT NULL DEFAULT 'never'",
        ),
        (
            "token_limit",
            "ALTER TABLE tokens ADD COLUMN token_limit INTEGER",
        ),
        (
            "token_limit_reset",
            "ALTER TABLE tokens ADD COLUMN token_limit_reset TEXT NOT NULL DEFAULT 'never'",
        ),
        (
            "allowed_models",
            "ALTER TABLE tokens ADD COLUMN allowed_models TEXT",
        ),
        (
            "flex_models",
            "ALTER TABLE tokens ADD COLUMN flex_models TEXT",
        ),
        ("parent_id", "ALTER TABLE tokens ADD COLUMN parent_id TEXT"),
        (
            "can_create_children",
            "ALTER TABLE tokens ADD COLUMN can_create_children INTEGER NOT NULL DEFAULT 0",
        ),
        // Not backfilled from `created_at`: NULL means "never regenerated",
        // which is true of every key older than the column.
        (
            "secret_regenerated_at",
            "ALTER TABLE tokens ADD COLUMN secret_regenerated_at TEXT",
        ),
    ] {
        if !existing.contains(col) {
            conn.execute(ddl, [])?;
        }
    }
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tokens_parent ON tokens(parent_id)",
        [],
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS request_logs (
            id                 TEXT PRIMARY KEY,
            created_at         INTEGER NOT NULL,
            token_id           TEXT NOT NULL,
            model              TEXT NOT NULL,
            backend            TEXT,
            upstream_model     TEXT,
            path               TEXT NOT NULL,
            status             INTEGER,
            streamed           INTEGER NOT NULL DEFAULT 0,
            ttfb_ms            INTEGER,
            duration_ms        INTEGER,
            prompt_tokens      INTEGER,
            completion_tokens  INTEGER,
            cached_tokens      INTEGER,
            cache_write_tokens INTEGER,
            total_tokens       INTEGER,
            cost               REAL,
            finish_reason      TEXT,
            error              TEXT,
            service_tier       TEXT,
            parent_token_id    TEXT,
            image_count        INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_logs_token_time ON request_logs(token_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_logs_created    ON request_logs(created_at);
        CREATE INDEX IF NOT EXISTS idx_logs_model_time ON request_logs(model, created_at);
        CREATE INDEX IF NOT EXISTS idx_logs_backend_time ON request_logs(backend, created_at);",
    )?;

    // The routing catalog. Empty after this migration; `catalog::
    // seed_from_config` imports the config file's sections on first start.
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS exclusive_groups (
            id               TEXT PRIMARY KEY,
            min_hold_ms      INTEGER NOT NULL,
            max_hold_ms      INTEGER NOT NULL,
            drain_timeout_ms INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS backends (
            name               TEXT PRIMARY KEY,
            kinds              TEXT NOT NULL,
            base_url           TEXT NOT NULL,
            anthropic_base_url TEXT,
            api_key            TEXT,
            api_key_env        TEXT,
            anthropic_version  TEXT,
            inject_usage       INTEGER NOT NULL DEFAULT 1,
            scheduling_class   TEXT NOT NULL DEFAULT 'unrestricted',
            exclusive_group_id TEXT,
            max_concurrency    INTEGER,
            max_tokens_cap     INTEGER,
            tok_s_estimate     REAL,
            provider_type         TEXT NOT NULL DEFAULT 'generic',
            provider_config       TEXT NOT NULL DEFAULT '{}',
            budget_limit_usd      REAL,
            budget_reset_interval TEXT NOT NULL DEFAULT 'monthly'
        );
        CREATE TABLE IF NOT EXISTS models (
            name                    TEXT PRIMARY KEY,
            aliases                 TEXT,
            private                 INTEGER NOT NULL DEFAULT 0,
            model_type              TEXT,
            tags                    TEXT,
            pricing                 TEXT,
            qos_max_wait_ms         INTEGER,
            qos_background_max_wait_ms INTEGER,
            on_shed_without_fallback   TEXT NOT NULL DEFAULT 'wait',
            upstream_timeout_ms     INTEGER
        );
        CREATE TABLE IF NOT EXISTS model_targets (
            id                        INTEGER PRIMARY KEY AUTOINCREMENT,
            model                     TEXT NOT NULL,
            position                  INTEGER NOT NULL,
            backend                   TEXT NOT NULL,
            rename                    TEXT,
            url                       TEXT,
            weight                    INTEGER NOT NULL DEFAULT 1,
            pricing                   TEXT,
            fallback_only             INTEGER NOT NULL DEFAULT 0,
            image_api                 TEXT NOT NULL DEFAULT 'none',
            edit_url                  TEXT,
            priority                  INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_targets_model   ON model_targets(model, position);
        CREATE INDEX IF NOT EXISTS idx_targets_backend ON model_targets(backend);",
    )?;

    // v3 databases already have a `models` table without the aliases column.
    if !table_columns(conn, "models")?.contains("aliases") {
        conn.execute("ALTER TABLE models ADD COLUMN aliases TEXT", [])?;
    }

    // v3–v5 databases have the catalog tables without the scheduling
    // columns. Every added column is either nullable or carries a default
    // that reproduces the pre-scheduling behavior, so existing rows keep
    // working untouched.
    let existing = table_columns(conn, "backends")?;
    for (col, ddl) in [
        (
            "scheduling_class",
            "ALTER TABLE backends ADD COLUMN scheduling_class TEXT NOT NULL DEFAULT 'unrestricted'",
        ),
        (
            "exclusive_group_id",
            "ALTER TABLE backends ADD COLUMN exclusive_group_id TEXT",
        ),
        (
            "max_concurrency",
            "ALTER TABLE backends ADD COLUMN max_concurrency INTEGER",
        ),
        (
            "max_tokens_cap",
            "ALTER TABLE backends ADD COLUMN max_tokens_cap INTEGER",
        ),
        (
            "tok_s_estimate",
            "ALTER TABLE backends ADD COLUMN tok_s_estimate REAL",
        ),
        (
            "anthropic_base_url",
            "ALTER TABLE backends ADD COLUMN anthropic_base_url TEXT",
        ),
        (
            "provider_type",
            "ALTER TABLE backends ADD COLUMN provider_type TEXT NOT NULL DEFAULT 'generic'",
        ),
        (
            "provider_config",
            "ALTER TABLE backends ADD COLUMN provider_config TEXT NOT NULL DEFAULT '{}'",
        ),
        (
            "budget_limit_usd",
            "ALTER TABLE backends ADD COLUMN budget_limit_usd REAL",
        ),
        (
            "budget_reset_interval",
            "ALTER TABLE backends ADD COLUMN budget_reset_interval TEXT NOT NULL DEFAULT 'monthly'",
        ),
    ] {
        if !existing.contains(col) {
            conn.execute(ddl, [])?;
        }
    }

    let existing = table_columns(conn, "models")?;
    for (col, ddl) in [
        (
            "qos_max_wait_ms",
            "ALTER TABLE models ADD COLUMN qos_max_wait_ms INTEGER",
        ),
        (
            "qos_background_max_wait_ms",
            "ALTER TABLE models ADD COLUMN qos_background_max_wait_ms INTEGER",
        ),
        (
            "on_shed_without_fallback",
            "ALTER TABLE models ADD COLUMN on_shed_without_fallback TEXT NOT NULL DEFAULT 'wait'",
        ),
        (
            "upstream_timeout_ms",
            "ALTER TABLE models ADD COLUMN upstream_timeout_ms INTEGER",
        ),
        (
            "private",
            "ALTER TABLE models ADD COLUMN private INTEGER NOT NULL DEFAULT 0",
        ),
        (
            "model_type",
            "ALTER TABLE models ADD COLUMN model_type TEXT",
        ),
        ("tags", "ALTER TABLE models ADD COLUMN tags TEXT"),
    ] {
        if !existing.contains(col) {
            conn.execute(ddl, [])?;
        }
    }

    let target_cols = table_columns(conn, "model_targets")?;
    for (col, ddl) in [
        (
            "fallback_only",
            "ALTER TABLE model_targets ADD COLUMN fallback_only INTEGER NOT NULL DEFAULT 0",
        ),
        ("url", "ALTER TABLE model_targets ADD COLUMN url TEXT"),
        (
            "image_api",
            "ALTER TABLE model_targets ADD COLUMN image_api TEXT NOT NULL DEFAULT 'none'",
        ),
        (
            "edit_url",
            "ALTER TABLE model_targets ADD COLUMN edit_url TEXT",
        ),
        (
            "priority",
            "ALTER TABLE model_targets ADD COLUMN priority INTEGER NOT NULL DEFAULT 0",
        ),
    ] {
        if !target_cols.contains(col) {
            conn.execute(ddl, [])?;
        }
    }
    // v12 stored OpenAI conversion as a bool. The dead column is left in
    // place (dropping a column means rebuilding the table); only rows that
    // still say 'none' are carried over, so re-running this is harmless.
    if target_cols.contains("convert_to_openai_image_api") {
        conn.execute(
            "UPDATE model_targets SET image_api = 'openai'
             WHERE convert_to_openai_image_api = 1 AND image_api = 'none'",
            [],
        )?;
    }

    // v2–v6 databases have request_logs without the service tier. Nullable
    // with no default, so rows written before the column existed read back
    // as "no tier stated", which is exactly what they were.
    let log_cols = table_columns(conn, "request_logs")?;
    if !log_cols.contains("service_tier") {
        conn.execute("ALTER TABLE request_logs ADD COLUMN service_tier TEXT", [])?;
    }
    // v2–v8 databases have request_logs without parent_token_id.
    if !log_cols.contains("parent_token_id") {
        conn.execute(
            "ALTER TABLE request_logs ADD COLUMN parent_token_id TEXT",
            [],
        )?;
    }
    // v2–v9 databases have request_logs without image_count. Nullable: rows
    // written before it read back as "not an image response", which is what
    // every one of them was billed as.
    if !log_cols.contains("image_count") {
        conn.execute(
            "ALTER TABLE request_logs ADD COLUMN image_count INTEGER",
            [],
        )?;
    }
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_logs_parent_time ON request_logs(parent_token_id, created_at)",
        [],
    )?;

    conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> Result<std::collections::HashSet<String>> {
    let mut stmt = conn.prepare("SELECT name FROM pragma_table_info(?1)")?;
    let cols = stmt
        .query_map([table], |row| row.get::<_, String>(0))?
        .collect::<std::result::Result<_, _>>()?;
    Ok(cols)
}

/// Returns `Ok(None)` if no token with the given id exists.
fn lookup_hash(conn: &Connection, id: &str) -> Result<Option<[u8; 32]>> {
    let hash: Option<String> = conn
        .query_row("SELECT token_hash FROM tokens WHERE id = ?1", [id], |row| {
            row.get(0)
        })
        .map(Some)
        .or_else(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => Ok(None),
            e => Err(e),
        })?;
    hash.map(|h| decode_hash(&h)).transpose()
}

fn decode_hash(hash: &str) -> Result<[u8; 32]> {
    let bytes = hex::decode(hash).context("corrupt token_hash in database")?;
    bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("corrupt token_hash length"))
}

/// Returns `Ok(None)` when no model filter is specified.
fn allowed_models_to_sql(models: &Option<Vec<String>>) -> Result<Option<String>> {
    models
        .as_ref()
        .map(|m| serde_json::to_string(m).context("serializing allowed_models"))
        .transpose()
}

/// Returns `Ok(None)` when the key forces no model to flex.
fn flex_models_to_sql(models: &Option<Vec<String>>) -> Result<Option<String>> {
    models
        .as_ref()
        .map(|m| serde_json::to_string(m).context("serializing flex_models"))
        .transpose()
}

fn record_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<KeyRecord> {
    record_from_offset_row(row, 0)
}

fn record_from_offset_row(row: &rusqlite::Row<'_>, offset: usize) -> rusqlite::Result<KeyRecord> {
    let parse_reset = |idx: usize, s: String| {
        ResetInterval::parse(&s).ok_or_else(|| {
            rusqlite::Error::FromSqlConversionFailure(
                idx,
                rusqlite::types::Type::Text,
                format!("invalid reset interval {s:?}").into(),
            )
        })
    };
    let allowed: Option<String> = row.get(offset + 8)?;
    let allowed_models = allowed
        .map(|json| {
            serde_json::from_str::<Vec<String>>(&json).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    offset + 8,
                    rusqlite::types::Type::Text,
                    format!("invalid allowed_models JSON: {e}").into(),
                )
            })
        })
        .transpose()?;
    let flex: Option<String> = row.get(offset + 9)?;
    let flex_models = flex
        .map(|json| {
            serde_json::from_str::<Vec<String>>(&json).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    offset + 9,
                    rusqlite::types::Type::Text,
                    format!("invalid flex_models JSON: {e}").into(),
                )
            })
        })
        .transpose()?;
    Ok(KeyRecord {
        id: row.get(offset)?,
        name: row.get(offset + 1)?,
        created_at: row.get(offset + 2)?,
        disabled: row.get(offset + 3)?,
        credit_limit: row.get(offset + 4)?,
        credit_limit_reset: parse_reset(offset + 5, row.get(offset + 5)?)?,
        token_limit: row.get(offset + 6)?,
        token_limit_reset: parse_reset(offset + 7, row.get(offset + 7)?)?,
        allowed_models,
        flex_models,
        parent_id: row.get(offset + 10)?,
        can_create_children: row.get(offset + 11)?,
        secret_regenerated_at: row.get(offset + 12)?,
    })
}

#[derive(Default, Debug)]
struct CacheMaps {
    by_hash: HashMap<[u8; 32], Arc<KeyRecord>>,
    by_id: HashMap<String, Arc<KeyRecord>>,
}

/// In-memory map of valid token hashes (and key ids) to their key records;
/// the hot path never touches SQLite. Loaded fully at startup and kept in
/// sync by key-management handlers, which update the database and this map
/// under one lock (`AppState::with_key_changes`; single process, so cache and
/// DB cannot drift).
#[derive(Default, Debug)]
pub struct TokenCache {
    maps: RwLock<CacheMaps>,
}

impl TokenCache {
    /// Constructs a new token cache from existing entries.
    pub fn new(entries: Vec<([u8; 32], KeyRecord)>) -> Self {
        let mut by_hash = HashMap::with_capacity(entries.len());
        let mut by_id = HashMap::with_capacity(entries.len());
        for (hash, rec) in entries {
            let arc = Arc::new(rec);
            by_id.insert(arc.id.clone(), Arc::clone(&arc));
            by_hash.insert(hash, arc);
        }
        TokenCache {
            maps: RwLock::new(CacheMaps { by_hash, by_id }),
        }
    }

    /// Lookups a key record by its SHA-256 token hash.
    pub fn get(&self, hash: &[u8; 32]) -> Option<Arc<KeyRecord>> {
        let maps = self.maps.read().unwrap_or_else(PoisonError::into_inner);
        maps.by_hash.get(hash).cloned()
    }

    /// Lookups a key record by its key id.
    pub fn get_by_id(&self, id: &str) -> Option<Arc<KeyRecord>> {
        let maps = self.maps.read().unwrap_or_else(PoisonError::into_inner);
        maps.by_id.get(id).cloned()
    }

    fn write(&self) -> RwLockWriteGuard<'_, CacheMaps> {
        self.maps.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Inserts a key record, or swaps the record of a key whose hash is
    /// unchanged. A key that gets a new hash goes through [`Self::replace`],
    /// or its old hash would stay valid.
    pub fn insert(&self, hash: [u8; 32], record: Arc<KeyRecord>) {
        let mut maps = self.write();
        maps.by_id.insert(record.id.clone(), Arc::clone(&record));
        maps.by_hash.insert(hash, record);
    }

    /// Moves a key from `old_hash` to `new_hash`. Both maps change under one
    /// write lock, so no reader sees the two hashes valid together, or the
    /// key missing by id (which would reject its children).
    pub fn replace(&self, old_hash: &[u8; 32], new_hash: [u8; 32], record: Arc<KeyRecord>) {
        let mut maps = self.write();
        maps.by_hash.remove(old_hash);
        maps.by_id.insert(record.id.clone(), Arc::clone(&record));
        maps.by_hash.insert(new_hash, record);
    }

    /// Removes a token from the cache.
    pub fn remove(&self, hash: &[u8; 32]) {
        let mut maps = self.write();
        if let Some(rec) = maps.by_hash.remove(hash) {
            maps.by_id.remove(&rec.id);
        }
    }
}

/// Returns the current UTC timestamp formatted as RFC 3339.
pub fn now_rfc3339() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .expect("RFC3339 formatting cannot fail for UTC")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db() -> (tempfile::TempDir, Db) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("t.db")).unwrap();
        (dir, db)
    }

    fn record(id: &str, name: &str) -> KeyRecord {
        KeyRecord {
            id: id.into(),
            ..KeyRecord::new(name.into())
        }
    }

    #[test]
    fn v12_bool_migrates_to_image_api() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE model_targets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL,
                    position INTEGER NOT NULL, backend TEXT NOT NULL, rename TEXT, url TEXT,
                    weight INTEGER NOT NULL DEFAULT 1, pricing TEXT,
                    fallback_only INTEGER NOT NULL DEFAULT 0,
                    convert_to_openai_image_api INTEGER NOT NULL DEFAULT 0);
                 INSERT INTO model_targets (model, position, backend, convert_to_openai_image_api)
                 VALUES ('a', 0, 'b', 1), ('c', 0, 'b', 0);",
            )
            .unwrap();
        }
        let _db = Db::open(&path).unwrap();
        let conn = Connection::open(&path).unwrap();
        let got: Vec<(String, String)> = conn
            .prepare("SELECT model, image_api FROM model_targets ORDER BY model")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        assert_eq!(
            got,
            vec![("a".into(), "openai".into()), ("c".into(), "none".into())]
        );
    }

    #[test]
    fn token_generation_format() {
        let t = generate_token();
        assert!(t.starts_with(TOKEN_PREFIX));
        assert_eq!(t.len(), TOKEN_PREFIX.len() + 64);
        assert_ne!(t, generate_token());
    }

    #[test]
    fn round_trip_and_hash_only_storage() {
        let (_dir, db) = temp_db();
        let token = generate_token();
        let hash = hash_token(&token);
        db.insert(&record("id1", "ci"), &hash).unwrap();

        let listed = db.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "id1");
        assert_eq!(listed[0].name, "ci");
        assert!(!listed[0].disabled);
        assert_eq!(listed[0].credit_limit, None);
        assert_eq!(listed[0].credit_limit_reset, ResetInterval::Never);

        // Plaintext token must not appear anywhere in the database.
        let conn = db.conn.lock().unwrap();
        let stored: String = conn
            .query_row("SELECT token_hash FROM tokens WHERE id = 'id1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        drop(conn);
        assert_eq!(stored, hex::encode(hash));
        assert!(!stored.contains(&token));

        let loaded = db.load_all().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0, hash);
        assert_eq!(loaded[0].1.id, "id1");
    }

    #[test]
    fn private_models_need_an_explicit_allowlist() {
        let mut key = record("k", "k");
        // No allowlist means "all public models", not "all models": a
        // private model stays out of reach until it is named explicitly.
        assert!(key.allows_model("public", false));
        assert!(!key.allows_model("secret", true));

        key.allowed_models = Some(vec!["secret".into()]);
        assert!(key.allows_model("secret", true));
        assert!(!key.allows_model("public", false));

        // The console runs as a synthetic key so setup tests are never
        // blocked by an access rule an operator just added.
        let admin = KeyRecord::admin_console();
        assert!(admin.allows_model("secret", true));
    }

    #[test]
    fn flex_models_round_trip_and_match_the_canonical_name() {
        let (_dir, db) = temp_db();
        let mut rec = record("id1", "flex");
        rec.flex_models = Some(vec!["gpt-4o".into()]);
        db.insert(&rec, &hash_token("tok")).unwrap();

        let got = db.get("id1").unwrap().unwrap();
        assert_eq!(got.flex_models, Some(vec!["gpt-4o".to_string()]));
        assert!(got.forces_flex("gpt-4o"));
        assert!(!got.forces_flex("o3"));

        // No list means "never force": the client keeps its own tier.
        let plain = record("id2", "plain");
        assert!(!plain.forces_flex("gpt-4o"));
    }

    #[test]
    fn limits_and_allowlist_round_trip() {
        let (_dir, db) = temp_db();
        let mut rec = record("id1", "limited");
        rec.disabled = true;
        rec.credit_limit = Some(12.5);
        rec.credit_limit_reset = ResetInterval::Monthly;
        rec.token_limit = Some(1_000_000);
        rec.token_limit_reset = ResetInterval::Daily;
        rec.allowed_models = Some(vec!["gpt-4o".into(), "claude-sonnet".into()]);
        db.insert(&rec, &hash_token("tok")).unwrap();

        let got = db.get("id1").unwrap().unwrap();
        assert!(got.disabled);
        assert_eq!(got.credit_limit, Some(12.5));
        assert_eq!(got.credit_limit_reset, ResetInterval::Monthly);
        assert_eq!(got.token_limit, Some(1_000_000));
        assert_eq!(got.token_limit_reset, ResetInterval::Daily);
        assert_eq!(
            got.allowed_models,
            Some(vec!["gpt-4o".to_string(), "claude-sonnet".to_string()])
        );
        assert!(got.allows_model("gpt-4o", false));
        assert!(!got.allows_model("o3", false));
        assert!(db.get("missing").unwrap().is_none());
    }

    #[test]
    fn update_overwrites_and_returns_hash() {
        let (_dir, db) = temp_db();
        let hash = hash_token("tok");
        db.insert(&record("id1", "before"), &hash).unwrap();

        let mut rec = db.get("id1").unwrap().unwrap();
        rec.name = "after".into();
        rec.disabled = true;
        rec.credit_limit = Some(5.0);
        assert_eq!(db.update(&rec).unwrap(), Some(hash));

        let got = db.get("id1").unwrap().unwrap();
        assert_eq!(got.name, "after");
        assert!(got.disabled);
        assert_eq!(got.credit_limit, Some(5.0));

        let missing = record("nope", "x");
        assert_eq!(db.update(&missing).unwrap(), None);
    }

    #[test]
    fn delete_returns_hash_and_removes() {
        let (_dir, db) = temp_db();
        let hash = hash_token("tok");
        db.insert(&record("id1", "a"), &hash).unwrap();
        assert_eq!(db.delete("id1").unwrap(), Some(hash));
        assert_eq!(db.delete("id1").unwrap(), None);
        assert!(db.list().unwrap().is_empty());
    }

    #[test]
    fn cache_operations() {
        let hash = hash_token("tok");
        let cache = TokenCache::new(vec![(hash, record("id1", "a"))]);
        assert_eq!(cache.get(&hash).unwrap().id, "id1");
        cache.remove(&hash);
        assert!(cache.get(&hash).is_none());
        cache.insert(hash, Arc::new(record("id1", "a")));
        assert!(cache.get(&hash).is_some());
    }

    #[test]
    fn replace_hash_changes_only_the_hash_and_its_date() {
        let (_dir, db) = temp_db();
        let (old, new, other) = (hash_token("old"), hash_token("new"), hash_token("other"));
        let mut rec = record("id1", "a");
        rec.disabled = true;
        rec.credit_limit = Some(5.0);
        rec.can_create_children = true;
        db.insert(&rec, &old).unwrap();
        db.insert(&record("id2", "b"), &other).unwrap();

        let at = "2027-01-02T03:04:05Z";
        assert_eq!(db.replace_hash("id1", &new, at).unwrap(), Some(old));
        assert_eq!(db.replace_hash("missing", &old, at).unwrap(), None);
        // Another key's hash is refused and changes nothing.
        let later = "2027-02-02T03:04:05Z";
        assert!(db.replace_hash("id1", &other, later).is_err());

        let rows: HashMap<_, _> = db.load_all().unwrap().into_iter().collect();
        assert_eq!(rows.len(), 2);
        assert!(!rows.contains_key(&old));
        assert_eq!(rows[&other].secret_regenerated_at, None);
        rec.secret_regenerated_at = Some(at.into());
        assert_eq!(
            serde_json::to_value(&rows[&new]).unwrap(),
            serde_json::to_value(&rec).unwrap()
        );
    }

    #[test]
    fn an_edit_cannot_change_the_regeneration_date() {
        let (_dir, db) = temp_db();
        let (old, new) = (hash_token("old"), hash_token("new"));
        db.insert(&record("id1", "a"), &old).unwrap();
        let at = "2027-01-02T03:04:05Z";
        db.replace_hash("id1", &new, at).unwrap();

        // Even an edit built from a record that is out of date.
        for stale in [None, Some("2020-01-01T00:00:00Z".to_string())] {
            let mut rec = record("id1", "b");
            rec.secret_regenerated_at = stale;
            assert_eq!(db.update(&rec).unwrap(), Some(new));
            let got = db.get("id1").unwrap().unwrap();
            assert_eq!(got.name, "b");
            assert_eq!(got.secret_regenerated_at.as_deref(), Some(at));
        }
    }

    #[test]
    fn cache_replace_moves_the_hash_and_keeps_id_and_children() {
        let (old, new, child) = (hash_token("old"), hash_token("new"), hash_token("child"));
        let mut c = record("c1", "child");
        c.parent_id = Some("p1".into());
        let cache = TokenCache::new(vec![(old, record("p1", "before")), (child, c)]);

        cache.replace(&old, new, Arc::new(record("p1", "after")));

        assert!(cache.get(&old).is_none());
        assert_eq!(cache.get(&new).unwrap().name, "after");
        assert_eq!(cache.get_by_id("p1").unwrap().name, "after");
        let c = cache.get(&child).unwrap();
        assert_eq!(c.parent_id.as_deref(), Some("p1"));

        cache.remove(&new);
        assert!(cache.get_by_id("p1").is_none());
    }

    /// A v6 database predates `request_logs.service_tier`; the column has
    /// to appear on open, with rows written before it reading back as
    /// "no tier stated".
    #[test]
    fn migrates_a_v6_database_to_the_service_tier_column() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            // Full current schema, then the column dropped and the version
            // wound back — a v6 database in every way that matters here.
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO request_logs (id, created_at, token_id, model, path)
                     VALUES ('pre', 1, 'tok', 'm', '/v1/chat/completions')",
                    [],
                )?;
                conn.execute("ALTER TABLE request_logs DROP COLUMN service_tier", [])?;
                conn.pragma_update(None, "user_version", 6i64)?;
                Ok(())
            })
            .unwrap();
        }

        let db = Db::open(&path).unwrap();
        let (version, tier): (i64, Option<String>) = db
            .with_read(|conn| {
                Ok((
                    conn.query_row("PRAGMA user_version", [], |r| r.get(0))?,
                    conn.query_row(
                        "SELECT service_tier FROM request_logs WHERE id = 'pre'",
                        [],
                        |r| r.get(0),
                    )?,
                ))
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(tier, None, "a pre-v7 row must read back with no tier");
    }

    #[test]
    fn migrates_legacy_v1_database() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        // Hand-create the pre-versioning schema with one row.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE tokens (
                    id          TEXT PRIMARY KEY,
                    name        TEXT NOT NULL,
                    token_hash  TEXT NOT NULL UNIQUE,
                    created_at  TEXT NOT NULL
                );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO tokens (id, name, token_hash, created_at) VALUES (?1, ?2, ?3, ?4)",
                (
                    "old-id",
                    "old-key",
                    hex::encode(hash_token("old")),
                    "2025-01-01T00:00:00Z",
                ),
            )
            .unwrap();
        }

        let db = Db::open(&path).unwrap();
        let got = db.get("old-id").unwrap().unwrap();
        assert_eq!(got.name, "old-key");
        assert!(!got.disabled);
        assert_eq!(got.credit_limit, None);
        assert_eq!(got.credit_limit_reset, ResetInterval::Never);
        assert_eq!(got.allowed_models, None);

        let version: i64 = db
            .with_write(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        // request_logs exists and is queryable after migration.
        let count: i64 = db
            .with_read(|conn| {
                Ok(conn.query_row("SELECT COUNT(*) FROM request_logs", [], |r| r.get(0))?)
            })
            .unwrap();
        assert_eq!(count, 0);

        // Reopening an already-migrated database is a no-op.
        drop(db);
        let db = Db::open(&path).unwrap();
        assert_eq!(db.list().unwrap().len(), 1);
    }

    #[test]
    fn migrates_a_v7_database_to_the_new_access_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        // A v7 database: every table in its current shape except the three
        // columns this version adds, with a row in each table that gains one.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE tokens (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL, disabled INTEGER NOT NULL DEFAULT 0,
                    credit_limit REAL, credit_limit_reset TEXT NOT NULL DEFAULT 'never',
                    token_limit INTEGER, token_limit_reset TEXT NOT NULL DEFAULT 'never',
                    allowed_models TEXT);
                 CREATE TABLE backends (
                    name TEXT PRIMARY KEY, kinds TEXT NOT NULL, base_url TEXT NOT NULL,
                    api_key TEXT, api_key_env TEXT, anthropic_version TEXT,
                    inject_usage INTEGER NOT NULL DEFAULT 1,
                    scheduling_class TEXT NOT NULL DEFAULT 'unrestricted',
                    exclusive_group_id TEXT, max_concurrency INTEGER,
                    max_tokens_cap INTEGER, tok_s_estimate REAL);
                 CREATE TABLE models (
                    name TEXT PRIMARY KEY, aliases TEXT, pricing TEXT,
                    qos_max_wait_ms INTEGER, qos_background_max_wait_ms INTEGER,
                    on_shed_without_fallback TEXT NOT NULL DEFAULT 'wait');
                 CREATE TABLE model_targets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL,
                    position INTEGER NOT NULL, backend TEXT NOT NULL, rename TEXT,
                    weight INTEGER NOT NULL DEFAULT 1, pricing TEXT,
                    fallback_only INTEGER NOT NULL DEFAULT 0);
                 CREATE TABLE request_logs (
                    id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, token_id TEXT NOT NULL,
                    model TEXT NOT NULL, backend TEXT, upstream_model TEXT, path TEXT NOT NULL,
                    status INTEGER, streamed INTEGER NOT NULL DEFAULT 0, ttfb_ms INTEGER,
                    duration_ms INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER,
                    cached_tokens INTEGER, cache_write_tokens INTEGER, total_tokens INTEGER,
                    cost REAL, finish_reason TEXT, error TEXT, service_tier TEXT);
                 INSERT INTO tokens (id, name, token_hash, created_at)
                   VALUES ('k', 'key', 'aa', '2025-01-01T00:00:00Z');
                 INSERT INTO backends (name, kinds, base_url)
                   VALUES ('b', '[\"openai\"]', 'https://api.openai.com');
                 INSERT INTO models (name) VALUES ('m');
                 INSERT INTO model_targets (model, position, backend) VALUES ('m', 0, 'b');",
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 7).unwrap();
        }

        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        // Existing rows keep their old behavior: public model, no Anthropic
        // override, no forced-flex list.
        let (private, anthropic_base_url, flex_models): (bool, Option<String>, Option<String>) = db
            .with_read(|conn| {
                Ok((
                    conn.query_row("SELECT private FROM models WHERE name = 'm'", [], |r| {
                        r.get(0)
                    })?,
                    conn.query_row(
                        "SELECT anthropic_base_url FROM backends WHERE name = 'b'",
                        [],
                        |r| r.get(0),
                    )?,
                    conn.query_row("SELECT flex_models FROM tokens WHERE id = 'k'", [], |r| {
                        r.get(0)
                    })?,
                ))
            })
            .unwrap();
        assert!(!private);
        assert_eq!(anthropic_base_url, None);
        assert_eq!(flex_models, None);
    }

    #[test]
    fn migrates_v3_catalog_by_adding_model_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        // A v3 database: `models` exists without the aliases column.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE models (name TEXT PRIMARY KEY, pricing TEXT);
                 INSERT INTO models (name, pricing) VALUES ('gpt-4o', NULL);",
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 3).unwrap();
        }

        let db = Db::open(&path).unwrap();
        let aliases: Option<String> = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT aliases FROM models WHERE name = 'gpt-4o'",
                    [],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(aliases, None, "existing routes keep no aliases");
        let version: i64 = db
            .with_write(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn migrates_v5_catalog_by_adding_scheduling_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        // A v5 database: the catalog tables exist in their pre-scheduling
        // shape, with rows in them.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE backends (
                    name TEXT PRIMARY KEY, kinds TEXT NOT NULL, base_url TEXT NOT NULL,
                    api_key TEXT, api_key_env TEXT, anthropic_version TEXT,
                    inject_usage INTEGER NOT NULL DEFAULT 1);
                 CREATE TABLE models (name TEXT PRIMARY KEY, aliases TEXT, pricing TEXT);
                 CREATE TABLE model_targets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL,
                    position INTEGER NOT NULL, backend TEXT NOT NULL, rename TEXT,
                    weight INTEGER NOT NULL DEFAULT 1, pricing TEXT);
                 INSERT INTO backends (name, kinds, base_url)
                   VALUES ('openai', '[\"openai\"]', 'https://api.openai.com');
                 INSERT INTO models (name) VALUES ('gpt-4o');
                 INSERT INTO model_targets (model, position, backend)
                   VALUES ('gpt-4o', 0, 'openai');",
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 5).unwrap();
        }

        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_write(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        // Existing rows keep working and pick up defaults that reproduce
        // the pre-scheduling behavior: unscheduled, uncapped, no fallback.
        let (class, group, cap): (String, Option<String>, Option<i64>) = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT scheduling_class, exclusive_group_id, max_tokens_cap
                     FROM backends WHERE name = 'openai'",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )?)
            })
            .unwrap();
        assert_eq!(class, "unrestricted");
        assert_eq!(group, None);
        assert_eq!(cap, None);

        let (wait, on_shed): (Option<i64>, String) = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT qos_max_wait_ms, on_shed_without_fallback
                     FROM models WHERE name = 'gpt-4o'",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?)
            })
            .unwrap();
        assert_eq!(wait, None);
        assert_eq!(on_shed, "wait");

        let fallback_only: bool = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT fallback_only FROM model_targets WHERE model = 'gpt-4o'",
                    [],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert!(!fallback_only);

        // The new group table exists and starts empty.
        let groups: i64 = db
            .with_read(|conn| {
                Ok(conn.query_row("SELECT COUNT(*) FROM exclusive_groups", [], |r| r.get(0))?)
            })
            .unwrap();
        assert_eq!(groups, 0);
    }

    #[test]
    fn parent_child_round_trip_and_list_children() {
        let (_dir, db) = temp_db();
        let mut parent = record("p1", "shiso-staging");
        parent.can_create_children = true;
        db.insert(&parent, &hash_token("ptok")).unwrap();

        let mut c1 = record("c1", "agent-1");
        c1.parent_id = Some("p1".into());
        c1.created_at = "2026-01-01T00:00:01Z".into();
        let mut c2 = record("c2", "agent-2");
        c2.parent_id = Some("p1".into());
        c2.created_at = "2026-01-01T00:00:02Z".into();
        let other = record("o1", "other");
        db.insert(&c1, &hash_token("c1tok")).unwrap();
        db.insert(&c2, &hash_token("c2tok")).unwrap();
        db.insert(&other, &hash_token("otok")).unwrap();

        let got_parent = db.get("p1").unwrap().unwrap();
        assert!(got_parent.can_create_children);
        assert_eq!(got_parent.parent_id, None);

        let children = db.list_children("p1").unwrap();
        assert_eq!(children.len(), 2);
        assert_eq!(children[0].id, "c1");
        assert_eq!(children[0].parent_id.as_deref(), Some("p1"));
        assert!(!children[0].can_create_children);
        assert_eq!(children[1].id, "c2");

        let mut updated_parent = got_parent;
        updated_parent.can_create_children = false;
        db.update(&updated_parent).unwrap();
        assert!(!db.get("p1").unwrap().unwrap().can_create_children);
    }

    #[test]
    fn delete_cascade_removes_parent_and_children() {
        let (_dir, db) = temp_db();
        let mut parent = record("p1", "parent");
        parent.can_create_children = true;
        let phash = hash_token("ptok");
        db.insert(&parent, &phash).unwrap();

        let mut c1 = record("c1", "child1");
        c1.parent_id = Some("p1".into());
        let c1hash = hash_token("c1tok");
        let mut c2 = record("c2", "child2");
        c2.parent_id = Some("p1".into());
        let c2hash = hash_token("c2tok");
        let other = record("o1", "other");
        db.insert(&c1, &c1hash).unwrap();
        db.insert(&c2, &c2hash).unwrap();
        db.insert(&other, &hash_token("otok")).unwrap();

        let deleted = db.delete_cascade("p1").unwrap();
        assert_eq!(deleted.len(), 3);
        let remaining = db.list().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "o1");

        assert!(db.delete_cascade("missing").unwrap().is_empty());
    }

    #[test]
    fn token_cache_by_id_tracks_insert_and_remove() {
        let h1 = hash_token("tok1");
        let h2 = hash_token("tok2");
        let cache = TokenCache::new(vec![(h1, record("id1", "a"))]);
        assert_eq!(cache.get_by_id("id1").unwrap().name, "a");
        assert!(cache.get_by_id("id2").is_none());

        cache.insert(h2, Arc::new(record("id2", "b")));
        assert_eq!(cache.get_by_id("id2").unwrap().name, "b");

        cache.remove(&h1);
        assert!(cache.get(&h1).is_none());
        assert!(cache.get_by_id("id1").is_none());
        assert_eq!(cache.get_by_id("id2").unwrap().name, "b");
    }

    #[test]
    fn v8_to_v9_migration_adds_parent_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO tokens (id, name, token_hash, created_at)
                     VALUES ('pre', 'pre-key', '00', '2026-01-01T00:00:00Z')",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO request_logs (id, created_at, token_id, model, path)
                     VALUES ('log1', 1, 'pre', 'm', '/v1/chat/completions')",
                    [],
                )?;
                conn.execute("DROP INDEX IF EXISTS idx_tokens_parent", [])?;
                conn.execute("DROP INDEX IF EXISTS idx_logs_parent_time", [])?;
                conn.execute("ALTER TABLE tokens DROP COLUMN parent_id", [])?;
                conn.execute("ALTER TABLE tokens DROP COLUMN can_create_children", [])?;
                conn.execute("ALTER TABLE request_logs DROP COLUMN parent_token_id", [])?;
                conn.pragma_update(None, "user_version", 8i64)?;
                Ok(())
            })
            .unwrap();
        }

        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let rec = db.get("pre").unwrap().unwrap();
        assert_eq!(rec.parent_id, None);
        assert!(!rec.can_create_children);

        let parent_token_id: Option<String> = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT parent_token_id FROM request_logs WHERE id = 'log1'",
                    [],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(parent_token_id, None);
    }

    #[test]
    fn v9_to_v10_migration_adds_the_image_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO request_logs (id, created_at, token_id, model, path)
                     VALUES ('log1', 1, 'pre', 'm', '/v1/images/generations')",
                    [],
                )?;
                conn.execute("ALTER TABLE request_logs DROP COLUMN image_count", [])?;
                conn.pragma_update(None, "user_version", 9i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let count: Option<i64> = db
            .with_read(|conn| {
                Ok(conn.query_row(
                    "SELECT image_count FROM request_logs WHERE id = 'log1'",
                    [],
                    |r| r.get(0),
                )?)
            })
            .unwrap();
        assert_eq!(count, None);
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn v10_to_v11_migration_adds_model_metadata_and_target_url() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO models (name, private, on_shed_without_fallback)
                     VALUES ('pre-model', 0, 'wait')",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO model_targets (model, position, backend, weight, fallback_only)
                     VALUES ('pre-model', 0, 'b1', 1, 0)",
                    [],
                )?;
                conn.execute("ALTER TABLE models DROP COLUMN model_type", [])?;
                conn.execute("ALTER TABLE models DROP COLUMN tags", [])?;
                conn.execute("ALTER TABLE model_targets DROP COLUMN url", [])?;
                conn.pragma_update(None, "user_version", 10i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let (version, model_type, tags, url): (
            i64,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = db
            .with_read(|conn| {
                Ok((
                    conn.query_row("PRAGMA user_version", [], |r| r.get(0))?,
                    conn.query_row(
                        "SELECT model_type FROM models WHERE name = 'pre-model'",
                        [],
                        |r| r.get(0),
                    )?,
                    conn.query_row(
                        "SELECT tags FROM models WHERE name = 'pre-model'",
                        [],
                        |r| r.get(0),
                    )?,
                    conn.query_row(
                        "SELECT url FROM model_targets WHERE model = 'pre-model'",
                        [],
                        |r| r.get(0),
                    )?,
                ))
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(model_type, None);
        assert_eq!(tags, None);
        assert_eq!(url, None);
    }

    #[test]
    fn v13_to_v14_migration_adds_the_upstream_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO models (name, private, on_shed_without_fallback)
                     VALUES ('pre-model', 0, 'wait')",
                    [],
                )?;
                conn.execute("ALTER TABLE models DROP COLUMN upstream_timeout_ms", [])?;
                conn.pragma_update(None, "user_version", 13i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let (version, timeout): (i64, Option<i64>) = db
            .with_read(|conn| {
                Ok((
                    conn.query_row("PRAGMA user_version", [], |r| r.get(0))?,
                    conn.query_row(
                        "SELECT upstream_timeout_ms FROM models WHERE name = 'pre-model'",
                        [],
                        |r| r.get(0),
                    )?,
                ))
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(timeout, None);
    }

    #[test]
    fn migrates_legacy_backends_and_targets_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO backends (name, kinds, base_url, inject_usage, scheduling_class)
                     VALUES ('legacy-b', '[\"openai\"]', 'https://api.example.com', 1, 'unrestricted')",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO models (name, private, on_shed_without_fallback)
                     VALUES ('legacy-m', 0, 'wait')",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO model_targets (model, position, backend, weight, fallback_only, image_api)
                     VALUES ('legacy-m', 0, 'legacy-b', 1, 0, 'none')",
                    [],
                )?;
                conn.execute("ALTER TABLE backends DROP COLUMN provider_type", [])?;
                conn.execute("ALTER TABLE backends DROP COLUMN provider_config", [])?;
                conn.execute("ALTER TABLE model_targets DROP COLUMN priority", [])?;
                conn.pragma_update(None, "user_version", 14i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let catalog = crate::catalog::load_all(&db).unwrap();
        assert_eq!(catalog.backends.len(), 1);
        assert_eq!(
            catalog.backends[0].provider_type,
            crate::providers::ProviderType::Generic
        );
        assert_eq!(
            catalog.backends[0].provider_config,
            crate::providers::ProviderConfig::Generic
        );
        assert_eq!(catalog.models.len(), 1);
        assert_eq!(catalog.models[0].targets.len(), 1);
        assert_eq!(catalog.models[0].targets[0].priority, 0);
    }

    #[test]
    fn v16_adds_local_budget_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v15.db");
        {
            let db = Db::open(&path).unwrap();
            db.with_write(|conn| {
                conn.execute(
                    "INSERT INTO backends (name, kinds, base_url, inject_usage, scheduling_class)
                     VALUES ('legacy-b', '[\"anthropic\"]', 'https://api.anthropic.com', 1, 'unrestricted')",
                    [],
                )?;
                let cols = table_columns(conn, "backends")?;
                if cols.contains("budget_limit_usd") {
                    conn.execute("ALTER TABLE backends DROP COLUMN budget_limit_usd", [])?;
                }
                if cols.contains("budget_reset_interval") {
                    conn.execute("ALTER TABLE backends DROP COLUMN budget_reset_interval", [])?;
                }
                conn.pragma_update(None, "user_version", 15i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let catalog = crate::catalog::load_all(&db).unwrap();
        assert_eq!(catalog.backends.len(), 1);
        assert_eq!(catalog.backends[0].budget_limit_usd, None);
        assert_eq!(
            catalog.backends[0].budget_reset_interval,
            ResetInterval::Monthly
        );
    }
    #[test]
    fn v16_to_v17_migration_adds_the_regeneration_date() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v16.db");
        let (parent, child) = (hash_token("parent"), hash_token("child"));
        {
            let db = Db::open(&path).unwrap();
            db.insert(&record("p", "parent"), &parent).unwrap();
            let mut c = record("c", "child");
            c.parent_id = Some("p".into());
            c.credit_limit = Some(2.5);
            db.insert(&c, &child).unwrap();
            db.with_write(|conn| {
                conn.execute("ALTER TABLE tokens DROP COLUMN secret_regenerated_at", [])?;
                conn.pragma_update(None, "user_version", 16i64)?;
                Ok(())
            })
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let version: i64 = db
            .with_read(|conn| Ok(conn.query_row("PRAGMA user_version", [], |r| r.get(0))?))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let rows: HashMap<_, _> = db.load_all().unwrap().into_iter().collect();
        assert_eq!(rows.len(), 2);
        assert!(rows.values().all(|r| r.secret_regenerated_at.is_none()));
        assert_eq!(rows[&child].parent_id.as_deref(), Some("p"));
        assert_eq!(rows[&child].credit_limit, Some(2.5));

        // The migrated column takes a date, and a later open keeps it.
        let at = now_rfc3339();
        let new = hash_token("new");
        assert_eq!(db.replace_hash("p", &new, &at).unwrap(), Some(parent));
        drop(db);
        let rows: HashMap<_, _> = Db::open(&path)
            .unwrap()
            .load_all()
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(rows[&new].secret_regenerated_at, Some(at));
    }
}
