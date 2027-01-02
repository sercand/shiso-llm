//! API-key changes, serialized.
//!
//! Authentication trusts [`TokenCache`](crate::tokens::TokenCache), so a
//! deleted key whose hash stays there (or returns there) keeps working until
//! a restart. Every handler that changes a key therefore does all of its work
//! inside [`run`]: the first read, the permission check, the database write
//! and the cache update.

use std::sync::Arc;

use crate::error::AppError;
use crate::state::AppState;
use crate::tokens::KeyRecord;

/// Runs `change` on a blocking thread while holding the key-change lock.
///
/// A blocking task runs to its end even when the future awaiting it is
/// dropped, so a caller that disconnects cannot leave the database changed
/// and the cache not. `change` must not panic between the two.
pub(crate) async fn run<T, F>(state: &AppState, change: F) -> Result<T, AppError>
where
    F: FnOnce(&AppState) -> Result<T, AppError> + Send + 'static,
    T: Send + 'static,
{
    let state = state.clone();
    tokio::task::spawn_blocking(move || state.with_key_changes(|| change(&state)))
        .await
        .map_err(|e| AppError::Internal(e.to_string()))?
}

/// Stores a new key and starts accepting it. Call inside [`run`].
pub(crate) fn insert(state: &AppState, hash: [u8; 32], record: &KeyRecord) -> Result<(), AppError> {
    state.db.insert(record, &hash)?;
    state.token_cache.insert(hash, Arc::new(record.clone()));
    Ok(())
}

/// Stores an edited key and, when its limits changed, recomputes its usage
/// windows. Call inside [`run`], with `before` read in the same call.
pub(crate) fn update(
    state: &AppState,
    before: &KeyRecord,
    record: &KeyRecord,
) -> Result<(), AppError> {
    let hash = state.db.update(record)?.ok_or(AppError::NotFound)?;
    state.token_cache.insert(hash, Arc::new(record.clone()));

    let limits_changed = record.credit_limit != before.credit_limit
        || record.credit_limit_reset != before.credit_limit_reset
        || record.token_limit != before.token_limit
        || record.token_limit_reset != before.token_limit_reset;
    if limits_changed {
        // Interval changes move the window boundary; recompute the sums
        // from request_logs so enforcement matches the new window. Still
        // under the lock, so it cannot bring back the usage entry of a key
        // deleted meanwhile, or apply an older edit's interval last.
        state
            .usage_tracker
            .warm_key(&state.db, record, time::OffsetDateTime::now_utc())?;
    }
    Ok(())
}

/// Stops accepting a key already deleted from the database. Call inside
/// [`run`].
pub(crate) fn evict(state: &AppState, id: &str, hash: &[u8; 32]) {
    state.token_cache.remove(hash);
    state.usage_tracker.remove(id);
}

#[cfg(test)]
mod tests;
