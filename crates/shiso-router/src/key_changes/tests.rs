//! Forced interleavings: a handler is started while the test holds the
//! key-change lock, the test changes the same keys, and only then does the
//! handler get its turn.

use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::time::Duration;

use axum::extract::{Path, State};
use axum::{Extension, Json};
use futures_util::FutureExt;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::*;
use crate::admin;
use crate::auth::CallerHash;
use crate::client_keys;
use crate::config::Config;
use crate::limits::RequestUsage;
use crate::tokens::{Db, hash_token};

const PARENT: &str = "sk-parent";
const CHILD: &str = "sk-child";
const NEW: &str = "sk-new";

type Pending = Pin<Box<dyn Future<Output = Result<(), AppError>>>>;

struct Fixture {
    state: AppState,
    _dir: tempfile::TempDir,
}

/// A parent `p` that may create children, and its child `c`.
fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.db");
    let cfg: Config = toml::from_str(&format!(
        "listen = \"127.0.0.1:0\"\nsqlite_path = {path:?}\nadmin_token = \"admin\"\n"
    ))
    .unwrap();
    let db = Db::open(&path).unwrap();
    let (log_sink, _writer) = crate::logging::start_writer(db.clone());
    let state = AppState::from_config(&cfg, db, log_sink).unwrap();
    let parent = KeyRecord {
        id: "p".into(),
        can_create_children: true,
        ..KeyRecord::new("parent".into())
    };
    let child = KeyRecord {
        id: "c".into(),
        parent_id: Some("p".into()),
        ..KeyRecord::new("child".into())
    };
    insert(&state, hash_token(PARENT), &parent).unwrap();
    insert(&state, hash_token(CHILD), &child).unwrap();
    Fixture { state, _dir: dir }
}

fn body<T: DeserializeOwned>(v: Value) -> Json<T> {
    Json(serde_json::from_value(v).unwrap())
}

fn admin_create(s: &AppState) -> Pending {
    let f = admin::create_token(State(s.clone()), body(json!({"name": "made"})));
    Box::pin(f.map(|r| r.map(drop)))
}

fn admin_edit(s: &AppState, id: &str, patch: Value) -> Pending {
    let f = admin::update_token(State(s.clone()), Path(id.into()), body(patch));
    Box::pin(f.map(|r| r.map(drop)))
}

fn admin_delete(s: &AppState, id: &str) -> Pending {
    let f = admin::delete_token(State(s.clone()), Path(id.into()));
    Box::pin(f.map(|r| r.map(drop)))
}

fn service_create(s: &AppState, caller: &str) -> Pending {
    let caller = Extension(CallerHash::of(caller));
    let f = client_keys::create_child_key(State(s.clone()), caller, body(json!({"name": "made"})));
    Box::pin(f.map(|r| r.map(drop)))
}

fn service_edit(s: &AppState, caller: &str, id: &str, patch: Value) -> Pending {
    let caller = Extension(CallerHash::of(caller));
    let f = client_keys::update_child_key(State(s.clone()), caller, Path(id.into()), body(patch));
    Box::pin(f.map(|r| r.map(drop)))
}

fn service_delete(s: &AppState, caller: &str, id: &str) -> Pending {
    let caller = Extension(CallerHash::of(caller));
    let f = client_keys::delete_child_key(State(s.clone()), caller, Path(id.into()));
    Box::pin(f.map(|r| r.map(drop)))
}

fn admin_regenerate(s: &AppState, id: &str) -> Pending {
    let f = admin::regenerate_token(State(s.clone()), Path(id.into()));
    Box::pin(f.map(|r| r.map(drop)))
}

fn self_regenerate(s: &AppState, caller: &str) -> Pending {
    let caller = Extension(CallerHash::of(caller));
    let f = client_keys::regenerate_self(State(s.clone()), caller);
    Box::pin(f.map(|r| r.map(drop)))
}

fn service_regenerate(s: &AppState, caller: &str, id: &str) -> Pending {
    let caller = Extension(CallerHash::of(caller));
    let f = client_keys::regenerate_child_key(State(s.clone()), caller, Path(id.into()));
    Box::pin(f.map(|r| r.map(drop)))
}

/// Starts `waiting`, lets `first` win the lock against it, and returns what
/// `waiting` answers afterwards.
async fn after(
    s: &AppState,
    mut waiting: Pending,
    first: impl FnOnce(&AppState),
) -> Result<(), AppError> {
    s.with_key_changes(|| {
        assert!(
            (&mut waiting).now_or_never().is_none(),
            "a key change must wait for the lock"
        );
        // A correct handler is stuck at the lock however long this is; one
        // that reads before taking it has now read the old state.
        std::thread::sleep(Duration::from_millis(50));
        first(s);
    });
    waiting.await
}

/// What the regeneration routes do inside their own change, with a secret
/// the test knows.
fn replace(s: &AppState, id: &str, token: &str) {
    let target = s.db.get(id).unwrap().unwrap();
    regenerate(s, "test", target, hash_token(token)).unwrap();
}

/// When key `id` last got a new secret, which must be RFC 3339 in UTC.
fn regenerated_at(s: &AppState, id: &str) -> Option<String> {
    let at = s.db.get(id).unwrap().unwrap().secret_regenerated_at;
    if let Some(at) = &at {
        let format = &time::format_description::well_known::Rfc3339;
        let parsed = time::OffsetDateTime::parse(at, format).unwrap();
        assert!(parsed.offset().is_utc());
    }
    at
}

fn delete(s: &AppState, id: &str) {
    for (id, hash) in s.db.delete_cascade(id).unwrap() {
        evict(s, &id, &hash);
    }
}

fn edit(s: &AppState, id: &str, change: impl FnOnce(&mut KeyRecord)) {
    let before = s.db.get(id).unwrap().unwrap();
    let mut record = before.clone();
    change(&mut record);
    update(s, &before, &record).unwrap();
}

/// Status a request with `token` gets from authentication.
fn auth(s: &AppState, token: &str) -> u16 {
    status(CallerHash::of(token).authorize(&s.token_cache).map(drop))
}

fn status(r: Result<(), AppError>) -> u16 {
    r.map_or_else(|e| e.status().as_u16(), |()| 200)
}

/// Cache and database hold the same keys under the same hashes.
fn assert_in_sync(s: &AppState) {
    for (hash, record) in s.db.load_all().unwrap() {
        let want = serde_json::to_value(&record).unwrap();
        let by_hash = s.token_cache.get(&hash).expect("stored key is cached");
        let by_id = s.token_cache.get_by_id(&record.id).expect("cached by id");
        assert_eq!(serde_json::to_value(&*by_hash).unwrap(), want);
        assert_eq!(serde_json::to_value(&*by_id).unwrap(), want);
    }
}

#[tokio::test]
async fn an_edit_behind_a_delete_does_not_revive_the_key() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        // A limit edit also rebuilds usage counters, which must not return.
        let patch = json!({"name": "x", "token_limit": 5});
        let waiting = if service {
            service_edit(&s, PARENT, "c", patch)
        } else {
            admin_edit(&s, "c", patch)
        };
        let got = after(&s, waiting, |s| delete(s, "c")).await;
        assert_eq!(status(got), 404, "service={service}");
        assert_eq!(auth(&s, CHILD), 401);
        assert!(s.token_cache.get_by_id("c").is_none());
        assert!(s.db.get("c").unwrap().is_none());
    }
}

#[tokio::test]
async fn an_edit_behind_a_replacement_keeps_the_new_secret_only() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let patch = json!({"name": "x"});
        let waiting = if service {
            service_edit(&s, PARENT, "c", patch)
        } else {
            admin_edit(&s, "c", patch)
        };
        let mut date = None;
        let got = after(&s, waiting, |s| {
            replace(s, "c", NEW);
            date = regenerated_at(s, "c");
        })
        .await;
        assert_eq!(status(got), 200, "service={service}");
        assert_eq!(auth(&s, CHILD), 401);
        assert_eq!(auth(&s, NEW), 200);
        assert!(date.is_some());
        assert_eq!(regenerated_at(&s, "c"), date, "the edit keeps the date");
        assert_eq!(s.token_cache.get_by_id("c").unwrap().name, "x");
        assert_in_sync(&s);
    }
}

#[tokio::test]
async fn a_replacement_behind_an_edit_keeps_the_edit() {
    type Start = fn(&AppState) -> Pending;
    let routes: [(&str, &str, Start); 3] = [
        ("p", PARENT, |s| admin_regenerate(s, "p")),
        ("p", PARENT, |s| self_regenerate(s, PARENT)),
        ("c", CHILD, |s| service_regenerate(s, PARENT, "c")),
    ];
    for (id, old, start) in routes {
        let Fixture { state: s, _dir } = fixture();
        let got = after(&s, start(&s), |s| {
            edit(s, id, |r| {
                r.name = "x".into();
                r.token_limit = Some(7);
            });
        })
        .await;
        assert_eq!(status(got), 200);
        assert_eq!(auth(&s, old), 401);
        if id == "p" {
            assert_eq!(auth(&s, CHILD), 200, "children survive the replacement");
        }
        let record = s.token_cache.get_by_id(id).unwrap();
        assert_eq!(record.name, "x");
        assert_eq!(record.token_limit, Some(7));
        assert!(regenerated_at(&s, id).is_some());
        assert_in_sync(&s);
    }
}

#[tokio::test]
async fn a_regeneration_behind_a_delete_does_not_revive_the_key() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let waiting = if service {
            service_regenerate(&s, PARENT, "c")
        } else {
            admin_regenerate(&s, "c")
        };
        let got = after(&s, waiting, |s| delete(s, "c")).await;
        assert_eq!(status(got), 404, "service={service}");
        assert!(s.token_cache.get_by_id("c").is_none());
        assert!(s.db.get("c").unwrap().is_none());
    }
}

#[tokio::test]
async fn a_second_regeneration_replaces_the_first() {
    let Fixture { state: s, _dir } = fixture();
    let got = after(&s, admin_regenerate(&s, "p"), |s| replace(s, "p", NEW)).await;
    assert_eq!(status(got), 200);
    assert_eq!(auth(&s, PARENT), 401);
    assert_eq!(auth(&s, NEW), 401, "only the later secret works");
    assert_eq!(s.db.load_all().unwrap().len(), 2);
    assert_in_sync(&s);
}

#[tokio::test]
async fn a_storage_failure_leaves_the_old_secret_working() {
    let Fixture { state: s, _dir } = fixture();
    s.db.with_write(|conn| {
        conn.execute_batch(
            "CREATE TRIGGER broken BEFORE UPDATE ON tokens
             BEGIN SELECT RAISE(ABORT, 'disk failure'); END",
        )?;
        Ok(())
    })
    .unwrap();
    assert_eq!(status(admin_regenerate(&s, "p").await), 500);
    assert_eq!(status(self_regenerate(&s, PARENT).await), 500);
    assert_eq!(status(service_regenerate(&s, PARENT, "c").await), 500);
    assert_eq!(auth(&s, PARENT), 200);
    assert_eq!(auth(&s, CHILD), 200);
    assert_eq!(regenerated_at(&s, "p"), None);
    assert_in_sync(&s);
}

#[tokio::test]
async fn a_delete_behind_a_replacement_rejects_both_secrets() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let waiting = if service {
            service_delete(&s, PARENT, "c")
        } else {
            admin_delete(&s, "c")
        };
        let got = after(&s, waiting, |s| replace(s, "c", NEW)).await;
        assert_eq!(status(got), 200, "service={service}");
        assert_eq!(auth(&s, CHILD), 401);
        assert_eq!(auth(&s, NEW), 401);
        assert!(s.token_cache.get_by_id("c").is_none());
    }
}

#[tokio::test]
async fn overlapping_edits_both_apply() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let patch = json!({"name": "x"});
        let waiting = if service {
            service_edit(&s, PARENT, "c", patch)
        } else {
            admin_edit(&s, "c", patch)
        };
        let got = after(&s, waiting, |s| {
            edit(s, "c", |r| {
                r.disabled = true;
                r.token_limit = Some(7);
            });
        })
        .await;
        assert_eq!(status(got), 200, "service={service}");
        let record = s.db.get("c").unwrap().unwrap();
        assert_eq!(record.name, "x");
        assert!(record.disabled, "a stale edit must not re-enable the key");
        assert_eq!(record.token_limit, Some(7));
        assert_eq!(auth(&s, CHILD), 403);
        assert_in_sync(&s);
    }
}

#[tokio::test]
async fn a_waiting_service_caller_is_checked_again() {
    type Change = fn(&AppState);
    let changes: [(&str, Change, u16); 3] = [
        ("replaced", |s| replace(s, "p", NEW), 401),
        ("deleted", |s| delete(s, "p"), 401),
        ("disabled", |s| edit(s, "p", |r| r.disabled = true), 403),
    ];
    for (what, change, want) in changes {
        for op in ["create", "edit", "delete", "self", "regenerate"] {
            let Fixture { state: s, _dir } = fixture();
            let waiting = match op {
                "create" => service_create(&s, PARENT),
                "edit" => service_edit(&s, PARENT, "c", json!({"name": "x"})),
                "self" => self_regenerate(&s, PARENT),
                "regenerate" => service_regenerate(&s, PARENT, "c"),
                _ => service_delete(&s, PARENT, "c"),
            };
            let got = after(&s, waiting, change).await;
            assert_eq!(status(got), want, "{op} by a {what} caller");
            let left = s.db.list().unwrap();
            assert_eq!(left.len(), if what == "deleted" { 0 } else { 2 });
            assert!(left.iter().all(|r| r.name != "x" && r.name != "made"));
            if what == "replaced" {
                assert_eq!(auth(&s, NEW), 200, "{op} leaves the newest secret");
            }
            if what != "deleted" {
                assert_eq!(regenerated_at(&s, "c"), None);
            }
            assert_in_sync(&s);
        }
    }
}

#[tokio::test]
async fn a_waiting_request_uses_the_callers_current_permissions() {
    let Fixture { state: s, _dir } = fixture();
    let got = after(&s, service_create(&s, PARENT), |s| {
        edit(s, "p", |r| r.can_create_children = false);
    })
    .await;
    assert_eq!(status(got), 403);

    for own in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let waiting = if own {
            self_regenerate(&s, PARENT)
        } else {
            service_regenerate(&s, PARENT, "c")
        };
        let got = after(&s, waiting, |s| {
            edit(s, "p", |r| r.can_create_children = false);
        })
        .await;
        assert_eq!(status(got), 403, "own={own}");
        assert_eq!(auth(&s, PARENT), 200);
        assert_eq!(auth(&s, CHILD), 200);
    }

    // An inherited allowlist is the one in force when the child is made.
    let Fixture { state: s, _dir } = fixture();
    let got = after(&s, service_create(&s, PARENT), |s| {
        edit(s, "p", |r| r.allowed_models = Some(vec!["m".into()]));
    })
    .await;
    assert_eq!(status(got), 200);
    let children = s.db.list_children("p").unwrap();
    let made = children.iter().find(|r| r.name == "made").unwrap();
    assert_eq!(made.allowed_models, Some(vec!["m".to_string()]));
}

#[tokio::test]
async fn child_callers_and_foreign_keys_are_refused() {
    let Fixture { state: s, _dir } = fixture();
    let patch = json!({"name": "x"});
    assert_eq!(status(service_create(&s, CHILD).await), 403);
    assert_eq!(
        status(service_edit(&s, CHILD, "c", patch.clone()).await),
        403
    );
    assert_eq!(status(service_delete(&s, CHILD, "c").await), 403);
    // A parent's own key is not one of its children.
    assert_eq!(status(service_edit(&s, PARENT, "p", patch).await), 404);
    assert_eq!(status(service_delete(&s, PARENT, "p").await), 404);

    // The child of a parent disabled meanwhile learns about the parent.
    let got = after(&s, service_create(&s, CHILD), |s| {
        edit(s, "p", |r| r.disabled = true);
    })
    .await;
    assert!(matches!(got, Err(AppError::Forbidden(m)) if m.contains("parent")));
}

/// Starts a change, drops its future while it still waits (what the server
/// does when the client disconnects), and returns once `done` is in the
/// database and the change has left the lock.
async fn disconnected(s: &AppState, mut request: Pending, done: impl Fn(&AppState) -> bool) {
    s.with_key_changes(|| {
        assert!((&mut request).now_or_never().is_none());
        drop(request);
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        while !done(s) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a started change finishes without its caller");
    s.with_key_changes(|| ());
}

#[tokio::test]
async fn a_disconnect_never_splits_database_and_cache() {
    for service in [false, true] {
        let Fixture { state: s, _dir } = fixture();
        let request = if service {
            service_create(&s, PARENT)
        } else {
            admin_create(&s)
        };
        disconnected(&s, request, |s| s.db.list().unwrap().len() == 3).await;
        assert_in_sync(&s);

        let patch = json!({"disabled": true});
        let request = if service {
            service_edit(&s, PARENT, "c", patch)
        } else {
            admin_edit(&s, "c", patch)
        };
        disconnected(&s, request, |s| s.db.get("c").unwrap().unwrap().disabled).await;
        assert_eq!(auth(&s, CHILD), 403);
        assert_in_sync(&s);

        edit(&s, "c", |r| r.disabled = false);
        assert_eq!(auth(&s, CHILD), 200);
        let request = if service {
            service_regenerate(&s, PARENT, "c")
        } else {
            admin_regenerate(&s, "c")
        };
        disconnected(&s, request, |s| regenerated_at(s, "c").is_some()).await;
        assert_eq!(auth(&s, CHILD), 401);
        assert_in_sync(&s);
        replace(&s, "c", CHILD);

        let request = if service {
            service_delete(&s, PARENT, "c")
        } else {
            admin_delete(&s, "c")
        };
        disconnected(&s, request, |s| s.db.get("c").unwrap().is_none()).await;
        assert_eq!(auth(&s, CHILD), 401);
        assert!(s.token_cache.get_by_id("c").is_none());

        let request = if service {
            self_regenerate(&s, PARENT)
        } else {
            admin_regenerate(&s, "p")
        };
        disconnected(&s, request, |s| regenerated_at(s, "p").is_some()).await;
        assert_eq!(auth(&s, PARENT), 401);
        assert_in_sync(&s);
    }
}

#[tokio::test]
async fn a_replaced_key_keeps_its_spent_budget() {
    let Fixture { state: s, _dir } = fixture();
    s.with_key_changes(|| edit(&s, "p", |r| r.token_limit = Some(10)));
    let now = time::OffsetDateTime::now_utc();
    let old = s.token_cache.get_by_id("p").unwrap();
    let child = s.token_cache.get_by_id("c").unwrap();
    let usage = RequestUsage {
        total_tokens: 5,
        ..RequestUsage::default()
    };
    s.usage_tracker.accrue(&old, None, usage, now);
    s.with_key_changes(|| replace(&s, "p", NEW));

    let current = s.token_cache.get(&hash_token(NEW)).unwrap();
    assert_eq!(s.usage_tracker.snapshot(&current, now).tokens, 5);
    assert!(s.usage_tracker.check(&current, now).is_ok());
    // A child's spending still counts against the replaced parent.
    s.usage_tracker.accrue(&child, Some(&current), usage, now);
    assert!(s.usage_tracker.check(&current, now).is_err());
}

#[tokio::test]
async fn a_panic_does_not_end_key_changes() {
    let Fixture { state: s, _dir } = fixture();
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        s.with_key_changes(|| {
            s.db.with_write(|_| -> anyhow::Result<()> { std::panic::resume_unwind(Box::new(())) })
        })
    }));
    assert!(panicked.is_err());
    assert_eq!(status(admin_edit(&s, "c", json!({"name": "x"})).await), 200);
    assert_eq!(status(service_delete(&s, PARENT, "c").await), 200);
    assert_eq!(auth(&s, CHILD), 401);
}
