//! Integration tests for `shiso-router`.

#![expect(
    clippy::unwrap_used,
    clippy::pedantic,
    reason = "integration tests use unwrap on test setup and wiremock assertions"
)]

use std::net::SocketAddr;
use std::path::PathBuf;

use wiremock::matchers::{body_json_string, header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

use shiso_router::config::Config;
use shiso_router::state::AppState;
use shiso_router::tokens::Db;

/// Caps concurrent live `TestRouter` instances so the parallel integration
/// test suite stays comfortably under macOS's default 256-FD soft limit.
const MAX_CONCURRENT_ROUTERS: usize = 4;
static ROUTER_SLOTS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_CONCURRENT_ROUTERS);

struct TestRouter {
    addr: SocketAddr,
    admin_token: String,
    client: reqwest::Client,
    sqlite_path: PathBuf,
    state: AppState,
    _tmp: tempfile::TempDir,
    server_tasks: Vec<tokio::task::AbortHandle>,
    _slot: tokio::sync::SemaphorePermit<'static>,
}

impl Drop for TestRouter {
    fn drop(&mut self) {
        for task in &self.server_tasks {
            task.abort();
        }
    }
}
#[derive(serde::Deserialize, Default)]
struct TestSeed {
    #[serde(default)]
    exclusive_groups: Vec<TestGroupSeed>,
    #[serde(default)]
    backends: Vec<TestBackendSeed>,
    #[serde(default)]
    models: Vec<TestModelSeed>,
}

#[derive(serde::Deserialize)]
struct TestGroupSeed {
    id: String,
    min_hold_ms: i64,
    max_hold_ms: i64,
    drain_timeout_ms: i64,
}

#[derive(serde::Deserialize)]
struct TestBackendSeed {
    name: String,
    #[serde(deserialize_with = "test_kind_one_or_many")]
    kind: Vec<shiso_router::catalog::BackendKind>,
    base_url: String,
    #[serde(default)]
    anthropic_base_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    api_key_env: Option<String>,
    #[serde(default)]
    anthropic_version: Option<String>,
    #[serde(default = "default_true")]
    inject_usage: bool,
    #[serde(default)]
    scheduling_class: shiso_router::catalog::SchedulingClass,
    #[serde(default)]
    exclusive_group: Option<String>,
    #[serde(default)]
    max_concurrency: Option<u32>,
    #[serde(default)]
    max_tokens_cap: Option<i64>,
    #[serde(default)]
    tok_s_estimate: Option<f64>,
}

fn default_true() -> bool {
    true
}

fn test_kind_one_or_many<'de, D>(de: D) -> Result<Vec<shiso_router::catalog::BackendKind>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(shiso_router::catalog::BackendKind),
        Many(Vec<shiso_router::catalog::BackendKind>),
    }
    Ok(match <OneOrMany as serde::Deserialize>::deserialize(de)? {
        OneOrMany::One(k) => vec![k],
        OneOrMany::Many(v) => v,
    })
}

#[derive(serde::Deserialize)]
struct TestModelSeed {
    name: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default)]
    private: bool,
    #[serde(default)]
    model_type: Option<shiso_router::catalog::ModelType>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    pricing: Option<shiso_router::catalog::PricingCfg>,
    #[serde(default)]
    qos: Option<TestQosSeed>,
    #[serde(default)]
    on_shed_without_fallback: shiso_router::catalog::OnShedWithoutFallback,
    #[serde(default)]
    upstream_timeout_ms: Option<i64>,
    #[serde(default)]
    targets: Vec<TestTargetSeed>,
}

#[derive(serde::Deserialize)]
struct TestQosSeed {
    max_wait_ms: Option<i64>,
    background_max_wait_ms: Option<i64>,
}

#[derive(serde::Deserialize)]
struct TestTargetSeed {
    backend: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default = "default_weight")]
    weight: u32,
    #[serde(default)]
    pricing: Option<shiso_router::catalog::PricingCfg>,
    #[serde(default)]
    fallback_only: bool,
    #[serde(default)]
    image_api: shiso_router::catalog::ImageApi,
    #[serde(default)]
    edit_url: Option<String>,
}

fn default_weight() -> u32 {
    1
}

fn seed_test_db(db: &Db, config_body: &str) {
    if config_body.trim().is_empty() {
        return;
    }
    let seed: TestSeed = toml::from_str(config_body).expect("valid test seed toml");
    for g in seed.exclusive_groups {
        let def = shiso_router::catalog::GroupDef {
            id: g.id,
            min_hold_ms: g.min_hold_ms,
            max_hold_ms: g.max_hold_ms,
            drain_timeout_ms: g.drain_timeout_ms,
        };
        shiso_router::catalog::insert_group(db, &def).expect("insert test group");
    }
    for b in seed.backends {
        let def = shiso_router::catalog::BackendDef {
            name: b.name,
            kinds: b.kind,
            base_url: b.base_url,
            anthropic_base_url: b.anthropic_base_url,
            api_key: b.api_key,
            api_key_env: b.api_key_env,
            anthropic_version: b.anthropic_version,
            inject_usage: b.inject_usage,
            scheduling_class: b.scheduling_class,
            exclusive_group_id: b.exclusive_group,
            max_concurrency: b.max_concurrency,
            max_tokens_cap: b.max_tokens_cap,
            tok_s_estimate: b.tok_s_estimate,
            provider_type: shiso_router::providers::ProviderType::Generic,
            provider_config: shiso_router::providers::ProviderConfig::Generic,
            budget_limit_usd: None,
            budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
        };
        shiso_router::catalog::insert_backend(db, &def).expect("insert test backend");
    }
    for m in seed.models {
        let def = shiso_router::catalog::ModelDef {
            name: m.name,
            aliases: m.aliases,
            private: m.private,
            model_type: m.model_type,
            tags: m.tags,
            pricing: m.pricing,
            qos_max_wait_ms: m.qos.as_ref().and_then(|q| q.max_wait_ms),
            qos_background_max_wait_ms: m.qos.as_ref().and_then(|q| q.background_max_wait_ms),
            on_shed_without_fallback: m.on_shed_without_fallback,
            upstream_timeout_ms: m.upstream_timeout_ms,
            targets: m
                .targets
                .into_iter()
                .map(|t| shiso_router::catalog::TargetDef {
                    backend: t.backend,
                    model: t.model,
                    url: t.url,
                    weight: t.weight,
                    pricing: t.pricing,
                    fallback_only: t.fallback_only,
                    image_api: t.image_api,
                    edit_url: t.edit_url,
                    priority: 0,
                })
                .collect(),
        };
        shiso_router::catalog::insert_model(db, &def).expect("insert test model");
    }
}

impl TestRouter {
    /// Boots the router in-process on an ephemeral port with a temp SQLite
    /// database and the given config body (listen/sqlite_path prepended).
    async fn start(config_body: &str) -> Self {
        Self::start_with_permits(config_body, 1).await
    }

    /// Like `start`, but reserves every concurrent router slot so tests that
    /// open dozens of simultaneous loopback sockets do not push the process
    /// past macOS's default 256-FD soft limit.
    async fn start_exclusive(config_body: &str) -> Self {
        Self::start_with_permits(config_body, MAX_CONCURRENT_ROUTERS as u32).await
    }

    async fn start_with_permits(config_body: &str, permits: u32) -> Self {
        let slot = ROUTER_SLOTS.acquire_many(permits).await.unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let sqlite_path: PathBuf = tmp.path().join("tokens.db");
        let admin_token = "test-admin-token".to_string();

        let raw = format!(
            "listen = \"127.0.0.1:0\"\nsqlite_path = {:?}\nadmin_token = {:?}\n",
            sqlite_path.to_str().unwrap(),
            admin_token,
        );
        let cfg: Config = toml::from_str(&raw).unwrap();
        cfg.validate().unwrap();

        let db = Db::open(&cfg.sqlite_path).unwrap();
        seed_test_db(&db, config_body);
        let (log_sink, _log_writer) = shiso_router::logging::start_writer(db.clone());
        let state = AppState::from_config(&cfg, db, log_sink).unwrap();
        let app = shiso_router::build_router(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        })
        .abort_handle();
        TestRouter {
            addr,
            admin_token,
            client: reqwest::Client::new(),
            sqlite_path,
            state,
            _tmp: tmp,
            server_tasks: vec![server_task],
            _slot: slot,
        }
    }

    /// Like `start`, but with `admin_listen` configured: the admin surface
    /// is served on a second ephemeral listener whose address is returned.
    async fn start_with_admin_listener(config_body: &str) -> (Self, SocketAddr) {
        let slot = ROUTER_SLOTS.acquire_many(1).await.unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let sqlite_path: PathBuf = tmp.path().join("tokens.db");
        let admin_token = "test-admin-token".to_string();

        // The configured socket addrs are placeholders — both listeners
        // are bound on ephemeral ports below; admin_listen only needs to
        // be present (and distinct) so admin_on_main becomes false.
        let raw = format!(
            "listen = \"127.0.0.1:0\"\nadmin_listen = \"127.0.0.1:9\"\nsqlite_path = {:?}\nadmin_token = {:?}\n",
            sqlite_path.to_str().unwrap(),
            admin_token,
        );
        let cfg: Config = toml::from_str(&raw).unwrap();
        cfg.validate().unwrap();

        let db = Db::open(&cfg.sqlite_path).unwrap();
        seed_test_db(&db, config_body);
        let (log_sink, _log_writer) = shiso_router::logging::start_writer(db.clone());
        let state = AppState::from_config(&cfg, db, log_sink).unwrap();
        let app = shiso_router::build_router(state.clone());
        let admin_app = shiso_router::build_admin_router(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let main_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        })
        .abort_handle();
        let admin_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let admin_addr = admin_listener.local_addr().unwrap();
        let admin_task = tokio::spawn(async move {
            axum::serve(admin_listener, admin_app).await.unwrap();
        })
        .abort_handle();

        (
            TestRouter {
                addr,
                admin_token,
                client: reqwest::Client::new(),
                sqlite_path,
                state,
                _tmp: tmp,
                server_tasks: vec![main_task, admin_task],
                _slot: slot,
            },
            admin_addr,
        )
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    /// Polls the request_logs table (log writes are async) until at least
    /// `expected` rows exist, returning them newest-last as JSON-ish maps.
    async fn wait_for_logs(&self, expected: usize) -> Vec<serde_json::Value> {
        for _ in 0..200 {
            let rows = self.read_logs();
            if rows.len() >= expected {
                return rows;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        panic!("expected {expected} log rows, got {:?}", self.read_logs());
    }

    fn read_logs(&self) -> Vec<serde_json::Value> {
        let conn = rusqlite::Connection::open_with_flags(
            &self.sqlite_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let mut stmt = conn
            .prepare(
                "SELECT id, token_id, model, backend, upstream_model, path, status,
                        streamed, ttfb_ms, duration_ms, prompt_tokens, completion_tokens,
                        cached_tokens, cache_write_tokens, total_tokens, cost,
                        finish_reason, error, image_count
                 FROM request_logs ORDER BY created_at, id",
            )
            .unwrap();
        stmt.query_map([], |r| {
            Ok(serde_json::json!({
                "id": r.get::<_, String>(0)?,
                "token_id": r.get::<_, String>(1)?,
                "model": r.get::<_, String>(2)?,
                "backend": r.get::<_, Option<String>>(3)?,
                "upstream_model": r.get::<_, Option<String>>(4)?,
                "path": r.get::<_, String>(5)?,
                "status": r.get::<_, Option<i64>>(6)?,
                "streamed": r.get::<_, bool>(7)?,
                "ttfb_ms": r.get::<_, Option<i64>>(8)?,
                "duration_ms": r.get::<_, Option<i64>>(9)?,
                "prompt_tokens": r.get::<_, Option<i64>>(10)?,
                "completion_tokens": r.get::<_, Option<i64>>(11)?,
                "cached_tokens": r.get::<_, Option<i64>>(12)?,
                "cache_write_tokens": r.get::<_, Option<i64>>(13)?,
                "total_tokens": r.get::<_, Option<i64>>(14)?,
                "cost": r.get::<_, Option<f64>>(15)?,
                "finish_reason": r.get::<_, Option<String>>(16)?,
                "error": r.get::<_, Option<String>>(17)?,
                "image_count": r.get::<_, Option<i64>>(18)?,
            }))
        })
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
    }

    async fn create_token(&self) -> (String, String) {
        let resp = self
            .client
            .post(self.url("/admin/tokens"))
            .bearer_auth(&self.admin_token)
            .json(&serde_json::json!({"name": "test"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
        let body: serde_json::Value = resp.json().await.unwrap();
        (
            body["token"].as_str().unwrap().to_string(),
            body["id"].as_str().unwrap().to_string(),
        )
    }
}

fn backend_toml(name: &str, base_url: &str, key: &str) -> String {
    format!(
        "[[backends]]\nname = {name:?}\nkind = \"openai\"\nbase_url = {base_url:?}\napi_key = {key:?}\n"
    )
}

const CHAT_BODY: &str = r#"{"model":"gpt-test","messages":[{"role":"user","content":"hi"}]}"#;

#[tokio::test]
async fn token_lifecycle_and_auth() {
    let router = TestRouter::start(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // Admin endpoints reject bad admin tokens.
    let resp = router
        .client
        .get(router.url("/admin/tokens"))
        .bearer_auth("wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Create, list, delete.
    let (token, id) = router.create_token().await;
    assert!(token.starts_with("sk-"));

    let list: serde_json::Value = router
        .client
        .get(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list.as_array().unwrap().len(), 1);
    assert_eq!(list[0]["name"], "test");
    assert!(
        list[0].get("token").is_none(),
        "list must not expose secrets"
    );
    assert!(list[0].get("token_hash").is_none());

    // Proxy rejects missing/invalid tokens.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth("sk-invalid")
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Revoked token stops working immediately.
    let resp = router
        .client
        .delete(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 204);

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Deleting again -> 404.
    let resp = router
        .client
        .delete(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn forwards_with_backend_key_and_streams_sse() {
    let mock = MockServer::start().await;
    let sse_body = "data: {\"chunk\":1}\n\ndata: {\"chunk\":2}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer backend-secret"))
        // Body must be forwarded byte-for-byte (no rename configured).
        .and(body_json_string(CHAT_BODY))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_body, "text/event-stream"),
        )
        .expect(1)
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "backend-secret")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("content-type", "application/json")
        .header("user-agent", "OpenAI/Go 3.41.0")
        .header("x-stainless-lang", "go")
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    assert_eq!(resp.text().await.unwrap(), sse_body);

    // The client's router token must not have leaked upstream.
    let received = mock.received_requests().await.unwrap();
    assert_eq!(
        received[0].headers.get("authorization").unwrap(),
        "Bearer backend-secret"
    );
    // ...but its User-Agent must reach the backend: providers vary their
    // stream framing by SDK user agent.
    assert_eq!(
        received[0].headers.get("user-agent").unwrap(),
        "OpenAI/Go 3.41.0"
    );
    assert_eq!(received[0].headers.get("x-stainless-lang").unwrap(), "go");
}

#[tokio::test]
async fn renames_model_when_configured() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "anthropic-secret"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"claude\"\nkind = \"anthropic\"\nbase_url = {:?}\napi_key = \"anthropic-secret\"\n\
         [[models]]\nname = \"claude-alias\"\n[[models.targets]]\nbackend = \"claude\"\nmodel = \"claude-real-model\"\n",
        mock.uri()
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/messages"))
        .header("x-api-key", &token)
        .body(r#"{"model":"claude-alias","max_tokens":10,"messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let received: Vec<Request> = mock.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["model"], "claude-real-model", "model must be renamed");
    assert_eq!(body["max_tokens"], 10, "other fields preserved");
}

#[tokio::test]
async fn mixed_kind_route_serves_each_endpoint_from_matching_backend() {
    let openai_mock = MockServer::start().await;
    let anthropic_mock = MockServer::start().await;

    // Each backend must only ever see requests in the wire format it
    // speaks — 4 requests per endpoint, all landing on the matching mock.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "openai"})))
        .expect(4)
        .mount(&openai_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "anthropic"})),
        )
        .expect(4)
        .mount(&anthropic_mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"oai\"\nkind = \"openai\"\nbase_url = {:?}\napi_key = \"k1\"\n\
         [[backends]]\nname = \"ant\"\nkind = \"anthropic\"\nbase_url = {:?}\napi_key = \"k2\"\n\
         [[models]]\nname = \"dual\"\n\
         [[models.targets]]\nbackend = \"oai\"\n\
         [[models.targets]]\nbackend = \"ant\"\n",
        openai_mock.uri(),
        anthropic_mock.uri()
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    for _ in 0..4 {
        let resp = router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .body(r#"{"model":"dual","messages":[]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
    for _ in 0..4 {
        let resp = router
            .client
            .post(router.url("/v1/messages"))
            .bearer_auth(&token)
            .body(r#"{"model":"dual","max_tokens":10,"messages":[]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
}

#[tokio::test]
async fn dual_kind_backend_gets_auth_per_endpoint() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer gw-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": 1})))
        .expect(1)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "gw-secret"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": 2})))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"gw\"\nkind = [\"openai\", \"anthropic\"]\nbase_url = {:?}\napi_key = \"gw-secret\"\n\
         [[models]]\nname = \"dual\"\n[[models.targets]]\nbackend = \"gw\"\n",
        mock.uri()
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"dual","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let resp = router
        .client
        .post(router.url("/v1/messages"))
        .bearer_auth(&token)
        .body(r#"{"model":"dual","max_tokens":10,"messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn prefixless_aliases_and_v1_suffixed_base_url() {
    let mock = MockServer::start().await;
    // The backend URL already ends in /v1, so the upstream path must be
    // /v1/responses — never /v1/v1/responses.
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": 1})))
        .expect(2)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": 2})))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"gw\"\nkind = [\"openai\", \"anthropic\"]\nbase_url = {:?}\napi_key = \"gw-secret\"\n\
         [[models]]\nname = \"dual\"\n[[models.targets]]\nbackend = \"gw\"\n",
        format!("{}/v1", mock.uri())
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    for path in ["/responses", "/v1/responses"] {
        let resp = router
            .client
            .post(router.url(path))
            .bearer_auth(&token)
            .body(r#"{"model":"dual","input":"hi"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "POST {path}");
    }

    let resp = router
        .client
        .post(router.url("/messages"))
        .bearer_auth(&token)
        .body(r#"{"model":"dual","max_tokens":10,"messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // The alias is canonicalized before logging, so both spellings of an
    // endpoint appear as one path.
    let logs = router.wait_for_logs(3).await;
    let mut paths: Vec<&str> = logs.iter().map(|r| r["path"].as_str().unwrap()).collect();
    paths.sort();
    assert_eq!(paths, ["/v1/messages", "/v1/responses", "/v1/responses"]);
}

#[tokio::test]
async fn version_suffixed_base_url_does_not_prepend_v1() {
    let mock = MockServer::start().await;
    // A provider whose base URL already ends with a version segment like /v4/
    // or /v2 must receive /chat/completions directly, never /v4/v1/chat/completions.
    Mock::given(method("POST"))
        .and(path("/api/paas/v4/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "v4"})))
        .expect(1)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "v2"})))
        .expect(1)
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"zai\"\nkind = \"openai\"\nbase_url = {:?}\napi_key = \"k1\"\n\
         [[backends]]\nname = \"v2gw\"\nkind = \"openai\"\nbase_url = {:?}\napi_key = \"k2\"\n\
         [[models]]\nname = \"glm\"\n[[models.targets]]\nbackend = \"zai\"\n\
         [[models]]\nname = \"m2\"\n[[models.targets]]\nbackend = \"v2gw\"\n",
        format!("{}/api/paas/v4/", mock.uri()),
        format!("{}/v2", mock.uri()),
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    for (model, expected) in [("glm", "v4"), ("m2", "v2")] {
        let resp = router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .json(&serde_json::json!({"model": model, "messages": []}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "model {model}");
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["ok"], expected);
    }
}

/// The scoring endpoints ride the proxy like any other JSON endpoint:
/// both path spellings reach the upstream as the canonical path, and the
/// usage row parses from each wire's `input_tokens`.
#[tokio::test]
async fn scoring_endpoints_are_proxied_and_usage_logged() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "object": "decisions", "model": "gpt-test", "prompt_format_version": 1,
            "answers": [{"type": "predicate", "name": "q1", "probability": 0.02, "label_mass": 1.0}],
            "usage": {"input_tokens": 42, "input_tokens_details": {"cache_write_tokens": 0, "cached_tokens": 0},
                      "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 42}
        })))
        .expect(2)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "model": "gpt-test", "state": "",
            "answers": {"q1": {"type": "yes_no", "answer": "no", "confidence": 0.96, "x_label_mass": 1.0}},
            "usage": {"input_tokens": 17, "output_tokens": 0, "total_tokens": 17}
        })))
        .expect(2)
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    for path in ["/v1/decisions", "/decisions", "/v1/systemone", "/systemone"] {
        let resp = router
            .client
            .post(router.url(path))
            .bearer_auth(&token)
            .body(r#"{"model":"gpt-test","input":"the ticket","questions":[{"name":"q1","type":"predicate","instructions":"Is this about billing?"}]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "POST {path}");
    }

    let mut logs = router.wait_for_logs(4).await;
    logs.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    let paths: Vec<&str> = logs.iter().map(|r| r["path"].as_str().unwrap()).collect();
    assert_eq!(
        paths,
        [
            "/v1/decisions",
            "/v1/decisions",
            "/v1/systemone",
            "/v1/systemone"
        ]
    );
    // Both wires' usage normalizes to the same row shape: decisions rows
    // carry 42, systemone rows 17.
    let prompts: Vec<i64> = logs
        .iter()
        .map(|r| r["prompt_tokens"].as_i64().unwrap())
        .collect();
    assert_eq!(prompts, [42, 42, 17, 17], "rows: {logs:?}");
    for row in &logs {
        assert_eq!(row["completion_tokens"].as_i64(), Some(0));
    }
}

#[tokio::test]
async fn trace_header_is_not_forwarded_upstream() {
    let mock = MockServer::start().await;
    let sse_body = "data: {\"chunk\":1}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_body, "text/event-stream"),
        )
        .expect(1)
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "backend-secret")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("content-type", "application/json")
        .header("x-debug", "trace")
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    // Tracing must not alter the relayed bytes.
    assert_eq!(resp.text().await.unwrap(), sse_body);

    let received = mock.received_requests().await.unwrap();
    assert!(
        received[0].headers.get("x-debug").is_none(),
        "x-debug must stay router-local"
    );

    // The traced request is logged like any other, under the trace id.
    let logs = router.wait_for_logs(1).await;
    assert_eq!(logs[0]["status"], 200);
}

#[tokio::test]
async fn rejects_endpoint_without_matching_backend() {
    // The route exists but only has an anthropic target, so an
    // OpenAI-format endpoint has nothing to serve it.
    let config = "[[backends]]\nname = \"ant\"\nkind = \"anthropic\"\nbase_url = \"http://127.0.0.1:1\"\napi_key = \"k\"\n\
         [[models]]\nname = \"claude-only\"\n[[models.targets]]\nbackend = \"ant\"\n";
    let router = TestRouter::start(config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"claude-only","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "not_found_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no backend serving /v1/chat/completions")
    );

    let logs = router.wait_for_logs(1).await;
    assert_eq!(logs[0]["status"], 404);
    assert!(
        logs[0]["error"]
            .as_str()
            .unwrap()
            .contains("no backend serving")
    );
}

#[tokio::test]
async fn fails_over_to_secondary_on_5xx() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
        .expect(1)
        .mount(&primary)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({"from": "secondary"})),
        )
        .expect(1)
        .mount(&secondary)
        .await;

    // weight 1000000 vs 1: the first pick is deterministic (primary).
    let config = backend_toml("primary", &primary.uri(), "k1")
        + &backend_toml("secondary", &secondary.uri(), "k2")
        + "[[models]]\nname = \"gpt-test\"\n\
           [[models.targets]]\nbackend = \"primary\"\nweight = 1000000\n\
           [[models.targets]]\nbackend = \"secondary\"\nweight = 1\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["from"], "secondary");
}

#[tokio::test]
async fn relays_last_5xx_when_all_backends_fail() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(503).set_body_json(serde_json::json!({"error": "overloaded"})),
        )
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503, "upstream 5xx relayed verbatim");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"], "overloaded");
}

#[tokio::test]
async fn returns_502_when_backend_unreachable() {
    // Port 1 on localhost: connection refused.
    let router = TestRouter::start(
        &(backend_toml("dead", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"dead\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 502);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "api_error");
}

const STREAM_BODY: &str =
    r#"{"model":"gpt-test","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

#[tokio::test]
async fn a_stream_with_no_response_head_is_abandoned_at_the_upstream_timeout() {
    // The provider accepts the connection and then says nothing: without a
    // per-model timeout the only bound is the client's inter-read timeout,
    // which is minutes.
    let stalled = slow_backend(3_000).await;
    let router = TestRouter::start(
        &(backend_toml("stalled", &stalled.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\nupstream_timeout_ms = 100\n\
               [[models.targets]]\nbackend = \"stalled\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let started = std::time::Instant::now();
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(STREAM_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 502);
    assert!(
        started.elapsed() < std::time::Duration::from_millis(1_500),
        "gave up after {:?}",
        started.elapsed()
    );
    let rows = router.wait_for_logs(1).await;
    let error = rows[0]["error"].as_str().unwrap();
    assert!(
        error.contains("stalled: no response head within 100ms"),
        "{error}"
    );

    // A non-streaming response has no head until generation is finished,
    // so the same route must not cut it short.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn a_stream_that_times_out_waiting_for_a_head_fails_over() {
    let stalled = slow_backend(3_000).await;
    let healthy = slow_backend(0).await;
    // weight 1000000 vs 1: the first pick is deterministic (stalled).
    let config = backend_toml("stalled", &stalled.uri(), "k1")
        + &backend_toml("healthy", &healthy.uri(), "k2")
        + "[[models]]\nname = \"gpt-test\"\nupstream_timeout_ms = 100\n\
           [[models.targets]]\nbackend = \"stalled\"\nweight = 1000000\n\
           [[models.targets]]\nbackend = \"healthy\"\nweight = 1\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(STREAM_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["backend"], "healthy");
    assert!(
        rows[0]["error"]
            .as_str()
            .unwrap()
            .contains("stalled: no response head within 100ms"),
        "{}",
        rows[0]
    );
}

#[tokio::test]
async fn unknown_model_and_bad_body() {
    let router = TestRouter::start(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"nope","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "not_found_error");

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body("not json at all")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn upstream_4xx_is_relayed_without_failover() {
    let primary = MockServer::start().await;
    let secondary = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(serde_json::json!({"error": "invalid request"})),
        )
        .expect(1)
        .mount(&primary)
        .await;
    // Secondary must never be called for a non-retryable 4xx client error.
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&secondary)
        .await;

    let config = backend_toml("primary", &primary.uri(), "k1")
        + &backend_toml("secondary", &secondary.uri(), "k2")
        + "[[models]]\nname = \"gpt-test\"\n\
           [[models.targets]]\nbackend = \"primary\"\nweight = 1000000\n\
           [[models.targets]]\nbackend = \"secondary\"\nweight = 1\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn load_is_balanced_across_backends() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    for m in [&a, &b] {
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .mount(m)
            .await;
    }

    let config = backend_toml("a", &a.uri(), "ka")
        + &backend_toml("b", &b.uri(), "kb")
        + "[[models]]\nname = \"gpt-test\"\n\
           [[models.targets]]\nbackend = \"a\"\nweight = 3\n\
           [[models.targets]]\nbackend = \"b\"\nweight = 1\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    for _ in 0..8 {
        let resp = router
            .client
            .post(router.url("/v1/responses"))
            .bearer_auth(&token)
            .body(r#"{"model":"gpt-test","input":"hi"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }

    assert_eq!(a.received_requests().await.unwrap().len(), 6);
    assert_eq!(b.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn embeddings_are_routed_renamed_and_logged() {
    let mock = MockServer::start().await;
    let upstream_body = serde_json::json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, -0.2, 0.3]}],
        "model": "bge-m3",
        "usage": {"prompt_tokens": 8, "total_tokens": 8}
    });
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(header("authorization", "Bearer k"))
        .and(body_json_string(
            r#"{"model":"bge-m3","input":"the quick brown fox","encoding_format":"float"}"#,
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body.clone()))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"text-embedding-3-small\"\n\
           [models.pricing]\ninput_per_mtok = 2.0\noutput_per_mtok = 0.0\n\
           [[models.targets]]\nbackend = \"b1\"\nmodel = \"bge-m3\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/embeddings"))
        .bearer_auth(&token)
        .header("content-type", "application/json")
        .body(
            r#"{"model":"text-embedding-3-small","input":"the quick brown fox","encoding_format":"float"}"#,
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    // The response body is relayed untouched, upstream model name included.
    assert_eq!(
        resp.json::<serde_json::Value>().await.unwrap(),
        upstream_body
    );

    let rows = router.wait_for_logs(1).await;
    let row = &rows[0];
    assert_eq!(row["model"], "text-embedding-3-small");
    assert_eq!(row["upstream_model"], "bge-m3");
    assert_eq!(row["path"], "/v1/embeddings");
    assert_eq!(row["status"], 200);
    assert_eq!(row["streamed"], false);
    assert_eq!(row["prompt_tokens"], 8);
    // Embeddings have no output tokens and no finish reason.
    assert_eq!(row["completion_tokens"], serde_json::Value::Null);
    assert_eq!(row["total_tokens"], 8);
    assert_eq!(row["finish_reason"], serde_json::Value::Null);
    assert!((row["cost"].as_f64().unwrap() - 8.0 / 1e6 * 2.0).abs() < 1e-12);
}

/// Every spelling of the image endpoint reaches the backend as the OpenAI
/// path, with the model renamed and usage logged from the end of a body
/// that is almost all base64.
#[tokio::test]
async fn images_are_routed_renamed_and_logged() {
    let b64 = "A".repeat(5 * 1024 * 1024);
    let upstream_body = format!(
        r#"{{"created":1,"data":[{{"b64_json":"{b64}","media_type":"image/png"}}],"usage":{{"prompt_tokens":9,"completion_tokens":0,"total_tokens":9}}}}"#
    );
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/images"))
        .and(header("authorization", "Bearer k"))
        .and(body_json_string(
            r#"{"model":"flux2-klein","prompt":"a fox","steps":4}"#,
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(upstream_body.clone().into_bytes(), "application/json"),
        )
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .and(header("authorization", "Bearer k"))
        .and(body_json_string(
            r#"{"model":"flux2-klein","prompt":"a fox","steps":4}"#,
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(upstream_body.clone().into_bytes(), "application/json"),
        )
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"image-model\"\n\
           [[models.targets]]\nbackend = \"b1\"\nmodel = \"flux2-klein\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let spellings = [
        ("/v1/images", "/v1/images"),
        ("/images", "/v1/images"),
        ("/v1/images/generations", "/v1/images/generations"),
        ("/images/generations", "/v1/images/generations"),
    ];
    for (p, _) in spellings {
        let resp = router
            .client
            .post(router.url(p))
            .bearer_auth(&token)
            .header("content-type", "application/json")
            .body(r#"{"model":"image-model","prompt":"a fox","steps":4}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{p}");
        assert_eq!(resp.bytes().await.unwrap().len(), upstream_body.len());
    }

    let rows = router.wait_for_logs(spellings.len()).await;
    for row in &rows {
        assert_eq!(row["model"], "image-model");
        assert_eq!(row["upstream_model"], "flux2-klein");
        assert!(
            row["path"] == "/v1/images" || row["path"] == "/v1/images/generations",
            "unexpected path: {}",
            row["path"]
        );
        assert_eq!(row["status"], 200);
        assert_eq!(row["prompt_tokens"], 9);
        assert_eq!(row["total_tokens"], 9);
    }
}

/// A streamed image's frames are each far past the SSE line cap; the last
/// completed frame's cumulative usage still lands in the log row.
#[tokio::test]
async fn streamed_images_log_usage_from_the_completed_frame() {
    let b64 = "B".repeat(512 * 1024);
    let completed = |n: u32| {
        format!(
            "event: image_generation.completed\ndata: {{\"type\":\"image_generation.completed\",\"created\":1,\"b64_json\":\"{b64}\",\"media_type\":\"image/png\",\"usage\":{{\"prompt_tokens\":{n},\"completion_tokens\":0,\"total_tokens\":{n}}}}}\n\n"
        )
    };
    let sse = format!(
        ": accepted\n\n{}{}data: [DONE]\n\n",
        completed(6),
        completed(12)
    );
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(sse.into_bytes(), "text/event-stream"),
        )
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"image-model\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/images/generations"))
        .bearer_auth(&token)
        .body(r#"{"model":"image-model","prompt":"a fox","n":2,"stream":true}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    resp.bytes().await.unwrap();

    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["streamed"], true);
    assert_eq!(rows[0]["prompt_tokens"], 12);
    assert_eq!(rows[0]["total_tokens"], 12);
}

/// An unmatched path is a provider-style 404 on both listeners, without
/// demanding auth first.
#[tokio::test]
async fn unknown_endpoint_is_a_parseable_404() {
    let router = TestRouter::start(&backend_toml("b1", "http://127.0.0.1:1", "k")).await;
    let resp = router
        .client
        .post(router.url("/v1/completions"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "not_found_error");
}

/// A batch embedding response is mostly vector data and can be far larger
/// than the whole-body parse cap; usage still has to come out of it.
#[tokio::test]
async fn large_embeddings_response_still_logs_usage() {
    let vectors: Vec<serde_json::Value> = (0..400)
        .map(|i| {
            serde_json::json!({
                "object": "embedding",
                "index": i,
                "embedding": vec![0.012_345_678_9_f64; 1536],
            })
        })
        .collect();
    let body = serde_json::json!({
        "object": "list",
        "data": vectors,
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 120_000, "total_tokens": 120_000}
    })
    .to_string();
    assert!(
        body.len() > 4 * 1024 * 1024,
        "body must exceed the JSON buffer cap"
    );

    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body.into_bytes(), "application/json"),
        )
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"text-embedding-3-small\"\n\
           [models.pricing]\ninput_per_mtok = 0.02\noutput_per_mtok = 0.0\n\
           [[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/embeddings"))
        .bearer_auth(&token)
        .body(r#"{"model":"text-embedding-3-small","input":["a","b"]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(resp.bytes().await.unwrap().len() > 4 * 1024 * 1024);

    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["prompt_tokens"], 120_000);
    assert_eq!(rows[0]["total_tokens"], 120_000);
    assert!((rows[0]["cost"].as_f64().unwrap() - 120_000.0 / 1e6 * 0.02).abs() < 1e-12);
}

/// OpenRouter serves embeddings at `<host>/api/v1/embeddings`, uses slug
/// model names, and returns extra `usage` fields around the two that
/// matter.
#[tokio::test]
async fn embeddings_via_openrouter_shaped_backend() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/v1/embeddings"))
        .and(header("authorization", "Bearer sk-or-key"))
        .and(body_json_string(
            r#"{"model":"openai/text-embedding-3-small","input":"hi","dimensions":1536,"input_type":"search_query"}"#,
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "embd-123",
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            "model": "openai/text-embedding-3-small",
            "usage": {
                "prompt_tokens": 8, "total_tokens": 8, "cost": 0.0001, "is_byok": false,
                "prompt_tokens_details": {"text_tokens": 8},
                "cost_details": {
                    "upstream_inference_prompt_cost": 0.0001,
                    "upstream_inference_completions_cost": 0.0
                }
            }
        })))
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"openrouter\"\nkind = \"openai\"\n\
         base_url = \"{}/api\"\napi_key = \"sk-or-key\"\n\
         [[models]]\nname = \"embed-small\"\n\
         [models.pricing]\ninput_per_mtok = 0.02\noutput_per_mtok = 0.0\n\
         [[models.targets]]\nbackend = \"openrouter\"\nmodel = \"openai/text-embedding-3-small\"\n",
        mock.uri()
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/embeddings"))
        .bearer_auth(&token)
        .body(
            r#"{"model":"embed-small","input":"hi","dimensions":1536,"input_type":"search_query"}"#,
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["usage"]["cost"], 0.0001);

    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["model"], "embed-small");
    assert_eq!(rows[0]["upstream_model"], "openai/text-embedding-3-small");
    assert_eq!(rows[0]["prompt_tokens"], 8);
    assert_eq!(rows[0]["total_tokens"], 8);
    // OpenRouter's prompt_tokens_details is a modality breakdown, not a
    // cached-token subset.
    assert_eq!(rows[0]["cached_tokens"], serde_json::Value::Null);
}

#[tokio::test]
async fn embeddings_reject_anthropic_only_backend() {
    let config = "[[backends]]\nname = \"ant\"\nkind = \"anthropic\"\n\
                  base_url = \"http://127.0.0.1:1\"\napi_key = \"k\"\n\
                  [[models]]\nname = \"emb\"\n[[models.targets]]\nbackend = \"ant\"\n";
    let router = TestRouter::start(config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/embeddings"))
        .bearer_auth(&token)
        .body(r#"{"model":"emb","input":"hi"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no backend serving /v1/embeddings")
    );
}

/// A transcription request as the OpenAI SDK sends it: a multipart form
/// with the audio file and the text fields beside it.
fn transcription_form(model: &str, stream: bool) -> (String, Vec<u8>) {
    let boundary = "----llmroutertest";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(b"ID3\x00\xff\xfe\r\nnot really audio");
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
            )
            .as_bytes(),
        );
    };
    field("model", model);
    field("language", "en");
    if stream {
        field("stream", "true");
    }
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

#[tokio::test]
async fn transcriptions_are_routed_renamed_and_logged() {
    let mock = MockServer::start().await;
    let upstream_body = serde_json::json!({
        "text": "hello there",
        "usage": {"type": "tokens", "input_tokens": 14, "output_tokens": 45, "total_tokens": 59,
                  "input_token_details": {"text_tokens": 0, "audio_tokens": 14}}
    });
    let (content_type, _) = transcription_form("x", false);
    let (_, expected_body) = transcription_form("gpt-4o-transcribe", false);
    Mock::given(method("POST"))
        .and(path("/v1/audio/transcriptions"))
        .and(header("authorization", "Bearer k"))
        // The boundary must survive, or the upstream cannot parse the form.
        .and(header("content-type", content_type.as_str()))
        .and(wiremock::matchers::body_bytes(expected_body))
        .respond_with(ResponseTemplate::new(200).set_body_json(upstream_body.clone()))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"transcribe\"\n\
           [models.pricing]\ninput_per_mtok = 6.0\noutput_per_mtok = 10.0\n\
           [[models.targets]]\nbackend = \"b1\"\nmodel = \"gpt-4o-transcribe\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    // Both spellings reach the same handler and log under the /v1 path.
    for route in ["/v1/audio/transcriptions", "/audio/transcriptions"] {
        let (content_type, body) = transcription_form("transcribe", false);
        let resp = router
            .client
            .post(router.url(route))
            .bearer_auth(&token)
            .header("content-type", content_type)
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{route}");
        assert_eq!(
            resp.json::<serde_json::Value>().await.unwrap(),
            upstream_body
        );
    }

    let rows = router.wait_for_logs(2).await;
    for row in &rows {
        assert_eq!(row["model"], "transcribe");
        assert_eq!(row["upstream_model"], "gpt-4o-transcribe");
        assert_eq!(row["path"], "/v1/audio/transcriptions");
        assert_eq!(row["status"], 200);
        assert_eq!(row["prompt_tokens"], 14);
        assert_eq!(row["completion_tokens"], 45);
        assert!((row["cost"].as_f64().unwrap() - (14.0 * 6.0 + 45.0 * 10.0) / 1e6).abs() < 1e-12);
    }
}

#[tokio::test]
async fn streamed_transcription_logs_usage_from_the_done_event() {
    let mock = MockServer::start().await;
    let sse = "data: {\"type\":\"transcript.text.delta\",\"delta\":\"hi\"}\n\n\
               data: {\"type\":\"transcript.text.done\",\"text\":\"hi\",\"usage\":{\"type\":\"tokens\",\"input_tokens\":9,\"output_tokens\":3,\"total_tokens\":12}}\n\n";
    // Forwarded untouched: no rename, and nothing to inject into a form.
    let (_, expected_body) = transcription_form("gpt-4o-mini-transcribe", true);
    Mock::given(method("POST"))
        .and(path("/v1/audio/transcriptions"))
        .and(wiremock::matchers::body_bytes(expected_body))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"gpt-4o-mini-transcribe\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let (content_type, body) = transcription_form("gpt-4o-mini-transcribe", true);
    let resp = router
        .client
        .post(router.url("/v1/audio/transcriptions"))
        .bearer_auth(&token)
        .header("content-type", content_type)
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.text().await.unwrap(), sse);

    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["streamed"], true);
    assert_eq!(rows[0]["prompt_tokens"], 9);
    assert_eq!(rows[0]["completion_tokens"], 3);
}

#[tokio::test]
async fn transcription_requires_a_form_body() {
    let config = backend_toml("b1", "http://127.0.0.1:1", "k")
        + "[[models]]\nname = \"whisper-1\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/audio/transcriptions"))
        .bearer_auth(&token)
        .header("content-type", "application/json")
        .body(r#"{"model":"whisper-1"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("multipart/form-data")
    );
}

#[tokio::test]
async fn key_controls_disable_allowlist_and_patch() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": true})))
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"
            + "[[models]]\nname = \"other-model\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // Create a key restricted to other-model.
    let resp = router
        .client
        .post(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"name": "restricted", "allowed_models": ["other-model"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let body: serde_json::Value = resp.json().await.unwrap();
    let token = body["token"].as_str().unwrap().to_string();
    let id = body["id"].as_str().unwrap().to_string();
    assert_eq!(body["allowed_models"][0], "other-model");
    assert_eq!(body["disabled"], false);

    // A model outside the allowlist is rejected with 403 permission_error.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    let err: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(err["error"]["type"], "permission_error");

    // The allowed model goes through.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"other-model","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Unknown allowlist entries are rejected.
    let resp = router
        .client
        .patch(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"allowed_models": ["not-a-model"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);

    // PATCH: clear the allowlist, disable the key, set a credit limit.
    let resp = router
        .client
        .patch(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "allowed_models": null,
            "disabled": true,
            "credit_limit": 5.5,
            "credit_limit_reset": "monthly"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["disabled"], true);
    assert_eq!(body["credit_limit"], 5.5);
    assert_eq!(body["credit_limit_reset"], "monthly");
    assert!(body["allowed_models"].is_null());

    // Disabled keys are rejected immediately (cache swap, no restart).
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    let err: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(err["error"]["type"], "permission_error");

    // Re-enable; with the allowlist cleared every model works again.
    let resp = router
        .client
        .patch(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"disabled": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // GET reflects the stored state; PATCH of a missing id is a 404.
    let resp = router
        .client
        .get(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["name"], "restricted");
    assert_eq!(body["credit_limit"], 5.5);
    assert!(
        body.get("token").is_none(),
        "detail must not expose secrets"
    );

    let resp = router
        .client
        .patch(router.url("/admin/tokens/missing-id"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"disabled": true}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn logs_non_streaming_request_with_usage_and_cost() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500,
                      "prompt_tokens_details": {"cached_tokens": 200}}
        })))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n\
           [models.pricing]\ninput_per_mtok = 2.0\noutput_per_mtok = 10.0\ncached_input_per_mtok = 0.5\n\
           [[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, id) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let rows = router.wait_for_logs(1).await;
    let row = &rows[0];
    assert_eq!(row["token_id"], id);
    assert_eq!(row["model"], "gpt-test");
    assert_eq!(row["backend"], "b1");
    assert_eq!(row["upstream_model"], "gpt-test");
    assert_eq!(row["path"], "/v1/chat/completions");
    assert_eq!(row["status"], 200);
    assert_eq!(row["streamed"], false);
    assert_eq!(row["prompt_tokens"], 1000);
    assert_eq!(row["completion_tokens"], 500);
    assert_eq!(row["cached_tokens"], 200);
    assert_eq!(row["total_tokens"], 1500);
    assert_eq!(row["finish_reason"], "stop");
    // 800 fresh input + 200 cached + 500 output, per-mtok rates 2.0/0.5/10.0.
    let expected = 800.0 / 1e6 * 2.0 + 200.0 / 1e6 * 0.5 + 500.0 / 1e6 * 10.0;
    assert!((row["cost"].as_f64().unwrap() - expected).abs() < 1e-12);
    assert!(row["ttfb_ms"].as_i64().unwrap() >= 0);
    assert!(row["duration_ms"].as_i64().unwrap() >= 0);
    assert!(row["error"].is_null());
}

#[tokio::test]
async fn injects_include_usage_and_logs_streaming_usage() {
    let mock = MockServer::start().await;
    let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
                    data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                    data: {\"choices\":[],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":7}}\n\n\
                    data: [DONE]\n\n";
    // The router must have injected include_usage into the forwarded body.
    let expected_body = serde_json::json!({
        "model": "gpt-test",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_json(&expected_body))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_body, "text/event-stream"),
        )
        .expect(1)
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _id) = router.create_token().await;

    let stream_req =
        r#"{"model":"gpt-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(stream_req)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert_eq!(text, sse_body, "SSE must be relayed byte-for-byte");

    let rows = router.wait_for_logs(1).await;
    let row = &rows[0];
    assert_eq!(row["streamed"], true);
    assert_eq!(row["prompt_tokens"], 42);
    assert_eq!(row["completion_tokens"], 7);
    assert_eq!(row["total_tokens"], 49);
    assert_eq!(row["finish_reason"], "stop");
    assert!(
        row["cost"].is_null(),
        "no pricing configured for this model"
    );
}

#[tokio::test]
async fn logs_anthropic_streaming_usage_with_cache_normalization() {
    let mock = MockServer::start().await;
    let sse_body = "event: message_start\n\
                    data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":30,\"output_tokens\":1}}}\n\n\
                    event: content_block_delta\n\
                    data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n\
                    event: message_delta\n\
                    data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":12}}\n\n";
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse_body, "text/event-stream"),
        )
        .mount(&mock)
        .await;

    let config = format!(
        "[[backends]]\nname = \"a1\"\nkind = \"anthropic\"\nbase_url = {:?}\napi_key = \"k\"\n",
        mock.uri()
    ) + "[[models]]\nname = \"claude-test\"\n\
         [models.pricing]\ninput_per_mtok = 3.0\noutput_per_mtok = 15.0\ncached_input_per_mtok = 0.3\n\
         [[models.targets]]\nbackend = \"a1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _id) = router.create_token().await;

    let body = r#"{"model":"claude-test","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let resp = router
        .client
        .post(router.url("/v1/messages"))
        .header("x-api-key", &token)
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert_eq!(text, sse_body, "anthropic streams are never modified");

    let rows = router.wait_for_logs(1).await;
    let row = &rows[0];
    assert_eq!(row["streamed"], true);
    // input_tokens excludes cache reads upstream; normalized prompt includes them.
    assert_eq!(row["prompt_tokens"], 40);
    assert_eq!(row["completion_tokens"], 12);
    assert_eq!(row["cached_tokens"], 30);
    assert_eq!(row["total_tokens"], 52);
    assert_eq!(row["finish_reason"], "end_turn");
    let expected = 10.0 / 1e6 * 3.0 + 30.0 / 1e6 * 0.3 + 12.0 / 1e6 * 15.0;
    assert!((row["cost"].as_f64().unwrap() - expected).abs() < 1e-12);
}

#[tokio::test]
async fn logs_failure_rows_for_unknown_model_and_unreachable_backend() {
    let router = TestRouter::start(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _id) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"nope"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 502);

    let rows = router.wait_for_logs(2).await;
    let unknown = rows.iter().find(|r| r["model"] == "nope").unwrap();
    assert_eq!(unknown["status"], 404);
    assert!(
        unknown["error"]
            .as_str()
            .unwrap()
            .contains("not configured")
    );
    assert!(unknown["backend"].is_null());

    let unreachable = rows.iter().find(|r| r["model"] == "gpt-test").unwrap();
    assert_eq!(unreachable["status"], 502);
    assert!(unreachable["error"].as_str().unwrap().contains("failover"));
    assert!(unreachable["backend"].is_null());
}

#[tokio::test]
async fn admin_log_and_usage_queries() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        })))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n\
           [models.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n\
           [[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"other-model\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let (token, id) = router.create_token().await;

    for model in ["gpt-test", "gpt-test", "other-model"] {
        let body = format!(r#"{{"model":"{model}","messages":[]}}"#);
        let resp = router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        resp.bytes().await.unwrap();
    }
    router.wait_for_logs(3).await;

    // Filtered list: only gpt-test rows.
    let page: serde_json::Value = router
        .client
        .get(router.url("/admin/logs?model=gpt-test"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    assert!(page["next_cursor"].is_null());
    let first = &page["items"][0];
    assert_eq!(first["model"], "gpt-test");
    assert_eq!(first["prompt_tokens"], 10);
    assert!(
        first["created_at"].as_str().unwrap().contains('T'),
        "RFC3339 timestamp"
    );

    // Keyset pagination: page size 2 over 3 rows.
    let page1: serde_json::Value = router
        .client
        .get(router.url("/admin/logs?limit=2"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page1["items"].as_array().unwrap().len(), 2);
    let cursor = page1["next_cursor"].as_str().unwrap();
    let page2: serde_json::Value = router
        .client
        .get(router.url(&format!("/admin/logs?limit=2&cursor={cursor}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(page2["items"].as_array().unwrap().len(), 1);
    let mut all_ids: Vec<String> = page1["items"]
        .as_array()
        .unwrap()
        .iter()
        .chain(page2["items"].as_array().unwrap())
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect();
    all_ids.sort();
    all_ids.dedup();
    assert_eq!(all_ids.len(), 3, "pages must not overlap");

    // Log detail round-trip and 404.
    let log_id = page1["items"][0]["id"].as_str().unwrap();
    let detail: serde_json::Value = router
        .client
        .get(router.url(&format!("/admin/logs/{log_id}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detail["id"], *log_id);
    let resp = router
        .client
        .get(router.url("/admin/logs/nope"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);

    // Usage grouped by model.
    let usage: serde_json::Value = router
        .client
        .get(router.url("/admin/usage?group_by=model"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let buckets = usage.as_array().unwrap();
    let gpt = buckets.iter().find(|b| b["bucket"] == "gpt-test").unwrap();
    assert_eq!(gpt["requests"], 2);
    assert_eq!(gpt["prompt_tokens"], 20);
    assert_eq!(gpt["completion_tokens"], 10);
    let expected_cost = 2.0 * (10.0 / 1e6 * 1.0 + 5.0 / 1e6 * 2.0);
    assert!((gpt["cost"].as_f64().unwrap() - expected_cost).abs() < 1e-12);

    // Usage grouped by day contains today's bucket with all 3 requests.
    let usage: serde_json::Value = router
        .client
        .get(router.url("/admin/usage"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let day = &usage.as_array().unwrap()[0];
    assert_eq!(day["requests"], 3);
    assert!(day["bucket"].as_str().unwrap().len() == 10, "YYYY-MM-DD");

    // Key detail includes aggregate cards.
    let detail: serde_json::Value = router
        .client
        .get(router.url(&format!("/admin/tokens/{id}")))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(detail["usage"]["today"]["requests"], 3);
    assert_eq!(detail["usage"]["all_time"]["prompt_tokens"], 30);
    assert_eq!(detail["usage"]["this_month"]["completion_tokens"], 15);

    // group_by validation.
    let resp = router
        .client
        .get(router.url("/admin/usage?group_by=hour"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
}

/// The admin chat console: it dispatches through the real proxy path,
/// pinned to the chosen backend, and logs as the synthetic admin key.
#[tokio::test]
async fn admin_chat_console_dispatches_through_the_proxy() {
    let good = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("authorization", "Bearer real-key"))
        .and(body_json_string(
            r#"{"model":"upstream-name","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"ping"}],"max_tokens":16}"#,
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}
        })))
        .mount(&good)
        .await;

    let broken = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503).set_body_json(serde_json::json!({
            "error": {"message": "upstream is down"}
        })))
        .mount(&broken)
        .await;

    // One model on two backends: the console must reach whichever it names.
    let config = backend_toml("good", &good.uri(), "real-key")
        + &backend_toml("broken", &broken.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n\
           [models.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n\
           [[models.targets]]\nbackend = \"good\"\nmodel = \"upstream-name\"\n\
           [[models.targets]]\nbackend = \"broken\"\n";
    let router = TestRouter::start(&config).await;

    let ask = |backend: &str| {
        serde_json::json!({
            "backend": backend,
            "model": "gpt-test",
            "path": "/v1/chat/completions",
            "system": "be brief",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 16,
        })
    };

    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(ask("good")),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200);
    assert_eq!(body["text"], "pong", "reply text is extracted per dialect");
    assert_eq!(body["body"]["choices"][0]["message"]["content"], "pong");
    let request_id = body["request_id"].as_str().unwrap().to_string();

    // Pinning holds: naming the broken backend surfaces its 503 instead of
    // failing over to the healthy target of the same model.
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(ask("broken")),
        )
        .await;
    assert_eq!(status, 200, "a failed test is a result, not a fault");
    assert_eq!(body["status"], 503);
    assert_eq!(body["text"], "upstream is down");

    // Both calls went through the normal logging path, attributed to the
    // console's synthetic key and to the backend each pinned.
    let rows = router.wait_for_logs(2).await;
    let first = rows
        .iter()
        .find(|r| r["id"] == request_id.as_str())
        .unwrap();
    assert_eq!(first["token_id"], "admin");
    assert_eq!(first["backend"], "good");
    assert_eq!(first["upstream_model"], "upstream-name");
    assert_eq!(first["prompt_tokens"], 12);
    assert_eq!(
        first["cost"].as_f64().unwrap(),
        12.0 / 1e6 + 3.0 * 2.0 / 1e6
    );
    assert!(
        rows.iter()
            .any(|r| r["backend"] == "broken" && r["status"] == 503)
    );

    // The console key has no `tokens` row, so its name is filled in.
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/logs?token_id=admin", None)
        .await;
    assert_eq!(page["items"].as_array().unwrap().len(), 2);
    assert_eq!(page["items"][0]["token_name"], "admin console");
    let (_, usage) = router
        .admin(reqwest::Method::GET, "/admin/usage?group_by=token", None)
        .await;
    assert_eq!(usage[0]["bucket"], "admin");
    assert_eq!(usage[0]["label"], "admin console");

    // Pairings the catalog cannot serve are rejected as bad requests.
    let mut wrong = ask("good");
    wrong["path"] = serde_json::json!("/v1/messages");
    let (status, err) = router
        .admin(reqwest::Method::POST, "/admin/playground", Some(wrong))
        .await;
    assert_eq!(status, 400);
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no target on backend")
    );

    let mut unknown = ask("good");
    unknown["model"] = serde_json::json!("nope");
    assert_eq!(
        router
            .admin(reqwest::Method::POST, "/admin/playground", Some(unknown))
            .await
            .0,
        404
    );

    // And it stays behind the admin token.
    let resp = router
        .client
        .post(router.url("/admin/playground"))
        .json(&ask("good"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);
}

/// The console's transcription mode: base64 audio in, a real multipart form
/// out through the proxy, and diarized segments rendered one per line.
#[tokio::test]
async fn admin_console_transcribes_through_the_proxy() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/audio/transcriptions"))
        .and(header("authorization", "Bearer k"))
        .and(|req: &Request| {
            let ct = req.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
            let body = String::from_utf8_lossy(&req.body);
            ct.starts_with("multipart/form-data; boundary=")
                && body.contains("filename=\"call.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFdata")
                && body.contains("name=\"model\"\r\n\r\ngpt-4o-transcribe-diarize\r\n")
                && body.contains("name=\"language\"\r\n\r\nen\r\n")
                && body.contains("name=\"response_format\"\r\n\r\ndiarized_json\r\n")
        })
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "text": "hi there",
            "segments": [
                {"type": "transcript.text.segment", "id": "seg_0", "speaker": "A", "start": 0.0, "end": 0.8, "text": "hi"},
                {"type": "transcript.text.segment", "id": "seg_1", "speaker": "B", "start": 0.9, "end": 1.5, "text": "there"}
            ],
            "usage": {"type": "tokens", "input_tokens": 20, "output_tokens": 4, "total_tokens": 24}
        })))
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"diarize\"\n[[models.targets]]\nbackend = \"b1\"\nmodel = \"gpt-4o-transcribe-diarize\"\n";
    let router = TestRouter::start(&config).await;

    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(serde_json::json!({
                "backend": "b1",
                "model": "diarize",
                "path": "/v1/audio/transcriptions",
                "audio": {"filename": "call.wav", "content_type": "audio/wav", "data": "UklGRmRhdGE="},
                "language": "en",
                "response_format": "diarized_json",
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200, "{body}");
    assert_eq!(body["text"], "[0.0s] A: hi\n[0.9s] B: there");

    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["token_id"], "admin");
    assert_eq!(rows[0]["path"], "/v1/audio/transcriptions");
    assert_eq!(rows[0]["prompt_tokens"], 20);
    assert_eq!(rows[0]["completion_tokens"], 4);
}

/// The console's unified `/v1/images` mode: sends generation (no reference
/// images) and editing (with reference images) through the proxy for both
/// `openai` and `fal` targets, extracts the returned images for rendering, and
/// logs `image_count` under the admin console key.
#[tokio::test]
async fn admin_console_generates_and_edits_images_through_the_proxy() {
    let openai_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .and(header("authorization", "Bearer ok"))
        .and(wiremock::matchers::body_json(serde_json::json!({
            "model": "gpt-image-1",
            "prompt": "a red fox",
            "n": 1,
            "size": "1024x1024",
            "quality": "high",
            "background": "transparent",
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "created": 1_700_000_000,
            "data": [{
                "b64_json": "iVBORw0KGgo=",
                "revised_prompt": "a vibrant red fox"
            }]
        })))
        .mount(&openai_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/images/edits"))
        .and(header("authorization", "Bearer ok"))
        .and(wiremock::matchers::body_json(serde_json::json!({
            "model": "gpt-image-1",
            "prompt": "make it snowy",
            "background": "opaque",
            "images": [{ "image_url": "data:image/png;base64,iVBORw0KGgo=" }],
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "created": 1_700_000_001,
            "data": [{ "b64_json": "iVBORw0KGgo=" }]
        })))
        .mount(&openai_mock)
        .await;

    let fal_mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/fal-ai/nano-banana"))
        .and(header("authorization", "Key fk"))
        .and(wiremock::matchers::body_json(serde_json::json!({
            "prompt": "a blue whale",
            "num_images": 1,
            "image_size": { "width": 512, "height": 512 },
            "sync_mode": true,
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "images": [{ "url": "data:image/png;base64,iVBORw0KGgo=" }]
        })))
        .mount(&fal_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/fal-ai/nano-banana/edit"))
        .and(header("authorization", "Key fk"))
        .and(wiremock::matchers::body_json(serde_json::json!({
            "prompt": "add a rainbow",
            "image_urls": ["data:image/png;base64,iVBORw0KGgo="],
            "sync_mode": true,
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "images": [{ "url": "data:image/png;base64,iVBORw0KGgo=" }]
        })))
        .mount(&fal_mock)
        .await;

    let config = format!(
        "{}{}\
[[models]]\n\
name = \"img-openai\"\n\
[[models.targets]]\n\
backend = \"b1\"\n\
model = \"gpt-image-1\"\n\
image_api = \"openai\"\n\
\n\
[[models]]\n\
name = \"fal.io/nano-banana\"\n\
[[models.targets]]\n\
backend = \"fal\"\n\
url = \"{}/fal-ai/nano-banana\"\n\
edit_url = \"{}/fal-ai/nano-banana/edit\"\n\
image_api = \"fal\"\n",
        backend_toml("b1", &openai_mock.uri(), "ok"),
        backend_toml("fal", &fal_mock.uri(), "fk"),
        fal_mock.uri(),
        fal_mock.uri(),
    );
    let router = TestRouter::start(&config).await;

    // 1. OpenAI generate (no reference images)
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(serde_json::json!({
                "backend": "b1",
                "model": "img-openai",
                "path": "/v1/images",
                "messages": [{ "role": "user", "content": "a red fox" }],
                "n": 1,
                "size": "1024x1024",
                "quality": "high",
                "background": "transparent",
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200, "{body}");
    assert_eq!(body["text"], "Generated 1 image");
    assert_eq!(
        body["images"],
        serde_json::json!([{
            "url": "data:image/png;base64,iVBORw0KGgo=",
            "revised_prompt": "a vibrant red fox",
        }])
    );

    // 2. OpenAI edit (with reference image)
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(serde_json::json!({
                "backend": "b1",
                "model": "img-openai",
                "path": "/v1/images",
                "messages": [{ "role": "user", "content": "make it snowy" }],
                "background": "opaque",
                "images": [{
                    "filename": "fox.png",
                    "content_type": "image/png",
                    "data": "iVBORw0KGgo=",
                }],
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200, "{body}");
    assert_eq!(
        body["images"],
        serde_json::json!([{ "url": "data:image/png;base64,iVBORw0KGgo=" }])
    );

    // 3. fal generate (no reference images)
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(serde_json::json!({
                "backend": "fal",
                "model": "fal.io/nano-banana",
                "path": "/v1/images",
                "messages": [{ "role": "user", "content": "a blue whale" }],
                "n": 1,
                "size": "512x512",
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200, "{body}");
    assert_eq!(
        body["images"],
        serde_json::json!([{ "url": "data:image/png;base64,iVBORw0KGgo=" }])
    );

    // 4. fal edit (with reference image)
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/playground",
            Some(serde_json::json!({
                "backend": "fal",
                "model": "fal.io/nano-banana",
                "path": "/v1/images",
                "messages": [{ "role": "user", "content": "add a rainbow" }],
                "images": [{
                    "filename": "whale.png",
                    "content_type": "image/png",
                    "data": "iVBORw0KGgo=",
                }],
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], 200, "{body}");
    assert_eq!(
        body["images"],
        serde_json::json!([{ "url": "data:image/png;base64,iVBORw0KGgo=" }])
    );

    let rows = router.wait_for_logs(4).await;
    for row in &rows {
        assert_eq!(row["token_id"], "admin");
        assert_eq!(row["path"], "/v1/images");
        assert_eq!(row["image_count"], 1);
    }
}

/// The model/provider analytics surface: grouping by backend, the two
/// detail endpoints and their breakdowns, and the logs backend filter.
#[tokio::test]
async fn model_and_provider_analytics() {
    let ok = || {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        }))
    };
    let (m1, m2) = (MockServer::start().await, MockServer::start().await);
    for mock in [&m1, &m2] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ok())
            .mount(mock)
            .await;
    }

    let config = backend_toml("b1", &m1.uri(), "k")
        + &backend_toml("b2", &m2.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n\
           [models.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n\
           [[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"claude-test\"\n[[models.targets]]\nbackend = \"b2\"\n";
    let router = TestRouter::start(&config).await;

    let (tok_a, id_a) = router.create_token().await;
    let (_, second) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "second-key"})),
        )
        .await;
    let tok_b = second["token"].as_str().unwrap().to_string();

    // b1 serves gpt-test for both keys; b2 serves claude-test once. The
    // unknown model is rejected before dispatch, so it has no backend.
    for (token, model) in [
        (&tok_a, "gpt-test"),
        (&tok_a, "gpt-test"),
        (&tok_a, "claude-test"),
        (&tok_b, "gpt-test"),
        (&tok_a, "nope-model"),
    ] {
        router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(token)
            .body(format!(r#"{{"model":"{model}","messages":[]}}"#))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
    }
    router.wait_for_logs(5).await;

    // Grouped by backend: one bucket per provider, plus a null bucket for
    // the request that never reached one.
    let (_, usage) = router
        .admin(reqwest::Method::GET, "/admin/usage?group_by=backend", None)
        .await;
    let buckets = usage.as_array().unwrap();
    let b1 = buckets.iter().find(|b| b["bucket"] == "b1").unwrap();
    assert_eq!(b1["requests"], 3);
    assert_eq!(b1["prompt_tokens"], 30);
    assert_eq!(b1["errors"], 0);
    assert!(
        b1["label"].is_null(),
        "backend buckets carry no separate label"
    );
    assert_eq!(
        buckets.iter().find(|b| b["bucket"] == "b2").unwrap()["requests"],
        1
    );
    let unrouted = buckets.iter().find(|b| b["bucket"].is_null()).unwrap();
    assert_eq!(unrouted["requests"], 1);
    assert_eq!(unrouted["errors"], 1);
    // Priced traffic ranks first.
    assert_eq!(buckets[0]["bucket"], "b1");

    // Grouped by token: key ids with their names as labels.
    let (_, usage) = router
        .admin(reqwest::Method::GET, "/admin/usage?group_by=token", None)
        .await;
    let a = usage
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["bucket"] == id_a.as_str())
        .unwrap();
    assert_eq!(a["label"], "test");
    assert_eq!(a["requests"], 4);
    assert_eq!(a["errors"], 1);

    // Model detail: who served it and who called it.
    let (_, detail) = router
        .admin(reqwest::Method::GET, "/admin/models/gpt-test/usage", None)
        .await;
    assert_eq!(detail["model"], "gpt-test");
    assert_eq!(detail["usage"]["all_time"]["requests"], 3);
    assert_eq!(detail["usage"]["today"]["prompt_tokens"], 30);
    let by_backend = detail["by_backend"].as_array().unwrap();
    assert_eq!(by_backend.len(), 1);
    assert_eq!(by_backend[0]["bucket"], "b1");
    assert_eq!(by_backend[0]["requests"], 3);
    let by_token = detail["by_token"].as_array().unwrap();
    assert_eq!(by_token.len(), 2, "both keys called this model");
    assert!(
        by_token
            .iter()
            .any(|t| t["label"] == "second-key" && t["requests"] == 1)
    );
    assert_eq!(
        detail["daily"].as_array().unwrap().len(),
        1,
        "one day of traffic"
    );

    // Provider detail: the models it carried.
    let (_, detail) = router
        .admin(reqwest::Method::GET, "/admin/backends/b2/usage", None)
        .await;
    assert_eq!(detail["backend"], "b2");
    assert_eq!(detail["usage"]["all_time"]["requests"], 1);
    let by_model = detail["by_model"].as_array().unwrap();
    assert_eq!(by_model.len(), 1);
    assert_eq!(by_model[0]["bucket"], "claude-test");
    assert_eq!(detail["by_token"][0]["label"], "test");

    // Names outside the catalog answer with their history rather than 404 —
    // logs outlive the models that produced them.
    let (status, detail) = router
        .admin(reqwest::Method::GET, "/admin/models/nope-model/usage", None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(detail["usage"]["all_time"]["errors"], 1);
    assert!(detail["by_backend"][0]["bucket"].is_null());

    // Logs filter by provider.
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/logs?backend=b2", None)
        .await;
    let items = page["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["model"], "claude-test");
}

#[tokio::test]
async fn credit_and_token_limits_are_enforced() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500}
        })))
        .mount(&mock)
        .await;

    // gpt-test costs 0.002 + 0.005 = 0.007 per request; free-model has no
    // pricing so only token limits can bound it (the vllm case).
    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n\
           [models.pricing]\ninput_per_mtok = 2.0\noutput_per_mtok = 10.0\n\
           [[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"free-model\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;

    // Key 1: credit limit below one request's cost.
    let resp = router
        .client
        .post(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "credit-limited",
            "credit_limit": 0.005,
            "credit_limit_reset": "monthly"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let body: serde_json::Value = resp.json().await.unwrap();
    let credit_token = body["token"].as_str().unwrap().to_string();
    let credit_id = body["id"].as_str().unwrap().to_string();

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&credit_token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "first request is under the limit");
    resp.bytes().await.unwrap();
    router.wait_for_logs(1).await; // accrual happens before the row is queued

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&credit_token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);
    let err: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(err["error"]["type"], "insufficient_quota");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("credit limit")
    );

    // The rejection itself is logged.
    let rows = router.wait_for_logs(2).await;
    let rejected = rows.iter().find(|r| r["status"] == 429).unwrap();
    assert_eq!(rejected["token_id"], credit_id);

    // Key 2: token limit on the unpriced model (1500 tokens per request).
    let resp = router
        .client
        .post(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "token-limited",
            "token_limit": 2000,
            "token_limit_reset": "daily"
        }))
        .send()
        .await
        .unwrap();
    let body: serde_json::Value = resp.json().await.unwrap();
    let tok_token = body["token"].as_str().unwrap().to_string();
    let tok_id = body["id"].as_str().unwrap().to_string();

    let free_body = r#"{"model":"free-model","messages":[]}"#;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&tok_token)
        .body(free_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    resp.bytes().await.unwrap();
    router.wait_for_logs(3).await;

    // 1500 < 2000: still admitted; accrues to 3000.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&tok_token)
        .body(free_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    resp.bytes().await.unwrap();
    router.wait_for_logs(4).await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&tok_token)
        .body(free_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);
    let err: serde_json::Value = resp.json().await.unwrap();
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("token limit")
    );

    // The key list shows current-window usage for the progress bars.
    let list: serde_json::Value = router
        .client
        .get(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let tok_entry = list
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["id"] == tok_id.as_str())
        .unwrap();
    assert_eq!(tok_entry["usage"]["window_tokens"], 3000);

    // Raising the limit via PATCH admits requests again immediately.
    let resp = router
        .client
        .patch(router.url(&format!("/admin/tokens/{tok_id}")))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"token_limit": 10000}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&tok_token)
        .body(free_body)
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        200,
        "re-warmed window (3000) is under the raised limit"
    );
}

#[tokio::test]
async fn separate_admin_listener_splits_surfaces() {
    let (router, admin_addr) = TestRouter::start_with_admin_listener(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let admin_url = |p: &str| format!("http://{admin_addr}{p}");

    // Admin routes are absent from the main listener.
    let resp = router
        .client
        .get(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);

    // The admin listener serves them (with auth still required).
    let resp = router
        .client
        .get(admin_url("/admin/tokens"))
        .bearer_auth("wrong")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);
    let resp = router
        .client
        .post(admin_url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"name": "split"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let body: serde_json::Value = resp.json().await.unwrap();
    let token = body["token"].as_str().unwrap();

    // Proxy routes are absent from the admin listener.
    let resp = router
        .client
        .post(admin_url("/v1/chat/completions"))
        .bearer_auth(token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);

    // The main listener proxies with the key created via the admin port
    // (502: the fake backend is unreachable, but auth + routing passed).
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 502);

    // Both listeners expose healthz.
    for url in [router.url("/healthz"), admin_url("/healthz")] {
        let resp = router.client.get(url).send().await.unwrap();
        assert_eq!(resp.status(), 200);
    }
}

#[tokio::test]
async fn admin_ui_is_served_without_auth() {
    let router = TestRouter::start(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // No Authorization header: the page itself is public, data is not.
    let resp = router
        .client
        .get(router.url("/admin/ui"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(
        resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    // The page is embedded at build time, so it must never be cached: a
    // browser holding the previous deploy's HTML against the new binary's
    // API looks like a missing feature, not a stale page.
    assert_eq!(
        resp.headers()["cache-control"],
        "no-store",
        "the embedded UI must not be heuristically cacheable across a redeploy"
    );
    let body = resp.text().await.unwrap();
    assert!(body.contains("shiso router"));

    // Embedded static assets (CSS + ES modules) are served with no-store and
    // unknown paths return 404.
    let css = router
        .client
        .get(router.url("/admin/ui/shiso.css"))
        .send()
        .await
        .unwrap();
    assert_eq!(css.status(), 200);
    assert!(
        css.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/css")
    );
    assert_eq!(css.headers()["cache-control"], "no-store");

    let js = router
        .client
        .get(router.url("/admin/ui/views/models.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(js.status(), 200);
    assert!(
        js.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/javascript")
    );
    assert_eq!(js.headers()["cache-control"], "no-store");

    let missing = router
        .client
        .get(router.url("/admin/ui/does-not-exist.js"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 404);

    // /admin redirects to the page.
    let resp = router
        .client
        .get(router.url("/admin"))
        .header("accept", "text/html")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "redirect followed to the UI");
    assert!(resp.url().path().ends_with("/admin/ui"));

    // The split admin listener serves the UI too.
    let (router, admin_addr) = TestRouter::start_with_admin_listener(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let resp = router
        .client
        .get(format!("http://{admin_addr}/admin/ui"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    // ...and it is absent from the main listener.
    let resp = router
        .client
        .get(router.url("/admin/ui"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

// ---- catalog (backends + models) admin API -----------------------------

impl TestRouter {
    /// Sends an admin request with a JSON body (omit for GET/DELETE) and
    /// returns the status plus the parsed body (`null` for 204).
    async fn admin(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> (u16, serde_json::Value) {
        let mut req = self
            .client
            .request(method, self.url(path))
            .bearer_auth(&self.admin_token);
        if let Some(b) = body {
            req = req.json(&b);
        }
        let resp = req.send().await.unwrap();
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap();
        let value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
        (status, value)
    }
}

/// Backend that echoes which mock answered, so a re-pointed route is
/// visible in the proxied response body.
async fn echo_backend(name: &'static str) -> MockServer {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": name}, "finish_reason": "stop"}]
        })))
        .mount(&mock)
        .await;
    mock
}

#[tokio::test]
async fn catalog_api_reroutes_traffic_without_a_restart() {
    let a = echo_backend("from-a").await;
    let b = echo_backend("from-b").await;
    let router = TestRouter::start(
        &(backend_toml("b1", &a.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let chat = || async {
        let resp = router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .body(CHAT_BODY)
            .send()
            .await
            .unwrap();
        let status = resp.status().as_u16();
        (status, resp.text().await.unwrap())
    };
    assert!(chat().await.1.contains("from-a"));

    // Add a second backend and re-point the model at it.
    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/backends",
            Some(serde_json::json!({
                "name": "b2", "kinds": ["openai"], "base_url": b.uri(), "api_key": "sk-b2"
            })),
        )
        .await;
    assert_eq!(status, 201);
    assert_eq!(created["has_api_key"], true);
    assert!(
        created.get("api_key").is_none(),
        "the stored key is never echoed: {created}"
    );

    let (status, listed) = router
        .admin(reqwest::Method::GET, "/admin/backends", None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(listed.as_array().unwrap().len(), 2);
    assert!(!listed.to_string().contains("sk-b2"));

    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/gpt-test",
            Some(serde_json::json!({"targets": [{"backend": "b2", "model": "renamed"}]})),
        )
        .await;
    assert_eq!(status, 200);
    // The next request routes to the new backend — no restart involved.
    assert!(chat().await.1.contains("from-b"));

    // A backend a model still points at cannot be deleted.
    let (status, err) = router
        .admin(reqwest::Method::DELETE, "/admin/backends/b2", None)
        .await;
    assert_eq!(status, 409);
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("gpt-test")
    );

    // Validation mirrors the config file's rules.
    let (status, _) = router
        .admin(
            reqwest::Method::POST,
            "/admin/models",
            Some(serde_json::json!({"name": "x", "targets": [{"backend": "nope"}]})),
        )
        .await;
    assert_eq!(status, 400);
    let (status, _) = router
        .admin(
            reqwest::Method::POST,
            "/admin/models",
            Some(serde_json::json!({"name": "gpt-test", "targets": [{"backend": "b1"}]})),
        )
        .await;
    assert_eq!(status, 409);
    let (status, _) = router
        .admin(
            reqwest::Method::POST,
            "/admin/backends",
            Some(serde_json::json!({
                "name": "b3", "kinds": ["openai"], "base_url": "http://x", "api_key_env": "LLM_ROUTER_SURELY_UNSET"
            })),
        )
        .await;
    assert_eq!(status, 400, "an unset api_key_env is caught at write time");

    // Deleting the model frees the backend and stops routing for the name.
    assert_eq!(
        router
            .admin(reqwest::Method::DELETE, "/admin/models/gpt-test", None)
            .await
            .0,
        204
    );
    assert_eq!(chat().await.0, 404);
    assert_eq!(
        router
            .admin(reqwest::Method::DELETE, "/admin/backends/b2", None)
            .await
            .0,
        204
    );
    assert_eq!(
        router
            .admin(reqwest::Method::DELETE, "/admin/backends/b2", None)
            .await
            .0,
        404
    );
}

// ---- concurrency slots -------------------------------------------------

/// A backend that takes `delay_ms` to answer, so overlapping requests are
/// distinguishable from serialized ones by wall clock alone.
async fn slow_backend(delay_ms: u64) -> MockServer {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_millis(delay_ms))
                .set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}
                })),
        )
        .mount(&mock)
        .await;
    mock
}

#[tokio::test]
async fn max_concurrency_serializes_requests_on_a_backend() {
    const DELAY: u64 = 300;
    let mock = slow_backend(DELAY).await;
    let model = "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n";

    let two_at_once = |router: TestRouter| async move {
        let (token, _) = router.create_token().await;
        let call = || {
            router
                .client
                .post(router.url("/v1/chat/completions"))
                .bearer_auth(&token)
                .body(CHAT_BODY)
                .send()
        };
        let started = std::time::Instant::now();
        let (a, b) = tokio::join!(call(), call());
        assert_eq!(a.unwrap().status(), 200);
        assert_eq!(b.unwrap().status(), 200);
        started.elapsed()
    };

    // Control: unlimited, so the two requests overlap on the backend.
    let unlimited = TestRouter::start(&(backend_toml("b1", &mock.uri(), "k") + model)).await;
    let overlapped = two_at_once(unlimited).await;
    assert!(
        overlapped < std::time::Duration::from_millis(DELAY * 2),
        "unlimited requests should overlap, took {overlapped:?}"
    );

    // With one slot the second request waits for the first to finish.
    let limited = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k") + "max_concurrency = 1\n" + model),
    )
    .await;
    let serialized = two_at_once(limited).await;
    assert!(
        serialized >= std::time::Duration::from_millis(DELAY * 2),
        "max_concurrency = 1 should serialize, took {serialized:?}"
    );
}

#[tokio::test]
async fn a_client_disconnecting_mid_stream_releases_the_slot() {
    let mock = MockServer::start().await;
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
               data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4}}\n\n\
               data: [DONE]\n\n";
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse, "text/event-stream"),
        )
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "max_concurrency = 1\n"
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;
    let stream_body =
        r#"{"model":"gpt-test","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;

    // Take the only slot, then walk away without reading the body — the
    // shape a client disconnect takes. Nothing releases the slot
    // explicitly; the tee's Drop is the only path.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(stream_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    drop(resp);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // A leaked slot would hang this forever rather than fail it.
    let next = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .body(CHAT_BODY)
            .send(),
    )
    .await
    .expect("the disconnected request must have released its slot")
    .unwrap();
    assert_eq!(next.status(), 200);

    // The registry entry rides in the same LogContext, so the drop that
    // released the slot must have deregistered the request too — a leak
    // here would pin a phantom row in the logs page's active panel.
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/active", None)
        .await;
    assert_eq!(
        page["count"], 0,
        "a disconnected request stayed in the registry: {page}"
    );
}

#[tokio::test]
async fn failing_over_off_a_5xx_backend_releases_its_slot() {
    let broken = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503).set_body_string("upstream down"))
        .mount(&broken)
        .await;
    let healthy = echo_backend("from-healthy").await;

    // b1 carries the heavier weight, so it is the primary pick — and so
    // acquires its single slot — on most requests. Each of those must give
    // the slot back before trying b2.
    let router = TestRouter::start(
        &(backend_toml("b1", &broken.uri(), "k")
            + "max_concurrency = 1\n"
            + &backend_toml("b2", &healthy.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n\
               [[models.targets]]\nbackend = \"b1\"\nweight = 3\n\
               [[models.targets]]\nbackend = \"b2\"\nweight = 1\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    for i in 0..4 {
        let resp = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            router
                .client
                .post(router.url("/v1/chat/completions"))
                .bearer_auth(&token)
                .body(CHAT_BODY)
                .send(),
        )
        .await
        .unwrap_or_else(|_| panic!("request {i} blocked — the 5xx hop leaked b1's slot"))
        .unwrap();
        assert_eq!(resp.status(), 200);
        assert!(resp.text().await.unwrap().contains("from-healthy"));
    }

    let rows = router.wait_for_logs(4).await;
    // Every request that started on b1 records the failover and still ends
    // up served (and billed) by b2.
    assert!(rows.iter().all(|r| r["backend"] == "b2"));
    assert!(rows.iter().any(|r| {
        r["error"]
            .as_str()
            .is_some_and(|e| e.contains("b1: HTTP 503"))
    }));
}

// ---- exclusive groups (end to end) -------------------------------------

/// Stands in for one accelerator hosting several inference servers, and
/// records exactly what the group exists to prevent: two of them generating
/// at the same time. wiremock cannot do this — its responders are
/// synchronous and its delay is applied outside them, so nothing observes
/// the window a request is actually resident for.
#[derive(Default)]
struct DeviceWatch {
    live: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    violations: std::sync::Mutex<Vec<String>>,
}

/// Serves `/<engine>/v1/chat/completions` for each named engine, holding
/// each request for `hold_ms` while it counts as resident.
async fn device_server(
    engines: &[&'static str],
    hold_ms: u64,
) -> (SocketAddr, std::sync::Arc<DeviceWatch>) {
    use axum::extract::Path as AxumPath;
    use axum::routing::post;

    let watch = std::sync::Arc::new(DeviceWatch::default());
    let known: std::collections::HashSet<String> = engines.iter().map(|e| e.to_string()).collect();
    let state = (std::sync::Arc::clone(&watch), known);

    let app = axum::Router::new()
        .route(
            "/{engine}/v1/chat/completions",
            post(
                move |axum::extract::State((watch, known)): axum::extract::State<(
                    std::sync::Arc<DeviceWatch>,
                    std::collections::HashSet<String>,
                )>,
                      AxumPath(engine): AxumPath<String>| async move {
                    assert!(known.contains(&engine), "unexpected engine {engine}");
                    {
                        let mut live = watch.live.lock().unwrap();
                        *live.entry(engine.clone()).or_default() += 1;
                        let busy: Vec<String> = live
                            .iter()
                            .filter(|(_, n)| **n > 0)
                            .map(|(k, _)| k.clone())
                            .collect();
                        if busy.len() > 1 {
                            watch.violations.lock().unwrap().push(busy.join(" + "));
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(hold_ms)).await;
                    *watch.live.lock().unwrap().get_mut(&engine).unwrap() -= 1;
                    axum::Json(serde_json::json!({
                        "choices": [{"message": {"content": engine}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 5}
                    }))
                },
            ),
        )
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, watch)
}

#[tokio::test]
async fn grouped_backends_never_generate_at_the_same_time() {
    let (device, watch) = device_server(&["moe", "dense"], 60).await;
    let (embed_addr, embed_watch) = device_server(&["embed"], 60).await;

    let grouped = |name: &str, engine: &str, cap: i64| {
        format!(
            "[[backends]]\nname = {name:?}\nkind = \"openai\"\n\
             base_url = \"http://{device}/{engine}\"\napi_key = \"k\"\n\
             scheduling_class = \"grouped\"\nexclusive_group = \"dgx\"\n\
             max_concurrency = 2\nmax_tokens_cap = {cap}\ntok_s_estimate = 90.0\n"
        )
    };
    let config = "[[exclusive_groups]]\nid = \"dgx\"\n\
                  min_hold_ms = 40\nmax_hold_ms = 300\ndrain_timeout_ms = 5000\n"
        .to_string()
        + &grouped("moe-local", "moe", 1024)
        + &grouped("dense-local", "dense", 512)
        // Same device, but exempt: a bounded forward pass interleaves
        // harmlessly and must never wait for the lease.
        + &format!(
            "[[backends]]\nname = \"embed-local\"\nkind = \"openai\"\n\
             base_url = \"http://{embed_addr}/embed\"\napi_key = \"k\"\n\
             scheduling_class = \"exempt\"\nexclusive_group = \"dgx\"\n"
        )
        + "[[models]]\nname = \"qwen-moe\"\n[[models.targets]]\nbackend = \"moe-local\"\n\
           [[models]]\nname = \"qwen-dense\"\n[[models.targets]]\nbackend = \"dense-local\"\n\
           [[models]]\nname = \"embed\"\n[[models.targets]]\nbackend = \"embed-local\"\n";

    let router = TestRouter::start_exclusive(&config).await;
    let (token, _) = router.create_token().await;

    let call = |model: &'static str| {
        let (client, url, token) = (
            router.client.clone(),
            router.url("/v1/chat/completions"),
            token.clone(),
        );
        async move {
            let resp = client
                .post(url)
                .bearer_auth(&token)
                .body(format!(
                    r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#
                ))
                .send()
                .await
                .unwrap();
            let status = resp.status();
            let body = resp.text().await.unwrap();
            assert_eq!(status, 200, "unexpected status {status}: {body}");
            body
        }
    };

    // 24 requests alternating between the two large models, all at once,
    // plus embedding traffic that must sail past the whole thing.
    let heavy = (0..24).map(|i| call(if i % 2 == 0 { "qwen-moe" } else { "qwen-dense" }));
    let light = (0..8).map(|_| call("embed"));
    let started = std::time::Instant::now();
    let (heavy, light) = tokio::join!(
        futures_util::future::join_all(heavy),
        futures_util::future::join_all(light),
    );
    let elapsed = started.elapsed();

    assert_eq!(heavy.len(), 24);
    assert_eq!(light.len(), 8);
    assert!(light.iter().all(|b| b.contains("embed")));
    assert!(
        watch.violations.lock().unwrap().is_empty(),
        "grouped backends overlapped: {:?}",
        watch.violations.lock().unwrap()
    );
    assert!(embed_watch.violations.lock().unwrap().is_empty());

    // The embedder ran alongside the contended pair rather than behind it:
    // eight 60 ms requests would take 480 ms serialized, and the whole run
    // took less than the large models' own serialized time.
    assert!(
        elapsed < std::time::Duration::from_secs(20),
        "took {elapsed:?}"
    );

    let rows = router.wait_for_logs(32).await;
    assert_eq!(rows.iter().filter(|r| r["model"] == "embed").count(), 8);
    assert!(rows.iter().all(|r| r["status"] == 200));
}

#[tokio::test]
async fn grouped_targets_clamp_generated_tokens_and_fallbacks_do_not() {
    let local = MockServer::start().await;
    let remote = MockServer::start().await;
    for mock in [&local, &remote] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "hi"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5}
            })))
            .mount(mock)
            .await;
    }

    let config = "[[exclusive_groups]]\nid = \"dgx\"\n\
                  min_hold_ms = 50\nmax_hold_ms = 200\ndrain_timeout_ms = 5000\n"
        .to_string()
        + &format!(
            "[[backends]]\nname = \"moe-local\"\nkind = \"openai\"\nbase_url = {:?}\n\
             scheduling_class = \"grouped\"\nexclusive_group = \"dgx\"\n\
             max_tokens_cap = 1024\ntok_s_estimate = 90.0\n",
            local.uri()
        )
        + &backend_toml("remote", &remote.uri(), "k")
        + "[[models]]\nname = \"capped\"\n[[models.targets]]\nbackend = \"moe-local\"\n\
           [[models]]\nname = \"uncapped\"\n[[models.targets]]\nbackend = \"remote\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let call = |body: String| {
        let (client, url, token) = (
            router.client.clone(),
            router.url("/v1/chat/completions"),
            token.clone(),
        );
        async move {
            let resp = client
                .post(url)
                .bearer_auth(&token)
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200);
        }
    };

    // Over the cap on a grouped backend: brought down to it.
    call(r#"{"model":"capped","max_tokens":8000,"messages":[]}"#.to_string()).await;
    // No limit at all: the cap is injected, so occupancy stays bounded.
    call(r#"{"model":"capped","messages":[]}"#.to_string()).await;
    // Already under the cap: left exactly as the client wrote it.
    call(r#"{"model":"capped","max_tokens":16,"messages":[]}"#.to_string()).await;
    // The same request to an ungrouped backend keeps its own value.
    call(r#"{"model":"uncapped","max_tokens":8000,"messages":[]}"#.to_string()).await;

    async fn sent(mock: &MockServer) -> Vec<serde_json::Value> {
        mock.received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| serde_json::from_slice(&r.body).unwrap())
            .collect()
    }
    let local_bodies = sent(&local).await;
    assert_eq!(
        local_bodies[0]["max_tokens"], 1024,
        "over-cap request clamped"
    );
    assert_eq!(
        local_bodies[1]["max_tokens"], 1024,
        "unlimited request capped"
    );
    assert_eq!(
        local_bodies[2]["max_tokens"], 16,
        "under-cap request untouched"
    );

    let remote_bodies = sent(&remote).await;
    assert_eq!(
        remote_bodies[0]["max_tokens"], 8000,
        "a backend outside the group is never clamped"
    );
}

// ---- QoS shedding ------------------------------------------------------

/// A local device held busy, plus a priced remote fallback to shed onto.
/// `hold_ms` is how long the local backend occupies the device.
async fn shed_setup(hold_ms: u64, extra_model_toml: &str) -> (TestRouter, MockServer, MockServer) {
    let local = slow_backend(hold_ms).await;
    let remote = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "from-openrouter"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500}
        })))
        .mount(&remote)
        .await;

    let config = "[[exclusive_groups]]\nid = \"dgx\"\n\
                  min_hold_ms = 5000\nmax_hold_ms = 30000\ndrain_timeout_ms = 45000\n"
        .to_string()
        + &format!(
            "[[backends]]\nname = \"moe-local\"\nkind = \"openai\"\nbase_url = {:?}\n\
             scheduling_class = \"grouped\"\nexclusive_group = \"dgx\"\n\
             max_concurrency = 1\nmax_tokens_cap = 1024\ntok_s_estimate = 90.0\n",
            local.uri()
        )
        + &format!(
            "[[backends]]\nname = \"dense-local\"\nkind = \"openai\"\nbase_url = {:?}\n\
             scheduling_class = \"grouped\"\nexclusive_group = \"dgx\"\n\
             max_concurrency = 1\nmax_tokens_cap = 512\ntok_s_estimate = 25.0\n",
            local.uri()
        )
        + &backend_toml("openrouter", &remote.uri(), "sk-remote")
        + extra_model_toml;
    (TestRouter::start(&config).await, local, remote)
}

#[tokio::test]
async fn a_request_that_would_miss_its_deadline_is_shed_to_the_fallback() {
    let model = "[[models]]\nname = \"qwen-moe\"\n\
                 [models.qos]\nmax_wait_ms = 2000\nbackground_max_wait_ms = 60000\n\
                 [[models.targets]]\nbackend = \"moe-local\"\n\
                   [models.targets.pricing]\n  input_per_mtok = 0.0\n  output_per_mtok = 0.0\n\
                 [[models.targets]]\nbackend = \"openrouter\"\nmodel = \"qwen/qwen3-30b-a3b\"\n\
                 fallback_only = true\n\
                   [models.targets.pricing]\n  input_per_mtok = 0.10\n  output_per_mtok = 0.30\n";
    let (router, _local, remote) = shed_setup(400, model).await;
    let (token, _) = router.create_token().await;

    let call = |headers: Vec<(&'static str, &'static str)>| {
        let (client, url, token) = (
            router.client.clone(),
            router.url("/v1/chat/completions"),
            token.clone(),
        );
        async move {
            let mut req = client.post(url).bearer_auth(&token);
            for (k, v) in headers {
                req = req.header(k, v);
            }
            let resp = req
                .body(r#"{"model":"qwen-moe","messages":[{"role":"user","content":"hi"}]}"#)
                .send()
                .await
                .unwrap();
            (resp.status().as_u16(), resp.text().await.unwrap())
        }
    };

    // First request takes the device — served locally, no fallback.
    let first = tokio::spawn(call(vec![]));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    // Second arrives while the device is held. With min_hold_ms = 5000 and
    // a 2 s deadline the predicted wait cannot fit, so it sheds rather than
    // queueing — the shedder behavior these settings imply.
    let (status, body) = call(vec![]).await;
    assert_eq!(status, 200);
    assert!(body.contains("from-openrouter"), "should have shed: {body}");

    let (status, body) = first.await.unwrap();
    assert_eq!(status, 200);
    assert!(
        !body.contains("from-openrouter"),
        "the first request stays local"
    );

    let rows = router.wait_for_logs(2).await;
    let shed = rows
        .iter()
        .find(|r| r["backend"] == "openrouter")
        .expect("one row should be attributed to the fallback");
    assert_eq!(shed["upstream_model"], "qwen/qwen3-30b-a3b");
    // The shed reason rides the existing failover channel, so it shows up
    // in the logs UI with no schema change.
    let err = shed["error"].as_str().unwrap_or_default();
    assert!(err.contains("moe-local"), "{err}");
    assert!(err.contains("shed"), "{err}");
    // And it is billed at the fallback target's pricing — the whole point
    // of a remote fallback is that it costs real money, so it has to show
    // up in cost reporting.
    let expected = 1000.0 / 1e6 * 0.10 + 500.0 / 1e6 * 0.30;
    assert!(
        (shed["cost"].as_f64().unwrap() - expected).abs() < 1e-12,
        "{shed}"
    );
    let local_row = rows.iter().find(|r| r["backend"] == "moe-local").unwrap();
    assert_eq!(local_row["cost"], 0.0);
    assert!(local_row["error"].is_null());

    // A background request is allowed to wait for local hardware instead.
    let busy = tokio::spawn(call(vec![]));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let (status, body) = call(vec![("x-router-qos", "background")]).await;
    assert_eq!(status, 200);
    assert!(
        !body.contains("from-openrouter"),
        "background traffic waits: {body}"
    );
    busy.await.unwrap();

    assert_eq!(
        remote.received_requests().await.unwrap().len(),
        1,
        "only the interactive request should have gone remote"
    );
}

#[tokio::test]
async fn shedding_without_a_fallback_waits_or_errors_as_configured() {
    let model = |on_shed: &str| {
        format!(
            "[[models]]\nname = \"qwen-moe\"\n\
             on_shed_without_fallback = {on_shed:?}\n\
             [models.qos]\nmax_wait_ms = 100\n\
             [[models.targets]]\nbackend = \"moe-local\"\n"
        )
    };

    // "error": the deadline is honored by failing rather than silently
    // dropping it.
    let (router, _local, _remote) = shed_setup(400, &model("error")).await;
    let (token, _) = router.create_token().await;
    let call = |router: &TestRouter, token: String| {
        let (client, url) = (router.client.clone(), router.url("/v1/chat/completions"));
        async move {
            let resp = client
                .post(url)
                .bearer_auth(&token)
                .body(r#"{"model":"qwen-moe","messages":[{"role":"user","content":"hi"}]}"#)
                .send()
                .await
                .unwrap();
            (resp.status().as_u16(), resp.text().await.unwrap())
        }
    };
    let busy = tokio::spawn(call(&router, token.clone()));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let (status, body) = call(&router, token.clone()).await;
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("overloaded_error"), "{body}");
    busy.await.unwrap();
    let rows = router.wait_for_logs(2).await;
    let failed = rows.iter().find(|r| r["status"] == 503).unwrap();
    assert!(
        failed["error"].as_str().unwrap().contains("shed"),
        "{failed}"
    );

    // "wait" (the default): the request queues past its deadline rather
    // than being dropped, and is served locally.
    let (router, _local, _remote) = shed_setup(400, &model("wait")).await;
    let (token, _) = router.create_token().await;
    let busy = tokio::spawn(call(&router, token.clone()));
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let (status, _) = call(&router, token.clone()).await;
    assert_eq!(status, 200);
    busy.await.unwrap();
    let rows = router.wait_for_logs(2).await;
    assert!(rows.iter().all(|r| r["backend"] == "moe-local"));
    assert!(
        rows.iter().any(|r| r["error"]
            .as_str()
            .is_some_and(|e| e.contains("no fallback target"))),
        "the missed deadline is still recorded: {rows:?}"
    );
}

#[tokio::test]
async fn shedding_skips_the_other_member_of_the_same_device() {
    // Both local targets sit on one device, so shedding moe-local ->
    // dense-local would be pointless — they contend for the same lease.
    // The request must go straight to the remote fallback.
    let model = "[[models]]\nname = \"qwen\"\n\
                 [models.qos]\nmax_wait_ms = 100\n\
                 [[models.targets]]\nbackend = \"moe-local\"\n\
                 [[models.targets]]\nbackend = \"dense-local\"\n\
                 [[models.targets]]\nbackend = \"openrouter\"\nfallback_only = true\n";
    let (router, _local, remote) = shed_setup(400, model).await;
    let (token, _) = router.create_token().await;

    let call = || {
        let (client, url, token) = (
            router.client.clone(),
            router.url("/v1/chat/completions"),
            token.clone(),
        );
        async move {
            let resp = client
                .post(url)
                .bearer_auth(&token)
                .body(r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#)
                .send()
                .await
                .unwrap();
            (resp.status().as_u16(), resp.text().await.unwrap())
        }
    };

    let busy = tokio::spawn(call());
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    let (status, body) = call().await;
    assert_eq!(status, 200);
    assert!(body.contains("from-openrouter"), "{body}");
    busy.await.unwrap();

    assert_eq!(remote.received_requests().await.unwrap().len(), 1);
    let rows = router.wait_for_logs(2).await;
    let shed = rows.iter().find(|r| r["backend"] == "openrouter").unwrap();
    let err = shed["error"].as_str().unwrap();
    // Only one shed note: the second grouped backend was skipped without
    // being probed, because its device had already answered.
    assert_eq!(err.matches("shed").count(), 1, "{err}");
}

#[tokio::test]
async fn exclusive_group_admin_crud() {
    let a = echo_backend("from-a").await;
    let router = TestRouter::start(
        &(backend_toml("b1", &a.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // A backend cannot join a group that does not exist yet.
    let grouped = |group: &str| {
        serde_json::json!({
            "scheduling_class": "grouped", "exclusive_group_id": group,
            "max_concurrency": 4, "max_tokens_cap": 1024, "tok_s_estimate": 90.0
        })
    };
    let (status, err) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(grouped("dgx")),
        )
        .await;
    assert_eq!(status, 400);
    assert!(
        err["error"]["message"].as_str().unwrap().contains("dgx"),
        "{err}"
    );

    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/groups",
            Some(serde_json::json!({
                "id": "dgx", "min_hold_ms": 5000, "max_hold_ms": 30000, "drain_timeout_ms": 45000
            })),
        )
        .await;
    assert_eq!(status, 201);
    assert_eq!(created["min_hold_ms"], 5000);
    assert_eq!(
        router
            .admin(
                reqwest::Method::POST,
                "/admin/groups",
                Some(serde_json::json!({
                    "id": "dgx", "min_hold_ms": 1, "max_hold_ms": 2, "drain_timeout_ms": 3
                })),
            )
            .await
            .0,
        409
    );

    // Ordering is enforced on write, not just at startup.
    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/groups/dgx",
            Some(serde_json::json!({
                "min_hold_ms": 40000, "max_hold_ms": 30000, "drain_timeout_ms": 45000
            })),
        )
        .await;
    assert_eq!(status, 400, "min_hold_ms above max_hold_ms is rejected");

    // Now the backend can join, and the fields survive the round trip.
    let (status, view) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(grouped("dgx")),
        )
        .await;
    assert_eq!(status, 200, "{view}");
    assert_eq!(view["scheduling_class"], "grouped");
    assert_eq!(view["exclusive_group_id"], "dgx");
    assert_eq!(view["max_tokens_cap"], 1024);

    // A grouped backend without a token cap would leave drain time — and
    // every peer's wait estimate — unbounded.
    let (status, _) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(serde_json::json!({"max_tokens_cap": null})),
        )
        .await;
    assert_eq!(status, 400);

    // A group with members cannot be deleted.
    let (status, err) = router
        .admin(reqwest::Method::DELETE, "/admin/groups/dgx", None)
        .await;
    assert_eq!(status, 409);
    assert!(
        err["error"]["message"].as_str().unwrap().contains("b1"),
        "{err}"
    );

    // Model-level QoS and a fallback target round-trip through the API.
    let (status, _) = router
        .admin(
            reqwest::Method::POST,
            "/admin/backends",
            Some(serde_json::json!({
                "name": "remote", "kinds": ["openai"], "base_url": "https://openrouter.ai/api/v1"
            })),
        )
        .await;
    assert_eq!(status, 201);
    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/gpt-test",
            Some(serde_json::json!({
                "qos_max_wait_ms": 2000,
                "qos_background_max_wait_ms": 60000,
                "on_shed_without_fallback": "error",
                "upstream_timeout_ms": 45000,
                "targets": [
                    {"backend": "b1"},
                    {"backend": "remote", "model": "qwen/qwen3-30b-a3b", "fallback_only": true}
                ]
            })),
        )
        .await;
    assert_eq!(status, 200);
    let (_, models) = router
        .admin(reqwest::Method::GET, "/admin/models/gpt-test", None)
        .await;
    assert_eq!(models["qos_max_wait_ms"], 2000);
    assert_eq!(models["upstream_timeout_ms"], 45000);
    assert_eq!(models["on_shed_without_fallback"], "error");
    assert_eq!(models["targets"][1]["fallback_only"], true);

    // A route whose every target is fallback-only has nothing serving it.
    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/gpt-test",
            Some(serde_json::json!({
                "targets": [{"backend": "remote", "fallback_only": true}]
            })),
        )
        .await;
    assert_eq!(status, 400);

    // Freeing the last member lets the group go.
    let (status, _) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(
                serde_json::json!({"scheduling_class": "unrestricted", "exclusive_group_id": null}),
            ),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        router
            .admin(reqwest::Method::DELETE, "/admin/groups/dgx", None)
            .await
            .0,
        204
    );
    assert_eq!(
        router
            .admin(reqwest::Method::DELETE, "/admin/groups/dgx", None)
            .await
            .0,
        404
    );
}

#[tokio::test]
async fn model_aliases_resolve_to_the_canonical_model() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })))
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\naliases = [\"gpt-legacy\", \"gpt4\"]\n\
               [[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    /// Status of a chat request naming `model`.
    async fn chat(router: &TestRouter, token: &str, model: &str) -> u16 {
        router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(token)
            .body(format!(r#"{{"model":"{model}","messages":[]}}"#))
            .send()
            .await
            .unwrap()
            .status()
            .as_u16()
    }

    for name in ["gpt-test", "gpt-legacy", "gpt4"] {
        assert_eq!(chat(&router, &token, name).await, 200, "{name} must route");
    }

    // A backend never hears an alias: absent a target rename, the canonical
    // name is what gets forwarded.
    let received = mock.received_requests().await.unwrap();
    assert_eq!(received.len(), 3);
    for r in &received {
        let body: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(body["model"], "gpt-test");
    }
    // ...and all three calls are logged and billed under it too.
    let logs = router.wait_for_logs(3).await;
    assert!(
        logs.iter().all(|l| l["model"] == "gpt-test"),
        "aliased traffic aggregates under the canonical name: {logs:?}"
    );

    // Allowlists reference model names; an alias entry would never match
    // (the check runs after resolution), so it is rejected outright.
    let (status, err) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "aliased", "allowed_models": ["gpt-legacy"]})),
        )
        .await;
    assert_eq!(status, 400);
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("gpt-test"),
        "{err}"
    );

    // A key allowed the model may call it under any of its names.
    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "ok", "allowed_models": ["gpt-test"]})),
        )
        .await;
    assert_eq!(status, 201);
    let restricted = created["token"].as_str().unwrap().to_string();
    assert_eq!(chat(&router, &restricted, "gpt-legacy").await, 200);

    // One inbound name, one route: neither a name nor an alias may collide
    // with a name or alias another model already answers to.
    for body in [
        serde_json::json!({"name": "gpt-legacy", "targets": [{"backend": "b1"}]}),
        serde_json::json!({"name": "new", "aliases": ["gpt4"], "targets": [{"backend": "b1"}]}),
        serde_json::json!({"name": "new", "aliases": ["dup", "dup"], "targets": [{"backend": "b1"}]}),
        serde_json::json!({"name": "new", "aliases": ["new"], "targets": [{"backend": "b1"}]}),
    ] {
        let (status, _) = router
            .admin(reqwest::Method::POST, "/admin/models", Some(body))
            .await;
        assert_eq!(status, 400);
    }

    // Aliases are editable (unlike the name): a target rename wins over the
    // canonical-name fallback, and a dropped alias stops routing.
    let (status, updated) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/gpt-test",
            Some(serde_json::json!({
                "aliases": ["gpt-legacy"],
                "targets": [{"backend": "b1", "model": "real-upstream"}]
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(updated["aliases"], serde_json::json!(["gpt-legacy"]));
    assert_eq!(chat(&router, &token, "gpt-legacy").await, 200);
    let received = mock.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&received.last().unwrap().body).unwrap();
    assert_eq!(body["model"], "real-upstream");
    assert_eq!(
        chat(&router, &token, "gpt4").await,
        404,
        "a removed alias stops routing"
    );
}

#[expect(
    unsafe_code,
    reason = "integration test sets environment variable for backend secret resolution"
)]
#[tokio::test]
async fn backend_patch_swaps_credentials_and_keeps_untouched_fields() {
    let mock = echo_backend("ok").await;
    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // Absent fields stay as they are; setting an env var clears the literal.
    // SAFETY: isolated integration test sets test environment variable.
    unsafe {
        std::env::set_var("LLM_ROUTER_TEST_BACKEND_KEY", "sk-from-env");
    }
    let (status, patched) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(serde_json::json!({"api_key_env": "LLM_ROUTER_TEST_BACKEND_KEY"})),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(patched["api_key_env"], "LLM_ROUTER_TEST_BACKEND_KEY");
    assert_eq!(patched["has_api_key"], false);
    assert_eq!(patched["base_url"], mock.uri());
    assert_eq!(patched["inject_usage"], true);

    // Explicit nulls clear the credential entirely.
    let (status, patched) = router
        .admin(
            reqwest::Method::PATCH,
            "/admin/backends/b1",
            Some(serde_json::json!({"api_key": null, "api_key_env": null, "inject_usage": false})),
        )
        .await;
    assert_eq!(status, 200);
    assert!(patched["api_key_env"].is_null());
    assert_eq!(patched["has_api_key"], false);
    assert_eq!(patched["inject_usage"], false);

    assert_eq!(
        router
            .admin(
                reqwest::Method::PATCH,
                "/admin/backends/missing",
                Some(serde_json::json!({}))
            )
            .await
            .0,
        404
    );
}

#[tokio::test]
async fn catalog_persists_across_restarts() {
    let tmp = tempfile::tempdir().unwrap();
    let sqlite_path = tmp.path().join("t.db");
    let raw = format!(
        "listen = \"127.0.0.1:0\"\nsqlite_path = {:?}\nadmin_token = \"t\"\n",
        sqlite_path.to_str().unwrap()
    );
    let boot = || {
        let cfg: Config = toml::from_str(&raw).unwrap();
        cfg.validate().unwrap();
        let db = Db::open(&cfg.sqlite_path).unwrap();
        let (sink, _writer) = shiso_router::logging::start_writer(db.clone());
        AppState::from_config(&cfg, db, sink).unwrap()
    };

    let state = boot();
    assert!(state.routing().backends.is_empty());
    let b = shiso_router::catalog::BackendDef {
        name: "stored".into(),
        kinds: vec![shiso_router::catalog::BackendKind::Openai],
        base_url: "http://127.0.0.1:1".into(),
        anthropic_base_url: None,
        api_key: None,
        api_key_env: None,
        anthropic_version: None,
        inject_usage: true,
        scheduling_class: shiso_router::catalog::SchedulingClass::Unrestricted,
        exclusive_group_id: None,
        max_concurrency: None,
        max_tokens_cap: None,
        tok_s_estimate: None,
        provider_type: shiso_router::providers::ProviderType::Generic,
        provider_config: shiso_router::providers::ProviderConfig::Generic,
        budget_limit_usd: None,
        budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
    };
    shiso_router::catalog::insert_backend(&state.db, &b).unwrap();
    state.reload_routing().unwrap();
    assert_eq!(state.routing().backends[0].name, "stored");
    drop(state);

    // A second boot against the same database reloads the stored catalog.
    let state = boot();
    let routing = state.routing();
    assert_eq!(routing.backends.len(), 1);
    assert_eq!(routing.backends[0].name, "stored");
}

#[tokio::test]
async fn log_rows_and_key_usage_expose_the_input_output_split() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500}
        })))
        .mount(&mock)
        .await;
    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, id) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    router.wait_for_logs(1).await;

    // The key list carries the current window split, not just the total.
    let (status, keys) = router
        .admin(reqwest::Method::GET, "/admin/tokens", None)
        .await;
    assert_eq!(status, 200);
    let usage = &keys[0]["usage"];
    assert_eq!(usage["window_tokens"], 1500);
    assert_eq!(usage["window_prompt_tokens"], 1000);
    assert_eq!(usage["window_completion_tokens"], 500);

    // Log rows name the key, so the UI never has to show a raw id.
    let (status, page) = router
        .admin(reqwest::Method::GET, "/admin/logs", None)
        .await;
    assert_eq!(status, 200);
    let row = &page["items"][0];
    assert_eq!(row["token_id"], id);
    assert_eq!(row["token_name"], "test");

    let detail_path = format!("/admin/logs/{}", row["id"].as_str().unwrap());
    let (status, detail) = router.admin(reqwest::Method::GET, &detail_path, None).await;
    assert_eq!(status, 200);
    assert_eq!(detail["token_name"], "test");

    // Logs outlive their key; the name then reads as null rather than stale.
    assert_eq!(
        router
            .admin(
                reqwest::Method::DELETE,
                &format!("/admin/tokens/{id}"),
                None
            )
            .await
            .0,
        204
    );
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/logs", None)
        .await;
    assert!(page["items"][0]["token_name"].is_null());
}

#[tokio::test]
async fn models_endpoint_lists_what_the_key_can_call() {
    let router = TestRouter::start(
        &(backend_toml("b1", "http://127.0.0.1:1", "k")
            + "[[models]]\nname = \"gpt-test\"\naliases = [\"gpt-alias\"]\n[[models.targets]]\nbackend = \"b1\"\n"
            + "[[models]]\nname = \"other-model\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    // No credential → 401; the fallback stays a plain 404.
    let resp = router
        .client
        .get(router.url("/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);

    // Default shape is OpenAI's: canonical names only, aliases folded in.
    let resp = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["gpt-test", "other-model"]);
    assert_eq!(body["data"][0]["object"], "model");

    // An anthropic-version header (the Anthropic SDK always sends one)
    // switches to Anthropic's list shape. x-api-key auth works like the
    // proxy endpoints. Also served prefix-less for /v1-suffixed base URLs.
    for path in ["/v1/models", "/models", "/v1/v1/models"] {
        let resp = router
            .client
            .get(router.url(path))
            .header("x-api-key", &token)
            .header("anthropic-version", "2023-06-01")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["data"][0]["type"], "model");
        assert_eq!(body["data"][0]["id"], "gpt-test");
        assert_eq!(body["first_id"], "gpt-test");
        assert_eq!(body["last_id"], "other-model");
        assert_eq!(body["has_more"], false);
    }

    // A key with an allowlist sees only its models.
    let resp = router
        .client
        .post(router.url("/admin/tokens"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"name": "restricted", "allowed_models": ["other-model"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let restricted = resp.json::<serde_json::Value>().await.unwrap()["token"]
        .as_str()
        .unwrap()
        .to_string();

    let resp = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(&restricted)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["other-model"]);
}

// ---- the in-flight registry -------------------------------------------

impl TestRouter {
    /// Polls `/admin/active` the way the logs page does, until the set has
    /// `expected` entries. Returns the entries.
    async fn wait_for_active(&self, expected: usize) -> Vec<serde_json::Value> {
        let mut last = serde_json::Value::Null;
        for _ in 0..200 {
            let (status, page) = self
                .admin(reqwest::Method::GET, "/admin/active", None)
                .await;
            assert_eq!(status, 200);
            let items = page["items"].as_array().unwrap().clone();
            assert_eq!(page["count"].as_u64().unwrap() as usize, items.len());
            if items.len() == expected {
                return items;
            }
            last = page;
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        panic!("expected {expected} in-flight requests, last saw {last}");
    }
}

/// The active panel's whole premise: a request is visible while it runs,
/// and gone — with a finished log row in its place — once it is done.
#[tokio::test]
async fn in_flight_requests_are_listed_until_they_finish() {
    let mock = slow_backend(800).await;
    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\naliases = [\"gpt-alias\"]\n"
            + "[[models.targets]]\nbackend = \"b1\"\nmodel = \"upstream-name\"\n"),
    )
    .await;
    let (token, token_id) = router.create_token().await;

    // An idle router reports an empty set rather than 404ing or erroring.
    assert!(router.wait_for_active(0).await.is_empty());

    // Called under the *alias*: the listed model must be the canonical
    // name, matching what the eventual log row records.
    let call = tokio::spawn({
        let client = router.client.clone();
        let url = router.url("/v1/chat/completions");
        let token = token.clone();
        async move {
            let resp = client
                .post(url)
                .bearer_auth(token)
                .body(r#"{"model":"gpt-alias","messages":[{"role":"user","content":"hi"}]}"#)
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            // Read the body so the tee sees end of stream, not a disconnect.
            let _ = resp.bytes().await.unwrap();
            status
        }
    });

    let items = router.wait_for_active(1).await;
    let e = &items[0];
    assert_eq!(
        e["model"], "gpt-test",
        "the alias must resolve before registration"
    );
    assert_eq!(e["token_id"], serde_json::json!(token_id));
    assert_eq!(e["token_name"], "test");
    assert_eq!(e["path"], "/v1/chat/completions");
    assert_eq!(e["backend"], "b1");
    assert_eq!(e["streamed"], false);
    // The mock delays its *head*, so the request is past admission and
    // waiting on the provider.
    assert_eq!(
        e["phase"], "upstream",
        "expected the upstream phase, got {e}"
    );
    assert!(e["elapsed_ms"].as_i64().unwrap() >= 0);
    assert!(e["created_at"].as_str().unwrap().ends_with('Z'), "{e}");
    let active_id = e["id"].as_str().unwrap().to_string();

    assert_eq!(call.await.unwrap(), 200);

    // Finished: out of the registry, and the same id turns up in the logs
    // — one request, one identity across both views.
    assert!(router.wait_for_active(0).await.is_empty());
    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["id"], serde_json::json!(active_id));
    assert_eq!(rows[0]["model"], "gpt-test");
    assert_eq!(rows[0]["upstream_model"], "upstream-name");
}

/// Requests rejected before dispatch never linger: the guard drops with
/// the handler's frame, with no relay to hand it on to.
#[tokio::test]
async fn requests_rejected_before_dispatch_leave_no_entry() {
    let mock = slow_backend(0).await;
    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"
            + "[[models]]\nname = \"other-model\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    // A key allowed only the *other* model: rejected by the allowlist,
    // which is checked after the request has been registered.
    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "narrow", "allowed_models": ["other-model"]})),
        )
        .await;
    assert_eq!(status, 201, "{created}");
    let token = created["token"].as_str().unwrap().to_string();

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(CHAT_BODY)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    assert!(router.wait_for_active(0).await.is_empty());

    // Same for an unknown model, which is rejected before registration.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"nope","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
    assert!(router.wait_for_active(0).await.is_empty());
}

/// A grouped backend holds the lease while a second request waits: the
/// waiting one must show as `queued`, which is the distinction the panel
/// exists to make (our admission control, not the provider).
#[tokio::test]
async fn a_request_waiting_on_a_device_lease_shows_as_queued() {
    let mock = slow_backend(1_500).await;
    let router = TestRouter::start(
        &("[[exclusive_groups]]\nid = \"dev0\"\nmin_hold_ms = 60000\nmax_hold_ms = 60000\n\
           drain_timeout_ms = 60000\n"
            .to_string()
            + &backend_toml("b1", &mock.uri(), "k")
            + "scheduling_class = \"grouped\"\nexclusive_group = \"dev0\"\n\
               max_tokens_cap = 64\nmax_concurrency = 1\n"
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let call = || {
        let client = router.client.clone();
        let url = router.url("/v1/chat/completions");
        let token = token.clone();
        tokio::spawn(async move {
            let resp = client
                .post(url)
                .bearer_auth(token)
                .body(CHAT_BODY)
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            let _ = resp.bytes().await.unwrap();
            status
        })
    };
    let first = call();
    // Let the first request take the single slot before the second asks.
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    let second = call();

    let items = router.wait_for_active(2).await;
    let phases: Vec<&str> = items.iter().map(|e| e["phase"].as_str().unwrap()).collect();
    assert_eq!(
        phases,
        ["upstream", "queued"],
        "the holder should be upstream and the waiter queued, longest-running first: {items:?}"
    );
    // A queued request already names the backend it is waiting on — the
    // point of recording the attempt before admission.
    assert_eq!(items[1]["backend"], "b1");

    assert_eq!(first.await.unwrap(), 200);
    assert_eq!(second.await.unwrap(), 200);
    assert!(router.wait_for_active(0).await.is_empty());
}

/// The `x-service-tier` hint is both forwarded to the provider (the client
/// owns its tier) and recorded, so the UI can badge it on the in-flight
/// request and on the finished row alike.
#[tokio::test]
async fn the_service_tier_is_forwarded_and_recorded() {
    let mock = MockServer::start().await;
    // The matcher is the forwarding assertion: no header, no match, and the
    // proxied call would 502 instead of 200.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("x-service-tier", "flex"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_millis(600))
                .set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3}
                })),
        )
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    let call = tokio::spawn({
        let client = router.client.clone();
        let url = router.url("/v1/chat/completions");
        let token = token.clone();
        async move {
            let resp = client
                .post(url)
                .bearer_auth(token)
                // Forwarded verbatim, which is what the mock matches on;
                // the recorded value's normalization is unit-tested.
                .header("x-service-tier", "flex")
                .body(CHAT_BODY)
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            let _ = resp.bytes().await.unwrap();
            status
        }
    });

    // In flight: the panel can badge it before the request finishes.
    let items = router.wait_for_active(1).await;
    assert_eq!(items[0]["service_tier"], "flex", "{items:?}");

    assert_eq!(
        call.await.unwrap(),
        200,
        "the tier header must reach the backend"
    );

    // And on the finished row, through the admin API the UI actually reads.
    router.wait_for_logs(1).await;
    let (status, page) = router
        .admin(reqwest::Method::GET, "/admin/logs", None)
        .await;
    assert_eq!(status, 200);
    let row = &page["items"][0];
    assert_eq!(row["service_tier"], "flex");
    let (_, detail) = router
        .admin(
            reqwest::Method::GET,
            &format!("/admin/logs/{}", row["id"].as_str().unwrap()),
            None,
        )
        .await;
    assert_eq!(detail["service_tier"], "flex");
}

/// Ordinary traffic leaves the column null, so a badge means something.
#[tokio::test]
async fn ordinary_and_default_tier_requests_record_no_tier() {
    let mock = echo_backend("plain").await;
    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;
    let (token, _) = router.create_token().await;

    for tier in [None, Some("auto"), Some("default")] {
        let mut req = router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .body(CHAT_BODY);
        if let Some(t) = tier {
            req = req.header("x-service-tier", t);
        }
        assert_eq!(req.send().await.unwrap().status(), 200);
    }

    router.wait_for_logs(3).await;
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/logs", None)
        .await;
    for row in page["items"].as_array().unwrap() {
        assert_eq!(
            row["service_tier"],
            serde_json::Value::Null,
            "auto/default are what saying nothing gets you: {row}"
        );
    }
}

/// Both spellings of the 3D generation endpoint reach the backend as the
/// `/v1` path, with the model renamed, and the usage at the end of a body
/// that is almost all base64 still lands in the log row.
#[tokio::test]
async fn splats_are_routed_renamed_and_logged() {
    let b64 = "C".repeat(256 * 1024);
    let upstream_body = format!(
        r#"{{"created":1,"data":[{{"b64_ply":"{b64}"}}],"usage":{{"prompt_tokens":0,"completion_tokens":614700,"total_tokens":614700}}}}"#
    );
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/3d/generations"))
        .and(header("authorization", "Bearer k"))
        .and(body_json_string(r#"{"model":"idol","image":"aGk="}"#))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(upstream_body.clone().into_bytes(), "application/json"),
        )
        .mount(&mock)
        .await;

    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"splat-model\"\n\
           [[models.targets]]\nbackend = \"b1\"\nmodel = \"idol\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let spellings = ["/v1/3d/generations", "/3d/generations"];
    for p in spellings {
        let resp = router
            .client
            .post(router.url(p))
            .bearer_auth(&token)
            .header("content-type", "application/json")
            .body(r#"{"model":"splat-model","image":"aGk="}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{p}");
        assert_eq!(resp.bytes().await.unwrap().len(), upstream_body.len());
    }

    let rows = router.wait_for_logs(spellings.len()).await;
    for row in &rows {
        assert_eq!(row["model"], "splat-model");
        assert_eq!(row["upstream_model"], "idol");
        assert_eq!(row["path"], "/v1/3d/generations");
        assert_eq!(row["status"], 200);
        assert_eq!(row["completion_tokens"], 614_700);
        assert_eq!(row["total_tokens"], 614_700);
    }
}

// ---- private models, per-kind base URLs, forced flex --------------------

/// A private model is invisible to a key whose allowlist is absent, and a
/// direct call is indistinguishable from an unknown model. Naming it in the
/// allowlist is what grants access.
#[tokio::test]
async fn private_models_require_an_explicit_allowlist_and_stay_hidden() {
    let mock = echo_backend("private").await;
    let config = format!(
        "{}[[models]]\nname = \"public-model\"\n[[models.targets]]\nbackend = \"b1\"\n\
         [[models]]\nname = \"secret-model\"\nprivate = true\n[[models.targets]]\nbackend = \"b1\"\n",
        backend_toml("b1", &mock.uri(), "k")
    );
    let router = TestRouter::start(&config).await;
    let (open_token, _) = router.create_token().await;

    // The admin API round-trips the flag the UI edits.
    let (status, models) = router
        .admin(reqwest::Method::GET, "/admin/models", None)
        .await;
    assert_eq!(status, 200);
    let secret = models
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "secret-model")
        .expect("secret-model is configured");
    assert_eq!(secret["private"], true);

    // An unrestricted key sees only the public route.
    let list: serde_json::Value = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(&open_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["public-model"], "{list}");

    // The private route does not exist as far as this key is concerned.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&open_token)
        .body(r#"{"model":"secret-model","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        404,
        "a private model must not confirm itself"
    );

    // The public route still works.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&open_token)
        .body(r#"{"model":"public-model","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // An allowlist entry grants the private route, listing included.
    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({
                "name": "vip",
                "allowed_models": ["secret-model"],
            })),
        )
        .await;
    assert_eq!(status, 201, "{created}");
    let vip = created["token"].as_str().unwrap();

    let list: serde_json::Value = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(vip)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["data"][0]["id"], "secret-model", "{list}");

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(vip)
        .body(r#"{"model":"secret-model","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

/// The Anthropic override is used for `/v1/messages` only; every OpenAI
/// endpoint keeps the primary base URL.
#[tokio::test]
async fn anthropic_base_url_serves_messages_from_its_own_endpoint() {
    let openai = MockServer::start().await;
    let anthropic = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "openai"})))
        .mount(&openai)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(serde_json::json!({"ok": "anthropic"})),
        )
        .mount(&anthropic)
        .await;

    let config = format!(
        "[[backends]]\nname = \"dual\"\nkind = [\"openai\", \"anthropic\"]\n\
         base_url = {:?}\nanthropic_base_url = {:?}\napi_key = \"k\"\n\
         [[models]]\nname = \"chat-model\"\n[[models.targets]]\nbackend = \"dual\"\n\
         [[models]]\nname = \"claude-model\"\n[[models.targets]]\nbackend = \"dual\"\n",
        openai.uri(),
        anthropic.uri()
    );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .body(r#"{"model":"chat-model","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(openai.received_requests().await.unwrap().len(), 1);
    assert_eq!(anthropic.received_requests().await.unwrap().len(), 0);

    let resp = router
        .client
        .post(router.url("/v1/messages"))
        .header("x-api-key", &token)
        .body(r#"{"model":"claude-model","max_tokens":10,"messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(anthropic.received_requests().await.unwrap().len(), 1);
    assert_eq!(openai.received_requests().await.unwrap().len(), 1);

    // The admin API round-trips the field the UI edits.
    let (status, backends) = router
        .admin(reqwest::Method::GET, "/admin/backends", None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(backends[0]["anthropic_base_url"], anthropic.uri());
}

/// A key configured for flex on a model overrides both the header and the
/// body field, and the effective tier is what the log records. A key
/// without the setting keeps the client's own tier.
#[tokio::test]
async fn a_key_can_force_flex_on_selected_models() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3}
        })))
        .mount(&mock)
        .await;

    let router = TestRouter::start(
        &(backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n"),
    )
    .await;

    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "flex", "flex_models": ["gpt-test"]})),
        )
        .await;
    assert_eq!(status, 201, "{created}");
    let forced = created["token"].as_str().unwrap();

    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(forced)
        .header("x-service-tier", "priority")
        .body(r#"{"model":"gpt-test","service_tier":"priority","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let received = mock.received_requests().await.unwrap();
    assert_eq!(received[0].headers.get("x-service-tier").unwrap(), "flex");
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["service_tier"], "flex", "the body field is forced too");

    router.wait_for_logs(1).await;
    let (_, page) = router
        .admin(reqwest::Method::GET, "/admin/logs", None)
        .await;
    assert_eq!(page["items"][0]["service_tier"], "flex");

    // A key without the setting is still the client's own tier.
    let (plain, _) = router.create_token().await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(plain)
        .header("x-service-tier", "priority")
        .body(r#"{"model":"gpt-test","service_tier":"priority","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let received = mock.received_requests().await.unwrap();
    assert_eq!(
        received[1].headers.get("x-service-tier").unwrap(),
        "priority"
    );
    let body: serde_json::Value = serde_json::from_slice(&received[1].body).unwrap();
    assert_eq!(body["service_tier"], "priority");
}

#[tokio::test]
async fn child_key_lifecycle_and_permissions() {
    let mock = MockServer::start().await;
    let cfg = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"public-a\"\n[[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"public-b\"\n[[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"secret-m\"\naliases = [\"secret-alias\"]\nprivate = true\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&cfg).await;

    // A regular key without can_create_children gets 403 on POST /v1/keys.
    let (plain_tok, _) = router.create_token().await;
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&plain_tok)
        .json(&serde_json::json!({"name": "nope"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);

    // Create a parent key restricted to ["public-a"] with can_create_children = true.
    let (status, parent_a) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({
                "name": "parent-a",
                "allowed_models": ["public-a"],
                "can_create_children": true,
            })),
        )
        .await;
    assert_eq!(status, 201, "{parent_a}");
    let parent_a_id = parent_a["id"].as_str().unwrap().to_string();
    let parent_a_tok = parent_a["token"].as_str().unwrap().to_string();

    // Omitting allowed_models inherits parent's ["public-a"].
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_a_tok)
        .json(&serde_json::json!({"name": "child-1", "credit_limit": 5.0}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let child_1: serde_json::Value = resp.json().await.unwrap();
    let child_1_id = child_1["id"].as_str().unwrap().to_string();
    let child_1_tok = child_1["token"].as_str().unwrap().to_string();
    assert_eq!(child_1["parent_id"], parent_a_id);
    assert_eq!(child_1["can_create_children"], false);
    assert_eq!(child_1["allowed_models"], serde_json::json!(["public-a"]));

    // Requesting a public model outside parent's allowlist -> 403.
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_a_tok)
        .json(&serde_json::json!({"name": "bad", "allowed_models": ["public-b"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);

    // Requesting a private model parent cannot access -> 400 (no existence leak).
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_a_tok)
        .json(&serde_json::json!({"name": "bad-priv", "allowed_models": ["secret-m"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let err_body = resp.text().await.unwrap();
    assert!(err_body.contains("not a configured model"), "{err_body}");

    // Requesting a private model's ALIAS must also return 400 "not a configured model"
    // and never leak the canonical private model name.
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_a_tok)
        .json(&serde_json::json!({"name": "bad-priv-alias", "allowed_models": ["secret-alias"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let err_body = resp.text().await.unwrap();
    assert!(err_body.contains("not a configured model"), "{err_body}");
    assert!(!err_body.contains("secret-m"), "{err_body}");

    // GET /v1/keys lists only parent-a's children.
    let listed: serde_json::Value = router
        .client
        .get(router.url("/v1/keys"))
        .bearer_auth(&parent_a_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(listed.as_array().unwrap().len(), 1);
    assert_eq!(listed[0]["id"], child_1_id);

    // Clearing allowed_models with null on PATCH resets to parent's ["public-a"], not null.
    let resp = router
        .client
        .patch(router.url(&format!("/v1/keys/{child_1_id}")))
        .bearer_auth(&parent_a_tok)
        .json(&serde_json::json!({"allowed_models": null}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let patched: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(patched["allowed_models"], serde_json::json!(["public-a"]));

    // Child key cannot create grandchildren -> 403.
    let resp = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&child_1_tok)
        .json(&serde_json::json!({"name": "grandchild"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);

    // Admin cannot grant can_create_children to a child key -> 400.
    let (status, _) = router
        .admin(
            reqwest::Method::PATCH,
            &format!("/admin/tokens/{child_1_id}"),
            Some(serde_json::json!({"can_create_children": true})),
        )
        .await;
    assert_eq!(status, 400);

    // Another parent key cannot see, patch, or delete parent-a's child (404).
    let (_, parent_b) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "parent-b", "can_create_children": true})),
        )
        .await;
    let parent_b_tok = parent_b["token"].as_str().unwrap().to_string();
    assert_eq!(
        router
            .client
            .get(router.url(&format!("/v1/keys/{child_1_id}")))
            .bearer_auth(&parent_b_tok)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    assert_eq!(
        router
            .client
            .delete(router.url(&format!("/v1/keys/{child_1_id}")))
            .bearer_auth(&parent_b_tok)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    // Revoking can_create_children on parent-a blocks POST /v1/keys (403)
    // while GET/PATCH/DELETE on existing child still succeed.
    let (status, _) = router
        .admin(
            reqwest::Method::PATCH,
            &format!("/admin/tokens/{parent_a_id}"),
            Some(serde_json::json!({"can_create_children": false})),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        router
            .client
            .post(router.url("/v1/keys"))
            .bearer_auth(&parent_a_tok)
            .json(&serde_json::json!({"name": "after-revoke"}))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        router
            .client
            .get(router.url(&format!("/v1/keys/{child_1_id}")))
            .bearer_auth(&parent_a_tok)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        router
            .client
            .delete(router.url(&format!("/v1/keys/{child_1_id}")))
            .bearer_auth(&parent_a_tok)
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
}

#[tokio::test]
async fn child_request_enforces_parent_state_and_rolls_up_usage() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "cmpl-1",
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000}
        })))
        .mount(&mock)
        .await;

    let cfg = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"m1\"\n[models.pricing]\ninput_per_mtok = 1.0\noutput_per_mtok = 2.0\n[[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"m2\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&cfg).await;

    // Parent with $1.00 credit limit and can_create_children = true.
    let (_, parent) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({
                "name": "shiso-staging",
                "credit_limit": 1.0,
                "credit_limit_reset": "daily",
                "can_create_children": true,
            })),
        )
        .await;
    let parent_id = parent["id"].as_str().unwrap().to_string();
    let parent_tok = parent["token"].as_str().unwrap().to_string();

    let child: serde_json::Value = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_tok)
        .json(&serde_json::json!({"name": "agent-1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let child_id = child["id"].as_str().unwrap().to_string();
    let child_tok = child["token"].as_str().unwrap().to_string();

    // Child makes one $1.00 request.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&child_tok)
        .body(r#"{"model":"m1","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let _ = resp.bytes().await.unwrap();
    router.wait_for_logs(1).await;

    // Admin list shows parent direct = 0, children_usage = 1.0, children_count = 1.
    let (_, tokens) = router
        .admin(reqwest::Method::GET, "/admin/tokens", None)
        .await;
    let p_row = tokens
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == parent_id)
        .unwrap();
    assert_eq!(p_row["children_count"], 1);
    assert!((p_row["usage"]["window_cost"].as_f64().unwrap() - 0.0).abs() < 1e-9);
    assert!((p_row["children_usage"]["window_cost"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    // Global usage counts the request once (no double counting).
    let (_, global_usage) = router
        .admin(reqwest::Method::GET, "/admin/usage?group_by=model", None)
        .await;
    assert_eq!(global_usage[0]["requests"], 1);
    assert!((global_usage[0]["cost"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    // Admin include_children=true includes child usage once; get_token exposes children + children_usage.
    let (_, inc_usage) = router
        .admin(
            reqwest::Method::GET,
            &format!("/admin/usage?group_by=model&token_id={parent_id}&include_children=true"),
            None,
        )
        .await;
    assert_eq!(inc_usage[0]["requests"], 1);
    assert!((inc_usage[0]["cost"].as_f64().unwrap() - 1.0).abs() < 1e-9);
    let (_, detail) = router
        .admin(
            reqwest::Method::GET,
            &format!("/admin/tokens/{parent_id}"),
            None,
        )
        .await;
    assert_eq!(detail["children"].as_array().unwrap().len(), 1);
    assert!(
        (detail["children_usage"]["all_time"]["cost"]
            .as_f64()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-9
    );

    // Parent is now at its $1.00 limit via child spend -> both child and direct parent calls get 429.
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&child_tok)
        .body(r#"{"model":"m1","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&parent_tok)
        .body(r#"{"model":"m1","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 429);

    // Raise parent limit to $10; verify parent disable blocks child with 403.
    router
        .admin(
            reqwest::Method::PATCH,
            &format!("/admin/tokens/{parent_id}"),
            Some(serde_json::json!({"credit_limit": 10.0, "disabled": true})),
        )
        .await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&child_tok)
        .body(r#"{"model":"m1","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);

    // Re-enable parent and restrict parent to ["m2"] -> child cannot call m1 or see m1 in /v1/models.
    router
        .admin(
            reqwest::Method::PATCH,
            &format!("/admin/tokens/{parent_id}"),
            Some(serde_json::json!({"disabled": false, "allowed_models": ["m2"]})),
        )
        .await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&child_tok)
        .body(r#"{"model":"m1","messages":[]}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);

    let models: serde_json::Value = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(&child_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<_> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["m2"]);

    // Delete child key -> parent can still query the deleted child's usage via /v1/keys/usage
    // and parent's children_usage still reflects the $1.00 spend.
    assert_eq!(
        router
            .client
            .delete(router.url(&format!("/v1/keys/{child_id}")))
            .bearer_auth(&parent_tok)
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    let usage: serde_json::Value = router
        .client
        .get(router.url(&format!(
            "/v1/keys/usage?group_by=model&token_id={child_id}"
        )))
        .bearer_auth(&parent_tok)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(usage.as_array().unwrap().len(), 1);
    assert_eq!(usage[0]["bucket"], "m1");
    assert!((usage[0]["cost"].as_f64().unwrap() - 1.0).abs() < 1e-9);

    // Re-warm from SQLite (simulating restart) -> parent still sees $1.00 children spend.
    let db = Db::open(&router.sqlite_path).unwrap();
    let raw = format!(
        "listen = \"127.0.0.1:0\"\nsqlite_path = {:?}\nadmin_token = \"test-admin-token\"\n",
        router.sqlite_path.to_str().unwrap(),
    );
    let cfg_parsed: Config = toml::from_str(&raw).unwrap();
    let (sink, _writer) = shiso_router::logging::start_writer(db.clone());
    let restarted = AppState::from_config(&cfg_parsed, db, sink).unwrap();
    let p_rec = restarted.token_cache.get_by_id(&parent_id).unwrap();
    let csnap = restarted
        .usage_tracker
        .children_snapshot(&p_rec, time::OffsetDateTime::now_utc());
    assert!((csnap.cost - 1.0).abs() < 1e-9);
}

#[tokio::test]
async fn admin_delete_parent_cascades_to_children() {
    let mock = MockServer::start().await;
    let cfg = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"m1\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&cfg).await;

    let (_, parent) = router
        .admin(
            reqwest::Method::POST,
            "/admin/tokens",
            Some(serde_json::json!({"name": "parent", "can_create_children": true})),
        )
        .await;
    let parent_id = parent["id"].as_str().unwrap().to_string();
    let parent_tok = parent["token"].as_str().unwrap().to_string();

    let c1: serde_json::Value = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_tok)
        .json(&serde_json::json!({"name": "c1"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let c2: serde_json::Value = router
        .client
        .post(router.url("/v1/keys"))
        .bearer_auth(&parent_tok)
        .json(&serde_json::json!({"name": "c2"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let (status, _) = router
        .admin(
            reqwest::Method::DELETE,
            &format!("/admin/tokens/{parent_id}"),
            None,
        )
        .await;
    assert_eq!(status, 204);

    for tok in [c1["token"].as_str().unwrap(), c2["token"].as_str().unwrap()] {
        let resp = router
            .client
            .get(router.url("/v1/models"))
            .bearer_auth(tok)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 401);
    }

    let (_, tokens) = router
        .admin(reqwest::Method::GET, "/admin/tokens", None)
        .await;
    assert!(tokens.as_array().unwrap().is_empty());
}

#[tokio::test]
async fn client_keys_models_returns_allowed_models_with_aliases_and_pricing() {
    let mock = MockServer::start().await;
    let cfg = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"m1\"\naliases = [\"m1-fast\"]\n[models.pricing]\ninput_per_mtok = 1.5\noutput_per_mtok = 3.0\ncached_input_per_mtok = 0.25\n[[models.targets]]\nbackend = \"b1\"\n"
        + "[[models]]\nname = \"secret\"\nprivate = true\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&cfg).await;

    let (tok, _) = router.create_token().await;
    let resp = router
        .client
        .get(router.url("/v1/keys/models"))
        .bearer_auth(&tok)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let models: serde_json::Value = resp.json().await.unwrap();
    let arr = models.as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["name"], "m1");
    assert_eq!(arr[0]["aliases"], serde_json::json!(["m1-fast"]));
    assert_eq!(arr[0]["pricing"]["input_per_mtok"], 1.5);
    assert_eq!(arr[0]["pricing"]["output_per_mtok"], 3.0);
    assert_eq!(arr[0]["pricing"]["cached_input_per_mtok"], 0.25);
    assert!(arr[0].get("targets").is_none());
}

/// An image model priced per picture alone round-trips through the admin
/// API, and its image prices come back as written.
#[tokio::test]
async fn a_per_image_price_round_trips_through_the_admin_api() {
    let a = echo_backend("from-a").await;
    let router = TestRouter::start(&backend_toml("b1", &a.uri(), "k")).await;
    let (status, body) = router
        .admin(
            reqwest::Method::POST,
            "/admin/models",
            Some(serde_json::json!({
                "name": "qwen/qwen-image-2.1-turbo",
                "pricing": {"per_image": 0.0184},
                "targets": [{"backend": "b1"}]
            })),
        )
        .await;
    assert!(status == 200 || status == 201, "{status}: {body}");
    let (status, model) = router
        .admin(
            reqwest::Method::GET,
            "/admin/models/qwen%2Fqwen-image-2.1-turbo",
            None,
        )
        .await;
    assert_eq!(status, 200, "{model}");
    assert_eq!(model["pricing"]["per_image"], 0.0184, "{model}");
    assert_eq!(model["pricing"]["input_per_mtok"], 0.0, "{model}");

    let (status, _) = router
        .admin(
            reqwest::Method::POST,
            "/admin/models",
            Some(serde_json::json!({
                "name": "half-priced",
                "pricing": {"input_per_mtok": 5.0},
                "targets": [{"backend": "b1"}]
            })),
        )
        .await;
    // Refused as the body's shape, the way a missing rate always was.
    assert_eq!(status, 422, "a token price needs both rates");
}

#[tokio::test]
async fn admin_model_metadata_and_target_url_round_trip() {
    let mock = MockServer::start().await;
    let router = TestRouter::start(&backend_toml("fal", &mock.uri(), "fal-key")).await;

    let (status, created) = router
        .admin(
            reqwest::Method::POST,
            "/admin/models",
            Some(serde_json::json!({
                "name": "flux-dev",
                "model_type": "image-generation",
                "tags": [" fal ", "fast"],
                "targets": [{
                    "backend": "fal",
                    "url": format!("{}/fal-ai/flux/dev", mock.uri()),
                }]
            })),
        )
        .await;
    assert_eq!(status, 201, "{created}");
    assert_eq!(created["model_type"], "image-generation");
    assert_eq!(created["tags"], serde_json::json!(["fal", "fast"]));
    assert_eq!(
        created["targets"][0]["url"],
        format!("{}/fal-ai/flux/dev", mock.uri())
    );

    // PUT replaces metadata and trims blank target URL to null.
    let (status, updated) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/flux-dev",
            Some(serde_json::json!({
                "model_type": "3d-generation",
                "tags": ["3d"],
                "targets": [{
                    "backend": "fal",
                    "url": "   ",
                }]
            })),
        )
        .await;
    assert_eq!(status, 200, "{updated}");
    assert_eq!(updated["model_type"], "3d-generation");
    assert_eq!(updated["tags"], serde_json::json!(["3d"]));
    assert!(updated["targets"][0]["url"].is_null());

    // Invalid URL and duplicate tags are rejected with 400.
    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/flux-dev",
            Some(serde_json::json!({
                "tags": ["dup", "dup"],
                "targets": [{"backend": "fal"}]
            })),
        )
        .await;
    assert_eq!(status, 400);

    let (status, _) = router
        .admin(
            reqwest::Method::PUT,
            "/admin/models/flux-dev",
            Some(serde_json::json!({
                "targets": [{"backend": "fal", "url": "not-a-url"}]
            })),
        )
        .await;
    assert_eq!(status, 400);

    // Client GET /v1/models stays strictly standard OpenAI shape (admin-only metadata).
    let (tok, _) = router.create_token().await;
    let resp = router
        .client
        .get(router.url("/v1/models"))
        .bearer_auth(&tok)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let list: serde_json::Value = resp.json().await.unwrap();
    let item = &list["data"][0];
    assert_eq!(item["id"], "flux-dev");
    assert!(item.get("tags").is_none());
    assert!(item.get("model_type").is_none());
}

#[tokio::test]
async fn target_url_override_posts_directly_to_verbatim_url() {
    let base_mock = MockServer::start().await;
    let override_mock = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/fal-ai/flux/dev"))
        .and(header("authorization", "Bearer fal-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "created": 1,
            "data": [{"url": "https://cdn.example/out.png"}]
        })))
        .expect(1)
        .mount(&override_mock)
        .await;

    // Backend base_url points at base_mock; target.url points directly at
    // override_mock's model-specific path (never appending /v1/images/generations).
    let cfg = format!(
        r#"
[[backends]]
name = "fal"
kind = "openai"
base_url = "{}"
api_key = "fal-secret"

[[models]]
name = "flux-dev"
model_type = "image-generation"
tags = ["fal"]
[[models.targets]]
backend = "fal"
url = "{}/fal-ai/flux/dev"
"#,
        base_mock.uri(),
        override_mock.uri()
    );
    let router = TestRouter::start(&cfg).await;
    let (tok, _) = router.create_token().await;

    let resp = router
        .client
        .post(router.url("/v1/images/generations"))
        .bearer_auth(&tok)
        .json(&serde_json::json!({
            "model": "flux-dev",
            "prompt": "a tiny shiso leaf"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["data"][0]["url"], "https://cdn.example/out.png");

    // Verify base_mock was never touched.
    assert!(
        base_mock.received_requests().await.unwrap().is_empty(),
        "override URL must bypass backend base_url"
    );
}

/// A router with one fal target: generate at `/gen`, edit at `/edit` (when
/// `with_edit`) on the mock, authenticated with fal's `Key` scheme.
async fn fal_router(mock: &MockServer, with_edit: bool) -> (TestRouter, String) {
    let edit = if with_edit {
        format!("edit_url = \"{}/edit\"\n", mock.uri())
    } else {
        String::new()
    };
    let config = backend_toml("fal", &mock.uri(), "fk")
        + &format!(
            "[[models]]\nname = \"fal-image\"\n\
             [[models.targets]]\nbackend = \"fal\"\nimage_api = \"fal\"\n\
             url = \"{}/gen\"\npricing = {{ per_image = 0.5 }}\n{edit}",
            mock.uri()
        );
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;
    (router, token)
}

async fn post_json(router: &TestRouter, token: &str, p: &str, body: &str) -> reqwest::Response {
    router
        .client
        .post(router.url(p))
        .bearer_auth(token)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap()
}

/// OpenAI generations to a fal target: `Key` auth, `sync_mode` for base64,
/// and the data URI unwrapped into `b64_json`.
#[tokio::test]
async fn fal_generate_b64() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/gen"))
        .and(header("authorization", "Key fk"))
        .and(body_json_string(r#"{"prompt":"a fox","sync_mode":true}"#))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(
                br#"{"images":[{"url":"data:image/png;base64,QUJD","content_type":"image/png"}]}"#
                    .to_vec(),
                "application/json",
            ),
        )
        .mount(&mock)
        .await;
    let (router, token) = fal_router(&mock, true).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"fal-image","prompt":"a fox"}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(v["data"], serde_json::json!([{"b64_json":"QUJD"}]));
    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["status"], 200);
}

/// OpenRouter `/v1/images` with input references is an edit.
#[tokio::test]
async fn fal_edit_via_openrouter_path() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/edit"))
        .and(body_json_string(
            r#"{"prompt":"p","image_urls":["https://x/a.png"],"sync_mode":true}"#,
        ))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            br#"{"images":[{"url":"data:image/png;base64,AA"}]}"#.to_vec(),
            "application/json",
        ))
        .mount(&mock)
        .await;
    let (router, token) = fal_router(&mock, true).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"fal-image","prompt":"p","input_references":[{"type":"image_url","image_url":{"url":"https://x/a.png"}}]}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
}

/// `response_format: "url"` returns fal's URLs.
#[tokio::test]
async fn fal_url_mode() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/edit"))
        .and(body_json_string(
            r#"{"prompt":"p","image_urls":["https://x/a.png"]}"#,
        ))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            br#"{"images":[{"url":"https://fal.media/o.png"}]}"#.to_vec(),
            "application/json",
        ))
        .mount(&mock)
        .await;
    let (router, token) = fal_router(&mock, true).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/edits",
        r#"{"model":"fal-image","prompt":"p","response_format":"url","images":[{"image_url":"https://x/a.png"}]}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        v["data"],
        serde_json::json!([{"url":"https://fal.media/o.png"}])
    );
}

/// An edit on a fal target with no edit endpoint is refused, not sent to
/// the generate endpoint.
#[tokio::test]
async fn fal_edit_without_edit_url_is_400() {
    let mock = MockServer::start().await;
    let (router, token) = fal_router(&mock, false).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/edits",
        r#"{"model":"fal-image","prompt":"p","images":[{"image_url":"https://x/a.png"}]}"#,
    )
    .await;
    assert_eq!(resp.status(), 400);
    assert!(mock.received_requests().await.unwrap().is_empty());
}

/// Multipart edits are refused on fal targets.
#[tokio::test]
async fn fal_multipart_is_400() {
    let mock = MockServer::start().await;
    let (router, token) = fal_router(&mock, true).await;
    let body = "--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfal-image\r\n\
                --XX\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--XX--\r\n";
    let resp = router
        .client
        .post(router.url("/v1/images/edits"))
        .bearer_auth(&token)
        .header("content-type", "multipart/form-data; boundary=XX")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert!(mock.received_requests().await.unwrap().is_empty());
}

/// fal's own errors reach the client unchanged.
#[tokio::test]
async fn fal_error_is_relayed() {
    let mock = MockServer::start().await;
    let err = br#"{"detail":[{"msg":"bad prompt"}]}"#.to_vec();
    Mock::given(method("POST"))
        .and(path("/gen"))
        .respond_with(ResponseTemplate::new(422).set_body_raw(err.clone(), "application/json"))
        .mount(&mock)
        .await;
    let (router, token) = fal_router(&mock, true).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"fal-image","prompt":"p"}"#,
    )
    .await;
    assert_eq!(resp.status(), 422);
    assert_eq!(resp.bytes().await.unwrap().to_vec(), err);
}

/// fal answered 200 but ignored sync_mode: the client gets 502, and the
/// pictures fal produced (and billed) are still counted on the log row.
#[tokio::test]
async fn fal_unconvertible_success_is_502_and_counted() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/gen"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            br#"{"images":[{"url":"https://fal.media/a.png"}]}"#.to_vec(),
            "application/json",
        ))
        .mount(&mock)
        .await;
    let (router, token) = fal_router(&mock, true).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"fal-image","prompt":"p"}"#,
    )
    .await;
    assert_eq!(resp.status(), 502);
    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["image_count"], 1, "{}", rows[0]);
    assert_eq!(rows[0]["cost"], 0.5, "{}", rows[0]);
    assert_eq!(rows[0]["backend"], "fal");
}

/// Answers a Runware task POST with `rows`, each stamped with the
/// request's own `taskUUID` (which the router generates per request), so a
/// mock can answer without knowing it in advance.
struct RunwareEcho {
    status: u16,
    rows: serde_json::Value,
}

impl wiremock::Respond for RunwareEcho {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let sent: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
        let task = sent[0]["taskUUID"].clone();
        let rows: Vec<serde_json::Value> = self
            .rows
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut r = r.clone();
                r["taskUUID"] = task.clone();
                r
            })
            .collect();
        ResponseTemplate::new(self.status).set_body_json(serde_json::json!({ "data": rows }))
    }
}

/// A router with one backend at `<mock>/v1` whose target speaks Runware,
/// serving `rw-image` as the Runware model `openai:gpt-image@2.6-sunburst`.
/// (A config file seeds only generic backends; the `runware` provider type
/// is covered through the admin API below.)
async fn runware_router(mock: &MockServer) -> (TestRouter, String) {
    let config = backend_toml("rw", &format!("{}/v1", mock.uri()), "rk")
        + "[[models]]\nname = \"rw-image\"\n\
           [[models.targets]]\nbackend = \"rw\"\nimage_api = \"runware\"\n\
           model = \"openai:gpt-image@2.6-sunburst\"\npricing = { per_image = 0.25 }\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;
    (router, token)
}

/// The one task the router sent to the mock, without its random UUID.
async fn sent_runware_task(mock: &MockServer) -> serde_json::Value {
    let reqs = mock.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let mut task = body[0].clone();
    let uuid = task.as_object_mut().unwrap().remove("taskUUID").unwrap();
    uuid::Uuid::parse_str(uuid.as_str().unwrap()).expect("taskUUID must be a UUID");
    task
}

/// OpenAI generations to a Runware target: bearer auth on the base URL, one
/// `imageInference` task, base64 rows relayed as `b64_json`, billed per
/// picture.
#[tokio::test]
async fn runware_generate_b64() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .and(header("authorization", "Bearer rk"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([
                {"taskType":"imageInference","imageUUID":"a","imageBase64Data":"QUJD"},
                {"taskType":"imageInference","imageUUID":"b","imageBase64Data":"REVG"}
            ]),
        })
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"rw-image","prompt":"a fox","n":2,"size":"1536x1024","quality":"high"}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        v["data"],
        serde_json::json!([{"b64_json":"QUJD"},{"b64_json":"REVG"}])
    );
    assert_eq!(
        sent_runware_task(&mock).await,
        serde_json::json!({
            "taskType": "imageInference",
            "model": "openai:gpt-image@2.6-sunburst",
            "outputType": "base64Data",
            "outputFormat": "PNG",
            "positivePrompt": "a fox",
            "numberResults": 2,
            "width": 1536,
            "height": 1024,
            "settings": {"quality": "high"},
        })
    );
    let rows = router.wait_for_logs(1).await;
    assert_eq!(rows[0]["status"], 200);
    assert_eq!(rows[0]["image_count"], 2, "{}", rows[0]);
    assert_eq!(rows[0]["cost"], 0.5, "{}", rows[0]);
}

/// OpenRouter `/v1/images` with references and a mask is a Runware edit;
/// `response_format: "url"` returns Runware's URLs.
#[tokio::test]
async fn runware_openrouter_edit_with_mask_in_url_mode() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"imageUUID":"a","imageURL":"https://im.runware.ai/a.png"}]),
        })
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"rw-image","prompt":"p","response_format":"url",
            "input_references":[{"type":"image_url","image_url":{"url":"https://x/a.png"}}],
            "mask":{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        v["data"],
        serde_json::json!([{"url":"https://im.runware.ai/a.png"}])
    );
    let task = sent_runware_task(&mock).await;
    assert_eq!(task["outputType"], "URL");
    assert_eq!(
        task["inputs"],
        serde_json::json!({"referenceImages":["https://x/a.png"],
                           "maskImage":"data:image/png;base64,AA"})
    );
}

/// OpenAI edits with markup reach Runware as `inputs.markupImage`.
#[tokio::test]
async fn runware_openai_edit_with_markup() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"imageUUID":"a","imageBase64Data":"AA"}]),
        })
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/edits",
        r#"{"model":"rw-image","prompt":"p","images":[{"image_url":"https://x/a.png"}],
            "markup":{"image_url":"https://x/k.png"}}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        sent_runware_task(&mock).await["inputs"],
        serde_json::json!({"referenceImages":["https://x/a.png"],"markupImage":"https://x/k.png"})
    );
}

/// A task still running past Runware's synchronous window comes back as
/// `processing`; the router polls `getResponse` until it finishes.
#[tokio::test]
async fn runware_polls_a_processing_task() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .and(wiremock::matchers::body_string_contains("getResponse"))
        .and(header("authorization", "Bearer rk"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"status":"success","imageUUID":"a","imageBase64Data":"QUJD"}]),
        })
        .with_priority(1)
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"status":"processing"}]),
        })
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"rw-image","prompt":"slow"}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(v["data"], serde_json::json!([{"b64_json":"QUJD"}]));
    let reqs = mock.received_requests().await.unwrap();
    assert_eq!(reqs.len(), 2);
    let first: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let poll: serde_json::Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(
        poll,
        serde_json::json!([{"taskType":"getResponse","taskUUID":first[0]["taskUUID"]}])
    );
}

/// Runware's own request errors reach the client unchanged.
#[tokio::test]
async fn runware_error_is_relayed() {
    let mock = MockServer::start().await;
    let err = br#"{"errors":[{"code":"unsupportedParameter","message":"no","parameter":"seed"}]}"#
        .to_vec();
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(ResponseTemplate::new(400).set_body_raw(err.clone(), "application/json"))
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"rw-image","prompt":"p","seed":1}"#,
    )
    .await;
    assert_eq!(resp.status(), 400);
    assert_eq!(resp.bytes().await.unwrap().to_vec(), err);
}

/// Requests the conversion refuses never reach Runware: multipart, a mask
/// with no image, and a mask with markup.
#[tokio::test]
async fn runware_refusals_do_not_reach_upstream() {
    let mock = MockServer::start().await;
    let (router, token) = runware_router(&mock).await;
    for body in [
        r#"{"model":"rw-image","prompt":"p","mask":{"image_url":"https://x/m.png"}}"#,
        r#"{"model":"rw-image","prompt":"p","images":[{"image_url":"a"}],
            "mask":{"image_url":"m"},"markup":{"image_url":"k"}}"#,
    ] {
        let path = if body.contains("images") {
            "/v1/images/edits"
        } else {
            "/v1/images/generations"
        };
        let resp = post_json(&router, &token, path, body).await;
        assert_eq!(resp.status(), 400, "{body}");
    }
    let form = "--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nrw-image\r\n\
                --XX\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--XX--\r\n";
    let resp = router
        .client
        .post(router.url("/v1/images/edits"))
        .bearer_auth(&token)
        .header("content-type", "multipart/form-data; boundary=XX")
        .body(form)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert!(mock.received_requests().await.unwrap().is_empty());
}

/// A task Runware failed inside a 200 is the client's error when Runware
/// refused the content, and the pictures it did finish are still billed.
#[tokio::test]
async fn runware_task_error_in_a_success_body() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"status":"error","code":"rejectedContent","message":"flagged"}]),
        })
        .mount(&mock)
        .await;
    let (router, token) = runware_router(&mock).await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images/generations",
        r#"{"model":"rw-image","prompt":"p"}"#,
    )
    .await;
    assert_eq!(resp.status(), 400);
    let text = resp.text().await.unwrap();
    assert!(text.contains("flagged"), "{text}");
}

/// A backend created with `provider_type = "runware"` converts without the
/// target naming an image API, and POSTs to the base URL itself.
#[tokio::test]
async fn runware_provider_target_auto_converts() {
    let mock = MockServer::start().await;
    let router = TestRouter::start("").await;
    let resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "runware",
            "provider_type": "runware",
            "base_url": format!("{}/v1", mock.uri()),
            "api_key": "rw-secret"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);
    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "nano-banana-3",
            "model_type": "image-generation",
            "targets": [{"backend": "runware", "model": "google:gemini-nano-banana@3"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201, "{}", resp.text().await.unwrap());
    Mock::given(method("POST"))
        .and(path("/v1"))
        .and(header("authorization", "Bearer rw-secret"))
        .respond_with(RunwareEcho {
            status: 200,
            rows: serde_json::json!([{"imageUUID":"a","imageBase64Data":"QUJD"}]),
        })
        .mount(&mock)
        .await;
    let (token, _) = router.create_token().await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"nano-banana-3","prompt":"p","aspect_ratio":"16:9"}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    let task = sent_runware_task(&mock).await;
    assert_eq!(task["model"], "google:gemini-nano-banana@3");
    assert_eq!(
        (task["width"].clone(), task["height"].clone()),
        (1360.into(), 768.into())
    );
}

/// The OpenRouter → OpenAI conversion carries a mask to OpenAI's edit in
/// its bare `{image_url}` shape.
#[tokio::test]
async fn openrouter_mask_reaches_openai_edits() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/images/edits"))
        .and(wiremock::matchers::body_json(serde_json::json!({
            "model": "gpt-image-2",
            "prompt": "p",
            "images": [{"image_url": "https://x/a.png"}],
            "mask": {"image_url": "https://x/m.png"},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "created": 1, "data": [{"b64_json": "AA"}]
        })))
        .mount(&mock)
        .await;
    let config = backend_toml("oa", &mock.uri(), "ok")
        + "[[models]]\nname = \"img\"\n[[models.targets]]\nbackend = \"oa\"\n\
           model = \"gpt-image-2\"\nimage_api = \"openai\"\n";
    let router = TestRouter::start(&config).await;
    let (token, _) = router.create_token().await;
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"img","prompt":"p",
            "input_references":[{"type":"image_url","image_url":{"url":"https://x/a.png"}}],
            "mask":{"type":"image_url","image_url":{"url":"https://x/m.png"}}}"#,
    )
    .await;
    assert_eq!(resp.status(), 200);
    // Markup without a reference image is refused, not silently dropped.
    let resp = post_json(
        &router,
        &token,
        "/v1/images",
        r#"{"model":"img","prompt":"p","markup":{"type":"image_url","image_url":{"url":"k"}}}"#,
    )
    .await;
    assert_eq!(resp.status(), 400);
}

fn test_state_with_backends(
    backends: Vec<shiso_router::catalog::BackendDef>,
) -> (AppState, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let sqlite_path = tmp.path().join("tokens.db");
    let raw = format!(
        "listen = \"127.0.0.1:0\"\nsqlite_path = {:?}\nadmin_token = \"test-admin\"\n",
        sqlite_path.to_str().unwrap(),
    );
    let cfg: Config = toml::from_str(&raw).unwrap();
    cfg.validate().unwrap();
    let db = Db::open(&cfg.sqlite_path).unwrap();
    for b in backends {
        shiso_router::catalog::insert_backend(&db, &b).unwrap();
    }
    let (log_sink, _log_writer) = shiso_router::logging::start_writer(db.clone());
    let state = AppState::from_config(&cfg, db, log_sink).unwrap();
    (state, tmp)
}

#[tokio::test]
async fn mistral_budget_poll_selects_meter_and_recovers() {
    use shiso_router::catalog::{BackendDef, BackendKind, SchedulingClass};
    use shiso_router::providers::runtime::poll_backend_budget;
    use shiso_router::providers::{
        BudgetStatus, MistralAuthMode, MistralConfig, ProviderConfig, ProviderType,
    };

    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .and(header("authorization", "Bearer mistral-secret"))
        .and(header("api-key", "mistral-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "api_budget": {
                "currency": "USD",
                "initial_budget": 15.0,
                "usage_percentage": 100.0,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": false
            },
            "vibe_budget": {
                "currency": "USD",
                "initial_budget": 150.0,
                "usage_percentage": 0.26,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": false
            }
        })))
        .mount(&mock)
        .await;

    let make_backend = |name: &str, auth_mode: MistralAuthMode| BackendDef {
        name: name.to_string(),
        kinds: vec![BackendKind::Openai],
        base_url: mock.uri(),
        anthropic_base_url: None,
        api_key: Some("mistral-secret".to_string()),
        api_key_env: None,
        anthropic_version: None,
        inject_usage: true,
        scheduling_class: SchedulingClass::Unrestricted,
        exclusive_group_id: None,
        max_concurrency: None,
        max_tokens_cap: None,
        tok_s_estimate: None,
        provider_type: ProviderType::Mistral,
        provider_config: ProviderConfig::Mistral(MistralConfig {
            auth_mode,
            ..Default::default()
        }),
        budget_limit_usd: None,
        budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
    };

    let (state, _tmp) = test_state_with_backends(vec![
        make_backend("mistral-api", MistralAuthMode::ApiKey),
        make_backend("mistral-vibe", MistralAuthMode::VibeLogin),
    ]);

    let routing = state.routing();
    let api_backend = routing.resolved_backend("mistral-api").unwrap();
    let vibe_backend = routing.resolved_backend("mistral-vibe").unwrap();

    let api_snap = poll_backend_budget(&state, api_backend)
        .await
        .expect("mistral-api snapshot");
    assert_eq!(api_snap.status, BudgetStatus::Exhausted);
    assert_eq!(api_snap.remaining_usd, Some(0.0));
    assert_eq!(api_snap.limit_usd, Some(15.0));
    assert_eq!(api_snap.usage_pct, Some(100.0));
    assert_eq!(api_snap.payg_enabled, Some(false));
    assert_eq!(api_snap.reset_at.as_deref(), Some("2027-01-01T00:00:00Z"));

    let vibe_snap = poll_backend_budget(&state, vibe_backend)
        .await
        .expect("mistral-vibe snapshot");
    assert_eq!(vibe_snap.status, BudgetStatus::Ok);
    let vibe_rem = vibe_snap.remaining_usd.expect("vibe remaining_usd");
    assert!(
        (vibe_rem - 149.61).abs() < 1e-6,
        "expected ~149.61, got {vibe_rem}"
    );
    assert_eq!(vibe_snap.limit_usd, Some(150.0));

    // Update mock so api_budget drops to 10.0% usage -> recovers to Ok.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .and(header("authorization", "Bearer mistral-secret"))
        .and(header("api-key", "mistral-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "api_budget": {
                "currency": "USD",
                "initial_budget": 15.0,
                "usage_percentage": 10.0,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": false
            }
        })))
        .mount(&mock)
        .await;

    let recovered = poll_backend_budget(&state, api_backend)
        .await
        .expect("recovered api snapshot");
    assert_eq!(recovered.status, BudgetStatus::Ok);
    assert!((recovered.remaining_usd.unwrap() - 13.5).abs() < 1e-6);

    // Absent/null meter -> BudgetStatus::Unknown (not Exhausted).
    let vibe_unknown = poll_backend_budget(&state, vibe_backend)
        .await
        .expect("vibe unknown snapshot");
    assert_eq!(vibe_unknown.status, BudgetStatus::Unknown);
    assert_eq!(vibe_unknown.remaining_usd, None);

    // 100% usage with payg_enabled = true remains Ok (not Exhausted).
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "api_budget": {
                "currency": "USD",
                "initial_budget": 15.0,
                "usage_percentage": 100.0,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": true
            }
        })))
        .mount(&mock)
        .await;
    let payg_ok = poll_backend_budget(&state, api_backend)
        .await
        .expect("payg api snapshot");
    assert_eq!(payg_ok.status, BudgetStatus::Ok);
    assert_eq!(payg_ok.payg_enabled, Some(true));

    // 401 marks auth_expired on mistral-api.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&mock)
        .await;
    let _ = poll_backend_budget(&state, api_backend).await;
    assert!(state.runtime.is_auth_expired("mistral-api"));

    // 403 marks auth_expired on mistral-vibe.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&mock)
        .await;
    let _ = poll_backend_budget(&state, vibe_backend).await;
    assert!(state.runtime.is_auth_expired("mistral-vibe"));
}

#[tokio::test]
async fn openrouter_budget_poll_handles_credits_403_gracefully() {
    use shiso_router::catalog::{BackendDef, BackendKind, SchedulingClass};
    use shiso_router::providers::runtime::poll_backend_budget;
    use shiso_router::providers::{BudgetStatus, OpenRouterConfig, ProviderConfig, ProviderType};

    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "limit": 10.0,
                "limit_remaining": 4.25
            }
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/credits"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&mock)
        .await;

    let (state, _tmp) = test_state_with_backends(vec![BackendDef {
        name: "openrouter-main".to_string(),
        kinds: vec![BackendKind::Openai],
        base_url: mock.uri(),
        anthropic_base_url: None,
        api_key: Some("or-secret".to_string()),
        api_key_env: None,
        anthropic_version: None,
        inject_usage: true,
        scheduling_class: SchedulingClass::Unrestricted,
        exclusive_group_id: None,
        max_concurrency: None,
        max_tokens_cap: None,
        tok_s_estimate: None,
        provider_type: ProviderType::Openrouter,
        provider_config: ProviderConfig::Openrouter(OpenRouterConfig::default()),
        budget_limit_usd: None,
        budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
    }]);

    let routing = state.routing();
    let or_backend = routing.resolved_backend("openrouter-main").unwrap();

    let snap = poll_backend_budget(&state, or_backend)
        .await
        .expect("openrouter snapshot");
    assert_eq!(snap.status, BudgetStatus::Ok);
    assert_eq!(snap.remaining_usd, Some(4.25));
    assert!(!state.runtime.is_auth_expired("openrouter-main"));

    // /credits returning 200 with total_credits == total_usage -> Exhausted.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "limit": 10.0,
                "limit_remaining": 4.25
            }
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/credits"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "total_credits": 5.0,
                "total_usage": 5.0
            }
        })))
        .mount(&mock)
        .await;

    let exhausted = poll_backend_budget(&state, or_backend)
        .await
        .expect("exhausted openrouter snapshot");
    assert_eq!(exhausted.status, BudgetStatus::Exhausted);
    assert_eq!(exhausted.remaining_usd, Some(0.0));
    assert!(!state.runtime.is_auth_expired("openrouter-main"));

    // Both /key limit_remaining null and /credits 403 -> Unknown.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "limit": null,
                "limit_remaining": null
            }
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/credits"))
        .and(header("authorization", "Bearer or-secret"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&mock)
        .await;
    let unknown = poll_backend_budget(&state, or_backend)
        .await
        .expect("unknown openrouter snapshot");
    assert_eq!(unknown.status, BudgetStatus::Unknown);
    assert_eq!(unknown.remaining_usd, None);

    // /key returning 401 -> marks auth_expired.
    mock.reset().await;
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&mock)
        .await;
    let _ = poll_backend_budget(&state, or_backend).await;
    assert!(state.runtime.is_auth_expired("openrouter-main"));
}

#[tokio::test]
async fn budget_poll_background_poller_populates_due_backends_and_skips_expired() {
    use std::time::Duration;

    use shiso_router::catalog::{BackendDef, BackendKind, SchedulingClass};
    use shiso_router::providers::runtime::spawn_budget_poller;
    use shiso_router::providers::{
        BudgetStatus, MistralAuthMode, MistralConfig, OpenRouterConfig, ProviderConfig,
        ProviderType,
    };

    let mock = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .and(header("authorization", "Bearer vibe-key"))
        .and(header("api-key", "vibe-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "vibe_budget": {
                "currency": "USD",
                "initial_budget": 100.0,
                "usage_percentage": 25.0,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": false
            }
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .and(header("authorization", "Bearer or-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {"limit": 20.0, "limit_remaining": 12.5}
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/credits"))
        .and(header("authorization", "Bearer or-key"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&mock)
        .await;

    let (state, _tmp) = test_state_with_backends(vec![
        BackendDef {
            name: "vibe-live".to_string(),
            kinds: vec![BackendKind::Openai],
            base_url: mock.uri(),
            anthropic_base_url: None,
            api_key: Some("vibe-key".to_string()),
            api_key_env: None,
            anthropic_version: None,
            inject_usage: true,
            scheduling_class: SchedulingClass::Unrestricted,
            exclusive_group_id: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type: ProviderType::Mistral,
            provider_config: ProviderConfig::Mistral(MistralConfig {
                auth_mode: MistralAuthMode::VibeLogin,
                ..Default::default()
            }),
            budget_limit_usd: None,
            budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
        },
        BackendDef {
            name: "or-expired".to_string(),
            kinds: vec![BackendKind::Openai],
            base_url: mock.uri(),
            anthropic_base_url: None,
            api_key: Some("or-key".to_string()),
            api_key_env: None,
            anthropic_version: None,
            inject_usage: true,
            scheduling_class: SchedulingClass::Unrestricted,
            exclusive_group_id: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type: ProviderType::Openrouter,
            provider_config: ProviderConfig::Openrouter(OpenRouterConfig::default()),
            budget_limit_usd: None,
            budget_reset_interval: shiso_router::catalog::ResetInterval::Monthly,
        },
    ]);

    state.runtime.mark_auth_expired("or-expired");
    let handle = spawn_budget_poller(state.clone());

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(snap) = state.runtime.budget("vibe-live") {
            assert_eq!(snap.status, BudgetStatus::Ok);
            assert!((snap.remaining_usd.unwrap() - 75.0).abs() < 1e-6);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for background poller to populate vibe-live"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Expired backend must not be polled.
    assert!(state.runtime.budget("or-expired").is_none());

    handle.abort();
}

#[tokio::test]
async fn mistral_pkce_login_round_trip_persists_key_and_clears_expiry() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use base64::Engine;
    use sha2::{Digest, Sha256};

    let mock = MockServer::start().await;
    let captured_challenge: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let challenge_for_init = Arc::clone(&captured_challenge);
    let mock_uri = mock.uri();

    Mock::given(method("POST"))
        .and(path("/vibe/sign-in"))
        .respond_with(move |req: &Request| {
            let body: serde_json::Value = req.body_json().expect("json init body");
            assert_eq!(body["code_challenge_method"], "S256");
            let challenge = body["code_challenge"]
                .as_str()
                .expect("code_challenge string")
                .to_string();
            assert!(!challenge.is_empty());
            *challenge_for_init.lock().unwrap() = Some(challenge);
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "process_id": "proc-123",
                "sign_in_url": "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-123",
                "poll_url": format!("{mock_uri}/vibe/sign-in/proc-123/poll"),
                "expires_at": "2099-01-01T00:00:00Z"
            }))
        })
        .mount(&mock)
        .await;

    let poll_calls = Arc::new(AtomicUsize::new(0));
    let poll_calls_clone = Arc::clone(&poll_calls);
    Mock::given(method("GET"))
        .and(path("/vibe/sign-in/proc-123/poll"))
        .respond_with(move |_req: &Request| {
            let n = poll_calls_clone.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "status": "pending"
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "status": "completed",
                    "exchange_token": "exch-tok-999"
                }))
            }
        })
        .mount(&mock)
        .await;

    let challenge_for_exchange = Arc::clone(&captured_challenge);
    Mock::given(method("POST"))
        .and(path("/vibe/sign-in/proc-123/exchange"))
        .respond_with(move |req: &Request| {
            let body: serde_json::Value = req.body_json().expect("json exchange body");
            assert_eq!(body["exchange_token"], "exch-tok-999");
            let verifier = body["code_verifier"]
                .as_str()
                .expect("code_verifier string");
            let expected = challenge_for_exchange
                .lock()
                .unwrap()
                .clone()
                .expect("captured challenge");
            let computed =
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier));
            assert_eq!(
                computed, expected,
                "PKCE S256 verifier must match challenge"
            );
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "api_key": "mstrl_fresh"
            }))
        })
        .mount(&mock)
        .await;

    Mock::given(method("GET"))
        .and(path("/v1/billing/budget"))
        .and(header("authorization", "Bearer mstrl_fresh"))
        .and(header("api-key", "mstrl_fresh"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "vibe_budget": {
                "currency": "USD",
                "initial_budget": 50.0,
                "usage_percentage": 10.0,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": false
            }
        })))
        .mount(&mock)
        .await;

    let router = TestRouter::start("").await;
    router
        .state
        .runtime
        .set_login_poll_interval(Duration::from_millis(50));
    router
        .state
        .runtime
        .set_mistral_sign_in_api_base(mock.uri());

    // Create mistral vibe_login backend with no key.
    let create_resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "mv",
            "provider_type": "mistral",
            "base_url": mock.uri(),
            "provider_config": { "auth_mode": "vibe_login" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_resp.status(), 201);
    let created: serde_json::Value = create_resp.json().await.unwrap();
    assert_eq!(created["has_api_key"], false);
    assert_eq!(created["provider_type"], "mistral");
    assert_eq!(created["kinds"], serde_json::json!(["openai"]));
    assert_eq!(created["runtime"]["auth_status"], "missing_key");

    // Start PKCE login.
    let start_resp = router
        .client
        .post(router.url("/admin/backends/mv/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(start_resp.status(), 200);
    let started: serde_json::Value = start_resp.json().await.unwrap();
    assert_eq!(started["status"], "pending");
    assert_eq!(
        started["sign_in_url"],
        "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-123"
    );

    // Poll GET /admin/backends/mv/login/status until completed.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let status_resp = router
            .client
            .get(router.url("/admin/backends/mv/login/status"))
            .bearer_auth(&router.admin_token)
            .send()
            .await
            .unwrap();
        assert_eq!(status_resp.status(), 200);
        let status: serde_json::Value = status_resp.json().await.unwrap();
        if status["status"] == "completed" {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for login completion; last status: {status}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Verify backend view now shows has_api_key: true, auth_status: "ok", and never echoes the key.
    let get_resp = router
        .client
        .get(router.url("/admin/backends/mv"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(get_resp.status(), 200);
    let raw_body = get_resp.text().await.unwrap();
    assert!(
        !raw_body.contains("mstrl_fresh"),
        "admin API must never echo the API key: {raw_body}"
    );
    let view: serde_json::Value = serde_json::from_str(&raw_body).unwrap();
    assert_eq!(view["has_api_key"], true);
    assert_eq!(view["runtime"]["auth_status"], "ok");

    // Verify POST /admin/backends/mv/refresh-budget works and returns BudgetSnapshot.
    let budget_resp = router
        .client
        .post(router.url("/admin/backends/mv/refresh-budget"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(budget_resp.status(), 200);
    let budget: serde_json::Value = budget_resp.json().await.unwrap();
    assert_eq!(budget["status"], "ok");
    assert!((budget["remaining_usd"].as_f64().unwrap() - 45.0).abs() < 1e-6);
}

#[tokio::test]
async fn mistral_pkce_login_handles_410_expired_and_cancel_and_restart() {
    use std::time::Duration;

    let mock = MockServer::start().await;
    let router = TestRouter::start("").await;
    router
        .state
        .runtime
        .set_login_poll_interval(Duration::from_millis(50));
    router
        .state
        .runtime
        .set_mistral_sign_in_api_base(mock.uri());

    // Create mistral vibe_login backend.
    let create_resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "mv2",
            "provider_type": "mistral",
            "base_url": mock.uri(),
            "provider_config": { "auth_mode": "vibe_login" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_resp.status(), 201);

    // 1. Spoofed sign_in_url origin must be rejected.
    Mock::given(method("POST"))
        .and(path("/vibe/sign-in"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "process_id": "proc-bad",
            "sign_in_url": "https://evil.example/vibe/sign-in",
            "poll_url": format!("{}/vibe/sign-in/proc-bad/poll", mock.uri()),
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(&mock)
        .await;
    let bad_resp = router
        .client
        .post(router.url("/admin/backends/mv2/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), 502);

    // 2. HTTP 410 on poll marks status "expired".
    mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/vibe/sign-in"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "process_id": "proc-410",
            "sign_in_url": "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-410",
            "poll_url": format!("{}/vibe/sign-in/proc-410/poll", mock.uri()),
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/vibe/sign-in/proc-410/poll"))
        .respond_with(ResponseTemplate::new(410))
        .mount(&mock)
        .await;

    let start_410 = router
        .client
        .post(router.url("/admin/backends/mv2/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(start_410.status(), 200);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let status: serde_json::Value = router
            .client
            .get(router.url("/admin/backends/mv2/login/status"))
            .bearer_auth(&router.admin_token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if status["status"] == "expired" {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for expired status; last: {status}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // 3. Starting a second login cancels the first; POST /login/cancel resets to idle.
    mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/vibe/sign-in"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "process_id": "proc-first",
            "sign_in_url": "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-first",
            "poll_url": format!("{}/vibe/sign-in/proc-first/poll", mock.uri()),
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/vibe/sign-in/proc-first/poll"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "status": "pending"
        })))
        .mount(&mock)
        .await;

    let s1: serde_json::Value = router
        .client
        .post(router.url("/admin/backends/mv2/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        s1["sign_in_url"],
        "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-first"
    );

    mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/vibe/sign-in"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "process_id": "proc-second",
            "sign_in_url": "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-second",
            "poll_url": format!("{}/vibe/sign-in/proc-second/poll", mock.uri()),
            "expires_at": "2099-01-01T00:00:00Z"
        })))
        .mount(&mock)
        .await;
    Mock::given(method("GET"))
        .and(path("/vibe/sign-in/proc-second/poll"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "status": "pending"
        })))
        .mount(&mock)
        .await;

    let s2: serde_json::Value = router
        .client
        .post(router.url("/admin/backends/mv2/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(s2["status"], "pending");
    assert_eq!(
        s2["sign_in_url"],
        "https://console.mistral.ai/codestral/cli/authenticate?process_id=proc-second"
    );

    let cancelled: serde_json::Value = router
        .client
        .post(router.url("/admin/backends/mv2/login/cancel"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cancelled["status"], "idle");

    let after_cancel: serde_json::Value = router
        .client
        .get(router.url("/admin/backends/mv2/login/status"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(after_cancel["status"], "idle");

    // 4. Deleting the backend mid-login does not panic or re-insert the backend.
    let s3 = router
        .client
        .post(router.url("/admin/backends/mv2/login/start"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(s3.status(), 200);

    let del = router
        .client
        .delete(router.url("/admin/backends/mv2"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(del.status(), 204);

    tokio::time::sleep(Duration::from_millis(150)).await;
    let gone = router
        .client
        .get(router.url("/admin/backends/mv2"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(gone.status(), 404);
}

#[tokio::test]
async fn admin_providers_and_immutable_provider_type() {
    let mock = MockServer::start().await;
    let router = TestRouter::start("").await;

    // 1. GET /admin/providers returns all 8 descriptors.
    let prov_resp = router
        .client
        .get(router.url("/admin/providers"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(prov_resp.status(), 200);
    let providers: Vec<serde_json::Value> = prov_resp.json().await.unwrap();
    assert_eq!(providers.len(), 8);
    let ids: Vec<&str> = providers
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        vec![
            "openrouter",
            "mistral",
            "opencode-go",
            "fal",
            "runware",
            "anthropic",
            "openai",
            "generic"
        ]
    );

    // 2. POST /admin/backends with provider_type: "openrouter" omitting base_url and kinds fills defaults.
    let create_default = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "or-default",
            "provider_type": "openrouter",
            "api_key": "sk-or-1"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_default.status(), 201);
    let view: serde_json::Value = create_default.json().await.unwrap();
    assert_eq!(view["provider_type"], "openrouter");
    assert_eq!(view["base_url"], "https://openrouter.ai/api");
    assert_eq!(view["kinds"], serde_json::json!(["openai", "anthropic"]));
    assert_eq!(view["has_api_key"], true);
    assert_eq!(view["runtime"]["auth_status"], "ok");

    // 3. PATCH attempting to change provider_type returns 400.
    let change_type = router
        .client
        .patch(router.url("/admin/backends/or-default"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "openai"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(change_type.status(), 400);

    // 4. PATCH updating api_key clears auth_expired.
    Mock::given(method("GET"))
        .and(path("/v1/key"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&mock)
        .await;
    let create_exp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "or-exp",
            "provider_type": "openrouter",
            "base_url": mock.uri(),
            "api_key": "sk-or-old"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_exp.status(), 201);

    // Trigger 401 via refresh-budget to mark auth_expired.
    let refresh = router
        .client
        .post(router.url("/admin/backends/or-exp/refresh-budget"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap();
    assert_eq!(refresh.status(), 200);

    let expired_view: serde_json::Value = router
        .client
        .get(router.url("/admin/backends/or-exp"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(expired_view["runtime"]["auth_status"], "expired");

    // PATCH with new api_key clears auth_expired.
    let patched_resp = router
        .client
        .patch(router.url("/admin/backends/or-exp"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "api_key": "sk-or-new"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(patched_resp.status(), 200);
    let patched_view: serde_json::Value = patched_resp.json().await.unwrap();
    assert_eq!(patched_view["runtime"]["auth_status"], "ok");
}

#[tokio::test]
async fn migrate_generic_backend_to_typed_provider() {
    let router = TestRouter::start("").await;

    // 1. Create a legacy generic backend (simulating a migrated pre-provider backend).
    let created = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "legacy-mistral",
            "provider_type": "generic",
            "kinds": ["openai", "anthropic"],
            "base_url": "https://api.mistral.ai/v1",
            "api_key": "sk-mistral-1"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(created.status(), 201);

    // 2. Migrating generic -> mistral with anthropic still in kinds fails validation (400).
    let bad_kinds = router
        .client
        .patch(router.url("/admin/backends/legacy-mistral"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "mistral"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_kinds.status(), 400);

    // 3. Migrating generic -> mistral with kinds=["openai"] and vibe_login succeeds.
    let migrated = router
        .client
        .patch(router.url("/admin/backends/legacy-mistral"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "mistral",
            "kinds": ["openai"],
            "provider_config": { "auth_mode": "vibe_login" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(migrated.status(), 200);
    let view: serde_json::Value = migrated.json().await.unwrap();
    assert_eq!(view["provider_type"], "mistral");
    assert_eq!(view["provider_config"]["auth_mode"], "vibe_login");

    // 4. Once migrated off generic, changing provider_type again is rejected (400).
    let rechange = router
        .client
        .patch(router.url("/admin/backends/legacy-mistral"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "openai"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(rechange.status(), 400);

    // 5. Migrating generic -> fal rejects if a referencing model target lacks url.
    let fal_gen = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "legacy-fal",
            "provider_type": "generic",
            "kinds": ["openai"],
            "base_url": "https://fal.run",
            "api_key": "fal-key-1"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(fal_gen.status(), 201);

    let model_no_url = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "img-model",
            "targets": [{ "backend": "legacy-fal" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(model_no_url.status(), 201);

    let fal_reject = router
        .client
        .patch(router.url("/admin/backends/legacy-fal"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "fal"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(fal_reject.status(), 400);

    // Updating the model target to carry a fal url lets migration succeed.
    let model_with_url = router
        .client
        .put(router.url("/admin/models/img-model"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "targets": [{ "backend": "legacy-fal", "url": "https://fal.run/fal-ai/flux" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(model_with_url.status(), 200);

    let fal_ok = router
        .client
        .patch(router.url("/admin/backends/legacy-fal"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "provider_type": "fal"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(fal_ok.status(), 200);
    let fal_view: serde_json::Value = fal_ok.json().await.unwrap();
    assert_eq!(fal_view["provider_type"], "fal");
}

#[tokio::test]
async fn priority_failover_on_402_429_and_401() {
    let mistral_mock = MockServer::start().await;
    let openrouter_mock = MockServer::start().await;
    let router = TestRouter::start("").await;

    // Create priority-0 mistral-vibe backend and priority-1 openrouter backend.
    let resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "mistral-vibe",
            "provider_type": "mistral",
            "base_url": mistral_mock.uri(),
            "api_key": "sk-mistral-vibe",
            "provider_config": { "auth_mode": "vibe_login" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "openrouter",
            "provider_type": "openrouter",
            "base_url": openrouter_mock.uri(),
            "api_key": "sk-openrouter"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "devstral",
            "targets": [
                { "backend": "mistral-vibe", "priority": 0 },
                { "backend": "openrouter", "priority": 1 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let (token, _) = router.create_token().await;
    let send_chat = || async {
        router
            .client
            .post(router.url("/v1/chat/completions"))
            .bearer_auth(&token)
            .json(&serde_json::json!({
                "model": "devstral",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap()
    };

    let ok_openrouter = || {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-or",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-openrouter"}, "finish_reason": "stop"}]
        }))
    };

    // 1. 402 billing_api_budget_exhausted -> failover to openrouter; next request skips mistral-vibe.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(402).set_body_json(serde_json::json!({
            "type": "billing_api_budget_exhausted",
            "code": "2303",
            "message": "Budget exhausted"
        })))
        .mount(&mistral_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ok_openrouter())
        .mount(&openrouter_mock)
        .await;

    let r1 = send_chat().await;
    assert_eq!(r1.status(), 200);
    assert!(r1.text().await.unwrap().contains("from-openrouter"));

    let r2 = send_chat().await;
    assert_eq!(r2.status(), 200);
    assert!(r2.text().await.unwrap().contains("from-openrouter"));

    let mistral_reqs: Vec<_> = mistral_mock
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(
        mistral_reqs.len(),
        1,
        "second request should skip budget-exhausted mistral-vibe"
    );

    // 2. Reset; 429 with Retry-After: 1 -> failover to openrouter, skips during cooldown.
    router.state.runtime.clear_backend_state("mistral-vibe");
    mistral_mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("Retry-After", "1")
                .set_body_json(serde_json::json!({"error": {"message": "rate limited"}})),
        )
        .mount(&mistral_mock)
        .await;

    let r3 = send_chat().await;
    assert_eq!(r3.status(), 200);
    assert!(r3.text().await.unwrap().contains("from-openrouter"));

    let r4 = send_chat().await;
    assert_eq!(r4.status(), 200);
    assert!(r4.text().await.unwrap().contains("from-openrouter"));

    let mistral_reqs: Vec<_> = mistral_mock
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(
        mistral_reqs.len(),
        1,
        "second request during cooldown should skip mistral-vibe"
    );

    // 3. Reset; 401 -> failover to openrouter, marks auth_expired, skips next request.
    router.state.runtime.clear_backend_state("mistral-vibe");
    mistral_mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_json(serde_json::json!({"error": {"message": "unauthorized"}})),
        )
        .mount(&mistral_mock)
        .await;

    let r5 = send_chat().await;
    assert_eq!(r5.status(), 200);
    assert!(r5.text().await.unwrap().contains("from-openrouter"));
    assert!(router.state.runtime.is_auth_expired("mistral-vibe"));

    let r6 = send_chat().await;
    assert_eq!(r6.status(), 200);
    assert!(r6.text().await.unwrap().contains("from-openrouter"));

    let mistral_reqs: Vec<_> = mistral_mock
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .collect();
    assert_eq!(
        mistral_reqs.len(),
        1,
        "request after 401 should skip auth_expired mistral-vibe"
    );

    // 4. Reset; 403 on inference -> relayed immediately as 403 (NO failover, NOT auth_expired).
    router.state.runtime.clear_backend_state("mistral-vibe");
    mistral_mock.reset().await;
    openrouter_mock.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(403)
                .set_body_json(serde_json::json!({"error": {"message": "forbidden by policy"}})),
        )
        .mount(&mistral_mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ok_openrouter())
        .mount(&openrouter_mock)
        .await;

    let r7 = send_chat().await;
    assert_eq!(r7.status(), 403);
    assert!(r7.text().await.unwrap().contains("forbidden by policy"));
    assert!(
        !router.state.runtime.is_auth_expired("mistral-vibe"),
        "403 must not mark auth_expired"
    );
    assert!(
        openrouter_mock
            .received_requests()
            .await
            .unwrap()
            .is_empty(),
        "403 must not fail over to openrouter"
    );
}

#[tokio::test]
async fn all_targets_hard_excluded_returns_503_with_reasons() {
    let mock_a = MockServer::start().await;
    let mock_b = MockServer::start().await;
    let router = TestRouter::start("").await;

    for (name, ptype, uri) in [
        ("mistral-vibe", "mistral", mock_a.uri()),
        ("openrouter", "openrouter", mock_b.uri()),
    ] {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({
                "name": name,
                "provider_type": ptype,
                "base_url": uri,
                "api_key": "sk-test"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
    }

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "m",
            "targets": [
                { "backend": "mistral-vibe", "priority": 0 },
                { "backend": "openrouter", "priority": 1 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    router.state.runtime.record_budget_exhausted("mistral-vibe");
    router.state.runtime.mark_auth_expired("openrouter");

    let (token, _) = router.create_token().await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .json(&serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
    let body: serde_json::Value = resp.json().await.unwrap();
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(msg.contains("mistral-vibe"), "missing mistral-vibe: {msg}");
    assert!(
        msg.contains("budget exhausted"),
        "missing budget exhausted reason: {msg}"
    );
    assert!(msg.contains("openrouter"), "missing openrouter: {msg}");
    assert!(
        msg.contains("auth expired"),
        "missing auth expired reason: {msg}"
    );
}

#[tokio::test]
async fn oversized_429_error_body_still_fails_over() {
    let p0 = MockServer::start().await;
    let p1 = MockServer::start().await;
    let router = TestRouter::start("").await;

    for (name, uri) in [("p0", p0.uri()), ("p1", p1.uri())] {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({
                "name": name,
                "provider_type": "openai",
                "base_url": uri,
                "api_key": "sk-test"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
    }

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "m",
            "targets": [
                { "backend": "p0", "priority": 0 },
                { "backend": "p1", "priority": 1 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let big_body = "x".repeat(128 * 1024);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(429).set_body_string(big_body))
        .mount(&p0)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "ok-p1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-p1"}, "finish_reason": "stop"}]
        })))
        .mount(&p1)
        .await;

    let (token, _) = router.create_token().await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .json(&serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert!(resp.text().await.unwrap().contains("from-p1"));
}

#[tokio::test]
async fn mistral_vibe_request_sends_metadata_and_x_affinity() {
    let mistral_mock = MockServer::start().await;
    let router = TestRouter::start("").await;

    let resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "mistral-vibe",
            "provider_type": "mistral",
            "base_url": mistral_mock.uri(),
            "api_key": "sk-vibe-key",
            "provider_config": { "auth_mode": "vibe_login" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "devstral",
            "targets": [{ "backend": "mistral-vibe" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
        })))
        .mount(&mistral_mock)
        .await;

    let (token, _) = router.create_token().await;
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("x-session-id", "my-sess")
        .json(&serde_json::json!({
            "model": "devstral",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let reqs = mistral_mock.received_requests().await.unwrap();
    assert_eq!(reqs.len(), 1);
    let req = &reqs[0];

    let affinity = req
        .headers
        .get("x-affinity")
        .expect("x-affinity header present")
        .to_str()
        .unwrap();
    assert!(
        uuid::Uuid::parse_str(affinity).is_ok(),
        "x-affinity must be a UUID, got {affinity}"
    );

    let ua = req
        .headers
        .get("user-agent")
        .expect("user-agent header present")
        .to_str()
        .unwrap();
    assert_eq!(ua, "mistral-client-python/Mistral-Vibe/3.2.0");

    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
    assert_eq!(body["metadata"]["session_id"].as_str(), Some(affinity));
    assert_eq!(body["metadata"]["call_source"].as_str(), Some("vibe_code"));
}

#[tokio::test]
async fn session_stickiness_responses_anthropic_and_failover_stays_on_latest() {
    // Part A: Anthropic /v1/messages with metadata.user_id pins across same-priority targets.
    let anth_a = MockServer::start().await;
    let anth_b = MockServer::start().await;
    let router = TestRouter::start("").await;

    for (name, uri) in [("anth-a", anth_a.uri()), ("anth-b", anth_b.uri())] {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({
                "name": name,
                "provider_type": "anthropic",
                "base_url": uri,
                "api_key": "sk-ant-test"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
    }

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "claude-sticky",
            "targets": [
                { "backend": "anth-a", "weight": 1, "priority": 0 },
                { "backend": "anth-b", "weight": 1, "priority": 0 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    for (mock, label) in [(&anth_a, "from-anth-a"), (&anth_b, "from-anth-b")] {
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": label}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 2}
            })))
            .mount(mock)
            .await;
    }

    let (token, _) = router.create_token().await;
    let mut first_label = None;
    for _ in 0..4 {
        let r = router
            .client
            .post(router.url("/v1/messages"))
            .bearer_auth(&token)
            .json(&serde_json::json!({
                "model": "claude-sticky",
                "max_tokens": 16,
                "metadata": { "user_id": "user-anth-42" },
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 200);
        let text = r.text().await.unwrap();
        let label = if text.contains("from-anth-a") {
            "anth-a"
        } else {
            "anth-b"
        };
        if let Some(prev) = first_label {
            assert_eq!(label, prev, "anthropic session must stay pinned");
        } else {
            first_label = Some(label);
        }
    }

    // Part B: Responses /v1/responses (non-streaming and streaming SSE response.created)
    // pins previous_response_id chain to the same target.
    let resp_a = MockServer::start().await;
    let resp_b = MockServer::start().await;
    for (name, uri) in [("resp-a", resp_a.uri()), ("resp-b", resp_b.uri())] {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({
                "name": name,
                "provider_type": "openai",
                "base_url": uri,
                "api_key": "sk-oai"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
    }

    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "gpt-resp",
            "targets": [
                { "backend": "resp-a", "weight": 1, "priority": 0 },
                { "backend": "resp-b", "weight": 1, "priority": 0 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    // Non-streaming turn 1 -> returns id "resp_ns_1"
    for (mock, label) in [(&resp_a, "resp-a"), (&resp_b, "resp-b")] {
        let lbl = label.to_string();
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                if body.get("stream").and_then(|v| v.as_bool()) == Some(true) {
                    let sse = format!(
                        "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_sse_1\",\"status\":\"in_progress\"}}}}\n\n\
                         event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_sse_1\",\"status\":\"completed\",\"output_text\":\"{lbl}\",\"usage\":{{\"input_tokens\":5,\"output_tokens\":2}}}}}}\n\n"
                    );
                    ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
                } else {
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "id": "resp_ns_1",
                        "status": "completed",
                        "output_text": lbl,
                        "usage": {"input_tokens": 5, "output_tokens": 2}
                    }))
                }
            })
            .mount(mock)
            .await;
    }

    // Non-streaming chain: turn 1 -> turn 2..4 with previous_response_id = "resp_ns_1"
    let t1 = router
        .client
        .post(router.url("/v1/responses"))
        .bearer_auth(&token)
        .json(&serde_json::json!({"model": "gpt-resp", "input": "turn 1"}))
        .send()
        .await
        .unwrap();
    assert_eq!(t1.status(), 200);
    let t1_json: serde_json::Value = t1.json().await.unwrap();
    let ns_owner = t1_json["output_text"].as_str().unwrap().to_string();

    for _ in 0..3 {
        let follow = router
            .client
            .post(router.url("/v1/responses"))
            .bearer_auth(&token)
            .json(&serde_json::json!({
                "model": "gpt-resp",
                "input": "follow up",
                "previous_response_id": "resp_ns_1"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(follow.status(), 200);
        let f_json: serde_json::Value = follow.json().await.unwrap();
        assert_eq!(
            f_json["output_text"].as_str().unwrap(),
            ns_owner,
            "non-streaming previous_response_id must stay pinned"
        );
    }

    // Streaming SSE chain: turn 1 (stream: true) -> response.created pins resp_sse_1
    let s1 = router
        .client
        .post(router.url("/v1/responses"))
        .bearer_auth(&token)
        .json(&serde_json::json!({
            "model": "gpt-resp",
            "input": "stream turn 1",
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(s1.status(), 200);
    let s1_body = s1.text().await.unwrap();
    let sse_owner = if s1_body.contains("resp-a") {
        "resp-a"
    } else {
        "resp-b"
    };

    for _ in 0..3 {
        let follow = router
            .client
            .post(router.url("/v1/responses"))
            .bearer_auth(&token)
            .json(&serde_json::json!({
                "model": "gpt-resp",
                "input": "follow up sse",
                "previous_response_id": "resp_sse_1"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(follow.status(), 200);
        let f_json: serde_json::Value = follow.json().await.unwrap();
        assert_eq!(
            f_json["output_text"].as_str().unwrap(),
            sse_owner,
            "streaming response.created previous_response_id must stay pinned"
        );
    }

    // Part C: Mid-session failover from priority-0 to priority-1 (via 429 on turn 2):
    // turn 3 stays on priority-1 even after priority-0's cooldown expires.
    let p0 = MockServer::start().await;
    let p1 = MockServer::start().await;
    for (name, uri) in [("fail-p0", p0.uri()), ("fail-p1", p1.uri())] {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({
                "name": name,
                "provider_type": "openai",
                "base_url": uri,
                "api_key": "sk-test"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201);
    }
    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "sticky-failover-model",
            "targets": [
                { "backend": "fail-p0", "priority": 0 },
                { "backend": "fail-p1", "priority": 1 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "c-p0",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-p0"}, "finish_reason": "stop"}]
        })))
        .mount(&p0)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "c-p1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-p1"}, "finish_reason": "stop"}]
        })))
        .mount(&p1)
        .await;

    // Turn 1: hits p0
    let turn1 = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("x-session-id", "failover-sess")
        .json(&serde_json::json!({
            "model": "sticky-failover-model",
            "messages": [{"role": "user", "content": "turn 1"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn1.status(), 200);
    assert!(turn1.text().await.unwrap().contains("from-p0"));

    // Turn 2: p0 returns 429 (Retry-After: 1) -> fails over to p1 and re-pins to p1.
    p0.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .mount(&p0)
        .await;
    let turn2 = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("x-session-id", "failover-sess")
        .json(&serde_json::json!({
            "model": "sticky-failover-model",
            "messages": [{"role": "user", "content": "turn 2"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn2.status(), 200);
    assert!(turn2.text().await.unwrap().contains("from-p1"));

    // Wait for p0's 1s cooldown to expire and make p0 healthy again.
    tokio::time::sleep(std::time::Duration::from_millis(1150)).await;
    p0.reset().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "c-p0-again",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "from-p0"}, "finish_reason": "stop"}]
        })))
        .mount(&p0)
        .await;

    // Turn 3: must stay pinned on p1 even though p0 is eligible again.
    let turn3 = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .header("x-session-id", "failover-sess")
        .json(&serde_json::json!({
            "model": "sticky-failover-model",
            "messages": [{"role": "user", "content": "turn 3"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn3.status(), 200);
    assert!(
        turn3.text().await.unwrap().contains("from-p1"),
        "turn 3 must stay pinned on p1 after failover"
    );

    // Part D: QoS shed to fallback_only target does NOT pin the session to fallback_only.
    let model_cfg = "[[models]]\nname = \"shed-no-pin\"\n\
                     [models.qos]\nmax_wait_ms = 200\n\
                     [[models.targets]]\nbackend = \"moe-local\"\n\
                     [[models.targets]]\nbackend = \"openrouter\"\nfallback_only = true\n";
    let (shed_router, _local, _remote) = shed_setup(400, model_cfg).await;
    let (shed_tok, _) = shed_router.create_token().await;

    let hold = tokio::spawn({
        let client = shed_router.client.clone();
        let url = shed_router.url("/v1/chat/completions");
        let tok = shed_tok.clone();
        async move {
            client
                .post(url)
                .bearer_auth(&tok)
                .json(&serde_json::json!({
                    "model": "shed-no-pin",
                    "messages": [{"role": "user", "content": "hold"}]
                }))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap()
        }
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    // Shed request with x-session-id: shed-sess -> served by fallback_only openrouter.
    let shed_resp = shed_router
        .client
        .post(shed_router.url("/v1/chat/completions"))
        .bearer_auth(&shed_tok)
        .header("x-session-id", "shed-sess")
        .json(&serde_json::json!({
            "model": "shed-no-pin",
            "messages": [{"role": "user", "content": "shed me"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(shed_resp.status(), 200);
    assert!(shed_resp.text().await.unwrap().contains("from-openrouter"));

    // Wait for local device to be free again.
    let _ = hold.await.unwrap();

    // Next request with same x-session-id must go back to moe-local (not pinned to fallback_only).
    let after_shed = shed_router
        .client
        .post(shed_router.url("/v1/chat/completions"))
        .bearer_auth(&shed_tok)
        .header("x-session-id", "shed-sess")
        .json(&serde_json::json!({
            "model": "shed-no-pin",
            "messages": [{"role": "user", "content": "back to local"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(after_shed.status(), 200);
    let after_body = after_shed.text().await.unwrap();
    assert!(
        !after_body.contains("from-openrouter"),
        "fallback_only target must not pin session: {after_body}"
    );
}

#[tokio::test]
async fn fal_provider_target_auto_converts_and_sends_key_auth() {
    let fal_mock = MockServer::start().await;
    let router = TestRouter::start("").await;

    let resp = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "fal-cloud",
            "provider_type": "fal",
            "base_url": fal_mock.uri(),
            "api_key": "fal-secret-key"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    let gen_url = format!("{}/fal-ai/flux/schnell", fal_mock.uri());
    let edit_url = format!("{}/fal-ai/flux/edit", fal_mock.uri());
    let resp = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "flux",
            "model_type": "image-generation",
            "targets": [{
                "backend": "fal-cloud",
                "url": gen_url,
                "edit_url": edit_url
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 201);

    Mock::given(method("POST"))
        .and(path("/fal-ai/flux/schnell"))
        .and(header("authorization", "Key fal-secret-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "images": [{"url": "https://cdn.example/gen.png", "content_type": "image/png"}]
        })))
        .mount(&fal_mock)
        .await;

    Mock::given(method("POST"))
        .and(path("/fal-ai/flux/edit"))
        .and(header("authorization", "Key fal-secret-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "images": [{"url": "https://cdn.example/edit.png", "content_type": "image/png"}]
        })))
        .mount(&fal_mock)
        .await;

    let (token, _) = router.create_token().await;

    // Generate request
    let gen_resp = router
        .client
        .post(router.url("/v1/images/generations"))
        .bearer_auth(&token)
        .json(&serde_json::json!({
            "model": "flux",
            "prompt": "a red fox",
            "response_format": "url"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), 200);
    let gen_json: serde_json::Value = gen_resp.json().await.unwrap();
    assert_eq!(
        gen_json["data"][0]["url"].as_str(),
        Some("https://cdn.example/gen.png")
    );

    // Edit request (JSON /v1/images with input_references)
    let edit_resp = router
        .client
        .post(router.url("/v1/images"))
        .bearer_auth(&token)
        .json(&serde_json::json!({
            "model": "flux",
            "prompt": "make it blue",
            "response_format": "url",
            "input_references": [{"image_url": {"url": "https://cdn.example/src.png"}}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(edit_resp.status(), 200);
    let edit_json: serde_json::Value = edit_resp.json().await.unwrap();
    assert_eq!(
        edit_json["data"][0]["url"].as_str(),
        Some("https://cdn.example/edit.png")
    );
}

#[tokio::test]
async fn local_provider_budget_exhaustion_fails_over_and_predicts_depletion() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::Respond;

    struct CountingAnthropicResponder {
        hits: Arc<AtomicUsize>,
    }

    impl Respond for CountingAnthropicResponder {
        fn respond(&self, _request: &Request) -> ResponseTemplate {
            let n = self.hits.fetch_add(1, Ordering::SeqCst) + 1;
            // With input_per_mtok = 10.0, output_per_mtok = 10.0:
            //   hit 1: 400 tokens -> $0.004
            //   hit 2: 800 tokens -> $0.008
            let (in_tok, out_tok) = if n == 1 { (200, 200) } else { (400, 400) };
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": format!("msg_p0_{n}"),
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet",
                "content": [{"type": "text", "text": format!("primary-{n}")}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok
                }
            }))
        }
    }

    let primary_mock = MockServer::start().await;
    let fallback_mock = MockServer::start().await;
    let primary_hits = Arc::new(AtomicUsize::new(0));
    let fallback_hits = Arc::new(AtomicUsize::new(0));

    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(CountingAnthropicResponder {
            hits: Arc::clone(&primary_hits),
        })
        .mount(&primary_mock)
        .await;

    let fb_hits = Arc::clone(&fallback_hits);
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(move |_req: &Request| {
            fb_hits.fetch_add(1, Ordering::SeqCst);
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "msg_p1_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet",
                "content": [{"type": "text", "text": "fallback-ok"}],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 100, "output_tokens": 100 }
            }))
        })
        .mount(&fallback_mock)
        .await;

    let router = TestRouter::start("").await;

    // Priority-0 Anthropic backend with $0.01/month local credit limit.
    let r = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "anth-primary",
            "provider_type": "anthropic",
            "base_url": primary_mock.uri(),
            "api_key": "sk-ant-primary",
            "budget_limit_usd": 0.01,
            "budget_reset_interval": "monthly"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 201);

    // Priority-1 fallback Anthropic backend (no local budget limit).
    let r = router
        .client
        .post(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "anth-fallback",
            "provider_type": "anthropic",
            "base_url": fallback_mock.uri(),
            "api_key": "sk-ant-fallback"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 201);

    // Model route with $10 / 1M tokens so 400 tokens = $0.004, 800 tokens = $0.008.
    let r = router
        .client
        .post(router.url("/admin/models"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({
            "name": "claude-budget-test",
            "pricing": { "input_per_mtok": 10.0, "output_per_mtok": 10.0 },
            "targets": [
                { "backend": "anth-primary", "priority": 0 },
                { "backend": "anth-fallback", "priority": 1 }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 201);

    let (token, _) = router.create_token().await;

    let send_msg = || async {
        router
            .client
            .post(router.url("/v1/messages"))
            .header("x-api-key", &token)
            .header("anthropic-version", "2023-06-01")
            .json(&serde_json::json!({
                "model": "claude-budget-test",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap()
    };

    // Request 1: costs $0.004 -> hits primary; remaining ~ $0.006, burn_rate > 0, depletion set.
    let resp1 = send_msg().await;
    assert_eq!(resp1.status(), 200);
    let body1: serde_json::Value = resp1.json().await.unwrap();
    assert_eq!(body1["content"][0]["text"], "primary-1");
    assert_eq!(primary_hits.load(Ordering::SeqCst), 1);

    let backends: Vec<serde_json::Value> = router
        .client
        .get(router.url("/admin/backends"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let p0 = backends
        .iter()
        .find(|b| b["name"] == "anth-primary")
        .expect("anth-primary in /admin/backends");
    assert_eq!(p0["budget_limit_usd"], 0.01);
    assert_eq!(p0["budget_reset_interval"], "monthly");
    let snap1 = &p0["runtime"]["budget"];
    assert_eq!(snap1["status"], "ok");
    let rem1 = snap1["remaining_usd"].as_f64().expect("remaining_usd");
    assert!(
        (rem1 - 0.006).abs() < 1e-6,
        "expected remaining_usd ~ 0.006, got {rem1}"
    );
    let burn1 = snap1["burn_rate_usd_per_day"]
        .as_f64()
        .expect("burn_rate_usd_per_day");
    assert!(burn1 > 0.0, "expected burn_rate > 0, got {burn1}");
    assert!(
        snap1["estimated_depletion_at"].as_str().is_some(),
        "expected estimated_depletion_at to be set, got {snap1}"
    );

    // Request 2: costs $0.008 -> total $0.012 >= $0.01 -> primary exhausts.
    let resp2 = send_msg().await;
    assert_eq!(resp2.status(), 200);
    let body2: serde_json::Value = resp2.json().await.unwrap();
    assert_eq!(body2["content"][0]["text"], "primary-2");
    assert_eq!(primary_hits.load(Ordering::SeqCst), 2);

    let p0_after: serde_json::Value = router
        .client
        .get(router.url("/admin/backends/anth-primary"))
        .bearer_auth(&router.admin_token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(p0_after["runtime"]["budget"]["status"], "exhausted");
    assert_eq!(p0_after["runtime"]["budget"]["remaining_usd"], 0.0);

    // Request 3: hard-skips priority-0 and succeeds on priority-1 without hitting priority-0.
    let resp3 = send_msg().await;
    assert_eq!(resp3.status(), 200);
    let body3: serde_json::Value = resp3.json().await.unwrap();
    assert_eq!(body3["content"][0]["text"], "fallback-ok");
    assert_eq!(primary_hits.load(Ordering::SeqCst), 2);
    assert_eq!(fallback_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn opencode_go_backend_defaults_and_validation() {
    let router = TestRouter::start("").await;
    let create = async |body: serde_json::Value| {
        let resp = router
            .client
            .post(router.url("/admin/backends"))
            .bearer_auth(&router.admin_token)
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = resp.status().as_u16();
        (status, resp.text().await.unwrap())
    };

    let (status, body) = create(serde_json::json!({
        "name": "go", "provider_type": "opencode-go", "api_key": "k"
    }))
    .await;
    assert_eq!(status, 201, "{body}");
    let view: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(view["provider_type"], "opencode-go");
    assert_eq!(view["base_url"], "https://opencode.ai/inference/go/openai");
    assert_eq!(
        view["anthropic_base_url"],
        "https://opencode.ai/inference/go/anthropic"
    );
    assert_eq!(view["kinds"], serde_json::json!(["openai", "anthropic"]));

    // A custom host never inherits the production Anthropic URL, which would
    // be sent this backend's key.
    let (status, body) = create(serde_json::json!({
        "name": "half", "provider_type": "opencode-go", "api_key": "k",
        "base_url": "http://127.0.0.1:1/openai"
    }))
    .await;
    assert_eq!(status, 400);
    assert!(body.contains("anthropic_base_url"), "{body}");

    let (status, body) = create(serde_json::json!({
        "name": "openai-only", "provider_type": "opencode-go", "api_key": "k",
        "base_url": "http://127.0.0.1:1/openai", "kinds": ["openai"]
    }))
    .await;
    assert_eq!(status, 201, "{body}");
    let view: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(view["anthropic_base_url"].is_null());

    let (status, _) = create(serde_json::json!({
        "name": "keyless", "provider_type": "opencode-go"
    }))
    .await;
    assert_eq!(status, 400);

    // Moving one URL off OpenCode and leaving the other would keep sending
    // the key, by then perhaps a proxy's, to the host left behind.
    let patch = async |body: serde_json::Value| {
        let resp = router
            .client
            .patch(router.url("/admin/backends/go"))
            .bearer_auth(&router.admin_token)
            .json(&body)
            .send()
            .await
            .unwrap();
        (resp.status().as_u16(), resp.text().await.unwrap())
    };
    let proxy = "http://127.0.0.1:1/openai";
    let (status, body) = patch(serde_json::json!({"base_url": proxy})).await;
    assert_eq!(status, 400, "{body}");
    assert!(body.contains("anthropic_base_url"), "{body}");
    let (status, _) =
        patch(serde_json::json!({"anthropic_base_url": "http://127.0.0.1:1/anthropic"})).await;
    assert_eq!(status, 400);
    let (status, body) = patch(serde_json::json!({
        "base_url": proxy, "anthropic_base_url": "http://127.0.0.1:1/anthropic"
    }))
    .await;
    assert_eq!(status, 200, "{body}");
}

#[tokio::test]
async fn opencode_go_use_balance_change_applies_at_once() {
    use shiso_router::providers::BudgetStatus;

    let mock = MockServer::start().await;
    let full = || go_meter("rate-limited", 100.0, "2027-01-01T05:00:00Z");
    Mock::given(method("GET"))
        .and(path("/v1/usage"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            serde_json::json!({"usage": {"rolling": full(), "weekly": full(), "monthly": full()}}),
        ))
        .mount(&mock)
        .await;
    let (router, _) = router_with_backend("opencode-go", &mock.uri(), None).await;
    // The background poller is not running in this test: only the change
    // itself can refresh the snapshot.
    for (use_balance, expected) in [(true, BudgetStatus::Ok), (false, BudgetStatus::Exhausted)] {
        let resp = router
            .client
            .patch(router.url("/admin/backends/b"))
            .bearer_auth(&router.admin_token)
            .json(&serde_json::json!({"provider_config": {"use_balance": use_balance}}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let mut status = None;
        for _ in 0..100 {
            status = router.state.runtime.budget("b").map(|b| b.status);
            if status == Some(expected) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(status, Some(expected), "use_balance = {use_balance}");
    }
}

/// Starts a router whose model `m` is served by one `provider_type` backend
/// at `openai_url`, returning it with a client token.
async fn router_with_backend(
    provider_type: &str,
    openai_url: &str,
    anthropic_url: Option<&str>,
) -> (TestRouter, String) {
    let router = TestRouter::start("").await;
    let mut backend = serde_json::json!({
        "name": "b", "provider_type": provider_type, "api_key": "go-key",
        "base_url": openai_url, "kinds": ["openai"]
    });
    if let Some(url) = anthropic_url {
        backend["anthropic_base_url"] = url.into();
        backend["kinds"] = serde_json::json!(["openai", "anthropic"]);
    }
    let model = serde_json::json!({ "name": "m", "targets": [{ "backend": "b" }] });
    for (path, body) in [("/admin/backends", backend), ("/admin/models", model)] {
        let resp = router
            .client
            .post(router.url(path))
            .bearer_auth(&router.admin_token)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201, "{path}");
    }
    let (token, _) = router.create_token().await;
    (router, token)
}

/// Posts each body in turn and returns the value of `header` on every
/// request the mock received.
async fn upstream_header_per_request(
    router: &TestRouter,
    token: &str,
    mock: &MockServer,
    requests: &[(&str, serde_json::Value)],
    header: &str,
) -> Vec<String> {
    for (path, body) in requests {
        let resp = router
            .client
            .post(router.url(path))
            .bearer_auth(token)
            .json(body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "{path}");
        // Read to the end: a response id is recorded as the body passes by.
        resp.bytes().await.unwrap();
    }
    mock.received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| {
            r.headers
                .get(header)
                .map_or_else(String::new, |v| v.to_str().unwrap().to_string())
        })
        .collect()
}

fn chat_turns() -> [(&'static str, serde_json::Value); 3] {
    let chat = "/v1/chat/completions";
    [
        (
            chat,
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            chat,
            serde_json::json!({"model": "m", "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "more"}
            ]}),
        ),
        (
            chat,
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "new"}]}),
        ),
    ]
}

#[tokio::test]
async fn opencode_go_session_is_stable_across_turns() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/v1/chat/completions"))
        .and(header("authorization", "Bearer go-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "c"})))
        .mount(&mock)
        .await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .and(header("x-api-key", "go-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "m"})))
        .mount(&mock)
        .await;
    let (router, token) = router_with_backend(
        "opencode-go",
        &format!("{}/openai", mock.uri()),
        Some(&format!("{}/anthropic", mock.uri())),
    )
    .await;

    let mut requests = chat_turns().to_vec();
    requests.push((
        "/v1/messages",
        serde_json::json!({"model": "m", "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}]}),
    ));
    let ids =
        upstream_header_per_request(&router, &token, &mock, &requests, "x-opencode-session").await;
    assert_eq!(ids.len(), 4);
    assert!(
        uuid::Uuid::parse_str(ids[0].strip_prefix("ses_").expect("ses_ prefix")).is_ok(),
        "{ids:?}"
    );
    assert_eq!(ids[0], ids[1], "a later turn keeps the id");
    assert_ne!(ids[0], ids[2], "another conversation has another id");
    assert!(ids[3].starts_with("ses_"));
}

#[tokio::test]
async fn opencode_go_responses_chain_keeps_session() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "resp_1", "object": "response", "status": "completed", "output": []
        })))
        .mount(&mock)
        .await;
    let (router, token) = router_with_backend("opencode-go", &mock.uri(), None).await;

    let requests = [
        (
            "/v1/responses",
            serde_json::json!({"model": "m", "input": "hi"}),
        ),
        (
            "/v1/responses",
            serde_json::json!({"model": "m", "previous_response_id": "resp_1", "input": "more"}),
        ),
        (
            "/v1/responses",
            serde_json::json!({"model": "m", "previous_response_id": "resp_1", "input": "again"}),
        ),
    ];
    let ids =
        upstream_header_per_request(&router, &token, &mock, &requests, "x-opencode-session").await;
    assert!(ids[0].starts_with("ses_"), "{ids:?}");
    assert_eq!(ids[0], ids[1]);
    assert_eq!(ids[0], ids[2]);
}

#[tokio::test]
async fn derived_session_ids_do_not_reach_other_providers() {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "c"})))
        .mount(&mock)
        .await;
    let (router, token) = router_with_backend("mistral", &mock.uri(), None).await;
    let ids =
        upstream_header_per_request(&router, &token, &mock, &chat_turns(), "x-affinity").await;
    assert_ne!(ids[0], ids[1], "a client without a session still has none");
}

fn go_meter(status: &str, percent: f64, resets_at: &str) -> serde_json::Value {
    serde_json::json!({"status": status, "percent": percent, "resetsAt": resets_at})
}

const GO_NOT_ENTITLED: &str = r#"{"type":"error","error":{"type":"EntitlementError","message":"OpenCode Go subscription required."}}"#;

#[tokio::test]
async fn opencode_go_usage_poll() {
    use shiso_router::providers::BudgetStatus;
    use shiso_router::providers::runtime::poll_backend_budget;

    let mock = MockServer::start().await;
    // The usage endpoint sits beside `/openai`, not under it.
    let (router, _) =
        router_with_backend("opencode-go", &format!("{}/openai", mock.uri()), None).await;
    let state = &router.state;
    let poll = async |response: ResponseTemplate| {
        mock.reset().await;
        Mock::given(method("GET"))
            .and(path("/v1/usage"))
            .and(header("authorization", "Bearer go-key"))
            .respond_with(response)
            .mount(&mock)
            .await;
        let backend = std::sync::Arc::clone(state.routing().resolved_backend("b").unwrap());
        poll_backend_budget(state, &backend).await.expect("polled")
    };
    let usage = |rolling, weekly, monthly| {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "usage": {"rolling": rolling, "weekly": weekly, "monthly": monthly}
        }))
    };
    let (soon, later, last) = (
        "2027-01-01T05:00:00Z",
        "2027-01-04T00:00:00Z",
        "2027-01-20T00:00:00Z",
    );

    // Within limits: the meter closest to its limit is the one reported.
    let snap = poll(usage(
        go_meter("ok", 40.0, soon),
        go_meter("ok", 70.0, later),
        go_meter("ok", 10.0, last),
    ))
    .await;
    assert_eq!(snap.status, BudgetStatus::Ok);
    assert_eq!(snap.usage_pct, Some(70.0));
    assert_eq!(snap.reset_at.as_deref(), Some(later));
    assert_eq!((snap.remaining_usd, snap.limit_usd), (None, None));

    // At two limits the backend is unusable until the later one resets.
    let at_limits = || {
        usage(
            go_meter("rate-limited", 100.0, soon),
            go_meter("rate-limited", 100.0, later),
            go_meter("ok", 60.0, last),
        )
    };
    let snap = poll(at_limits()).await;
    assert_eq!(snap.status, BudgetStatus::Exhausted);
    assert_eq!(snap.usage_pct, Some(100.0));
    assert_eq!(snap.reset_at.as_deref(), Some(later));

    // A lapsed subscription is not a bad key: polling goes on, so a renewed
    // one is picked up without an admin edit.
    let snap = poll(ResponseTemplate::new(403).set_body_string(GO_NOT_ENTITLED)).await;
    assert_eq!(snap.status, BudgetStatus::Exhausted);
    assert!(snap.error.unwrap().contains("subscription"));
    assert!(!state.runtime.is_auth_expired("b"));
    let ok = || go_meter("ok", 1.0, soon);
    assert_eq!(poll(usage(ok(), ok(), ok())).await.status, BudgetStatus::Ok);

    assert_eq!(
        poll(ResponseTemplate::new(500)).await.status,
        BudgetStatus::Error
    );
    let empty = ResponseTemplate::new(200).set_body_json(serde_json::json!({"usage": {}}));
    assert_eq!(poll(empty).await.status, BudgetStatus::Unknown);

    // Opted in to paying past the limit: still eligible at it.
    let resp = router
        .client
        .patch(router.url("/admin/backends/b"))
        .bearer_auth(&router.admin_token)
        .json(&serde_json::json!({"provider_config": {"use_balance": true}}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let snap = poll(at_limits()).await;
    assert_eq!(snap.status, BudgetStatus::Ok);
    assert_eq!(snap.usage_pct, Some(100.0));
    assert_eq!(snap.payg_enabled, Some(true));

    poll(ResponseTemplate::new(401)).await;
    assert!(state.runtime.is_auth_expired("b"));
}

#[tokio::test]
async fn opencode_go_fails_over_without_subscription() {
    let go = MockServer::start().await;
    let other = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(403).set_body_string(GO_NOT_ENTITLED))
        .mount(&go)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": "other"})))
        .mount(&other)
        .await;
    let (router, token) = router_with_backend("opencode-go", &go.uri(), None).await;
    for (path, body) in [
        (
            "/admin/backends",
            serde_json::json!({"name": "other", "provider_type": "openai",
                "api_key": "k", "base_url": other.uri()}),
        ),
        (
            "/admin/models",
            serde_json::json!({"name": "both", "targets": [
                {"backend": "b", "priority": 0}, {"backend": "other", "priority": 1}]}),
        ),
    ] {
        let resp = router
            .client
            .post(router.url(path))
            .bearer_auth(&router.admin_token)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 201, "{path}");
    }
    let resp = router
        .client
        .post(router.url("/v1/chat/completions"))
        .bearer_auth(&token)
        .json(
            &serde_json::json!({"model": "both", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["id"], "other");
}

// ---- key changes while a request is under way ---------------------------

/// Regenerates a key as the administrator and returns its new secret.
async fn replace_secret(router: &TestRouter, id: &str) -> String {
    let path = format!("/admin/tokens/{id}/regenerate");
    let (status, body) = router.admin(reqwest::Method::POST, &path, None).await;
    assert_eq!(status, 200, "{body}");
    body["token"].as_str().unwrap().to_string()
}

/// Sends a request's head, and returns once the server asks for the body:
/// by then the caller has been authenticated and its handler is waiting.
async fn send_head(
    router: &TestRouter,
    token: &str,
    request_line: &str,
    body: &str,
) -> tokio::net::TcpStream {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut stream = tokio::net::TcpStream::connect(router.addr).await.unwrap();
    let head = format!(
        "{request_line} HTTP/1.1\r\nhost: router\r\nauthorization: Bearer {token}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\n\
         expect: 100-continue\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    let want = b"HTTP/1.1 100 Continue\r\n\r\n";
    let mut got = vec![0; want.len()];
    stream.read_exact(&mut got).await.unwrap();
    assert_eq!(got, want, "{}", String::from_utf8_lossy(&got));
    stream
}

#[tokio::test]
async fn a_service_request_under_way_is_refused_once_its_key_changes() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for (change, want) in [("replace", "401"), ("delete", "401"), ("disable", "403")] {
        for edit in [false, true] {
            let router = TestRouter::start("").await;
            let (token, id) = router.create_token().await;
            let admin = router.url(&format!("/admin/tokens/{id}"));
            let allow = serde_json::json!({"can_create_children": true});
            let resp = router.client.patch(&admin).bearer_auth(&router.admin_token);
            assert_eq!(resp.json(&allow).send().await.unwrap().status(), 200);
            let child = post_json(&router, &token, "/v1/keys", r#"{"name":"child"}"#).await;
            assert_eq!(child.status(), 201);
            let child: serde_json::Value = child.json().await.unwrap();
            let child_id = child["id"].as_str().unwrap();

            let line = if edit {
                format!("PATCH /v1/keys/{child_id}")
            } else {
                "POST /v1/keys".to_string()
            };
            let body = r#"{"name":"late"}"#;
            let mut stream = send_head(&router, &token, &line, body).await;

            let http = &router.client;
            match change {
                "replace" => drop(replace_secret(&router, &id).await),
                "delete" => {
                    let resp = http.delete(&admin).bearer_auth(&router.admin_token);
                    assert_eq!(resp.send().await.unwrap().status(), 204);
                }
                _ => {
                    let resp = http.patch(&admin).bearer_auth(&router.admin_token);
                    let off = serde_json::json!({"disabled": true});
                    assert_eq!(resp.json(&off).send().await.unwrap().status(), 200);
                }
            }

            stream.write_all(body.as_bytes()).await.unwrap();
            let mut answer = String::new();
            stream.read_to_string(&mut answer).await.unwrap();
            assert!(
                answer.starts_with(&format!("HTTP/1.1 {want} ")),
                "{change}, edit={edit}: {answer}"
            );
            assert!(!answer.contains("sk-"), "no secret is handed out");
            let keys = router.state.db.list().unwrap();
            assert!(keys.iter().all(|k| k.name != "late"));
        }
    }
}

#[tokio::test]
async fn a_running_model_request_outlives_its_secret() {
    for delete in [false, true] {
        let mock = slow_backend(500).await;
        let config = backend_toml("b1", &mock.uri(), "k")
            + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n";
        let router = TestRouter::start(&config).await;
        let (token, id) = router.create_token().await;

        let running = post_json(&router, &token, "/v1/chat/completions", CHAT_BODY);
        let change = async {
            // The provider has the request, so the router accepted it.
            while mock.received_requests().await.unwrap().is_empty() {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            let new = if delete {
                let url = router.url(&format!("/admin/tokens/{id}"));
                let resp = router.client.delete(url).bearer_auth(&router.admin_token);
                assert_eq!(resp.send().await.unwrap().status(), 204);
                None
            } else {
                Some(replace_secret(&router, &id).await)
            };
            let old = post_json(&router, &token, "/v1/chat/completions", CHAT_BODY).await;
            assert_eq!(old.status(), 401);
            new
        };
        let (resp, new) = tokio::join!(running, change);
        assert_eq!(resp.status(), 200);
        resp.bytes().await.unwrap();

        let mut expected = 1;
        if let Some(new) = new {
            let resp = post_json(&router, &new, "/v1/chat/completions", CHAT_BODY).await;
            assert_eq!(resp.status(), 200);
            resp.bytes().await.unwrap();
            expected = 2;
        }
        let logs = router.wait_for_logs(expected).await;
        assert_eq!(logs.len(), expected);
        for row in &logs {
            assert_eq!(row["token_id"], id.as_str());
            assert_eq!(row["status"], 200);
            assert_eq!(row["total_tokens"], 2);
        }
    }
}

// ---- key regeneration ----------------------------------------------------

/// Sends a body-less request with `token` and returns its status and body.
async fn call(
    router: &TestRouter,
    method: reqwest::Method,
    path: &str,
    token: &str,
) -> (u16, serde_json::Value) {
    let req = router.client.request(method, router.url(path));
    let resp = req.bearer_auth(token).send().await.unwrap();
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap();
    (status, serde_json::from_str(&text).unwrap_or_default())
}

async fn regenerate(router: &TestRouter, path: &str, token: &str) -> (u16, serde_json::Value) {
    call(router, reqwest::Method::POST, path, token).await
}

/// Status an authenticated request gets, with the secret in each of the two
/// headers a client may use.
async fn accepts(router: &TestRouter, token: &str) -> u16 {
    let bearer = call(router, reqwest::Method::GET, "/v1/models", token)
        .await
        .0;
    let req = router.client.get(router.url("/v1/models"));
    let resp = req.header("x-api-key", token).send().await.unwrap();
    assert_eq!(resp.status().as_u16(), bearer, "both headers agree");
    bearer
}

/// Creates a key as the administrator; returns its secret and id.
async fn admin_key(router: &TestRouter, body: serde_json::Value) -> (String, String) {
    let method = reqwest::Method::POST;
    let (status, key) = router.admin(method, "/admin/tokens", Some(body)).await;
    assert_eq!(status, 201, "{key}");
    secret_and_id(&key)
}

/// Creates a child key of `parent`; returns its secret and id.
async fn child_key(router: &TestRouter, parent: &str) -> (String, String) {
    let resp = post_json(router, parent, "/v1/keys", r#"{"name":"child"}"#).await;
    assert_eq!(resp.status(), 201);
    secret_and_id(&resp.json().await.unwrap())
}

fn secret_and_id(key: &serde_json::Value) -> (String, String) {
    let text = |field: &str| key[field].as_str().unwrap().to_string();
    (text("token"), text("id"))
}

async fn patch_key(router: &TestRouter, id: &str, patch: serde_json::Value) {
    let path = format!("/admin/tokens/{id}");
    let method = reqwest::Method::PATCH;
    let (status, body) = router.admin(method, &path, Some(patch)).await;
    assert_eq!(status, 200, "{body}");
}

fn service(name: &str) -> serde_json::Value {
    serde_json::json!({"name": name, "can_create_children": true})
}

#[tokio::test]
async fn regeneration_permissions() {
    let router = TestRouter::start("").await;
    let r = &router;
    let (owner, owner_id) = admin_key(r, service("owner")).await;
    let (child, child_id) = child_key(r, &owner).await;
    let (sibling, sibling_id) = child_key(r, &owner).await;
    let (other, other_id) = admin_key(r, service("other")).await;
    let (foreign, foreign_id) = child_key(r, &other).await;
    let (plain, plain_id) = admin_key(r, serde_json::json!({"name": "plain"})).await;
    let all = [&owner, &child, &sibling, &other, &foreign, &plain];

    let of = |id: &str| format!("/v1/keys/{id}/regenerate");
    let admin_of = |id: &str| format!("/admin/tokens/{id}/regenerate");
    let own = "/v1/keys/self/regenerate".to_string();
    let admin = r.admin_token.clone();

    let refused = [
        // A service reaches itself through `self` and its own children only.
        (&owner, of(&owner_id), 404),
        (&owner, of(&other_id), 404),
        (&owner, of(&foreign_id), 404),
        (&owner, of("unknown"), 404),
        // A child key regenerates nothing, not even itself.
        (&child, own.clone(), 403),
        (&child, of(&child_id), 403),
        (&child, of(&sibling_id), 403),
        (&child, of(&owner_id), 403),
        // Without the permission, a caller does not learn what exists.
        (&plain, own.clone(), 403),
        (&plain, of(&plain_id), 403),
        (&plain, of(&owner_id), 403),
        (&plain, of("unknown"), 403),
        // Each surface takes its own credential.
        (&admin, own.clone(), 401),
        (&admin, of(&child_id), 401),
        (&owner, admin_of(&owner_id), 401),
        (&owner, admin_of(&child_id), 401),
        (&admin, admin_of("unknown"), 404),
    ];
    for (caller, path, want) in &refused {
        let (status, body) = regenerate(r, path, caller).await;
        assert_eq!(status, *want, "{path}: {body}");
        assert!(body["token"].is_null());
    }
    for token in all {
        assert_eq!(accepts(r, token).await, 200, "a refusal changes no key");
    }

    // Permission withdrawn: the service and its children keep their secrets
    // and only the administrator can replace them.
    patch_key(
        r,
        &owner_id,
        serde_json::json!({"can_create_children": false}),
    )
    .await;
    for path in [own.clone(), of(&child_id), of("unknown")] {
        assert_eq!(regenerate(r, &path, &owner).await.0, 403, "{path}");
    }
    assert_eq!(accepts(r, &owner).await, 200);
    assert_eq!(accepts(r, &child).await, 200);
    let child_2 = replace_secret(r, &child_id).await;
    let owner_2 = replace_secret(r, &owner_id).await;
    for (old, new) in [(&child, &child_2), (&owner, &owner_2)] {
        assert_eq!(accepts(r, old).await, 401);
        assert_eq!(accepts(r, new).await, 200);
    }

    // Disabled caller, and child of a disabled parent: 403. Replaced: 401.
    let off = serde_json::json!({"can_create_children": true, "disabled": true});
    patch_key(r, &owner_id, off).await;
    for (caller, want) in [(&owner_2, 403), (&child_2, 403), (&owner, 401)] {
        for path in [own.clone(), of(&child_id)] {
            assert_eq!(regenerate(r, &path, caller).await.0, want, "{path}");
        }
    }

    // The administrator may regenerate a disabled key; it stays disabled.
    let owner_3 = replace_secret(r, &owner_id).await;
    assert_eq!(accepts(r, &owner_3).await, 403);
    assert_eq!(accepts(r, &owner_2).await, 401);
    patch_key(r, &owner_id, serde_json::json!({"disabled": false})).await;
    assert_eq!(accepts(r, &owner_3).await, 200);

    // So may a service, for its disabled child.
    patch_key(r, &child_id, serde_json::json!({"disabled": true})).await;
    let (status, body) = regenerate(r, &of(&child_id), &owner_3).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["disabled"], true);
    let child_3 = body["token"].as_str().unwrap();
    assert_eq!(accepts(r, child_3).await, 403);
    assert_eq!(accepts(r, &child_2).await, 401);

    // A deleted caller is unknown.
    let path = format!("/admin/tokens/{other_id}");
    let (status, _) = r.admin(reqwest::Method::DELETE, &path, None).await;
    assert_eq!(status, 204);
    assert_eq!(regenerate(r, &own, &other).await.0, 401);
}

#[tokio::test]
async fn a_regenerated_secret_is_shown_once() {
    let router = TestRouter::start("").await;
    let r = &router;
    let limits = serde_json::json!({
        "name": "owner", "can_create_children": true, "credit_limit": 5.0,
        "credit_limit_reset": "monthly", "token_limit": 100, "token_limit_reset": "daily",
    });
    let (mut owner, owner_id) = admin_key(r, limits).await;
    let (mut child, child_id) = child_key(r, &owner).await;
    let admin = r.admin_token.clone();
    let mut secrets = vec![owner.clone(), child.clone()];
    let mut last_date = String::new();

    // (route, the child rather than the owner, children the owner has)
    let steps = [
        ("self", false, 1),
        ("admin-owner", false, 2),
        ("child", true, 0),
        ("admin-child", true, 0),
    ];
    for (route, is_child, children) in steps {
        if route == "admin-owner" {
            child_key(r, &owner).await;
        }
        let id = if is_child { &child_id } else { &owner_id };
        let detail = format!("/admin/tokens/{id}");
        let get = reqwest::Method::GET;
        let before = r.admin(get.clone(), &detail, None).await.1;
        let (path, caller) = match route {
            "self" => ("/v1/keys/self/regenerate".to_string(), &owner),
            "child" => (format!("/v1/keys/{id}/regenerate"), &owner),
            _ => (format!("{detail}/regenerate"), &admin),
        };
        let req = r.client.post(r.url(&path)).bearer_auth(caller);
        let resp = req.send().await.unwrap();
        assert_eq!(resp.status(), 200, "{route}");
        assert_eq!(resp.headers()["cache-control"], "no-store", "{route}");
        let body: serde_json::Value = resp.json().await.unwrap();

        // Exactly the record as it was, but for the date.
        let after = r.admin(get, &detail, None).await.1;
        for (field, value) in body.as_object().unwrap() {
            match field.as_str() {
                "token" | "warnings" => assert!(after[field].is_null(), "{field}"),
                "secret_regenerated_at" => {
                    let date = value.as_str().unwrap().to_string();
                    assert!(date.ends_with('Z'), "{date}");
                    assert!(date > last_date, "{date} after {last_date}");
                    assert_ne!(before[field], *value);
                    assert_eq!(after[field], *value);
                    last_date = date;
                }
                _ => {
                    assert_eq!(before[field], *value, "{field}");
                    assert_eq!(after[field], *value, "{field}");
                }
            }
        }

        let message = match children {
            0 => None,
            1 => Some("1 child key was not changed and keeps its current secret."),
            _ => Some("2 child keys were not changed and keep their current secrets."),
        };
        let warnings = message.map_or_else(
            || serde_json::json!([]),
            |message| {
                serde_json::json!([{
                    "code": "child_keys_unchanged",
                    "child_count": children,
                    "message": message,
                }])
            },
        );
        assert_eq!(body["warnings"], warnings, "{route}");

        let new = body["token"].as_str().unwrap().to_string();
        let old = std::mem::replace(if is_child { &mut child } else { &mut owner }, new.clone());
        assert_eq!(accepts(r, &old).await, 401, "{route}");
        assert_eq!(accepts(r, &new).await, 200, "{route}");
        assert_eq!(accepts(r, &child).await, 200, "children keep working");
        secrets.push(new);
    }

    // No other response carries a secret or a hash.
    let child_path = format!("/v1/keys/{child_id}");
    let admin_path = format!("/admin/tokens/{owner_id}");
    for (method, path, token) in [
        ("GET", "/v1/keys", &owner),
        ("GET", child_path.as_str(), &owner),
        ("PATCH", child_path.as_str(), &owner),
        ("GET", "/admin/tokens", &admin),
        ("GET", admin_path.as_str(), &admin),
        ("PATCH", admin_path.as_str(), &admin),
    ] {
        let req = r.client.request(method.parse().unwrap(), r.url(path));
        let req = req.bearer_auth(token);
        let req = if method == "PATCH" {
            req.json(&serde_json::json!({"name": "renamed"}))
        } else {
            req
        };
        let resp = req.send().await.unwrap();
        assert_eq!(resp.status(), 200, "{method} {path}");
        let text = resp.text().await.unwrap();
        assert!(text.contains("\"secret_regenerated_at\":\"20"), "{text}");
        assert!(!text.contains("\"token\""), "{method} {path}");
        for secret in &secrets {
            assert!(!text.contains(secret.as_str()), "{method} {path}");
            let hash = hex::encode(shiso_router::tokens::hash_token(secret));
            assert!(!text.contains(&hash), "{method} {path}");
        }
    }
}

#[tokio::test]
async fn simultaneous_regenerations_leave_one_secret() {
    let router = TestRouter::start("").await;
    let r = &router;
    let own = "/v1/keys/self/regenerate";
    let (mut owner, owner_id) = admin_key(r, service("owner")).await;
    for round in 0..25 {
        let (a, b) = tokio::join!(regenerate(r, own, &owner), regenerate(r, own, &owner));
        let mut statuses = [a.0, b.0];
        statuses.sort_unstable();
        assert_eq!(statuses, [200, 401], "round {round}");
        let won = if a.0 == 200 { a.1 } else { b.1 };
        assert_eq!(accepts(r, &owner).await, 401);
        owner = won["token"].as_str().unwrap().to_string();
        assert_eq!(accepts(r, &owner).await, 200);
    }

    for round in 0..25 {
        let (a, b) = tokio::join!(replace_secret(r, &owner_id), replace_secret(r, &owner_id));
        let mut statuses = [accepts(r, &a).await, accepts(r, &b).await];
        statuses.sort_unstable();
        assert_eq!(statuses, [200, 401], "round {round}");
        assert_eq!(accepts(r, &owner).await, 401);
        owner = if accepts(r, &a).await == 200 { a } else { b };
    }

    // An overlapping edit, either way round, undoes neither change.
    for round in 0..25 {
        let name = format!("round-{round}");
        let patch = serde_json::json!({"name": name});
        let (new, ()) = tokio::join!(replace_secret(r, &owner_id), patch_key(r, &owner_id, patch));
        assert_eq!(accepts(r, &owner).await, 401);
        assert_eq!(accepts(r, &new).await, 200);
        let record = r.state.token_cache.get_by_id(&owner_id).unwrap();
        assert_eq!(record.name, name);
        let stored = r.state.db.get(&owner_id).unwrap().unwrap();
        assert_eq!(record.secret_regenerated_at, stored.secret_regenerated_at);
        owner = new;
    }
}

#[tokio::test]
async fn regeneration_survives_a_restart() {
    let router = TestRouter::start("").await;
    let r = &router;
    let (first, owner_id) = admin_key(r, service("owner")).await;
    let (child, child_id) = child_key(r, &first).await;
    let second = replace_secret(r, &owner_id).await;
    let (status, body) = regenerate(r, "/v1/keys/self/regenerate", &second).await;
    assert_eq!(status, 200);
    let latest = body["token"].as_str().unwrap();

    // What a new process loads from the same file.
    let entries = Db::open(&r.sqlite_path).unwrap().load_all().unwrap();
    assert_eq!(entries.len(), 2);
    let cache = shiso_router::tokens::TokenCache::new(entries);
    let get = |token: &str| cache.get(&shiso_router::tokens::hash_token(token));
    assert!(get(&first).is_none());
    assert!(get(&second).is_none());
    let owner = get(latest).unwrap();
    assert_eq!(owner.id, owner_id);
    let date = body["secret_regenerated_at"].as_str();
    assert_eq!(owner.secret_regenerated_at.as_deref(), date);
    let child = get(&child).unwrap();
    assert_eq!(child.id, child_id);
    assert_eq!(child.parent_id.as_ref(), Some(&owner_id));
    assert_eq!(child.secret_regenerated_at, None);
}

#[tokio::test]
async fn a_spent_budget_and_its_history_outlive_the_secret() {
    let mock = slow_backend(0).await;
    let config = backend_toml("b1", &mock.uri(), "k")
        + "[[models]]\nname = \"gpt-test\"\n[[models.targets]]\nbackend = \"b1\"\n";
    let router = TestRouter::start(&config).await;
    let r = &router;
    // Two tokens a request: one by the owner and one by its child spend it.
    let limited = serde_json::json!({
        "name": "owner", "can_create_children": true, "token_limit": 4,
    });
    let (owner, owner_id) = admin_key(r, limited).await;
    let (child, _) = child_key(r, &owner).await;
    for (n, token) in [(1, &owner), (2, &child)] {
        let resp = post_json(r, token, "/v1/chat/completions", CHAT_BODY).await;
        assert_eq!(resp.status(), 200);
        resp.bytes().await.unwrap();
        r.wait_for_logs(n).await;
    }
    let chat = async |token: &str| {
        let resp = post_json(r, token, "/v1/chat/completions", CHAT_BODY).await;
        resp.status().as_u16()
    };
    assert_eq!(chat(&owner).await, 429);
    let logs = r.wait_for_logs(3).await;
    let detail = format!("/admin/tokens/{owner_id}");
    let get = reqwest::Method::GET;
    let before = r.admin(get.clone(), &detail, None).await.1;
    let usage = "/v1/keys/usage?group_by=token";
    let (_, totals) = call(r, get.clone(), usage, &owner).await;

    // Key routes check no budget, so a spent key can still be replaced.
    let (status, body) = regenerate(r, "/v1/keys/self/regenerate", &owner).await;
    assert_eq!(status, 200, "{body}");
    let new = body["token"].as_str().unwrap();

    assert_eq!(r.read_logs(), logs, "no row is changed or added");
    let after = r.admin(get.clone(), &detail, None).await.1;
    for field in ["usage", "children_usage", "children", "token_limit"] {
        assert!(!before[field].is_null(), "{field}");
        assert_eq!(after[field], before[field], "{field}");
    }
    assert_eq!(call(r, get, usage, new).await.1, totals);
    assert_eq!(chat(&owner).await, 401);
    assert_eq!(chat(new).await, 429, "the budget is still spent");
    assert_eq!(chat(&child).await, 429, "and still shared with the child");
}

#[tokio::test]
async fn regeneration_with_a_separate_admin_listener() {
    let (router, admin_addr) = TestRouter::start_with_admin_listener("").await;
    let r = &router;
    let admin = |path: &str| {
        let req = r.client.post(format!("http://{admin_addr}{path}"));
        req.bearer_auth(&r.admin_token)
    };
    let resp = admin("/admin/tokens").json(&service("owner")).send();
    let (owner, id) = secret_and_id(&resp.await.unwrap().json().await.unwrap());
    let admin_path = format!("/admin/tokens/{id}/regenerate");
    let own = "/v1/keys/self/regenerate";

    // Each route exists on its own listener only.
    assert_eq!(regenerate(r, &admin_path, &r.admin_token).await.0, 404);
    let req = r.client.post(format!("http://{admin_addr}{own}"));
    let resp = req.bearer_auth(&owner).send().await.unwrap();
    assert_eq!(resp.status(), 404);
    let req = r.client.post(format!("http://{admin_addr}{admin_path}"));
    let resp = req.bearer_auth(&owner).send().await.unwrap();
    assert_eq!(resp.status(), 401);
    assert_eq!(accepts(r, &owner).await, 200);

    // A change on either one holds on the main listener at once.
    let resp = admin(&admin_path).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let (second, _) = secret_and_id(&resp.json().await.unwrap());
    assert_eq!(accepts(r, &owner).await, 401);
    let (status, body) = regenerate(r, own, &second).await;
    assert_eq!(status, 200);
    assert_eq!(accepts(r, &second).await, 401);
    assert_eq!(accepts(r, body["token"].as_str().unwrap()).await, 200);
}
