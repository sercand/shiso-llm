use std::collections::VecDeque;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Extension;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::Response;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use url::Url;
use uuid::Uuid;

use crate::active::ActiveGuard;
use crate::balancer::{Backend, BilledUsage, RouteQos, Target};
use crate::catalog::{ImageApi, OnShedWithoutFallback};
use crate::config::BackendKind;
use crate::conversation::derive_session_uuid;
use crate::error::AppError;
use crate::fal::{self, FalOp};
use crate::image_inputs::ImageInputs;
use crate::logging::{LogRow, LogSink};
use crate::multipart;
use crate::providers::{
    AuthContext, FailureClass, ProviderConfig, ProviderDriver, join_v1_url, poll_backend_budget,
    session_uuid,
};
use crate::runware::{self, Progress};
use crate::sched::SlotGuard;
use crate::state::AppState;
use crate::tee::{Dialect, LogContext, TeeDesc, TeeStream, UsageAccumulator};
use crate::tokens::KeyRecord;
use crate::trace::Tracer;

/// Maximum number of bytes read from a non-2xx upstream response body to pass
/// to [`ProviderDriver::classify_error`]. Remaining bytes are chained back
/// into the relayed response stream untouched if the response is returned to
/// the client.
const ERROR_BODY_CAP: usize = 64 * 1024;

/// Inbound headers that name the client's session, in precedence order: the
/// router's own spellings, then the ones coding agents send natively.
const SESSION_HEADERS: [&str; 5] = [
    "x-session-id",
    "session_id",
    "x-opencode-session",
    "x-claude-code-session-id",
    "session-id",
];

/// Session affinity hints extracted from inbound request headers and JSON body.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct SessionHint {
    /// Client-supplied session key (first non-empty header or body field).
    pub session_key: Option<String>,
    /// Previous response ID on `/v1/responses` endpoints, used to look up the
    /// pinned backend in `ProviderRuntime`.
    pub previous_response_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ConversationField {
    Id(String),
    Obj {
        #[serde(default)]
        id: Option<String>,
    },
    Other(serde::de::IgnoredAny),
}

impl ConversationField {
    fn into_id(self) -> Option<String> {
        match self {
            Self::Id(s) => Some(s),
            Self::Obj { id } => id,
            Self::Other(_) => None,
        }
    }
}

#[derive(Deserialize)]
struct SessionMetadataProbe {
    #[serde(default)]
    user_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SessionMetadataField {
    Obj(SessionMetadataProbe),
    Other(serde::de::IgnoredAny),
}

impl SessionMetadataField {
    fn into_user_id(self) -> Option<String> {
        match self {
            Self::Obj(m) => m.user_id,
            Self::Other(_) => None,
        }
    }
}

/// Lightweight probe for session affinity fields so large prompts or base64
/// image arrays are skipped by serde without materializing a JSON DOM.
#[derive(Deserialize, Default)]
struct SessionBodyProbe {
    #[serde(default)]
    prompt_cache_key: Option<String>,
    #[serde(default)]
    conversation: Option<ConversationField>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    metadata: Option<SessionMetadataField>,
}

/// Extracts session affinity hints from inbound HTTP headers and optional
/// raw JSON request body, following the precedence order:
/// 1. HTTP headers, in the order of [`SESSION_HEADERS`]
/// 2. `/v1/responses` & `/v1/responses/input_tokens`: `prompt_cache_key`,
///    `conversation`, and `previous_response_id`
/// 3. `/v1/messages` & `/v1/messages/count_tokens`: `metadata.user_id`
/// 4. `/v1/chat/completions`: `prompt_cache_key`, `session_id`
///
/// On non-`/v1/responses` endpoints, body parsing is skipped completely when
/// HTTP headers already provide `session_key`.
pub(crate) fn extract_session_hint(
    headers: &HeaderMap,
    path: &str,
    json_body: Option<&[u8]>,
) -> SessionHint {
    let header_str = |name: &str| -> Option<String> {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let clean_str = |s: Option<String>| -> Option<String> {
        s.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
    };

    let mut session_key = SESSION_HEADERS.into_iter().find_map(header_str);
    let mut previous_response_id = None;

    let is_responses = matches!(path, "/v1/responses" | "/v1/responses/input_tokens");
    let wants_body = is_responses
        || (session_key.is_none()
            && matches!(
                path,
                "/v1/messages" | "/v1/messages/count_tokens" | "/v1/chat/completions"
            ));

    if wants_body
        && let Some(raw) = json_body
        && let Ok(body) = serde_json::from_slice::<SessionBodyProbe>(raw)
    {
        match path {
            "/v1/responses" | "/v1/responses/input_tokens" => {
                if session_key.is_none() {
                    session_key = clean_str(body.prompt_cache_key).or_else(|| {
                        clean_str(body.conversation.and_then(ConversationField::into_id))
                    });
                }
                previous_response_id = clean_str(body.previous_response_id);
            }
            "/v1/messages" | "/v1/messages/count_tokens" if session_key.is_none() => {
                session_key = clean_str(body.metadata.and_then(SessionMetadataField::into_user_id));
            }
            "/v1/chat/completions" if session_key.is_none() => {
                session_key =
                    clean_str(body.prompt_cache_key).or_else(|| clean_str(body.session_id));
            }
            _ => {}
        }
    }

    SessionHint {
        session_key,
        previous_response_id,
    }
}

/// Minimal probe: routing needs `model` (and `stream` for usage injection),
/// and the scheduler needs whatever generated-token limit the client asked
/// for. Every other field is skipped by serde without being materialized,
/// so the probe stays cheap.
#[derive(Deserialize)]
struct ModelProbe {
    model: String,
    #[serde(default)]
    stream: Option<bool>,
    /// `/v1/chat/completions` (deprecated spelling) and `/v1/messages`.
    #[serde(default)]
    max_tokens: Option<i64>,
    /// `/v1/chat/completions`, current spelling.
    #[serde(default)]
    max_completion_tokens: Option<i64>,
    /// `/v1/responses`.
    #[serde(default)]
    max_output_tokens: Option<i64>,
}

impl ModelProbe {
    /// The client's own ceiling on generated tokens, whichever endpoint it
    /// spelled it for. `None` means it asked for no limit.
    fn requested_tokens(&self) -> Option<i64> {
        self.max_completion_tokens
            .or(self.max_output_tokens)
            .or(self.max_tokens)
            .filter(|n| *n > 0)
    }
}

/// Reads the routing fields out of the request body. Every endpoint takes
/// JSON except `/v1/audio/transcriptions`, which is a multipart form with
/// the audio file beside `model`/`stream`; for a form, the byte range of
/// the `model` value comes back too, so a rename can be spliced in without
/// re-encoding the audio.
fn probe_body(
    path: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<(ModelProbe, Option<Range<usize>>), AppError> {
    // Transcriptions are always a form. An image edit is a form when its
    // content type says so (the reference pictures ride as files) and JSON
    // otherwise (they ride as data URLs); every other route is JSON.
    let form_edit = path.ends_with("/v1/images/edits")
        && headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(multipart::boundary)
            .is_some();
    if Dialect::for_path(path) != Dialect::OpenAiTranscriptions && !form_edit {
        let probe = serde_json::from_slice(body).map_err(|_| {
            AppError::BadRequest("request body must be JSON with a `model` field".into())
        })?;
        return Ok((probe, None));
    }
    let bad = || {
        AppError::BadRequest("request body must be multipart/form-data with a `model` field".into())
    };
    let boundary = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(multipart::boundary)
        .ok_or_else(bad)?;
    let form = multipart::probe(body, boundary).ok_or_else(bad)?;
    let (Some(model), Some(span)) = (form.model, form.model_span) else {
        return Err(bad());
    };
    let probe = ModelProbe {
        model,
        stream: form.stream,
        max_tokens: None,
        max_completion_tokens: None,
        max_output_tokens: None,
    };
    Ok((probe, Some(span)))
}

/// Overrides for a proxy call made in-process rather than over the wire —
/// today only the admin chat console's. Requests that arrive through the
/// router's own routes never carry one.
#[derive(Clone, Debug)]
pub(crate) struct Dispatch {
    /// Send only to this backend's targets, with no failover to the rest:
    /// a console test of one provider has to surface that provider's
    /// failure rather than quietly succeeding somewhere else.
    pub pin_backend: String,
    /// Id to give the request-log row, so the caller can read the row back
    /// once the async writer has stored it.
    pub row_id: String,
}

pub(crate) async fn proxy_handler(
    State(state): State<AppState>,
    Extension(key): Extension<Arc<KeyRecord>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, AppError> {
    proxy_request(ProxyRequestDesc {
        state,
        key,
        method,
        uri,
        headers,
        body,
        dispatch: None,
    })
    .await
}

/// Description of a request to be proxied.
pub(crate) struct ProxyRequestDesc {
    pub(crate) state: AppState,
    pub(crate) key: Arc<KeyRecord>,
    pub(crate) method: Method,
    pub(crate) uri: Uri,
    pub(crate) headers: HeaderMap,
    pub(crate) body: Bytes,
    pub(crate) dispatch: Option<Dispatch>,
}

/// The proxy path itself. `proxy_handler` is the axum entry point; the
/// admin console calls this directly with a `Dispatch` so its test traffic
/// goes through exactly the same routing, failover, teeing and logging as
/// a real client request.
pub(crate) async fn proxy_request(desc: ProxyRequestDesc) -> Result<Response, AppError> {
    let ProxyRequestDesc {
        state,
        key,
        method,
        uri,
        headers,
        body,
        dispatch,
    } = desc;
    // into their canonical `/v1` form here, so everything downstream —
    // dialect detection, `required_kind`, the logged path — sees one
    // spelling per endpoint.
    let path = canonical_path(uri.path()).to_string();
    let started = Instant::now();

    // `X-Debug: trace` prints the whole exchange to stdout. Set up before
    // the body probe so a malformed body is traceable too; the tracer's id
    // becomes the log row id so a trace maps to a stored log entry.
    let tracer = Tracer::from_headers(&headers);
    if let Some(t) = &tracer {
        t.client_request(method.as_str(), uri.path(), &path, &headers, &body);
    }

    // Body-parse failures are not logged: there is no model to attribute
    // the request to. Everything after this point produces a log row.
    let (probe, form_model) = probe_body(&path, &headers, &body).inspect_err(|err| {
        if let Some(t) = &tracer {
            t.event("rejected", &err.to_string());
        }
    })?;

    let mut row = LogRow::new(key.id.clone(), probe.model.clone(), path.clone());
    row.parent_token_id = key.parent_id.clone();
    // Fail closed if the parent was deleted or disabled between auth and here.
    let parent = match key.parent_id.as_deref() {
        Some(pid) => match state.token_cache.get_by_id(pid) {
            Some(p) if !p.disabled => Some(p),
            _ => {
                let err = AppError::Forbidden("parent API key is disabled".into());
                return Err(reject(&state, row, started, err, tracer.as_deref()));
            }
        },
        None => None,
    };
    if let Some(t) = &tracer {
        row.id = t.id().to_string();
    }
    // A caller-supplied id wins over the tracer's: it is what the console
    // hands back to the UI to look the finished row up with.
    if let Some(d) = &dispatch {
        row.id = d.row_id.clone();
    }

    // One snapshot for the whole request: a concurrent admin catalog edit
    // cannot change the route out from under a failover loop.
    let routing = state.routing();
    let Some(route) = routing.routes.get(&probe.model) else {
        let err = AppError::UnknownModel(probe.model.clone());
        return Err(reject(&state, row, started, err, tracer.as_deref()));
    };

    // An alias resolves to its model's canonical name here, and everything
    // downstream — the allowlist, the log row, the name sent upstream —
    // works from that, so aliases are synonyms and never a second identity.
    let model = route.name.as_str();
    // The effective tier is the operator's choice when this key forces flex
    // for this model, and the client's hint otherwise. Recording it after
    // alias resolution means the log matches the canonical model.
    let force_flex =
        key.forces_flex(model) || parent.as_ref().is_some_and(|p| p.forces_flex(model));
    row.service_tier = if force_flex {
        Some("flex".to_string())
    } else {
        service_tier(&headers)
    };
    // Absent a target rename, a request that came in under an alias is
    // still forwarded as the canonical model name: the backend has never
    // heard of the alias.
    let alias_rename = (model != probe.model).then_some(model);
    if alias_rename.is_some() {
        row.model = model.to_string();
    }

    // Enter the in-flight registry here rather than at dispatch: the case
    // the logs page's active panel exists for is a request parked waiting
    // on a device lease, which happens below and would otherwise be
    // invisible. Registering before the pre-dispatch checks costs one map
    // insert on a request that is about to be rejected, and in exchange the
    // guard covers the request's whole post-routing life. Every path from
    // here drops it on the way out; only the relaying path hands it to the
    // tee, which holds it for the life of the response.
    let active = state.active.register(&row, &key.name);

    let model_allowed = key.allows_model(model, route.private)
        && parent
            .as_ref()
            .is_none_or(|p| p.allows_model(model, route.private));
    if !model_allowed {
        // A private model the key does not name must be indistinguishable
        // from an unknown one: a 403 would confirm that it exists.
        let err = if route.private {
            AppError::UnknownModel(probe.model.clone())
        } else {
            AppError::Forbidden(format!(
                "model {:?} is not allowed for this API key",
                probe.model
            ))
        };
        return Err(reject(&state, row, started, err, tracer.as_deref()));
    }

    let now = time::OffsetDateTime::now_utc();
    if let Err(err) = state.usage_tracker.check(&key, now) {
        return Err(reject(&state, row, started, err, tracer.as_deref()));
    }
    if let Some(p) = &parent
        && let Err(err) = state.usage_tracker.check(p, now)
    {
        return Err(reject(&state, row, started, err, tracer.as_deref()));
    }

    // The endpoint fixes the wire format; only targets whose backend
    // speaks it are eligible (a route may mix kinds to serve the same
    // model name on both APIs).
    let kind = required_kind(&path);

    // Extract session affinity hints from headers and (when needed) a
    // lightweight streaming probe of the JSON body, then resolve any pinned
    // backend in ProviderRuntime.
    let session_hint = extract_session_hint(
        &headers,
        &path,
        form_model.is_none().then_some(body.as_ref()),
    );
    let now_inst = Instant::now();
    let mut session_key = session_hint.session_key;
    let mut pinned_backend = session_key
        .as_deref()
        .and_then(|k| state.runtime.lookup_session(model, k, now_inst));
    if pinned_backend.is_none()
        && let Some(prev_id) = session_hint.previous_response_id.as_deref()
        && let Some((resp_backend, resp_session)) = state.runtime.lookup_response(prev_id, now_inst)
    {
        pinned_backend = Some(resp_backend);
        if session_key.is_none() {
            session_key = resp_session;
        }
    }
    let resolved_uuid = session_uuid(session_key.as_deref());
    // Derived at most once, and only if a provider that needs it is reached:
    // it costs a full parse of the body. Deliberately not a `session_key`,
    // which would make every sessionless client sticky on every provider.
    let mut derived_session: Option<Option<Uuid>> = None;

    let (primary_candidates, fallback_candidates, skipped) = match &dispatch {
        Some(d) => (
            route.targets_on(&d.pin_backend, kind),
            Vec::new(),
            Vec::new(),
        ),
        None => {
            let primary = route.candidates_prioritized(kind, pinned_backend.as_deref(), |b| {
                state.runtime.eligibility(b, now_inst)
            });
            let fallback = route
                .fallback_candidates_prioritized(kind, |b| state.runtime.eligibility(b, now_inst));
            let mut skipped = primary.skipped;
            skipped.extend(fallback.skipped);
            (primary.attempts, fallback.attempts, skipped)
        }
    };
    if primary_candidates.is_empty() && fallback_candidates.is_empty() {
        let err = if !skipped.is_empty() {
            let reasons: Vec<String> = skipped
                .iter()
                .map(|(name, reason)| format!("{name} ({reason})"))
                .collect();
            AppError::ServiceUnavailable(format!(
                "no eligible backend for model {:?}: {}",
                probe.model,
                reasons.join(", ")
            ))
        } else {
            AppError::NoBackendForEndpoint(match &dispatch {
                Some(d) => format!(
                    "model {:?} has no target on backend {:?} serving {path}",
                    probe.model, d.pin_backend
                ),
                None => format!("model {:?} has no backend serving {path}", probe.model),
            })
        };
        return Err(reject(&state, row, started, err, tracer.as_deref()));
    }

    let streaming = probe.stream == Some(true);
    // One dialect for the whole request: it decides which field carries the
    // generated-token limit as well as how the response is parsed.
    let dialect = Dialect::for_path(&path);
    let requested_tokens = probe.requested_tokens();
    // The slot rides along with the held response: relaying its body still
    // reads from the upstream connection, so the backend is not free until
    // that is done.
    let mut last_failed: Option<(UpstreamResponse, usize, SlotGuard)> = None;
    let mut last_err: Option<String> = None;
    let mut attempt_notes: Vec<String> = Vec::new();
    for (name, reason) in &skipped {
        attempt_notes.push(format!("{name}: skipped ({reason})"));
    }

    // Admission control, evaluated per-candidate when a grouped target is
    // reached so a session-pinned remote target at index 0 is attempted
    // before checking a grouped target's queue. The console's pinned
    // dispatch deliberately opts out: a setup test waits however long it
    // has to rather than quietly reporting the fallback's behavior.
    let deadline = dispatch
        .is_none()
        .then(|| deadline_ms(&headers, &route.qos))
        .flatten();

    // A route can be fallback-only for *this endpoint* (e.g. normal targets
    // speak the other wire format, or all primary targets were excluded).
    // Serving from the fallback beats a 404/503.
    let (mut queue, mut pending_fallbacks): (VecDeque<usize>, Option<Vec<usize>>) =
        if primary_candidates.is_empty() {
            (fallback_candidates.into(), None)
        } else {
            let pending = (!fallback_candidates.is_empty()).then_some(fallback_candidates);
            (primary_candidates.into(), pending)
        };
    let mut shed: Vec<usize> = Vec::new();
    // Once a device has told us it is too busy, its other members will say
    // the same thing — they contend for the same lease, so shedding from
    // moe-local to dense-local would be pointless.
    let mut shed_groups: Vec<String> = Vec::new();
    let mut attempted_any = false;
    let mut replaying_shed = false;

    // Failover is safe: nothing is sent to the client until an upstream
    // responds, and the status line arrives before any body bytes. Once a
    // response head has been relayed the stream is committed — a mid-stream
    // upstream failure terminates the client stream (and is logged), it
    // can never retry.
    loop {
        let Some(idx) = queue.pop_front() else {
            if !attempted_any && !shed.is_empty() && !replaying_shed {
                match route.qos.on_shed_without_fallback {
                    // Silently dropping the deadline would make it a lie, so the
                    // operator chose which way to break the promise.
                    OnShedWithoutFallback::Wait => {
                        attempt_notes.push("no fallback target; waiting past the deadline".into());
                        replaying_shed = true;
                        queue.extend(std::mem::take(&mut shed));
                        continue;
                    }
                    OnShedWithoutFallback::Error => {
                        let err = AppError::DeadlineExceeded(format!(
                            "model {:?} would exceed its {}ms wait deadline and has no fallback target",
                            probe.model,
                            deadline.unwrap_or(0)
                        ));
                        if !attempt_notes.is_empty() {
                            row.error = Some(attempt_notes.join("; "));
                        }
                        return Err(reject(&state, row, started, err, tracer.as_deref()));
                    }
                }
            }
            break;
        };

        let target = &route.targets[idx];
        let backend = &target.backend;

        if !replaying_shed && let (Some(deadline), Some(group)) = (deadline, backend.lease_group())
        {
            if shed_groups.iter().any(|g| g == group) {
                shed.push(idx);
                if let Some(fb) = pending_fallbacks.take() {
                    queue.extend(fb);
                }
                continue;
            }
            let est = state.scheduler.est_drain_ms(backend, requested_tokens);
            let wait = state.scheduler.predicted_wait_ms(backend, est).await;
            if wait > deadline {
                tracing::debug!(
                    backend = %backend.name, model = %model, wait, deadline,
                    "shedding: predicted wait exceeds the deadline"
                );
                if let Some(t) = &tracer {
                    t.event(
                        "shedding",
                        &format!("{}: predicted wait {wait}ms > {deadline}ms", backend.name),
                    );
                }
                // Recorded through the same attempt_notes -> row.error
                // channel failover reasons already use, so it shows up in
                // the existing logs UI with no schema change.
                attempt_notes.push(format!(
                    "{}: shed, predicted wait {wait}ms > {deadline}ms deadline",
                    backend.name
                ));
                shed_groups.push(group.to_string());
                shed.push(idx);
                if let Some(fb) = pending_fallbacks.take() {
                    queue.extend(fb);
                }
                continue;
            }
        }

        attempted_any = true;
        // Re-recorded per attempt: after a failover the panel must name the
        // backend now being waited on, not the one that failed.
        active.set_attempt(&backend.name);

        // Streaming OpenAI-style requests get stream_options.include_usage
        // injected (unless opted out per backend) so usage is observable;
        // the resulting extra final usage chunk passes through to the
        // client. Anthropic and Responses streams always carry usage.
        let inject = streaming && backend.inject_usage && path.ends_with("/v1/chat/completions");

        let rename = target.rename.as_deref().or(alias_rename);
        // Only a target on a grouped backend is clamped: a remote fallback
        // has no device to protect and gets the client's own value.
        let clamp_tokens = backend
            .is_grouped()
            .then_some(backend.max_tokens_cap)
            .flatten();
        // A fal or Runware target answers in its own shape; `reshape`
        // records that the response must be converted back, and how.
        let mut reshape: Option<Reshape> = None;
        let mut direct_url: Option<Url> = None;
        let driver = backend.provider_type.driver();
        let derived_uuid = if session_key.is_none() && driver.derives_conversation_session() {
            *derived_session
                .get_or_insert_with(|| derive_session_uuid(&key.id, model, &path, body.as_ref()))
        } else {
            None
        };
        let needs_decoration = driver.needs_body_decoration(&backend.provider_config, &path);
        let converts_images = matches!(target.image_api, ImageApi::Fal | ImageApi::Runware)
            && matches!(
                path.as_str(),
                "/v1/images" | "/v1/images/generations" | "/v1/images/edits"
            );
        if converts_images && form_model.is_some() {
            let e = AppError::BadRequest(
                "this model takes JSON image requests, not multipart; send images as image_url"
                    .into(),
            );
            return Err(reject(&state, row, started, e, tracer.as_deref()));
        }
        let (upstream_path, out_body) = if converts_images && target.image_api == ImageApi::Runware
        {
            // Runware names the model in the task, by its own id; the
            // target's `model` is where the operator writes it.
            let model_id = rename.unwrap_or(probe.model.as_str());
            let task = Uuid::new_v4();
            let rw = match runware::convert_request(&path, &body, model_id, task) {
                Ok(r) => r,
                Err(e) => return Err(reject(&state, row, started, e, tracer.as_deref())),
            };
            // One endpoint serves every task: the base URL itself.
            direct_url = Some(
                target
                    .url
                    .clone()
                    .unwrap_or_else(|| backend.base_url_for(kind).clone()),
            );
            reshape = Some(Reshape::Runware {
                want_b64: rw.want_b64,
                task,
                poll_headers: HeaderMap::new(),
            });
            (path.as_str(), rw.body)
        } else if converts_images {
            let fal = match fal::convert_request(&path, &body) {
                Ok(f) => f,
                Err(e) => return Err(reject(&state, row, started, e, tracer.as_deref())),
            };
            let endpoint = match fal.op {
                FalOp::Generate => target.url.clone(),
                FalOp::Edit => target.edit_url.clone(),
            };
            let Some(endpoint) = endpoint else {
                let e = AppError::BadRequest(format!(
                    "model {:?} has no edit endpoint on backend {:?}; send a request without input images",
                    probe.model, backend.name
                ));
                return Err(reject(&state, row, started, e, tracer.as_deref()));
            };
            reshape = Some(Reshape::Fal {
                want_b64: fal.want_b64,
            });
            direct_url = Some(endpoint);
            (path.as_str(), fal.body)
        } else if path == "/v1/images" && target.image_api == ImageApi::Openai {
            match convert_openrouter_image_to_openai(&body, rename) {
                Ok((converted_path, converted_body)) => (converted_path, converted_body),
                Err(e) => return Err(reject(&state, row, started, e, tracer.as_deref())),
            }
        } else {
            let edits = BodyEdits {
                rename,
                inject_usage: inject,
                clamp_tokens,
                force_flex,
                dialect,
                form_model: form_model.clone(),
                decorate: needs_decoration.then_some((
                    driver,
                    &backend.provider_config,
                    resolved_uuid,
                )),
            };
            let b = match prepare_body(&body, &edits) {
                Ok(b) => b,
                Err(e) => return Err(reject(&state, row, started, e, tracer.as_deref())),
            };
            (path.as_str(), b)
        };

        let url = match direct_url.as_ref().or(target.url.as_ref()) {
            Some(u) => u.clone(),
            None => match join_url(backend.base_url_for(kind), upstream_path) {
                Ok(u) => u,
                Err(e) => return Err(reject(&state, row, started, e, tracer.as_deref())),
            },
        };
        let mut out_headers = upstream_headers(
            &headers,
            backend,
            kind,
            force_flex,
            SessionIds {
                key: session_key.as_deref(),
                resolved: resolved_uuid,
                derived: derived_uuid,
            },
        );
        match &mut reshape {
            Some(Reshape::Fal { .. }) => {
                // fal authenticates with `Key <secret>`, not a bearer token;
                // keep this override for legacy `generic` backends with
                // `image_api = fal`.
                out_headers.remove(header::AUTHORIZATION);
                if let Some(key) = &backend.api_key {
                    let mut value = HeaderValue::try_from(format!("Key {key}")).expect("valid key");
                    value.set_sensitive(true);
                    out_headers.insert(header::AUTHORIZATION, value);
                }
            }
            // A task that outlives Runware's synchronous window is polled
            // with the same credentials.
            Some(Reshape::Runware { poll_headers, .. }) => *poll_headers = out_headers.clone(),
            None => {}
        }
        if let Some(t) = &tracer {
            t.upstream_request(
                &backend.name,
                url.as_str(),
                &out_headers,
                &out_body,
                out_body != body,
            );
        }
        let request = state
            .http
            .post(url.clone())
            .headers(out_headers)
            .body(out_body);

        // Admission: the group's lease (for a grouped backend) and then a
        // free concurrency slot. The guard is dropped by every path out of
        // this iteration except the one that relays a response, which moves
        // it into the tee.
        // The estimate is deliberately an upper bound: the clamp above
        // guarantees the request cannot generate past the cap, and most
        // requests stop well short of it.
        let est_drain_ms = state.scheduler.est_drain_ms(backend, requested_tokens);
        let slot = state.scheduler.admit(backend, est_drain_ms).await;
        // Admitted: from here the wait is the provider's, not ours.
        active.set_upstream();

        // Bounded only for a stream: its head arrives as soon as the
        // provider has accepted the request, so a silent one is a stall.
        // A non-streaming head arrives after the whole generation, and
        // cutting that off would fail long but healthy completions.
        let head_timeout = route
            .qos
            .upstream_timeout_ms
            .filter(|_| streaming)
            .map(|ms| Duration::from_millis(ms.max(0) as u64));
        let result = match head_timeout {
            Some(limit) => match tokio::time::timeout(limit, request.send()).await {
                Ok(sent) => sent.map_err(|e| e.to_string()),
                // Dropping the send future closes the connection, so the
                // stalled attempt is not left running behind the retry.
                Err(_) => Err(format!("no response head within {}ms", limit.as_millis())),
            },
            None => request.send().await.map_err(|e| e.to_string()),
        };
        if let (Some(t), Ok(resp)) = (&tracer, &result) {
            t.upstream_response(
                &backend.name,
                resp.status().as_u16(),
                resp.headers(),
                started.elapsed().as_millis(),
            );
        }

        match result {
            Ok(resp) if resp.status().is_success() => {
                tracing::debug!(
                    backend = %backend.name,
                    model = %probe.model,
                    status = %resp.status(),
                    "proxied"
                );
                state.runtime.record_success(&backend.name);
                if !target.fallback_only
                    && let Some(ref sk) = session_key
                {
                    state
                        .runtime
                        .pin_session(model, sk, &backend.name, Instant::now());
                }

                // A fal or Runware success body is rewritten to the OpenAI
                // image shape before the tee sees it, so image counting and
                // billing read what the client receives.
                let resp = match &reshape {
                    Some(how) => match reshape_response(&state.http, &url, how, resp).await {
                        Ok(r) => r,
                        Err((e, images)) => {
                            drop(slot);
                            // The provider produced and charged for these
                            // pictures; bill them even though the client
                            // gets an error.
                            let mut row = row;
                            row.backend = Some(backend.name.clone());
                            row.image_count = images;
                            row.cost = match (&target.pricing, images) {
                                (Some(p), Some(n)) if n > 0 => Some(p.cost_usd(&BilledUsage {
                                    images: n,
                                    ..Default::default()
                                })),
                                _ => None,
                            };
                            if let Some(cost) = row.cost
                                && cost > 0.0
                                && backend.budget_limit_usd.is_some()
                            {
                                state.runtime.record_spend(
                                    &backend.name,
                                    cost,
                                    backend.budget_reset_interval,
                                    time::OffsetDateTime::now_utc(),
                                );
                            }
                            return Err(reject(&state, row, started, e, tracer.as_deref()));
                        }
                    },
                    None => resp,
                };

                let on_response_id: Option<Box<dyn FnOnce(String) + Send>> =
                    if !target.fallback_only && path == "/v1/responses" {
                        let runtime = Arc::clone(&state.runtime);
                        let backend_name = backend.name.clone();
                        // A follow-up that names only this response carries
                        // no history to derive from, so it inherits the id.
                        let sk = session_key
                            .clone()
                            .or_else(|| derived_uuid.map(|id| id.to_string()));
                        Some(Box::new(move |resp_id: String| {
                            runtime.pin_response(
                                &resp_id,
                                &backend_name,
                                sk.as_deref(),
                                Instant::now(),
                            );
                        }))
                    } else {
                        None
                    };

                return Ok(relay(RelayDesc {
                    state: &state,
                    row,
                    started,
                    upstream: UpstreamResponse::from_reqwest(resp),
                    target,
                    model,
                    attempt_notes,
                    key,
                    parent,
                    trace: tracer,
                    slot,
                    active,
                    on_response_id,
                }));
            }
            Ok(resp) => {
                let (prefix, upstream) = read_error_prefix(resp).await;
                let status = upstream.status;
                let class = driver.classify_error(status, &upstream.headers, &prefix);
                match class {
                    FailureClass::ClientError => {
                        tracing::debug!(
                            backend = %backend.name,
                            model = %probe.model,
                            status = %status,
                            "upstream returned client error, relaying immediately"
                        );
                        return Ok(relay(RelayDesc {
                            state: &state,
                            row,
                            started,
                            upstream,
                            target,
                            model,
                            attempt_notes,
                            key,
                            parent,
                            trace: tracer,
                            slot,
                            active,
                            on_response_id: None,
                        }));
                    }
                    FailureClass::BudgetExhausted => {
                        tracing::warn!(
                            backend = %backend.name,
                            model = %probe.model,
                            status = %status,
                            "upstream reported budget exhausted, failing over"
                        );
                        state.runtime.record_budget_exhausted(&backend.name);
                        let poll_state = state.clone();
                        let poll_backend = Arc::clone(backend);
                        tokio::spawn(async move {
                            let _ = poll_backend_budget(&poll_state, &poll_backend).await;
                        });
                        if let Some(t) = &tracer {
                            t.event(
                                "failing over",
                                &format!("{} budget exhausted ({})", backend.name, status),
                            );
                        }
                        attempt_notes.push(format!(
                            "{}: budget exhausted (HTTP {})",
                            backend.name,
                            status.as_u16()
                        ));
                        last_failed = Some((upstream, idx, slot));
                    }
                    FailureClass::RateLimited { retry_after } => {
                        let cooldown = state.runtime.record_rate_limit(
                            &backend.name,
                            retry_after,
                            Instant::now(),
                        );
                        tracing::warn!(
                            backend = %backend.name,
                            model = %probe.model,
                            status = %status,
                            cooldown_secs = cooldown.as_secs(),
                            "upstream rate-limited request, failing over"
                        );
                        if let Some(t) = &tracer {
                            t.event(
                                "failing over",
                                &format!(
                                    "{} rate limited ({}, cooldown {}s)",
                                    backend.name,
                                    status,
                                    cooldown.as_secs()
                                ),
                            );
                        }
                        attempt_notes.push(format!(
                            "{}: rate limited (HTTP {})",
                            backend.name,
                            status.as_u16()
                        ));
                        last_failed = Some((upstream, idx, slot));
                    }
                    FailureClass::AuthExpired => {
                        tracing::warn!(
                            backend = %backend.name,
                            model = %probe.model,
                            status = %status,
                            "upstream rejected credentials, marking auth_expired and failing over"
                        );
                        state.runtime.mark_auth_expired(&backend.name);
                        if let Some(t) = &tracer {
                            t.event(
                                "failing over",
                                &format!("{} auth expired ({})", backend.name, status),
                            );
                        }
                        attempt_notes.push(format!(
                            "{}: auth expired (HTTP {})",
                            backend.name,
                            status.as_u16()
                        ));
                        last_failed = Some((upstream, idx, slot));
                    }
                    FailureClass::ServerError => {
                        tracing::warn!(
                            backend = %backend.name,
                            model = %probe.model,
                            status = %status,
                            "upstream returned 5xx, failing over"
                        );
                        if let Some(t) = &tracer {
                            t.event(
                                "failing over",
                                &format!("{} returned {}", backend.name, status),
                            );
                        }
                        attempt_notes.push(format!("{}: HTTP {}", backend.name, status.as_u16()));
                        last_failed = Some((upstream, idx, slot));
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    backend = %backend.name,
                    model = %probe.model,
                    error = %e,
                    "upstream request failed, failing over"
                );
                if let Some(t) = &tracer {
                    t.event("failing over", &format!("{}: {e}", backend.name));
                }
                attempt_notes.push(format!("{}: {e}", backend.name));
                last_err = Some(e);
            }
        }
    }

    if let Some((upstream, idx, slot)) = last_failed {
        // The failed response that gets relayed already appears in
        // attempt_notes; relay() records the notes on the log row.
        let target = &route.targets[idx];
        return Ok(relay(RelayDesc {
            state: &state,
            row,
            started,
            upstream,
            target,
            model,
            attempt_notes,
            key,
            parent,
            trace: tracer,
            slot,
            active,
            on_response_id: None,
        }));
    }
    if !attempt_notes.is_empty() {
        row.error = Some(format!("failover: {}", attempt_notes.join("; ")));
    }
    let err = AppError::BadGateway(last_err.unwrap_or_else(|| "no backend available".into()));
    Err(reject(&state, row, started, err, tracer.as_deref()))
}

/// Finalizes and emits the log row for a request rejected before any
/// upstream response was relayed, passing the error through.
fn reject(
    state: &AppState,
    mut row: LogRow,
    started: Instant,
    err: AppError,
    trace: Option<&Tracer>,
) -> AppError {
    row.status = Some(err.status().as_u16());
    row.duration_ms = Some(started.elapsed().as_millis() as i64);
    let msg = err.to_string();
    row.error = Some(match row.error.take() {
        Some(prev) => format!("{prev}; {msg}"),
        None => msg,
    });
    state.log_sink.send(row);
    if let Some(t) = trace {
        t.event(
            &format!("rejected  status: {}", err.status().as_u16()),
            &err.to_string(),
        );
    }
    err
}

struct UpstreamResponse {
    status: StatusCode,
    headers: HeaderMap,
    content_length: Option<u64>,
    body: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
}

impl UpstreamResponse {
    fn from_reqwest(resp: reqwest::Response) -> Self {
        let status =
            StatusCode::from_u16(resp.status().as_u16()).expect("status already validated");
        let headers = resp.headers().clone();
        let content_length = resp.content_length();
        let body = Box::pin(resp.bytes_stream());
        Self {
            status,
            headers,
            content_length,
            body,
        }
    }
}

/// Reads up to [`ERROR_BODY_CAP`] bytes from a non-2xx upstream response for
/// error classification, and reconstructs an [`UpstreamResponse`] that chains
/// the already-read prefix ahead of any remaining body chunks so relaying to
/// the client never drops bytes.
async fn read_error_prefix(resp: reqwest::Response) -> (Vec<u8>, UpstreamResponse) {
    let status = StatusCode::from_u16(resp.status().as_u16()).expect("status already validated");
    let headers = resp.headers().clone();
    let content_length = resp.content_length();
    let mut stream = resp.bytes_stream();
    let mut prefix = Vec::new();
    let mut overflow: Option<Bytes> = None;
    let mut stream_err: Option<reqwest::Error> = None;

    while prefix.len() < ERROR_BODY_CAP {
        match stream.next().await {
            Some(Ok(chunk)) => {
                let remaining = ERROR_BODY_CAP - prefix.len();
                if chunk.len() <= remaining {
                    prefix.extend_from_slice(&chunk);
                } else {
                    prefix.extend_from_slice(&chunk[..remaining]);
                    overflow = Some(chunk.slice(remaining..));
                    break;
                }
            }
            Some(Err(e)) => {
                stream_err = Some(e);
                break;
            }
            None => break,
        }
    }

    let prefix_bytes = Bytes::from(prefix.clone());
    let mut head_chunks: Vec<Result<Bytes, reqwest::Error>> = Vec::new();
    if !prefix_bytes.is_empty() {
        head_chunks.push(Ok(prefix_bytes));
    }
    if let Some(rest) = overflow
        && !rest.is_empty()
    {
        head_chunks.push(Ok(rest));
    }
    if let Some(err) = stream_err {
        head_chunks.push(Err(err));
    }
    let body: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>> =
        if head_chunks.is_empty() {
            Box::pin(stream)
        } else {
            Box::pin(futures_util::stream::iter(head_chunks).chain(stream))
        };

    (
        prefix,
        UpstreamResponse {
            status,
            headers,
            content_length,
            body,
        },
    )
}

struct RelayDesc<'a> {
    state: &'a AppState,
    row: LogRow,
    started: Instant,
    upstream: UpstreamResponse,
    target: &'a Target,
    model: &'a str,
    attempt_notes: Vec<String>,
    key: Arc<KeyRecord>,
    parent: Option<Arc<KeyRecord>>,
    trace: Option<Arc<Tracer>>,
    slot: SlotGuard,
    active: ActiveGuard,
    on_response_id: Option<Box<dyn FnOnce(String) + Send>>,
}

/// Fills in the target attribution and hands the response to the teeing
/// relay; from here on the log row is finalized by the stream itself.
fn relay(desc: RelayDesc<'_>) -> Response {
    let RelayDesc {
        state,
        mut row,
        started,
        upstream,
        target,
        model,
        attempt_notes,
        key,
        parent,
        trace,
        slot,
        active,
        on_response_id,
    } = desc;
    row.backend = Some(target.backend.name.clone());
    row.upstream_model = Some(target.rename.clone().unwrap_or_else(|| model.to_string()));
    if !attempt_notes.is_empty() {
        row.error = Some(format!("failover: {}", attempt_notes.join("; ")));
    }
    let dialect = Dialect::for_path(&row.path);
    let local_budget = target.backend.budget_limit_usd.map(|_| {
        (
            Arc::clone(&state.runtime),
            target.backend.budget_reset_interval,
        )
    });
    let ctx = LogContext {
        row,
        started,
        pricing: target.pricing,
        dialect,
        key,
        parent,
        trace,
        // From here the slot's lifetime is the stream's: the tee releases
        // it on completion, error, or client disconnect alike. The registry
        // entry rides along for exactly the same reason.
        slot: Some(slot),
        active: Some(active),
        local_budget,
    };
    stream_through(upstream, ctx, state.log_sink.clone(), on_response_id)
}

/// The client's service tier as it is worth *recording*. The header itself
/// is forwarded verbatim by `upstream_headers` — this is only for the log
/// row and the admin UI, so it normalizes case and whitespace and folds the
/// two unremarkable tiers away: `auto` and `default` are what a request
/// gets by saying nothing, so storing them would put a value on almost
/// every row and tell the reader nothing. A null tier means "ordinary".
///
/// The value is client-controlled and ends up in the database, so it is
/// length-capped; a longer one is dropped rather than truncated, since half
/// a tier name is worse than no tier name.
fn service_tier(headers: &HeaderMap) -> Option<String> {
    const MAX_TIER_LEN: usize = 32;
    let raw = headers.get(SERVICE_TIER_HEADER)?.to_str().ok()?.trim();
    if raw.is_empty() || raw.len() > MAX_TIER_LEN {
        return None;
    }
    let tier = raw.to_ascii_lowercase();
    (tier != "auto" && tier != "default").then_some(tier)
}

/// Forwarded upstream *and* recorded; unlike the two headers below it is in
/// `upstream_headers`' allowlist, because the tier is the client's own
/// instruction to the provider.
const SERVICE_TIER_HEADER: &str = "x-service-tier";

/// Per-request directional-ablation switch consumed by `shiso-server` backends
/// (`X-Shiso-Abliteration`). Carries no credential, so `upstream_headers`
/// forwards it verbatim rather than stripping it.
const ABLITERATION_HEADER: &str = "x-shiso-abliteration";

/// Header naming follows the project's existing `x-…` convention (see
/// `X-Debug: trace`). Neither is in `upstream_headers`' allowlist, so
/// neither ever reaches a backend.
const QOS_CLASS_HEADER: &str = "x-router-qos";
const QOS_MAX_WAIT_HEADER: &str = "x-router-max-wait-ms";

/// How long this request may be predicted to queue before it is shed to a
/// fallback. `None` means wait indefinitely, which is what every route did
/// before scheduling existed.
///
/// The route's `qos_max_wait_ms` is the default; `x-router-qos: background`
/// selects the (usually far longer) background deadline instead, because
/// one deadline for all traffic serves nobody — interactive chat wants a
/// couple of seconds and a batch summarization job is happy to wait a
/// minute for local hardware. `x-router-max-wait-ms` lets a client name its
/// own, but only *downward*: a client can make itself shed sooner, never
/// hold a slot longer than the operator sanctioned.
fn deadline_ms(headers: &HeaderMap, qos: &RouteQos) -> Option<i64> {
    let background = headers
        .get(QOS_CLASS_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("background"));
    let class = if background {
        qos.background_max_wait_ms
    } else {
        qos.max_wait_ms
    };
    let requested = headers
        .get(QOS_MAX_WAIT_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<i64>().ok())
        .filter(|n| *n > 0);
    match (requested, class) {
        (Some(client), Some(ceiling)) => Some(client.min(ceiling)),
        (Some(client), None) => Some(client),
        (None, class) => class,
    }
}

/// The API kind an inbound endpoint speaks (same mapping as
/// `Dialect::for_path`): `/v1/messages` is Anthropic wire format,
/// `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`,
/// `/v1/audio/transcriptions`, `/v1/decisions`, `/v1/systemone`,
/// `/v1/images/generations` and `/v1/3d/generations` are OpenAI; of the two
/// token counts, `/v1/messages/count_tokens` is Anthropic and
/// `/v1/responses/input_tokens` OpenAI.
fn required_kind(path: &str) -> BackendKind {
    if path.ends_with("/v1/messages") || path.ends_with("/v1/messages/count_tokens") {
        BackendKind::Anthropic
    } else {
        BackendKind::Openai
    }
}

/// Maps an inbound endpoint path to its canonical `/v1`-prefixed form.
/// Anything unrecognized is returned unchanged (the router only matches
/// the endpoints listed here, so that branch is defensive).
fn canonical_path(path: &str) -> &str {
    match path {
        "/chat/completions" => "/v1/chat/completions",
        "/responses" => "/v1/responses",
        "/v1/v1/responses" => "/v1/responses",
        "/responses/input_tokens" | "/v1/v1/responses/input_tokens" => "/v1/responses/input_tokens",
        "/messages/count_tokens" | "/v1/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        "/embeddings" => "/v1/embeddings",
        "/audio/transcriptions" => "/v1/audio/transcriptions",
        "/messages" => "/v1/messages",
        "/v1/v1/messages" => "/v1/messages",
        "/decisions" => "/v1/decisions",
        "/systemone" => "/v1/systemone",
        // `/v1/images` is the canonical unified OpenRouter image path (both
        // generation and editing); `/images` is its unprefixed alias. Legacy
        // OpenAI paths `/images/generations` and `/images/edits` stay on their
        // own `/v1/` spellings for direct callers.
        "/images" => "/v1/images",
        "/images/generations" => "/v1/images/generations",
        "/images/edits" => "/v1/images/edits",
        // The 3D surface has one spelling upstream; the unprefixed form is
        // the convenience alias, as it is for every other endpoint here.
        "/3d/generations" => "/v1/3d/generations",
        other => other,
    }
}

fn join_url(base: &Url, path: &str) -> Result<Url, AppError> {
    join_v1_url(base, path).map_err(|e| AppError::Internal(format!("bad upstream url: {e}")))
}

/// Everything one candidate needs rewritten into the outbound body. All of
/// it happens in the single JSON round-trip below, so a clamp costs nothing
/// beyond what a rename already did.
struct BodyEdits<'a> {
    /// Model name to substitute (a target rename, or an alias resolved to
    /// its canonical name).
    rename: Option<&'a str>,
    inject_usage: bool,
    /// Ceiling to clamp the generated-token limit to — set only for a
    /// target on a `grouped` backend, so a remote fallback still gets the
    /// client's own value.
    clamp_tokens: Option<i64>,
    /// Force the flex service tier: the header is overridden everywhere,
    /// and the JSON body field is set where the wire format has one.
    force_flex: bool,
    /// Which field carries that limit on this endpoint.
    dialect: Dialect,
    /// Set when the body is a multipart form (transcriptions): where the
    /// `model` value sits. A form has no usage option to inject and no
    /// generated-token limit to clamp, so only a rename applies to it.
    form_model: Option<Range<usize>>,
    /// Optional provider-specific body decoration (e.g. Mistral Vibe metadata).
    decorate: Option<(&'static dyn ProviderDriver, &'a ProviderConfig, Uuid)>,
}

impl BodyEdits<'_> {
    /// True when forcing flex has a body representation on this endpoint.
    /// Anthropic Messages has no standard `service_tier` request field, so
    /// forcing it there is header-only — adding an unknown field would risk
    /// an upstream rejection.
    fn sets_body_flex(&self) -> bool {
        self.force_flex && matches!(self.dialect, Dialect::OpenAiChat | Dialect::OpenAiResponses)
    }

    fn is_noop(&self) -> bool {
        self.rename.is_none()
            && !self.sets_body_flex()
            && self.decorate.is_none()
            && (self.form_model.is_some() || (!self.inject_usage && self.clamp_tokens.is_none()))
    }
}

/// Prepares the outbound body: applies a model rename, injects
/// `stream_options.include_usage`, and/or clamps the generated-token limit,
/// in one JSON round-trip. When none is needed the original bytes are
/// forwarded untouched (refcounted clone). Full JSON round-trip on the
/// rewrite path — correctness (escaping, `"model"` appearing inside message
/// content) beats a byte-splice micro-optimization.
fn prepare_body(body: &Bytes, edits: &BodyEdits<'_>) -> Result<Bytes, AppError> {
    if edits.is_noop() {
        return Ok(body.clone());
    }
    if let Some(span) = &edits.form_model {
        let new_model = edits.rename.expect("a form edit is always a rename");
        return Ok(multipart::splice(body, span.clone(), new_model));
    }
    let mut value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|_| AppError::BadRequest("request body must be valid JSON".into()))?;
    let obj = value
        .as_object_mut()
        .ok_or_else(|| AppError::BadRequest("request body must be a JSON object".into()))?;
    if let Some(new_model) = edits.rename {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(new_model.to_string()),
        );
    }
    if edits.sets_body_flex() {
        // "Force" means the operator's choice wins over the client's.
        obj.insert(
            "service_tier".to_string(),
            serde_json::Value::String("flex".to_string()),
        );
    }
    if edits.inject_usage {
        let so = obj
            .entry("stream_options")
            .or_insert_with(|| serde_json::Value::Object(Default::default()));
        // A client-set include_usage (true or false) is respected; sibling
        // keys in an existing stream_options are preserved. A non-object
        // stream_options is left alone for the upstream to reject.
        if let Some(map) = so.as_object_mut() {
            map.entry("include_usage")
                .or_insert(serde_json::Value::Bool(true));
        }
    }
    if let Some(cap) = edits.clamp_tokens {
        clamp_token_limit(obj, edits.dialect, cap);
    }
    if let Some((driver, provider_config, sess_uuid)) = edits.decorate {
        driver.decorate_request_body(&mut value, provider_config, Some(sess_uuid));
    }
    Ok(Bytes::from(
        serde_json::to_vec(&value).expect("serializing a Value cannot fail"),
    ))
}

/// How long a Runware task that outlived the synchronous window is polled
/// before the client gets a 502. GPT Image at its highest quality has been
/// documented at about a minute, and the window is two, so a task still
/// running at ten has stalled.
const RUNWARE_POLL_LIMIT: Duration = Duration::from_secs(600);

/// The longest gap between two Runware polls. The first is a second, and
/// each gap doubles up to this, as Runware's polling guide recommends.
const RUNWARE_POLL_MAX_GAP: Duration = Duration::from_secs(8);

/// How a converting target's success body is rebuilt for the client.
enum Reshape {
    /// fal's `{images}`.
    Fal {
        /// The client asked for base64.
        want_b64: bool,
    },
    /// Runware's task rows, polled for while the task is still running.
    Runware {
        /// The client asked for base64.
        want_b64: bool,
        /// The task the request created.
        task: Uuid,
        /// The upstream request's headers, credentials included.
        poll_headers: HeaderMap,
    },
}

/// Rebuilds a successful fal or Runware response as the OpenAI image
/// response. On failure the error carries the number of pictures the
/// provider reported, so the log row still bills what it charged.
async fn reshape_response(
    http: &reqwest::Client,
    url: &Url,
    how: &Reshape,
    resp: reqwest::Response,
) -> Result<reqwest::Response, (AppError, Option<i64>)> {
    match how {
        Reshape::Fal { want_b64 } => fal_to_openai_response(resp, *want_b64).await,
        Reshape::Runware {
            want_b64,
            task,
            poll_headers,
        } => {
            let poll = RunwarePoll {
                http,
                url,
                headers: poll_headers,
                task: *task,
            };
            runware_to_openai_response(resp, *want_b64, &poll).await
        }
    }
}

/// Where and how to ask Runware for a task's results.
struct RunwarePoll<'a> {
    http: &'a reqwest::Client,
    url: &'a Url,
    headers: &'a HeaderMap,
    task: Uuid,
}

/// Buffers a successful Runware response and rebuilds it as the OpenAI
/// image response. A task still running after Runware's synchronous window
/// comes back as `processing`; it is polled with `getResponse` until it
/// finishes or [`RUNWARE_POLL_LIMIT`] passes.
async fn runware_to_openai_response(
    resp: reqwest::Response,
    want_b64: bool,
    poll: &RunwarePoll<'_>,
) -> Result<reqwest::Response, (AppError, Option<i64>)> {
    let read_err = |e: reqwest::Error| {
        (
            AppError::BadGateway(format!("reading Runware response: {e}")),
            None,
        )
    };
    let mut body = resp.bytes().await.map_err(read_err)?;
    let deadline = Instant::now() + RUNWARE_POLL_LIMIT;
    let mut gap = Duration::from_secs(1);
    loop {
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        match runware::read_response(&body, poll.task, want_b64, now) {
            Ok(Progress::Done(converted)) => {
                let rebuilt = axum::http::Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(converted)
                    .map_err(|e| {
                        (
                            AppError::Internal(format!("rebuilding Runware response: {e}")),
                            None,
                        )
                    })?;
                return Ok(reqwest::Response::from(rebuilt));
            }
            Ok(Progress::Processing) => {}
            Err(e) => return Err((e, runware::image_count(&body))),
        }
        if Instant::now() + gap > deadline {
            return Err((
                AppError::BadGateway(format!(
                    "Runware task {} still processing after {}s",
                    poll.task,
                    RUNWARE_POLL_LIMIT.as_secs()
                )),
                None,
            ));
        }
        tracing::debug!(task = %poll.task, gap_ms = gap.as_millis(), "Runware task still processing");
        tokio::time::sleep(gap).await;
        gap = (gap * 2).min(RUNWARE_POLL_MAX_GAP);
        let resp = poll
            .http
            .post(poll.url.clone())
            .headers(poll.headers.clone())
            .body(runware::poll_body(poll.task))
            .send()
            .await
            .map_err(|e| {
                (
                    AppError::BadGateway(format!("polling Runware task {}: {e}", poll.task)),
                    None,
                )
            })?;
        let status = resp.status();
        body = resp.bytes().await.map_err(read_err)?;
        if !status.is_success() {
            let text = String::from_utf8_lossy(&body[..body.len().min(512)]).into_owned();
            return Err((
                AppError::BadGateway(format!(
                    "polling Runware task {}: HTTP {status}: {text}",
                    poll.task
                )),
                None,
            ));
        }
    }
}

/// Buffers a successful fal response and rebuilds it as the OpenAI image
/// response the client asked for. On failure the error carries the number
/// of pictures fal reported, so the log row still bills what fal charged.
async fn fal_to_openai_response(
    resp: reqwest::Response,
    want_b64: bool,
) -> Result<reqwest::Response, (AppError, Option<i64>)> {
    let status = resp.status();
    let body = resp.bytes().await.map_err(|e| {
        (
            AppError::BadGateway(format!("reading fal response: {e}")),
            None,
        )
    })?;
    let converted = fal::convert_response(
        &body,
        want_b64,
        time::OffsetDateTime::now_utc().unix_timestamp(),
    )
    .map_err(|e| (e, fal::image_count(&body)))?;
    let rebuilt = axum::http::Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(converted)
        .map_err(|e| {
            (
                AppError::Internal(format!("rebuilding fal response: {e}")),
                None,
            )
        })?;
    Ok(reqwest::Response::from(rebuilt))
}

/// Translates an OpenRouter `POST /v1/images` JSON body into OpenAI's
/// `POST /v1/images/generations` (when `input_references` is absent or empty)
/// or `POST /v1/images/edits` (when `input_references` is non-empty, with
/// any `mask` or `markup` in OpenAI's `{image_url}` shape).
fn convert_openrouter_image_to_openai(
    body: &Bytes,
    rename: Option<&str>,
) -> Result<(&'static str, Bytes), AppError> {
    let mut value: serde_json::Value = serde_json::from_slice(body)
        .map_err(|_| AppError::BadRequest("request body must be valid JSON".into()))?;
    let obj = value
        .as_object_mut()
        .ok_or_else(|| AppError::BadRequest("request body must be a JSON object".into()))?;

    if let Some(new_model) = rename {
        obj.insert(
            "model".to_string(),
            serde_json::Value::String(new_model.to_string()),
        );
    }

    let inputs = ImageInputs::read("/v1/images", obj, "OpenAI")?;
    for key in ["input_references", "mask", "markup"] {
        obj.remove(key);
    }
    let upstream_path = if inputs.images.is_empty() {
        "/v1/images/generations"
    } else {
        let images = inputs
            .images
            .into_iter()
            .map(|url| serde_json::json!({ "image_url": url }))
            .collect();
        obj.insert("images".to_string(), serde_json::Value::Array(images));
        // OpenAI's edit takes both in the bare `{image_url}` shape of its
        // `images` items.
        for (key, url) in [("mask", inputs.mask), ("markup", inputs.markup)] {
            if let Some(url) = url {
                obj.insert(key.to_string(), serde_json::json!({ "image_url": url }));
            }
        }
        "/v1/images/edits"
    };

    // Map OpenRouter aspect_ratio to an OpenAI pixel size when size is unset.
    if let Some(ar) = obj.remove("aspect_ratio") {
        let has_size = obj
            .get("size")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty());
        if !has_size
            && let Some(ar_str) = ar.as_str()
            && let Some(mapped) = map_aspect_ratio_to_openai_size(ar_str)
        {
            obj.insert(
                "size".to_string(),
                serde_json::Value::String(mapped.to_string()),
            );
        }
    }

    // Clamp OpenRouter-only quality tiers to OpenAI's maximum ("high").
    if let Some(q) = obj.get("quality").and_then(|v| v.as_str())
        && matches!(q, "xhigh" | "max")
    {
        obj.insert(
            "quality".to_string(),
            serde_json::Value::String("high".to_string()),
        );
    }

    // OpenAI's GPT Image models always return b64_json and reject
    // response_format on the wire; strip default "b64_json" for them.
    let is_gpt_image = obj
        .get("model")
        .and_then(|v| v.as_str())
        .is_some_and(|m| m.contains("gpt-image"));
    if is_gpt_image
        && obj
            .get("response_format")
            .and_then(|v| v.as_str())
            .is_some_and(|rf| rf.eq_ignore_ascii_case("b64_json"))
    {
        obj.remove("response_format");
    }

    // Drop OpenRouter-only routing/metadata fields that OpenAI rejects.
    for key in ["resolution", "provider", "session_id", "trace", "seed"] {
        obj.remove(key);
    }

    Ok((
        upstream_path,
        Bytes::from(serde_json::to_vec(&value).expect("serializing a Value cannot fail")),
    ))
}

pub(crate) fn extract_content_part_image_url(value: &serde_json::Value) -> Option<String> {
    let obj = value.as_object()?;
    if let Some(url) = obj
        .get("image_url")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("url"))
        .and_then(|v| v.as_str())
    {
        return Some(url.to_string());
    }
    obj.get("image_url")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
}

fn map_aspect_ratio_to_openai_size(ar: &str) -> Option<&'static str> {
    match ar {
        "1:1" => Some("1024x1024"),
        "3:2" | "16:9" | "4:3" | "5:4" | "21:9" => Some("1536x1024"),
        "2:3" | "9:16" | "3:4" | "4:5" => Some("1024x1536"),
        _ => None,
    }
}

/// The request field that caps generated tokens on each endpoint. `None`
/// for embeddings, which generate nothing, and transcriptions, whose output
/// is bounded by the audio rather than by a request field.
fn token_limit_field(
    dialect: Dialect,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<&'static str> {
    match dialect {
        // `max_tokens` is deprecated in favor of `max_completion_tokens`,
        // but both are still accepted and clients send either — clamp
        // whichever one is actually present, and inject the widely
        // supported `max_tokens` when neither is (grouped backends are
        // local OpenAI-compatible servers, which all take it).
        Dialect::OpenAiChat => Some(if obj.contains_key("max_completion_tokens") {
            "max_completion_tokens"
        } else {
            "max_tokens"
        }),
        Dialect::OpenAiResponses => Some("max_output_tokens"),
        // Required on this endpoint, so it is always a clamp, never an
        // injection.
        Dialect::Anthropic => Some("max_tokens"),
        Dialect::OpenAiEmbeddings | Dialect::OpenAiTranscriptions => None,
        // Scoring endpoints generate no tokens, so there is no limit to
        // clamp — and injecting one would be a refusal: the decisions wire
        // refuses unknown fields.
        Dialect::Scoring => None,
        // An image's cost is its step count and size, not a token budget.
        Dialect::Images => None,
        // A splat's cost is its step count and Gaussian count, neither of
        // which is a token budget the backend can clamp.
        Dialect::Splat => None,
        // A count generates nothing.
        Dialect::TokenCount => None,
    }
}

/// Holds the generated-token limit at or below `cap`, inserting it when the
/// client sent none at all. This is what bounds how long the request can
/// occupy a shared device — and so what makes every wait estimate in the
/// scheduler mean anything. The client sees the effect as a normal
/// `finish_reason: "length"`.
fn clamp_token_limit(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    dialect: Dialect,
    cap: i64,
) {
    let Some(field) = token_limit_field(dialect, obj) else {
        return;
    };
    // A present-but-not-a-number value (`null`, most often) counts as
    // absent: the client expressed no limit.
    let requested = obj.get(field).and_then(serde_json::Value::as_i64);
    match requested {
        Some(n) if n <= cap => return,
        Some(n) => tracing::info!(
            field,
            requested = n,
            cap,
            "clamped the generated-token limit"
        ),
        None => tracing::info!(field, cap, "capped an unlimited generation"),
    }
    obj.insert(field.to_string(), serde_json::Value::from(cap));
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    name == header::CONNECTION
        || name.as_str() == "keep-alive"
        || name == header::PROXY_AUTHENTICATE
        || name == header::PROXY_AUTHORIZATION
        || name == header::TE
        || name == header::TRAILER
        || name == header::TRANSFER_ENCODING
        || name == header::UPGRADE
}

/// The ids a request's session is known by, for the headers sent upstream.
#[derive(Clone, Copy)]
struct SessionIds<'a> {
    /// The client's own session key, if it sent one.
    key: Option<&'a str>,
    /// UUID form of `key`, or a random one without it.
    resolved: Uuid,
    /// Id derived from the conversation's opening, for drivers that ask.
    derived: Option<Uuid>,
}

/// Builds the outbound header set from scratch (allowlist) — the client's
/// credentials are never forwarded, and the backend's key is injected in
/// the header the wire format being spoken (`kind`) expects. A dual-kind
/// backend gets Bearer auth on OpenAI endpoints and x-api-key on
/// `/v1/messages`.
fn upstream_headers(
    inbound: &HeaderMap,
    backend: &Backend,
    kind: BackendKind,
    force_flex: bool,
    session: SessionIds<'_>,
) -> HeaderMap {
    let mut out = HeaderMap::new();

    let content_type = inbound
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    out.insert(header::CONTENT_TYPE, content_type);
    if let Some(accept) = inbound.get(header::ACCEPT) {
        out.insert(header::ACCEPT, accept.clone());
    }
    if let Some(beta) = inbound.get("anthropic-beta") {
        out.insert(HeaderName::from_static("anthropic-beta"), beta.clone());
    }
    if kind == BackendKind::Anthropic
        && let Some(version) = inbound.get("anthropic-version")
    {
        out.insert(
            HeaderName::from_static("anthropic-version"),
            version.clone(),
        );
    }
    // Service tier is a provider-side routing/priority hint the client owns
    // (OpenAI and Anthropic both read it); it carries no credential, so a
    // transparent proxy forwards it rather than silently downgrading the
    // caller's tier. A key configured to force flex on this model overrides
    // whatever the client asked for.
    if force_flex {
        out.insert(
            HeaderName::from_static(SERVICE_TIER_HEADER),
            HeaderValue::from_static("flex"),
        );
    } else if let Some(tier) = inbound.get(SERVICE_TIER_HEADER) {
        out.insert(HeaderName::from_static(SERVICE_TIER_HEADER), tier.clone());
    }
    if let Some(abliteration) = inbound.get(ABLITERATION_HEADER) {
        out.insert(
            HeaderName::from_static(ABLITERATION_HEADER),
            abliteration.clone(),
        );
    }
    // The client's User-Agent is forwarded verbatim: providers key
    // compatibility behavior off the SDK that's calling them. OpenRouter,
    // for one, omits the leading `: ` SSE keepalive comment for the OpenAI
    // SDK user agents and sends it for everyone else — so stripping the UA
    // silently changes the shape of the stream the client receives.
    if let Some(ua) = inbound.get(header::USER_AGENT) {
        out.insert(header::USER_AGENT, ua.clone());
    }
    // Same reasoning for the SDK telemetry headers the OpenAI/Anthropic
    // clients send (`x-stainless-lang`, `-runtime`, `-package-version`, …):
    // providers read them alongside the UA to identify the caller, so a
    // transparent proxy passes them through.
    for (name, value) in inbound {
        if name.as_str().starts_with("x-stainless-") {
            out.insert(name.clone(), value.clone());
        }
    }

    let auth_ctx = AuthContext {
        api_key: backend.api_key.as_deref(),
        anthropic_version: &backend.anthropic_version,
        provider_config: &backend.provider_config,
        kind,
        session_key: session.key,
        resolved_session_uuid: Some(session.resolved),
        derived_session_uuid: session.derived,
        inbound,
    };
    backend
        .provider_type
        .driver()
        .apply_auth(&mut out, &auth_ctx);

    out
}

/// Relays an upstream response as-is, streaming body bytes straight
/// through without parsing or re-serializing — SSE chunks are flushed as
/// they arrive. The stream is teed through a `UsageAccumulator` that
/// observes (never modifies) the bytes and emits the log row when the
/// stream completes, errors, or the client disconnects.
fn stream_through(
    upstream: UpstreamResponse,
    mut ctx: LogContext,
    sink: LogSink,
    on_response_id: Option<Box<dyn FnOnce(String) + Send>>,
) -> Response {
    let status = upstream.status;
    ctx.row.status = Some(status.as_u16());

    let content_type = upstream
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_sse = content_type.starts_with("text/event-stream");
    ctx.row.streamed = is_sse;
    // The active panel's last transition: `relay` filled the row's
    // attribution in, and whether the body is an SSE stream is only known
    // here, from the response head.
    if let Some(a) = &ctx.active {
        a.set_streaming(
            ctx.row.backend.as_deref(),
            ctx.row.upstream_model.as_deref(),
            is_sse,
        );
    }
    // upstream_headers never asks for compression, but guard anyway: an
    // encoded body cannot be parsed, so usage stays unknown rather than
    // silently wrong.
    let content_encoded = upstream
        .headers
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| !v.eq_ignore_ascii_case("identity"));
    let acc = UsageAccumulator::new(ctx.dialect, is_sse, content_encoded);

    let mut builder = Response::builder().status(status);
    for (name, value) in &upstream.headers {
        if is_hop_by_hop(name) {
            continue;
        }
        builder = builder.header(name, value);
    }

    let expected_len = upstream.content_length;
    let trace = ctx.trace.clone();
    let stream = TeeStream::new(TeeDesc {
        inner: upstream.body,
        acc,
        ctx,
        sink,
        expected_len,
        on_response_id,
    });
    let response = builder
        .body(Body::from_stream(stream))
        .expect("response builder with valid upstream parts");
    // The head as the client sees it: same status, minus hop-by-hop
    // headers. The body is relayed byte-for-byte, so the chunks the tee
    // traces are exactly what goes out.
    if let Some(t) = trace {
        t.client_response(response.status().as_u16(), response.headers());
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The common case: a rename and/or usage injection on a chat request,
    /// with no token clamp.
    fn edits(rename: Option<&str>, inject_usage: bool) -> BodyEdits<'_> {
        BodyEdits {
            rename,
            inject_usage,
            clamp_tokens: None,
            force_flex: false,
            dialect: Dialect::OpenAiChat,
            form_model: None,
            decorate: None,
        }
    }

    fn clamp(dialect: Dialect, cap: i64) -> BodyEdits<'static> {
        BodyEdits {
            rename: None,
            inject_usage: false,
            clamp_tokens: Some(cap),
            force_flex: false,
            dialect,
            form_model: None,
            decorate: None,
        }
    }

    #[test]
    fn rewrite_replaces_only_top_level_model() {
        let body = Bytes::from_static(
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"the model is \"gpt-4o\""}],"stream":true}"#,
        );
        let out = prepare_body(&body, &edits(Some("llama-3.3-70b"), false)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "llama-3.3-70b");
        assert_eq!(v["messages"][0]["content"], "the model is \"gpt-4o\"");
        assert_eq!(v["stream"], true);
    }

    #[test]
    fn rewrite_handles_unicode_and_escapes() {
        let body = Bytes::from(r#"{"model":"a\"b","note":"café ☕"}"#.as_bytes().to_vec());
        let out = prepare_body(&body, &edits(Some("new"), false)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "new");
        assert_eq!(v["note"], "café ☕");
    }

    #[test]
    fn rewrite_rejects_non_object() {
        assert!(prepare_body(&Bytes::from_static(b"[1,2]"), &edits(Some("m"), false)).is_err());
        assert!(prepare_body(&Bytes::from_static(b"not json"), &edits(Some("m"), false)).is_err());
    }

    #[test]
    fn untouched_body_is_forwarded_without_reserialization() {
        // Whitespace/key-order quirks survive because the original bytes
        // are forwarded, not re-serialized.
        let body = Bytes::from_static(b"{ \"model\" : \"m\",  \"x\": 1 }");
        let out = prepare_body(&body, &edits(None, false)).unwrap();
        assert_eq!(out, body);
    }

    #[test]
    fn injects_include_usage_when_missing() {
        let body = Bytes::from_static(br#"{"model":"m","stream":true}"#);
        let out = prepare_body(&body, &edits(None, true)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["stream_options"]["include_usage"], true);
        assert_eq!(v["stream"], true);
    }

    #[test]
    fn injection_preserves_existing_stream_options_keys() {
        let body = Bytes::from_static(br#"{"model":"m","stream_options":{"other_flag":7}}"#);
        let out = prepare_body(&body, &edits(None, true)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["stream_options"]["include_usage"], true);
        assert_eq!(v["stream_options"]["other_flag"], 7);
    }

    #[test]
    fn injection_respects_client_set_include_usage() {
        let body = Bytes::from_static(br#"{"model":"m","stream_options":{"include_usage":false}}"#);
        let out = prepare_body(&body, &edits(None, true)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["stream_options"]["include_usage"], false);
    }

    #[test]
    fn injection_composes_with_rename() {
        let body = Bytes::from_static(br#"{"model":"m","stream":true}"#);
        let out = prepare_body(&body, &edits(Some("upstream-m"), true)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "upstream-m");
        assert_eq!(v["stream_options"]["include_usage"], true);
    }

    #[test]
    fn clamp_lowers_an_over_cap_limit_per_dialect() {
        let cases = [
            (
                Dialect::OpenAiChat,
                br#"{"model":"m","max_tokens":8000}"#.as_slice(),
                "max_tokens",
            ),
            (
                Dialect::OpenAiChat,
                br#"{"model":"m","max_completion_tokens":8000}"#.as_slice(),
                "max_completion_tokens",
            ),
            (
                Dialect::OpenAiResponses,
                br#"{"model":"m","max_output_tokens":8000}"#.as_slice(),
                "max_output_tokens",
            ),
            (
                Dialect::Anthropic,
                br#"{"model":"m","max_tokens":8000}"#.as_slice(),
                "max_tokens",
            ),
        ];
        for (dialect, body, field) in cases {
            let out = prepare_body(&Bytes::from_static(body), &clamp(dialect, 1024)).unwrap();
            let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(v[field], 1024, "{dialect:?}");
        }
    }

    #[test]
    fn clamp_prefers_the_field_the_client_actually_sent() {
        // Both spellings present: the modern one wins and the legacy one is
        // left exactly as the client wrote it.
        let body =
            Bytes::from_static(br#"{"model":"m","max_tokens":50,"max_completion_tokens":9000}"#);
        let out = prepare_body(&body, &clamp(Dialect::OpenAiChat, 1024)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["max_completion_tokens"], 1024);
        assert_eq!(v["max_tokens"], 50);
    }

    #[test]
    fn clamp_leaves_a_limit_already_under_the_cap_alone() {
        let body = Bytes::from_static(br#"{"model":"m","max_tokens":100}"#);
        let out = prepare_body(&body, &clamp(Dialect::OpenAiChat, 1024)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["max_tokens"], 100);
    }

    #[test]
    fn clamp_injects_the_cap_when_the_client_set_no_limit() {
        // An omitted limit is the dangerous case: without the cap the
        // request could occupy the device indefinitely.
        let body = Bytes::from_static(br#"{"model":"m","messages":[]}"#);
        let out = prepare_body(&body, &clamp(Dialect::OpenAiChat, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["max_tokens"], 512);

        // An explicit null says the same thing as omitting it.
        let body = Bytes::from_static(br#"{"model":"m","max_output_tokens":null}"#);
        let out = prepare_body(&body, &clamp(Dialect::OpenAiResponses, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["max_output_tokens"], 512);
    }

    #[test]
    fn clamp_does_not_apply_to_embeddings() {
        let body = Bytes::from_static(br#"{"model":"m","input":"hi"}"#);
        let out = prepare_body(&body, &clamp(Dialect::OpenAiEmbeddings, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 2, "nothing was added: {v}");
    }

    /// The scoring wires refuse unknown fields, so a clamped `max_tokens`
    /// injection would turn a grouped-backend request into a 400.
    #[test]
    fn clamp_does_not_apply_to_scoring() {
        let body = Bytes::from_static(br#"{"model":"m","input":"hi","questions":[]}"#);
        let out = prepare_body(&body, &clamp(Dialect::Scoring, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 3, "nothing was added: {v}");
    }

    #[test]
    fn canonical_paths_fold_the_image_spellings() {
        for p in ["/images", "/v1/images"] {
            assert_eq!(canonical_path(p), "/v1/images");
        }
        for p in ["/images/generations", "/v1/images/generations"] {
            assert_eq!(canonical_path(p), "/v1/images/generations");
        }
        assert_eq!(Dialect::for_path("/v1/images"), Dialect::Images);
        assert_eq!(Dialect::for_path("/v1/images/generations"), Dialect::Images);
        assert_eq!(Dialect::for_path("/v1/images/edits"), Dialect::Images);
        assert_eq!(canonical_path("/images/edits"), "/v1/images/edits");
        assert_eq!(required_kind("/v1/images"), BackendKind::Openai);
        assert_eq!(required_kind("/v1/images/generations"), BackendKind::Openai);
    }

    #[test]
    fn token_counts_route_by_their_own_dialect_and_kind() {
        for p in [
            "/responses/input_tokens",
            "/v1/v1/responses/input_tokens",
            "/v1/responses/input_tokens",
        ] {
            assert_eq!(canonical_path(p), "/v1/responses/input_tokens");
        }
        for p in [
            "/messages/count_tokens",
            "/v1/v1/messages/count_tokens",
            "/v1/messages/count_tokens",
        ] {
            assert_eq!(canonical_path(p), "/v1/messages/count_tokens");
        }
        let openai = "/v1/responses/input_tokens";
        let anthropic = "/v1/messages/count_tokens";
        assert_eq!(Dialect::for_path(openai), Dialect::TokenCount);
        assert_eq!(Dialect::for_path(anthropic), Dialect::TokenCount);
        assert_eq!(required_kind(openai), BackendKind::Openai);
        assert_eq!(required_kind(anthropic), BackendKind::Anthropic);
    }

    #[test]
    fn canonical_paths_fold_the_splat_spelling() {
        assert_eq!(canonical_path("/3d/generations"), "/v1/3d/generations");
        assert_eq!(canonical_path("/v1/3d/generations"), "/v1/3d/generations");
        assert_eq!(Dialect::for_path("/v1/3d/generations"), Dialect::Splat);
        assert_eq!(required_kind("/v1/3d/generations"), BackendKind::Openai);
    }

    /// The splat wire has no token limit: its cost is steps and Gaussians,
    /// neither of which is a token budget the backend can clamp.
    #[test]
    fn clamp_does_not_apply_to_splats() {
        let body = Bytes::from_static(br#"{"model":"m","image":"aGk=","steps":20}"#);
        let out = prepare_body(&body, &clamp(Dialect::Splat, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 3, "nothing was added: {v}");
    }

    /// The image wire has no token limit; an injected `max_tokens` would
    /// be a field the generator never asked for.
    #[test]
    fn clamp_does_not_apply_to_images() {
        let body = Bytes::from_static(br#"{"model":"m","prompt":"a fox","steps":20}"#);
        let out = prepare_body(&body, &clamp(Dialect::Images, 512)).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 3, "nothing was added: {v}");
    }

    #[test]
    fn canonical_paths_map_the_prefixless_spellings() {
        assert_eq!(canonical_path("/decisions"), "/v1/decisions");
        assert_eq!(canonical_path("/systemone"), "/v1/systemone");
        assert_eq!(canonical_path("/v1/decisions"), "/v1/decisions");
        // And they speak the scoring dialect once canonical.
        assert_eq!(Dialect::for_path("/v1/decisions"), Dialect::Scoring);
        assert_eq!(Dialect::for_path("/v1/systemone"), Dialect::Scoring);
    }

    const FORM: &[u8] = b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\r\n\x00\x01\r\n\
        --b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nalias\r\n--b--\r\n";

    fn form_edits(rename: Option<&str>) -> BodyEdits<'_> {
        let span = multipart::probe(FORM, "b").unwrap().model_span;
        // Everything a grouped streaming chat target would ask for, none of
        // which means anything to a form.
        BodyEdits {
            rename,
            inject_usage: true,
            clamp_tokens: Some(256),
            force_flex: false,
            dialect: Dialect::OpenAiTranscriptions,
            form_model: span,
            decorate: None,
        }
    }

    #[test]
    fn form_body_is_forwarded_untouched_without_a_rename() {
        let body = Bytes::from_static(FORM);
        assert_eq!(prepare_body(&body, &form_edits(None)).unwrap(), body);
    }

    #[test]
    fn form_body_rename_splices_only_the_model_value() {
        let body = Bytes::from_static(FORM);
        let out = prepare_body(&body, &form_edits(Some("whisper-1"))).unwrap();
        let expected = String::from_utf8_lossy(FORM).replace("\r\n\r\nalias", "\r\n\r\nwhisper-1");
        assert_eq!(String::from_utf8_lossy(&out), expected);
    }

    #[test]
    fn transcription_probe_reads_model_and_stream_from_the_form() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=b"),
        );
        let (probe, span) = probe_body("/v1/audio/transcriptions", &headers, FORM).unwrap();
        assert_eq!(probe.model, "alias");
        assert_eq!(probe.stream, None);
        assert_eq!(&FORM[span.unwrap()], b"alias");

        // A JSON body on the form endpoint, and a form on a JSON endpoint,
        // are both malformed.
        let json = br#"{"model":"whisper-1"}"#;
        assert!(probe_body("/v1/audio/transcriptions", &headers, json).is_err());
        assert!(probe_body("/v1/audio/transcriptions", &HeaderMap::new(), FORM).is_err());
        assert!(probe_body("/v1/chat/completions", &headers, FORM).is_err());
    }

    /// The edit route takes either shape, as the image servers do: a form
    /// when the content type says so, JSON otherwise.
    #[test]
    fn image_edits_probe_a_form_or_json() {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=b"),
        );
        let (probe, span) = probe_body("/v1/images/edits", &headers, FORM).unwrap();
        assert_eq!(probe.model, "alias");
        assert_eq!(&FORM[span.unwrap()], b"alias");
        let json = br#"{"model":"qwen","prompt":"x","images":[]}"#;
        let (probe, span) = probe_body("/v1/images/edits", &HeaderMap::new(), json).unwrap();
        assert_eq!(probe.model, "qwen");
        assert!(span.is_none());
    }

    #[test]
    fn clamp_composes_with_rename_and_usage_injection() {
        let body = Bytes::from_static(br#"{"model":"m","stream":true,"max_tokens":9000}"#);
        let out = prepare_body(
            &body,
            &BodyEdits {
                rename: Some("upstream-m"),
                inject_usage: true,
                clamp_tokens: Some(256),
                force_flex: false,
                dialect: Dialect::OpenAiChat,
                form_model: None,
                decorate: None,
            },
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "upstream-m");
        assert_eq!(v["stream_options"]["include_usage"], true);
        assert_eq!(v["max_tokens"], 256);
    }

    #[test]
    fn probe_reads_whichever_token_limit_the_client_sent() {
        let probe = |body: &str| -> ModelProbe { serde_json::from_str(body).unwrap() };
        assert_eq!(
            probe(r#"{"model":"m","max_tokens":100}"#).requested_tokens(),
            Some(100)
        );
        assert_eq!(
            probe(r#"{"model":"m","max_completion_tokens":200}"#).requested_tokens(),
            Some(200)
        );
        assert_eq!(
            probe(r#"{"model":"m","max_output_tokens":300}"#).requested_tokens(),
            Some(300)
        );
        // The modern chat spelling wins over the deprecated one.
        assert_eq!(
            probe(r#"{"model":"m","max_tokens":1,"max_completion_tokens":2}"#).requested_tokens(),
            Some(2)
        );
        assert_eq!(probe(r#"{"model":"m"}"#).requested_tokens(), None);
        assert_eq!(
            probe(r#"{"model":"m","max_tokens":null}"#).requested_tokens(),
            None
        );
        // Unknown fields are still skipped without being materialized.
        assert_eq!(
            probe(r#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#).model,
            "m"
        );
    }

    #[test]
    fn deadline_picks_the_class_the_client_asked_for() {
        let qos = RouteQos {
            max_wait_ms: Some(2_000),
            background_max_wait_ms: Some(60_000),
            on_shed_without_fallback: OnShedWithoutFallback::Wait,
            upstream_timeout_ms: None,
        };
        let with = |pairs: &[(&str, &str)]| {
            let mut h = HeaderMap::new();
            for (k, v) in pairs {
                h.insert(
                    HeaderName::from_bytes(k.as_bytes()).unwrap(),
                    HeaderValue::from_str(v).unwrap(),
                );
            }
            h
        };

        assert_eq!(deadline_ms(&HeaderMap::new(), &qos), Some(2_000));
        assert_eq!(
            deadline_ms(&with(&[(QOS_CLASS_HEADER, "background")]), &qos),
            Some(60_000)
        );
        // Case and surrounding space are not the client's problem.
        assert_eq!(
            deadline_ms(&with(&[(QOS_CLASS_HEADER, " Background ")]), &qos),
            Some(60_000)
        );
        // An unrecognized class falls back to the interactive deadline.
        assert_eq!(
            deadline_ms(&with(&[(QOS_CLASS_HEADER, "urgent")]), &qos),
            Some(2_000)
        );

        // A client may shorten its own deadline…
        assert_eq!(
            deadline_ms(&with(&[(QOS_MAX_WAIT_HEADER, "500")]), &qos),
            Some(500)
        );
        // …but never lengthen it past what the operator sanctioned, or it
        // could pin a slot on a shared device indefinitely.
        assert_eq!(
            deadline_ms(&with(&[(QOS_MAX_WAIT_HEADER, "999999")]), &qos),
            Some(2_000)
        );
        assert_eq!(
            deadline_ms(
                &with(&[
                    (QOS_CLASS_HEADER, "background"),
                    (QOS_MAX_WAIT_HEADER, "999999")
                ]),
                &qos
            ),
            Some(60_000)
        );
        // Garbage is ignored rather than treated as zero.
        for bad in ["", "abc", "-5", "0", "1.5"] {
            assert_eq!(
                deadline_ms(&with(&[(QOS_MAX_WAIT_HEADER, bad)]), &qos),
                Some(2_000),
                "{bad:?}"
            );
        }

        // A route with no deadline waits indefinitely — the behavior every
        // route had before scheduling existed — unless a client opts in.
        let none = RouteQos::default();
        assert_eq!(deadline_ms(&HeaderMap::new(), &none), None);
        assert_eq!(
            deadline_ms(&with(&[(QOS_MAX_WAIT_HEADER, "750")]), &none),
            Some(750)
        );
    }

    fn test_upstream_headers(
        inbound: &HeaderMap,
        b: &Backend,
        kind: BackendKind,
        force_flex: bool,
    ) -> HeaderMap {
        let session = SessionIds {
            key: None,
            resolved: session_uuid(None),
            derived: None,
        };
        upstream_headers(inbound, b, kind, force_flex, session)
    }

    #[test]
    fn qos_headers_are_not_forwarded_upstream() {
        let mut inbound = HeaderMap::new();
        inbound.insert(QOS_CLASS_HEADER, HeaderValue::from_static("background"));
        inbound.insert(QOS_MAX_WAIT_HEADER, HeaderValue::from_static("1000"));
        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert!(out.get(QOS_CLASS_HEADER).is_none());
        assert!(out.get(QOS_MAX_WAIT_HEADER).is_none());
    }

    #[test]
    fn join_url_preserves_base_path() {
        let base = Url::parse("http://host:1234/prefix").unwrap();
        assert_eq!(
            join_url(&base, "/v1/chat/completions").unwrap().as_str(),
            "http://host:1234/prefix/v1/chat/completions"
        );
        let base = Url::parse("https://api.openai.com").unwrap();
        assert_eq!(
            join_url(&base, "/v1/responses").unwrap().as_str(),
            "https://api.openai.com/v1/responses"
        );
    }

    #[test]
    fn join_url_does_not_add_v1_after_version_segment() {
        for (base, expected_prefix) in [
            ("https://api.openai.com/v1", "https://api.openai.com/v1"),
            ("https://api.openai.com/v1/", "https://api.openai.com/v1"),
            ("https://api.example.com/v2", "https://api.example.com/v2"),
            ("https://api.example.com/v2/", "https://api.example.com/v2"),
            (
                "https://ark.example.com/api/v3",
                "https://ark.example.com/api/v3",
            ),
            (
                "https://api.z.ai/api/paas/v4",
                "https://api.z.ai/api/paas/v4",
            ),
            (
                "https://api.z.ai/api/paas/v4/",
                "https://api.z.ai/api/paas/v4",
            ),
            ("http://host/v10", "http://host/v10"),
        ] {
            let base = Url::parse(base).unwrap();
            assert_eq!(
                join_url(&base, "/v1/responses").unwrap().as_str(),
                format!("{expected_prefix}/responses")
            );
            assert_eq!(
                join_url(&base, "/v1/messages").unwrap().as_str(),
                format!("{expected_prefix}/messages")
            );
            assert_eq!(
                join_url(&base, "/v1/chat/completions").unwrap().as_str(),
                format!("{expected_prefix}/chat/completions")
            );
        }
        // Only an exact trailing /v<digits> path segment suppresses /v1.
        for (base, expected) in [
            ("http://host/v", "http://host/v/v1/responses"),
            ("http://host/v1alpha", "http://host/v1alpha/v1/responses"),
            ("http://host/rev1", "http://host/rev1/v1/responses"),
            ("http://host/v1/proxy", "http://host/v1/proxy/v1/responses"),
            ("http://v1", "http://v1/v1/responses"),
        ] {
            let base = Url::parse(base).unwrap();
            assert_eq!(join_url(&base, "/v1/responses").unwrap().as_str(), expected);
        }
    }

    #[test]
    fn canonical_path_folds_prefixless_aliases() {
        assert_eq!(canonical_path("/responses"), "/v1/responses");
        assert_eq!(canonical_path("/messages"), "/v1/messages");
        assert_eq!(canonical_path("/chat/completions"), "/v1/chat/completions");
        assert_eq!(canonical_path("/embeddings"), "/v1/embeddings");
        assert_eq!(
            canonical_path("/audio/transcriptions"),
            "/v1/audio/transcriptions"
        );
        assert_eq!(canonical_path("/v1/responses"), "/v1/responses");
        assert_eq!(canonical_path("/healthz"), "/healthz");
    }

    fn backend(kinds: Vec<BackendKind>) -> Backend {
        Backend {
            name: "b".into(),
            kinds,
            base_url: Url::parse("http://example.com").unwrap(),
            anthropic_base_url: None,
            api_key: Some("sk-secret".into()),
            anthropic_version: "2023-06-01".into(),
            inject_usage: true,
            class: crate::catalog::SchedulingClass::Unrestricted,
            group: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type: crate::providers::ProviderType::Generic,
            provider_config: ProviderConfig::Generic,
            budget_limit_usd: None,
            budget_reset_interval: crate::limits::ResetInterval::Monthly,
        }
    }

    #[test]
    fn required_kind_maps_paths() {
        assert_eq!(required_kind("/v1/messages"), BackendKind::Anthropic);
        assert_eq!(required_kind("/v1/chat/completions"), BackendKind::Openai);
        assert_eq!(required_kind("/v1/responses"), BackendKind::Openai);
        assert_eq!(required_kind("/v1/embeddings"), BackendKind::Openai);
        assert_eq!(
            required_kind("/v1/audio/transcriptions"),
            BackendKind::Openai
        );
    }

    #[test]
    fn headers_openai_injects_bearer_and_strips_client_auth() {
        let mut inbound = HeaderMap::new();
        inbound.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-client"),
        );
        inbound.insert("x-api-key", HeaderValue::from_static("sk-client"));
        inbound.insert(header::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
        inbound.insert(header::HOST, HeaderValue::from_static("router.local"));

        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert_eq!(out.get(header::AUTHORIZATION).unwrap(), "Bearer sk-secret");
        assert!(out.get("x-api-key").is_none());
        assert!(out.get(header::ACCEPT_ENCODING).is_none());
        assert!(out.get(header::HOST).is_none());
        assert_eq!(out.get(header::CONTENT_TYPE).unwrap(), "application/json");
    }

    #[test]
    fn headers_forward_the_client_user_agent() {
        let mut inbound = HeaderMap::new();
        inbound.insert(
            header::USER_AGENT,
            HeaderValue::from_static("OpenAI/Go 3.41.0"),
        );
        inbound.insert("x-stainless-lang", HeaderValue::from_static("go"));
        inbound.insert(
            "x-stainless-package-version",
            HeaderValue::from_static("3.41.0"),
        );
        inbound.insert("x-not-stainless", HeaderValue::from_static("nope"));
        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert_eq!(out.get(header::USER_AGENT).unwrap(), "OpenAI/Go 3.41.0");
        assert_eq!(out.get("x-stainless-lang").unwrap(), "go");
        assert_eq!(out.get("x-stainless-package-version").unwrap(), "3.41.0");
        assert!(
            out.get("x-not-stainless").is_none(),
            "only the x-stainless- prefix passes"
        );
        // No client UA means none is invented.
        let out = test_upstream_headers(
            &HeaderMap::new(),
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert!(out.get(header::USER_AGENT).is_none());
    }

    #[test]
    fn service_tier_records_only_the_notable_tiers() {
        let tier = |v: &str| {
            let mut h = HeaderMap::new();
            h.insert("x-service-tier", HeaderValue::from_str(v).unwrap());
            service_tier(&h)
        };

        assert_eq!(tier("flex").as_deref(), Some("flex"));
        // Case and surrounding whitespace are the client's, not ours.
        assert_eq!(tier("  FLEX ").as_deref(), Some("flex"));
        assert_eq!(tier("priority").as_deref(), Some("priority"));
        assert_eq!(tier("scale").as_deref(), Some("scale"));

        // `auto` and `default` are what saying nothing gets you, so they
        // are recorded as nothing.
        assert_eq!(tier("auto"), None);
        assert_eq!(tier("Default"), None);
        assert_eq!(tier("   "), None);
        assert_eq!(service_tier(&HeaderMap::new()), None);

        // Client-controlled and headed for the database: a nonsense value
        // is kept (it is real, and worth seeing in the UI), an oversized
        // one is dropped rather than half-stored.
        assert_eq!(tier("made-up-tier").as_deref(), Some("made-up-tier"));
        assert_eq!(
            tier(&"x".repeat(32)).as_deref(),
            Some("x".repeat(32).as_str())
        );
        assert_eq!(tier(&"x".repeat(33)), None);
    }

    #[test]
    fn forced_flex_sets_service_tier_only_where_the_field_exists() {
        // The client's own tier is overwritten: "force" wins.
        let body = Bytes::from_static(br#"{"model":"m","service_tier":"priority"}"#);
        for dialect in [Dialect::OpenAiChat, Dialect::OpenAiResponses] {
            let out = prepare_body(
                &body,
                &BodyEdits {
                    force_flex: true,
                    dialect,
                    ..edits(None, false)
                },
            )
            .unwrap();
            let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(v["service_tier"], "flex");
            assert_eq!(v["model"], "m");
        }

        // Anthropic gets the header only; adding an unknown field to the
        // body risks an upstream rejection, and the field is not standard.
        let out = prepare_body(
            &body,
            &BodyEdits {
                force_flex: true,
                dialect: Dialect::Anthropic,
                ..edits(None, false)
            },
        )
        .unwrap();
        assert_eq!(out, body);

        // Without forcing, the body is still forwarded untouched.
        let out = prepare_body(&body, &edits(None, false)).unwrap();
        assert_eq!(out, body);
    }

    #[test]
    fn forced_flex_overrides_the_forwarded_service_tier() {
        let mut inbound = HeaderMap::new();
        inbound.insert("x-service-tier", HeaderValue::from_static("priority"));
        for kind in [BackendKind::Openai, BackendKind::Anthropic] {
            let out = test_upstream_headers(&inbound, &backend(vec![kind]), kind, true);
            assert_eq!(out.get("x-service-tier").unwrap(), "flex");
        }

        // A client that said nothing gets the forced header too.
        let out = test_upstream_headers(
            &HeaderMap::new(),
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            true,
        );
        assert_eq!(out.get("x-service-tier").unwrap(), "flex");

        // Unforced requests keep the old behavior.
        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert_eq!(out.get("x-service-tier").unwrap(), "priority");
    }

    #[test]
    fn headers_forward_the_service_tier_hint() {
        let mut inbound = HeaderMap::new();
        inbound.insert("x-service-tier", HeaderValue::from_static("priority"));
        for kind in [BackendKind::Openai, BackendKind::Anthropic] {
            let out = test_upstream_headers(&inbound, &backend(vec![kind]), kind, false);
            assert_eq!(out.get("x-service-tier").unwrap(), "priority");
        }
        let out = test_upstream_headers(
            &HeaderMap::new(),
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert!(out.get("x-service-tier").is_none());
    }

    #[test]
    fn headers_forward_abliteration_switch() {
        let mut inbound = HeaderMap::new();
        inbound.insert("x-shiso-abliteration", HeaderValue::from_static("true"));
        for kind in [BackendKind::Openai, BackendKind::Anthropic] {
            let out = test_upstream_headers(&inbound, &backend(vec![kind]), kind, false);
            assert_eq!(out.get("x-shiso-abliteration").unwrap(), "true");
        }
        let mut inbound_off = HeaderMap::new();
        inbound_off.insert("x-shiso-abliteration", HeaderValue::from_static("false"));
        let out_off = test_upstream_headers(
            &inbound_off,
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert_eq!(out_off.get("x-shiso-abliteration").unwrap(), "false");

        let out_absent = test_upstream_headers(
            &HeaderMap::new(),
            &backend(vec![BackendKind::Openai]),
            BackendKind::Openai,
            false,
        );
        assert!(out_absent.get("x-shiso-abliteration").is_none());
    }

    #[test]
    fn headers_anthropic_injects_key_and_version() {
        let inbound = HeaderMap::new();
        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Anthropic]),
            BackendKind::Anthropic,
            false,
        );
        assert_eq!(out.get("x-api-key").unwrap(), "sk-secret");
        assert_eq!(out.get("anthropic-version").unwrap(), "2023-06-01");
        assert!(out.get(header::AUTHORIZATION).is_none());
    }

    #[test]
    fn headers_dual_kind_backend_follow_endpoint_kind() {
        let inbound = HeaderMap::new();
        let b = backend(vec![BackendKind::Openai, BackendKind::Anthropic]);
        let out = test_upstream_headers(&inbound, &b, BackendKind::Openai, false);
        assert_eq!(out.get(header::AUTHORIZATION).unwrap(), "Bearer sk-secret");
        assert!(out.get("x-api-key").is_none());
        let out = test_upstream_headers(&inbound, &b, BackendKind::Anthropic, false);
        assert_eq!(out.get("x-api-key").unwrap(), "sk-secret");
        assert_eq!(out.get("anthropic-version").unwrap(), "2023-06-01");
        assert!(out.get(header::AUTHORIZATION).is_none());
    }

    #[test]
    fn headers_keyless_backend_sends_no_auth() {
        let mut inbound = HeaderMap::new();
        inbound.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer sk-client"),
        );
        let mut b = backend(vec![BackendKind::Openai]);
        b.api_key = None;
        let out = test_upstream_headers(&inbound, &b, BackendKind::Openai, false);
        assert!(out.get(header::AUTHORIZATION).is_none());
        assert!(out.get("x-api-key").is_none());
    }

    #[test]
    fn headers_anthropic_client_version_wins() {
        let mut inbound = HeaderMap::new();
        inbound.insert("anthropic-version", HeaderValue::from_static("2024-01-01"));
        inbound.insert("anthropic-beta", HeaderValue::from_static("some-beta"));
        let out = test_upstream_headers(
            &inbound,
            &backend(vec![BackendKind::Anthropic]),
            BackendKind::Anthropic,
            false,
        );
        assert_eq!(out.get("anthropic-version").unwrap(), "2024-01-01");
        assert_eq!(out.get("anthropic-beta").unwrap(), "some-beta");
    }

    #[test]
    fn extract_session_hint_precedence() {
        // 1. Headers beat body fields; x-session-id beats session_id.
        let mut h = HeaderMap::new();
        h.insert("x-session-id", HeaderValue::from_static("hdr-x"));
        h.insert("session_id", HeaderValue::from_static("hdr-s"));
        let chat_body = br#"{"prompt_cache_key":"body-pck","session_id":"body-sid"}"#;
        assert_eq!(
            extract_session_hint(&h, "/v1/chat/completions", Some(chat_body)),
            SessionHint {
                session_key: Some("hdr-x".into()),
                previous_response_id: None,
            }
        );

        let mut h2 = HeaderMap::new();
        h2.insert("session_id", HeaderValue::from_static("hdr-s"));
        assert_eq!(
            extract_session_hint(&h2, "/v1/chat/completions", Some(chat_body)).session_key,
            Some("hdr-s".into())
        );

        // 2. Chat body fallback: prompt_cache_key > session_id.
        let empty = HeaderMap::new();
        assert_eq!(
            extract_session_hint(&empty, "/v1/chat/completions", Some(chat_body)).session_key,
            Some("body-pck".into())
        );
        let chat_sid = br#"{"session_id":"body-sid"}"#;
        assert_eq!(
            extract_session_hint(&empty, "/v1/chat/completions", Some(chat_sid)).session_key,
            Some("body-sid".into())
        );

        // 3. Responses: prompt_cache_key > conversation (string or {id}), plus previous_response_id.
        let resp_body = br#"{"conversation":"conv-1","previous_response_id":"resp-prev"}"#;
        assert_eq!(
            extract_session_hint(&empty, "/v1/responses", Some(resp_body)),
            SessionHint {
                session_key: Some("conv-1".into()),
                previous_response_id: Some("resp-prev".into()),
            }
        );
        let resp_obj_body =
            br#"{"conversation":{"id":"conv-obj"},"previous_response_id":"resp-prev-2"}"#;
        assert_eq!(
            extract_session_hint(&empty, "/v1/responses", Some(resp_obj_body)),
            SessionHint {
                session_key: Some("conv-obj".into()),
                previous_response_id: Some("resp-prev-2".into()),
            }
        );

        // 4. Anthropic: metadata.user_id.
        let anth_body = br#"{"metadata":{"user_id":"user-99"}}"#;
        assert_eq!(
            extract_session_hint(&empty, "/v1/messages", Some(anth_body)).session_key,
            Some("user-99".into())
        );

        // 5. Native coding-agent session headers, below the router's own.
        for name in [
            "x-opencode-session",
            "x-claude-code-session-id",
            "session-id",
        ] {
            let mut native = HeaderMap::new();
            native.insert(name, HeaderValue::from_static("native"));
            assert_eq!(
                extract_session_hint(&native, "/v1/messages", Some(anth_body)).session_key,
                Some("native".into()),
                "{name}"
            );
            native.insert("x-session-id", HeaderValue::from_static("own"));
            assert_eq!(
                extract_session_hint(&native, "/v1/messages", None).session_key,
                Some("own".into()),
                "{name}"
            );
        }
    }
}
