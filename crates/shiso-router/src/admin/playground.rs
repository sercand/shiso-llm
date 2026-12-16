//! The admin chat console: send a hand-written message to one model on one
//! backend and see what comes back. It exists to answer "is this setup
//! wired up correctly", so it deliberately runs the request through
//! `proxy::proxy_request` — the same routing, header allowlist, credential
//! injection, model rename, usage teeing, pricing and logging a real client
//! request gets — rather than talking to the upstream itself.
//!
//! Two things differ from client traffic: the target is pinned to the
//! backend the operator picked (no failover masking a broken provider), and
//! the row is attributed to the synthetic `admin console` key.
//!
//! Streaming is out of scope: the console collects the whole response.
//!
//! Transcriptions are the one non-chat, non-JSON call: the UI sends the
//! audio base64-encoded in the same JSON request, and the console turns it
//! into the multipart form a client SDK would send.
//!
//! The scoring endpoints (`/v1/decisions`, `/v1/systemone`) are the other
//! non-chat calls: the console sends the newest user turn as `input` (or
//! the system prompt as `state`) plus the operator's questions, converted
//! from the editor's one array into each wire's own spelling, and shows one
//! line per scored answer.

use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::to_bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Uri, header};
use axum::response::IntoResponse;
use base64::Engine;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::config::BackendKind;
use crate::error::AppError;
use crate::proxy::{self, Dispatch};
use crate::state::AppState;
use crate::tokens::KeyRecord;

/// The endpoints the console can call and the wire format each speaks —
/// the "API type" choice. One table so the UI's list and the validation
/// here cannot drift apart.
const ENDPOINTS: &[(&str, BackendKind)] = &[
    ("/v1/chat/completions", BackendKind::Openai),
    ("/v1/responses", BackendKind::Openai),
    ("/v1/embeddings", BackendKind::Openai),
    ("/v1/messages", BackendKind::Anthropic),
    ("/v1/audio/transcriptions", BackendKind::Openai),
    ("/v1/images", BackendKind::Openai),
    ("/v1/decisions", BackendKind::Openai),
    ("/v1/systemone", BackendKind::Openai),
];

const TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";
const IMAGES: &str = "/v1/images";
const DECISIONS: &str = "/v1/decisions";
const SYSTEMONE: &str = "/v1/systemone";

/// The decision-scoring endpoints: the console sends an `input`/`state`
/// plus a `questions` JSON array instead of a transcript, and the reply is
/// scored answers, not generated text.
fn is_scoring(path: &str) -> bool {
    path == DECISIONS || path == SYSTEMONE
}

/// `response_format` values `/v1/audio/transcriptions` accepts. Which ones a
/// given model supports varies (`diarized_json` is only for the diarizing
/// models); that is the upstream's to reject, and seeing it do so is a
/// legitimate test result.
const RESPONSE_FORMATS: &[&str] = &[
    "json",
    "text",
    "srt",
    "verbose_json",
    "vtt",
    "diarized_json",
];

/// `response_format` values `/v1/images` accepts. Unset lets the provider pick
/// its default (which matters for models that reject `response_format` on the
/// wire).
const IMAGE_RESPONSE_FORMATS: &[&str] = &["b64_json", "url"];

/// `background` values `/v1/images` accepts. Unset lets the provider pick its
/// default (which matters for models that reject `background` on the wire).
const IMAGE_BACKGROUNDS: &[&str] = &["auto", "opaque", "transparent"];

/// Anthropic requires `max_tokens`; the others are happy without one.
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// Console replies are read into memory, so they are capped. Generous
/// enough for an embedding vector, small enough not to be a lever.
const MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Image generation responses often carry one or more base64-encoded PNGs
/// that exceed `MAX_RESPONSE_BYTES`.
const MAX_IMAGE_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlaygroundRequest {
    /// Backend to pin the request to.
    pub backend: String,
    /// Inbound model name — a canonical name or one of its aliases, the
    /// same string a client would send.
    pub model: String,
    /// The API type: one of `ENDPOINTS`.
    pub path: String,
    #[serde(default)]
    pub system: Option<String>,
    /// The transcript so far, oldest first. Only `user` and `assistant`
    /// turns; the system prompt has its own field because each API spells
    /// it differently. Unused (and may be empty) for a transcription.
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    /// The audio to transcribe; required by, and only used for,
    /// `/v1/audio/transcriptions`.
    #[serde(default)]
    pub audio: Option<Audio>,
    /// ISO-639-1 language of the audio, for transcriptions. Unset lets the
    /// model detect it.
    #[serde(default)]
    pub language: Option<String>,
    /// One of `RESPONSE_FORMATS`, for transcriptions. Unset is the
    /// provider's default (`json`).
    #[serde(default)]
    pub response_format: Option<String>,
    /// Vocabulary-bias keywords for transcriptions. The OpenAI SDK has no
    /// `keywords` parameter; `extra_body={"keywords": [...]}` merges the
    /// array into the multipart body as a `keywords` form field whose
    /// value is the JSON encoding — that is the wire form providers
    /// document, so the console builds the same field.
    #[serde(default)]
    pub keywords: Option<Vec<String>>,
    /// The questions to score, as raw JSON-array text; required by, and
    /// only used for, the scoring endpoints. Kept as text so a malformed
    /// array surfaces as the console's own 400 about the field, not as a
    /// JSON error on the whole console request.
    #[serde(default)]
    pub questions: Option<String>,
    /// The pictures to score (for `/v1/decisions` and `/v1/systemone`) or
    /// reference images to edit (for `/v1/images`). With any on `/v1/images`,
    /// they are sent as `input_references` so the proxy routes the call as an
    /// edit; without any, it routes as generation.
    #[serde(default)]
    pub images: Vec<Image>,
    /// Number of images to generate, for `/v1/images`.
    #[serde(default)]
    pub n: Option<u32>,
    /// Output image size (e.g. `1024x1024` or `auto`), for `/v1/images`.
    #[serde(default)]
    pub size: Option<String>,
    /// Output image quality (e.g. `auto`, `low`, `medium`, `high`,
    /// `standard`, `hd`), for `/v1/images`.
    #[serde(default)]
    pub quality: Option<String>,
    /// Output image background (`auto`, `opaque`, `transparent`), for
    /// `/v1/images`. Unset lets the provider pick its default.
    #[serde(default)]
    pub background: Option<String>,
    /// A mask over the first reference image (white marks the area to
    /// repaint), for `/v1/images` edits.
    #[serde(default)]
    pub mask: Option<Image>,
    /// A transparent overlay on the first reference image marking what to
    /// change, for `/v1/images` edits.
    #[serde(default)]
    pub markup: Option<Image>,
}

/// An uploaded picture, as the browser read it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Image {
    /// The picked file's name. Neither wire carries it; it names the file
    /// in a refusal.
    pub filename: String,
    /// The file's MIME type. System One defaults a missing one to
    /// `application/octet-stream`, since its server sniffs the bytes; the
    /// decisions data URL needs an `image/` type and refuses the file
    /// without one.
    #[serde(default)]
    pub content_type: Option<String>,
    /// The file's bytes, standard base64.
    pub data: String,
}

/// An uploaded audio file, as the browser read it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Audio {
    pub filename: String,
    /// The file's MIME type; defaults to `application/octet-stream`, which
    /// providers accept since they sniff the container anyway.
    #[serde(default)]
    pub content_type: Option<String>,
    /// The file's bytes, standard base64.
    pub data: String,
}

#[derive(Deserialize, Serialize, Clone)]
pub(crate) struct Message {
    pub role: String,
    pub content: String,
    /// The reasoning an assistant turn came back with, exactly as the reply
    /// carried it, so the next request can hand it back. Models that think
    /// are trained on transcripts that keep their earlier reasoning, and a
    /// server with a prefix cache can only continue from the end of a turn
    /// it generated if the next prompt contains that turn as generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
}

/// One reply's reasoning, in the dialect it arrived in.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Reasoning {
    /// The endpoint the reply came from. The replay shapes are not
    /// interchangeable, so a transcript continued on another API type sends
    /// its earlier turns without it.
    pub path: String,
    /// The readable trace: shown in the console, and what Chat Completions
    /// sends back as `reasoning_content`.
    #[serde(default)]
    pub text: String,
    /// The reply's own reasoning items (Responses) or thinking blocks
    /// (Messages), replayed verbatim: their ids, signatures and encrypted
    /// payloads are what the upstream checks.
    #[serde(default)]
    pub items: Vec<Value>,
}

/// One picture returned by `/v1/images`, ready for the UI to render in the
/// transcript.
#[derive(Serialize, Debug, PartialEq)]
pub(crate) struct GeneratedImage {
    /// Either an `http(s)://` URL from the upstream or a `data:image/...;base64,...`
    /// URI built from `b64_json`.
    pub url: String,
    /// The provider's rewritten prompt, when it returned one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

#[derive(Serialize)]
pub(crate) struct PlaygroundResponse {
    /// Id of the `request_logs` row for this call. The row is written
    /// asynchronously, so a reader may have to retry briefly.
    pub request_id: String,
    /// Status the router produced — the upstream's, or the router's own
    /// when it rejected the request before dispatch. Never an error of the
    /// console endpoint itself: a failed test is a result, not a fault.
    pub status: u16,
    /// Round trip as the console measured it, including reading the body.
    /// `request_logs` carries the precise upstream ttfb and duration.
    pub duration_ms: i64,
    /// The upstream body, parsed when it is JSON and a raw string when not.
    pub body: Value,
    /// The reply pulled out of `body` per dialect, or the error message
    /// when the call failed. Best-effort: an unrecognized shape leaves this
    /// null and the caller falls back to `body`.
    pub text: Option<String>,
    /// The reply's reasoning, when it carried any. The console keeps it on
    /// the assistant turn and sends it back with the next request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    /// Pictures returned by `/v1/images/generations`, when any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<GeneratedImage>,
}

pub(crate) async fn playground(
    State(state): State<AppState>,
    Json(req): Json<PlaygroundRequest>,
) -> Result<Json<PlaygroundResponse>, AppError> {
    let kind = endpoint_kind(&req.path)?;
    validate(&req)?;

    // Resolved up front so a misconfigured pairing is a clear 400 about the
    // form rather than a routing error from inside the proxy.
    let routing = state.routing();
    let route = routing
        .routes
        .get(&req.model)
        .ok_or_else(|| AppError::UnknownModel(req.model.clone()))?;
    if route.targets_on(&req.backend, kind).is_empty() {
        return Err(AppError::BadRequest(format!(
            "model {:?} has no target on backend {:?} serving {}",
            req.model, req.backend, req.path
        )));
    }

    let (body, content_type) = if req.path == TRANSCRIPTIONS {
        build_form(&req)?
    } else {
        let body = build_body(&req)?;
        let body = Bytes::from(serde_json::to_vec(&body).expect("serializing a Value cannot fail"));
        (body, HeaderValue::from_static("application/json"))
    };
    let uri: Uri = req
        .path
        .parse()
        .map_err(|_| AppError::BadRequest(format!("invalid path {:?}", req.path)))?;

    let dispatch = Dispatch {
        pin_backend: req.backend.clone(),
        row_id: uuid::Uuid::new_v4().to_string(),
    };
    let request_id = dispatch.row_id.clone();

    let started = Instant::now();
    let response = match proxy::proxy_request(proxy::ProxyRequestDesc {
        state,
        key: Arc::new(KeyRecord::admin_console()),
        method: Method::POST,
        uri,
        headers: console_headers(content_type),
        body,
        dispatch: Some(dispatch),
    })
    .await
    {
        Ok(resp) => resp,
        // A rejection is the test's answer, so it is rendered like any
        // other upstream reply instead of failing the console call.
        Err(err) => err.into_response(),
    };

    let status = response.status().as_u16();
    let max_bytes = if req.path == IMAGES {
        MAX_IMAGE_RESPONSE_BYTES
    } else {
        MAX_RESPONSE_BYTES
    };
    let bytes = to_bytes(response.into_body(), max_bytes)
        .await
        .map_err(|e| AppError::Internal(format!("reading upstream response: {e}")))?;
    let duration_ms = started.elapsed().as_millis() as i64;

    let body: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
    let ok = (200..300).contains(&status);
    let text = if ok {
        extract_text(&req.path, &body)
    } else {
        error_message(&body)
    };
    let reasoning = if ok {
        extract_reasoning(&req.path, &body)
    } else {
        None
    };
    let images = if ok {
        extract_images(&req.path, &body)
    } else {
        Vec::new()
    };

    Ok(Json(PlaygroundResponse {
        request_id,
        status,
        duration_ms,
        body,
        text,
        reasoning,
        images,
    }))
}

fn endpoint_kind(path: &str) -> Result<BackendKind, AppError> {
    ENDPOINTS
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, kind)| *kind)
        .ok_or_else(|| {
            let known: Vec<&str> = ENDPOINTS.iter().map(|(p, _)| *p).collect();
            AppError::BadRequest(format!(
                "path must be one of {} (got {path:?})",
                known.join(", ")
            ))
        })
}

fn validate(req: &PlaygroundRequest) -> Result<(), AppError> {
    if is_scoring(&req.path) && req.questions.as_deref().is_none_or(|q| q.trim().is_empty()) {
        return Err(AppError::BadRequest(
            "the scoring endpoints need a questions JSON array".into(),
        ));
    }
    if req.path == TRANSCRIPTIONS {
        if req.audio.is_none() {
            return Err(AppError::BadRequest(
                "attach an audio file to transcribe".into(),
            ));
        }
        if let Some(lang) = req
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            && (lang.len() > 16 || !lang.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
        {
            return Err(AppError::BadRequest(format!(
                "invalid language code {lang:?}"
            )));
        }
        if let Some(f) = req.response_format.as_deref().filter(|f| !f.is_empty())
            && !RESPONSE_FORMATS.contains(&f)
        {
            return Err(AppError::BadRequest(format!(
                "response_format must be one of {} (got {f:?})",
                RESPONSE_FORMATS.join(", ")
            )));
        }
    } else if req.messages.is_empty() {
        return Err(AppError::BadRequest("send at least one message".into()));
    }
    let overlays = [
        ("mask", req.mask.is_some()),
        ("markup", req.markup.is_some()),
    ];
    for (field, set) in overlays {
        if set && req.path != IMAGES {
            return Err(AppError::BadRequest(format!(
                "{field} is only sent on {IMAGES}"
            )));
        }
        // Both apply to the first reference image; without one the
        // request would be a generation with a stray overlay.
        if set && req.images.is_empty() {
            return Err(AppError::BadRequest(format!(
                "{field} needs a reference image to apply to"
            )));
        }
    }
    if req.mask.is_some() && req.markup.is_some() {
        return Err(AppError::BadRequest(
            "attach either a mask or a markup image, not both".into(),
        ));
    }
    if req.path == IMAGES {
        if req.n == Some(0) {
            return Err(AppError::BadRequest("n must be at least 1".into()));
        }
        if let Some(bg) = req
            .background
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty())
            && !IMAGE_BACKGROUNDS.contains(&bg)
        {
            return Err(AppError::BadRequest(format!(
                "background must be one of {} (got {bg:?})",
                IMAGE_BACKGROUNDS.join(", ")
            )));
        }
        if let Some(f) = req
            .response_format
            .as_deref()
            .map(str::trim)
            .filter(|f| !f.is_empty())
            && !IMAGE_RESPONSE_FORMATS.contains(&f)
        {
            return Err(AppError::BadRequest(format!(
                "response_format must be one of {} (got {f:?})",
                IMAGE_RESPONSE_FORMATS.join(", ")
            )));
        }
    }
    for m in &req.messages {
        if !matches!(m.role.as_str(), "user" | "assistant") {
            return Err(AppError::BadRequest(format!(
                "message role must be user or assistant (got {:?})",
                m.role
            )));
        }
    }
    if let Some(t) = req.temperature
        && (!t.is_finite() || t < 0.0)
    {
        return Err(AppError::BadRequest(
            "temperature must be a non-negative number".into(),
        ));
    }
    Ok(())
}

/// Builds the upstream body in the dialect the chosen endpoint speaks. The
/// console keeps one transcript and one system prompt; each API spells them
/// differently, and that difference is exactly what this screen tests.
fn build_body(req: &PlaygroundRequest) -> Result<Value, AppError> {
    let turns: Vec<Value> = req
        .messages
        .iter()
        .flat_map(|m| turn(&req.path, m))
        .collect();
    let system = req
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut body = json!({ "model": req.model });
    let obj = body.as_object_mut().expect("object literal");
    match req.path.as_str() {
        "/v1/chat/completions" => {
            let mut messages = Vec::with_capacity(turns.len() + 1);
            if let Some(s) = system {
                messages.push(json!({"role": "system", "content": s}));
            }
            messages.extend(turns);
            obj.insert("messages".into(), Value::Array(messages));
            if let Some(n) = req.max_tokens {
                obj.insert("max_tokens".into(), json!(n));
            }
        }
        "/v1/responses" => {
            obj.insert("input".into(), Value::Array(turns));
            if let Some(s) = system {
                obj.insert("instructions".into(), json!(s));
            }
            if let Some(n) = req.max_tokens {
                obj.insert("max_output_tokens".into(), json!(n));
            }
        }
        "/v1/messages" => {
            // The only endpoint where max_tokens is mandatory.
            obj.insert(
                "max_tokens".into(),
                json!(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
            );
            if let Some(s) = system {
                obj.insert("system".into(), json!(s));
            }
            obj.insert("messages".into(), Value::Array(turns));
        }
        "/v1/embeddings" => {
            // Not a conversation: the newest user turn is the input, and
            // the system prompt and token cap do not apply.
            let input = newest_user(req, "embeddings")?;
            obj.insert("input".into(), json!(input.content));
            return Ok(body);
        }
        IMAGES => {
            // Unified image endpoint: the newest user turn is the prompt;
            // optional reference images go in `input_references` so the proxy
            // converts to generation (none) or edit (one or more) per target.
            let prompt = newest_user(req, "images")?;
            obj.insert("prompt".into(), json!(prompt.content));
            // Every picture goes as an OpenRouter content part, the shape
            // the proxy reads `input_references`, `mask` and `markup` in.
            let part = |image: &Image| -> Result<Value, AppError> {
                Ok(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:{};base64,{}", image_media_type(image)?, image.data),
                    },
                }))
            };
            if !req.images.is_empty() {
                let refs: Vec<Value> = req.images.iter().map(part).collect::<Result<_, _>>()?;
                obj.insert("input_references".into(), Value::Array(refs));
            }
            for (key, image) in [("mask", &req.mask), ("markup", &req.markup)] {
                if let Some(image) = image {
                    obj.insert(key.into(), part(image)?);
                }
            }
            if let Some(n) = req.n {
                obj.insert("n".into(), json!(n));
            }
            if let Some(size) = req.size.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                obj.insert("size".into(), json!(size));
            }
            if let Some(quality) = req
                .quality
                .as_deref()
                .map(str::trim)
                .filter(|q| !q.is_empty())
            {
                obj.insert("quality".into(), json!(quality));
            }
            if let Some(bg) = req
                .background
                .as_deref()
                .map(str::trim)
                .filter(|b| !b.is_empty())
            {
                obj.insert("background".into(), json!(bg));
            }
            if let Some(fmt) = req
                .response_format
                .as_deref()
                .map(str::trim)
                .filter(|f| !f.is_empty())
            {
                obj.insert("response_format".into(), json!(fmt));
            }
            return Ok(body);
        }
        DECISIONS => {
            // Not a conversation either: the newest user turn is the
            // input; the questions come from the console's own field.
            // Temperature is a decisions knob, so it is forwarded. With
            // picked images the input becomes the wire's message form - one
            // user message, the turn's text first, then one `input_image`
            // data URL per picture, since a string input cannot carry one;
            // without images it is the plain string.
            let input = newest_user(req, "decisions")?;
            let input_value = if req.images.is_empty() {
                json!(input.content)
            } else {
                let mut parts = vec![json!({"type": "input_text", "text": input.content})];
                for image in &req.images {
                    parts.push(json!({
                        "type": "input_image",
                        "image_url": format!("data:{};base64,{}", image_media_type(image)?, image.data),
                    }));
                }
                json!([{"role": "user", "content": parts}])
            };
            obj.insert("input".into(), input_value);
            obj.insert("questions".into(), decisions_questions(req)?);
            if let Some(t) = req.temperature {
                obj.insert("temperature".into(), json!(t));
            }
            return Ok(body);
        }
        SYSTEMONE => {
            // The system prompt doubles as the System One `state`; a blank
            // one is legal there, so it is sent as the empty string.
            // Temperature is deliberately NOT forwarded: the systemone wire
            // refuses it with any value, scoring always runs at 1.0. The
            // editor's array becomes the official map here — the page
            // script keeps one editor for both scoring endpoints and the
            // dialect stays Rust's — and picked images ride as clef's
            // base64-object items, placed before the state by the server.
            obj.insert("state".into(), json!(system.unwrap_or("")));
            obj.insert("questions".into(), systemone_questions(req)?);
            if !req.images.is_empty() {
                let images: Vec<Value> = req
                    .images
                    .iter()
                    .map(|image| {
                        json!({
                            "content_type": image
                                .content_type
                                .as_deref()
                                .unwrap_or("application/octet-stream"),
                            "base64": image.data,
                        })
                    })
                    .collect();
                obj.insert("images".into(), Value::Array(images));
            }
            return Ok(body);
        }
        other => return Err(AppError::BadRequest(format!("unsupported path {other:?}"))),
    }
    if let Some(t) = req.temperature {
        obj.insert("temperature".into(), json!(t));
    }
    Ok(body)
}

/// The newest user turn — the one field the non-conversational endpoints
/// can read a console transcript into.
fn newest_user<'a>(req: &'a PlaygroundRequest, what: &str) -> Result<&'a Message, AppError> {
    req.messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .ok_or_else(|| AppError::BadRequest(format!("{what} need a user message")))
}

/// The console's questions field as the JSON array the scoring endpoints
/// expect. Refused loudly: a scoring request without questions has nothing
/// to score, and a malformed array is the console's error to name, not the
/// upstream's to guess at.
fn parse_questions(req: &PlaygroundRequest) -> Result<Value, AppError> {
    let raw = req
        .questions
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .ok_or_else(|| AppError::BadRequest("send a questions JSON array".into()))?;
    let parsed: Value = serde_json::from_str(raw)
        .map_err(|e| AppError::BadRequest(format!("questions is not valid JSON: {e}")))?;
    if !parsed.is_array() {
        return Err(AppError::BadRequest(
            "questions must be a JSON array".into(),
        ));
    }
    Ok(parsed)
}

/// A picked image's media type, which the decisions wire spells inside its
/// data URL and requires to be `image/<subtype>`. A file the browser could
/// not type is refused by name rather than sent as a guess the server would
/// refuse with a less useful message.
fn image_media_type(image: &Image) -> Result<&str, AppError> {
    image
        .content_type
        .as_deref()
        .map(str::trim)
        .filter(|t| t.len() > "image/".len() && t.starts_with("image/") && !t.contains([';', ',']))
        .ok_or_else(|| {
            AppError::BadRequest(format!(
                "image {:?} has no image media type ({:?}); the decisions wire needs one",
                image.filename,
                image.content_type.as_deref().unwrap_or("")
            ))
        })
}

/// The console's editor array as the official decisions questions array:
/// `id` becomes `name`, `yes_no` becomes `predicate`, `question` becomes
/// `instructions`, `options` become `choices`, and each `levels` label
/// becomes a `{"label"}` level. A blank id is already dropped by the page,
/// which leaves the question answering by position. Keys the conversion does
/// not consume pass through untouched for the server's `deny_unknown_fields`
/// to judge; an unknown `type` is the console's own 400, since it has no
/// official spelling to convert to.
fn decisions_questions(req: &PlaygroundRequest) -> Result<Value, AppError> {
    let parsed = parse_questions(req)?;
    let entries = parsed.as_array().expect("parse_questions returns an array");
    let mut questions = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let fields = entry.as_object().ok_or_else(|| {
            AppError::BadRequest(format!("questions[{index}] must be a JSON object"))
        })?;
        let wire_type = match fields.get("type").and_then(Value::as_str) {
            Some("yes_no") => "predicate",
            Some("choice") => "choice",
            Some("score") => "score",
            other => {
                return Err(AppError::BadRequest(format!(
                    "questions[{index}] has unknown type {other:?} (expected yes_no, choice or score)"
                )));
            }
        };
        let mut out = Map::new();
        if let Some(id) = fields.get("id") {
            out.insert("name".into(), id.clone());
        }
        out.insert("type".into(), json!(wire_type));
        if let Some(question) = fields.get("question") {
            out.insert("instructions".into(), question.clone());
        }
        if let Some(options) = fields.get("options") {
            out.insert("choices".into(), options.clone());
        }
        if let Some(levels) = fields.get("levels") {
            // A bare string is the editor's spelling of a level's label; any
            // other shape rides as written for the server to judge.
            let levels = match levels {
                Value::Array(items) => Value::Array(
                    items
                        .iter()
                        .map(|item| match item {
                            Value::String(label) => json!({"label": label}),
                            other => other.clone(),
                        })
                        .collect(),
                ),
                other => other.clone(),
            };
            out.insert("levels".into(), levels);
        }
        for (key, value) in fields {
            if !matches!(
                key.as_str(),
                "id" | "type" | "question" | "options" | "levels"
            ) {
                out.insert(key.clone(), value.clone());
            }
        }
        questions.push(Value::Object(out));
    }
    Ok(Value::Array(questions))
}

/// The console's editor array as the official System One questions map:
/// each entry becomes a map entry keyed by its `id`, `yes_no` becomes
/// `noul` (the `yes`/`no` wordings, when the entry carries them, move to
/// `criteria`'s official `true`/`false` keys), `choice` options become a
/// criteria map whose `null` values say "no description", and `score`
/// levels become the criteria array. Keys the conversion does not consume
/// pass through untouched: the server's `deny_unknown_fields` refuses them,
/// and the console does not re-validate what the server already validates.
/// A missing or blank `id`, a duplicated `id` and an unknown `type` are the
/// console's own 400s — the map cannot be keyed without an id, two entries
/// under one id would collapse to one question, and a type the conversion
/// does not know has no official spelling to convert to.
fn systemone_questions(req: &PlaygroundRequest) -> Result<Value, AppError> {
    let parsed = parse_questions(req)?;
    let entries = parsed.as_array().expect("parse_questions returns an array");
    let mut questions = Map::new();
    for (index, entry) in entries.iter().enumerate() {
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                AppError::BadRequest(format!(
                    "every systemone question needs a non-blank id (entry {index})"
                ))
            })?;
        // The map keys by id, so a second entry under one id would `insert`
        // over the first and silently drop a question the operator wrote;
        // the duplicate is refused by name, as the blank id above is.
        if questions.contains_key(id) {
            return Err(AppError::BadRequest(format!(
                "duplicate systemone question id {id:?} (entry {index})"
            )));
        }
        let (wire_type, criteria) = match entry.get("type").and_then(Value::as_str) {
            Some("yes_no") => {
                let mut criteria = Map::new();
                if let Some(yes) = entry.get("yes") {
                    criteria.insert("true".into(), yes.clone());
                }
                if let Some(no) = entry.get("no") {
                    criteria.insert("false".into(), no.clone());
                }
                (
                    "noul",
                    (!criteria.is_empty()).then(|| Value::Object(criteria)),
                )
            }
            Some("choice") => {
                let criteria = match entry.get("options") {
                    // A missing options list stays a missing criteria: the
                    // server names that absence. A non-array one cannot
                    // become a map, and a non-string option cannot become a
                    // key — those are the conversion's own impossibilities,
                    // not re-validation.
                    Some(Value::Array(options)) => {
                        let mut criteria = Map::new();
                        for option in options {
                            let name = option.as_str().ok_or_else(|| {
                                AppError::BadRequest(format!(
                                    "questions[{index}] has a non-string option: the criteria map keys by name"
                                ))
                            })?;
                            criteria.insert(name.to_string(), Value::Null);
                        }
                        Some(Value::Object(criteria))
                    }
                    Some(_) => {
                        return Err(AppError::BadRequest(format!(
                            "questions[{index}] options must be a JSON array"
                        )));
                    }
                    None => None,
                };
                ("choice", criteria)
            }
            // The levels ride as spelled: a non-array is the server's 422.
            Some("score") => ("score", entry.get("levels").cloned()),
            other => {
                return Err(AppError::BadRequest(format!(
                    "questions[{index}] has unknown type {other:?} (expected yes_no, choice or score)"
                )));
            }
        };
        let mut out = Map::new();
        out.insert("type".into(), json!(wire_type));
        if let Some(question) = entry.get("question") {
            out.insert("instructions".into(), question.clone());
        }
        if let Some(criteria) = criteria {
            out.insert("criteria".into(), criteria);
        }
        for (key, value) in entry
            .as_object()
            .expect("the id lookup only succeeds on an object")
        {
            if !matches!(
                key.as_str(),
                "id" | "type" | "question" | "options" | "levels" | "yes" | "no"
            ) {
                out.insert(key.clone(), value.clone());
            }
        }
        questions.insert(id.to_string(), Value::Object(out));
    }
    Ok(Value::Object(questions))
}

/// Builds a transcription request the way the OpenAI SDK does: a multipart
/// form with the file and the options as text fields. Returns the body and
/// its content type, which carries the boundary.
fn build_form(req: &PlaygroundRequest) -> Result<(Bytes, HeaderValue), AppError> {
    let audio = req
        .audio
        .as_ref()
        .ok_or_else(|| AppError::BadRequest("attach an audio file".into()))?;
    let data = base64::engine::general_purpose::STANDARD
        .decode(audio.data.trim())
        .map_err(|e| AppError::BadRequest(format!("audio is not valid base64: {e}")))?;
    if data.is_empty() {
        return Err(AppError::BadRequest("the audio file is empty".into()));
    }
    // A fresh random boundary can't occur in the audio in any way that
    // matters; the quotes and line breaks stripped from the filename are
    // the only characters that could break out of its header.
    let boundary = format!("llm-router-{}", uuid::Uuid::new_v4().simple());
    let filename: String = audio
        .filename
        .chars()
        .filter(|c| !matches!(c, '"' | '\\' | '\r' | '\n'))
        .collect();
    let file_type = audio
        .content_type
        .as_deref()
        .filter(|t| !t.is_empty() && !t.contains(['\r', '\n']))
        .unwrap_or("application/octet-stream");

    let mut body = Vec::with_capacity(data.len() + 1024);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
             Content-Type: {file_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&data);
    let mut field = |name: &str, value: &str| {
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}"
            )
            .as_bytes(),
        );
    };
    field("model", &req.model);
    let nonblank = |v: &Option<String>| {
        v.as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(str::to_string)
    };
    if let Some(lang) = nonblank(&req.language) {
        field("language", &lang);
    }
    // Word bias the OpenAI SDK exposes only as `extra_body={"keywords":
    // [...]}`: on a multipart request the SDK merges that into the form,
    // JSON-encoding the array as the field value. Build the same field —
    // JSON escaping is also what keeps the value a single line.
    let keywords: Vec<&str> = req
        .keywords
        .iter()
        .flatten()
        .map(String::as_str)
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .collect();
    if !keywords.is_empty() {
        field(
            "keywords",
            &serde_json::to_string(&keywords).expect("a string array serializes"),
        );
    }
    // The console's one free-text option doubles as the transcription
    // prompt: vocabulary and spelling hints for the model.
    if let Some(prompt) = nonblank(&req.system) {
        field("prompt", &prompt);
    }
    if let Some(format) = nonblank(&req.response_format) {
        // Diarization needs a chunking strategy for anything over 30 s;
        // `auto` is what the SDK examples use.
        if format == "diarized_json" {
            field("chunking_strategy", "auto");
        }
        field("response_format", &format);
    }
    if let Some(t) = req.temperature {
        field("temperature", &t.to_string());
    }
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let content_type = HeaderValue::try_from(format!("multipart/form-data; boundary={boundary}"))
        .expect("boundary is ascii");
    Ok((Bytes::from(body), content_type))
}

/// One transcript turn as the endpoint's items: a plain turn, or an assistant
/// turn with its reasoning handed back the way that API carries it.
fn turn(path: &str, m: &Message) -> Vec<Value> {
    let plain = json!({"role": m.role, "content": m.content});
    let Some(r) = m
        .reasoning
        .as_ref()
        .filter(|r| m.role == "assistant" && r.path == path)
    else {
        return vec![plain];
    };
    match path {
        "/v1/chat/completions" if !r.text.is_empty() => vec![json!({
            "role": "assistant",
            "content": m.content,
            "reasoning_content": r.text,
        })],
        // Output items go back as input items, reasoning first, which is
        // the order the reply produced them in.
        "/v1/responses" if !r.items.is_empty() => {
            let mut out = r.items.clone();
            out.push(plain);
            out
        }
        "/v1/messages" if !r.items.is_empty() => {
            let mut blocks = r.items.clone();
            if !m.content.is_empty() {
                blocks.push(json!({"type": "text", "text": m.content}));
            }
            vec![json!({"role": "assistant", "content": blocks})]
        }
        _ => vec![plain],
    }
}

/// Pulls a successful reply's reasoning out per dialect, or `None` when it
/// carried none.
fn extract_reasoning(path: &str, body: &Value) -> Option<Reasoning> {
    let texts = |parts: &Value| -> String {
        parts
            .as_array()
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
    };
    let (text, items) = match path {
        // `reasoning_content` is the common spelling; some servers use
        // `reasoning`.
        "/v1/chat/completions" => {
            let msg = &body["choices"][0]["message"];
            let text = msg["reasoning_content"]
                .as_str()
                .or_else(|| msg["reasoning"].as_str())
                .unwrap_or_default()
                .to_string();
            (text, Vec::new())
        }
        "/v1/responses" => {
            let items: Vec<Value> = body["output"]
                .as_array()?
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .cloned()
                .collect();
            // The summary is what most servers fill; raw reasoning text,
            // when a server sends it, sits in `content`.
            let text = items
                .iter()
                .map(|item| {
                    let summary = texts(&item["summary"]);
                    if summary.is_empty() {
                        texts(&item["content"])
                    } else {
                        summary
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            (text, items)
        }
        "/v1/messages" => {
            let items: Vec<Value> = body["content"]
                .as_array()?
                .iter()
                .filter(|b| b["type"] == "thinking" || b["type"] == "redacted_thinking")
                .cloned()
                .collect();
            let text = items
                .iter()
                .filter_map(|b| b["thinking"].as_str())
                .collect::<Vec<_>>()
                .join("\n");
            (text, items)
        }
        _ => return None,
    };
    (!text.is_empty() || !items.is_empty()).then(|| Reasoning {
        path: path.to_string(),
        text,
        items,
    })
}

/// Pulls the reply out of a successful response per dialect. Best-effort by
/// design — the raw body always rides along, so an unfamiliar shape degrades
/// to "no text extracted" instead of an error.
fn extract_text(path: &str, body: &Value) -> Option<String> {
    let joined = |parts: &Vec<Value>| {
        let s: String = parts
            .iter()
            .filter_map(|c| c.get("text").and_then(Value::as_str))
            .collect();
        (!s.is_empty()).then_some(s)
    };
    match path {
        "/v1/chat/completions" => body["choices"][0]["message"]["content"]
            .as_str()
            .map(str::to_string),
        // Responses returns a list of output items; the message item's
        // content holds the output_text parts. `output_text` itself is an
        // SDK convenience field and is not always on the wire.
        "/v1/responses" => {
            let s: String = body["output"]
                .as_array()?
                .iter()
                .filter_map(|item| item["content"].as_array())
                .filter_map(joined)
                .collect();
            (!s.is_empty()).then_some(s)
        }
        "/v1/messages" => joined(body["content"].as_array()?),
        // `text`/`srt`/`vtt` come back as plain text, which the caller
        // already turned into a JSON string. Diarized output is shown one
        // speaker turn per line, since the joined `text` loses who spoke.
        TRANSCRIPTIONS => {
            if let Some(s) = body.as_str() {
                return Some(s.to_string());
            }
            let segments = body["segments"]
                .as_array()
                .filter(|s| s.iter().any(|s| s["speaker"].is_string()));
            if let Some(segments) = segments {
                let lines: Vec<String> = segments
                    .iter()
                    .map(|s| {
                        let at = s["start"]
                            .as_f64()
                            .map(|t| format!("[{t:.1}s] "))
                            .unwrap_or_default();
                        let who = s["speaker"].as_str().unwrap_or("?");
                        format!("{at}{who}: {}", s["text"].as_str().unwrap_or("").trim())
                    })
                    .collect();
                return Some(lines.join("\n"));
            }
            body["text"].as_str().map(str::to_string)
        }
        "/v1/embeddings" => {
            let dims = body["data"][0]["embedding"].as_array()?.len();
            let count = body["data"].as_array().map_or(1, Vec::len);
            Some(format!("{count} embedding vector(s), {dims} dimensions"))
        }
        IMAGES => {
            let count = body["data"].as_array()?.len();
            (count > 0).then(|| {
                format!(
                    "Generated {count} image{}",
                    if count == 1 { "" } else { "s" }
                )
            })
        }
        // One line per answer, in question order: the chosen value, a
        // predicate's yes probability, or the expected score - whichever the
        // answer carries. An unnamed question answers by position.
        DECISIONS => {
            let answers = body["answers"].as_array()?;
            let lines: Vec<String> = answers
                .iter()
                .enumerate()
                .map(|(index, ans)| {
                    let name = ans["name"]
                        .as_str()
                        .map_or_else(|| format!("#{}", index + 1), str::to_string);
                    let shown = match ans["type"].as_str() {
                        Some("predicate") => ans["probability"]
                            .as_f64()
                            .map(|p| format!("P(yes) {p:.3}")),
                        Some("choice") => match &ans["choice"] {
                            Value::String(s) => Some(s.clone()),
                            Value::Null => None,
                            other => Some(other.to_string()),
                        },
                        Some("score") => ans["score"].as_f64().map(|s| format!("{s:.3}")),
                        _ => None,
                    };
                    format!("{name}: {}", shown.as_deref().unwrap_or("?"))
                })
                .collect();
            (!lines.is_empty()).then(|| lines.join("\n"))
        }
        // One line per answer, in request order (the answers object is
        // insertion-ordered): the chosen label or the expected score, and a
        // noul answer's yes probability as-is.
        SYSTEMONE => {
            let answers = body["answers"].as_object()?;
            let lines: Vec<String> = answers
                .iter()
                .map(|(id, ans)| {
                    let shown = match ans
                        .get("choice")
                        .or_else(|| ans.get("answer"))
                        .or_else(|| ans.get("noul"))
                    {
                        Some(Value::String(s)) => s.clone(),
                        Some(v @ Value::Number(_)) => v.to_string(),
                        _ => ans["score"]
                            .as_f64()
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| "?".to_string()),
                    };
                    format!("{id}: {shown}")
                })
                .collect();
            (!lines.is_empty()).then(|| lines.join("\n"))
        }
        _ => None,
    }
}

/// Pulls generated pictures out of an `/v1/images` response so the console can
/// display them directly. Only `http(s)://` and `data:image/` URLs are
/// accepted; base64 payloads are wrapped as `data:<mime>;base64,...` using
/// `output_format` when present or magic-byte sniffing otherwise.
fn extract_images(path: &str, body: &Value) -> Vec<GeneratedImage> {
    if path != IMAGES {
        return Vec::new();
    }
    let Some(items) = body["data"].as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let revised_prompt = item["revised_prompt"].as_str().map(str::to_string);
        if let Some(url) = item["url"].as_str().map(str::trim).filter(|u| {
            u.starts_with("https://") || u.starts_with("http://") || u.starts_with("data:image/")
        }) {
            out.push(GeneratedImage {
                url: url.to_string(),
                revised_prompt,
            });
        } else if let Some(b64) = item["b64_json"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mime = image_mime(body, b64);
            out.push(GeneratedImage {
                url: format!("data:{mime};base64,{b64}"),
                revised_prompt,
            });
        }
    }
    out
}

fn image_mime(body: &Value, b64: &str) -> &'static str {
    match body["output_format"].as_str() {
        Some("png") => return "image/png",
        Some("jpeg" | "jpg") => return "image/jpeg",
        Some("webp") => return "image/webp",
        Some("gif") => return "image/gif",
        _ => {}
    }
    if b64.starts_with("iVBOR") {
        "image/png"
    } else if b64.starts_with("/9j/") {
        "image/jpeg"
    } else if b64.starts_with("UklGR") {
        "image/webp"
    } else if b64.starts_with("R0lGOD") {
        "image/gif"
    } else {
        "image/png"
    }
}

/// OpenAI and Anthropic both nest the message under `error`; the router's
/// own errors use the same shape.
fn error_message(body: &Value) -> Option<String> {
    body["error"]["message"]
        .as_str()
        .map(str::to_string)
        .or_else(|| body.as_str().map(str::to_string))
}

/// The console's own headers. `upstream_headers` builds the outbound set
/// from these, so the User-Agent identifies console traffic upstream.
fn console_headers(content_type: HeaderValue) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, content_type);
    headers.insert(
        header::USER_AGENT,
        HeaderValue::from_static(concat!(
            "llm-router-admin-console/",
            env!("CARGO_PKG_VERSION")
        )),
    );
    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(path: &str) -> PlaygroundRequest {
        PlaygroundRequest {
            backend: "b1".into(),
            model: "m".into(),
            path: path.into(),
            system: Some("be brief".into()),
            messages: vec![
                Message {
                    role: "user".into(),
                    content: "hi".into(),
                    reasoning: None,
                },
                Message {
                    role: "assistant".into(),
                    content: "hello".into(),
                    reasoning: None,
                },
                Message {
                    role: "user".into(),
                    content: "again".into(),
                    reasoning: None,
                },
            ],
            max_tokens: Some(64),
            temperature: None,
            audio: None,
            language: None,
            response_format: None,
            keywords: None,
            questions: None,
            images: Vec::new(),
            n: None,
            size: None,
            quality: None,
            background: None,
            mask: None,
            markup: None,
        }
    }

    fn transcription(format: Option<&str>) -> PlaygroundRequest {
        let mut r = req(TRANSCRIPTIONS);
        r.messages.clear();
        r.system = Some("Otsimo".into());
        r.language = Some("tr".into());
        r.response_format = format.map(str::to_string);
        r.keywords = Some(vec!["Otsimo".into(), "  ".into(), " Grok 3 ".into()]);
        r.audio = Some(Audio {
            filename: "a\"b.mp3".into(),
            content_type: Some("audio/mpeg".into()),
            data: base64::engine::general_purpose::STANDARD.encode(b"\x00\xffaudio"),
        });
        r
    }

    #[test]
    fn transcription_form_is_what_the_router_probes() {
        let r = transcription(Some("diarized_json"));
        validate(&r).unwrap();
        let (body, ct) = build_form(&r).unwrap();
        let boundary = crate::multipart::boundary(ct.to_str().unwrap()).unwrap();
        let probe = crate::multipart::probe(&body, boundary).expect("a well-formed form");
        assert_eq!(probe.model.as_deref(), Some("m"));

        let text = String::from_utf8_lossy(&body);
        assert!(
            text.contains("filename=\"ab.mp3\"\r\nContent-Type: audio/mpeg\r\n\r\n"),
            "{text}"
        );
        assert!(
            body.windows(7).any(|w| w == b"\x00\xffaudio"),
            "audio bytes are raw, not base64"
        );
        for (name, value) in [
            ("language", "tr"),
            ("prompt", "Otsimo"),
            ("response_format", "diarized_json"),
            ("chunking_strategy", "auto"),
            ("keywords", r#"["Otsimo","Grok 3"]"#),
        ] {
            assert!(
                text.contains(&format!("name=\"{name}\"\r\n\r\n{value}\r\n")),
                "{name}: {text}"
            );
        }
    }

    #[test]
    fn transcription_form_omits_unset_options() {
        let mut r = transcription(None);
        r.language = Some(" ".into());
        r.system = None;
        r.keywords = Some(vec![" ".into()]);
        let (body, _) = build_form(&r).unwrap();
        let text = String::from_utf8_lossy(&body);
        for name in [
            "language",
            "prompt",
            "response_format",
            "chunking_strategy",
            "temperature",
            "keywords",
        ] {
            assert!(
                !text.contains(&format!("name=\"{name}\"")),
                "{name}: {text}"
            );
        }
    }

    #[test]
    fn transcription_validation() {
        let mut r = transcription(Some("json"));
        validate(&r).unwrap();
        r.response_format = Some("mp3".into());
        assert!(validate(&r).is_err());
        let mut r = transcription(None);
        r.language = Some("en\r\nX".into());
        assert!(validate(&r).is_err(), "the language becomes a form value");
        let mut r = transcription(None);
        r.audio = None;
        assert!(validate(&r).is_err());
        let mut r = transcription(None);
        r.audio.as_mut().unwrap().data = "not base64!".into();
        assert!(build_form(&r).is_err());
    }

    #[test]
    fn extracts_transcription_text_per_format() {
        assert_eq!(
            extract_text(TRANSCRIPTIONS, &json!({"text": "hello"})).as_deref(),
            Some("hello")
        );
        assert_eq!(
            extract_text(
                TRANSCRIPTIONS,
                &json!("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
            )
            .as_deref(),
            Some("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
        );
        let diarized = json!({"text": "hi there", "segments": [
            {"speaker": "A", "start": 0.0, "end": 1.2, "text": " hi"},
            {"speaker": "B", "start": 1.25, "end": 2.0, "text": "there"}
        ]});
        assert_eq!(
            extract_text(TRANSCRIPTIONS, &diarized).as_deref(),
            Some("[0.0s] A: hi\n[1.2s] B: there")
        );
        // verbose_json segments carry no speaker: the joined text is shown.
        let verbose = json!({"text": "hi", "segments": [{"start": 0.0, "text": "hi"}]});
        assert_eq!(
            extract_text(TRANSCRIPTIONS, &verbose).as_deref(),
            Some("hi")
        );
    }

    #[test]
    fn chat_completions_body_puts_system_first() {
        let b = build_body(&req("/v1/chat/completions")).unwrap();
        assert_eq!(b["model"], "m");
        assert_eq!(b["messages"][0]["role"], "system");
        assert_eq!(b["messages"][0]["content"], "be brief");
        assert_eq!(b["messages"][1]["content"], "hi");
        assert_eq!(b["messages"][3]["content"], "again");
        assert_eq!(b["max_tokens"], 64);
        assert!(b.get("temperature").is_none(), "unset options are omitted");
    }

    #[test]
    fn responses_body_uses_input_and_instructions() {
        let b = build_body(&req("/v1/responses")).unwrap();
        assert_eq!(b["instructions"], "be brief");
        assert_eq!(b["input"][0]["role"], "user");
        assert_eq!(b["input"].as_array().unwrap().len(), 3);
        assert_eq!(b["max_output_tokens"], 64);
        assert!(b.get("messages").is_none());
    }

    #[test]
    fn anthropic_body_hoists_system_and_always_sets_max_tokens() {
        let b = build_body(&req("/v1/messages")).unwrap();
        assert_eq!(b["system"], "be brief");
        assert_eq!(b["messages"][0]["content"], "hi");
        assert_eq!(b["max_tokens"], 64);

        let mut r = req("/v1/messages");
        r.max_tokens = None;
        r.system = Some("   ".into());
        let b = build_body(&r).unwrap();
        assert_eq!(b["max_tokens"], DEFAULT_MAX_TOKENS);
        assert!(
            b.get("system").is_none(),
            "a blank system prompt is dropped"
        );
    }

    #[test]
    fn embeddings_body_takes_the_newest_user_turn() {
        let b = build_body(&req("/v1/embeddings")).unwrap();
        assert_eq!(b["input"], "again");
        assert!(b.get("messages").is_none());
        assert!(b.get("max_tokens").is_none());
        assert!(b.get("system").is_none());
    }

    /// `req(path)` with a two-question scoring array in its questions field.
    fn with_questions(path: &str) -> PlaygroundRequest {
        let mut r = req(path);
        r.questions = Some(
            r#"[{"id":"q1","type":"yes_no","question":"Is this about billing?"},
                {"id":"q2","type":"choice","question":"What is it?","options":["a bug","a feature"]}]"#
                .into(),
        );
        r
    }

    #[test]
    fn decisions_body_sends_input_and_questions_and_forwards_temperature() {
        let mut r = with_questions(DECISIONS);
        r.temperature = Some(0.5);
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        assert_eq!(b["model"], "m");
        assert_eq!(b["input"], "again", "the newest user turn is the input");
        assert_eq!(
            b["questions"],
            json!([
                {"name": "q1", "type": "predicate", "instructions": "Is this about billing?"},
                {"name": "q2", "type": "choice", "instructions": "What is it?",
                 "choices": ["a bug", "a feature"]},
            ]),
            "the editor's array in the official decisions spelling"
        );
        assert_eq!(b["temperature"], 0.5);
        assert!(b.get("messages").is_none());
        assert!(b.get("max_tokens").is_none(), "scoring generates nothing");
    }

    #[test]
    fn decisions_questions_spell_levels_as_label_objects_and_keep_extras() {
        let mut r = req(DECISIONS);
        r.questions = Some(
            r#"[{"type":"score","question":"How urgent?","levels":["low","high"]},
                {"id":"x","type":"choice","question":"Which?","options":["a","b"],"extra":1}]"#
                .into(),
        );
        let b = build_body(&r).unwrap();
        assert_eq!(
            b["questions"],
            json!([
                {"type": "score", "instructions": "How urgent?",
                 "levels": [{"label": "low"}, {"label": "high"}]},
                {"name": "x", "type": "choice", "instructions": "Which?",
                 "choices": ["a", "b"], "extra": 1},
            ]),
            "no id answers by position; an unknown key rides for the server to refuse"
        );

        r.questions = Some(r#"[{"type":"noul","question":"?"}]"#.into());
        let err = build_body(&r).unwrap_err().to_string();
        assert!(err.contains("unknown type"), "{err}");
    }

    #[test]
    fn systemone_body_uses_state_and_never_forwards_temperature() {
        let mut r = with_questions(SYSTEMONE);
        r.temperature = Some(0.5);
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        assert_eq!(b["state"], "be brief", "the system prompt is the state");
        assert_eq!(b["questions"].as_object().unwrap().len(), 2, "the map wire");
        assert!(
            b.get("temperature").is_none(),
            "the systemone wire refuses temperature with any value"
        );

        let mut r = with_questions(SYSTEMONE);
        r.system = Some("   ".into());
        let b = build_body(&r).unwrap();
        assert_eq!(b["state"], "", "a blank state is legal on this wire");
    }

    /// Two images as the browser read them: the same base64 shape the audio
    /// picker's reader produces.
    fn two_images() -> Vec<Image> {
        [("a.png", Some("image/png")), ("b.jpg", Some("image/jpeg"))]
            .iter()
            .enumerate()
            .map(|(index, (name, mime))| Image {
                filename: (*name).to_string(),
                content_type: mime.map(str::to_string),
                data: base64::engine::general_purpose::STANDARD.encode(format!("bytes-{index}")),
            })
            .collect()
    }

    #[test]
    fn build_body_sends_decisions_images_as_one_user_message() {
        let mut r = with_questions(DECISIONS);
        r.images = two_images();
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        let encoded = |index: usize| {
            base64::engine::general_purpose::STANDARD.encode(format!("bytes-{index}"))
        };
        assert_eq!(
            b["input"],
            json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "again"},
                    {"type": "input_image", "image_url": format!("data:image/png;base64,{}", encoded(0))},
                    {"type": "input_image", "image_url": format!("data:image/jpeg;base64,{}", encoded(1))},
                ],
            }]),
            "the turn's text leads, then one data URL per picture"
        );

        // A file the browser named no image type for cannot be spelled as a
        // data URL, and is refused by name.
        let mut r = with_questions(DECISIONS);
        r.images = vec![Image {
            filename: "x.bin".into(),
            content_type: Some("application/octet-stream".into()),
            data: "aGk=".into(),
        }];
        let err = build_body(&r).unwrap_err().to_string();
        assert!(err.contains("x.bin"), "{err}");
    }

    #[test]
    fn build_body_without_images_sends_the_string_form() {
        // The golden the server's own container tests lean on: no images,
        // no change - `input` is the newest user turn's string.
        let r = with_questions(DECISIONS);
        let b = build_body(&r).unwrap();
        assert_eq!(b["input"], json!("again"));
    }

    #[test]
    fn systemone_body_sends_picked_images_in_the_clef_form() {
        // The console's picker payload rides the systemone body as clef's
        // base64-object items, not as decisions' content blocks.
        let mut r = with_questions(SYSTEMONE);
        r.images = two_images();
        let b = build_body(&r).unwrap();
        assert_eq!(
            b["images"],
            json!([
                {
                    "content_type": "image/png",
                    "base64": base64::engine::general_purpose::STANDARD.encode("bytes-0"),
                },
                {
                    "content_type": "image/jpeg",
                    "base64": base64::engine::general_purpose::STANDARD.encode("bytes-1"),
                },
            ])
        );

        // A file the browser named no MIME type for still spells a
        // content_type; the server sniffs the bytes anyway.
        let mut r = with_questions(SYSTEMONE);
        r.images = vec![Image {
            filename: "x".into(),
            content_type: None,
            data: "aGk=".into(),
        }];
        let b = build_body(&r).unwrap();
        assert_eq!(b["images"][0]["content_type"], "application/octet-stream");

        // No images picked: no key, the body stays the text-only wire.
        let b = build_body(&with_questions(SYSTEMONE)).unwrap();
        assert!(b.get("images").is_none());
    }

    /// The editor array covering every type: bare and worded `yes_no`,
    /// `choice`, `score`, and an entry carrying a key the conversion does
    /// not know.
    fn editor_array() -> String {
        json!([
            {"id": "q1", "type": "yes_no", "question": "Is this about billing?"},
            {"id": "q2", "type": "yes_no", "question": "Is a refund due?",
             "yes": "a refund is due", "no": "no refund is due"},
            {"id": "q3", "type": "choice", "question": "What is it?",
             "options": ["a bug", "a feature"]},
            {"id": "q4", "type": "score", "question": "How urgent?",
             "levels": ["0", "1", "2"]},
            {"id": "q5", "type": "yes_no", "question": "A stale key?", "extra": 7},
        ])
        .to_string()
    }

    #[test]
    fn systemone_body_converts_the_editor_array_to_the_official_map() {
        let mut r = req(SYSTEMONE);
        r.questions = Some(editor_array());
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        let questions = b["questions"].as_object().expect("the map wire");
        assert_eq!(
            questions.keys().cloned().collect::<Vec<_>>(),
            ["q1", "q2", "q3", "q4", "q5"],
            "the map keeps the editor's order"
        );
        let q1 = &b["questions"]["q1"];
        assert_eq!(q1["type"], "noul");
        assert_eq!(q1["instructions"], "Is this about billing?");
        assert!(q1.get("criteria").is_none(), "no wordings, no criteria");
        assert!(q1.get("question").is_none(), "the editor keys are consumed");
        assert_eq!(
            b["questions"]["q2"]["criteria"],
            json!({"true": "a refund is due", "false": "no refund is due"})
        );
        assert!(b["questions"]["q2"].get("yes").is_none());
        assert_eq!(b["questions"]["q3"]["type"], "choice");
        assert_eq!(
            b["questions"]["q3"]["criteria"],
            json!({"a bug": null, "a feature": null}),
            "the editor's options carry no descriptions"
        );
        assert!(b["questions"]["q3"].get("options").is_none());
        assert_eq!(b["questions"]["q4"]["type"], "score");
        assert_eq!(b["questions"]["q4"]["criteria"], json!(["0", "1", "2"]));
        assert!(b["questions"]["q4"].get("levels").is_none());
        assert_eq!(
            b["questions"]["q5"]["extra"], 7,
            "unknown keys pass through; the server refuses them"
        );
    }

    #[test]
    fn systemone_body_refuses_blank_ids_and_unknown_types() {
        // The map cannot be keyed without an id, and a type the conversion
        // does not know has no official spelling: both are the console's
        // own 400, not the server's 422.
        let mut r = req(SYSTEMONE);
        for questions in [
            r#"[{"type":"yes_no","question":"no id"}]"#,
            r#"[{"id":"  ","type":"yes_no","question":"blank id"}]"#,
            r#"[{"id":"q1","type":"yesno","question":"unknown type"}]"#,
            r#"[{"id":"q1","type":"choice","question":"?","options":[7]}]"#,
        ] {
            r.questions = Some(questions.into());
            let err = build_body(&r).unwrap_err();
            assert!(matches!(err, AppError::BadRequest(_)), "{questions}: {err}");
        }
    }

    #[test]
    fn systemone_body_refuses_duplicate_question_ids() {
        // The map wire keys by id, so two editor entries sharing an id would
        // silently collapse into the last one written; the console names the
        // duplicated id instead of dropping a question the operator wrote.
        let mut r = req(SYSTEMONE);
        r.questions = Some(
            r#"[{"id":"q1","type":"yes_no","question":"first"},
                {"id":"q1","type":"choice","question":"second","options":["a","b"]}]"#
                .into(),
        );
        let err = build_body(&r).unwrap_err();
        match err {
            AppError::BadRequest(message) => {
                assert!(
                    message.contains("q1"),
                    "the refusal must name the id: {message}"
                );
            }
            other => panic!("expected a BadRequest, got {other}"),
        }
    }

    #[test]
    fn questions_must_be_a_json_array() {
        // Absent or blank fails validation before any dispatch.
        let mut r = req(DECISIONS);
        assert!(validate(&r).is_err());
        r.questions = Some("  ".into());
        assert!(validate(&r).is_err());

        // Present-but-malformed fails at build with the field named.
        let mut r = with_questions(DECISIONS);
        r.questions = Some("[oops".into());
        let err = build_body(&r).unwrap_err().to_string();
        assert!(err.contains("questions"), "{err}");
        let mut r = with_questions(SYSTEMONE);
        r.questions = Some(r#"{"id":"q1"}"#.into());
        let err = build_body(&r).unwrap_err().to_string();
        assert!(err.contains("array"), "{err}");
    }

    #[test]
    fn extracts_scoring_answers_one_line_each_in_order() {
        let decisions = json!({"object": "decisions", "answers": [
            {"type": "predicate", "name": "q1", "probability": 0.0213, "label_mass": 1.0},
            {"type": "choice", "name": "q2", "choice": "a bug",
             "probabilities": [{"value": "a bug", "probability": 0.9}], "confidence": 1.0},
            {"type": "score", "name": null, "score": 1.75,
             "probabilities": [{"value": 0, "label": "low", "probability": 0.1}]}
        ]});
        assert_eq!(
            extract_text(DECISIONS, &decisions).as_deref(),
            Some("q1: P(yes) 0.021\nq2: a bug\n#3: 1.750")
        );

        // A System One noul answer carries the yes probability under `noul`.
        let systemone = json!({"answers": {
            "q": {"type": "noul", "noul": 0.9, "probabilities": [0.9, 0.1], "confidence": 0.8},
            "c": {"type": "choice", "choice": "a bug", "probabilities": {"a bug": 0.9, "a feature": 0.1}}
        }});
        assert_eq!(
            extract_text(SYSTEMONE, &systemone).as_deref(),
            Some("q: 0.9\nc: a bug")
        );

        // An error body or an answers-less reply degrades to no text.
        assert_eq!(extract_text(DECISIONS, &json!({"error": {}})), None);
        assert_eq!(extract_text(DECISIONS, &json!({"answers": []})), None);
    }

    #[test]
    fn extracts_text_per_dialect() {
        let openai = json!({"choices": [{"message": {"content": "hi there"}}]});
        assert_eq!(
            extract_text("/v1/chat/completions", &openai).as_deref(),
            Some("hi there")
        );

        let responses = json!({"output": [
            {"type": "reasoning"},
            {"type": "message", "content": [{"type": "output_text", "text": "a"}, {"type": "output_text", "text": "b"}]}
        ]});
        assert_eq!(
            extract_text("/v1/responses", &responses).as_deref(),
            Some("ab")
        );

        let anthropic = json!({"content": [{"type": "text", "text": "yes"}]});
        assert_eq!(
            extract_text("/v1/messages", &anthropic).as_deref(),
            Some("yes")
        );

        let embeddings = json!({"data": [{"embedding": [0.1, 0.2, 0.3]}]});
        assert_eq!(
            extract_text("/v1/embeddings", &embeddings).as_deref(),
            Some("1 embedding vector(s), 3 dimensions")
        );

        // Unfamiliar shapes are not an error.
        assert_eq!(
            extract_text("/v1/chat/completions", &json!({"choices": []})),
            None
        );
        assert_eq!(
            extract_text("/v1/messages", &json!({"content": "plain"})),
            None
        );
    }

    #[test]
    fn error_messages_are_unwrapped() {
        let body = json!({"error": {"message": "bad key", "type": "authentication_error"}});
        assert_eq!(error_message(&body).as_deref(), Some("bad key"));
        assert_eq!(error_message(&json!({"nope": 1})), None);
    }

    #[test]
    fn endpoint_kinds_and_validation() {
        assert_eq!(
            endpoint_kind("/v1/messages").unwrap(),
            BackendKind::Anthropic
        );
        assert_eq!(endpoint_kind("/v1/responses").unwrap(), BackendKind::Openai);
        assert_eq!(endpoint_kind(DECISIONS).unwrap(), BackendKind::Openai);
        assert_eq!(endpoint_kind(SYSTEMONE).unwrap(), BackendKind::Openai);
        assert!(endpoint_kind("/v1/completions").is_err());

        let mut r = req("/v1/chat/completions");
        r.messages.clear();
        assert!(validate(&r).is_err());
        let mut r = req("/v1/chat/completions");
        r.messages[0].role = "system".into();
        assert!(validate(&r).is_err(), "system belongs in its own field");
    }

    /// `req(path)` with its assistant turn carrying the reasoning `reply`
    /// came back with.
    fn with_reasoning(path: &str, reply: &Value) -> PlaygroundRequest {
        let mut r = req(path);
        r.messages[1].reasoning = extract_reasoning(path, reply);
        r
    }

    #[test]
    fn chat_reasoning_is_handed_back_as_reasoning_content() {
        let reply =
            json!({"choices": [{"message": {"content": "hello", "reasoning_content": "think"}}]});
        let r = extract_reasoning("/v1/chat/completions", &reply).expect("a trace");
        assert_eq!(r.text, "think");
        let b = build_body(&with_reasoning("/v1/chat/completions", &reply)).unwrap();
        assert_eq!(b["messages"][2]["role"], "assistant");
        assert_eq!(b["messages"][2]["reasoning_content"], "think");
        assert_eq!(b["messages"][2]["content"], "hello");
    }

    #[test]
    fn responses_reasoning_items_are_replayed_verbatim_before_the_message() {
        let item = json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "think"}], "content": []});
        let reply = json!({"output": [item, {"type": "message", "content": [{"type": "output_text", "text": "hello"}]}]});
        let r = extract_reasoning("/v1/responses", &reply).expect("a trace");
        assert_eq!(r.text, "think");
        let b = build_body(&with_reasoning("/v1/responses", &reply)).unwrap();
        let input = b["input"].as_array().unwrap();
        assert_eq!(input.len(), 4, "the reasoning item joins the three turns");
        assert_eq!(input[1], item, "ids and payloads go back untouched");
        assert_eq!(input[2]["role"], "assistant");
    }

    #[test]
    fn messages_thinking_blocks_lead_the_assistant_content() {
        let block = json!({"type": "thinking", "thinking": "think", "signature": "sig"});
        let reply = json!({"content": [block, {"type": "text", "text": "hello"}]});
        let b = build_body(&with_reasoning("/v1/messages", &reply)).unwrap();
        let content = b["messages"][1]["content"].as_array().unwrap();
        assert_eq!(content[0], block);
        assert_eq!(content[1], json!({"type": "text", "text": "hello"}));
    }

    #[test]
    fn reasoning_from_another_api_type_is_not_replayed() {
        let reply =
            json!({"choices": [{"message": {"content": "hello", "reasoning_content": "think"}}]});
        let mut r = with_reasoning("/v1/chat/completions", &reply);
        r.path = "/v1/responses".into();
        let b = build_body(&r).unwrap();
        assert_eq!(b["input"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn a_reply_without_reasoning_carries_none() {
        let reply = json!({"choices": [{"message": {"content": "hello"}}]});
        assert!(extract_reasoning("/v1/chat/completions", &reply).is_none());
        let reply = json!({"output": [{"type": "message", "content": []}]});
        assert!(extract_reasoning("/v1/responses", &reply).is_none());
    }

    #[test]
    fn image_generation_body_uses_newest_user_prompt_and_optional_knobs() {
        let mut r = req(IMAGES);
        r.n = Some(2);
        r.size = Some(" 1024x1024 ".into());
        r.quality = Some("high".into());
        r.background = Some(" transparent ".into());
        r.response_format = Some("url".into());
        r.temperature = Some(0.5);
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        assert_eq!(
            b,
            json!({
                "model": "m",
                "prompt": "again",
                "n": 2,
                "size": "1024x1024",
                "quality": "high",
                "background": "transparent",
                "response_format": "url",
            })
        );
    }

    #[test]
    fn image_edit_body_attaches_input_references_as_data_urls() {
        let mut r = req(IMAGES);
        r.images = vec![Image {
            filename: "ref.png".into(),
            content_type: Some("image/png".into()),
            data: "iVBORw0KGgo=".into(),
        }];
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        assert_eq!(
            b,
            json!({
                "model": "m",
                "prompt": "again",
                "input_references": [{
                    "type": "image_url",
                    "image_url": { "url": "data:image/png;base64,iVBORw0KGgo=" },
                }],
            })
        );
    }

    #[test]
    fn image_edit_body_sends_mask_and_markup_as_content_parts() {
        let png = |name: &str| Image {
            filename: name.into(),
            content_type: Some("image/png".into()),
            data: "AA==".into(),
        };
        let part = json!({
            "type": "image_url",
            "image_url": { "url": "data:image/png;base64,AA==" },
        });
        for key in ["mask", "markup"] {
            let mut r = req(IMAGES);
            r.images = vec![png("ref.png")];
            if key == "mask" {
                r.mask = Some(png("m.png"));
            } else {
                r.markup = Some(png("k.png"));
            }
            validate(&r).unwrap();
            let b = build_body(&r).unwrap();
            assert_eq!(b[key], part, "{key}");
            assert_eq!(b["input_references"], json!([part]));
        }
    }

    #[test]
    fn mask_and_markup_validation() {
        let png = || Image {
            filename: "x.png".into(),
            content_type: Some("image/png".into()),
            data: "AA==".into(),
        };
        // No reference image to apply to.
        let mut r = req(IMAGES);
        r.mask = Some(png());
        assert!(validate(&r).is_err());
        // Both at once.
        let mut r = req(IMAGES);
        r.images = vec![png()];
        r.mask = Some(png());
        r.markup = Some(png());
        assert!(validate(&r).is_err());
        // Not an image endpoint.
        let mut r = req("/v1/chat/completions");
        r.images = vec![png()];
        r.markup = Some(png());
        assert!(validate(&r).is_err());
    }

    #[test]
    fn image_generation_body_omits_unset_options() {
        let mut r = req(IMAGES);
        r.size = Some("  ".into());
        r.quality = Some("".into());
        r.background = Some(" ".into());
        r.response_format = Some(" ".into());
        validate(&r).unwrap();
        let b = build_body(&r).unwrap();
        assert_eq!(b, json!({ "model": "m", "prompt": "again" }));
    }

    #[test]
    fn image_generation_validation() {
        assert_eq!(endpoint_kind(IMAGES).unwrap(), BackendKind::Openai);
        let mut r = req(IMAGES);
        r.n = Some(0);
        assert!(validate(&r).is_err());

        let mut r = req(IMAGES);
        r.background = Some("checkerboard".into());
        assert!(validate(&r).is_err());

        for bg in ["auto", "opaque", "transparent"] {
            let mut r = req(IMAGES);
            r.background = Some(bg.into());
            validate(&r).unwrap();
        }

        let mut r = req(IMAGES);
        r.response_format = Some("json".into());
        assert!(validate(&r).is_err());

        let mut r = req(IMAGES);
        r.response_format = Some("b64_json".into());
        validate(&r).unwrap();

        let mut r = req(IMAGES);
        r.messages.clear();
        assert!(validate(&r).is_err());
    }

    #[test]
    fn extract_images_handles_b64_urls_and_rejects_unsafe_schemes() {
        let reply = json!({
            "data": [
                { "b64_json": "iVBORw0KGgo=", "revised_prompt": "a red fox" },
                { "b64_json": "/9j/4AAQSkZJRg==" },
                { "url": "https://cdn.example.com/pic.png" },
                { "url": "javascript:alert(1)" },
            ]
        });
        assert_eq!(
            extract_text(IMAGES, &reply).as_deref(),
            Some("Generated 4 images")
        );
        assert_eq!(
            extract_images(IMAGES, &reply),
            vec![
                GeneratedImage {
                    url: "data:image/png;base64,iVBORw0KGgo=".into(),
                    revised_prompt: Some("a red fox".into()),
                },
                GeneratedImage {
                    url: "data:image/jpeg;base64,/9j/4AAQSkZJRg==".into(),
                    revised_prompt: None,
                },
                GeneratedImage {
                    url: "https://cdn.example.com/pic.png".into(),
                    revised_prompt: None,
                },
            ]
        );
        assert_eq!(
            extract_text(IMAGES, &json!({"data": [{"url": "https://x"}]})).as_deref(),
            Some("Generated 1 image")
        );
    }
}
