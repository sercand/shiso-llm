//! Response-stream tee: relays upstream bytes to the client untouched
//! while extracting token usage, finish reason, and error details on the
//! side, then emits a request-log row when the stream ends (or the client
//! disconnects).

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Instant;

use bytes::Bytes;
use futures_util::Stream;
use serde_json::Value;

use crate::active::ActiveGuard;
use crate::balancer::{BilledUsage, Pricing};
use crate::limits::{RequestUsage, ResetInterval};
use crate::logging::{LogRow, LogSink};
use crate::providers::ProviderRuntime;
use crate::sched::SlotGuard;
use crate::tokens::KeyRecord;
use crate::trace::Tracer;

/// Which response dialect to parse, derived from the request path (each
/// path has one wire format regardless of which backend serves it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    OpenAiChat,
    OpenAiResponses,
    OpenAiEmbeddings,
    OpenAiTranscriptions,
    /// The decision-scoring endpoints (`/v1/decisions`, `/v1/systemone`):
    /// scored answers, no generated text. Both usage objects spell the counts
    /// `input_tokens`/`output_tokens`, which `apply_openai_usage` already
    /// reads.
    Scoring,
    /// Image generation (`/v1/images/generations`). Bodies are mostly
    /// base64 image data, and the usage object rides at the end of the
    /// response (or of each streamed `image_generation.completed` frame),
    /// so it is recovered from a bounded tail window rather than a whole
    /// parse.
    Images,
    /// 3D generation (`/v1/3d/generations`). Bodies are mostly base64
    /// `.ply` data, and the usage object rides at the end of the response
    /// (or of the streamed `splat_generation.completed` frame), so it is
    /// recovered from a bounded tail window rather than a whole parse.
    Splat,
    Anthropic,
    /// The input token counts (`/v1/responses/input_tokens`,
    /// `/v1/messages/count_tokens`): nothing is generated or billed, and the
    /// body's `input_tokens` is the answer, not usage, so nothing is read
    /// from it and the request carries no token limit to clamp.
    TokenCount,
}

impl Dialect {
    pub(crate) fn for_path(path: &str) -> Dialect {
        if path.ends_with("/v1/responses/input_tokens")
            || path.ends_with("/v1/messages/count_tokens")
        {
            Dialect::TokenCount
        } else if path.ends_with("/v1/messages") {
            Dialect::Anthropic
        } else if path.ends_with("/v1/responses") {
            Dialect::OpenAiResponses
        } else if path.ends_with("/v1/embeddings") {
            Dialect::OpenAiEmbeddings
        } else if path.ends_with("/v1/audio/transcriptions") {
            Dialect::OpenAiTranscriptions
        } else if path.ends_with("/v1/decisions") || path.ends_with("/v1/systemone") {
            Dialect::Scoring
        } else if path.ends_with("/v1/images")
            || path.ends_with("/v1/images/generations")
            || path.ends_with("/v1/images/edits")
        {
            Dialect::Images
        } else if path.ends_with("/v1/3d/generations") {
            Dialect::Splat
        } else {
            Dialect::OpenAiChat
        }
    }
}

/// Everything the tee needs to finish a log row once the response is done.
pub(crate) struct LogContext {
    pub row: LogRow,
    pub started: Instant,
    pub pricing: Option<Pricing>,
    pub dialect: Dialect,
    /// The key that made the request, for limit accrual at finalize time.
    pub key: Arc<KeyRecord>,
    /// Parent key when `key` is a child key, for rolled-up parent limit accrual.
    pub parent: Option<Arc<KeyRecord>>,
    /// Set when the request asked for `X-Debug: trace`; body chunks and the
    /// stream summary are printed through it.
    pub trace: Option<Arc<Tracer>>,
    /// The backend slot (and, for a grouped backend, the group's in-flight
    /// count) this request holds. It rides here purely for its lifetime:
    /// `TeeState` being dropped — on end of stream, on error, or when the
    /// client disconnects — is what releases it, so there is no explicit
    /// release call and no path that can skip one.
    pub slot: Option<SlotGuard>,
    /// This request's entry in the in-flight registry, riding here for the
    /// same reason `slot` does: dropping `TeeState` is what deregisters it,
    /// so the active panel empties on completion, error and client
    /// disconnect alike with no explicit removal call.
    pub active: Option<ActiveGuard>,
    /// When the backend has a local USD budget configured, records completed
    /// request cost into the runtime's local budget tracker on finalize.
    pub local_budget: Option<(Arc<ProviderRuntime>, ResetInterval)>,
}

/// Normalized usage extracted from a response. `prompt_tokens` always
/// includes the cached portions (OpenAI reports it that way; Anthropic's
/// separate cache fields are summed in), so `cached_tokens` and
/// `cache_write_tokens` are subsets of it uniformly across providers.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Usage {
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cached_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
    /// Image input tokens, a subset of `prompt_tokens`, when reported.
    pub image_input_tokens: Option<i64>,
    /// Image output tokens, a subset of `completion_tokens`, when reported.
    pub image_output_tokens: Option<i64>,
    /// Images the response carried; `None` outside the image routes.
    pub image_count: Option<i64>,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
    /// Captured `/v1/responses` response ID (from JSON body or SSE events).
    pub response_id: Option<String>,
}

const MAX_SSE_LINE: usize = 64 * 1024;
/// Line cap for the Responses dialect. Its `response.created` and
/// `response.completed` frames carry the whole envelope, echoed
/// `instructions` included, so an agent with a long system prompt sends
/// frames far past `MAX_SSE_LINE`; the terminal one is the very object a
/// blocking caller gets, so it gets the same budget as a JSON body.
const MAX_RESPONSES_SSE_LINE: usize = MAX_JSON_BUFFER;
const MAX_JSON_BUFFER: usize = 4 * 1024 * 1024;
/// Size of each edge window kept by `Mode::Edges`. Only needs to cover the
/// non-payload part of the body (`usage` plus a few scalar fields), so a
/// small window is plenty — and it caps memory regardless of body size.
const MAX_EDGE_WINDOW: usize = 64 * 1024;
const ERROR_SNIPPET_BYTES: usize = 500;

/// Cheap substring gate before JSON-parsing an SSE data line; skips the
/// bulk of content chunks (Anthropic text deltas, [DONE], comments).
const PRE_FILTER: &[&str] = &[
    "usage",
    "finish_reason",
    "stop_reason",
    "message_start",
    "message_delta",
    "response.created",
    "response.completed",
    "response.incomplete",
    "response.failed",
];

enum Mode {
    Sse {
        partial: Vec<u8>,
        skipping_oversized: bool,
        /// The last `MAX_EDGE_WINDOW` bytes of the line being skipped, kept
        /// only for `Dialect::Images` and `Dialect::Splat`: a streamed image
        /// or splat frame is far over `MAX_SSE_LINE`, and the completed
        /// frame's `usage` is at its end.
        oversized_tail: Vec<u8>,
    },
    Json {
        buf: Vec<u8>,
        truncated: bool,
    },
    /// Keeps only the first and last `MAX_EDGE_WINDOW` bytes. Used for
    /// embeddings, whose bodies are mostly vector data (a 2048-input batch
    /// runs to tens of MB) — buffering one whole would blow past
    /// `MAX_JSON_BUFFER` and lose usage entirely. Both edges are kept
    /// because JSON key order is not guaranteed: OpenAI and OpenRouter put
    /// `usage` after `data`, but a provider is free to emit it first.
    Edges {
        head: Vec<u8>,
        tail: Vec<u8>,
        overflowed: bool,
    },
    /// Parsing disabled (e.g. content-encoding set) — usage stays unknown.
    Skip,
}

/// Raw values as extracted per dialect; normalization happens in `finish`.
#[derive(Default)]
struct Extracted {
    input_tokens: Option<i64>,
    output_tokens: Option<i64>,
    cached_tokens: Option<i64>,
    cache_write_tokens: Option<i64>,
    image_input_tokens: Option<i64>,
    image_output_tokens: Option<i64>,
    finish_reason: Option<String>,
    body_error: Option<String>,
    response_id: Option<String>,
}

pub(crate) struct UsageAccumulator {
    dialect: Dialect,
    mode: Mode,
    ext: Extracted,
    saw_token: bool,
    /// Counts the pictures of an image response; `None` on every other route.
    images: Option<ImageCounter>,
}

/// Counts the pictures of an image response as its bytes pass, whatever the
/// buffering mode keeps: a JSON body is mostly base64 and only its edges are
/// kept, so the count cannot wait for a parse.
///
/// A blocking body carries each picture as a `"b64_json"` or a `"url"`
/// string. Only string values count (an upstream that writes every optional
/// field sends `"url": null` beside each `b64_json`), and the two keys are
/// tallied apart and the larger taken, so one picture is never counted
/// twice. A stream has one completed event per picture and previews that
/// carry `b64_json` too, so it counts the completed events' `type` values.
/// Patterns may straddle chunks, so the last bytes of each chunk are carried
/// into the next and a match is counted only where it ends in new bytes.
struct ImageCounter {
    /// Alternative spellings of one thing to count, per tally.
    tallies: &'static [&'static [&'static [u8]]],
    carry: Vec<u8>,
    counts: Vec<i64>,
}

impl ImageCounter {
    const BODY: &'static [&'static [&'static [u8]]] = &[
        &[b"\"b64_json\":\"", b"\"b64_json\": \""],
        &[b"\"url\":\"", b"\"url\": \""],
    ];
    const STREAM: &'static [&'static [&'static [u8]]] =
        &[&[b"image_generation.completed\"", b"image_edit.completed\""]];

    fn new(is_sse: bool) -> Self {
        let tallies = if is_sse { Self::STREAM } else { Self::BODY };
        ImageCounter {
            tallies,
            carry: Vec::new(),
            counts: vec![0; tallies.len()],
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        let longest = self
            .tallies
            .iter()
            .flat_map(|t| t.iter())
            .map(|p| p.len())
            .max()
            .unwrap_or(1);
        let old = self.carry.len();
        let mut window = std::mem::take(&mut self.carry);
        window.extend_from_slice(chunk);
        for (tally, count) in self.tallies.iter().zip(&mut self.counts) {
            for pattern in *tally {
                *count += window
                    .windows(pattern.len())
                    .enumerate()
                    .filter(|(start, w)| w == pattern && start + pattern.len() > old)
                    .count() as i64;
            }
        }
        let keep = window.len().min(longest - 1);
        self.carry = window[window.len() - keep..].to_vec();
    }

    /// The pictures counted: the largest tally.
    fn count(&self) -> i64 {
        self.counts.iter().copied().max().unwrap_or(0)
    }
}

impl UsageAccumulator {
    pub(crate) fn new(dialect: Dialect, is_sse: bool, content_encoded: bool) -> Self {
        let (mode, saw_token) = if content_encoded {
            (Mode::Skip, true)
        } else if is_sse {
            (
                Mode::Sse {
                    partial: Vec::new(),
                    skipping_oversized: false,
                    oversized_tail: Vec::new(),
                },
                false,
            )
        } else if matches!(
            dialect,
            Dialect::OpenAiEmbeddings | Dialect::Images | Dialect::Splat
        ) {
            (
                Mode::Edges {
                    head: Vec::new(),
                    tail: Vec::new(),
                    overflowed: false,
                },
                true,
            )
        } else {
            (
                Mode::Json {
                    buf: Vec::new(),
                    truncated: false,
                },
                true,
            )
        };
        UsageAccumulator {
            dialect,
            mode,
            ext: Extracted::default(),
            saw_token,
            images: (dialect == Dialect::Images && !content_encoded)
                .then(|| ImageCounter::new(is_sse)),
        }
    }

    /// Whether the stream has produced its first generated token or terminal event.
    #[must_use]
    pub(crate) fn saw_token(&self) -> bool {
        self.saw_token
    }

    /// Takes the captured `/v1/responses` response ID if one has been observed.
    pub(crate) fn take_response_id(&mut self) -> Option<String> {
        self.ext.response_id.take()
    }

    pub(crate) fn push(&mut self, chunk: &[u8]) {
        if let Some(images) = &mut self.images {
            images.push(chunk);
        }
        match &mut self.mode {
            Mode::Skip => {}
            Mode::Json { buf, truncated } => {
                if *truncated {
                    return;
                }
                if buf.len() + chunk.len() > MAX_JSON_BUFFER {
                    *truncated = true;
                    buf.clear();
                    return;
                }
                buf.extend_from_slice(chunk);
            }
            Mode::Edges {
                head,
                tail,
                overflowed,
            } => {
                if head.len() < MAX_EDGE_WINDOW {
                    let take = (MAX_EDGE_WINDOW - head.len()).min(chunk.len());
                    head.extend_from_slice(&chunk[..take]);
                }
                tail.extend_from_slice(chunk);
                if tail.len() > MAX_EDGE_WINDOW {
                    tail.drain(..tail.len() - MAX_EDGE_WINDOW);
                    *overflowed = true;
                }
            }
            Mode::Sse {
                partial,
                skipping_oversized,
                oversized_tail,
            } => {
                let keep_tail = matches!(self.dialect, Dialect::Images | Dialect::Splat);
                let mut rest = chunk;
                while let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                    let (head, tail) = rest.split_at(pos);
                    if *skipping_oversized {
                        *skipping_oversized = false;
                        if keep_tail {
                            push_window(oversized_tail, head);
                            finish_oversized_line(&mut self.ext, oversized_tail);
                        }
                    } else if partial.is_empty() {
                        process_data_line(self.dialect, &mut self.ext, &mut self.saw_token, head);
                    } else {
                        partial.extend_from_slice(head);
                        let line = std::mem::take(partial);
                        process_data_line(self.dialect, &mut self.ext, &mut self.saw_token, &line);
                    }
                    rest = &tail[1..];
                }
                if rest.is_empty() {
                    return;
                }
                if *skipping_oversized {
                    if keep_tail {
                        push_window(oversized_tail, rest);
                    }
                } else if partial.len() + rest.len() > sse_line_cap(self.dialect) {
                    // Give up on parsing this line whole; scan for the next
                    // newline. A line this long carries a payload, so it
                    // is never a prologue.
                    self.saw_token = true;
                    if keep_tail {
                        oversized_tail.clear();
                        push_window(oversized_tail, partial);
                        push_window(oversized_tail, rest);
                    }
                    partial.clear();
                    *skipping_oversized = true;
                } else {
                    partial.extend_from_slice(rest);
                }
            }
        }
    }

    /// Consumes the accumulator and produces the normalized usage.
    /// `status_2xx` gates error-body extraction for JSON responses.
    pub(crate) fn finish(mut self, status_2xx: bool) -> Usage {
        match &mut self.mode {
            Mode::Skip => {}
            Mode::Sse {
                partial,
                skipping_oversized,
                oversized_tail,
            } => {
                if *skipping_oversized {
                    finish_oversized_line(&mut self.ext, oversized_tail);
                } else if !partial.is_empty() {
                    let line = std::mem::take(partial);
                    process_data_line(self.dialect, &mut self.ext, &mut self.saw_token, &line);
                }
            }
            Mode::Json { buf, truncated } => {
                if !*truncated {
                    apply_whole_body(self.dialect, &mut self.ext, buf, status_2xx);
                }
            }
            Mode::Edges {
                head,
                tail,
                overflowed,
            } => {
                if !*overflowed {
                    // The window never filled, so `tail` is the whole body.
                    apply_whole_body(self.dialect, &mut self.ext, tail, status_2xx);
                } else if let Some(usage) =
                    last_usage_object(tail).or_else(|| last_usage_object(head))
                {
                    // Error bodies are small and land in the branch above,
                    // so an overflowed buffer means a successful response;
                    // only usage is worth recovering.
                    apply_openai_usage(&mut self.ext, &usage);
                }
            }
        }

        let ext = self.ext;
        // Anthropic's input_tokens excludes the cache fields; normalize to
        // "total input including cached" so all providers read the same.
        let prompt_tokens = match self.dialect {
            Dialect::Anthropic => {
                match (ext.input_tokens, ext.cached_tokens, ext.cache_write_tokens) {
                    (None, None, None) => None,
                    (i, c, w) => Some(i.unwrap_or(0) + c.unwrap_or(0) + w.unwrap_or(0)),
                }
            }
            _ => ext.input_tokens,
        };
        let total_tokens = match (prompt_tokens, ext.output_tokens) {
            (None, None) => None,
            (p, o) => Some(p.unwrap_or(0) + o.unwrap_or(0)),
        };
        Usage {
            prompt_tokens,
            completion_tokens: ext.output_tokens,
            cached_tokens: ext.cached_tokens,
            cache_write_tokens: ext.cache_write_tokens,
            total_tokens,
            image_input_tokens: ext.image_input_tokens,
            image_output_tokens: ext.image_output_tokens,
            image_count: self.images.map(|images| images.count()),
            finish_reason: ext.finish_reason,
            error: ext.body_error,
            response_id: ext.response_id,
        }
    }
}

/// The longest SSE line parsed whole for `dialect`; a longer one is skipped
/// (`Dialect::Images` and `Dialect::Splat` recover usage from its tail).
fn sse_line_cap(dialect: Dialect) -> usize {
    match dialect {
        Dialect::OpenAiResponses => MAX_RESPONSES_SSE_LINE,
        _ => MAX_SSE_LINE,
    }
}

/// Appends `bytes` to a window that keeps only its last `MAX_EDGE_WINDOW`
/// bytes.
fn push_window(window: &mut Vec<u8>, bytes: &[u8]) {
    window.extend_from_slice(bytes);
    if window.len() > MAX_EDGE_WINDOW {
        window.drain(..window.len() - MAX_EDGE_WINDOW);
    }
}

/// Recovers usage from the tail of an SSE line too long to parse whole.
/// Empty for every dialect but `Images` and `Splat`, which are the only ones
/// that fill the tail; base64 carries no quotes, so `last_usage_object`
/// cannot be fooled by the payload in front of the `usage` key.
fn finish_oversized_line(ext: &mut Extracted, tail: &mut Vec<u8>) {
    if let Some(usage) = last_usage_object(tail) {
        apply_openai_usage(ext, &usage);
    }
    tail.clear();
}

/// Parses a complete non-SSE response body: usage plus, for a body that
/// isn't the expected JSON shape, an error message or raw snippet.
fn apply_whole_body(dialect: Dialect, ext: &mut Extracted, buf: &[u8], status_2xx: bool) {
    if buf.is_empty() {
        return;
    }
    if let Ok(v) = serde_json::from_slice::<Value>(buf) {
        apply_event(dialect, ext, &v);
        if let Some(msg) = v["error"]["message"].as_str() {
            ext.body_error = Some(msg.to_string());
        }
    } else if !status_2xx {
        ext.body_error = Some(body_snippet(buf));
    }
}

/// Recovers the `usage` object from one edge window of a body too large to
/// buffer whole, by taking the last `"usage"` key in the window and brace
/// matching from the `{` that follows. Nesting-only matching is safe here
/// because every field of an OpenAI/OpenRouter `usage` object is a number,
/// a bool, or a nested object (`prompt_tokens_details`, `cost_details`) —
/// no string value can smuggle in an unbalanced brace.
fn last_usage_object(window: &[u8]) -> Option<Value> {
    const KEY: &[u8] = b"\"usage\"";
    let key_at = window.windows(KEY.len()).rposition(|w| w == KEY)?;
    let after = &window[key_at + KEY.len()..];

    let colon = after.iter().position(|b| !b.is_ascii_whitespace())?;
    if after[colon] != b':' {
        return None;
    }
    let value = &after[colon + 1..];
    let open = value.iter().position(|b| !b.is_ascii_whitespace())?;
    if value[open] != b'{' {
        return None;
    }

    let obj = &value[open..];
    let mut depth = 0usize;
    for (i, &b) in obj.iter().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_slice(&obj[..=i]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

/// Whether an SSE `data:` payload is an empty prologue or heartbeat frame
/// that carries no generated tokens or completion signals.
///
/// Some streaming backends emit an initial frame (such as an empty role prologue,
/// `message_start`, or `response.created`) immediately upon admitting a request,
/// before prompt prefill starts. Treating that frame as the first token produces
/// an artificially low TTFB (recording scheduler admission rather than first
/// token generation).
fn is_prologue(dialect: Dialect, data: &str) -> bool {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed == "[DONE]" {
        return false;
    }
    let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    if v.get("error").is_some() {
        return false;
    }
    match dialect {
        Dialect::OpenAiChat => {
            if let Some(choices) = v["choices"].as_array() {
                if choices.is_empty() {
                    return v.get("usage").is_none();
                }
                for c in choices {
                    if c.get("finish_reason").is_some_and(|f| !f.is_null()) {
                        return false;
                    }
                    if c["text"].as_str().is_some_and(|text| !text.is_empty()) {
                        return false;
                    }
                    if let Some(delta) = c["delta"].as_object() {
                        if delta
                            .get("content")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                        {
                            return false;
                        }
                        if delta
                            .get("reasoning_content")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                        {
                            return false;
                        }
                        if delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                        {
                            return false;
                        }
                        if delta
                            .get("tool_calls")
                            .and_then(Value::as_array)
                            .is_some_and(|a| !a.is_empty())
                        {
                            return false;
                        }
                    }
                }
                true
            } else {
                false
            }
        }
        Dialect::Anthropic => matches!(v["type"].as_str(), Some("message_start" | "ping")),
        Dialect::OpenAiResponses => {
            matches!(
                v["type"].as_str(),
                Some("response.created" | "response.in_progress")
            )
        }
        _ => false,
    }
}

fn process_data_line(dialect: Dialect, ext: &mut Extracted, saw_token: &mut bool, line: &[u8]) {
    let line = match line.last() {
        Some(b'\r') => &line[..line.len() - 1],
        _ => line,
    };
    let Some(data) = line.strip_prefix(b"data:") else {
        return;
    };
    let Ok(data) = std::str::from_utf8(data) else {
        return;
    };
    let data = data.trim_start();
    if !*saw_token && !is_prologue(dialect, data) {
        *saw_token = true;
    }
    if !PRE_FILTER.iter().any(|t| data.contains(t)) {
        return;
    }
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        return;
    };
    apply_event(dialect, ext, &v);
}

fn apply_event(dialect: Dialect, ext: &mut Extracted, v: &Value) {
    match dialect {
        Dialect::OpenAiChat => {
            if let Some(choices) = v["choices"].as_array() {
                for c in choices {
                    if let Some(fr) = c["finish_reason"].as_str() {
                        ext.finish_reason = Some(fr.to_string());
                    }
                }
            }
            apply_openai_usage(ext, &v["usage"]);
        }
        Dialect::OpenAiResponses => {
            // Streaming events wrap the response object; the non-streaming
            // body IS the response object.
            let is_envelope = v["response"].is_object();
            let resp = if is_envelope { &v["response"] } else { v };
            if ext.response_id.is_none()
                && (!is_envelope
                    || matches!(
                        v["type"].as_str(),
                        Some("response.created" | "response.completed")
                    ))
                && let Some(id) = resp["id"].as_str().filter(|s| !s.is_empty())
            {
                ext.response_id = Some(id.to_string());
            }
            let is_prologue_event = is_envelope
                && matches!(
                    v["type"].as_str(),
                    Some("response.created" | "response.in_progress")
                );
            if !is_prologue_event {
                if let Some(status) = resp["status"].as_str() {
                    ext.finish_reason = Some(status.to_string());
                }
                apply_openai_usage(ext, &resp["usage"]);
            }
        }
        // Embeddings report only `prompt_tokens`/`total_tokens` and have no
        // notion of a finish reason.
        Dialect::OpenAiEmbeddings => apply_openai_usage(ext, &v["usage"]),
        // Token-billed models (`gpt-4o-transcribe`, …) report
        // `input_tokens`/`output_tokens` in the JSON body or on the stream's
        // `transcript.text.done` event. `whisper-1` reports
        // `{"type":"duration","seconds":…}` instead, which has no token
        // counts to record; `text`/`srt`/`vtt` bodies carry no usage at all.
        Dialect::OpenAiTranscriptions => apply_openai_usage(ext, &v["usage"]),
        // Scoring replies have no finish reason: the answers are the reply.
        Dialect::Scoring => apply_openai_usage(ext, &v["usage"]),
        // Streamed usage is cumulative over the request's images, so the
        // last completed frame's value is the total.
        Dialect::Images | Dialect::Splat => apply_openai_usage(ext, &v["usage"]),
        Dialect::TokenCount => {}
        Dialect::Anthropic => match v["type"].as_str() {
            Some("message_start") => {
                apply_anthropic_usage(ext, &v["message"]["usage"]);
            }
            Some("message_delta") => {
                if let Some(sr) = v["delta"]["stop_reason"].as_str() {
                    ext.finish_reason = Some(sr.to_string());
                }
                apply_anthropic_usage(ext, &v["usage"]);
            }
            _ => {
                // Non-streaming message body.
                if let Some(sr) = v["stop_reason"].as_str() {
                    ext.finish_reason = Some(sr.to_string());
                }
                apply_anthropic_usage(ext, &v["usage"]);
            }
        },
    }
}

fn apply_openai_usage(ext: &mut Extracted, u: &Value) {
    if !u.is_object() {
        return;
    }
    // Chat uses prompt/completion_tokens; Responses uses input/output_tokens.
    // Both report totals that already include the cached subset.
    if let Some(n) = u["prompt_tokens"]
        .as_i64()
        .or_else(|| u["input_tokens"].as_i64())
    {
        ext.input_tokens = Some(n);
    }
    if let Some(n) = u["completion_tokens"]
        .as_i64()
        .or_else(|| u["output_tokens"].as_i64())
    {
        ext.output_tokens = Some(n);
    }
    if let Some(n) = u["prompt_tokens_details"]["cached_tokens"]
        .as_i64()
        .or_else(|| u["input_tokens_details"]["cached_tokens"].as_i64())
    {
        ext.cached_tokens = Some(n);
    }
    // The image models split both sides by class; the classes are priced
    // apart, so each subset is kept.
    if let Some(n) = u["input_tokens_details"]["image_tokens"].as_i64() {
        ext.image_input_tokens = Some(n);
    }
    if let Some(n) = u["output_tokens_details"]["image_tokens"].as_i64() {
        ext.image_output_tokens = Some(n);
    }
}

fn apply_anthropic_usage(ext: &mut Extracted, u: &Value) {
    if !u.is_object() {
        return;
    }
    if let Some(n) = u["input_tokens"].as_i64() {
        ext.input_tokens = Some(n);
    }
    // Cumulative in message_delta — the last value wins.
    if let Some(n) = u["output_tokens"].as_i64() {
        ext.output_tokens = Some(n);
    }
    if let Some(n) = u["cache_read_input_tokens"].as_i64() {
        ext.cached_tokens = Some(n);
    }
    if let Some(n) = u["cache_creation_input_tokens"].as_i64() {
        ext.cache_write_tokens = Some(n);
    }
}

fn body_snippet(body: &[u8]) -> String {
    let end = body.len().min(ERROR_SNIPPET_BYTES);
    String::from_utf8_lossy(&body[..end]).into_owned()
}

struct TeeState {
    acc: UsageAccumulator,
    ctx: LogContext,
    sink: LogSink,
    first_byte_ms: Option<i64>,
    on_response_id: Option<Box<dyn FnOnce(String) + Send>>,
}

/// Parameters for constructing a [`TeeStream`].
pub(crate) struct TeeDesc<S> {
    pub inner: S,
    pub acc: UsageAccumulator,
    pub ctx: LogContext,
    pub sink: LogSink,
    pub expected_len: Option<u64>,
    /// Optional one-shot callback invoked with the captured `response.id` on
    /// successful `/v1/responses` requests (from SSE `response.created` /
    /// `response.completed` frames or the non-streaming JSON body).
    pub on_response_id: Option<Box<dyn FnOnce(String) + Send>>,
}

/// Wraps the upstream byte stream: bytes pass through unchanged; the log
/// row is finalized and sent exactly once — on stream end, on upstream
/// error, or on drop (client disconnect).
pub(crate) struct TeeStream<S> {
    inner: S,
    state: Option<TeeState>,
    /// Upstream Content-Length, when framed. For such responses hyper can
    /// finish writing without ever polling the trailing `None`, so drop
    /// alone does not imply a client disconnect — the byte count decides.
    expected_len: Option<u64>,
    forwarded: u64,
}

impl<S> TeeStream<S> {
    pub(crate) fn new(desc: TeeDesc<S>) -> Self {
        TeeStream {
            inner: desc.inner,
            state: Some(TeeState {
                acc: desc.acc,
                ctx: desc.ctx,
                sink: desc.sink,
                first_byte_ms: None,
                on_response_id: desc.on_response_id,
            }),
            expected_len: desc.expected_len,
            forwarded: 0,
        }
    }

    fn finalize(&mut self, stream_error: Option<String>) {
        let Some(TeeState {
            acc,
            mut ctx,
            sink,
            first_byte_ms,
            mut on_response_id,
        }) = self.state.take()
        else {
            return;
        };
        let forwarded = self.forwarded;
        let status_2xx = ctx.row.status.is_some_and(|s| (200..300).contains(&s));
        let usage = acc.finish(status_2xx);
        if status_2xx
            && let Some(id) = usage.response_id
            && let Some(cb) = on_response_id.take()
        {
            cb(id);
        }

        ctx.row.duration_ms = Some(ctx.started.elapsed().as_millis() as i64);
        if ctx.row.ttfb_ms.is_none() {
            ctx.row.ttfb_ms = first_byte_ms.or(ctx.row.duration_ms);
        }
        ctx.row.prompt_tokens = usage.prompt_tokens;
        ctx.row.completion_tokens = usage.completion_tokens;
        ctx.row.cached_tokens = usage.cached_tokens;
        ctx.row.cache_write_tokens = usage.cache_write_tokens;
        ctx.row.total_tokens = usage.total_tokens;
        ctx.row.image_count = usage.image_count;
        ctx.row.finish_reason = usage.finish_reason;
        // A response that reported tokens or carried a picture has a cost; a
        // per-image price bills a picture even from an upstream that reports
        // no usage at all.
        let billed = usage.prompt_tokens.or(usage.completion_tokens).is_some()
            || usage.image_count.is_some_and(|n| n > 0);
        ctx.row.cost = match (&ctx.pricing, billed) {
            (Some(p), true) => Some(p.cost_usd(&BilledUsage {
                prompt: usage.prompt_tokens.unwrap_or(0),
                completion: usage.completion_tokens.unwrap_or(0),
                cached: usage.cached_tokens.unwrap_or(0),
                cache_write: usage.cache_write_tokens.unwrap_or(0),
                image_input: usage.image_input_tokens.unwrap_or(0),
                image_output: usage.image_output_tokens.unwrap_or(0),
                images: usage.image_count.unwrap_or(0),
            })),
            _ => None,
        };

        let mut errors: Vec<String> = Vec::new();
        if let Some(e) = ctx.row.error.take() {
            errors.push(e);
        }
        if let Some(e) = usage.error {
            errors.push(e);
        }
        if let Some(e) = stream_error {
            errors.push(e);
        }
        if !errors.is_empty() {
            ctx.row.error = Some(errors.join("; "));
        }

        if let Some(t) = &ctx.trace {
            let r = &ctx.row;
            t.event(
                "response complete",
                &format!(
                    "{forwarded} body bytes  streamed={}  ttfb={:?}ms  duration={:?}ms\n\
                     prompt={:?} completion={:?} cached={:?} cache_write={:?} total={:?} cost={:?}\n\
                     finish_reason={:?} error={:?}",
                    r.streamed,
                    r.ttfb_ms,
                    r.duration_ms,
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.cached_tokens,
                    r.cache_write_tokens,
                    r.total_tokens,
                    r.cost,
                    r.finish_reason,
                    r.error,
                ),
            );
        }

        // Feed the backend's throughput estimator before the slot goes: the
        // token count and the elapsed time both only exist here, and the
        // next request's wait estimate is built from them.
        if let Some(slot) = &ctx.slot {
            slot.observe_completion(ctx.row.completion_tokens);
        }

        if let Some(cost) = ctx.row.cost
            && cost > 0.0
            && let Some((runtime, interval)) = &ctx.local_budget
            && let Some(backend) = &ctx.row.backend
        {
            runtime.record_spend(backend, cost, *interval, time::OffsetDateTime::now_utc());
        }

        sink.accrue(
            &ctx.key,
            ctx.parent.as_deref(),
            RequestUsage {
                cost: ctx.row.cost.unwrap_or(0.0),
                total_tokens: ctx.row.total_tokens.unwrap_or(0),
                prompt_tokens: ctx.row.prompt_tokens.unwrap_or(0),
                completion_tokens: ctx.row.completion_tokens.unwrap_or(0),
            },
        );
        sink.send(ctx.row);
    }
}

impl<S> Stream for TeeStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                this.forwarded += chunk.len() as u64;
                if let Some(state) = &mut this.state {
                    if state.first_byte_ms.is_none() {
                        state.first_byte_ms = Some(state.ctx.started.elapsed().as_millis() as i64);
                    }
                    state.acc.push(&chunk);
                    if let Some(id) = state.acc.take_response_id()
                        && let Some(cb) = state.on_response_id.take()
                    {
                        let status_2xx = state
                            .ctx
                            .row
                            .status
                            .is_some_and(|s| (200..300).contains(&s));
                        if status_2xx {
                            cb(id);
                        }
                    }
                    if state.ctx.row.ttfb_ms.is_none() && state.acc.saw_token() {
                        state.ctx.row.ttfb_ms =
                            Some(state.ctx.started.elapsed().as_millis() as i64);
                    }
                    if let Some(t) = &state.ctx.trace {
                        t.body_chunk(&chunk);
                    }
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                this.finalize(Some(format!("upstream stream error: {e}")));
                Poll::Ready(Some(Err(std::io::Error::other(e))))
            }
            Poll::Ready(None) => {
                this.finalize(None);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<S> Drop for TeeStream<S> {
    fn drop(&mut self) {
        // Still armed here means poll_next never saw the end of stream.
        // With a known Content-Length that's normal completion once every
        // byte has been forwarded; otherwise the client disconnected.
        let complete = self.expected_len.is_some_and(|n| self.forwarded >= n);
        self.finalize(if complete {
            None
        } else {
            Some("client disconnected".into())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(dialect: Dialect, is_sse: bool, chunks: &[&[u8]]) -> Usage {
        let mut acc = UsageAccumulator::new(dialect, is_sse, false);
        for c in chunks {
            acc.push(c);
        }
        acc.finish(true)
    }

    /// A JSON image response is mostly base64; usage is recovered from the
    /// tail even when the body is far past the whole-body cap.
    #[test]
    fn images_json_body_recovers_usage_past_the_buffer_cap() {
        let b64 = "A".repeat(MAX_JSON_BUFFER + 1);
        let body = format!(
            r#"{{"created":1,"data":[{{"b64_json":"{b64}","media_type":"image/png"}}],"usage":{{"prompt_tokens":12,"completion_tokens":0,"total_tokens":12}}}}"#
        );
        let usage = feed(Dialect::Images, false, &[body.as_bytes()]);
        assert_eq!(usage.prompt_tokens, Some(12));
        assert_eq!(usage.completion_tokens, Some(0));
        assert_eq!(usage.total_tokens, Some(12));
    }

    /// Streamed image frames are far over the SSE line cap; the completed
    /// frame's usage still comes out of its tail, and the last frame wins.
    #[test]
    fn images_sse_recovers_usage_from_oversized_completed_frames() {
        let b64 = "B".repeat(MAX_SSE_LINE * 3);
        let frame = |n: u32| {
            format!(
                "event: image_generation.completed\ndata: {{\"type\":\"image_generation.completed\",\"created\":1,\"b64_json\":\"{b64}\",\"media_type\":\"image/png\",\"usage\":{{\"prompt_tokens\":{n},\"completion_tokens\":0,\"total_tokens\":{n}}}}}\n\n"
            )
        };
        let first = frame(7);
        let second = frame(14);
        // Split mid-payload so the oversized line spans several chunks.
        let (a, b) = first.as_bytes().split_at(1000);
        let mut acc = UsageAccumulator::new(Dialect::Images, true, false);
        acc.push(b": accepted\n\n");
        assert!(!acc.saw_token());
        acc.push(a);
        acc.push(b);
        assert!(acc.saw_token(), "an oversized frame is a payload");
        acc.push(second.as_bytes());
        acc.push(b"data: [DONE]\n\n");
        let usage = acc.finish(true);
        assert_eq!(usage.prompt_tokens, Some(14));
        assert_eq!(usage.total_tokens, Some(14));
    }

    #[test]
    fn splat_sse_recovers_usage_from_oversized_completed_frames() {
        let b64 = "C".repeat(MAX_SSE_LINE * 3);
        let frame = |n: u32| {
            format!(
                "event: splat_generation.completed\ndata: {{\"type\":\"splat_generation.completed\",\"created\":1,\"b64_ply\":\"{b64}\",\"usage\":{{\"prompt_tokens\":0,\"completion_tokens\":{n},\"total_tokens\":{n}}}}}\n\n"
            )
        };
        let first = frame(614_700);
        let second = frame(1_229_400);
        // Split mid-payload so the oversized line spans several chunks.
        let (a, b) = first.as_bytes().split_at(1000);
        let mut acc = UsageAccumulator::new(Dialect::Splat, true, false);
        acc.push(b": accepted\n\n");
        assert!(!acc.saw_token());
        acc.push(a);
        acc.push(b);
        assert!(acc.saw_token(), "an oversized frame is a payload");
        acc.push(second.as_bytes());
        acc.push(b"data: [DONE]\n\n");
        let usage = acc.finish(true);
        assert_eq!(usage.completion_tokens, Some(1_229_400));
        assert_eq!(usage.total_tokens, Some(1_229_400));
    }

    #[test]
    fn openai_chat_sse_with_usage_chunk() {
        let usage = feed(
            Dialect::OpenAiChat,
            true,
            &[
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\n",
                b"data: [DONE]\n\n",
            ],
        );
        assert_eq!(usage.prompt_tokens, Some(100));
        assert_eq!(usage.completion_tokens, Some(20));
        assert_eq!(usage.cached_tokens, Some(60));
        assert_eq!(usage.cache_write_tokens, None);
        assert_eq!(usage.total_tokens, Some(120));
        assert_eq!(usage.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn sse_data_line_split_across_chunks() {
        let usage = feed(
            Dialect::OpenAiChat,
            true,
            &[
                b"data: {\"choices\":[],\"usage\":{\"prompt_to",
                b"kens\":7,\"completion_tokens\":3}}\n\n",
            ],
        );
        assert_eq!(usage.prompt_tokens, Some(7));
        assert_eq!(usage.completion_tokens, Some(3));
        assert_eq!(usage.total_tokens, Some(10));
    }

    #[test]
    fn sse_final_line_without_trailing_newline_is_processed() {
        let usage = feed(
            Dialect::OpenAiChat,
            true,
            &[b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}"],
        );
        assert_eq!(usage.total_tokens, Some(3));
    }

    #[test]
    fn oversized_sse_line_is_skipped_without_breaking_later_lines() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, true, false);
        // A giant line that mentions "usage" but never completes within cap.
        acc.push(b"data: {\"usage\":\"");
        let filler = vec![b'x'; MAX_SSE_LINE + 100];
        acc.push(&filler);
        acc.push(b"\"}\n");
        acc.push(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":5}}\n",
        );
        let usage = acc.finish(true);
        assert_eq!(usage.total_tokens, Some(10));
    }

    #[test]
    fn anthropic_sse_message_start_and_delta() {
        let usage = feed(
            Dialect::Anthropic,
            true,
            &[
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":8,\"output_tokens\":1}}}\n\n",
                b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
                b"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":25}}\n\n",
            ],
        );
        // input excludes cache fields upstream; normalized prompt includes them.
        assert_eq!(usage.prompt_tokens, Some(58));
        assert_eq!(
            usage.completion_tokens,
            Some(25),
            "last cumulative value wins"
        );
        assert_eq!(usage.cached_tokens, Some(40));
        assert_eq!(usage.cache_write_tokens, Some(8));
        assert_eq!(usage.total_tokens, Some(83));
        assert_eq!(usage.finish_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn openai_responses_sse_completed_event() {
        let usage = feed(
            Dialect::OpenAiResponses,
            true,
            &[
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"output_tokens\":9,\"input_tokens_details\":{\"cached_tokens\":30}}}}\n\n",
            ],
        );
        assert_eq!(usage.prompt_tokens, Some(50));
        assert_eq!(usage.completion_tokens, Some(9));
        assert_eq!(usage.cached_tokens, Some(30));
        assert_eq!(usage.finish_reason.as_deref(), Some("completed"));
    }

    /// Every Responses envelope echoes `instructions`, so an agent with a
    /// long system prompt sends `response.created` and `response.completed`
    /// frames far over `MAX_SSE_LINE`. Whether such a frame reached the
    /// accumulator in one read or several used to decide whether it was
    /// parsed, so the same conversation logged usage on some turns and not
    /// others. Both arrivals must read the same.
    #[test]
    fn responses_envelope_with_long_instructions_parses_however_it_is_chunked() {
        let instructions = "x".repeat(80 * 1024);
        let created = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"status\":\"in_progress\",\"instructions\":\"{instructions}\",\"usage\":null}}}}\n\n"
        );
        let completed = format!(
            "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"status\":\"completed\",\"instructions\":\"{instructions}\",\"usage\":{{\"input_tokens\":110389,\"output_tokens\":1180,\"input_tokens_details\":{{\"cached_tokens\":110125}}}}}}}}\n\n"
        );
        let whole = feed(
            Dialect::OpenAiResponses,
            true,
            &[created.as_bytes(), completed.as_bytes()],
        );
        let pieces: Vec<&[u8]> = created
            .as_bytes()
            .chunks(8 * 1024)
            .chain(completed.as_bytes().chunks(8 * 1024))
            .collect();
        let split = feed(Dialect::OpenAiResponses, true, &pieces);
        for usage in [whole, split] {
            assert_eq!(usage.prompt_tokens, Some(110389));
            assert_eq!(usage.completion_tokens, Some(1180));
            assert_eq!(usage.cached_tokens, Some(110125));
            assert_eq!(usage.finish_reason.as_deref(), Some("completed"));
        }
    }

    #[test]
    fn openai_chat_json_body() {
        let usage = feed(
            Dialect::OpenAiChat,
            false,
            &[br#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":4}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(11));
        assert_eq!(usage.completion_tokens, Some(4));
        assert_eq!(usage.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn anthropic_json_body_with_cache_fields() {
        let usage = feed(
            Dialect::Anthropic,
            false,
            &[br#"{"type":"message","stop_reason":"end_turn","usage":{"input_tokens":5,"cache_read_input_tokens":100,"cache_creation_input_tokens":20,"output_tokens":7}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(125));
        assert_eq!(usage.cached_tokens, Some(100));
        assert_eq!(usage.cache_write_tokens, Some(20));
        assert_eq!(usage.total_tokens, Some(132));
        assert_eq!(usage.finish_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn responses_json_body_top_level() {
        let usage = feed(
            Dialect::OpenAiResponses,
            false,
            &[br#"{"id":"resp_1","status":"completed","usage":{"input_tokens":8,"output_tokens":2}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(8));
        assert_eq!(usage.completion_tokens, Some(2));
        assert_eq!(usage.finish_reason.as_deref(), Some("completed"));
    }

    #[test]
    fn embeddings_json_body() {
        let usage = feed(
            Dialect::OpenAiEmbeddings,
            false,
            &[br#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,-0.2]}],"model":"text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(8));
        assert_eq!(usage.completion_tokens, None);
        assert_eq!(usage.total_tokens, Some(8));
        assert_eq!(usage.finish_reason, None);
    }

    #[test]
    fn transcription_json_body_with_token_usage() {
        let usage = feed(
            Dialect::OpenAiTranscriptions,
            false,
            &[br#"{"text":"hello there","usage":{"type":"tokens","input_tokens":14,"input_token_details":{"text_tokens":0,"audio_tokens":14},"output_tokens":45,"total_tokens":59}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(14));
        assert_eq!(usage.completion_tokens, Some(45));
        assert_eq!(usage.total_tokens, Some(59));
        assert_eq!(usage.finish_reason, None);
    }

    #[test]
    fn transcription_stream_takes_usage_from_the_done_event() {
        let usage = feed(
            Dialect::OpenAiTranscriptions,
            true,
            &[
                b"data: {\"type\":\"transcript.text.delta\",\"delta\":\"hel\"}\n\n",
                b"data: {\"type\":\"transcript.text.done\",\"text\":\"hello\",\"usage\":{\"type\":\"tokens\",\"input_tokens\":9,\"output_tokens\":3,\"total_tokens\":12}}\n\n",
            ],
        );
        assert_eq!(usage.prompt_tokens, Some(9));
        assert_eq!(usage.completion_tokens, Some(3));
    }

    /// `whisper-1` bills by duration, and `text`/`srt`/`vtt` bodies are not
    /// JSON at all: neither yields tokens, and neither is an error.
    #[test]
    fn transcription_without_token_usage_records_none() {
        let duration = feed(
            Dialect::OpenAiTranscriptions,
            false,
            &[br#"{"text":"hi","usage":{"type":"duration","seconds":3}}"#],
        );
        assert_eq!(duration, Usage::default());
        let srt = feed(
            Dialect::OpenAiTranscriptions,
            false,
            &[b"1\n00:00:00,000 --> 00:00:01,000\nhi\n"],
        );
        assert_eq!(srt, Usage::default());
    }

    /// Both scoring wires record usage from their `input_tokens` and
    /// `output_tokens`, and neither has a finish reason — the answers are the
    /// reply.
    #[test]
    fn scoring_json_bodies_record_usage() {
        let decisions = feed(
            Dialect::Scoring,
            false,
            &[br#"{"object":"decisions","answers":[{"type":"predicate","name":"q1","probability":0.02}],"usage":{"input_tokens":42,"input_tokens_details":{"cache_write_tokens":0,"cached_tokens":0},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":42}}"#],
        );
        assert_eq!(decisions.prompt_tokens, Some(42));
        assert_eq!(decisions.completion_tokens, Some(0));
        assert_eq!(decisions.total_tokens, Some(42));
        assert_eq!(decisions.finish_reason, None);

        let systemone = feed(
            Dialect::Scoring,
            false,
            &[br#"{"model":"served","answers":{},"usage":{"input_tokens":17,"output_tokens":0,"total_tokens":17}}"#],
        );
        assert_eq!(systemone.prompt_tokens, Some(17));
        assert_eq!(systemone.completion_tokens, Some(0));
        assert_eq!(systemone.total_tokens, Some(17));
    }

    /// OpenRouter's embeddings response adds `id` and enriches `usage` with
    /// `cost` / `cost_details` / `prompt_tokens_details` (a per-modality
    /// breakdown, *not* a cached-token subset).
    #[test]
    fn openrouter_embeddings_json_body() {
        let usage = feed(
            Dialect::OpenAiEmbeddings,
            false,
            &[br#"{"id":"embd-123","object":"list","data":[{"object":"embedding","index":0,"embedding":"eyJhIjoxfQ=="}],"model":"openai/text-embedding-3-small","usage":{"prompt_tokens":8,"total_tokens":8,"cost":0.0001,"is_byok":false,"prompt_tokens_details":{"text_tokens":8},"cost_details":{"upstream_inference_prompt_cost":0.0001,"upstream_inference_completions_cost":0.0}}}"#],
        );
        assert_eq!(usage.prompt_tokens, Some(8));
        assert_eq!(usage.total_tokens, Some(8));
        // prompt_tokens_details here has no cached_tokens — must not be
        // mistaken for one.
        assert_eq!(usage.cached_tokens, None);
        assert_eq!(usage.error, None);
    }

    /// A batch of embeddings easily runs to tens of MB; usage must still be
    /// recovered once the sliding windows have overflowed — from whichever
    /// end of the body the provider put it.
    #[test]
    fn oversized_embeddings_body_recovers_usage_from_either_edge() {
        let vector = format!(
            "{{\"object\":\"embedding\",\"index\":0,\"embedding\":[{}]}},",
            "0.0123456789,".repeat(1000)
        );
        let repeats = MAX_EDGE_WINDOW / vector.len() + 4;

        // usage last (OpenAI / OpenRouter ordering) -> found in the tail.
        let mut acc = UsageAccumulator::new(Dialect::OpenAiEmbeddings, false, false);
        acc.push(br#"{"object":"list","data":["#);
        for _ in 0..repeats {
            acc.push(vector.as_bytes());
        }
        acc.push(br#"],"model":"m","usage":{"prompt_tokens":300000,"total_tokens":300000}}"#);
        let usage = acc.finish(true);
        assert_eq!(usage.prompt_tokens, Some(300_000));
        assert_eq!(usage.total_tokens, Some(300_000));

        // usage first -> found in the head.
        let mut acc = UsageAccumulator::new(Dialect::OpenAiEmbeddings, false, false);
        acc.push(br#"{"usage":{"prompt_tokens":42,"total_tokens":42},"data":["#);
        for _ in 0..repeats {
            acc.push(vector.as_bytes());
        }
        acc.push(br#"],"model":"m"}"#);
        let usage = acc.finish(true);
        assert_eq!(usage.prompt_tokens, Some(42));
    }

    #[test]
    fn last_usage_object_ignores_earlier_and_malformed_matches() {
        // The response-level object wins over one embedded in the payload.
        let v = last_usage_object(
            br#"{"data":[{"usage":{"prompt_tokens":1}}],"usage":{"prompt_tokens":9}}"#,
        )
        .unwrap();
        assert_eq!(v["prompt_tokens"], 9);
        // A nested details object does not end the match early.
        let v = last_usage_object(
            br#"...,"usage": {"prompt_tokens":4,"cost_details":{"x":1},"total_tokens":4}}"#,
        )
        .unwrap();
        assert_eq!(v["total_tokens"], 4);
        assert!(last_usage_object(b"no usage here").is_none());
        assert!(last_usage_object(br#"{"usage":null}"#).is_none());
        assert!(last_usage_object(br#"{"usage":{"prompt_tokens":1"#).is_none());
    }

    #[test]
    fn error_body_message_is_extracted() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, false, false);
        acc.push(br#"{"error":{"message":"rate limited","type":"rate_limit_error"}}"#);
        let usage = acc.finish(false);
        assert_eq!(usage.error.as_deref(), Some("rate limited"));
        assert_eq!(usage.prompt_tokens, None);
    }

    #[test]
    fn non_json_error_body_becomes_snippet() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, false, false);
        acc.push(b"upstream exploded");
        let usage = acc.finish(false);
        assert_eq!(usage.error.as_deref(), Some("upstream exploded"));
    }

    #[test]
    fn truncated_json_body_yields_unknown_usage() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, false, false);
        let big = vec![b'x'; MAX_JSON_BUFFER + 1];
        acc.push(&big);
        acc.push(br#"{"usage":{"prompt_tokens":1}}"#);
        let usage = acc.finish(true);
        assert_eq!(usage.prompt_tokens, None);
        assert_eq!(usage.total_tokens, None);
    }

    #[test]
    fn content_encoded_body_is_not_parsed() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, false, true);
        acc.push(br#"{"usage":{"prompt_tokens":1,"completion_tokens":1}}"#);
        let usage = acc.finish(true);
        assert_eq!(usage.prompt_tokens, None);
    }

    #[test]
    fn crlf_lines_are_handled() {
        let usage = feed(
            Dialect::OpenAiChat,
            true,
            &[b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1}}\r\n\r\n"],
        );
        assert_eq!(usage.total_tokens, Some(3));
    }

    #[test]
    fn openai_chat_prologue_skipped_until_token() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiChat, true, false);
        assert!(!acc.saw_token());

        // Prologue chunk: empty content with role assistant
        acc.push(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
        assert!(
            !acc.saw_token(),
            "empty role prologue must not be counted as a token"
        );

        // First token chunk
        acc.push(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n");
        assert!(
            acc.saw_token(),
            "first non-empty content chunk must be detected as a token"
        );
    }

    #[test]
    fn anthropic_prologue_skipped_until_token() {
        let mut acc = UsageAccumulator::new(Dialect::Anthropic, true, false);
        assert!(!acc.saw_token());

        // Prologue chunk: message_start
        acc.push(b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":5,\"output_tokens\":0}}}\n\n");
        assert!(
            !acc.saw_token(),
            "message_start must not be counted as a token"
        );

        // First content delta
        acc.push(b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n");
        assert!(
            acc.saw_token(),
            "content_block_delta must be detected as a token"
        );
    }

    #[test]
    fn responses_prologue_skipped_until_token() {
        let mut acc = UsageAccumulator::new(Dialect::OpenAiResponses, true, false);
        assert!(!acc.saw_token());

        // Prologue: response.created and response.in_progress
        acc.push(b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"r1\"}}\n\n");
        assert!(!acc.saw_token());

        acc.push(b"event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"r1\"}}\n\n");
        assert!(!acc.saw_token());

        // First token delta
        acc.push(b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n");
        assert!(
            acc.saw_token(),
            "response.output_text.delta must be detected as a token"
        );
    }

    #[test]
    fn non_sse_marks_token_immediately() {
        let acc = UsageAccumulator::new(Dialect::OpenAiChat, false, false);
        assert!(
            acc.saw_token(),
            "non-SSE response should immediately treat first chunk as token"
        );
    }

    /// Image token classes come out of the details objects.
    #[test]
    fn image_usage_details_are_read() {
        let body = br#"{"created":1,"data":[{"b64_json":"QQ=="}],"usage":{"input_tokens":50,"input_tokens_details":{"text_tokens":10,"image_tokens":40},"output_tokens":4160,"output_tokens_details":{"image_tokens":4160,"text_tokens":0},"total_tokens":4210}}"#;
        let usage = feed(Dialect::Images, false, &[body]);
        assert_eq!(usage.prompt_tokens, Some(50));
        assert_eq!(usage.image_input_tokens, Some(40));
        assert_eq!(usage.completion_tokens, Some(4160));
        assert_eq!(usage.image_output_tokens, Some(4160));
        assert_eq!(usage.image_count, Some(1));
    }

    /// The image count survives a chunk boundary inside the key, and in a
    /// body far past every buffer.
    #[test]
    fn image_count_survives_chunk_split() {
        let b64 = "A".repeat(MAX_JSON_BUFFER + 1);
        let body = format!(
            r#"{{"created":1,"data":[{{"b64_json":"{b64}"}},{{"b64_json":"QQ=="}}],"usage":{{"input_tokens":1,"output_tokens":2}}}}"#
        );
        let second = body.rfind("b64_json").expect("the second key") + 3;
        let (a, b) = body.as_bytes().split_at(second);
        let usage = feed(Dialect::Images, false, &[a, b]);
        assert_eq!(usage.image_count, Some(2));
    }

    /// A stream counts its completed frames, not its previews, and a stream
    /// cut off after the first of two pictures counts one.
    #[test]
    fn image_count_counts_completed_frames_only() {
        let partial = "event: image_generation.partial_image\ndata: {\"type\":\"image_generation.partial_image\",\"partial_image_index\":0,\"b64_json\":\"QQ==\"}\n\n";
        let done = "event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"b64_json\":\"QQ==\",\"usage\":{\"input_tokens\":1,\"output_tokens\":2}}\n\n";
        let usage = feed(
            Dialect::Images,
            true,
            &[partial.as_bytes(), done.as_bytes()],
        );
        assert_eq!(usage.image_count, Some(1));
        let edit = "event: image_edit.completed\ndata: {\"type\": \"image_edit.completed\",\"b64_json\":\"QQ==\"}\n\n";
        let (a, b) = edit.as_bytes().split_at(40);
        let usage = feed(Dialect::Images, true, &[a, b, edit.as_bytes()]);
        assert_eq!(usage.image_count, Some(2));
        // Not an image route: nothing is counted.
        let usage = feed(Dialect::OpenAiChat, false, &[br#"{"b64_json":"x"}"#]);
        assert_eq!(usage.image_count, None);
    }

    /// An upstream that writes every optional field sends a null `url`
    /// beside each picture's `b64_json`; that is one picture, not two.
    #[test]
    fn a_null_url_beside_b64_json_is_one_picture() {
        let body = br#"{"created":1,"data":[{"url":null,"b64_json":"QQ==","revised_prompt":null},{"url": null, "b64_json": "Qg=="}],"usage":{"input_tokens":1,"output_tokens":2}}"#;
        let usage = feed(Dialect::Images, false, &[body]);
        assert_eq!(usage.image_count, Some(2));
        let urls = br#"{"data":[{"url":"https://x/a.png"},{"url": "https://x/b.png"}]}"#;
        let usage = feed(Dialect::Images, false, &[urls]);
        assert_eq!(usage.image_count, Some(2));
    }
}
