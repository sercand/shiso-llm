//! Embeddings: the service the HTTP handler submits to, and the thread that
//! runs the model.
//!
//! The work splits where the device does. Everything before the model -
//! choosing the task prompt, tokenizing, decoding and resizing pictures,
//! sampling video frames, framing audio - runs on a blocking thread of the
//! request's own, so a large picture is resized while the device is busy with
//! someone else's input. The model runs on one thread of its own, which is the
//! only thread that calls it, one request at a time in arrival order: a pass
//! over one input already fills the device. Callers beyond the running one
//! wait in a bounded queue and a full queue answers 503, the image service's
//! rule for the image service's reason.

mod prepare;
mod worker;

use std::sync::Arc;

use shiso_audio::AudioDecodePolicy;
use shiso_ir::{Block, EmbedInput, EmbedRequest, EmbedResponse, EmbedUsage};
use shiso_models::embedder::{EmbedError, EmbedFrontend, EmbedPart, Embedder, EmbedderInfo};
use shiso_vision::{ImageLimits, VideoDecodePolicy};
use tokio::sync::{mpsc, oneshot};

use crate::error::AppError;
use crate::tokenizer::Vocabulary;

/// The most inputs one request may carry, `OpenAI`'s own limit: each is a
/// whole pass, and an unbounded list would let one request hold the queue.
pub const MAX_INPUTS: usize = 2048;

/// What the request side may decode, as the operator's flags set it.
#[derive(Debug, Clone)]
pub struct MediaRules {
    /// Decode limits for one picture or video frame.
    pub image_limits: ImageLimits,
    /// Whether an http or https address may be named. This build fetches
    /// nothing either way; the flag only changes which refusal is given.
    pub allow_remote: bool,
    /// The video decode chain's policy, or `None` when only GIF is read.
    pub video_decode: Option<VideoDecodePolicy>,
    /// Decode limits for one audio clip.
    pub audio_limits: shiso_audio::DecodeLimits,
    /// How audio other than WAV is decoded.
    pub audio_decode: AudioDecodePolicy,
}

/// What the worker thread is started with.
#[derive(Debug)]
pub struct EmbeddingServiceDesc {
    /// The model, loaded.
    pub embedder: Box<dyn Embedder>,
    /// The vocabulary text is tokenized with.
    pub vocabulary: Arc<Vocabulary>,
    /// The name the model answers to on the wire.
    pub model_id: String,
    /// The most requests that may wait beyond the running one.
    pub max_queue: usize,
    /// What may be decoded.
    pub media: MediaRules,
    /// Where per-request profile reports go; `None` unless `--profile-dir`.
    pub profile: Option<crate::profile::ProfileSink>,
}

/// One queued request: every input's parts, and where the vectors go.
#[derive(Debug)]
struct Queued {
    inputs: Vec<Vec<EmbedPart>>,
    reply: oneshot::Sender<Result<Vec<shiso_models::embedder::Embedding>, AppError>>,
}

/// What the request side reads, shared by every handle.
#[derive(Debug)]
struct Shared {
    info: EmbedderInfo,
    frontend: EmbedFrontend,
    vocabulary: Arc<Vocabulary>,
    model_id: String,
    media: MediaRules,
}

/// The handle the HTTP handler holds.
#[derive(Debug, Clone)]
pub struct EmbeddingService {
    tx: mpsc::Sender<Queued>,
    shared: Arc<Shared>,
}

impl EmbeddingService {
    /// Starts the worker thread.
    ///
    /// Not joined: it ends when the last handle is dropped, which is when the
    /// process is done serving.
    ///
    /// # Errors
    ///
    /// The operating system's refusal to start a thread.
    pub fn start(desc: EmbeddingServiceDesc) -> std::io::Result<Self> {
        let EmbeddingServiceDesc {
            embedder,
            vocabulary,
            model_id,
            max_queue,
            media,
            profile,
        } = desc;
        let shared = Arc::new(Shared {
            info: embedder.info().clone(),
            frontend: embedder.frontend(),
            vocabulary,
            model_id,
            media,
        });
        let (tx, rx) = mpsc::channel(max_queue.max(1));
        std::thread::Builder::new()
            .name("shiso-embed".to_owned())
            .spawn(move || worker::run(embedder, rx, profile))?;
        Ok(Self { tx, shared })
    }

    /// The name the model answers to on the wire.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.shared.model_id
    }

    /// The model's fixed facts.
    #[must_use]
    pub fn info(&self) -> &EmbedderInfo {
        &self.shared.info
    }

    /// Embeds every input of `request`.
    ///
    /// # Errors
    ///
    /// [`AppError::BadRequest`] for an input the model cannot read - an
    /// unknown task, a width it was not trained for, media it has no tower
    /// for, an input past its length - refused before it costs a queue slot
    /// where that is knowable; [`AppError::Overloaded`] when the queue is
    /// full; [`AppError::Internal`] for a device failure.
    pub async fn embed(&self, request: EmbedRequest) -> Result<EmbedResponse, AppError> {
        let dim = self.width(request.dimensions)?;
        if request.inputs.is_empty() {
            return Err(AppError::bad_request(
                "input is empty",
                Some("input"),
                "invalid_request",
            ));
        }
        if request.inputs.len() > MAX_INPUTS {
            return Err(AppError::bad_request(
                format!(
                    "input holds {} items; at most {MAX_INPUTS} are embedded per request",
                    request.inputs.len()
                ),
                Some("input"),
                "invalid_request",
            ));
        }
        let prompt = prepare::prompt_for(&self.shared.info, request.task.as_deref())?;
        let shared = Arc::clone(&self.shared);
        let inputs = request.inputs;
        let began = std::time::Instant::now();
        // Tokenizing and decoding are CPU work measured in tens of
        // milliseconds for a picture; off the async runtime.
        let parts = tokio::task::spawn_blocking(move || {
            inputs
                .iter()
                .map(|input| prepare::parts(&shared, prompt.as_deref(), input))
                .collect::<Result<Vec<_>, AppError>>()
        })
        .await
        .map_err(|join| AppError::internal("preparing embedding inputs", join))??;
        tracing::debug!(
            inputs = parts.len(),
            prepare_ms = began.elapsed().as_secs_f64() * 1e3,
            "embedding inputs prepared"
        );
        let (reply, answer) = oneshot::channel();
        self.tx
            .try_send(Queued {
                inputs: parts,
                reply,
            })
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => AppError::Overloaded {
                    what: "the embedding queue is full",
                },
                mpsc::error::TrySendError::Closed(_) => {
                    AppError::internal("the embedding queue is closed", WorkerGone)
                }
            })?;
        let embeddings = answer.await.map_err(|_dropped| {
            AppError::internal("the embedding worker dropped the request", WorkerGone)
        })??;
        let mut usage = EmbedUsage::default();
        let mut vectors = Vec::with_capacity(embeddings.len());
        for embedding in embeddings {
            let u = embedding.usage;
            usage.text = usage.text.saturating_add(u.text);
            usage.image = usage.image.saturating_add(u.image);
            usage.video = usage.video.saturating_add(u.video);
            usage.audio = usage.audio.saturating_add(u.audio);
            vectors
                .push(shiso_models::embedder::matryoshka(&embedding.vector, dim).map_err(refuse)?);
        }
        Ok(EmbedResponse {
            model: self.shared.model_id.clone(),
            vectors,
            encoding: request.encoding,
            usage,
        })
    }

    /// The positions each input would occupy, without running the model.
    ///
    /// The number is the one [`EmbeddingService::embed`] compares with the
    /// model's limit (task prompt, text and the model's own markers), so a
    /// caller sizing its chunks by it is never refused for length. An input
    /// past the limit is counted, not refused: that is the question a
    /// caller asks before it splits one. Text only, because a picture's
    /// positions depend on the tower that encodes it, which lives on the
    /// worker thread this path never waits for.
    ///
    /// # Errors
    ///
    /// [`AppError::BadRequest`] for no inputs, too many, an unknown task, an
    /// empty input or one carrying media.
    pub async fn count(
        &self,
        inputs: Vec<EmbedInput>,
        task: Option<&str>,
    ) -> Result<Vec<usize>, AppError> {
        if inputs.is_empty() {
            return Err(AppError::bad_request(
                "input is empty",
                Some("input"),
                "invalid_request",
            ));
        }
        if inputs.len() > MAX_INPUTS {
            return Err(AppError::bad_request(
                format!(
                    "input holds {} items; at most {MAX_INPUTS} are counted per request",
                    inputs.len()
                ),
                Some("input"),
                "invalid_request",
            ));
        }
        let media = inputs.iter().any(|input| match input {
            EmbedInput::Tokens(_) => false,
            EmbedInput::Content(blocks) => blocks.iter().any(|b| !matches!(b, Block::Text(_))),
        });
        if media {
            return Err(AppError::bad_request(
                "only text inputs are counted for an embedding model",
                Some("input"),
                "invalid_request",
            ));
        }
        let prompt = prepare::prompt_for(&self.shared.info, task)?;
        let shared = Arc::clone(&self.shared);
        // A long document tokenizes in tens of milliseconds; off the async
        // runtime, as `embed` prepares its inputs.
        tokio::task::spawn_blocking(move || {
            let framing = shared.info.framing;
            inputs
                .iter()
                .map(|input| {
                    let parts = prepare::parts(&shared, prompt.as_deref(), input)?;
                    let ids: usize = parts
                        .iter()
                        .map(|part| match part {
                            EmbedPart::Text(ids) => ids.len(),
                            // Refused above: a text input makes no media.
                            EmbedPart::Image(_) | EmbedPart::Video(_) | EmbedPart::Audio(_) => 0,
                        })
                        .sum();
                    Ok(ids.saturating_add(framing))
                })
                .collect::<Result<Vec<_>, AppError>>()
        })
        .await
        .map_err(|join| AppError::internal("counting embedding inputs", join))?
    }

    /// The width a request's vectors are cut to: the one it named, which
    /// must be a width the model was trained for, or the full width.
    fn width(&self, dimensions: Option<u32>) -> Result<usize, AppError> {
        let info = &self.shared.info;
        let Some(dimensions) = dimensions else {
            return Ok(info.dim);
        };
        let dim = usize::try_from(dimensions).unwrap_or(usize::MAX);
        if info.truncations.contains(&dim) {
            Ok(dim)
        } else {
            Err(AppError::bad_request(
                format!(
                    "dimensions {dimensions} is not a width this model was trained to be cut to; \
                     it takes {:?}",
                    info.truncations
                ),
                Some("dimensions"),
                "invalid_request",
            ))
        }
    }
}

/// The HTTP failure an [`EmbedError`] answers with: the caller's input is a
/// 400, anything else is this server's 500.
#[must_use]
pub fn refuse(error: EmbedError) -> AppError {
    if error.is_input() {
        AppError::bad_request(error.to_string(), Some("input"), "invalid_request")
    } else {
        AppError::internal("embedding failed", error)
    }
}

/// The worker thread is not there any more.
#[derive(Debug, thiserror::Error)]
#[error("the embedding worker thread is not running")]
struct WorkerGone;

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::str::FromStr as _;

    use shiso_models::embedder::Embedding;

    use super::*;

    /// An embedder that never runs: counting must not reach it.
    #[derive(Debug)]
    struct Unrun(EmbedderInfo);

    impl Embedder for Unrun {
        fn info(&self) -> &EmbedderInfo {
            &self.0
        }

        fn frontend(&self) -> EmbedFrontend {
            EmbedFrontend::default()
        }

        fn embed(&mut self, _parts: &[EmbedPart]) -> Result<Embedding, EmbedError> {
            Err(EmbedError::Input {
                what: "a count ran the model".to_owned(),
            })
        }
    }

    /// One token per whitespace-separated word, `w1` to `w9`.
    fn vocabulary() -> Arc<Vocabulary> {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_owned(), serde_json::json!(0));
        for id in 1..10 {
            vocab.insert(format!("w{id}"), serde_json::json!(id));
        }
        let document = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
        })
        .to_string();
        let inner = tokenizers::Tokenizer::from_str(&document).expect("the vocabulary loads");
        Arc::new(Vocabulary::from_tokenizer(inner))
    }

    fn service() -> EmbeddingService {
        let info = EmbedderInfo {
            model_id: "m".to_owned(),
            dim: 4,
            truncations: vec![4],
            max_tokens: 4,
            framing: 2,
            prompts: vec![("Query".to_owned(), "w8 w9 ".to_owned())],
        };
        EmbeddingService::start(EmbeddingServiceDesc {
            embedder: Box::new(Unrun(info)),
            vocabulary: vocabulary(),
            model_id: "m".to_owned(),
            max_queue: 1,
            media: MediaRules {
                image_limits: ImageLimits::default(),
                allow_remote: false,
                video_decode: None,
                audio_limits: shiso_audio::DecodeLimits::new(NonZeroU32::MIN),
                audio_decode: AudioDecodePolicy::default(),
            },
            profile: None,
        })
        .expect("the worker starts")
    }

    fn text(t: &str) -> EmbedInput {
        EmbedInput::Content(vec![Block::Text(t.to_owned())])
    }

    #[tokio::test]
    async fn a_count_is_the_text_the_prompt_and_the_markers_past_the_limit_too() {
        let service = service();
        let counts = service
            .count(vec![text("w1 w2 w3"), text("w1 w2 w3 w4 w5 w6")], None)
            .await
            .expect("counted");
        // Three ids and BOS, EOS; the second is past the limit of four and
        // still counted.
        assert_eq!(counts, vec![5, 8]);
        let prompted = service
            .count(vec![text("w1")], Some("query"))
            .await
            .expect("counted");
        assert_eq!(prompted, vec![5]);
    }

    #[tokio::test]
    async fn a_count_refuses_media_and_an_unknown_task() {
        let service = service();
        let picture = EmbedInput::Content(vec![Block::Image(shiso_ir::MediaSource::Inline(
            "AAAA".to_owned(),
        ))]);
        assert!(service.count(vec![picture], None).await.is_err());
        assert!(service.count(vec![text("w1")], Some("x")).await.is_err());
        assert!(service.count(Vec::new(), None).await.is_err());
    }
}
