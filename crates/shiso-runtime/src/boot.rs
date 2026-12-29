//! Booting the engine: opening the device, loading a checkpoint, and starting
//! the worker threads, from a [`ServeOptions`].
//!
//! The order the server uses is load, then bind, then serve, so every function
//! here finishes with the model resident or fails having served nothing.

use std::sync::Arc;

use crate::boot_error::{BootContext as _, BootError, refuse};
use crate::device::{DeviceKind, OpenedDevice, Purpose, on_device, open_device, warm_up_model};
use crate::options::ServeOptions;
use crate::state::AppState;
use crate::{
    api, audio, embed, image, media, media_cache, model_factory, profile, scheduler, splat, state,
    tokenizer, vision,
};

/// Opens the speech models and starts the audio worker, when `--asr-model`
/// was given.
///
/// On backend instances of their own, one for the recognizer and one for the
/// diarizer: a device that records the language model's launches for replay
/// must not find the recognizer's launches in the recording. The worker thread runs until every handle to the service is
/// dropped, which is when the server stops.
///
/// # Errors
///
/// A recognizer or diarizer that will not load, a lookahead the recognizer
/// was not trained for, or a device that will not open.
// `Ok(None)` is a server without transcription: no `--asr-model` was given.
pub fn boot_audio(args: &ServeOptions) -> Result<Option<audio::AudioService>, BootError> {
    let Some(asr) = args.asr_model.as_deref() else {
        return Ok(None);
    };
    let OpenedDevice { backend, kind } = open_device(args, Purpose::Audio)?;
    let started = std::time::Instant::now();
    let recognizer = on_device(
        kind,
        shiso_models::audio_registry::open_speech_recognizer(
            asr,
            &shiso_models::audio_registry::RecognizerDesc {
                mmproj: args.asr_mmproj.as_deref(),
                offline_batch: args.asr_batch,
            },
            &backend,
        )
        .with_context(|| format!("opening the speech recognizer at {}", asr.display())),
    )?;
    if recognizer.lookaheads().is_empty() {
        // A recognizer without lookahead has nothing to check the flag
        // against; its streams ignore it.
        tracing::info!(
            lookahead = args.asr_lookahead,
            "this recognizer has no lookahead; --asr-lookahead is ignored"
        );
    } else if !recognizer.lookaheads().contains(&args.asr_lookahead) {
        return Err(refuse!(
            "--asr-lookahead {} is not one this recognizer was trained for; it takes {:?}",
            args.asr_lookahead,
            recognizer.lookaheads()
        ));
    }
    // The diarizer runs on its own thread beside the recognizer, so it gets
    // its own command stream too: on a shared one, every decode round trip
    // of the recognizer would wait behind the diarizer's queued encoder work.
    let diarizer = match args.diarization_model.as_deref() {
        Some(path) => {
            let own = open_device(args, Purpose::Audio)?;
            let diarizer = on_device(
                own.kind,
                shiso_models::audio_registry::open_diarizer(path, &own.backend)
                    .with_context(|| format!("opening the diarizer at {}", path.display())),
            )?;
            let own = own.backend;
            own.finish_imports();
            Some(diarizer)
        }
        None => None,
    };
    backend.finish_imports();
    // A cap wider than the recognizer's own is not a policy an operator can
    // ask for: every chunk's prefill would still be held to the smaller
    // number, so the flag would silently do nothing past the recognizer's
    // own ceiling.
    if let Some(encoder) = recognizer.context_encoder()
        && args.asr_max_context_tokens > encoder.max_ids()
    {
        return Err(refuse!(
            "--asr-max-context-tokens {} is past this recognizer's {}",
            args.asr_max_context_tokens,
            encoder.max_ids()
        ));
    }
    let asr_id = args.asr_id().unwrap_or_else(|| "asr".to_owned());
    tracing::info!(
        asr = %asr.display(),
        id = %asr_id,
        lookahead = args.asr_lookahead,
        diarizer = diarizer.is_some(),
        offline_batch = recognizer.batches_offline(),
        offline_min_secs = args.asr_offline_min_secs,
        skip_silence = args.asr_skip_silence,
        seconds = started.elapsed().as_secs_f64(),
        "the speech models are resident"
    );
    let (service, _worker) = audio::AudioService::start(audio::AudioServiceDesc {
        recognizer,
        diarizer,
        asr_id,
        lookahead: args.asr_lookahead,
        max_streams: args.audio_max_streams,
        queue: args.audio_max_streams.saturating_mul(4),
        limits: args.audio_limits(),
        decode: args.audio_decode_policy(),
        max_upload_bytes: args.audio_max_upload_bytes(),
        offline_min_secs: args.asr_offline_min_secs,
        skip_silence: args.asr_skip_silence,
        max_context_ids: args.asr_max_context_tokens,
    })
    .context("starting the audio worker")?;
    Ok(Some(service))
}

/// Opens the image generation model and starts its worker, when
/// `--image-model` was given.
///
/// On a backend instance of its own: a device that records the language
/// model's launches for replay must not find a diffusion step's launches in
/// the recording. The worker thread runs until every handle to the service is
/// dropped, which is when the server stops.
///
/// # Errors
///
/// A checkpoint that will not load, an asset the locator could not find, or
/// a device that will not open.
// `Ok(None)` is a server without an image service: neither `--image-model`
// nor `--image-matte` was given.
pub fn boot_image(args: &ServeOptions) -> Result<Option<image::ImageService>, BootError> {
    let Some(path) = args.image_model.as_deref() else {
        return boot_remover(args);
    };
    let OpenedDevice { backend, kind } = open_device(args, Purpose::Image)?;
    let started = std::time::Instant::now();
    // The remover shares the image device, so the room it will hold is left
    // out of what the image model may plan its residency against.
    let matte_bytes = args
        .image_matte
        .as_deref()
        .map(shiso_models::matte_registry::resident_bytes)
        .transpose()
        .context("--image-matte")?
        .unwrap_or(0);
    let desc = shiso_models::image_registry::ImageModelDesc {
        model_path: path.to_path_buf(),
        text_encoder_path: args.image_text_encoder.clone(),
        vae_path: args.image_vae.clone(),
        tokenizer_path: args.image_tokenizer.clone(),
        assets_dir: args.image_assets_dir.clone(),
        residency: args.image_residency.into(),
        reserve_bytes: args.image_reserve_bytes()?.saturating_add(matte_bytes),
        draft_steps: args.image_draft_steps,
        host_share_per_mille: args.image_host_share.saturating_mul(10),
        final_reuse: args.image_final_reuse.map(|r| (r.start, r.end)),
    };
    let generator = on_device(
        kind,
        shiso_models::image_registry::open_image_generator(&desc, &backend)
            .with_context(|| format!("loading image model at {}", path.display())),
    )?;
    let remover = args
        .image_matte
        .as_deref()
        .map(|matte| {
            on_device(
                kind,
                shiso_models::matte_registry::open_background_remover(
                    matte,
                    args.matte_kind().context("--image-matte-kind")?,
                    &backend,
                )
                .with_context(|| format!("loading background remover at {}", matte.display())),
            )
        })
        .transpose()?;
    if let Some(matte) = args.image_matte.as_deref() {
        tracing::info!(
            path = %matte.display(),
            reserved_mb = matte_bytes >> 20,
            "the background remover is resident"
        );
    }
    let generator: Arc<dyn shiso_vision::generator::ImageGenerator> = Arc::new(
        shiso_models::matted::MattedGenerator::new(generator, remover.clone()),
    );
    // Every weight this process will read for generation is resident now, so
    // whatever the backend kept to make those imports fast can go.
    backend.finish_imports();
    let model_id = args
        .image_model_id
        .clone()
        .unwrap_or_else(|| generator.model_id().to_string());
    tracing::info!(
        path = %path.display(),
        id = %model_id,
        seconds = started.elapsed().as_secs_f64(),
        "the image model is resident"
    );
    // The remover answers by a name of its own only when one was given
    // (`--image-matte-id`, or the recipe's `serve_as`); otherwise it only
    // post-processes the generator's pictures, as before.
    let cutout = match (remover, args.image_matte_id.clone()) {
        (Some(remover), Some(id)) => {
            if id == model_id {
                return Err(refuse!(
                    "--image-matte-id '{id}' is the image model's own name; the remover needs \
                     a name of its own"
                ));
            }
            tracing::info!(id = %id, "the background remover is served by name");
            Some(image::CutoutDesc {
                remover,
                model_id: id,
            })
        }
        _ => None,
    };
    let service = image::ImageService::start(image::ImageServiceDesc {
        generator,
        model_id,
        max_queue: args.image_max_queue,
        profile: args
            .profile_dir
            .as_deref()
            .map(|dir| profile::ProfileSink::new(dir, Arc::clone(&backend)))
            .transpose()?,
        cutout,
    })
    .context("starting image service worker")?;
    // The operator's flags are judged against the model that actually loaded:
    // a default the model would refuse on every request is refused here.
    let service = service
        .with_overrides(args.image_overrides()?)
        .context("--image-default-size / --image-default-steps")?
        .with_max_upload_bytes(args.image_max_upload_bytes())
        .with_max_references(args.image_max_references)
        .context("--image-max-references")?;
    Ok(Some(service))
}

/// Opens the background remover alone and starts the image worker for it,
/// when `--image-matte` was given without `--image-model`: every image
/// request is then a cut-out, answered under `--image-matte-id` (the recipe's
/// name when a recipe ships the remover alone).
///
/// On a backend instance of its own, for the reason the image model has one.
///
/// # Errors
///
/// A remover that will not load, an unknown `--image-matte-kind`, a missing
/// name, or a device that will not open.
// `Ok(None)` is a server without an image service: no `--image-matte` either.
fn boot_remover(args: &ServeOptions) -> Result<Option<image::ImageService>, BootError> {
    let Some(matte) = args.image_matte.as_deref() else {
        return Ok(None);
    };
    let Some(model_id) = args.image_matte_id.clone() else {
        return Err(refuse!(
            "--image-matte without --image-model serves the remover on its own and needs \
             --image-matte-id to name it"
        ));
    };
    let kind = args.matte_kind().context("--image-matte-kind")?;
    let OpenedDevice {
        backend,
        kind: device,
    } = open_device(args, Purpose::Image)?;
    let started = std::time::Instant::now();
    let remover = on_device(
        device,
        shiso_models::matte_registry::open_background_remover(matte, kind, &backend)
            .with_context(|| format!("loading background remover at {}", matte.display())),
    )?;
    backend.finish_imports();
    tracing::info!(
        path = %matte.display(),
        id = %model_id,
        kind = %kind,
        seconds = started.elapsed().as_secs_f64(),
        "the background remover is resident and served on its own"
    );
    let service = image::ImageService::start_remover(image::RemoverServiceDesc {
        cutout: image::CutoutDesc { remover, model_id },
        max_queue: args.image_max_queue,
        profile: args
            .profile_dir
            .as_deref()
            .map(|dir| profile::ProfileSink::new(dir, Arc::clone(&backend)))
            .transpose()?,
    })
    .context("starting image service worker")?
    .with_max_upload_bytes(args.image_max_upload_bytes());
    Ok(Some(service))
}

/// Opens the 3D splat model and starts its worker, when `--splat-model` was
/// given.
///
/// On a backend instance of its own, for the reason the image model has one.
/// The background remover is loaded when the checkpoint ships one; without
/// it the route still serves pictures that carry their own transparency and
/// refuses the rest by name.
///
/// # Errors
///
/// A part that will not load, an operator default the model would refuse, or
/// a device that will not open.
// `Ok(None)` is a server without splat generation: no `--splat-model` was given.
pub fn boot_splat(args: &ServeOptions) -> Result<Option<splat::SplatService>, BootError> {
    let Some(model_dir) = args.splat_model.as_deref() else {
        return Ok(None);
    };
    let part = |path: Option<&std::path::Path>, flag: &str| {
        path.map(std::path::Path::to_path_buf)
            .ok_or_else(|| refuse!("--splat-model needs --{flag}"))
    };
    let matte = model_dir.join(shiso_models::splat_registry::MATTE_FILE);
    let id = match &args.splat_model_id {
        Some(id) => id.clone(),
        None => model_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| {
                refuse!(
                    "--splat-model {} has no file name to use as a model id; give --splat-model-id",
                    model_dir.display()
                )
            })?,
    };
    let desc = shiso_models::splat_registry::SplatModelDesc {
        id: id.clone(),
        model_dir: model_dir.to_path_buf(),
        encoder_dir: part(args.splat_encoder.as_deref(), "splat-encoder")?,
        vae_dir: part(args.splat_vae.as_deref(), "splat-vae")?,
        matte: matte.is_file().then_some(matte),
    };
    let OpenedDevice { backend, kind } = open_device(args, Purpose::Splat)?;
    let started = std::time::Instant::now();
    let generator = on_device(
        kind,
        shiso_models::splat_registry::open_splat_generator(&desc, &backend)
            .with_context(|| format!("loading splat model at {}", model_dir.display())),
    )?;
    backend.finish_imports();
    tracing::info!(
        path = %model_dir.display(),
        id = %id,
        matte = desc.matte.is_some(),
        seconds = started.elapsed().as_secs_f64(),
        "the splat model is resident"
    );
    let service = splat::SplatService::start(splat::SplatServiceDesc {
        generator,
        model_id: id,
        max_queue: args.splat_max_queue,
        profile: args
            .profile_dir
            .as_deref()
            .map(|dir| profile::ProfileSink::new(dir, Arc::clone(&backend)))
            .transpose()?,
    })
    .context("starting splat service worker")?;
    let service = service
        .with_overrides(args.splat_overrides())
        .context("--splat-default-steps / --splat-default-num-gaussians")?;
    Ok(Some(service))
}

/// Opens an embedding checkpoint and starts its worker, when `--model` names
/// one.
///
/// The projector, when there is one, is `--vision`: the same flag that names
/// a chat model's tower names this one's, and it carries the audio tower
/// beside the vision one. The vocabulary is required rather than optional as
/// it is for a chat model, because text cannot be embedded as ids nobody can
/// produce.
///
/// # Errors
///
/// A checkpoint or projector that will not load, a missing vocabulary, or a
/// device that will not open.
pub fn boot_embedding(
    args: &ServeOptions,
    model: &std::path::Path,
) -> Result<embed::EmbeddingService, BootError> {
    let OpenedDevice { backend, kind } = open_device(args, Purpose::Language)?;
    mark_memory(backend.as_ref(), "before_load");
    let started = std::time::Instant::now();
    let sidecar = args
        .config_path()
        .parent()
        .map(std::path::Path::to_path_buf);
    let embedder = on_device(
        kind,
        shiso_models::embedder::open_embedder(
            &shiso_models::embedder::EmbedderDesc {
                model,
                mmproj: args.vision.as_deref(),
                sidecar: sidecar.as_deref(),
            },
            &backend,
        )
        .with_context(|| format!("opening the embedding model at {}", model.display())),
    )?;
    backend.finish_imports();
    let tokenizer = args.tokenizer_path();
    let vocabulary = Arc::new(
        tokenizer::Vocabulary::from_file(&tokenizer).with_context(|| {
            format!(
                "reading the embedding model's vocabulary at {}; pass --tokenizer",
                tokenizer.display()
            )
        })?,
    );
    let model_id = args
        .model_name
        .clone()
        .unwrap_or_else(|| embedder.info().model_id.clone());
    let frontend = embedder.frontend();
    tracing::info!(
        path = %model.display(),
        id = %model_id,
        dim = embedder.info().dim,
        vision = frontend.image.is_some(),
        audio = frontend.audio.is_some(),
        seconds = started.elapsed().as_secs_f64(),
        "the embedding model is resident"
    );
    embed::EmbeddingService::start(embed::EmbeddingServiceDesc {
        embedder,
        vocabulary,
        model_id,
        max_queue: args.embedding_max_queue,
        media: embed::MediaRules {
            image_limits: args.image_limits(),
            allow_remote: args.vision_allow_remote_images,
            video_decode: args.video_decode_policy(),
            audio_limits: args.audio_limits(),
            audio_decode: args.audio_decode_policy(),
        },
        profile: args
            .profile_dir
            .as_deref()
            .map(|dir| profile::ProfileSink::new(dir, Arc::clone(&backend)))
            .transpose()?,
    })
    .context("starting the embedding worker")
}

/// The control tokens no generated token may be, handed to the model and
/// returned for the scheduler.
///
/// A model that takes greedy picks of its own - a speculative verify - is told
/// the list; the scheduler masks every row it draws from with what this
/// returns. A failure is a model that cannot keep its own picks off the list,
/// which is a boot failure rather than a server that sometimes ends a turn on a
/// quoted closer. No vocabulary means no specials are known, and nothing is
/// suppressed. `kept` names the specials that stay generable beyond the
/// parsers' tags.
pub(crate) fn suppress_control_tokens(
    model: &mut dyn shiso_core::Model,
    vocabulary: Option<&tokenizer::Vocabulary>,
    (reasoning, tools): (
        shiso_parsers::ReasoningScheme,
        shiso_parsers::ToolCallScheme,
    ),
    kept: &KeptTokens,
) -> Result<Arc<[shiso_core::TokenId]>, BootError> {
    let width = model.info().vocab;
    let suppressed = vocabulary.map_or_default(|vocabulary| {
        let mut tags = shiso_parsers::generated_tags(reasoning, tools);
        tags.extend(kept.tags.iter().map(String::as_str));
        vocabulary
            .generation_suppressed(model.info().stop_tokens, &tags)
            .into_iter()
            // A placeholder with no logit is one the model cannot pick,
            // and no suppression list can name it.
            .filter(|id| !(kept.placeholders.contains(id) && id.get() >= width))
            .collect::<Vec<_>>()
    });
    model
        .suppress_tokens(&suppressed)
        .context("keeping the model's own picks off the control tokens")?;
    tracing::info!(
        count = suppressed.len(),
        "control tokens suppressed in generation"
    );
    Ok(Arc::from(suppressed))
}

/// Specials a family keeps generable, beside its parsers' tags.
#[derive(Debug, Default)]
pub(crate) struct KeptTokens {
    /// Spellings of specials that are part of the answer: a speech decoder's
    /// speaker, event and style tags.
    pub(crate) tags: Vec<String>,
    /// The family's media placeholders. One past the logits width is a marker
    /// the model has no logit for, and is left off the list rather than
    /// refusing boot over it.
    pub(crate) placeholders: Vec<shiso_core::TokenId>,
}

impl KeptTokens {
    /// What `placement` and a speech pairing keep generable in `vocabulary`.
    fn for_family(
        vocabulary: Option<&tokenizer::Vocabulary>,
        placement: &shiso_vision::MediaPlacement,
        speech: bool,
    ) -> Self {
        let Some(vocabulary) = vocabulary else {
            return Self::default();
        };
        let pads = vocabulary.media_ids(placement);
        let tags = if speech {
            vocabulary
                .special_spellings()
                .into_iter()
                .filter(|s| {
                    shiso_models::nemotron_transcribe::TAG_PREFIXES
                        .iter()
                        .any(|p| s.starts_with(p))
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            tags,
            placeholders: [pads.image(), pads.video(), pads.audio()]
                .into_iter()
                .flatten()
                .collect(),
        }
    }
}

/// The engine thread's handle, joined at shutdown.
pub type EngineThread = std::thread::JoinHandle<Result<(), scheduler::EngineFailure>>;

/// Loads the language model at `model` and starts its engine thread: the
/// state every generation route reads, before authentication is attached.
///
/// # Errors
///
/// A checkpoint, tokenizer, projector or checkpoint tier that will not load, a
/// configuration the checkpoint cannot serve, or a device that will not open.
#[expect(
    clippy::too_many_lines,
    reason = "sequential language-model boot sequence: device, config, weights, tokenizer, scheduler"
)]
pub fn boot_language_model(
    args: &ServeOptions,
    model_path: &std::path::Path,
) -> Result<(AppState, EngineThread), BootError> {
    let dev_started = std::time::Instant::now();
    let OpenedDevice { backend, kind } = open_device(args, Purpose::Language)?;
    tracing::info!(
        device = ?kind,
        seconds = dev_started.elapsed().as_secs_f64(),
        "device opened"
    );
    // The first mark: whatever is in use now belongs to the driver and the
    // rest of the machine, and the ledger's unaccounted figure is measured
    // from here.
    mark_memory(backend.as_ref(), "before_load");
    let config_path = args.config_path();
    let config = shiso_core::HfConfig::from_file(&config_path).with_context(|| {
        format!(
            "reading the architecture config at {}",
            config_path.display()
        )
    })?;
    // Before the weights move: a card that exists and does not parse is an
    // operator mistake, and finding it after a minutes-long load is the most
    // expensive place to find it.
    let sampling_preset = load_sampling_preset(args)?;
    let model_factory::Loaded {
        mut model,
        open_tower,
        open_audio,
        placement,
        defaults,
        speech,
    } = load_checkpoint(&backend, kind, &config, args, model_path)?;
    // Before anything stands on a session: the tier is a property of the cache
    // the sessions draw their pages from, so it is chosen while there are none.
    let tier = open_checkpoint_tier(model.as_mut(), args);
    // Asked before the model moves to the engine thread: the decision routes
    // answer through the head when there is one, and build its prompts on
    // their own threads with the layout it hands over here.
    let decision_layout = model.as_mut().decision_mut().map(|head| head.layout());
    // A decision checkpoint with no head answers from its next-token rows,
    // laid out the way its family lays them out; taken here for the same
    // reason the head's layout is.
    let decision_readout = model.decision_readout();
    // Shared with the request threads: `/cache` reads it and a queued request prefetches.
    let cache = tier.as_ref().and_then(|_| model.kv_cache());

    // A vocabulary is how generated ids become text. Its absence is a warning
    // rather than a failure: the ids still reach the caller, and a checkpoint
    // whose vocabulary lives somewhere this flag was not pointed at is an
    // operator mistake that should be reported, not a reason to refuse to run.
    let vocab_started = std::time::Instant::now();
    let vocabulary = load_vocabulary(args, speech.is_none());
    if vocabulary.is_some() {
        tracing::info!(
            seconds = vocab_started.elapsed().as_secs_f64(),
            "vocabulary loaded"
        );
    }

    // Before the listener binds, and only when the operator named one. A tower
    // that will not load, or that does not pair with this checkpoint, ends the
    // process here rather than failing the first request that carries a picture.
    let vision = open_vision_tower(&backend, args, model.as_mut(), open_tower)?;
    // Taken before the tower is handed to the engine thread: a tower that is
    // open is the authority on how its own pictures are preprocessed, and a
    // server without one falls back to what the checkpoint's config declares.
    let vision_spec = vision.as_ref().map(|tower| tower.preprocess().clone());
    // The same container, asked for the other tower it may carry.
    let audio = open_audio_tower(
        &backend,
        audio_container(speech.as_ref(), args),
        model.as_mut(),
        open_audio,
    )?;
    // Every weight this process will read is resident now, the tower's too, so
    // whatever the backend kept to make those imports fast can go.
    backend.finish_imports();
    let memory = report_memory(&backend);
    log_kv_capacity(model.as_ref(), args, tier.is_some());

    let model_id = args.model_id();
    let mut scheduler = scheduler_config(args)?;
    scheduler.profile = args
        .profile_dir
        .as_deref()
        .map(|dir| profile::ProfileSink::new(dir, Arc::clone(&backend)))
        .transpose()?;
    // The renderer reads the store the scheduler writes.
    let turn_replay = scheduler.turn_replay.clone();
    let schemes = output_schemes(args, defaults);
    let kept = KeptTokens::for_family(vocabulary.as_deref(), &placement, speech.is_some());
    // Before the engine thread exists, so no pass ever runs without it.
    scheduler.suppressed =
        suppress_control_tokens(model.as_mut(), vocabulary.as_deref(), schemes, &kept)?;
    // One cache, read by the renderer and filled by the engine thread, so a
    // picture is decoded and encoded once however many turns carry it.
    let media_cache = (vision.is_some() || audio.is_some()).then(|| {
        Arc::new(media_cache::MediaCache::new(
            args.vision_cache_mb.saturating_mul(1 << 20),
        ))
    });
    let (engine, join) = scheduler::spawn_engine_with_checkpoints(
        Arc::clone(&backend),
        model,
        media::MediaTowers {
            vision,
            audio: audio.clone(),
            cache: media_cache.clone(),
            placement: Some(placement),
        },
        vocabulary.clone(),
        &model_id,
        args.ctx,
        scheduler,
        schemes,
    );

    let mut state = AppState::new(engine, model_id, args.ctx);
    state.decision_layout = decision_layout;
    state.decision_readout = decision_readout;
    if let Some(memory) = memory {
        state = state.with_memory(memory);
    }
    if let Some(preset) = sampling_preset {
        state = state.with_sampling_preset(preset);
    }
    if let Some(tier) = tier {
        state = state.with_checkpoint_tier(tier);
    }
    state.kv = cache;
    state.speech = speech_decoder(args, speech.as_ref(), audio.as_ref());
    if let Some(vocabulary) = vocabulary {
        if let Some(renderer) = build_renderer(
            args,
            &config,
            Arc::clone(&vocabulary),
            placement,
            vision_spec.as_ref(),
            audio,
            turn_replay,
        ) {
            let mut renderer = defaults.configure(renderer);
            if let Some(cache) = media_cache {
                renderer = renderer.with_media_cache(cache);
            }
            state = state.with_renderer(Arc::new(renderer));
        }
        state = state.with_vocabulary(vocabulary);
    }
    Ok((state, join))
}

/// The scheduler's configuration: its environment, then the flags that
/// override it.
fn scheduler_config(args: &ServeOptions) -> Result<scheduler::SchedulerConfig, BootError> {
    // The one place the scheduler's environment is read. Once, at boot: a knob
    // that could change between two ticks of the same request would be a policy
    // nobody configured.
    let mut scheduler = scheduler::SchedulerConfig::from_env();
    // A flag rather than one of the scheduler's own variables: the same count
    // is what a `--gpu-memory-utilization` pool set sessions aside for, and the
    // two must not be able to disagree.
    scheduler.max_num_seqs = args.max_num_seqs;
    scheduler.store.pump_bytes = args.kvstore_pump_mb.saturating_mul(1024 * 1024);
    scheduler.store.drain_timeout = std::time::Duration::from_secs(args.kvstore_drain_secs);
    // The same floor the tier is opened with, so the scheduler's idea of
    // where a sibling's checkpoint can stand is the stack's own.
    scheduler.store.min_tokens = args.kvstore_min_tokens;
    scheduler.stats_interval = (args.log_stats_interval > 0)
        .then(|| std::time::Duration::from_secs(args.log_stats_interval));
    scheduler.mtp_exact_sampling = args.mtp_exact_sampling;
    // Validated at boot, so the widths are known to be servable here.
    let widths = args.prefill_widths()?;
    scheduler.solo_chunk = widths.solo_chunk;
    scheduler.mixed_quantum = widths.mixed_quantum;
    tracing::info!(
        solo_chunk = widths.solo_chunk,
        mixed_quantum = widths.mixed_quantum,
        "prefill widths"
    );
    // Written by the scheduler as turns retire, read by the renderer. Zero is
    // the operator turning it off, not a store that keeps nothing.
    scheduler.turn_replay = (args.turn_replay_tokens > 0).then(|| {
        Arc::new(tokenizer::turn_replay::TurnReplay::new(
            args.turn_replay_tokens,
        ))
    });
    Ok(scheduler)
}

/// Loads the checkpoint, timing it.
///
/// Under a ledger scope: a family's loader labels its weights by class, and
/// whatever it leaves unlabelled is still a weight.
fn load_checkpoint(
    backend: &Arc<dyn shiso_core::Backend>,
    kind: DeviceKind,
    config: &shiso_core::HfConfig,
    args: &ServeOptions,
    model: &std::path::Path,
) -> Result<model_factory::Loaded, BootError> {
    on_device(kind, load_and_warm(backend, kind, config, args, model))
}

/// [`load_checkpoint`] before the device's own refusals are worded.
fn load_and_warm(
    backend: &Arc<dyn shiso_core::Backend>,
    kind: DeviceKind,
    config: &shiso_core::HfConfig,
    args: &ServeOptions,
    model: &std::path::Path,
) -> Result<model_factory::Loaded, BootError> {
    // A table nothing reads is an operator who believes a model is using it.
    if let Some(ngram) = &args.ngram
        && !model_factory::takes_ngram(config, model)
    {
        return Err(refuse!(
            "--ngram {} was given, but the checkpoint at {} has no n-gram table file to read",
            ngram.display(),
            model.display()
        ));
    }
    let _tag = shiso_core::ledger::scope(shiso_core::MemTag::WeightsOther);
    let started = std::time::Instant::now();
    let mut loaded = model_factory::load_model(backend, model, config, args)
        .with_context(|| format!("loading the checkpoint at {}", model.display()))?;
    tracing::info!(
        seconds = started.elapsed().as_secs_f64(),
        "the checkpoint is loaded"
    );
    // Loaders import weights and launch nothing, so only a pass over the
    // model finds a kernel the CPU backend has not ported. Metal and CUDA
    // cover their kernel sets at build time and boot without it.
    if kind == DeviceKind::Cpu {
        warm_up_model(loaded.model.as_mut())?;
    }
    Ok(loaded)
}

/// The KV cache's size, one info line at boot: the pool in tokens and bytes,
/// and how many full-context requests it holds at once.
///
/// Nothing for a model with no paged cache.
#[expect(
    clippy::cast_precision_loss,
    reason = "sizes and ratios printed for a human to read to two decimal places"
)]
fn log_kv_capacity(
    model: &dyn shiso_engine::ckpt::Checkpointed,
    args: &ServeOptions,
    checkpoint_tier: bool,
) {
    let Some(cache) = model.kv_cache() else {
        return;
    };
    let stats = cache.stats();
    let geometry = cache.geometry();
    let tokens = u64::from(stats.pool_pages) * u64::from(geometry.page_tokens);
    let pool_bytes = u64::from(stats.pool_pages).saturating_mul(geometry.page_bytes);
    let ckpt_bytes = u64::from(stats.ckpt_capacity).saturating_mul(geometry.ckpt_bytes);
    let gib = |bytes: u64| format!("{:.2}", bytes as f64 / f64::from(1u32 << 30));
    let concurrency = tokens as f64 / f64::from(args.ctx.max(1));
    tracing::info!(
        tokens,
        gib = %gib(pool_bytes),
        kib_per_token = format_args!(
            "{:.1}",
            geometry.page_bytes as f64 / f64::from(geometry.page_tokens.max(1)) / 1024.0
        ),
        ctx = args.ctx,
        max_num_seqs = args.max_num_seqs,
        max_concurrency = format_args!("{concurrency:.2}x"),
        checkpoint_slots = stats.ckpt_capacity,
        checkpoint_gib = %gib(ckpt_bytes),
        checkpoint_tier,
        "KV cache"
    );
}

/// Records what the device says now in the backend's memory ledger.
fn mark_memory(backend: &dyn shiso_core::Backend, label: &'static str) {
    if let Some(ledger) = backend.ledger() {
        ledger.mark(label, backend.memory_info());
    }
}

/// Marks the end of the load and logs the memory ledger, one line per
/// consumer, returning the handle `/metrics` reads it through.
fn report_memory(backend: &Arc<dyn shiso_core::Backend>) -> Option<state::MemorySource> {
    mark_memory(backend.as_ref(), "ready");
    let memory = state::MemorySource::new(Arc::clone(backend))?;
    if let Some(report) = memory.report() {
        report.log();
    }
    Some(memory)
}

/// Opens the vision tower, when the operator named one.
///
/// `Ok(None)` is a text-only server: no `--vision`, so no file is read and no
/// device memory is taken. Every other outcome is decided here, before anything
/// is serving - a tower that will not load and a tower that does not pair with
/// this checkpoint are both configuration mistakes, and the request that would
/// otherwise discover them is one whose answer would be fluent and wrong.
fn open_vision_tower(
    backend: &Arc<dyn shiso_core::Backend>,
    args: &ServeOptions,
    model: &mut dyn shiso_engine::ckpt::Checkpointed,
    open: model_factory::TowerOpener,
) -> Result<Option<vision::VisionTower>, BootError> {
    let Some(path) = args.vision.as_ref() else {
        return Ok(None);
    };
    let _tag = shiso_core::ledger::scope(shiso_core::MemTag::VisionWeights);
    // Which container the tower lives in, and how its dimensions read back out,
    // is the family's answer and not this function's: the opener came out of
    // the same arm of the factory that built the model.
    let tower = open(backend, path).map_err(|source| vision::TowerError::Load {
        path: path.display().to_string(),
        source,
    })?;
    let tower = vision::VisionTower::from_tower(tower);
    let hidden = shiso_core::Model::info(model).hidden;
    tower.check_against(hidden)?;
    if shiso_core::Model::media_mut(model).is_none() {
        return Err(refuse!(
            "--vision names a tower but this checkpoint has no media path to splice \
             its rows into; serve it without the flag or serve a checkpoint that has one"
        ));
    }
    tracing::info!(
        path = %path.display(),
        out_hidden = tower.out_hidden(),
        merge = tower.spatial_merge_size(),
        marker = tower.placement().image_marker,
        device_bytes = tower.device_bytes(),
        "the vision tower is resident"
    );
    Ok(Some(tower))
}

/// The output parsers the flags and the family's defaults settle on.
fn output_schemes(
    args: &ServeOptions,
    defaults: model_factory::FamilyDefaults,
) -> (
    shiso_parsers::ReasoningScheme,
    shiso_parsers::ToolCallScheme,
) {
    let reasoning_scheme = args.reasoning_parser.reasoning(defaults.reasoning);
    let tool_call_scheme = args.tool_call_parser.tools(defaults.tools);
    tracing::info!(
        reasoning = ?reasoning_scheme,
        tools = ?tool_call_scheme,
        thinking_default = defaults.thinking_default,
        "output parsers configured"
    );
    (reasoning_scheme, tool_call_scheme)
}

/// The speech decoder's audio side, when the checkpoint is one and its tower
/// opened.
fn speech_decoder(
    args: &ServeOptions,
    speech: Option<&model_factory::SpeechPairing>,
    audio: Option<&Arc<dyn shiso_audio::AudioTower>>,
) -> Option<api::transcribe::SpeechDecoder> {
    speech?;
    if let Some(asr) = args.asr_model.as_deref() {
        // Both may serve, each on its own route: the recognizer keeps the
        // transcription route, the decoder answers audio in chat. Said here,
        // because a transcription naming the decoder is answered as an
        // unknown model.
        tracing::warn!(
            recognizer = %asr.display(),
            "--asr-model answers /v1/audio/transcriptions; the speech decoder serves audio in chat only"
        );
    }
    Some(api::transcribe::SpeechDecoder::new(
        Arc::clone(audio?),
        args.audio_limits(),
        args.audio_decode_policy(),
        args.audio_max_upload_bytes(),
    ))
}

/// Where the audio tower is read from: a speech decoder's paired encoder, or
/// for any other family the `--vision` container.
fn audio_container<'a>(
    speech: Option<&'a model_factory::SpeechPairing>,
    args: &'a ServeOptions,
) -> Option<&'a std::path::Path> {
    speech
        .map(|pairing| pairing.encoder.as_path())
        .or(args.vision.as_deref())
}

/// Opens the audio tower from `container` (the `--vision` container, or a
/// speech decoder's paired encoder), when it carries one.
///
/// # Errors
///
/// A container that claims a tower and will not load it, or a tower that does
/// not pair with this checkpoint: both end boot here, before a request carrying
/// a clip is answered from its words alone.
// `Ok(None)` is audio input off: no `--vision`, a family that does not hear,
// or a container exported without the tower. Each is logged.
pub fn open_audio_tower(
    backend: &Arc<dyn shiso_core::Backend>,
    container: Option<&std::path::Path>,
    model: &mut dyn shiso_engine::ckpt::Checkpointed,
    open: model_factory::AudioTowerOpener,
) -> Result<Option<Arc<dyn shiso_audio::AudioTower>>, BootError> {
    let Some(path) = container else {
        return Ok(None);
    };
    let _tag = shiso_core::ledger::scope(shiso_core::MemTag::VisionWeights);
    let model_factory::AudioTowerFound::Tower(tower) = open(backend, path)
        .with_context(|| format!("opening the audio tower in {}", path.display()))?
    else {
        tracing::info!(
            path = %path.display(),
            "the tower container carries no audio tower; audio input is off"
        );
        return Ok(None);
    };
    let hidden = shiso_core::Model::info(model).hidden;
    let width = u32::try_from(tower.out_hidden()).unwrap_or(u32::MAX);
    if width != hidden {
        return Err(refuse!(
            "the audio tower projects to {width}-wide rows but this checkpoint's residual \
             stream is {hidden} wide; they are not a pair"
        ));
    }
    if shiso_core::Model::media_mut(model).is_none() {
        return Err(refuse!(
            "the tower container carries an audio tower but this checkpoint has no media \
             path to splice its rows into"
        ));
    }
    tracing::info!(
        path = %path.display(),
        out_hidden = width,
        max_seconds = tower.max_seconds(),
        device_bytes = tower.device_bytes(),
        "the audio tower is resident"
    );
    Ok(Some(tower))
}

/// Turns the checkpoint tier on, when the operator named a directory for it.
///
/// Reports rather than fails: a directory that cannot be opened costs every
/// request a prefill it would not otherwise have paid, and nothing else. A
/// server that refused to start over it would trade a slower service for no
/// service.
fn open_checkpoint_tier(
    model: &mut dyn shiso_engine::ckpt::Checkpointed,
    args: &ServeOptions,
) -> Option<state::CheckpointTier> {
    let dir = args.kvstore_dir.as_ref()?;
    let mut options = shiso_engine::ckpt::CkptOptions::new();
    options.budget_mb = args.kvstore_budget_mb;
    options.min_tokens = args.kvstore_min_tokens;
    options.staging_mb = args.kvstore_staging_mb;
    let config = shiso_engine::ckpt::CkptConfig::new(dir.clone()).with_options(options);
    match model.kv_enable(&config) {
        Ok(()) => {
            let budget_bytes = model
                .kv_cache()
                .and_then(|cache| cache.disk_stats())
                .map_or(0, |stats| stats.budget_bytes);
            tracing::info!(
                dir = %dir.display(),
                budget_bytes,
                min_tokens = options.min_tokens,
                staging_mb = options.staging_mb,
                "the checkpoint tier is open"
            );
            Some(state::CheckpointTier {
                dir: dir.clone(),
                budget_bytes,
                min_tokens: options.min_tokens,
            })
        }
        Err(error) => {
            tracing::error!(
                dir = %dir.display(),
                %error,
                "the checkpoint tier could not be opened; this server will prefill \
                 every prompt and /cache will report the tier as off"
            );
            None
        }
    }
}

/// A build that named two GPUs, refused at compile time.
///
/// One GPU per build: `--device` picks between that GPU and the CPU backend,
/// which rides along in every build, but "metal and cuda both on" has no
/// meaning that is not a precedence rule invented here. Saying so with the
/// compiler is better than picking one and logging about it.
#[cfg(all(feature = "metal", feature = "cuda"))]
compile_error!("features `metal` and `cuda` name two devices; build with one");

/// A build with no media decoder at all is not one of the supported decode
/// chains (OS then ffmpeg, OS then Rust then ffmpeg, OS then Rust): on a machine
/// without a hardware decoder it could decode nothing but WAV and GIF.
#[cfg(not(any(feature = "decode-ffmpeg", feature = "decode-native")))]
compile_error!(
    "enable `decode-ffmpeg` or `decode-native`: a server with neither has no media decoder"
);

/// Reports at boot whether the OS can decode video, and which codecs, when video
/// decoding is on. Unavailable is information, not a failure: the Rust and
/// ffmpeg steps may still cover a request.
pub fn log_os_decoder(args: &ServeOptions) {
    if !args.video_allow_decode {
        return;
    }
    match shiso_vision::probe_os_decoder() {
        Ok(probe) => {
            let codecs: Vec<String> = probe.codecs.iter().map(ToString::to_string).collect();
            tracing::info!(decoder = probe.decoder, codecs = %codecs.join(","), "OS video decoder is ready");
        }
        Err(error) => {
            tracing::info!(%error, "no OS video decoder; video falls through to the next step");
        }
    }
}

/// Reports at boot which media decoders this server can reach.
///
/// An operator who named an ffmpeg binary that is not runnable is
/// misconfigured, and should learn that from the startup log rather than from a
/// user's failed request an hour later. A missing binary is a warning, not a
/// failure: the OS and Rust steps may still cover the request.
#[cfg(feature = "decode-ffmpeg")]
pub fn log_media_decoders(args: &ServeOptions) {
    match shiso_vision::probe(args.ffmpeg_policy().as_ref()) {
        shiso_vision::Availability::Ready { version } => {
            tracing::info!(%version, "ffmpeg is ready for the containers nothing else decodes");
        }
        shiso_vision::Availability::Missing { binary, reason } => {
            tracing::warn!(
                ?binary,
                %reason,
                "--ffmpeg-path is not usable: audio other than WAV and video the OS and \
                 native decoders do not handle will be refused"
            );
        }
        shiso_vision::Availability::Disabled => {
            tracing::info!("no --ffmpeg-path: ffmpeg will not be used");
        }
    }
}

/// Reports at boot which media decoders this server can reach.
#[cfg(not(feature = "decode-ffmpeg"))]
pub fn log_media_decoders(_args: &ServeOptions) {
    tracing::info!("this build decodes media without ffmpeg");
}

/// How the server writes `tojson` in every chat template it renders.
///
/// Spaced, for every family: each template this server renders was written for
/// the Python engine, whose `tojson` separates with `", "` and `": "` and leaves
/// `<`, `>`, `&` and `'` alone. The template engine's built-in escapes those four
/// as `\u003c`-style sequences and packs the separators, so a tool schema that
/// said `<content> & metadata` reached the model in a spelling it was never
/// trained on - and so did every non-string argument replayed from history.
///
/// One constant, read by the boot path and by the parity tests, so the tests
/// render exactly what production sends: a test that picked its own style would
/// pass while the server rendered something else.
pub const SERVER_TOOL_JSON_STYLE: tokenizer::jinja_helpers::ToolJsonStyle =
    tokenizer::jinja_helpers::ToolJsonStyle::Spaced;

/// Builds the prompt renderer, reporting rather than failing when the checkpoint
/// ships no chat template.
///
/// A server with no template still serves everything that does not generate,
/// and the generation routes answer 503 naming what is missing. The alternative
/// (inventing a prompt format) produces fluent answers to a prompt the model was
/// never trained on, which is the one failure nobody can see in the output.
fn build_renderer(
    args: &ServeOptions,
    config: &shiso_core::HfConfig,
    vocabulary: Arc<tokenizer::Vocabulary>,
    placement: shiso_vision::MediaPlacement,
    spec: Option<&shiso_vision::PreprocessSpec>,
    audio: Option<Arc<dyn shiso_audio::AudioTower>>,
    replay: Option<Arc<tokenizer::turn_replay::TurnReplay>>,
) -> Option<tokenizer::render_prompt::PromptRenderer> {
    let template = load_chat_template(args)?;
    let renderer = match tokenizer::render_prompt::PromptRenderer::new(
        &template,
        SERVER_TOOL_JSON_STYLE,
        vocabulary,
    ) {
        Ok(renderer) => renderer,
        Err(error) => {
            tracing::error!(%error, "the chat template does not compile; no prompt can be rendered");
            return None;
        }
    };
    let renderer = renderer
        .with_remote_media(args.vision_allow_remote_images)
        .with_video(args.video_decode_policy(), args.video_fps)
        .with_turn_replay(replay);
    // The clip's frontend and token rule are the tower's, so a renderer that
    // sizes a clip's pad run needs the tower itself; without one an audio part
    // is refused.
    let renderer = match audio {
        Some(tower) => renderer.with_audio_tower(
            tower,
            placement,
            args.audio_limits(),
            args.audio_decode_policy(),
        ),
        None => renderer,
    };
    // The tower geometry is what turns one media marker into the right number of
    // pad tokens, so a renderer without it must refuse media rather than send a
    // prompt whose pad run disagrees with the embedding rows. An open tower is
    // the authority; without one the checkpoint's own config is, so that a
    // text-only server still renders the prompt its template writes.
    if let Some(spec) = spec {
        return Some(renderer.with_tower(spec, placement, args.image_limits()));
    }
    match config.vision_config() {
        Ok(Some(vision)) => Some(renderer.with_vision(&vision, placement, args.image_limits())),
        Ok(None) => Some(renderer),
        Err(error) => {
            tracing::warn!(
                %error,
                "the vision block of the config did not parse; this server will \
                 refuse media rather than guess its geometry"
            );
            Some(renderer)
        }
    }
}

/// The sampling preset from the checkpoint's generation config.
///
/// `Ok(None)` when there is no file to read, which keeps neutral sampling and
/// says so in the log: plenty of checkpoints ship none. A file that is there
/// and does not parse is an error, because serving on with neutral sampling
/// would silently be a different model from the one the operator pointed at.
fn load_sampling_preset(
    args: &ServeOptions,
) -> Result<Option<shiso_core::SamplingParams>, BootError> {
    let path = args.generation_config_path();
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let preset = api::pipeline::preset_from_generation_config(&text)
                .with_context(|| format!("parsing the generation config at {}", path.display()))?;
            tracing::info!(
                path = %path.display(),
                temperature = preset.temperature,
                top_k = preset.top_k.map(std::num::NonZeroU32::get),
                top_p = preset.top_p,
                min_p = preset.min_p,
                "sampling preset from the generation config"
            );
            Ok(Some(preset))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::info!(
                path = %path.display(),
                "no generation config; a caller who names no sampling knob gets neutral sampling"
            );
            Ok(None)
        }
        Err(error) => Err(error)
            .with_context(|| format!("reading the generation config at {}", path.display())),
    }
}

/// The chat template text, from the file the operator named or from the two
/// places a checkpoint conventionally keeps one.
fn load_chat_template(args: &ServeOptions) -> Option<String> {
    let named = args.chat_template_path();
    match std::fs::read_to_string(&named) {
        Ok(template) => {
            tracing::info!(path = %named.display(), "chat template loaded");
            return Some(template);
        }
        Err(error) => tracing::debug!(path = %named.display(), %error, "no chat template file"),
    }

    let config = args.tokenizer_config_path();
    let template = std::fs::read_to_string(&config)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| {
            value
                .get("chat_template")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
        });
    if let Some(template) = template {
        tracing::info!(
            path = %config.display(),
            "chat template loaded from the tokenizer config"
        );
        return Some(template);
    }
    if tokenizer::tekken::is_tekken_path(&args.tokenizer_path()) {
        tracing::info!("using built-in Tekken v15 chat template");
        return Some(tokenizer::tekken::TEKKEN_V15_CHAT_TEMPLATE.to_owned());
    }
    tracing::warn!(
        looked_in = %named.display(),
        and = %config.display(),
        "no chat template was found; the generation routes will refuse rather \
         than invent a prompt format"
    );
    None
}

/// Loads the vocabulary, reporting rather than failing when it is absent.
///
/// `opening_token: false` drops the opening token the tokenizer config names:
/// a speech decoder was trained on prompts that open straight on the turn
/// marker, and its tokenizer config names one all the same.
fn load_vocabulary(args: &ServeOptions, opening_token: bool) -> Option<Arc<tokenizer::Vocabulary>> {
    let path = args.tokenizer_path();
    match tokenizer::Vocabulary::from_file(&path) {
        Ok(vocabulary) if opening_token => Some(Arc::new(vocabulary)),
        Ok(vocabulary) => Some(Arc::new(vocabulary.with_bos(None))),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                %error,
                "no vocabulary was loaded; generated tokens will be reported as ids only"
            );
            None
        }
    }
}
