//! The typed image cores: [`generate`], [`generate_stream`], [`edit`] and
//! [`edit_stream`] answer a `shiso_ir::image` request from the generator an
//! [`AppState`] serves.
//!
//! A generation and an edit are one pipeline that differs in the references an
//! edit carries, so each pair shares its implementation: [`edit`] is
//! [`generate`] with references, and the same for the streamed pair.
//!
//! # One request, two readings
//!
//! The blocking cores wait for each finished picture and return them all; the
//! streaming ones hand each [`Step`] to a sink as it happens. Both build the
//! same [`ImageGenerationJob`]s, so the bytes of a streamed picture and of a
//! blocking one are the same for the same request.
//!
//! # Why a sink and not a `Stream`
//!
//! A returned `Stream` would have to be driven by a task the core spawns, which
//! ties an embedder to a tokio context and leaves the caller no way to know
//! whether it has been admitted before it commits to anything. A sink runs in
//! the caller's own task: the core returns its refusal as an `Err` while the
//! sink has been called zero times (so a caller that has sent nothing yet can
//! still answer it as a status code), and the caller decides how the steps
//! travel - a channel, a vector, a callback.
//!
//! # What the wire values become
//!
//! The size grammar lives in [`size`]: `WxH` is rounded to the generator's
//! 16-grid and clamped to its bounds, the named aspect ratios become the
//! table's concrete pixels, and a named resolution (`2K`) becomes its square.
//! A size of `auto` is an omitted size.

use shiso_core::ids::Seed;
use shiso_ir::image::{
    Background, Cutout, Edit, Generate, Image, Images, ProducedBackground, Step, Usage,
};
use shiso_vision::generator::{
    GeneratedImage, ImageGenerationJob, ImageOutputFormat, ImageStepEvent, InputReferenceImage,
};
use tokio::sync::mpsc;

use super::{ImageService, UNLOADED_LIMITS, size};
use crate::error::AppError;
use crate::state::AppState;

/// The most pictures one request may ask for.
pub const MAX_IMAGES_PER_REQUEST: usize = 10;

/// The most denoising steps one picture may ask for. The generator runs one
/// job at a time, so an unbounded count would let a single request hold the
/// queue for as long as it liked.
pub const MAX_STEPS_PER_IMAGE: u32 = 100;

/// Which path a request takes, by the model it names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageRoute {
    /// The image model: a generation, or an edit with references.
    Generate,
    /// The background remover's cut-out of the one picture sent.
    Cutout,
}

/// The path a request naming `model` takes: the cut-out when the loaded
/// service serves its remover by exactly that name, the image model for
/// every other name or none - a client that names the model it believes is
/// behind this server is answered by whichever generator is loaded, as it
/// always was. A service that serves the remover alone answers every name
/// with it, by the same rule.
#[must_use]
pub fn route(state: &AppState, model: Option<&str>) -> ImageRoute {
    let Some(service) = state.image.as_ref() else {
        return ImageRoute::Generate;
    };
    match (service.cutout_model_id(), model) {
        (Some(_), _) if !service.generates() => ImageRoute::Cutout,
        (Some(served), Some(named)) if served == named => ImageRoute::Cutout,
        _ => ImageRoute::Generate,
    }
}

/// The refusals a cut-out makes on its shape alone: exactly one picture
/// (named by `picture_field`, the wire's own spelling), `n` of one, `png`
/// output, a background that may be transparent, and a picture whose header
/// reads and whose size is under the remover's cap.
///
/// # Errors
///
/// [`AppError::BadRequest`] naming the field at fault.
pub fn validate_cutout(request: &Cutout, picture_field: &'static str) -> Result<(), AppError> {
    let bad = |message: String, field: &str| {
        AppError::bad_request(message, Some(field), "invalid_request")
    };
    let [picture] = request.pictures.as_slice() else {
        return Err(bad(
            format!(
                "the background remover cuts out exactly one picture; {} were sent in '{picture_field}'",
                request.pictures.len()
            ),
            picture_field,
        ));
    };
    if let Some(n) = request.n
        && n != 1
    {
        return Err(bad(
            format!("n must be 1 for the background remover, got {n}"),
            "n",
        ));
    }
    if let Some(format) = request.output_format.as_deref()
        && !format.eq_ignore_ascii_case("png")
    {
        return Err(bad(
            format!(
                "the background remover answers png only: '{format}' has no alpha channel to cut \
                 out with"
            ),
            "output_format",
        ));
    }
    if request.background == Background::Opaque {
        return Err(bad(
            "background: opaque asks the background remover for the background it removes; \
             use 'transparent' or 'auto'"
                .to_owned(),
            "background",
        ));
    }
    shiso_models::matted::cutout_dimensions(picture)
        .map_err(|error| bad(format!("'{picture_field}': {error}"), picture_field))?;
    Ok(())
}

/// Judges a cut-out exactly as [`cutout_stream`] would before it queues
/// anything, without running it: for a caller that must know a streamed
/// request will be accepted before it commits to anything.
///
/// # Errors
///
/// The refusals of [`validate_cutout`], [`AppError::NoImageModel`] when no
/// image service is loaded, and a 500 when the loaded one serves no remover
/// by name (check [`route`] first).
pub fn preflight_cutout(
    state: &AppState,
    request: &Cutout,
    picture_field: &'static str,
) -> Result<(), AppError> {
    cutout_service(state, request, picture_field).map(|_| ())
}

/// [`validate_cutout`], then the service that will run it.
fn cutout_service<'a>(
    state: &'a AppState,
    request: &Cutout,
    picture_field: &'static str,
) -> Result<&'a ImageService, AppError> {
    validate_cutout(request, picture_field)?;
    state.image()
}

/// The request's one picture, once [`validate_cutout`] has passed it.
fn the_picture(request: Cutout) -> Vec<u8> {
    request.pictures.into_iter().next().unwrap_or_default()
}

/// The remover's cut-out of the request's one picture: a PNG at the
/// picture's own size, with no tokens to account.
///
/// # Errors
///
/// The refusals of [`preflight_cutout`], [`AppError::Overloaded`] when the
/// queue is full, and the remover's own failures.
pub async fn cutout(
    state: &AppState,
    request: Cutout,
    picture_field: &'static str,
) -> Result<Images, AppError> {
    let service = cutout_service(state, &request, picture_field)?;
    let made = service.cutout(the_picture(request)).await?;
    let image = image_of(&made);
    Ok(Images {
        created: crate::ids::unix_timestamp(),
        background: image.background,
        images: vec![image],
        usage: Usage::default(),
        output_format: "png".to_owned(),
        quality: None,
    })
}

/// [`cutout`], read as [`Step`]s: [`Step::Admitted`] once the job holds a
/// queue slot, then one [`Step::Completed`]. A cut-out has no previews.
///
/// # Errors
///
/// The errors of [`cutout`].
pub async fn cutout_stream(
    state: &AppState,
    request: Cutout,
    picture_field: &'static str,
    mut sink: impl FnMut(Step) -> bool + Send,
) -> Result<(), AppError> {
    let service = cutout_service(state, &request, picture_field)?;
    let created = crate::ids::unix_timestamp();
    // Admission first, as a generation's: a full queue is still a status
    // code while nothing has gone out.
    let running = service.admit_cutout(the_picture(request))?;
    if !sink(Step::Admitted) {
        return Ok(());
    }
    let made = running.await?;
    sink(Step::Completed {
        created,
        image: image_of(&made),
        usage: Usage::default(),
        output_format: "png".to_owned(),
        quality: None,
    });
    Ok(())
}

/// The refusals the IR alone can make: a picture count outside `1..=10`, a
/// step count outside `1..=100`, a compression level outside `1..=100`. Zero
/// is refused rather than clamped: a quality of zero has no encoding to mean
/// it, and silently encoding at quality 1 would answer a request nobody made.
///
/// The size grammar and the output format are judged against the loaded
/// model, so they are checked when the request is run; a blank prompt is
/// refused by the job's own validation. [`generate`] and the other cores call
/// this first, the floor every surface already exceeds.
///
/// # Errors
///
/// [`AppError::BadRequest`] naming the field at fault.
pub fn validate(request: &Generate) -> Result<(), AppError> {
    if let Some(n) = request.n
        && (n == 0 || n > MAX_IMAGES_PER_REQUEST)
    {
        return Err(AppError::bad_request(
            format!("n must be between 1 and {MAX_IMAGES_PER_REQUEST}"),
            Some("n"),
            "invalid_request",
        ));
    }
    if let Some(steps) = request.steps
        && (steps == 0 || steps > MAX_STEPS_PER_IMAGE)
    {
        return Err(AppError::bad_request(
            format!("steps must be between 1 and {MAX_STEPS_PER_IMAGE}"),
            Some("steps"),
            "invalid_request",
        ));
    }
    // Only png carries alpha. The format's spelling is judged later against
    // the generator's own parser; this needs only to know it is not png.
    if request.background == Background::Transparent
        && request
            .output_format
            .as_deref()
            .is_some_and(|format| !format.eq_ignore_ascii_case("png"))
    {
        return Err(AppError::bad_request(
            "background: transparent needs output_format png: jpeg has no alpha channel",
            Some("background"),
            "invalid_request",
        ));
    }
    if let Some(compression) = request.output_compression
        && !(1..=100).contains(&compression)
    {
        return Err(AppError::bad_request(
            "output_compression must be between 1 and 100",
            Some("output_compression"),
            "invalid_request",
        ));
    }
    Ok(())
}

/// The refusals an edit makes on its shape alone, before anything else about
/// the request is judged: no reference at all, and `n` other than 1.
///
/// Public so the server's handler can run it where these refusals have always
/// come, ahead of the wire's own checks; [`validate_edit`] runs the same
/// function, so the messages have one copy.
///
/// # Errors
///
/// [`AppError::BadRequest`] naming the field at fault.
pub fn validate_edit_shape(references: &[Vec<u8>], n: Option<usize>) -> Result<(), AppError> {
    if references.is_empty() {
        return Err(AppError::bad_request(
            "an image edit needs at least one reference image in 'image'; \
             text-to-image is /v1/images/generations",
            Some("image"),
            "invalid_request",
        ));
    }
    if let Some(n) = n
        && n != 1
    {
        return Err(AppError::bad_request(
            format!("n must be 1 for an edit, got {n}"),
            Some("n"),
            "invalid_request",
        ));
    }
    Ok(())
}

/// [`validate`] for an edit: [`validate_edit_shape`], then everything a
/// generation is held to.
///
/// # Errors
///
/// [`AppError::BadRequest`] naming the field at fault.
pub fn validate_edit(request: &Edit) -> Result<(), AppError> {
    validate_edit_shape(&request.references, request.generate.n)?;
    validate(&request.generate)
}

/// Judges a request exactly as [`generate_stream`] and [`edit_stream`] would
/// before they queue anything, without running it: the IR floor, the size and
/// output format, the missing-model refusal, and what the loaded model says of
/// the references (pass an edit's, an empty slice for a generation).
///
/// For a caller that must know a streamed request will be accepted before it
/// commits to anything, as the server does before it spawns the stream's task.
/// The blocking cores need no such step: they return their refusal directly.
/// The checks are the cores' own, so the answer cannot drift; the cost is that
/// an edit's references are checked twice, which is a copy of their bytes and,
/// when the request names no size, one decode of the first.
///
/// # Errors
///
/// The refusals of [`generate_stream`] that precede the first queue slot.
pub fn preflight(
    state: &AppState,
    request: &Generate,
    references: &[Vec<u8>],
) -> Result<(), AppError> {
    validate(request)?;
    prepare(state, request, references_of(references.to_vec()))?;
    Ok(())
}

/// The one sequence every core runs after [`validate`]: the plan (size and
/// format judged against the loaded model's limits, or the published ones when
/// none is loaded, so a malformed request stays a 400 ahead of the 503), the
/// service, then the references against the model.
fn prepare<'a>(
    state: &'a AppState,
    request: &Generate,
    references: Vec<InputReferenceImage>,
) -> Result<(Plan, &'a ImageService), AppError> {
    let plan = Plan::from_request(request, state.image.as_ref())?;
    let service = state.image()?;
    // A service serving the background remover alone has no model to
    // generate with: the same 503 as no image service at all.
    if !service.generates() {
        return Err(AppError::NoImageModel);
    }
    if plan.background == Background::Transparent && !service.has_matte() {
        return Err(super::refuse(
            shiso_vision::generator::ImageGenError::NoBackgroundRemover,
        ));
    }
    let plan = plan.with_references(references, service)?;
    Ok((plan, service))
}

/// Makes the pictures of a text-to-image request, in turn.
///
/// In turn, not at once: the service runs one generation at a time anyway, and
/// a caller that asked for three gets them in request order.
///
/// All-or-nothing: an overload partway through an `n > 1` request fails the
/// whole request and returns no picture. A result carrying fewer than the `n`
/// pictures the caller asked for would be a silent contract violation - the
/// caller could not tell a partial success from a truncated list - so the
/// refusal is the whole answer and a retry redoes the lot.
///
/// # Errors
///
/// [`AppError::BadRequest`] for a request [`validate`] or the loaded model
/// refuses (a malformed size, an unknown output format, a job the generator
/// would reject); [`AppError::NoImageModel`] when no generator is loaded;
/// [`AppError::Overloaded`] when the queue is full; [`AppError::Internal`]
/// when the worker is gone or the generator failed on the device.
pub async fn generate(state: &AppState, request: Generate) -> Result<Images, AppError> {
    validate(&request)?;
    run(state, request, Vec::new()).await
}

/// Makes a text-to-image request's pictures, handing each [`Step`] to `sink`
/// as it happens.
///
/// `sink` returns `false` when nobody is reading any more: the core stops
/// asking for further pictures, and returns `Ok`. A reader that stops does not
/// stop the picture already running; the service finishes it.
///
/// A refusal that arrives before the first call to `sink` is the request's
/// refusal; one that arrives after is a failure of a stream already begun.
///
/// # Errors
///
/// The errors of [`generate`].
pub async fn generate_stream(
    state: &AppState,
    request: Generate,
    sink: impl FnMut(Step) -> bool + Send,
) -> Result<(), AppError> {
    validate(&request)?;
    run_stream(state, request, Vec::new(), sink).await
}

/// Edits the references into one picture.
///
/// # Errors
///
/// The errors of [`generate`], and [`AppError::BadRequest`] from
/// [`validate_edit`] or when the loaded model takes no references, takes fewer
/// than were given, or cannot read them.
pub async fn edit(state: &AppState, request: Edit) -> Result<Images, AppError> {
    validate_edit(&request)?;
    run(state, request.generate, references_of(request.references)).await
}

/// [`generate_stream`] for an edit.
///
/// # Errors
///
/// The errors of [`edit`].
pub async fn edit_stream(
    state: &AppState,
    request: Edit,
    sink: impl FnMut(Step) -> bool + Send,
) -> Result<(), AppError> {
    validate_edit(&request)?;
    run_stream(
        state,
        request.generate,
        references_of(request.references),
        sink,
    )
    .await
}

fn references_of(bytes: Vec<Vec<u8>>) -> Vec<InputReferenceImage> {
    bytes
        .into_iter()
        .map(|bytes| InputReferenceImage { bytes })
        .collect()
}

/// The blocking answer, once the request is checked.
async fn run(
    state: &AppState,
    request: Generate,
    references: Vec<InputReferenceImage>,
) -> Result<Images, AppError> {
    let (plan, service) = prepare(state, &request, references)?;
    let mut images = Vec::with_capacity(plan.n);
    let mut usage = Usage::default();
    for index in 0..plan.n {
        let generated = service.generate(plan.job(index)).await?;
        add_usage(&mut usage, &generated);
        images.push(image_of(&generated));
    }
    let background = if images
        .iter()
        .any(|image| image.background == ProducedBackground::Transparent)
    {
        ProducedBackground::Transparent
    } else {
        ProducedBackground::Opaque
    };
    Ok(Images {
        created: crate::ids::unix_timestamp(),
        images,
        usage,
        background,
        output_format: plan.format_name().to_owned(),
        quality: plan.quality,
    })
}

/// The streamed answer, once the request is checked.
async fn run_stream(
    state: &AppState,
    request: Generate,
    references: Vec<InputReferenceImage>,
    mut sink: impl FnMut(Step) -> bool + Send,
) -> Result<(), AppError> {
    let (plan, service) = prepare(state, &request, references)?;
    let created = crate::ids::unix_timestamp();
    let mut usage = Usage::default();
    // The wire's `partial_image_index` counts across ALL images of one
    // request: with n>1 the counter keeps incrementing into the second image
    // rather than restarting, which is why it lives outside the loop.
    let mut partial_index = 0u32;
    for index in 0..plan.n {
        let (progress_tx, mut progress_rx) = mpsc::unbounded_channel::<ImageStepEvent>();
        // Admission is decided synchronously - validate and the queue slot -
        // so a refusal is still answerable as a status code while nothing
        // has gone out, and an accepted job can flush the head before the
        // first step runs.
        let mut running = service.admit(plan.job(index), Some(progress_tx))?;
        if !sink(Step::Admitted) {
            return Ok(());
        }
        // The worker drops its progress sender before it sends the reply,
        // so `recv` starts answering `None` while the answer is still
        // pending; a bare `recv` branch would then hand back `None` forever
        // and spin beside the running generation, so the branch is disabled
        // once the channel says it is done.
        let mut progress_open = true;
        let answer = loop {
            tokio::select! {
                step = progress_rx.recv(), if progress_open => {
                    match step {
                        Some(event) => {
                            if !forward_partial(event, &mut partial_index, &mut sink) {
                                return Ok(());
                            }
                        }
                        None => progress_open = false,
                    }
                }
                answer = &mut running => break answer,
            }
        };
        // The worker sends every step event before the reply, so anything
        // still buffered belongs to this image and goes out before its
        // completed step.
        while let Ok(event) = progress_rx.try_recv() {
            if !forward_partial(event, &mut partial_index, &mut sink) {
                return Ok(());
            }
        }
        let generated = answer?;
        add_usage(&mut usage, &generated);
        let completed = Step::Completed {
            created,
            image: image_of(&generated),
            usage,
            output_format: plan.format_name().to_owned(),
            quality: plan.quality,
        };
        if !sink(completed) {
            return Ok(());
        }
    }
    Ok(())
}

/// Hands one step event to the sink as a [`Step::Partial`], when it has a
/// preview to show; `false` when the sink is gone.
///
/// A step that carries no bytes produces nothing: its payload is the partial
/// image, and a tick has nothing to put in it. The last step is skipped too:
/// its partial decode is the finished image byte for byte, so forwarding it
/// would make every client decode the same picture twice for no new
/// information; the completed step carries it once.
fn forward_partial(
    event: ImageStepEvent,
    index: &mut u32,
    sink: &mut impl FnMut(Step) -> bool,
) -> bool {
    if event.step.saturating_add(1) >= event.total_steps {
        return true;
    }
    let Some(bytes) = event.partial_image else {
        return true;
    };
    let step = Step::Partial {
        index: *index,
        bytes,
    };
    *index += 1;
    sink(step)
}

fn add_usage(usage: &mut Usage, image: &GeneratedImage) {
    usage.text_input_tokens = usage.text_input_tokens.saturating_add(image.prompt_tokens);
    usage.image_input_tokens = usage
        .image_input_tokens
        .saturating_add(image.image_input_tokens);
    usage.image_output_tokens = usage
        .image_output_tokens
        .saturating_add(image.completion_tokens);
}

fn image_of(generated: &GeneratedImage) -> Image {
    Image {
        bytes: generated.bytes.clone(),
        media_type: generated.media_type.to_owned(),
        width: generated.width,
        height: generated.height,
        background: if generated.transparent {
            ProducedBackground::Transparent
        } else {
            ProducedBackground::Opaque
        },
    }
}

/// One validated request as the service will run it: the job template and how
/// many of it to make.
#[derive(Debug)]
struct Plan {
    /// Prompt every image of the request carries.
    prompt: String,
    /// Output width, normalized to the grid.
    width: u32,
    /// Output height, normalized to the grid.
    height: u32,
    /// Denoising steps: the named count, or the service default.
    steps: u32,
    /// The seed of the first image: the named one, or entropy so the images
    /// of one request differ from each other.
    seed: u64,
    /// Encoding every image is returned in.
    output_format: ImageOutputFormat,
    /// Compression, when the caller named one.
    output_compression: Option<u32>,
    /// What every picture's background must be.
    background: Background,
    /// The quality the caller named, echoed in the answer.
    quality: Option<shiso_ir::image::Quality>,
    /// How many images to generate, `1..=10`.
    n: usize,
    /// Whether the caller named a size (or an aspect ratio); an edit that
    /// names none takes the size its references imply.
    size_named: bool,
    /// The reference pictures every image of the request is edited from;
    /// empty for text-to-image.
    references: Vec<InputReferenceImage>,
}

impl Plan {
    /// Checks the values the IR alone cannot judge - the size grammar, the
    /// output format - and folds in the service defaults.
    ///
    /// # Errors
    ///
    /// [`AppError::BadRequest`] for a size string that is neither shape, and
    /// for an output format the generator does not encode.
    fn from_request(request: &Generate, service: Option<&ImageService>) -> Result<Self, AppError> {
        // With no model loaded the request is still judged for shape, against
        // the published limits, so a malformed one stays a 400 ahead of the 503.
        let limits = service.map_or(UNLOADED_LIMITS, |s| *s.limits());
        let defaults = service.map_or_else(|| super::ImageDefaults::of(&limits), |s| *s.defaults());
        // `auto` is an omitted size: the caller is asking for the default,
        // which is exactly what an omitted size gets. It is read out here
        // rather than in the grammar because the grammar has no business
        // knowing what the default is.
        let size = request
            .size
            .as_deref()
            .filter(|value| !size::is_auto(value));
        let (width, height) = match (size, request.aspect_ratio.as_deref()) {
            // `size` wins when both are named: it is the more specific of the
            // two, and a client that sends both wants the pixels it spelled.
            (Some(value), _) => {
                size::normalize_size(value, &limits).map_err(|error| size_error(&error, "size"))?
            }
            (None, Some(value)) => size::normalize_size(value, &limits)
                .map_err(|error| size_error(&error, "aspect_ratio"))?,
            (None, None) => (defaults.width, defaults.height),
        };
        // The generator's own format parser is the one authority on what it
        // encodes; its refusal is the request's fault and names the field.
        let output_format = request
            .output_format
            .as_deref()
            .map(str::parse::<ImageOutputFormat>)
            .transpose()
            .map_err(super::refuse)?;
        Ok(Self {
            prompt: request.prompt.clone(),
            width,
            height,
            steps: request.steps.unwrap_or(defaults.steps),
            // A named seed makes the request reproducible and image `i` of it
            // gets `seed + i`; an unnamed one draws a base from the process's
            // one entropy source so the `n` images of one request differ.
            seed: request.seed.unwrap_or_else(crate::ids::entropy_u64),
            output_format: output_format.unwrap_or_default(),
            output_compression: request.output_compression,
            background: request.background,
            quality: request.quality,
            n: request.n.unwrap_or(1),
            size_named: size.is_some() || request.aspect_ratio.is_some(),
            references: Vec::new(),
        })
    }

    /// Attaches the references, after the checks that only the loaded model
    /// can make, all before any queue slot or device work is spent.
    ///
    /// # Errors
    ///
    /// [`AppError::BadRequest`] when the model takes no references, when there
    /// are more than it takes, or when they imply no size.
    fn with_references(
        mut self,
        references: Vec<InputReferenceImage>,
        service: &ImageService,
    ) -> Result<Self, AppError> {
        if references.is_empty() {
            return Ok(self);
        }
        let max = service.max_references();
        if max == 0 {
            return Err(AppError::bad_request(
                format!(
                    "the loaded model '{}' does not take reference images",
                    service.model_id().unwrap_or_default()
                ),
                Some("image"),
                "unsupported_parameter",
            ));
        }
        if references.len() > max {
            return Err(AppError::bad_request(
                format!(
                    "{} reference images were given; the loaded model '{}' accepts at most {max}",
                    references.len(),
                    service.model_id().unwrap_or_default()
                ),
                Some("image"),
                "invalid_request",
            ));
        }
        // The model's own size for these references, not the text-to-image
        // default: a single reference is edited at its own aspect ratio.
        if !self.size_named {
            (self.width, self.height) = service.default_size_for_references(&references)?;
        }
        self.references = references;
        Ok(self)
    }

    /// The wire spelling of the encoding every picture is in.
    const fn format_name(&self) -> &'static str {
        match self.output_format {
            ImageOutputFormat::Png => "png",
            ImageOutputFormat::Jpeg => "jpeg",
        }
    }

    /// The job for image `index` of the request.
    fn job(&self, index: usize) -> ImageGenerationJob {
        let offset = u64::try_from(index).unwrap_or(u64::MAX);
        ImageGenerationJob {
            prompt: self.prompt.clone(),
            width: self.width,
            height: self.height,
            steps: self.steps,
            seed: Seed::new(self.seed.wrapping_add(offset)),
            output_format: self.output_format,
            output_compression: self.output_compression,
            input_references: self.references.clone(),
            background: match self.background {
                Background::Auto => shiso_vision::generator::Background::Auto,
                Background::Opaque => shiso_vision::generator::Background::Opaque,
                Background::Transparent => shiso_vision::generator::Background::Transparent,
            },
        }
    }
}

/// A size refusal, naming the field that carried the value.
fn size_error(error: &size::SizeError, param: &str) -> AppError {
    AppError::bad_request(error.to_string(), Some(param), "invalid_request")
}

#[cfg(test)]
mod tests {
    use shiso_ir::image::Generate;

    use super::{preflight, validate_edit_shape};
    use crate::state::AppState;

    #[test]
    fn an_edit_needs_a_reference_and_one_picture() {
        let refused = |references: &[Vec<u8>], n| {
            validate_edit_shape(references, n)
                .expect_err("refused")
                .to_string()
        };
        assert!(refused(&[], None).contains("at least one reference"));
        assert!(refused(&[vec![1]], Some(2)).contains("n must be 1 for an edit, got 2"));
        assert!(validate_edit_shape(&[vec![1]], None).is_ok());
        assert!(validate_edit_shape(&[vec![1], vec![2]], Some(1)).is_ok());
    }

    fn generate(steps: Option<u32>, size: Option<&str>) -> Generate {
        Generate {
            prompt: "x".to_owned(),
            n: None,
            size: size.map(str::to_owned),
            aspect_ratio: None,
            steps,
            seed: None,
            output_format: None,
            output_compression: None,
            background: shiso_ir::image::Background::Auto,
            quality: None,
        }
    }

    /// With no image model loaded a bad request is still a 400, and a good one
    /// is the missing-model refusal.
    #[test]
    fn preflight_judges_the_request_before_the_missing_model() {
        let state = AppState::without_language_model();
        let steps = preflight(&state, &generate(Some(0), None), &[]).expect_err("refused");
        assert!(
            steps.to_string().contains("steps must be between"),
            "{steps}"
        );
        let size = preflight(&state, &generate(None, Some("wide")), &[]).expect_err("refused");
        assert!(
            matches!(size, crate::error::AppError::BadRequest { .. }),
            "{size:?}"
        );
        let none = preflight(&state, &generate(None, None), &[]).expect_err("no model");
        assert!(
            matches!(none, crate::error::AppError::NoImageModel),
            "{none:?}"
        );
    }

    mod cutouts {
        use std::sync::Arc;

        use shiso_ir::image::{Background, Cutout, ProducedBackground, Step};
        use shiso_vision::generator::{
            GeneratedImage, ImageGenError, ImageGenerationJob, ImageGenerator, ImageLimits,
            ImageStepEvent,
        };

        use super::super::{
            ImageRoute, cutout, cutout_stream, preflight_cutout, route, validate_cutout,
        };
        use crate::error::AppError;
        use crate::image::{CutoutDesc, ImageService, ImageServiceDesc};
        use crate::state::AppState;

        #[derive(Debug)]
        struct NoGenerator;
        impl ImageGenerator for NoGenerator {
            fn model_id(&self) -> &'static str {
                "painter"
            }
            fn limits(&self) -> ImageLimits {
                ImageLimits {
                    size_multiple: 16,
                    min_side: 256,
                    max_side: 2048,
                    default_size: (1024, 1024),
                    default_steps: 4,
                    fixed_steps: None,
                }
            }
            fn generate(
                &self,
                _job: &ImageGenerationJob,
                _progress: Option<&dyn Fn(ImageStepEvent)>,
            ) -> Result<GeneratedImage, ImageGenError> {
                Err(ImageGenError::Backend("not in these tests".to_owned()))
            }
        }

        /// Keeps the top half of the rows.
        #[derive(Debug)]
        struct TopHalf;
        impl shiso_vision::matte::BackgroundRemover for TopHalf {
            fn alpha(&self, rgb: &image::RgbImage) -> Result<Vec<u8>, String> {
                let (w, h) = rgb.dimensions();
                Ok((0..h)
                    .flat_map(|y| (0..w).map(move |_| if y < h / 2 { 255 } else { 0 }))
                    .collect())
            }
        }

        fn state(served: bool) -> AppState {
            let service = ImageService::start(ImageServiceDesc {
                generator: Arc::new(NoGenerator),
                model_id: "painter".to_owned(),
                max_queue: 4,
                profile: None,
                cutout: served.then(|| CutoutDesc {
                    remover: Arc::new(TopHalf),
                    model_id: "remover".to_owned(),
                }),
            })
            .expect("starts");
            AppState::without_language_model().with_image(service)
        }

        fn png(width: u32, height: u32) -> Vec<u8> {
            let mut out = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                width,
                height,
                image::Rgb([9, 99, 199]),
            ))
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode");
            out.into_inner()
        }

        fn request(pictures: Vec<Vec<u8>>) -> Cutout {
            Cutout {
                pictures,
                n: None,
                output_format: None,
                background: Background::Auto,
            }
        }

        fn field_of(error: &AppError) -> Option<String> {
            match error {
                AppError::BadRequest { param, .. } => param.clone(),
                _ => None,
            }
        }

        #[test]
        fn a_cutout_name_with_no_cutout_served_goes_to_the_generator() {
            assert_eq!(route(&state(false), Some("remover")), ImageRoute::Generate);
            assert_eq!(
                route(&AppState::without_language_model(), Some("remover")),
                ImageRoute::Generate
            );
        }

        #[test]
        fn the_cutout_name_routes_to_the_cutout() {
            assert_eq!(route(&state(true), Some("remover")), ImageRoute::Cutout);
        }

        #[test]
        fn any_other_name_routes_to_the_generator() {
            let state = state(true);
            for name in [None, Some("painter"), Some("gpt-image-1"), Some("Remover")] {
                assert_eq!(route(&state, name), ImageRoute::Generate, "{name:?}");
            }
        }

        #[test]
        fn validate_cutout_refuses_each_case_in_the_table() {
            let one = || request(vec![png(8, 8)]);
            validate_cutout(&one(), "input_references").expect("one png picture");
            let none = validate_cutout(&request(Vec::new()), "image").expect_err("none");
            assert_eq!(field_of(&none).as_deref(), Some("image"), "{none:?}");
            let two = validate_cutout(&request(vec![png(8, 8), png(8, 8)]), "input_references")
                .expect_err("two");
            assert_eq!(
                field_of(&two).as_deref(),
                Some("input_references"),
                "{two:?}"
            );
            let n = validate_cutout(
                &Cutout {
                    n: Some(2),
                    ..one()
                },
                "image",
            )
            .expect_err("n");
            assert_eq!(field_of(&n).as_deref(), Some("n"), "{n:?}");
            let jpeg = validate_cutout(
                &Cutout {
                    output_format: Some("jpeg".to_owned()),
                    ..one()
                },
                "image",
            )
            .expect_err("jpeg");
            assert_eq!(
                field_of(&jpeg).as_deref(),
                Some("output_format"),
                "{jpeg:?}"
            );
            assert!(jpeg.to_string().contains("png only"), "{jpeg}");
            validate_cutout(
                &Cutout {
                    output_format: Some("PNG".to_owned()),
                    background: Background::Transparent,
                    n: Some(1),
                    ..one()
                },
                "image",
            )
            .expect("png, transparent, one");
            let opaque = validate_cutout(
                &Cutout {
                    background: Background::Opaque,
                    ..one()
                },
                "image",
            )
            .expect_err("opaque");
            assert_eq!(
                field_of(&opaque).as_deref(),
                Some("background"),
                "{opaque:?}"
            );
            let garbage =
                validate_cutout(&request(vec![b"nope".to_vec()]), "image").expect_err("garbage");
            assert_eq!(field_of(&garbage).as_deref(), Some("image"), "{garbage:?}");
        }

        #[test]
        fn preflight_refuses_a_cutout_on_a_server_without_one() {
            let one = request(vec![png(8, 8)]);
            preflight_cutout(&state(true), &one, "image").expect("served");
            let none = preflight_cutout(&AppState::without_language_model(), &one, "image")
                .expect_err("no image service");
            assert!(matches!(none, AppError::NoImageModel), "{none:?}");
            let bad = preflight_cutout(&state(true), &request(Vec::new()), "image")
                .expect_err("no picture");
            assert!(matches!(bad, AppError::BadRequest { .. }), "{bad:?}");
        }

        #[tokio::test]
        async fn a_cutout_answers_one_png_at_the_input_size_with_zero_usage() {
            let images = cutout(&state(true), request(vec![png(30, 20)]), "image")
                .await
                .expect("cuts out");
            assert_eq!(images.images.len(), 1);
            let picture = &images.images[0];
            assert_eq!((picture.width, picture.height), (30, 20));
            assert_eq!(picture.media_type, "image/png");
            assert_eq!(images.output_format, "png");
            assert_eq!(images.background, ProducedBackground::Transparent);
            assert_eq!(images.usage.total_tokens(), 0);
            assert_eq!(images.quality, None);
        }

        #[tokio::test]
        async fn a_streamed_cutout_is_admitted_then_completed_with_no_partials() {
            let mut steps = Vec::new();
            cutout_stream(&state(true), request(vec![png(16, 16)]), "image", |step| {
                steps.push(step);
                true
            })
            .await
            .expect("streams");
            assert_eq!(steps.len(), 2, "{steps:?}");
            assert!(matches!(steps[0], Step::Admitted), "{:?}", steps[0]);
            let Step::Completed { image, usage, .. } = &steps[1] else {
                panic!("{:?}", steps[1]);
            };
            assert_eq!((image.width, image.height), (16, 16));
            assert_eq!(usage.total_tokens(), 0);
        }

        /// The remover served alone, as a remover-only recipe boots it.
        fn remover_alone() -> AppState {
            let service = ImageService::start_remover(crate::image::RemoverServiceDesc {
                cutout: CutoutDesc {
                    remover: Arc::new(TopHalf),
                    model_id: "remover".to_owned(),
                },
                max_queue: 4,
                profile: None,
            })
            .expect("starts");
            AppState::without_language_model().with_image(service)
        }

        #[test]
        fn a_remover_served_alone_answers_every_name() {
            let state = remover_alone();
            for name in [None, Some("remover"), Some("painter"), Some("gpt-image-1")] {
                assert_eq!(route(&state, name), ImageRoute::Cutout, "{name:?}");
            }
            let service = state.image.as_ref().expect("an image service");
            assert_eq!(service.model_id(), None);
            assert_eq!(service.cutout_model_id(), Some("remover"));
            assert!(!service.generates() && !service.has_matte());
        }

        #[tokio::test]
        async fn a_remover_served_alone_cuts_out_and_refuses_a_generation() {
            let state = remover_alone();
            let images = cutout(&state, request(vec![png(30, 20)]), "image")
                .await
                .expect("cuts out");
            assert_eq!((images.images[0].width, images.images[0].height), (30, 20));
            let generation = shiso_ir::image::Generate {
                prompt: "a cat".to_owned(),
                n: None,
                size: None,
                aspect_ratio: None,
                steps: None,
                seed: None,
                output_format: None,
                output_compression: None,
                background: Background::Auto,
                quality: None,
            };
            let refused = super::super::generate(&state, generation)
                .await
                .expect_err("no image model");
            assert!(matches!(refused, AppError::NoImageModel), "{refused:?}");
        }
    }
}
