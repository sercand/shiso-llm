//! The background post-processing step over a fake generator and a fake
//! remover: which alpha each background answers with, when the remover runs,
//! and that a failure fails the job instead of answering an opaque picture.

use std::sync::{Arc, Mutex};

use image::ImageEncoder as _;
use shiso_core::ids::Seed;
use shiso_vision::generator::{
    Background, GeneratedImage, ImageGenError, ImageGenerationJob, ImageGenerator, ImageLimits,
    ImageOutputFormat, ImageStepEvent,
};
use shiso_vision::matte::BackgroundRemover;

use super::matted::MattedGenerator;

const SIDE: u32 = 4;
const PIXELS: usize = (SIDE * SIDE) as usize;

/// A purple background (the colour the model leaves under its transparent
/// pixels) around an opaque red centre: the left half at alpha 0.
fn cut_out() -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * PIXELS);
    for i in 0..PIXELS {
        if i % 4 < 2 {
            out.extend_from_slice(&[138, 55, 178, 0]);
        } else {
            out.extend_from_slice(&[200, 10, 10, 255]);
        }
    }
    out
}

/// An opaque picture with a few levels of noise below 255.
fn near_opaque() -> Vec<u8> {
    (0..PIXELS)
        .flat_map(|i| [40, 80, 120, 250 + u8::try_from(i % 6).expect("small")])
        .collect()
}

fn png(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .expect("encode");
    out
}

#[derive(Debug)]
struct FakeGen {
    rgba: Vec<u8>,
    asked: Mutex<Vec<ImageOutputFormat>>,
}

impl FakeGen {
    fn new(rgba: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            rgba,
            asked: Mutex::new(Vec::new()),
        })
    }
}

impl ImageGenerator for FakeGen {
    fn model_id(&self) -> &'static str {
        "fake"
    }
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            size_multiple: 1,
            min_side: 1,
            max_side: 64,
            default_size: (SIDE, SIDE),
            default_steps: 1,
            fixed_steps: None,
        }
    }
    fn generate(
        &self,
        job: &ImageGenerationJob,
        _progress: Option<&dyn Fn(ImageStepEvent)>,
    ) -> Result<GeneratedImage, ImageGenError> {
        self.asked.lock().expect("lock").push(job.output_format);
        Ok(GeneratedImage {
            bytes: png(&self.rgba, job.width, job.height),
            media_type: "image/png",
            width: job.width,
            height: job.height,
            prompt_tokens: 3,
            image_input_tokens: 0,
            completion_tokens: 16,
            transparent: false,
        })
    }
}

#[derive(Debug)]
struct FakeRemover {
    fail: bool,
    seen: Mutex<Option<Vec<u8>>>,
}

impl FakeRemover {
    fn new(fail: bool) -> Arc<Self> {
        Arc::new(Self {
            fail,
            seen: Mutex::new(None),
        })
    }
}

/// The fake matte: the top half kept, the bottom half cut away.
fn fake_matte() -> Vec<u8> {
    (0..PIXELS)
        .map(|i| if i < PIXELS / 2 { 255 } else { 0 })
        .collect()
}

impl BackgroundRemover for FakeRemover {
    fn alpha(&self, rgb: &image::RgbImage) -> Result<Vec<u8>, String> {
        *self.seen.lock().expect("lock") = Some(rgb.as_raw().clone());
        if self.fail {
            return Err("the device went away".to_owned());
        }
        Ok(fake_matte())
    }
}

fn job(background: Background, output_format: ImageOutputFormat) -> ImageGenerationJob {
    ImageGenerationJob {
        prompt: "x".to_owned(),
        width: SIDE,
        height: SIDE,
        steps: 1,
        seed: Seed::new(1),
        output_format,
        output_compression: None,
        input_references: Vec::new(),
        background,
    }
}

fn run(
    source: Vec<u8>,
    remover: Option<Arc<FakeRemover>>,
    background: Background,
    format: ImageOutputFormat,
) -> Result<GeneratedImage, ImageGenError> {
    let remover: Option<Arc<dyn BackgroundRemover>> = match remover {
        Some(r) => Some(r),
        None => None,
    };
    let generator = MattedGenerator::new(FakeGen::new(source), remover);
    generator.generate(&job(background, format), None)
}

fn decode(image: &GeneratedImage) -> image::RgbaImage {
    image::load_from_memory(&image.bytes)
        .expect("decodes")
        .to_rgba8()
}

fn alphas(image: &GeneratedImage) -> Vec<u8> {
    decode(image).pixels().map(|p| p[3]).collect()
}

#[test]
fn auto_keeps_a_cut_out() {
    let out = run(cut_out(), None, Background::Auto, ImageOutputFormat::Png).expect("runs");
    let source: Vec<u8> = cut_out().chunks(4).map(|p| p[3]).collect();
    assert_eq!(alphas(&out), source);
    assert!(out.transparent);
    assert_eq!(out.media_type, "image/png");
}

#[test]
fn auto_clamps_near_opaque() {
    let out = run(
        near_opaque(),
        None,
        Background::Auto,
        ImageOutputFormat::Png,
    )
    .expect("runs");
    assert!(alphas(&out).iter().all(|&a| a == 255));
    assert!(!out.transparent);
}

#[test]
fn auto_jpeg_composites() {
    let out = run(cut_out(), None, Background::Auto, ImageOutputFormat::Jpeg).expect("runs");
    assert_eq!(out.media_type, "image/jpeg");
    assert!(!out.transparent);
    // The transparent half is white, not the purple underneath it.
    let pixel = *decode(&out).get_pixel(0, 0);
    assert!(
        pixel[0] > 240 && pixel[1] > 240 && pixel[2] > 240,
        "{pixel:?}"
    );
}

#[test]
fn opaque_composites_over_white() {
    let out = run(cut_out(), None, Background::Opaque, ImageOutputFormat::Png).expect("runs");
    let picture = decode(&out);
    assert!(picture.pixels().all(|p| p[3] == 255));
    assert_eq!(picture.get_pixel(0, 0).0, [255, 255, 255, 255]);
    assert_eq!(picture.get_pixel(3, 0).0, [200, 10, 10, 255]);
    assert!(!out.transparent);
}

#[test]
fn transparent_keeps_native_cut_out() {
    let remover = FakeRemover::new(false);
    let out = run(
        cut_out(),
        Some(Arc::clone(&remover)),
        Background::Transparent,
        ImageOutputFormat::Png,
    )
    .expect("runs");
    assert!(remover.seen.lock().expect("lock").is_none(), "remover ran");
    let source: Vec<u8> = cut_out().chunks(4).map(|p| p[3]).collect();
    assert_eq!(alphas(&out), source);
    assert!(out.transparent);
}

#[test]
fn transparent_mattes_an_opaque_picture() {
    let remover = FakeRemover::new(false);
    let out = run(
        near_opaque(),
        Some(Arc::clone(&remover)),
        Background::Transparent,
        ImageOutputFormat::Png,
    )
    .expect("runs");
    assert_eq!(alphas(&out), fake_matte());
    assert!(out.transparent);
    assert_eq!(out.media_type, "image/png");
    // The remover saw the picture composited over white, not raw colour.
    let seen = remover.seen.lock().expect("lock").clone().expect("ran");
    let expected: Vec<u8> = near_opaque()
        .chunks(4)
        .flat_map(|p| {
            let a = u32::from(p[3]);
            let over = |c: u8| {
                u8::try_from((u32::from(c) * a + 255 * (255 - a) + 127) / 255).expect("byte")
            };
            [over(p[0]), over(p[1]), over(p[2])]
        })
        .collect();
    assert_eq!(seen, expected);
}

#[test]
fn transparent_without_remover_is_refused() {
    let error = run(
        near_opaque(),
        None,
        Background::Transparent,
        ImageOutputFormat::Png,
    )
    .expect_err("refused");
    assert!(
        matches!(error, ImageGenError::NoBackgroundRemover),
        "{error:?}"
    );
    assert!(error.to_string().contains("--image-matte"), "{error}");
}

#[test]
fn remover_failure_fails_the_job() {
    let error = run(
        near_opaque(),
        Some(FakeRemover::new(true)),
        Background::Transparent,
        ImageOutputFormat::Png,
    )
    .expect_err("fails");
    assert!(
        matches!(error, ImageGenError::BackgroundRemoval(_)),
        "{error:?}"
    );
}

#[test]
fn inner_is_always_asked_for_png() {
    let inner = FakeGen::new(cut_out());
    let shared = Arc::clone(&inner);
    let shared: Arc<dyn ImageGenerator> = shared;
    let generator = MattedGenerator::new(shared, None);
    generator
        .generate(&job(Background::Opaque, ImageOutputFormat::Jpeg), None)
        .expect("runs");
    generator
        .generate(&job(Background::Auto, ImageOutputFormat::Jpeg), None)
        .expect("runs");
    assert_eq!(
        *inner.asked.lock().expect("lock"),
        vec![ImageOutputFormat::Png, ImageOutputFormat::Png]
    );
    assert!(!generator.has_remover());
}

/// A remover for any size: keeps the top half of the rows, cuts the rest,
/// and records the picture it was handed.
#[derive(Debug, Default)]
struct HalfRemover {
    seen: Mutex<Option<image::RgbImage>>,
}

impl BackgroundRemover for HalfRemover {
    fn alpha(&self, rgb: &image::RgbImage) -> Result<Vec<u8>, String> {
        *self.seen.lock().expect("lock") = Some(rgb.clone());
        let (w, h) = rgb.dimensions();
        Ok((0..h)
            .flat_map(|y| (0..w).map(move |_| if y < h / 2 { 255 } else { 0 }))
            .collect())
    }
}

fn encoded(format: image::ImageFormat, img: &image::DynamicImage) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, format).expect("encode");
    out.into_inner()
}

#[test]
fn a_cut_out_is_a_png_at_the_input_size_with_the_removers_alpha() {
    let picture = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
        64,
        32,
        image::Rgb([30, 140, 90]),
    ));
    let remover = HalfRemover::default();
    let made = super::matted::cut_out(&remover, &encoded(image::ImageFormat::Jpeg, &picture))
        .expect("cuts out");
    assert_eq!((made.width, made.height), (64, 32));
    assert_eq!(made.media_type, "image/png");
    assert!(made.transparent);
    assert_eq!(
        (
            made.prompt_tokens,
            made.image_input_tokens,
            made.completion_tokens
        ),
        (0, 0, 0)
    );
    let back = image::load_from_memory(&made.bytes)
        .expect("a png")
        .to_rgba8();
    assert_eq!(back.dimensions(), (64, 32));
    assert!(back.rows().take(16).flatten().all(|p| p[3] == 255));
    assert!(back.rows().skip(16).flatten().all(|p| p[3] == 0));
}

#[test]
fn a_transparent_input_is_flattened_over_white_before_the_remover_sees_it() {
    let mut rgba = image::RgbaImage::from_pixel(8, 8, image::Rgba([128, 0, 128, 0]));
    rgba.put_pixel(0, 0, image::Rgba([10, 20, 30, 255]));
    let bytes = encoded(
        image::ImageFormat::Png,
        &image::DynamicImage::ImageRgba8(rgba),
    );
    let remover = HalfRemover::default();
    super::matted::cut_out(&remover, &bytes).expect("cuts out");
    let seen = remover
        .seen
        .lock()
        .expect("lock")
        .clone()
        .expect("the remover ran");
    assert_eq!(seen.get_pixel(0, 0).0, [10, 20, 30]);
    assert_eq!(
        seen.get_pixel(5, 5).0,
        [255, 255, 255],
        "the hidden purple stays hidden"
    );
}

#[test]
fn a_picture_over_the_pixel_cap_is_refused() {
    // A real 8001x8001 PNG of one flat colour is small on the wire and
    // 256 MB decoded: the refusal must come from the header.
    let big = image::DynamicImage::ImageLuma8(image::GrayImage::new(8001, 8001));
    let bytes = encoded(image::ImageFormat::Png, &big);
    let remover = HalfRemover::default();
    let error = super::matted::cut_out(&remover, &bytes).expect_err("refused");
    let ImageGenError::ReferenceImage(message) = &error else {
        panic!("{error:?}");
    };
    assert!(message.contains("8001x8001"), "{message}");
    assert!(message.contains("64000000"), "{message}");
    assert!(
        remover.seen.lock().expect("lock").is_none(),
        "the remover never ran"
    );
    assert_eq!(
        super::matted::cutout_dimensions(&bytes).map_err(|e| e.to_string()),
        Err(error.to_string())
    );
}

#[test]
fn undecodable_bytes_are_a_reference_error() {
    let remover = HalfRemover::default();
    let error = super::matted::cut_out(&remover, b"nope").expect_err("refused");
    assert!(
        matches!(error, ImageGenError::ReferenceImage(_)),
        "{error:?}"
    );
}

#[test]
fn the_cutout_dimensions_are_read_from_the_header() {
    let picture = image::DynamicImage::ImageRgb8(image::RgbImage::new(40, 30));
    let webp = encoded(image::ImageFormat::WebP, &picture);
    assert_eq!(
        super::matted::cutout_dimensions(&webp).expect("read"),
        (40, 30)
    );
}

#[test]
fn an_opted_in_cutout_recovers_straight_colour_on_both_image_paths() {
    #[derive(Debug)]
    struct Segmentation;

    impl BackgroundRemover for Segmentation {
        fn refine_cutout_edges(&self) -> bool {
            true
        }

        fn alpha(&self, rgb: &image::RgbImage) -> Result<Vec<u8>, String> {
            Ok(rgb
                .enumerate_pixels()
                .map(|(x, _, _)| if x < 16 { 0 } else { 255 })
                .collect())
        }
    }

    let source = image::RgbaImage::from_fn(32, 32, |x, _| {
        image::Rgba(match x {
            0..=15 => [0, 0, 240, 255],
            16 => [120, 0, 120, 255],
            _ => [240, 0, 0, 255],
        })
    });
    let bytes = png(source.as_raw(), 32, 32);
    let upload = super::matted::cut_out(&Segmentation, &bytes).expect("cut-out");
    let generator = MattedGenerator::new(
        FakeGen::new(source.into_raw()),
        Some(Arc::new(Segmentation)),
    );
    let mut request = job(Background::Transparent, ImageOutputFormat::Png);
    request.width = 32;
    request.height = 32;
    let generated = generator
        .generate(&request, None)
        .expect("generated cut-out");
    let picture = decode(&upload);
    assert_eq!(picture, decode(&generated));
    assert_eq!(picture.dimensions(), (32, 32));
    assert_eq!(picture.get_pixel(16, 12).0, [240, 0, 0, 128]);
    assert_eq!(picture.get_pixel(31, 12).0, [240, 0, 0, 255]);
}
