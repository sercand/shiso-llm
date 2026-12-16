//! Recover straight RGBA along a segmentation boundary.
//!
//! A segmentation score says which side of the contour a pixel belongs to.
//! The colour in the source is still a mixture C = a F + (1-a) B. Treating
//! C as F blends in B a second time on the destination. Fit the mixture in
//! the input's byte colour space, keeping the mask as a prior. No assumption
//! about a global background colour or about the corners being background.
//!
//! The distance map costs one byte per pixel. Only a band around the contour
//! gets sample searches, each bounded independently of the picture size.

type Color = [f32; 3];

fn sub(a: Color, b: Color) -> Color {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: Color, b: Color) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn mix(a: Color, b: Color, t: f32) -> Color {
    std::array::from_fn(|k| a[k] + t * (b[k] - a[k]))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "straight colours can overshoot the gamut, so saturate to a byte after rounding"
)]
fn rgba(color: Color, alpha: f32) -> [u8; 4] {
    let [r, g, b] = color.map(|v| v.round() as u8);
    [r, g, b, (255. * alpha).round() as u8]
}

// The first three pixels on either side include ordinary antialiasing.
// Ragged artwork can have small gaps farther inside the predicted contour.
// In that wider band require evidence of a flat fill before changing anything.
const EDGE: u8 = 3;
const FILL: u8 = 14;

/// Capped city-block distance to the opposite label. Both pixels at a
/// transition have depth one. The frame itself is never a transition.
fn depths(mask: &[u8], width: usize) -> Vec<u8> {
    let mut d = vec![FILL + 1; mask.len()];
    let step = |i: usize, j: usize, depth: u8| {
        if (mask[i] >= 128) == (mask[j] >= 128) {
            depth + 1
        } else {
            1
        }
    };
    for i in 0..mask.len() {
        if i % width != 0 {
            d[i] = d[i].min(step(i, i - 1, d[i - 1]));
        }
        if i >= width {
            d[i] = d[i].min(step(i, i - width, d[i - width]));
        }
    }
    for i in (0..mask.len()).rev() {
        if i % width + 1 < width {
            d[i] = d[i].min(step(i, i + 1, d[i + 1]));
        }
        if i + width < mask.len() {
            d[i] = d[i].min(step(i, i + width, d[i + width]));
        }
    }
    d
}

#[derive(Clone, Copy, Default)]
struct Sample {
    color: Color,
    distance: f32,
    // RMS colour difference to the four neighbours.
    noise: f32,
}

const DIRECTIONS: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];
const PER_RAY: usize = 3;

#[derive(Default)]
struct Samples {
    items: [Sample; DIRECTIONS.len() * PER_RAY],
    len: usize,
}

impl Samples {
    fn push(&mut self, sample: Sample) {
        self.items[self.len] = sample;
        self.len += 1;
    }

    fn all(&self) -> &[Sample] {
        &self.items[..self.len]
    }

    // A uniform patch with support from at least a third
    // of the samples. Allow a few levels of quantisation in the votes.
    fn fill(&self) -> Option<Sample> {
        let required = self.len.div_ceil(3).max(2);
        self.all().iter().copied().find(|p| {
            p.noise == 0.
                && self
                    .all()
                    .iter()
                    .filter(|s| {
                        let d = sub(s.color, p.color);
                        dot(d, d) < 9.
                    })
                    .count()
                    >= required
        })
    }
}

struct Frame<'a> {
    rgb: &'a [u8],
    mask: &'a [u8],
    depth: Vec<u8>,
    width: usize,
    height: usize,
}

impl Frame<'_> {
    fn color(&self, i: usize) -> Color {
        let rgb = &self.rgb[3 * i..];
        [rgb[0], rgb[1], rgb[2]].map(f32::from)
    }

    fn variation(&self, x: usize, y: usize, color: Color) -> f32 {
        let i = y * self.width + x;
        let neighbours = [
            i - x.min(1),
            i + (self.width - x - 1).min(1),
            i - y.min(1) * self.width,
            i + (self.height - y - 1).min(1) * self.width,
        ];
        neighbours
            .into_iter()
            .map(|j| {
                let d = sub(color, self.color(j));
                dot(d, d)
            })
            .sum::<f32>()
            * 0.25
    }

    // Look past the transition on each ray. Multiple samples let a stripe
    // explain an edge even if the nearest background is a different stripe.
    // At a cropped contour the only clean background can be along the frame.
    fn samples(&self, x: usize, y: usize) -> (Samples, Samples) {
        let mut fg = Samples::default();
        let mut bg = Samples::default();
        let border = x.min(y).min(self.width - 1 - x).min(self.height - 1 - y) < 16;
        for (dx, dy) in DIRECTIONS {
            let mut count = 0;
            for radius in [2_i16, 5, 9, 16, 32, 64, 128] {
                if radius > 16 && !border {
                    break;
                }
                let sample_x = x
                    .saturating_add_signed(dx * isize::from(radius))
                    .min(self.width - 1);
                let sample_y = y
                    .saturating_add_signed(dy * isize::from(radius))
                    .min(self.height - 1);
                let index = sample_y * self.width + sample_x;
                let side = match self.mask[index] {
                    245.. if self.depth[index] > EDGE => &mut fg,
                    ..=10 if self.depth[index] >= EDGE => &mut bg,
                    _ => continue,
                };
                let color = self.color(index);
                side.push(Sample {
                    color,
                    distance: f32::from(radius)
                        * if dx * dy == 0 {
                            1.
                        } else {
                            std::f32::consts::SQRT_2
                        },
                    noise: self.variation(sample_x, sample_y, color).sqrt(),
                });
                count += 1;
                if count == PER_RAY {
                    break;
                }
            }
        }
        (fg, bg)
    }

    fn refine(&self, i: usize) -> Option<[u8; 4]> {
        let inside = self.depth[i] > EDGE;
        let (x, y) = (i % self.width, i / self.width);
        let c = self.color(i);
        if inside && self.variation(x, y, c) == 0. {
            return None;
        }
        let (fg, bg) = self.samples(x, y);
        let fill = fg.fill();
        // A second solid colour inside the contour signals an internal
        // boundary (e.g. a beak against a face). It can be collinear
        // with the background even though both regions are opaque.
        if inside {
            let base = fill?.color;
            if fg.all().iter().any(|s| {
                let delta = sub(s.color, base);
                s.noise < 3. && dot(delta, delta) > 225.
            }) {
                return None;
            }
        }
        let prior = f32::from(self.mask[i]) / 255.;
        if let Some(f) = fill
            && let Some(pixel) = textured(c, prior, f.color, bg.all())
        {
            return Some(pixel);
        }
        let candidates = if inside {
            std::slice::from_ref(fill.as_ref()?)
        } else {
            fg.all()
        };
        fit(c, prior, candidates, bg.all(), inside, fill.is_some())
    }
}

// Project C-B onto F-B for each local pair. A small residual alone is
// ambiguous near low contrast or across a change of material. Penalise
// distance, noise and departure from the segmentation in those cases.
fn fit(
    c: Color,
    prior: f32,
    fg: &[Sample],
    bg: &[Sample],
    inside: bool,
    flat: bool,
) -> Option<[u8; 4]> {
    let min_contrast = if inside { 40.0_f32 } else { 15.0 };
    let mut best = f32::INFINITY;
    let mut out = None;
    for f in fg {
        for b in bg {
            let line = sub(f.color, b.color);
            let contrast = dot(line, line);
            if contrast < min_contrast.powi(2) {
                continue;
            }
            let a = (dot(sub(c, b.color), line) / contrast).clamp(0., 1.);
            let err = sub(c, mix(b.color, f.color, a));
            let residual = dot(err, err);
            let noise = a * f.noise + (1. - a) * b.noise;
            let weight = 3. + noise.min(40.) + 500. / contrast.sqrt();
            let cost = residual
                + (weight * (a - prior)).powi(2)
                + 0.7 * (f.distance + b.distance)
                + noise * 3.
                + f.noise
                + b.noise.min(8.);
            if cost >= best {
                continue;
            }
            best = cost;
            // Be stricter inside. Preserve high coverage in shaded areas
            // where an apparent mixture can just be a change in lighting.
            let uncertainty = if inside {
                residual / 225. + noise.powi(2) / 400.
            } else {
                residual / 500. + noise.powi(2) / 2500.
            };
            let confidence = 1. / (1. + uncertainty);
            let alpha = if prior > 0.90 && a > 0.65 && !flat {
                prior
            } else {
                prior + (a - prior) * confidence
            };
            // Assign residual detail to F in proportion to coverage.
            // Dividing by alpha instead amplifies noise at faint edges.
            let color = std::array::from_fn(|k| f.color[k] + a * err[k]);
            out = Some(rgba(mix(c, color, confidence), alpha));
        }
    }
    out
}

fn cross(a: Color, b: Color) -> Color {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// For a flat subject against grain, any single background sample can
// be a poor predictor. Weight the projection by inverse local covariance:
// e.g. on grey stone, colour differences tell more than brightness.
fn textured(c: Color, prior: f32, foreground: Color, bg: &[Sample]) -> Option<[u8; 4]> {
    if bg.len() < 4 || bg.iter().filter(|s| s.noise > 16.).count() * 3 <= bg.len() * 2 {
        return None;
    }
    let mut mean = [0.; 3];
    let mut sum = 0.;
    for b in bg {
        let w = 1. / b.distance;
        sum += w;
        mean = mix(mean, b.color, w / sum);
    }
    let line = sub(foreground, mean);
    if dot(line, line) <= 2500. {
        return None;
    }

    // A 20-level standard deviation floor keeps even monochrome samples
    // invertible. The determinant cancels in the ratio below.
    let mut cov = [[400., 0., 0.], [0., 400., 0.], [0., 0., 400.]];
    for b in bg {
        let d = sub(b.color, mean);
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += d[i] * d[j] / (b.distance * sum);
            }
        }
    }
    let axis = std::array::from_fn(|i| dot(line, cross(cov[(i + 1) % 3], cov[(i + 2) % 3])));
    let a = (dot(sub(c, mean), axis) / dot(line, axis)).clamp(0., 1.);
    // Reject unrelated colours instead of painting the fill over them.
    let error = sub(c, mix(mean, foreground, a));
    if dot(error, error) > (20. + (1. - a) * 100.).powi(2) {
        return None;
    }
    let a = if a < 0.35 && prior < 0.55 {
        a * a / 0.35
    } else {
        a
    };
    Some(rgba(foreground, a))
}

/// Source and validated mask in row-major order, at the original dimensions.
pub(super) fn cutout(rgb: &[u8], mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let frame = Frame {
        rgb,
        mask,
        depth: depths(mask, width),
        width,
        height,
    };
    let mut out = Vec::with_capacity(4 * mask.len());
    for (i, p) in rgb.chunks_exact(3).enumerate() {
        let raw = [p[0], p[1], p[2], mask[i]];
        let radius = if mask[i] >= 128 { FILL } else { EDGE };
        let px = if frame.depth[i] <= radius {
            frame.refine(i).unwrap_or(raw)
        } else {
            raw
        };
        out.extend_from_slice(&px);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Sample, cutout, depths, textured};

    #[test]
    fn distance_does_not_wrap_rows_or_treat_the_frame_as_background() {
        assert_eq!(
            depths(&[0, 0, 255, 255, 0, 0, 255, 255], 4),
            [2, 1, 1, 2, 2, 1, 1, 2]
        );
        assert_eq!(depths(&[0, 0, 255, 255, 255], 1), [2, 1, 1, 2, 3]);
    }

    #[test]
    fn ambiguous_or_unsupported_edges_keep_the_input() {
        // No opposite label, no certain sample, or no useful contrast.
        for mask in [
            vec![255; 32],
            vec![0; 32],
            [vec![110; 16], vec![145; 16]].concat(),
            [vec![0; 16], vec![255; 16]].concat(),
        ] {
            let rgb: Vec<u8> = (0..32)
                .flat_map(|x| [100 + u8::from(x >= 16), 70, 60])
                .collect();
            let out = cutout(&rgb, &mask, 32, 1);
            for (i, p) in out.chunks_exact(4).enumerate() {
                assert_eq!(&p[..3], &rgb[i * 3..i * 3 + 3]);
                assert_eq!(p[3], mask[i]);
            }
        }
        assert_eq!(cutout(&[10, 20, 30], &[127], 1, 1), [10, 20, 30, 127]);
    }

    #[test]
    fn a_soft_ramp_keeps_coverage_and_removes_coloured_spill() {
        // C = a F + (1-a) B, with F and B chosen so quarters are exact.
        let mut rgb = Vec::new();
        let mut mask = Vec::new();
        for x in 0..64 {
            let (color, alpha) = match x {
                0..=28 => ([0, 240, 80], 0),
                29 => ([60, 190, 80], 33),
                30 => ([120, 140, 80], 187),
                31 => ([180, 90, 80], 232),
                45 => ([255, 255, 255], 252),
                _ => ([240, 40, 80], 255),
            };
            rgb.extend_from_slice(&color);
            mask.push(alpha);
        }
        let out = cutout(&rgb, &mask, 64, 1);
        let pixel = |x: usize| &out[4 * x..4 * x + 4];
        for (x, a) in [(29, 64), (30, 128), (31, 191)] {
            assert_eq!(pixel(x), [240, 40, 80, a]);
        }
        assert_eq!(pixel(45), [255, 255, 255, 252]);
    }

    #[test]
    fn a_thin_subject_without_solid_samples_keeps_its_detail() {
        let mut rgb = [10, 40, 100].repeat(33);
        let mut mask = [0; 33];
        rgb[48..51].copy_from_slice(&[200, 100, 0]);
        mask[16] = 192;
        let out = cutout(&rgb, &mask, 33, 1);
        assert_eq!(out[64..68], [200, 100, 0, 192]);
    }

    #[test]
    fn an_internal_colour_boundary_stays_opaque() {
        // The midpoint between the two fills also lies on the line
        // between the darker fill and the exterior.
        let mut rgb = Vec::new();
        let mut mask = Vec::new();
        for x in 0..64 {
            let grey = match x {
                0..=21 => 240,
                22..=29 => 20,
                30 => 70,
                _ => 120,
            };
            rgb.extend_from_slice(&[grey; 3]);
            mask.push(if x < 22 { 0 } else { 255 });
        }
        let out = cutout(&rgb, &mask, 64, 1);
        assert_eq!(out[120..124], [70, 70, 70, 255]);
    }

    #[test]
    fn noisy_greys_do_not_overrule_chromatic_contrast() {
        let bg = [40., 80., 160., 200.].map(|v| Sample {
            color: [v; 3],
            distance: 5.,
            noise: 40.,
        });
        // The actual background is brighter than the sample mean.
        let p = textured([210., 110., 110.], 0.65, [220., 20., 20.], &bg).expect("usable samples");
        assert_eq!(p[..3], [220, 20, 20]);
        assert!(p[3].abs_diff(128) < 5);
    }
}
