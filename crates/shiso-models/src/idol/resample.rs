//! Bilinear resampling with aligned corners, on the host.
//!
//! The background remover reads its working size whatever picture it is
//! handed. Resampling on the device would put the caller's full-resolution
//! picture there, and its full-resolution matte, at four bytes a value: device
//! memory that grows with the upload while the room reserved for the remover
//! is bounded by its working size. On the host only the working size ever
//! reaches the device.
//!
//! The arithmetic is the device kernel's (`kernel_splat_resize_bilinear_f32`,
//! pinned by its kerneltest case) and the reference's
//! `F.interpolate(..., mode="bilinear", align_corners=True)`, so the three
//! agree to rounding.

/// The shape of one resample: `channels` planes of `in_h` x `in_w` to
/// `out_h` x `out_w`, planar `(c, h, w)` layout on both sides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResizeDesc {
    /// Planes, resampled independently.
    pub channels: usize,
    /// Input rows.
    pub in_h: usize,
    /// Input columns.
    pub in_w: usize,
    /// Output rows.
    pub out_h: usize,
    /// Output columns.
    pub out_w: usize,
}

/// Resamples `src` as `desc` says.
///
/// # Panics
///
/// When `src` is not `channels * in_h * in_w` long, or an input side is zero.
pub(crate) fn resize_bilinear_aligned(src: &[f32], desc: &ResizeDesc) -> Vec<f32> {
    let d = *desc;
    assert!(
        d.in_h > 0 && d.in_w > 0,
        "an empty picture has nothing to resample"
    );
    assert_eq!(
        src.len(),
        d.channels * d.in_h * d.in_w,
        "the field's length"
    );
    // Each output row and column's two taps and weight, once: the planes
    // share them.
    let ys = taps(d.in_h, d.out_h);
    let xs = taps(d.in_w, d.out_w);
    let mut out = vec![0.0f32; d.channels * d.out_h * d.out_w];
    for c in 0..d.channels {
        let plane = &src[c * d.in_h * d.in_w..(c + 1) * d.in_h * d.in_w];
        let dst = &mut out[c * d.out_h * d.out_w..(c + 1) * d.out_h * d.out_w];
        for (y, &(y0, y1, ly)) in ys.iter().enumerate() {
            let (r0, r1) = (&plane[y0 * d.in_w..], &plane[y1 * d.in_w..]);
            for (x, &(x0, x1, lx)) in xs.iter().enumerate() {
                dst[y * d.out_w + x] = (1.0 - ly) * ((1.0 - lx) * r0[x0] + lx * r0[x1])
                    + ly * ((1.0 - lx) * r1[x0] + lx * r1[x1]);
            }
        }
    }
    out
}

/// Each output index's two input taps and the weight of the second, with
/// aligned corners: output `i` reads input `i * (n_in - 1) / (n_out - 1)`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "picture sides are far below f32's exact-integer range, and the floor is non-negative"
)]
fn taps(n_in: usize, n_out: usize) -> Vec<(usize, usize, f32)> {
    let scale = if n_out > 1 {
        (n_in - 1) as f32 / (n_out - 1) as f32
    } else {
        0.0
    };
    (0..n_out)
        .map(|i| {
            let f = scale * i as f32;
            let i0 = (f.floor() as usize).min(n_in - 1);
            let i1 = (i0 + 1).min(n_in - 1);
            (i0, i1, f - i0 as f32)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ResizeDesc, resize_bilinear_aligned};

    /// A deterministic field with no two neighbours equal.
    #[expect(clippy::cast_precision_loss, reason = "small integers, exact in f32")]
    fn field(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 101.0)
            .collect()
    }

    /// The kerneltest case's own reference arithmetic, in f64.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "small test sizes, exact in f64"
    )]
    fn reference(src: &[f32], d: &ResizeDesc) -> Vec<f64> {
        let scale = |n_in: usize, n_out: usize| {
            if n_out > 1 {
                (n_in - 1) as f64 / (n_out - 1) as f64
            } else {
                0.0
            }
        };
        let (sy, sx) = (scale(d.in_h, d.out_h), scale(d.in_w, d.out_w));
        let mut want = vec![0.0f64; d.channels * d.out_h * d.out_w];
        for c in 0..d.channels {
            let at = |y: usize, x: usize| f64::from(src[(c * d.in_h + y) * d.in_w + x]);
            for y in 0..d.out_h {
                let fy = sy * y as f64;
                let y0 = (fy.floor() as usize).min(d.in_h - 1);
                let y1 = (y0 + 1).min(d.in_h - 1);
                let ly = fy - y0 as f64;
                for x in 0..d.out_w {
                    let fx = sx * x as f64;
                    let x0 = (fx.floor() as usize).min(d.in_w - 1);
                    let x1 = (x0 + 1).min(d.in_w - 1);
                    let lx = fx - x0 as f64;
                    want[(c * d.out_h + y) * d.out_w + x] = (1.0 - ly)
                        * ((1.0 - lx) * at(y0, x0) + lx * at(y0, x1))
                        + ly * ((1.0 - lx) * at(y1, x0) + lx * at(y1, x1));
                }
            }
        }
        want
    }

    #[test]
    fn aligned_corners_match_the_device_kernel_formula() {
        let src = field(3 * 5 * 7);
        for (out_h, out_w) in [(9, 13), (3, 4), (1, 1), (5, 7)] {
            let desc = ResizeDesc {
                channels: 3,
                in_h: 5,
                in_w: 7,
                out_h,
                out_w,
            };
            let got = resize_bilinear_aligned(&src, &desc);
            let want = reference(&src, &desc);
            assert_eq!(got.len(), want.len(), "{out_h}x{out_w}");
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (f64::from(*g) - w).abs())
                .fold(0.0f64, f64::max);
            assert!(worst < 1e-5, "{out_h}x{out_w}: worst {worst}");
        }
    }

    #[test]
    fn same_size_is_identity() {
        let src = field(3 * 5 * 7);
        let desc = ResizeDesc {
            channels: 3,
            in_h: 5,
            in_w: 7,
            out_h: 5,
            out_w: 7,
        };
        assert_eq!(resize_bilinear_aligned(&src, &desc), src);
    }
}
