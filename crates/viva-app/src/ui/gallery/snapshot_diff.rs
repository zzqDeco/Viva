//! Pure RGBA snapshot comparison helpers with per-channel tolerance (headless, unit-tested).

use image::RgbaImage;
use std::fmt;

/// Default per-channel tolerance (out of 255) for minor GPU/antialiasing rounding.
pub const DEFAULT_CHANNEL_TOLERANCE: u8 = 2;

/// Default maximum ratio of pixels allowed to exceed `channel_tolerance`.
pub const DEFAULT_MAX_DIFF_RATIO: f64 = 0.005;

/// Per-channel tolerance when comparing a Retina (`>= 2x`) box-downsampled capture against a `1x` baseline.
/// Subpixel CoreText glyph rasterization and 1px hairline strokes shift slightly between 2x and 1x rendering.
pub const RETINA_DOWNSAMPLED_CHANNEL_TOLERANCE: u8 = 18;

/// Maximum ratio of pixels allowed to exceed [`RETINA_DOWNSAMPLED_CHANNEL_TOLERANCE`] on a
/// Retina-downsampled capture compared against a `1x` baseline.
pub const RETINA_DOWNSAMPLED_MAX_DIFF_RATIO: f64 = 0.03;

/// Summary metrics for a snapshot comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnapshotDiffReport {
    pub width: u32,
    pub height: u32,
    pub total_pixels: u64,
    pub differing_pixels: u64,
    pub max_channel_delta: u8,
    pub mean_abs_delta: f64,
}

impl SnapshotDiffReport {
    pub fn diff_ratio(&self) -> f64 {
        if self.total_pixels == 0 {
            0.0
        } else {
            self.differing_pixels as f64 / self.total_pixels as f64
        }
    }
}

/// Failure reason when comparing a rendered snapshot against its committed baseline.
#[derive(Debug, Clone, PartialEq)]
pub enum SnapshotMismatch {
    DimensionMismatch {
        actual: (u32, u32),
        expected: (u32, u32),
    },
    ExceedsTolerance {
        report: SnapshotDiffReport,
        channel_tolerance: u8,
        max_diff_ratio: f64,
    },
}

impl fmt::Display for SnapshotMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { actual, expected } => write!(
                f,
                "snapshot dimensions differ: actual {}x{}, expected {}x{}",
                actual.0, actual.1, expected.0, expected.1
            ),
            Self::ExceedsTolerance {
                report,
                channel_tolerance,
                max_diff_ratio,
            } => write!(
                f,
                "snapshot diff exceeds tolerance: {}/{} px ({:.3}%, max allowed {:.3}%), max delta {} (tol {}), mean delta {:.3}",
                report.differing_pixels,
                report.total_pixels,
                report.diff_ratio() * 100.0,
                max_diff_ratio * 100.0,
                report.max_channel_delta,
                channel_tolerance,
                report.mean_abs_delta
            ),
        }
    }
}

impl std::error::Error for SnapshotMismatch {}

/// Compare two RGBA images with per-channel tolerance and allowed fraction of differing pixels.
pub fn compare_rgba(
    actual: &RgbaImage,
    expected: &RgbaImage,
    channel_tolerance: u8,
    max_diff_ratio: f64,
) -> Result<SnapshotDiffReport, SnapshotMismatch> {
    if actual.dimensions() != expected.dimensions() {
        return Err(SnapshotMismatch::DimensionMismatch {
            actual: actual.dimensions(),
            expected: expected.dimensions(),
        });
    }

    let (width, height) = actual.dimensions();
    let total_pixels = u64::from(width) * u64::from(height);
    let actual_raw = actual.as_raw();
    let expected_raw = expected.as_raw();

    let mut differing_pixels: u64 = 0;
    let mut max_channel_delta: u8 = 0;
    let mut sum_abs_delta: u64 = 0;

    for (a_px, e_px) in actual_raw
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected_raw.as_chunks::<4>().0.iter())
    {
        let mut px_differs = false;
        for c in 0..4 {
            let delta = a_px[c].abs_diff(e_px[c]);
            sum_abs_delta += u64::from(delta);
            if delta > max_channel_delta {
                max_channel_delta = delta;
            }
            if delta > channel_tolerance {
                px_differs = true;
            }
        }
        if px_differs {
            differing_pixels += 1;
        }
    }

    let total_channels = total_pixels.saturating_mul(4);
    let mean_abs_delta = if total_channels == 0 {
        0.0
    } else {
        sum_abs_delta as f64 / total_channels as f64
    };

    let report = SnapshotDiffReport {
        width,
        height,
        total_pixels,
        differing_pixels,
        max_channel_delta,
        mean_abs_delta,
    };

    if report.diff_ratio() > max_diff_ratio {
        Err(SnapshotMismatch::ExceedsTolerance {
            report,
            channel_tolerance,
            max_diff_ratio,
        })
    } else {
        Ok(report)
    }
}

/// Downsamples an RGBA image by an exact integer `factor × factor` area-average box filter
/// across all 4 channels (`r, g, b, a`), returning an image of size `(width / factor, height / factor)`.
pub fn downsample_integer_box(img: &RgbaImage, factor: u32) -> RgbaImage {
    if factor <= 1 {
        return img.clone();
    }
    let out_w = img.width() / factor;
    let out_h = img.height() / factor;
    let mut out = RgbaImage::new(out_w, out_h);
    let src_w = img.width() as usize;
    let src_raw = img.as_raw();
    let dst_raw: &mut [u8] = out.as_mut();
    let f = factor as usize;
    let area = (f * f) as u64;
    let half = area / 2;

    for oy in 0..(out_h as usize) {
        let sy0 = oy * f;
        for ox in 0..(out_w as usize) {
            let sx0 = ox * f;
            let mut sums = [0u64; 4];
            for dy in 0..f {
                let row_off = (sy0 + dy) * src_w;
                for dx in 0..f {
                    let idx = (row_off + sx0 + dx) * 4;
                    sums[0] += u64::from(src_raw[idx]);
                    sums[1] += u64::from(src_raw[idx + 1]);
                    sums[2] += u64::from(src_raw[idx + 2]);
                    sums[3] += u64::from(src_raw[idx + 3]);
                }
            }
            let out_idx = (oy * (out_w as usize) + ox) * 4;
            dst_raw[out_idx] = ((sums[0] + half) / area) as u8;
            dst_raw[out_idx + 1] = ((sums[1] + half) / area) as u8;
            dst_raw[out_idx + 2] = ((sums[2] + half) / area) as u8;
            dst_raw[out_idx + 3] = ((sums[3] + half) / area) as u8;
        }
    }

    out
}

/// Normalizes a captured screenshot to logical dimensions `(target_w, target_h)` when `actual`
/// matches either exact `1x` or an integer HiDPI scale factor (`2x`, `3x`, ...) along both axes.
///
/// Returns `Some((normalized_image, detected_scale))` or `None` if dimensions are incompatible.
pub fn normalize_capture_to_size(
    actual: &RgbaImage,
    target_w: u32,
    target_h: u32,
) -> Option<(RgbaImage, u32)> {
    let (aw, ah) = actual.dimensions();
    if aw == target_w && ah == target_h {
        return Some((actual.clone(), 1));
    }
    if target_w > 0 && target_h > 0 && aw.is_multiple_of(target_w) && ah.is_multiple_of(target_h) {
        let scale_x = aw / target_w;
        let scale_y = ah / target_h;
        if scale_x == scale_y && scale_x >= 2 {
            return Some((downsample_integer_box(actual, scale_x), scale_x));
        }
    }
    None
}

/// Compares a live screenshot capture (`1x` or integer HiDPI `2x`/`3x`) against a `1x` logical
/// baseline PNG. Returns `(report, detected_scale)` on match.
pub fn compare_rgba_dpi_aware(
    actual: &RgbaImage,
    expected: &RgbaImage,
) -> Result<(SnapshotDiffReport, u32), SnapshotMismatch> {
    let (expected_w, expected_h) = expected.dimensions();
    let Some((normalized, scale)) = normalize_capture_to_size(actual, expected_w, expected_h)
    else {
        return Err(SnapshotMismatch::DimensionMismatch {
            actual: actual.dimensions(),
            expected: expected.dimensions(),
        });
    };

    let (channel_tol, max_ratio) = if scale == 1 {
        (DEFAULT_CHANNEL_TOLERANCE, DEFAULT_MAX_DIFF_RATIO)
    } else {
        (
            RETINA_DOWNSAMPLED_CHANNEL_TOLERANCE,
            RETINA_DOWNSAMPLED_MAX_DIFF_RATIO,
        )
    };

    compare_rgba(&normalized, expected, channel_tol, max_ratio).map(|report| (report, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn solid(width: u32, height: u32, color: [u8; 4]) -> RgbaImage {
        RgbaImage::from_pixel(width, height, Rgba(color))
    }

    #[test]
    fn identical_images_match_with_zero_delta() {
        let a = solid(16, 16, [24, 24, 24, 255]);
        let b = solid(16, 16, [24, 24, 24, 255]);
        let report = compare_rgba(&a, &b, DEFAULT_CHANNEL_TOLERANCE, DEFAULT_MAX_DIFF_RATIO)
            .expect("identical images should pass");
        assert_eq!(report.differing_pixels, 0);
        assert_eq!(report.max_channel_delta, 0);
        assert_eq!(report.mean_abs_delta, 0.0);
    }

    #[test]
    fn small_rounding_noise_within_tolerance_passes() {
        let a = solid(10, 10, [100, 100, 100, 255]);
        let b = solid(10, 10, [102, 99, 100, 255]);
        let report = compare_rgba(&a, &b, 2, 0.0).expect("delta <= 2 should pass");
        assert_eq!(report.differing_pixels, 0);
        assert_eq!(report.max_channel_delta, 2);
    }

    #[test]
    fn differing_pixels_below_ratio_limit_pass() {
        let a = solid(20, 20, [50, 50, 50, 255]);
        let mut b = a.clone();
        b.put_pixel(0, 0, Rgba([200, 50, 50, 255]));
        // 1 / 400 = 0.0025 <= 0.005
        let report = compare_rgba(&a, &b, 2, 0.005).expect("0.25% diff should pass");
        assert_eq!(report.differing_pixels, 1);
        assert_eq!(report.max_channel_delta, 150);
    }

    #[test]
    fn differing_pixels_above_ratio_limit_fail() {
        let a = solid(10, 10, [50, 50, 50, 255]);
        let mut b = a.clone();
        b.put_pixel(0, 0, Rgba([200, 50, 50, 255]));
        // 1 / 100 = 0.01 > 0.005
        let err = compare_rgba(&a, &b, 2, 0.005).expect_err("1% diff should fail");
        assert!(matches!(err, SnapshotMismatch::ExceedsTolerance { .. }));
    }

    #[test]
    fn dimension_mismatch_fails() {
        let a = solid(10, 10, [0, 0, 0, 255]);
        let b = solid(12, 10, [0, 0, 0, 255]);
        let err = compare_rgba(&a, &b, 2, 0.01).expect_err("dimensions differ");
        assert_eq!(
            err,
            SnapshotMismatch::DimensionMismatch {
                actual: (10, 10),
                expected: (12, 10),
            }
        );
    }

    #[test]
    fn downsample_integer_box_averages_2x2_channels_exactly() {
        let mut img = RgbaImage::new(4, 2);
        // Left 2x2 block: R = (10 + 30 + 50 + 70)/4 = 40, G = (0+100+200+100)/4 = 100,
        // B = (1+2+3+4)/4 = 2.5 -> 3 (rounded), A = (255*4)/4 = 255
        img.put_pixel(0, 0, Rgba([10, 0, 1, 255]));
        img.put_pixel(1, 0, Rgba([30, 100, 2, 255]));
        img.put_pixel(0, 1, Rgba([50, 200, 3, 255]));
        img.put_pixel(1, 1, Rgba([70, 100, 4, 255]));
        // Right 2x2 block: uniform [200, 120, 60, 128]
        for y in 0..2 {
            for x in 2..4 {
                img.put_pixel(x, y, Rgba([200, 120, 60, 128]));
            }
        }

        let down = downsample_integer_box(&img, 2);
        assert_eq!(down.dimensions(), (2, 1));
        assert_eq!(down.get_pixel(0, 0), &Rgba([40, 100, 3, 255]));
        assert_eq!(down.get_pixel(1, 0), &Rgba([200, 120, 60, 128]));

        // Factor 1 returns identical dimensions and pixel data
        assert_eq!(downsample_integer_box(&down, 1), down);
    }

    fn upscale_nearest(img: &RgbaImage, factor: u32) -> RgbaImage {
        let mut out = RgbaImage::new(img.width() * factor, img.height() * factor);
        for y in 0..img.height() {
            for x in 0..img.width() {
                let px = *img.get_pixel(x, y);
                for dy in 0..factor {
                    for dx in 0..factor {
                        out.put_pixel(x * factor + dx, y * factor + dy, px);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn dpi_aware_passes_on_exact_1x_and_2x_gradient_captures() {
        let mut expected = RgbaImage::new(32, 24);
        for y in 0..24 {
            for x in 0..32 {
                expected.put_pixel(x, y, Rgba([(x * 7) as u8, (y * 9) as u8, 120, 255]));
            }
        }

        let (rep_1x, scale_1x) =
            compare_rgba_dpi_aware(&expected, &expected).expect("1x exact capture should pass");
        assert_eq!(scale_1x, 1);
        assert_eq!(rep_1x.differing_pixels, 0);
        assert_eq!(rep_1x.max_channel_delta, 0);

        let retina_2x = upscale_nearest(&expected, 2);
        assert_eq!(retina_2x.dimensions(), (64, 48));
        let (rep_2x, scale_2x) =
            compare_rgba_dpi_aware(&retina_2x, &expected).expect("2x Retina capture should pass");
        assert_eq!(scale_2x, 2);
        assert_eq!(rep_2x.width, 32);
        assert_eq!(rep_2x.height, 24);
        assert_eq!(rep_2x.differing_pixels, 0);
        assert_eq!(rep_2x.max_channel_delta, 0);
    }

    #[test]
    fn dpi_aware_detects_real_visual_regression_on_2x_retina_capture() {
        let expected = solid(40, 40, [24, 26, 30, 255]);
        let mut retina_2x = upscale_nearest(&expected, 2);
        // Paint a high-contrast red regression banner across the top 20% of the 2x capture
        for y in 0..16 {
            for x in 0..80 {
                retina_2x.put_pixel(x, y, Rgba([220, 40, 40, 255]));
            }
        }

        let err = compare_rgba_dpi_aware(&retina_2x, &expected)
            .expect_err("real visual regression block on 2x capture must still fail");
        match err {
            SnapshotMismatch::ExceedsTolerance {
                report,
                channel_tolerance,
                max_diff_ratio,
            } => {
                assert_eq!(channel_tolerance, RETINA_DOWNSAMPLED_CHANNEL_TOLERANCE);
                assert_eq!(max_diff_ratio, RETINA_DOWNSAMPLED_MAX_DIFF_RATIO);
                assert!((report.diff_ratio() - 0.20).abs() < 1e-6);
                assert!(report.max_channel_delta >= 190);
            }
            other => panic!("expected ExceedsTolerance, got {other:?}"),
        }
    }

    #[test]
    fn dpi_aware_rejects_non_integer_and_asymmetric_dimension_mismatches() {
        let expected = solid(20, 20, [10, 10, 10, 255]);

        // Non-integer 1.5x scale (30x30 vs 20x20) must return DimensionMismatch
        let non_integer = solid(30, 30, [10, 10, 10, 255]);
        assert_eq!(
            compare_rgba_dpi_aware(&non_integer, &expected),
            Err(SnapshotMismatch::DimensionMismatch {
                actual: (30, 30),
                expected: (20, 20),
            })
        );

        // Asymmetric integer scales (2x width, 1x height) must return DimensionMismatch
        let asymmetric = solid(40, 20, [10, 10, 10, 255]);
        assert_eq!(
            compare_rgba_dpi_aware(&asymmetric, &expected),
            Err(SnapshotMismatch::DimensionMismatch {
                actual: (40, 20),
                expected: (20, 20),
            })
        );
    }
}
