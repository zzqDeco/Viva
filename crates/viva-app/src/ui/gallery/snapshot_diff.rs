//! Pure RGBA snapshot comparison helpers with per-channel tolerance (headless, unit-tested).

use image::RgbaImage;
use std::fmt;

/// Default per-channel tolerance (out of 255) for minor GPU/antialiasing rounding.
pub const DEFAULT_CHANNEL_TOLERANCE: u8 = 2;

/// Default maximum ratio of pixels allowed to exceed `channel_tolerance`.
pub const DEFAULT_MAX_DIFF_RATIO: f64 = 0.005;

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
}
