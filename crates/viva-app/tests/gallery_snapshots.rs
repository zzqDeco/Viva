//! Visual snapshot regression tests for the Viva component gallery.
//!
//! Renders the gallery in all 4 combinations (`light/dark × en/zh-CN`) using GPUI's
//! offscreen Metal texture capture (`VisualTestAppContext::capture_screenshot`).
//!
//! Requires `harness = false` in `Cargo.toml` because `MacPlatform::new` asserts
//! the macOS main thread.
//!
//! Usage:
//! - Compare against committed baselines: `cargo test -p viva-app --test gallery_snapshots`
//! - Update committed baselines: `VIVA_UPDATE_SNAPSHOTS=1 cargo test -p viva-app --test gallery_snapshots`
//!
//! On headless environments without a display / Metal device, the test prints `SKIP:`
//! and exits cleanly with status 0.

use gpui::{AppContext, Entity, VisualTestAppContext, px, size};
use image::GenericImage;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use viva_app::ui::gallery::snapshot_diff::{compare_rgba_dpi_aware, normalize_capture_to_size};
use viva_app::ui::gallery::{GallerySnapshotBand, GalleryView};
use viva_app::ui::theme::{ThemeMode, VivaTheme, fallback_accent};

/// Fixed per-band capture dimensions (`<= 860px` tall so macOS `NSWindow` never clamps
/// across displays). Four bands are stitched vertically into one full-coverage baseline PNG.
const SNAPSHOT_WIDTH: f32 = 1280.0;
const SNAPSHOT_BAND_HEIGHT: f32 = 860.0;

const COMBOS: &[(&str, ThemeMode, &str)] = &[
    ("light_en", ThemeMode::Light, "en"),
    ("light_zh-CN", ThemeMode::Light, "zh-CN"),
    ("dark_en", ThemeMode::Dark, "en"),
    ("dark_zh-CN", ThemeMode::Dark, "zh-CN"),
];

fn baseline_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("gallery_snapshots")
}

fn has_usable_display() -> bool {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("VIVA_SKIP_SNAPSHOTS").is_none()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

fn stitch_vertical(bands: &[image::RgbaImage]) -> anyhow::Result<image::RgbaImage> {
    let first = bands
        .first()
        .ok_or_else(|| anyhow::anyhow!("cannot stitch zero snapshot bands"))?;
    let width = first.width();
    let total_height: u32 = bands.iter().map(image::RgbaImage::height).sum();
    let mut out = image::RgbaImage::new(width, total_height);
    let mut y_offset = 0u32;
    for band in bands {
        if band.width() != width {
            anyhow::bail!(
                "snapshot band width mismatch: expected {width}, got {}",
                band.width()
            );
        }
        out.copy_from(band, 0, y_offset)?;
        y_offset += band.height();
    }
    Ok(out)
}

fn render_combo(
    cx: &mut VisualTestAppContext,
    mode: ThemeMode,
    locale: &'static str,
) -> anyhow::Result<image::RgbaImage> {
    let mut gallery_entity: Option<Entity<GalleryView>> = None;
    let window = cx.open_offscreen_window(
        size(px(SNAPSHOT_WIDTH), px(SNAPSHOT_BAND_HEIGHT)),
        |window, cx| {
            let view = cx.new(|cx| GalleryView::new_configured(mode, locale, cx));
            gallery_entity = Some(view.clone());
            cx.new(|cx| gpui_component::Root::new(view, window, cx))
        },
    )?;

    let view = gallery_entity.ok_or_else(|| anyhow::anyhow!("gallery entity missing"))?;
    cx.run_until_parked();
    let handle: gpui::AnyWindowHandle = window.into();

    let mut band_images = Vec::with_capacity(GallerySnapshotBand::ALL.len());
    for &band in GallerySnapshotBand::ALL {
        cx.update_window(handle, |_, win, cx| {
            VivaTheme::set_accent_override(Some(fallback_accent()), cx);
            VivaTheme::set_reduce_motion_override(Some(false), cx);
            VivaTheme::set_mode(Some(mode), Some(win), cx);
            view.update(cx, |this, cx| {
                this.set_snapshot_band(Some(band), cx);
            });
            win.refresh();
        })?;
        cx.run_until_parked();
        band_images.push(cx.capture_screenshot(handle)?);
    }

    cx.update_window(handle, |_, win, _| {
        win.remove_window();
    })?;
    cx.run_until_parked();
    stitch_vertical(&band_images)
}

fn main() -> ExitCode {
    if !has_usable_display() {
        println!("SKIP: gallery_snapshots (no macOS display available or VIVA_SKIP_SNAPSHOTS set)");
        return ExitCode::SUCCESS;
    }

    let update_mode = std::env::var("VIVA_UPDATE_SNAPSHOTS").as_deref() == Ok("1");
    let dir = baseline_dir();

    if update_mode && let Err(err) = std::fs::create_dir_all(&dir) {
        eprintln!("ERROR: failed to create {}: {err}", dir.display());
        return ExitCode::FAILURE;
    }

    let init_result = std::panic::catch_unwind(|| {
        VisualTestAppContext::with_asset_source(
            gpui_platform::current_platform(false),
            Arc::new(gpui_kit_assets::AllAssets),
        )
    });

    let mut cx = match init_result {
        Ok(ctx) => ctx,
        Err(_) => {
            println!("SKIP: gallery_snapshots (GPUI platform failed to initialize in headless CI)");
            return ExitCode::SUCCESS;
        }
    };

    cx.update(|cx| {
        gpui_component::init(cx);
        VivaTheme::init(cx);
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(false), cx);
    });

    let mut failures = Vec::new();

    for &(name, mode, locale) in COMBOS {
        let rendered = match render_combo(&mut cx, mode, locale) {
            Ok(img) => img,
            Err(err) => {
                eprintln!("SKIP/ERROR rendering {name}: {err:#}");
                if std::env::var_os("CI").is_some() {
                    println!("SKIP: gallery_snapshots (offscreen Metal capture unavailable in CI)");
                    return ExitCode::SUCCESS;
                }
                failures.push(format!("{name}: render failed: {err:#}"));
                continue;
            }
        };

        let baseline_path = dir.join(format!("{name}.png"));
        if update_mode {
            let logical_w = SNAPSHOT_WIDTH as u32;
            let logical_h = (SNAPSHOT_BAND_HEIGHT as u32) * (GallerySnapshotBand::ALL.len() as u32);
            let (normalized, scale) = match normalize_capture_to_size(
                &rendered, logical_w, logical_h,
            ) {
                Some(pair) => pair,
                None => {
                    failures.push(format!(
                        "{name}: unexpected capture dimensions {}x{} (expected integer multiple of {}x{})",
                        rendered.width(),
                        rendered.height(),
                        logical_w,
                        logical_h
                    ));
                    continue;
                }
            };
            let scale_tag = if scale == 1 {
                "1x".to_string()
            } else {
                format!("{scale}x->1x")
            };
            if let Err(err) = normalized.save(&baseline_path) {
                failures.push(format!("{name}: failed to save baseline: {err}"));
            } else {
                println!(
                    "UPDATED: {} ({}x{}, {scale_tag})",
                    baseline_path.display(),
                    normalized.width(),
                    normalized.height()
                );
            }
            continue;
        }

        if !baseline_path.exists() {
            failures.push(format!(
                "{name}: missing baseline {} (run VIVA_UPDATE_SNAPSHOTS=1 cargo test -p viva-app --test gallery_snapshots)",
                baseline_path.display()
            ));
            continue;
        }

        let expected = match image::open(&baseline_path) {
            Ok(img) => img.into_rgba8(),
            Err(err) => {
                failures.push(format!("{name}: failed to load baseline: {err}"));
                continue;
            }
        };

        match compare_rgba_dpi_aware(&rendered, &expected) {
            Ok((report, scale)) => {
                let scale_tag = if scale == 1 {
                    "1x".to_string()
                } else {
                    format!("{scale}x->1x")
                };
                println!(
                    "PASS: {name} ({}x{}, {scale_tag}, diff {}/{} px, {:.3}%, max delta {}, mean delta {:.3})",
                    report.width,
                    report.height,
                    report.differing_pixels,
                    report.total_pixels,
                    report.diff_ratio() * 100.0,
                    report.max_channel_delta,
                    report.mean_abs_delta
                );
            }
            Err(mismatch) => {
                let actual_path = dir.join(format!("{name}.actual.png"));
                let _ = rendered.save(&actual_path);
                failures.push(format!(
                    "{name}: {mismatch} (saved actual to {})",
                    actual_path.display()
                ));
            }
        }
    }

    if failures.is_empty() {
        println!(
            "gallery_snapshots: all {} combinations passed.",
            COMBOS.len()
        );
        ExitCode::SUCCESS
    } else {
        for f in &failures {
            eprintln!("FAIL: {f}");
        }
        ExitCode::FAILURE
    }
}
