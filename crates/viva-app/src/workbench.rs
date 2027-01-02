//! GPUI 0.3.0 Four-Pane Native Metal NLE Studio Workbench for Viva.

use anyhow::{Result, bail};
use gpui::{
    App, Bounds, Context, FocusHandle, Focusable, FontRun, KeyDownEvent, KeyUpEvent, MouseButton,
    MouseMoveEvent, MouseUpEvent, Pixels, PlatformTextSystem, Render, RenderGlyphParams,
    RenderImage, Window, div, font, point, prelude::*, px,
};
use image::{Frame, RgbaImage};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use smallvec::smallvec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use viva_acp::{
    AcpAgentDescriptor, AcpCancelHandle, PermissionMode, discover_acp_agents, load_media_map,
    save_media_map,
};
use viva_apple_sys::{
    CoreAiHardwareStatus, audio_player_play_wav, audio_player_status, audio_player_stop,
    extract_audio_waveform_and_loudness, query_coreai_hardware_status,
};
use viva_coreai::{
    ALL_46_MODEL_IDS, CoreAiCapability, CoreAiExecutionRequest, CoreAiRuntime, MediaAssetEntry,
    MediaMap, global_model_catalog,
};
use viva_effects::{ALL_328_EFFECT_IDS, EffectCategory, global_catalog};
use viva_render::{
    CompositorOptions, ExportFormat, ExportProgress, QaReport, RouteCCompositor,
    export_sequence_configured, render_timeline_audio_wav, resolve_media_path,
    review_timeline_output_with_root,
};
use viva_timeline::{
    ClipKind, DiagnosticSeverity, EffectInstance, ProjectWorkspace, RevisionRecord, SequenceAction,
    SequenceEntry, TimelineDocument, Track, TransitionItem, VoiceDuckSpan,
    slice_clip_curves_for_subspan,
};

use crate::browser_view::pick_folder_via_osascript;
use crate::chat_composer::{ChatComposerState, PersistentAcpBridge, resolve_viva_cli_binary};
use crate::inspector_view::{ParamSliderDragState, default_param_value};
use crate::timeline_view::TimelineDragState;
use crate::ui::export::{
    CompletedExportBanner, ExportModalAction, ExportModalState, pick_export_save_path_osascript,
    render_export_settings_modal,
};
use crate::ui::shell::{RightDockTab, ShellState, next_jkl_shuttle_rate};
use crate::ui::theme::{ActiveVivaTheme, ThemeMode};
use crate::{
    AddMarker, AutoCloseGaps, ClearCurrentSequence, ClearRecentProjects, DeleteClip, ExportFcpxml,
    ExportJianying, ExportMp4, ExportOtio, FocusAssistantTab, FocusEffectSearch, FocusInspectorTab,
    HideApp, HideOtherApps, ImportMedia, MinimizeWindow, NewEmptyProject, NewLandscapeSequence,
    NewPortraitSequence, NewProjectInFolder, NextChatTab, OpenAgentManager, OpenCommandPalette,
    OpenLogsFolder, OpenProjectFolder, OpenRecentProject0, OpenRecentProject1, OpenRecentProject2,
    OpenRecentProject3, OpenRecentProject4, OpenRecentProject5, OpenSettings, PrevChatTab,
    QuoteSelectionToChat, RedoEdit, RevealProjectInFinder, ReviewTimelineQa, SaveProjectAsFolder,
    SetLocaleEn, SetLocaleZhCn, SetThemeDark, SetThemeLight, SetThemeSystem, ShowAllApps,
    SplitClip, ToggleAssetsDrawer, ToggleCompositionsDrawer, ToggleDocumentsDrawer,
    ToggleFullScreen, TogglePlay, ToggleRightDock, ToggleSafeZones, ToggleTimelinePanel, UndoEdit,
    ZoomInTimeline, ZoomOutTimeline, ZoomWindow,
};
use rust_i18n::t;

/// Debounce/coalescing window for rapid parameter stepper clicks or slider drags (Issue #24).
pub const PARAM_COALESCE_WINDOW_MS: u64 = 350;

/// High-resolution source waveform buckets stored per audio asset for sub-span slicing (Issue #48).
pub const WAVEFORM_CACHE_BUCKETS: usize = 128;

/// Display bars rendered across each timeline clip after sub-span waveform resampling (Issue #48).
pub const WAVEFORM_DISPLAY_BARS: usize = 24;

/// Sliding audio preview mix window size in seconds for low-latency playback startup (Issue #26).
pub const AUDIO_PREVIEW_WINDOW_SEC: f64 = 15.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Assets,
    Documents,
    Compositions,
    Transcript,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreAiGroupFilter {
    All,
    SpeechAndAsr,
    AudioAndMusic,
    VisionAndVlm,
    FaceMattingSr,
    NativeRuntime,
}

impl CoreAiGroupFilter {
    pub(crate) fn matches(self, cap: CoreAiCapability) -> bool {
        match self {
            Self::All => true,
            Self::SpeechAndAsr => matches!(
                cap,
                CoreAiCapability::Transcribe
                    | CoreAiCapability::WordAlignment
                    | CoreAiCapability::VoiceActivity
                    | CoreAiCapability::SpeakerDiarization
                    | CoreAiCapability::SpeechSynthesis
                    | CoreAiCapability::VoiceCloning
            ),
            Self::AudioAndMusic => matches!(
                cap,
                CoreAiCapability::AudioUnderstanding
                    | CoreAiCapability::MusicTagging
                    | CoreAiCapability::BeatTracking
                    | CoreAiCapability::SpeechDenoise
                    | CoreAiCapability::VocalSeparation
            ),
            Self::VisionAndVlm => matches!(
                cap,
                CoreAiCapability::VisualDecision
                    | CoreAiCapability::VisualDescription
                    | CoreAiCapability::ImageTextEmbedding
                    | CoreAiCapability::Ocr
            ),
            Self::FaceMattingSr => matches!(
                cap,
                CoreAiCapability::FaceDetection
                    | CoreAiCapability::FaceRecognition
                    | CoreAiCapability::Matting
                    | CoreAiCapability::SuperResolution
            ),
            Self::NativeRuntime => matches!(cap, CoreAiCapability::NativeSystemRuntime),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectFilter {
    All,
    ColorAndOcio,
    KeyingAndMatte,
    DistortAndBlur,
    Sim3DVr,
    Transitions,
    AudioDsp,
}

impl EffectFilter {
    pub(crate) fn matches(self, cat: EffectCategory) -> bool {
        match self {
            Self::All => true,
            Self::ColorAndOcio => matches!(
                cat,
                EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio
            ),
            Self::KeyingAndMatte => matches!(
                cat,
                EffectCategory::KeyingAndMatte | EffectCategory::ChannelAndComposite
            ),
            Self::DistortAndBlur => matches!(
                cat,
                EffectCategory::DistortAndTransform
                    | EffectCategory::BlurAndSharpen
                    | EffectCategory::StylizeAndGrain
            ),
            Self::Sim3DVr => matches!(
                cat,
                EffectCategory::SimulationAndParticles
                    | EffectCategory::PerspectiveAnd3D
                    | EffectCategory::ImmersiveVr360
                    | EffectCategory::GenerateAndText
                    | EffectCategory::TimeAndTracking
            ),
            Self::Transitions => matches!(
                cat,
                EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal
            ),
            Self::AudioDsp => matches!(
                cat,
                EffectCategory::AudioDsp | EffectCategory::UtilityAndControls
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SmokeTestReport {
    pub status: String,
    pub app: String,
    pub version: String,
    pub timeline_errors: usize,
    pub timeline_warnings: usize,
    pub effects_catalog_count: usize,
    pub coreai_models_count: usize,
    pub frame_width: u32,
    pub frame_height: u32,
    pub bgra_bytes: usize,
    pub render_image_frames: usize,
    pub bgra_channel_swap_verified: bool,
    pub text_system_font_count: usize,
    pub glyph_rasterization_verified: bool,
    pub cjk_glyph_nonzero_pixels: usize,
    pub hardware_metal_device: String,
    pub bundle_hash: String,
}

/// Headless verification pipeline for `viva-app --smoke-test` (requires zero GUI display server).
pub fn run_smoke_test() -> Result<SmokeTestReport> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_root =
        std::env::temp_dir().join(format!("viva-app-smoke-{}-{nanos}", std::process::id()));

    let result = (|| -> Result<SmokeTestReport> {
        let workspace = ProjectWorkspace::init_or_open(&tmp_root, "Viva Headless Smoke Test")?;
        let doc = workspace.load_active_timeline()?;

        let effects_cat = global_catalog();
        if effects_cat.len() != 328 || ALL_328_EFFECT_IDS.len() != 328 {
            bail!(
                "Expected 328 effects in catalog, got {} / {}",
                effects_cat.len(),
                ALL_328_EFFECT_IDS.len()
            );
        }
        for &fx_id in ALL_328_EFFECT_IDS {
            if !effects_cat.contains(fx_id) {
                bail!("Missing builtin effect '{fx_id}' in global catalog");
            }
        }

        let models_cat = global_model_catalog();
        if models_cat.len() != 46 || ALL_46_MODEL_IDS.len() != 46 {
            bail!(
                "Expected 46 CoreAI models in catalog, got {} / {}",
                models_cat.len(),
                ALL_46_MODEL_IDS.len()
            );
        }
        for &model_id in ALL_46_MODEL_IDS {
            if models_cat.get(model_id).is_none() {
                bail!("Missing CoreAI model '{model_id}' in global model catalog");
            }
        }

        let diags = doc.validate(|id| effects_cat.contains(id));
        let timeline_errors = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count();
        let timeline_warnings = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Warning)
            .count();
        if timeline_errors > 0 {
            bail!("Timeline validation failed with {timeline_errors} error(s): {diags:?}");
        }

        let compositor = RouteCCompositor::new();
        let frame = compositor.render_frame(
            &doc,
            1.2,
            &CompositorOptions {
                width: 640,
                height: 360,
                show_safe_zones: true,
                project_root: Some(workspace.root.clone()),
            },
        );
        let expected_bytes = (frame.width as usize) * (frame.height as usize) * 4;
        if frame.data.len() != expected_bytes {
            bail!(
                "Unexpected RGBA frame buffer size: got {}, expected {}",
                frame.data.len(),
                expected_bytes
            );
        }

        let render_img = rgba_frame_to_gpui_image(&frame);
        let render_image_frames = render_img.frame_count();
        if render_image_frames != 1 {
            bail!("Expected 1 frame in GPUI RenderImage, got {render_image_frames}");
        }
        let bgra_slice = render_img
            .as_bytes(0)
            .ok_or_else(|| anyhow::anyhow!("GPUI RenderImage missing frame 0 bytes"))?;
        if bgra_slice.len() != expected_bytes {
            bail!(
                "Unexpected BGRA RenderImage byte count: got {}, expected {}",
                bgra_slice.len(),
                expected_bytes
            );
        }

        // Verify R <-> B swap across sampled pixels
        let mut bgra_channel_swap_verified = true;
        for px_idx in [0_usize, 127, (frame.width * frame.height / 2) as usize] {
            let off = px_idx * 4;
            if off + 3 < frame.data.len() {
                let r = frame.data[off];
                let g = frame.data[off + 1];
                let b = frame.data[off + 2];
                let a = frame.data[off + 3];
                if bgra_slice[off] != b
                    || bgra_slice[off + 1] != g
                    || bgra_slice[off + 2] != r
                    || bgra_slice[off + 3] != a
                {
                    bgra_channel_swap_verified = false;
                    break;
                }
            }
        }
        if !bgra_channel_swap_verified {
            bail!("BGRA RenderImage channel swap verification failed");
        }

        // Verify real macOS font-kit / CoreText text system (catches NoopTextSystem blank-UI regression)
        let platform_text_sys: Arc<dyn PlatformTextSystem> =
            if gpui_platform_apple::main_thread_marker().is_some() {
                gpui_platform::current_platform(true).text_system()
            } else {
                Arc::new(gpui_platform_apple::AppleTextSystem::new())
            };
        let text_system_font_count = platform_text_sys.all_font_names().len();
        if text_system_font_count <= 10 {
            bail!(
                "PlatformTextSystem reported only {text_system_font_count} font(s) (expected > 10; font-kit feature missing or NoopTextSystem active)"
            );
        }

        let fid = platform_text_sys.font_id(&font(".SystemUIFont"))?;
        let sample = "VIVA 纯原生剪辑 00:01:23:15";
        let smoke_font_px = 16.0_f32;
        let layout = platform_text_sys.layout_line(
            sample,
            px(smoke_font_px),
            &[FontRun {
                len: sample.len(),
                font_id: fid,
            }],
        );
        let cjk_idx = sample
            .find('纯')
            .ok_or_else(|| anyhow::anyhow!("Sample string missing CJK character '纯'"))?;
        let digit_idx = sample
            .find('0')
            .ok_or_else(|| anyhow::anyhow!("Sample string missing digit '0'"))?;

        let mut cjk_glyph_nonzero_pixels = 0_usize;
        for (label, target_idx, is_cjk) in [
            ("ASCII 'V'", 0_usize, false),
            ("CJK '纯'", cjk_idx, true),
            ("digit '0'", digit_idx, false),
        ] {
            let (run_font_id, glyph_id) = layout
                .runs
                .iter()
                .find_map(|run| {
                    run.glyphs
                        .iter()
                        .find(|g| g.index == target_idx)
                        .map(|g| (run.font_id, g.id))
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Shaped line missing glyph for {label} at byte offset {target_idx}"
                    )
                })?;

            let params = RenderGlyphParams {
                font_id: run_font_id,
                glyph_id,
                font_size: px(smoke_font_px),
                subpixel_variant: point(0, 0),
                scale_factor: 2.0,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = platform_text_sys.glyph_raster_bounds(&params)?;
            if bounds.size.width.0 <= 0 || bounds.size.height.0 <= 0 {
                bail!(
                    "Empty glyph raster bounds for {label}: {}×{}",
                    bounds.size.width.0,
                    bounds.size.height.0
                );
            }
            let (bmp_size, pixels) = platform_text_sys.rasterize_glyph(&params, bounds)?;
            if bmp_size.width.0 <= 0 || bmp_size.height.0 <= 0 {
                bail!(
                    "Empty rasterized bitmap for {label}: {}×{}",
                    bmp_size.width.0,
                    bmp_size.height.0
                );
            }
            let nonzero = pixels.iter().filter(|&&alpha| alpha > 0).count();
            if nonzero == 0 {
                bail!("Rasterized glyph for {label} has 0 non-zero alpha pixels");
            }
            if is_cjk {
                cjk_glyph_nonzero_pixels = nonzero;
            }
        }
        let glyph_rasterization_verified = cjk_glyph_nonzero_pixels > 0;

        let hardware_metal_device = query_coreai_hardware_status()
            .map(|h| h.metal_device)
            .unwrap_or_else(|_| "Headless / Software Fallback".to_string());

        Ok(SmokeTestReport {
            status: "ok".to_string(),
            app: "viva-app".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            timeline_errors,
            timeline_warnings,
            effects_catalog_count: effects_cat.len(),
            coreai_models_count: models_cat.len(),
            frame_width: frame.width,
            frame_height: frame.height,
            bgra_bytes: bgra_slice.len(),
            render_image_frames,
            bgra_channel_swap_verified,
            text_system_font_count,
            glyph_rasterization_verified,
            cjk_glyph_nonzero_pixels,
            hardware_metal_device,
            bundle_hash: doc.seal_bundle_hash(),
        })
    })();

    let _ = std::fs::remove_dir_all(&tmp_root);
    result
}

/// Computes a Nyquist-oversampled playback tick interval (`1 / (fps * 2)`) for `fps` clamped to
/// `[12, 120]`, ensuring frame-exact stepping at 24/30/60fps without 23.8 Hz judder (Issue #26).
pub fn frame_aligned_tick_interval(fps: u32) -> Duration {
    let clamped = fps.clamp(12, 120) as f64;
    Duration::from_secs_f64(1.0 / (clamped * 2.0))
}

/// Computes full-resolution Retina preview canvas dimensions preserving the active sequence
/// aspect ratio up to a `1920px` max edge capped at the sequence's native resolution
/// (e.g. `1920×1080 -> 1920×1080`, `1080×1920 -> 1080×1920`, `3840×2160 -> 1920×1080`).
pub fn preview_dimensions_for_doc(doc: &TimelineDocument) -> (u32, u32) {
    preview_dimensions_with_max_edge(doc, 1920)
}

/// Computes interactive scrubbing/dragging preview dimensions capped at `1280px` max edge
/// (e.g. `1920×1080 -> 1280×720`) for ultra-responsive live drag feedback before settling to
/// full native [`preview_dimensions_for_doc`] on release.
pub fn preview_dimensions_interactive_for_doc(doc: &TimelineDocument) -> (u32, u32) {
    preview_dimensions_with_max_edge(doc, 1280)
}

fn preview_dimensions_with_max_edge(doc: &TimelineDocument, max_edge_cap: u32) -> (u32, u32) {
    let w = doc.width.max(1) as f64;
    let h = doc.height.max(1) as f64;
    let native_edge = doc.width.max(doc.height).clamp(256, max_edge_cap);
    let edge = native_edge as f64;
    let aspect = w / h;
    let (pw, ph) = if aspect >= 1.0 {
        (edge, (edge / aspect).round())
    } else {
        ((edge * aspect).round(), edge)
    };
    let even_w = ((pw as u32).clamp(256, max_edge_cap) / 2) * 2;
    let even_h = ((ph as u32).clamp(256, max_edge_cap) / 2) * 2;
    (even_w.max(256), even_h.max(256))
}

/// Resolves the target workspace directory for `NewProjectInFolder`:
/// if `chosen_dir` already contains `source/flova.html` or any entries, creates a clean
/// `viva-project-<timestamp>` subfolder so existing user files are never overwritten;
/// otherwise initializes directly inside `chosen_dir`.
pub fn resolve_new_project_target_dir(chosen_dir: &Path) -> PathBuf {
    let has_flova = chosen_dir.join("source").join("flova.html").exists();
    let has_entries = std::fs::read_dir(chosen_dir)
        .ok()
        .and_then(|mut it| it.next())
        .is_some();
    if has_flova || has_entries {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let base = chosen_dir.join(format!("viva-project-{ts}"));
        if !base.exists() {
            return base;
        }
        for suffix in 2..1000 {
            let cand = chosen_dir.join(format!("viva-project-{ts}-{suffix}"));
            if !cand.exists() {
                return cand;
            }
        }
        base
    } else {
        chosen_dir.to_path_buf()
    }
}

/// Deterministic lightweight procedural 24-bucket waveform peak fallback when a media file is
/// synthetic or does not exist on disk yet.
pub fn procedural_waveform_peaks(seed_key: &str, bucket_count: usize) -> Vec<f32> {
    let count = bucket_count.max(1);
    let mut hash = 0x811C_9DC5_u32;
    for b in seed_key.as_bytes() {
        hash ^= u32::from(*b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let phase = i as f32 / count as f32;
        hash = hash.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let rand01 = ((hash >> 16) as f32) / 65535.0;
        let env = 0.35 + 0.45 * (phase * std::f32::consts::PI).sin().abs();
        let val = (env * (0.45 + 0.55 * rand01)).clamp(0.12, 0.96);
        out.push(val);
    }
    out
}

/// Extracts `(total_duration_sec, peak_buckets)` via macOS `AVAssetReader` + `Accelerate`
/// (`extract_audio_waveform_and_loudness`), gracefully falling back to `(0.0, procedural_peaks)`
/// when the media file does not exist on disk yet.
pub fn extract_or_fallback_waveform_with_duration(
    src: &str,
    project_root: Option<&Path>,
    bucket_count: usize,
) -> (f64, Vec<f32>) {
    let count = bucket_count.max(1);
    if let Some(resolved) = resolve_media_path(src, project_root)
        && resolved.is_file()
        && let Ok(wf) = extract_audio_waveform_and_loudness(&resolved, count)
        && !wf.buckets.is_empty()
    {
        let total_dur = if wf.duration_sec.is_finite() && wf.duration_sec > 0.0 {
            wf.duration_sec
        } else {
            wf.buckets.last().map(|b| b.end_sec).unwrap_or(0.0).max(0.0)
        };
        let peaks = wf
            .buckets
            .iter()
            .map(|b| b.peak_norm.clamp(0.08, 1.0))
            .collect();
        return (total_dur, peaks);
    }
    (0.0, procedural_waveform_peaks(src, count))
}

/// Extracts `bucket_count` normalized audio peak bars via macOS `AVAssetReader` + `Accelerate`
/// (`extract_audio_waveform_and_loudness`), gracefully falling back to deterministic procedural
/// peaks when the media file does not exist on disk yet.
#[cfg_attr(not(test), allow(dead_code))]
pub fn extract_or_fallback_waveform_peaks(
    src: &str,
    project_root: Option<&Path>,
    bucket_count: usize,
) -> Vec<f32> {
    extract_or_fallback_waveform_with_duration(src, project_root, bucket_count).1
}

/// Maps a clip's local source audio span `[media_start, media_start + consumed_duration]` onto
/// `[0.0, total_duration_sec]` and resamples that exact sub-window of `peaks` into `out_bars`
/// display bars so trimmed or split clips display their true local audio waveform (Issue #48).
pub fn slice_waveform_bars_for_clip(
    total_duration_sec: f64,
    peaks: &[f32],
    media_start: f64,
    consumed_duration: f64,
    out_bars: usize,
) -> Vec<f32> {
    let n_out = out_bars.max(1);
    if peaks.is_empty() {
        return vec![0.25; n_out];
    }
    let n_in = peaks.len();

    let (u0, u1) = if total_duration_sec.is_finite()
        && total_duration_sec > 1e-6
        && consumed_duration.is_finite()
        && consumed_duration > 1e-6
    {
        let ms = if media_start.is_finite() {
            media_start.max(0.0)
        } else {
            0.0
        };
        let start_frac = (ms / total_duration_sec).clamp(0.0, 1.0);
        let end_frac = ((ms + consumed_duration) / total_duration_sec).clamp(start_frac, 1.0);
        (start_frac, end_frac)
    } else {
        (0.0, 1.0)
    };

    let mut out = Vec::with_capacity(n_out);
    let span = u1 - u0;
    for i in 0..n_out {
        let bar_u0 = u0 + span * (i as f64 / n_out as f64);
        let bar_u1 = u0 + span * ((i + 1) as f64 / n_out as f64);
        let f0 = (bar_u0 * n_in as f64).clamp(0.0, n_in as f64);
        let f1 = (bar_u1 * n_in as f64).clamp(f0, n_in as f64);

        let val = if f1 <= f0 + 1e-9 {
            let idx = (f0.floor() as usize).min(n_in - 1);
            peaks[idx]
        } else {
            let idx0 = ((f0 + 1e-9).floor() as usize).min(n_in - 1);
            let idx1_excl = ((f1 - 1e-9).ceil() as usize).clamp(idx0 + 1, n_in);
            let mut max_peak = 0.0_f32;
            for &p in &peaks[idx0..idx1_excl] {
                if p.is_finite() && p > max_peak {
                    max_peak = p;
                }
            }
            max_peak
        };
        let clamped = if val.is_finite() {
            val.clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(clamped);
    }
    out
}

/// Builds a trimmed sub-window [`TimelineDocument`] covering
/// `[window_start_sec, (window_start_sec + window_duration_sec).min(doc.duration)]`, shifting all
/// overlapping audible clips, ducking spans, speed curves, volume envelopes, and audio crossfades
/// by `-window_start_sec` so long timelines mix only an immediate `<= 15s` chunk in `< 25 ms`
/// before audio playback begins (Issue #26 / #48).
pub fn build_audio_preview_window_doc(
    doc: &TimelineDocument,
    window_start_sec: f64,
    window_duration_sec: f64,
) -> TimelineDocument {
    let doc_dur = if doc.duration.is_finite() {
        doc.duration.max(0.0)
    } else {
        0.0
    };
    let win_start = if window_start_sec.is_finite() {
        window_start_sec.clamp(0.0, doc_dur)
    } else {
        0.0
    };
    let win_len_req = if window_duration_sec.is_finite() {
        window_duration_sec.max(0.1)
    } else {
        AUDIO_PREVIEW_WINDOW_SEC
    };
    let win_end = (win_start + win_len_req).min(doc_dur);
    let actual_len = (win_end - win_start).max(0.0);

    let mut tracks = Vec::new();
    let mut active_clip_ids: HashSet<String> = HashSet::new();

    for track in &doc.tracks {
        if track.muted {
            continue;
        }
        let mut shifted_clips = Vec::new();
        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 || clip.volume.unwrap_or(1.0) <= 1e-4 {
                continue;
            }
            if !matches!(
                clip.kind,
                ClipKind::Audio { .. } | ClipKind::Video { muted: false, .. }
            ) {
                continue;
            }
            let c_start = clip.start.max(0.0);
            let c_end = c_start + clip.duration;
            let ov_start = c_start.max(win_start);
            let ov_end = c_end.min(win_end);
            if ov_end <= ov_start + 1e-6 {
                continue;
            }

            let trim_head = (ov_start - c_start).max(0.0);
            let trim_tail = (c_end - ov_end).max(0.0);
            let new_dur = (ov_end - ov_start).max(0.0);

            let mut shifted = clip.clone();
            shifted.start = (ov_start - win_start).max(0.0);
            shifted.duration = new_dur;
            if trim_head > 1e-6 || new_dur + 1e-6 < clip.duration {
                slice_clip_curves_for_subspan(clip, &mut shifted, trim_head, new_dur);
            }
            if trim_head > 1e-6
                && let Some(fi) = shifted.fade_in
            {
                let rem = fi - trim_head;
                shifted.fade_in = if rem > 1e-4 { Some(rem) } else { None };
            }
            if trim_tail > 1e-6
                && let Some(fo) = shifted.fade_out
            {
                let rem = fo - trim_tail;
                shifted.fade_out = if rem > 1e-4 { Some(rem) } else { None };
            }

            active_clip_ids.insert(shifted.id.clone());
            shifted_clips.push(shifted);
        }

        if shifted_clips.is_empty() {
            continue;
        }

        let shifted_ducks: Vec<VoiceDuckSpan> = track
            .duck_spans
            .iter()
            .filter_map(|d| {
                let ds = d.start.max(win_start);
                let de = d.end.min(win_end);
                if de > ds + 1e-6 {
                    Some(VoiceDuckSpan {
                        start: (ds - win_start).max(0.0),
                        end: (de - win_start).min(actual_len),
                        gain: d.gain,
                    })
                } else {
                    None
                }
            })
            .collect();

        tracks.push(Track {
            id: track.id.clone(),
            name: track.name.clone(),
            hidden: track.hidden,
            muted: false,
            locked: track.locked,
            duck_spans: shifted_ducks,
            clips: shifted_clips,
        });
    }

    let shifted_transitions = doc
        .transitions
        .iter()
        .filter(|tr| {
            tr.audio == "crossfade"
                && (active_clip_ids.contains(&tr.from) || active_clip_ids.contains(&tr.to))
                && tr.start + tr.duration > win_start + 1e-6
                && tr.start < win_end - 1e-6
        })
        .map(|tr| {
            let mut cloned = tr.clone();
            cloned.start -= win_start;
            cloned
        })
        .collect();

    TimelineDocument {
        id: doc.id.clone(),
        composition_id: doc.composition_id.clone(),
        title: doc.title.clone(),
        format_version: doc.format_version,
        fps: doc.fps,
        width: doc.width,
        height: doc.height,
        duration: actual_len,
        main_magnet_track_id: None,
        transitions: shifted_transitions,
        markers: vec![],
        tracks,
    }
}

/// Outcome of splitting a clip at a timeline timestamp via [`split_clip_in_doc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitClipOutcome {
    Split { right_clip_id: String },
    TrackLocked(String),
    OutOfRange,
    NotFound,
}

/// Splits `target_id` in `doc` at `split_sec`, slicing `speed_curve` (including `reverse`) and
/// `volume_envelope` and advancing `media_start`/`playback_start` via canonical
/// [`viva_timeline::slice_clip_curves_for_subspan`] (Issue #48).
pub fn split_clip_in_doc(
    doc: &mut TimelineDocument,
    target_id: &str,
    split_sec: f64,
) -> SplitClipOutcome {
    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|tr| tr.clips.iter().map(|c| c.id.clone()))
        .collect();

    for track in &mut doc.tracks {
        if let Some(pos) = track.clips.iter().position(|c| c.id == target_id) {
            if track.locked {
                return SplitClipOutcome::TrackLocked(track.name.clone());
            }
            let orig = track.clips[pos].clone();
            if split_sec > orig.start + 0.12 && split_sec < orig.end() - 0.12 {
                let left_dur = split_sec - orig.start;
                let right_dur = orig.end() - split_sec;

                let mut left = orig.clone();
                left.duration = left_dur;
                slice_clip_curves_for_subspan(&orig, &mut left, 0.0, left_dur);
                left.fade_in = left.fade_in.map(|f| f.min(left_dur));
                left.fade_out = None;

                let mut right = orig.clone();
                let mut idx = 2_usize;
                let mut new_id = format!("{}-part{idx}", orig.id);
                while !used_ids.insert(new_id.clone()) {
                    idx += 1;
                    new_id = format!("{}-part{idx}", orig.id);
                }
                right.id = new_id.clone();
                right.start = split_sec;
                right.duration = right_dur;
                slice_clip_curves_for_subspan(&orig, &mut right, left_dur, right_dur);
                right.fade_in = None;
                right.fade_out = right.fade_out.map(|f| f.min(right_dur));

                track.clips[pos] = left;
                track.clips.insert(pos + 1, right);
                return SplitClipOutcome::Split {
                    right_clip_id: new_id,
                };
            }
            return SplitClipOutcome::OutOfRange;
        }
    }

    SplitClipOutcome::NotFound
}

/// Loads `<project_root>/.viva/media-map.json` when present on disk; otherwise creates and
/// persists an empty `MediaMap::default()` (never injecting synthetic demo assets).
pub fn load_or_init_clean_media_map(project_root: &Path) -> MediaMap {
    let path = project_root.join(".viva").join("media-map.json");
    if let Ok(bytes) = std::fs::read(&path)
        && let Ok(map) = serde_json::from_slice::<MediaMap>(&bytes)
    {
        return map;
    }
    let empty = MediaMap::default();
    let _ = save_media_map(project_root, &empty);
    empty
}

/// Companion MediaMap snapshot path `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json`.
pub fn revision_media_map_snapshot_path(workspace_root: &Path, revision_id: &str) -> PathBuf {
    workspace_root
        .join(".viva")
        .join("revisions_mediamap")
        .join(format!("{revision_id}.json"))
}

fn write_file_atomic_cow(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot.json");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = path.with_file_name(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn files_share_inode(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else {
            return false;
        };
        ma.dev() == mb.dev() && ma.ino() == mb.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

/// Deterministic 64-bit FNV-1a fingerprint over `MediaMap` assets and observations so unchanged
/// revisions can hard-link the previous `.viva/revisions_mediamap/<rev>.json` in O(1) without
/// re-serializing pretty JSON on every timeline edit.
pub fn compute_media_map_fingerprint(map: &MediaMap) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn mix_bytes(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(FNV_PRIME);
        }
    }
    #[inline]
    fn mix_u64(h: &mut u64, v: u64) {
        mix_bytes(h, &v.to_le_bytes());
    }
    #[inline]
    fn mix_str(h: &mut u64, s: &str) {
        mix_u64(h, s.len() as u64);
        mix_bytes(h, s.as_bytes());
    }
    #[inline]
    fn mix_opt_u32(h: &mut u64, v: Option<u32>) {
        match v {
            Some(n) => {
                mix_bytes(h, &[1]);
                mix_bytes(h, &n.to_le_bytes());
            }
            None => mix_bytes(h, &[0]),
        }
    }
    #[inline]
    fn mix_opt_str(h: &mut u64, v: Option<&str>) {
        match v {
            Some(s) => {
                mix_bytes(h, &[1]);
                mix_str(h, s);
            }
            None => mix_bytes(h, &[0]),
        }
    }

    let mut h = FNV_OFFSET;
    mix_u64(&mut h, map.assets.len() as u64);
    for (key, asset) in &map.assets {
        mix_str(&mut h, key);
        mix_str(&mut h, &asset.asset_id);
        mix_str(&mut h, &asset.display_name);
        mix_str(&mut h, &asset.media_path);
        mix_u64(&mut h, asset.duration_sec.to_bits());
        mix_opt_u32(&mut h, asset.width);
        mix_opt_u32(&mut h, asset.height);

        mix_u64(&mut h, asset.words.len() as u64);
        for w in &asset.words {
            mix_str(&mut h, &w.word_id);
            mix_str(&mut h, &w.text);
            mix_u64(&mut h, w.start_sec.to_bits());
            mix_u64(&mut h, w.end_sec.to_bits());
            mix_bytes(&mut h, &w.confidence.to_bits().to_le_bytes());
        }

        mix_u64(&mut h, asset.analyzed_spans.len() as u64);
        for sp in &asset.analyzed_spans {
            mix_str(&mut h, &sp.analysis_key);
            mix_str(&mut h, &sp.model_id);
            mix_u64(&mut h, sp.start_sec.to_bits());
            mix_u64(&mut h, sp.end_sec.to_bits());
            mix_bytes(&mut h, &[u8::from(sp.continuous)]);
        }

        mix_u64(&mut h, asset.issued_receipts.len() as u64);
        if !asset.issued_receipts.is_empty() {
            let mut receipts: Vec<&str> =
                asset.issued_receipts.iter().map(String::as_str).collect();
            receipts.sort_unstable();
            for r in receipts {
                mix_str(&mut h, r);
            }
        }
    }

    mix_u64(&mut h, map.observations.len() as u64);
    for obs in &map.observations {
        mix_str(&mut h, &obs.id);
        mix_str(&mut h, &obs.asset_id);
        mix_str(&mut h, &obs.analysis_key);
        mix_u64(&mut h, obs.start_sec.to_bits());
        mix_u64(&mut h, obs.end_sec.to_bits());
        mix_str(&mut h, &obs.text);
        mix_opt_str(&mut h, obs.speaker.as_deref());
        mix_opt_str(&mut h, obs.receipt_id.as_deref());
    }

    h
}

/// Persists `<workspace_root>/.viva/media-map.json` (when present on disk) to
/// `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json` atomically (COW-safe).
pub fn snapshot_media_map_from_disk(workspace_root: &Path, revision_id: &str) -> Result<bool> {
    let live_path = workspace_root.join(".viva").join("media-map.json");
    if !live_path.is_file() {
        return Ok(false);
    }
    let snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);
    let bytes = std::fs::read(&live_path)?;
    write_file_atomic_cow(&snap_path, &bytes)?;
    Ok(true)
}

/// Serializes an in-memory `MediaMap` directly into
/// `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json` atomically via `.tmp` + `rename`
/// so hard-linked prior revision snapshots are never mutated in place.
pub fn snapshot_media_map_value(
    workspace_root: &Path,
    revision_id: &str,
    media_map: &MediaMap,
) -> Result<()> {
    let snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);
    let json = serde_json::to_vec_pretty(media_map)?;
    write_file_atomic_cow(&snap_path, &json)?;
    Ok(())
}

/// O(1) deduplicated `MediaMap` snapshot: when `media_map`'s deterministic fingerprint matches
/// `last_snap` and the previous snapshot file exists on disk, hard-links the prior snapshot inode
/// into `<revision_id>.json` (falling back to atomic copy if hard-link fails) with zero JSON
/// serialization. Otherwise writes a fresh atomic COW snapshot via [`snapshot_media_map_value`].
pub fn snapshot_media_map_deduped(
    workspace_root: &Path,
    revision_id: &str,
    media_map: &MediaMap,
    last_snap: &mut Option<(u64, PathBuf)>,
) -> Result<()> {
    let fp = compute_media_map_fingerprint(media_map);
    let new_snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);

    if let Some((prev_fp, prev_path)) = last_snap.as_ref()
        && *prev_fp == fp
        && prev_path.is_file()
    {
        if prev_path == &new_snap_path {
            return Ok(());
        }
        if let Some(parent) = new_snap_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if new_snap_path.exists() {
            let _ = std::fs::remove_file(&new_snap_path);
        }
        if std::fs::hard_link(prev_path, &new_snap_path).is_err() {
            let bytes = std::fs::read(prev_path)?;
            write_file_atomic_cow(&new_snap_path, &bytes)?;
        }
        *last_snap = Some((fp, new_snap_path));
        return Ok(());
    }

    snapshot_media_map_value(workspace_root, revision_id, media_map)?;
    *last_snap = Some((fp, new_snap_path));
    Ok(())
}

/// Restores `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json` (if present) back onto
/// `<workspace_root>/.viva/media-map.json` atomically.
pub fn restore_media_map_snapshot(workspace_root: &Path, revision_id: &str) -> Result<bool> {
    let snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);
    if !snap_path.is_file() {
        return Ok(false);
    }
    let live_path = workspace_root.join(".viva").join("media-map.json");
    if let Some(parent) = live_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = std::fs::read(&snap_path)?;
    let tmp = live_path.with_extension("json.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &live_path)?;
    Ok(true)
}

/// Ensures the current head/baseline revision in `workspace` has a companion MediaMap snapshot
/// under `.viva/revisions_mediamap/<revision_id>.json`.
pub fn ensure_baseline_media_map_snapshot(
    workspace: &ProjectWorkspace,
    fallback_map: Option<&MediaMap>,
) -> Result<Option<String>> {
    let revs = workspace.list_revisions()?;
    let Some(head) = revs.last() else {
        return Ok(None);
    };
    let snap_path = revision_media_map_snapshot_path(&workspace.root, &head.revision_id);
    if !snap_path.is_file() {
        let copied = snapshot_media_map_from_disk(&workspace.root, &head.revision_id)?;
        if !copied && let Some(map) = fallback_map {
            snapshot_media_map_value(&workspace.root, &head.revision_id, map)?;
        }
    }
    Ok(Some(head.revision_id.clone()))
}

fn remove_media_map_snapshots(workspace_root: &Path, removed_revs: &[RevisionRecord]) {
    for rev in removed_revs {
        let snap = revision_media_map_snapshot_path(workspace_root, &rev.revision_id);
        let _ = std::fs::remove_file(snap);
    }
}

/// Commits `doc` to `workspace` while maintaining multi-step Undo/Redo history and companion
/// `.viva/revisions_mediamap/<revision_id>.json` snapshots (Issue #24 / #48):
/// 1. If `revision_cursor` points behind HEAD (`cursor < revs.len() - 1`), truncates the abandoned
///    future redo branch via `workspace.truncate_revisions_after(&revs[cursor].revision_id)` and
///    deletes the corresponding companion MediaMap snapshots.
/// 2. If `coalesce_key == Some((clip_id, param_name))` matches `last_param_edit` within `350 ms`,
///    coalesces onto the current head snapshot by truncating after `revs[len - 2]` before saving.
pub fn commit_workspace_revision(
    workspace: &ProjectWorkspace,
    doc: &TimelineDocument,
    msg: &str,
    revision_cursor: &mut Option<usize>,
    last_param_edit: &mut Option<(String, String, Instant)>,
    coalesce_key: Option<(&str, &str)>,
    now: Instant,
) -> Result<RevisionRecord> {
    let mut revs = workspace.list_revisions()?;

    // 1. Branch truncation when editing from an earlier undone revision
    if let Some(cursor) = *revision_cursor
        && !revs.is_empty()
    {
        let clamped_cursor = cursor.min(revs.len() - 1);
        if clamped_cursor + 1 < revs.len() {
            let truncated = revs[clamped_cursor + 1..].to_vec();
            let _ = workspace.truncate_revisions_after(&revs[clamped_cursor].revision_id);
            remove_media_map_snapshots(&workspace.root, &truncated);
            revs.truncate(clamped_cursor + 1);
            *last_param_edit = None;
        }
    }

    // 2. Parameter stepper / slider debounce coalescing within 350 ms
    if let Some((clip_id, param_name)) = coalesce_key {
        let should_coalesce = matches!(
            last_param_edit.as_ref(),
            Some((prev_clip, prev_param, prev_time))
                if prev_clip == clip_id
                    && prev_param == param_name
                    && now.saturating_duration_since(*prev_time)
                        <= Duration::from_millis(PARAM_COALESCE_WINDOW_MS)
        );
        if should_coalesce && revs.len() >= 2 {
            let keep_prev_id = &revs[revs.len() - 2].revision_id;
            let truncated = revs[revs.len() - 1..].to_vec();
            let _ = workspace.truncate_revisions_after(keep_prev_id);
            remove_media_map_snapshots(&workspace.root, &truncated);
            revs.pop();
        }
        *last_param_edit = Some((clip_id.to_string(), param_name.to_string(), now));
    } else {
        *last_param_edit = None;
    }

    let rec = workspace.write_active_timeline(doc, msg)?;
    let _ = snapshot_media_map_from_disk(&workspace.root, &rec.revision_id);
    let new_head_idx = revs.len();
    *revision_cursor = Some(new_head_idx);
    Ok(rec)
}

/// Steps `revision_cursor` backward by 1 revision (all the way to index `0`) and restores both the
/// timeline snapshot and companion `.viva/media-map.json` snapshot (when present) onto disk and
/// into memory. Returns `Ok(None)` when already at the initial revision.
pub fn undo_workspace_revision(
    workspace: &ProjectWorkspace,
    revision_cursor: &mut Option<usize>,
    last_param_edit: &mut Option<(String, String, Instant)>,
) -> Result<Option<(TimelineDocument, RevisionRecord, usize, usize)>> {
    let revs = workspace.list_revisions()?;
    if revs.is_empty() {
        *revision_cursor = None;
        *last_param_edit = None;
        return Ok(None);
    }
    let cur = revision_cursor
        .unwrap_or(revs.len() - 1)
        .min(revs.len() - 1);
    if cur == 0 {
        *revision_cursor = Some(0);
        *last_param_edit = None;
        return Ok(None);
    }
    let target_idx = cur - 1;
    let target = revs[target_idx].clone();
    let restored = workspace.restore_revision(&target.revision_id)?;
    let _ = restore_media_map_snapshot(&workspace.root, &target.revision_id);
    *revision_cursor = Some(target_idx);
    *last_param_edit = None;
    Ok(Some((restored, target, target_idx, revs.len())))
}

/// Steps `revision_cursor` forward by 1 revision (up to `revs.len() - 1`) and restores both the
/// timeline snapshot and companion `.viva/media-map.json` snapshot (when present) onto disk and
/// into memory. Returns `Ok(None)` when already at the latest revision.
pub fn redo_workspace_revision(
    workspace: &ProjectWorkspace,
    revision_cursor: &mut Option<usize>,
    last_param_edit: &mut Option<(String, String, Instant)>,
) -> Result<Option<(TimelineDocument, RevisionRecord, usize, usize)>> {
    let revs = workspace.list_revisions()?;
    if revs.is_empty() {
        *revision_cursor = None;
        *last_param_edit = None;
        return Ok(None);
    }
    let cur = revision_cursor
        .unwrap_or(revs.len() - 1)
        .min(revs.len() - 1);
    if cur + 1 >= revs.len() {
        *revision_cursor = Some(revs.len() - 1);
        *last_param_edit = None;
        return Ok(None);
    }
    let target_idx = cur + 1;
    let target = revs[target_idx].clone();
    let restored = workspace.restore_revision(&target.revision_id)?;
    let _ = restore_media_map_snapshot(&workspace.root, &target.revision_id);
    *revision_cursor = Some(target_idx);
    *last_param_edit = None;
    Ok(Some((restored, target, target_idx, revs.len())))
}

/// Outcome of applying an effect or two-input transition onto a selected clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyEffectOutcome {
    EffectAdded {
        clip_id: String,
    },
    TransitionUpserted {
        from_clip_id: String,
        to_clip_id: String,
        transition_id: String,
    },
    TrackLocked(String),
    VisualEffectOnAudio {
        clip_id: String,
    },
    TransitionNeedsNeighbor {
        clip_id: String,
    },
    TransitionOnAudio {
        clip_id: String,
    },
    ClipNotFound,
    UnknownEffect,
}

/// Applies `effect_id` to `clip_id` inside `doc`, routing `EffectCategory::TransitionTwoInput`
/// into `doc.transitions` against an adjacent clip on the same track and rejecting non-AudioDsp
/// visual effects/transitions on audio-only clips to prevent `FC2305`.
pub fn apply_effect_or_transition_to_clip(
    doc: &mut TimelineDocument,
    clip_id: &str,
    effect_id: &str,
) -> ApplyEffectOutcome {
    let Some(manifest) = global_catalog().get(effect_id) else {
        return ApplyEffectOutcome::UnknownEffect;
    };
    let mut default_params = BTreeMap::new();
    for p in &manifest.params {
        default_params.insert(p.name.clone(), default_param_value(&p.kind));
    }

    let found = doc.tracks.iter().enumerate().find_map(|(t_idx, tr)| {
        tr.clips
            .iter()
            .position(|c| c.id == clip_id)
            .map(|c_idx| (t_idx, c_idx))
    });
    let Some((track_idx, clip_idx)) = found else {
        return ApplyEffectOutcome::ClipNotFound;
    };

    if doc.tracks[track_idx].locked {
        return ApplyEffectOutcome::TrackLocked(doc.tracks[track_idx].name.clone());
    }

    if manifest.category == EffectCategory::TransitionTwoInput {
        let track = &doc.tracks[track_idx];
        if matches!(track.clips[clip_idx].kind, ClipKind::Audio { .. }) {
            return ApplyEffectOutcome::TransitionOnAudio {
                clip_id: clip_id.to_string(),
            };
        }

        let (from_idx, to_idx) = if clip_idx + 1 < track.clips.len() {
            (clip_idx, clip_idx + 1)
        } else if let Some(prev_idx) = clip_idx.checked_sub(1) {
            (prev_idx, clip_idx)
        } else {
            return ApplyEffectOutcome::TransitionNeedsNeighbor {
                clip_id: clip_id.to_string(),
            };
        };

        let from_clip = &track.clips[from_idx];
        let to_clip = &track.clips[to_idx];
        if matches!(from_clip.kind, ClipKind::Audio { .. })
            || matches!(to_clip.kind, ClipKind::Audio { .. })
        {
            return ApplyEffectOutcome::TransitionOnAudio {
                clip_id: clip_id.to_string(),
            };
        }

        let from_id = from_clip.id.clone();
        let to_id = to_clip.id.clone();
        let duration = 0.5_f64;
        let start = (from_clip.end() - duration * 0.5).max(0.0);

        if let Some(existing) = doc.transitions.iter_mut().find(|tr| {
            (tr.from == from_id && tr.to == to_id) || (tr.from == to_id && tr.to == from_id)
        }) {
            existing.from = from_id.clone();
            existing.to = to_id.clone();
            existing.transition_type = effect_id.to_string();
            existing.start = start;
            existing.duration = duration;
            existing.params = default_params;
            return ApplyEffectOutcome::TransitionUpserted {
                from_clip_id: from_id,
                to_clip_id: to_id,
                transition_id: existing.id.clone(),
            };
        }

        let existing_ids: HashSet<&str> = doc.transitions.iter().map(|t| t.id.as_str()).collect();
        let base_id = format!("tr-{from_id}-{to_id}");
        let mut tr_id = base_id.clone();
        let mut suffix = 2_usize;
        while existing_ids.contains(tr_id.as_str()) {
            tr_id = format!("{base_id}-{suffix}");
            suffix += 1;
        }

        doc.transitions.push(TransitionItem {
            id: tr_id.clone(),
            from: from_id.clone(),
            to: to_id.clone(),
            transition_type: effect_id.to_string(),
            start,
            duration,
            params: default_params,
            audio: "none".to_string(),
        });

        return ApplyEffectOutcome::TransitionUpserted {
            from_clip_id: from_id,
            to_clip_id: to_id,
            transition_id: tr_id,
        };
    }

    let clip = &mut doc.tracks[track_idx].clips[clip_idx];
    if matches!(clip.kind, ClipKind::Audio { .. }) && manifest.category != EffectCategory::AudioDsp
    {
        return ApplyEffectOutcome::VisualEffectOnAudio {
            clip_id: clip_id.to_string(),
        };
    }

    clip.effects.push(EffectInstance {
        id: format!("fx-{}", clip.effects.len() + 1),
        effect_type: effect_id.to_string(),
        enabled: true,
        params: default_params,
    });
    ApplyEffectOutcome::EffectAdded {
        clip_id: clip_id.to_string(),
    }
}

/// Returns `true` only when a completed background job still belongs to the active generation
/// and was not cancelled.
pub fn should_accept_bg_job_completion(
    current_generation: u64,
    job_generation: u64,
    cancelled: bool,
) -> bool {
    current_generation == job_generation && !cancelled
}

/// Persists `media_map` to disk only when `cancel_flag` has not been triggered.
pub fn save_media_map_if_not_cancelled(
    workspace_root: &Path,
    media_map: &MediaMap,
    cancel_flag: &AtomicBool,
) -> Result<bool> {
    if cancel_flag.load(Ordering::Relaxed) {
        return Ok(false);
    }
    save_media_map(workspace_root, media_map)?;
    Ok(true)
}

/// Synchronizes `ChangeCardEntry::restored` flags with the current `revision_cursor` after
/// undo, redo, or branch truncation.
pub fn sync_change_cards_restored_for_cursor(
    change_cards: &mut [crate::ui::chat::ChangeCardEntry],
    revisions: &[RevisionRecord],
    cursor_idx: usize,
) {
    for card in change_cards {
        if let Some(ref post_id) = card.post_revision_id {
            match revisions.iter().position(|r| &r.revision_id == post_id) {
                Some(post_idx) => {
                    card.restored = post_idx > cursor_idx;
                }
                None => {
                    card.restored = true;
                }
            }
        } else if let Some(ref pre_id) = card.pre_revision_id {
            match revisions.iter().position(|r| &r.revision_id == pre_id) {
                Some(pre_idx) => {
                    card.restored = pre_idx >= cursor_idx;
                }
                None => {
                    card.restored = true;
                }
            }
        }
    }
}

struct PreviewJob {
    seq: u64,
    doc: TimelineDocument,
    playhead_sec: f64,
    width: u32,
    height: u32,
    project_root: PathBuf,
    compositor: Arc<RouteCCompositor>,
}

/// Latest-Wins single-slot coordinator for non-blocking background preview rendering.
pub(crate) struct PreviewAsyncCoordinator {
    pending_job: Mutex<Option<PreviewJob>>,
    worker_running: AtomicBool,
    next_seq: AtomicU64,
    applied_seq: AtomicU64,
}

impl PreviewAsyncCoordinator {
    fn new() -> Self {
        Self {
            pending_job: Mutex::new(None),
            worker_running: AtomicBool::new(false),
            next_seq: AtomicU64::new(0),
            applied_seq: AtomicU64::new(0),
        }
    }
}

/// Queues `img` for `window.drop_image(...)` Metal texture reclamation unless it is still actively
/// referenced by any live UI image slot or already queued.
pub(crate) fn enqueue_drop_image_guarded(
    pending: &mut Vec<Arc<RenderImage>>,
    img: Arc<RenderImage>,
    preview_image: &Arc<RenderImage>,
    compare_before_image: Option<&Arc<RenderImage>>,
    source_monitor_frame: Option<&Arc<RenderImage>>,
    asset_thumbs: &HashMap<String, Arc<RenderImage>>,
) -> bool {
    if Arc::ptr_eq(preview_image, &img)
        || compare_before_image.is_some_and(|c| Arc::ptr_eq(c, &img))
        || source_monitor_frame.is_some_and(|f| Arc::ptr_eq(f, &img))
        || asset_thumbs.values().any(|t| Arc::ptr_eq(t, &img))
        || pending.iter().any(|p| Arc::ptr_eq(p, &img))
    {
        return false;
    }
    pending.push(img);
    true
}

pub struct VivaWorkbench {
    pub workspace: ProjectWorkspace,
    pub doc: TimelineDocument,
    pub media_map: MediaMap,
    pub compositor: Arc<RouteCCompositor>,
    pub hardware: Option<CoreAiHardwareStatus>,

    pub focus_handle: FocusHandle,

    pub left_tab: LeftTab,
    pub playhead_sec: f64,
    pub is_playing: bool,
    pub(crate) playback_generation: u64,
    pub show_safe_zones: bool,
    pub timeline_px_per_sec: f32,
    pub selected_clip_id: Option<String>,

    /// Multi-step Undo/Redo cursor index into `workspace.list_revisions()` (Issue #24).
    pub(crate) revision_cursor: Option<usize>,
    /// In-memory revision list cache avoiding `read_dir` + JSON parsing on every commit.
    pub(crate) cached_revisions: Option<Vec<RevisionRecord>>,
    /// Tracks `(media_map_fingerprint, snapshot_path)` for O(1) hard-link snapshot dedup.
    pub(crate) last_media_map_snap: Option<(u64, PathBuf)>,
    /// Tracks `(clip_id, param_name, last_edit_time)` for 350 ms parameter coalescing (Issue #24).
    pub(crate) last_param_edit: Option<(String, String, Instant)>,

    /// Active project sequences parsed from `source/flova.html` (Issue #25).
    pub sequences: Vec<SequenceEntry>,
    /// Cached `(total_duration_sec, high_res_peaks_128)` keyed by media `src` path (Issue #25 / #48).
    pub(crate) waveform_cache: HashMap<String, (f64, Vec<f32>)>,
    pub(crate) waveform_pending: HashSet<String>,

    pub ruler_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub(crate) is_scrubbing: bool,
    pub(crate) timeline_drag: Option<TimelineDragState>,
    pub(crate) active_slider_drag: Option<ParamSliderDragState>,

    pub preview_image: Arc<RenderImage>,
    pub(crate) pending_dropped_images: Vec<Arc<RenderImage>>,
    pub(crate) preview_async: Arc<PreviewAsyncCoordinator>,

    pub last_qa: Option<QaReport>,
    pub status_banner: String,
    pub(crate) background_job_busy: bool,
    pub(crate) active_coreai_model: Option<String>,
    pub(crate) ai_job_generation: u64,
    pub(crate) bg_cancel_flag: Option<Arc<AtomicBool>>,
    pub(crate) active_bg_task: Option<String>,
    /// Queued toast notifications `(level: 0=info, 1=success, 2=warning, 3=error, message)`
    /// flushed on the next render frame.
    pub(crate) pending_toasts: Vec<(u8, String)>,
    /// Defers focusing `drawers_ui.effects_input` until the first frame after `⌘F` opens the drawer.
    pub(crate) pending_focus_effects_search: bool,

    pub acp_agents: Vec<AcpAgentDescriptor>,
    pub selected_acp_idx: usize,
    pub acp_permission_mode: PermissionMode,
    pub resolved_viva_cli: Option<PathBuf>,
    pub(crate) acp_busy: bool,
    pub(crate) acp_bridge: PersistentAcpBridge,
    pub(crate) active_cancel_handle: Option<AcpCancelHandle>,
    pub(crate) active_acp_session_id: Option<String>,
    pub(crate) transcribing_asset_id: Option<String>,
    pub chat: ChatComposerState,
    pub shell: ShellState,
    pub chat_ui: crate::ui::chat::ChatUiState,
    pub drawers_ui: crate::ui::drawers::DrawersUiState,
    pub palette_ui: crate::ui::palette::PaletteState,
    pub timeline_ui: crate::ui::timeline::TimelineUiState,
    pub inspector_ui: crate::ui::inspector::InspectorUiState,
    pub export_ui: ExportModalState,
    pub(crate) window_bounds_sub: Option<gpui::Subscription>,
}

impl Drop for VivaWorkbench {
    fn drop(&mut self) {
        let _ = audio_player_stop();
    }
}

/// Returns `true` when `doc` contains at least one enabled audible `<audio>` or unmuted `<video>`
/// clip on a non-muted track.
pub fn timeline_has_audible_clips(doc: &TimelineDocument) -> bool {
    doc.tracks.iter().any(|track| {
        !track.muted
            && track.clips.iter().any(|clip| {
                if clip.disabled || clip.duration <= 0.0 || clip.volume.unwrap_or(1.0) <= 1e-4 {
                    return false;
                }
                matches!(
                    clip.kind,
                    ClipKind::Audio { .. } | ClipKind::Video { muted: false, .. }
                )
            })
    })
}

impl Focusable for VivaWorkbench {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl VivaWorkbench {
    #[allow(dead_code)]
    pub fn new(project_root: PathBuf, cx: &mut Context<Self>) -> Self {
        Self::new_with_options(project_root, false, cx)
    }

    pub fn new_with_options(
        project_root: PathBuf,
        start_empty: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut wb = Self::new_inner(project_root, start_empty, false, cx);
        if wb.shell.persist_to_disk {
            let _ = viva_timeline::ensure_design_doc_exists(
                &wb.workspace.root,
                &wb.doc.title,
                &rust_i18n::locale(),
            );
            if !start_empty {
                wb.restore_project_workbench_state(None, cx);
            }
        }
        if !wb.shell.persist_to_disk || !wb.maybe_auto_resume_interrupted_turn(cx) {
            wb.warm_active_agent_config(cx);
        }
        wb
    }

    /// Constructs the main desktop [`VivaWorkbench`] bound to a live GPUI `Window`, observing
    /// multi-monitor window placement/fullscreen changes, flushing all state on window close,
    /// restoring per-project internal workbench state, and auto-resuming any interrupted turn.
    pub fn new_for_main_window(
        project_root: PathBuf,
        start_empty: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut wb = Self::new_inner(project_root, start_empty, false, cx);
        if wb.shell.persist_to_disk {
            let _ = viva_timeline::ensure_design_doc_exists(
                &wb.workspace.root,
                &wb.doc.title,
                &rust_i18n::locale(),
            );
            wb.shell.layout.record_opened_project(&wb.workspace.root);
            wb.shell.save_layout();
            cx.set_menus(crate::build_macos_menus_with_appearance(
                cx.viva_theme().appearance_override,
            ));
        }
        wb.attach_main_window(window, !start_empty, cx);
        wb
    }

    /// Attaches live window bounds/close observers to the main desktop window and optionally
    /// restores per-project internal state + auto-resumes any interrupted agent turn.
    pub(crate) fn attach_main_window(
        &mut self,
        window: &mut Window,
        restore_project_state: bool,
        cx: &mut Context<Self>,
    ) {
        let bounds_sub = cx.observe_window_bounds(window, |this, win, cx| {
            this.sync_window_placement(win, cx);
        });
        self.window_bounds_sub = Some(bounds_sub);

        let entity = cx.entity().downgrade();
        window.on_window_should_close(cx, move |win, app| {
            if let Some(wb) = entity.upgrade() {
                wb.update(app, |this, cx| {
                    this.flush_all_persistent_state(Some(win), cx);
                });
            }
            true
        });

        if self.shell.persist_to_disk {
            if restore_project_state {
                self.restore_project_workbench_state(Some(window), cx);
            }
            if !self.maybe_auto_resume_interrupted_turn(cx) {
                self.warm_active_agent_config(cx);
            }
        }
    }

    /// Persists the live window display ID, screen-local bounds, and fullscreen/maximized state.
    pub(crate) fn sync_window_placement(&mut self, window: &Window, cx: &App) {
        if !self.shell.persist_to_disk {
            return;
        }
        let next = crate::ui::shell::SavedWindowPlacement::from_gpui(
            window.window_bounds(),
            window.display(cx).map(|d| d.id()),
            self.shell.layout.window_placement,
            crate::DEFAULT_WINDOW_WIDTH_PX,
            crate::DEFAULT_WINDOW_HEIGHT_PX,
        );
        if self.shell.layout.window_placement != Some(next) {
            self.shell.layout.window_placement = Some(next);
            self.shell.save_layout();
        }
    }

    /// Captures all per-project internal editor state for atomic persistence to
    /// `<project_root>/.viva/workbench_state.json`.
    pub(crate) fn capture_project_workbench_state(
        &self,
        cx: &App,
    ) -> crate::ui::shell::PersistedWorkbenchState {
        let bottom_tab = match self.timeline_ui.active_tab {
            crate::ui::timeline::BottomPanelTab::Transcript => "transcript".to_string(),
            crate::ui::timeline::BottomPanelTab::Timeline => "timeline".to_string(),
        };
        let composer_draft = self
            .chat_ui
            .composer_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .or_else(|| self.chat_ui.pending_restored_composer_draft.clone())
            .unwrap_or_default();
        let active_session_id = (!self.chat_ui.active_session_id.trim().is_empty())
            .then(|| self.chat_ui.active_session_id.clone());

        crate::ui::shell::PersistedWorkbenchState {
            version: crate::ui::shell::WORKBENCH_STATE_VERSION,
            playhead_sec: self.playhead_sec,
            timeline_px_per_sec: self.timeline_px_per_sec,
            selected_clip_id: self.selected_clip_id.clone(),
            show_safe_zones: self.show_safe_zones,
            inspector_overlay_open: self.shell.inspector_overlay_open,
            bottom_tab,
            snap_enabled: self.timeline_ui.snap_enabled,
            show_change_highlights: self.timeline_ui.show_change_highlights,
            read_only_permission: matches!(self.acp_permission_mode, PermissionMode::ReadOnly),
            center_surface: crate::ui::shell::PersistedCenterSurface::from(
                &self.drawers_ui.active_center_surface,
            ),
            open_tab_ids: self.chat_ui.open_tab_ids.clone(),
            active_session_id,
            composer_draft,
        }
    }

    /// Saves per-project internal workbench state when disk persistence is enabled.
    pub(crate) fn persist_project_workbench_state(&self, cx: &App) {
        if !self.shell.persist_to_disk {
            return;
        }
        let snapshot = self.capture_project_workbench_state(cx);
        let _ = crate::ui::shell::save_project_workbench_state(&self.workspace.root, &snapshot);
    }

    /// Synchronously flushes window placement, global layout, active chat session (including any
    /// in-flight turn checkpoint), and per-project internal workbench state before close/quit or
    /// project switch.
    pub(crate) fn flush_all_persistent_state(&mut self, window: Option<&Window>, cx: &App) {
        if !self.shell.persist_to_disk {
            return;
        }
        if let Some(win) = window {
            self.sync_window_placement(win, cx);
        } else {
            self.shell.save_layout();
        }
        self.persist_active_chat_session();
        let detached_ids: Vec<String> = self.chat_ui.detached_sessions.keys().cloned().collect();
        for sid in detached_ids {
            self.persist_detached_session_slot(&sid);
        }
        self.persist_project_workbench_state(cx);
    }

    /// Restores per-project internal editor state from `<project_root>/.viva/workbench_state.json`
    /// (falling back to the latest saved chat session for existing projects without a state file).
    pub(crate) fn restore_project_workbench_state(
        &mut self,
        mut window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.ensure_chat_registry_and_sessions_loaded();
        let saved_wb = crate::ui::shell::load_project_workbench_state(&self.workspace.root);

        if let Some(st) = saved_wb {
            if st.playhead_sec.is_finite() {
                self.playhead_sec = st.playhead_sec.clamp(0.0, self.doc.duration.max(0.0));
            }
            if st.timeline_px_per_sec.is_finite() {
                self.timeline_px_per_sec = st.timeline_px_per_sec.clamp(
                    crate::ui::timeline::style::TIMELINE_MIN_PX_PER_SEC,
                    crate::ui::timeline::style::TIMELINE_MAX_PX_PER_SEC,
                );
            }
            self.selected_clip_id = st.selected_clip_id.filter(|cid| {
                self.doc
                    .tracks
                    .iter()
                    .flat_map(|t| t.clips.iter())
                    .any(|c| c.id == *cid)
            });
            self.show_safe_zones = st.show_safe_zones;
            self.shell.inspector_overlay_open =
                st.inspector_overlay_open && self.selected_clip_id.is_some();
            self.timeline_ui.active_tab = if st.bottom_tab == "transcript" {
                crate::ui::timeline::BottomPanelTab::Transcript
            } else {
                crate::ui::timeline::BottomPanelTab::Timeline
            };
            self.timeline_ui.snap_enabled = st.snap_enabled;
            self.timeline_ui.show_change_highlights = st.show_change_highlights;
            self.acp_permission_mode = if st.read_only_permission {
                PermissionMode::ReadOnly
            } else {
                PermissionMode::AutoApproveWorkspace
            };

            match st.center_surface {
                crate::ui::shell::PersistedCenterSurface::Composition => {
                    self.drawers_ui.active_center_surface =
                        crate::ui::drawers::CenterSurface::Composition;
                }
                crate::ui::shell::PersistedCenterSurface::AssetPreview { asset_id } => {
                    if self.media_map.assets.contains_key(&asset_id) {
                        self.open_asset_in_source_monitor(&asset_id, cx);
                    } else {
                        self.drawers_ui.active_center_surface =
                            crate::ui::drawers::CenterSurface::Composition;
                    }
                }
                crate::ui::shell::PersistedCenterSurface::DocumentEditor { rel_path } => {
                    if self.workspace.root.join(&rel_path).is_file() {
                        if let Some(win) = window.as_deref_mut() {
                            self.open_project_document(&rel_path, win, cx);
                        } else {
                            self.drawers_ui.active_center_surface =
                                crate::ui::drawers::CenterSurface::DocumentEditor { rel_path };
                        }
                    } else {
                        self.drawers_ui.active_center_surface =
                            crate::ui::drawers::CenterSurface::Composition;
                    }
                }
            }

            let mut valid_tabs: Vec<String> = Vec::new();
            for tab_id in st.open_tab_ids {
                if self.chat_ui.saved_sessions.iter().any(|s| s.id == tab_id)
                    && !valid_tabs.contains(&tab_id)
                {
                    valid_tabs.push(tab_id);
                }
            }
            let target_session_id = st
                .active_session_id
                .filter(|id| self.chat_ui.saved_sessions.iter().any(|s| s.id == *id))
                .or_else(|| valid_tabs.first().cloned())
                .or_else(|| self.chat_ui.saved_sessions.first().map(|s| s.id.clone()));

            if let Some(target_id) = target_session_id
                && let Some(target) = self
                    .chat_ui
                    .saved_sessions
                    .iter()
                    .find(|s| s.id == target_id)
                    .cloned()
            {
                self.apply_saved_session_to_active(&target);
                self.chat_ui.open_tab_ids = valid_tabs;
                self.chat_ui.ensure_active_tab_open();
            }

            if !st.composer_draft.is_empty() {
                if let (Some(state), Some(win)) = (self.chat_ui.composer_state.clone(), window) {
                    let draft = st.composer_draft;
                    state.update(cx, |s, cx| {
                        s.set_value(draft, win, cx);
                    });
                } else {
                    self.chat_ui.pending_restored_composer_draft = Some(st.composer_draft);
                }
            }

            self.refresh_preview();
        } else if let Some(latest) = self.chat_ui.saved_sessions.first().cloned() {
            self.apply_saved_session_to_active(&latest);
            self.chat_ui.open_tab_ids = vec![latest.id.clone()];
            self.chat_ui.ensure_active_tab_open();
        }
    }

    fn new_inner(
        project_root: PathBuf,
        start_empty: bool,
        seed_demo_if_new: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let project_title = if seed_demo_if_new {
            t!("shell.project.demo_title").into_owned()
        } else if crate::ui::shell::layout_store::is_scratch_or_demo_project_dir(&project_root)
            || crate::ui::shell::layout_store::is_auto_allocated_project_dir(&project_root)
        {
            t!("shell.project.untitled").into_owned()
        } else {
            project_root
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| t!("shell.project.untitled").into_owned())
        };
        let workspace = if seed_demo_if_new {
            ProjectWorkspace::init_or_open(&project_root, &project_title)
        } else {
            ProjectWorkspace::init_empty_or_open(&project_root, &project_title)
        }
        .expect("Failed to initialize Viva project workspace");
        let doc = workspace.load_active_timeline().unwrap_or_else(|_| {
            if seed_demo_if_new {
                TimelineDocument::default_demo(&project_title)
            } else {
                TimelineDocument::empty_default(&project_title)
            }
        });
        let initial_playhead = if doc.duration > 0.0 {
            1.2_f64.min(doc.duration)
        } else {
            0.0
        };
        let sequences = workspace
            .load_manifest()
            .map(|m| m.sequences)
            .unwrap_or_default();
        let initial_revisions = workspace.list_revisions().ok();
        let revision_cursor = initial_revisions
            .as_ref()
            .and_then(|revs| revs.len().checked_sub(1));
        let compositor = Arc::new(RouteCCompositor::new());
        let hardware = query_coreai_hardware_status().ok();
        let acp_agents = discover_acp_agents();
        let resolved_viva_cli = resolve_viva_cli_binary();

        let (pw, ph) = preview_dimensions_for_doc(&doc);
        let first_frame = compositor.render_frame(
            &doc,
            initial_playhead,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: false,
                project_root: Some(workspace.root.clone()),
            },
        );
        let preview_image = rgba_frame_into_gpui_image(first_frame);

        let device_name = hardware
            .as_ref()
            .map(|h| h.metal_device.as_str())
            .unwrap_or("Apple Silicon");
        let timeline_path = workspace.active_timeline_path().display().to_string();
        let mut initial_notes = vec![
            t!(
                "shell.status.init_ready",
                effects = ALL_328_EFFECT_IDS.len(),
                models = ALL_46_MODEL_IDS.len(),
                device = device_name
            )
            .into_owned(),
            t!(
                "shell.status.init_timeline_path",
                path = timeline_path.as_str()
            )
            .into_owned(),
        ];
        if acp_agents.is_empty() {
            initial_notes.push(t!("shell.status.init_no_agent").into_owned());
        } else {
            initial_notes.push(
                t!(
                    "shell.status.init_agents_found",
                    count = acp_agents.len(),
                    name = acp_agents[0].display_name.as_str()
                )
                .into_owned(),
            );
        }
        if let Some(ref cli) = resolved_viva_cli {
            let cli_str = cli.display().to_string();
            initial_notes
                .push(t!("shell.status.init_cli_ready", path = cli_str.as_str()).into_owned());
        }

        let media_map = if seed_demo_if_new {
            load_media_map(&workspace.root)
        } else {
            load_or_init_clean_media_map(&workspace.root)
        };
        let _ = ensure_baseline_media_map_snapshot(&workspace, Some(&media_map));
        let last_media_map_snap = initial_revisions
            .as_ref()
            .and_then(|revs| revs.last())
            .map(|head| revision_media_map_snapshot_path(&workspace.root, &head.revision_id))
            .filter(|p| p.is_file())
            .map(|p| (compute_media_map_fingerprint(&media_map), p));
        let initial_clip = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "shot-a")
            .or_else(|| doc.tracks.iter().flat_map(|t| t.clips.iter()).next())
            .map(|c| c.id.clone());

        let mut wb = Self {
            workspace,
            doc,
            media_map,
            compositor,
            hardware,
            focus_handle: cx.focus_handle(),
            left_tab: LeftTab::Assets,
            playhead_sec: initial_playhead,
            is_playing: false,
            playback_generation: 0,
            show_safe_zones: seed_demo_if_new,
            timeline_px_per_sec: 56.0,
            selected_clip_id: initial_clip,
            revision_cursor,
            cached_revisions: initial_revisions,
            last_media_map_snap,
            last_param_edit: None,
            sequences,
            waveform_cache: HashMap::new(),
            waveform_pending: HashSet::new(),
            ruler_bounds: Arc::new(Mutex::new(None)),
            is_scrubbing: false,
            timeline_drag: None,
            active_slider_drag: None,
            preview_image,
            pending_dropped_images: Vec::new(),
            preview_async: Arc::new(PreviewAsyncCoordinator::new()),
            last_qa: None,
            status_banner: String::new(),
            background_job_busy: false,
            active_coreai_model: None,
            ai_job_generation: 0,
            bg_cancel_flag: None,
            active_bg_task: None,
            pending_toasts: Vec::new(),
            pending_focus_effects_search: false,
            acp_agents,
            selected_acp_idx: 0,
            acp_permission_mode: PermissionMode::AutoApproveWorkspace,
            resolved_viva_cli,
            acp_busy: false,
            acp_bridge: PersistentAcpBridge::new(),
            active_cancel_handle: None,
            active_acp_session_id: None,
            transcribing_asset_id: None,
            chat: ChatComposerState::new(vec![]),
            shell: ShellState::load_with_diagnostics(initial_notes),
            chat_ui: crate::ui::chat::ChatUiState::default(),
            drawers_ui: crate::ui::drawers::DrawersUiState::default(),
            palette_ui: crate::ui::palette::PaletteState::default(),
            timeline_ui: crate::ui::timeline::TimelineUiState::default(),
            inspector_ui: crate::ui::inspector::InspectorUiState::default(),
            export_ui: ExportModalState::default(),
            window_bounds_sub: None,
        };
        wb.left_tab = LeftTab::from(wb.shell.layout.active_drawer);
        wb.timeline_ui.expanded = wb.shell.layout.bottom_expanded;
        wb.timeline_ui.auto_ingest_enabled = wb.shell.layout.auto_ingest_enabled;
        wb.chat_ui.mounted_agent_modal_at_root = true;
        wb.ensure_chat_registry_and_sessions_loaded();
        if start_empty {
            for tr in &mut wb.doc.tracks {
                tr.clips.clear();
            }
            wb.doc.transitions.clear();
            wb.doc.markers.clear();
            wb.doc.recompute_duration();
            wb.selected_clip_id = None;
            wb.playhead_sec = 0.0;
            wb.commit_doc(&t!("shell.status.new_empty_project"));
        } else {
            wb.playhead_sec = wb.playhead_sec.clamp(0.0, wb.doc.duration);
        }
        wb.refresh_missing_waveforms(cx);
        wb.refresh_asset_thumbnails(cx);
        wb
    }

    /// Constructs an isolated [`VivaWorkbench`] for integration and visual snapshot tests
    /// without inheriting persisted user layout dimensions or startup diagnostics.
    pub fn new_isolated_for_test(
        project_root: PathBuf,
        start_empty: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut wb = Self::new_inner(project_root, start_empty, true, cx);
        wb.shell.persist_to_disk = false;
        wb.shell.layout = crate::ui::shell::ShellLayoutState::default();
        wb.shell.diagnostics.clear();
        wb.left_tab = LeftTab::from(wb.shell.layout.active_drawer);
        wb.timeline_ui.expanded = wb.shell.layout.bottom_expanded;
        wb.timeline_ui.auto_ingest_enabled = false;
        wb.status_banner.clear();
        wb
    }

    /// Pins machine-dependent UI chrome (Metal GPU name, installed local ACP agents, `viva` CLI
    /// presence, and shell layout dimensions) to deterministic values so visual snapshot tests
    /// match across local Apple Silicon Macs and GitHub Actions macOS runners.
    pub fn apply_deterministic_snapshot_env(&mut self) {
        self.shell.persist_to_disk = false;
        self.shell.settings_open = false;
        self.hardware = None;
        self.acp_agents = vec![AcpAgentDescriptor {
            id: "fx".to_string(),
            display_name: "fx CLI (ACP Native)".to_string(),
            binary_path: PathBuf::from("/usr/local/bin/fx"),
            acp_args: vec!["acp".to_string(), "--full-access".to_string()],
            env: BTreeMap::new(),
            is_custom: false,
        }];
        self.selected_acp_idx = 0;
        self.resolved_viva_cli = Some(PathBuf::from("/usr/local/bin/viva"));
        self.chat_ui.agents_registry_initialized = true;
        self.chat_ui.loaded_project_root = Some(self.workspace.root.clone());
        self.chat_ui.acp_config_options.clear();
        self.chat_ui.active_steer_protocol = viva_acp::AcpSteerProtocol::None;
        self.chat_ui.pending_early_steers.clear();
        self.chat_ui.queued_prompts.clear();
        self.chat_ui.pending_steer_cancel = false;
        self.chat_ui.pending_config_updates.clear();
        self.shell.layout = crate::ui::shell::ShellLayoutState::default();
        self.shell.diagnostics.clear();
        self.left_tab = LeftTab::from(self.shell.layout.active_drawer);
        self.timeline_ui.expanded = self.shell.layout.bottom_expanded;
        self.status_banner.clear();
    }

    // -----------------------------------------------------------------------
    // Public integration-test forwarding surface (for `tests/*` E2E & snapshot suites)
    // -----------------------------------------------------------------------

    pub fn test_toggle_drawer(&mut self, kind: crate::ui::shell::DrawerKind) {
        self.toggle_drawer(kind);
    }

    pub fn test_open_drawer(&mut self, tab: LeftTab) {
        self.open_drawer(tab);
    }

    pub fn test_toggle_bottom_panel(&mut self) {
        self.toggle_bottom_panel();
    }

    pub fn test_toggle_right_dock(&mut self, cx: &mut Context<Self>) {
        self.toggle_right_dock(cx);
    }

    pub fn test_open_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        self.open_inspector_overlay(cx);
    }

    pub fn test_close_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        self.close_inspector_overlay(cx);
    }

    pub fn test_toggle_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        self.toggle_inspector_overlay(cx);
    }

    pub fn test_set_canvas_tool_mode(
        &mut self,
        mode: crate::ui::shell::CanvasToolMode,
        cx: &mut Context<Self>,
    ) {
        self.set_canvas_tool_mode(mode, cx);
    }

    pub fn test_activate_compare_before(&mut self, cx: &mut Context<Self>) {
        self.activate_compare_before(cx);
    }

    pub fn test_release_compare_before(&mut self, cx: &mut Context<Self>) {
        self.release_compare_before(cx);
    }

    pub fn test_set_acp_busy(&mut self, busy: bool) {
        self.acp_busy = busy;
    }

    pub fn acp_busy_for_test(&self) -> bool {
        self.acp_busy
    }

    pub fn test_submit_composer_with_mode(
        &mut self,
        steer_now: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.submit_composer_with_mode(steer_now, window, cx);
    }

    pub fn test_select_acp_config_option(
        &mut self,
        config_id: String,
        value: String,
        cx: &mut Context<Self>,
    ) {
        self.select_acp_config_option(config_id, value, cx);
    }

    pub fn test_promote_queued_prompt_and_steer(&mut self, id: usize, cx: &mut Context<Self>) {
        self.promote_queued_prompt_and_steer(id, cx);
    }

    pub fn test_remove_queued_prompt_item(&mut self, id: usize, cx: &mut Context<Self>) {
        self.remove_queued_prompt_item(id, cx);
    }

    pub fn test_set_timeline_tool_mode(
        &mut self,
        mode: crate::ui::timeline::TimelineToolMode,
        cx: &mut Context<Self>,
    ) {
        self.set_timeline_tool_mode(mode, cx);
    }

    pub fn test_blade_split_clip_at(
        &mut self,
        clip_id: &str,
        split_sec: f64,
        cx: &mut Context<Self>,
    ) {
        self.blade_split_clip_at(clip_id, split_sec, cx);
    }

    pub fn test_duplicate_clip_in_timeline(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        self.duplicate_clip_in_timeline(clip_id, cx);
    }

    pub fn test_toggle_clip_mute_in_timeline(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        self.toggle_clip_mute_in_timeline(clip_id, cx);
    }

    pub fn test_open_asset_in_source_monitor(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.open_asset_in_source_monitor(asset_id, cx);
    }

    pub fn test_insert_asset_at_playhead(
        &mut self,
        asset_id: &str,
        in_sec: Option<f64>,
        out_sec: Option<f64>,
        cx: &mut Context<Self>,
    ) {
        self.insert_asset_at_playhead(asset_id, in_sec, out_sec, cx);
    }

    pub fn test_refresh_asset_thumbnails(&mut self, cx: &mut Context<Self>) {
        self.refresh_asset_thumbnails(cx);
    }

    pub fn test_open_project_document(
        &mut self,
        rel_path: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_project_document(rel_path, window, cx);
    }

    pub fn test_refresh_project_documents(&mut self) {
        self.refresh_project_documents();
    }

    pub fn test_open_or_create_design_blueprint(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_or_create_design_blueprint(window, cx);
    }

    pub fn test_sync_project_documents_from_disk(&mut self, cx: &mut Context<Self>) {
        self.sync_project_documents_from_disk(cx);
    }

    pub fn test_attach_point_to_fix_chip(
        &mut self,
        image_path: PathBuf,
        time_sec: f64,
        rect_norm: [f32; 4],
        hit_clip_id: Option<String>,
        cx: &mut Context<Self>,
    ) {
        self.attach_point_to_fix_chip(image_path, time_sec, rect_norm, hit_clip_id, cx);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn test_dispatch_point_to_fix_prompt(
        &mut self,
        image_path: PathBuf,
        time_sec: f64,
        rect_norm: [f32; 4],
        hit_clip_id: Option<String>,
        instruction: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.dispatch_point_to_fix_prompt(
            image_path,
            time_sec,
            rect_norm,
            hit_clip_id,
            instruction,
            window,
            cx,
        );
    }

    pub fn test_toggle_quick_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.toggle_quick_chat(window, cx);
    }

    pub fn test_start_new_chat_session(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.start_new_chat_session(window, cx);
    }

    pub fn test_switch_to_chat_tab(&mut self, session_id: &str, cx: &mut Context<Self>) {
        self.switch_to_chat_tab(session_id, cx);
    }

    pub fn test_toggle_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.toggle_command_palette(window, cx);
    }

    pub fn test_capture_and_save_workbench_state(&self, cx: &App) {
        let snapshot = self.capture_project_workbench_state(cx);
        let _ = crate::ui::shell::save_project_workbench_state(&self.workspace.root, &snapshot);
    }

    pub fn test_restore_project_workbench_state(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.restore_project_workbench_state(window, cx);
    }

    pub fn test_maybe_auto_resume_interrupted_turn(&mut self, cx: &mut Context<Self>) -> bool {
        self.maybe_auto_resume_interrupted_turn(cx)
    }

    pub fn test_persist_active_chat_session(&mut self) {
        self.persist_active_chat_session();
    }

    /// Clears clips, transitions, and markers on the active sequence so the empty-project
    /// onboarding canvas (`render_empty_project_canvas`) is immediately reachable.
    pub fn reset_to_empty_project(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        for tr in &mut self.doc.tracks {
            tr.clips.clear();
        }
        self.doc.transitions.clear();
        self.doc.markers.clear();
        self.doc.recompute_duration();
        self.selected_clip_id = None;
        self.playhead_sec = 0.0;
        self.last_qa = None;
        self.drawers_ui.active_center_surface = crate::ui::drawers::CenterSurface::Composition;
        self.shell.inspector_overlay_open = false;
        if let Some(old_compare) = self.shell.canvas.compare_before_image.take() {
            self.enqueue_drop_image(old_compare);
        }
        self.shell.canvas.reset_transient();
        self.timeline_ui.clear_transcript_selection();
        let msg = t!("shell.status.new_empty_project").into_owned();
        self.commit_doc(&msg);
        self.refresh_asset_thumbnails(cx);
        self.push_toast(0, msg);
        cx.notify();
    }

    /// Prompts for a local project folder via native macOS picker (`⌘O`) and switches workspaces.
    pub(crate) fn trigger_open_project_folder(&mut self, cx: &mut Context<Self>) {
        let prompt = t!("shell.project.open_folder_prompt").into_owned();
        self.status_banner = t!("shell.status.opening_folder_picker").into_owned();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { pick_folder_via_osascript(&prompt) })
                .await;

            let _ = this.update(cx, |view, cx| match picked {
                Ok(Some(chosen_dir)) => {
                    view.switch_project_workspace(chosen_dir, false, cx);
                }
                Ok(None) => {
                    view.status_banner = t!("shell.status.project_folder_cancelled").into_owned();
                    cx.notify();
                }
                Err(e) => {
                    let msg = t!(
                        "shell.status.project_folder_picker_failed",
                        error = e.to_string()
                    )
                    .into_owned();
                    view.status_banner = msg.clone();
                    view.push_toast(3, msg);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Prompts for a parent folder (`⇧⌘N`), creates a clean project directory (using a
    /// `viva-project-<ts>` subfolder if non-empty), and opens it as an empty project.
    pub(crate) fn trigger_new_project_in_folder(&mut self, cx: &mut Context<Self>) {
        let prompt = t!("shell.project.new_folder_prompt").into_owned();
        self.status_banner = t!("shell.status.opening_folder_picker").into_owned();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    let chosen = pick_folder_via_osascript(&prompt)?;
                    Ok::<Option<PathBuf>, anyhow::Error>(
                        chosen.map(|dir| resolve_new_project_target_dir(&dir)),
                    )
                })
                .await;

            let _ = this.update(cx, |view, cx| match picked {
                Ok(Some(target_dir)) => {
                    view.switch_project_workspace(target_dir, true, cx);
                }
                Ok(None) => {
                    view.status_banner = t!("shell.status.project_folder_cancelled").into_owned();
                    cx.notify();
                }
                Err(e) => {
                    let msg = t!(
                        "shell.status.project_folder_picker_failed",
                        error = e.to_string()
                    )
                    .into_owned();
                    view.status_banner = msg.clone();
                    view.push_toast(3, msg);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Allocates a brand-new isolated project workspace directory (`~/Movies/VivaProjects/project-<8hex>`)
    /// and switches the workbench to it immediately (`⌘N`).
    pub fn create_new_isolated_project(&mut self, cx: &mut Context<Self>) {
        let base_dir = crate::ui::shell::layout_store::default_projects_base_dir();
        let target_dir = crate::ui::shell::layout_store::allocate_isolated_project_dir(&base_dir);
        self.switch_project_workspace(target_dir, true, cx);
    }

    /// Reveals the active project's isolated workspace directory in macOS Finder.
    pub fn reveal_project_in_finder(&mut self, cx: &mut Context<Self>) {
        let dir = self.workspace.root.clone();
        if let Err(err) = std::process::Command::new("open").arg(&dir).spawn() {
            let msg = t!("shell.status.project_open_failed", error = err.to_string()).into_owned();
            self.status_banner = msg.clone();
            self.push_toast(3, msg);
            cx.notify();
        }
    }

    /// Switches the active workbench to the project workspace at `dir`, optionally clearing the
    /// initial sequence for a clean new-project workflow.
    pub fn switch_project_workspace(
        &mut self,
        dir: PathBuf,
        start_empty: bool,
        cx: &mut Context<Self>,
    ) {
        self.flush_all_persistent_state(None, cx);
        self.shutdown_all_detached_sessions();
        self.stop_playback();
        let fallback_title = if crate::ui::shell::layout_store::is_scratch_or_demo_project_dir(&dir)
            || crate::ui::shell::layout_store::is_auto_allocated_project_dir(&dir)
        {
            t!("shell.project.untitled").into_owned()
        } else {
            dir.file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| t!("shell.project.untitled").into_owned())
        };

        let workspace = match ProjectWorkspace::init_empty_or_open(&dir, &fallback_title) {
            Ok(ws) => ws,
            Err(e) => {
                let msg =
                    t!("shell.status.project_open_failed", error = e.to_string()).into_owned();
                self.status_banner = msg.clone();
                self.push_toast(3, msg);
                cx.notify();
                return;
            }
        };

        let mut doc = match workspace.load_active_timeline() {
            Ok(d) => d,
            Err(e) => {
                let msg =
                    t!("shell.status.project_open_failed", error = e.to_string()).into_owned();
                self.status_banner = msg.clone();
                self.push_toast(3, msg);
                cx.notify();
                return;
            }
        };

        let sequences = workspace
            .load_manifest()
            .map(|m| m.sequences)
            .unwrap_or_default();
        let media_map = load_or_init_clean_media_map(&workspace.root);
        let _ = ensure_baseline_media_map_snapshot(&workspace, Some(&media_map));
        let loaded_revisions = workspace.list_revisions().ok();
        let revision_cursor = loaded_revisions
            .as_ref()
            .and_then(|r| r.len().checked_sub(1));
        let last_media_map_snap = loaded_revisions
            .as_ref()
            .and_then(|revs| revs.last())
            .map(|head| revision_media_map_snapshot_path(&workspace.root, &head.revision_id))
            .filter(|p| p.is_file())
            .map(|p| (compute_media_map_fingerprint(&media_map), p));

        if start_empty {
            for tr in &mut doc.tracks {
                tr.clips.clear();
            }
            doc.transitions.clear();
            doc.markers.clear();
            doc.recompute_duration();
        }

        self.workspace = workspace;
        if self.shell.persist_to_disk {
            let _ = viva_timeline::ensure_design_doc_exists(
                &self.workspace.root,
                &fallback_title,
                &rust_i18n::locale(),
            );
        }
        self.shell
            .layout
            .record_opened_project(&self.workspace.root);
        self.shell.save_layout();
        cx.set_menus(crate::build_macos_menus_with_appearance(
            cx.viva_theme().appearance_override,
        ));
        self.shell.project.renaming_title = false;
        self.export_ui.last_completed = None;
        self.doc = doc;
        self.sequences = sequences;
        self.media_map = media_map;
        self.revision_cursor = revision_cursor;
        self.cached_revisions = loaded_revisions;
        self.last_media_map_snap = last_media_map_snap;
        self.last_param_edit = None;
        self.waveform_cache.clear();
        self.waveform_pending.clear();
        self.last_qa = None;
        self.drawers_ui.active_center_surface = crate::ui::drawers::CenterSurface::Composition;
        self.shell.inspector_overlay_open = false;
        if let Some(old_compare) = self.shell.canvas.compare_before_image.take() {
            self.enqueue_drop_image(old_compare);
        }
        self.shell.canvas.reset_transient();
        self.timeline_ui.clear_transcript_selection();
        self.inspector_ui.string_inputs.clear();
        self.inspector_ui.string_input_subs.clear();
        self.active_acp_session_id = None;
        self.refresh_project_documents();
        self.ensure_chat_registry_and_sessions_loaded();
        self.playhead_sec = 0.0;
        self.selected_clip_id = if start_empty {
            None
        } else {
            self.doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .next()
                .map(|c| c.id.clone())
        };

        if start_empty {
            let commit_msg = t!("shell.status.new_empty_project").into_owned();
            self.commit_doc(&commit_msg);
            if self.shell.persist_to_disk {
                self.warm_active_agent_config(cx);
            }
        } else {
            if self.shell.persist_to_disk {
                self.restore_project_workbench_state(None, cx);
                if !self.maybe_auto_resume_interrupted_turn(cx) {
                    self.warm_active_agent_config(cx);
                }
            } else {
                self.refresh_preview();
            }
        }
        self.refresh_missing_waveforms(cx);
        self.refresh_asset_thumbnails(cx);

        let path_str = self.workspace.root.display().to_string();
        tracing::info!(
            title = %self.doc.title,
            path = %path_str,
            start_empty,
            tracks = self.doc.tracks.len(),
            duration_sec = self.doc.duration,
            "Switched active project workspace"
        );
        let banner = if start_empty {
            t!(
                "shell.status.project_created",
                title = self.doc.title.as_str(),
                path = path_str.as_str()
            )
            .into_owned()
        } else {
            t!(
                "shell.status.project_opened",
                title = self.doc.title.as_str(),
                path = path_str.as_str()
            )
            .into_owned()
        };
        self.status_banner = banner.clone();
        self.push_toast(1, banner);
        cx.notify();
    }

    pub(crate) fn open_recent_project_at_index(&mut self, index: usize, cx: &mut Context<Self>) {
        let recent: Vec<PathBuf> = crate::ui::shell::ShellLayoutState::load_default()
            .recent_projects
            .into_iter()
            .filter(|p| p.is_dir())
            .take(6)
            .collect();
        let Some(dir) = recent.get(index).cloned() else {
            return;
        };
        self.switch_project_workspace(dir, false, cx);
    }

    pub(crate) fn clear_recent_projects_menu(&mut self, cx: &mut Context<Self>) {
        self.shell.layout.clear_recent_projects();
        self.shell.save_layout();
        cx.set_menus(crate::build_macos_menus_with_appearance(
            cx.viva_theme().appearance_override,
        ));
        cx.notify();
    }

    /// Opens Viva's macOS log directory (`~/Library/Logs/Viva`) in Finder, creating it if absent.
    pub fn open_logs_folder_in_finder(&mut self, cx: &mut Context<Self>) {
        let dir = viva_acp::viva_logs_dir();
        if let Err(err) = std::fs::create_dir_all(&dir) {
            let msg = t!("shell.footer.open_logs_failed", error = err.to_string()).into_owned();
            tracing::warn!(path = %dir.display(), error = %err, "Failed to create logs directory");
            self.push_toast(3, msg);
            cx.notify();
            return;
        }
        match std::process::Command::new("open").arg(&dir).spawn() {
            Ok(_) => {
                tracing::info!(path = %dir.display(), "Opened logs directory in Finder");
            }
            Err(err) => {
                let msg = t!("shell.footer.open_logs_failed", error = err.to_string()).into_owned();
                tracing::warn!(path = %dir.display(), error = %err, "Failed to open logs directory");
                self.push_toast(3, msg);
                cx.notify();
            }
        }
    }

    /// Formats a structured workspace & runtime diagnostics summary and copies it to the clipboard.
    pub fn copy_diagnostics_summary(&mut self, cx: &mut Context<Self>) -> String {
        let logs_dir = viva_acp::viva_logs_dir();
        let gpu = self
            .hardware
            .as_ref()
            .map(|h| h.metal_device.as_str())
            .unwrap_or("Apple Silicon");
        let hash = self.doc.seal_bundle_hash();
        let short_hash = &hash[..hash.len().min(16)];
        let recent = viva_acp::recent_diagnostic_events(8);

        let mut summary = format!(
            "Viva v{}\nHardware: {}\nWorkspace: {}\nSequence: {} ({}x{} @ {}fps, {:.2}s)\nBundle: {}\nLogs: {}\n",
            env!("CARGO_PKG_VERSION"),
            gpu,
            self.workspace.root.display(),
            self.doc.title,
            self.doc.width,
            self.doc.height,
            self.doc.fps,
            self.doc.duration,
            short_hash,
            logs_dir.display(),
        );
        if recent.is_empty() {
            summary.push_str("Recent warnings/errors: none\n");
        } else {
            summary.push_str("Recent warnings/errors:\n");
            for ev in recent {
                summary.push_str(&format!(
                    "- [{}] [{}] {}\n",
                    ev.level, ev.target, ev.message
                ));
            }
        }

        cx.write_to_clipboard(gpui::ClipboardItem::new_string(summary.clone()));
        let toast_msg = t!("shell.footer.diagnostics_copied").into_owned();
        self.push_toast(1, toast_msg);
        cx.notify();
        summary
    }

    /// Queues a toast notification (`0=info, 1=success, 2=warning, 3=error`) to flush on next render.
    pub(crate) fn push_toast(&mut self, level: u8, msg: impl Into<String>) {
        self.pending_toasts.push((level, msg.into()));
    }

    /// Cancels any active export, QA review, or CoreAI background job by flipping its shared
    /// cancellation flag and advancing `ai_job_generation` so stale completions are discarded.
    pub(crate) fn cancel_active_background_job(&mut self, cx: &mut Context<Self>) {
        if let Some(flag) = self.bg_cancel_flag.take() {
            flag.store(true, Ordering::Relaxed);
        }
        self.ai_job_generation = self.ai_job_generation.wrapping_add(1);
        if let Some(model_id) = self.active_coreai_model.take() {
            self.drawers_ui.ai_cancelled_model_id = Some(model_id);
        }
        let cancelled_task = self.active_bg_task.take();
        self.background_job_busy = false;
        self.export_ui.progress = None;
        let msg = if let Some(task) = cancelled_task {
            t!("shell.status.task_cancelled", task = task.as_str()).into_owned()
        } else {
            t!("common.error.cancelled").into_owned()
        };
        self.status_banner = msg.clone();
        self.push_toast(0, msg);
        cx.notify();
    }

    /// Unified focus guard returning `true` when any text input, document editor, Point-to-Fix
    /// prompt card, Quick HUD inline editor, chat modal, or palette currently owns keyboard focus.
    pub fn is_any_text_input_focused(&self, window: &Window, cx: &App) -> bool {
        self.palette_ui.is_open
            || self.shell.settings_open
            || self.export_ui.is_open
            || self.shell.project.renaming_title
            || self
                .shell
                .project
                .rename_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self.is_chat_modal_or_input_focused(window, cx)
            || self.is_drawer_or_doc_input_focused(window)
            || self.chat_ui.composer_focused
            || self
                .chat_ui
                .composer_state
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .palette_ui
                .search_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .shell
                .canvas
                .ptf_prompt_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .shell
                .canvas
                .quick_hud_text_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .inspector_ui
                .string_inputs
                .values()
                .any(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    /// Backwards-compatible alias for [`Self::is_any_text_input_focused`].
    pub(crate) fn any_text_input_focused(&self, window: &Window, cx: &App) -> bool {
        self.is_any_text_input_focused(window, cx)
    }

    pub fn refresh_missing_waveforms(&mut self, cx: &mut Context<Self>) {
        let mut to_extract = Vec::new();
        for track in &self.doc.tracks {
            for clip in &track.clips {
                let src = match &clip.kind {
                    ClipKind::Audio { src, .. }
                    | ClipKind::Video {
                        src, muted: false, ..
                    } => src,
                    _ => continue,
                };
                if self.waveform_cache.contains_key(src) || self.waveform_pending.contains(src) {
                    continue;
                }
                let exists_on_disk = resolve_media_path(src, Some(&self.workspace.root))
                    .is_some_and(|p| p.is_file());
                if !exists_on_disk {
                    self.waveform_cache.insert(
                        src.clone(),
                        (0.0, procedural_waveform_peaks(src, WAVEFORM_CACHE_BUCKETS)),
                    );
                } else {
                    self.waveform_pending.insert(src.clone());
                    to_extract.push(src.clone());
                }
            }
        }

        if to_extract.is_empty() {
            return;
        }
        let root = self.workspace.root.clone();
        cx.spawn(async move |this, cx| {
            let extracted = cx
                .background_executor()
                .spawn(async move {
                    to_extract
                        .into_iter()
                        .map(|src| {
                            let entry = extract_or_fallback_waveform_with_duration(
                                &src,
                                Some(&root),
                                WAVEFORM_CACHE_BUCKETS,
                            );
                            (src, entry)
                        })
                        .collect::<Vec<(String, (f64, Vec<f32>))>>()
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                for (src, entry) in extracted {
                    view.waveform_pending.remove(&src);
                    view.waveform_cache.insert(src, entry);
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Enqueues a replaced or evicted `RenderImage` for GPU Metal texture reclamation on the next
    /// `Render::render` pass via `window.drop_image`, refusing to drop any texture still held by a
    /// live preview, compare, source monitor, or asset thumbnail slot.
    pub(crate) fn enqueue_drop_image(&mut self, img: Arc<RenderImage>) {
        let _ = enqueue_drop_image_guarded(
            &mut self.pending_dropped_images,
            img,
            &self.preview_image,
            self.shell.canvas.compare_before_image.as_ref(),
            self.drawers_ui
                .source_monitor_frame
                .as_ref()
                .map(|(_, _, f)| f),
            &self.drawers_ui.asset_thumbs,
        );
    }

    pub(crate) fn sync_current_revision_media_map_snapshot(&mut self) {
        if let Ok(revs) = self.workspace.list_revisions() {
            if !revs.is_empty() {
                let idx = self
                    .revision_cursor
                    .unwrap_or(revs.len() - 1)
                    .min(revs.len() - 1);
                let rev_id = revs[idx].revision_id.clone();
                let _ = snapshot_media_map_deduped(
                    &self.workspace.root,
                    &rev_id,
                    &self.media_map,
                    &mut self.last_media_map_snap,
                );
            }
            self.cached_revisions = Some(revs);
        }
    }

    pub(crate) fn active_preview_dimensions(&self) -> (u32, u32) {
        let interactive_gesture = self.is_scrubbing
            || self.timeline_drag.is_some()
            || self.active_slider_drag.is_some()
            || self.shell.canvas.drag.is_some()
            || (self.is_playing && (self.shell.project.shuttle_rate - 1.0).abs() >= 0.5);
        if interactive_gesture {
            preview_dimensions_interactive_for_doc(&self.doc)
        } else {
            preview_dimensions_for_doc(&self.doc)
        }
    }

    pub fn refresh_preview(&mut self) {
        let seq = self.preview_async.next_seq.fetch_add(1, Ordering::AcqRel) + 1;
        *self.preview_async.pending_job.lock() = None;
        self.preview_async
            .applied_seq
            .fetch_max(seq, Ordering::AcqRel);

        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let frame = self.compositor.render_frame(
            &self.doc,
            self.playhead_sec,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: false,
                project_root: Some(self.workspace.root.clone()),
            },
        );
        let new_img = rgba_frame_into_gpui_image(frame);
        let old = std::mem::replace(&mut self.preview_image, new_img);
        self.enqueue_drop_image(old);
    }

    /// Schedules a non-blocking Latest-Wins background preview render so high-frequency scrubbing,
    /// dragging, slider edits, and playback keep the 120Hz UI thread completely unblocked.
    pub fn request_preview_async(&mut self, cx: &mut Context<Self>) {
        let (pw, ph) = self.active_preview_dimensions();
        let shared = Arc::clone(&self.preview_async);
        let seq = shared.next_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let job = PreviewJob {
            seq,
            doc: self.doc.clone(),
            playhead_sec: self.playhead_sec,
            width: pw,
            height: ph,
            project_root: self.workspace.root.clone(),
            compositor: Arc::clone(&self.compositor),
        };
        *shared.pending_job.lock() = Some(job);

        if shared.worker_running.swap(true, Ordering::AcqRel) {
            return;
        }

        cx.spawn(async move |this, cx| {
            loop {
                let next_job = shared.pending_job.lock().take();
                let Some(job) = next_job else {
                    shared.worker_running.store(false, Ordering::Release);
                    if shared.pending_job.lock().is_some()
                        && !shared.worker_running.swap(true, Ordering::AcqRel)
                    {
                        continue;
                    }
                    break;
                };

                if job.seq <= shared.applied_seq.load(Ordering::Acquire) {
                    continue;
                }

                // Prewarm active Track-2 WKWebView HTML components on the main thread before
                // handing heavy video decode + GPU effects to the background executor.
                let prewarm_opts = CompositorOptions {
                    width: job.width,
                    height: job.height,
                    show_safe_zones: false,
                    project_root: Some(job.project_root.clone()),
                };
                job.compositor.prewarm_web_components_for_frame(
                    &job.doc,
                    job.playhead_sec,
                    &prewarm_opts,
                );

                let job_seq = job.seq;
                let new_img = cx
                    .background_executor()
                    .spawn(async move {
                        let frame = job.compositor.render_frame(
                            &job.doc,
                            job.playhead_sec,
                            &CompositorOptions {
                                width: job.width,
                                height: job.height,
                                show_safe_zones: false,
                                project_root: Some(job.project_root),
                            },
                        );
                        rgba_frame_into_gpui_image(frame)
                    })
                    .await;

                let updated = this.update(cx, |view, cx| {
                    if job_seq > shared.applied_seq.load(Ordering::Acquire) {
                        shared.applied_seq.fetch_max(job_seq, Ordering::AcqRel);
                        let old = std::mem::replace(&mut view.preview_image, new_img);
                        view.enqueue_drop_image(old);
                        cx.notify();
                    }
                });
                if updated.is_err() {
                    shared.worker_running.store(false, Ordering::Release);
                    break;
                }
            }
        })
        .detach();
    }

    pub fn commit_doc(&mut self, msg: &str) {
        self.commit_doc_inner(msg, None);
        self.refresh_preview();
    }

    pub fn commit_doc_coalesced(&mut self, msg: &str, clip_id: &str, param_name: &str) {
        self.commit_doc_inner(msg, Some((clip_id, param_name)));
        self.refresh_preview();
    }

    pub fn commit_doc_coalesced_async(
        &mut self,
        msg: &str,
        clip_id: &str,
        param_name: &str,
        cx: &mut Context<Self>,
    ) {
        self.commit_doc_inner(msg, Some((clip_id, param_name)));
        self.request_preview_async(cx);
    }

    fn commit_doc_inner(&mut self, msg: &str, coalesce_key: Option<(&str, &str)>) {
        let cat = global_catalog();
        let diags = if coalesce_key.is_some() {
            self.doc.validate(|id| cat.contains(id))
        } else {
            self.doc
                .validate_in_workspace(&self.workspace.root, |id| cat.contains(id))
        };
        let err_count = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count();

        let commit_res: Result<RevisionRecord> = (|| {
            let needs_reload = match self.cached_revisions.as_ref() {
                None => true,
                Some(revs) => self
                    .revision_cursor
                    .is_some_and(|c| !revs.is_empty() && c >= revs.len()),
            };
            if needs_reload {
                self.cached_revisions = Some(self.workspace.list_revisions()?);
            }
            let revs = self.cached_revisions.as_mut().expect("revisions cached");
            let now = Instant::now();

            let reconcile_snap_after_truncation =
                |workspace_root: &Path,
                 removed: &[RevisionRecord],
                 surviving_head: Option<&RevisionRecord>,
                 last_snap: &mut Option<(u64, PathBuf)>| {
                    let Some((fp, ref prev_path)) = *last_snap else {
                        return;
                    };
                    let removed_hits_prev = removed.iter().any(|r| {
                        revision_media_map_snapshot_path(workspace_root, &r.revision_id)
                            == *prev_path
                    });
                    if !removed_hits_prev {
                        return;
                    }
                    let repointed = surviving_head.and_then(|head| {
                        let cand =
                            revision_media_map_snapshot_path(workspace_root, &head.revision_id);
                        if files_share_inode(prev_path, &cand) {
                            Some((fp, cand))
                        } else {
                            None
                        }
                    });
                    *last_snap = repointed;
                };

            // 1. Branch truncation when editing from an earlier undone revision
            if let Some(cursor) = self.revision_cursor
                && !revs.is_empty()
            {
                let clamped_cursor = cursor.min(revs.len() - 1);
                if clamped_cursor + 1 < revs.len() {
                    let truncated = revs[clamped_cursor + 1..].to_vec();
                    let _ = self
                        .workspace
                        .truncate_revisions_after(&revs[clamped_cursor].revision_id);
                    reconcile_snap_after_truncation(
                        &self.workspace.root,
                        &truncated,
                        revs.get(clamped_cursor),
                        &mut self.last_media_map_snap,
                    );
                    remove_media_map_snapshots(&self.workspace.root, &truncated);
                    revs.truncate(clamped_cursor + 1);
                    self.last_param_edit = None;
                }
            }

            // 2. Parameter stepper / slider debounce coalescing within 350 ms
            if let Some((clip_id, param_name)) = coalesce_key {
                let should_coalesce = matches!(
                    self.last_param_edit.as_ref(),
                    Some((prev_clip, prev_param, prev_time))
                        if prev_clip == clip_id
                            && prev_param == param_name
                            && now.saturating_duration_since(*prev_time)
                                <= Duration::from_millis(PARAM_COALESCE_WINDOW_MS)
                );
                if should_coalesce && revs.len() >= 2 {
                    let keep_prev_idx = revs.len() - 2;
                    let keep_prev_id = revs[keep_prev_idx].revision_id.clone();
                    let truncated = revs[revs.len() - 1..].to_vec();
                    let _ = self.workspace.truncate_revisions_after(&keep_prev_id);
                    reconcile_snap_after_truncation(
                        &self.workspace.root,
                        &truncated,
                        revs.get(keep_prev_idx),
                        &mut self.last_media_map_snap,
                    );
                    remove_media_map_snapshots(&self.workspace.root, &truncated);
                    revs.pop();
                }
                self.last_param_edit = Some((clip_id.to_string(), param_name.to_string(), now));
            } else {
                self.last_param_edit = None;
            }

            let rec = self.workspace.write_active_timeline(&self.doc, msg)?;
            let _ = snapshot_media_map_deduped(
                &self.workspace.root,
                &rec.revision_id,
                &self.media_map,
                &mut self.last_media_map_snap,
            );
            revs.push(rec.clone());
            self.revision_cursor = Some(revs.len() - 1);
            Ok(rec)
        })();

        match commit_res {
            Ok(rev) => {
                if let (Some(cursor_idx), Some(revs)) =
                    (self.revision_cursor, self.cached_revisions.as_deref())
                {
                    sync_change_cards_restored_for_cursor(
                        &mut self.chat_ui.change_cards,
                        revs,
                        cursor_idx,
                    );
                }
                self.status_banner = format!(
                    "{} · {}",
                    if err_count == 1 {
                        t!("shell.footer.errors_one", count = err_count)
                    } else {
                        t!("shell.footer.errors_other", count = err_count)
                    },
                    t!(
                        "shell.status.saved_revision",
                        rev = rev.revision_id.as_str(),
                        message = msg
                    )
                );
            }
            Err(e) => {
                self.cached_revisions = None;
                self.status_banner =
                    t!("shell.status.save_failed", error = e.to_string()).into_owned();
            }
        }
    }

    pub fn stop_playback(&mut self) {
        self.is_playing = false;
        self.shell.project.shuttle_rate = 0.0;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let _ = audio_player_stop();
    }

    pub(crate) fn hot_restart_playback_audio(&mut self, cx: &mut Context<Self>) {
        if self.is_playing {
            let rate = if self.shell.project.shuttle_rate.abs() > 0.05 {
                self.shell.project.shuttle_rate
            } else {
                1.0
            };
            let _ = audio_player_stop();
            self.start_playback_at_rate(rate, cx);
        }
    }

    pub(crate) fn apply_jkl_shuttle(&mut self, key: char, cx: &mut Context<Self>) {
        let was_fast_shuttle =
            self.is_playing && (self.shell.project.shuttle_rate - 1.0).abs() >= 0.5;
        let next = next_jkl_shuttle_rate(self.shell.project.shuttle_rate, self.is_playing, key);
        if next.abs() < 0.05 {
            self.stop_playback();
            if was_fast_shuttle {
                self.request_preview_async(cx);
            }
            cx.notify();
            return;
        }
        self.start_playback_at_rate(next, cx);
        cx.notify();
    }

    pub fn step_playhead(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        self.stop_playback();
        self.playhead_sec = (self.playhead_sec + delta_sec).clamp(0.0, self.doc.duration);
        self.refresh_preview();
        cx.notify();
    }

    pub fn handle_stage_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Never intercept typing when any text input, composer, search box, or palette is active.
        if self.any_text_input_focused(window, cx) {
            return;
        }

        let ks = &event.keystroke;
        let mods = ks.modifiers;
        let key = ks.key.as_str();

        // Cmd+Shift+Z or Cmd+Y performs multi-step Redo
        if mods.platform
            && !mods.control
            && !mods.alt
            && ((mods.shift && key == "z") || (!mods.shift && key == "y"))
        {
            self.redo_revision(cx);
            cx.stop_propagation();
            return;
        }

        // Cmd+Z (without Shift) performs multi-step Undo
        if mods.platform && !mods.shift && !mods.control && !mods.alt && key == "z" {
            self.undo_revision(cx);
            cx.stop_propagation();
            return;
        }

        if mods.platform || mods.control || mods.alt {
            return;
        }

        match key {
            "space" => {
                self.toggle_playback(cx);
                cx.stop_propagation();
            }
            "a" if !mods.shift => {
                self.set_timeline_tool_mode(crate::ui::timeline::TimelineToolMode::Select, cx);
                cx.stop_propagation();
            }
            "b" if !mods.shift => {
                self.set_timeline_tool_mode(crate::ui::timeline::TimelineToolMode::Blade, cx);
                cx.stop_propagation();
            }
            "v" if !mods.shift => {
                if !event.is_held {
                    self.activate_compare_before(cx);
                }
                cx.stop_propagation();
            }
            "escape" => {
                if self.shell.canvas.ptf_card.is_some() {
                    self.close_ptf_card(Some(window), cx);
                    cx.stop_propagation();
                } else if self.shell.canvas.hud_popover.is_some() {
                    self.shell.canvas.hud_popover = None;
                    cx.notify();
                    cx.stop_propagation();
                } else if self.timeline_ui.context_menu.is_some() {
                    self.dismiss_clip_context_menu(cx);
                    cx.stop_propagation();
                } else if self.shell.inspector_overlay_open {
                    self.close_inspector_overlay(cx);
                    cx.stop_propagation();
                } else if self.shell.canvas.compare_before_active {
                    self.release_compare_before(cx);
                    cx.stop_propagation();
                }
            }
            "j" if !mods.shift => {
                self.apply_jkl_shuttle('j', cx);
                cx.stop_propagation();
            }
            "k" if !mods.shift => {
                self.apply_jkl_shuttle('k', cx);
                cx.stop_propagation();
            }
            "l" if !mods.shift => {
                self.apply_jkl_shuttle('l', cx);
                cx.stop_propagation();
            }
            "left" => {
                let delta = if mods.shift {
                    -1.0
                } else {
                    -1.0 / self.doc.fps.max(1) as f64
                };
                self.step_playhead(delta, cx);
                cx.stop_propagation();
            }
            "right" => {
                let delta = if mods.shift {
                    1.0
                } else {
                    1.0 / self.doc.fps.max(1) as f64
                };
                self.step_playhead(delta, cx);
                cx.stop_propagation();
            }
            "s" if !mods.shift => {
                self.split_selected_at_playhead(cx);
                cx.stop_propagation();
            }
            "m" if !mods.shift => {
                self.add_marker_at_playhead(cx);
                cx.stop_propagation();
            }
            "=" | "+" => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec + 12.0).min(140.0);
                cx.notify();
                cx.stop_propagation();
            }
            "-" => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec - 12.0).max(24.0);
                cx.notify();
                cx.stop_propagation();
            }
            "home" => {
                self.stop_playback();
                self.playhead_sec = 0.0;
                self.refresh_preview();
                cx.notify();
                cx.stop_propagation();
            }
            "end" => {
                self.stop_playback();
                self.playhead_sec = self.doc.duration.max(0.0);
                self.refresh_preview();
                cx.notify();
                cx.stop_propagation();
            }
            "backspace" | "delete" => {
                if self.timeline_ui.active_tab == crate::ui::timeline::BottomPanelTab::Transcript
                    && self.timeline_ui.transcript_selection.is_some()
                {
                    self.delete_selected_transcript_words(cx);
                } else {
                    self.delete_selected_clip(cx);
                }
                cx.stop_propagation();
            }
            _ => {}
        }
    }

    pub fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.is_playing {
            let was_fast_shuttle = (self.shell.project.shuttle_rate - 1.0).abs() >= 0.5;
            self.stop_playback();
            if was_fast_shuttle {
                self.request_preview_async(cx);
            }
            cx.notify();
            return;
        }
        self.start_playback_from_playhead(cx);
        cx.notify();
    }

    pub(crate) fn start_playback_from_playhead(&mut self, cx: &mut Context<Self>) {
        self.start_playback_at_rate(1.0, cx);
    }

    pub(crate) fn start_playback_at_rate(&mut self, rate: f64, cx: &mut Context<Self>) {
        let clamped_rate = if rate.is_finite() && rate.abs() >= 0.05 {
            rate.clamp(-8.0, 8.0)
        } else {
            1.0
        };
        self.is_playing = true;
        self.shell.project.shuttle_rate = clamped_rate;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let generation = self.playback_generation;
        let doc_snapshot = self.doc.clone();
        let workspace_root = self.workspace.root.clone();
        let doc_duration = doc_snapshot.duration.max(0.1);
        let fps = doc_snapshot.fps.clamp(12, 120) as f64;
        let tick_interval = frame_aligned_tick_interval(doc_snapshot.fps);

        // Non-1× shuttle playback (fast-forward 2×/4× or reverse -1×/-2×/-4×) uses deterministic
        // wall-clock stepping without 1× AVAudioPlayer desync and stops cleanly at timeline bounds.
        if (clamped_rate - 1.0).abs() >= 0.05 {
            let _ = audio_player_stop();
            if clamped_rate > 0.0 && self.playhead_sec >= doc_duration - 0.02 {
                self.playhead_sec = 0.0;
            } else if clamped_rate < 0.0 && self.playhead_sec <= 0.02 {
                self.playhead_sec = doc_duration;
            }
            let start_pos = self.playhead_sec.clamp(0.0, doc_duration);
            cx.spawn(async move |this, cx| {
                let mut last_tick = Instant::now();
                let mut last_rendered_frame_idx: Option<i64> =
                    Some((start_pos * fps).floor() as i64);
                loop {
                    cx.background_executor().timer(tick_interval).await;
                    let now = Instant::now();
                    let dt_sec = now.duration_since(last_tick).as_secs_f64().clamp(0.0, 0.25);
                    last_tick = now;

                    let keep_going = this
                        .update(cx, |view, cx| {
                            if !view.is_playing || view.playback_generation != generation {
                                return false;
                            }
                            let next_pos = view.playhead_sec + dt_sec * clamped_rate;
                            if clamped_rate > 0.0 && next_pos >= doc_duration {
                                view.playhead_sec = doc_duration;
                                view.stop_playback();
                                view.request_preview_async(cx);
                                cx.notify();
                                return false;
                            }
                            if clamped_rate < 0.0 && next_pos <= 0.0 {
                                view.playhead_sec = 0.0;
                                view.stop_playback();
                                view.request_preview_async(cx);
                                cx.notify();
                                return false;
                            }
                            view.playhead_sec = next_pos.clamp(0.0, doc_duration);
                            let target_frame_idx = (view.playhead_sec * fps).floor() as i64;
                            if last_rendered_frame_idx != Some(target_frame_idx) {
                                last_rendered_frame_idx = Some(target_frame_idx);
                                view.request_preview_async(cx);
                                cx.notify();
                            }
                            true
                        })
                        .unwrap_or(false);
                    if !keep_going {
                        break;
                    }
                }
            })
            .detach();
            return;
        }

        let initial_start = self.playhead_sec.clamp(0.0, (doc_duration - 0.02).max(0.0));

        enum LoopStep {
            Stop,
            Continue { playhead: f64 },
            AdvanceWindow { next_start: f64, wrapped: bool },
        }

        cx.spawn(async move |this, cx| {
            let mut slot = 0_usize;
            let mut window_start_sec = initial_start;
            let mut window_end_sec =
                (window_start_sec + AUDIO_PREVIEW_WINDOW_SEC).min(doc_duration);
            let mut audio_clock_active = false;

            // Render ONLY the immediate <= 15s window before starting audio playback (< 25 ms startup)
            let initial_win_doc = build_audio_preview_window_doc(
                &doc_snapshot,
                window_start_sec,
                AUDIO_PREVIEW_WINDOW_SEC,
            );
            if initial_win_doc.duration > 0.02 && timeline_has_audible_clips(&initial_win_doc) {
                let mix_wav = workspace_root
                    .join(".viva")
                    .join(format!("preview-mix-{slot}.wav"));
                let mix_bg = mix_wav.clone();
                let root_bg = workspace_root.clone();
                let rendered = cx
                    .background_executor()
                    .spawn(async move {
                        render_timeline_audio_wav(&initial_win_doc, &mix_bg, Some(&root_bg))
                    })
                    .await;

                if rendered.is_ok() {
                    let still_active = this
                        .update(cx, |view, _| {
                            view.is_playing && view.playback_generation == generation
                        })
                        .unwrap_or(false);
                    if !still_active {
                        return;
                    }
                    audio_clock_active = audio_player_play_wav(&mix_wav, 0.0)
                        .map(|st| st.is_playing)
                        .unwrap_or(false);
                }
            }

            let mut last_tick = Instant::now();
            let mut last_rendered_frame_idx: Option<i64> =
                Some((window_start_sec * fps).floor() as i64);
            let mut prefetched_next: Option<gpui::Task<Option<(PathBuf, f64, f64)>>> = None;
            let mut prefetched_for_start: Option<f64> = None;

            loop {
                cx.background_executor().timer(tick_interval).await;
                let now = Instant::now();
                let dt_sec = now.duration_since(last_tick).as_secs_f64().clamp(0.0, 0.25);
                last_tick = now;

                let step = this
                    .update(cx, |view, cx| {
                        if !view.is_playing || view.playback_generation != generation {
                            return LoopStep::Stop;
                        }

                        if audio_clock_active {
                            if let Ok(status) = audio_player_status()
                                && status.is_playing
                            {
                                view.playhead_sec = (window_start_sec + status.current_time_sec)
                                    .clamp(0.0, doc_duration);
                            } else {
                                // Current window finished playing on AVAudioPlayer
                                view.playhead_sec = window_end_sec;
                            }
                        } else {
                            // Deterministic wall-clock progression for silent windows / headless hosts
                            view.playhead_sec = (view.playhead_sec + dt_sec).min(doc_duration);
                        }

                        if view.playhead_sec >= doc_duration - 0.02 {
                            return LoopStep::AdvanceWindow {
                                next_start: 0.0,
                                wrapped: true,
                            };
                        }
                        if window_end_sec < doc_duration - 0.02
                            && view.playhead_sec >= window_end_sec - 0.03
                        {
                            return LoopStep::AdvanceWindow {
                                next_start: window_end_sec,
                                wrapped: false,
                            };
                        }

                        let target_frame_idx = (view.playhead_sec * fps).floor() as i64;
                        if last_rendered_frame_idx != Some(target_frame_idx) {
                            last_rendered_frame_idx = Some(target_frame_idx);
                            view.request_preview_async(cx);
                            cx.notify();
                        }
                        LoopStep::Continue {
                            playhead: view.playhead_sec,
                        }
                    })
                    .unwrap_or(LoopStep::Stop);

                match step {
                    LoopStep::Stop => break,
                    LoopStep::Continue { playhead } => {
                        // Prefetch the next 15s window 2 seconds before boundary onto the alternate slot
                        if window_end_sec < doc_duration - 0.02
                            && playhead >= (window_end_sec - 2.0).max(window_start_sec)
                            && prefetched_next.is_none()
                        {
                            let next_start = window_end_sec;
                            let next_slot = (slot + 1) % 2;
                            let next_doc = build_audio_preview_window_doc(
                                &doc_snapshot,
                                next_start,
                                AUDIO_PREVIEW_WINDOW_SEC,
                            );
                            let next_end = (next_start + next_doc.duration).min(doc_duration);
                            let root_bg = workspace_root.clone();
                            let wav_path = root_bg
                                .join(".viva")
                                .join(format!("preview-mix-{next_slot}.wav"));
                            prefetched_for_start = Some(next_start);
                            prefetched_next = Some(cx.background_executor().spawn(async move {
                                if next_doc.duration > 0.02
                                    && timeline_has_audible_clips(&next_doc)
                                    && render_timeline_audio_wav(
                                        &next_doc,
                                        &wav_path,
                                        Some(&root_bg),
                                    )
                                    .is_ok()
                                {
                                    Some((wav_path, next_start, next_end))
                                } else {
                                    None
                                }
                            }));
                        }
                    }
                    LoopStep::AdvanceWindow {
                        next_start,
                        wrapped,
                    } => {
                        let ready_audio = if let Some(task) = prefetched_next.take()
                            && prefetched_for_start
                                .take()
                                .is_some_and(|s| (s - next_start).abs() < 0.05)
                        {
                            task.await
                        } else {
                            prefetched_for_start = None;
                            let next_slot = (slot + 1) % 2;
                            let next_doc = build_audio_preview_window_doc(
                                &doc_snapshot,
                                next_start,
                                AUDIO_PREVIEW_WINDOW_SEC,
                            );
                            let next_doc_dur = next_doc.duration;
                            if next_doc_dur > 0.02 && timeline_has_audible_clips(&next_doc) {
                                let wav_path = workspace_root
                                    .join(".viva")
                                    .join(format!("preview-mix-{next_slot}.wav"));
                                let wav_bg = wav_path.clone();
                                let root_bg = workspace_root.clone();
                                let rendered = cx
                                    .background_executor()
                                    .spawn(async move {
                                        render_timeline_audio_wav(
                                            &next_doc,
                                            &wav_bg,
                                            Some(&root_bg),
                                        )
                                    })
                                    .await;
                                if rendered.is_ok() {
                                    Some((
                                        wav_path,
                                        next_start,
                                        (next_start + next_doc_dur).min(doc_duration),
                                    ))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };

                        slot = (slot + 1) % 2;

                        let still_active = this
                            .update(cx, |view, cx| {
                                if !view.is_playing || view.playback_generation != generation {
                                    return false;
                                }
                                let _ = audio_player_stop();
                                window_start_sec = next_start;
                                window_end_sec =
                                    (next_start + AUDIO_PREVIEW_WINDOW_SEC).min(doc_duration);
                                audio_clock_active =
                                    if let Some((ref wav_path, ws, we)) = ready_audio {
                                        window_start_sec = ws;
                                        window_end_sec = we;
                                        audio_player_play_wav(wav_path, 0.0)
                                            .map(|st| st.is_playing)
                                            .unwrap_or(false)
                                    } else {
                                        false
                                    };
                                view.playhead_sec = next_start;
                                let target_frame_idx = (view.playhead_sec * fps).floor() as i64;
                                if wrapped || last_rendered_frame_idx != Some(target_frame_idx) {
                                    last_rendered_frame_idx = Some(target_frame_idx);
                                    view.request_preview_async(cx);
                                    cx.notify();
                                }
                                true
                            })
                            .unwrap_or(false);
                        if !still_active {
                            break;
                        }
                        last_tick = Instant::now();
                    }
                }
            }
        })
        .detach();
    }

    pub fn switch_sequence(&mut self, seq_id: &str, cx: &mut Context<Self>) {
        self.stop_playback();
        match self.workspace.manage_sequences(SequenceAction::SetDefault {
            id: seq_id.to_string(),
        }) {
            Ok(manifest) => {
                self.sequences = manifest.sequences;
                match self.workspace.load_active_timeline() {
                    Ok(reloaded) => {
                        self.doc = reloaded;
                        self.selected_clip_id = self
                            .doc
                            .tracks
                            .iter()
                            .flat_map(|t| t.clips.iter())
                            .next()
                            .map(|c| c.id.clone());
                        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                        let loaded_revs = self.workspace.list_revisions().ok();
                        self.revision_cursor =
                            loaded_revs.as_ref().and_then(|r| r.len().checked_sub(1));
                        self.cached_revisions = loaded_revs;
                        self.last_media_map_snap = None;
                        self.last_param_edit = None;
                        self.status_banner = t!(
                            "shell.status.switched_sequence",
                            title = self.doc.title.as_str(),
                            w = self.doc.width,
                            h = self.doc.height,
                            fps = self.doc.fps
                        )
                        .into_owned();
                        self.refresh_preview();
                        self.refresh_missing_waveforms(cx);
                    }
                    Err(e) => {
                        self.status_banner =
                            t!("shell.status.sequence_load_failed", error = e.to_string())
                                .into_owned();
                    }
                }
            }
            Err(e) => {
                self.status_banner =
                    t!("shell.status.sequence_switch_failed", error = e.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    pub fn create_quick_sequence(&mut self, portrait_9_16: bool, cx: &mut Context<Self>) {
        self.stop_playback();
        let existing_ids: HashSet<&str> = self.sequences.iter().map(|s| s.id.as_str()).collect();
        let prefix = if portrait_9_16 {
            "seq_vertical"
        } else {
            "seq_landscape"
        };
        let mut idx = 1_usize;
        let seq_id = loop {
            let cand = format!("{prefix}_{idx}");
            if !existing_ids.contains(cand.as_str()) {
                break cand;
            }
            idx += 1;
        };
        let (width, height, name) = if portrait_9_16 {
            (
                1080,
                1920,
                t!("shell.status.sequence_portrait_name", idx = idx).into_owned(),
            )
        } else {
            (
                1920,
                1080,
                t!("shell.status.sequence_landscape_name", idx = idx).into_owned(),
            )
        };

        match self.workspace.manage_sequences(SequenceAction::Create {
            id: seq_id,
            name: name.clone(),
            href: None,
            width: Some(width),
            height: Some(height),
            fps: Some(self.doc.fps.clamp(24, 60)),
            set_default: true,
        }) {
            Ok(manifest) => {
                self.sequences = manifest.sequences;
                if let Ok(reloaded) = self.workspace.load_active_timeline() {
                    self.doc = reloaded;
                    self.selected_clip_id = self
                        .doc
                        .tracks
                        .iter()
                        .flat_map(|t| t.clips.iter())
                        .next()
                        .map(|c| c.id.clone());
                    self.playhead_sec = 0.0;
                    let loaded_revs = self.workspace.list_revisions().ok();
                    self.revision_cursor =
                        loaded_revs.as_ref().and_then(|r| r.len().checked_sub(1));
                    self.cached_revisions = loaded_revs;
                    self.last_media_map_snap = None;
                    self.last_param_edit = None;
                    self.status_banner = t!(
                        "shell.status.sequence_created",
                        name = name.as_str(),
                        w = width,
                        h = height
                    )
                    .into_owned();
                    self.refresh_preview();
                    self.refresh_missing_waveforms(cx);
                }
            }
            Err(e) => {
                self.status_banner =
                    t!("shell.status.sequence_create_failed", error = e.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    pub fn split_selected_at_playhead(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            self.status_banner = t!("shell.status.select_clip_first").into_owned();
            cx.notify();
            return;
        };
        let t = self.playhead_sec;
        match split_clip_in_doc(&mut self.doc, target_id, t) {
            SplitClipOutcome::Split { .. } => {
                let time_str = format!("{t:.2}");
                self.commit_doc(&t!(
                    "shell.status.split_done",
                    clip = target_id.as_str(),
                    time = time_str.as_str()
                ));
            }
            SplitClipOutcome::TrackLocked(track_name) => {
                self.status_banner =
                    t!("shell.status.track_locked", name = track_name.as_str()).into_owned();
            }
            SplitClipOutcome::OutOfRange | SplitClipOutcome::NotFound => {
                self.status_banner = t!(
                    "shell.status.playhead_outside_clip",
                    clip = target_id.as_str()
                )
                .into_owned();
            }
        }
        cx.notify();
    }

    pub fn delete_selected_clip(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut removed = false;
        for track in &mut self.doc.tracks {
            if track.clips.iter().any(|c| &c.id == target_id) {
                if track.locked {
                    self.status_banner =
                        t!("shell.status.track_locked", name = track.name.as_str()).into_owned();
                    cx.notify();
                    return;
                }
                let before = track.clips.len();
                track.clips.retain(|c| &c.id != target_id);
                if track.clips.len() < before {
                    removed = true;
                }
            }
        }
        if removed {
            self.doc
                .transitions
                .retain(|tr| &tr.from != target_id && &tr.to != target_id);
            self.doc.apply_main_track_magnet();
            self.selected_clip_id = None;
            self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
            self.commit_doc(&t!("shell.status.delete_done", clip = target_id.as_str()));
            cx.notify();
        }
    }

    pub fn apply_effect_to_selected(&mut self, effect_id: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            let msg = t!("shell.status.select_clip_first").into_owned();
            self.status_banner = msg.clone();
            self.push_toast(2, msg);
            cx.notify();
            return;
        };

        match apply_effect_or_transition_to_clip(&mut self.doc, clip_id, effect_id) {
            ApplyEffectOutcome::EffectAdded { clip_id } => {
                self.commit_doc(&t!(
                    "shell.status.effect_added",
                    clip = clip_id.as_str(),
                    effect = effect_id
                ));
                cx.notify();
            }
            ApplyEffectOutcome::TransitionUpserted {
                from_clip_id,
                to_clip_id,
                ..
            } => {
                let msg = t!(
                    "shell.status.transition_added",
                    effect = effect_id,
                    from = from_clip_id.as_str(),
                    to = to_clip_id.as_str()
                )
                .into_owned();
                self.commit_doc(&msg);
                self.push_toast(1, msg);
                cx.notify();
            }
            ApplyEffectOutcome::TrackLocked(track_name) => {
                let msg = t!("shell.status.track_locked", name = track_name.as_str()).into_owned();
                self.status_banner = msg.clone();
                self.push_toast(2, msg);
                cx.notify();
            }
            ApplyEffectOutcome::VisualEffectOnAudio { clip_id } => {
                let msg = t!(
                    "shell.status.visual_effect_on_audio",
                    clip = clip_id.as_str()
                )
                .into_owned();
                self.status_banner = msg.clone();
                self.push_toast(2, msg);
                cx.notify();
            }
            ApplyEffectOutcome::TransitionNeedsNeighbor { clip_id } => {
                let msg = t!(
                    "shell.status.transition_needs_neighbor",
                    clip = clip_id.as_str()
                )
                .into_owned();
                self.status_banner = msg.clone();
                self.push_toast(2, msg);
                cx.notify();
            }
            ApplyEffectOutcome::TransitionOnAudio { clip_id } => {
                let msg =
                    t!("shell.status.transition_on_audio", clip = clip_id.as_str()).into_owned();
                self.status_banner = msg.clone();
                self.push_toast(2, msg);
                cx.notify();
            }
            ApplyEffectOutcome::ClipNotFound | ApplyEffectOutcome::UnknownEffect => {}
        }
    }

    pub(crate) fn set_selected_lut_preset(&mut self, preset: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut applied = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner =
                        t!("shell.status.track_locked", name = track.name.as_str()).into_owned();
                    cx.notify();
                    return;
                }
                if let Some(lut_fx) = clip
                    .effects
                    .iter_mut()
                    .find(|e| e.effect_type == "builtin.apply-color-lut@1")
                {
                    lut_fx
                        .params
                        .insert("preset".into(), serde_json::json!(preset));
                } else {
                    clip.effects.push(EffectInstance {
                        id: format!("fx-lut-{}", clip.effects.len() + 1),
                        effect_type: "builtin.apply-color-lut@1".into(),
                        enabled: true,
                        params: BTreeMap::from([("preset".into(), serde_json::json!(preset))]),
                    });
                }
                applied = true;
                break;
            }
        }
        if applied {
            self.commit_doc(&t!("shell.status.lut_changed", preset = preset));
            cx.notify();
        }
    }

    pub fn undo_revision(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        match undo_workspace_revision(
            &self.workspace,
            &mut self.revision_cursor,
            &mut self.last_param_edit,
        ) {
            Ok(Some((restored, rev, idx, total))) => {
                self.doc = restored;
                let snap_path =
                    revision_media_map_snapshot_path(&self.workspace.root, &rev.revision_id);
                if snap_path.is_file() {
                    self.media_map = load_media_map(&self.workspace.root);
                    self.last_media_map_snap =
                        Some((compute_media_map_fingerprint(&self.media_map), snap_path));
                } else {
                    self.last_media_map_snap = None;
                }
                if let Ok(revs) = self.workspace.list_revisions() {
                    sync_change_cards_restored_for_cursor(
                        &mut self.chat_ui.change_cards,
                        &revs,
                        idx,
                    );
                    self.cached_revisions = Some(revs);
                }
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.status_banner = t!(
                    "shell.status.undone",
                    idx = idx + 1,
                    total = total,
                    rev = rev.revision_id.as_str()
                )
                .into_owned();
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
            }
            Ok(None) => {
                self.status_banner = t!("shell.status.undo_at_start").into_owned();
            }
            Err(e) => {
                self.status_banner =
                    t!("shell.status.undo_failed", error = e.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    pub fn redo_revision(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        match redo_workspace_revision(
            &self.workspace,
            &mut self.revision_cursor,
            &mut self.last_param_edit,
        ) {
            Ok(Some((restored, rev, idx, total))) => {
                self.doc = restored;
                let snap_path =
                    revision_media_map_snapshot_path(&self.workspace.root, &rev.revision_id);
                if snap_path.is_file() {
                    self.media_map = load_media_map(&self.workspace.root);
                    self.last_media_map_snap =
                        Some((compute_media_map_fingerprint(&self.media_map), snap_path));
                } else {
                    self.last_media_map_snap = None;
                }
                if let Ok(revs) = self.workspace.list_revisions() {
                    sync_change_cards_restored_for_cursor(
                        &mut self.chat_ui.change_cards,
                        &revs,
                        idx,
                    );
                    self.cached_revisions = Some(revs);
                }
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.status_banner = t!(
                    "shell.status.redone",
                    idx = idx + 1,
                    total = total,
                    rev = rev.revision_id.as_str()
                )
                .into_owned();
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
            }
            Ok(None) => {
                self.status_banner = t!("shell.status.redo_at_latest").into_owned();
            }
            Err(e) => {
                self.status_banner =
                    t!("shell.status.redo_failed", error = e.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    pub(crate) fn open_export_modal(&mut self, fmt: ExportFormat, cx: &mut Context<Self>) {
        self.export_ui.open_for_format(fmt, &self.doc.title);
        cx.notify();
    }

    pub(crate) fn run_export(&mut self, fmt: ExportFormat, _rel_out: &str, cx: &mut Context<Self>) {
        self.open_export_modal(fmt, cx);
    }

    pub(crate) fn browse_export_destination(&mut self, cx: &mut Context<Self>) {
        let prompt = t!("export.dialog.save_prompt").into_owned();
        let default_dir = self.export_ui.output_dir.clone();
        let default_name = self.export_ui.filename.clone();
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    pick_export_save_path_osascript(&prompt, &default_dir, &default_name)
                })
                .await;
            let _ = this.update(cx, |view, cx| match picked {
                Ok(Some(path)) => {
                    view.export_ui.set_destination_path(path);
                    cx.notify();
                }
                Ok(None) => {}
                Err(e) => {
                    let msg = t!("shell.status.export_failed", error = e.to_string()).into_owned();
                    view.status_banner = msg.clone();
                    view.push_toast(3, msg);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    pub(crate) fn start_configured_export(&mut self, cx: &mut Context<Self>) {
        if self.background_job_busy {
            let msg = t!("shell.status.busy").into_owned();
            self.status_banner = msg.clone();
            self.push_toast(2, msg);
            cx.notify();
            return;
        }
        let config = self.export_ui.build_job_config();
        let filename_label = config
            .destination
            .file_name()
            .and_then(|n| n.to_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.export_ui.filename.clone());

        self.ai_job_generation = self.ai_job_generation.wrapping_add(1);
        let job_gen = self.ai_job_generation;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.bg_cancel_flag = Some(Arc::clone(&cancel_flag));
        self.background_job_busy = true;
        self.export_ui.progress = None;
        self.export_ui.last_completed = None;
        let task_label = t!(
            "export.progress.exporting",
            filename = filename_label.as_str()
        )
        .into_owned();
        self.active_bg_task = Some(task_label.clone());
        self.status_banner = task_label;
        cx.notify();

        let compositor = Arc::clone(&self.compositor);
        let doc = self.doc.clone();
        let root = self.workspace.root.clone();
        let cancel_bg = Arc::clone(&cancel_flag);

        cx.spawn(async move |this, cx| {
            let (prog_tx, mut prog_rx) = tokio::sync::mpsc::unbounded_channel::<ExportProgress>();
            let export_task = cx.background_executor().spawn(async move {
                let mut last_pct: Option<u32> = None;
                let res = export_sequence_configured(
                    &compositor,
                    &doc,
                    &config,
                    Some(&root),
                    Some(&cancel_bg),
                    &mut |prog| {
                        let pct = (prog.fraction() * 100.0).round() as u32;
                        if last_pct != Some(pct) || prog.completed_frames == prog.total_frames {
                            last_pct = Some(pct);
                            let _ = prog_tx.send(prog);
                        }
                    },
                );
                drop(prog_tx);
                res
            });

            while let Some(mut latest) = prog_rx.recv().await {
                while let Ok(newer) = prog_rx.try_recv() {
                    latest = newer;
                }
                let keep_going = this
                    .update(cx, |view, cx| {
                        if !should_accept_bg_job_completion(
                            view.ai_job_generation,
                            job_gen,
                            cancel_flag.load(Ordering::Relaxed),
                        ) {
                            return false;
                        }
                        view.export_ui.progress = Some(latest);
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }

            let outcome = export_task.await;

            let _ = this.update(cx, |view, cx| {
                if !should_accept_bg_job_completion(
                    view.ai_job_generation,
                    job_gen,
                    cancel_flag.load(Ordering::Relaxed),
                ) {
                    view.export_ui.progress = None;
                    cx.notify();
                    return;
                }
                view.background_job_busy = false;
                view.active_bg_task = None;
                view.bg_cancel_flag = None;
                view.export_ui.progress = None;
                match outcome {
                    Ok(configured) => {
                        let out = configured.primary;
                        let out_path_str = out.output_path.display().to_string();
                        let fmt_str = format!("{:?}", out.format);
                        let fname = out
                            .output_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| out_path_str.clone());
                        let banner = if configured.srt_sidecar_path.is_some() {
                            t!(
                                "export.completed.banner_with_srt",
                                filename = fname.as_str()
                            )
                            .into_owned()
                        } else {
                            t!("export.completed.banner", filename = fname.as_str()).into_owned()
                        };
                        view.export_ui.last_completed = Some(CompletedExportBanner {
                            output_path: out.output_path,
                            srt_path: configured.srt_sidecar_path,
                            format: out.format,
                        });
                        view.status_banner = banner.clone();
                        view.push_toast(1, banner);
                        view.chat.push_system(
                            t!(
                                "shell.status.export_log",
                                format = fmt_str.as_str(),
                                path = out_path_str.as_str()
                            )
                            .into_owned(),
                        );
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "Configured sequence export failed");
                        let msg =
                            t!("shell.status.export_failed", error = e.to_string()).into_owned();
                        view.status_banner = msg.clone();
                        view.push_toast(3, msg.clone());
                        view.chat.push_system(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn render_export_modal_overlay(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<gpui::AnyElement> {
        if !self.export_ui.is_open {
            return None;
        }
        let weak = cx.entity().downgrade();
        let modal = render_export_settings_modal(
            &self.export_ui,
            self.doc.width,
            self.doc.height,
            self.doc.fps,
            self.background_job_busy,
            move |action, _window, cx| {
                let _ = weak.update(cx, |this, cx| match action {
                    ExportModalAction::SetFormat(fmt) => {
                        this.export_ui.set_format(fmt);
                        cx.notify();
                    }
                    ExportModalAction::SetCodec(codec) => {
                        this.export_ui.set_codec(codec);
                        cx.notify();
                    }
                    ExportModalAction::SetResolution(res) => {
                        this.export_ui.resolution = res;
                        cx.notify();
                    }
                    ExportModalAction::SetFps(fps) => {
                        this.export_ui.fps = fps;
                        cx.notify();
                    }
                    ExportModalAction::ToggleBurnSubtitles => {
                        this.export_ui.burn_subtitles = !this.export_ui.burn_subtitles;
                        cx.notify();
                    }
                    ExportModalAction::ToggleSrtSidecar => {
                        this.export_ui.export_srt_sidecar = !this.export_ui.export_srt_sidecar;
                        cx.notify();
                    }
                    ExportModalAction::BrowseDestination => {
                        this.browse_export_destination(cx);
                    }
                    ExportModalAction::ConfirmExport => {
                        this.export_ui.close();
                        this.start_configured_export(cx);
                    }
                    ExportModalAction::Cancel => {
                        this.export_ui.close();
                        cx.notify();
                    }
                });
            },
            window,
            cx,
        );
        Some(modal)
    }

    pub(crate) fn run_timeline_qa(&mut self, cx: &mut Context<Self>) {
        if self.background_job_busy {
            let msg = t!("shell.status.busy").into_owned();
            self.status_banner = msg.clone();
            self.push_toast(2, msg);
            cx.notify();
            return;
        }
        self.ai_job_generation = self.ai_job_generation.wrapping_add(1);
        let job_gen = self.ai_job_generation;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.bg_cancel_flag = Some(Arc::clone(&cancel_flag));
        self.background_job_busy = true;
        let task_label = t!("shell.status.reviewing").into_owned();
        self.active_bg_task = Some(task_label.clone());
        self.status_banner = task_label;
        cx.notify();

        let compositor = Arc::clone(&self.compositor);
        let doc = self.doc.clone();
        let root = self.workspace.root.clone();

        cx.spawn(async move |this, cx| {
            let qa = cx
                .background_executor()
                .spawn(async move {
                    review_timeline_output_with_root(&compositor, &doc, 2.0, Some(&root))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                if !should_accept_bg_job_completion(
                    view.ai_job_generation,
                    job_gen,
                    cancel_flag.load(Ordering::Relaxed),
                ) {
                    cx.notify();
                    return;
                }
                view.background_job_busy = false;
                view.active_bg_task = None;
                view.bg_cancel_flag = None;
                let passed = qa.passed;
                let result_label = if passed {
                    t!("shell.status.review_passed").into_owned()
                } else {
                    t!("shell.status.review_failed").into_owned()
                };
                let summary = t!(
                    "shell.status.review_done",
                    result = result_label.as_str(),
                    frames = qa.frames_sampled,
                    issues = qa.issues.len()
                )
                .into_owned();
                view.status_banner = summary.clone();
                view.push_toast(if passed { 1 } else { 2 }, summary);
                view.last_qa = Some(qa);
                view.open_inspector_overlay(cx);
            });
        })
        .detach();
    }

    pub(crate) fn run_coreai_demo(&mut self, model_id: String, cx: &mut Context<Self>) {
        if self.background_job_busy || self.active_coreai_model.is_some() {
            let msg = t!("shell.status.busy").into_owned();
            self.status_banner = msg.clone();
            self.push_toast(2, msg);
            cx.notify();
            return;
        }

        let cap = global_model_catalog()
            .get(&model_id)
            .map(|s| s.capability)
            .unwrap_or(CoreAiCapability::NativeSystemRuntime);
        let expects_media_input = !matches!(
            cap,
            CoreAiCapability::SpeechSynthesis | CoreAiCapability::NativeSystemRuntime
        );
        let target = if expects_media_input {
            resolve_coreai_target_for_doc(
                &self.doc,
                self.selected_clip_id.as_deref(),
                &self.media_map,
                &self.workspace.root,
                cap,
            )
        } else {
            None
        };

        self.ai_job_generation = self.ai_job_generation.wrapping_add(1);
        let job_gen = self.ai_job_generation;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag_bg = Arc::clone(&cancel_flag);
        self.bg_cancel_flag = Some(Arc::clone(&cancel_flag));
        self.background_job_busy = true;
        self.active_coreai_model = Some(model_id.clone());
        if self.drawers_ui.ai_cancelled_model_id.as_deref() == Some(model_id.as_str()) {
            self.drawers_ui.ai_cancelled_model_id = None;
        }
        let task_label = t!("shell.status.ai_running", model = model_id.as_str()).into_owned();
        self.active_bg_task = Some(task_label.clone());
        self.status_banner = task_label;
        cx.notify();

        let root = self.workspace.root.clone();
        let mut map_clone = self.media_map.clone();
        let run_model_id = model_id.clone();
        let locale_code = crate::ui::i18n::current_locale().code().to_string();
        let sample_tts_prompt = t!("shell.ai.sample_tts_prompt").into_owned();

        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let outputs_dir = root.join("outputs");
                    let _ = std::fs::create_dir_all(&outputs_dir);
                    let out_ext = if matches!(
                        cap,
                        CoreAiCapability::Matting | CoreAiCapability::SuperResolution
                    ) {
                        "png"
                    } else {
                        "wav"
                    };
                    let out_path = outputs_dir.join(format!("{run_model_id}.{out_ext}"));

                    let req = CoreAiExecutionRequest {
                        model_id: run_model_id.clone(),
                        input_path: target.as_ref().map(|(_, p, _)| p.clone()),
                        output_path: Some(out_path),
                        text_prompt: Some(sample_tts_prompt),
                        language: Some(locale_code),
                        custom_coreai_bundle: None,
                    };

                    if expects_media_input
                        && let Some((asset_id, disk_path, media_src)) = target
                        && disk_path.is_file()
                    {
                        map_clone.assets.entry(asset_id.clone()).or_insert_with(|| {
                            MediaAssetEntry {
                                asset_id: asset_id.clone(),
                                display_name: disk_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(asset_id.as_str())
                                    .to_string(),
                                media_path: media_src,
                                duration_sec: 5.0,
                                width: None,
                                height: None,
                                words: vec![],
                                analyzed_spans: vec![],
                                issued_receipts: HashSet::new(),
                            }
                        });
                        let res = CoreAiRuntime::execute_into_media_map_with_root(
                            &mut map_clone,
                            &asset_id,
                            &req,
                            Some(&root),
                        )?;
                        let _ =
                            save_media_map_if_not_cancelled(&root, &map_clone, &cancel_flag_bg)?;
                        Ok::<
                            (
                                viva_coreai::CoreAiExecutionOutput,
                                Option<(String, MediaMap)>,
                            ),
                            anyhow::Error,
                        >((res, Some((asset_id, map_clone))))
                    } else {
                        let res = CoreAiRuntime::execute(&req)?;
                        Ok((res, None))
                    }
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                if !should_accept_bg_job_completion(
                    view.ai_job_generation,
                    job_gen,
                    cancel_flag.load(Ordering::Relaxed),
                ) {
                    if view.drawers_ui.ai_cancelled_model_id.as_deref() == Some(model_id.as_str()) {
                        view.drawers_ui.ai_cancelled_model_id = None;
                    }
                    cx.notify();
                    return;
                }
                if view.drawers_ui.ai_cancelled_model_id.as_deref() == Some(model_id.as_str()) {
                    view.drawers_ui.ai_cancelled_model_id = None;
                    view.active_bg_task = None;
                    view.bg_cancel_flag = None;
                    cx.notify();
                    return;
                }
                view.background_job_busy = false;
                view.active_coreai_model = None;
                view.active_bg_task = None;
                view.bg_cancel_flag = None;
                match outcome {
                    Ok((res, maybe_updated)) => {
                        let summary = serde_json::to_string(&res).unwrap_or_default();
                        let clipped: String = summary.chars().take(120).collect();
                        if let Some((asset_id, updated_map)) = maybe_updated {
                            view.media_map = updated_map;
                            view.sync_current_revision_media_map_snapshot();
                            let banner = t!(
                                "shell.status.ai_done_with_asset",
                                model = model_id.as_str(),
                                asset = asset_id.as_str()
                            )
                            .into_owned();
                            view.status_banner = banner.clone();
                            view.push_toast(1, banner);
                            view.chat.push_system(
                                t!(
                                    "shell.status.ai_log_with_asset",
                                    model = model_id.as_str(),
                                    asset = asset_id.as_str(),
                                    summary = clipped.as_str()
                                )
                                .into_owned(),
                            );
                        } else {
                            let banner =
                                t!("shell.status.ai_done", model = model_id.as_str()).into_owned();
                            view.status_banner = banner.clone();
                            view.push_toast(1, banner);
                            view.chat.push_system(
                                t!(
                                    "shell.status.ai_log",
                                    model = model_id.as_str(),
                                    summary = clipped.as_str()
                                )
                                .into_owned(),
                            );
                        }
                    }
                    Err(e) => {
                        let msg = t!(
                            "shell.status.ai_failed",
                            model = model_id.as_str(),
                            error = e.to_string()
                        )
                        .into_owned();
                        view.status_banner = msg.clone();
                        view.push_toast(3, msg.clone());
                        view.chat.push_system(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

fn is_image_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic"
    )
}

fn is_audio_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg"
    )
}

fn capability_prefers_audio(cap: CoreAiCapability) -> bool {
    matches!(
        cap,
        CoreAiCapability::Transcribe
            | CoreAiCapability::WordAlignment
            | CoreAiCapability::VoiceActivity
            | CoreAiCapability::SpeakerDiarization
            | CoreAiCapability::AudioUnderstanding
            | CoreAiCapability::MusicTagging
            | CoreAiCapability::BeatTracking
            | CoreAiCapability::SpeechDenoise
            | CoreAiCapability::VocalSeparation
            | CoreAiCapability::VoiceCloning
    )
}

fn capability_prefers_visual(cap: CoreAiCapability) -> bool {
    matches!(
        cap,
        CoreAiCapability::VisualDecision
            | CoreAiCapability::VisualDescription
            | CoreAiCapability::ImageTextEmbedding
            | CoreAiCapability::Ocr
            | CoreAiCapability::FaceDetection
            | CoreAiCapability::FaceRecognition
            | CoreAiCapability::Matting
            | CoreAiCapability::SuperResolution
    )
}

/// Resolves `(asset_id, media_disk_path, media_src)` for running a CoreAI capability by checking
/// the currently selected timeline clip first and falling back to the first matching existing
/// on-disk asset in `media_map`.
pub fn resolve_coreai_target_for_doc(
    doc: &TimelineDocument,
    selected_clip_id: Option<&str>,
    media_map: &MediaMap,
    workspace_root: &Path,
    cap: CoreAiCapability,
) -> Option<(String, PathBuf, String)> {
    if let Some(sel_id) = selected_clip_id
        && let Some(clip) = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == sel_id)
    {
        let src_opt = match &clip.kind {
            ClipKind::Video { src, .. } | ClipKind::Audio { src, .. } | ClipKind::Image { src } => {
                Some(src.as_str())
            }
            ClipKind::Component { .. } => None,
        };
        if let Some(src) = src_opt
            && let Some(disk_path) = resolve_media_path(src, Some(workspace_root))
            && disk_path.is_file()
        {
            let matched_asset_id = media_map
                .assets
                .values()
                .find(|a| {
                    a.media_path == src
                        || resolve_media_path(&a.media_path, Some(workspace_root)).as_deref()
                            == Some(disk_path.as_path())
                })
                .map(|a| a.asset_id.clone())
                .unwrap_or_else(|| clip.id.clone());
            return Some((matched_asset_id, disk_path, src.to_string()));
        }
    }

    let mut any_existing: Option<(String, PathBuf, String)> = None;
    for asset in media_map.assets.values() {
        if let Some(disk_path) = resolve_media_path(&asset.media_path, Some(workspace_root))
            && disk_path.is_file()
        {
            let is_match = if capability_prefers_audio(cap) {
                !is_image_ext(&disk_path)
            } else if capability_prefers_visual(cap) {
                !is_audio_ext(&disk_path)
            } else {
                true
            };
            if is_match {
                return Some((asset.asset_id.clone(), disk_path, asset.media_path.clone()));
            }
            if any_existing.is_none() {
                any_existing = Some((asset.asset_id.clone(), disk_path, asset.media_path.clone()));
            }
        }
    }

    any_existing
}

impl Render for VivaWorkbench {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for old_img in self.pending_dropped_images.drain(..) {
            let _ = window.drop_image(old_img);
        }

        // Sync cancellation if another surface (e.g. AI drawer TaskProgress) cleared busy state.
        if !self.background_job_busy && self.active_bg_task.is_some() {
            if let Some(flag) = self.bg_cancel_flag.take() {
                flag.store(true, Ordering::Relaxed);
            }
            self.ai_job_generation = self.ai_job_generation.wrapping_add(1);
            self.active_bg_task = None;
        }

        // Flush queued toast notifications into the GPUI notification host.
        for (level, msg) in self.pending_toasts.drain(..) {
            match level {
                1 => crate::ui::components::toast_success(msg, window, cx),
                2 => crate::ui::components::toast_warning(msg, window, cx),
                3 => crate::ui::components::toast_error(msg, window, cx),
                _ => crate::ui::components::toast_info(msg, window, cx),
            }
        }

        let theme = cx.viva_theme().clone();
        let header = self.render_shell_header(cx);
        let body = self.render_app_shell_body(window, cx);
        if self.pending_focus_effects_search
            && let Some(ref input) = self.drawers_ui.compact_effect_input
        {
            let fh = input.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
            self.pending_focus_effects_search = false;
        }
        let footer = self.render_shell_footer(cx);
        let palette_overlay = self.render_command_palette(window, cx);
        let agent_modal_overlay = self.render_agent_manager_modal(window, cx);
        let export_modal_overlay = self.render_export_modal_overlay(window, cx);
        let settings_modal_overlay = self.render_settings_modal_overlay(window, cx);

        div()
            .id("viva-workbench-root")
            .key_context("VivaWorkbench")
            .track_focus(&self.focus_handle)
            .relative()
            .font_family(".SystemUIFont")
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.window)
            .text_color(theme.colors.text.primary)
            .text_size(theme.typography.body)
            .on_action(cx.listener(|_this, _: &HideApp, _, cx| {
                cx.hide();
            }))
            .on_action(cx.listener(|_this, _: &HideOtherApps, _, cx| {
                cx.hide_other_apps();
            }))
            .on_action(cx.listener(|_this, _: &ShowAllApps, _, cx| {
                cx.unhide_other_apps();
            }))
            .on_action(cx.listener(|_this, _: &MinimizeWindow, window, _cx| {
                window.minimize_window();
            }))
            .on_action(cx.listener(|_this, _: &ZoomWindow, window, _cx| {
                window.zoom_window();
            }))
            .on_action(cx.listener(|_this, _: &ToggleFullScreen, window, _cx| {
                window.toggle_fullscreen();
            }))
            .on_action(cx.listener(|this, _: &OpenLogsFolder, _, cx| {
                this.open_logs_folder_in_finder(cx);
            }))
            .on_action(cx.listener(|this, _: &OpenSettings, _, cx| {
                this.open_settings_modal(cx);
            }))
            .on_action(cx.listener(|this, _: &OpenAgentManager, window, cx| {
                this.open_agent_manager_modal(window, cx);
            }))
            .on_action(cx.listener(|this, _: &SetThemeDark, window, cx| {
                this.apply_appearance_preference(Some(ThemeMode::Dark), Some(window), cx);
            }))
            .on_action(cx.listener(|this, _: &SetThemeLight, window, cx| {
                this.apply_appearance_preference(Some(ThemeMode::Light), Some(window), cx);
            }))
            .on_action(cx.listener(|this, _: &SetThemeSystem, window, cx| {
                this.apply_appearance_preference(None, Some(window), cx);
            }))
            .on_action(cx.listener(|this, _: &SetLocaleZhCn, _, cx| {
                this.apply_locale_preference(crate::ui::i18n::AppLocale::ZhCn, cx);
            }))
            .on_action(cx.listener(|this, _: &SetLocaleEn, _, cx| {
                this.apply_locale_preference(crate::ui::i18n::AppLocale::En, cx);
            }))
            .on_action(cx.listener(|this, _: &NewProjectInFolder, _, cx| {
                this.trigger_new_project_in_folder(cx);
            }))
            .on_action(cx.listener(|this, _: &NewEmptyProject, _, cx| {
                this.create_new_isolated_project(cx);
            }))
            .on_action(cx.listener(|this, _: &ClearCurrentSequence, _, cx| {
                this.reset_to_empty_project(cx);
            }))
            .on_action(cx.listener(|this, _: &OpenProjectFolder, _, cx| {
                this.trigger_open_project_folder(cx);
            }))
            .on_action(cx.listener(|this, _: &SaveProjectAsFolder, _, cx| {
                this.trigger_save_project_as_folder(cx);
            }))
            .on_action(cx.listener(|this, _: &RevealProjectInFinder, _, cx| {
                this.reveal_project_in_finder(cx);
            }))
            .on_action(cx.listener(|this, _: &QuoteSelectionToChat, window, cx| {
                this.quote_active_window_selection_to_chat(window, cx);
            }))
            .on_action(cx.listener(|this, _: &NextChatTab, _, cx| {
                this.cycle_open_chat_tab(1, cx);
            }))
            .on_action(cx.listener(|this, _: &PrevChatTab, _, cx| {
                this.cycle_open_chat_tab(-1, cx);
            }))
            .on_action(
                cx.listener(|this, _: &gpui_component::input::SelectAll, window, cx| {
                    if !this.is_any_text_input_focused(window, cx) {
                        gpui_base::TextSelection::select_all(window, cx);
                    }
                }),
            )
            .on_action(cx.listener(|this, _: &ClearRecentProjects, _, cx| {
                this.clear_recent_projects_menu(cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject0, _, cx| {
                this.open_recent_project_at_index(0, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject1, _, cx| {
                this.open_recent_project_at_index(1, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject2, _, cx| {
                this.open_recent_project_at_index(2, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject3, _, cx| {
                this.open_recent_project_at_index(3, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject4, _, cx| {
                this.open_recent_project_at_index(4, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenRecentProject5, _, cx| {
                this.open_recent_project_at_index(5, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenCommandPalette, window, cx| {
                this.toggle_command_palette(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleAssetsDrawer, _, cx| {
                this.toggle_drawer(crate::ui::shell::DrawerKind::Assets);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleDocumentsDrawer, _, cx| {
                this.toggle_drawer(crate::ui::shell::DrawerKind::Documents);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleCompositionsDrawer, _, cx| {
                this.toggle_drawer(crate::ui::shell::DrawerKind::Compositions);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleTimelinePanel, _, cx| {
                this.toggle_bottom_panel();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleRightDock, _, cx| {
                this.toggle_right_dock(cx);
            }))
            .on_action(cx.listener(|this, _: &FocusInspectorTab, _, cx| {
                this.toggle_inspector_overlay(cx);
            }))
            .on_action(cx.listener(|this, _: &FocusAssistantTab, window, cx| {
                this.focus_right_dock_tab(RightDockTab::Assistant, cx);
                this.ensure_composer_state(crate::ui::chat::ComposerVariant::Compact, window, cx);
                if let Some(ref state) = this.chat_ui.composer_state {
                    let fh = state.read(cx).focus_handle(cx);
                    window.focus(&fh, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &AutoCloseGaps, _, cx| {
                this.doc.apply_main_track_magnet();
                this.commit_doc(&t!("shell.status.magnet_done"));
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ReviewTimelineQa, _, cx| {
                this.run_timeline_qa(cx);
            }))
            .on_action(cx.listener(|this, _: &NewPortraitSequence, _, cx| {
                this.create_quick_sequence(true, cx);
            }))
            .on_action(cx.listener(|this, _: &NewLandscapeSequence, _, cx| {
                this.create_quick_sequence(false, cx);
            }))
            .on_action(cx.listener(|this, _: &UndoEdit, _, cx| {
                this.undo_revision(cx);
            }))
            .on_action(cx.listener(|this, _: &RedoEdit, _, cx| {
                this.redo_revision(cx);
            }))
            .on_action(cx.listener(|this, _: &TogglePlay, _, cx| {
                this.toggle_playback(cx);
            }))
            .on_action(cx.listener(|this, _: &SplitClip, _, cx| {
                this.split_selected_at_playhead(cx);
            }))
            .on_action(cx.listener(|this, _: &DeleteClip, _, cx| {
                if this.timeline_ui.active_tab == crate::ui::timeline::BottomPanelTab::Transcript
                    && this.timeline_ui.transcript_selection.is_some()
                {
                    this.delete_selected_transcript_words(cx);
                } else {
                    this.delete_selected_clip(cx);
                }
            }))
            .on_action(cx.listener(|this, _: &ToggleSafeZones, _, cx| {
                this.show_safe_zones = !this.show_safe_zones;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ExportMp4, _, cx| {
                this.open_export_modal(ExportFormat::Mp4, cx);
            }))
            .on_action(cx.listener(|this, _: &ExportFcpxml, _, cx| {
                this.open_export_modal(ExportFormat::Fcpxml, cx);
            }))
            .on_action(cx.listener(|this, _: &ExportOtio, _, cx| {
                this.open_export_modal(ExportFormat::Otio, cx);
            }))
            .on_action(cx.listener(|this, _: &ExportJianying, _, cx| {
                this.open_export_modal(ExportFormat::Jianying, cx);
            }))
            .on_action(cx.listener(|this, _: &ImportMedia, _, cx| {
                this.trigger_local_media_import(cx);
            }))
            .on_action(cx.listener(|this, _: &AddMarker, _, cx| {
                this.add_marker_at_playhead(cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomInTimeline, _, cx| {
                this.timeline_px_per_sec = (this.timeline_px_per_sec + 12.0).min(140.0);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ZoomOutTimeline, _, cx| {
                this.timeline_px_per_sec = (this.timeline_px_per_sec - 12.0).max(24.0);
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &FocusEffectSearch, window, cx| {
                if this.selected_clip_id.is_some()
                    && !this.is_project_empty()
                    && this.drawers_ui.active_center_surface
                        == crate::ui::drawers::CenterSurface::Composition
                {
                    this.shell.canvas.hud_popover =
                        Some(crate::ui::shell::HudPopover::EffectPicker);
                    if let Some(ref input) = this.drawers_ui.compact_effect_input {
                        let fh = input.read(cx).focus_handle(cx);
                        window.focus(&fh, cx);
                    } else {
                        this.pending_focus_effects_search = true;
                    }
                    cx.notify();
                } else {
                    this.open_command_palette(window, cx);
                    let project = this.palette_project_context();
                    this.palette_ui
                        .set_filter(crate::ui::palette::PaletteFilter::Effects, &project);
                    cx.notify();
                }
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if this.shell.settings_open {
                    if event.keystroke.key.as_str() == "escape" {
                        this.close_settings_modal(cx);
                        cx.stop_propagation();
                    }
                    return;
                }
                if this.export_ui.is_open {
                    if event.keystroke.key.as_str() == "escape" {
                        this.export_ui.close();
                        cx.notify();
                        cx.stop_propagation();
                    }
                    return;
                }
                if this.shell.project.renaming_title {
                    if event.keystroke.key.as_str() == "escape" {
                        this.cancel_inline_project_rename(Some(window), cx);
                        cx.stop_propagation();
                    }
                    return;
                }
                if this.chat_ui.agent_manager_open {
                    if event.keystroke.key.as_str() == "escape" {
                        this.close_agent_manager_modal(cx);
                        cx.stop_propagation();
                    }
                    return;
                }
                if this.palette_ui.is_open {
                    let _ = this.handle_palette_key_down(event, window, cx);
                    return;
                }
                this.handle_stage_key_down(event, window, cx);
            }))
            .on_key_up(cx.listener(|this, event: &KeyUpEvent, _, cx| {
                if event.keystroke.key.eq_ignore_ascii_case("v") {
                    this.release_compare_before(cx);
                }
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                this.handle_global_mouse_move(event, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    this.handle_global_mouse_up(event, window, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    this.handle_global_mouse_up(event, window, cx);
                }),
            )
            .child(header)
            .child(body)
            .child(footer)
            .child(palette_overlay)
            .children(agent_modal_overlay)
            .children(export_modal_overlay)
            .children(settings_modal_overlay)
    }
}

/// Converts an owned `RgbaFrame` into a GPUI `RenderImage` (BGRA8) **in place** with zero heap
/// allocation by swapping R <-> B directly inside `frame.data`.
pub fn rgba_frame_into_gpui_image(frame: viva_effects::RgbaFrame) -> Arc<RenderImage> {
    let (width, height) = (frame.width, frame.height);
    let bgra = frame.into_bgra_bytes();
    let buf = RgbaImage::from_raw(width, height, bgra)
        .expect("Valid BGRA dimensions for GPUI RenderImage");
    Arc::new(RenderImage::new(smallvec![Frame::new(buf)]))
}

pub fn rgba_frame_to_gpui_image(frame: &viva_effects::RgbaFrame) -> Arc<RenderImage> {
    let bgra = frame.to_bgra_bytes();
    let buf = RgbaImage::from_raw(frame.width, frame.height, bgra)
        .expect("Valid BGRA dimensions for GPUI RenderImage");
    Arc::new(RenderImage::new(smallvec![Frame::new(buf)]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_composer::{
        ChatComposerState, ChatMessageRole, PersistentAcpBridge, resolve_viva_cli_binary_with_env,
    };
    use crate::inspector_view::{
        clamp_and_step_param, effect_matches_search, excise_speech_words,
        excise_time_span_on_main_track, excise_transcript_observation,
        group_coreai_models_by_capability, group_coreai_panel_operators, import_local_media_file,
        parse_hex_color_rgb, slider_x_to_param_value, transcribe_asset_audio_to_media_map,
    };
    use crate::timeline_view::{
        MIN_CLIP_DURATION_SEC, MIN_CLIP_WIDTH_PX, TimelineDragKind, TrimEdge,
        apply_curve_preserving_edge_trim, clip_timeline_left_px, clip_timeline_width_px,
        compute_clamped_move_start, compute_clamped_trimmed_clip_bounds,
        compute_neighbor_clamp_bounds, compute_neighbor_move_clamp_bounds,
        compute_trimmed_clip_bounds, format_smpte, insert_marker_at_time, marker_kind_color_hex,
        remove_marker_by_id, resolve_marker_jump_time, scrub_x_to_time,
    };
    use crate::{build_macos_keybindings, build_macos_menus};
    use std::collections::HashSet;
    use viva_acp::{AcpPromptResult, AcpStreamEvent, PermissionMode, save_media_map};
    use viva_coreai::{
        MediaAssetEntry, MediaObservation, PRIMARY_NATIVE_OPERATOR_IDS, WordTimestamp,
    };
    use viva_effects::EffectParamKind;
    use viva_timeline::{
        Clip, ComponentBackend, SpeedCurve, SpeedKey, Track, VolumeEnvelope, VolumePoint,
    };

    #[test]
    fn smoke_test_pipeline_passes_and_serializes_json() {
        let report = run_smoke_test().expect("headless smoke test must pass");
        assert_eq!(report.status, "ok");
        assert_eq!(report.timeline_errors, 0);
        assert_eq!(report.effects_catalog_count, 328);
        assert_eq!(report.coreai_models_count, 46);
        assert_eq!(report.frame_width, 640);
        assert_eq!(report.frame_height, 360);
        assert_eq!(report.bgra_bytes, 640 * 360 * 4);
        assert_eq!(report.render_image_frames, 1);
        assert!(report.bgra_channel_swap_verified);
        assert!(
            report.text_system_font_count > 10,
            "expected > 10 system fonts, got {}",
            report.text_system_font_count
        );
        assert!(
            report.glyph_rasterization_verified,
            "glyph rasterization must be verified"
        );
        assert!(
            report.cjk_glyph_nonzero_pixels > 0,
            "CJK glyph rasterization must produce non-zero alpha pixels"
        );

        let serialized = serde_json::to_string(&report).expect("report serializes to JSON");
        let parsed: SmokeTestReport =
            serde_json::from_str(&serialized).expect("report round-trips");
        assert_eq!(parsed, report);
    }

    #[test]
    fn smpte_timecode_formatting_handles_fps_rollover_and_clamping() {
        assert_eq!(format_smpte(0.0, 30), "00:00:00:00");
        assert_eq!(format_smpte(-5.0, 30), "00:00:00:00");
        assert_eq!(format_smpte(f64::NAN, 30), "00:00:00:00");
        assert_eq!(format_smpte(1.5, 30), "00:00:01:15");
        assert_eq!(format_smpte(1.5, 24), "00:00:01:12");
        assert_eq!(format_smpte(65.25, 60), "00:01:05:15");
        assert_eq!(format_smpte(3661.0, 30), "01:01:01:00");
    }

    #[test]
    fn timeline_scrub_and_edge_trim_math() {
        assert!((scrub_x_to_time(550.0, 500.0, 50.0, 15.0) - 1.0).abs() < 1e-6);
        assert!((scrub_x_to_time(400.0, 500.0, 50.0, 15.0) - 0.0).abs() < 1e-6);
        assert!((scrub_x_to_time(2500.0, 500.0, 50.0, 15.0) - 15.0).abs() < 1e-6);

        // Left trim inward by +1.0s advances start, reduces duration, advances media_start
        let (s, d, m) = compute_trimmed_clip_bounds(TrimEdge::Left, 2.0, 5.0, 1.0);
        assert!((s - 3.0).abs() < 1e-6);
        assert!((d - 4.0).abs() < 1e-6);
        assert!((m - 1.0).abs() < 1e-6);

        // Left trim beyond end clamps duration to MIN_CLIP_DURATION_SEC
        let (s2, d2, _) = compute_trimmed_clip_bounds(TrimEdge::Left, 2.0, 5.0, 10.0);
        assert!((d2 - MIN_CLIP_DURATION_SEC).abs() < 1e-6);
        assert!((s2 + d2 - 7.0).abs() < 1e-6);

        // Right trim cannot shrink below MIN_CLIP_DURATION_SEC
        let (s3, d3, m3) = compute_trimmed_clip_bounds(TrimEdge::Right, 2.0, 1.0, -5.0);
        assert!((s3 - 2.0).abs() < 1e-6);
        assert!((d3 - MIN_CLIP_DURATION_SEC).abs() < 1e-6);
        assert!((m3 - 0.0).abs() < 1e-6);
    }

    #[test]
    fn transcript_sentence_excision_splits_trims_and_compacts_magnet() {
        let mut doc = TimelineDocument::default_demo("Speech Cut Test");
        // Demo V1 clips: shot-a [0.0..5.0], shot-b [5.0..11.5], shot-c [11.5..15.0]
        // Excise [0.5, 4.5] inside shot-a -> leaves [0.0..0.5] and [4.5..5.0], compacted to [0.0..0.5] & [0.5..1.0],
        // followed immediately by shot-b at 1.0..7.5 and shot-c at 7.5..11.0!
        let outcome = excise_time_span_on_main_track(&mut doc, 0.5, 4.5);
        assert!(outcome.changed);
        assert_eq!(outcome.split_clips, 1);

        let v1 = doc.tracks.iter().find(|t| t.id == "video-1").unwrap();
        assert_eq!(v1.clips.len(), 4);
        assert!((v1.clips[0].start - 0.0).abs() < 1e-6);
        assert!((v1.clips[0].duration - 0.5).abs() < 1e-6);
        assert!((v1.clips[1].start - 0.5).abs() < 1e-6);
        assert!((v1.clips[1].duration - 0.5).abs() < 1e-6);
        assert!((v1.clips[2].start - 1.0).abs() < 1e-6);
        assert!((v1.clips[3].end() - 11.0).abs() < 1e-6);

        // Verify media_start on the split right half advanced by 4.5s (1.2 + 4.5 = 5.7)
        if let ClipKind::Video { media_start, .. } = &v1.clips[1].kind {
            assert!((*media_start - 5.7).abs() < 1e-6);
        } else {
            panic!("expected video clip");
        }

        // Validate document has 0 compiler errors after excision
        let cat = global_catalog();
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "unexpected diagnostics: {errs:?}");
    }

    #[test]
    fn transcript_observation_excision_shifts_subsequent_sentences() {
        let mut doc = TimelineDocument::default_demo("Observation Cut");
        let mut map = MediaMap::demo_populated();
        assert_eq!(map.observations.len(), 2);

        let res =
            excise_transcript_observation(&mut doc, &mut map, "obs_01").expect("obs_01 exists");
        assert!(res.changed);
        assert_eq!(map.observations.len(), 1);
        // obs_02 was [5.2, 11.0]; after removing 4.0s from [0.5, 4.5], it shifts to [1.2, 7.0]
        assert_eq!(map.observations[0].id, "obs_02");
        assert!((map.observations[0].start_sec - 1.2).abs() < 1e-6);
        assert!((map.observations[0].end_sec - 7.0).abs() < 1e-6);

        // Locked V1 prevents excision cleanly
        if let Some(v1) = doc.tracks.iter_mut().find(|t| t.id == "video-1") {
            v1.locked = true;
        }
        let locked_res =
            excise_transcript_observation(&mut doc, &mut map, "obs_02").expect("obs_02 exists");
        assert!(!locked_res.changed);
        assert_eq!(map.observations.len(), 1);
    }

    #[test]
    fn effect_parameter_clamping_and_stepping_all_kinds() {
        // Float clamping at upper and lower bounds
        let float_kind = EffectParamKind::Float {
            min: -1.0,
            max: 1.0,
            default: 0.0,
        };
        let up = clamp_and_step_param(&float_kind, Some(&serde_json::json!(0.95)), 1);
        assert_eq!(up.as_f64(), Some(1.0));
        let down = clamp_and_step_param(&float_kind, Some(&serde_json::json!(-0.98)), -1);
        assert_eq!(down.as_f64(), Some(-1.0));
        let mid = clamp_and_step_param(&float_kind, Some(&serde_json::json!(0.0)), 1);
        assert_eq!(mid.as_f64(), Some(0.1));

        // Int clamping
        let int_kind = EffectParamKind::Int {
            min: 0,
            max: 10,
            default: 5,
        };
        assert_eq!(
            clamp_and_step_param(&int_kind, Some(&serde_json::json!(10)), 1).as_i64(),
            Some(10)
        );
        assert_eq!(
            clamp_and_step_param(&int_kind, Some(&serde_json::json!(0)), -1).as_i64(),
            Some(0)
        );

        // Bool toggle
        let bool_kind = EffectParamKind::Bool { default: false };
        assert_eq!(
            clamp_and_step_param(&bool_kind, Some(&serde_json::json!(false)), 1).as_bool(),
            Some(true)
        );
        assert_eq!(
            clamp_and_step_param(&bool_kind, Some(&serde_json::json!(true)), 1).as_bool(),
            Some(false)
        );

        // Enum wrap-around cycling
        let enum_kind = EffectParamKind::Enum {
            options: vec!["linear".into(), "smooth".into(), "cubic".into()],
            default: "linear".into(),
        };
        assert_eq!(
            clamp_and_step_param(&enum_kind, Some(&serde_json::json!("linear")), -1).as_str(),
            Some("cubic")
        );
        assert_eq!(
            clamp_and_step_param(&enum_kind, Some(&serde_json::json!("cubic")), 1).as_str(),
            Some("linear")
        );

        // ColorHex cycling and RGB parsing
        let col_kind = EffectParamKind::ColorHex {
            default: "#FFFFFF".into(),
        };
        let next_col = clamp_and_step_param(&col_kind, Some(&serde_json::json!("#FFFFFF")), 1);
        assert_eq!(next_col.as_str(), Some("#38BDF8"));
        assert_eq!(parse_hex_color_rgb("#38BDF8"), 0x38BDF8);
    }

    #[test]
    fn chat_composer_utf8_editing_and_live_acp_stream_events() {
        let mut chat = ChatComposerState::new(vec!["init".into()]);
        chat.push_user("fx", "给主镜头加胶片颗粒 !!");
        assert!(
            chat.messages
                .iter()
                .any(|m| m.role == ChatMessageRole::User && m.body == "给主镜头加胶片颗粒 !!")
        );

        // Live streaming events update assistant bubble + tool cards
        chat.begin_assistant_stream("fx CLI");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "fx".into(),
            version: "0.0.21".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::TextDelta("正在分析".into()));
        chat.apply_stream_event(AcpStreamEvent::ToolActivity(
            "apply_clip_effect(shot-a)".into(),
        ));
        chat.apply_stream_event(AcpStreamEvent::TextDelta("时间线完成。".into()));

        assert!(
            chat.messages
                .iter()
                .any(|m| m.role == ChatMessageRole::Tool)
        );
        let assistants: Vec<&crate::chat_composer::ChatMessage> = chat
            .messages
            .iter()
            .filter(|m| m.role == ChatMessageRole::Assistant)
            .collect();
        assert_eq!(assistants.len(), 2);
        assert_eq!(assistants[0].body, "正在分析");
        assert!(!assistants[0].streaming);
        assert_eq!(assistants[1].body, "时间线完成。");
        assert!(assistants[1].streaming);

        chat.finish_assistant_stream(&AcpPromptResult {
            agent_name: "fx".into(),
            agent_version: "0.0.21".into(),
            session_id: "sess_1".into(),
            reply_text: "正在分析时间线完成。".into(),
            stop_reason: "end_turn".into(),
        });
        assert!(
            chat.messages
                .iter()
                .filter(|m| m.role == ChatMessageRole::Assistant)
                .all(|m| !m.streaming)
        );
    }

    #[test]
    fn local_media_import_copies_registers_and_appends_to_timeline() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-import-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        let src_png = tmp.join("sample-frame.png");
        let img = RgbaImage::from_pixel(160, 90, image::Rgba([40, 120, 220, 255]));
        img.save(&src_png).unwrap();

        let mut doc = TimelineDocument::default_demo("Import Test");
        let mut map = MediaMap::demo_populated();
        let initial_v1_len = doc
            .tracks
            .iter()
            .find(|t| t.id == "video-1")
            .unwrap()
            .clips
            .len();

        let info = import_local_media_file(&tmp, &mut doc, &mut map, &src_png)
            .expect("import local PNG succeeds");
        assert_eq!(info.media_kind, "image");
        assert!(tmp.join("media").join("sample-frame.png").is_file());

        let entry = map.assets.get(&info.asset_id).expect("asset registered");
        assert_eq!(entry.width, Some(160));
        assert_eq!(entry.height, Some(90));

        let v1 = doc.tracks.iter().find(|t| t.id == "video-1").unwrap();
        assert_eq!(v1.clips.len(), initial_v1_len + 1);
        assert_eq!(v1.clips.last().unwrap().id, info.clip_id);

        let cat = global_catalog();
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "unexpected diagnostics: {errs:?}");

        // Verify `.viva/media-map.json` was persisted automatically by import_local_media_file
        let reloaded_map = load_media_map(&tmp);
        assert!(
            reloaded_map.assets.contains_key(&info.asset_id),
            "persisted .viva/media-map.json must contain imported asset"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_composer_cjk_mentions_and_slash_completion_utf8_boundaries() {
        use crate::ui::chat::mentions::{
            ComposerTriggerKind, apply_trigger_completion, parse_composer_trigger,
        };

        let text = "请给 @开场";
        let trig = parse_composer_trigger(text, text.len()).expect("detect CJK @ mention");
        assert_eq!(trig.kind, ComposerTriggerKind::Mention);
        assert_eq!(trig.query, "开场");

        let (completed, next_cursor) = apply_trigger_completion(text, &trig, "@clip:shot-a");
        assert_eq!(completed, "请给 @clip:shot-a ");
        assert_eq!(next_cursor, completed.len());
        assert!(completed.is_char_boundary(next_cursor));
    }

    #[test]
    fn media_map_persistence_reload_and_canonical_speech_word_deletion_preserves_av_pair() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-mediamap-speech-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        // Build canonical timeline with paired <video> + <audio> sharing link_group "pair-a1000001"
        // plus a word-anchored caption referencing asset:aroll-01#w:w3
        let mut doc = TimelineDocument {
            id: "speech-test".into(),
            composition_id: "main".into(),
            title: "Speech Edit Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 6.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "captions".into(),
                    name: "Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "cap-w3".into(),
                        label: Some("Caption W3".into()),
                        start: 4.0,
                        duration: 1.5,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: Some("asset:aroll-01#w:w3".into()),
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("收尾词"),
                            )]),
                        },
                    }],
                },
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "vid-1".into(),
                        label: Some("A-Roll Video".into()),
                        start: 0.0,
                        duration: 6.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-a1000001".into()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/aroll-01.mp4".into(),
                            media_start: 0.0,
                            muted: true,
                        },
                    }],
                },
                Track {
                    id: "audio-1".into(),
                    name: "A1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "aud-1".into(),
                        label: Some("A-Roll Mic".into()),
                        start: 0.0,
                        duration: 6.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-a1000001".into()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/aroll-01-mic.wav".into(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        // Persist MediaMap to `.viva/media-map.json` and verify cross-component reload
        let mut map = MediaMap::default();
        map.assets.insert(
            "aroll-01".into(),
            MediaAssetEntry {
                asset_id: "aroll-01".into(),
                display_name: "aroll-01.mp4".into(),
                media_path: "@project/media/aroll-01.mp4".into(),
                duration_sec: 6.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![
                    WordTimestamp {
                        word_id: "w1".into(),
                        text: "开场词".into(),
                        start_sec: 0.2,
                        end_sec: 1.5,
                        confidence: 0.99,
                    },
                    WordTimestamp {
                        word_id: "w2".into(),
                        text: "口误词".into(),
                        start_sec: 1.8,
                        end_sec: 3.4,
                        confidence: 0.95,
                    },
                    WordTimestamp {
                        word_id: "w3".into(),
                        text: "收尾词".into(),
                        start_sec: 4.0,
                        end_sec: 5.5,
                        confidence: 0.99,
                    },
                ],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        map.observations.push(MediaObservation {
            id: "obs_cut_w2".into(),
            asset_id: "aroll-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 1.8,
            end_sec: 3.4,
            text: "口误词".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });

        save_media_map(&tmp, &map).expect("save_media_map succeeds");
        let mut reloaded = load_media_map(&tmp);
        assert_eq!(reloaded.assets["aroll-01"].words.len(), 3);
        assert_eq!(reloaded.observations.len(), 1);

        // Execute canonical word deletion via excise_speech_words (wrapping apply_speech_word_deletions)
        let report = excise_speech_words(&mut doc, &mut reloaded, "aroll-01", &["w2".into()], 0.05)
            .expect("speech edit report returned");
        assert_eq!(report.deleted_word_count, 1);
        assert!(report.removed_duration_sec > 1.5);
        assert_eq!(report.new_link_groups.len(), 2);
        assert!(report.updated_anchors_count >= 1);

        // Verify paired video + audio clips both split into 2 segments sharing fresh `pair-<hex>` IDs
        let v_clips = &doc.tracks.iter().find(|t| t.id == "video-1").unwrap().clips;
        let a_clips = &doc.tracks.iter().find(|t| t.id == "audio-1").unwrap().clips;
        assert_eq!(v_clips.len(), 2);
        assert_eq!(a_clips.len(), 2);
        for idx in 0..2 {
            let vlg = v_clips[idx]
                .link_group
                .as_deref()
                .expect("video link_group");
            let alg = a_clips[idx]
                .link_group
                .as_deref()
                .expect("audio link_group");
            assert!(vlg.starts_with("pair-"), "expected pair-<hex>, got {vlg}");
            assert_ne!(vlg, "pair-a1000001");
            assert_eq!(
                vlg, alg,
                "video and paired audio link_group must stay locked"
            );
        }

        // Verify data-fc-anchor caption moved earlier onto the compacted timeline coordinate of w3
        let cap = &doc
            .tracks
            .iter()
            .find(|t| t.id == "captions")
            .unwrap()
            .clips[0];
        assert_eq!(cap.anchor_start.as_deref(), Some("asset:aroll-01#w:w3"));
        assert!(
            cap.start < 2.2,
            "anchored caption should shift earlier after removing w2, got {}",
            cap.start
        );

        // Persist updated MediaMap and verify w2 was pruned while w1 & w3 stay intact
        save_media_map(&tmp, &reloaded).expect("re-save media map");
        let persisted_after = load_media_map(&tmp);
        let remaining_ids: Vec<&str> = persisted_after.assets["aroll-01"]
            .words
            .iter()
            .map(|w| w.word_id.as_str())
            .collect();
        assert_eq!(remaining_ids, vec!["w1", "w3"]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn persistent_acp_bridge_retains_multiturn_session_and_live_cancels() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-acp-bridge-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        let mock_script = tmp.join("mock_acp_agent.py");
        std::fs::write(
            &mock_script,
            r#"import json, sys, threading

session_id = "sess-viva-persist-42"
turn_counter = 0
memory = []
cancel_flag = threading.Event()
pending = []
cv = threading.Condition()

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def reader():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        if msg.get("method") in ("session/cancel", "notifications/cancelled"):
            cancel_flag.set()
            continue
        with cv:
            pending.append(msg)
            cv.notify_all()
    with cv:
        pending.append(None)
        cv.notify_all()

threading.Thread(target=reader, daemon=True).start()

while True:
    with cv:
        while not pending:
            cv.wait()
        msg = pending.pop(0)
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "mock-persistent", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": session_id}})
    elif method == "session/prompt":
        turn_counter += 1
        cancel_flag.clear()
        prompt = (params.get("prompt") or [{}])[0].get("text", "")
        if "SLOW_CANCEL_TEST" in prompt:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "WORKING"}
                    }
                }
            })
            got = cancel_flag.wait(timeout=5.0)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "cancelled" if got else "end_turn"}
            })
        else:
            if "REMEMBER:" in prompt:
                token = prompt.split("REMEMBER:", 1)[1].strip().split()[0]
                memory.append(token)
            reply = f"TURN={turn_counter};MEM={','.join(memory)}"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": reply}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#,
        )
        .unwrap();

        let agent = AcpAgentDescriptor {
            id: "mock-acp".into(),
            display_name: "Mock Persistent ACP".into(),
            binary_path: PathBuf::from("python3"),
            acp_args: vec![mock_script.to_string_lossy().to_string()],
            env: BTreeMap::new(),
            is_custom: false,
        };

        let bridge = PersistentAcpBridge::new();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            // Turn 1: establishes persistent session and stores context in memory
            let mut turn1 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "REMEMBER:viva_alpha".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle1 = turn1.cancel_handle_rx.await.expect("turn 1 cancel handle");
            assert_eq!(handle1.session_id(), "sess-viva-persist-42");
            let r1 = turn1.result_rx.await.unwrap().expect("turn 1 succeeds");
            assert_eq!(r1.turn_index, 0);
            assert_eq!(r1.session_id, "sess-viva-persist-42");
            assert!(r1.reply_text.contains("TURN=1;MEM=viva_alpha"));
            while turn1.event_rx.try_recv().is_ok() {}

            // Turn 2: reuses the SAME persistent process & sessionId and retains Turn 1 memory
            let turn2 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "REMEMBER:viva_beta".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle2 = turn2.cancel_handle_rx.await.expect("turn 2 cancel handle");
            assert_eq!(handle2.session_id(), r1.session_id);
            let r2 = turn2.result_rx.await.unwrap().expect("turn 2 succeeds");
            assert_eq!(r2.turn_index, 1);
            assert_eq!(r2.session_id, r1.session_id);
            assert!(
                r2.reply_text.contains("TURN=2;MEM=viva_alpha,viva_beta"),
                "expected retained multi-turn context, got: {}",
                r2.reply_text
            );

            // Turn 3: live cancellation via AcpCancelHandle interrupts in-flight generation
            let mut turn3 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "SLOW_CANCEL_TEST".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle3 = turn3.cancel_handle_rx.await.expect("turn 3 cancel handle");
            // Wait until agent signals it started working
            while let Some(ev) = turn3.event_rx.recv().await {
                if matches!(ev, AcpStreamEvent::TextDelta(ref s) if s.contains("WORKING")) {
                    break;
                }
            }
            bridge.cancel_with_handle(handle3);
            let r3 = turn3
                .result_rx
                .await
                .unwrap()
                .expect("cancelled turn completes cleanly");
            assert!(r3.cancelled, "expected cancelled=true, got {r3:?}");
            assert_eq!(r3.stop_reason, "cancelled");
            assert_eq!(r3.session_id, r1.session_id);

            // Reset session spawns a clean turn_index=0 session on next prompt
            let _ = bridge.reset_session().await;
            let turn4 = bridge
                .send_prompt(
                    agent,
                    tmp.clone(),
                    None,
                    "fresh check".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let r4 = turn4
                .result_rx
                .await
                .unwrap()
                .expect("post-reset turn succeeds");
            assert_eq!(r4.turn_index, 0);
            assert!(r4.reply_text.contains("TURN=1;MEM="));
        });

        drop(bridge);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn timeline_has_audible_clips_detects_audio_and_unmuted_video() {
        let mut doc = TimelineDocument::default_demo("Audio Check");
        assert!(timeline_has_audible_clips(&doc));

        for tr in &mut doc.tracks {
            tr.muted = true;
        }
        assert!(!timeline_has_audible_clips(&doc));
    }

    #[test]
    fn speech_analyzer_transcribe_persists_media_map_and_probes_wav_duration() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-asr-ui-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        // Synthesize a 2.0-second 48 kHz WAV with speech-band modulated voice harmonics
        let sample_rate = 48_000_u32;
        let total_frames = (sample_rate as usize) * 2;
        let mut samples = Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            let t = i as f64 / sample_rate as f64;
            let val = if (0.2..1.7).contains(&t) {
                let env = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 4.5 * t).sin().powi(2);
                let tone = 0.25 * (2.0 * std::f64::consts::PI * 210.0 * t).sin()
                    + 0.18 * (2.0 * std::f64::consts::PI * 630.0 * t).sin()
                    + 0.12 * (2.0 * std::f64::consts::PI * 1260.0 * t).sin();
                (tone * env) as f32
            } else {
                0.0
            };
            samples.push([val, val]);
        }
        let src_wav = tmp.join("narration-sample.wav");
        viva_render::write_wav_pcm16_stereo(&src_wav, &samples, sample_rate)
            .expect("write test wav");

        let mut doc = TimelineDocument::default_demo("ASR Test");
        let mut map = MediaMap::default();
        let imported =
            import_local_media_file(&tmp, &mut doc, &mut map, &src_wav).expect("import local wav");
        assert_eq!(imported.media_kind, "audio");
        // Verify AVURLAsset probe recorded real ~2.0s duration instead of hardcoded 6.0s
        let probed_dur = map.assets[&imported.asset_id].duration_sec;
        assert!(
            (probed_dur - 2.0).abs() < 0.25,
            "expected probed WAV duration ~2.0s, got {probed_dur}"
        );

        // Verify real AVAssetReader + Accelerate vDSP 24-bucket waveform extraction on the imported WAV
        let real_peaks = extract_or_fallback_waveform_peaks(
            &map.assets[&imported.asset_id].media_path,
            Some(&tmp),
            24,
        );
        assert_eq!(real_peaks.len(), 24);
        assert!(
            real_peaks.iter().any(|&p| p > 0.25),
            "real WAV waveform should have strong non-silent peak buckets, got {real_peaks:?}"
        );

        // Execute SpeechAnalyzer + SenseVoice transcription into MediaMap & `.viva/media-map.json`
        let (word_count, obs_count) =
            transcribe_asset_audio_to_media_map(&tmp, &mut map, &imported.asset_id)
                .expect("transcribe_asset_audio_to_media_map succeeds");
        assert!(word_count > 0, "expected recognized words from WAV");
        assert!(obs_count > 0, "expected speech.transcript observation");

        // Reload `.viva/media-map.json` from disk and verify words + observations persisted
        let reloaded = load_media_map(&tmp);
        assert_eq!(reloaded.assets[&imported.asset_id].words.len(), word_count);
        assert!(
            reloaded
                .observations
                .iter()
                .any(|o| o.asset_id == imported.asset_id && o.analysis_key == "speech.transcript")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue24_multi_step_undo_redo_branch_truncation_and_param_coalescing() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-issue24-undo-{nanos}"));
        let ws = ProjectWorkspace::init_or_open(&tmp, "Undo/Redo Test").expect("init workspace");
        let mut doc = ws.load_active_timeline().expect("load initial doc");
        let mut cursor = ws.list_revisions().unwrap().len().checked_sub(1);
        let mut last_param_edit: Option<(String, String, Instant)> = None;
        let base_t = Instant::now();

        let initial_title = doc.title.clone();
        assert_eq!(cursor, Some(0));

        // 3 distinct edits
        for i in 1..=3 {
            doc.title = format!("Edit {i}");
            commit_workspace_revision(
                &ws,
                &doc,
                &format!("Edit step {i}"),
                &mut cursor,
                &mut last_param_edit,
                None,
                base_t + Duration::from_secs(i),
            )
            .expect("commit edit");
        }
        assert_eq!(ws.list_revisions().unwrap().len(), 4);
        assert_eq!(cursor, Some(3));

        // 3 consecutive Undos walk step-by-step all the way back to index 0
        let (r2, _, idx2, _) = undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
            .unwrap()
            .expect("undo 1");
        assert_eq!(r2.title, "Edit 2");
        assert_eq!(idx2, 2);

        let (r1, _, idx1, _) = undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
            .unwrap()
            .expect("undo 2");
        assert_eq!(r1.title, "Edit 1");
        assert_eq!(idx1, 1);

        let (r0, _, idx0, _) = undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
            .unwrap()
            .expect("undo 3");
        assert_eq!(r0.title, initial_title);
        assert_eq!(idx0, 0);

        // Further undo at index 0 is a clean no-op
        assert!(
            undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .is_none()
        );
        assert_eq!(cursor, Some(0));

        // 2 consecutive Redos restore Edit 1 -> Edit 2
        let (redo1, _, ridx1, _) = redo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
            .unwrap()
            .expect("redo 1");
        assert_eq!(redo1.title, "Edit 1");
        assert_eq!(ridx1, 1);

        let (mut doc_at_2, _, ridx2, _) =
            redo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .expect("redo 2");
        assert_eq!(doc_at_2.title, "Edit 2");
        assert_eq!(ridx2, 2);

        // New edit after Undo/Redo at index 2 truncates the abandoned Edit 3 branch!
        doc_at_2.title = "Branch Edit 2B".into();
        commit_workspace_revision(
            &ws,
            &doc_at_2,
            "Branch off index 2",
            &mut cursor,
            &mut last_param_edit,
            None,
            base_t + Duration::from_secs(10),
        )
        .expect("branch commit");
        let after_branch = ws.list_revisions().unwrap();
        assert_eq!(
            after_branch.len(),
            4,
            "abandoned Edit 3 must be truncated and replaced by Branch Edit 2B"
        );
        assert_eq!(cursor, Some(3));
        assert!(
            redo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .is_none(),
            "no redo entries should remain past newly branched head"
        );

        // Parameter coalescing: 5 rapid edits on same (clip, param) within 350ms produce ONLY 1 snapshot
        let revs_before_drag = ws.list_revisions().unwrap().len();
        let drag_t0 = base_t + Duration::from_secs(20);
        for step in 0..5 {
            doc_at_2.title = format!("Slider drag step {step}");
            commit_workspace_revision(
                &ws,
                &doc_at_2,
                &format!("Adjust exposure {step}"),
                &mut cursor,
                &mut last_param_edit,
                Some(("shot-a", "exposure")),
                drag_t0 + Duration::from_millis(step * 60),
            )
            .expect("coalesced param commit");
        }
        assert_eq!(
            ws.list_revisions().unwrap().len(),
            revs_before_drag + 1,
            "rapid slider updates within 350ms must coalesce into a single undo step"
        );

        // Waiting > 350ms creates a fresh distinct undo snapshot
        doc_at_2.title = "Slider post-pause".into();
        commit_workspace_revision(
            &ws,
            &doc_at_2,
            "Adjust exposure after pause",
            &mut cursor,
            &mut last_param_edit,
            Some(("shot-a", "exposure")),
            drag_t0 + Duration::from_millis(4 * 60 + PARAM_COALESCE_WINDOW_MS + 50),
        )
        .expect("post-debounce param commit");
        assert_eq!(ws.list_revisions().unwrap().len(), revs_before_drag + 2);

        // Switching to a different parameter within 350ms also creates a fresh snapshot
        doc_at_2.title = "Contrast edit".into();
        commit_workspace_revision(
            &ws,
            &doc_at_2,
            "Adjust contrast",
            &mut cursor,
            &mut last_param_edit,
            Some(("shot-a", "contrast")),
            drag_t0 + Duration::from_millis(4 * 60 + PARAM_COALESCE_WINDOW_MS + 80),
        )
        .expect("different param commit");
        assert_eq!(ws.list_revisions().unwrap().len(), revs_before_drag + 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue25_absolute_timeline_coordinates_and_non_overlapping_trim_clamp() {
        let pps = 56.0_f32;
        // Short 0.2s clip at t=0 has visual min-width 12px (0.2*56=11.2 -> 12.0),
        // yet the next clip at t=0.5s MUST still sit at exact 0.5 * pps = 28.0px!
        let short_left = clip_timeline_left_px(0.0, pps);
        let short_w = clip_timeline_width_px(0.2, pps);
        let next_left = clip_timeline_left_px(0.5, pps);
        assert!((short_left - 0.0).abs() < 1e-5);
        assert!((short_w - MIN_CLIP_WIDTH_PX).abs() < 1e-5);
        assert!(
            (next_left - 0.5 * pps).abs() < 1e-5,
            "subsequent clip at t=0.5s must stay pixel-exact at 0.5 * pps (28.0), got {next_left}"
        );

        // Even a 0.05s ultra-short clip at t=0.0 does NOT drift a clip at t=0.1s away from 0.1 * pps
        let ultra_short_w = clip_timeline_width_px(0.05, pps);
        assert_eq!(ultra_short_w, MIN_CLIP_WIDTH_PX);
        assert!((clip_timeline_left_px(0.1, pps) - 5.6).abs() < 1e-4);

        // Non-overlapping trim collision clamping prevents FC1108 on non-magnet tracks
        let mut doc = TimelineDocument::default_demo("Clamp Test");
        let track_idx = doc
            .tracks
            .iter()
            .position(|t| t.id == "titles")
            .expect("non-magnet titles track");
        doc.tracks[track_idx].clips = vec![
            Clip {
                id: "t-left".into(),
                label: Some("Left".into()),
                start: 0.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/a.png".into(),
                },
            },
            Clip {
                id: "t-mid".into(),
                label: Some("Mid".into()),
                start: 3.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/b.png".into(),
                },
            },
            Clip {
                id: "t-right".into(),
                label: Some("Right".into()),
                start: 6.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/c.png".into(),
                },
            },
        ];

        let (min_s, max_e) =
            compute_neighbor_clamp_bounds(&doc.tracks[track_idx].clips, "t-mid", 3.0, 5.0);
        assert!((min_s - 2.0).abs() < 1e-6);
        assert_eq!(max_e, Some(6.0));

        // Extending right edge by +5.0s clamps cleanly at neighbor's start (6.0s -> dur 3.0s)
        let (ns_r, nd_r, _) =
            compute_clamped_trimmed_clip_bounds(TrimEdge::Right, 3.0, 2.0, 5.0, min_s, max_e);
        assert!((ns_r - 3.0).abs() < 1e-6);
        assert!((nd_r - 3.0).abs() < 1e-6);

        // Extending left edge by -5.0s clamps cleanly at previous neighbor's end (2.0s -> dur 3.0s)
        let (ns_l, nd_l, media_delta) =
            compute_clamped_trimmed_clip_bounds(TrimEdge::Left, 3.0, 2.0, -5.0, min_s, max_e);
        assert!((ns_l - 2.0).abs() < 1e-6);
        assert!((nd_l - 3.0).abs() < 1e-6);
        assert!((media_delta - (-1.0)).abs() < 1e-6);

        doc.tracks[track_idx].clips[1].start = ns_l;
        doc.tracks[track_idx].clips[1].duration = nd_l;
        let cat = global_catalog();
        let fc1108_count = doc
            .validate(|id| cat.contains(id))
            .iter()
            .filter(|d| d.code == "FC1108")
            .count();
        assert_eq!(fc1108_count, 0, "clamped trim must never trigger FC1108");
    }

    #[test]
    fn issue25_sliders_effect_search_coreai_grouping_menus_and_viva_cli_probe() {
        // Draggable slider mapping for Float and Int parameters
        let f_mid = slider_x_to_param_value(240.0, 100.0, 280.0, -1.0, 1.0, false);
        assert!((f_mid.as_f64().unwrap() - 0.0).abs() < 1e-3);
        let f_lo = slider_x_to_param_value(50.0, 100.0, 280.0, -1.0, 1.0, false);
        assert_eq!(f_lo.as_f64(), Some(-1.0));
        let f_hi = slider_x_to_param_value(999.0, 100.0, 280.0, -1.0, 1.0, false);
        assert_eq!(f_hi.as_f64(), Some(1.0));
        let i_val = slider_x_to_param_value(240.0, 100.0, 280.0, 0.0, 10.0, true);
        assert_eq!(i_val.as_i64(), Some(5));

        // Effect search filter narrows 328 catalog accurately
        let cat = global_catalog();
        let blur_hits: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_search(m, EffectFilter::All, "gaussian"))
            .collect();
        assert!(!blur_hits.is_empty());
        assert!(blur_hits.len() < 20);

        // CoreAI grouping collapses legacy ONNX/MLX aliases cleanly when show_legacy_aliases=false
        let models = global_model_catalog().all();
        let collapsed = group_coreai_models_by_capability(models, CoreAiGroupFilter::All, false);
        let expanded = group_coreai_models_by_capability(models, CoreAiGroupFilter::All, true);
        let collapsed_total: usize = collapsed.iter().map(|g| g.models.len()).sum();
        let expanded_total: usize = expanded.iter().map(|g| g.models.len()).sum();
        assert_eq!(expanded_total, 46);
        assert!(
            collapsed_total < expanded_total,
            "alias collapse should reduce duplicate legacy entries ({collapsed_total} < {expanded_total})"
        );

        // Native macOS application menus contain all 6 standard top-level menus (en or zh-CN).
        let menus = build_macos_menus();
        let names: Vec<&str> = menus.iter().map(|m| m.name.as_ref()).collect();
        assert_eq!(names.len(), 6);
        assert_eq!(names[0], "Viva");
        assert!(
            matches!(names[1], "File" | "文件")
                && matches!(names[2], "Edit" | "编辑")
                && matches!(names[3], "Timeline" | "时间线")
                && matches!(names[4], "View" | "视图")
                && matches!(names[5], "Window" | "窗口"),
            "unexpected localized menu names: {names:?}"
        );
        let keybindings = build_macos_keybindings();
        assert!(!keybindings.is_empty());
        for combo in ["cmd-h", "cmd-alt-h", "ctrl-cmd-f", "cmd-,"] {
            let parsed = gpui::Keystroke::parse(combo).expect("valid macOS keystroke");
            assert!(
                keybindings
                    .iter()
                    .any(|b| b.match_keystrokes(std::slice::from_ref(&parsed)).is_some()),
                "missing macOS keybinding '{combo}'"
            );
        }
        // `cmd-,` must bind to OpenSettings (standard macOS Settings shortcut), not OpenAgentManager.
        let cmd_comma = gpui::Keystroke::parse("cmd-,").expect("valid cmd-, keystroke");
        let comma_binding = keybindings
            .iter()
            .find(|b| {
                b.match_keystrokes(std::slice::from_ref(&cmd_comma))
                    .is_some()
            })
            .expect("cmd-, keybinding present");
        assert!(
            comma_binding.action().partial_eq(&OpenSettings),
            "cmd-, must open native Settings modal"
        );
        // Appearance submenu items reflect the active appearance override checkmarks cleanly.
        let light_menus = crate::build_macos_menus_with_appearance(Some(ThemeMode::Light));
        let light_checked: Vec<bool> = match &light_menus[0].items[3] {
            gpui::MenuItem::Submenu(sub) => sub
                .items
                .iter()
                .filter_map(|item| match item {
                    gpui::MenuItem::Action { checked, .. } => Some(*checked),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        assert_eq!(light_checked, vec![false, false, true]);
        let sys_menus = crate::build_macos_menus_with_appearance(None);
        let sys_checked: Vec<bool> = match &sys_menus[0].items[3] {
            gpui::MenuItem::Submenu(sub) => sub
                .items
                .iter()
                .filter_map(|item| match item {
                    gpui::MenuItem::Action { checked, .. } => Some(*checked),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        assert_eq!(sys_checked, vec![true, false, false]);
        // Native clipboard actions must live in Edit menu OsAction items, not global keybindings
        // that would shadow Input/Textarea shortcuts.
        for combo in ["cmd-x", "cmd-c", "cmd-v", "cmd-a"] {
            let parsed = gpui::Keystroke::parse(combo).expect("valid keystroke");
            assert!(
                !keybindings
                    .iter()
                    .any(|b| b.match_keystrokes(std::slice::from_ref(&parsed)).is_some()),
                "clipboard keybinding '{combo}' must not be globally bound in build_macos_keybindings"
            );
        }
        let edit_os_actions: Vec<gpui::OsAction> = menus[2]
            .items
            .iter()
            .filter_map(|item| match item {
                gpui::MenuItem::Action {
                    os_action: Some(os_act),
                    ..
                } => Some(*os_act),
                _ => None,
            })
            .collect();
        for required in [
            gpui::OsAction::Undo,
            gpui::OsAction::Redo,
            gpui::OsAction::Cut,
            gpui::OsAction::Copy,
            gpui::OsAction::Paste,
            gpui::OsAction::SelectAll,
        ] {
            assert!(
                edit_os_actions.contains(&required),
                "Edit menu missing native OsAction"
            );
        }

        // `resolve_viva_cli_binary_with_env` probes sibling -> target -> PATH cleanly
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-cli-probe-{nanos}"));
        let bin_dir = tmp.join("custom-path-bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let fake_viva = bin_dir.join("viva");
        std::fs::write(&fake_viva, b"#!/bin/sh\n").unwrap();

        let found_in_path = resolve_viva_cli_binary_with_env(
            Some(&tmp.join("elsewhere/viva-app")),
            Some(&tmp),
            Some(bin_dir.as_os_str()),
            None,
        );
        assert_eq!(found_in_path.as_deref(), Some(fake_viva.as_path()));

        let missing = resolve_viva_cli_binary_with_env(
            Some(&tmp.join("elsewhere/viva-app")),
            Some(&tmp),
            Some(std::ffi::OsStr::new("/nonexistent-viva-dir")),
            None,
        );
        assert!(missing.is_none());

        // Waveform fallback returns 24 normalized peaks in (0, 1]
        let peaks =
            extract_or_fallback_waveform_peaks("@project/media/missing.wav", Some(&tmp), 24);
        assert_eq!(peaks.len(), 24);
        assert!(peaks.iter().all(|&p| (0.05..=1.0).contains(&p)));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue26_windowed_audio_preview_slice_and_frame_aligned_tick_interval() {
        // Frame-aligned nyquist-oversampled tick interval for 24/30/60fps
        let tick24 = frame_aligned_tick_interval(24);
        let tick30 = frame_aligned_tick_interval(30);
        let tick60 = frame_aligned_tick_interval(60);
        assert!((tick24.as_secs_f64() - 1.0 / 48.0).abs() < 1e-4);
        assert!((tick30.as_secs_f64() - 1.0 / 60.0).abs() < 1e-4);
        assert!((tick60.as_secs_f64() - 1.0 / 120.0).abs() < 1e-4);

        // Build a 10-minute (600s) multi-track timeline and slice a <= 15s audio preview window at t=120s
        let long_doc = TimelineDocument {
            id: "long-project".into(),
            composition_id: "main".into(),
            title: "10-Min Feature".into(),
            format_version: 2,
            fps: 60,
            width: 1920,
            height: 1080,
            duration: 600.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        // Outside window [0..60]
                        Clip {
                            id: "early-clip".into(),
                            label: None,
                            start: 0.0,
                            duration: 60.0,
                            playback_rate: Some(1.0),
                            volume: Some(1.0),
                            fade_in: None,
                            fade_out: None,
                            disabled: false,
                            link_group: None,
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: None,
                            effects: vec![],
                            style: None,
                            kind: ClipKind::Video {
                                src: "@project/media/early.mp4".into(),
                                media_start: 0.0,
                                muted: false,
                            },
                        },
                        // Straddles window [100..200] at 1.5x speed -> at t=120s, media_start advances by 20*1.5=30s
                        Clip {
                            id: "main-long".into(),
                            label: None,
                            start: 100.0,
                            duration: 100.0,
                            playback_rate: Some(1.5),
                            volume: Some(0.9),
                            fade_in: Some(2.0),
                            fade_out: Some(3.0),
                            disabled: false,
                            link_group: None,
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: None,
                            effects: vec![],
                            style: None,
                            kind: ClipKind::Video {
                                src: "@project/media/long.mp4".into(),
                                media_start: 5.0,
                                muted: false,
                            },
                        },
                    ],
                },
                Track {
                    id: "bgm-1".into(),
                    name: "BGM".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![viva_timeline::VoiceDuckSpan {
                        start: 118.0,
                        end: 126.0,
                        gain: 0.3,
                    }],
                    clips: vec![Clip {
                        id: "bgm-mid".into(),
                        label: None,
                        start: 125.0,
                        duration: 5.0,
                        playback_rate: Some(1.0),
                        volume: Some(0.8),
                        fade_in: Some(0.5),
                        fade_out: Some(0.5),
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/bgm.wav".into(),
                            media_start: 2.0,
                        },
                    }],
                },
                Track {
                    id: "muted-sfx".into(),
                    name: "Muted SFX".into(),
                    hidden: false,
                    muted: true,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "sfx-1".into(),
                        label: None,
                        start: 121.0,
                        duration: 3.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/sfx.wav".into(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        let win = build_audio_preview_window_doc(&long_doc, 120.0, AUDIO_PREVIEW_WINDOW_SEC);
        assert!(
            (win.duration - 15.0).abs() < 1e-6,
            "window duration should be 15.0s, got {}",
            win.duration
        );
        // Muted track excluded; early clip excluded
        assert_eq!(win.tracks.len(), 2);

        let v1 = win.tracks.iter().find(|t| t.id == "video-1").unwrap();
        assert_eq!(v1.clips.len(), 1);
        let c_long = &v1.clips[0];
        assert_eq!(c_long.id, "main-long");
        assert!((c_long.start - 0.0).abs() < 1e-6);
        assert!((c_long.duration - 15.0).abs() < 1e-6);
        assert_eq!(
            c_long.fade_in, None,
            "fade_in already finished before window"
        );
        assert_eq!(c_long.fade_out, None, "fade_out occurs after window");
        match &c_long.kind {
            ClipKind::Video { media_start, .. } => {
                // orig media_start 5.0 + 20.0s head trim * 1.5 rate = 35.0
                assert!((*media_start - 35.0).abs() < 1e-6, "got {media_start}");
            }
            other => panic!("expected Video clip, got {other:?}"),
        }

        let bgm = win.tracks.iter().find(|t| t.id == "bgm-1").unwrap();
        assert_eq!(bgm.clips.len(), 1);
        assert!((bgm.clips[0].start - 5.0).abs() < 1e-6);
        assert!((bgm.clips[0].duration - 5.0).abs() < 1e-6);
        assert_eq!(bgm.duck_spans.len(), 1);
        assert!((bgm.duck_spans[0].start - 0.0).abs() < 1e-6);
        assert!((bgm.duck_spans[0].end - 6.0).abs() < 1e-6);

        // Near end of timeline (592s..600s), window clamps cleanly to remaining 8.0s
        let tail_win = build_audio_preview_window_doc(&long_doc, 592.0, AUDIO_PREVIEW_WINDOW_SEC);
        assert!((tail_win.duration - 8.0).abs() < 1e-6);
    }

    #[test]
    fn issue48_split_and_audio_preview_window_conserve_speed_curve_and_volume_envelope() {
        let orig_curve = SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 0.5,
                    ease: "ease-in-out".into(),
                },
                SpeedKey {
                    t: 3.0,
                    rate: 2.0,
                    ease: "linear".into(),
                },
                SpeedKey {
                    t: 6.0,
                    rate: 1.0,
                    ease: "linear".into(),
                },
            ],
        };
        let orig_env = VolumeEnvelope {
            version: 1,
            points: vec![
                VolumePoint { t: 0.0, gain: 0.2 },
                VolumePoint { t: 3.0, gain: 1.0 },
                VolumePoint { t: 6.0, gain: 0.4 },
            ],
        };
        let rev_curve = SpeedCurve {
            version: 1,
            reverse: true,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 1.0,
                    ease: "linear".into(),
                },
                SpeedKey {
                    t: 6.0,
                    rate: 2.0,
                    ease: "linear".into(),
                },
            ],
        };

        let mut doc = TimelineDocument {
            id: "curve-split-doc".into(),
            composition_id: "main".into(),
            title: "Curve Split Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 20.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "v1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "curved-fwd".into(),
                        label: None,
                        start: 2.0,
                        duration: 6.0,
                        playback_rate: None,
                        volume: Some(1.0),
                        fade_in: Some(0.5),
                        fade_out: Some(0.5),
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: Some(orig_curve.clone()),
                        volume_envelope: Some(orig_env.clone()),
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/ramp.mp4".into(),
                            media_start: 1.5,
                            muted: false,
                        },
                    }],
                },
                Track {
                    id: "a1".into(),
                    name: "A1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "curved-rev".into(),
                        label: None,
                        start: 2.0,
                        duration: 6.0,
                        playback_rate: None,
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: Some(rev_curve.clone()),
                        volume_envelope: Some(orig_env.clone()),
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/rev.wav".into(),
                            media_start: 0.5,
                        },
                    }],
                },
            ],
        };

        // 1. Test `split_clip_in_doc` (backing `split_selected_at_playhead`) on non-linear forward curve
        let split_t = 4.0; // local_offset = 2.0s -> left_dur = 2.0s, right_dur = 4.0s
        let orig_total_consumed = orig_curve.consumed_source_duration(6.0);
        let expected_left_consumed = orig_curve.consumed_source_duration(2.0);
        assert!(
            (expected_left_consumed - 2.0).abs() > 0.05,
            "test curve should be genuinely non-linear over [0..2s]"
        );

        let outcome = split_clip_in_doc(&mut doc, "curved-fwd", split_t);
        assert!(matches!(outcome, SplitClipOutcome::Split { .. }));

        let v1_clips = &doc.tracks[0].clips;
        assert_eq!(v1_clips.len(), 2);
        let left = &v1_clips[0];
        let right = &v1_clips[1];
        assert!((left.duration - 2.0).abs() < 1e-6);
        assert!((right.start - 4.0).abs() < 1e-6);
        assert!((right.duration - 4.0).abs() < 1e-6);
        match (&left.kind, &right.kind) {
            (
                ClipKind::Video {
                    media_start: lms, ..
                },
                ClipKind::Video {
                    media_start: rms, ..
                },
            ) => {
                assert!((*lms - 1.5).abs() < 1e-6);
                assert!(
                    (*rms - (1.5 + expected_left_consumed)).abs() < 1e-6,
                    "right media_start must advance by speed-curve integral: expected {}, got {}",
                    1.5 + expected_left_consumed,
                    rms
                );
            }
            other => panic!("unexpected clip kinds: {other:?}"),
        }

        let left_curve = left.speed_curve.as_ref().expect("left speed_curve");
        let right_curve = right.speed_curve.as_ref().expect("right speed_curve");
        let sum_consumed =
            left_curve.consumed_source_duration(2.0) + right_curve.consumed_source_duration(4.0);
        assert!(
            (sum_consumed - orig_total_consumed).abs() < 1e-5,
            "split curves must conserve total consumed source duration ({sum_consumed} vs {orig_total_consumed})"
        );

        let left_env = left.volume_envelope.as_ref().expect("left volume_envelope");
        let right_env = right
            .volume_envelope
            .as_ref()
            .expect("right volume_envelope");
        assert!((left_env.gain_at(0.0) - orig_env.gain_at(0.0)).abs() < 1e-5);
        assert!((left_env.gain_at(2.0) - orig_env.gain_at(2.0)).abs() < 1e-5);
        assert!((right_env.gain_at(0.0) - orig_env.gain_at(2.0)).abs() < 1e-5);
        assert!((right_env.gain_at(1.0) - orig_env.gain_at(3.0)).abs() < 1e-5);
        assert!((right_env.gain_at(4.0) - orig_env.gain_at(6.0)).abs() < 1e-5);

        // 2. Test `split_clip_in_doc` on `reverse: true` speed curve
        let rev_total = rev_curve.consumed_source_duration(6.0);
        let rev_left_consumed = rev_curve.consumed_source_duration(2.0);
        let rev_outcome = split_clip_in_doc(&mut doc, "curved-rev", split_t);
        assert!(matches!(rev_outcome, SplitClipOutcome::Split { .. }));
        let rev_left = &doc.tracks[1].clips[0];
        let rev_right = &doc.tracks[1].clips[1];
        match (&rev_left.kind, &rev_right.kind) {
            (
                ClipKind::Audio {
                    media_start: lms, ..
                },
                ClipKind::Audio {
                    media_start: rms, ..
                },
            ) => {
                // Reverse plays from source tail -> head, so left half starts at tail offset
                assert!(
                    (*lms - (0.5 + (rev_total - rev_left_consumed))).abs() < 1e-5,
                    "reverse left media_start mismatch: {lms}"
                );
                assert!(
                    (*rms - 0.5).abs() < 1e-5,
                    "reverse right media_start should start at orig 0.5, got {rms}"
                );
            }
            other => panic!("unexpected reverse clip kinds: {other:?}"),
        }

        // 3. Test `build_audio_preview_window_doc` with non-linear forward + reverse speed curves & volume envelope
        let preview_source_doc = TimelineDocument {
            id: "preview-curve-doc".into(),
            composition_id: "main".into(),
            title: "Preview Curve Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 30.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "fwd-track".into(),
                    name: "Forward".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "win-fwd".into(),
                        label: None,
                        start: 10.0,
                        duration: 6.0,
                        playback_rate: None,
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: Some(orig_curve.clone()),
                        volume_envelope: Some(orig_env.clone()),
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/fwd.wav".into(),
                            media_start: 3.0,
                        },
                    }],
                },
                Track {
                    id: "rev-track".into(),
                    name: "Reverse".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "win-rev".into(),
                        label: None,
                        start: 10.0,
                        duration: 6.0,
                        playback_rate: None,
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: Some(rev_curve.clone()),
                        volume_envelope: Some(orig_env.clone()),
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/rev.wav".into(),
                            media_start: 1.0,
                        },
                    }],
                },
            ],
        };

        // Slice window [11.5..14.5] -> head_trim = 1.5s, new_dur = 3.0s (sub-span [1.5..4.5])
        let win = build_audio_preview_window_doc(&preview_source_doc, 11.5, 3.0);
        assert!((win.duration - 3.0).abs() < 1e-6);

        let wf_clip = &win.tracks[0].clips[0];
        let expected_head_adv = orig_curve.consumed_source_duration(1.5);
        let expected_subspan_consumed =
            orig_curve.consumed_source_duration(4.5) - expected_head_adv;
        match &wf_clip.kind {
            ClipKind::Audio { media_start, .. } => {
                assert!(
                    (*media_start - (3.0 + expected_head_adv)).abs() < 1e-5,
                    "windowed forward media_start mismatch: got {media_start}"
                );
            }
            other => panic!("unexpected kind: {other:?}"),
        }
        let wf_curve = wf_clip.speed_curve.as_ref().expect("windowed speed_curve");
        assert!(
            (wf_curve.consumed_source_duration(3.0) - expected_subspan_consumed).abs() < 1e-5,
            "windowed forward curve integral mismatch"
        );
        let wf_env = wf_clip
            .volume_envelope
            .as_ref()
            .expect("windowed volume_envelope");
        assert!((wf_env.gain_at(0.0) - orig_env.gain_at(1.5)).abs() < 1e-5);
        assert!((wf_env.gain_at(1.5) - orig_env.gain_at(3.0)).abs() < 1e-5);
        assert!((wf_env.gain_at(3.0) - orig_env.gain_at(4.5)).abs() < 1e-5);

        let wr_clip = &win.tracks[1].clips[0];
        let expected_rev_adv =
            rev_curve.consumed_source_duration(6.0) - rev_curve.consumed_source_duration(4.5);
        match &wr_clip.kind {
            ClipKind::Audio { media_start, .. } => {
                assert!(
                    (*media_start - (1.0 + expected_rev_adv)).abs() < 1e-5,
                    "windowed reverse media_start mismatch: expected {}, got {}",
                    1.0 + expected_rev_adv,
                    media_start
                );
            }
            other => panic!("unexpected kind: {other:?}"),
        }
    }

    #[test]
    fn issue48_undo_redo_restores_media_map_after_transcript_excision_and_cleans_truncated_snaps() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-issue48-mm-undo-{nanos}"));
        let ws = ProjectWorkspace::init_or_open(&tmp, "MediaMap Undo Test").expect("init ws");

        let mut doc = TimelineDocument {
            id: "mm-undo-doc".into(),
            composition_id: "main".into(),
            title: "MediaMap Undo Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 8.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "video-1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "vid-aroll".into(),
                    label: Some("A-Roll".into()),
                    start: 0.0,
                    duration: 8.0,
                    playback_rate: Some(1.0),
                    volume: Some(1.0),
                    fade_in: None,
                    fade_out: None,
                    disabled: false,
                    link_group: None,
                    anchor_start: None,
                    anchor_end: None,
                    speed_curve: None,
                    volume_envelope: None,
                    effects: vec![],
                    style: None,
                    kind: ClipKind::Video {
                        src: "@project/media/aroll-undo.mp4".into(),
                        media_start: 0.0,
                        muted: false,
                    },
                }],
            }],
        };

        let mut map = MediaMap::default();
        map.assets.insert(
            "aroll-undo".into(),
            MediaAssetEntry {
                asset_id: "aroll-undo".into(),
                display_name: "aroll-undo.mp4".into(),
                media_path: "@project/media/aroll-undo.mp4".into(),
                duration_sec: 8.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![
                    WordTimestamp {
                        word_id: "w1".into(),
                        text: "第一句".into(),
                        start_sec: 0.2,
                        end_sec: 1.4,
                        confidence: 0.99,
                    },
                    WordTimestamp {
                        word_id: "w2".into(),
                        text: "口误段".into(),
                        start_sec: 1.8,
                        end_sec: 3.6,
                        confidence: 0.96,
                    },
                    WordTimestamp {
                        word_id: "w3".into(),
                        text: "第二句".into(),
                        start_sec: 4.0,
                        end_sec: 5.5,
                        confidence: 0.98,
                    },
                    WordTimestamp {
                        word_id: "w4".into(),
                        text: "结尾词".into(),
                        start_sec: 6.0,
                        end_sec: 7.4,
                        confidence: 0.99,
                    },
                ],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        map.observations.push(MediaObservation {
            id: "obs-1".into(),
            asset_id: "aroll-undo".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 1.8,
            end_sec: 3.6,
            text: "口误段".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });
        map.observations.push(MediaObservation {
            id: "obs-2".into(),
            asset_id: "aroll-undo".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 4.0,
            end_sec: 5.5,
            text: "第二句".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });

        // Validate doc in workspace before saving baseline
        let cat = global_catalog();
        let ws_errs: Vec<_> = doc
            .validate_in_workspace(&ws.root, |id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(
            ws_errs.is_empty(),
            "workspace validation errors: {ws_errs:?}"
        );

        save_media_map(&tmp, &map).expect("save baseline media map");
        let mut cursor = ws.list_revisions().unwrap().len().checked_sub(1);
        let mut last_param_edit: Option<(String, String, Instant)> = None;
        let t0 = Instant::now();

        // Commit baseline state (4 words, 2 observations)
        let rev_base = commit_workspace_revision(
            &ws,
            &doc,
            "Baseline with transcript",
            &mut cursor,
            &mut last_param_edit,
            None,
            t0,
        )
        .expect("commit baseline");
        assert!(
            revision_media_map_snapshot_path(&tmp, &rev_base.revision_id).is_file(),
            "companion MediaMap snapshot must be written for baseline revision"
        );

        // Edit 1: Excise sentence obs-1 ("口误段" -> deletes w2 + obs-1)
        let exc1 = excise_transcript_observation(&mut doc, &mut map, "obs-1")
            .expect("excise obs-1 succeeds");
        assert!(exc1.changed);
        save_media_map(&tmp, &map).expect("save post-excision-1 media map");
        let rev_exc1 = commit_workspace_revision(
            &ws,
            &doc,
            "Excise obs-1",
            &mut cursor,
            &mut last_param_edit,
            None,
            t0 + Duration::from_secs(1),
        )
        .expect("commit exc1");
        assert_eq!(load_media_map(&tmp).assets["aroll-undo"].words.len(), 3);
        assert_eq!(load_media_map(&tmp).observations.len(), 1);

        // Edit 2: Excise word w3 -> leaves 2 words
        let exc2 = excise_speech_words(&mut doc, &mut map, "aroll-undo", &["w3".into()], 0.04)
            .expect("excise w3 succeeds");
        assert!(!exc2.affected_clip_ids.is_empty());
        save_media_map(&tmp, &map).expect("save post-excision-2 media map");
        let rev_exc2 = commit_workspace_revision(
            &ws,
            &doc,
            "Excise w3",
            &mut cursor,
            &mut last_param_edit,
            None,
            t0 + Duration::from_secs(2),
        )
        .expect("commit exc2");
        assert_eq!(load_media_map(&tmp).assets["aroll-undo"].words.len(), 2);
        let rev_exc2_snap = revision_media_map_snapshot_path(&tmp, &rev_exc2.revision_id);
        assert!(rev_exc2_snap.is_file());

        // Undo #1 -> restores Edit 1 (3 words, 1 observation)
        let (_, undone_to_1, _, _) =
            undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .expect("undo #1");
        assert_eq!(undone_to_1.revision_id, rev_exc1.revision_id);
        let after_undo1 = load_media_map(&tmp);
        assert_eq!(after_undo1.assets["aroll-undo"].words.len(), 3);
        assert_eq!(after_undo1.observations.len(), 1);

        // Undo #2 -> restores Baseline (4 words, 2 observations, including excised obs-1 & w2!)
        let (restored_base_doc, undone_to_base, _, _) =
            undo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .expect("undo #2");
        assert_eq!(undone_to_base.revision_id, rev_base.revision_id);
        assert_eq!(restored_base_doc.tracks[0].clips.len(), 1);
        let after_undo2 = load_media_map(&tmp);
        assert_eq!(after_undo2.assets["aroll-undo"].words.len(), 4);
        assert!(
            after_undo2.assets["aroll-undo"]
                .words
                .iter()
                .any(|w| w.word_id == "w2"),
            "excised word w2 must be restored on Undo"
        );
        assert_eq!(after_undo2.observations.len(), 2);
        assert!(after_undo2.observations.iter().any(|o| o.id == "obs-1"));

        // Redo #1 -> re-applies Edit 1 (3 words, 1 observation)
        let (mut doc_at_exc1, redone_1, _, _) =
            redo_workspace_revision(&ws, &mut cursor, &mut last_param_edit)
                .unwrap()
                .expect("redo #1");
        assert_eq!(redone_1.revision_id, rev_exc1.revision_id);
        let after_redo1 = load_media_map(&tmp);
        assert_eq!(after_redo1.assets["aroll-undo"].words.len(), 3);
        assert_eq!(after_redo1.observations.len(), 1);

        // New edit from Edit 1 truncates abandoned Edit 2 AND deletes rev_exc2's companion MediaMap snapshot!
        doc_at_exc1.title = "Branched Timeline".into();
        commit_workspace_revision(
            &ws,
            &doc_at_exc1,
            "Branch from exc1",
            &mut cursor,
            &mut last_param_edit,
            None,
            t0 + Duration::from_secs(5),
        )
        .expect("branch commit");
        assert!(
            !rev_exc2_snap.exists(),
            "abandoned revision's companion MediaMap snapshot must be removed on truncation"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue48_waveform_subspan_move_clip_clamp_markers_search_ime_and_primary_10_coreai() {
        // 1. Sub-range waveform slicing: [0..1s] loud (0.95) vs [2..3s] quiet (0.10) across 128 buckets / 4.0s
        let mut peaks_128 = vec![0.50_f32; WAVEFORM_CACHE_BUCKETS];
        for p in &mut peaks_128[0..32] {
            *p = 0.95; // [0.0..1.0s] loud
        }
        for p in &mut peaks_128[64..96] {
            *p = 0.10; // [2.0..3.0s] quiet
        }
        let loud_bars = slice_waveform_bars_for_clip(4.0, &peaks_128, 0.0, 1.0, 24);
        let quiet_bars = slice_waveform_bars_for_clip(4.0, &peaks_128, 2.0, 1.0, 24);
        assert_eq!(loud_bars.len(), 24);
        assert_eq!(quiet_bars.len(), 24);
        assert!(
            loud_bars.iter().all(|&v| v >= 0.90),
            "loud sub-span [0..1s] must stay high: {loud_bars:?}"
        );
        assert!(
            quiet_bars.iter().all(|&v| v <= 0.15),
            "quiet sub-span [2..3s] must stay low: {quiet_bars:?}"
        );

        // 2. Horizontal `TimelineDragKind::MoveClip` neighbor clamping prevents FC1108 overlaps
        let mut doc = TimelineDocument::default_demo("Move & Marker Test");
        let titles_idx = doc
            .tracks
            .iter()
            .position(|t| t.id == "titles")
            .expect("non-magnet titles track");
        doc.tracks[titles_idx].clips = vec![
            Clip {
                id: "m-left".into(),
                label: Some("Left".into()),
                start: 0.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/a.png".into(),
                },
            },
            Clip {
                id: "m-mid".into(),
                label: Some("Mid".into()),
                start: 3.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/b.png".into(),
                },
            },
            Clip {
                id: "m-right".into(),
                label: Some("Right".into()),
                start: 6.0,
                duration: 2.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects: vec![],
                style: None,
                kind: ClipKind::Image {
                    src: "@project/media/c.png".into(),
                },
            },
        ];

        let drag_kind = TimelineDragKind::MoveClip {
            track_idx: titles_idx,
            clip_id: "m-mid".into(),
            grab_offset_sec: 0.5,
            orig_start_sec: 3.0,
        };
        let TimelineDragKind::MoveClip {
            track_idx,
            clip_id,
            grab_offset_sec,
            orig_start_sec,
        } = drag_kind
        else {
            unreachable!()
        };
        let (min_s, max_s) = compute_neighbor_move_clamp_bounds(
            &doc.tracks[track_idx].clips,
            &clip_id,
            orig_start_sec,
            2.0,
        );
        assert!((min_s - 2.0).abs() < 1e-6);
        assert_eq!(max_s, Some(4.0));

        // Dragging far left clamps to 2.0; far right clamps to 4.0
        let left_clamped = compute_clamped_move_start(
            &doc.tracks[track_idx].clips,
            &clip_id,
            orig_start_sec,
            2.0,
            (0.5 - grab_offset_sec).max(0.0),
            false,
        );
        assert!((left_clamped - 2.0).abs() < 1e-6);

        let right_clamped = compute_clamped_move_start(
            &doc.tracks[track_idx].clips,
            &clip_id,
            orig_start_sec,
            2.0,
            (10.0 - grab_offset_sec).max(0.0),
            false,
        );
        assert!((right_clamped - 4.0).abs() < 1e-6);

        doc.tracks[track_idx].clips[1].start = right_clamped;
        let cat = global_catalog();
        let fc1108_count = doc
            .validate(|id| cat.contains(id))
            .iter()
            .filter(|d| d.code == "FC1108")
            .count();
        assert_eq!(fc1108_count, 0, "clamped MoveClip must never emit FC1108");

        // 3. Chapter marker insertion, sorting, color mapping, jump resolution, and HTML roundtrip
        assert_eq!(marker_kind_color_hex("chapter"), 0xF59E0B);
        let initial_markers = doc.markers.len();
        let dropped = insert_marker_at_time(&mut doc, 2.75, None, "chapter");
        assert_eq!(doc.markers.len(), initial_markers + 1);
        assert_eq!(resolve_marker_jump_time(&doc, &dropped.id), Some(2.75));
        assert!(
            doc.markers.windows(2).all(|w| w[0].t <= w[1].t),
            "doc.markers must stay chronologically sorted"
        );
        let roundtripped = TimelineDocument::from_html(&doc.to_html()).expect("HTML roundtrip");
        assert!(roundtripped.markers.iter().any(|m| m.id == dropped.id));
        let marker_errs: Vec<_> = roundtripped
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(
            marker_errs.is_empty(),
            "marker HTML errors: {marker_errs:?}"
        );

        // 4. Verify Chinese IME queries filter the 328-effect catalog cleanly
        let zh_hits: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_search(m, EffectFilter::All, "模糊"))
            .collect();
        assert!(
            !zh_hits.is_empty(),
            "Chinese IME search '模糊' must match blur effects in catalog"
        );
        let gauss_hits: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_search(m, EffectFilter::All, "高斯"))
            .collect();
        assert!(
            !gauss_hits.is_empty(),
            "Chinese IME search '高斯' must match gaussian blur effects in catalog"
        );

        // 5. CoreAI Left Panel default 10 primary native operators filter
        let models_cat = global_model_catalog();
        let default_groups =
            group_coreai_panel_operators(models_cat, CoreAiGroupFilter::All, false);
        let default_specs: Vec<_> = default_groups
            .iter()
            .flat_map(|g| g.models.iter().map(|(spec, _)| *spec))
            .collect();
        assert_eq!(
            default_specs.len(),
            10,
            "default CoreAI panel (show_legacy_coreai_aliases=false) must show exact 10 primary operators"
        );
        assert!(
            default_specs.iter().all(|s| !s.is_legacy_alias),
            "default CoreAI panel must contain zero legacy aliases"
        );
        let default_ids: HashSet<&str> = default_specs.iter().map(|s| s.id.as_str()).collect();
        for &primary_id in PRIMARY_NATIVE_OPERATOR_IDS {
            assert!(
                default_ids.contains(primary_id),
                "missing primary operator '{primary_id}'"
            );
        }

        let expanded_groups =
            group_coreai_panel_operators(models_cat, CoreAiGroupFilter::All, true);
        let expanded_specs: Vec<_> = expanded_groups
            .iter()
            .flat_map(|g| g.models.iter().map(|(spec, _)| *spec))
            .collect();
        let expanded_legacy_count = expanded_specs
            .iter()
            .filter(|spec| spec.is_legacy_alias)
            .count();
        assert_eq!(
            expanded_legacy_count, 46,
            "toggling show_legacy_coreai_aliases=true must expose all 46 legacy compatibility entries"
        );
        let unique_expanded_ids: HashSet<&str> =
            expanded_specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            unique_expanded_ids.len(),
            expanded_specs.len(),
            "expanded CoreAI panel must have 0 duplicate IDs"
        );
        let expected_extra_legacy = models_cat
            .all()
            .iter()
            .filter(|s| !default_ids.contains(s.id.as_str()))
            .count();
        assert_eq!(
            expanded_specs.len(),
            10 + expected_extra_legacy,
            "expanded CoreAI panel must equal 10 primary + non-overlapping legacy aliases"
        );
    }

    #[test]
    fn v022_excise_sentence_and_edge_trim_preserve_speed_curve_and_volume_envelope() {
        let orig_curve = SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 0.5,
                    ease: "ease-in-out".into(),
                },
                SpeedKey {
                    t: 3.0,
                    rate: 2.0,
                    ease: "linear".into(),
                },
                SpeedKey {
                    t: 6.0,
                    rate: 1.0,
                    ease: "linear".into(),
                },
            ],
        };
        let orig_env = VolumeEnvelope {
            version: 1,
            points: vec![
                VolumePoint { t: 0.0, gain: 0.2 },
                VolumePoint { t: 3.0, gain: 1.0 },
                VolumePoint { t: 6.0, gain: 0.4 },
            ],
        };

        let base_clip = Clip {
            id: "curved-main".into(),
            label: Some("Curved Shot".into()),
            start: 0.0,
            duration: 6.0,
            playback_rate: None,
            volume: Some(1.0),
            fade_in: Some(0.8),
            fade_out: Some(0.8),
            disabled: false,
            link_group: None,
            anchor_start: None,
            anchor_end: None,
            speed_curve: Some(orig_curve.clone()),
            volume_envelope: Some(orig_env.clone()),
            effects: vec![],
            style: None,
            kind: ClipKind::Video {
                src: "@project/media/ramp.mp4".into(),
                media_start: 2.0,
                muted: false,
            },
        };

        // 1. GUI sentence excision split branch conserves speed_curve integral & volume_envelope
        let mut doc = TimelineDocument {
            id: "excise-curve-doc".into(),
            composition_id: "main".into(),
            title: "Excise Curve".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 6.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "video-1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![base_clip.clone()],
            }],
        };

        let out = excise_time_span_on_main_track(&mut doc, 1.5, 4.0);
        assert!(out.changed);
        assert_eq!(out.split_clips, 1);
        let v1 = &doc.tracks[0].clips;
        assert_eq!(v1.len(), 2);
        let left = &v1[0];
        let right = &v1[1];
        assert!((left.duration - 1.5).abs() < 1e-6);
        assert!((right.duration - 2.0).abs() < 1e-6);
        let expected_right_ms = 2.0 + orig_curve.consumed_source_duration(4.0);
        match &right.kind {
            ClipKind::Video { media_start, .. } => {
                assert!(
                    (*media_start - expected_right_ms).abs() < 1e-5,
                    "right media_start expected {expected_right_ms}, got {media_start}"
                );
            }
            other => panic!("unexpected kind {other:?}"),
        }
        let left_sc = left.speed_curve.as_ref().expect("left speed_curve");
        let right_sc = right.speed_curve.as_ref().expect("right speed_curve");
        assert!(
            (left_sc.consumed_source_duration(1.5) - orig_curve.consumed_source_duration(1.5))
                .abs()
                < 1e-5
        );
        let expected_right_span =
            orig_curve.consumed_source_duration(6.0) - orig_curve.consumed_source_duration(4.0);
        assert!((right_sc.consumed_source_duration(2.0) - expected_right_span).abs() < 1e-5);
        let right_env = right
            .volume_envelope
            .as_ref()
            .expect("right volume_envelope");
        assert!((right_env.gain_at(0.0) - orig_env.gain_at(4.0)).abs() < 1e-5);
        assert!((right_env.gain_at(2.0) - orig_env.gain_at(6.0)).abs() < 1e-5);

        // 2. Left inward trim via `apply_curve_preserving_edge_trim`
        let mut left_trimmed = base_clip.clone();
        left_trimmed.start = 2.0;
        let orig_for_trim = left_trimmed.clone();
        apply_curve_preserving_edge_trim(
            &orig_for_trim,
            &mut left_trimmed,
            TrimEdge::Left,
            1.5,
            0.0,
            None,
        );
        assert!((left_trimmed.start - 3.5).abs() < 1e-6);
        assert!((left_trimmed.duration - 4.5).abs() < 1e-6);
        let expected_lt_ms = 2.0 + orig_curve.consumed_source_duration(1.5);
        match &left_trimmed.kind {
            ClipKind::Video { media_start, .. } => {
                assert!(
                    (*media_start - expected_lt_ms).abs() < 1e-5,
                    "inward left trim media_start expected {expected_lt_ms}, got {media_start}"
                );
            }
            other => panic!("unexpected kind {other:?}"),
        }
        let lt_sc = left_trimmed
            .speed_curve
            .as_ref()
            .expect("trimmed speed_curve");
        let expected_lt_span =
            orig_curve.consumed_source_duration(6.0) - orig_curve.consumed_source_duration(1.5);
        assert!((lt_sc.consumed_source_duration(4.5) - expected_lt_span).abs() < 1e-5);
        let lt_env = left_trimmed
            .volume_envelope
            .as_ref()
            .expect("trimmed volume_envelope");
        assert!((lt_env.gain_at(0.0) - orig_env.gain_at(1.5)).abs() < 1e-5);

        // 3. Right inward trim via `apply_curve_preserving_edge_trim`
        let mut right_trimmed = orig_for_trim.clone();
        apply_curve_preserving_edge_trim(
            &orig_for_trim,
            &mut right_trimmed,
            TrimEdge::Right,
            -2.0,
            0.0,
            None,
        );
        assert!((right_trimmed.duration - 4.0).abs() < 1e-6);
        let rt_sc = right_trimmed
            .speed_curve
            .as_ref()
            .expect("right-trimmed speed_curve");
        assert!(
            (rt_sc.consumed_source_duration(4.0) - orig_curve.consumed_source_duration(4.0)).abs()
                < 1e-5
        );
        let rt_env = right_trimmed
            .volume_envelope
            .as_ref()
            .expect("right-trimmed volume_envelope");
        assert!((rt_env.gain_at(4.0) - orig_env.gain_at(4.0)).abs() < 1e-5);

        // 4. Outward left-extend (`media_delta < 0.0`) uses instantaneous_rate_at(0.0) = 0.5
        let mut left_extended = orig_for_trim.clone();
        apply_curve_preserving_edge_trim(
            &orig_for_trim,
            &mut left_extended,
            TrimEdge::Left,
            -1.0,
            0.0,
            None,
        );
        assert!((left_extended.start - 1.0).abs() < 1e-6);
        assert!((left_extended.duration - 7.0).abs() < 1e-6);
        match &left_extended.kind {
            ClipKind::Video { media_start, .. } => {
                // orig media_start 2.0 + (-1.0 * 0.5) = 1.5
                assert!(
                    (*media_start - 1.5).abs() < 1e-5,
                    "outward left extend media_start expected 1.5, got {media_start}"
                );
            }
            other => panic!("unexpected kind {other:?}"),
        }
    }

    #[test]
    fn v022_marker_deletion_keybindings_and_chat_clear() {
        let mut doc = TimelineDocument::default_demo("Marker Delete Test");
        let mk = insert_marker_at_time(&mut doc, 3.25, Some("Hook".into()), "chapter");
        assert!(doc.markers.iter().any(|m| m.id == mk.id));
        assert!(remove_marker_by_id(&mut doc, &mk.id));
        assert!(!doc.markers.iter().any(|m| m.id == mk.id));
        assert!(!remove_marker_by_id(&mut doc, &mk.id));

        // Verify all new macOS keybindings exist in build_macos_keybindings()
        let bindings = build_macos_keybindings();
        for combo in ["cmd-i", "cmd-m", "cmd-f", "cmd-=", "cmd--"] {
            let parsed = gpui::Keystroke::parse(combo).expect("valid keystroke");
            assert!(
                bindings
                    .iter()
                    .any(|b| b.match_keystrokes(std::slice::from_ref(&parsed)).is_some()),
                "missing macOS keybinding '{combo}'"
            );
        }

        // ChatComposerState::clear_messages clears idle log cleanly
        let mut chat = ChatComposerState::new(vec!["hello".into(), "world".into()]);
        assert_eq!(chat.messages.len(), 2);
        chat.clear_messages();
        assert!(chat.messages.is_empty());
    }

    #[test]
    fn issue87_transition_two_input_inserts_and_upserts_in_doc_transitions() {
        let mut doc = TimelineDocument::default_demo("Transition Test");
        let cat = global_catalog();
        let tr_effect = cat
            .all()
            .iter()
            .find(|m| {
                m.category == EffectCategory::TransitionTwoInput && m.id != "builtin.dissolve@1"
            })
            .expect("catalog must include a TransitionTwoInput effect");
        let tr_id_str = tr_effect.id.as_str();

        // Applying TransitionTwoInput to shot-b (middle clip) inserts transition shot-b -> shot-c
        let out = apply_effect_or_transition_to_clip(&mut doc, "shot-b", tr_id_str);
        match out {
            ApplyEffectOutcome::TransitionUpserted {
                from_clip_id,
                to_clip_id,
                ..
            } => {
                assert_eq!(from_clip_id, "shot-b");
                assert_eq!(to_clip_id, "shot-c");
            }
            other => panic!("expected TransitionUpserted, got {other:?}"),
        }
        let inserted = doc
            .transitions
            .iter()
            .find(|t| t.from == "shot-b" && t.to == "shot-c")
            .expect("transition must be inserted into doc.transitions");
        assert_eq!(inserted.transition_type, tr_id_str);
        assert!((inserted.duration - 0.5).abs() < 1e-6);

        // Must NOT push the two-input transition into shot-b.effects
        let shot_b = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "shot-b")
            .unwrap();
        assert!(!shot_b.effects.iter().any(|e| e.effect_type == tr_id_str));

        // Applying to the last clip (shot-c) picks previous neighbor (shot-b) and upserts in place
        let before_count = doc.transitions.len();
        let upsert_out =
            apply_effect_or_transition_to_clip(&mut doc, "shot-c", "builtin.dissolve@1");
        assert!(matches!(
            upsert_out,
            ApplyEffectOutcome::TransitionUpserted {
                ref from_clip_id,
                ref to_clip_id,
                ..
            } if from_clip_id == "shot-b" && to_clip_id == "shot-c"
        ));
        assert_eq!(
            doc.transitions.len(),
            before_count,
            "upserting transition on same clip pair must not duplicate entry"
        );
        let updated = doc
            .transitions
            .iter()
            .find(|t| t.from == "shot-b" && t.to == "shot-c")
            .unwrap();
        assert_eq!(updated.transition_type, "builtin.dissolve@1");

        // Resulting document must validate with zero errors
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "unexpected transition errors: {errs:?}");

        // Solo clip on a track cleanly reports TransitionNeedsNeighbor
        let v1 = doc.tracks.iter_mut().find(|t| t.id == "video-1").unwrap();
        v1.clips.truncate(1);
        let solo_out = apply_effect_or_transition_to_clip(&mut doc, "shot-a", tr_id_str);
        assert_eq!(
            solo_out,
            ApplyEffectOutcome::TransitionNeedsNeighbor {
                clip_id: "shot-a".into()
            }
        );
    }

    #[test]
    fn issue87_visual_effect_rejected_on_audio_clip_preventing_fc2305() {
        let mut doc = TimelineDocument::default_demo("FC2305 Guard Test");
        let cat = global_catalog();

        let audio_clip_id = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| matches!(c.kind, ClipKind::Audio { .. }))
            .expect("demo doc has an audio clip")
            .id
            .clone();

        // Pick a visual effect (non-AudioDsp, non-TransitionTwoInput)
        let visual_fx = cat
            .all()
            .iter()
            .find(|m| m.category == EffectCategory::BlurAndSharpen)
            .expect("catalog has blur effect");

        let rejected = apply_effect_or_transition_to_clip(&mut doc, &audio_clip_id, &visual_fx.id);
        assert_eq!(
            rejected,
            ApplyEffectOutcome::VisualEffectOnAudio {
                clip_id: audio_clip_id.clone()
            }
        );

        // Verify audio clip effects were NOT mutated and zero FC2305 errors exist
        let audio_clip = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == audio_clip_id)
            .unwrap();
        assert!(
            !audio_clip
                .effects
                .iter()
                .any(|e| e.effect_type == visual_fx.id)
        );
        let fc2305_count = doc
            .validate(|id| cat.contains(id))
            .iter()
            .filter(|d| d.code == "FC2305")
            .count();
        assert_eq!(fc2305_count, 0, "FC2305 must never be emitted");

        // AudioDsp effect on the same audio clip must succeed cleanly
        let audio_fx = cat
            .all()
            .iter()
            .find(|m| m.category == EffectCategory::AudioDsp)
            .expect("catalog has AudioDsp effect");
        let accepted = apply_effect_or_transition_to_clip(&mut doc, &audio_clip_id, &audio_fx.id);
        assert_eq!(
            accepted,
            ApplyEffectOutcome::EffectAdded {
                clip_id: audio_clip_id.clone()
            }
        );
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "AudioDsp on audio clip errors: {errs:?}");
    }

    #[test]
    fn issue87_bg_job_generation_cancellation_and_change_card_cursor_sync() {
        // Generation & cancellation gate semantics
        assert!(should_accept_bg_job_completion(5, 5, false));
        assert!(!should_accept_bg_job_completion(6, 5, false));
        assert!(!should_accept_bg_job_completion(5, 5, true));
        assert!(!should_accept_bg_job_completion(6, 5, true));

        // Cancelled job must NOT overwrite .viva/media-map.json on disk
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-cancel-guard-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        let map = MediaMap::demo_populated();
        let cancelled = AtomicBool::new(true);
        let wrote = save_media_map_if_not_cancelled(&tmp, &map, &cancelled)
            .expect("cancelled guard returns Ok(false)");
        assert!(!wrote);
        assert!(!tmp.join(".viva").join("media-map.json").exists());

        let active = AtomicBool::new(false);
        let wrote_active = save_media_map_if_not_cancelled(&tmp, &map, &active)
            .expect("active guard returns Ok(true)");
        assert!(wrote_active);
        assert!(tmp.join(".viva").join("media-map.json").is_file());
        let _ = std::fs::remove_dir_all(&tmp);

        // ChangeCardEntry::restored stays in sync across undo / redo / branch truncation
        let revs = vec![
            RevisionRecord {
                revision_id: "rev_0".into(),
                message: "init".into(),
                timestamp_unix: 0,
                bundle_hash: "h0".into(),
                timeline_html: String::new(),
            },
            RevisionRecord {
                revision_id: "rev_1".into(),
                message: "agent-1".into(),
                timestamp_unix: 1,
                bundle_hash: "h1".into(),
                timeline_html: String::new(),
            },
            RevisionRecord {
                revision_id: "rev_2".into(),
                message: "agent-2".into(),
                timestamp_unix: 2,
                bundle_hash: "h2".into(),
                timeline_html: String::new(),
            },
        ];
        let mut cards = vec![
            crate::ui::chat::ChangeCardEntry {
                id: 1,
                anchor_msg_id: 1,
                pre_revision_id: Some("rev_0".into()),
                post_revision_id: Some("rev_1".into()),
                title: "turn-1".into(),
                summary: Default::default(),
                highlight: Default::default(),
                restored: false,
            },
            crate::ui::chat::ChangeCardEntry {
                id: 2,
                anchor_msg_id: 2,
                pre_revision_id: Some("rev_1".into()),
                post_revision_id: Some("rev_2".into()),
                title: "turn-2".into(),
                summary: Default::default(),
                highlight: Default::default(),
                restored: false,
            },
        ];

        // Undo from rev_2 -> rev_1 marks turn-2 restored while keeping turn-1 active
        sync_change_cards_restored_for_cursor(&mut cards, &revs, 1);
        assert!(!cards[0].restored);
        assert!(cards[1].restored);

        // Undo to rev_0 marks both restored
        sync_change_cards_restored_for_cursor(&mut cards, &revs, 0);
        assert!(cards[0].restored);
        assert!(cards[1].restored);

        // Redo to rev_2 restores both to active
        sync_change_cards_restored_for_cursor(&mut cards, &revs, 2);
        assert!(!cards[0].restored);
        assert!(!cards[1].restored);

        // Branch truncation removing rev_2 marks turn-2 permanently restored
        sync_change_cards_restored_for_cursor(&mut cards, &revs[..2], 1);
        assert!(!cards[0].restored);
        assert!(cards[1].restored);

        // Verify new shortcuts (cmd-n, cmd-1..4) are registered in macOS keybindings
        let bindings = build_macos_keybindings();
        for combo in [
            "cmd-,",
            "cmd-o",
            "cmd-shift-n",
            "cmd-n",
            "cmd-shift-i",
            "cmd-e",
            "cmd-l",
            "cmd-i",
            "cmd-shift-l",
            "cmd-1",
            "cmd-2",
            "cmd-3",
            "cmd-4",
        ] {
            let parsed = gpui::Keystroke::parse(combo).expect("valid keystroke");
            assert!(
                bindings
                    .iter()
                    .any(|b| b.match_keystrokes(std::slice::from_ref(&parsed)).is_some()),
                "missing macOS keybinding '{combo}'"
            );
        }
    }

    #[test]
    fn issue104_preview_dimensions_960_max_edge_and_new_project_target_dir() {
        let mut doc = TimelineDocument::default_demo("Aspect Check");
        doc.width = 1920;
        doc.height = 1080;
        assert_eq!(preview_dimensions_for_doc(&doc), (1920, 1080));
        assert_eq!(preview_dimensions_interactive_for_doc(&doc), (1280, 720));

        doc.width = 3840;
        doc.height = 2160;
        assert_eq!(preview_dimensions_for_doc(&doc), (1920, 1080));

        doc.width = 1080;
        doc.height = 1920;
        assert_eq!(preview_dimensions_for_doc(&doc), (1080, 1920));
        assert_eq!(preview_dimensions_interactive_for_doc(&doc), (720, 1280));

        doc.width = 1080;
        doc.height = 1080;
        assert_eq!(preview_dimensions_for_doc(&doc), (1080, 1080));

        doc.width = 2000;
        doc.height = 2000;
        assert_eq!(preview_dimensions_for_doc(&doc), (1920, 1920));

        // Empty folder is initialized directly; non-empty folder gets a clean viva-project-<ts> subfolder
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let empty_dir = std::env::temp_dir().join(format!("viva-issue104-empty-{nanos}"));
        std::fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(resolve_new_project_target_dir(&empty_dir), empty_dir);

        std::fs::write(empty_dir.join("existing.txt"), b"hello").unwrap();
        let nested = resolve_new_project_target_dir(&empty_dir);
        assert_ne!(nested, empty_dir);
        assert_eq!(nested.parent(), Some(empty_dir.as_path()));
        assert!(
            nested
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with("viva-project-")),
            "expected viva-project-<ts> subfolder, got {}",
            nested.display()
        );
        let _ = std::fs::remove_dir_all(&empty_dir);

        // Verify 6-menu structure includes Appearance and Language submenus
        let menus = build_macos_menus();
        assert_eq!(menus.len(), 6);
        let app_submenus: Vec<&str> = menus[0]
            .items
            .iter()
            .filter_map(|item| match item {
                gpui::MenuItem::Submenu(sub) => Some(sub.name.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            app_submenus.len(),
            2,
            "expected Appearance and Language submenus, got {app_submenus:?}"
        );
    }

    #[test]
    fn media_map_snapshot_dedup_uses_hard_link_and_preserves_cow_safety_on_mutation() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!(
            "viva-issue141-snap-dedup-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        let mut map = MediaMap::default();
        let mut receipts = HashSet::new();
        receipts.insert("rcpt_b".to_string());
        receipts.insert("rcpt_a".to_string());
        map.assets.insert(
            "asset-01".to_string(),
            MediaAssetEntry {
                asset_id: "asset-01".into(),
                display_name: "take1.mp4".into(),
                media_path: "@project/media/take1.mp4".into(),
                duration_sec: 12.5,
                width: Some(1920),
                height: Some(1080),
                words: vec![WordTimestamp {
                    word_id: "w1".into(),
                    text: "hello".into(),
                    start_sec: 0.2,
                    end_sec: 0.6,
                    confidence: 0.99,
                }],
                analyzed_spans: vec![viva_coreai::AnalyzedSpan {
                    analysis_key: "speech.transcript".into(),
                    model_id: "sensevoice-small-int8".into(),
                    start_sec: 0.0,
                    end_sec: 12.5,
                    continuous: true,
                }],
                issued_receipts: receipts,
            },
        );
        map.observations.push(MediaObservation {
            id: "obs-1".into(),
            asset_id: "asset-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 0.2,
            end_sec: 0.6,
            text: "hello".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });

        let fp1 = compute_media_map_fingerprint(&map);
        let mut last_snap: Option<(u64, PathBuf)> = None;

        snapshot_media_map_deduped(&tmp, "rev_001", &map, &mut last_snap).expect("snap rev_001");
        snapshot_media_map_deduped(&tmp, "rev_002", &map, &mut last_snap).expect("snap rev_002");

        let p1 = revision_media_map_snapshot_path(&tmp, "rev_001");
        let p2 = revision_media_map_snapshot_path(&tmp, "rev_002");
        assert!(p1.is_file() && p2.is_file());
        assert_eq!(
            std::fs::read(&p1).expect("read rev_001"),
            std::fs::read(&p2).expect("read rev_002")
        );
        #[cfg(unix)]
        assert!(
            files_share_inode(&p1, &p2),
            "unchanged rev_002 snapshot must hard-link rev_001 inode"
        );

        // Mutate MediaMap for rev_003 -> fresh atomic inode; rev_001 and rev_002 stay untouched
        let mut mutated = map.clone();
        mutated
            .assets
            .get_mut("asset-01")
            .unwrap()
            .words
            .push(WordTimestamp {
                word_id: "w2".into(),
                text: "world".into(),
                start_sec: 0.7,
                end_sec: 1.1,
                confidence: 0.98,
            });
        assert_ne!(
            compute_media_map_fingerprint(&mutated),
            fp1,
            "mutating MediaMap must change fingerprint"
        );
        snapshot_media_map_deduped(&tmp, "rev_003", &mutated, &mut last_snap)
            .expect("snap rev_003");
        let p3 = revision_media_map_snapshot_path(&tmp, "rev_003");
        assert!(p3.is_file());
        #[cfg(unix)]
        assert!(
            !files_share_inode(&p1, &p3),
            "mutated rev_003 must allocate a new inode without mutating rev_001"
        );

        let parsed_1: MediaMap =
            serde_json::from_slice(&std::fs::read(&p1).unwrap()).expect("parse rev_001");
        let parsed_2: MediaMap =
            serde_json::from_slice(&std::fs::read(&p2).unwrap()).expect("parse rev_002");
        let parsed_3: MediaMap =
            serde_json::from_slice(&std::fs::read(&p3).unwrap()).expect("parse rev_003");
        assert_eq!(parsed_1.assets["asset-01"].words.len(), 1);
        assert_eq!(parsed_2.assets["asset-01"].words.len(), 1);
        assert_eq!(parsed_3.assets["asset-01"].words.len(), 2);

        // Overwriting hard-linked rev_002 directly via snapshot_media_map_value must preserve COW
        // safety (atomic .tmp + rename) so rev_001 stays untouched!
        snapshot_media_map_value(&tmp, "rev_002", &mutated).expect("cow overwrite rev_002");
        #[cfg(unix)]
        assert!(
            !files_share_inode(&p1, &p2),
            "COW overwrite of rev_002 must replace directory entry with a new inode"
        );
        let parsed_1_after: MediaMap =
            serde_json::from_slice(&std::fs::read(&p1).unwrap()).expect("parse rev_001 after");
        let parsed_2_after: MediaMap =
            serde_json::from_slice(&std::fs::read(&p2).unwrap()).expect("parse rev_002 after");
        assert_eq!(parsed_1_after.assets["asset-01"].words.len(), 1);
        assert_eq!(parsed_2_after.assets["asset-01"].words.len(), 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn enqueue_drop_image_queues_multiple_and_guards_active_shared_textures() {
        let make_img = |rgba: [u8; 4]| {
            rgba_frame_into_gpui_image(viva_effects::RgbaFrame::new_solid(4, 4, rgba))
        };

        let live_preview = make_img([10, 20, 30, 255]);
        let live_compare = make_img([40, 50, 60, 255]);
        let live_monitor = make_img([70, 80, 90, 255]);
        let live_thumb = make_img([100, 110, 120, 255]);
        let mut thumbs = HashMap::new();
        thumbs.insert("asset-1".to_string(), Arc::clone(&live_thumb));

        let mut pending: Vec<Arc<RenderImage>> = Vec::new();

        // Queuing 3 consecutive retired images preserves all 3 without overwriting earlier slots
        let dead_1 = make_img([1, 2, 3, 255]);
        let dead_2 = make_img([4, 5, 6, 255]);
        let dead_3 = make_img([7, 8, 9, 255]);
        assert!(enqueue_drop_image_guarded(
            &mut pending,
            Arc::clone(&dead_1),
            &live_preview,
            Some(&live_compare),
            Some(&live_monitor),
            &thumbs,
        ));
        assert!(enqueue_drop_image_guarded(
            &mut pending,
            Arc::clone(&dead_2),
            &live_preview,
            Some(&live_compare),
            Some(&live_monitor),
            &thumbs,
        ));
        assert!(enqueue_drop_image_guarded(
            &mut pending,
            Arc::clone(&dead_3),
            &live_preview,
            Some(&live_compare),
            Some(&live_monitor),
            &thumbs,
        ));
        assert_eq!(pending.len(), 3);

        // Duplicate enqueue of an already-pending texture is ignored
        assert!(!enqueue_drop_image_guarded(
            &mut pending,
            Arc::clone(&dead_2),
            &live_preview,
            Some(&live_compare),
            Some(&live_monitor),
            &thumbs,
        ));
        assert_eq!(pending.len(), 3);

        // Active live textures in preview, compare, source monitor, or asset thumbs are NEVER dropped
        for active in [&live_preview, &live_compare, &live_monitor, &live_thumb] {
            assert!(
                !enqueue_drop_image_guarded(
                    &mut pending,
                    Arc::clone(active),
                    &live_preview,
                    Some(&live_compare),
                    Some(&live_monitor),
                    &thumbs,
                ),
                "must refuse to drop a RenderImage still held by a live UI slot"
            );
        }
        assert_eq!(pending.len(), 3);
    }

    #[test]
    fn rgba_frame_into_gpui_image_swaps_in_place_correctly() {
        let pixels: [[u8; 4]; 4] = [
            [10, 20, 30, 255],
            [200, 100, 50, 128],
            [0, 255, 128, 64],
            [255, 0, 12, 255],
        ];
        let mut raw = Vec::with_capacity(16);
        for p in pixels {
            raw.extend_from_slice(&p);
        }
        let frame = viva_effects::RgbaFrame {
            width: 2,
            height: 2,
            data: raw,
        };
        let expected_img = rgba_frame_to_gpui_image(&frame);
        let expected_bytes = expected_img.as_bytes(0).expect("expected bytes").to_vec();
        let orig_ptr = frame.data.as_ptr();

        let img = rgba_frame_into_gpui_image(frame);
        assert_eq!(img.frame_count(), 1);
        let bytes = img.as_bytes(0).expect("bgra bytes");
        assert_eq!(bytes, expected_bytes.as_slice());
        assert_eq!(
            bytes.as_ptr(),
            orig_ptr,
            "rgba_frame_into_gpui_image must reuse frame.data in place with zero heap allocation"
        );
        for (i, [r, g, b, a]) in pixels.iter().enumerate() {
            let off = i * 4;
            assert_eq!(&bytes[off..off + 4], &[*b, *g, *r, *a]);
        }
    }

    #[test]
    fn load_or_init_clean_media_map_writes_empty_map_without_demo_assets_and_preserves_existing() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "viva-clean-media-map-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let fresh = load_or_init_clean_media_map(&dir);
        assert!(
            fresh.assets.is_empty(),
            "fresh workspace must have 0 demo assets, got {:?}",
            fresh.assets.keys().collect::<Vec<_>>()
        );
        assert!(dir.join(".viva/media-map.json").is_file());
        // Even calling load_media_map afterwards reads the persisted empty JSON (0 demo assets!)
        assert!(load_media_map(&dir).assets.is_empty());

        // Persisting a real asset is preserved across reloads
        let mut with_real = fresh;
        with_real.assets.insert(
            "clip-1".to_string(),
            MediaAssetEntry {
                asset_id: "clip-1".to_string(),
                display_name: "real-footage.mp4".to_string(),
                media_path: "@project/media/real-footage.mp4".to_string(),
                duration_sec: 12.5,
                width: Some(1920),
                height: Some(1080),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        save_media_map(&dir, &with_real).unwrap();
        let reloaded = load_or_init_clean_media_map(&dir);
        assert_eq!(reloaded.assets.len(), 1);
        assert!(reloaded.assets.contains_key("clip-1"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
