//! GPUI 0.3.0 Four-Pane Native Metal NLE Studio Workbench for Viva.

use anyhow::{Result, bail};
use gpui::{
    App, Bounds, Context, FocusHandle, Focusable, FontRun, KeyDownEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Pixels, PlatformTextSystem, Render,
    RenderGlyphParams, RenderImage, ShapedLine, SharedString, Window, div, font, img, point,
    prelude::*, px, rgb,
};
use image::{Frame, RgbaImage};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use smallvec::smallvec;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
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
    CompositorOptions, ExportFormat, QaReport, RouteCCompositor, export_sequence,
    render_timeline_audio_wav, resolve_media_path, review_timeline_output_with_root,
};
use viva_timeline::{
    ClipKind, DiagnosticSeverity, EffectInstance, ProjectWorkspace, RevisionRecord, SequenceAction,
    SequenceEntry, TimelineDocument, Track, VoiceDuckSpan, slice_clip_curves_for_subspan,
};

use crate::chat_composer::{ChatComposerState, PersistentAcpBridge, resolve_viva_cli_binary};
use crate::inspector_view::{ParamSliderDragState, default_param_value};
use crate::timeline_view::{TimelineDragState, format_smpte};
use crate::{
    AddMarker, DeleteClip, ExportMp4, FocusEffectSearch, ImportMedia, RedoEdit, SplitClip,
    TogglePlay, ToggleSafeZones, UndoEdit, ZoomInTimeline, ZoomOutTimeline,
};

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
    Effects328,
    CoreAi46,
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
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::All => "全部能力",
            Self::SpeechAndAsr => "语音/ASR",
            Self::AudioAndMusic => "音频/节拍",
            Self::VisionAndVlm => "视觉/OCR",
            Self::FaceMattingSr => "人脸/抠像/超分",
            Self::NativeRuntime => "原生引擎",
        }
    }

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
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::All => "全部 (328)",
            Self::ColorAndOcio => "调色/Log",
            Self::KeyingAndMatte => "抠像/遮罩",
            Self::DistortAndBlur => "扭曲/模糊",
            Self::Sim3DVr => "粒子/3D/VR",
            Self::Transitions => "转场/擦除",
            Self::AudioDsp => "音频DSP",
        }
    }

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
        let layout = platform_text_sys.layout_line(
            sample,
            px(16.0),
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
                font_size: px(16.0),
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

/// Computes preview canvas dimensions preserving the active sequence aspect ratio inside the
/// `640×360` preview monitor (e.g. `1920×1080 -> 640×360`, `1080×1920 -> 202×360`).
pub fn preview_dimensions_for_doc(doc: &TimelineDocument) -> (u32, u32) {
    let w = doc.width.max(1) as f64;
    let h = doc.height.max(1) as f64;
    let aspect = w / h;
    let (pw, ph) = if aspect >= 16.0 / 9.0 {
        (640.0, (640.0 / aspect).round())
    } else {
        ((360.0 * aspect).round(), 360.0)
    };
    let even_w = ((pw as u32).clamp(128, 640) / 2) * 2;
    let even_h = ((ph as u32).clamp(128, 360) / 2) * 2;
    (even_w.max(128), even_h.max(128))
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

/// Companion MediaMap snapshot path `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json`.
pub fn revision_media_map_snapshot_path(workspace_root: &Path, revision_id: &str) -> PathBuf {
    workspace_root
        .join(".viva")
        .join("revisions_mediamap")
        .join(format!("{revision_id}.json"))
}

/// Persists `<workspace_root>/.viva/media-map.json` (when present on disk) to
/// `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json`.
pub fn snapshot_media_map_from_disk(workspace_root: &Path, revision_id: &str) -> Result<bool> {
    let live_path = workspace_root.join(".viva").join("media-map.json");
    if !live_path.is_file() {
        return Ok(false);
    }
    let snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);
    if let Some(parent) = snap_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = std::fs::read(&live_path)?;
    std::fs::write(&snap_path, bytes)?;
    Ok(true)
}

/// Serializes an in-memory `MediaMap` directly into
/// `<workspace_root>/.viva/revisions_mediamap/<revision_id>.json`.
pub fn snapshot_media_map_value(
    workspace_root: &Path,
    revision_id: &str,
    media_map: &MediaMap,
) -> Result<()> {
    let snap_path = revision_media_map_snapshot_path(workspace_root, revision_id);
    if let Some(parent) = snap_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_vec_pretty(media_map)?;
    std::fs::write(&snap_path, json)?;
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

pub struct VivaWorkbench {
    pub(crate) workspace: ProjectWorkspace,
    pub(crate) doc: TimelineDocument,
    pub(crate) media_map: MediaMap,
    pub(crate) compositor: Arc<RouteCCompositor>,
    pub(crate) hardware: Option<CoreAiHardwareStatus>,

    pub(crate) focus_handle: FocusHandle,
    pub(crate) chat_focus_handle: FocusHandle,
    pub(crate) effect_search_focus_handle: FocusHandle,

    pub(crate) left_tab: LeftTab,
    pub(crate) effect_filter: EffectFilter,
    pub(crate) effect_search_query: String,
    /// Caret UTF-8 byte offset inside `effect_search_query` for macOS CJK IME (Issue #48).
    pub(crate) effect_search_cursor: usize,
    /// Active IME preedit span in UTF-8 byte coordinates inside `effect_search_query` (Issue #48).
    pub(crate) effect_search_marked_range: Option<Range<usize>>,
    /// Painted bounds of the `#fx-search-input` text canvas for IME popup anchoring.
    pub(crate) effect_search_last_bounds: Option<Bounds<Pixels>>,
    /// Last shaped text line of `#fx-search-input`.
    pub(crate) effect_search_last_layout: Option<ShapedLine>,
    /// Last horizontal scroll offset of `#fx-search-input`.
    pub(crate) effect_search_last_scroll_x: Pixels,
    pub(crate) coreai_group_filter: CoreAiGroupFilter,
    pub(crate) show_legacy_coreai_aliases: bool,
    pub(crate) playhead_sec: f64,
    pub(crate) is_playing: bool,
    pub(crate) playback_generation: u64,
    pub(crate) show_safe_zones: bool,
    pub(crate) timeline_px_per_sec: f32,
    pub(crate) selected_clip_id: Option<String>,

    /// Multi-step Undo/Redo cursor index into `workspace.list_revisions()` (Issue #24).
    pub(crate) revision_cursor: Option<usize>,
    /// Tracks `(clip_id, param_name, last_edit_time)` for 350 ms parameter coalescing (Issue #24).
    pub(crate) last_param_edit: Option<(String, String, Instant)>,

    /// Active project sequences parsed from `source/flova.html` (Issue #25).
    pub(crate) sequences: Vec<SequenceEntry>,
    /// Cached `(total_duration_sec, high_res_peaks_128)` keyed by media `src` path (Issue #25 / #48).
    pub(crate) waveform_cache: HashMap<String, (f64, Vec<f32>)>,
    pub(crate) waveform_pending: HashSet<String>,

    pub(crate) ruler_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub(crate) is_scrubbing: bool,
    pub(crate) timeline_drag: Option<TimelineDragState>,
    pub(crate) slider_bounds_map: Arc<Mutex<HashMap<String, Bounds<Pixels>>>>,
    pub(crate) active_slider_drag: Option<ParamSliderDragState>,

    pub(crate) preview_image: Arc<RenderImage>,
    pub(crate) pending_old_image: Option<Arc<RenderImage>>,

    pub(crate) last_qa: Option<QaReport>,
    pub(crate) status_banner: String,
    pub(crate) background_job_busy: bool,
    pub(crate) active_coreai_model: Option<String>,

    pub(crate) acp_agents: Vec<AcpAgentDescriptor>,
    pub(crate) selected_acp_idx: usize,
    pub(crate) acp_permission_mode: PermissionMode,
    pub(crate) resolved_viva_cli: Option<PathBuf>,
    pub(crate) acp_busy: bool,
    pub(crate) acp_bridge: PersistentAcpBridge,
    pub(crate) active_cancel_handle: Option<AcpCancelHandle>,
    pub(crate) active_acp_session_id: Option<String>,
    pub(crate) transcribing_asset_id: Option<String>,
    pub(crate) chat: ChatComposerState,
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
    pub fn new(project_root: PathBuf, cx: &mut Context<Self>) -> Self {
        let workspace = ProjectWorkspace::init_or_open(&project_root, "Viva 原生剪辑演示工程")
            .expect("Failed to initialize Viva project workspace");
        let doc = workspace
            .load_active_timeline()
            .unwrap_or_else(|_| TimelineDocument::default_demo("Viva 原生剪辑演示工程"));
        let sequences = workspace
            .load_manifest()
            .map(|m| m.sequences)
            .unwrap_or_default();
        let revision_cursor = workspace
            .list_revisions()
            .ok()
            .and_then(|revs| revs.len().checked_sub(1));
        let compositor = Arc::new(RouteCCompositor::new());
        let hardware = query_coreai_hardware_status().ok();
        let acp_agents = discover_acp_agents();
        let resolved_viva_cli = resolve_viva_cli_binary();

        let (pw, ph) = preview_dimensions_for_doc(&doc);
        let first_frame = compositor.render_frame(
            &doc,
            1.2_f64.min(doc.duration),
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: true,
                project_root: Some(workspace.root.clone()),
            },
        );
        let preview_image = rgba_frame_to_gpui_image(&first_frame);

        let mut initial_notes = vec![
            format!(
                "就绪：已加载 328 个 AE 级特效 + 46 个 Apple 原生 CoreAI 模型（{}）",
                hardware
                    .as_ref()
                    .map(|h| h.metal_device.as_str())
                    .unwrap_or("Apple Silicon")
            ),
            format!("时间线源码：{}", workspace.active_timeline_path().display()),
        ];
        if acp_agents.is_empty() {
            initial_notes.push("未在本机 PATH 检测到外部 ACP Agent".to_string());
        } else {
            initial_notes.push(format!(
                "已发现 {} 个标准 ACP Agent（当前选中：{}）",
                acp_agents.len(),
                acp_agents[0].display_name
            ));
        }
        if let Some(ref cli) = resolved_viva_cli {
            initial_notes.push(format!("Viva MCP CLI 就绪：{}", cli.display()));
        }

        let media_map = load_media_map(&workspace.root);
        let _ = ensure_baseline_media_map_snapshot(&workspace, Some(&media_map));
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
            chat_focus_handle: cx.focus_handle(),
            effect_search_focus_handle: cx.focus_handle(),
            left_tab: LeftTab::Effects328,
            effect_filter: EffectFilter::All,
            effect_search_query: String::new(),
            effect_search_cursor: 0,
            effect_search_marked_range: None,
            effect_search_last_bounds: None,
            effect_search_last_layout: None,
            effect_search_last_scroll_x: px(0.0),
            coreai_group_filter: CoreAiGroupFilter::All,
            show_legacy_coreai_aliases: false,
            playhead_sec: 1.2,
            is_playing: false,
            playback_generation: 0,
            show_safe_zones: true,
            timeline_px_per_sec: 56.0,
            selected_clip_id: initial_clip,
            revision_cursor,
            last_param_edit: None,
            sequences,
            waveform_cache: HashMap::new(),
            waveform_pending: HashSet::new(),
            ruler_bounds: Arc::new(Mutex::new(None)),
            is_scrubbing: false,
            timeline_drag: None,
            slider_bounds_map: Arc::new(Mutex::new(HashMap::new())),
            active_slider_drag: None,
            preview_image,
            pending_old_image: None,
            last_qa: None,
            status_banner:
                "0 Errors · Space 播放 · ←/→ 逐帧 · S 分割 · ⌫ 删除 · ⌘Z 撤销 · ⌘⇧Z 重做"
                    .to_string(),
            background_job_busy: false,
            active_coreai_model: None,
            acp_agents,
            selected_acp_idx: 0,
            acp_permission_mode: PermissionMode::AutoApproveWorkspace,
            resolved_viva_cli,
            acp_busy: false,
            acp_bridge: PersistentAcpBridge::new(),
            active_cancel_handle: None,
            active_acp_session_id: None,
            transcribing_asset_id: None,
            chat: ChatComposerState::new(initial_notes),
        };
        wb.playhead_sec = wb.playhead_sec.clamp(0.0, wb.doc.duration);
        wb.refresh_missing_waveforms(cx);
        wb
    }

    pub(crate) fn refresh_missing_waveforms(&mut self, cx: &mut Context<Self>) {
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

    pub(crate) fn sync_current_revision_media_map_snapshot(&self) {
        if let Ok(revs) = self.workspace.list_revisions()
            && !revs.is_empty()
        {
            let idx = self
                .revision_cursor
                .unwrap_or(revs.len() - 1)
                .min(revs.len() - 1);
            let _ = snapshot_media_map_value(
                &self.workspace.root,
                &revs[idx].revision_id,
                &self.media_map,
            );
        }
    }

    pub(crate) fn refresh_preview(&mut self) {
        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let frame = self.compositor.render_frame(
            &self.doc,
            self.playhead_sec,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: self.show_safe_zones,
                project_root: Some(self.workspace.root.clone()),
            },
        );
        let new_img = rgba_frame_to_gpui_image(&frame);
        let old = std::mem::replace(&mut self.preview_image, new_img);
        self.pending_old_image = Some(old);
    }

    pub(crate) fn commit_doc(&mut self, msg: &str) {
        self.commit_doc_inner(msg, None);
    }

    pub(crate) fn commit_doc_coalesced(&mut self, msg: &str, clip_id: &str, param_name: &str) {
        self.commit_doc_inner(msg, Some((clip_id, param_name)));
    }

    fn commit_doc_inner(&mut self, msg: &str, coalesce_key: Option<(&str, &str)>) {
        let cat = global_catalog();
        let diags = self
            .doc
            .validate_in_workspace(&self.workspace.root, |id| cat.contains(id));
        let err_count = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count();
        match commit_workspace_revision(
            &self.workspace,
            &self.doc,
            msg,
            &mut self.revision_cursor,
            &mut self.last_param_edit,
            coalesce_key,
            Instant::now(),
        ) {
            Ok(rev) => {
                let _ = snapshot_media_map_value(
                    &self.workspace.root,
                    &rev.revision_id,
                    &self.media_map,
                );
                self.status_banner = format!(
                    "{err_count} Errors · 已保存快照 {} · {}",
                    rev.revision_id, msg
                );
            }
            Err(e) => {
                self.status_banner = format!("保存失败: {e}");
            }
        }
        self.refresh_preview();
    }

    pub(crate) fn stop_playback(&mut self) {
        self.is_playing = false;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let _ = audio_player_stop();
    }

    pub(crate) fn hot_restart_playback_audio(&mut self, cx: &mut Context<Self>) {
        if self.is_playing {
            let _ = audio_player_stop();
            self.start_playback_from_playhead(cx);
        }
    }

    pub(crate) fn step_playhead(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        self.stop_playback();
        self.playhead_sec = (self.playhead_sec + delta_sec).clamp(0.0, self.doc.duration);
        self.refresh_preview();
        cx.notify();
    }

    pub(crate) fn handle_stage_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Never intercept typing when the ACP Chat Input Box or Effect Search holds keyboard focus
        if self.chat_focus_handle.is_focused(window)
            || self.effect_search_focus_handle.is_focused(window)
        {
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
                self.delete_selected_clip(cx);
                cx.stop_propagation();
            }
            _ => {}
        }
    }

    pub(crate) fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.is_playing {
            self.stop_playback();
            cx.notify();
            return;
        }
        self.start_playback_from_playhead(cx);
        cx.notify();
    }

    pub(crate) fn start_playback_from_playhead(&mut self, cx: &mut Context<Self>) {
        self.is_playing = true;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let generation = self.playback_generation;
        let doc_snapshot = self.doc.clone();
        let workspace_root = self.workspace.root.clone();
        let doc_duration = doc_snapshot.duration.max(0.1);
        let fps = doc_snapshot.fps.clamp(12, 120) as f64;
        let tick_interval = frame_aligned_tick_interval(doc_snapshot.fps);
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
                            view.refresh_preview();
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
                                    view.refresh_preview();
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

    pub(crate) fn switch_sequence(&mut self, seq_id: &str, cx: &mut Context<Self>) {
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
                        self.revision_cursor = self
                            .workspace
                            .list_revisions()
                            .ok()
                            .and_then(|r| r.len().checked_sub(1));
                        self.last_param_edit = None;
                        self.status_banner = format!(
                            "已切换序列: {} ({}×{} @ {}fps)",
                            self.doc.title, self.doc.width, self.doc.height, self.doc.fps
                        );
                        self.refresh_preview();
                        self.refresh_missing_waveforms(cx);
                    }
                    Err(e) => {
                        self.status_banner = format!("加载序列时间线失败: {e}");
                    }
                }
            }
            Err(e) => {
                self.status_banner = format!("切换序列失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn create_quick_sequence(&mut self, portrait_9_16: bool, cx: &mut Context<Self>) {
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
            (1080, 1920, format!("竖屏序列 9:16 #{idx}"))
        } else {
            (1920, 1080, format!("横屏序列 16:9 #{idx}"))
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
                    self.revision_cursor = self
                        .workspace
                        .list_revisions()
                        .ok()
                        .and_then(|r| r.len().checked_sub(1));
                    self.last_param_edit = None;
                    self.status_banner = format!("已新建并切换序列: {name} ({width}×{height})");
                    self.refresh_preview();
                    self.refresh_missing_waveforms(cx);
                }
            }
            Err(e) => {
                self.status_banner = format!("创建新序列失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn split_selected_at_playhead(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在时间线上点击选择一个片段".into();
            cx.notify();
            return;
        };
        let t = self.playhead_sec;
        match split_clip_in_doc(&mut self.doc, target_id, t) {
            SplitClipOutcome::Split { .. } => {
                self.commit_doc(&format!("在 {:.2}s 分割片段 {}", t, target_id));
            }
            SplitClipOutcome::TrackLocked(track_name) => {
                self.status_banner = format!("轨道 '{}' 已锁定，无法分割片段", track_name);
            }
            SplitClipOutcome::OutOfRange | SplitClipOutcome::NotFound => {
                self.status_banner = format!(
                    "播放头 ({:.2}s) 不在选中片段 '{}' 内部可分割区间",
                    t, target_id
                );
            }
        }
        cx.notify();
    }

    pub(crate) fn delete_selected_clip(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut removed = false;
        for track in &mut self.doc.tracks {
            if track.clips.iter().any(|c| &c.id == target_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法删除片段", track.name);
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
            self.commit_doc(&format!("波纹删除片段 {target_id}"));
            cx.notify();
        }
    }

    pub(crate) fn apply_effect_to_selected(&mut self, effect_id: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在下方时间线点击选择一个片段后再添加特效".into();
            cx.notify();
            return;
        };
        let Some(manifest) = global_catalog().get(effect_id) else {
            return;
        };
        let mut default_params = BTreeMap::new();
        for p in &manifest.params {
            default_params.insert(p.name.clone(), default_param_value(&p.kind));
        }

        let mut attached = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法添加特效", track.name);
                    cx.notify();
                    return;
                }
                clip.effects.push(EffectInstance {
                    id: format!("fx-{}", clip.effects.len() + 1),
                    effect_type: effect_id.to_string(),
                    enabled: true,
                    params: default_params.clone(),
                });
                attached = true;
                break;
            }
        }
        if attached {
            self.commit_doc(&format!("为 {clip_id} 添加特效 {effect_id}"));
            cx.notify();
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
                    self.status_banner = format!("轨道 '{}' 已锁定，无法切换 LUT", track.name);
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
            self.commit_doc(&format!("切换相机 Log LUT 为 {preset}"));
            cx.notify();
        }
    }

    pub(crate) fn undo_revision(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        match undo_workspace_revision(
            &self.workspace,
            &mut self.revision_cursor,
            &mut self.last_param_edit,
        ) {
            Ok(Some((restored, rev, idx, total))) => {
                self.doc = restored;
                if revision_media_map_snapshot_path(&self.workspace.root, &rev.revision_id)
                    .is_file()
                {
                    self.media_map = load_media_map(&self.workspace.root);
                }
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.status_banner = format!(
                    "已撤销至快照 {}/{total} · {} ({})",
                    idx + 1,
                    rev.revision_id,
                    rev.message
                );
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
            }
            Ok(None) => {
                self.status_banner = "当前已是初始版本快照，无可继续撤销".into();
            }
            Err(e) => {
                self.status_banner = format!("撤销失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn redo_revision(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        match redo_workspace_revision(
            &self.workspace,
            &mut self.revision_cursor,
            &mut self.last_param_edit,
        ) {
            Ok(Some((restored, rev, idx, total))) => {
                self.doc = restored;
                if revision_media_map_snapshot_path(&self.workspace.root, &rev.revision_id)
                    .is_file()
                {
                    self.media_map = load_media_map(&self.workspace.root);
                }
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.status_banner = format!(
                    "已重做至快照 {}/{total} · {} ({})",
                    idx + 1,
                    rev.revision_id,
                    rev.message
                );
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
            }
            Ok(None) => {
                self.status_banner = "当前已是最新版本快照，无可重做操作".into();
            }
            Err(e) => {
                self.status_banner = format!("重做失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn run_export(&mut self, fmt: ExportFormat, rel_out: &str, cx: &mut Context<Self>) {
        if self.background_job_busy {
            self.status_banner = "⏳ 后台任务正在执行，请等待当前任务完成...".into();
            cx.notify();
            return;
        }
        self.background_job_busy = true;
        let rel_out_label = rel_out.to_string();
        self.status_banner = format!("⏳ 正在后台导出 {rel_out_label}...");
        cx.notify();

        let compositor = Arc::clone(&self.compositor);
        let doc = self.doc.clone();
        let root = self.workspace.root.clone();
        let dest = root.join("outputs").join(rel_out);

        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move { export_sequence(&compositor, &doc, fmt, &dest, Some(&root)) })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.background_job_busy = false;
                match outcome {
                    Ok(out) => {
                        view.status_banner = format!("导出成功: {}", out.output_path.display());
                        view.chat.push_system(format!(
                            "导出 {:?} -> {}",
                            out.format,
                            out.output_path.display()
                        ));
                    }
                    Err(e) => {
                        let msg = format!("导出失败: {e}");
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn run_timeline_qa(&mut self, cx: &mut Context<Self>) {
        if self.background_job_busy {
            self.status_banner = "⏳ 后台任务正在执行，请等待当前任务完成...".into();
            cx.notify();
            return;
        }
        self.background_job_busy = true;
        self.status_banner = "⏳ 正在后台成片质检...".into();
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
                view.background_job_busy = false;
                view.status_banner = format!(
                    "QA Review: {} (抽样 {} 帧, 平均亮度 {:.1}, 告警 {} 项)",
                    if qa.passed { "通过" } else { "存在错误" },
                    qa.frames_sampled,
                    qa.mean_luma,
                    qa.issues.len()
                );
                view.last_qa = Some(qa);
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn run_coreai_demo(&mut self, model_id: String, cx: &mut Context<Self>) {
        if self.background_job_busy || self.active_coreai_model.is_some() {
            self.status_banner = "⏳ 后台任务正在执行，请等待当前任务完成...".into();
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

        self.background_job_busy = true;
        self.active_coreai_model = Some(model_id.clone());
        self.status_banner = format!("⏳ 正在运行 CoreAI [{model_id}]...");
        cx.notify();

        let root = self.workspace.root.clone();
        let mut map_clone = self.media_map.clone();
        let run_model_id = model_id.clone();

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
                        text_prompt: Some("Viva 原生 Apple CoreAI 神经引擎推理测试".into()),
                        language: Some("zh-CN".into()),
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
                        save_media_map(&root, &map_clone)?;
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
                view.background_job_busy = false;
                view.active_coreai_model = None;
                match outcome {
                    Ok((res, maybe_updated)) => {
                        let summary = serde_json::to_string(&res).unwrap_or_default();
                        let clipped: String = summary.chars().take(120).collect();
                        if let Some((asset_id, updated_map)) = maybe_updated {
                            view.media_map = updated_map;
                            view.sync_current_revision_media_map_snapshot();
                            view.status_banner =
                                format!("CoreAI [{model_id}] 完成 · 已写入 MediaMap [{asset_id}]");
                            view.chat.push_system(format!(
                                "CoreAI {model_id} -> MediaMap[{asset_id}]: {clipped}"
                            ));
                        } else {
                            view.status_banner = format!("CoreAI [{model_id}] 执行完成");
                            view.chat
                                .push_system(format!("CoreAI {model_id}: {clipped}"));
                        }
                    }
                    Err(e) => {
                        let msg = format!("CoreAI {model_id} 提示: {e}");
                        view.status_banner = msg.clone();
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
        if let Some(old_img) = self.pending_old_image.take() {
            let _ = window.drop_image(old_img);
        }

        div()
            .id("viva-workbench-root")
            .key_context("VivaWorkbench")
            .track_focus(&self.focus_handle)
            .font_family(".SystemUIFont")
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x090B10))
            .text_color(rgb(0xE2E8F0))
            .text_sm()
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
                this.delete_selected_clip(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleSafeZones, _, cx| {
                this.show_safe_zones = !this.show_safe_zones;
                this.refresh_preview();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ExportMp4, _, cx| {
                this.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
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
                this.left_tab = LeftTab::Effects328;
                window.focus(&this.effect_search_focus_handle, cx);
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_stage_key_down(event, window, cx);
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus_handle, cx);
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                this.handle_global_mouse_move(event, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_global_mouse_up(event, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_global_mouse_up(event, cx);
                }),
            )
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .overflow_hidden()
                    .child(self.render_left_browser(window, cx))
                    .child(self.render_center_stage(cx))
                    .child(self.render_right_panel(window, cx)),
            )
            .child(self.render_status_footer())
    }
}

impl VivaWorkbench {
    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let gpu_badge = self
            .hardware
            .as_ref()
            .map(|h| format!("{} · CoreAI", h.metal_device))
            .unwrap_or_else(|| "Apple Silicon · CoreAI".to_string());

        div()
            .h(px(48.0))
            .px_4()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .bg(rgb(0x0F131D))
            .border_b_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .flex_shrink_0()
                            .px_2p5()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(0x0284C7))
                            .text_color(rgb(0xFFFFFF))
                            .text_xs()
                            .child("VIVA STUDIO"),
                    )
                    .child(
                        div()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_color(rgb(0xF8FAFC))
                            .child(SharedString::from(self.doc.title.clone())),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .whitespace_nowrap()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(rgb(0x172554))
                            .text_color(rgb(0x7DD3FC))
                            .text_xs()
                            .child(SharedString::from(gpu_badge)),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap_1p5()
                    .child(action_btn(
                        "btn-magnet",
                        "磁吸",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.doc.apply_main_track_magnet();
                            this.commit_doc("执行主轨磁吸紧凑对齐");
                            cx.notify();
                        }),
                    ))
                    .child(action_btn(
                        "btn-qa",
                        "质检",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_timeline_qa(cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-undo",
                        "撤销",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.undo_revision(cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-redo",
                        "重做",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.redo_revision(cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-fcpxml",
                        "FCPXML",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Fcpxml, "viva-sequence.fcpxml", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-otio",
                        "OTIO",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Otio, "viva-sequence.otio", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-jy",
                        "剪映",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Jianying, "viva-jianying-draft", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-mp4",
                        "导出 MP4",
                        0x0369A1,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                        }),
                    )),
            )
    }

    fn render_center_stage(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tc = format_smpte(self.playhead_sec, self.doc.fps);
        let total_tc = format_smpte(self.doc.duration, self.doc.fps);
        let (pw, ph) = preview_dimensions_for_doc(&self.doc);

        // Multi-Sequence Switcher Header Bar (`source/flova.html`)
        let mut seq_tabs = div()
            .id("seq-tabs-scroll")
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap_1()
            .overflow_x_scroll();
        for seq in &self.sequences {
            let sid = seq.id.clone();
            let active = seq.is_default;
            let label = if active {
                format!("{} ({}×{})", seq.name, self.doc.width, self.doc.height)
            } else {
                seq.name.clone()
            };
            seq_tabs = seq_tabs.child(
                div()
                    .id(SharedString::from(format!("seq-tab-{}", seq.id)))
                    .flex_shrink_0()
                    .whitespace_nowrap()
                    .px_2p5()
                    .py_0p5()
                    .rounded_sm()
                    .cursor_pointer()
                    .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                    .border_1()
                    .border_color(rgb(if active { 0x38BDF8 } else { 0x1E293B }))
                    .hover(|s| s.opacity(0.9))
                    .text_xs()
                    .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            if !active {
                                this.switch_sequence(&sid, cx);
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .child(SharedString::from(label)),
            );
        }

        let seq_bar = div()
            .h(px(34.0))
            .px_3()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .bg(rgb(0x0D111A))
            .border_b_1()
            .border_color(rgb(0x1E293B))
            .child(seq_tabs)
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(action_btn(
                        "btn-new-seq-9-16",
                        "＋ 新序列 9:16",
                        0x161E2E,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.create_quick_sequence(true, cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-new-seq-16-9",
                        "＋ 新序列 16:9",
                        0x161E2E,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.create_quick_sequence(false, cx);
                        }),
                    )),
            );

        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(seq_bar)
            // Top: Route-C Metal Preview Monitor (aspect-adaptive)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .bg(rgb(0x07090E))
                    .child(
                        div()
                            .w(px(pw as f32))
                            .h(px(ph as f32))
                            .max_w_full()
                            .rounded_lg()
                            .overflow_hidden()
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .bg(rgb(0x000000))
                            .child(
                                img(Arc::clone(&self.preview_image))
                                    .size_full()
                                    .object_fit(ObjectFit::Contain),
                            ),
                    )
                    // Transport Controls
                    .child(
                        div()
                            .mt_2()
                            .px_3()
                            .py_1p5()
                            .max_w_full()
                            .rounded_md()
                            .bg(rgb(0x111622))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap_1p5()
                            .child(action_btn(
                                "tr-zero",
                                "⏮",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.stop_playback();
                                    this.playhead_sec = 0.0;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "tr-frame-b",
                                "-1帧",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = -1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-play",
                                if self.is_playing {
                                    "⏸ 暂停"
                                } else {
                                    "▶ 播放"
                                },
                                0x0284C7,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.toggle_playback(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-frame-f",
                                "+1帧",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = 1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-split",
                                "✂ 分割",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.split_selected_at_playhead(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-del",
                                "🗑 删除",
                                0x7F1D1D,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.delete_selected_clip(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-safe",
                                "安全区",
                                if self.show_safe_zones {
                                    0x0369A1
                                } else {
                                    0x1E293B
                                },
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.show_safe_zones = !this.show_safe_zones;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .ml_1()
                                    .flex_shrink_0()
                                    .font_family("Menlo")
                                    .text_xs()
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!("{tc} / {total_tc}")),
                            ),
                    ),
            )
            // Bottom: Interactive Multi-Track Magnetic Timeline
            .child(self.render_timeline_panel(cx))
    }

    fn render_right_panel(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(368.0))
            .flex_shrink_0()
            .h_full()
            .flex()
            .flex_col()
            .bg(rgb(0x0D111A))
            .border_l_1()
            .border_color(rgb(0x1E293B))
            .child(self.render_clip_inspector(cx))
            .child(self.render_acp_chat_panel(window, cx))
    }

    fn render_status_footer(&self) -> impl IntoElement {
        div()
            .h(px(28.0))
            .px_4()
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .bg(rgb(0x0B0E17))
            .border_t_1()
            .border_color(rgb(0x1E293B))
            .text_xs()
            .text_color(rgb(0x94A3B8))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .truncate()
                    .child(SharedString::from(self.status_banner.clone())),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .font_family("Menlo")
                    .child(SharedString::from(format!(
                        "Bundle: {}",
                        &self.doc.seal_bundle_hash()[..20]
                    ))),
            )
    }
}

pub fn rgba_frame_to_gpui_image(frame: &viva_effects::RgbaFrame) -> Arc<RenderImage> {
    let bgra = frame.to_bgra_bytes();
    let buf = RgbaImage::from_raw(frame.width, frame.height, bgra)
        .expect("Valid BGRA dimensions for GPUI RenderImage");
    Arc::new(RenderImage::new(smallvec![Frame::new(buf)]))
}

pub(crate) fn action_btn<F>(
    id: &'static str,
    label: &'static str,
    bg_hex: u32,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .flex_shrink_0()
        .whitespace_nowrap()
        .px_2p5()
        .py_1()
        .rounded_md()
        .cursor_pointer()
        .bg(rgb(bg_hex))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(0xF8FAFC))
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(label)
}

pub(crate) fn tab_btn<F>(
    id: &'static str,
    label: &'static str,
    active: bool,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .flex_shrink_0()
        .whitespace_nowrap()
        .px_2()
        .py_1()
        .rounded_md()
        .cursor_pointer()
        .bg(rgb(if active { 0x0284C7 } else { 0x131926 }))
        .border_1()
        .border_color(rgb(if active { 0x38BDF8 } else { 0x1E293B }))
        .hover(|s| {
            if active {
                s.opacity(0.95)
            } else {
                s.bg(rgb(0x1E293B)).text_color(rgb(0xE2E8F0))
            }
        })
        .text_xs()
        .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_composer::{
        ChatComposerState, ChatMessageRole, PersistentAcpBridge, effect_search_offset_to_utf16,
        effect_search_range_to_utf16, effect_search_replace_and_mark_text_in_utf16_range,
        effect_search_replace_text_in_utf16_range, effect_search_text_for_utf16_range,
        resolve_viva_cli_binary_with_env,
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
        chat.insert_str("给主镜头加颗粒");
        chat.move_left();
        chat.move_left();
        chat.insert_str("胶片");
        assert_eq!(chat.input_text, "给主镜头加胶片颗粒");
        chat.backspace();
        assert_eq!(chat.input_text, "给主镜头加胶颗粒");
        chat.move_end();
        chat.insert_str(" !!");
        let prompt = chat.take_prompt().expect("non-empty prompt");
        assert_eq!(prompt, "给主镜头加胶颗粒 !!");
        assert!(chat.input_text.is_empty());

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
        let assistant = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::Assistant)
            .unwrap();
        assert_eq!(assistant.body, "正在分析时间线完成。");
        assert!(assistant.streaming);

        chat.finish_assistant_stream(&AcpPromptResult {
            agent_name: "fx".into(),
            agent_version: "0.0.21".into(),
            session_id: "sess_1".into(),
            reply_text: "正在分析时间线完成。".into(),
            stop_reason: "end_turn".into(),
        });
        let assistant_done = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::Assistant)
            .unwrap();
        assert!(!assistant_done.streaming);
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
    fn chat_composer_ime_utf8_utf16_preedit_commit_and_enter_guard() {
        let mut chat = ChatComposerState::new(vec![]);
        // Mix ASCII, 3-byte CJK, and 4-byte surrogate-pair emoji ("🎬" = 4 UTF-8 bytes, 2 UTF-16 code units)
        chat.insert_str("剪辑🎬");
        assert_eq!(chat.input_text, "剪辑🎬");
        assert_eq!(chat.text_length_utf16(), 4); // '剪'(1) + '辑'(1) + '🎬'(2)
        assert_eq!(chat.offset_to_utf16(3), 1);
        assert_eq!(chat.offset_to_utf16(6), 2);
        assert_eq!(chat.offset_to_utf16(10), 4);
        assert_eq!(chat.offset_from_utf16(2), 6);
        assert_eq!(chat.offset_from_utf16(4), 10);
        assert_eq!(chat.range_to_utf16(&(3..10)), 1..4);
        assert_eq!(chat.range_from_utf16(&(1..4)), 3..10);
        assert!(chat.should_submit_on_enter());

        // Start Chinese Pinyin IME preedit via replace_and_mark_text_in_utf16_range
        chat.replace_and_mark_text_in_utf16_range(None, "zhuan'chang", Some(11..11));
        assert_eq!(chat.input_text, "剪辑🎬zhuan'chang");
        assert_eq!(chat.marked_range, Some(10..21));
        assert_eq!(chat.marked_utf16_range(), Some(4..15));
        assert_eq!(chat.selected_range, 21..21);
        // Enter MUST NOT submit while IME preedit marked_range is active!
        assert!(!chat.should_submit_on_enter());

        // IME updates preedit candidate in-place (range=None replaces active marked_range)
        chat.replace_and_mark_text_in_utf16_range(None, "转场", Some(0..2));
        assert_eq!(chat.input_text, "剪辑🎬转场");
        assert_eq!(chat.marked_range, Some(10..16));
        assert_eq!(chat.selected_range, 10..16);
        assert!(!chat.should_submit_on_enter());

        // Commit final IME text containing newline -> \r/\n filtered into spaces, marked_range cleared
        chat.replace_text_in_utf16_range(None, "转场\r\n特效");
        assert_eq!(chat.input_text, "剪辑🎬转场 特效");
        assert_eq!(chat.marked_range, None);
        assert_eq!(
            chat.selected_range,
            chat.input_text.len()..chat.input_text.len()
        );
        assert!(chat.should_submit_on_enter());

        // Verify text_for_utf16_range extracts exact UTF-16 slice across emoji boundary
        let (adj, slice) = chat.text_for_utf16_range(1..6);
        assert_eq!(adj, 1..6);
        assert_eq!(slice, "辑🎬转场");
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

        // Native macOS application menus contain all 4 required top-level menus
        let menus = build_macos_menus();
        let names: Vec<&str> = menus.iter().map(|m| m.name.as_ref()).collect();
        assert_eq!(names, vec!["Viva", "文件", "编辑", "视图"]);
        assert!(!build_macos_keybindings().is_empty());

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

        // 4. `#fx-search-input` UTF-16 Chinese IME `replace_and_mark_text_in_range` + commit
        let mut query = String::new();
        let mut cursor = 0_usize;
        let mut marked: Option<Range<usize>> = None;

        // Commit ASCII + emoji prefix ("fx🎨" -> UTF-8: 6 bytes, UTF-16: 4 code units)
        effect_search_replace_text_in_utf16_range(
            &mut query,
            &mut cursor,
            &mut marked,
            None,
            "fx🎨",
        );
        assert_eq!(query, "fx🎨");
        assert_eq!(effect_search_offset_to_utf16(&query, cursor), 4);
        assert_eq!(marked, None);

        // Start Chinese Pinyin IME preedit ("mo'hu")
        effect_search_replace_and_mark_text_in_utf16_range(
            &mut query,
            &mut cursor,
            &mut marked,
            None,
            "mo'hu",
            Some(5..5),
        );
        assert_eq!(query, "fx🎨mo'hu");
        assert_eq!(marked, Some(6..11));
        assert_eq!(
            effect_search_range_to_utf16(&query, marked.as_ref().unwrap()),
            4..9
        );

        // Commit Chinese candidate ("模糊") replacing active marked preedit span
        effect_search_replace_text_in_utf16_range(
            &mut query,
            &mut cursor,
            &mut marked,
            None,
            "模糊",
        );
        assert_eq!(query, "fx🎨模糊");
        assert_eq!(marked, None);
        assert_eq!(effect_search_offset_to_utf16(&query, cursor), 6); // 2 + 2 + 2 UTF-16 units
        let (adj, slice) = effect_search_text_for_utf16_range(&query, 4..6);
        assert_eq!(adj, 4..6);
        assert_eq!(slice, "模糊");

        // Verify Chinese query filters 328-effect catalog cleanly
        let zh_hits: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_search(m, EffectFilter::All, "模糊"))
            .collect();
        assert!(
            !zh_hits.is_empty(),
            "Chinese IME search '模糊' must match blur effects in catalog"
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
}
