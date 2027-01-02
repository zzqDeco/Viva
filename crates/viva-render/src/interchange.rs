//! Native macOS `AVAssetWriter` / `VideoToolbox` MP4/MOV/ProRes 4444 Alpha/WAV/PNG/SRT/VTT
//! Exporter (zero runtime `ffmpeg`) & Editable NLE Project Interchange (`Final Cut Pro FCPXML 1.11`,
//! `Adobe Premiere Pro / FCP7 xmeml v5`, `DaVinci Resolve OpenTimelineIO`, `Jianying Pro Draft`).

use crate::audio_mixer::{mix_timeline_audio, render_timeline_audio_wav};
use crate::compositor::{
    CompositorOptions, MAX_SUBTIMELINE_DEPTH, RouteCCompositor,
    apply_parent_variables_to_subtimeline, resolve_subtimeline_path, save_frame_png,
};
use crate::video_decoder::{integrate_speed_curve, resolve_media_path};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use viva_apple_sys::{NativeVideoCodec, encode_video_avassetwriter, probe_media_file};
use viva_timeline::{Clip, ClipKind, ComponentBackend, TimelineDocument, Track, TransitionItem};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Mp4,
    Mov,
    #[serde(rename = "mov-alpha", alias = "movalpha", alias = "prores4444")]
    MovAlpha,
    Wav,
    Png,
    Srt,
    Vtt,
    Fcpxml,
    PremiereXml,
    Otio,
    Jianying,
}

impl ExportFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "mov-alpha" | "prores4444" | "prores-4444" | "mov_alpha" | "movalpha" => {
                Some(Self::MovAlpha)
            }
            "wav" => Some(Self::Wav),
            "png" => Some(Self::Png),
            "srt" => Some(Self::Srt),
            "vtt" => Some(Self::Vtt),
            "fcpxml" => Some(Self::Fcpxml),
            "xmeml" | "premiere" | "premierexml" | "xml" => Some(Self::PremiereXml),
            "otio" => Some(Self::Otio),
            "jianying" | "capcut" => Some(Self::Jianying),
            _ => None,
        }
    }
}

/// Alpha channel encoding convention for transparent ProRes 4444 `.mov` exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlphaExportMode {
    #[serde(alias = "Straight")]
    Straight,
    #[serde(alias = "Premultiplied")]
    Premultiplied,
}

/// Video codec selection for configured native `AVAssetWriter` exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportVideoCodec {
    H264,
    Hevc,
    ProRes422,
    ProRes4444Alpha,
}

/// Output resolution preset for configured sequence exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportResolutionPreset {
    MatchSequence,
    Hd720p,
    Fhd1080p,
    Uhd4k,
}

impl ExportResolutionPreset {
    /// Resolve even output `(width, height)` clamped to `>= 32×18` while preserving
    /// sequence aspect ratio for preset targets (`720` / `1080` / `2160` short edge).
    pub fn resolve_dimensions(self, seq_w: u32, seq_h: u32) -> (u32, u32) {
        let round_even = |v: u32, min_even: u32| -> u32 {
            let even = (v.saturating_add(1) / 2).saturating_mul(2);
            even.max(min_even)
        };
        let target_short = match self {
            Self::MatchSequence => {
                return (round_even(seq_w, 32), round_even(seq_h, 18));
            }
            Self::Hd720p => 720u32,
            Self::Fhd1080p => 1080u32,
            Self::Uhd4k => 2160u32,
        };

        let safe_w = seq_w.max(1) as f64;
        let safe_h = seq_h.max(1) as f64;
        let round_even_f64 = |v: f64, min_even: u32| -> u32 {
            let even = ((v / 2.0).round().max(1.0) as u32).saturating_mul(2);
            even.max(min_even)
        };

        if seq_w >= seq_h {
            let h = round_even(target_short, 18);
            let w = round_even_f64(target_short as f64 * (safe_w / safe_h), 32);
            (w, h)
        } else {
            let w = round_even(target_short, 32);
            let h = round_even_f64(target_short as f64 * (safe_h / safe_w), 18);
            (w, h)
        }
    }
}

/// Output frame-rate preset for configured sequence exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFpsPreset {
    MatchSequence,
    Fps24,
    Fps30,
    Fps60,
}

impl ExportFpsPreset {
    /// Resolve concrete output FPS (always `>= 1`).
    pub fn resolve_fps(self, seq_fps: u32) -> u32 {
        match self {
            Self::MatchSequence => seq_fps.max(1),
            Self::Fps24 => 24,
            Self::Fps30 => 30,
            Self::Fps60 => 60,
        }
    }
}

/// Determinate progress snapshot reported during [`export_sequence_configured`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportProgress {
    pub completed_frames: usize,
    pub total_frames: usize,
}

impl ExportProgress {
    /// Progress fraction clamped to `0.0..=1.0`.
    pub fn fraction(self) -> f32 {
        if self.total_frames == 0 {
            0.0
        } else {
            (self.completed_frames as f32 / self.total_frames as f32).clamp(0.0, 1.0)
        }
    }
}

/// Full configuration for [`export_sequence_configured`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportJobConfig {
    pub format: ExportFormat,
    pub destination: PathBuf,
    pub resolution: ExportResolutionPreset,
    pub codec: ExportVideoCodec,
    pub fps: ExportFpsPreset,
    pub burn_subtitles: bool,
    pub export_srt_sidecar: bool,
}

/// Result returned by [`export_sequence_configured`], including optional `.srt` sidecar output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportConfiguredOutcome {
    pub primary: ExportOutcome,
    pub srt_sidecar_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportOutcome {
    pub format: ExportFormat,
    pub output_path: PathBuf,
    pub bundle_hash: String,
    pub warnings: Vec<String>,
}

/// Exports `doc` according to `config` with live frame progress callbacks, cooperative
/// cancellation cleanup, explicit codec/resolution/FPS overrides, and optional `.srt` sidecar.
pub fn export_sequence_configured(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    config: &ExportJobConfig,
    project_root: Option<&Path>,
    cancel_flag: Option<&AtomicBool>,
    on_progress: &mut dyn FnMut(ExportProgress),
) -> Result<ExportConfiguredOutcome> {
    let export_started = std::time::Instant::now();
    tracing::info!(
        format = ?config.format,
        codec = ?config.codec,
        resolution = ?config.resolution,
        fps = ?config.fps,
        destination = %config.destination.display(),
        "Starting configured sequence export"
    );
    if cancel_flag.is_some_and(|f| f.load(AtomicOrdering::Relaxed)) {
        tracing::info!(destination = %config.destination.display(), "Export cancelled before start");
        bail!("Export cancelled");
    }

    if let Some(parent) = config.destination.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut primary = match config.format {
        ExportFormat::Mp4 | ExportFormat::Mov | ExportFormat::MovAlpha => {
            let (w, h) = config.resolution.resolve_dimensions(doc.width, doc.height);
            let fps = config.fps.resolve_fps(doc.fps).max(1);
            let mut export_doc = doc.clone();
            export_doc.width = w;
            export_doc.height = h;
            export_doc.fps = fps;

            let codec = if config.format == ExportFormat::MovAlpha {
                NativeVideoCodec::ProRes4444StraightAlpha
            } else {
                match config.codec {
                    ExportVideoCodec::H264 => NativeVideoCodec::H264,
                    ExportVideoCodec::Hevc => NativeVideoCodec::Hevc,
                    ExportVideoCodec::ProRes422 => NativeVideoCodec::ProRes422,
                    ExportVideoCodec::ProRes4444Alpha => NativeVideoCodec::ProRes4444StraightAlpha,
                }
            };
            let is_alpha = matches!(
                codec,
                NativeVideoCodec::ProRes4444Alpha | NativeVideoCodec::ProRes4444StraightAlpha
            );

            let total_frames = ((export_doc.duration * fps as f64).ceil() as usize).max(1);
            let audio_mix = mix_timeline_audio(&export_doc, project_root)?;
            let stereo_f32 = if audio_mix.active_clips_mixed > 0 {
                flatten_stereo_48k(&audio_mix.samples)
            } else {
                Vec::new()
            };

            if cancel_flag.is_some_and(|f| f.load(AtomicOrdering::Relaxed)) {
                bail!("Export cancelled");
            }

            let opts = CompositorOptions {
                width: w,
                height: h,
                show_safe_zones: false,
                project_root: project_root.map(Path::to_path_buf),
            };

            let mut was_cancelled = false;
            let frame_bytes = (w as usize) * (h as usize) * 4;
            let encode_result = encode_video_avassetwriter(
                &config.destination,
                codec,
                w,
                h,
                fps,
                total_frames,
                &stereo_f32,
                &mut |frame_idx| {
                    if was_cancelled || cancel_flag.is_some_and(|f| f.load(AtomicOrdering::Relaxed))
                    {
                        was_cancelled = true;
                        return vec![0u8; frame_bytes];
                    }
                    let t = frame_idx as f64 / fps as f64;
                    let frame = compositor.render_frame_ext(
                        &export_doc,
                        t,
                        &opts,
                        config.burn_subtitles,
                        is_alpha,
                    );
                    on_progress(ExportProgress {
                        completed_frames: frame_idx + 1,
                        total_frames,
                    });
                    frame.data
                },
            );

            if was_cancelled || cancel_flag.is_some_and(|f| f.load(AtomicOrdering::Relaxed)) {
                let _ = fs::remove_file(&config.destination);
                bail!("Export cancelled");
            }
            encode_result?;

            ExportOutcome {
                format: config.format,
                output_path: config.destination.clone(),
                bundle_hash: doc.seal_bundle_hash(),
                warnings: Vec::new(),
            }
        }
        ExportFormat::Fcpxml
        | ExportFormat::Otio
        | ExportFormat::PremiereXml
        | ExportFormat::Jianying
        | ExportFormat::Wav
        | ExportFormat::Srt
        | ExportFormat::Vtt
        | ExportFormat::Png => {
            let outcome = export_sequence_with_options(
                compositor,
                doc,
                config.format,
                &config.destination,
                project_root,
                config.burn_subtitles,
            )?;
            on_progress(ExportProgress {
                completed_frames: 1,
                total_frames: 1,
            });
            outcome
        }
    };

    let mut srt_sidecar_path = None;
    if config.export_srt_sidecar
        && config.format != ExportFormat::Srt
        && config.format != ExportFormat::Vtt
    {
        let srt_path = if config.format == ExportFormat::Jianying {
            config.destination.join("subtitles.srt")
        } else {
            config.destination.with_extension("srt")
        };
        match export_subtitles_with_root(doc, ExportFormat::Srt, &srt_path, project_root) {
            Ok(_) => {
                srt_sidecar_path = Some(srt_path);
            }
            Err(e) => {
                primary
                    .warnings
                    .push(format!("subtitle sidecar (.srt) skipped: {e}"));
            }
        }
    }

    tracing::info!(
        format = ?primary.format,
        output_path = %primary.output_path.display(),
        has_srt = srt_sidecar_path.is_some(),
        warnings = primary.warnings.len(),
        elapsed_ms = export_started.elapsed().as_millis() as u64,
        "Configured sequence export completed"
    );

    Ok(ExportConfiguredOutcome {
        primary,
        srt_sidecar_path,
    })
}

pub fn export_sequence(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    format: ExportFormat,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<ExportOutcome> {
    export_sequence_with_options(compositor, doc, format, destination, project_root, true)
}

/// Extended sequence export supporting explicit ADR-095 `burn_subtitles` control.
pub fn export_sequence_with_options(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    format: ExportFormat,
    destination: &Path,
    project_root: Option<&Path>,
    burn_subtitles: bool,
) -> Result<ExportOutcome> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    let mut warnings = Vec::new();

    match format {
        ExportFormat::Png => {
            let opts = CompositorOptions {
                width: doc.width,
                height: doc.height,
                show_safe_zones: false,
                project_root: project_root.map(Path::to_path_buf),
            };
            let frame = compositor.render_frame_ext(
                doc,
                0.5_f64.min(doc.duration * 0.5),
                &opts,
                burn_subtitles,
                false,
            );
            save_frame_png(&frame, destination)?;
        }
        ExportFormat::Wav => {
            let metrics = render_timeline_audio_wav(doc, destination, project_root)?;
            if metrics.active_clips_mixed == 0 {
                warnings.push(
                    "audio: no on-disk audio clips resolved; exported 48kHz stereo silent WAV"
                        .into(),
                );
            }
        }
        ExportFormat::Srt | ExportFormat::Vtt => {
            return export_subtitles_with_root(doc, format, destination, project_root);
        }
        ExportFormat::Fcpxml => {
            fs::write(
                destination,
                render_fcpxml_1_11(doc, project_root, &mut warnings),
            )?;
        }
        ExportFormat::PremiereXml => {
            fs::write(
                destination,
                render_premiere_xmeml(doc, project_root, &mut warnings),
            )?;
        }
        ExportFormat::Otio => {
            fs::write(
                destination,
                render_otio_json(doc, project_root, &mut warnings)?,
            )?;
        }
        ExportFormat::Jianying => {
            fs::create_dir_all(destination)?;
            let content = render_jianying_draft_json(doc, project_root, &mut warnings)?;
            fs::write(destination.join("draft_content.json"), content)?;
            let meta = serde_json::json!({
                "draft_id": bundle_hash,
                "draft_name": doc.title,
                "draft_fold_path": destination.to_string_lossy(),
                "tm_duration": (doc.duration * 1_000_000.0).round() as i64,
                "generator": "Viva macOS Native Workbench"
            });
            fs::write(
                destination.join("draft_meta_info.json"),
                serde_json::to_vec_pretty(&meta)?,
            )?;
        }
        ExportFormat::Mp4 | ExportFormat::Mov => {
            encode_video_videotoolbox(
                compositor,
                doc,
                format,
                destination,
                project_root,
                burn_subtitles,
            )?;
        }
        ExportFormat::MovAlpha => {
            return export_transparent_mov(
                compositor,
                doc,
                destination,
                AlphaExportMode::Straight,
                burn_subtitles,
                project_root,
            );
        }
    }

    Ok(ExportOutcome {
        format,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings,
    })
}

/// Exports timeline captions as SubRip (`.srt`) or WebVTT (`.vtt`).
///
/// Enforces the ADR-095 `FC3012` SRT safety guard: cues containing paired `<...>` angle brackets
/// are refused for `.srt` (since players strip them as markup) and directed to `.vtt`.
pub fn export_subtitles(
    doc: &TimelineDocument,
    format: ExportFormat,
    destination: &Path,
) -> Result<ExportOutcome> {
    export_subtitles_with_root(doc, format, destination, None)
}

/// Like [`export_subtitles`], expanding nested `ComponentBackend::Timeline` sub-compositions
/// resolved under `project_root` (applying parent `variables` templating) before extracting cues.
pub fn export_subtitles_with_root(
    doc: &TimelineDocument,
    format: ExportFormat,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<ExportOutcome> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    match format {
        ExportFormat::Srt => {
            fs::write(destination, render_subtitles_srt(doc, project_root)?)?;
        }
        ExportFormat::Vtt => {
            fs::write(destination, render_subtitles_vtt(doc, project_root))?;
        }
        other => {
            bail!(
                "export_subtitles only supports ExportFormat::Srt or ExportFormat::Vtt (got {other:?})"
            );
        }
    }
    Ok(ExportOutcome {
        format,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings: Vec::new(),
    })
}

fn flatten_stereo_48k(samples: &[[f32; 2]]) -> Vec<f32> {
    let mut flat = Vec::with_capacity(samples.len().saturating_mul(2));
    for &[l, r] in samples {
        flat.push(l.clamp(-1.0, 1.0));
        flat.push(r.clamp(-1.0, 1.0));
    }
    flat
}

/// Exports `doc` as a transparent-alpha Apple ProRes 4444 (`.mov`) video using 100% native macOS
/// `AVAssetWriter` (`NativeVideoCodec::ProRes4444Alpha` for premultiplied alpha and
/// `NativeVideoCodec::ProRes4444StraightAlpha` for straight alpha, zero `ffmpeg`), honoring
/// straight vs premultiplied alpha without double-premultiplication and ADR-095 subtitle burn-in.
pub fn export_transparent_mov(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    output_path: &Path,
    alpha_mode: AlphaExportMode,
    burn_subtitles: bool,
    project_root: Option<&Path>,
) -> Result<ExportOutcome> {
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    let w = (doc.width / 2).max(32) * 2;
    let h = (doc.height / 2).max(18) * 2;
    let fps = doc.fps.max(1);
    let total_frames = ((doc.duration * fps as f64).ceil() as usize).max(1);

    let audio_mix = mix_timeline_audio(doc, project_root)?;
    let stereo_f32 = if audio_mix.active_clips_mixed > 0 {
        flatten_stereo_48k(&audio_mix.samples)
    } else {
        Vec::new()
    };

    let opts = CompositorOptions {
        width: w,
        height: h,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    let codec = match alpha_mode {
        AlphaExportMode::Premultiplied => NativeVideoCodec::ProRes4444Alpha,
        AlphaExportMode::Straight => NativeVideoCodec::ProRes4444StraightAlpha,
    };

    encode_video_avassetwriter(
        output_path,
        codec,
        w,
        h,
        fps,
        total_frames,
        &stereo_f32,
        &mut |frame_idx| {
            let t = frame_idx as f64 / fps as f64;
            compositor
                .render_frame_ext(doc, t, &opts, burn_subtitles, true)
                .data
        },
    )?;

    Ok(ExportOutcome {
        format: ExportFormat::MovAlpha,
        output_path: output_path.to_path_buf(),
        bundle_hash,
        warnings: Vec::new(),
    })
}

/// Converts straight RGBA8 pixels into premultiplied RGBA8 in place.
pub fn premultiply_rgba_in_place(data: &mut [u8]) {
    for px in data.as_chunks_mut::<4>().0 {
        let a = px[3] as u16;
        px[0] = ((px[0] as u16 * a + 127) / 255) as u8;
        px[1] = ((px[1] as u16 * a + 127) / 255) as u8;
        px[2] = ((px[2] as u16 * a + 127) / 255) as u8;
    }
}

/// Exports the mixed 48kHz 16-bit stereo audio track of `doc` to a standalone WAV file.
pub fn export_audio_wav(
    doc: &TimelineDocument,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<ExportOutcome> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    let mut warnings = Vec::new();
    let metrics = render_timeline_audio_wav(doc, destination, project_root)?;
    if metrics.active_clips_mixed == 0 {
        warnings.push(
            "audio: no on-disk audio clips resolved; exported 48kHz stereo silent WAV".into(),
        );
    }
    Ok(ExportOutcome {
        format: ExportFormat::Wav,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings,
    })
}

/// Exports `doc` as an Adobe Premiere Pro / Final Cut Pro 7 `<xmeml version="5">` XML file.
pub fn export_premiere_xml(doc: &TimelineDocument, destination: &Path) -> Result<ExportOutcome> {
    export_premiere_xml_with_root(doc, destination, None)
}

/// Like [`export_premiere_xml`], resolving `@project/...` media paths relative to `project_root`
/// and probing on-disk source durations via `AVURLAsset`.
pub fn export_premiere_xml_with_root(
    doc: &TimelineDocument,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<ExportOutcome> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    let mut warnings = Vec::new();
    let xml = render_premiere_xmeml(doc, project_root, &mut warnings);
    fs::write(destination, xml)?;
    Ok(ExportOutcome {
        format: ExportFormat::PremiereXml,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings,
    })
}

fn encode_video_videotoolbox(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    format: ExportFormat,
    destination: &Path,
    project_root: Option<&Path>,
    burn_subtitles: bool,
) -> Result<()> {
    let w = (doc.width / 2).max(32) * 2;
    let h = (doc.height / 2).max(18) * 2;
    let fps = doc.fps.max(1);
    let total_frames = ((doc.duration * fps as f64).ceil() as usize).max(1);

    // Pre-mix 48kHz stereo audio track directly into interleaved f32 (zero temp WAV, zero ffmpeg!)
    let audio_mix = mix_timeline_audio(doc, project_root)?;
    let stereo_f32 = if audio_mix.active_clips_mixed > 0 {
        flatten_stereo_48k(&audio_mix.samples)
    } else {
        Vec::new()
    };

    let codec = match format {
        ExportFormat::Mov => NativeVideoCodec::ProRes422,
        _ => {
            if destination
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
            {
                NativeVideoCodec::ProRes422
            } else {
                NativeVideoCodec::H264
            }
        }
    };

    let opts = CompositorOptions {
        width: w,
        height: h,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    encode_video_avassetwriter(
        destination,
        codec,
        w,
        h,
        fps,
        total_frames,
        &stereo_f32,
        &mut |frame_idx| {
            let t = frame_idx as f64 / fps as f64;
            compositor
                .render_frame_ext(doc, t, &opts, burn_subtitles, false)
                .data
        },
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpandedLaneKind {
    Visual,
    Component,
    Audio,
}

fn clips_overlap(a: &Clip, b: &Clip) -> bool {
    a.start < b.end() - 1e-6 && b.start < a.end() - 1e-6
}

fn child_consumed_source_duration_for_trim(child: &Clip, trim_sub_sec: f64) -> f64 {
    let dt = trim_sub_sec.max(0.0);
    if dt <= 0.0 {
        return 0.0;
    }
    if let Some(ref curve) = child.speed_curve {
        integrate_speed_curve(curve, dt)
    } else {
        dt * child.playback_rate.unwrap_or(1.0).abs().max(0.01)
    }
}

/// Recursively expands enabled `ComponentBackend::Timeline` sub-compositions resolved under
/// `project_root` into flattened, trimmed, parent-variable-templated clips placed on dedicated
/// non-overlapping lanes for editable NLE interchange (FCPXML, Premiere xmeml, OTIO, Jianying)
/// and subtitle extraction (SRT/VTT).
pub(crate) fn expand_timeline_subcompositions_for_interchange(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
) -> TimelineDocument {
    let Some(root) = project_root else {
        return doc.clone();
    };
    let visited = HashSet::new();
    expand_timeline_subcompositions_inner(doc, root, 0, &visited)
}

fn expand_timeline_subcompositions_inner(
    doc: &TimelineDocument,
    root: &Path,
    depth: usize,
    visited: &HashSet<PathBuf>,
) -> TimelineDocument {
    if depth >= MAX_SUBTIMELINE_DEPTH {
        return doc.clone();
    }
    let has_timeline_subcomp = doc.tracks.iter().any(|t| {
        !t.hidden
            && t.clips.iter().any(|c| {
                !c.disabled
                    && c.duration > 0.0
                    && matches!(
                        c.kind,
                        ClipKind::Component {
                            backend: ComponentBackend::Timeline,
                            ..
                        }
                    )
            })
    });
    if !has_timeline_subcomp {
        return doc.clone();
    }

    struct ExpandedLane {
        key: (String, ExpandedLaneKind, bool),
        track: Track,
    }

    let push_into_lane = |lanes: &mut Vec<ExpandedLane>,
                          parent_track: &Track,
                          sub_track: &Track,
                          kind: ExpandedLaneKind,
                          muted: bool,
                          mapped_clip: Clip| {
        let key = (sub_track.id.clone(), kind, muted);
        for lane in lanes.iter_mut() {
            if lane.key == key
                && !lane
                    .track
                    .clips
                    .iter()
                    .any(|existing| clips_overlap(existing, &mapped_clip))
            {
                lane.track.clips.push(mapped_clip);
                return;
            }
        }
        let lane_seq = lanes.len() + 1;
        let kind_tag = match kind {
            ExpandedLaneKind::Visual => "v",
            ExpandedLaneKind::Component => "c",
            ExpandedLaneKind::Audio => "a",
        };
        lanes.push(ExpandedLane {
            key,
            track: Track {
                id: format!(
                    "{}__sub__{}__{kind_tag}{lane_seq}",
                    parent_track.id, sub_track.id
                ),
                name: format!("{} / {}", parent_track.name, sub_track.name),
                hidden: false,
                muted,
                locked: parent_track.locked,
                duck_spans: Vec::new(),
                clips: vec![mapped_clip],
            },
        });
    };

    let mut out_visual_tracks: Vec<Track> = Vec::new();
    let mut out_audio_tracks: Vec<Track> = Vec::new();
    let mut any_expanded = false;

    for track in &doc.tracks {
        if track.hidden {
            out_visual_tracks.push(track.clone());
            continue;
        }

        let mut remaining_clips: Vec<Clip> = Vec::new();
        let mut visual_lanes: Vec<ExpandedLane> = Vec::new();
        let mut audio_lanes: Vec<ExpandedLane> = Vec::new();
        let mut track_had_expansion = false;

        for clip in &track.clips {
            if !clip.disabled
                && clip.duration > 0.0
                && let ClipKind::Component {
                    ref composition_src,
                    backend: ComponentBackend::Timeline,
                    playback_start,
                    ref variables,
                } = clip.kind
                && let Some(sub_path) = resolve_subtimeline_path(root, composition_src)
            {
                let canonical = fs::canonicalize(&sub_path).unwrap_or(sub_path);
                if !visited.contains(&canonical)
                    && let Ok(html_text) = fs::read_to_string(&canonical)
                    && let Ok(parsed_sub) = TimelineDocument::from_html(&html_text)
                {
                    let templated_sub =
                        apply_parent_variables_to_subtimeline(&parsed_sub, variables);
                    let mut next_visited = visited.clone();
                    next_visited.insert(canonical);
                    let expanded_sub = expand_timeline_subcompositions_inner(
                        &templated_sub,
                        root,
                        depth + 1,
                        &next_visited,
                    );

                    track_had_expansion = true;
                    any_expanded = true;

                    let consumed_dur = clip_consumed_source_duration(clip);
                    let win_start = playback_start.max(0.0);
                    let win_end = win_start + consumed_dur;
                    let parent_start = clip.start;
                    let parent_dur = clip.duration.max(0.0);
                    let parent_end = clip.end();
                    let time_scale = if consumed_dur > 1e-9 {
                        parent_dur / consumed_dur
                    } else {
                        1.0
                    };
                    let parent_rate = if time_scale > 1e-9 {
                        1.0 / time_scale
                    } else {
                        1.0
                    };

                    for sub_track in &expanded_sub.tracks {
                        if sub_track.hidden {
                            continue;
                        }
                        let eff_muted = track.muted || sub_track.muted;
                        for child in &sub_track.clips {
                            if child.disabled || child.duration <= 0.0 {
                                continue;
                            }
                            let trim_start = child.start.max(win_start);
                            let trim_end = child.end().min(win_end);
                            if trim_end <= trim_start + 1e-6 {
                                continue;
                            }
                            let head_trim_sub_sec = (trim_start - child.start).max(0.0);
                            let kept_sub_dur = (trim_end - trim_start).max(0.0);
                            let mapped_start = parent_start + (trim_start - win_start) * time_scale;
                            let mapped_dur = (kept_sub_dur * time_scale)
                                .min((parent_end - mapped_start).max(0.0));
                            if mapped_dur <= 1e-6 {
                                continue;
                            }

                            let mut mapped_clip = child.clone();
                            mapped_clip.id = format!("{}__sub__{}", clip.id, child.id);
                            mapped_clip.start = mapped_start;
                            mapped_clip.duration = mapped_dur;
                            mapped_clip.anchor_start = None;
                            mapped_clip.anchor_end = None;

                            if (time_scale - 1.0).abs() > 1e-4 {
                                let child_rate = mapped_clip.playback_rate.unwrap_or(1.0);
                                mapped_clip.playback_rate = Some(child_rate * parent_rate);
                            }

                            if let Some(p_vol) = clip.volume {
                                let c_vol = mapped_clip.volume.unwrap_or(1.0);
                                mapped_clip.volume = Some((c_vol * p_vol).max(0.0));
                            }

                            let skipped_src_sec =
                                child_consumed_source_duration_for_trim(child, head_trim_sub_sec);
                            let lane_kind = match &mut mapped_clip.kind {
                                ClipKind::Video {
                                    media_start, muted, ..
                                } => {
                                    if skipped_src_sec > 0.0 {
                                        *media_start = (*media_start + skipped_src_sec).max(0.0);
                                    }
                                    if eff_muted {
                                        *muted = true;
                                    }
                                    ExpandedLaneKind::Visual
                                }
                                ClipKind::Image { .. } => ExpandedLaneKind::Visual,
                                ClipKind::Audio { media_start, .. } => {
                                    if skipped_src_sec > 0.0 {
                                        *media_start = (*media_start + skipped_src_sec).max(0.0);
                                    }
                                    ExpandedLaneKind::Audio
                                }
                                ClipKind::Component { playback_start, .. } => {
                                    if skipped_src_sec > 0.0 {
                                        *playback_start =
                                            (*playback_start + skipped_src_sec).max(0.0);
                                    }
                                    ExpandedLaneKind::Component
                                }
                            };

                            if lane_kind == ExpandedLaneKind::Audio {
                                push_into_lane(
                                    &mut audio_lanes,
                                    track,
                                    sub_track,
                                    lane_kind,
                                    eff_muted,
                                    mapped_clip,
                                );
                            } else {
                                push_into_lane(
                                    &mut visual_lanes,
                                    track,
                                    sub_track,
                                    lane_kind,
                                    eff_muted,
                                    mapped_clip,
                                );
                            }
                        }
                    }
                    continue;
                }
            }
            remaining_clips.push(clip.clone());
        }

        for mut lane in visual_lanes {
            lane.track.clips.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out_visual_tracks.push(lane.track);
        }
        if !track_had_expansion || !remaining_clips.is_empty() {
            let mut kept = track.clone();
            kept.clips = remaining_clips;
            out_visual_tracks.push(kept);
        }
        for mut lane in audio_lanes {
            lane.track.clips.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out_audio_tracks.push(lane.track);
        }
    }

    if !any_expanded {
        return doc.clone();
    }

    let mut expanded_doc = doc.clone();
    out_visual_tracks.extend(out_audio_tracks);
    expanded_doc.tracks = out_visual_tracks;

    if let Some(ref mid) = expanded_doc.main_magnet_track_id
        && !expanded_doc.tracks.iter().any(|t| &t.id == mid)
    {
        expanded_doc.main_magnet_track_id = expanded_doc
            .tracks
            .iter()
            .rev()
            .find(|t| {
                t.clips.iter().any(|c| {
                    !c.disabled && matches!(c.kind, ClipKind::Video { .. } | ClipKind::Image { .. })
                })
            })
            .map(|t| t.id.clone());
    }

    expanded_doc
}

fn extract_caption_entries(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
) -> Vec<(f64, f64, String)> {
    let expanded = expand_timeline_subcompositions_for_interchange(doc, project_root);
    let mut rows = Vec::new();
    for track in &expanded.tracks {
        if track.hidden {
            continue;
        }
        for clip in &track.clips {
            if clip.disabled {
                continue;
            }
            if let ClipKind::Component { variables, .. } = &clip.kind
                && let Some(text) = variables.get("text").and_then(|v| v.as_str())
            {
                rows.push((clip.start, clip.end(), text.to_string()));
            }
        }
    }
    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    rows
}

fn has_paired_angle_brackets(text: &str) -> bool {
    if let Some(lt) = text.find('<') {
        text[lt + 1..].contains('>')
    } else {
        false
    }
}

fn escape_vtt_cue_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn render_subtitles_srt(doc: &TimelineDocument, project_root: Option<&Path>) -> Result<String> {
    let rows = extract_caption_entries(doc, project_root);
    let mut out = String::new();
    for (idx, (st, en, text)) in rows.iter().enumerate() {
        if has_paired_angle_brackets(text) {
            bail!(
                "FC3012: SRT export refuses caption text containing angle-bracket tags ('{}') because media players strip <...> as markup; export as WebVTT (.vtt) instead",
                text
            );
        }
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            idx + 1,
            fmt_srt_time(*st),
            fmt_srt_time(*en),
            text
        ));
    }
    Ok(out)
}

fn render_subtitles_vtt(doc: &TimelineDocument, project_root: Option<&Path>) -> String {
    let rows = extract_caption_entries(doc, project_root);
    let mut out = String::from("WEBVTT\n\n");
    for (st, en, text) in rows {
        out.push_str(&format!(
            "{} --> {}\n{}\n\n",
            fmt_srt_time(st).replace(',', "."),
            fmt_srt_time(en).replace(',', "."),
            escape_vtt_cue_text(&text)
        ));
    }
    out
}

fn fmt_srt_time(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn resolve_interchange_path(src: &str, project_root: Option<&Path>) -> String {
    if let Some(rel) = src.strip_prefix("@project/") {
        return project_root
            .map(|r| r.join(rel).to_string_lossy().into_owned())
            .unwrap_or_else(|| rel.to_string());
    }
    if let Some(resolved) = resolve_media_path(src, project_root) {
        return resolved.to_string_lossy().into_owned();
    }
    src.to_string()
}

fn to_fcpxml_file_url(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    let mut encoded = String::with_capacity(normalized.len() + 16);
    encoded.push_str("file://");
    if !normalized.starts_with('/') {
        encoded.push('/');
    }
    for byte in normalized.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                encoded.push(*byte as char);
            }
            other => {
                encoded.push_str(&format!("%{other:02X}"));
            }
        }
    }
    encoded
}

fn fmt_fcpxml_time(frames: i64, fps: u32) -> String {
    if frames == 0 {
        "0s".to_string()
    } else {
        format!("{frames}/{fps}s")
    }
}

fn component_display_text(
    variables: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Option<String> {
    for key in ["text", "title", "headline", "heading", "subtitle"] {
        if let Some(s) = variables
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(s.to_string());
        }
    }
    None
}

fn infer_fcpxml_audio_role(track_id: &str, track_name: &str) -> &'static str {
    let combined = format!(
        "{} {}",
        track_id.to_ascii_lowercase(),
        track_name.to_ascii_lowercase()
    );
    if combined.contains("bgm") || combined.contains("music") || combined.contains("score") {
        "music"
    } else if combined.contains("sfx") || combined.contains("effect") || combined.contains("foley")
    {
        "effects"
    } else {
        "dialogue"
    }
}

fn render_fcpxml_1_11(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> String {
    let expanded = expand_timeline_subcompositions_for_interchange(doc, project_root);
    let doc = &expanded;
    let fps = doc.fps.max(1);
    let fps_f = fps as f64;
    let seq_dur_frames = (doc.duration * fps_f).round().max(1.0) as i64;

    // 1. Choose primary spine track first so its assets receive the earliest resource IDs (`r2`, ...).
    let primary_track_idx: Option<usize> = doc
        .main_magnet_track_id
        .as_deref()
        .and_then(|mid| doc.tracks.iter().position(|t| t.id == mid))
        .or_else(|| {
            doc.tracks.iter().rposition(|t| {
                t.clips.iter().any(|c| {
                    !c.disabled && matches!(c.kind, ClipKind::Video { .. } | ClipKind::Image { .. })
                })
            })
        });

    // 2. Deduplicate all referenced media files into DTD-valid `<resources><asset .../>` entries.
    struct FcpxmlAssetEntry {
        id: String,
        name: String,
        src_url: String,
        dur_frames: i64,
        has_video: bool,
        has_audio: bool,
        is_still: bool,
        audio_channels: u32,
        audio_rate: u32,
    }

    let mut asset_map: HashMap<String, usize> = HashMap::new();
    let mut assets: Vec<FcpxmlAssetEntry> = Vec::new();
    let mut next_res_idx = 2usize; // r1 is <format id="r1">

    let mut register_asset = |src: &str,
                              clip: &Clip,
                              media_start: f64,
                              want_video: bool,
                              want_audio: bool,
                              is_still: bool|
     -> String {
        let resolved_str = resolve_interchange_path(src, project_root);
        let fallback_dur_f = if is_still {
            0
        } else {
            ((media_start.max(0.0) + clip_consumed_source_duration(clip)) * fps_f)
                .round()
                .max(1.0) as i64
        };

        if let Some(&idx) = asset_map.get(&resolved_str) {
            let entry = &mut assets[idx];
            entry.has_video |= want_video;
            entry.has_audio |= want_audio;
            if !entry.is_still {
                entry.dur_frames = entry.dur_frames.max(fallback_dur_f);
            }
            return entry.id.clone();
        }

        let id = format!("r{next_res_idx}");
        next_res_idx += 1;

        let mut dur_frames = fallback_dur_f;
        let mut has_video = want_video;
        let mut has_audio = want_audio;
        let mut audio_channels = 2u32;
        let mut audio_rate = 48_000u32;

        let p = Path::new(&resolved_str);
        if !is_still
            && p.exists()
            && let Ok(info) = probe_media_file(p)
        {
            if info.duration_sec.is_finite() && info.duration_sec > 0.0 {
                let probed_f = (info.duration_sec * fps_f).round().max(1.0) as i64;
                dur_frames = dur_frames.max(probed_f);
            }
            has_video = has_video || info.has_video;
            has_audio = has_audio || info.has_audio;
            if info.audio_channels > 0 {
                audio_channels = info.audio_channels;
            }
            if info.audio_sample_rate >= 8_000.0 {
                audio_rate = info.audio_sample_rate.round() as u32;
            }
        }

        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&resolved_str)
            .to_string();
        let src_url = to_fcpxml_file_url(&resolved_str);

        let idx = assets.len();
        assets.push(FcpxmlAssetEntry {
            id: id.clone(),
            name,
            src_url,
            dur_frames,
            has_video,
            has_audio,
            is_still,
            audio_channels,
            audio_rate,
        });
        asset_map.insert(resolved_str, idx);
        id
    };

    // Pre-register every media asset across all tracks (primary spine track first so main video gets r2)
    let mut has_titles = false;
    let mut clip_asset_refs: HashMap<String, String> = HashMap::new();
    let mut track_order: Vec<usize> = Vec::with_capacity(doc.tracks.len());
    if let Some(p_idx) = primary_track_idx {
        track_order.push(p_idx);
    }
    for idx in (0..doc.tracks.len()).rev() {
        if Some(idx) != primary_track_idx {
            track_order.push(idx);
        }
    }
    for t_idx in track_order {
        let track = &doc.tracks[t_idx];
        for clip in &track.clips {
            if clip.disabled {
                continue;
            }
            match &clip.kind {
                ClipKind::Video {
                    src,
                    media_start,
                    muted,
                } => {
                    let aid = register_asset(src, clip, *media_start, true, !*muted, false);
                    clip_asset_refs.insert(clip.id.clone(), aid);
                }
                ClipKind::Image { src } => {
                    let aid = register_asset(src, clip, 0.0, true, false, true);
                    clip_asset_refs.insert(clip.id.clone(), aid);
                }
                ClipKind::Audio { src, media_start } => {
                    let aid = register_asset(src, clip, *media_start, false, true, false);
                    clip_asset_refs.insert(clip.id.clone(), aid);
                }
                ClipKind::Component { .. } => {
                    has_titles = true;
                }
            }
        }
    }

    let title_fx_id = if has_titles {
        let id = format!("r{next_res_idx}");
        next_res_idx += 1;
        Some(id)
    } else {
        None
    };

    let mut transition_fx_ids: HashMap<String, (String, &'static str)> = HashMap::new();
    for tr in &doc.transitions {
        if !transition_fx_ids.contains_key(&tr.transition_type) {
            let id = format!("r{next_res_idx}");
            next_res_idx += 1;
            let (fx_name, _, _) = map_xmeml_video_transition(&tr.transition_type);
            transition_fx_ids.insert(tr.transition_type.clone(), (id, fx_name));
        }
    }

    // 3. Build primary spine nodes (each can hold attached lane clips & markers!)
    struct SpineItem {
        clip_id: Option<String>,
        offset_f: i64,
        start_f: i64,
        dur_f: i64,
        open_tag: String,
        close_tag: &'static str,
        attachments: Vec<String>,
    }

    let mut spine_items: Vec<SpineItem> = Vec::new();
    if let Some(p_idx) = primary_track_idx {
        let p_track = &doc.tracks[p_idx];
        let mut sorted_clips: Vec<&Clip> = p_track.clips.iter().filter(|c| !c.disabled).collect();
        sorted_clips.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut cursor_f = 0i64;
        for clip in sorted_clips {
            let clip_offset_f = (clip.start * fps_f).round().max(0.0) as i64;
            let clip_dur_f = (clip.duration * fps_f).round().max(1.0) as i64;

            if clip_offset_f > cursor_f {
                let gap_f = clip_offset_f - cursor_f;
                spine_items.push(SpineItem {
                    clip_id: None,
                    offset_f: cursor_f,
                    start_f: 0,
                    dur_f: gap_f,
                    open_tag: format!(
                        "            <gap name=\"Gap\" offset=\"{}\" start=\"0s\" duration=\"{}\">",
                        fmt_fcpxml_time(cursor_f, fps),
                        fmt_fcpxml_time(gap_f, fps),
                    ),
                    close_tag: "            </gap>\n",
                    attachments: Vec::new(),
                });
            }

            let name = xml_escape(clip.label.as_deref().unwrap_or(&clip.id));
            match &clip.kind {
                ClipKind::Video { media_start, .. } => {
                    let start_f = (media_start.max(0.0) * fps_f).round() as i64;
                    let ref_id = clip_asset_refs
                        .get(&clip.id)
                        .map(String::as_str)
                        .unwrap_or("r1");
                    spine_items.push(SpineItem {
                        clip_id: Some(clip.id.clone()),
                        offset_f: clip_offset_f,
                        start_f,
                        dur_f: clip_dur_f,
                        open_tag: format!(
                            "            <asset-clip ref=\"{ref_id}\" name=\"{name}\" offset=\"{}\" start=\"{}\" duration=\"{}\" format=\"r1\">",
                            fmt_fcpxml_time(clip_offset_f, fps),
                            fmt_fcpxml_time(start_f, fps),
                            fmt_fcpxml_time(clip_dur_f, fps),
                        ),
                        close_tag: "            </asset-clip>\n",
                        attachments: Vec::new(),
                    });
                    cursor_f = cursor_f.max(clip_offset_f + clip_dur_f);
                }
                ClipKind::Image { .. } => {
                    let ref_id = clip_asset_refs
                        .get(&clip.id)
                        .map(String::as_str)
                        .unwrap_or("r1");
                    spine_items.push(SpineItem {
                        clip_id: Some(clip.id.clone()),
                        offset_f: clip_offset_f,
                        start_f: 0,
                        dur_f: clip_dur_f,
                        open_tag: format!(
                            "            <video ref=\"{ref_id}\" name=\"{name}\" offset=\"{}\" start=\"0s\" duration=\"{}\">",
                            fmt_fcpxml_time(clip_offset_f, fps),
                            fmt_fcpxml_time(clip_dur_f, fps),
                        ),
                        close_tag: "            </video>\n",
                        attachments: Vec::new(),
                    });
                    cursor_f = cursor_f.max(clip_offset_f + clip_dur_f);
                }
                _ => {}
            }
        }
        if cursor_f < seq_dur_frames {
            let tail_gap = seq_dur_frames - cursor_f;
            spine_items.push(SpineItem {
                clip_id: None,
                offset_f: cursor_f,
                start_f: 0,
                dur_f: tail_gap,
                open_tag: format!(
                    "            <gap name=\"Gap\" offset=\"{}\" start=\"0s\" duration=\"{}\">",
                    fmt_fcpxml_time(cursor_f, fps),
                    fmt_fcpxml_time(tail_gap, fps),
                ),
                close_tag: "            </gap>\n",
                attachments: Vec::new(),
            });
        }
    }

    if spine_items.is_empty() {
        spine_items.push(SpineItem {
            clip_id: None,
            offset_f: 0,
            start_f: 0,
            dur_f: seq_dur_frames,
            open_tag: format!(
                "            <gap name=\"Gap\" offset=\"0s\" start=\"0s\" duration=\"{}\">",
                fmt_fcpxml_time(seq_dur_frames, fps),
            ),
            close_tag: "            </gap>\n",
            attachments: Vec::new(),
        });
    }

    // Helper locating the primary spine element covering timeline frame `target_f`
    let find_anchor_idx = |items: &[SpineItem], target_f: i64| -> usize {
        items
            .iter()
            .position(|it| target_f >= it.offset_f && target_f < it.offset_f + it.dur_f)
            .unwrap_or_else(|| {
                if target_f < items[0].offset_f {
                    0
                } else {
                    items.len().saturating_sub(1)
                }
            })
    };

    // 4. Attach connected clips on positive lanes (`lane="1"`, `lane="2"`, ...) for upper tracks
    //    and negative lanes (`lane="-1"`, `lane="-2"`, ...) for lower / audio tracks.
    let mut upper_lane = 1i32;
    let mut lower_lane = -1i32;
    let mut title_style_seq = 1usize;

    // In Protocol v2, index 0 is topmost; iterate bottom-to-top so closest overlay gets lane=1.
    let p_idx_val = primary_track_idx.unwrap_or(doc.tracks.len());
    for (t_idx, track) in doc.tracks.iter().enumerate().rev() {
        if Some(t_idx) == primary_track_idx {
            continue;
        }
        let is_pure_audio = !track.clips.is_empty()
            && track
                .clips
                .iter()
                .all(|c| matches!(c.kind, ClipKind::Audio { .. }));
        let lane = if is_pure_audio || t_idx > p_idx_val {
            let l = lower_lane;
            lower_lane -= 1;
            l
        } else {
            let l = upper_lane;
            upper_lane += 1;
            l
        };

        let role = infer_fcpxml_audio_role(&track.id, &track.name);

        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            let clip_offset_f = (clip.start * fps_f).round().max(0.0) as i64;
            let clip_dur_f = (clip.duration * fps_f).round().max(1.0) as i64;
            let anchor_idx = find_anchor_idx(&spine_items, clip_offset_f);
            let anchor = &spine_items[anchor_idx];
            let conn_offset_f = anchor.start_f + (clip_offset_f - anchor.offset_f);
            let name = xml_escape(clip.label.as_deref().unwrap_or(&clip.id));

            match &clip.kind {
                ClipKind::Video { media_start, .. } => {
                    let start_f = (media_start.max(0.0) * fps_f).round() as i64;
                    let ref_id = clip_asset_refs
                        .get(&clip.id)
                        .map(String::as_str)
                        .unwrap_or("r1");
                    spine_items[anchor_idx].attachments.push(format!(
                        "              <asset-clip ref=\"{ref_id}\" lane=\"{lane}\" name=\"{name}\" offset=\"{}\" start=\"{}\" duration=\"{}\" format=\"r1\"/>\n",
                        fmt_fcpxml_time(conn_offset_f, fps),
                        fmt_fcpxml_time(start_f, fps),
                        fmt_fcpxml_time(clip_dur_f, fps),
                    ));
                }
                ClipKind::Image { .. } => {
                    let ref_id = clip_asset_refs
                        .get(&clip.id)
                        .map(String::as_str)
                        .unwrap_or("r1");
                    spine_items[anchor_idx].attachments.push(format!(
                        "              <video ref=\"{ref_id}\" lane=\"{lane}\" name=\"{name}\" offset=\"{}\" start=\"0s\" duration=\"{}\"/>\n",
                        fmt_fcpxml_time(conn_offset_f, fps),
                        fmt_fcpxml_time(clip_dur_f, fps),
                    ));
                }
                ClipKind::Audio { media_start, .. } => {
                    let start_f = (media_start.max(0.0) * fps_f).round() as i64;
                    let ref_id = clip_asset_refs
                        .get(&clip.id)
                        .map(String::as_str)
                        .unwrap_or("r1");
                    spine_items[anchor_idx].attachments.push(format!(
                        "              <asset-clip ref=\"{ref_id}\" lane=\"{lane}\" role=\"{role}\" name=\"{name}\" offset=\"{}\" start=\"{}\" duration=\"{}\"/>\n",
                        fmt_fcpxml_time(conn_offset_f, fps),
                        fmt_fcpxml_time(start_f, fps),
                        fmt_fcpxml_time(clip_dur_f, fps),
                    ));
                }
                ClipKind::Component {
                    composition_src,
                    variables,
                    ..
                } => {
                    let fx_ref = title_fx_id.as_deref().unwrap_or("r2");
                    let ts_id = format!("ts_{title_style_seq}");
                    title_style_seq += 1;
                    let txt = component_display_text(variables)
                        .unwrap_or_else(|| clip.label.clone().unwrap_or_else(|| clip.id.clone()));
                    spine_items[anchor_idx].attachments.push(format!(
                        "              <title ref=\"{fx_ref}\" lane=\"{lane}\" name=\"{name}\" offset=\"{}\" start=\"0s\" duration=\"{}\">\n                <text>\n                  <text-style ref=\"{ts_id}\">{}</text-style>\n                </text>\n                <text-style-def id=\"{ts_id}\">\n                  <text-style font=\"PingFang SC\" fontSize=\"54\" fontColor=\"1 1 1 1\"/>\n                </text-style-def>\n              </title>\n",
                        fmt_fcpxml_time(conn_offset_f, fps),
                        fmt_fcpxml_time(clip_dur_f, fps),
                        xml_escape(&txt),
                    ));
                    warnings.push(format!(
                        "prerendered: component clip '{}' ({composition_src}) mapped to FCPXML <title> on lane {lane}",
                        clip.id
                    ));
                }
            }
        }
    }

    // 5. Attach timeline markers (`<marker .../>`) onto the covering primary spine element
    for mk in &doc.markers {
        let mk_f = (mk.t * fps_f).round().max(0.0) as i64;
        let anchor_idx = find_anchor_idx(&spine_items, mk_f);
        let anchor = &spine_items[anchor_idx];
        let local_mk_f = anchor.start_f + (mk_f - anchor.offset_f);
        spine_items[anchor_idx].attachments.push(format!(
            "              <marker start=\"{}\" duration=\"1/{fps}s\" value=\"{}\" note=\"{}\"/>\n",
            fmt_fcpxml_time(local_mk_f, fps),
            xml_escape(&mk.label),
            xml_escape(&mk.kind),
        ));
    }

    // 6. Render `<resources>` block
    let mut resources_xml = format!(
        "    <format id=\"r1\" name=\"FFVideoFormat{}p{}\" frameDuration=\"1/{fps}s\" width=\"{}\" height=\"{}\"/>\n",
        doc.height, fps, doc.width, doc.height
    );
    for a in &assets {
        let hv = if a.has_video { "1" } else { "0" };
        let ha = if a.has_audio { "1" } else { "0" };
        let dur_attr = fmt_fcpxml_time(a.dur_frames, fps);
        let audio_attrs = if a.has_audio {
            format!(
                " audioSources=\"1\" audioChannels=\"{}\" audioRate=\"{}\"",
                a.audio_channels, a.audio_rate
            )
        } else {
            String::new()
        };
        resources_xml.push_str(&format!(
            "    <asset id=\"{}\" name=\"{}\" src=\"{}\" start=\"0s\" duration=\"{dur_attr}\" hasVideo=\"{hv}\" hasAudio=\"{ha}\" format=\"r1\"{audio_attrs}/>\n",
            a.id,
            xml_escape(&a.name),
            xml_escape(&a.src_url),
        ));
    }
    if let Some(ref tid) = title_fx_id {
        resources_xml.push_str(&format!(
            "    <effect id=\"{tid}\" name=\"Basic Title\" uid=\".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti\"/>\n"
        ));
    }
    for (tr_type, (fx_id, fx_name)) in &transition_fx_ids {
        resources_xml.push_str(&format!(
            "    <effect id=\"{fx_id}\" name=\"{}\" uid=\"FxPlug:viva:{}\"/>\n",
            xml_escape(fx_name),
            xml_escape(tr_type),
        ));
    }

    // 7. Serialize `<spine>` inserting `<transition>` elements between transitioning primary clips
    let mut spine_xml = String::new();
    for (idx, item) in spine_items.iter().enumerate() {
        if item.attachments.is_empty() {
            // Emit clean self-closing element when there are no nested lane clips/markers
            let self_closed = item.open_tag.trim_end_matches('>');
            spine_xml.push_str(&format!("{self_closed}/>\n"));
        } else {
            spine_xml.push_str(&item.open_tag);
            spine_xml.push('\n');
            for att in &item.attachments {
                spine_xml.push_str(att);
            }
            spine_xml.push_str(item.close_tag);
        }

        if let (Some(from_id), Some(Some(to_id))) = (
            item.clip_id.as_deref(),
            spine_items.get(idx + 1).map(|n| n.clip_id.as_deref()),
        ) && let Some(tr) = doc
            .transitions
            .iter()
            .find(|tr| tr.from == from_id && tr.to == to_id)
            && let Some((fx_id, fx_name)) = transition_fx_ids.get(&tr.transition_type)
        {
            let tr_off_f = (tr.start * fps_f).round().max(0.0) as i64;
            let tr_dur_f = (tr.duration * fps_f).round().max(1.0) as i64;
            spine_xml.push_str(&format!(
                "            <transition name=\"{}\" offset=\"{}\" duration=\"{}\">\n              <filter-video ref=\"{fx_id}\" name=\"{}\"/>\n            </transition>\n",
                xml_escape(fx_name),
                fmt_fcpxml_time(tr_off_f, fps),
                fmt_fcpxml_time(tr_dur_f, fps),
                xml_escape(fx_name),
            ));
        }
    }

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE fcpxml>\n<fcpxml version=\"1.11\">\n  <resources>\n{resources_xml}  </resources>\n  <library>\n    <event name=\"Viva Interchange\">\n      <project name=\"{}\">\n        <sequence format=\"r1\" duration=\"{}\" tcStart=\"0s\" tcFormat=\"NDF\" audioLayout=\"stereo\" audioRate=\"48k\">\n          <spine>\n{spine_xml}          </spine>\n        </sequence>\n      </project>\n    </event>\n  </library>\n</fcpxml>\n",
        xml_escape(&doc.title),
        fmt_fcpxml_time(seq_dur_frames, fps),
    )
}

/// Renders an Adobe Premiere Pro / Final Cut Pro 7 `<xmeml version="5">` XML document
/// containing video & audio tracks, clipitem in/out frames, deduplicated file references,
/// sequence markers, and dissolve/wipe transitions.
pub fn render_premiere_xmeml(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> String {
    let expanded = expand_timeline_subcompositions_for_interchange(doc, project_root);
    let doc = &expanded;
    let fps = doc.fps.max(1);
    let fps_f = fps as f64;
    let seq_dur_frames = (doc.duration * fps_f).round() as i64;

    let mut file_ids: HashMap<String, String> = HashMap::new();
    let mut next_file_idx = 1usize;

    let mut video_tracks_xml = String::new();
    let mut audio_tracks_xml = String::new();

    // FCP7/Premiere orders tracks bottom-to-top (V1 first, V2 above)
    for track in doc.tracks.iter().rev() {
        let mut video_items = String::new();
        let mut linked_audio_items = String::new();
        let mut pure_audio_items = String::new();

        for clip in &track.clips {
            let name = xml_escape(clip.label.as_deref().unwrap_or(&clip.id));
            let enabled = if clip.disabled { "FALSE" } else { "TRUE" };
            let start_f = (clip.start * fps_f).round() as i64;
            let end_f = (clip.end() * fps_f).round() as i64;
            let dur_f = (end_f - start_f).max(1);
            let source_dur_sec = clip_consumed_source_duration(clip);
            let source_dur_f = (source_dur_sec * fps_f).round().max(1.0) as i64;

            match &clip.kind {
                ClipKind::Video {
                    src,
                    media_start,
                    muted,
                } => {
                    let in_f = (media_start * fps_f).round() as i64;
                    let out_f = in_f + source_dur_f;
                    let file_xml = render_xmeml_file_ref(
                        src,
                        project_root,
                        fps,
                        doc.width,
                        doc.height,
                        out_f,
                        true,
                        !*muted,
                        &mut file_ids,
                        &mut next_file_idx,
                    );
                    video_items.push_str(&format!(
                        "          <clipitem id=\"clipitem-{}\">\n            <name>{name}</name>\n            <enabled>{enabled}</enabled>\n            <duration>{dur_f}</duration>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <start>{start_f}</start>\n            <end>{end_f}</end>\n            <in>{in_f}</in>\n            <out>{out_f}</out>\n{file_xml}          </clipitem>\n",
                        xml_escape(&clip.id)
                    ));

                    if !*muted {
                        let audio_file_ref = render_xmeml_file_ref(
                            src,
                            project_root,
                            fps,
                            doc.width,
                            doc.height,
                            out_f,
                            true,
                            true,
                            &mut file_ids,
                            &mut next_file_idx,
                        );
                        linked_audio_items.push_str(&format!(
                            "          <clipitem id=\"clipitem-{}-audio\">\n            <name>{name}</name>\n            <enabled>{enabled}</enabled>\n            <duration>{dur_f}</duration>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <start>{start_f}</start>\n            <end>{end_f}</end>\n            <in>{in_f}</in>\n            <out>{out_f}</out>\n{audio_file_ref}            <sourcetrack>\n              <mediatype>audio</mediatype>\n              <trackindex>1</trackindex>\n            </sourcetrack>\n          </clipitem>\n",
                            xml_escape(&clip.id)
                        ));
                    }
                }
                ClipKind::Image { src } => {
                    let file_xml = render_xmeml_file_ref(
                        src,
                        project_root,
                        fps,
                        doc.width,
                        doc.height,
                        dur_f,
                        true,
                        false,
                        &mut file_ids,
                        &mut next_file_idx,
                    );
                    video_items.push_str(&format!(
                        "          <clipitem id=\"clipitem-{}\">\n            <name>{name}</name>\n            <enabled>{enabled}</enabled>\n            <duration>{dur_f}</duration>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <start>{start_f}</start>\n            <end>{end_f}</end>\n            <in>0</in>\n            <out>{dur_f}</out>\n{file_xml}          </clipitem>\n",
                        xml_escape(&clip.id)
                    ));
                }
                ClipKind::Audio { src, media_start } => {
                    let in_f = (media_start * fps_f).round() as i64;
                    let out_f = in_f + source_dur_f;
                    let file_xml = render_xmeml_file_ref(
                        src,
                        project_root,
                        fps,
                        doc.width,
                        doc.height,
                        out_f,
                        false,
                        true,
                        &mut file_ids,
                        &mut next_file_idx,
                    );
                    pure_audio_items.push_str(&format!(
                        "          <clipitem id=\"clipitem-{}\">\n            <name>{name}</name>\n            <enabled>{enabled}</enabled>\n            <duration>{dur_f}</duration>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <start>{start_f}</start>\n            <end>{end_f}</end>\n            <in>{in_f}</in>\n            <out>{out_f}</out>\n{file_xml}            <sourcetrack>\n              <mediatype>audio</mediatype>\n              <trackindex>1</trackindex>\n            </sourcetrack>\n          </clipitem>\n",
                        xml_escape(&clip.id)
                    ));
                }
                ClipKind::Component {
                    composition_src, ..
                } => {
                    warnings.push(format!(
                        "prerendered: component clip '{}' ({composition_src}) omitted from link-only Premiere xmeml",
                        clip.id
                    ));
                }
            }
        }

        // Emit track transitions (Cross Dissolve, Wipe, Push, Dip to Black/White)
        let track_transitions: Vec<&TransitionItem> = doc
            .transitions
            .iter()
            .filter(|tr| {
                track.clips.iter().any(|c| c.id == tr.from)
                    && track.clips.iter().any(|c| c.id == tr.to)
            })
            .collect();

        for tr in &track_transitions {
            let tr_start = (tr.start * fps_f).round() as i64;
            let tr_end = ((tr.start + tr.duration) * fps_f).round() as i64;
            let (fx_name, fx_id, fx_cat) = map_xmeml_video_transition(&tr.transition_type);
            if !video_items.is_empty() {
                video_items.push_str(&format!(
                    "          <transitionitem>\n            <start>{tr_start}</start>\n            <end>{tr_end}</end>\n            <alignment>center</alignment>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <effect>\n              <name>{fx_name}</name>\n              <effectid>{fx_id}</effectid>\n              <effectcategory>{fx_cat}</effectcategory>\n              <effecttype>transition</effecttype>\n              <mediatype>video</mediatype>\n            </effect>\n          </transitionitem>\n"
                ));
            }
            if tr.audio == "crossfade"
                && (!linked_audio_items.is_empty() || !pure_audio_items.is_empty())
            {
                let audio_tr = format!(
                    "          <transitionitem>\n            <start>{tr_start}</start>\n            <end>{tr_end}</end>\n            <alignment>center</alignment>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <effect>\n              <name>Cross Fade (+3dB)</name>\n              <effectid>KGAudioTransCrossFade3dB</effectid>\n              <effectcategory>Audio Transitions</effectcategory>\n              <effecttype>transition</effecttype>\n              <mediatype>audio</mediatype>\n            </effect>\n          </transitionitem>\n"
                );
                if !linked_audio_items.is_empty() {
                    linked_audio_items.push_str(&audio_tr);
                } else {
                    pure_audio_items.push_str(&audio_tr);
                }
            }
        }

        let v_enabled = if track.hidden { "FALSE" } else { "TRUE" };
        let a_enabled = if track.muted { "FALSE" } else { "TRUE" };
        let locked = if track.locked { "TRUE" } else { "FALSE" };

        if !video_items.is_empty() {
            video_tracks_xml.push_str(&format!(
                "        <track>\n{video_items}          <enabled>{v_enabled}</enabled>\n          <locked>{locked}</locked>\n        </track>\n"
            ));
        }
        if !linked_audio_items.is_empty() {
            audio_tracks_xml.push_str(&format!(
                "        <track>\n{linked_audio_items}          <enabled>{a_enabled}</enabled>\n          <locked>{locked}</locked>\n        </track>\n"
            ));
        }
        if !pure_audio_items.is_empty() {
            audio_tracks_xml.push_str(&format!(
                "        <track>\n{pure_audio_items}          <enabled>{a_enabled}</enabled>\n          <locked>{locked}</locked>\n        </track>\n"
            ));
        }
    }

    let mut markers_xml = String::new();
    for mk in &doc.markers {
        let mk_frame = (mk.t * fps_f).round() as i64;
        markers_xml.push_str(&format!(
            "    <marker>\n      <name>{}</name>\n      <comment>{}</comment>\n      <in>{mk_frame}</in>\n      <out>-1</out>\n    </marker>\n",
            xml_escape(&mk.label),
            xml_escape(&mk.kind),
        ));
    }

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE xmeml>\n<xmeml version=\"5\">\n  <sequence id=\"{}\">\n    <name>{}</name>\n    <duration>{seq_dur_frames}</duration>\n    <rate>\n      <timebase>{fps}</timebase>\n      <ntsc>FALSE</ntsc>\n    </rate>\n    <timecode>\n      <rate>\n        <timebase>{fps}</timebase>\n        <ntsc>FALSE</ntsc>\n      </rate>\n      <string>00:00:00:00</string>\n      <frame>0</frame>\n      <displayformat>NDF</displayformat>\n    </timecode>\n    <media>\n      <video>\n        <format>\n          <samplecharacteristics>\n            <rate>\n              <timebase>{fps}</timebase>\n              <ntsc>FALSE</ntsc>\n            </rate>\n            <width>{}</width>\n            <height>{}</height>\n            <pixelaspectratio>square</pixelaspectratio>\n            <fielddominance>none</fielddominance>\n          </samplecharacteristics>\n        </format>\n{video_tracks_xml}      </video>\n      <audio>\n        <numOutputChannels>2</numOutputChannels>\n        <format>\n          <samplecharacteristics>\n            <depth>16</depth>\n            <samplerate>48000</samplerate>\n          </samplecharacteristics>\n        </format>\n{audio_tracks_xml}      </audio>\n    </media>\n{markers_xml}  </sequence>\n</xmeml>\n",
        xml_escape(&doc.id),
        xml_escape(&doc.title),
        doc.width,
        doc.height,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_xmeml_file_ref(
    src: &str,
    project_root: Option<&Path>,
    fps: u32,
    width: u32,
    height: u32,
    duration_frames: i64,
    has_video: bool,
    has_audio: bool,
    file_ids: &mut HashMap<String, String>,
    next_file_idx: &mut usize,
) -> String {
    let resolved_str = resolve_interchange_path(src, project_root);

    if let Some(existing_id) = file_ids.get(&resolved_str) {
        return format!("            <file id=\"{existing_id}\"/>\n");
    }

    let fid = format!("file-{}", *next_file_idx);
    *next_file_idx += 1;
    file_ids.insert(resolved_str.clone(), fid.clone());

    let p = Path::new(&resolved_str);
    let file_name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&resolved_str);
    let pathurl = to_xmeml_pathurl(&resolved_str);

    // Query real source file duration & track characteristics via native AVURLAsset probe
    let mut real_dur_frames = duration_frames.max(1);
    let mut src_w = width;
    let mut src_h = height;
    let mut src_sr = 48_000u32;
    let mut src_ch = 2u32;
    if p.exists()
        && let Ok(info) = probe_media_file(p)
    {
        if info.duration_sec.is_finite() && info.duration_sec > 0.0 {
            let probed_f = (info.duration_sec * fps as f64).round().max(1.0) as i64;
            real_dur_frames = probed_f.max(real_dur_frames);
        }
        if info.width > 0 && info.height > 0 {
            src_w = info.width;
            src_h = info.height;
        }
        if info.audio_sample_rate >= 8_000.0 {
            src_sr = info.audio_sample_rate.round() as u32;
        }
        if info.audio_channels > 0 {
            src_ch = info.audio_channels;
        }
    }

    let mut media_inner = String::new();
    if has_video {
        media_inner.push_str(&format!(
            "                <video>\n                  <samplecharacteristics>\n                    <width>{src_w}</width>\n                    <height>{src_h}</height>\n                  </samplecharacteristics>\n                </video>\n"
        ));
    }
    if has_audio {
        media_inner.push_str(&format!(
            "                <audio>\n                  <samplecharacteristics>\n                    <depth>16</depth>\n                    <samplerate>{src_sr}</samplerate>\n                  </samplecharacteristics>\n                  <channelcount>{src_ch}</channelcount>\n                </audio>\n"
        ));
    }

    format!(
        "            <file id=\"{fid}\">\n              <name>{}</name>\n              <pathurl>{}</pathurl>\n              <rate>\n                <timebase>{fps}</timebase>\n                <ntsc>FALSE</ntsc>\n              </rate>\n              <duration>{real_dur_frames}</duration>\n              <media>\n{media_inner}              </media>\n            </file>\n",
        xml_escape(file_name),
        xml_escape(&pathurl),
    )
}

fn clip_consumed_source_duration(clip: &Clip) -> f64 {
    if let Some(ref curve) = clip.speed_curve {
        integrate_speed_curve(curve, clip.duration.max(0.0))
    } else {
        clip.duration.max(0.0) * clip.playback_rate.unwrap_or(1.0).abs().max(0.01)
    }
}

fn map_xmeml_video_transition(tr_type: &str) -> (&'static str, &'static str, &'static str) {
    let slug = tr_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(tr_type);
    match slug {
        "dip-to-black" | "fade-to-black" => {
            ("Dip to Color Dissolve", "Dip to Color Dissolve", "Dissolve")
        }
        "dip-to-white" | "fade-to-white" => ("Dip to White", "Dip to White", "Dissolve"),
        "wipe" | "line-sweep-transition" | "light-wipe-transition" => ("Wipe", "Wipe", "Wipe"),
        "push" => ("Push", "Push", "Slide"),
        "iris-wipe-transition" | "radial-scale-wipe-transition" => {
            ("Cross Iris", "Cross Iris", "Iris")
        }
        _ => ("Cross Dissolve", "Cross Dissolve", "Dissolve"),
    }
}

fn to_xmeml_pathurl(path: &str) -> String {
    let normalized = path.replace('\\', "/");
    let mut encoded = String::with_capacity(normalized.len() + 20);
    encoded.push_str("file://localhost");
    if !normalized.starts_with('/') {
        encoded.push('/');
    }
    for byte in normalized.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                encoded.push(*byte as char);
            }
            other => {
                encoded.push_str(&format!("%{other:02X}"));
            }
        }
    }
    encoded
}

fn map_otio_transition_type(tr_type: &str) -> &'static str {
    let slug = tr_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(tr_type);
    match slug {
        "dissolve" | "cross-dissolve" | "dip-to-black" | "dip-to-white" | "fade-to-black"
        | "fade-to-white" => "SMPTE_Dissolve",
        _ => "Custom_Transition",
    }
}

fn map_otio_marker_color(kind: &str) -> &'static str {
    match kind.trim().to_ascii_lowercase().as_str() {
        "chapter" => "BLUE",
        "warning" | "todo" => "RED",
        "beat" | "music" => "MAGENTA",
        _ => "GREEN",
    }
}

fn render_otio_json(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Result<String> {
    let expanded = expand_timeline_subcompositions_for_interchange(doc, project_root);
    let doc = &expanded;
    let fps = doc.fps.max(1) as f64;
    let mut otio_tracks = Vec::new();

    let otio_markers: Vec<serde_json::Value> = doc
        .markers
        .iter()
        .map(|mk| {
            serde_json::json!({
                "OTIO_SCHEMA": "Marker.2",
                "name": mk.label,
                "color": map_otio_marker_color(&mk.kind),
                "marked_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": (mk.t * fps).round(), "rate": fps },
                    "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps }
                },
                "metadata": { "viva_kind": mk.kind }
            })
        })
        .collect();

    for (rev_idx, track) in doc.tracks.iter().rev().enumerate() {
        let mut sorted_clips: Vec<&Clip> = track.clips.iter().filter(|c| !c.disabled).collect();
        sorted_clips.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut children = Vec::new();
        let mut cursor_frames = 0.0_f64;
        let mut prev_emitted_clip: Option<&Clip> = None;

        for clip in sorted_clips {
            let clip_start_f = (clip.start * fps).round().max(0.0);
            let clip_dur_f = (clip.duration * fps).round().max(1.0);

            // Insert explicit `Gap.1` whenever `clip.start > cursor_frames` so non-contiguous
            // clips never collapse leftward in DaVinci Resolve!
            if clip_start_f > cursor_frames + 0.5 {
                let gap_f = clip_start_f - cursor_frames;
                children.push(serde_json::json!({
                    "OTIO_SCHEMA": "Gap.1",
                    "name": "",
                    "source_range": {
                        "OTIO_SCHEMA": "TimeRange.1",
                        "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                        "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": gap_f, "rate": fps }
                    }
                }));
                cursor_frames = clip_start_f;
                prev_emitted_clip = None;
            }

            // Emit `Transition.1` between adjacent transitioning clips on this track
            if let Some(prev) = prev_emitted_clip
                && let Some(tr) = doc
                    .transitions
                    .iter()
                    .find(|tr| tr.from == prev.id && tr.to == clip.id)
            {
                let half_f = ((tr.duration * 0.5) * fps).round().max(1.0);
                let in_off_f = ((prev.end() - tr.start).max(0.0) * fps).round();
                let out_off_f = (((tr.start + tr.duration) - clip.start).max(0.0) * fps).round();
                let (in_v, out_v) = if in_off_f < 0.5 && out_off_f < 0.5 {
                    (half_f, half_f)
                } else {
                    (in_off_f, out_off_f)
                };
                children.push(serde_json::json!({
                    "OTIO_SCHEMA": "Transition.1",
                    "name": tr.id,
                    "transition_type": map_otio_transition_type(&tr.transition_type),
                    "in_offset": { "OTIO_SCHEMA": "RationalTime.1", "value": in_v, "rate": fps },
                    "out_offset": { "OTIO_SCHEMA": "RationalTime.1", "value": out_v, "rate": fps },
                    "metadata": { "viva_transition": tr.transition_type }
                }));
            }

            match &clip.kind {
                ClipKind::Video {
                    src, media_start, ..
                }
                | ClipKind::Audio { src, media_start } => {
                    // Plain unencoded local path (never file:// or percent-encoded per DaVinci Resolve rule!)
                    let target_url = resolve_interchange_path(src, project_root);
                    let media_start_f = (media_start.max(0.0) * fps).round();
                    let consumed_f = (clip_consumed_source_duration(clip) * fps).round().max(1.0);
                    let avail_f = if Path::new(&target_url).exists()
                        && let Ok(info) = probe_media_file(Path::new(&target_url))
                        && info.duration_sec.is_finite()
                        && info.duration_sec > 0.0
                    {
                        (info.duration_sec * fps)
                            .round()
                            .max(media_start_f + consumed_f)
                    } else {
                        media_start_f + consumed_f
                    };

                    children.push(serde_json::json!({
                        "OTIO_SCHEMA": "Clip.2",
                        "name": clip.label.clone().unwrap_or_else(|| clip.id.clone()),
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": media_start_f, "rate": fps },
                            "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": clip_dur_f, "rate": fps }
                        },
                        "media_reference": {
                            "OTIO_SCHEMA": "ExternalReference.1",
                            "target_url": target_url,
                            "available_range": {
                                "OTIO_SCHEMA": "TimeRange.1",
                                "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                                "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": avail_f, "rate": fps }
                            }
                        }
                    }));
                    cursor_frames = cursor_frames.max(clip_start_f + clip_dur_f);
                    prev_emitted_clip = Some(clip);
                }
                ClipKind::Image { src } => {
                    let target_url = resolve_interchange_path(src, project_root);
                    children.push(serde_json::json!({
                        "OTIO_SCHEMA": "Clip.2",
                        "name": clip.label.clone().unwrap_or_else(|| clip.id.clone()),
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                            "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": clip_dur_f, "rate": fps }
                        },
                        "media_reference": {
                            "OTIO_SCHEMA": "ExternalReference.1",
                            "target_url": target_url,
                            "available_range": {
                                "OTIO_SCHEMA": "TimeRange.1",
                                "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                                "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": clip_dur_f, "rate": fps }
                            }
                        }
                    }));
                    cursor_frames = cursor_frames.max(clip_start_f + clip_dur_f);
                    prev_emitted_clip = Some(clip);
                }
                ClipKind::Component { variables, .. } => {
                    let mut gap_markers = Vec::new();
                    if let Some(txt) = component_display_text(variables) {
                        gap_markers.push(serde_json::json!({
                            "OTIO_SCHEMA": "Marker.2",
                            "name": txt,
                            "color": "CYAN",
                            "marked_range": {
                                "OTIO_SCHEMA": "TimeRange.1",
                                "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                                "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": clip_dur_f, "rate": fps }
                            }
                        }));
                    }
                    children.push(serde_json::json!({
                        "OTIO_SCHEMA": "Gap.1",
                        "name": clip.label.clone().unwrap_or_else(|| clip.id.clone()),
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": 0.0, "rate": fps },
                            "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": clip_dur_f, "rate": fps }
                        },
                        "markers": gap_markers
                    }));
                    cursor_frames = cursor_frames.max(clip_start_f + clip_dur_f);
                    prev_emitted_clip = None;
                    warnings.push(format!(
                        "dropped: component '{}' preserved as timed Gap.1 placeholder in link-only OTIO",
                        clip.id
                    ));
                }
            }
        }

        let kind = if !track.clips.is_empty()
            && track
                .clips
                .iter()
                .all(|c| matches!(c.kind, ClipKind::Audio { .. }))
        {
            "Audio"
        } else {
            "Video"
        };
        let track_markers = if rev_idx == 0 {
            otio_markers.clone()
        } else {
            Vec::new()
        };
        otio_tracks.push(serde_json::json!({
            "OTIO_SCHEMA": "Track.1",
            "name": track.name,
            "kind": kind,
            "children": children,
            "markers": track_markers
        }));
    }

    let root = serde_json::json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": doc.title,
        "global_start_time": {
            "OTIO_SCHEMA": "RationalTime.1",
            "value": 0.0,
            "rate": fps
        },
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": otio_tracks,
            "markers": otio_markers
        }
    });
    Ok(serde_json::to_string_pretty(&root)?)
}

fn render_jianying_draft_json(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Result<String> {
    let expanded = expand_timeline_subcompositions_for_interchange(doc, project_root);
    let doc = &expanded;
    if !doc.markers.is_empty() {
        warnings.push(
            "markers omitted: Jianying draft format does not store timeline chapter markers".into(),
        );
    }

    let mut videos = Vec::new();
    let mut audios = Vec::new();
    let mut texts = Vec::new();
    let mut video_mat_ids: HashMap<(String, &'static str), String> = HashMap::new();
    let mut audio_mat_ids: HashMap<String, String> = HashMap::new();
    let mut next_vid_seq = 1usize;
    let mut next_aud_seq = 1usize;

    let mut tracks = Vec::new();
    for track in &doc.tracks {
        let mut segments = Vec::new();
        let mut has_video_or_img = false;
        let mut has_audio = false;
        let mut has_text = false;

        for clip in &track.clips {
            if clip.disabled {
                continue;
            }
            let st_us = (clip.start * 1_000_000.0).round() as i64;
            let dur_us = (clip.duration * 1_000_000.0).round().max(1.0) as i64;
            let speed = clip.playback_rate.unwrap_or(1.0).abs().clamp(0.125, 16.0);
            let vol = clip.volume.unwrap_or(1.0).max(0.0);

            match &clip.kind {
                ClipKind::Video {
                    src,
                    media_start,
                    muted,
                } => {
                    has_video_or_img = true;
                    let resolved_str = resolve_interchange_path(src, project_root);
                    let src_start_us = (media_start.max(0.0) * 1_000_000.0).round() as i64;
                    let src_consumed_us = (clip_consumed_source_duration(clip) * 1_000_000.0)
                        .round()
                        .max(1.0) as i64;
                    let key = (resolved_str.clone(), "video");

                    let mat_id = if let Some(existing) = video_mat_ids.get(&key) {
                        existing.clone()
                    } else {
                        let mid = format!("vid_{next_vid_seq}");
                        next_vid_seq += 1;
                        let p = Path::new(&resolved_str);
                        let file_name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&resolved_str);
                        let mut width = doc.width;
                        let mut height = doc.height;
                        let mut total_dur_us = src_start_us + src_consumed_us;
                        if p.exists()
                            && let Ok(info) = probe_media_file(p)
                        {
                            if info.width > 0 && info.height > 0 {
                                width = info.width;
                                height = info.height;
                            }
                            if info.duration_sec.is_finite() && info.duration_sec > 0.0 {
                                total_dur_us = ((info.duration_sec * 1_000_000.0).round() as i64)
                                    .max(total_dur_us);
                            }
                        }
                        videos.push(serde_json::json!({
                            "id": mid,
                            "path": resolved_str,
                            "material_name": file_name,
                            "type": "video",
                            "width": width,
                            "height": height,
                            "duration": total_dur_us,
                            "has_audio": !*muted
                        }));
                        video_mat_ids.insert(key, mid.clone());
                        mid
                    };

                    segments.push(serde_json::json!({
                        "id": clip.id,
                        "material_id": mat_id,
                        "speed": speed,
                        "volume": if *muted { 0.0 } else { vol },
                        "target_timerange": { "start": st_us, "duration": dur_us },
                        "source_timerange": { "start": src_start_us, "duration": src_consumed_us }
                    }));
                }
                ClipKind::Image { src } => {
                    has_video_or_img = true;
                    let resolved_str = resolve_interchange_path(src, project_root);
                    let key = (resolved_str.clone(), "photo");

                    let mat_id = if let Some(existing) = video_mat_ids.get(&key) {
                        existing.clone()
                    } else {
                        let mid = format!("img_{next_vid_seq}");
                        next_vid_seq += 1;
                        let p = Path::new(&resolved_str);
                        let file_name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&resolved_str);
                        let (width, height) = if p.exists() {
                            image::image_dimensions(p).unwrap_or((doc.width, doc.height))
                        } else {
                            (doc.width, doc.height)
                        };
                        videos.push(serde_json::json!({
                            "id": mid,
                            "path": resolved_str,
                            "material_name": file_name,
                            "type": "photo",
                            "width": width,
                            "height": height,
                            "duration": dur_us
                        }));
                        video_mat_ids.insert(key, mid.clone());
                        mid
                    };

                    segments.push(serde_json::json!({
                        "id": clip.id,
                        "material_id": mat_id,
                        "target_timerange": { "start": st_us, "duration": dur_us },
                        "source_timerange": { "start": 0, "duration": dur_us }
                    }));
                }
                ClipKind::Audio { src, media_start } => {
                    has_audio = true;
                    let resolved_str = resolve_interchange_path(src, project_root);
                    let src_start_us = (media_start.max(0.0) * 1_000_000.0).round() as i64;
                    let src_consumed_us = (clip_consumed_source_duration(clip) * 1_000_000.0)
                        .round()
                        .max(1.0) as i64;

                    let mat_id = if let Some(existing) = audio_mat_ids.get(&resolved_str) {
                        existing.clone()
                    } else {
                        let mid = format!("aud_{next_aud_seq}");
                        next_aud_seq += 1;
                        let p = Path::new(&resolved_str);
                        let file_name = p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&resolved_str);
                        let mut total_dur_us = src_start_us + src_consumed_us;
                        if p.exists()
                            && let Ok(info) = probe_media_file(p)
                            && info.duration_sec.is_finite()
                            && info.duration_sec > 0.0
                        {
                            total_dur_us = ((info.duration_sec * 1_000_000.0).round() as i64)
                                .max(total_dur_us);
                        }
                        audios.push(serde_json::json!({
                            "id": mid,
                            "path": resolved_str,
                            "name": file_name,
                            "type": "extract_music",
                            "duration": total_dur_us
                        }));
                        audio_mat_ids.insert(resolved_str.clone(), mid.clone());
                        mid
                    };

                    segments.push(serde_json::json!({
                        "id": clip.id,
                        "material_id": mat_id,
                        "speed": speed,
                        "volume": vol,
                        "target_timerange": { "start": st_us, "duration": dur_us },
                        "source_timerange": { "start": src_start_us, "duration": src_consumed_us }
                    }));
                }
                ClipKind::Component { variables, .. } => {
                    has_text = true;
                    let tid = format!("txt_{}", clip.id);
                    let txt = component_display_text(variables)
                        .unwrap_or_else(|| clip.label.clone().unwrap_or_else(|| clip.id.clone()));
                    let text_type = if variables.contains_key("text") {
                        "subtitle"
                    } else {
                        "text"
                    };
                    texts.push(serde_json::json!({
                        "id": tid,
                        "type": text_type,
                        "content": txt
                    }));
                    segments.push(serde_json::json!({
                        "id": clip.id,
                        "material_id": tid,
                        "target_timerange": { "start": st_us, "duration": dur_us }
                    }));
                }
            }
        }

        let track_type = if has_video_or_img {
            "video"
        } else if has_audio {
            "audio"
        } else if has_text {
            "text"
        } else {
            "video"
        };

        tracks.push(serde_json::json!({
            "id": track.id,
            "name": track.name,
            "type": track_type,
            "segments": segments
        }));
    }

    let draft = serde_json::json!({
        "id": doc.id,
        "duration": (doc.duration * 1_000_000.0).round() as i64,
        "canvas_config": { "width": doc.width, "height": doc.height, "ratio": "original" },
        "fps": doc.fps as f64,
        "materials": {
            "videos": videos,
            "audios": audios,
            "texts": texts
        },
        "tracks": tracks
    });
    Ok(serde_json::to_string_pretty(&draft)?)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_mixer::{
        MIX_SAMPLE_RATE, decode_audio_to_48k_stereo, measure_audio_qa, mix_timeline_audio,
        mix_timeline_audio_window, render_timeline_audio_window_wav, write_wav_pcm16_stereo,
    };
    use crate::contact_sheet::{
        PlatformSafeZone, make_contact_sheet, verify_component_determinism,
    };
    use crate::review_timeline_output;
    use crate::video_decoder::{compute_video_source_time, integrate_speed_curve};
    use std::collections::BTreeMap;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};
    use viva_timeline::{
        CanvasOverrideSet, CropInsets, EffectInstance, MarkerItem, SpeedCurve, SpeedKey, Track,
        VoiceDuckSpan, VolumeEnvelope, VolumePoint, set_clip_overrides,
    };

    static TEMP_MUX_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_test_dir(tag: &str) -> PathBuf {
        let seq = TEMP_MUX_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-render-test-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn generate_synthetic_mp4(dest: &Path, duration_sec: f64, freq_hz: u32) {
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc=duration={duration_sec}:size=320x180:rate=30"),
                "-f",
                "lavfi",
                "-i",
                &format!("sine=frequency={freq_hz}:duration={duration_sec}:sample_rate=48000"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
            ])
            .arg(dest)
            .status()
            .expect("ffmpeg must be available for render tests");
        assert!(status.success(), "failed to generate synthetic mp4");
    }

    fn generate_tone_wav(dest: &Path, duration_sec: f64, freq_hz: f64, amp: f32) {
        let frames = (duration_sec * MIX_SAMPLE_RATE as f64).round() as usize;
        let mut samples = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f64 / MIX_SAMPLE_RATE as f64;
            let s = (2.0 * std::f64::consts::PI * freq_hz * t).sin() as f32 * amp;
            samples.push([s, s]);
        }
        write_wav_pcm16_stereo(dest, &samples, MIX_SAMPLE_RATE).unwrap();
    }

    #[test]
    fn test_route_c_compositor_qa_and_nle_interchange() {
        let doc = TimelineDocument::default_demo("Viva Render Test");
        let comp = RouteCCompositor::new();
        let frame = comp.render_frame(&doc, 2.0, &CompositorOptions::default());
        assert_eq!(frame.width, 640);
        assert_eq!(frame.height, 360);
        assert_eq!(frame.data.len(), 640 * 360 * 4);

        let qa = review_timeline_output(&comp, &doc, 1.0);
        assert!(qa.passed);
        assert!(qa.mean_luma > 10.0);

        let tmp = unique_test_dir("demo-interchange");

        let fcpxml = export_sequence(
            &comp,
            &doc,
            ExportFormat::Fcpxml,
            &tmp.join("out.fcpxml"),
            None,
        )
        .unwrap();
        assert!(fcpxml.output_path.exists());

        let otio =
            export_sequence(&comp, &doc, ExportFormat::Otio, &tmp.join("out.otio"), None).unwrap();
        assert!(otio.output_path.exists());

        let jy = export_sequence(
            &comp,
            &doc,
            ExportFormat::Jianying,
            &tmp.join("jy_draft"),
            None,
        )
        .unwrap();
        assert!(jy.output_path.join("draft_content.json").exists());

        let xml = export_premiere_xml(&doc, &tmp.join("out.xml")).unwrap();
        assert!(xml.output_path.exists());
        let xml_text = fs::read_to_string(&xml.output_path).unwrap();
        assert!(xml_text.contains("<xmeml version=\"5\">"));
        assert!(xml_text.contains("<clipitem id=\"clipitem-shot-a\">"));
        assert!(xml_text.contains("<transitionitem>"));
        assert!(xml_text.contains("Cross Dissolve"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_speed_curve_piecewise_integral_and_reverse() {
        let curve = SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 1.0,
                    ease: "linear".into(),
                },
                SpeedKey {
                    t: 2.0,
                    rate: 3.0,
                    ease: "hold".into(),
                },
                SpeedKey {
                    t: 4.0,
                    rate: 0.5,
                    ease: "linear".into(),
                },
            ],
        };
        // On [0, 2]: linear 1.0 -> 3.0, area = 2 * (1+3)/2 = 4.0
        assert!((integrate_speed_curve(&curve, 2.0) - 4.0).abs() < 1e-6);
        // At t=1.0: rate is 2.0, area on [0, 1] = 1 * (1+2)/2 = 1.5
        assert!((integrate_speed_curve(&curve, 1.0) - 1.5).abs() < 1e-6);
        // On [2, 4]: hold at 3.0, area = 2 * 3.0 = 6.0 -> total = 10.0
        assert!((integrate_speed_curve(&curve, 4.0) - 10.0).abs() < 1e-6);

        let rev_curve = SpeedCurve {
            reverse: true,
            ..curve
        };
        let clip = Clip {
            id: "rev-clip".into(),
            label: None,
            start: 0.0,
            duration: 4.0,
            playback_rate: None,
            volume: None,
            fade_in: None,
            fade_out: None,
            disabled: false,
            link_group: None,
            anchor_start: None,
            anchor_end: None,
            speed_curve: Some(rev_curve),
            volume_envelope: None,
            effects: vec![],
            style: None,
            kind: ClipKind::Video {
                src: "dummy.mp4".into(),
                media_start: 1.0,
                muted: true,
            },
        };
        // Reversed: local_t=0 -> media_start + total_span = 11.0; local_t=4 -> media_start = 1.0
        assert!((compute_video_source_time(&clip, 1.0, 0.0) - 11.0).abs() < 1e-6);
        assert!((compute_video_source_time(&clip, 1.0, 2.0) - 7.0).abs() < 1e-6);
        assert!((compute_video_source_time(&clip, 1.0, 4.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_bs1770_lufs_true_peak_clipping_and_silence() {
        // 1. 997 Hz stereo sine wave at amplitude 0.1 (-20 dBFS peak)
        let sr = MIX_SAMPLE_RATE;
        let frames = sr as usize * 2;
        let amp = 0.1_f32;
        let sine: Vec<[f32; 2]> = (0..frames)
            .map(|i| {
                let s =
                    (2.0 * std::f64::consts::PI * 997.0 * i as f64 / sr as f64).sin() as f32 * amp;
                [s, s]
            })
            .collect();
        let metrics = measure_audio_qa(&sine, sr, 1);
        // For stereo 997 Hz sine at peak A=0.1 (-20 dBFS):
        // RMS^2 per channel = A^2 / 2 = 0.005, sum L+R = 0.01 (-20 dB),
        // K-weighting gain at 997 Hz ≈ +0.69 dB, -0.691 + 10*log10(0.01) + 0.69 ≈ -20.0 LUFS!
        assert!(
            (metrics.integrated_lufs - (-20.0)).abs() < 0.5,
            "expected ~-20.0 LUFS, got {:.2}",
            metrics.integrated_lufs
        );
        assert!((metrics.sample_peak_dbfs - (-20.0)).abs() < 0.15);
        assert!((metrics.true_peak_dbfs - (-20.0)).abs() < 0.2);
        assert_eq!(metrics.clipping_sample_count, 0);
        assert!(metrics.silence_intervals.is_empty());

        // 2. Inter-sample over & clipping + 1.0s silence span
        let mut hot_and_silent = Vec::with_capacity(sr as usize * 2);
        for i in 0..sr as usize {
            // Alternating +1, +1, -1, -1 creates > 0 dBTP inter-sample overshoot
            let v = if (i / 2) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            hot_and_silent.push([v, v]);
        }
        for _ in 0..sr as usize {
            hot_and_silent.push([0.0, 0.0]);
        }
        let hot_metrics = measure_audio_qa(&hot_and_silent, sr, 1);
        assert!(hot_metrics.clipping_sample_count > 1000);
        assert!(
            hot_metrics.true_peak_dbfs > 0.5,
            "expected inter-sample true peak > +0.5 dBTP, got {:.2}",
            hot_metrics.true_peak_dbfs
        );
        assert!(
            !hot_metrics.silence_intervals.is_empty(),
            "expected silence interval in second half"
        );
        assert!(hot_metrics.silence_intervals[0].duration_sec >= 0.8);
    }

    #[test]
    fn test_real_media_pipeline_video_audio_contact_sheet_determinism_and_exports() {
        let tmp = unique_test_dir("full-pipeline");
        let video_a = tmp.join("real_testsrc_a.mp4");
        let video_b = tmp.join("real_testsrc_b.mp4");
        let bgm_wav = tmp.join("bgm_tone.wav");

        // Generate real synthetic MP4 videos (testsrc + 440Hz/660Hz sine audio) & WAV BGM
        generate_synthetic_mp4(&video_a, 2.5, 440);
        generate_synthetic_mp4(&video_b, 2.0, 660);
        generate_tone_wav(&bgm_wav, 3.5, 220.0, 0.4);

        let doc = TimelineDocument {
            id: "real-pipeline".into(),
            composition_id: "main".into(),
            title: "Viva Real Media Verification".into(),
            format_version: 2,
            fps: 15,
            width: 320,
            height: 180,
            duration: 3.0,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![TransitionItem {
                id: "tr-1".into(),
                from: "clip-a".into(),
                to: "clip-b".into(),
                transition_type: "builtin.dissolve@1".into(),
                start: 1.3,
                duration: 0.4,
                params: BTreeMap::new(),
                audio: "crossfade".into(),
            }],
            markers: vec![MarkerItem {
                id: "m1".into(),
                t: 1.5,
                label: "Midpoint".into(),
                kind: "chapter".into(),
            }],
            tracks: vec![
                Track {
                    id: "v1".into(),
                    name: "Main Video".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        Clip {
                            id: "clip-a".into(),
                            label: Some("TestSrc A".into()),
                            start: 0.0,
                            duration: 1.5,
                            playback_rate: Some(1.0),
                            volume: Some(0.35),
                            fade_in: Some(0.1),
                            fade_out: None,
                            disabled: false,
                            link_group: None,
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: Some(VolumeEnvelope {
                                version: 1,
                                points: vec![
                                    VolumePoint { t: 0.0, gain: 0.8 },
                                    VolumePoint { t: 1.5, gain: 1.0 },
                                ],
                            }),
                            effects: vec![],
                            style: None,
                            kind: ClipKind::Video {
                                src: video_a.to_string_lossy().into_owned(),
                                media_start: 0.2,
                                muted: false,
                            },
                        },
                        Clip {
                            id: "clip-b".into(),
                            label: Some("TestSrc B".into()),
                            start: 1.5,
                            duration: 1.5,
                            playback_rate: Some(1.0),
                            volume: Some(0.35),
                            fade_in: None,
                            fade_out: Some(0.15),
                            disabled: false,
                            link_group: None,
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: None,
                            effects: vec![],
                            style: None,
                            kind: ClipKind::Video {
                                src: video_b.to_string_lossy().into_owned(),
                                media_start: 0.0,
                                muted: false,
                            },
                        },
                    ],
                },
                Track {
                    id: "a1".into(),
                    name: "BGM Ducked".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![VoiceDuckSpan {
                        start: 1.0,
                        end: 2.5,
                        gain: 0.2,
                    }],
                    clips: vec![Clip {
                        id: "bgm-1".into(),
                        label: Some("220Hz Bed".into()),
                        start: 0.0,
                        duration: 3.0,
                        playback_rate: Some(1.0),
                        volume: Some(0.5),
                        fade_in: Some(0.1),
                        fade_out: Some(0.1),
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![EffectInstance {
                            id: "fx-eq-1".into(),
                            effect_type: "builtin.parametric-eq@1".into(),
                            enabled: true,
                            params: BTreeMap::from([(
                                "presence_cut_db".into(),
                                serde_json::json!(-2.5),
                            )]),
                        }],
                        style: None,
                        kind: ClipKind::Audio {
                            src: bgm_wav.to_string_lossy().into_owned(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        // 1. Verify REAL video frame decoding (non-procedural pixels + LRU cache hit!)
        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: 320,
            height: 180,
            show_safe_zones: false,
            project_root: None,
        };
        let real_frame_t0 = comp.render_frame(&doc, 0.2, &opts);
        let real_frame_t1 = comp.render_frame(&doc, 0.8, &opts);
        assert_ne!(
            real_frame_t0.data, real_frame_t1.data,
            "different timestamps in real testsrc video should decode distinct frames"
        );

        // Compare against a missing-file procedural clone to prove real pixels were decoded!
        let mut missing_doc = doc.clone();
        if let ClipKind::Video { ref mut src, .. } = missing_doc.tracks[0].clips[0].kind {
            *src = "/nonexistent/missing_media_for_procedural_comparison.mp4".into();
        }
        let procedural_frame = comp.render_frame(&missing_doc, 0.2, &opts);
        assert_ne!(
            real_frame_t0.data, procedural_frame.data,
            "decoded MP4 frame must differ from procedural fallback"
        );

        // Verify LRU cache hit on repeated timestamp & bounded capacity (64)
        let _cached = comp.render_frame(&doc, 0.2, &opts);
        let stats = comp.video_cache_stats();
        assert_eq!(stats.capacity, 64);
        assert!(stats.hits >= 1, "expected at least 1 LRU cache hit");
        assert!(stats.len <= 64);

        // 2. Verify multi-track audio WAV mixdown + ducking + EBU R128 LUFS measurement
        let mixed_wav = tmp.join("mixed_48k.wav");
        let audio_metrics = render_timeline_audio_wav(&doc, &mixed_wav, None).unwrap();
        assert!(mixed_wav.exists());
        assert_eq!(audio_metrics.sample_rate, 48_000);
        assert_eq!(audio_metrics.active_clips_mixed, 3);
        assert!(
            audio_metrics.integrated_lufs > -40.0 && audio_metrics.integrated_lufs < 0.0,
            "expected realistic broadcast LUFS, got {:.2}",
            audio_metrics.integrated_lufs
        );

        // Isolate BGM track alone to verify ducking attenuation inside [1.0, 2.5] vs unducked [0.2, 0.8]
        let mut bgm_only_doc = doc.clone();
        bgm_only_doc.tracks[0].muted = true;
        let bgm_mix = mix_timeline_audio(&bgm_only_doc, None).unwrap();
        let rms = |start_s: f64, end_s: f64| -> f64 {
            let i0 = (start_s * 48_000.0) as usize;
            let i1 = ((end_s * 48_000.0) as usize).min(bgm_mix.samples.len());
            let sum_sq: f64 = bgm_mix.samples[i0..i1]
                .iter()
                .map(|s| 0.5 * ((s[0] as f64).powi(2) + (s[1] as f64).powi(2)))
                .sum();
            (sum_sq / (i1 - i0).max(1) as f64).sqrt()
        };
        let unducked_rms = rms(0.25, 0.85);
        let ducked_rms = rms(1.2, 2.2);
        assert!(
            ducked_rms < unducked_rms * 0.35,
            "expected ducked RMS ({ducked_rms:.4}) << unducked RMS ({unducked_rms:.4})"
        );

        // Verify direct WAV reading matches expected length
        let decoded_wav = decode_audio_to_48k_stereo(&mixed_wav, 0.0, 3.0, 1.0).unwrap();
        assert_eq!(decoded_wav.len(), 3 * 48_000);

        // Verify review_timeline_output attaches AudioQaMetrics
        let qa = review_timeline_output(&comp, &doc, 2.0);
        assert!(qa.audio.is_some());
        assert_eq!(qa.audio.as_ref().unwrap().active_clips_mixed, 3);

        // 3. Verify make_contact_sheet & verify_component_determinism
        let sheet_png = tmp.join("contact_sheet.png");
        let sheet =
            make_contact_sheet(&comp, &doc, 3, 2, PlatformSafeZone::Douyin, &sheet_png).unwrap();
        assert!(sheet_png.exists());
        assert_eq!(sheet.timestamps.len(), 6);
        assert_eq!(sheet.sha256.len(), 64);
        assert_eq!(sheet.platform_safe_zone, PlatformSafeZone::Douyin);

        let det = verify_component_determinism(&comp, &doc, &[0.2, 1.4, 2.2]);
        assert!(det.passed, "determinism failed: {:?}", det.mismatches);
        assert_eq!(det.diagnostic_code, None);
        assert_eq!(det.forward_order, vec![0.2, 1.4, 2.2]);
        assert_eq!(det.backward_order, vec![2.2, 0.2, 1.4]);
        assert_eq!(det.frame_hashes.len(), 3);

        // 4. Verify .mp4 (with muxed audio!) + .xml (xmeml) + .fcpxml + .otio + jianying + .wav
        let mp4_path = tmp.join("master_with_audio.mp4");
        let mp4_out = export_sequence(&comp, &doc, ExportFormat::Mp4, &mp4_path, None).unwrap();
        assert!(mp4_out.output_path.exists());

        // Inspect exported .mp4 with ffprobe to prove BOTH video and 48kHz stereo audio exist!
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,sample_rate,channels",
                "-of",
                "compact",
            ])
            .arg(&mp4_path)
            .output()
            .expect("ffprobe must succeed");
        assert!(probe.status.success());
        let probe_str = String::from_utf8_lossy(&probe.stdout);
        assert!(
            probe_str.contains("codec_type=video"),
            "exported MP4 missing video stream: {probe_str}"
        );
        assert!(
            probe_str.contains("codec_type=audio") && probe_str.contains("sample_rate=48000"),
            "exported MP4 missing 48kHz audio stream: {probe_str}"
        );

        let wav_out = export_audio_wav(&doc, &tmp.join("export.wav"), None).unwrap();
        assert!(wav_out.output_path.exists());

        let xml_path = tmp.join("sequence.xml");
        let xml_out = export_premiere_xml(&doc, &xml_path).unwrap();
        assert!(xml_out.output_path.exists());
        let xmeml = fs::read_to_string(&xml_path).unwrap();
        assert!(xmeml.contains("<xmeml version=\"5\">"));
        assert!(xmeml.contains("<video>"));
        assert!(xmeml.contains("<audio>"));
        assert!(xmeml.contains("<clipitem id=\"clipitem-clip-a\">"));
        assert!(xmeml.contains("<clipitem id=\"clipitem-bgm-1\">"));
        assert!(xmeml.contains("<in>3</in>")); // 0.2s * 15fps = 3
        assert!(xmeml.contains("<transitionitem>"));
        assert!(xmeml.contains("Cross Dissolve"));
        assert!(xmeml.contains("<marker>"));

        let fcpxml_out = export_sequence(
            &comp,
            &doc,
            ExportFormat::Fcpxml,
            &tmp.join("sequence.fcpxml"),
            None,
        )
        .unwrap();
        assert!(fcpxml_out.output_path.exists());

        let otio_out = export_sequence(
            &comp,
            &doc,
            ExportFormat::Otio,
            &tmp.join("sequence.otio"),
            None,
        )
        .unwrap();
        assert!(otio_out.output_path.exists());

        let jy_out = export_sequence(
            &comp,
            &doc,
            ExportFormat::Jianying,
            &tmp.join("jianying_draft"),
            None,
        )
        .unwrap();
        assert!(jy_out.output_path.join("draft_content.json").exists());
        assert!(jy_out.output_path.join("draft_meta_info.json").exists());

        // Also verify MOV export with muxed audio & ExportFormat::parse for wav / xmeml
        assert_eq!(ExportFormat::parse("wav"), Some(ExportFormat::Wav));
        assert_eq!(
            ExportFormat::parse("xmeml"),
            Some(ExportFormat::PremiereXml)
        );
        assert_eq!(
            ExportFormat::parse("premiere"),
            Some(ExportFormat::PremiereXml)
        );
        let mov_path = tmp.join("master_with_audio.mov");
        let mov_out = export_sequence(&comp, &doc, ExportFormat::Mov, &mov_path, None).unwrap();
        assert!(mov_out.output_path.exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_video_lru_eviction_reverse_speed_curve_and_all_safe_zones() {
        use crate::video_decoder::VideoFrameDecoder;

        let tmp = unique_test_dir("lru-and-safe-zones");
        let mp4 = tmp.join("clip.mp4");
        generate_synthetic_mp4(&mp4, 2.0, 440);

        // 1. Bounded LRU eviction test with capacity 3
        let dec = VideoFrameDecoder::with_capacity(3);
        let f0 = dec.decode_frame(&mp4, 0.1, 160, 90).unwrap();
        let _f1 = dec.decode_frame(&mp4, 0.5, 160, 90).unwrap();
        let _f2 = dec.decode_frame(&mp4, 1.0, 160, 90).unwrap();
        assert_eq!(dec.stats().len, 3);
        assert_eq!(dec.stats().misses, 3);
        // Touch 0.1 so 0.5 becomes LRU
        let f0_again = dec.decode_frame(&mp4, 0.1, 160, 90).unwrap();
        assert_eq!(f0.data, f0_again.data);
        assert_eq!(dec.stats().hits, 1);
        // Insert 4th entry -> evicts 0.5, keeps 0.1
        let _f3 = dec.decode_frame(&mp4, 1.5, 160, 90).unwrap();
        assert_eq!(dec.stats().len, 3);
        let hits_before = dec.stats().hits;
        let _f0_still_cached = dec.decode_frame(&mp4, 0.1, 160, 90).unwrap();
        assert_eq!(dec.stats().hits, hits_before + 1);

        // 2. Real MP4 reversed SpeedCurve frame order check
        let make_doc = |reverse: bool| TimelineDocument {
            id: "rev-test".into(),
            composition_id: "main".into(),
            title: "Reverse Test".into(),
            format_version: 2,
            fps: 30,
            width: 320,
            height: 180,
            duration: 1.5,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "c1".into(),
                    label: None,
                    start: 0.0,
                    duration: 1.5,
                    playback_rate: None,
                    volume: None,
                    fade_in: None,
                    fade_out: None,
                    disabled: false,
                    link_group: None,
                    anchor_start: None,
                    anchor_end: None,
                    speed_curve: Some(SpeedCurve {
                        version: 1,
                        reverse,
                        keys: vec![
                            SpeedKey {
                                t: 0.0,
                                rate: 1.0,
                                ease: "linear".into(),
                            },
                            SpeedKey {
                                t: 1.5,
                                rate: 1.0,
                                ease: "linear".into(),
                            },
                        ],
                    }),
                    volume_envelope: None,
                    effects: vec![],
                    style: None,
                    kind: ClipKind::Video {
                        src: mp4.to_string_lossy().into_owned(),
                        media_start: 0.1,
                        muted: true,
                    },
                }],
            }],
        };

        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: 160,
            height: 90,
            show_safe_zones: false,
            project_root: None,
        };
        let fwd_doc = make_doc(false);
        let rev_doc = make_doc(true);
        let fwd_start = comp.render_frame(&fwd_doc, 0.1, &opts);
        let rev_start = comp.render_frame(&rev_doc, 0.1, &opts);
        let rev_near_end = comp.render_frame(&rev_doc, 1.4, &opts);
        assert_ne!(fwd_start.data, rev_start.data);
        // Forward t=0.1 (source=0.2) matches Reversed t=1.4 (source=0.1 + (1.5 - 1.4) = 0.2)!
        assert_eq!(fwd_start.data, rev_near_end.data);

        // 3. All 5 platform safe zones produce valid PNGs & distinct SHA-256 digests
        let zones = [
            PlatformSafeZone::Douyin,
            PlatformSafeZone::Xiaohongshu,
            PlatformSafeZone::TikTok,
            PlatformSafeZone::YouTube,
            PlatformSafeZone::Bilibili,
        ];
        let mut hashes = std::collections::HashSet::new();
        for z in zones {
            let p = tmp.join(format!("sheet_{}.png", z.label()));
            let rep = make_contact_sheet(&comp, &fwd_doc, 2, 1, z, &p).unwrap();
            assert!(p.exists());
            assert_eq!(rep.timestamps.len(), 2);
            hashes.insert(rep.sha256);
        }
        assert_eq!(
            hashes.len(),
            5,
            "each platform safe zone must render distinct guides"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_audio_qa_diagnostics_and_playback_rate_in_review_output() {
        let tmp = unique_test_dir("audio-qa-diags");
        let hot_wav = tmp.join("hot_and_silent.wav");

        // Build a 2.0s WAV: first 1.0s clipped square wave, second 1.0s digital silence
        let sr = MIX_SAMPLE_RATE;
        let mut samples = Vec::with_capacity(sr as usize * 2);
        for i in 0..sr as usize {
            let s = if (i / 2) % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            samples.push([s, s]);
        }
        for _ in 0..sr as usize {
            samples.push([0.0, 0.0]);
        }
        write_wav_pcm16_stereo(&hot_wav, &samples, sr).unwrap();

        let doc = TimelineDocument {
            id: "qa-audio".into(),
            composition_id: "main".into(),
            title: "Audio QA Diagnostics Test".into(),
            format_version: 2,
            fps: 10,
            width: 320,
            height: 180,
            duration: 2.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "a1".into(),
                name: "Hot Track".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "hot-1".into(),
                    label: None,
                    start: 0.0,
                    duration: 2.0,
                    playback_rate: Some(1.0),
                    volume: Some(1.2), // pushes into clipping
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
                        src: hot_wav.to_string_lossy().into_owned(),
                        media_start: 0.0,
                    },
                }],
            }],
        };

        let comp = RouteCCompositor::new();
        let qa = review_timeline_output(&comp, &doc, 1.0);
        let audio = qa.audio.expect("audio QA metrics must be attached");
        assert!(audio.clipping_sample_count > 0);
        assert!(audio.true_peak_dbfs > -1.0);
        assert!(!audio.silence_intervals.is_empty());

        let checks: Vec<&str> = qa.issues.iter().map(|i| i.check.as_str()).collect();
        assert!(checks.contains(&"audio_clipping"));
        assert!(checks.contains(&"audio_true_peak"));
        assert!(checks.contains(&"audio_silence"));

        // Verify 2.0x playback_rate WAV decoding finishes at half source span without error
        let fast = decode_audio_to_48k_stereo(&hot_wav, 0.0, 1.0, 2.0).unwrap();
        assert_eq!(fast.len(), sr as usize);

        let _ = fs::remove_dir_all(&tmp);
    }

    fn make_caption_doc(
        track_id: &str,
        composition_src: &str,
        variables: BTreeMap<String, serde_json::Value>,
    ) -> TimelineDocument {
        TimelineDocument {
            id: "caption-test".into(),
            composition_id: "main".into(),
            title: "ADR-095 Caption Test".into(),
            format_version: 2,
            fps: 15,
            width: 320,
            height: 180,
            duration: 2.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: track_id.into(),
                name: "Captions".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "cap-1".into(),
                    label: Some("Caption".into()),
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
                    kind: ClipKind::Component {
                        composition_src: composition_src.into(),
                        backend: viva_timeline::ComponentBackend::Web,
                        playback_start: 0.0,
                        variables,
                    },
                }],
            }],
        }
    }

    fn visible_alpha_centroid(frame: &viva_effects::RgbaFrame) -> (f64, f64, u64, usize) {
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut sum_a = 0_u64;
        let mut count = 0_usize;
        for y in 0..frame.height {
            for x in 0..frame.width {
                let a = frame.get_pixel(x, y)[3];
                if a > 0 {
                    sum_x += x as f64 * a as f64;
                    sum_y += y as f64 * a as f64;
                    sum_a += a as u64;
                    count += 1;
                }
            }
        }
        if sum_a == 0 {
            (0.0, 0.0, 0, 0)
        } else {
            (sum_x / sum_a as f64, sum_y / sum_a as f64, sum_a, count)
        }
    }

    #[test]
    fn test_adr095_builtin_caption_rendering_positions_styles_animations_and_burn_toggle() {
        let tmp = unique_test_dir("adr095-captions");
        // Intentionally do NOT write source/components/flova-caption/index.html to disk!
        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: 320,
            height: 180,
            show_safe_zones: false,
            project_root: Some(tmp.clone()),
        };

        // 1. Default position ("bottom") with mixed ASCII + CJK, without disk HTML
        let bottom_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("Hello Viva 你好字幕")),
                ("fontSize".into(), serde_json::json!("7vh")),
            ]),
        );
        let bottom_frame = comp.render_frame_ext(&bottom_doc, 0.5, &opts, true, true);
        let (_bx, by, ba, bcount) = visible_alpha_centroid(&bottom_frame);
        assert!(
            bcount > 50,
            "built-in flova-caption must render visible pixels"
        );
        assert!(
            by > 110.0,
            "bottom caption centroid Y ({by:.1}) must sit in lower portion of 180px frame"
        );
        assert_eq!(
            bottom_frame.get_pixel(0, 0)[3],
            0,
            "corner must remain transparent when background is none"
        );

        // 2. position: "top"
        let top_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("Top Title Line")),
                ("position".into(), serde_json::json!("top")),
                ("color".into(), serde_json::json!("#FF3366")),
            ]),
        );
        let top_frame = comp.render_frame_ext(&top_doc, 0.5, &opts, true, true);
        let (_tx, ty, _ta, tcount) = visible_alpha_centroid(&top_frame);
        assert!(tcount > 50);
        assert!(
            ty < 55.0,
            "top caption centroid Y ({ty:.1}) must sit in upper third of 180px frame"
        );

        // 3. position: "free" with x=22%, y=28%
        let free_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("FREE")),
                ("position".into(), serde_json::json!("free")),
                ("x".into(), serde_json::json!(22)),
                ("y".into(), serde_json::json!(28)),
            ]),
        );
        let free_frame = comp.render_frame_ext(&free_doc, 0.5, &opts, true, true);
        let (fx, fy, _fa, fcount) = visible_alpha_centroid(&free_frame);
        assert!(fcount > 20);
        assert!(
            (fx - 320.0 * 0.22).abs() < 24.0 && (fy - 180.0 * 0.28).abs() < 20.0,
            "free caption centroid ({fx:.1}, {fy:.1}) expected near (70.4, 50.4)"
        );

        // 4. background: rgba translucent pill vs default "none"
        let pill_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("Hello Viva 你好字幕")),
                ("fontSize".into(), serde_json::json!("7vh")),
                (
                    "background".into(),
                    serde_json::json!("rgba(12, 24, 48, 0.80)"),
                ),
            ]),
        );
        let pill_frame = comp.render_frame_ext(&pill_doc, 0.5, &opts, true, true);
        let (_px, _py, pa, pcount) = visible_alpha_centroid(&pill_frame);
        assert!(
            pcount > bcount && pa > ba,
            "pill background must fill substantially more alpha pixels ({pcount} vs {bcount})"
        );

        // 5. animation: "fade" over first 0.3s of local_t
        let fade_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("Fade In Caption")),
                ("animation".into(), serde_json::json!("fade")),
                ("background".into(), serde_json::json!("#101828")),
            ]),
        );
        let fade_early = comp.render_frame_ext(&fade_doc, 0.06, &opts, true, true);
        let fade_steady = comp.render_frame_ext(&fade_doc, 0.50, &opts, true, true);
        let (_, _, fade_early_a, _) = visible_alpha_centroid(&fade_early);
        let (_, _, fade_steady_a, _) = visible_alpha_centroid(&fade_steady);
        assert!(
            fade_early_a > 0 && fade_early_a * 2 < fade_steady_a,
            "fade early alpha ({fade_early_a}) must be significantly lower than steady ({fade_steady_a})"
        );

        // 6. animation: "slide" over first 0.3s of local_t
        let slide_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("Slide Up Caption")),
                ("position".into(), serde_json::json!("center")),
                ("animation".into(), serde_json::json!("slide")),
            ]),
        );
        let slide_early = comp.render_frame_ext(&slide_doc, 0.04, &opts, true, true);
        let slide_steady = comp.render_frame_ext(&slide_doc, 0.50, &opts, true, true);
        let (_, sy_early, _, _) = visible_alpha_centroid(&slide_early);
        let (_, sy_steady, _, _) = visible_alpha_centroid(&slide_steady);
        assert!(
            sy_early > sy_steady + 3.0,
            "slide entrance must start lower (Y={sy_early:.1}) and move up to resting Y={sy_steady:.1}"
        );

        // 7. burn_subtitles = false skips BOTH caption tracks AND standalone flova-caption clips
        let skipped_track = comp.render_frame_ext(&bottom_doc, 0.5, &opts, false, true);
        assert_eq!(
            visible_alpha_centroid(&skipped_track).3,
            0,
            "burn_subtitles=false must skip caption track completely"
        );
        let standalone_cap_doc = make_caption_doc(
            "overlay-1",
            "components/flova-caption/index.html",
            BTreeMap::from([("text".into(), serde_json::json!("Standalone Caption"))]),
        );
        assert!(
            visible_alpha_centroid(&comp.render_frame_ext(
                &standalone_cap_doc,
                0.5,
                &opts,
                true,
                true
            ))
            .3 > 40
        );
        assert_eq!(
            visible_alpha_centroid(&comp.render_frame_ext(
                &standalone_cap_doc,
                0.5,
                &opts,
                false,
                true
            ))
            .3,
            0,
            "burn_subtitles=false must skip standalone flova-caption clip on arbitrary track"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_srt_angle_bracket_guard_fc3012_and_vtt_success() {
        let tmp = unique_test_dir("srt-fc3012-guard");
        let comp = RouteCCompositor::new();

        // Cue with paired <name> must fail SRT with FC3012, while VTT succeeds cleanly
        let tagged_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([("text".into(), serde_json::json!("Please enter <name>"))]),
        );
        let srt_path = tmp.join("refused.srt");
        let err = export_sequence(&comp, &tagged_doc, ExportFormat::Srt, &srt_path, None)
            .expect_err("SRT export must reject paired <name> angle brackets");
        let msg = err.to_string();
        assert!(
            msg.contains("FC3012"),
            "SRT refusal must carry FC3012 diagnostic code, got: {msg}"
        );
        assert!(!srt_path.exists(), "refused SRT must not write file");

        let direct_err = export_subtitles(&tagged_doc, ExportFormat::Srt, &srt_path)
            .expect_err("export_subtitles must enforce FC3012");
        assert!(direct_err.to_string().contains("FC3012"));

        let vtt_path = tmp.join("allowed.vtt");
        let vtt_out =
            export_sequence(&comp, &tagged_doc, ExportFormat::Vtt, &vtt_path, None).unwrap();
        assert!(vtt_out.output_path.exists());
        let vtt_body = fs::read_to_string(&vtt_path).unwrap();
        assert!(vtt_body.starts_with("WEBVTT"));
        assert!(
            vtt_body.contains("Please enter &lt;name&gt;"),
            "VTT should safely escape angle brackets so players display literal <name>, got:\n{vtt_body}"
        );

        // Unpaired '>' before '<' is NOT a paired <...> tag and must succeed in SRT
        let math_doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([("text".into(), serde_json::json!("a > b and c < d"))]),
        );
        let math_srt = tmp.join("math.srt");
        export_subtitles(&math_doc, ExportFormat::Srt, &math_srt).unwrap();
        let srt_body = fs::read_to_string(&math_srt).unwrap();
        assert!(srt_body.contains("a > b and c < d"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_prores4444_transparent_mov_straight_and_premultiplied_alpha() {
        let tmp = unique_test_dir("prores4444-alpha");
        let comp = RouteCCompositor::new();

        // Verify ExportFormat::parse aliases
        assert_eq!(
            ExportFormat::parse("mov-alpha"),
            Some(ExportFormat::MovAlpha)
        );
        assert_eq!(
            ExportFormat::parse("prores4444"),
            Some(ExportFormat::MovAlpha)
        );

        // Verify premultiplication arithmetic directly
        let mut px = [200u8, 100, 50, 128, 255, 0, 255, 0];
        premultiply_rgba_in_place(&mut px);
        assert_eq!(&px[0..4], &[100, 50, 25, 128]);
        assert_eq!(&px[4..8], &[0, 0, 0, 0]);

        // Build overlay-only timeline (caption pill + 440Hz WAV audio, no opaque video background)
        let tone_wav = tmp.join("tone.wav");
        generate_tone_wav(&tone_wav, 0.5, 440.0, 0.25);

        let mut doc = make_caption_doc(
            "captions",
            "components/flova-caption/index.html",
            BTreeMap::from([
                ("text".into(), serde_json::json!("ALPHA MOV 4444")),
                ("position".into(), serde_json::json!("center")),
                (
                    "background".into(),
                    serde_json::json!("rgba(56, 189, 248, 0.70)"),
                ),
            ]),
        );
        doc.duration = 0.4;
        doc.fps = 10;
        doc.width = 160;
        doc.height = 90;
        doc.tracks.push(Track {
            id: "a1".into(),
            name: "Audio".into(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![Clip {
                id: "aud-1".into(),
                label: None,
                start: 0.0,
                duration: 0.4,
                playback_rate: None,
                volume: Some(0.8),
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
                    src: tone_wav.to_string_lossy().into_owned(),
                    media_start: 0.0,
                },
            }],
        });

        let mut decoded_frames: Vec<Vec<u8>> = Vec::new();
        for (tag, mode) in [
            ("straight", AlphaExportMode::Straight),
            ("premul", AlphaExportMode::Premultiplied),
        ] {
            let mov_path = tmp.join(format!("overlay_{tag}.mov"));
            let outcome = export_transparent_mov(&comp, &doc, &mov_path, mode, true, None).unwrap();
            assert_eq!(outcome.format, ExportFormat::MovAlpha);
            assert!(outcome.output_path.exists());

            // Verify stream codec, ProRes 4444 profile, and yuva444p10le/12le alpha pixel format via ffprobe
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,codec_name,pix_fmt,profile",
                    "-of",
                    "compact",
                ])
                .arg(&mov_path)
                .output()
                .expect("ffprobe must succeed");
            assert!(probe.status.success());
            let probe_str = String::from_utf8_lossy(&probe.stdout);
            assert!(
                probe_str.contains("codec_name=prores")
                    && probe_str.contains("profile=4444")
                    && (probe_str.contains("pix_fmt=yuva444p10le")
                        || probe_str.contains("pix_fmt=yuva444p12le")),
                "expected ProRes 4444 yuva444p10le/12le for {tag}, got: {probe_str}"
            );
            assert!(
                probe_str.contains("codec_type=audio"),
                "expected muxed audio stream in alpha MOV for {tag}, got: {probe_str}"
            );

            // Decode frame 0 back to raw RGBA and verify corner is transparent (a==0) while center has alpha > 0
            let dec = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&mov_path)
                .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
                .output()
                .expect("ffmpeg decode must succeed");
            assert!(dec.status.success());
            assert_eq!(dec.stdout.len(), 160 * 90 * 4);
            // Corner pixel (0,0) must have alpha == 0
            assert_eq!(
                dec.stdout[3], 0,
                "corner pixel in {tag} ProRes 4444 MOV must be transparent"
            );
            // Center pixel (80, 45) inside caption pill must have non-zero alpha
            let center_idx = (45 * 160 + 80) * 4;
            assert!(
                dec.stdout[center_idx + 3] > 100,
                "center pixel in {tag} ProRes 4444 MOV must retain caption alpha (got {})",
                dec.stdout[center_idx + 3]
            );
            decoded_frames.push(dec.stdout);
        }

        // Premultiplied semi-transparent pill RGB must differ from Straight RGB in decoded ProRes 4444
        assert_ne!(
            decoded_frames[0], decoded_frames[1],
            "Straight vs Premultiplied ProRes 4444 alpha exports must encode distinct RGB values"
        );

        // Exporting caption-only timeline with burn_subtitles=false leaves entire frame transparent
        let no_sub_mov = tmp.join("overlay_no_subs.mov");
        export_transparent_mov(
            &comp,
            &doc,
            &no_sub_mov,
            AlphaExportMode::Straight,
            false,
            None,
        )
        .unwrap();
        let dec_empty = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&no_sub_mov)
            .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .expect("ffmpeg decode must succeed");
        assert!(dec_empty.status.success());
        assert!(
            dec_empty
                .stdout
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 0),
            "burn_subtitles=false alpha MOV must have alpha==0 across all pixels"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_multi_frame_temporal_compositing_on_real_video() {
        let tmp = unique_test_dir("temporal-compositing");
        let mp4 = tmp.join("moving_testsrc.mp4");
        generate_synthetic_mp4(&mp4, 2.0, 440);

        let make_fx_doc = |effects: Vec<EffectInstance>| TimelineDocument {
            id: "temporal-test".into(),
            composition_id: "main".into(),
            title: "Multi-Frame Temporal Compositing".into(),
            format_version: 2,
            fps: 30,
            width: 160,
            height: 90,
            duration: 2.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "Video".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "vid-1".into(),
                    label: None,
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
                    effects,
                    style: None,
                    kind: ClipKind::Video {
                        src: mp4.to_string_lossy().into_owned(),
                        media_start: 0.0,
                        muted: true,
                    },
                }],
            }],
        };

        let opts = CompositorOptions {
            width: 160,
            height: 90,
            show_safe_zones: false,
            project_root: None,
        };

        // 1. posterize-time @ 2 fps: t=0.05 and t=0.35 quantize to 0.0s (identical!), t=0.60 quantizes to 0.5s (different!)
        let comp = RouteCCompositor::new();
        let raw_doc = make_fx_doc(vec![]);
        let raw_a = comp.render_frame(&raw_doc, 0.05, &opts);
        let raw_b = comp.render_frame(&raw_doc, 0.35, &opts);
        assert_ne!(
            raw_a.data, raw_b.data,
            "raw video frames at 0.05s and 0.35s should differ"
        );

        let post_doc = make_fx_doc(vec![EffectInstance {
            id: "fx-post".into(),
            effect_type: "builtin.posterize-time@1".into(),
            enabled: true,
            params: BTreeMap::from([("fps".into(), serde_json::json!(2.0))]),
        }]);
        let post_a = comp.render_frame(&post_doc, 0.05, &opts);
        let post_b = comp.render_frame(&post_doc, 0.35, &opts);
        let post_c = comp.render_frame(&post_doc, 0.60, &opts);
        assert_eq!(
            post_a.data, post_b.data,
            "posterize-time at 2fps must hold identical decoded frame across 0.05s..0.35s"
        );
        assert_ne!(
            post_a.data, post_c.data,
            "posterize-time at 2fps must step to a new decoded frame at 0.60s"
        );

        // 2. echo: samples multiple past real decoded timestamps
        let comp_echo = RouteCCompositor::new();
        let echo_doc = make_fx_doc(vec![EffectInstance {
            id: "fx-echo".into(),
            effect_type: "builtin.echo@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("samples".into(), serde_json::json!(4)),
                ("echo_time".into(), serde_json::json!(0.12)),
                ("decay".into(), serde_json::json!(0.7)),
            ]),
        }]);
        let echo_frame = comp_echo.render_frame(&echo_doc, 0.80, &opts);
        assert!(
            comp_echo.video_cache_stats().misses >= 4,
            "echo must decode >= 4 distinct real video timestamps, got {}",
            comp_echo.video_cache_stats().misses
        );
        let raw_080 = comp_echo.render_frame(&raw_doc, 0.80, &opts);
        assert_ne!(
            echo_frame.data, raw_080.data,
            "multi-frame echo must blend past frames onto current frame"
        );

        // 3. time-difference: moving video produces non-zero motion energy; static image produces zero RGB diff
        let diff_doc = make_fx_doc(vec![EffectInstance {
            id: "fx-diff".into(),
            effect_type: "builtin.time-difference@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("delta".into(), serde_json::json!(0.20)),
                ("time_offset".into(), serde_json::json!(0.20)),
                ("gain".into(), serde_json::json!(3.0)),
            ]),
        }]);
        let diff_moving = comp.render_frame(&diff_doc, 0.80, &opts);
        let moving_energy: u64 = diff_moving
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0] as u64 + px[1] as u64 + px[2] as u64)
            .sum();
        assert!(
            moving_energy > 50_000,
            "time-difference on moving real video must detect substantial inter-frame motion (got {moving_energy})"
        );

        // Static PNG with time-difference must yield zero RGB difference across timestamps!
        let static_png = tmp.join("static.png");
        save_frame_png(&raw_a, &static_png).unwrap();
        let mut static_diff_doc = diff_doc.clone();
        static_diff_doc.tracks[0].clips[0].kind = ClipKind::Image {
            src: static_png.to_string_lossy().into_owned(),
        };
        let diff_static = comp.render_frame(&static_diff_doc, 0.80, &opts);
        let static_energy: u64 = diff_static
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0] as u64 + px[1] as u64 + px[2] as u64)
            .sum();
        assert_eq!(
            static_energy, 0,
            "time-difference on static image must produce zero RGB delta"
        );

        // 4. wide-time & timewarp multi-frame sampling
        let comp_tw = RouteCCompositor::new();
        let wide_doc = make_fx_doc(vec![EffectInstance {
            id: "fx-wide".into(),
            effect_type: "builtin.wide-time@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("samples".into(), serde_json::json!(3)),
                ("frame_step".into(), serde_json::json!(0.08)),
            ]),
        }]);
        let wide_frame = comp_tw.render_frame(&wide_doc, 0.60, &opts);
        assert!(comp_tw.video_cache_stats().misses >= 3);
        let raw_060 = comp.render_frame(&raw_doc, 0.60, &opts);
        assert_ne!(wide_frame.data, raw_060.data);

        let tw_doc = make_fx_doc(vec![EffectInstance {
            id: "fx-tw".into(),
            effect_type: "builtin.timewarp@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("speed".into(), serde_json::json!(200.0)),
                ("samples".into(), serde_json::json!(3)),
            ]),
        }]);
        let raw_040 = comp.render_frame(&raw_doc, 0.40, &opts);
        let tw_040 = comp.render_frame(&tw_doc, 0.40, &opts);
        assert_ne!(
            tw_040.data, raw_040.data,
            "timewarp must sample neighbor/warped video frames distinct from raw frame at t=0.40s"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    fn generate_native_mp4_with_audio(
        dest: &Path,
        w: u32,
        h: u32,
        fps: u32,
        duration_sec: f64,
        stereo_48k: &[f32],
    ) {
        let total_frames = ((duration_sec * fps as f64).round() as usize).max(1);
        encode_video_avassetwriter(
            dest,
            NativeVideoCodec::H264,
            w,
            h,
            fps,
            total_frames,
            stereo_48k,
            &mut |idx| {
                let mut rgba = vec![0u8; (w * h * 4) as usize];
                let shift = ((idx * 11) % 200) as u8;
                for y in 0..h {
                    for x in 0..w {
                        let o = ((y * w + x) * 4) as usize;
                        rgba[o] = ((x * 255 / w.max(1)) as u8).saturating_add(shift / 4);
                        rgba[o + 1] = ((y * 255 / h.max(1)) as u8).saturating_add(shift / 3);
                        rgba[o + 2] = 180u8.saturating_sub(shift / 2);
                        rgba[o + 3] = 255;
                    }
                }
                rgba
            },
        )
        .expect("native AVAssetWriter MP4 generation must succeed without ffmpeg");
    }

    #[test]
    fn test_zero_ffmpeg_standalone_mp4_prores4444_and_avassetreader() {
        // Re-execute this exact test in a child process with `PATH=""` so parallel tests never race
        // on process environment variables AND `ffmpeg` is genuinely unreachable!
        if std::env::var_os("VIVA_RENDER_ZERO_FFMPEG_CHILD").is_none() {
            let exe = std::env::current_exe().expect("current_exe");
            let out = Command::new(exe)
                .env("PATH", "")
                .env("VIVA_RENDER_ZERO_FFMPEG_CHILD", "1")
                .args([
                    "--exact",
                    "interchange::tests::test_zero_ffmpeg_standalone_mp4_prores4444_and_avassetreader",
                    "--nocapture",
                ])
                .output()
                .expect("failed to launch isolated zero-PATH child test");
            assert!(
                out.status.success(),
                "zero-FFmpeg child test failed!\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }

        // Inside child process with PATH="": prove external `ffmpeg` cannot be spawned!
        assert!(
            Command::new("ffmpeg").arg("-version").output().is_err(),
            "ffmpeg must be unreachable when PATH is empty"
        );

        let tmp = unique_test_dir("zero-ffmpeg-standalone");
        let wav_path = tmp.join("tone_440.wav");
        generate_tone_wav(&wav_path, 0.8, 440.0, 0.3);

        let doc = TimelineDocument {
            id: "zero-ffmpeg".into(),
            composition_id: "main".into(),
            title: "Zero FFmpeg Native Export".into(),
            format_version: 2,
            fps: 30,
            width: 320,
            height: 180,
            duration: 0.6,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "titles".into(),
                    name: "Titles".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "hero-1".into(),
                        label: Some("Hero".into()),
                        start: 0.0,
                        duration: 0.6,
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
                        kind: ClipKind::Component {
                            composition_src: "components/viva-hero-title/index.html".into(),
                            backend: viva_timeline::ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([
                                ("title".into(), serde_json::json!("NATIVE APPLE")),
                                ("subtitle".into(), serde_json::json!("Zero FFmpeg Pipeline")),
                            ]),
                        },
                    }],
                },
                Track {
                    id: "a1".into(),
                    name: "Audio".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "aud-1".into(),
                        label: None,
                        start: 0.0,
                        duration: 0.6,
                        playback_rate: Some(1.0),
                        volume: Some(0.8),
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
                            src: wav_path.to_string_lossy().into_owned(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        let comp = RouteCCompositor::new();

        // 1. Export H.264 + AAC .mp4 with ZERO ffmpeg
        let mp4_path = tmp.join("standalone_h264.mp4");
        export_sequence(&comp, &doc, ExportFormat::Mp4, &mp4_path, None)
            .expect("native AVAssetWriter MP4 export must succeed with PATH=''");
        let probe_mp4 = probe_media_file(&mp4_path).expect("native probe MP4");
        assert!(probe_mp4.has_video && probe_mp4.has_audio);
        assert_eq!(probe_mp4.width, 320);
        assert_eq!(probe_mp4.height, 180);

        // 2. Decode audio directly from .mp4 via native AVAssetReader (ZERO ffmpeg!)
        let decoded_audio = decode_audio_to_48k_stereo(&mp4_path, 0.0, 0.5, 1.0)
            .expect("native AVAssetReader audio decode must succeed with PATH=''");
        assert!(decoded_audio.len() > 20_000);
        let rms: f64 = (decoded_audio
            .iter()
            .map(|s| 0.5 * ((s[0] as f64).powi(2) + (s[1] as f64).powi(2)))
            .sum::<f64>()
            / decoded_audio.len() as f64)
            .sqrt();
        assert!(
            rms > 0.02,
            "decoded native MP4 audio must carry audible 440Hz tone (rms={rms:.4})"
        );

        // 3. Verify frame-PTS video cache quantization (two timestamps in same 30fps frame -> hit!)
        let dec = crate::video_decoder::VideoFrameDecoder::new();
        let f_a = dec.decode_frame(&mp4_path, 0.200, 160, 90).unwrap();
        let f_b = dec.decode_frame(&mp4_path, 0.212, 160, 90).unwrap();
        assert_eq!(f_a.data, f_b.data);
        let stats = dec.stats();
        assert_eq!(
            stats.misses, 1,
            "timestamps 0.200s and 0.212s in same 30fps frame must decode only once, got misses={}",
            stats.misses
        );
        assert_eq!(stats.hits, 1, "expected 1 PTS-quantized cache hit");

        // 4. Export ProRes 4444 Alpha .mov (Straight & Premultiplied) with ZERO ffmpeg
        let mov_straight = tmp.join("standalone_alpha_straight.mov");
        let mov_premul = tmp.join("standalone_alpha_premul.mov");
        export_transparent_mov(
            &comp,
            &doc,
            &mov_straight,
            AlphaExportMode::Straight,
            true,
            None,
        )
        .expect("native ProRes 4444 straight export must succeed with PATH=''");
        export_transparent_mov(
            &comp,
            &doc,
            &mov_premul,
            AlphaExportMode::Premultiplied,
            true,
            None,
        )
        .expect("native ProRes 4444 premultiplied export must succeed with PATH=''");
        let probe_mov = probe_media_file(&mov_straight).expect("native probe ProRes 4444 MOV");
        assert!(probe_mov.has_video && probe_mov.has_audio);
        let mov_audio = decode_audio_to_48k_stereo(&mov_straight, 0.0, 0.5, 1.0)
            .expect("native AVAssetReader decode of ProRes MOV audio must succeed with PATH=''");
        assert!(mov_audio.len() > 20_000);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_ordered_effect_chain_2d_affine_overrides_and_coretext_hero_title() {
        let tmp = unique_test_dir("ordered-fx-affine-hero");
        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: 320,
            height: 180,
            show_safe_zones: false,
            project_root: None,
        };

        // 1. Ordered effect stack: [ColorGrade/Invert, Echo] MUST differ from [Echo, ColorGrade/Invert]
        let make_stack_doc = |effects: Vec<EffectInstance>| TimelineDocument {
            id: "stack-order".into(),
            composition_id: "main".into(),
            title: "Stack Order Test".into(),
            format_version: 2,
            fps: 30,
            width: 320,
            height: 180,
            duration: 2.0,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "proc-shot".into(),
                    label: None,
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
                    effects,
                    style: None,
                    kind: ClipKind::Video {
                        src: "@project/media/procedural.mp4".into(),
                        media_start: 0.0,
                        muted: true,
                    },
                }],
            }],
        };

        let fx_grade = EffectInstance {
            id: "fx-invert".into(),
            effect_type: "builtin.invert@1".into(),
            enabled: true,
            params: BTreeMap::new(),
        };
        let fx_echo = EffectInstance {
            id: "fx-echo".into(),
            effect_type: "builtin.echo@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("samples".into(), serde_json::json!(4)),
                ("echo_time".into(), serde_json::json!(0.12)),
                ("decay".into(), serde_json::json!(0.7)),
                ("operator".into(), serde_json::json!("screen")),
            ]),
        };

        let grade_before_echo = comp.render_frame(
            &make_stack_doc(vec![fx_grade.clone(), fx_echo.clone()]),
            0.8,
            &opts,
        );
        let echo_before_grade =
            comp.render_frame(&make_stack_doc(vec![fx_echo, fx_grade]), 0.8, &opts);
        assert_ne!(
            grade_before_echo.data, echo_before_grade.data,
            "color grade BEFORE temporal echo must produce distinct output from color grade AFTER temporal echo"
        );

        // 2. Full 2D affine CanvasOverrideSet (x, y, scale, rotation, crop, opacity, fitMode)
        let quad_png = tmp.join("quadrants.png");
        let mut quad = viva_effects::RgbaFrame::new_solid(320, 180, [0, 0, 0, 255]);
        for y in 0..180 {
            for x in 0..320 {
                let col = match (x < 160, y < 90) {
                    (true, true) => [240, 30, 30, 255],    // Top-left: Red
                    (false, true) => [30, 230, 40, 255],   // Top-right: Green
                    (true, false) => [40, 60, 240, 255],   // Bottom-left: Blue
                    (false, false) => [240, 220, 30, 255], // Bottom-right: Yellow
                };
                quad.set_pixel(x, y, col);
            }
        }
        save_frame_png(&quad, &quad_png).unwrap();

        let render_with_override = |ov: CanvasOverrideSet| {
            let mut clip = Clip {
                id: "img-ov".into(),
                label: None,
                start: 0.0,
                duration: 1.0,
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
                    src: quad_png.to_string_lossy().into_owned(),
                },
            };
            set_clip_overrides(&mut clip, &ov).unwrap();
            let doc = TimelineDocument {
                id: "ov-doc".into(),
                composition_id: "main".into(),
                title: "Overrides".into(),
                format_version: 2,
                fps: 30,
                width: 320,
                height: 180,
                duration: 1.0,
                main_magnet_track_id: None,
                transitions: vec![],
                markers: vec![],
                tracks: vec![Track {
                    id: "v1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![clip],
                }],
            };
            comp.render_frame_ext(&doc, 0.2, &opts, true, true)
        };

        // Translation (x=+80, y=+40) leaves top-left (10,10) transparent and moves Red to (100,60)
        let shifted = render_with_override(CanvasOverrideSet {
            x: Some(80.0),
            y: Some(40.0),
            ..Default::default()
        });
        assert_eq!(shifted.get_pixel(10, 10)[3], 0);
        let p_red = shifted.get_pixel(100, 60);
        assert!(
            p_red[0] > 200 && p_red[1] < 80,
            "expected shifted Red, got {p_red:?}"
        );

        // Scale (0.5x, 0.5x) reduces opaque pixel area by ~4x
        let scaled = render_with_override(CanvasOverrideSet {
            scale_x: Some(0.5),
            scale_y: Some(0.5),
            ..Default::default()
        });
        let (_, _, _, scaled_px) = visible_alpha_centroid(&scaled);
        assert!(
            scaled_px > 12_000 && scaled_px < 17_000,
            "0.5x scale on 320x180 should cover ~14400 px, got {scaled_px}"
        );

        // Rotation (+90 deg clockwise) rotates Red from top-left to top-right
        let rotated = render_with_override(CanvasOverrideSet {
            rotation: Some(90.0),
            ..Default::default()
        });
        let p_rot = rotated.get_pixel(190, 60);
        assert!(
            p_rot[0] > 200 && p_rot[1] < 80,
            "90° clockwise rotation must move Red quadrant to top-right, got {p_rot:?}"
        );

        // fitMode: "contain" vs "cover" inside a square 160x160 box on a 320x180 (16:9) image
        let box_contain = render_with_override(CanvasOverrideSet {
            width: Some(160.0),
            height: Some(160.0),
            fit_mode: Some("contain".into()),
            ..Default::default()
        });
        let box_cover = render_with_override(CanvasOverrideSet {
            width: Some(160.0),
            height: Some(160.0),
            fit_mode: Some("cover".into()),
            ..Default::default()
        });
        let (_, _, _, contain_px) = visible_alpha_centroid(&box_contain);
        let (_, _, _, cover_px) = visible_alpha_centroid(&box_cover);
        assert!(
            cover_px > contain_px + 8_000,
            "fitMode='cover' ({cover_px} px) must fill full 160x160 box (~25600) vs 'contain' ({contain_px} px, ~14400)"
        );

        // Crop + Opacity combined
        let cropped = render_with_override(CanvasOverrideSet {
            crop: Some(CropInsets {
                top: 25.0,
                right: 25.0,
                bottom: 25.0,
                left: 25.0,
            }),
            opacity: Some(0.5),
            ..Default::default()
        });
        assert_eq!(cropped.get_pixel(10, 10)[3], 0);
        let center_a = cropped.get_pixel(160, 90)[3];
        assert!(
            (115..=140).contains(&center_a),
            "expected ~50% opacity at center, got alpha={center_a}"
        );

        // 3. Track-1 CoreText Hero Title renders real distinct typography per title text
        let make_hero = |title: &str, subtitle: &str| {
            let doc = TimelineDocument {
                id: "hero-test".into(),
                composition_id: "main".into(),
                title: "Hero".into(),
                format_version: 2,
                fps: 30,
                width: 320,
                height: 180,
                duration: 2.0,
                main_magnet_track_id: None,
                transitions: vec![],
                markers: vec![],
                tracks: vec![Track {
                    id: "titles".into(),
                    name: "Titles".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "hero-clip".into(),
                        label: None,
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
                        kind: ClipKind::Component {
                            composition_src: "components/viva-hero-title/index.html".into(),
                            backend: viva_timeline::ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([
                                ("title".into(), serde_json::json!(title)),
                                ("subtitle".into(), serde_json::json!(subtitle)),
                            ]),
                        },
                    }],
                }],
            };
            comp.render_frame_ext(&doc, 0.8, &opts, true, true)
        };
        let hero_a = make_hero("CHAPTER ONE", "Opening Sequence");
        let hero_b = make_hero("GRAND FINALE", "Closing Credits");
        assert!(visible_alpha_centroid(&hero_a).3 > 500);
        assert_ne!(
            hero_a.data, hero_b.data,
            "Track-1 CoreText Hero Title cards with different title strings must render distinct real typography"
        );

        // 4. Karaoke caption progressive highlight sweep
        let karaoke_doc = make_caption_doc(
            "captions",
            "components/viva-caption/index.html",
            BTreeMap::from([
                (
                    "text".into(),
                    serde_json::json!("Karaoke Highlight Test Line"),
                ),
                ("karaoke".into(), serde_json::json!(true)),
                ("color".into(), serde_json::json!("#FFFFFF")),
                ("highlightColor".into(), serde_json::json!("#FFE033")),
                ("fontSize".into(), serde_json::json!("8vh")),
            ]),
        );
        let k_early = comp.render_frame_ext(&karaoke_doc, 0.4, &opts, true, true);
        let k_late = comp.render_frame_ext(&karaoke_doc, 1.8, &opts, true, true);
        let count_yellow = |f: &viva_effects::RgbaFrame| -> usize {
            f.data
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 120 && px[0] > 200 && px[1] > 180 && px[2] < 120)
                .count()
        };
        let y_early = count_yellow(&k_early);
        let y_late = count_yellow(&k_late);
        assert!(
            y_late > y_early + 20,
            "karaoke sweep must highlight significantly more pixels later in clip (early={y_early}, late={y_late})"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_speed_curve_video_audio_reverse_crossfade_reverb_window_and_qa_gates() {
        let tmp = unique_test_dir("audio-speed-reverse-qa-gates");
        let sr = MIX_SAMPLE_RATE as usize;

        // Build 1.0s asymmetric audio: loud 440Hz in [0.0..0.45s], near-silent in [0.55..1.0s]
        let mut asym_interleaved = Vec::with_capacity(sr * 2);
        let mut asym_stereo = Vec::with_capacity(sr);
        for i in 0..sr {
            let t = i as f64 / sr as f64;
            let amp = if t < 0.45 { 0.45_f32 } else { 0.01_f32 };
            let s = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * amp;
            asym_interleaved.push(s);
            asym_interleaved.push(s);
            asym_stereo.push([s, s]);
        }

        let asym_mp4 = tmp.join("asym_video.mp4");
        generate_native_mp4_with_audio(&asym_mp4, 160, 90, 30, 1.0, &asym_interleaved);
        let asym_wav = tmp.join("asym_audio.wav");
        write_wav_pcm16_stereo(&asym_wav, &asym_stereo, MIX_SAMPLE_RATE).unwrap();

        let slice_rms = |samples: &[[f32; 2]], s0: f64, s1: f64| -> f64 {
            let i0 = ((s0 * sr as f64).round() as usize).min(samples.len());
            let i1 = ((s1 * sr as f64).round() as usize).min(samples.len());
            if i1 <= i0 {
                return 0.0;
            }
            let sum_sq: f64 = samples[i0..i1]
                .iter()
                .map(|s| 0.5 * ((s[0] as f64).powi(2) + (s[1] as f64).powi(2)))
                .sum();
            (sum_sq / (i1 - i0) as f64).sqrt()
        };

        // 1. `<video>` clip with `speed_curve.is_some()` MUST NOT be skipped, AND reverse puts loud energy in 2nd half!
        let make_speed_video_doc = |reverse: bool| TimelineDocument {
            id: "speed-vid".into(),
            composition_id: "main".into(),
            title: "SpeedCurve Video Audio".into(),
            format_version: 2,
            fps: 30,
            width: 160,
            height: 90,
            duration: 1.0,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "vid-speed".into(),
                    label: None,
                    start: 0.0,
                    duration: 1.0,
                    playback_rate: None,
                    volume: Some(1.0),
                    fade_in: None,
                    fade_out: None,
                    disabled: false,
                    link_group: None,
                    anchor_start: None,
                    anchor_end: None,
                    speed_curve: Some(SpeedCurve {
                        version: 1,
                        reverse,
                        keys: vec![
                            SpeedKey {
                                t: 0.0,
                                rate: 1.0,
                                ease: "linear".into(),
                            },
                            SpeedKey {
                                t: 1.0,
                                rate: 1.0,
                                ease: "linear".into(),
                            },
                        ],
                    }),
                    volume_envelope: None,
                    effects: vec![],
                    style: None,
                    kind: ClipKind::Video {
                        src: asym_mp4.to_string_lossy().into_owned(),
                        media_start: 0.0,
                        muted: false,
                    },
                }],
            }],
        };

        let fwd_mix = mix_timeline_audio(&make_speed_video_doc(false), None).unwrap();
        assert_eq!(
            fwd_mix.active_clips_mixed, 1,
            "<video> clip with SpeedCurve must be mixed, never skipped"
        );
        let fwd_first = slice_rms(&fwd_mix.samples, 0.05, 0.40);
        let fwd_second = slice_rms(&fwd_mix.samples, 0.60, 0.95);
        assert!(
            fwd_first > fwd_second * 4.0,
            "forward SpeedCurve video audio must be loud in 1st half ({fwd_first:.4} vs {fwd_second:.4})"
        );

        let rev_mix = mix_timeline_audio(&make_speed_video_doc(true), None).unwrap();
        assert_eq!(rev_mix.active_clips_mixed, 1);
        let rev_first = slice_rms(&rev_mix.samples, 0.05, 0.40);
        let rev_second = slice_rms(&rev_mix.samples, 0.60, 0.95);
        assert!(
            rev_second > rev_first * 4.0,
            "reversed SpeedCurve video audio must put loud half in 2nd half ({rev_second:.4} vs {rev_first:.4})"
        );

        // Also test negative `playback_rate: Some(-1.0)` on `<audio>` clip
        let neg_audio = decode_audio_to_48k_stereo(&asym_wav, 0.0, 1.0, -1.0).unwrap();
        assert!(
            slice_rms(&neg_audio, 0.60, 0.95) > slice_rms(&neg_audio, 0.05, 0.40) * 4.0,
            "negative playback_rate must reverse audio waveform"
        );

        // Verify WSOLA pitch preservation: 440Hz tone at 1.5x rate keeps ~440Hz pitch (not 660Hz!)
        let tone_2s = tmp.join("tone_440_2s.wav");
        generate_tone_wav(&tone_2s, 2.0, 440.0, 0.35);
        let stretched = decode_audio_to_48k_stereo(&tone_2s, 0.0, 1.0, 1.5).unwrap();
        assert_eq!(stretched.len(), sr);
        let mut zc = 0usize;
        for w in stretched[sr / 10..sr * 9 / 10].windows(2) {
            if (w[0][0] <= 0.0 && w[1][0] > 0.0) || (w[0][0] >= 0.0 && w[1][0] < 0.0) {
                zc += 1;
            }
        }
        let est_hz = (zc as f64 / 2.0) / 0.8;
        assert!(
            (est_hz - 440.0).abs() < 65.0,
            "WSOLA at 1.5x must preserve ~440Hz pitch instead of shifting to 660Hz (got {est_hz:.1} Hz)"
        );

        // 2. Equal-power crossfade handles across adjacent clips (no -3dB dip or hard cut!)
        let tone_b = tmp.join("tone_660_2s.wav");
        generate_tone_wav(&tone_b, 2.0, 660.0, 0.35);
        let xfade_doc = TimelineDocument {
            id: "xfade-handles".into(),
            composition_id: "main".into(),
            title: "Crossfade Handles".into(),
            format_version: 2,
            fps: 30,
            width: 160,
            height: 90,
            duration: 2.0,
            main_magnet_track_id: None,
            transitions: vec![TransitionItem {
                id: "xf-1".into(),
                from: "a-from".into(),
                to: "a-to".into(),
                transition_type: "builtin.dissolve@1".into(),
                start: 0.8,
                duration: 0.4,
                params: BTreeMap::new(),
                audio: "crossfade".into(),
            }],
            markers: vec![],
            tracks: vec![Track {
                id: "a1".into(),
                name: "Audio".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![
                    Clip {
                        id: "a-from".into(),
                        label: None,
                        start: 0.0,
                        duration: 1.0,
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
                            src: tone_2s.to_string_lossy().into_owned(),
                            media_start: 0.0,
                        },
                    },
                    Clip {
                        id: "a-to".into(),
                        label: None,
                        start: 1.0,
                        duration: 1.0,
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
                            src: tone_b.to_string_lossy().into_owned(),
                            media_start: 0.5, // pre-roll handle available!
                        },
                    },
                ],
            }],
        };
        let xf_mix = mix_timeline_audio(&xfade_doc, None).unwrap();
        let steady_rms = slice_rms(&xf_mix.samples, 0.2, 0.6);
        let cut_rms = slice_rms(&xf_mix.samples, 0.92, 1.08);
        assert!(
            cut_rms > steady_rms * 0.85,
            "equal-power crossfade with real handles must not dip -3dB at cut point (cut={cut_rms:.4}, steady={steady_rms:.4})"
        );

        // 3. Reverb DSP tail rings out naturally past `clip.end()` (up to 1.5s!)
        let reverb_doc = TimelineDocument {
            id: "reverb-tail".into(),
            composition_id: "main".into(),
            title: "Reverb Tail".into(),
            format_version: 2,
            fps: 30,
            width: 160,
            height: 90,
            duration: 2.5,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "a1".into(),
                name: "Audio".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "rev-clip".into(),
                    label: None,
                    start: 0.0,
                    duration: 0.5,
                    playback_rate: Some(1.0),
                    volume: Some(1.0),
                    fade_in: None,
                    fade_out: Some(0.05),
                    disabled: false,
                    link_group: None,
                    anchor_start: None,
                    anchor_end: None,
                    speed_curve: None,
                    volume_envelope: None,
                    effects: vec![EffectInstance {
                        id: "fx-rev".into(),
                        effect_type: "builtin.audio-reverb@1".into(),
                        enabled: true,
                        params: BTreeMap::from([
                            ("room_size".into(), serde_json::json!(0.88)),
                            ("damping".into(), serde_json::json!(0.2)),
                            ("mix".into(), serde_json::json!(0.65)),
                        ]),
                    }],
                    style: None,
                    kind: ClipKind::Audio {
                        src: tone_2s.to_string_lossy().into_owned(),
                        media_start: 0.0,
                    },
                }],
            }],
        };
        let rev_tail_mix = mix_timeline_audio(&reverb_doc, None).unwrap();
        let tail_rms = slice_rms(&rev_tail_mix.samples, 0.60, 1.30);
        assert!(
            tail_rms > 0.002,
            "audio-reverb tail must ring out past clip.end()=0.5s (got tail_rms={tail_rms:.5})"
        );

        // 4. Window-sliced mixer matches exact slice of full mix & skips clips outside window
        let win_mix = mix_timeline_audio_window(&xfade_doc, 0.5, 1.0, None).unwrap();
        assert_eq!(win_mix.samples.len(), sr);
        let full_slice = &xf_mix.samples[sr / 2..sr / 2 + sr];
        let max_diff = win_mix
            .samples
            .iter()
            .zip(full_slice.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "window-sliced mix must match exact slice of full mix (max_diff={max_diff})"
        );
        let win_wav = tmp.join("window_slice.wav");
        let win_metrics =
            render_timeline_audio_window_wav(&xfade_doc, 0.5, 1.0, &win_wav, None).unwrap();
        assert!(win_wav.exists());
        assert_eq!(win_metrics.sample_rate, MIX_SAMPLE_RATE);

        // 5. Real gating QaReport.passed == false on all-black, missing-media, and severely clipped timelines!
        let comp = RouteCCompositor::new();

        // 5a. All-black visual timeline
        let black_png = tmp.join("all_black.png");
        let black_frame = viva_effects::RgbaFrame::new_solid(160, 90, [0, 0, 0, 255]);
        save_frame_png(&black_frame, &black_png).unwrap();
        let black_doc = TimelineDocument {
            id: "qa-black".into(),
            composition_id: "main".into(),
            title: "All Black".into(),
            format_version: 2,
            fps: 10,
            width: 160,
            height: 90,
            duration: 1.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "blk-1".into(),
                    label: None,
                    start: 0.0,
                    duration: 1.0,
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
                        src: black_png.to_string_lossy().into_owned(),
                    },
                }],
            }],
        };
        let qa_black = review_timeline_output(&comp, &black_doc, 4.0);
        assert!(
            !qa_black.passed,
            "all-black visual timeline MUST fail QaReport.passed"
        );
        assert!(
            qa_black
                .issues
                .iter()
                .any(|i| i.check == "black_timeline" && i.severity == "error")
        );

        // 5b. Missing referenced on-disk media source
        let missing_doc = TimelineDocument {
            id: "qa-missing".into(),
            composition_id: "main".into(),
            title: "Missing Media".into(),
            format_version: 2,
            fps: 10,
            width: 160,
            height: 90,
            duration: 1.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "miss-1".into(),
                    label: None,
                    start: 0.0,
                    duration: 1.0,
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
                    kind: ClipKind::Video {
                        src: "@project/media/does_not_exist.mp4".into(),
                        media_start: 0.0,
                        muted: false,
                    },
                }],
            }],
        };
        let qa_missing =
            crate::qa::review_timeline_output_with_root(&comp, &missing_doc, 2.0, Some(&tmp));
        assert!(
            !qa_missing.passed,
            "missing referenced on-disk media MUST fail QaReport.passed"
        );
        assert!(
            qa_missing
                .issues
                .iter()
                .any(|i| i.check == "missing_media" && i.severity == "error")
        );

        // 5c. Severely clipped audio (>= 64 clipped samples / true peak > +1.5 dBTP)
        let clipped_doc = TimelineDocument {
            id: "qa-clipped".into(),
            composition_id: "main".into(),
            title: "Clipped Audio".into(),
            format_version: 2,
            fps: 10,
            width: 160,
            height: 90,
            duration: 1.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "a1".into(),
                name: "A1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "clip-hot".into(),
                    label: None,
                    start: 0.0,
                    duration: 1.0,
                    playback_rate: Some(1.0),
                    volume: Some(4.0), // pushes 0.35 tone into severe > +2 dBTP clipping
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
                        src: tone_2s.to_string_lossy().into_owned(),
                        media_start: 0.0,
                    },
                }],
            }],
        };
        let qa_clipped = review_timeline_output(&comp, &clipped_doc, 2.0);
        assert!(
            !qa_clipped.passed,
            "severely clipped audio MUST fail QaReport.passed"
        );
        assert!(
            qa_clipped
                .issues
                .iter()
                .any(|i| i.check == "audio_clipping" && i.severity == "error")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_nle_interchange_fcpxml_1_11_otio_gaps_jianying_materials_and_premiere_probe() {
        let tmp = unique_test_dir("nle-specs-complete");
        let media_dir = tmp.join("media");
        fs::create_dir_all(&media_dir).unwrap();

        // Create real on-disk assets: 2.0s video+audio MP4 (video-only MP4? No, include audio!), PNG image, and 2.0s WAV BGM
        let main_mp4 = media_dir.join("main_shot.mp4");
        let broll_png = media_dir.join("broll_card.png");
        let bgm_wav = media_dir.join("bgm_bed.wav");

        // 2.0s @ 30fps (60 frames) video-only MP4 + separate 2.0s WAV + real PNG (100% native, zero ffmpeg!)
        generate_native_mp4_with_audio(&main_mp4, 320, 180, 30, 2.0, &[]);
        save_frame_png(
            &viva_effects::RgbaFrame::new_solid(320, 180, [40, 120, 220, 255]),
            &broll_png,
        )
        .unwrap();
        generate_tone_wav(&bgm_wav, 2.5, 220.0, 0.25);

        let doc = TimelineDocument {
            id: "nle-complete".into(),
            composition_id: "main".into(),
            title: "Viva NLE Interchange Complete".into(),
            format_version: 2,
            fps: 30,
            width: 320,
            height: 180,
            duration: 3.0,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![TransitionItem {
                id: "tr-v1".into(),
                from: "shot-1".into(),
                to: "shot-2".into(),
                transition_type: "builtin.dissolve@1".into(),
                start: 0.4,
                duration: 0.2,
                params: BTreeMap::new(),
                audio: "none".into(),
            }],
            markers: vec![MarkerItem {
                id: "mk-1".into(),
                t: 1.0,
                label: "Chapter One".into(),
                kind: "chapter".into(),
            }],
            tracks: vec![
                // Track 0 (topmost): Captions
                Track {
                    id: "captions".into(),
                    name: "Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "cap-1".into(),
                        label: Some("Sub 1".into()),
                        start: 0.5,
                        duration: 1.0,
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
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: viva_timeline::ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("Hello NLE"),
                            )]),
                        },
                    }],
                },
                // Track 1: Non-contiguous B-roll overlay starting at t = 1.2s (must emit Gap.1 in OTIO & lane="1" in FCPXML!)
                Track {
                    id: "v2".into(),
                    name: "B-Roll Overlay".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "broll-img".into(),
                        label: Some("B-Roll Card".into()),
                        start: 1.2,
                        duration: 0.8,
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
                            src: "@project/media/broll_card.png".into(),
                        },
                    }],
                },
                // Track 2: Primary Video Spine (two trimmed clips from the 2.0s / 60-frame source MP4!)
                Track {
                    id: "v1".into(),
                    name: "Main Video".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        Clip {
                            id: "shot-1".into(),
                            label: Some("Intro Shot".into()),
                            start: 0.0,
                            duration: 0.5, // trimmed to 15 frames of 60-frame source!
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
                                src: "@project/media/main_shot.mp4".into(),
                                media_start: 0.0,
                                muted: true,
                            },
                        },
                        Clip {
                            id: "shot-2".into(),
                            label: Some("Second Shot".into()),
                            start: 0.5,
                            duration: 1.0,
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
                                src: "@project/media/main_shot.mp4".into(),
                                media_start: 0.5,
                                muted: true,
                            },
                        },
                    ],
                },
                // Track 3: Audio BGM track starting at t = 0.5s
                Track {
                    id: "a1".into(),
                    name: "BGM Music".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "bgm-1".into(),
                        label: Some("Music Bed".into()),
                        start: 0.5,
                        duration: 2.0,
                        playback_rate: Some(1.0),
                        volume: Some(0.6),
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
                            src: "@project/media/bgm_bed.wav".into(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        let comp = RouteCCompositor::new();

        // 1. FCPXML 1.11 DTD-compliant `<resources><asset>`, `<spine>`, `lane="1"`, `lane="-1"`, `<title>`, `<transition>`, `<marker>`
        let fcpxml_path = tmp.join("complete.fcpxml");
        export_sequence(&comp, &doc, ExportFormat::Fcpxml, &fcpxml_path, Some(&tmp)).unwrap();
        let fcpxml = fs::read_to_string(&fcpxml_path).unwrap();
        assert!(fcpxml.contains("<resources>"));
        assert!(fcpxml.contains("<format id=\"r1\""));
        assert!(
            fcpxml.contains("<asset id=\"r2\"") && fcpxml.contains("src=\"file:///"),
            "FCPXML must declare deduplicated <asset> entries with file:/// URIs:\n{fcpxml}"
        );
        // main_shot.mp4 referenced by 2 clips must be deduplicated into ONE <asset>
        assert_eq!(
            fcpxml.matches("main_shot.mp4").count(),
            2, // once in name="main_shot.mp4", once in src="file:///.../main_shot.mp4"
            "main_shot.mp4 should appear in exactly one deduplicated <asset> resource:\n{fcpxml}"
        );
        assert!(fcpxml.contains("<asset-clip ref=\"r2\""));
        assert!(fcpxml.contains("lane=\"1\""));
        assert!(fcpxml.contains("lane=\"2\""));
        assert!(fcpxml.contains("lane=\"-1\""));
        assert!(fcpxml.contains("role=\"music\""));
        assert!(fcpxml.contains("<title "));
        assert!(fcpxml.contains("<transition "));
        assert!(fcpxml.contains("<marker "));

        // 2. DaVinci Resolve OTIO: `Gap.1` preservation, Image `source_range`, `Transition.1`, `Marker.2`, plain paths
        let otio_path = tmp.join("complete.otio");
        export_sequence(&comp, &doc, ExportFormat::Otio, &otio_path, Some(&tmp)).unwrap();
        let otio_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&otio_path).unwrap()).unwrap();
        let otio_tracks = otio_val["tracks"]["children"].as_array().unwrap();
        let broll_track = otio_tracks
            .iter()
            .find(|t| t["name"] == "B-Roll Overlay")
            .expect("B-Roll track must exist in OTIO");
        let broll_children = broll_track["children"].as_array().unwrap();
        assert_eq!(
            broll_children[0]["OTIO_SCHEMA"], "Gap.1",
            "non-contiguous B-roll at 1.2s MUST be preceded by Gap.1 in OTIO"
        );
        assert_eq!(
            broll_children[0]["source_range"]["duration"]["value"], 36.0,
            "Gap.1 before 1.2s at 30fps must be 36 frames"
        );
        assert_eq!(broll_children[1]["OTIO_SCHEMA"], "Clip.2");
        assert!(
            broll_children[1]["source_range"].is_object(),
            "OTIO Image clip MUST carry source_range"
        );
        let img_url = broll_children[1]["media_reference"]["target_url"]
            .as_str()
            .unwrap();
        assert!(
            !img_url.starts_with("file://") && img_url.ends_with("media/broll_card.png"),
            "OTIO target_url must be plain unencoded local path, got: {img_url}"
        );
        let v1_track = otio_tracks
            .iter()
            .find(|t| t["name"] == "Main Video")
            .unwrap();
        assert!(
            v1_track["children"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["OTIO_SCHEMA"] == "Transition.1"),
            "OTIO must include Transition.1 object"
        );
        assert!(
            otio_val["tracks"]["markers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["OTIO_SCHEMA"] == "Marker.2" && m["name"] == "Chapter One"),
            "OTIO must include Marker.2 objects"
        );

        // 3. Jianying Pro Draft: non-empty `materials.videos`, `materials.audios`, `materials.texts` + valid relink IDs
        let jy_dir = tmp.join("jy_complete");
        export_sequence(&comp, &doc, ExportFormat::Jianying, &jy_dir, Some(&tmp)).unwrap();
        let jy: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(jy_dir.join("draft_content.json")).unwrap())
                .unwrap();
        let jy_videos = jy["materials"]["videos"].as_array().unwrap();
        let jy_audios = jy["materials"]["audios"].as_array().unwrap();
        let jy_texts = jy["materials"]["texts"].as_array().unwrap();
        assert!(
            jy_videos
                .iter()
                .any(|v| v["type"] == "video" && v["duration"].as_i64().unwrap() >= 1_900_000),
            "Jianying materials.videos must contain probed video asset"
        );
        assert!(
            jy_videos
                .iter()
                .any(|v| v["type"] == "photo" && v["width"] == 320 && v["height"] == 180),
            "Jianying materials.videos must contain photo asset"
        );
        assert!(
            jy_audios
                .iter()
                .any(|a| a["duration"].as_i64().unwrap() >= 2_400_000),
            "Jianying materials.audios must contain probed audio asset"
        );
        assert!(!jy_texts.is_empty());

        let mut known_mat_ids = std::collections::HashSet::new();
        for item in jy_videos
            .iter()
            .chain(jy_audios.iter())
            .chain(jy_texts.iter())
        {
            known_mat_ids.insert(item["id"].as_str().unwrap().to_string());
        }
        for track in jy["tracks"].as_array().unwrap() {
            for seg in track["segments"].as_array().unwrap() {
                let mid = seg["material_id"].as_str().unwrap();
                assert!(
                    known_mat_ids.contains(mid),
                    "Jianying segment material_id '{mid}' must resolve inside materials.videos/audios/texts"
                );
            }
        }

        // 4. Premiere Pro XML (`export_premiere_xml_with_root`): real probed source `<file><duration>` (60 frames, NOT trimmed 15!)
        let xml_path = tmp.join("premiere_probed.xml");
        export_premiere_xml_with_root(&doc, &xml_path, Some(&tmp)).unwrap();
        let xml = fs::read_to_string(&xml_path).unwrap();
        assert!(
            xml.contains("<out>15</out>") && xml.contains("<duration>60</duration>"),
            "Premiere XML must keep trimmed <out>15</out> while probing real 2.0s source <file><duration>60</duration>:\n{xml}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_prores4444_alpha_128_straight_vs_premultiplied_no_double_darken() {
        let tmp = unique_test_dir("prores4444-alpha128");
        let w = 160u32;
        let h = 90u32;

        // Build a straight RGBA8 PNG with transparent border [0,0,0,0] and semi-transparent
        // center patch [200, 100, 50, 128] (alpha = 128/255 ≈ 0.502).
        let png_path = tmp.join("semi_alpha_128.png");
        let mut img_frame = viva_effects::RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 15..75 {
            for x in 20..140 {
                img_frame.set_pixel(x, y, [200, 100, 50, 128]);
            }
        }
        save_frame_png(&img_frame, &png_path).unwrap();

        let doc = TimelineDocument {
            id: "alpha-128".into(),
            composition_id: "main".into(),
            title: "ProRes 4444 Alpha 128 Test".into(),
            format_version: 2,
            fps: 30,
            width: w,
            height: h,
            duration: 0.2,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "Overlay".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![Clip {
                    id: "semi-layer".into(),
                    label: None,
                    start: 0.0,
                    duration: 0.2,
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
                        src: png_path.to_string_lossy().into_owned(),
                    },
                }],
            }],
        };

        let comp = RouteCCompositor::new();
        let pixel_at = |rgba: &[u8], width: u32, x: u32, y: u32| -> [u8; 4] {
            let idx = ((y * width + x) * 4) as usize;
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        };

        // 1. Premultiplied export: Swift premultiplies straight [200,100,50,128] ONCE -> ~[100,50,25,128],
        // NEVER double-darkened ~[50,25,12,128], with PremultipliedAlpha CVImageBuffer attachment.
        let premul_mov = tmp.join("alpha128_premul.mov");
        export_transparent_mov(
            &comp,
            &doc,
            &premul_mov,
            AlphaExportMode::Premultiplied,
            true,
            None,
        )
        .expect("Premultiplied ProRes 4444 export must succeed");

        let (pw, ph, p_is_premul, p_raw) =
            viva_apple_sys::read_raw_video_frame_bgra_attachment(&premul_mov, 0.0)
                .expect("read_raw_video_frame_bgra_attachment Premultiplied failed");
        assert_eq!((pw, ph), (w, h));
        assert!(
            p_is_premul,
            "AlphaExportMode::Premultiplied must tag PremultipliedAlpha attachment"
        );
        let p_corner = pixel_at(&p_raw, pw, 2, 2);
        assert!(
            p_corner[3] <= 4,
            "Premultiplied corner pixel must remain transparent, got {p_corner:?}"
        );
        let p_center = pixel_at(&p_raw, pw, w / 2, h / 2);
        assert!(
            p_center[0] > 75
                && (i32::from(p_center[0]) - 100).abs() <= 10
                && (i32::from(p_center[1]) - 50).abs() <= 10
                && (i32::from(p_center[2]) - 25).abs() <= 10
                && (i32::from(p_center[3]) - 128).abs() <= 6,
            "Premultiplied ProRes 4444 must store single-premultiplied ~[100,50,25,128] (never double-darkened ~[50,25,12]), got {p_center:?}"
        );

        // 2. Straight export: Swift writes un-premultiplied straight ~[200,100,50,128] with StraightAlpha attachment.
        let straight_mov = tmp.join("alpha128_straight.mov");
        export_transparent_mov(
            &comp,
            &doc,
            &straight_mov,
            AlphaExportMode::Straight,
            true,
            None,
        )
        .expect("Straight ProRes 4444 export must succeed");

        let (sw, sh, s_is_premul, s_raw) =
            viva_apple_sys::read_raw_video_frame_bgra_attachment(&straight_mov, 0.0)
                .expect("read_raw_video_frame_bgra_attachment Straight failed");
        assert_eq!((sw, sh), (w, h));
        assert!(
            !s_is_premul,
            "AlphaExportMode::Straight must tag StraightAlpha attachment (is_premultiplied == false)"
        );
        let s_corner = pixel_at(&s_raw, sw, 2, 2);
        assert!(
            s_corner[3] <= 4,
            "Straight corner pixel must remain transparent, got {s_corner:?}"
        );
        let s_center = pixel_at(&s_raw, sw, w / 2, h / 2);
        assert!(
            (i32::from(s_center[0]) - 200).abs() <= 12
                && (i32::from(s_center[1]) - 100).abs() <= 12
                && (i32::from(s_center[2]) - 50).abs() <= 12
                && (i32::from(s_center[3]) - 128).abs() <= 6,
            "Straight ProRes 4444 must store straight un-premultiplied ~[200,100,50,128], got {s_center:?}"
        );

        // 3. decode_video_frame_rgba must recover straight ~[200, 100, 50, 128] from BOTH exports!
        let dec_premul = viva_apple_sys::decode_video_frame_rgba(&premul_mov, 0.0, 0, 0)
            .expect("decode_video_frame_rgba Premultiplied failed");
        let dec_straight = viva_apple_sys::decode_video_frame_rgba(&straight_mov, 0.0, 0, 0)
            .expect("decode_video_frame_rgba Straight failed");
        let dp = pixel_at(&dec_premul.rgba, dec_premul.width, w / 2, h / 2);
        let ds = pixel_at(&dec_straight.rgba, dec_straight.width, w / 2, h / 2);
        assert!(
            (i32::from(dp[0]) - 200).abs() <= 16
                && (i32::from(dp[1]) - 100).abs() <= 16
                && (i32::from(dp[2]) - 50).abs() <= 16
                && (i32::from(dp[3]) - 128).abs() <= 6,
            "decode_video_frame_rgba on Premultiplied MOV must recover straight ~[200,100,50,128], got {dp:?}"
        );
        assert!(
            (i32::from(ds[0]) - 200).abs() <= 16
                && (i32::from(ds[1]) - 100).abs() <= 16
                && (i32::from(ds[2]) - 50).abs() <= 16
                && (i32::from(ds[3]) - 128).abs() <= 6,
            "decode_video_frame_rgba on Straight MOV must preserve straight ~[200,100,50,128], got {ds:?}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_nested_subtimeline_audio_visual_qa_and_interchange_exports() {
        let tmp = unique_test_dir("subcomp-full-stack");
        let comp_dir = tmp.join("source/compositions");
        let media_dir = tmp.join("media");
        fs::create_dir_all(&comp_dir).unwrap();
        fs::create_dir_all(&media_dir).unwrap();

        let w = 320u32;
        let h = 180u32;

        let main_bg_png = media_dir.join("main_bg.png");
        let sub_badge_png = media_dir.join("sub_badge.png");
        let sub_tone_wav = media_dir.join("sub_tone.wav");

        save_frame_png(
            &viva_effects::RgbaFrame::new_solid(w, h, [16, 32, 96, 255]),
            &main_bg_png,
        )
        .unwrap();
        let mut badge_frame = viva_effects::RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 10..42 {
            for x in 10..90 {
                badge_frame.set_pixel(x, y, [240, 120, 20, 255]);
            }
        }
        save_frame_png(&badge_frame, &sub_badge_png).unwrap();
        generate_tone_wav(&sub_tone_wav, 2.5, 440.0, 0.5);

        // Nested sub-composition containing:
        // - templated caption (`Guest: {{guest}} #{{ep}}`)
        // - image badge (`@project/media/sub_badge.png`)
        // - real 440 Hz WAV (`@project/media/sub_tone.wav`, media_start=0.1, volume=0.8)
        let sub_doc = TimelineDocument {
            id: "nested-card".into(),
            composition_id: "nested-card".into(),
            title: "Nested Card".into(),
            format_version: 2,
            fps: 30,
            width: w,
            height: h,
            duration: 2.0,
            main_magnet_track_id: Some("sub_v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "sub_caps".into(),
                    name: "Sub Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "sub-cap-1".into(),
                        label: Some("Templated Caption".into()),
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
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("Guest: {{guest}} #{{ep}}"),
                            )]),
                        },
                    }],
                },
                Track {
                    id: "sub_v1".into(),
                    name: "Sub Visual".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "sub-img-1".into(),
                        label: Some("Corner Badge".into()),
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
                            src: "@project/media/sub_badge.png".into(),
                        },
                    }],
                },
                Track {
                    id: "sub_a1".into(),
                    name: "Sub Music".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "sub-aud-1".into(),
                        label: Some("Sub Tone".into()),
                        start: 0.0,
                        duration: 2.0,
                        playback_rate: Some(1.0),
                        volume: Some(0.8),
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
                            src: "@project/media/sub_tone.wav".into(),
                            media_start: 0.1,
                        },
                    }],
                },
            ],
        };
        fs::write(comp_dir.join("nested_card.html"), sub_doc.to_html()).unwrap();

        let make_parent_doc = |guest: &str, ep: u32| TimelineDocument {
            id: "parent-seq".into(),
            composition_id: "main".into(),
            title: "Parent With Nested Subcomp".into(),
            format_version: 2,
            fps: 30,
            width: w,
            height: h,
            duration: 2.5,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "v2".into(),
                    name: "Subcomp Overlay".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "nested-1".into(),
                        label: Some("Guest Card".into()),
                        start: 0.5,
                        duration: 1.5,
                        playback_rate: Some(1.0),
                        volume: Some(0.5),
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
                        kind: ClipKind::Component {
                            composition_src: "compositions/nested_card.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.25,
                            variables: BTreeMap::from([
                                ("guest".into(), serde_json::json!(guest)),
                                ("ep".into(), serde_json::json!(ep)),
                            ]),
                        },
                    }],
                },
                Track {
                    id: "v1".into(),
                    name: "Main Background".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "bg-1".into(),
                        label: Some("Main BG".into()),
                        start: 0.0,
                        duration: 2.5,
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
                            src: "@project/media/main_bg.png".into(),
                        },
                    }],
                },
            ],
        };

        let parent_doc = make_parent_doc("Nova", 42);

        // 1. Recursive audio mixing from nested ComponentBackend::Timeline
        let audio_mix = mix_timeline_audio(&parent_doc, Some(&tmp)).unwrap();
        assert!(
            audio_mix.active_clips_mixed >= 1,
            "nested Timeline sub-comp audio must be mixed (active_clips_mixed={})",
            audio_mix.active_clips_mixed
        );
        assert!(audio_mix.missing_media_sources.is_empty());

        let rms_window = |start_s: f64, end_s: f64| -> f64 {
            let i0 = (start_s * MIX_SAMPLE_RATE as f64) as usize;
            let i1 = ((end_s * MIX_SAMPLE_RATE as f64) as usize).min(audio_mix.samples.len());
            let sum_sq: f64 = audio_mix.samples[i0..i1]
                .iter()
                .map(|s| 0.5 * ((s[0] as f64).powi(2) + (s[1] as f64).powi(2)))
                .sum();
            (sum_sq / (i1 - i0).max(1) as f64).sqrt()
        };
        let pre_rms = rms_window(0.05, 0.45);
        let active_rms = rms_window(0.65, 1.85);
        let post_rms = rms_window(2.05, 2.45);
        assert!(
            pre_rms < 1e-5 && post_rms < 1e-5,
            "audio outside parent sub-comp span [0.5..2.0] must remain silent (pre={pre_rms}, post={post_rms})"
        );
        // Source amp=0.5 * sub vol=0.8 * parent vol=0.5 = peak 0.2 -> sine RMS ≈ 0.1414
        assert!(
            active_rms > 0.10 && active_rms < 0.20,
            "nested sub-comp audio RMS must reflect sub*parent volume scaling (~0.141), got {active_rms:.4}"
        );

        // 2. Visual frame renders nested badge + reflects parent `variables` templating
        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(tmp.clone()),
        };
        let frame_nova = comp.render_frame(&parent_doc, 1.0, &opts);
        assert_eq!(
            frame_nova.get_pixel(50, 26),
            [240, 120, 20, 255],
            "nested sub-comp orange badge must composite over background"
        );
        let frame_other = comp.render_frame(&make_parent_doc("MMMMMMMMMM_ZED", 999), 1.0, &opts);
        assert_ne!(
            frame_nova.data, frame_other.data,
            "changing parent variables must update rendered templated caption inside nested sub-comp"
        );

        // 3. FCPXML 1.11 export includes expanded sub-timeline image, WAV & templated caption
        let fcpxml_path = tmp.join("nested.fcpxml");
        export_sequence(
            &comp,
            &parent_doc,
            ExportFormat::Fcpxml,
            &fcpxml_path,
            Some(&tmp),
        )
        .unwrap();
        let fcpxml = fs::read_to_string(&fcpxml_path).unwrap();
        assert!(
            fcpxml.contains("sub_badge.png") && fcpxml.contains("sub_tone.wav"),
            "FCPXML must include expanded sub-timeline media assets:\n{fcpxml}"
        );
        assert!(
            fcpxml.contains("Guest: Nova #42") && !fcpxml.contains("{{guest}}"),
            "FCPXML must include templated caption text from nested sub-timeline:\n{fcpxml}"
        );

        // 4. Premiere xmeml v5 export includes expanded sub-timeline media & trimmed media_start
        let xml_path = tmp.join("nested.xml");
        export_sequence(
            &comp,
            &parent_doc,
            ExportFormat::PremiereXml,
            &xml_path,
            Some(&tmp),
        )
        .unwrap();
        let xml = fs::read_to_string(&xml_path).unwrap();
        assert!(
            xml.contains("sub_badge.png")
                && xml.contains("sub_tone.wav")
                && xml.contains("nested-1__sub__sub-img-1")
                && xml.contains("nested-1__sub__sub-aud-1"),
            "Premiere xmeml must include expanded sub-timeline clips with unique IDs:\n{xml}"
        );
        // media_start = 0.1 + playback_start trim 0.25 = 0.35s @ 30fps = 11 frames (rounded from 10.5)
        assert!(
            xml.contains("<in>11</in>"),
            "Premiere xmeml must advance trimmed child media_start (0.35s @ 30fps = 11):\n{xml}"
        );

        // 5. OTIO export includes expanded sub-timeline image, Audio track WAV & templated marker
        let otio_path = tmp.join("nested.otio");
        export_sequence(
            &comp,
            &parent_doc,
            ExportFormat::Otio,
            &otio_path,
            Some(&tmp),
        )
        .unwrap();
        let otio_text = fs::read_to_string(&otio_path).unwrap();
        let otio_val: serde_json::Value = serde_json::from_str(&otio_text).unwrap();
        assert!(
            otio_text.contains("sub_badge.png")
                && otio_text.contains("sub_tone.wav")
                && otio_text.contains("Guest: Nova #42")
                && !otio_text.contains("{{guest}}"),
            "OTIO must include expanded sub-timeline media and templated caption:\n{otio_text}"
        );
        assert!(
            otio_val["tracks"]["children"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["kind"] == "Audio"),
            "OTIO must place expanded sub-timeline audio on a dedicated Audio track"
        );

        // 6. Jianying Pro draft export includes expanded sub-timeline video/audio/text materials
        let jy_dir = tmp.join("nested_jy");
        export_sequence(
            &comp,
            &parent_doc,
            ExportFormat::Jianying,
            &jy_dir,
            Some(&tmp),
        )
        .unwrap();
        let jy_text = fs::read_to_string(jy_dir.join("draft_content.json")).unwrap();
        let jy: serde_json::Value = serde_json::from_str(&jy_text).unwrap();
        assert!(
            jy["materials"]["videos"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v["path"].as_str().unwrap().ends_with("sub_badge.png")),
            "Jianying must include expanded sub-timeline image material"
        );
        assert!(
            jy["materials"]["audios"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a["path"].as_str().unwrap().ends_with("sub_tone.wav")),
            "Jianying must include expanded sub-timeline audio material"
        );
        assert!(
            jy["materials"]["texts"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["content"] == "Guest: Nova #42"),
            "Jianying must include templated caption text material"
        );

        // 7. VTT & SRT subtitle exports include templated caption with mapped parent timing [0.5..2.0]
        let vtt_path = tmp.join("nested.vtt");
        export_sequence(&comp, &parent_doc, ExportFormat::Vtt, &vtt_path, Some(&tmp)).unwrap();
        let vtt = fs::read_to_string(&vtt_path).unwrap();
        assert!(
            vtt.contains("00:00:00.500 --> 00:00:02.000") && vtt.contains("Guest: Nova #42"),
            "VTT export must include templated caption from nested sub-timeline at mapped timing:\n{vtt}"
        );

        let srt_path = tmp.join("nested.srt");
        export_sequence(&comp, &parent_doc, ExportFormat::Srt, &srt_path, Some(&tmp)).unwrap();
        let srt = fs::read_to_string(&srt_path).unwrap();
        assert!(
            srt.contains("00:00:00,500 --> 00:00:02,000") && srt.contains("Guest: Nova #42"),
            "SRT export must include templated caption from nested sub-timeline at mapped timing:\n{srt}"
        );

        // 8. Recursive QA check detects missing media referenced inside nested sub-timeline
        let qa_ok =
            crate::qa::review_timeline_output_with_root(&comp, &parent_doc, 2.0, Some(&tmp));
        assert!(
            qa_ok.passed,
            "valid nested sub-comp timeline should pass QA: {:?}",
            qa_ok.issues
        );
        assert!(qa_ok.audio.is_some());

        let mut broken_sub = sub_doc.clone();
        broken_sub.tracks[1].clips[0].kind = ClipKind::Image {
            src: "@project/media/missing_nested_badge.png".into(),
        };
        fs::write(comp_dir.join("nested_card.html"), broken_sub.to_html()).unwrap();
        let qa_missing =
            crate::qa::review_timeline_output_with_root(&comp, &parent_doc, 2.0, Some(&tmp));
        assert!(
            !qa_missing.passed
                && qa_missing.issues.iter().any(|i| {
                    i.check == "missing_media"
                        && i.severity == "error"
                        && i.detail.contains("missing_nested_badge.png")
                }),
            "recursive QA must report missing image inside nested Timeline sub-comp: {:?}",
            qa_missing.issues
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_export_resolution_preset_landscape_and_portrait() {
        // 16:9 landscape (1920x1080)
        assert_eq!(
            ExportResolutionPreset::MatchSequence.resolve_dimensions(1920, 1080),
            (1920, 1080)
        );
        assert_eq!(
            ExportResolutionPreset::Hd720p.resolve_dimensions(1920, 1080),
            (1280, 720)
        );
        assert_eq!(
            ExportResolutionPreset::Fhd1080p.resolve_dimensions(1920, 1080),
            (1920, 1080)
        );
        assert_eq!(
            ExportResolutionPreset::Uhd4k.resolve_dimensions(1920, 1080),
            (3840, 2160)
        );

        // 9:16 portrait (1080x1920)
        assert_eq!(
            ExportResolutionPreset::MatchSequence.resolve_dimensions(1080, 1920),
            (1080, 1920)
        );
        assert_eq!(
            ExportResolutionPreset::Hd720p.resolve_dimensions(1080, 1920),
            (720, 1280)
        );
        assert_eq!(
            ExportResolutionPreset::Fhd1080p.resolve_dimensions(1080, 1920),
            (1080, 1920)
        );
        assert_eq!(
            ExportResolutionPreset::Uhd4k.resolve_dimensions(1080, 1920),
            (2160, 3840)
        );

        // Odd & tiny dimensions clamp to even >= 32x18
        assert_eq!(
            ExportResolutionPreset::MatchSequence.resolve_dimensions(15, 9),
            (32, 18)
        );
        assert_eq!(
            ExportResolutionPreset::MatchSequence.resolve_dimensions(319, 179),
            (320, 180)
        );

        // FPS resolution
        assert_eq!(ExportFpsPreset::MatchSequence.resolve_fps(25), 25);
        assert_eq!(ExportFpsPreset::MatchSequence.resolve_fps(0), 1);
        assert_eq!(ExportFpsPreset::Fps24.resolve_fps(30), 24);
        assert_eq!(ExportFpsPreset::Fps30.resolve_fps(60), 30);
        assert_eq!(ExportFpsPreset::Fps60.resolve_fps(24), 60);

        // Progress fraction clamping
        assert_eq!(
            ExportProgress {
                completed_frames: 0,
                total_frames: 0
            }
            .fraction(),
            0.0
        );
        assert!(
            (ExportProgress {
                completed_frames: 5,
                total_frames: 10
            }
            .fraction()
                - 0.5)
                .abs()
                < 1e-6
        );
        assert_eq!(
            ExportProgress {
                completed_frames: 12,
                total_frames: 10
            }
            .fraction(),
            1.0
        );
    }

    #[test]
    fn test_export_sequence_configured_h264_hevc_progress_and_srt_sidecar() {
        let tmp = unique_test_dir("configured-h264-hevc");
        let bg_png = tmp.join("bg.png");
        save_frame_png(
            &viva_effects::RgbaFrame::new_solid(160, 90, [32, 64, 128, 255]),
            &bg_png,
        )
        .unwrap();

        let doc = TimelineDocument {
            id: "cfg-export-doc".into(),
            composition_id: "main".into(),
            title: "Configured Export Test".into(),
            format_version: 2,
            fps: 15,
            width: 160,
            height: 90,
            duration: 0.4,
            main_magnet_track_id: Some("v1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "t1".into(),
                    name: "Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "cap-1".into(),
                        label: Some("Hello Caption".into()),
                        start: 0.0,
                        duration: 0.4,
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
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("Configured export subtitle"),
                            )]),
                        },
                    }],
                },
                Track {
                    id: "v1".into(),
                    name: "Video".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "img-1".into(),
                        label: Some("BG".into()),
                        start: 0.0,
                        duration: 0.4,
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
                            src: bg_png.to_string_lossy().into_owned(),
                        },
                    }],
                },
            ],
        };

        let comp = RouteCCompositor::new();

        for (tag, codec, with_srt) in [
            ("out_h264.mp4", ExportVideoCodec::H264, true),
            ("out_hevc.mp4", ExportVideoCodec::Hevc, false),
        ] {
            let dest = tmp.join(tag);
            let cfg = ExportJobConfig {
                format: ExportFormat::Mp4,
                destination: dest.clone(),
                resolution: ExportResolutionPreset::MatchSequence,
                codec,
                fps: ExportFpsPreset::MatchSequence,
                burn_subtitles: true,
                export_srt_sidecar: with_srt,
            };

            let mut progress_log = Vec::new();
            let outcome =
                export_sequence_configured(&comp, &doc, &cfg, Some(&tmp), None, &mut |p| {
                    progress_log.push(p);
                })
                .expect("configured video export must succeed");

            assert!(!progress_log.is_empty(), "progress must fire for {tag}");
            for pair in progress_log.windows(2) {
                assert!(
                    pair[1].completed_frames > pair[0].completed_frames
                        && pair[1].total_frames == pair[0].total_frames,
                    "progress must be strictly monotonic: {pair:?}"
                );
            }
            let last = *progress_log.last().unwrap();
            assert_eq!(last.completed_frames, last.total_frames);
            assert_eq!(last.fraction(), 1.0);

            let meta = fs::metadata(&dest).expect("output mp4 must exist");
            assert!(meta.len() > 0, "output mp4 must be non-empty for {tag}");
            let probed = probe_media_file(&dest).expect("probe exported mp4 must succeed");
            assert!(probed.has_video);
            assert_eq!((probed.width, probed.height), (160, 90));

            if with_srt {
                let srt_path = outcome
                    .srt_sidecar_path
                    .expect("srt_sidecar_path must be returned");
                assert_eq!(srt_path, dest.with_extension("srt"));
                let srt = fs::read_to_string(&srt_path).expect("sidecar .srt must exist");
                assert!(
                    srt.contains("Configured export subtitle"),
                    "sidecar .srt must contain timeline cue:\n{srt}"
                );
            } else {
                assert!(outcome.srt_sidecar_path.is_none());
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_export_sequence_configured_cancel_flag_cleans_partial_output() {
        let tmp = unique_test_dir("configured-cancel");
        let dest = tmp.join("cancelled.mp4");

        let doc = TimelineDocument {
            id: "cfg-cancel-doc".into(),
            composition_id: "main".into(),
            title: "Cancel Test".into(),
            format_version: 2,
            fps: 15,
            width: 160,
            height: 90,
            duration: 0.6,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![],
        };

        let comp = RouteCCompositor::new();
        let cfg = ExportJobConfig {
            format: ExportFormat::Mp4,
            destination: dest.clone(),
            resolution: ExportResolutionPreset::MatchSequence,
            codec: ExportVideoCodec::H264,
            fps: ExportFpsPreset::MatchSequence,
            burn_subtitles: false,
            export_srt_sidecar: true,
        };

        let cancel_flag = AtomicBool::new(false);
        let mut reported = 0usize;
        let res = export_sequence_configured(
            &comp,
            &doc,
            &cfg,
            Some(&tmp),
            Some(&cancel_flag),
            &mut |p| {
                reported = p.completed_frames;
                if p.completed_frames >= 2 {
                    cancel_flag.store(true, Ordering::Relaxed);
                }
            },
        );

        assert!(res.is_err(), "cancelled export must return Err");
        assert!(
            (2..9).contains(&reported),
            "cancel mid-export must stop rendering further frames (reported={reported})"
        );
        assert!(
            !dest.exists(),
            "partial output file must be removed after cancel"
        );
        assert!(
            !dest.with_extension("srt").exists(),
            "sidecar .srt must not be written when export is cancelled"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
