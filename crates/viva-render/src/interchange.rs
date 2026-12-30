//! Hardware VideoToolbox MP4/MOV/WAV/PNG/SRT/VTT Exporter & Editable NLE Project Interchange
//! (`Final Cut Pro FCPXML 1.11`, `Adobe Premiere Pro / FCP7 xmeml v5`,
//! `DaVinci Resolve OpenTimelineIO`, `Jianying Pro Draft`).

use crate::audio_mixer::{mix_timeline_audio, render_timeline_audio_wav, write_wav_pcm16_stereo};
use crate::compositor::{CompositorOptions, RouteCCompositor, save_frame_png};
use crate::video_decoder::integrate_speed_curve;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use viva_timeline::{Clip, ClipKind, TimelineDocument, TransitionItem};

static TEMP_MUX_SEQ: AtomicU64 = AtomicU64::new(1);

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportOutcome {
    pub format: ExportFormat,
    pub output_path: PathBuf,
    pub bundle_hash: String,
    pub warnings: Vec<String>,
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
            return export_subtitles(doc, format, destination);
        }
        ExportFormat::Fcpxml => {
            fs::write(destination, render_fcpxml_1_11(doc, &mut warnings))?;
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
            let content = render_jianying_draft_json(doc, &mut warnings)?;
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
            encode_video_videotoolbox(compositor, doc, destination, project_root, burn_subtitles)?;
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
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    match format {
        ExportFormat::Srt => {
            fs::write(destination, render_subtitles_srt(doc)?)?;
        }
        ExportFormat::Vtt => {
            fs::write(destination, render_subtitles_vtt(doc))?;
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

/// Exports `doc` as a transparent-alpha Apple ProRes 4444 (`.mov`, `yuva444p10le`) video with
/// configurable straight or premultiplied alpha and ADR-095 subtitle burn-in control.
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
    let temp_wav_guard = if audio_mix.active_clips_mixed > 0 {
        let seq = TEMP_MUX_SEQ.fetch_add(1, Ordering::Relaxed);
        let wav_path = std::env::temp_dir().join(format!(
            "viva-render-alpha-mux-{}-{seq}.wav",
            std::process::id()
        ));
        write_wav_pcm16_stereo(&wav_path, &audio_mix.samples, audio_mix.sample_rate)?;
        Some(TempFileGuard(wav_path))
    } else {
        None
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "-",
    ]);

    if let Some(ref wav_guard) = temp_wav_guard {
        cmd.arg("-i").arg(&wav_guard.0);
        cmd.args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-vendor",
            "apl0",
            "-alpha_bits",
            "16",
            "-pix_fmt",
            "yuva444p10le",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
        ]);
    } else {
        cmd.args([
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-vendor",
            "apl0",
            "-alpha_bits",
            "16",
            "-pix_fmt",
            "yuva444p10le",
            "-movflags",
            "+faststart",
        ]);
    }

    let mut child = cmd
        .arg(output_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ProRes 4444 alpha encoder via ffmpeg")?;

    let opts = CompositorOptions {
        width: w,
        height: h,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    if let Some(mut stdin) = child.stdin.take() {
        for frame_idx in 0..total_frames {
            let t = frame_idx as f64 / fps as f64;
            let mut rgba = compositor.render_frame_ext(doc, t, &opts, burn_subtitles, true);
            if alpha_mode == AlphaExportMode::Premultiplied {
                premultiply_rgba_in_place(&mut rgba.data);
            }
            stdin.write_all(&rgba.data)?;
        }
    }

    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!(
            "ProRes 4444 alpha MOV export failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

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
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let bundle_hash = doc.seal_bundle_hash();
    let mut warnings = Vec::new();
    let xml = render_premiere_xmeml(doc, None, &mut warnings);
    fs::write(destination, xml)?;
    Ok(ExportOutcome {
        format: ExportFormat::PremiereXml,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings,
    })
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn encode_video_videotoolbox(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    destination: &Path,
    project_root: Option<&Path>,
    burn_subtitles: bool,
) -> Result<()> {
    let w = (doc.width / 2).max(32) * 2;
    let h = (doc.height / 2).max(18) * 2;
    let fps = doc.fps.max(1);
    let total_frames = ((doc.duration * fps as f64).ceil() as usize).max(1);

    // Pre-mix 48kHz stereo audio track so .mp4 / .mov exports include full multi-track audio
    let audio_mix = mix_timeline_audio(doc, project_root)?;
    let temp_wav_guard = if audio_mix.active_clips_mixed > 0 {
        let seq = TEMP_MUX_SEQ.fetch_add(1, Ordering::Relaxed);
        let wav_path =
            std::env::temp_dir().join(format!("viva-render-mux-{}-{seq}.wav", std::process::id()));
        write_wav_pcm16_stereo(&wav_path, &audio_mix.samples, audio_mix.sample_rate)?;
        Some(TempFileGuard(wav_path))
    } else {
        None
    };

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "-",
    ]);

    if let Some(ref wav_guard) = temp_wav_guard {
        cmd.arg("-i").arg(&wav_guard.0);
        cmd.args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "8M",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
        ]);
    } else {
        cmd.args([
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "8M",
            "-pix_fmt",
            "yuv420p",
        ]);
    }

    let mut child = cmd
        .arg(destination)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn VideoToolbox hardware encoder via ffmpeg")?;

    let opts = CompositorOptions {
        width: w,
        height: h,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    if let Some(mut stdin) = child.stdin.take() {
        for frame_idx in 0..total_frames {
            let t = frame_idx as f64 / fps as f64;
            let rgba = compositor.render_frame_ext(doc, t, &opts, burn_subtitles, false);
            stdin.write_all(&rgba.data)?;
        }
    }

    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!(
            "VideoToolbox export failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(())
}

fn extract_caption_entries(doc: &TimelineDocument) -> Vec<(f64, f64, String)> {
    let mut rows = Vec::new();
    for track in &doc.tracks {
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

fn render_subtitles_srt(doc: &TimelineDocument) -> Result<String> {
    let rows = extract_caption_entries(doc);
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

fn render_subtitles_vtt(doc: &TimelineDocument) -> String {
    let rows = extract_caption_entries(doc);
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

fn render_fcpxml_1_11(doc: &TimelineDocument, warnings: &mut Vec<String>) -> String {
    let fps = doc.fps.max(1);
    let dur_frames = (doc.duration * fps as f64).round() as i64;
    let mut spine = String::new();

    for track in &doc.tracks {
        for clip in &track.clips {
            let offset_f = (clip.start * fps as f64).round() as i64;
            let dur_f = (clip.duration * fps as f64).round() as i64;
            match &clip.kind {
                ClipKind::Video {
                    src, media_start, ..
                } => {
                    let start_f = (media_start * fps as f64).round() as i64;
                    spine.push_str(&format!(
                        "            <asset-clip name=\"{}\" offset=\"{}/{fps}s\" start=\"{}/{fps}s\" duration=\"{}/{fps}s\" src=\"{}\"/>\n",
                        xml_escape(clip.label.as_deref().unwrap_or(&clip.id)),
                        offset_f,
                        start_f,
                        dur_f,
                        xml_escape(src)
                    ));
                }
                ClipKind::Component {
                    composition_src, ..
                } => {
                    warnings.push(format!(
                        "prerendered: component clip '{}' ({composition_src}) mapped to Gap/Title placeholder in FCPXML",
                        clip.id
                    ));
                }
                _ => {}
            }
        }
    }

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE fcpxml>\n<fcpxml version=\"1.11\">\n  <resources>\n    <format id=\"r1\" name=\"FFVideoFormat{}p{}\" frameDuration=\"1/{fps}s\" width=\"{}\" height=\"{}\"/>\n  </resources>\n  <library>\n    <event name=\"Viva Interchange\">\n      <project name=\"{}\">\n        <sequence format=\"r1\" duration=\"{dur_frames}/{fps}s\">\n          <spine>\n{}          </spine>\n        </sequence>\n      </project>\n    </event>\n  </library>\n</fcpxml>\n",
        doc.height,
        fps,
        doc.width,
        doc.height,
        xml_escape(&doc.title),
        spine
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
    let resolved_str = if let Some(rel) = src.strip_prefix("@project/") {
        project_root
            .map(|r| r.join(rel).to_string_lossy().into_owned())
            .unwrap_or_else(|| rel.to_string())
    } else {
        src.to_string()
    };

    if let Some(existing_id) = file_ids.get(&resolved_str) {
        return format!("            <file id=\"{existing_id}\"/>\n");
    }

    let fid = format!("file-{}", *next_file_idx);
    *next_file_idx += 1;
    file_ids.insert(resolved_str.clone(), fid.clone());

    let file_name = Path::new(&resolved_str)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&resolved_str);
    let pathurl = to_xmeml_pathurl(&resolved_str);

    let mut media_inner = String::new();
    if has_video {
        media_inner.push_str(&format!(
            "                <video>\n                  <samplecharacteristics>\n                    <width>{width}</width>\n                    <height>{height}</height>\n                  </samplecharacteristics>\n                </video>\n"
        ));
    }
    if has_audio {
        media_inner.push_str(
            "                <audio>\n                  <samplecharacteristics>\n                    <depth>16</depth>\n                    <samplerate>48000</samplerate>\n                  </samplecharacteristics>\n                  <channelcount>2</channelcount>\n                </audio>\n",
        );
    }

    format!(
        "            <file id=\"{fid}\">\n              <name>{}</name>\n              <pathurl>{}</pathurl>\n              <rate>\n                <timebase>{fps}</timebase>\n                <ntsc>FALSE</ntsc>\n              </rate>\n              <duration>{}</duration>\n              <media>\n{media_inner}              </media>\n            </file>\n",
        xml_escape(file_name),
        xml_escape(&pathurl),
        duration_frames.max(1)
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

fn render_otio_json(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    warnings: &mut Vec<String>,
) -> Result<String> {
    let fps = doc.fps.max(1) as f64;
    let mut otio_tracks = Vec::new();
    for track in doc.tracks.iter().rev() {
        let mut children = Vec::new();
        for clip in &track.clips {
            match &clip.kind {
                ClipKind::Video {
                    src, media_start, ..
                }
                | ClipKind::Audio { src, media_start } => {
                    // Resolve plain unencoded local path (never file:// or percent-encoded per DaVinci Resolve rule!)
                    let target_url = if let Some(rel) = src.strip_prefix("@project/") {
                        project_root
                            .map(|r| r.join(rel).to_string_lossy().into_owned())
                            .unwrap_or_else(|| rel.to_string())
                    } else {
                        src.clone()
                    };
                    children.push(serde_json::json!({
                        "OTIO_SCHEMA": "Clip.2",
                        "name": clip.label.clone().unwrap_or_else(|| clip.id.clone()),
                        "source_range": {
                            "OTIO_SCHEMA": "TimeRange.1",
                            "start_time": { "OTIO_SCHEMA": "RationalTime.1", "value": (media_start * fps).round(), "rate": fps },
                            "duration": { "OTIO_SCHEMA": "RationalTime.1", "value": (clip.duration * fps).round(), "rate": fps }
                        },
                        "media_reference": {
                            "OTIO_SCHEMA": "ExternalReference.1",
                            "target_url": target_url
                        }
                    }));
                }
                ClipKind::Component { .. } => {
                    warnings.push(format!(
                        "dropped: component '{}' omitted in link-only OTIO",
                        clip.id
                    ));
                }
                ClipKind::Image { src } => {
                    children.push(serde_json::json!({
                        "OTIO_SCHEMA": "Clip.2",
                        "name": clip.id,
                        "media_reference": { "OTIO_SCHEMA": "ExternalReference.1", "target_url": src }
                    }));
                }
            }
        }
        let kind = if track
            .clips
            .iter()
            .all(|c| matches!(c.kind, ClipKind::Audio { .. }))
        {
            "Audio"
        } else {
            "Video"
        };
        otio_tracks.push(serde_json::json!({
            "OTIO_SCHEMA": "Track.1",
            "name": track.name,
            "kind": kind,
            "children": children
        }));
    }

    let root = serde_json::json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": doc.title,
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": otio_tracks
        }
    });
    Ok(serde_json::to_string_pretty(&root)?)
}

fn render_jianying_draft_json(
    doc: &TimelineDocument,
    warnings: &mut Vec<String>,
) -> Result<String> {
    if !doc.markers.is_empty() {
        warnings.push(
            "markers omitted: Jianying draft format does not store timeline chapter markers".into(),
        );
    }
    let mut texts = Vec::new();
    let mut tracks = Vec::new();
    for track in &doc.tracks {
        let mut segments = Vec::new();
        for clip in &track.clips {
            let st_us = (clip.start * 1_000_000.0).round() as i64;
            let dur_us = (clip.duration * 1_000_000.0).round() as i64;
            if let ClipKind::Component { variables, .. } = &clip.kind
                && let Some(txt) = variables.get("text").and_then(|v| v.as_str())
            {
                let tid = format!("txt_{}", clip.id);
                texts.push(serde_json::json!({
                    "id": tid,
                    "type": "subtitle",
                    "content": txt
                }));
                segments.push(serde_json::json!({
                    "id": clip.id,
                    "material_id": tid,
                    "target_timerange": { "start": st_us, "duration": dur_us }
                }));
                continue;
            }
            segments.push(serde_json::json!({
                "id": clip.id,
                "material_id": clip.id,
                "target_timerange": { "start": st_us, "duration": dur_us }
            }));
        }
        tracks.push(serde_json::json!({
            "id": track.id,
            "name": track.name,
            "segments": segments
        }));
    }

    let draft = serde_json::json!({
        "id": doc.id,
        "duration": (doc.duration * 1_000_000.0).round() as i64,
        "canvas_config": { "width": doc.width, "height": doc.height, "ratio": "original" },
        "fps": doc.fps as f64,
        "materials": { "texts": texts },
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
    };
    use crate::contact_sheet::{
        PlatformSafeZone, make_contact_sheet, verify_component_determinism,
    };
    use crate::review_timeline_output;
    use crate::video_decoder::{compute_video_source_time, integrate_speed_curve};
    use std::collections::BTreeMap;
    use viva_timeline::{
        EffectInstance, MarkerItem, SpeedCurve, SpeedKey, Track, VoiceDuckSpan, VolumeEnvelope,
        VolumePoint,
    };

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
            params: BTreeMap::from([("samples".into(), serde_json::json!(3))]),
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
                ("samples".into(), serde_json::json!(1)),
            ]),
        }]);
        // At speed=200% and samples=1, t=0.40s should sample exact same source frame as raw t=0.80s!
        let tw_040 = comp.render_frame(&tw_doc, 0.40, &opts);
        assert_eq!(
            tw_040.data, raw_080.data,
            "timewarp 200% at t=0.40s must match raw video frame at t=0.80s"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
