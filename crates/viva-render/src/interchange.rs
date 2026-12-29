//! Hardware VideoToolbox MP4/MOV/PNG/SRT/VTT Exporter & Editable NLE Project Interchange
//! (`Final Cut Pro FCPXML 1.11`, `DaVinci Resolve OpenTimelineIO`, `Jianying Pro Draft`).

use crate::compositor::{CompositorOptions, RouteCCompositor, save_frame_png};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use viva_timeline::{ClipKind, TimelineDocument};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Mp4,
    Mov,
    Png,
    Srt,
    Vtt,
    Fcpxml,
    Otio,
    Jianying,
}

impl ExportFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "png" => Some(Self::Png),
            "srt" => Some(Self::Srt),
            "vtt" => Some(Self::Vtt),
            "fcpxml" => Some(Self::Fcpxml),
            "otio" => Some(Self::Otio),
            "jianying" | "capcut" => Some(Self::Jianying),
            _ => None,
        }
    }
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
            let frame = compositor.render_frame(doc, 0.5_f64.min(doc.duration * 0.5), &opts);
            save_frame_png(&frame, destination)?;
        }
        ExportFormat::Srt => {
            fs::write(destination, render_subtitles_srt(doc)?)?;
        }
        ExportFormat::Vtt => {
            fs::write(destination, render_subtitles_vtt(doc))?;
        }
        ExportFormat::Fcpxml => {
            fs::write(destination, render_fcpxml_1_11(doc, &mut warnings))?;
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
            encode_video_videotoolbox(compositor, doc, destination, project_root)?;
        }
    }

    Ok(ExportOutcome {
        format,
        output_path: destination.to_path_buf(),
        bundle_hash,
        warnings,
    })
}

fn encode_video_videotoolbox(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<()> {
    let w = (doc.width / 2) * 2;
    let h = (doc.height / 2) * 2;
    let fps = doc.fps.max(1);
    let total_frames = ((doc.duration * fps as f64).ceil() as usize).max(1);

    let mut child = Command::new("ffmpeg")
        .args([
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
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "8M",
            "-pix_fmt",
            "yuv420p",
        ])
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
            let rgba = compositor.render_frame(doc, t, &opts);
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

fn render_subtitles_srt(doc: &TimelineDocument) -> Result<String> {
    let rows = extract_caption_entries(doc);
    let mut out = String::new();
    for (idx, (st, en, text)) in rows.iter().enumerate() {
        if text.contains('<') && text.contains('>') {
            bail!("SRT rejects paired angle brackets in '{text}'; export VTT instead");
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
            text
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::review_timeline_output;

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

        let tmp = std::env::temp_dir().join("viva-test-exports");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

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
        let _ = fs::remove_dir_all(&tmp);
    }
}
