//! Automated Output Quality Review (`review_output`), EBU R128 Audio QA Integration,
//! and 32×18 Tile Visual Regression Diff.

use crate::audio_mixer::{AudioQaMetrics, SILENCE_FLOOR_DB, measure_audio_qa, mix_timeline_audio};
use crate::compositor::{
    CompositorOptions, MAX_SUBTIMELINE_DEPTH, RouteCCompositor, resolve_subtimeline_path,
};
use crate::video_decoder::resolve_media_path;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use viva_effects::RgbaFrame;
use viva_timeline::{ClipKind, ComponentBackend, TimelineDocument};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaIssue {
    pub check: String,
    pub severity: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaReport {
    pub passed: bool,
    pub frames_sampled: usize,
    pub mean_luma: f64,
    pub issues: Vec<QaIssue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioQaMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileDiffRegion {
    pub tile_x: u32,
    pub tile_y: u32,
    pub mean_abs_diff: f64,
}

/// Runs Viva's automated `review_output` quality gate (black frames, frozen video spans,
/// luminance flashes, and ITU-R BS.1770 / EBU R128 audio loudness, true-peak, clipping & silence).
pub fn review_timeline_output(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    sample_fps: f64,
) -> QaReport {
    review_timeline_output_with_root(compositor, doc, sample_fps, None)
}

/// Like [`review_timeline_output`], resolving `@project/...` media paths relative to `project_root`.
pub fn review_timeline_output_with_root(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    sample_fps: f64,
    project_root: Option<&Path>,
) -> QaReport {
    let step = (1.0 / sample_fps.clamp(0.5, 30.0)).max(0.033);
    let opts = CompositorOptions {
        width: 320,
        height: 180,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    let mut t = 0.0;
    let mut prev_luma: Option<f64> = None;
    let mut prev_frame: Option<RgbaFrame> = None;
    let mut luma_sum = 0.0;
    let mut sampled = 0usize;
    let mut black_frames = 0usize;
    let mut issues = Vec::new();

    let has_visual_clips = doc.tracks.iter().any(|track| {
        !track.hidden
            && track.clips.iter().any(|c| {
                !c.disabled && c.duration > 0.0 && !matches!(c.kind, ClipKind::Audio { .. })
            })
    });

    while t < doc.duration {
        let frame = compositor.render_frame(doc, t, &opts);
        let luma = frame_mean_luma(&frame);
        luma_sum += luma;
        sampled += 1;

        if luma < 4.0 {
            black_frames += 1;
            issues.push(QaIssue {
                check: "black".into(),
                severity: "warning".into(),
                start_sec: t,
                end_sec: (t + step).min(doc.duration),
                detail: format!("Near-black frame detected (mean luma {luma:.2}/255)"),
            });
        }
        if let Some(pl) = prev_luma
            && (luma - pl).abs() > 110.0
        {
            issues.push(QaIssue {
                check: "flashes".into(),
                severity: "warning".into(),
                start_sec: t,
                end_sec: (t + step).min(doc.duration),
                detail: format!("Abrupt luminance spike Δ={:.1}", (luma - pl).abs()),
            });
        }
        if let Some(ref pf) = prev_frame
            && frame.data == pf.data
        {
            issues.push(QaIssue {
                check: "freeze".into(),
                severity: "info".into(),
                start_sec: t - step,
                end_sec: t,
                detail: "Identical consecutive sampled frame pixels".into(),
            });
        }

        prev_luma = Some(luma);
        prev_frame = Some(frame);
        t += step;
    }

    let mean_luma = if sampled > 0 {
        luma_sum / sampled as f64
    } else {
        0.0
    };

    // Gate 1: All-black visual timeline (>= 90% of sampled frames near-black on a non-empty visual timeline)
    if has_visual_clips && sampled > 0 && (black_frames as f64 / sampled as f64) >= 0.90 {
        issues.push(QaIssue {
            check: "black_timeline".into(),
            severity: "error".into(),
            start_sec: 0.0,
            end_sec: doc.duration,
            detail: format!(
                "Visual timeline is near-black across {black_frames}/{sampled} sampled frames (mean luma {mean_luma:.2}/255)"
            ),
        });
    }

    // Run real BS.1770 / EBU R128 Audio QA whenever active on-disk audio clips are mixed
    let mut missing_sources: BTreeSet<String> = BTreeSet::new();
    let audio = match mix_timeline_audio(doc, project_root) {
        Ok(mix) => {
            for missing in mix.missing_media_sources {
                missing_sources.insert(missing);
            }
            if mix.active_clips_mixed > 0 {
                let metrics =
                    measure_audio_qa(&mix.samples, mix.sample_rate, mix.active_clips_mixed);
                append_audio_qa_issues(&metrics, doc.duration, &mut issues);
                Some(metrics)
            } else {
                None
            }
        }
        Err(_) => None,
    };

    // Gate 2: Check referenced on-disk video/image media files (including recursive Timeline sub-comps)
    let visited = HashSet::new();
    collect_missing_visual_sources(doc, project_root, 0, &visited, &mut missing_sources);

    for src in missing_sources {
        // Explicit filesystem paths (or any `@project/...` URI when `project_root` is provided)
        // that do not exist on disk are hard QA errors. Unresolved `@project/...` URIs when no
        // `project_root` was passed stay warnings so rootless procedural previews still pass.
        let is_hard_error = project_root.is_some() || !src.starts_with("@project/");
        issues.push(QaIssue {
            check: "missing_media".into(),
            severity: if is_hard_error { "error" } else { "warning" }.into(),
            start_sec: 0.0,
            end_sec: doc.duration,
            detail: format!("Missing referenced on-disk media source: '{src}'"),
        });
    }

    let has_errors = issues.iter().any(|i| i.severity == "error");
    QaReport {
        passed: !has_errors,
        frames_sampled: sampled,
        mean_luma,
        issues,
        audio,
    }
}

fn collect_missing_visual_sources(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
    depth: usize,
    visited: &HashSet<PathBuf>,
    missing_sources: &mut BTreeSet<String>,
) {
    for track in &doc.tracks {
        if track.hidden {
            continue;
        }
        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            match &clip.kind {
                ClipKind::Video { src, .. } | ClipKind::Image { src } => {
                    let exists = resolve_media_path(src, project_root).is_some_and(|p| p.exists());
                    if !exists {
                        missing_sources.insert(src.to_string());
                    }
                }
                ClipKind::Component {
                    composition_src,
                    backend: ComponentBackend::Timeline,
                    ..
                } => {
                    if depth >= MAX_SUBTIMELINE_DEPTH {
                        continue;
                    }
                    let Some(root) = project_root else {
                        continue;
                    };
                    let Some(sub_path) = resolve_subtimeline_path(root, composition_src) else {
                        continue;
                    };
                    let canonical = std::fs::canonicalize(&sub_path).unwrap_or(sub_path);
                    if visited.contains(&canonical) {
                        continue;
                    }
                    if let Ok(html) = std::fs::read_to_string(&canonical)
                        && let Ok(sub_doc) = TimelineDocument::from_html(&html)
                    {
                        let mut next_visited = visited.clone();
                        next_visited.insert(canonical);
                        collect_missing_visual_sources(
                            &sub_doc,
                            project_root,
                            depth + 1,
                            &next_visited,
                            missing_sources,
                        );
                    }
                }
                ClipKind::Audio { .. } | ClipKind::Component { .. } => {}
            }
        }
    }
}

fn append_audio_qa_issues(metrics: &AudioQaMetrics, duration: f64, issues: &mut Vec<QaIssue>) {
    // Gate 3: Severe digital clipping (>= 64 clipped samples or True Peak > +1.5 dBTP) fails QA
    let severe_clipping = metrics.clipping_sample_count >= 64 || metrics.true_peak_dbfs > 1.5;
    if metrics.clipping_sample_count > 0 || metrics.true_peak_dbfs > 1.5 {
        issues.push(QaIssue {
            check: "audio_clipping".into(),
            severity: if severe_clipping { "error" } else { "warning" }.into(),
            start_sec: 0.0,
            end_sec: duration,
            detail: format!(
                "{} clipped audio samples detected (sample peak {:.2} dBFS, true peak {:.2} dBTP)",
                metrics.clipping_sample_count, metrics.sample_peak_dbfs, metrics.true_peak_dbfs
            ),
        });
    }

    if metrics.true_peak_dbfs > -1.0 {
        issues.push(QaIssue {
            check: "audio_true_peak".into(),
            severity: "warning".into(),
            start_sec: 0.0,
            end_sec: duration,
            detail: format!(
                "True peak {:.2} dBTP exceeds EBU R128 ceiling (-1.0 dBTP)",
                metrics.true_peak_dbfs
            ),
        });
    }

    if metrics.integrated_lufs > SILENCE_FLOOR_DB + 1.0
        && (metrics.integrated_lufs > -10.0 || metrics.integrated_lufs < -28.0)
    {
        issues.push(QaIssue {
            check: "audio_loudness".into(),
            severity: "warning".into(),
            start_sec: 0.0,
            end_sec: duration,
            detail: format!(
                "Integrated loudness {:.2} LUFS outside target broadcast/web range [-28.0, -10.0] LUFS",
                metrics.integrated_lufs
            ),
        });
    }

    for span in &metrics.silence_intervals {
        issues.push(QaIssue {
            check: "audio_silence".into(),
            severity: "info".into(),
            start_sec: span.start_sec,
            end_sec: span.end_sec,
            detail: format!(
                "Audio silence interval {:.2}s..{:.2}s ({:.2}s below -50 dBFS)",
                span.start_sec, span.end_sec, span.duration_sec
            ),
        });
    }
}

/// Computes a 32×18 grid tile visual regression diff between two frames.
pub fn compare_frames_tile_diff(
    a: &RgbaFrame,
    b: &RgbaFrame,
    threshold: f64,
) -> Vec<TileDiffRegion> {
    let cols = 32_u32;
    let rows = 18_u32;
    let w = a.width.min(b.width);
    let h = a.height.min(b.height);
    let tw = (w / cols).max(1);
    let th = (h / rows).max(1);
    let mut changed = Vec::new();

    for ty in 0..rows {
        for tx in 0..cols {
            let mut diff_sum = 0.0;
            let mut count = 0_u32;
            let x0 = tx * tw;
            let y0 = ty * th;
            for y in y0..(y0 + th).min(h) {
                for x in x0..(x0 + tw).min(w) {
                    let pa = a.get_pixel(x, y);
                    let pb = b.get_pixel(x, y);
                    let d = ((pa[0] as i32 - pb[0] as i32).abs()
                        + (pa[1] as i32 - pb[1] as i32).abs()
                        + (pa[2] as i32 - pb[2] as i32).abs()) as f64
                        / 3.0;
                    diff_sum += d;
                    count += 1;
                }
            }
            let mean = diff_sum / count.max(1) as f64;
            if mean > threshold {
                changed.push(TileDiffRegion {
                    tile_x: tx,
                    tile_y: ty,
                    mean_abs_diff: mean,
                });
            }
        }
    }
    changed
}

fn frame_mean_luma(frame: &RgbaFrame) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for px in frame.data.as_chunks::<4>().0 {
        sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
        n += 1;
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}
