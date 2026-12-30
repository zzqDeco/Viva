//! Multi-Track 48kHz Stereo Audio Mixer, Window-Sliced Live Mixer, WAV Writer &
//! ITU-R BS.1770-4 / EBU R128 Loudness QA.
//!
//! Decodes active `<audio>` and unmuted `<video>` clips natively in Rust (`.wav`) and via macOS
//! `AVAssetReader` (`viva_apple_sys::decode_audio_pcm_f32` for `.mp4`, `.mov`, `.m4a`, `.mp3`,
//! `.aiff`, with optional `ffmpeg` fallback ONLY if `AVAssetReader` fails on `.webm`/`.mkv`).
//! Supports piecewise `SpeedCurve`, negative `playback_rate` / `reverse`, WSOLA pitch-preserving
//! time-stretch, real overlapping source handles for equal-power `cos`/`sin` crossfade transitions,
//! natural `audio-reverb`/`audio-delay` DSP ring-out tails (up to 1.5s), pre-sorted O(1)
//! `VolumeEnvelope` evaluation, track-level `VoiceDuckSpan` ducking, and BS.1770-4 / EBU R128 QA.

use crate::compositor::{
    MAX_SUBTIMELINE_DEPTH, apply_parent_variables_to_subtimeline, resolve_subtimeline_path,
};
use crate::video_decoder::{integrate_speed_curve, resolve_media_path};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, PI};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use viva_effects::{EffectStage, apply_audio_effect, global_catalog};
use viva_timeline::{
    Clip, ClipKind, ComponentBackend, SpeedCurve, TimelineDocument, VoiceDuckSpan, VolumeEnvelope,
    VolumePoint,
};

/// Canonical broadcast sample rate for Viva's stereo audio mix bus.
pub const MIX_SAMPLE_RATE: u32 = 48_000;

/// Silent floor sentinel in dBFS / LUFS (kept finite for clean JSON serialization).
pub const SILENCE_FLOOR_DB: f64 = -120.0;

/// Maximum DSP ring-out tail allowed past `clip.end()` for reverb/delay effects.
const DSP_TAIL_MAX_SEC: f64 = 1.5;

#[derive(Debug, Clone)]
pub struct AudioMixResult {
    pub sample_rate: u32,
    pub samples: Vec<[f32; 2]>,
    pub active_clips_mixed: usize,
    pub missing_media_sources: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SilenceInterval {
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioQaMetrics {
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub active_clips_mixed: usize,
    pub integrated_lufs: f64,
    pub true_peak_dbfs: f64,
    pub sample_peak_dbfs: f64,
    pub clipping_sample_count: usize,
    pub silence_intervals: Vec<SilenceInterval>,
}

/// Mixes all active audio clips across tracks in `doc` into a 48kHz stereo `f32` buffer.
pub fn mix_timeline_audio(
    doc: &TimelineDocument,
    project_root: Option<&Path>,
) -> Result<AudioMixResult> {
    mix_timeline_audio_window(doc, 0.0, doc.duration, project_root)
}

/// Mixes an arbitrary timeline window `[start_sec, start_sec + duration_sec]` into a 48kHz stereo
/// `f32` buffer without decoding or rendering clips that fall completely outside the window.
pub fn mix_timeline_audio_window(
    doc: &TimelineDocument,
    start_sec: f64,
    duration_sec: f64,
    project_root: Option<&Path>,
) -> Result<AudioMixResult> {
    let visited = HashSet::new();
    mix_timeline_audio_window_inner(doc, start_sec, duration_sec, project_root, 0, &visited)
}

fn mix_timeline_audio_window_inner(
    doc: &TimelineDocument,
    start_sec: f64,
    duration_sec: f64,
    project_root: Option<&Path>,
    depth: usize,
    visited: &HashSet<PathBuf>,
) -> Result<AudioMixResult> {
    let win_start = if start_sec.is_finite() {
        start_sec.max(0.0)
    } else {
        0.0
    };
    let win_dur = if duration_sec.is_finite() {
        duration_sec.max(0.0)
    } else {
        0.0
    };
    let win_end = win_start + win_dur;
    let sr_f = MIX_SAMPLE_RATE as f64;
    let total_frames = ((win_dur * sr_f).ceil() as usize).max(1);
    let win_start_frame = (win_start * sr_f).round() as usize;
    let doc_end_sec = doc.duration.max(win_end);

    let mut master = vec![[0.0_f32; 2]; total_frames];
    let mut active_clips_mixed = 0usize;
    let mut missing_media_sources = Vec::new();
    let catalog = global_catalog();

    // Per-call decoded source PCM cache so multiple clips sharing a source file decode once.
    let mut source_pcm_cache: HashMap<PathBuf, Vec<[f32; 2]>> = HashMap::new();
    // Per-call pre-mixed sub-timeline cache keyed by (track_idx, clip_idx) for handle lookahead.
    let mut subtimeline_mix_cache: HashMap<(usize, usize), Option<AudioMixResult>> = HashMap::new();

    // Pre-index clip metadata for crossfade handle calculation across adjacent clips.
    struct ClipHandleMeta {
        start: f64,
        end: f64,
        head_avail_sec: f64,
        tail_avail_sec: f64,
    }
    let mut clip_handles: HashMap<&str, ClipHandleMeta> = HashMap::new();

    for (track_idx, track) in doc.tracks.iter().enumerate() {
        if track.muted {
            continue;
        }
        for (clip_idx, clip) in track.clips.iter().enumerate() {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            let Some(audio_src) = active_audio_clip_source(clip) else {
                continue;
            };
            let media_start = audio_src.media_start();
            let rate = clip_nominal_abs_rate(clip);
            let is_rev = clip_is_reversed(clip);
            let head_avail_sec = if !is_rev && clip.speed_curve.is_none() {
                media_start.max(0.0) / rate
            } else {
                0.0
            };

            // Determine whether any outgoing crossfade needs a tail handle from this clip.
            let max_needed_tail = doc
                .transitions
                .iter()
                .filter(|tr| tr.audio == "crossfade" && tr.from == clip.id)
                .map(|tr| (tr.start + tr.duration - clip.end()).max(0.0))
                .fold(0.0_f64, f64::max);

            let tail_avail_sec = if max_needed_tail > 1e-6 && !is_rev && clip.speed_curve.is_none()
            {
                let src_dur_sec = match audio_src {
                    AudioClipSource::Media { src, .. } => {
                        if let Some(resolved) = resolve_media_path(src, project_root)
                            && resolved.exists()
                            && let Ok(pcm) = get_or_decode_source(&resolved, &mut source_pcm_cache)
                        {
                            Some(pcm.len() as f64 / sr_f)
                        } else {
                            None
                        }
                    }
                    AudioClipSource::Subtimeline {
                        composition_src,
                        variables,
                        ..
                    } => {
                        if let Ok(maybe_mix) = mix_subtimeline_clip_source(
                            composition_src,
                            variables,
                            project_root,
                            depth,
                            visited,
                        ) {
                            let dur = maybe_mix
                                .as_ref()
                                .filter(|m| m.active_clips_mixed > 0)
                                .map(|m| m.samples.len() as f64 / sr_f);
                            subtimeline_mix_cache.insert((track_idx, clip_idx), maybe_mix);
                            dur
                        } else {
                            None
                        }
                    }
                };
                if let Some(src_dur_sec) = src_dur_sec {
                    let consumed = clip_consumed_source_sec(clip);
                    let remaining_src = (src_dur_sec - (media_start.max(0.0) + consumed)).max(0.0);
                    (remaining_src / rate).min(max_needed_tail)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            clip_handles.insert(
                clip.id.as_str(),
                ClipHandleMeta {
                    start: clip.start,
                    end: clip.end(),
                    head_avail_sec,
                    tail_avail_sec,
                },
            );
        }
    }

    for (track_idx, track) in doc.tracks.iter().enumerate() {
        if track.muted {
            continue;
        }
        for (clip_idx, clip) in track.clips.iter().enumerate() {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            let Some(audio_src) = active_audio_clip_source(clip) else {
                continue;
            };
            let media_start = audio_src.media_start();

            let has_tail_dsp = clip_has_tail_dsp(clip);
            let dsp_tail_sec = if has_tail_dsp {
                DSP_TAIL_MAX_SEC.min((doc_end_sec - clip.end()).max(0.0))
            } else {
                0.0
            };

            // Crossfade handle extensions pulled from real source audio before/after cut points.
            let wanted_head = doc
                .transitions
                .iter()
                .filter(|tr| tr.audio == "crossfade" && tr.to == clip.id)
                .map(|tr| (clip.start - tr.start).max(0.0))
                .fold(0.0_f64, f64::max);
            let wanted_tail = doc
                .transitions
                .iter()
                .filter(|tr| tr.audio == "crossfade" && tr.from == clip.id)
                .map(|tr| (tr.start + tr.duration - clip.end()).max(0.0))
                .fold(0.0_f64, f64::max);

            let (head_handle_sec, tail_handle_sec) = clip_handles
                .get(clip.id.as_str())
                .map(|m| {
                    (
                        wanted_head.min(m.head_avail_sec),
                        wanted_tail.min(m.tail_avail_sec),
                    )
                })
                .unwrap_or((0.0, 0.0));

            let eff_clip_start = (clip.start - head_handle_sec).max(0.0);
            let actual_head_sec = (clip.start - eff_clip_start).max(0.0);
            let eff_clip_end = clip.end() + tail_handle_sec + dsp_tail_sec;

            // Window culling: skip decoding clips completely outside [win_start, win_end]
            if eff_clip_end <= win_start || eff_clip_start >= win_end {
                continue;
            }

            let owned_sub_pcm: Vec<[f32; 2]>;
            let (source_pcm, clip_active_count): (&[[f32; 2]], usize) = match audio_src {
                AudioClipSource::Media { src, .. } => {
                    let Some(resolved) = resolve_media_path(src, project_root) else {
                        missing_media_sources.push(src.to_string());
                        continue;
                    };
                    if !resolved.exists() {
                        missing_media_sources.push(src.to_string());
                        continue;
                    }
                    let pcm = get_or_decode_source(&resolved, &mut source_pcm_cache)?;
                    (pcm, 1)
                }
                AudioClipSource::Subtimeline {
                    composition_src,
                    variables,
                    ..
                } => {
                    let maybe_mix = if let Some(cached) =
                        subtimeline_mix_cache.remove(&(track_idx, clip_idx))
                    {
                        cached
                    } else {
                        mix_subtimeline_clip_source(
                            composition_src,
                            variables,
                            project_root,
                            depth,
                            visited,
                        )?
                    };
                    let Some(sub_mix) = maybe_mix else {
                        continue;
                    };
                    missing_media_sources.extend(sub_mix.missing_media_sources);
                    if sub_mix.active_clips_mixed == 0 || sub_mix.samples.is_empty() {
                        continue;
                    }
                    owned_sub_pcm = sub_mix.samples;
                    (owned_sub_pcm.as_slice(), sub_mix.active_clips_mixed)
                }
            };
            if source_pcm.is_empty() {
                continue;
            }

            // Render dry clip samples (including real source pre-roll / tail crossfade handles,
            // SpeedCurve piecewise time-warping, negative playback_rate / reverse, and WSOLA).
            let mut clip_samples = render_clip_audio_dry(
                source_pcm,
                clip,
                media_start.max(0.0),
                actual_head_sec,
                tail_handle_sec,
            );
            if clip_samples.is_empty() {
                continue;
            }

            let dry_len = clip_samples.len();
            let dsp_tail_frames = if has_tail_dsp && dsp_tail_sec > 1e-6 {
                (dsp_tail_sec * sr_f).round() as usize
            } else {
                0
            };

            // Apply clip dry fade_in/fade_out BEFORE reverb/delay when tail DSP is active so the
            // dry sound decays naturally into the ringing reverb/delay tail.
            let fade_in = clip.fade_in.unwrap_or(0.0).max(0.0);
            let fade_out = clip.fade_out.unwrap_or(0.0).max(0.0);
            let apply_fades_pre_dsp = dsp_tail_frames > 0 && (fade_in > 0.0 || fade_out > 0.0);
            if apply_fades_pre_dsp {
                for (i, sample) in clip_samples.iter_mut().enumerate() {
                    let local_t = i as f64 / sr_f - actual_head_sec;
                    let mut f_gain = 1.0_f64;
                    if fade_in > 0.0 && local_t >= 0.0 && local_t < fade_in {
                        f_gain *= (local_t / fade_in).clamp(0.0, 1.0);
                    }
                    if fade_out > 0.0
                        && local_t > clip.duration - fade_out
                        && local_t <= clip.duration
                    {
                        f_gain *= ((clip.duration - local_t) / fade_out).clamp(0.0, 1.0);
                    }
                    let g = f_gain as f32;
                    sample[0] *= g;
                    sample[1] *= g;
                }
            }

            // Apply every enabled Audio DSP effect node on this clip in exact stack order,
            // appending the zero-padded ring-out tail right before the first reverb/delay node
            // (so any preceding `audio-reverse` only reverses the dry audio, not the tail!).
            let mut tail_appended = false;
            for fx in &clip.effects {
                if !fx.enabled {
                    continue;
                }
                if let Some(manifest) = catalog.get(&fx.effect_type)
                    && manifest.stage == EffectStage::AudioAcceleratePass
                {
                    if dsp_tail_frames > 0 && !tail_appended && is_tail_dsp_slug(&fx.effect_type) {
                        clip_samples.resize(clip_samples.len() + dsp_tail_frames, [0.0, 0.0]);
                        tail_appended = true;
                    }
                    apply_audio_effect(&mut clip_samples, MIX_SAMPLE_RATE, fx);
                }
            }

            // Pre-sort VolumeEnvelope keys ONCE before the 48 kHz per-sample loop (zero inner allocs!)
            let sorted_env: Option<Vec<VolumePoint>> =
                clip.volume_envelope.as_ref().and_then(|env| {
                    if env.points.is_empty() {
                        None
                    } else if env.points.windows(2).all(|w| w[0].t <= w[1].t) {
                        Some(env.points.clone())
                    } else {
                        let mut pts = env.points.clone();
                        pts.sort_by(|a, b| {
                            a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        Some(pts)
                    }
                });

            // Compute exact crossfade overlap intervals `[xf_start, xf_end]` for equal-power cos/sin.
            struct CrossfadeWindow {
                xf_start: f64,
                xf_end: f64,
                is_from: bool,
            }
            let active_audio_transitions: Vec<CrossfadeWindow> = doc
                .transitions
                .iter()
                .filter(|tr| tr.audio == "crossfade" && (tr.from == clip.id || tr.to == clip.id))
                .map(|tr| {
                    let is_from = tr.from == clip.id;
                    let tr_start = tr.start;
                    let tr_end = tr.start + tr.duration;
                    let from_eff_end = clip_handles
                        .get(tr.from.as_str())
                        .map(|m| (m.end + m.tail_avail_sec).min(tr_end))
                        .unwrap_or(tr_end);
                    let to_eff_start = clip_handles
                        .get(tr.to.as_str())
                        .map(|m| (m.start - m.head_avail_sec).max(tr_start))
                        .unwrap_or(tr_start);

                    // Use real overlapping span when both clips provide audio there; otherwise fall
                    // back cleanly to the transition span so there is never an unsmoothed click.
                    let (xf_start, xf_end) = if from_eff_end > to_eff_start + 1e-4 {
                        (to_eff_start, from_eff_end)
                    } else {
                        (tr_start, tr_end)
                    };
                    CrossfadeWindow {
                        xf_start,
                        xf_end,
                        is_from,
                    }
                })
                .collect();

            let base_vol = clip.volume.unwrap_or(1.0).max(0.0);
            let clip_eff_start_frame = (eff_clip_start * sr_f).round() as usize;
            let tail_fade_samples = ((0.015 * sr_f).round() as usize).max(1);
            let total_clip_len = clip_samples.len();

            // Monotonic O(1) envelope cursor (zero allocation / zero binary search in 48 kHz loop)
            let mut env_cursor = 0usize;

            let i_start = win_start_frame.saturating_sub(clip_eff_start_frame);
            let i_end = (win_start_frame + total_frames)
                .saturating_sub(clip_eff_start_frame)
                .min(total_clip_len);

            for (i, sample) in clip_samples.iter().enumerate().take(i_end).skip(i_start) {
                let abs_frame = clip_eff_start_frame + i;
                let dst_idx = abs_frame - win_start_frame;
                if dst_idx >= total_frames {
                    break;
                }
                let sample_offset_sec = i as f64 / sr_f;
                let local_t = sample_offset_sec - actual_head_sec;
                let timeline_t = eff_clip_start + sample_offset_sec;
                let in_dsp_tail = i >= dry_len;

                let mut gain = base_vol;

                if !in_dsp_tail && !apply_fades_pre_dsp {
                    if fade_in > 0.0 && local_t >= 0.0 && local_t < fade_in {
                        gain *= (local_t / fade_in).clamp(0.0, 1.0);
                    }
                    if fade_out > 0.0
                        && local_t > clip.duration - fade_out
                        && local_t <= clip.duration
                    {
                        gain *= ((clip.duration - local_t) / fade_out).clamp(0.0, 1.0);
                    }
                }

                if in_dsp_tail {
                    // Gentle 15ms click-free fade at the very end of the 1.5s DSP ring-out tail
                    let rem = total_clip_len.saturating_sub(i);
                    if rem < tail_fade_samples {
                        let frac = rem as f64 / tail_fade_samples as f64;
                        gain *= (frac * FRAC_PI_2).sin();
                    }
                }

                if let Some(ref pts) = sorted_env {
                    let clamped_t = local_t.clamp(0.0, clip.duration);
                    gain *= eval_sorted_volume_points(pts, clamped_t, &mut env_cursor);
                }

                if !track.duck_spans.is_empty() {
                    gain *= eval_duck_gain(&track.duck_spans, timeline_t);
                }

                if !in_dsp_tail {
                    for tr in &active_audio_transitions {
                        if timeline_t >= tr.xf_start && timeline_t <= tr.xf_end {
                            let prog = ((timeline_t - tr.xf_start)
                                / (tr.xf_end - tr.xf_start).max(1e-4))
                            .clamp(0.0, 1.0);
                            let angle = prog * FRAC_PI_2;
                            let tr_gain = if tr.is_from { angle.cos() } else { angle.sin() };
                            gain *= tr_gain;
                        } else if (tr.is_from && timeline_t > tr.xf_end)
                            || (!tr.is_from && timeline_t < tr.xf_start)
                        {
                            gain = 0.0;
                        }
                    }
                }

                let g = gain as f32;
                master[dst_idx][0] += sample[0] * g;
                master[dst_idx][1] += sample[1] * g;
            }

            active_clips_mixed += clip_active_count;
        }
    }

    Ok(AudioMixResult {
        sample_rate: MIX_SAMPLE_RATE,
        samples: master,
        active_clips_mixed,
        missing_media_sources,
    })
}

/// Mixes `doc` to 48kHz stereo PCM, writes a 16-bit PCM stereo WAV file to `destination`,
/// and returns measured EBU R128 / BS.1770-4 audio quality metrics.
pub fn render_timeline_audio_wav(
    doc: &TimelineDocument,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<AudioQaMetrics> {
    let mix = mix_timeline_audio(doc, project_root)?;
    write_wav_pcm16_stereo(destination, &mix.samples, mix.sample_rate)?;
    Ok(measure_audio_qa(
        &mix.samples,
        mix.sample_rate,
        mix.active_clips_mixed,
    ))
}

/// Mixes an arbitrary timeline time window `[start_sec, start_sec + duration_sec]` into a 48kHz
/// 16-bit stereo WAV file at `destination` (for fast live playback without rendering the full
/// timeline) and returns its measured EBU R128 / BS.1770-4 audio quality metrics.
pub fn render_timeline_audio_window_wav(
    doc: &TimelineDocument,
    start_sec: f64,
    duration_sec: f64,
    destination: &Path,
    project_root: Option<&Path>,
) -> Result<AudioQaMetrics> {
    let mix = mix_timeline_audio_window(doc, start_sec, duration_sec, project_root)?;
    write_wav_pcm16_stereo(destination, &mix.samples, mix.sample_rate)?;
    Ok(measure_audio_qa(
        &mix.samples,
        mix.sample_rate,
        mix.active_clips_mixed,
    ))
}

enum AudioClipSource<'a> {
    Media {
        src: &'a str,
        media_start: f64,
    },
    Subtimeline {
        composition_src: &'a str,
        playback_start: f64,
        variables: &'a BTreeMap<String, Value>,
    },
}

impl AudioClipSource<'_> {
    fn media_start(&self) -> f64 {
        match *self {
            Self::Media { media_start, .. } => media_start,
            Self::Subtimeline { playback_start, .. } => playback_start,
        }
    }
}

fn active_audio_clip_source(clip: &Clip) -> Option<AudioClipSource<'_>> {
    match &clip.kind {
        ClipKind::Audio { src, media_start } => Some(AudioClipSource::Media {
            src: src.as_str(),
            media_start: *media_start,
        }),
        ClipKind::Video {
            src,
            media_start,
            muted,
        } => {
            if *muted {
                None
            } else {
                Some(AudioClipSource::Media {
                    src: src.as_str(),
                    media_start: *media_start,
                })
            }
        }
        ClipKind::Component {
            composition_src,
            backend: ComponentBackend::Timeline,
            playback_start,
            variables,
        } => Some(AudioClipSource::Subtimeline {
            composition_src: composition_src.as_str(),
            playback_start: *playback_start,
            variables,
        }),
        ClipKind::Image { .. } | ClipKind::Component { .. } => None,
    }
}

fn mix_subtimeline_clip_source(
    composition_src: &str,
    variables: &BTreeMap<String, Value>,
    project_root: Option<&Path>,
    depth: usize,
    visited: &HashSet<PathBuf>,
) -> Result<Option<AudioMixResult>> {
    if depth >= MAX_SUBTIMELINE_DEPTH {
        return Ok(None);
    }
    let Some(root) = project_root else {
        return Ok(None);
    };
    let Some(sub_path) = resolve_subtimeline_path(root, composition_src) else {
        return Ok(None);
    };
    let canonical = fs::canonicalize(&sub_path).unwrap_or(sub_path);
    if visited.contains(&canonical) {
        return Ok(None);
    }
    let Ok(html_text) = fs::read_to_string(&canonical) else {
        return Ok(None);
    };
    let Ok(parsed_sub) = TimelineDocument::from_html(&html_text) else {
        return Ok(None);
    };
    let templated_sub = apply_parent_variables_to_subtimeline(&parsed_sub, variables);
    let mut next_visited = visited.clone();
    next_visited.insert(canonical);
    let sub_mix = mix_timeline_audio_window_inner(
        &templated_sub,
        0.0,
        templated_sub.duration,
        project_root,
        depth + 1,
        &next_visited,
    )?;
    Ok(Some(sub_mix))
}

fn clip_is_reversed(clip: &Clip) -> bool {
    if let Some(ref curve) = clip.speed_curve {
        curve.reverse
    } else {
        clip.playback_rate.is_some_and(|r| r.is_finite() && r < 0.0)
    }
}

fn clip_nominal_abs_rate(clip: &Clip) -> f64 {
    let r = clip.playback_rate.unwrap_or(1.0);
    if r.is_finite() {
        r.abs().clamp(0.125, 16.0)
    } else {
        1.0
    }
}

fn clip_consumed_source_sec(clip: &Clip) -> f64 {
    if let Some(ref curve) = clip.speed_curve {
        integrate_speed_curve(curve, clip.duration.max(0.0))
    } else {
        clip.duration.max(0.0) * clip_nominal_abs_rate(clip)
    }
}

fn is_tail_dsp_slug(effect_type: &str) -> bool {
    let slug = effect_type
        .trim()
        .strip_prefix("builtin.")
        .unwrap_or(effect_type.trim())
        .split('@')
        .next()
        .unwrap_or("");
    matches!(slug, "audio-reverb" | "audio-delay")
}

fn clip_has_tail_dsp(clip: &Clip) -> bool {
    clip.effects
        .iter()
        .any(|fx| fx.enabled && is_tail_dsp_slug(&fx.effect_type))
}

fn get_or_decode_source<'a>(
    resolved: &Path,
    cache: &'a mut HashMap<PathBuf, Vec<[f32; 2]>>,
) -> Result<&'a [[f32; 2]]> {
    let key = resolved.to_path_buf();
    if !cache.contains_key(&key) {
        let pcm = decode_full_source_48k_stereo(resolved)?;
        cache.insert(key.clone(), pcm);
    }
    Ok(cache.get(&key).map(Vec::as_slice).unwrap_or(&[]))
}

/// Renders dry 48kHz stereo clip audio from decoded `source_pcm`, handling `SpeedCurve`,
/// negative `playback_rate` / `reverse`, WSOLA pitch-preserving time-stretch, and real
/// pre-roll / tail crossfade handles.
fn render_clip_audio_dry(
    source_pcm: &[[f32; 2]],
    clip: &Clip,
    media_start: f64,
    head_handle_sec: f64,
    tail_handle_sec: f64,
) -> Vec<[f32; 2]> {
    if let Some(ref curve) = clip.speed_curve {
        return render_speed_curve_wsola(source_pcm, curve, media_start, clip.duration);
    }

    let raw_rate = clip.playback_rate.unwrap_or(1.0);
    let reverse = raw_rate.is_finite() && raw_rate < 0.0;
    let abs_rate = if raw_rate.is_finite() {
        raw_rate.abs().clamp(0.125, 16.0)
    } else {
        1.0
    };

    let eff_media_start = if reverse {
        media_start.max(0.0)
    } else {
        (media_start - head_handle_sec * abs_rate).max(0.0)
    };
    let eff_dur = (head_handle_sec + clip.duration + tail_handle_sec).max(0.0);
    let signed_rate = if reverse { -abs_rate } else { abs_rate };

    slice_and_stretch_48k(source_pcm, eff_media_start, eff_dur, signed_rate)
}

/// Extracts `[media_start ..]` from 48kHz stereo `source_pcm` and applies optional reversal
/// and WSOLA pitch-preserving time-stretch for constant `signed_playback_rate`.
fn slice_and_stretch_48k(
    source_pcm: &[[f32; 2]],
    media_start: f64,
    clip_duration: f64,
    signed_playback_rate: f64,
) -> Vec<[f32; 2]> {
    if source_pcm.is_empty() || clip_duration <= 0.0 {
        return Vec::new();
    }
    let sr_f = MIX_SAMPLE_RATE as f64;
    let reverse = signed_playback_rate.is_finite() && signed_playback_rate < 0.0;
    let rate = if signed_playback_rate.is_finite() {
        signed_playback_rate.abs().clamp(0.125, 16.0)
    } else {
        1.0
    };

    let target_frames = (clip_duration * sr_f).round() as usize;
    if target_frames == 0 {
        return Vec::new();
    }

    let start_idx = (media_start.max(0.0) * sr_f).round() as usize;
    if start_idx >= source_pcm.len() {
        return Vec::new();
    }

    let needed_src = ((clip_duration * rate) * sr_f).ceil() as usize;
    let end_idx = (start_idx.saturating_add(needed_src)).min(source_pcm.len());
    if end_idx <= start_idx {
        return Vec::new();
    }

    let mut seg = source_pcm[start_idx..end_idx].to_vec();
    if reverse {
        seg.reverse();
    }

    if (rate - 1.0).abs() < 1e-4 {
        seg.truncate(target_frames);
        return seg;
    }

    // Clamp output length to what available source audio can genuinely cover at `rate`
    let max_out_frames = ((seg.len() as f64 / rate).round() as usize).min(target_frames);
    wsola_time_stretch_constant(&seg, max_out_frames, rate)
}

/// Time-varying WSOLA pitch-preserving time-stretch driven by a piecewise `SpeedCurve`
/// (and optional `curve.reverse`), keeping audio synchronized with `integrate_speed_curve`.
fn render_speed_curve_wsola(
    source_pcm: &[[f32; 2]],
    curve: &SpeedCurve,
    media_start: f64,
    clip_duration: f64,
) -> Vec<[f32; 2]> {
    if source_pcm.is_empty() || clip_duration <= 0.0 {
        return Vec::new();
    }
    let sr_f = MIX_SAMPLE_RATE as f64;
    let target_frames = (clip_duration * sr_f).round() as usize;
    if target_frames == 0 {
        return Vec::new();
    }

    let start_idx = (media_start.max(0.0) * sr_f).round() as usize;
    if start_idx >= source_pcm.len() {
        return Vec::new();
    }

    let total_src_span_sec = integrate_speed_curve(curve, clip_duration);
    let span_frames = (total_src_span_sec * sr_f).ceil().max(1.0) as usize;
    let end_idx = (start_idx.saturating_add(span_frames)).min(source_pcm.len());
    if end_idx <= start_idx {
        return Vec::new();
    }

    let mut seg = source_pcm[start_idx..end_idx].to_vec();
    if curve.reverse {
        seg.reverse();
    }

    // Fast path: unity forward/reverse curve with constant rate 1.0
    let is_unity = curve.keys.is_empty() || curve.keys.iter().all(|k| (k.rate - 1.0).abs() < 1e-4);
    if is_unity {
        seg.truncate(target_frames);
        return seg;
    }

    let win_len = 1024usize;
    let syn_hop = win_len / 2;
    let delta_max = 192isize;
    let hann = build_hann_window(win_len);

    let mut out = vec![[0.0_f32; 2]; target_frames + win_len];
    let mut norm = vec![0.0_f32; target_frames + win_len];
    let mut prev_natural_pos: isize = 0;

    let mut out_pos = 0usize;
    while out_pos < target_frames {
        let t0 = out_pos as f64 / sr_f;
        let t1 = ((out_pos + syn_hop) as f64 / sr_f).min(clip_duration);
        let src_t0 = integrate_speed_curve(curve, t0);
        let src_t1 = integrate_speed_curve(curve, t1);
        let nominal_ana = (src_t0 * sr_f).round() as isize;
        let hop_src_advance = (src_t1 - src_t0) * sr_f;

        if nominal_ana >= seg.len() as isize {
            break;
        }

        // Freeze frames (near-zero speed) emit smooth silence rather than comb buzz
        if hop_src_advance < 2.0 {
            for k in 0..win_len {
                norm[out_pos + k] += hann[k];
            }
            out_pos += syn_hop;
            continue;
        }

        let chosen = if out_pos == 0 {
            nominal_ana.clamp(0, seg.len().saturating_sub(1) as isize) as usize
        } else {
            find_wsola_best_pos(&seg, prev_natural_pos, nominal_ana, syn_hop, delta_max)
        };

        for k in 0..win_len {
            let s_idx = (chosen + k).min(seg.len() - 1);
            let w = hann[k];
            out[out_pos + k][0] += seg[s_idx][0] * w;
            out[out_pos + k][1] += seg[s_idx][1] * w;
            norm[out_pos + k] += w;
        }

        prev_natural_pos = chosen as isize + syn_hop as isize;
        out_pos += syn_hop;
    }

    out.truncate(target_frames);
    for (i, frame) in out.iter_mut().enumerate() {
        let n = norm[i];
        if n > 1e-5 {
            frame[0] /= n;
            frame[1] /= n;
        }
    }
    out
}

/// WSOLA (Waveform Similarity Overlap-Add) pitch-preserving time-stretch for constant `rate`.
fn wsola_time_stretch_constant(seg: &[[f32; 2]], target_frames: usize, rate: f64) -> Vec<[f32; 2]> {
    if seg.is_empty() || target_frames == 0 {
        return Vec::new();
    }
    let win_len = 1024usize;
    let syn_hop = win_len / 2;
    let delta_max = 192isize;
    let hann = build_hann_window(win_len);

    let mut out = vec![[0.0_f32; 2]; target_frames + win_len];
    let mut norm = vec![0.0_f32; target_frames + win_len];
    let mut prev_natural_pos: isize = 0;

    let mut out_pos = 0usize;
    while out_pos < target_frames {
        let nominal_ana = (out_pos as f64 * rate).round() as isize;
        if nominal_ana >= seg.len() as isize {
            break;
        }

        let chosen = if out_pos == 0 {
            nominal_ana.clamp(0, seg.len().saturating_sub(1) as isize) as usize
        } else {
            find_wsola_best_pos(seg, prev_natural_pos, nominal_ana, syn_hop, delta_max)
        };

        for k in 0..win_len {
            let s_idx = (chosen + k).min(seg.len() - 1);
            let w = hann[k];
            out[out_pos + k][0] += seg[s_idx][0] * w;
            out[out_pos + k][1] += seg[s_idx][1] * w;
            norm[out_pos + k] += w;
        }

        prev_natural_pos = chosen as isize + syn_hop as isize;
        out_pos += syn_hop;
    }

    out.truncate(target_frames);
    for (i, frame) in out.iter_mut().enumerate() {
        let n = norm[i];
        if n > 1e-5 {
            frame[0] /= n;
            frame[1] /= n;
        }
    }
    out
}

fn build_hann_window(len: usize) -> Vec<f32> {
    (0..len)
        .map(|k| (0.5 * (1.0 - (2.0 * PI * k as f64 / len as f64).cos())) as f32)
        .collect()
}

/// Finds the source offset near `nominal_ana` (±`delta_max`) whose waveform best aligns with
/// the natural continuation starting at `ref_pos` over `cmp_len` samples.
fn find_wsola_best_pos(
    seg: &[[f32; 2]],
    ref_pos: isize,
    nominal_ana: isize,
    cmp_len: usize,
    delta_max: isize,
) -> usize {
    let max_valid = seg.len().saturating_sub(1) as isize;
    let clamped_nom = nominal_ana.clamp(0, max_valid);
    if ref_pos < 0 || (ref_pos as usize) + cmp_len > seg.len() {
        return clamped_nom as usize;
    }
    let ref_u = ref_pos as usize;

    let min_cand = (nominal_ana - delta_max).max(0);
    let max_cand = (nominal_ana + delta_max).min((seg.len().saturating_sub(cmp_len)) as isize);
    if max_cand < min_cand {
        return clamped_nom as usize;
    }

    let mut best_pos = clamped_nom.clamp(min_cand, max_cand) as usize;
    let mut best_score = f32::NEG_INFINITY;

    // Stride-4 mono correlation with step-2 search keeps WSOLA fast & phase-locked
    let mut cand = min_cand;
    while cand <= max_cand {
        let c_u = cand as usize;
        let mut dot = 0.0_f32;
        let mut norm_r = 0.0_f32;
        let mut norm_c = 0.0_f32;
        let mut k = 0usize;
        while k < cmp_len {
            let r_s = 0.5 * (seg[ref_u + k][0] + seg[ref_u + k][1]);
            let c_s = 0.5 * (seg[c_u + k][0] + seg[c_u + k][1]);
            dot += r_s * c_s;
            norm_r += r_s * r_s;
            norm_c += c_s * c_s;
            k += 4;
        }
        let denom = (norm_r * norm_c).sqrt();
        let score = if denom > 1e-8 { dot / denom } else { 0.0 };
        if score > best_score {
            best_score = score;
            best_pos = c_u;
        }
        cand += 2;
    }
    best_pos
}

/// Writes stereo `f32` samples (clamped to `[-1.0, 1.0]`) as a standard 16-bit PCM RIFF/WAVE file.
pub fn write_wav_pcm16_stereo(
    destination: &Path,
    samples: &[[f32; 2]],
    sample_rate: u32,
) -> Result<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }

    let num_channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let block_align = num_channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = u32::try_from(samples.len().saturating_mul(usize::from(block_align)))
        .context("WAV data size exceeds 4 GiB RIFF limit")?;
    let riff_chunk_size = 36_u32
        .checked_add(data_bytes)
        .ok_or_else(|| anyhow::anyhow!("WAV RIFF chunk size overflow"))?;

    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_chunk_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM format = 1
    buf.extend_from_slice(&num_channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for frame in samples {
        let l = (frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (frame[1].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }

    let mut file = fs::File::create(destination)
        .with_context(|| format!("Failed to create WAV file '{}'", destination.display()))?;
    file.write_all(&buf)?;
    Ok(())
}

/// Evaluates a pre-sorted slice of `VolumePoint`s at monotonically increasing `local_t` in O(1)
/// amortized time with zero heap allocations.
#[inline]
fn eval_sorted_volume_points(pts: &[VolumePoint], local_t: f64, cursor: &mut usize) -> f64 {
    if pts.is_empty() {
        return 1.0;
    }
    if local_t <= pts[0].t {
        return pts[0].gain.max(0.0);
    }
    let last_idx = pts.len() - 1;
    if local_t >= pts[last_idx].t {
        return pts[last_idx].gain.max(0.0);
    }
    // Reset cursor if called out-of-order, then advance monotonically
    if *cursor >= last_idx || local_t < pts[*cursor].t {
        *cursor = 0;
    }
    while *cursor + 1 < last_idx && pts[*cursor + 1].t < local_t {
        *cursor += 1;
    }
    let a = &pts[*cursor];
    let b = &pts[*cursor + 1];
    let span = b.t - a.t;
    if span <= 1e-9 {
        return b.gain.max(0.0);
    }
    let frac = ((local_t - a.t) / span).clamp(0.0, 1.0);
    (a.gain + (b.gain - a.gain) * frac).max(0.0)
}

/// Evaluates a piecewise-linear `VolumeEnvelope` at clip-local time `local_t`.
pub fn eval_volume_envelope(env: &VolumeEnvelope, local_t: f64) -> f64 {
    if env.points.is_empty() {
        return 1.0;
    }

    let sorted_storage;
    let pts = if env.points.windows(2).all(|w| w[0].t <= w[1].t) {
        env.points.as_slice()
    } else {
        let mut cloned = env.points.clone();
        cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        sorted_storage = cloned;
        sorted_storage.as_slice()
    };

    let mut cursor = 0usize;
    eval_sorted_volume_points(pts, local_t, &mut cursor)
}

/// Evaluates combined track-level voice ducking gain at `timeline_t`, using a smooth 15ms
/// click-free ramp at span edges and taking the lowest active gain when spans overlap.
pub fn eval_duck_gain(spans: &[VoiceDuckSpan], timeline_t: f64) -> f64 {
    let mut combined = 1.0_f64;
    for span in spans {
        if span.end <= span.start || timeline_t < span.start || timeline_t > span.end {
            continue;
        }
        let target = span.gain.clamp(0.0, 1.0);
        let span_dur = span.end - span.start;
        let ramp = 0.015_f64.min(span_dur * 0.25);
        let g = if ramp > 1e-6 && timeline_t < span.start + ramp {
            let frac = (timeline_t - span.start) / ramp;
            1.0 + (target - 1.0) * frac
        } else if ramp > 1e-6 && timeline_t > span.end - ramp {
            let frac = (span.end - timeline_t) / ramp;
            1.0 + (target - 1.0) * frac
        } else {
            target
        };
        combined = combined.min(g);
    }
    combined
}

/// Decodes a segment of an audio or video file to 48kHz stereo `f32` PCM.
///
/// Uses direct Rust RIFF/WAVE decoding for `.wav`, macOS native `AVAssetReader`
/// (`viva_apple_sys::decode_audio_pcm_f32`) for `.mp4`, `.mov`, `.m4a`, `.mp3`, `.aiff`, and
/// optional `ffmpeg` fallback ONLY if `AVAssetReader` fails on a non-Apple container such as
/// `.webm`/`.mkv`. Supports negative `playback_rate` (reverse) and WSOLA pitch-preserving
/// time-stretching consistently across all formats.
pub fn decode_audio_to_48k_stereo(
    path: &Path,
    media_start: f64,
    clip_duration: f64,
    playback_rate: f64,
) -> Result<Vec<[f32; 2]>> {
    let full = decode_full_source_48k_stereo(path)?;
    Ok(slice_and_stretch_48k(
        &full,
        media_start,
        clip_duration,
        playback_rate,
    ))
}

/// Decodes an entire local audio/video file to 48kHz stereo `f32` PCM natively (Rust WAV or
/// macOS `AVAssetReader`), falling back to `ffmpeg` ONLY if `AVAssetReader` fails on a non-Apple
/// container (e.g., `.webm`/`.mkv`).
fn decode_full_source_48k_stereo(path: &Path) -> Result<Vec<[f32; 2]>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "wav"
        && let Some(decoded) = try_decode_wav_full_48k_stereo(path)
    {
        return Ok(decoded);
    }

    match viva_apple_sys::decode_audio_pcm_f32(path, MIX_SAMPLE_RATE, 2) {
        Ok(interleaved) => {
            let mut frames = Vec::with_capacity(interleaved.len() / 2);
            for pair in interleaved.as_chunks::<2>().0 {
                frames.push([pair[0], pair[1]]);
            }
            return Ok(frames);
        }
        Err(err) => {
            let msg = err.to_string();
            // Video-only container with no audio track is valid and yields empty audio (zero ffmpeg!)
            if msg.contains("no_audio_track") || msg.contains("no audio track") {
                return Ok(Vec::new());
            }
            // Optional ffmpeg fallback ONLY for non-Apple containers (e.g. .webm / .mkv / .ogg)
            let allow_ffmpeg_fallback = matches!(
                ext.as_str(),
                "webm" | "mkv" | "ogg" | "opus" | "avi" | "flv" | "ts"
            );
            if !allow_ffmpeg_fallback {
                return Err(err).with_context(|| {
                    format!(
                        "AVAssetReader failed to decode audio from '{}'",
                        path.display()
                    )
                });
            }
        }
    }

    decode_full_audio_ffmpeg_fallback(path)
}

fn try_decode_wav_full_48k_stereo(path: &Path) -> Option<Vec<[f32; 2]>> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut audio_format = 0_u16;
    let mut num_channels = 0_u16;
    let mut src_sample_rate = 0_u32;
    let mut bits_per_sample = 0_u16;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        offset += 8;
        if offset + chunk_size > bytes.len() {
            break;
        }
        let chunk_data = &bytes[offset..offset + chunk_size];
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_format = u16::from_le_bytes(chunk_data[0..2].try_into().ok()?);
            num_channels = u16::from_le_bytes(chunk_data[2..4].try_into().ok()?);
            src_sample_rate = u32::from_le_bytes(chunk_data[4..8].try_into().ok()?);
            bits_per_sample = u16::from_le_bytes(chunk_data[14..16].try_into().ok()?);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk_data);
        }
        offset += chunk_size + (chunk_size & 1);
    }

    let raw = data_slice?;
    if src_sample_rate == 0 || (num_channels != 1 && num_channels != 2) {
        return None;
    }
    let bytes_per_sample = usize::from(bits_per_sample / 8);
    let frame_stride = usize::from(num_channels) * bytes_per_sample;
    if frame_stride == 0 {
        return None;
    }

    let src_frames = raw.len() / frame_stride;
    if src_frames == 0 {
        return Some(Vec::new());
    }

    let mut src_stereo = Vec::with_capacity(src_frames);
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            if num_channels == 1 {
                for ch in raw.as_chunks::<2>().0 {
                    let s = i16::from_le_bytes(*ch) as f32 / 32768.0;
                    src_stereo.push([s, s]);
                }
            } else {
                for ch in raw.as_chunks::<4>().0 {
                    let l = i16::from_le_bytes([ch[0], ch[1]]) as f32 / 32768.0;
                    let r = i16::from_le_bytes([ch[2], ch[3]]) as f32 / 32768.0;
                    src_stereo.push([l, r]);
                }
            }
        }
        (1, 24) => {
            let decode_i24 = |b0: u8, b1: u8, b2: u8| -> f32 {
                let raw_i32 =
                    ((i32::from(b0)) | (i32::from(b1) << 8) | (i32::from(b2) << 16)) << 8 >> 8;
                raw_i32 as f32 / 8_388_608.0
            };
            if num_channels == 1 {
                for ch in raw.as_chunks::<3>().0 {
                    let s = decode_i24(ch[0], ch[1], ch[2]);
                    src_stereo.push([s, s]);
                }
            } else {
                for ch in raw.as_chunks::<6>().0 {
                    let l = decode_i24(ch[0], ch[1], ch[2]);
                    let r = decode_i24(ch[3], ch[4], ch[5]);
                    src_stereo.push([l, r]);
                }
            }
        }
        (1, 32) => {
            if num_channels == 1 {
                for ch in raw.as_chunks::<4>().0 {
                    let s = i32::from_le_bytes(*ch) as f32 / 2_147_483_648.0;
                    src_stereo.push([s, s]);
                }
            } else {
                for ch in raw.as_chunks::<8>().0 {
                    let l =
                        i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32 / 2_147_483_648.0;
                    let r =
                        i32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as f32 / 2_147_483_648.0;
                    src_stereo.push([l, r]);
                }
            }
        }
        (3, 32) => {
            if num_channels == 1 {
                for ch in raw.as_chunks::<4>().0 {
                    let s = f32::from_le_bytes(*ch);
                    src_stereo.push([s, s]);
                }
            } else {
                for ch in raw.as_chunks::<8>().0 {
                    let l = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let r = f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
                    src_stereo.push([l, r]);
                }
            }
        }
        _ => return None,
    }

    if src_sample_rate == MIX_SAMPLE_RATE {
        return Some(src_stereo);
    }

    // Linear resample to 48kHz stereo
    let out_len = ((src_stereo.len() as f64 * MIX_SAMPLE_RATE as f64) / src_sample_rate as f64)
        .round() as usize;
    let step = src_sample_rate as f64 / MIX_SAMPLE_RATE as f64;
    let max_idx = src_stereo.len().saturating_sub(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * step;
        let idx0 = (pos.floor() as usize).min(max_idx);
        let idx1 = (idx0 + 1).min(max_idx);
        let frac = (pos - pos.floor()) as f32;
        let a = src_stereo[idx0];
        let b = src_stereo[idx1];
        out.push([a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]);
    }
    Some(out)
}

fn decode_full_audio_ffmpeg_fallback(path: &Path) -> Result<Vec<[f32; 2]>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "2", "-ar", "48000", "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| {
            format!(
                "Failed to spawn ffmpeg fallback audio decoder for '{}'",
                path.display()
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("does not contain any stream")
            || stderr.contains("matches no streams")
            || stderr.contains("Output file #0 does not contain any stream")
        {
            return Ok(Vec::new());
        }
        bail!(
            "ffmpeg fallback audio decode failed for '{}': {}",
            path.display(),
            stderr.trim()
        );
    }

    let mut frames = Vec::with_capacity(output.stdout.len() / 8);
    for chunk in output.stdout.as_chunks::<8>().0 {
        let l = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let r = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        frames.push([l, r]);
    }
    Ok(frames)
}

/// Biquad Direct Form II Transposed filter in `f64` precision for ITU-R BS.1770-4 K-weighting.
#[derive(Debug, Clone, Copy)]
struct Biquad64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad64 {
    const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Returns the two ITU-R BS.1770-4 K-weighting filter stages `(stage1_pre, stage2_rlb)` for `sr`.
fn bs1770_k_weighting_filters(sample_rate: u32) -> (Biquad64, Biquad64) {
    if sample_rate == 48_000 {
        // Exact published ITU-R BS.1770-4 Table 1 & Table 2 coefficients for 48 kHz
        let stage1 = Biquad64::new(
            1.535_124_859_586_97,
            -2.691_696_189_406_38,
            1.198_392_810_852_85,
            -1.690_659_293_182_41,
            0.732_480_774_215_85,
        );
        let stage2 = Biquad64::new(1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21);
        return (stage1, stage2);
    }

    // General bilinear transform from BS.1770-4 analog prototypes for arbitrary sample rates
    let fs = sample_rate.max(8_000) as f64;

    // Stage 1: High-shelf pre-filter
    let db = 3.999_843_853_973_347;
    let f0_1 = 1_681.974_450_955_533;
    let q_1 = 0.707_175_236_955_419_6;
    let k1 = (PI * f0_1 / fs).tan();
    let vh = 10.0_f64.powf(db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0_1 = 1.0 + k1 / q_1 + k1 * k1;
    let stage1 = Biquad64::new(
        (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - vh) / a0_1,
        (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
        2.0 * (k1 * k1 - 1.0) / a0_1,
        (1.0 - k1 / q_1 + k1 * k1) / a0_1,
    );

    // Stage 2: High-pass RLB weighting filter
    let f0_2 = 38.135_470_876_024_44;
    let q_2 = 0.500_327_037_323_877_3;
    let k2 = (PI * f0_2 / fs).tan();
    let a0_2 = 1.0 + k2 / q_2 + k2 * k2;
    let stage2 = Biquad64::new(
        1.0,
        -2.0,
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_2,
        (1.0 - k2 / q_2 + k2 * k2) / a0_2,
    );
    (stage1, stage2)
}

/// Builds 3 fractional polyphase windowed-sinc kernels (phases 0.25, 0.50, 0.75; 12 taps each)
/// for 4× oversampled BS.1770-4 True Peak estimation.
fn build_4x_true_peak_kernels() -> [[f64; 12]; 3] {
    let mut kernels = [[0.0_f64; 12]; 3];
    for (p_idx, kernel) in kernels.iter_mut().enumerate() {
        let frac = (p_idx + 1) as f64 * 0.25;
        let mut sum = 0.0;
        for (k, tap) in kernel.iter_mut().enumerate() {
            let t = (k as f64 - 5.0) - frac;
            let sinc = if t.abs() < 1e-12 {
                1.0
            } else {
                (PI * t).sin() / (PI * t)
            };
            let w = 0.42 + 0.5 * (PI * t / 6.0).cos() + 0.08 * (2.0 * PI * t / 6.0).cos();
            let v = sinc * w;
            *tap = v;
            sum += v;
        }
        if sum.abs() > 1e-12 {
            for tap in kernel.iter_mut() {
                *tap /= sum;
            }
        }
    }
    kernels
}

/// Measures ITU-R BS.1770-4 / EBU R128 K-weighted integrated LUFS, 4× oversampled True Peak dBFS,
/// sample peak dBFS, sample clipping count, and silence intervals (`< -50 dBFS` for `>= 0.5s`).
pub fn measure_audio_qa(
    samples: &[[f32; 2]],
    sample_rate: u32,
    active_clips_mixed: usize,
) -> AudioQaMetrics {
    let sr = sample_rate.max(8_000);
    let duration_sec = samples.len() as f64 / sr as f64;
    if samples.is_empty() {
        return AudioQaMetrics {
            sample_rate: sr,
            duration_sec: 0.0,
            active_clips_mixed,
            integrated_lufs: SILENCE_FLOOR_DB,
            true_peak_dbfs: SILENCE_FLOOR_DB,
            sample_peak_dbfs: SILENCE_FLOOR_DB,
            clipping_sample_count: 0,
            silence_intervals: Vec::new(),
        };
    }

    // 1. Sample peak & clipping count
    let mut max_sample_peak = 0.0_f64;
    let mut clipping_sample_count = 0usize;
    for frame in samples {
        for &s in frame {
            let a = (s as f64).abs();
            if a > max_sample_peak {
                max_sample_peak = a;
            }
            if a >= 0.9999 {
                clipping_sample_count += 1;
            }
        }
    }

    // 2. 4× oversampled True Peak (BS.1770-4 Annex 2)
    let mut max_true_peak = max_sample_peak;
    let n = samples.len();
    if max_sample_peak > 1e-10 {
        let kernels = build_4x_true_peak_kernels();
        for i in 0..n {
            for kernel in &kernels {
                let mut acc_l = 0.0_f64;
                let mut acc_r = 0.0_f64;
                for (k, &coeff) in kernel.iter().enumerate() {
                    let src_i = i as isize + (k as isize - 5);
                    if src_i >= 0 && (src_i as usize) < n {
                        let s = samples[src_i as usize];
                        acc_l += s[0] as f64 * coeff;
                        acc_r += s[1] as f64 * coeff;
                    }
                }
                max_true_peak = max_true_peak.max(acc_l.abs()).max(acc_r.abs());
            }
        }
    }

    let sample_peak_dbfs = if max_sample_peak > 1e-10 {
        20.0 * max_sample_peak.log10()
    } else {
        SILENCE_FLOOR_DB
    };
    let true_peak_dbfs = if max_true_peak > 1e-10 {
        20.0 * max_true_peak.log10()
    } else {
        SILENCE_FLOOR_DB
    };

    // 3. ITU-R BS.1770-4 K-weighted Integrated Loudness (LUFS) with -70 LUFS abs & -10 LU rel gates
    let (mut l_s1, mut l_s2) = bs1770_k_weighting_filters(sr);
    let (mut r_s1, mut r_s2) = bs1770_k_weighting_filters(sr);

    let mut kw_sq_sum = Vec::with_capacity(n);
    for frame in samples {
        let yl = l_s2.process(l_s1.process(frame[0] as f64));
        let yr = r_s2.process(r_s1.process(frame[1] as f64));
        // Channel weights G_L = 1.0, G_R = 1.0
        kw_sq_sum.push(yl * yl + yr * yr);
    }

    let block_len = ((0.4 * sr as f64).round() as usize).max(1);
    let hop_len = ((0.1 * sr as f64).round() as usize).max(1);

    let mut block_powers = Vec::new();
    if n >= block_len {
        let mut start = 0usize;
        while start + block_len <= n {
            let sum: f64 = kw_sq_sum[start..start + block_len].iter().sum();
            block_powers.push(sum / block_len as f64);
            start += hop_len;
        }
    } else {
        // Short clip fallback (< 400ms): evaluate as a single gating block
        let sum: f64 = kw_sq_sum.iter().sum();
        block_powers.push(sum / n as f64);
    }

    // Absolute gate: > -70.0 LUFS
    let abs_gate_power = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let abs_passed: Vec<f64> = block_powers
        .iter()
        .copied()
        .filter(|&p| p > abs_gate_power)
        .collect();

    let integrated_lufs = if abs_passed.is_empty() {
        SILENCE_FLOOR_DB
    } else {
        let mean_abs = abs_passed.iter().sum::<f64>() / abs_passed.len() as f64;
        let ungated_lufs = -0.691 + 10.0 * mean_abs.log10();
        let rel_gate_lufs = ungated_lufs - 10.0;
        let rel_gate_power = 10.0_f64.powf((rel_gate_lufs + 0.691) / 10.0);

        let rel_passed: Vec<f64> = abs_passed
            .into_iter()
            .filter(|&p| p > rel_gate_power)
            .collect();

        if rel_passed.is_empty() {
            ungated_lufs
        } else {
            let mean_rel = rel_passed.iter().sum::<f64>() / rel_passed.len() as f64;
            -0.691 + 10.0 * mean_rel.log10()
        }
    };

    // 4. Silence interval detection (< -50 dBFS for >= 0.5s in 100ms windows)
    let win_len = hop_len;
    let silence_rms_thresh = 10.0_f64.powf(-50.0 / 20.0);
    let min_silence_sec = 0.5;
    let mut silence_intervals = Vec::new();
    let mut current_silence_start: Option<f64> = None;

    let mut pos = 0usize;
    while pos < n {
        let end = (pos + win_len).min(n);
        let len = (end - pos).max(1);
        let mut sq = 0.0_f64;
        for frame in &samples[pos..end] {
            let l = frame[0] as f64;
            let r = frame[1] as f64;
            sq += 0.5 * (l * l + r * r);
        }
        let rms = (sq / len as f64).sqrt();
        let win_start_sec = pos as f64 / sr as f64;
        if rms < silence_rms_thresh {
            if current_silence_start.is_none() {
                current_silence_start = Some(win_start_sec);
            }
        } else if let Some(s_start) = current_silence_start.take() {
            let dur = win_start_sec - s_start;
            if dur >= min_silence_sec {
                silence_intervals.push(SilenceInterval {
                    start_sec: s_start,
                    end_sec: win_start_sec,
                    duration_sec: dur,
                });
            }
        }
        pos = end;
    }
    if let Some(s_start) = current_silence_start {
        let dur = duration_sec - s_start;
        if dur >= min_silence_sec {
            silence_intervals.push(SilenceInterval {
                start_sec: s_start,
                end_sec: duration_sec,
                duration_sec: dur,
            });
        }
    }

    AudioQaMetrics {
        sample_rate: sr,
        duration_sec,
        active_clips_mixed,
        integrated_lufs,
        true_peak_dbfs,
        sample_peak_dbfs,
        clipping_sample_count,
        silence_intervals,
    }
}
