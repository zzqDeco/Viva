//! Multi-Track 48kHz Stereo Audio Mixer, WAV Writer & ITU-R BS.1770-4 / EBU R128 Loudness QA.
//!
//! Decodes active `<audio>` and unmuted `<video>` clips (without speed curves), applies
//! `playback_rate`, `volume`, `fade_in`/`fade_out`, `volume_envelope` linear interpolation,
//! track-level `VoiceDuckSpan` ducking, and enabled `viva_effects::apply_audio_effect` DSP nodes,
//! mixes into a 48kHz stereo `f32` bus, writes 16-bit PCM stereo WAV, and measures real
//! BS.1770-4 / EBU R128 K-weighted integrated LUFS, 4× oversampled True Peak dBFS, sample
//! clipping count, and silence intervals.

use crate::video_decoder::resolve_media_path;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use viva_effects::{EffectStage, apply_audio_effect, global_catalog};
use viva_timeline::{ClipKind, TimelineDocument, VoiceDuckSpan, VolumeEnvelope};

/// Canonical broadcast sample rate for Viva's stereo audio mix bus.
pub const MIX_SAMPLE_RATE: u32 = 48_000;

/// Silent floor sentinel in dBFS / LUFS (kept finite for clean JSON serialization).
pub const SILENCE_FLOOR_DB: f64 = -120.0;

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
    let total_frames = ((doc.duration.max(0.0) * MIX_SAMPLE_RATE as f64).ceil() as usize).max(1);
    let mut master = vec![[0.0_f32; 2]; total_frames];
    let mut active_clips_mixed = 0usize;
    let mut missing_media_sources = Vec::new();
    let catalog = global_catalog();

    for track in &doc.tracks {
        if track.muted {
            continue;
        }
        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            let (src, media_start) = match &clip.kind {
                ClipKind::Audio { src, media_start } => (src.as_str(), *media_start),
                ClipKind::Video {
                    src,
                    media_start,
                    muted,
                } => {
                    if *muted || clip.speed_curve.is_some() {
                        continue;
                    }
                    (src.as_str(), *media_start)
                }
                ClipKind::Image { .. } | ClipKind::Component { .. } => continue,
            };

            let Some(resolved) = resolve_media_path(src, project_root) else {
                missing_media_sources.push(src.to_string());
                continue;
            };
            if !resolved.exists() {
                missing_media_sources.push(src.to_string());
                continue;
            }

            let playback_rate = clip.playback_rate.unwrap_or(1.0).abs().clamp(0.125, 16.0);
            let mut clip_samples = decode_audio_to_48k_stereo(
                &resolved,
                media_start.max(0.0),
                clip.duration,
                playback_rate,
            )?;
            if clip_samples.is_empty() {
                continue;
            }

            // Apply every enabled Audio DSP effect node on this clip
            for fx in &clip.effects {
                if !fx.enabled {
                    continue;
                }
                if let Some(manifest) = catalog.get(&fx.effect_type)
                    && manifest.stage == EffectStage::AudioAcceleratePass
                {
                    apply_audio_effect(&mut clip_samples, MIX_SAMPLE_RATE, fx);
                }
            }

            let base_vol = clip.volume.unwrap_or(1.0).max(0.0);
            let fade_in = clip.fade_in.unwrap_or(0.0).max(0.0);
            let fade_out = clip.fade_out.unwrap_or(0.0).max(0.0);
            let clip_start_frame = (clip.start.max(0.0) * MIX_SAMPLE_RATE as f64).round() as usize;

            // Collect any audio crossfade transitions touching this clip
            let active_audio_transitions: Vec<(f64, f64, bool)> = doc
                .transitions
                .iter()
                .filter(|tr| tr.audio == "crossfade" && (tr.from == clip.id || tr.to == clip.id))
                .map(|tr| (tr.start, tr.duration, tr.from == clip.id))
                .collect();

            for (i, sample) in clip_samples.iter().enumerate() {
                let dst_idx = clip_start_frame + i;
                if dst_idx >= total_frames {
                    break;
                }
                let local_t = i as f64 / MIX_SAMPLE_RATE as f64;
                let timeline_t = clip.start + local_t;

                let mut gain = base_vol;

                if fade_in > 0.0 && local_t < fade_in {
                    gain *= (local_t / fade_in).clamp(0.0, 1.0);
                }
                if fade_out > 0.0 && local_t > clip.duration - fade_out {
                    gain *= ((clip.duration - local_t) / fade_out).clamp(0.0, 1.0);
                }

                if let Some(ref env) = clip.volume_envelope {
                    gain *= eval_volume_envelope(env, local_t);
                }

                if !track.duck_spans.is_empty() {
                    gain *= eval_duck_gain(&track.duck_spans, timeline_t);
                }

                for &(tr_start, tr_dur, is_from) in &active_audio_transitions {
                    if timeline_t >= tr_start && timeline_t <= tr_start + tr_dur {
                        let prog = ((timeline_t - tr_start) / tr_dur.max(1e-4)).clamp(0.0, 1.0);
                        let tr_gain = if is_from {
                            (1.0 - prog).sqrt()
                        } else {
                            prog.sqrt()
                        };
                        gain *= tr_gain;
                    }
                }

                let g = gain as f32;
                master[dst_idx][0] += sample[0] * g;
                master[dst_idx][1] += sample[1] * g;
            }

            active_clips_mixed += 1;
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

    if local_t <= pts[0].t {
        return pts[0].gain.max(0.0);
    }
    if let Some(last) = pts.last()
        && local_t >= last.t
    {
        return last.gain.max(0.0);
    }

    for pair in pts.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if local_t >= a.t && local_t <= b.t {
            let span = b.t - a.t;
            if span <= 1e-9 {
                return b.gain.max(0.0);
            }
            let frac = ((local_t - a.t) / span).clamp(0.0, 1.0);
            return (a.gain + (b.gain - a.gain) * frac).max(0.0);
        }
    }
    1.0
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
/// Reads standard PCM/IEEE-float `.wav` files directly in Rust; falls back to `ffmpeg` for all
/// other formats and codecs.
pub fn decode_audio_to_48k_stereo(
    path: &Path,
    media_start: f64,
    clip_duration: f64,
    playback_rate: f64,
) -> Result<Vec<[f32; 2]>> {
    let is_wav = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));

    if is_wav
        && let Some(decoded) =
            try_decode_wav_direct(path, media_start, clip_duration, playback_rate)
    {
        return Ok(decoded);
    }

    decode_audio_ffmpeg(path, media_start, clip_duration, playback_rate)
}

fn try_decode_wav_direct(
    path: &Path,
    media_start: f64,
    clip_duration: f64,
    playback_rate: f64,
) -> Option<Vec<[f32; 2]>> {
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

    // Parse raw PCM / IEEE-float frames into stereo f32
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

    // Resample & time-stretch from [media_start ..] into 48kHz stereo
    let target_frames = (clip_duration.max(0.0) * MIX_SAMPLE_RATE as f64).round() as usize;
    let start_pos = media_start.max(0.0) * src_sample_rate as f64;
    let step = (src_sample_rate as f64 / MIX_SAMPLE_RATE as f64) * playback_rate.max(0.125);

    let mut out = Vec::with_capacity(target_frames);
    let max_idx = src_stereo.len().saturating_sub(1);
    for i in 0..target_frames {
        let pos = start_pos + (i as f64) * step;
        if pos >= src_stereo.len() as f64 {
            break;
        }
        let idx0 = (pos.floor() as usize).min(max_idx);
        let idx1 = (idx0 + 1).min(max_idx);
        let frac = (pos - pos.floor()) as f32;
        let a = src_stereo[idx0];
        let b = src_stereo[idx1];
        out.push([a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]);
    }
    Some(out)
}

fn build_atempo_filter_chain(playback_rate: f64) -> Option<String> {
    if (playback_rate - 1.0).abs() < 1e-4 {
        return None;
    }
    let mut rem = playback_rate.clamp(0.125, 16.0);
    let mut stages = Vec::new();
    while rem > 2.0 {
        stages.push("atempo=2.0".to_string());
        rem /= 2.0;
    }
    while rem < 0.5 {
        stages.push("atempo=0.5".to_string());
        rem /= 0.5;
    }
    stages.push(format!("atempo={rem:.6}"));
    Some(stages.join(","))
}

fn decode_audio_ffmpeg(
    path: &Path,
    media_start: f64,
    clip_duration: f64,
    playback_rate: f64,
) -> Result<Vec<[f32; 2]>> {
    let rate = playback_rate.clamp(0.125, 16.0);
    let source_dur = (clip_duration * rate).max(0.001);
    let ss = format!("{:.6}", media_start.max(0.0));
    let dur_str = format!("{source_dur:.6}");

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin", "-ss", &ss, "-t", &dur_str, "-i"])
        .arg(path)
        .args(["-vn"]);

    if let Some(af) = build_atempo_filter_chain(rate) {
        cmd.args(["-af", &af]);
    }

    let output = cmd
        .args(["-ac", "2", "-ar", "48000", "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| {
            format!(
                "Failed to spawn ffmpeg audio decoder for '{}'",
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
            "ffmpeg audio decode failed for '{}': {}",
            path.display(),
            stderr.trim()
        );
    }

    let target_frames = (clip_duration.max(0.0) * MIX_SAMPLE_RATE as f64).round() as usize;
    let mut frames = Vec::with_capacity((output.stdout.len() / 8).min(target_frames));
    for chunk in output.stdout.as_chunks::<8>().0 {
        if frames.len() >= target_frames {
            break;
        }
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
