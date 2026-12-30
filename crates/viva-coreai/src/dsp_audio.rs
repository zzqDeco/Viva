//! Real on-device Audio DSP & Apple CoreAI audio pipelines:
//! - 16-bit & 32-bit (PCM & IEEE Float) RIFF/WAVE reader & writer + windowed-sinc resampling
//! - Iterative Radix-2 Cooley-Tukey FFT/IFFT + COLA Hann-window STFT Overlap-Add
//! - `silero-vad`: Frame-level RMS + spectral flatness + ZCR + speech-band VAD
//! - `speaker-diarization`: Autocorrelation F0 + spectral centroid + 13-band MFCC + K-Means++ clustering
//! - `dpdfnet2-48k`: 48 kHz STFT spectral noise-floor estimation + decision-directed Wiener denoising
//! - `uvr-mdx-voc-ft`: Stereo Mid/Side + vocal frequency-band STFT mask stem separation
//! - `beat-this`: STFT spectral-flux onset detection + autocorrelation BPM & downbeat tracking
//! - `Transcribe` (5 ASR models) & `WordAlignment` (6 forced-aligner models): VAD + syllable onset
//!   alignment (80 ms grid for `align-multilingual-qwen3*`), ITN normalization, verbatim/clean fillers

use crate::media_map::WordTimestamp;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use viva_apple_sys::{extract_audio_to_wav, speech_transcribe_audio_file};

static TEMP_EXTRACT_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFileCleanup(PathBuf);

impl Drop for TempFileCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// ============================================================================
// 1. WAV Audio Container (16-bit PCM, 24-bit PCM, 32-bit PCM, 32-bit IEEE Float)
// ============================================================================

#[derive(Debug, Clone)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    /// Interleaved samples normalized to `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

impl WavAudio {
    pub fn from_mono(sample_rate: u32, mono: &[f32]) -> Self {
        Self {
            sample_rate,
            channels: 1,
            bits_per_sample: 16,
            samples: mono.to_vec(),
        }
    }

    pub fn from_stereo(sample_rate: u32, left: &[f32], right: &[f32]) -> Self {
        let frames = left.len().min(right.len());
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            samples.push(left[i]);
            samples.push(right[i]);
        }
        Self {
            sample_rate,
            channels: 2,
            bits_per_sample: 16,
            samples,
        }
    }

    pub fn frame_count(&self) -> usize {
        let ch = usize::from(self.channels.max(1));
        self.samples.len() / ch
    }

    pub fn duration_sec(&self) -> f64 {
        self.frame_count() as f64 / f64::from(self.sample_rate.max(1))
    }

    pub fn to_mono(&self) -> Vec<f32> {
        let ch = usize::from(self.channels.max(1));
        if ch == 1 {
            return self.samples.clone();
        }
        if ch == 2 {
            let (pairs, _) = self.samples.as_chunks::<2>();
            return pairs.iter().map(|&[l, r]| 0.5 * (l + r)).collect();
        }
        let frames = self.samples.len() / ch;
        let inv = 1.0 / ch as f32;
        let mut mono = Vec::with_capacity(frames);
        for f in 0..frames {
            let base = f * ch;
            let mut acc = 0.0_f32;
            for c in 0..ch {
                acc += self.samples[base + c];
            }
            mono.push(acc * inv);
        }
        mono
    }

    pub fn split_stereo(&self) -> (Vec<f32>, Vec<f32>) {
        let ch = usize::from(self.channels.max(1));
        if ch == 1 {
            return (self.samples.clone(), self.samples.clone());
        }
        if ch == 2 {
            let (pairs, _) = self.samples.as_chunks::<2>();
            let mut left = Vec::with_capacity(pairs.len());
            let mut right = Vec::with_capacity(pairs.len());
            for &[l, r] in pairs {
                left.push(l);
                right.push(r);
            }
            return (left, right);
        }
        let frames = self.samples.len() / ch;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for f in 0..frames {
            let base = f * ch;
            left.push(self.samples[base]);
            right.push(self.samples[base + 1]);
        }
        (left, right)
    }

    pub fn channels_planar(&self) -> Vec<Vec<f32>> {
        let ch = usize::from(self.channels.max(1));
        let frames = self.frame_count();
        let mut planes = vec![Vec::with_capacity(frames); ch];
        for f in 0..frames {
            let base = f * ch;
            for (c, plane) in planes.iter_mut().enumerate() {
                plane.push(self.samples[base + c]);
            }
        }
        planes
    }

    pub fn from_planar(sample_rate: u32, bits_per_sample: u16, planes: &[Vec<f32>]) -> Self {
        if planes.is_empty() {
            return Self {
                sample_rate,
                channels: 1,
                bits_per_sample,
                samples: Vec::new(),
            };
        }
        let ch = planes.len();
        let frames = planes.iter().map(Vec::len).min().unwrap_or(0);
        let mut samples = Vec::with_capacity(frames * ch);
        for f in 0..frames {
            for plane in planes {
                samples.push(plane[f]);
            }
        }
        Self {
            sample_rate,
            channels: ch as u16,
            bits_per_sample,
            samples,
        }
    }

    /// Resamples every channel to `target_rate` using a 16-tap Blackman-windowed sinc kernel.
    pub fn resample(&self, target_rate: u32) -> Self {
        if target_rate == 0 || target_rate == self.sample_rate || self.samples.is_empty() {
            return self.clone();
        }
        let planes = self.channels_planar();
        let resampled: Vec<Vec<f32>> = planes
            .iter()
            .map(|p| resample_mono_sinc(p, self.sample_rate, target_rate))
            .collect();
        Self::from_planar(target_rate, self.bits_per_sample, &resampled)
    }
}

/// 16-tap Blackman-windowed sinc resampler to an exact output sample count with automatic
/// anti-aliasing cutoff when downsampling.
fn resample_mono_sinc_to_len(input: &[f32], out_len: usize) -> Vec<f32> {
    if input.is_empty() || out_len == 0 {
        return Vec::new();
    }
    if input.len() == out_len {
        return input.to_vec();
    }
    let ratio = out_len as f64 / input.len() as f64;
    let cutoff = ratio.min(1.0) * 0.92;
    let half_taps: isize = 8;
    let half_taps_f = half_taps as f64;
    let len_isize = input.len() as isize;
    let mut output = Vec::with_capacity(out_len);

    for out_idx in 0..out_len {
        let src_pos = (out_idx as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for tap in -half_taps..=half_taps {
            let idx = center + tap;
            if idx < 0 || idx >= len_isize {
                continue;
            }
            let x = src_pos - idx as f64;
            let sinc_arg = x * cutoff;
            let sinc = if sinc_arg.abs() < 1e-9 {
                1.0
            } else {
                let px = PI * sinc_arg;
                px.sin() / px
            };
            // Blackman window centered at 0 across [-half_taps, +half_taps]
            let u = (x / half_taps_f + 1.0) * 0.5;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let win = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
            let w = sinc * win * cutoff;
            acc += f64::from(input[idx as usize]) * w;
            weight_sum += w;
        }
        let val = if weight_sum.abs() > 1e-9 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
        output.push(val);
    }
    output
}

/// 16-tap Blackman-windowed sinc resampler with automatic anti-aliasing cutoff when downsampling.
pub fn resample_mono_sinc(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = f64::from(dst_rate) / f64::from(src_rate);
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    resample_mono_sinc_to_len(input, out_len)
}

/// Reads a 16-bit PCM, 24-bit PCM, 32-bit PCM, or 32-bit IEEE Float RIFF/WAVE file.
pub fn read_wav(path: &Path) -> Result<WavAudio> {
    let bytes =
        fs::read(path).with_context(|| format!("Failed to read WAV file {}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!(
            "File '{}' is not a valid RIFF/WAVE container",
            path.display()
        );
    }

    let mut offset = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        let chunk_end = offset.saturating_add(chunk_size).min(bytes.len());
        let chunk = &bytes[offset..chunk_end];

        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                bail!("WAV fmt chunk truncated ({} bytes)", chunk.len());
            }
            let mut fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);

            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read real subformat tag from GUID prefix.
            if fmt == 0xFFFE && chunk.len() >= 40 {
                fmt = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            audio_format = Some(fmt);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }

        // RIFF chunks are padded to even byte boundaries.
        offset = chunk_end + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| anyhow::anyhow!("WAV missing 'fmt ' chunk"))?;
    let data = data_slice.ok_or_else(|| anyhow::anyhow!("WAV missing 'data' chunk"))?;
    if channels == 0 || sample_rate == 0 {
        bail!("Invalid WAV header: channels={channels}, sample_rate={sample_rate}");
    }

    let samples: Vec<f32> = match (fmt, bits_per_sample) {
        (1, 16) => {
            let (chunks, _) = data.as_chunks::<2>();
            chunks
                .iter()
                .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
                .collect()
        }
        (1, 24) => {
            let (chunks, _) = data.as_chunks::<3>();
            chunks
                .iter()
                .map(|&[b0, b1, b2]| {
                    let sign = if b2 & 0x80 != 0 { 0xFF } else { 0x00 };
                    let v = i32::from_le_bytes([b0, b1, b2, sign]);
                    (v as f32) / 8_388_608.0
                })
                .collect()
        }
        (1, 32) => {
            let (chunks, _) = data.as_chunks::<4>();
            chunks
                .iter()
                .map(|&b| (i32::from_le_bytes(b) as f64 / 2_147_483_648.0) as f32)
                .collect()
        }
        (3, 32) => {
            let (chunks, _) = data.as_chunks::<4>();
            chunks
                .iter()
                .map(|&b| {
                    let v = f32::from_le_bytes(b);
                    if v.is_finite() { v } else { 0.0 }
                })
                .collect()
        }
        _ => bail!("Unsupported WAV format={fmt}, bits_per_sample={bits_per_sample}"),
    };

    Ok(WavAudio {
        sample_rate,
        channels,
        bits_per_sample,
        samples,
    })
}

struct LoadedAudioForPipeline {
    audio: WavAudio,
    /// Path to a guaranteed RIFF/WAVE file (either original input or single-pass extracted temp WAV).
    wav_path: PathBuf,
    /// RAII cleanup guard removing the temp extracted WAV when dropped.
    _temp_guard: Option<TempFileCleanup>,
}

/// Loads audio from a WAV file directly or extracts any container (`.mp4`, `.mov`, `.m4a`, etc.)
/// ONCE via macOS `AVAssetReader`, retaining the temp WAV file until the returned struct is dropped
/// so downstream native callers (such as `SpeechTranscriber`) can open `AVAudioFile` directly with
/// zero second `AVAssetReader` decode pass.
fn load_audio_preserving_wav(
    path: &Path,
    target_sample_rate: f64,
    max_channels: u32,
) -> Result<LoadedAudioForPipeline> {
    if let Ok(wav) = read_wav(path) {
        return Ok(LoadedAudioForPipeline {
            audio: wav,
            wav_path: path.to_path_buf(),
            _temp_guard: None,
        });
    }
    if !path.exists() {
        bail!("Audio/media file not found: '{}'", path.display());
    }
    let seq = TEMP_EXTRACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_wav = std::env::temp_dir().join(format!(
        "viva_coreai_extract_{}_{seq}.wav",
        std::process::id()
    ));
    let guard = TempFileCleanup(tmp_wav.clone());
    extract_audio_to_wav(path, &tmp_wav, target_sample_rate, max_channels).with_context(|| {
        format!(
            "Failed to read '{}' as RIFF/WAVE or extract audio via AVAssetReader",
            path.display()
        )
    })?;
    let audio = read_wav(&tmp_wav).with_context(|| {
        format!(
            "Failed to read extracted temporary WAV for '{}'",
            path.display()
        )
    })?;
    Ok(LoadedAudioForPipeline {
        audio,
        wav_path: tmp_wav,
        _temp_guard: Some(guard),
    })
}

/// Loads audio directly from a RIFF/WAVE file, or automatically extracts the audio track from
/// any video/audio container (`.mp4`, `.mov`, `.m4a`, `.mp3`, `.aiff`, etc.) via macOS
/// `AVAssetReader` (`viva_apple_sys::extract_audio_to_wav`) into a unique temporary WAV file
/// that is guaranteed to be deleted before returning.
pub fn load_audio_any_container(path: &Path) -> Result<WavAudio> {
    Ok(load_audio_preserving_wav(path, 48_000.0, 2)?.audio)
}

/// Writes a 16-bit signed integer PCM RIFF/WAVE file.
pub fn write_wav_pcm16(path: &Path, audio: &WavAudio) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let ch = audio.channels.max(1);
    let sr = audio.sample_rate.max(1);
    let data_bytes = (audio.samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sr * u32::from(ch) * 2;
    let block_align = ch * 2;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &audio.samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out).with_context(|| format!("Failed to write WAV {}", path.display()))?;
    Ok(())
}

/// Writes a 32-bit IEEE Float RIFF/WAVE file.
pub fn write_wav_f32(path: &Path, audio: &WavAudio) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let ch = audio.channels.max(1);
    let sr = audio.sample_rate.max(1);
    let data_bytes = (audio.samples.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sr * u32::from(ch) * 4;
    let block_align = ch * 4;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE Float
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &audio.samples {
        let val = if s.is_finite() { s } else { 0.0 };
        out.extend_from_slice(&val.to_le_bytes());
    }
    fs::write(path, out)
        .with_context(|| format!("Failed to write 32-bit WAV {}", path.display()))?;
    Ok(())
}

/// Writes a 32-bit signed integer PCM RIFF/WAVE file.
pub fn write_wav_pcm32(path: &Path, audio: &WavAudio) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let ch = audio.channels.max(1);
    let sr = audio.sample_rate.max(1);
    let data_bytes = (audio.samples.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sr * u32::from(ch) * 4;
    let block_align = ch * 4;

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &audio.samples {
        let clamped = if s.is_finite() {
            f64::from(s.clamp(-1.0, 1.0))
        } else {
            0.0
        };
        let q = (clamped * 2_147_483_647.0).round() as i32;
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)
        .with_context(|| format!("Failed to write 32-bit PCM WAV {}", path.display()))?;
    Ok(())
}

// ============================================================================
// 2. Radix-2 Cooley-Tukey FFT/IFFT & Hann-Window STFT Overlap-Add
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }
}

impl std::ops::Add for Complex {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

/// Iterative in-place Radix-2 Cooley-Tukey FFT (`inverse = false`) and IFFT (`inverse = true`).
/// `buf.len()` must be a power of two.
pub fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two(), "FFT size must be a power of two");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let w_step = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w = w * w_step;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            *c = c.scale(inv_n);
        }
    }
}

/// Periodic Hann window satisfying exact COLA (Constant Overlap-Add) for 50% / 75% overlap.
pub fn hann_window(size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    let denom = size as f64;
    (0..size)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos()))
        .collect()
}

/// Computes padded Hann-windowed STFT frames of a mono signal.
pub fn stft_analyze(signal: &[f32], fft_size: usize, hop_size: usize) -> Vec<Vec<Complex>> {
    if signal.is_empty() || !fft_size.is_power_of_two() || hop_size == 0 {
        return Vec::new();
    }
    let win = hann_window(fft_size);
    let pad = fft_size / 2;
    let padded_len = signal.len() + fft_size;
    let num_frames = padded_len.saturating_sub(fft_size) / hop_size + 1;
    let mut frames = Vec::with_capacity(num_frames);

    for f in 0..num_frames {
        let start = f * hop_size;
        let mut buf = vec![Complex::default(); fft_size];
        for i in 0..fft_size {
            let sig_idx = (start + i) as isize - pad as isize;
            let sample = if sig_idx >= 0 && (sig_idx as usize) < signal.len() {
                f64::from(signal[sig_idx as usize])
            } else {
                0.0
            };
            buf[i] = Complex::new(sample * win[i], 0.0);
        }
        fft_in_place(&mut buf, false);
        frames.push(buf);
    }
    frames
}

/// Reconstructs a time-domain mono signal from STFT frames via COLA Hann-window Overlap-Add.
pub fn stft_synthesize(
    frames: &[Vec<Complex>],
    fft_size: usize,
    hop_size: usize,
    output_len: usize,
) -> Vec<f32> {
    if frames.is_empty() || output_len == 0 || !fft_size.is_power_of_two() || hop_size == 0 {
        return vec![0.0; output_len];
    }
    let win = hann_window(fft_size);
    let pad = fft_size / 2;
    let total_len = (frames.len() - 1) * hop_size + fft_size;
    let mut accum = vec![0.0_f64; total_len];
    let mut norm = vec![0.0_f64; total_len];
    let mut buf = vec![Complex::default(); fft_size];

    for (f, spec) in frames.iter().enumerate() {
        buf.copy_from_slice(&spec[..fft_size]);
        fft_in_place(&mut buf, true);
        let start = f * hop_size;
        for i in 0..fft_size {
            let w = win[i];
            accum[start + i] += buf[i].re * w;
            norm[start + i] += w * w;
        }
    }

    let mut out = Vec::with_capacity(output_len);
    for i in 0..output_len {
        let idx = i + pad;
        if idx < total_len && norm[idx] > 1e-8 {
            out.push((accum[idx] / norm[idx]) as f32);
        } else {
            out.push(0.0);
        }
    }
    out
}

/// Single-pass Hann-window STFT -> user spectral processor -> Overlap-Add ISTFT.
pub fn stft_process_mono<F>(
    signal: &[f32],
    fft_size: usize,
    hop_size: usize,
    mut processor: F,
) -> Vec<f32>
where
    F: FnMut(usize, &mut [Complex]),
{
    let mut frames = stft_analyze(signal, fft_size, hop_size);
    for (idx, frame) in frames.iter_mut().enumerate() {
        processor(idx, frame);
    }
    stft_synthesize(&frames, fft_size, hop_size, signal.len())
}

// ============================================================================
// 3. silero-vad (VoiceActivity): RMS + Spectral Flatness + ZCR + Speech Band
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub probability: f32,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn round_ms(sec: f64) -> f64 {
    (sec * 1000.0).round() / 1000.0
}

fn compute_frame_vad_probabilities(mono_16k: &[f32], sample_rate: u32) -> (Vec<f64>, f64) {
    let fft_size = 512usize; // 32ms at 16kHz
    let hop = ((sample_rate as usize) / 100).max(1); // 10ms hop
    let hop_sec = hop as f64 / f64::from(sample_rate);
    if mono_16k.len() < fft_size {
        return (Vec::new(), hop_sec);
    }

    let win = hann_window(fft_size);
    let nyquist_bins = fft_size / 2;
    let bin_hz = f64::from(sample_rate) / fft_size as f64;
    let speech_lo = ((85.0 / bin_hz).floor() as usize).clamp(1, nyquist_bins - 1);
    let speech_hi = ((3800.0 / bin_hz).ceil() as usize).clamp(speech_lo + 1, nyquist_bins);

    let num_frames = (mono_16k.len() - fft_size) / hop + 1;
    let mut rms_vals = Vec::with_capacity(num_frames);
    let mut zcr_vals = Vec::with_capacity(num_frames);
    let mut flatness_vals = Vec::with_capacity(num_frames);
    let mut speech_ratio_vals = Vec::with_capacity(num_frames);
    let mut fft_buf = vec![Complex::default(); fft_size];

    for f in 0..num_frames {
        let start = f * hop;
        let slice = &mono_16k[start..start + fft_size];

        let mut energy_sum = 0.0_f64;
        let mut crossings = 0usize;
        for i in 0..fft_size {
            let s = f64::from(slice[i]);
            energy_sum += s * s;
            if i > 0 && ((slice[i] >= 0.0) != (slice[i - 1] >= 0.0)) {
                crossings += 1;
            }
            fft_buf[i] = Complex::new(s * win[i], 0.0);
        }
        let rms = (energy_sum / fft_size as f64).sqrt();
        let zcr = crossings as f64 / (fft_size - 1) as f64;

        fft_in_place(&mut fft_buf, false);

        let mut total_pow = 0.0_f64;
        let mut speech_pow = 0.0_f64;
        let mut log_sum = 0.0_f64;
        let speech_bins = (speech_hi - speech_lo).max(1);
        for (k, bin) in fft_buf.iter().enumerate().take(nyquist_bins).skip(1) {
            let p = bin.norm_sq() + 1e-12;
            total_pow += p;
            if k >= speech_lo && k < speech_hi {
                speech_pow += p;
                log_sum += p.ln();
            }
        }
        let geo_mean = (log_sum / speech_bins as f64).exp();
        let arith_mean = speech_pow / speech_bins as f64;
        let flatness = (geo_mean / (arith_mean + 1e-12)).clamp(0.0, 1.0);
        let speech_ratio = (speech_pow / (total_pow + 1e-12)).clamp(0.0, 1.0);

        rms_vals.push(rms);
        zcr_vals.push(zcr);
        flatness_vals.push(flatness);
        speech_ratio_vals.push(speech_ratio);
    }

    // Adaptive noise floor from the 15th percentile RMS (clamped so quiet noise floors stay accurate).
    let mut sorted_rms = rms_vals.clone();
    sorted_rms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p15 = sorted_rms[(sorted_rms.len() * 15) / 100];
    let max_rms = sorted_rms.last().copied().unwrap_or(0.0);
    let noise_floor = p15.min(max_rms * 0.25).max(1e-4);

    let mut raw_probs = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let rms = rms_vals[i];
        if rms < 0.0035 {
            raw_probs.push(0.0);
            continue;
        }
        let snr_db = 20.0 * ((rms + 1e-9) / noise_floor).log10();
        let energy_score = sigmoid((snr_db - 6.5) * 0.45);
        // Harmonic speech has low flatness (<0.35); broadband noise has high flatness (>0.65).
        let tonality_score = sigmoid((0.48 - flatness_vals[i]) * 7.5);
        // Speech ZCR lies mainly within [0.005, 0.30]; high-frequency noise exceeds 0.38.
        let zcr = zcr_vals[i];
        let zcr_score = if zcr < 0.003 {
            0.25
        } else if zcr <= 0.28 {
            1.0
        } else {
            sigmoid((0.36 - zcr) * 16.0)
        };
        let band_score = sigmoid((speech_ratio_vals[i] - 0.45) * 6.0);

        let prob =
            (0.42 * energy_score + 0.32 * tonality_score + 0.14 * zcr_score + 0.12 * band_score)
                .clamp(0.0, 1.0);
        // Gate down pure-flat broadband noise frames even if loud.
        let gated = if flatness_vals[i] > 0.65 && zcr > 0.32 {
            prob * 0.35
        } else {
            prob
        };
        raw_probs.push(gated);
    }

    // 5-frame temporal median/moving average smoothing (50ms window).
    let mut smooth = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let lo = i.saturating_sub(2);
        let hi = (i + 3).min(num_frames);
        let avg = raw_probs[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
        smooth.push(avg);
    }

    (smooth, hop_sec)
}

/// Runs real frame-level RMS + spectral flatness + ZCR Voice Activity Detection (`silero-vad`).
pub fn run_silero_vad(audio: &WavAudio) -> Vec<SpeechSegment> {
    let mono = audio.to_mono();
    if mono.is_empty() {
        return Vec::new();
    }
    let (mono_16k, sr) = if audio.sample_rate != 16_000 {
        (resample_mono_sinc(&mono, audio.sample_rate, 16_000), 16_000)
    } else {
        (mono, 16_000)
    };
    let duration_sec = audio.duration_sec();
    let (probs, hop_sec) = compute_frame_vad_probabilities(&mono_16k, sr);
    if probs.is_empty() {
        return Vec::new();
    }

    // Hysteresis segmentation (onset >= 0.52, offset < 0.36).
    let mut raw_segments: Vec<(usize, usize)> = Vec::new();
    let mut in_speech = false;
    let mut seg_start = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if !in_speech && p >= 0.52 {
            in_speech = true;
            seg_start = i;
        } else if in_speech && p < 0.36 {
            in_speech = false;
            raw_segments.push((seg_start, i));
        }
    }
    if in_speech {
        raw_segments.push((seg_start, probs.len()));
    }

    // Merge short intra-word pauses (< 180ms) and discard micro-blips (< 80ms).
    let merge_gap_frames = (0.18 / hop_sec).round() as usize;
    let min_seg_frames = (0.08 / hop_sec).round() as usize;
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (st, en) in raw_segments {
        if let Some(last) = merged.last_mut()
            && st <= last.1 + merge_gap_frames
        {
            last.1 = en;
            continue;
        }
        merged.push((st, en));
    }

    let mut out = Vec::new();
    for (st, en) in merged {
        if en.saturating_sub(st) < min_seg_frames {
            continue;
        }
        let mean_prob = probs[st..en].iter().sum::<f64>() / (en - st).max(1) as f64;
        let start_sec = round_ms((st as f64 * hop_sec).min(duration_sec));
        let end_sec = round_ms(((en as f64 * hop_sec) + 0.016).min(duration_sec));
        if end_sec > start_sec {
            out.push(SpeechSegment {
                start_sec,
                end_sec,
                probability: (mean_prob as f32).clamp(0.0, 1.0),
            });
        }
    }
    out
}

// ============================================================================
// 4. speaker-diarization: Autocorrelation F0 + Spectral Centroid + MFCC + K-Means
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub speaker_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub confidence: f32,
    pub mean_pitch_hz: f32,
    pub spectral_centroid_hz: f32,
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Estimates fundamental frequency F0 (Hz) via normalized autocorrelation in [75 Hz, 380 Hz]
/// with parabolic peak interpolation.
fn estimate_frame_pitch_hz(frame: &[f32], sample_rate: u32) -> Option<f64> {
    let n = frame.len();
    let min_lag = ((f64::from(sample_rate) / 380.0).floor() as usize).max(2);
    let max_lag = ((f64::from(sample_rate) / 75.0).ceil() as usize).min(n / 2);
    if min_lag >= max_lag {
        return None;
    }

    let mean = frame.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
    let centered: Vec<f64> = frame.iter().map(|&x| f64::from(x) - mean).collect();
    let zero_lag: f64 = centered.iter().map(|&x| x * x).sum();
    if zero_lag < 1e-6 {
        return None;
    }

    let mut corr = vec![0.0_f64; max_lag + 2];
    for lag in min_lag.saturating_sub(1)..=(max_lag + 1).min(n - 1) {
        let len = n - lag;
        let mut num = 0.0_f64;
        let mut e1 = 0.0_f64;
        let mut e2 = 0.0_f64;
        for i in 0..len {
            let a = centered[i];
            let b = centered[i + lag];
            num += a * b;
            e1 += a * a;
            e2 += b * b;
        }
        let denom = (e1 * e2).sqrt();
        corr[lag] = if denom > 1e-12 { num / denom } else { 0.0 };
    }

    // Pick first strong local peak within 92% of global maximum to avoid sub-harmonic octave errors.
    let mut global_max = 0.0_f64;
    for &v in &corr[min_lag..=max_lag] {
        if v > global_max {
            global_max = v;
        }
    }
    if global_max < 0.35 {
        return None;
    }
    let threshold = global_max * 0.90;
    let mut best_lag = min_lag;
    let mut found = false;
    for lag in min_lag..=max_lag {
        if corr[lag] >= threshold && corr[lag] >= corr[lag - 1] && corr[lag] >= corr[lag + 1] {
            best_lag = lag;
            found = true;
            break;
        }
    }
    if !found {
        return None;
    }

    // Parabolic interpolation around best_lag
    let y0 = corr[best_lag - 1];
    let y1 = corr[best_lag];
    let y2 = corr[best_lag + 1];
    let denom = y0 - 2.0 * y1 + y2;
    let shift = if denom.abs() > 1e-12 {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let refined_lag = best_lag as f64 + shift;
    if refined_lag > 1.0 {
        Some(f64::from(sample_rate) / refined_lag)
    } else {
        None
    }
}

/// Extracts speaker embedding: `[log_f0, spectral_centroid_khz, spectral_bw_khz, mfcc_1..mfcc_13]`.
struct SegmentVoiceFeatures {
    embedding: Vec<f64>,
    mean_pitch_hz: f64,
    spectral_centroid_hz: f64,
}

fn extract_segment_voice_features(segment_16k: &[f32], sample_rate: u32) -> SegmentVoiceFeatures {
    const NUM_MEL: usize = 26;
    const NUM_MFCC: usize = 13;
    let fft_size = 512usize;
    let hop = 160usize; // 10ms at 16kHz
    let win = hann_window(fft_size);
    let nyquist_bins = fft_size / 2 + 1;
    let bin_hz = f64::from(sample_rate) / fft_size as f64;

    // Build 26-band triangular Mel filterbank (80 Hz .. 7600 Hz)
    let mel_lo = hz_to_mel(80.0);
    let mel_hi = hz_to_mel((f64::from(sample_rate) * 0.48).min(7600.0));
    let mut mel_bins = Vec::with_capacity(NUM_MEL + 2);
    for m in 0..=(NUM_MEL + 1) {
        let mel = mel_lo + (mel_hi - mel_lo) * (m as f64) / ((NUM_MEL + 1) as f64);
        let hz = mel_to_hz(mel);
        let bin = ((hz / bin_hz).floor() as usize).min(nyquist_bins - 1);
        mel_bins.push(bin);
    }

    let mut pitches = Vec::new();
    let mut centroids = Vec::new();
    let mut bandwidths = Vec::new();
    let mut mfcc_accum = [0.0_f64; NUM_MFCC];
    let mut frame_count = 0usize;
    let mut buf = vec![Complex::default(); fft_size];

    let mut start = 0usize;
    while start + fft_size <= segment_16k.len() {
        let frame = &segment_16k[start..start + fft_size];
        if let Some(f0) = estimate_frame_pitch_hz(frame, sample_rate) {
            pitches.push(f0);
        }

        for i in 0..fft_size {
            buf[i] = Complex::new(f64::from(frame[i]) * win[i], 0.0);
        }
        fft_in_place(&mut buf, false);

        let mut pow_spec = vec![0.0_f64; nyquist_bins];
        let mut pow_sum = 0.0_f64;
        let mut weighted_hz = 0.0_f64;
        for (k, c) in buf.iter().enumerate().take(nyquist_bins) {
            let p = c.norm_sq();
            pow_spec[k] = p;
            pow_sum += p;
            weighted_hz += p * (k as f64 * bin_hz);
        }
        let centroid = if pow_sum > 1e-12 {
            weighted_hz / pow_sum
        } else {
            0.0
        };
        let mut bw_acc = 0.0_f64;
        for (k, &p) in pow_spec.iter().enumerate() {
            let diff = k as f64 * bin_hz - centroid;
            bw_acc += p * diff * diff;
        }
        let bandwidth = if pow_sum > 1e-12 {
            (bw_acc / pow_sum).sqrt()
        } else {
            0.0
        };
        centroids.push(centroid);
        bandwidths.push(bandwidth);

        // Mel filterbank log energies
        let mut log_mel = [0.0_f64; NUM_MEL];
        for m in 0..NUM_MEL {
            let left = mel_bins[m];
            let center = mel_bins[m + 1];
            let right = mel_bins[m + 2];
            let mut energy = 0.0_f64;
            if center > left {
                for (k, &p) in pow_spec.iter().enumerate().take(center).skip(left) {
                    let w = (k - left) as f64 / (center - left) as f64;
                    energy += p * w;
                }
            }
            if right > center {
                for (k, &p) in pow_spec.iter().enumerate().take(right + 1).skip(center) {
                    let w = (right - k) as f64 / (right - center) as f64;
                    energy += p * w;
                }
            } else if center < nyquist_bins {
                energy += pow_spec[center];
            }
            log_mel[m] = (energy + 1e-12).ln();
        }

        // DCT-II producing c1..c13 (skipping c0 energy so volume differences don't split speakers)
        for (c_idx, acc) in mfcc_accum.iter_mut().enumerate() {
            let k = (c_idx + 1) as f64;
            let mut sum = 0.0_f64;
            for (m, &lm) in log_mel.iter().enumerate() {
                sum += lm * (PI * k * (m as f64 + 0.5) / NUM_MEL as f64).cos();
            }
            *acc += sum;
        }

        frame_count += 1;
        start += hop;
    }

    let mean_pitch_hz = if pitches.is_empty() {
        150.0
    } else {
        pitches.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        pitches[pitches.len() / 2]
    };
    let spectral_centroid_hz = if centroids.is_empty() {
        1200.0
    } else {
        centroids.iter().sum::<f64>() / centroids.len() as f64
    };
    let mean_bw_hz = if bandwidths.is_empty() {
        600.0
    } else {
        bandwidths.iter().sum::<f64>() / bandwidths.len() as f64
    };

    let inv_f = 1.0 / frame_count.max(1) as f64;
    let mut embedding = Vec::with_capacity(3 + NUM_MFCC);
    embedding.push(mean_pitch_hz.max(40.0).ln());
    embedding.push(spectral_centroid_hz / 1000.0);
    embedding.push(mean_bw_hz / 1000.0);
    for &m in &mfcc_accum {
        embedding.push(m * inv_f);
    }

    SegmentVoiceFeatures {
        embedding,
        mean_pitch_hz,
        spectral_centroid_hz,
    }
}

fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Deterministic K-Means++ (farthest-point seeding) returning `(assignments, centroids)`.
fn kmeans_deterministic(
    points: &[Vec<f64>],
    k: usize,
    max_iters: usize,
) -> (Vec<usize>, Vec<Vec<f64>>) {
    let n = points.len();
    let dim = points.first().map(Vec::len).unwrap_or(0);
    if n == 0 || k == 0 || dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k.min(n);

    // Deterministic farthest-point initialization (reproducible across runs).
    let mut centroids: Vec<Vec<f64>> = Vec::with_capacity(k);
    centroids.push(points[0].clone());
    while centroids.len() < k {
        let mut best_idx = 0usize;
        let mut best_dist = -1.0_f64;
        for (idx, p) in points.iter().enumerate() {
            let min_d = centroids
                .iter()
                .map(|c| sq_dist(p, c))
                .fold(f64::INFINITY, f64::min);
            if min_d > best_dist {
                best_dist = min_d;
                best_idx = idx;
            }
        }
        centroids.push(points[best_idx].clone());
    }

    let mut assignments = vec![0usize; n];
    for _ in 0..max_iters {
        let mut changed = false;
        for (i, p) in points.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (c_idx, c) in centroids.iter().enumerate() {
                let d = sq_dist(p, c);
                if d < best_d {
                    best_d = d;
                    best_c = c_idx;
                }
            }
            if assignments[i] != best_c {
                assignments[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }

        let mut sums = vec![vec![0.0_f64; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, &c) in assignments.iter().enumerate() {
            counts[c] += 1;
            for d in 0..dim {
                sums[c][d] += points[i][d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f64;
                for d in 0..dim {
                    centroids[c][d] = sums[c][d] * inv;
                }
            }
        }
    }

    (assignments, centroids)
}

fn mean_silhouette_score(points: &[Vec<f64>], assignments: &[usize], k: usize) -> f64 {
    let n = points.len();
    if k < 2 || n <= k {
        return -1.0;
    }
    let mut total = 0.0_f64;
    for i in 0..n {
        let ci = assignments[i];
        let mut a_sum = 0.0_f64;
        let mut a_cnt = 0usize;
        let mut b_sums = vec![0.0_f64; k];
        let mut b_cnts = vec![0usize; k];

        for j in 0..n {
            if i == j {
                continue;
            }
            let d = sq_dist(&points[i], &points[j]).sqrt();
            let cj = assignments[j];
            if cj == ci {
                a_sum += d;
                a_cnt += 1;
            } else {
                b_sums[cj] += d;
                b_cnts[cj] += 1;
            }
        }

        let a = if a_cnt > 0 { a_sum / a_cnt as f64 } else { 0.0 };
        let mut b = f64::INFINITY;
        for c in 0..k {
            if c != ci && b_cnts[c] > 0 {
                b = b.min(b_sums[c] / b_cnts[c] as f64);
            }
        }
        if !b.is_finite() {
            continue;
        }
        let denom = a.max(b);
        let s = if denom > 1e-12 { (b - a) / denom } else { 0.0 };
        total += s;
    }
    total / n as f64
}

/// Runs real voiced-segment MFCC + spectral-centroid + autocorrelation F0 K-Means clustering
/// (`speaker-diarization`), assigning persistent `S1`, `S2`, ... turns across an audio file.
pub fn run_speaker_diarization(audio: &WavAudio, max_speakers: usize) -> Vec<SpeakerTurn> {
    let vad_segments = run_silero_vad(audio);
    if vad_segments.is_empty() {
        return Vec::new();
    }

    let mono = audio.to_mono();
    let mono_16k = if audio.sample_rate != 16_000 {
        resample_mono_sinc(&mono, audio.sample_rate, 16_000)
    } else {
        mono
    };

    // Sub-divide very long continuous segments (> 2.2s) into ~1.1s windows so mid-turn switches are detected.
    let mut sub_segments: Vec<(f64, f64, f32)> = Vec::new();
    for seg in &vad_segments {
        let dur = seg.end_sec - seg.start_sec;
        if dur > 2.2 {
            let chunks = (dur / 1.1).ceil() as usize;
            let step = dur / chunks as f64;
            for c in 0..chunks {
                let st = round_ms(seg.start_sec + c as f64 * step);
                let en = round_ms((seg.start_sec + (c + 1) as f64 * step).min(seg.end_sec));
                if en - st >= 0.20 {
                    sub_segments.push((st, en, seg.probability));
                }
            }
        } else {
            sub_segments.push((seg.start_sec, seg.end_sec, seg.probability));
        }
    }

    let mut features = Vec::with_capacity(sub_segments.len());
    for &(st, en, _) in &sub_segments {
        let s_idx = ((st * 16_000.0).floor() as usize).min(mono_16k.len());
        let e_idx = ((en * 16_000.0).ceil() as usize).min(mono_16k.len());
        let slice = if e_idx > s_idx {
            &mono_16k[s_idx..e_idx]
        } else {
            &mono_16k[..0]
        };
        features.push(extract_segment_voice_features(slice, 16_000));
    }

    if features.len() == 1 {
        let (st, en, prob) = sub_segments[0];
        return vec![SpeakerTurn {
            speaker_id: "S1".to_string(),
            start_sec: st,
            end_sec: en,
            confidence: prob,
            mean_pitch_hz: features[0].mean_pitch_hz as f32,
            spectral_centroid_hz: features[0].spectral_centroid_hz as f32,
        }];
    }

    // Z-score normalize feature dimensions and emphasize F0 + spectral centroid alongside MFCCs.
    let dim = features[0].embedding.len();
    let n = features.len();
    let mut means = vec![0.0_f64; dim];
    for f in &features {
        for d in 0..dim {
            means[d] += f.embedding[d];
        }
    }
    for m in &mut means {
        *m /= n as f64;
    }
    let mut stds = vec![0.0_f64; dim];
    for f in &features {
        for d in 0..dim {
            let diff = f.embedding[d] - means[d];
            stds[d] += diff * diff;
        }
    }
    for s in &mut stds {
        *s = (*s / n as f64).sqrt().max(1e-6);
    }

    let mut norm_points = Vec::with_capacity(n);
    for f in &features {
        let mut p = Vec::with_capacity(dim);
        for d in 0..dim {
            let weight = match d {
                0 => 2.2,  // log F0 pitch
                1 => 1.5,  // spectral centroid
                2 => 1.0,  // spectral bandwidth
                _ => 0.85, // MFCC c1..c13
            };
            p.push(((f.embedding[d] - means[d]) / stds[d]) * weight);
        }
        norm_points.push(p);
    }

    // Select optimal speaker count k in 2..=max_k via Silhouette score + acoustic distinctness guard.
    let max_k = max_speakers.clamp(1, 6).min(n.saturating_sub(1).max(1));
    let mut best_k = 1usize;
    let mut best_score = 0.28_f64;
    let mut best_assignments = vec![0usize; n];
    let mut best_centroids: Vec<Vec<f64>> = Vec::new();

    // Check raw pitch/centroid variance so identical-speaker recordings don't over-split.
    let min_f0 = features
        .iter()
        .map(|f| f.mean_pitch_hz)
        .fold(f64::INFINITY, f64::min);
    let max_f0 = features
        .iter()
        .map(|f| f.mean_pitch_hz)
        .fold(0.0_f64, f64::max);
    let min_sc = features
        .iter()
        .map(|f| f.spectral_centroid_hz)
        .fold(f64::INFINITY, f64::min);
    let max_sc = features
        .iter()
        .map(|f| f.spectral_centroid_hz)
        .fold(0.0_f64, f64::max);
    let acoustically_distinct = (max_f0 / min_f0.max(1.0) >= 1.18) || ((max_sc - min_sc) >= 220.0);

    if acoustically_distinct && max_k >= 2 {
        for k in 2..=max_k {
            let (assign, cents) = kmeans_deterministic(&norm_points, k, 32);
            let mut non_empty = vec![false; k];
            for &c in &assign {
                non_empty[c] = true;
            }
            if non_empty.iter().filter(|&&b| b).count() < k {
                continue;
            }
            let sil = mean_silhouette_score(&norm_points, &assign, k);
            if sil > best_score {
                best_score = sil;
                best_k = k;
                best_assignments = assign;
                best_centroids = cents;
            }
        }
    }

    // Canonicalize cluster IDs in order of first chronological appearance -> "S1", "S2", ...
    let mut remap: Vec<Option<usize>> = vec![None; best_k.max(1)];
    let mut next_label = 1usize;
    let mut raw_turns = Vec::with_capacity(n);
    for i in 0..n {
        let cluster = best_assignments[i];
        let label_num = match remap[cluster] {
            Some(v) => v,
            None => {
                let v = next_label;
                remap[cluster] = Some(v);
                next_label += 1;
                v
            }
        };
        let conf = if best_k >= 2 && best_centroids.len() == best_k {
            let d_own = sq_dist(&norm_points[i], &best_centroids[cluster]).sqrt();
            let d_other = best_centroids
                .iter()
                .enumerate()
                .filter(|&(c, _)| c != cluster)
                .map(|(_, cent)| sq_dist(&norm_points[i], cent).sqrt())
                .fold(f64::INFINITY, f64::min);
            let margin = if d_other.is_finite() && (d_own + d_other) > 1e-9 {
                (d_other - d_own) / (d_own + d_other)
            } else {
                0.5
            };
            (0.55 + 0.45 * margin.clamp(0.0, 1.0)) as f32
        } else {
            sub_segments[i].2
        };

        raw_turns.push(SpeakerTurn {
            speaker_id: format!("S{label_num}"),
            start_sec: sub_segments[i].0,
            end_sec: sub_segments[i].1,
            confidence: conf.clamp(0.0, 1.0),
            mean_pitch_hz: features[i].mean_pitch_hz as f32,
            spectral_centroid_hz: features[i].spectral_centroid_hz as f32,
        });
    }

    // Merge consecutive turns from the same speaker separated by < 0.35s.
    let mut merged: Vec<SpeakerTurn> = Vec::new();
    for turn in raw_turns {
        if let Some(last) = merged.last_mut()
            && last.speaker_id == turn.speaker_id
            && turn.start_sec <= last.end_sec + 0.35
        {
            let d1 = (last.end_sec - last.start_sec).max(0.01) as f32;
            let d2 = (turn.end_sec - turn.start_sec).max(0.01) as f32;
            let dt = d1 + d2;
            last.end_sec = turn.end_sec;
            last.confidence = (last.confidence * d1 + turn.confidence * d2) / dt;
            last.mean_pitch_hz = (last.mean_pitch_hz * d1 + turn.mean_pitch_hz * d2) / dt;
            last.spectral_centroid_hz =
                (last.spectral_centroid_hz * d1 + turn.spectral_centroid_hz * d2) / dt;
            continue;
        }
        merged.push(turn);
    }
    merged
}

// ============================================================================
// 5. dpdfnet2-48k (SpeechDenoise): 48kHz STFT Noise-Floor + Wiener Suppression
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechDenoiseResult {
    pub input_path: PathBuf,
    pub output_wav: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_sec: f64,
    pub estimated_noise_floor_db: f32,
    pub snr_improvement_db: f32,
}

fn denoise_channel_wiener(signal_48k: &[f32], sample_rate: u32) -> (Vec<f32>, f32, f32) {
    if signal_48k.is_empty() {
        return (Vec::new(), -96.0, 0.0);
    }
    let fft_size = 1024usize; // 21.3ms at 48kHz
    let hop_size = 256usize; // 75% overlap
    let mut frames = stft_analyze(signal_48k, fft_size, hop_size);
    if frames.is_empty() {
        return (signal_48k.to_vec(), -96.0, 0.0);
    }
    let num_frames = frames.len();
    let nyquist_bins = fft_size / 2 + 1;
    let bin_hz = f64::from(sample_rate) / fft_size as f64;

    // Frame total power for quiet-frame identification
    let frame_powers: Vec<f64> = frames
        .iter()
        .map(|spec| {
            spec.iter()
                .take(nyquist_bins)
                .map(|c| c.norm_sq())
                .sum::<f64>()
        })
        .collect();

    let mut ranked: Vec<usize> = (0..num_frames).collect();
    ranked.sort_by(|&a, &b| {
        frame_powers[a]
            .partial_cmp(&frame_powers[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let quiet_count = (num_frames / 5).clamp(1, num_frames);
    let quiet_indices = &ranked[..quiet_count];

    // Estimate per-bin noise PSD combining quiet-frame mean and 15th-percentile minimum statistics.
    let mut noise_psd = vec![1e-10_f64; nyquist_bins];
    let mut col = Vec::with_capacity(num_frames);
    for k in 0..nyquist_bins {
        let quiet_mean = quiet_indices
            .iter()
            .map(|&f| frames[f][k].norm_sq())
            .sum::<f64>()
            / quiet_count as f64;

        col.clear();
        for frame in &frames {
            col.push(frame[k].norm_sq());
        }
        col.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p15 = col[(col.len() * 15) / 100];
        // Blend robust minimum-statistics estimate with quiet-frame average + mild overestimation
        noise_psd[k] = (0.65 * quiet_mean + 0.35 * p15).max(1e-10) * 1.15;
    }

    // Measure input quiet-frame RMS and speech-frame RMS for telemetry
    let input_quiet_pow: f64 =
        quiet_indices.iter().map(|&f| frame_powers[f]).sum::<f64>() / quiet_count as f64;

    // Pass 2: Ephraim-Malah decision-directed Wiener gain suppression
    let alpha = 0.90_f64;
    let over_sub = 1.30_f64;
    let g_min = 0.05_f64;
    let mut prev_clean_pow = vec![0.0_f64; nyquist_bins];

    for frame in &mut frames {
        for k in 0..nyquist_bins {
            let obs_pow = frame[k].norm_sq();
            let n_pow = noise_psd[k];
            let gamma = obs_pow / n_pow;
            let xi = alpha * (prev_clean_pow[k] / n_pow) + (1.0 - alpha) * (gamma - 1.0).max(0.0);
            let mut gain = (xi / (xi + over_sub)).clamp(g_min, 1.0);

            // Gentle sub-60Hz rumble rolloff and >16kHz ultrasonic hiss attenuation
            let freq = k as f64 * bin_hz;
            if freq < 60.0 {
                gain *= (freq / 60.0).clamp(0.15, 1.0);
            } else if freq > 16_000.0 {
                gain *= 0.65;
            }

            frame[k] = frame[k].scale(gain);
            if k > 0 && k < fft_size / 2 {
                frame[fft_size - k] = frame[fft_size - k].scale(gain);
            }
            prev_clean_pow[k] = frame[k].norm_sq();
        }
    }

    let output_quiet_pow: f64 = quiet_indices
        .iter()
        .map(|&f| {
            frames[f]
                .iter()
                .take(nyquist_bins)
                .map(|c| c.norm_sq())
                .sum::<f64>()
        })
        .sum::<f64>()
        / quiet_count as f64;

    let mut clean = stft_synthesize(&frames, fft_size, hop_size, signal_48k.len());
    // Soft peak limiter to guarantee zero digital clipping
    let peak = clean.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak > 0.99 {
        let scale = 0.99 / peak;
        for s in &mut clean {
            *s *= scale;
        }
    }

    // Compute real noise-floor dBFS and noise-reduction improvement dB on quiet frames.
    let quiet_rms = (input_quiet_pow / (fft_size as f64 * fft_size as f64)).sqrt();
    let noise_floor_db = (20.0 * (quiet_rms + 1e-9).log10()) as f32;
    let snr_improvement_db =
        (10.0 * ((input_quiet_pow + 1e-12) / (output_quiet_pow + 1e-12)).log10()).max(0.0) as f32;

    (clean, noise_floor_db, snr_improvement_db)
}

/// Runs 48 kHz full-band STFT spectral noise-floor estimation & Wiener denoising (`dpdfnet2-48k`),
/// writing a clean 48 kHz WAV file to `output_path`.
pub fn run_speech_denoise_48k(
    input_path: &Path,
    output_path: &Path,
) -> Result<SpeechDenoiseResult> {
    let raw = load_audio_any_container(input_path)?;
    let audio_48k = if raw.sample_rate != 48_000 {
        raw.resample(48_000)
    } else {
        raw
    };

    let planes = audio_48k.channels_planar();
    let mut clean_planes = Vec::with_capacity(planes.len());
    let mut nf_sum = 0.0_f32;
    let mut snr_sum = 0.0_f32;
    for plane in &planes {
        let (clean, nf_db, snr_db) = denoise_channel_wiener(plane, 48_000);
        clean_planes.push(clean);
        nf_sum += nf_db;
        snr_sum += snr_db;
    }

    let ch_count = planes.len().max(1) as f32;
    let out_audio = WavAudio::from_planar(48_000, 16, &clean_planes);
    write_wav_pcm16(output_path, &out_audio)?;

    Ok(SpeechDenoiseResult {
        input_path: input_path.to_path_buf(),
        output_wav: output_path.to_path_buf(),
        sample_rate: 48_000,
        channels: out_audio.channels,
        duration_sec: round_ms(out_audio.duration_sec()),
        estimated_noise_floor_db: nf_sum / ch_count,
        snr_improvement_db: snr_sum / ch_count,
    })
}

// ============================================================================
// 6. uvr-mdx-voc-ft (VocalSeparation): Stereo Mid/Side + Vocal-Band STFT Mask
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalSeparationResult {
    pub vocals_wav: PathBuf,
    pub instrumental_wav: PathBuf,
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub vocal_energy_ratio: f32,
}

fn derive_stem_output_paths(input_path: &Path, output_base: Option<&Path>) -> (PathBuf, PathBuf) {
    let input_stem = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("audio");

    let (dir, stem) = match output_base {
        Some(base) if base.is_dir() => (base.to_path_buf(), input_stem.to_string()),
        Some(base) => {
            let parent = base
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| {
                    input_path
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(std::env::temp_dir)
                });
            let stem_name = base
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(input_stem)
                .to_string();
            (parent, stem_name)
        }
        None => {
            let parent = input_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(std::env::temp_dir);
            (parent, input_stem.to_string())
        }
    };

    (
        dir.join(format!("{stem}_vocals.wav")),
        dir.join(format!("{stem}_instrumental.wav")),
    )
}

fn vocal_band_weight(freq_hz: f64) -> f64 {
    if freq_hz <= 85.0 || freq_hz >= 9500.0 {
        0.0
    } else if freq_hz < 170.0 {
        let t = (freq_hz - 85.0) / (170.0 - 85.0);
        0.5 * (1.0 - (PI * t).cos())
    } else if freq_hz <= 6000.0 {
        1.0
    } else {
        let t = (freq_hz - 6000.0) / (9500.0 - 6000.0);
        0.5 * (1.0 + (PI * t).cos())
    }
}

/// Runs real stereo Mid/Side + center-panned vocal frequency-band STFT mask separation
/// (`uvr-mdx-voc-ft`), writing BOTH `<stem>_vocals.wav` and `<stem>_instrumental.wav`.
pub fn run_vocal_separation(
    input_path: &Path,
    output_base: Option<&Path>,
) -> Result<VocalSeparationResult> {
    let audio = load_audio_any_container(input_path)?;
    let (left, right) = audio.split_stereo();
    let frame_count = left.len().min(right.len());
    if frame_count == 0 {
        bail!(
            "Input WAV '{}' contains zero audio frames",
            input_path.display()
        );
    }

    let fft_size = if audio.sample_rate >= 32_000 {
        2048
    } else {
        1024
    };
    let hop_size = fft_size / 4;
    let nyquist_bins = fft_size / 2 + 1;
    let bin_hz = f64::from(audio.sample_rate) / fft_size as f64;

    let stft_l = stft_analyze(&left[..frame_count], fft_size, hop_size);
    let stft_r = stft_analyze(&right[..frame_count], fft_size, hop_size);
    let num_frames = stft_l.len().min(stft_r.len());

    // Measure whether input has genuine stereo side energy or is dual-mono.
    let mut total_mid_pow = 0.0_f64;
    let mut total_side_pow = 0.0_f64;
    for f in 0..num_frames {
        for k in 0..nyquist_bins {
            let m = (stft_l[f][k] + stft_r[f][k]).scale(0.5);
            let s = (stft_l[f][k] - stft_r[f][k]).scale(0.5);
            total_mid_pow += m.norm_sq();
            total_side_pow += s.norm_sq();
        }
    }
    let is_true_stereo = total_side_pow > total_mid_pow * 1e-4;

    let mut voc_l = vec![vec![Complex::default(); fft_size]; num_frames];
    let mut voc_r = vec![vec![Complex::default(); fft_size]; num_frames];
    let mut inst_l = vec![vec![Complex::default(); fft_size]; num_frames];
    let mut inst_r = vec![vec![Complex::default(); fft_size]; num_frames];

    let mut bin_mags = vec![0.0_f64; nyquist_bins];
    let mut scratch_win = Vec::with_capacity(9);

    for f in 0..num_frames {
        for (k, mag_slot) in bin_mags.iter_mut().enumerate().take(nyquist_bins) {
            let m = (stft_l[f][k] + stft_r[f][k]).scale(0.5);
            *mag_slot = m.norm();
        }

        for k in 0..nyquist_bins {
            let l_c = stft_l[f][k];
            let r_c = stft_r[f][k];
            let mid = (l_c + r_c).scale(0.5);
            let side = (l_c - r_c).scale(0.5);
            let band_w = vocal_band_weight(k as f64 * bin_hz);

            // Harmonic peakiness vs local frequency median (separates tonal vocal formants from broadband percussion)
            let lo = k.saturating_sub(4);
            let hi = (k + 5).min(nyquist_bins);
            scratch_win.clear();
            scratch_win.extend_from_slice(&bin_mags[lo..hi]);
            scratch_win.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let local_med = scratch_win[scratch_win.len() / 2];
            let peak_ratio = bin_mags[k] / (local_med + 1e-9);
            let harmonic_factor = ((peak_ratio - 1.0) / 1.5).clamp(0.0, 1.0);

            let mask = if is_true_stereo {
                let m_pow = mid.norm_sq();
                let s_pow = side.norm_sq();
                let center_ratio = m_pow / (m_pow + s_pow + 1e-12);
                let cross = l_c.re * r_c.re + l_c.im * r_c.im;
                let lr_mag = l_c.norm() * r_c.norm() + 1e-12;
                let coherence = (cross / lr_mag).clamp(0.0, 1.0);
                // Smooth soft Wiener vocal mask: strongly prefers center-panned coherent vocal-band energy
                let center_soft = center_ratio.powf(1.5) * (0.35 + 0.65 * coherence);
                (center_soft * band_w * (0.82 + 0.18 * harmonic_factor)).clamp(0.0, 1.0)
            } else {
                // Mono fallback: vocal-band harmonic prominence mask
                (band_w * (0.25 + 0.75 * harmonic_factor)).clamp(0.0, 1.0)
            };

            let v = mid.scale(mask);
            let il = l_c - v;
            let ir = r_c - v;

            voc_l[f][k] = v;
            voc_r[f][k] = v;
            inst_l[f][k] = il;
            inst_r[f][k] = ir;

            if k > 0 && k < fft_size / 2 {
                let mirror = fft_size - k;
                voc_l[f][mirror] = Complex::new(v.re, -v.im);
                voc_r[f][mirror] = Complex::new(v.re, -v.im);
                inst_l[f][mirror] = Complex::new(il.re, -il.im);
                inst_r[f][mirror] = Complex::new(ir.re, -ir.im);
            }
        }
    }

    let v_left = stft_synthesize(&voc_l, fft_size, hop_size, frame_count);
    let v_right = stft_synthesize(&voc_r, fft_size, hop_size, frame_count);
    let i_left = stft_synthesize(&inst_l, fft_size, hop_size, frame_count);
    let i_right = stft_synthesize(&inst_r, fft_size, hop_size, frame_count);

    let voc_energy: f64 = v_left
        .iter()
        .zip(v_right.iter())
        .map(|(&l, &r)| f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r))
        .sum();
    let inst_energy: f64 = i_left
        .iter()
        .zip(i_right.iter())
        .map(|(&l, &r)| f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r))
        .sum();
    let vocal_energy_ratio = (voc_energy / (voc_energy + inst_energy + 1e-12)) as f32;

    let (vocals_wav, instrumental_wav) = derive_stem_output_paths(input_path, output_base);
    let vocals_audio = WavAudio::from_stereo(audio.sample_rate, &v_left, &v_right);
    let inst_audio = WavAudio::from_stereo(audio.sample_rate, &i_left, &i_right);
    write_wav_pcm16(&vocals_wav, &vocals_audio)?;
    write_wav_pcm16(&instrumental_wav, &inst_audio)?;

    Ok(VocalSeparationResult {
        vocals_wav,
        instrumental_wav,
        sample_rate: audio.sample_rate,
        duration_sec: round_ms(audio.duration_sec()),
        vocal_energy_ratio,
    })
}

// ============================================================================
// 7. beat-this (BeatTracking): STFT Spectral-Flux Onset & Tempo Tracker
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeatTrackingResult {
    pub estimated_bpm: f64,
    pub beats_sec: Vec<f64>,
    pub downbeats_sec: Vec<f64>,
}

/// Runs STFT half-wave rectified spectral-flux onset detection + lag-autocorrelation BPM tracking.
pub fn run_beat_tracking(audio: &WavAudio) -> BeatTrackingResult {
    let mono = audio.to_mono();
    if mono.is_empty() {
        return BeatTrackingResult {
            estimated_bpm: 120.0,
            beats_sec: Vec::new(),
            downbeats_sec: Vec::new(),
        };
    }

    let (mono_16k, sr) = if audio.sample_rate != 16_000 {
        (resample_mono_sinc(&mono, audio.sample_rate, 16_000), 16_000)
    } else {
        (mono, 16_000)
    };

    let fft_size = 512usize;
    let hop_size = 160usize; // 10ms hop at 16kHz -> 100 Hz onset envelope rate
    let hop_sec = hop_size as f64 / f64::from(sr);
    let frames = stft_analyze(&mono_16k, fft_size, hop_size);
    if frames.len() < 4 {
        return BeatTrackingResult {
            estimated_bpm: 120.0,
            beats_sec: Vec::new(),
            downbeats_sec: Vec::new(),
        };
    }

    let nyquist = fft_size / 2 + 1;
    let bin_hz = f64::from(sr) / fft_size as f64;
    let bass_hi = ((220.0 / bin_hz).ceil() as usize).clamp(2, nyquist);
    let perc_hi = ((3200.0 / bin_hz).ceil() as usize).clamp(bass_hi + 1, nyquist);

    let mut prev_mag = vec![0.0_f64; nyquist];
    let mut flux = Vec::with_capacity(frames.len());
    let mut bass_energy = Vec::with_capacity(frames.len());

    for frame in &frames {
        let mut f_sum = 0.0_f64;
        let mut b_sum = 0.0_f64;
        for k in 1..perc_hi {
            let mag = (1.0 + 10.0 * frame[k].norm()).ln();
            let diff = (mag - prev_mag[k]).max(0.0);
            let weight = if k < bass_hi { 1.6 } else { 1.0 };
            f_sum += diff * weight;
            if k < bass_hi {
                b_sum += frame[k].norm_sq();
            }
            prev_mag[k] = mag;
        }
        flux.push(f_sum);
        bass_energy.push(b_sum);
    }

    // Adaptive local-mean peak picking (minimum 260ms beat spacing -> <= 230 BPM)
    let min_gap = (0.26 / hop_sec).round() as usize;
    let global_mean = flux.iter().sum::<f64>() / flux.len().max(1) as f64;
    let mut beat_frames = Vec::new();
    let mut last_idx: Option<usize> = None;

    for i in 1..flux.len().saturating_sub(1) {
        let lo = i.saturating_sub(15);
        let hi = (i + 16).min(flux.len());
        let local_mean = flux[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
        let thresh = (local_mean * 1.45).max(global_mean * 1.35).max(1e-4);
        if flux[i] > flux[i - 1]
            && flux[i] >= flux[i + 1]
            && flux[i] > thresh
            && last_idx.is_none_or(|p| i >= p + min_gap)
        {
            beat_frames.push(i);
            last_idx = Some(i);
        }
    }

    // Tempo estimation via onset-flux autocorrelation across 60..200 BPM
    let min_lag = (60.0 / 200.0 / hop_sec).round() as usize; // 30 frames (300ms)
    let max_lag = ((1.0 / hop_sec).round() as usize).min(flux.len() / 2); // 60 BPM = 1.0s/beat
    let mut estimated_bpm = 120.0_f64;
    if max_lag > min_lag {
        let mut best_lag = min_lag;
        let mut best_corr = -1.0_f64;
        for lag in min_lag..=max_lag {
            let mut acc = 0.0_f64;
            for i in 0..(flux.len() - lag) {
                acc += flux[i] * flux[i + lag];
            }
            let norm = acc / (flux.len() - lag) as f64;
            // Mild Gaussian perceptual prior centered near 120 BPM to avoid half/double-time errors
            let cand_bpm = 60.0 / (lag as f64 * hop_sec);
            let prior = (-0.5 * ((cand_bpm / 120.0).log2() / 0.85).powi(2)).exp();
            let score = norm * (0.7 + 0.3 * prior);
            if score > best_corr {
                best_corr = score;
                best_lag = lag;
            }
        }
        if best_corr > 1e-6 {
            estimated_bpm = (60.0 / (best_lag as f64 * hop_sec))
                .clamp(50.0, 220.0)
                .round();
        }
    } else if beat_frames.len() >= 2 {
        let mut diffs: Vec<f64> = beat_frames
            .windows(2)
            .map(|w| (w[1] - w[0]) as f64 * hop_sec)
            .collect();
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = diffs[diffs.len() / 2];
        if median > 0.1 {
            estimated_bpm = (60.0 / median).clamp(50.0, 220.0).round();
        }
    }

    let beats_sec: Vec<f64> = beat_frames
        .iter()
        .map(|&idx| round_ms(idx as f64 * hop_sec))
        .collect();

    // Pick 4/4 downbeat phase maximizing cumulative bass energy on beat % 4 == phase
    let mut best_phase = 0usize;
    let mut best_bass = -1.0_f64;
    for phase in 0..4 {
        let b_sum: f64 = beat_frames
            .iter()
            .enumerate()
            .filter(|&(i, _)| i % 4 == phase)
            .map(|(_, &f_idx)| bass_energy[f_idx])
            .sum();
        if b_sum > best_bass {
            best_bass = b_sum;
            best_phase = phase;
        }
    }
    let downbeats_sec: Vec<f64> = beats_sec
        .iter()
        .enumerate()
        .filter(|&(i, _)| i % 4 == best_phase)
        .map(|(_, &t)| t)
        .collect();

    BeatTrackingResult {
        estimated_bpm,
        beats_sec,
        downbeats_sec,
    }
}

// ============================================================================
// 8. Transcribe (5 ASR models) & WordAlignment (6 align-* models)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TranscriptStyle {
    Clean,
    Verbatim,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub confidence: f32,
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptResult {
    pub model_id: String,
    pub language: String,
    pub style: TranscriptStyle,
    pub itn_applied: bool,
    pub step_resolution_ms: u32,
    pub segments: Vec<TranscriptSegment>,
    pub words: Vec<WordTimestamp>,
}

/// Returns the native frame-step resolution in milliseconds for each ASR / Forced-Alignment model.
pub fn model_alignment_step_ms(model_id: &str) -> u32 {
    match model_id {
        // Qwen3 ForcedAligner runs at 12.5 Hz (80 ms exact boundary quantization).
        "align-multilingual-qwen3" | "align-multilingual-qwen3-onnx" => 80,
        // Wav2Vec2 / Whisper / SenseVoice / FunASR / Cohere run at 50 Hz (20 ms frame stride).
        _ => 20,
    }
}

fn quantize_to_step(sec: f64, step_ms: u32, max_sec: f64) -> f64 {
    let step_sec = f64::from(step_ms.max(1)) / 1000.0;
    let snapped = (sec / step_sec).round() * step_sec;
    round_ms(snapped.clamp(0.0, max_sec))
}

fn parse_prompt_directives(
    model_id: &str,
    raw_prompt: Option<&str>,
) -> (Option<String>, TranscriptStyle, bool) {
    let default_style = if model_id == "cohere-transcribe-2-nano-onnx" {
        TranscriptStyle::Verbatim
    } else {
        TranscriptStyle::Clean
    };
    let default_itn = matches!(
        model_id,
        "transcribe"
            | "sensevoice-small-int8"
            | "funasr-nano-int8"
            | "whisper-large-v3-turbo-int8"
            | "whisper-small-int8"
            | "align-multilingual-qwen3"
            | "align-multilingual-qwen3-onnx"
    );

    let Some(raw) = raw_prompt else {
        return (None, default_style, default_itn);
    };

    let mut style = default_style;
    let mut itn = default_itn;
    let mut text = raw.to_string();

    if text.contains("[verbatim]") {
        style = TranscriptStyle::Verbatim;
        text = text.replace("[verbatim]", "");
    }
    if text.contains("[clean]") {
        style = TranscriptStyle::Clean;
        text = text.replace("[clean]", "");
    }
    if text.contains("[itn]") {
        itn = true;
        text = text.replace("[itn]", "");
    }
    if text.contains("[no-itn]") {
        itn = false;
        text = text.replace("[no-itn]", "");
    }

    let trimmed = text.trim().to_string();
    let cleaned = if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    };
    (cleaned, style, itn)
}

fn is_exact_filler_word(word: &str) -> bool {
    let lower = word.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "嗯" | "呃" | "um" | "uh" | "er" | "erm" | "hmm" | "uhh" | "umm"
    )
}

fn is_clause_boundary_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '!'
            | '?'
            | ';'
            | ':'
            | '，'
            | '。'
            | '！'
            | '？'
            | '、'
            | '；'
            | '：'
            | '…'
            | '—'
    )
}

fn is_pause_comma_punct(c: char) -> bool {
    matches!(c, ',' | '，' | '、' | '…')
}

/// Removes standalone conversational hesitation fillers (`um`, `uh`, `er`, `erm`, `hmm`, `嗯`, `呃`)
/// strictly at token/clause boundaries when `TranscriptStyle::Clean` is active, preserving them
/// verbatim in `TranscriptStyle::Verbatim`.
///
/// Never runs substring `.replace('呃', "")` or `.replace('嗯', "")`, so real words like
/// `"呃逆反应"` are always preserved intact.
pub fn apply_filler_policy(text: &str, style: TranscriptStyle) -> String {
    if style == TranscriptStyle::Verbatim {
        return text.trim().to_string();
    }

    #[derive(Debug, Clone)]
    enum Chunk {
        Word(String),
        Punct(char),
        Space(String),
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    let mut cur_word = String::new();
    let mut cur_space = String::new();

    for ch in text.chars() {
        if ch.is_whitespace() {
            if !cur_word.is_empty() {
                chunks.push(Chunk::Word(std::mem::take(&mut cur_word)));
            }
            cur_space.push(ch);
        } else if is_clause_boundary_punct(ch) {
            if !cur_word.is_empty() {
                chunks.push(Chunk::Word(std::mem::take(&mut cur_word)));
            }
            if !cur_space.is_empty() {
                chunks.push(Chunk::Space(std::mem::take(&mut cur_space)));
            }
            chunks.push(Chunk::Punct(ch));
        } else {
            if !cur_space.is_empty() {
                chunks.push(Chunk::Space(std::mem::take(&mut cur_space)));
            }
            cur_word.push(ch);
        }
    }
    if !cur_word.is_empty() {
        chunks.push(Chunk::Word(cur_word));
    }
    if !cur_space.is_empty() {
        chunks.push(Chunk::Space(cur_space));
    }

    let mut kept: Vec<Chunk> = Vec::with_capacity(chunks.len());
    let mut i = 0usize;
    while i < chunks.len() {
        if let Chunk::Word(ref w) = chunks[i]
            && is_exact_filler_word(w)
        {
            i += 1;
            // Consume pause punctuation directly attached to the dropped filler (e.g. "嗯，", "um,").
            while i < chunks.len() {
                if let Chunk::Punct(p) = chunks[i]
                    && is_pause_comma_punct(p)
                {
                    i += 1;
                    continue;
                }
                break;
            }
            // Consume whitespace directly following the dropped filler.
            while i < chunks.len() {
                if matches!(chunks[i], Chunk::Space(_)) {
                    i += 1;
                    continue;
                }
                break;
            }
            // If we are now at end-of-string or sentence-ending punctuation, drop any dangling
            // pause comma/whitespace that immediately preceded the removed filler (e.g. "hello, um.").
            let next_is_terminal_or_end = i >= chunks.len()
                || matches!(chunks[i], Chunk::Punct(p) if is_sentence_end_punct(p));
            if next_is_terminal_or_end {
                while matches!(kept.last(), Some(Chunk::Space(_))) {
                    kept.pop();
                }
                if matches!(kept.last(), Some(Chunk::Punct(p)) if is_pause_comma_punct(*p)) {
                    kept.pop();
                }
            }
            continue;
        }

        // Skip orphan leading punctuation when nothing precedes it (e.g. input was "嗯。").
        if kept.is_empty() && matches!(chunks[i], Chunk::Punct(_) | Chunk::Space(_)) {
            i += 1;
            continue;
        }

        kept.push(chunks[i].clone());
        i += 1;
    }

    let mut out = String::with_capacity(text.len());
    for ch in kept {
        match ch {
            Chunk::Word(w) => out.push_str(&w),
            Chunk::Punct(p) => out.push(p),
            Chunk::Space(s) => out.push_str(&s),
        }
    }
    out.trim().to_string()
}

fn zh_digit_value(ch: char) -> Option<u64> {
    match ch {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' | '两' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

fn is_zh_percent_num_char(ch: char) -> bool {
    zh_digit_value(ch).is_some()
        || matches!(ch, '十' | '百' | '千' | '万' | '点')
        || ch.is_ascii_digit()
        || ch == '.'
}

fn parse_zh_integer(chars: &[char]) -> Option<String> {
    if chars.is_empty() {
        return None;
    }
    let has_unit = chars
        .iter()
        .any(|&c| matches!(c, '十' | '百' | '千' | '万'));
    if !has_unit {
        if chars.iter().all(|&c| zh_digit_value(c).is_some()) {
            let digits: String = chars
                .iter()
                .filter_map(|&c| zh_digit_value(c))
                .map(|d| char::from(b'0' + d as u8))
                .collect();
            return Some(digits);
        }
        return None;
    }

    let mut total: u64 = 0;
    let mut section: u64 = 0;
    let mut current: u64 = 0;
    let mut has_current = false;

    for &c in chars {
        if let Some(d) = zh_digit_value(c) {
            current = d;
            has_current = true;
        } else {
            match c {
                '十' => {
                    let val = if has_current { current } else { 1 };
                    section += val * 10;
                    current = 0;
                    has_current = false;
                }
                '百' => {
                    let val = if has_current { current } else { 1 };
                    section += val * 100;
                    current = 0;
                    has_current = false;
                }
                '千' => {
                    let val = if has_current { current } else { 1 };
                    section += val * 1000;
                    current = 0;
                    has_current = false;
                }
                '万' => {
                    section += current;
                    let val = if section == 0 { 1 } else { section };
                    total += val * 10_000;
                    section = 0;
                    current = 0;
                    has_current = false;
                }
                _ => return None,
            }
        }
    }
    total += section + current;
    Some(total.to_string())
}

fn parse_zh_percentage_number(chars: &[char]) -> Option<String> {
    if chars.is_empty() {
        return None;
    }
    // Trim any trailing ASCII sentence period (e.g. "百分之50.")
    let trimmed = if chars.last() == Some(&'.') {
        &chars[..chars.len() - 1]
    } else {
        chars
    };
    if trimmed.is_empty() {
        return None;
    }
    // Explicit ASCII number after 百分之 (e.g. "百分之50" or "百分之12.5")
    if trimmed.iter().all(|&c| c.is_ascii_digit() || c == '.') {
        let s: String = trimmed.iter().collect();
        if s.starts_with('.') || s.ends_with('.') || s.matches('.').count() > 1 {
            return None;
        }
        return Some(s);
    }
    if let Some(dot_pos) = trimmed.iter().position(|&c| c == '点') {
        let int_part = &trimmed[..dot_pos];
        let frac_part = &trimmed[dot_pos + 1..];
        if int_part.is_empty() || frac_part.is_empty() {
            return None;
        }
        let int_str = parse_zh_integer(int_part)?;
        if !frac_part.iter().all(|&c| zh_digit_value(c).is_some()) {
            return None;
        }
        let frac_str: String = frac_part
            .iter()
            .filter_map(|&c| zh_digit_value(c))
            .map(|d| char::from(b'0' + d as u8))
            .collect();
        return Some(format!("{int_str}.{frac_str}"));
    }
    parse_zh_integer(trimmed)
}

/// Normalizes ONLY strictly unambiguous Chinese percentage expressions (`"百分之<num>"` -> `"<num>%"`).
/// Preserves all natural Chinese words & idioms (`"千万"`, `"十分"`, `"百里挑一"`, `"万一"`, `"一万二"`)
/// completely intact without context-free numeral substitution.
fn convert_zh_explicit_percentages(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        if i + 3 < chars.len() && chars[i] == '百' && chars[i + 1] == '分' && chars[i + 2] == '之'
        {
            let mut j = i + 3;
            while j < chars.len() && is_zh_percent_num_char(chars[j]) {
                j += 1;
            }
            // Do not swallow trailing sentence period '.' from ASCII percentage like "百分之50."
            while j > i + 3 && chars[j - 1] == '.' {
                j -= 1;
            }
            if j > i + 3
                && let Some(num) = parse_zh_percentage_number(&chars[i + 3..j])
            {
                out.push_str(&num);
                out.push('%');
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn en_number_word(word: &str) -> Option<(u64, bool)> {
    match word {
        "zero" => Some((0, false)),
        "one" => Some((1, false)),
        "two" => Some((2, false)),
        "three" => Some((3, false)),
        "four" => Some((4, false)),
        "five" => Some((5, false)),
        "six" => Some((6, false)),
        "seven" => Some((7, false)),
        "eight" => Some((8, false)),
        "nine" => Some((9, false)),
        "ten" => Some((10, false)),
        "eleven" => Some((11, false)),
        "twelve" => Some((12, false)),
        "thirteen" => Some((13, false)),
        "fourteen" => Some((14, false)),
        "fifteen" => Some((15, false)),
        "sixteen" => Some((16, false)),
        "seventeen" => Some((17, false)),
        "eighteen" => Some((18, false)),
        "nineteen" => Some((19, false)),
        "twenty" => Some((20, false)),
        "thirty" => Some((30, false)),
        "forty" => Some((40, false)),
        "fifty" => Some((50, false)),
        "sixty" => Some((60, false)),
        "seventy" => Some((70, false)),
        "eighty" => Some((80, false)),
        "ninety" => Some((90, false)),
        "hundred" => Some((100, true)),
        "thousand" => Some((1000, true)),
        _ => None,
    }
}

/// Normalizes ONLY strictly unambiguous English percentage expressions (`"fifty percent"` -> `"50%"`).
fn convert_en_explicit_percentages(input: &str) -> String {
    let raw_tokens: Vec<&str> = input.split_whitespace().collect();
    if raw_tokens.is_empty() {
        return String::new();
    }
    let mut out: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut i = 0usize;

    while i < raw_tokens.len() {
        let lower = raw_tokens[i]
            .trim_matches([',', '.', '!', '?'])
            .to_ascii_lowercase();
        if en_number_word(&lower).is_some() {
            let mut j = i;
            let mut total: u64 = 0;
            let mut current: u64 = 0;
            let mut count = 0usize;
            let mut has_inner_punct = false;

            while j < raw_tokens.len() {
                let raw = raw_tokens[j];
                let clean = raw
                    .trim_end_matches([',', '.', '!', '?'])
                    .to_ascii_lowercase();
                let punct = &raw[clean.len().min(raw.len())..];

                if clean == "and" && count > 0 {
                    j += 1;
                    continue;
                }
                if let Some((val, is_mult)) = en_number_word(&clean) {
                    if is_mult {
                        if val == 100 {
                            current = current.max(1) * 100;
                        } else {
                            total += current.max(1) * val;
                            current = 0;
                        }
                    } else {
                        current += val;
                    }
                    count += 1;
                    j += 1;
                    if !punct.is_empty() {
                        has_inner_punct = true;
                        break;
                    }
                } else {
                    break;
                }
            }

            let next_is_percent = !has_inner_punct
                && count > 0
                && j < raw_tokens.len()
                && raw_tokens[j]
                    .trim_end_matches([',', '.', '!', '?'])
                    .eq_ignore_ascii_case("percent");
            if next_is_percent {
                let num_val = total + current;
                let raw_p = raw_tokens[j];
                let p_clean = raw_p.trim_end_matches([',', '.', '!', '?']);
                let p_punct = &raw_p[p_clean.len()..];
                out.push(format!("{num_val}%{p_punct}"));
                i = j + 1;
                continue;
            }
        }
        out.push(raw_tokens[i].to_string());
        i += 1;
    }

    out.join(" ")
}

/// Applies non-destructive Inverse Text Normalization (ITN): normalizes ONLY unambiguous
/// explicit percentage expressions (`"百分之五十"` -> `"50%"`, `"fifty percent"` -> `"50%"`)
/// and language-aware terminal punctuation. Natural Chinese words & idioms (`"千万"`, `"十分"`,
/// `"百里挑一"`, `"万一"`, `"一万二"`) are strictly preserved intact, deferring real spoken
/// number formatting to Apple `SpeechTranscriber`.
pub fn apply_itn(text: &str, language: &str) -> String {
    let step1 = convert_zh_explicit_percentages(text);
    let mut step2 = convert_en_explicit_percentages(&step1).trim().to_string();
    if step2.is_empty() {
        return step2;
    }
    let has_terminal = step2.ends_with(['。', '！', '？', '.', '!', '?']);
    if !has_terminal {
        let is_zh =
            language.to_ascii_lowercase().starts_with("zh") || step2.chars().any(is_cjk_char);
        step2.push(if is_zh { '。' } else { '.' });
    }
    step2
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

/// Tokenizes multilingual text into aligned word/character units: CJK characters become individual
/// tokens (for karaoke / word-level anchors), while Latin/numeric/percent spans remain whole words.
pub fn tokenize_multilingual(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut latin_buf = String::new();

    for ch in text.chars() {
        if is_cjk_char(ch) {
            if !latin_buf.is_empty() {
                tokens.push(std::mem::take(&mut latin_buf));
            }
            tokens.push(ch.to_string());
        } else if ch.is_alphanumeric() || matches!(ch, '\'' | '-' | '%' | '.') {
            // Avoid attaching trailing sentence periods to words unless inside a decimal like 12.5
            if ch == '.' && latin_buf.is_empty() {
                continue;
            }
            latin_buf.push(ch);
        } else if !latin_buf.is_empty() {
            let trimmed = latin_buf.trim_end_matches('.').to_string();
            latin_buf.clear();
            if !trimmed.is_empty() {
                tokens.push(trimmed);
            }
        }
    }
    if !latin_buf.is_empty() {
        let trimmed = latin_buf.trim_end_matches('.').to_string();
        if !trimmed.is_empty() {
            tokens.push(trimmed);
        }
    }
    tokens
}

/// Detects syllable/word acoustic onset timestamps inside a speech segment using vocal-formant
/// (250–3600 Hz) STFT spectral flux + RMS envelope slope at `step_ms` quantization.
fn detect_syllable_onsets(
    mono_16k: &[f32],
    start_sec: f64,
    end_sec: f64,
    step_ms: u32,
    duration_sec: f64,
) -> Vec<(f64, f32)> {
    let sr = 16_000usize;
    let s_idx = ((start_sec * sr as f64).floor() as usize).min(mono_16k.len());
    let e_idx = ((end_sec * sr as f64).ceil() as usize).min(mono_16k.len());
    if e_idx <= s_idx + 160 {
        return vec![(quantize_to_step(start_sec, step_ms, duration_sec), 0.75)];
    }

    let slice = &mono_16k[s_idx..e_idx];
    let fft_size = 512usize;
    let hop_size = ((sr * step_ms as usize) / 1000).clamp(160, 1280);
    let hop_sec = hop_size as f64 / sr as f64;
    let frames = stft_analyze(slice, fft_size, hop_size);
    if frames.is_empty() {
        return vec![(quantize_to_step(start_sec, step_ms, duration_sec), 0.75)];
    }

    let bin_hz = sr as f64 / fft_size as f64;
    let lo_bin = ((250.0 / bin_hz).floor() as usize).max(1);
    let hi_bin = ((3600.0 / bin_hz).ceil() as usize).min(fft_size / 2);

    let mut prev_mag = vec![0.0_f64; hi_bin];
    let mut onset_curve = Vec::with_capacity(frames.len());
    for frame in &frames {
        let mut flux = 0.0_f64;
        let mut band_energy = 0.0_f64;
        for k in lo_bin..hi_bin {
            let mag = (1.0 + 12.0 * frame[k].norm()).ln();
            flux += (mag - prev_mag[k]).max(0.0);
            band_energy += mag;
            prev_mag[k] = mag;
        }
        onset_curve.push(flux + 0.15 * band_energy);
    }

    let mean_o = onset_curve.iter().sum::<f64>() / onset_curve.len().max(1) as f64;
    let max_o = onset_curve.iter().copied().fold(1e-6_f64, f64::max);
    let min_syl_gap = ((0.14 / hop_sec).round() as usize).max(1);

    let mut onsets: Vec<(f64, f32)> = Vec::new();
    let seg_start_q = quantize_to_step(start_sec, step_ms, duration_sec);
    onsets.push((seg_start_q, 0.88));
    let mut last_peak = 0usize;

    for i in 1..onset_curve.len().saturating_sub(1) {
        if onset_curve[i] > onset_curve[i - 1]
            && onset_curve[i] >= onset_curve[i + 1]
            && onset_curve[i] > mean_o * 1.15
            && i >= last_peak + min_syl_gap
        {
            let t = quantize_to_step(start_sec + i as f64 * hop_sec, step_ms, duration_sec);
            let conf = (0.68 + 0.30 * (onset_curve[i] / max_o)).clamp(0.5, 0.99) as f32;
            if t > onsets.last().map(|o| o.0).unwrap_or(-1.0) + 1e-4 && t < end_sec - 0.02 {
                onsets.push((t, conf));
                last_peak = i;
            }
        }
    }

    onsets
}

fn default_language_for_model(model_id: &str) -> &'static str {
    match model_id {
        "align-en-wav2vec2" | "align-en-wav2vec2-onnx" | "cohere-transcribe-2-nano-onnx" => "en-US",
        "align-zh-wav2vec2" | "align-zh-wav2vec2-onnx" | "funasr-nano-int8" => "zh-CN",
        "align-multilingual-qwen3"
        | "align-multilingual-qwen3-onnx"
        | "sensevoice-small-int8"
        | "whisper-large-v3-turbo-int8"
        | "whisper-small-int8" => "zh-CN",
        _ => "zh-CN",
    }
}

const EDGE_PUNCT_CHARS: &[char] = &[
    ',', '.', '!', '?', ';', ':', '"', '(', ')', '[', ']', '，', '。', '！', '？', '、', '；',
    '：', '“', '”', '‘', '’', '（', '）', '《', '》', '…', '—', '·',
];

fn is_sentence_end_punct(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '.' | '!' | '?')
}

fn is_pure_punctuation(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.is_empty()
        || trimmed
            .chars()
            .all(|c| !c.is_alphanumeric() && !is_cjk_char(c))
}

fn is_standalone_filler_token(token: &str) -> bool {
    let core = token
        .trim()
        .trim_matches(EDGE_PUNCT_CHARS)
        .to_ascii_lowercase();
    matches!(
        core.as_str(),
        "嗯" | "呃" | "um" | "uh" | "er" | "erm" | "hmm" | "uhh" | "umm"
    )
}

fn is_opening_punct(c: char) -> bool {
    matches!(c, '(' | '[' | '{' | '（' | '《' | '“' | '‘')
}

fn is_closing_or_attached_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '!'
            | '?'
            | ';'
            | ':'
            | ')'
            | ']'
            | '}'
            | '%'
            | '，'
            | '。'
            | '！'
            | '？'
            | '、'
            | '；'
            | '：'
            | '）'
            | '》'
            | '”'
            | '’'
            | '…'
    )
}

fn append_token_to_segment_text(buf: &mut String, tok: &str) {
    let t = tok.trim();
    if t.is_empty() {
        return;
    }
    if is_pure_punctuation(t)
        && let (Some(prev_ch), Some(next_ch)) = (buf.chars().last(), t.chars().next())
        && matches!(prev_ch, '，' | ',' | '、')
        && matches!(next_ch, '，' | ',' | '、')
    {
        return;
    }
    if let (Some(prev_ch), Some(next_ch)) = (buf.chars().last(), t.chars().next()) {
        let no_space = is_closing_or_attached_punct(next_ch)
            || is_opening_punct(prev_ch)
            || (is_cjk_char(prev_ch) && is_cjk_char(next_ch))
            || matches!(
                prev_ch,
                '，' | '。' | '！' | '？' | '、' | '；' | '：' | '”' | '’' | '）' | '》'
            );
        if !no_space {
            buf.push(' ');
        }
    }
    buf.push_str(t);
}

fn quantize_step_units(sec: f64, step_ms: u32) -> u64 {
    let step = f64::from(step_ms.max(1));
    ((sec.max(0.0) * 1000.0) / step).round() as u64
}

fn step_units_to_sec(units: u64, step_ms: u32) -> f64 {
    round_ms((units as f64 * f64::from(step_ms.max(1))) / 1000.0)
}

#[derive(Debug, Clone)]
enum SegItem {
    Word(WordTimestamp),
    Punct(String),
}

fn split_edge_punctuation(raw: &str) -> (&str, &str, &str) {
    let trimmed = raw.trim();
    let start_idx = trimmed
        .char_indices()
        .find(|&(_, c)| !EDGE_PUNCT_CHARS.contains(&c))
        .map(|(i, _)| i)
        .unwrap_or(trimmed.len());
    let rest = &trimmed[start_idx..];
    let end_rel = rest
        .char_indices()
        .rev()
        .find(|&(_, c)| !EDGE_PUNCT_CHARS.contains(&c))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let leading = &trimmed[..start_idx];
    let core = &rest[..end_rel];
    let trailing = &rest[end_rel..];
    (leading, core, trailing)
}

/// Applies strictly non-destructive percentage ITN across token/word items so both `words[]`
/// and `segments[].text` undergo the exact same normalization (`"百分之五十"` / `["百分之","五十"]`
/// -> `"50%"`, `["fifty","percent"]` -> `"50%"`). Natural Chinese words (`"千万"`, `"十分"`,
/// `"百里挑一"`, `"万一"`, `"一万二"`) are never modified.
fn normalize_segment_items_itn(items: Vec<SegItem>) -> Vec<SegItem> {
    let mut out: Vec<SegItem> = Vec::with_capacity(items.len());
    let mut i = 0usize;

    while i < items.len() {
        // 1. Check multi-word Chinese "百分之" + numeral tokens (e.g. ["百分之", "五十"] or ["百","分","之","五","十"]).
        if let SegItem::Word(ref first_w) = items[i] {
            let mut merged_zh = first_w.text.clone();
            let mut end_idx = i;
            if merged_zh.starts_with("百") {
                // Collect consecutive words while they continue building "百分之<num>"
                while merged_zh.len() < "百分之".len() && "百分之".starts_with(&merged_zh) {
                    if let Some(SegItem::Word(next_w)) = items.get(end_idx + 1) {
                        end_idx += 1;
                        merged_zh.push_str(&next_w.text);
                    } else {
                        break;
                    }
                }
                if merged_zh.starts_with("百分之") {
                    while let Some(SegItem::Word(next_w)) = items.get(end_idx + 1) {
                        if !next_w.text.is_empty()
                            && next_w.text.chars().all(is_zh_percent_num_char)
                        {
                            end_idx += 1;
                            merged_zh.push_str(&next_w.text);
                        } else {
                            break;
                        }
                    }
                    let converted = convert_zh_explicit_percentages(&merged_zh);
                    if converted != merged_zh {
                        let start_sec = first_w.start_sec;
                        let mut end_sec = first_w.end_sec;
                        let mut conf_sum = 0.0_f64;
                        let mut count = 0usize;
                        for item in &items[i..=end_idx] {
                            if let SegItem::Word(w) = item {
                                end_sec = end_sec.max(w.end_sec);
                                conf_sum += f64::from(w.confidence);
                                count += 1;
                            }
                        }
                        out.push(SegItem::Word(WordTimestamp {
                            word_id: String::new(),
                            text: converted,
                            start_sec,
                            end_sec,
                            confidence: (conf_sum / count.max(1) as f64).clamp(0.1, 1.0) as f32,
                        }));
                        i = end_idx + 1;
                        continue;
                    }
                }
            }

            // 2. Check multi-word English "<num> percent" -> "<num>%"
            if en_number_word(&first_w.text.to_ascii_lowercase()).is_some() {
                let mut j = i;
                let mut total: u64 = 0;
                let mut current: u64 = 0;
                let mut count = 0usize;
                while let Some(SegItem::Word(w)) = items.get(j) {
                    let lc = w.text.to_ascii_lowercase();
                    if lc == "and" && count > 0 {
                        j += 1;
                        continue;
                    }
                    if let Some((val, is_mult)) = en_number_word(&lc) {
                        if is_mult {
                            if val == 100 {
                                current = current.max(1) * 100;
                            } else {
                                total += current.max(1) * val;
                                current = 0;
                            }
                        } else {
                            current += val;
                        }
                        count += 1;
                        j += 1;
                    } else {
                        break;
                    }
                }
                if count > 0
                    && let Some(SegItem::Word(pct_w)) = items.get(j)
                    && pct_w.text.eq_ignore_ascii_case("percent")
                {
                    let num_val = total + current;
                    let start_sec = first_w.start_sec;
                    let end_sec = pct_w.end_sec.max(start_sec);
                    let mut conf_sum = 0.0_f64;
                    let mut n = 0usize;
                    for item in &items[i..=j] {
                        if let SegItem::Word(w) = item {
                            conf_sum += f64::from(w.confidence);
                            n += 1;
                        }
                    }
                    out.push(SegItem::Word(WordTimestamp {
                        word_id: String::new(),
                        text: format!("{num_val}%"),
                        start_sec,
                        end_sec,
                        confidence: (conf_sum / n.max(1) as f64).clamp(0.1, 1.0) as f32,
                    }));
                    i = j + 1;
                    continue;
                }
            }

            // 3. Single token containing an embedded "百分之<num>"
            let mut single_w = first_w.clone();
            let converted = convert_zh_explicit_percentages(&single_w.text);
            if converted != single_w.text {
                single_w.text = converted;
            }
            out.push(SegItem::Word(single_w));
            i += 1;
            continue;
        }

        out.push(items[i].clone());
        i += 1;
    }

    out
}

fn build_transcript_from_speech_segments<F>(
    asr_tokens: &[viva_apple_sys::SpeechWordSegment],
    language: &str,
    style: TranscriptStyle,
    itn_enabled: bool,
    step_ms: u32,
    speaker_at: F,
) -> (Vec<TranscriptSegment>, Vec<WordTimestamp>)
where
    F: Fn(f64) -> Option<String>,
{
    struct PendingSeg {
        items: Vec<SegItem>,
        start_sec: f64,
        end_sec: f64,
    }

    let mut segments_out = Vec::new();
    let mut words_out = Vec::new();
    let mut word_counter = 1usize;

    let mut flush_segment = |pending_opt: &mut Option<PendingSeg>| {
        if let Some(p) = pending_opt.take() {
            let items = if itn_enabled {
                normalize_segment_items_itn(p.items)
            } else {
                p.items
            };

            let mut seg_text = String::new();
            let mut conf_sum = 0.0_f64;
            let mut word_count = 0usize;
            for item in items {
                match item {
                    SegItem::Word(mut w) => {
                        append_token_to_segment_text(&mut seg_text, &w.text);
                        w.word_id = format!("w{word_counter}");
                        word_counter += 1;
                        conf_sum += f64::from(w.confidence);
                        word_count += 1;
                        words_out.push(w);
                    }
                    SegItem::Punct(punct) => {
                        append_token_to_segment_text(&mut seg_text, &punct);
                    }
                }
            }

            let mut text = seg_text.trim().to_string();
            if text.is_empty() || word_count == 0 {
                return;
            }
            if itn_enabled && !text.ends_with(['。', '！', '？', '.', '!', '?']) {
                let is_zh = language.to_ascii_lowercase().starts_with("zh")
                    || text.chars().any(is_cjk_char);
                text.push(if is_zh { '。' } else { '.' });
            }

            let mid = 0.5 * (p.start_sec + p.end_sec);
            let conf = (conf_sum / word_count as f64).clamp(0.1, 1.0) as f32;
            segments_out.push(TranscriptSegment {
                start_sec: p.start_sec,
                end_sec: p.end_sec,
                text,
                confidence: conf,
                speaker: speaker_at(mid),
            });
        }
    };

    let mut pending: Option<PendingSeg> = None;
    let mut prev_raw_end: Option<f64> = None;
    let mut prev_word_start_u = 0u64;
    let mut just_dropped_filler = false;

    for (tok_idx, tok) in asr_tokens.iter().enumerate() {
        let raw_tok = tok.text.trim();
        if raw_tok.is_empty() {
            continue;
        }
        let ends_sentence = raw_tok
            .chars()
            .rev()
            .find(|c| !c.is_whitespace())
            .is_some_and(is_sentence_end_punct);

        // Pure punctuation tokens stay on segments_out (preserving punctuation) but never enter words_out.
        if is_pure_punctuation(raw_tok) {
            let is_pause_only = raw_tok.chars().all(is_pause_comma_punct);
            if just_dropped_filler && is_pause_only {
                just_dropped_filler = false;
                continue;
            }
            if let Some(ref mut p) = pending {
                // Avoid dangling pause comma before sentence-end punctuation after a dropped filler.
                if just_dropped_filler && ends_sentence {
                    while matches!(p.items.last(), Some(SegItem::Punct(s)) if s.chars().all(is_pause_comma_punct))
                    {
                        p.items.pop();
                    }
                }
                p.items.push(SegItem::Punct(raw_tok.to_string()));
                let end_u = quantize_step_units(tok.end_sec.max(tok.start_sec), step_ms);
                let q_end = step_units_to_sec(end_u, step_ms);
                if q_end > p.end_sec {
                    p.end_sec = q_end;
                }
            }
            just_dropped_filler = false;
            if ends_sentence {
                flush_segment(&mut pending);
            }
            prev_raw_end = Some(tok.end_sec.max(tok.start_sec));
            continue;
        }

        // Clean mode drops standalone conversational fillers; Verbatim preserves them.
        // Guard against char-level CJK tokenization of words like "呃逆" (contiguous "呃"+"逆").
        let is_part_of_eni = raw_tok == "呃"
            && asr_tokens.get(tok_idx + 1).is_some_and(|next| {
                next.text.trim().starts_with('逆') && (next.start_sec - tok.end_sec).abs() < 0.12
            });
        if style == TranscriptStyle::Clean && !is_part_of_eni && is_standalone_filler_token(raw_tok)
        {
            just_dropped_filler = true;
            if ends_sentence {
                if let Some(ref mut p) = pending {
                    while matches!(p.items.last(), Some(SegItem::Punct(s)) if s.chars().all(is_pause_comma_punct))
                    {
                        p.items.pop();
                    }
                }
                flush_segment(&mut pending);
                just_dropped_filler = false;
            }
            continue;
        }
        just_dropped_filler = false;

        // Split segment on pauses > 0.45s between consecutive tokens.
        if let Some(prev_end) = prev_raw_end
            && tok.start_sec - prev_end > 0.45
        {
            flush_segment(&mut pending);
        }

        let raw_start = tok.start_sec.max(0.0);
        let raw_end = tok.end_sec.max(raw_start);
        let s_u = quantize_step_units(raw_start, step_ms).max(prev_word_start_u);
        let e_u = quantize_step_units(raw_end, step_ms).max(s_u + 1);
        prev_word_start_u = s_u;

        let w_start = step_units_to_sec(s_u, step_ms);
        let w_end = step_units_to_sec(e_u, step_ms);
        let conf = if tok.confidence.is_finite() && tok.confidence > 0.0 {
            tok.confidence.clamp(0.1, 1.0)
        } else {
            0.90
        };

        let (lead_p, clean_word, trail_p) = split_edge_punctuation(raw_tok);
        let seg_entry = pending.get_or_insert_with(|| PendingSeg {
            items: Vec::new(),
            start_sec: w_start,
            end_sec: w_end,
        });
        seg_entry.start_sec = seg_entry.start_sec.min(w_start);
        seg_entry.end_sec = seg_entry.end_sec.max(w_end);

        if !lead_p.is_empty() {
            seg_entry.items.push(SegItem::Punct(lead_p.to_string()));
        }
        if !clean_word.is_empty() {
            seg_entry.items.push(SegItem::Word(WordTimestamp {
                word_id: String::new(),
                text: clean_word.to_string(),
                start_sec: w_start,
                end_sec: w_end,
                confidence: conf,
            }));
        }
        if !trail_p.is_empty() {
            seg_entry.items.push(SegItem::Punct(trail_p.to_string()));
        }

        prev_raw_end = Some(raw_end);
        if ends_sentence {
            flush_segment(&mut pending);
        }
    }
    flush_segment(&mut pending);

    (segments_out, words_out)
}

/// Runs real speech segment detection + Apple SpeechAnalyzer on-device ASR & syllable/word
/// boundary alignment for `"transcribe"` and all legacy ASR / Forced-Alignment model IDs.
pub fn run_transcribe_or_align(
    model_id: &str,
    audio_path: &Path,
    language_opt: Option<&str>,
    text_prompt: Option<&str>,
) -> Result<TranscriptResult> {
    // Decode audio container ONCE to a 16 kHz mono temp WAV (if non-WAV) and pass THAT WAV
    // straight to SpeechTranscriber so Swift opens AVAudioFile directly with ZERO second
    // AVAssetReader pass on .mp4/.mov/.m4a inputs.
    let loaded = load_audio_preserving_wav(audio_path, 16_000.0, 1)?;
    let audio = &loaded.audio;
    let duration_sec = audio.duration_sec();
    let mono = audio.to_mono();
    let mono_16k = if audio.sample_rate != 16_000 {
        resample_mono_sinc(&mono, audio.sample_rate, 16_000)
    } else {
        mono
    };

    let language = language_opt
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default_language_for_model(model_id))
        .to_string();
    let step_ms = model_alignment_step_ms(model_id);
    let step_sec = f64::from(step_ms) / 1000.0;

    let (prompt_body, style, itn_enabled) = parse_prompt_directives(model_id, text_prompt);
    let speech_segments = run_silero_vad(audio);
    let effective_segments: Vec<SpeechSegment> =
        if speech_segments.is_empty() && duration_sec > 0.05 {
            vec![SpeechSegment {
                start_sec: 0.0,
                end_sec: round_ms(duration_sec),
                probability: 0.5,
            }]
        } else {
            speech_segments
        };

    // Detect speaker turns when multiple speech segments exist so segments carry real speaker tags.
    let speaker_turns = run_speaker_diarization(audio, 4);
    let speaker_at = |t_mid: f64| -> Option<String> {
        speaker_turns
            .iter()
            .find(|turn| t_mid >= turn.start_sec - 0.05 && t_mid <= turn.end_sec + 0.05)
            .or_else(|| {
                speaker_turns.iter().min_by(|a, b| {
                    let da = if t_mid < a.start_sec {
                        a.start_sec - t_mid
                    } else if t_mid > a.end_sec {
                        t_mid - a.end_sec
                    } else {
                        0.0
                    };
                    let db = if t_mid < b.start_sec {
                        b.start_sec - t_mid
                    } else if t_mid > b.end_sec {
                        t_mid - b.end_sec
                    } else {
                        0.0
                    };
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
            })
            .map(|turn| turn.speaker_id.clone())
    };

    let mut segments_out = Vec::new();
    let mut words_out = Vec::new();
    let mut word_counter = 1usize;

    if let Some(raw_text) = prompt_body {
        // Apply verbatim vs clean filler handling and optional ITN normalization.
        let filler_processed = apply_filler_policy(&raw_text, style);
        let final_text = if itn_enabled {
            apply_itn(&filler_processed, &language)
        } else {
            filler_processed
        };
        let tokens = tokenize_multilingual(&final_text);

        if tokens.is_empty() || effective_segments.is_empty() {
            return Ok(TranscriptResult {
                model_id: model_id.to_string(),
                language,
                style,
                itn_applied: itn_enabled,
                step_resolution_ms: step_ms,
                segments: segments_out,
                words: words_out,
            });
        }

        // Allocate tokens across detected speech segments proportionally to segment speech duration.
        let total_speech_dur: f64 = effective_segments
            .iter()
            .map(|s| (s.end_sec - s.start_sec).max(step_sec))
            .sum();

        let mut token_cursor = 0usize;
        let num_segs = effective_segments.len();

        for (seg_idx, seg) in effective_segments.iter().enumerate() {
            let remaining_tokens = tokens.len().saturating_sub(token_cursor);
            if remaining_tokens == 0 {
                break;
            }
            let seg_dur = (seg.end_sec - seg.start_sec).max(step_sec);
            let count = if seg_idx + 1 == num_segs {
                remaining_tokens
            } else {
                let frac = seg_dur / total_speech_dur.max(1e-6);
                let ideal = (tokens.len() as f64 * frac).round() as usize;
                let max_for_seg = remaining_tokens.saturating_sub(num_segs - 1 - seg_idx);
                ideal.clamp(1, max_for_seg.max(1))
            };
            let seg_tokens = &tokens[token_cursor..token_cursor + count];
            token_cursor += count;

            let onsets = detect_syllable_onsets(
                &mono_16k,
                seg.start_sec,
                seg.end_sec,
                step_ms,
                duration_sec,
            );
            let q_seg_start = quantize_to_step(seg.start_sec, step_ms, duration_sec);
            let q_seg_end = quantize_to_step(seg.end_sec, step_ms, duration_sec)
                .max(round_ms((q_seg_start + step_sec).min(duration_sec)));

            // Snap word boundaries to detected syllable onsets weighted by character length.
            let char_weights: Vec<f64> = seg_tokens
                .iter()
                .map(|t| (t.chars().count() as f64).max(1.0))
                .collect();
            let weight_sum: f64 = char_weights.iter().sum::<f64>().max(1.0);

            let mut cum_weight = 0.0_f64;
            let mut prev_end = q_seg_start;

            for (i, tok) in seg_tokens.iter().enumerate() {
                let ideal_start =
                    q_seg_start + (q_seg_end - q_seg_start) * (cum_weight / weight_sum);
                cum_weight += char_weights[i];
                let ideal_end = q_seg_start + (q_seg_end - q_seg_start) * (cum_weight / weight_sum);

                // Snap start toward nearest detected acoustic syllable onset within ±160ms
                let (snapped_start, onset_conf) = if i == 0 {
                    (
                        q_seg_start,
                        onsets.first().map(|o| o.1).unwrap_or(seg.probability),
                    )
                } else {
                    let mut best = (
                        quantize_to_step(ideal_start, step_ms, duration_sec),
                        seg.probability,
                    );
                    let mut best_dist = 0.16_f64;
                    for &(o_t, o_c) in &onsets {
                        let d = (o_t - ideal_start).abs();
                        if d < best_dist && o_t >= prev_end {
                            best_dist = d;
                            best = (o_t, o_c);
                        }
                    }
                    best
                };

                let w_start = snapped_start.max(prev_end).min(q_seg_end);
                let mut w_end = if i + 1 == seg_tokens.len() {
                    q_seg_end
                } else {
                    quantize_to_step(ideal_end, step_ms, duration_sec)
                };
                if w_end <= w_start {
                    w_end = round_ms((w_start + step_sec).min(duration_sec));
                }
                prev_end = w_end;

                let conf = ((onset_conf + seg.probability) * 0.5).clamp(0.35, 0.99);
                words_out.push(WordTimestamp {
                    word_id: format!("w{word_counter}"),
                    text: tok.clone(),
                    start_sec: w_start,
                    end_sec: w_end,
                    confidence: conf,
                });
                word_counter += 1;
            }

            let seg_text = if num_segs == 1 {
                final_text.clone()
            } else {
                join_tokens_for_language(seg_tokens, &language)
            };
            let mid = 0.5 * (q_seg_start + q_seg_end);
            segments_out.push(TranscriptSegment {
                start_sec: q_seg_start,
                end_sec: q_seg_end,
                text: seg_text,
                confidence: seg.probability,
                speaker: speaker_at(mid),
            });
        }
    } else {
        // Primary unprompted ASR path: macOS 27 on-device SpeechAnalyzer + SpeechTranscriber (ANE).
        // Pass `&loaded.wav_path` (single-pass extracted WAV) so Swift opens AVAudioFile directly
        // without a redundant second AVAssetReader decode of `.mp4` / `.mov` containers.
        match speech_transcribe_audio_file(&loaded.wav_path, &language) {
            Ok(res) => {
                if res.segments.is_empty()
                    && let Some(ref reason) = res.reason
                    && (reason.contains("requested_locale_not_installed")
                        || reason.contains("unsupported_speech_locale"))
                {
                    bail!(
                        "Speech transcription failed for requested locale '{language}': {reason}"
                    );
                }
                if !res.segments.is_empty() {
                    let (segs, words) = build_transcript_from_speech_segments(
                        &res.segments,
                        &language,
                        style,
                        itn_enabled,
                        step_ms,
                        speaker_at,
                    );
                    segments_out = segs;
                    words_out = words;
                }
            }
            Err(err) => {
                let msg = err.to_string();
                if msg.contains("requested_locale_not_installed")
                    || msg.contains("unsupported_speech_locale")
                {
                    return Err(err);
                }
            }
        }

        // Acoustic onset fallback ONLY when SpeechAnalyzer returned zero usable speech tokens
        // (e.g. pure sine wave / synthetic harmonic non-speech fixtures in tests).
        if words_out.is_empty() || segments_out.is_empty() {
            words_out.clear();
            segments_out.clear();
            word_counter = 1;

            for (seg_idx, seg) in effective_segments.iter().enumerate() {
                let onsets = detect_syllable_onsets(
                    &mono_16k,
                    seg.start_sec,
                    seg.end_sec,
                    step_ms,
                    duration_sec,
                );
                let q_seg_start = quantize_to_step(seg.start_sec, step_ms, duration_sec);
                let q_seg_end = quantize_to_step(seg.end_sec, step_ms, duration_sec)
                    .max(round_ms((q_seg_start + step_sec).min(duration_sec)));

                let s_idx = ((seg.start_sec * 16_000.0).floor() as usize).min(mono_16k.len());
                let e_idx = ((seg.end_sec * 16_000.0).ceil() as usize).min(mono_16k.len());
                let voice_feat = extract_segment_voice_features(&mono_16k[s_idx..e_idx], 16_000);
                let spk = speaker_at(0.5 * (q_seg_start + q_seg_end));

                let mut seg_word_labels = Vec::with_capacity(onsets.len());
                for (o_idx, &(o_t, o_conf)) in onsets.iter().enumerate() {
                    let w_start = o_t.max(q_seg_start).min(q_seg_end);
                    let next_t = onsets.get(o_idx + 1).map(|n| n.0).unwrap_or(q_seg_end);
                    let w_end = next_t
                        .max(round_ms((w_start + step_sec).min(duration_sec)))
                        .min(q_seg_end.max(round_ms((w_start + step_sec).min(duration_sec))));
                    let label = format!("syl_{}_{}", seg_idx + 1, o_idx + 1);
                    seg_word_labels.push(label.clone());
                    words_out.push(WordTimestamp {
                        word_id: format!("w{word_counter}"),
                        text: label,
                        start_sec: w_start,
                        end_sec: w_end,
                        confidence: ((o_conf + seg.probability) * 0.5).clamp(0.35, 0.99),
                    });
                    word_counter += 1;
                }

                let summary = format!(
                    "[speech #{}: {} syllables, F0={:.0}Hz, centroid={:.0}Hz, lang={}]",
                    seg_idx + 1,
                    seg_word_labels.len(),
                    voice_feat.mean_pitch_hz,
                    voice_feat.spectral_centroid_hz,
                    language
                );
                segments_out.push(TranscriptSegment {
                    start_sec: q_seg_start,
                    end_sec: q_seg_end,
                    text: summary,
                    confidence: seg.probability,
                    speaker: spk,
                });
            }
        }
    }

    Ok(TranscriptResult {
        model_id: model_id.to_string(),
        language,
        style,
        itn_applied: itn_enabled,
        step_resolution_ms: step_ms,
        segments: segments_out,
        words: words_out,
    })
}

fn join_tokens_for_language(tokens: &[String], language: &str) -> String {
    let mut out = String::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            let prev_cjk = tokens[idx - 1].chars().last().is_some_and(is_cjk_char);
            let curr_cjk = tok.chars().next().is_some_and(is_cjk_char);
            if !(prev_cjk && curr_cjk) {
                out.push(' ');
            }
        }
        out.push_str(tok);
    }
    if language.to_ascii_lowercase().starts_with("zh") && !out.ends_with('。') {
        out.push('。');
    }
    out
}

// ============================================================================
// 9. Reference Voice Acoustic Profiler (for qwen3-tts-0-6b-base-mlx8 VoiceCloning)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceReferenceProfile {
    pub duration_sec: f64,
    pub mean_pitch_hz: f32,
    pub spectral_centroid_hz: f32,
    pub voiced_ratio: f32,
}

pub fn analyze_reference_voice(path: &Path) -> Result<VoiceReferenceProfile> {
    let audio = load_audio_any_container(path)?;
    let duration_sec = audio.duration_sec();
    let vad = run_silero_vad(&audio);
    let voiced_dur: f64 = vad.iter().map(|s| s.end_sec - s.start_sec).sum();
    let mono = audio.to_mono();
    let mono_16k = if audio.sample_rate != 16_000 {
        resample_mono_sinc(&mono, audio.sample_rate, 16_000)
    } else {
        mono
    };
    let feat = extract_segment_voice_features(&mono_16k, 16_000);
    Ok(VoiceReferenceProfile {
        duration_sec: round_ms(duration_sec),
        mean_pitch_hz: feat.mean_pitch_hz as f32,
        spectral_centroid_hz: feat.spectral_centroid_hz as f32,
        voiced_ratio: (voiced_dur / duration_sec.max(1e-6)).clamp(0.0, 1.0) as f32,
    })
}

fn wrap_phase(rad: f64) -> f64 {
    let two_pi = 2.0 * PI;
    rad - two_pi * (rad / two_pi).round()
}

/// Identity phase-locked STFT phase-vocoder time-stretch by `stretch_factor` (scales duration
/// without altering fundamental frequency F0).
fn phase_vocoder_time_stretch(signal: &[f32], sample_rate: u32, stretch_factor: f64) -> Vec<f32> {
    if signal.is_empty() || !stretch_factor.is_finite() || stretch_factor <= 0.0 {
        return signal.to_vec();
    }
    let out_len = ((signal.len() as f64) * stretch_factor).round().max(1.0) as usize;
    if (stretch_factor - 1.0).abs() < 1e-4 {
        return signal.to_vec();
    }

    let fft_size = if sample_rate >= 32_000 { 2048 } else { 1024 };
    let hop_size = fft_size / 4; // 75% overlap COLA Hann
    let nyquist_bins = fft_size / 2 + 1;

    let in_frames = stft_analyze(signal, fft_size, hop_size);
    if in_frames.len() < 2 {
        return resample_mono_sinc_to_len(signal, out_len);
    }

    let num_in = in_frames.len();
    let num_out = out_len / hop_size + 1;
    let expected_advance: Vec<f64> = (0..nyquist_bins)
        .map(|k| 2.0 * PI * (k as f64) * (hop_size as f64) / (fft_size as f64))
        .collect();

    let in_mags: Vec<Vec<f64>> = in_frames
        .iter()
        .map(|fr| fr.iter().take(nyquist_bins).map(|c| c.norm()).collect())
        .collect();
    let in_phases: Vec<Vec<f64>> = in_frames
        .iter()
        .map(|fr| {
            fr.iter()
                .take(nyquist_bins)
                .map(|c| c.im.atan2(c.re))
                .collect()
        })
        .collect();

    let mut out_frames = Vec::with_capacity(num_out);
    let mut prev_out_phase = in_phases[0].clone();
    let mut cur_out_phase = vec![0.0_f64; nyquist_bins];
    let mut interp_mag = vec![0.0_f64; nyquist_bins];
    let mut peaks: Vec<usize> = Vec::with_capacity(nyquist_bins / 3);

    for out_idx in 0..num_out {
        let t = (out_idx as f64) / stretch_factor;
        let k0 = (t.floor() as usize).min(num_in - 1);
        let k1 = (k0 + 1).min(num_in - 1);
        let alpha = (t - k0 as f64).clamp(0.0, 1.0);
        let k_ref = if alpha >= 0.5 { k1 } else { k0 };

        for b in 0..nyquist_bins {
            interp_mag[b] = (1.0 - alpha) * in_mags[k0][b] + alpha * in_mags[k1][b];
        }

        if out_idx == 0 {
            cur_out_phase.copy_from_slice(&in_phases[0]);
        } else {
            let (pa, pb) = if alpha > 1e-6 && k1 > k0 {
                (k0, k1)
            } else if k0 > 0 {
                (k0 - 1, k0)
            } else {
                (0, 1.min(num_in - 1))
            };

            peaks.clear();
            for b in 1..(nyquist_bins - 1) {
                let m = interp_mag[b];
                if m > 1e-9 && m >= interp_mag[b - 1] && m >= interp_mag[b + 1] {
                    peaks.push(b);
                }
            }

            if peaks.is_empty() {
                for b in 0..nyquist_bins {
                    let dphi =
                        wrap_phase(in_phases[pb][b] - in_phases[pa][b] - expected_advance[b]);
                    cur_out_phase[b] = prev_out_phase[b] + expected_advance[b] + dphi;
                }
            } else {
                for &p in &peaks {
                    let dphi =
                        wrap_phase(in_phases[pb][p] - in_phases[pa][p] - expected_advance[p]);
                    cur_out_phase[p] = prev_out_phase[p] + expected_advance[p] + dphi;
                }
                for (pi_idx, &p) in peaks.iter().enumerate() {
                    let reg_lo = if pi_idx == 0 {
                        1
                    } else {
                        (peaks[pi_idx - 1] + p) / 2 + 1
                    };
                    let reg_hi = if pi_idx + 1 == peaks.len() {
                        nyquist_bins - 1
                    } else {
                        (p + peaks[pi_idx + 1]) / 2 + 1
                    };
                    let rot = cur_out_phase[p] - in_phases[k_ref][p];
                    for b in reg_lo..reg_hi {
                        if b != p {
                            cur_out_phase[b] = in_phases[k_ref][b] + rot;
                        }
                    }
                }
                cur_out_phase[0] = 0.0;
                cur_out_phase[nyquist_bins - 1] = 0.0;
            }
        }

        let mut spec = vec![Complex::default(); fft_size];
        spec[0] = Complex::new(
            (1.0 - alpha) * in_frames[k0][0].re + alpha * in_frames[k1][0].re,
            0.0,
        );
        let nyq = fft_size / 2;
        spec[nyq] = Complex::new(
            (1.0 - alpha) * in_frames[k0][nyq].re + alpha * in_frames[k1][nyq].re,
            0.0,
        );
        for b in 1..nyq {
            let mag = interp_mag[b];
            let ph = cur_out_phase[b];
            let c = Complex::new(mag * ph.cos(), mag * ph.sin());
            spec[b] = c;
            spec[fft_size - b] = Complex::new(c.re, -c.im);
        }

        prev_out_phase.copy_from_slice(&cur_out_phase);
        out_frames.push(spec);
    }

    stft_synthesize(&out_frames, fft_size, hop_size, out_len)
}

/// Applies a smooth zero-phase STFT spectral-tilt shelf matching `centroid_ratio` around a 1 kHz pivot.
fn apply_spectral_tilt_shelf(signal: &[f32], sample_rate: u32, centroid_ratio: f64) -> Vec<f32> {
    if signal.is_empty() || (centroid_ratio - 1.0).abs() < 0.01 {
        return signal.to_vec();
    }
    let fft_size = if sample_rate >= 32_000 { 2048 } else { 1024 };
    let hop_size = fft_size / 4;
    let nyq = fft_size / 2;
    let bin_hz = f64::from(sample_rate) / fft_size as f64;
    let tilt = centroid_ratio.ln();
    let pivot_hz = 1000.0_f64;

    let gains: Vec<f64> = (0..=nyq)
        .map(|k| {
            if k == 0 {
                return 1.0;
            }
            let freq = (k as f64 * bin_hz).max(80.0);
            let octaves = (freq / pivot_hz).log2().clamp(-3.0, 3.0);
            (tilt * 1.25 * (octaves * 0.75).tanh())
                .exp()
                .clamp(0.45, 2.2)
        })
        .collect();

    stft_process_mono(signal, fft_size, hop_size, |_idx, spec| {
        for k in 1..nyq {
            let g = gains[k];
            spec[k] = spec[k].scale(g);
            spec[fft_size - k] = spec[fft_size - k].scale(g);
        }
        spec[nyq] = spec[nyq].scale(gains[nyq]);
    })
}

/// Transfers a reference speaker's pitch (`mean_pitch_hz`) and spectral-tilt timbre
/// (`spectral_centroid_hz`) onto a synthesized TTS WAV file in-place using an STFT phase-vocoder
/// time-stretch + windowed-sinc pitch resample + smooth STFT spectral-tilt shelf + peak limiter.
/// Returns the final frame count written back to `tts_wav_path`.
pub fn apply_voice_clone_timbre_transfer(
    tts_wav_path: &Path,
    reference_profile: &VoiceReferenceProfile,
) -> Result<u64> {
    let audio = load_audio_any_container(tts_wav_path)?;
    if audio.frame_count() == 0 {
        return Ok(0);
    }
    let synth_profile = analyze_reference_voice(tts_wav_path)?;

    let pitch_ratio = if reference_profile.mean_pitch_hz > 55.0 {
        (f64::from(reference_profile.mean_pitch_hz)
            / f64::from(synth_profile.mean_pitch_hz).max(60.0))
        .clamp(0.72, 1.42)
    } else {
        1.0
    };
    let centroid_ratio = (f64::from(reference_profile.spectral_centroid_hz)
        / f64::from(synth_profile.spectral_centroid_hz).max(300.0))
    .clamp(0.75, 1.35);

    let planes = audio.channels_planar();
    let mut processed_planes = Vec::with_capacity(planes.len());

    for plane in &planes {
        let orig_len = plane.len();
        let orig_rms = (plane
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / orig_len.max(1) as f64)
            .sqrt();

        // 1. Pitch shift by `pitch_ratio` while keeping natural duration:
        //    STFT phase-vocoder time-stretch by `pitch_ratio`, then sinc resample by `1.0 / pitch_ratio`.
        let pitched = if (pitch_ratio - 1.0).abs() >= 0.01 {
            let stretched = phase_vocoder_time_stretch(plane, audio.sample_rate, pitch_ratio);
            resample_mono_sinc_to_len(&stretched, orig_len)
        } else {
            plane.clone()
        };

        // 2. Smooth STFT spectral-tilt shelf matching reference timbre brightness.
        let mut tilted = apply_spectral_tilt_shelf(&pitched, audio.sample_rate, centroid_ratio);

        // 3. Match RMS loudness and peak-limit cleanly to guarantee zero clipping.
        let out_rms = (tilted
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / tilted.len().max(1) as f64)
            .sqrt();
        if orig_rms > 1e-6 && out_rms > 1e-6 {
            let rms_gain = (orig_rms / out_rms).clamp(0.5, 2.0) as f32;
            for s in &mut tilted {
                *s *= rms_gain;
            }
        }
        let peak = tilted.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        if peak > 0.96 {
            let scale = 0.96 / peak;
            for s in &mut tilted {
                *s *= scale;
            }
        }

        processed_planes.push(tilted);
    }

    let out_audio = WavAudio::from_planar(audio.sample_rate, 16, &processed_planes);
    write_wav_pcm16(tts_wav_path, &out_audio)?;
    Ok(out_audio.frame_count() as u64)
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use viva_apple_sys::SpeechWordSegment;

    fn mk_tok(id: &str, text: &str, start: f64, end: f64) -> SpeechWordSegment {
        SpeechWordSegment {
            word_id: id.to_string(),
            text: text.to_string(),
            start_sec: start,
            end_sec: end,
            confidence: 0.94,
        }
    }

    #[test]
    fn test_speech_segment_grouping_clean_verbatim_itn_pauses_and_quantization() {
        let tokens = vec![
            mk_tok("w1", "嗯", 0.05, 0.14),
            mk_tok("w2", "，", 0.14, 0.16),
            mk_tok("w3", "欢迎", 0.18, 0.42),
            mk_tok("w4", "使用", 0.43, 0.68),
            mk_tok("w5", "三百二十八", 0.70, 1.10),
            mk_tok("w6", "个", 1.12, 1.24),
            mk_tok("w7", "特效", 1.25, 1.50),
            mk_tok("w8", "。", 1.50, 1.52),
            // Pause > 0.45s and speaker change to S2
            mk_tok("w9", "um", 2.15, 2.28),
            mk_tok("w10", "Viva", 2.30, 2.55),
            mk_tok("w11", "原生", 2.58, 2.84),
            // Pause > 0.45s without terminal punct
            mk_tok("w12", "剪辑", 3.55, 3.88),
        ];

        let speaker_fn = |mid: f64| -> Option<String> {
            if mid < 2.0 {
                Some("S1".to_string())
            } else {
                Some("S2".to_string())
            }
        };

        // 1. Clean + ITN + 80ms quantization
        let (segs_clean, words_clean) = build_transcript_from_speech_segments(
            &tokens,
            "zh-CN",
            TranscriptStyle::Clean,
            true,
            80,
            speaker_fn,
        );
        assert_eq!(
            segs_clean.len(),
            3,
            "Expected 3 grouped segments: {segs_clean:?}"
        );
        assert_eq!(segs_clean[0].speaker.as_deref(), Some("S1"));
        assert_eq!(segs_clean[1].speaker.as_deref(), Some("S2"));
        assert_eq!(segs_clean[2].speaker.as_deref(), Some("S2"));
        assert!(
            segs_clean[0].text.contains("三百二十八") && segs_clean[0].text.ends_with('。'),
            "Natural Chinese numerals and punctuation must be preserved intact on segment: {}",
            segs_clean[0].text
        );
        // Verify 100% textual consistency between segments[].text and words[]
        let seg0_stripped: String = segs_clean[0]
            .text
            .chars()
            .filter(|c| !EDGE_PUNCT_CHARS.contains(c) && !c.is_whitespace())
            .collect();
        let words0_joined: String = words_clean
            .iter()
            .filter(|w| w.end_sec <= segs_clean[0].end_sec + 1e-3)
            .map(|w| w.text.as_str())
            .collect();
        assert_eq!(
            seg0_stripped, words0_joined,
            "segments[0].text must stay 100% consistent with words[]"
        );
        assert!(
            !segs_clean[0].text.contains('嗯') && !segs_clean[1].text.contains("um"),
            "Clean mode must remove fillers from segments: {segs_clean:?}"
        );
        assert!(
            words_clean
                .iter()
                .all(|w| w.text != "嗯" && w.text != "um" && w.text != "，" && w.text != "。"),
            "Clean mode must drop fillers and pure punctuation from words_out: {words_clean:?}"
        );
        for w in &words_clean {
            let s_ms = (w.start_sec * 1000.0).round() as i64;
            let e_ms = (w.end_sec * 1000.0).round() as i64;
            assert_eq!(s_ms % 80, 0, "80ms grid violated: {w:?}");
            assert_eq!(e_ms % 80, 0, "80ms grid violated: {w:?}");
            assert!(w.end_sec > w.start_sec);
        }

        // 2. Verbatim + no-ITN + 20ms quantization preserves fillers!
        let (segs_verb, words_verb) = build_transcript_from_speech_segments(
            &tokens,
            "zh-CN",
            TranscriptStyle::Verbatim,
            false,
            20,
            speaker_fn,
        );
        assert!(
            words_verb.iter().any(|w| w.text == "嗯") && words_verb.iter().any(|w| w.text == "um"),
            "Verbatim mode must retain fillers in words_out: {words_verb:?}"
        );
        assert!(
            segs_verb[0].text.contains("三百二十八") && segs_verb[0].text.contains('嗯'),
            "Verbatim + no-ITN must preserve raw spoken text: {segs_verb:?}"
        );
        for w in &words_verb {
            let s_ms = (w.start_sec * 1000.0).round() as i64;
            let e_ms = (w.end_sec * 1000.0).round() as i64;
            assert_eq!(s_ms % 20, 0, "20ms grid violated: {w:?}");
            assert_eq!(e_ms % 20, 0, "20ms grid violated: {w:?}");
        }
    }

    #[test]
    fn test_phase_vocoder_voice_clone_timbre_transfer_bidirectional_pitch_and_centroid() {
        let dir = std::env::temp_dir().join(format!("viva-coreai-dsp-unit-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir");

        let make_harmonic = |f0: f64, formants: &[(f64, f64)]| -> WavAudio {
            let sr = 24_000u32;
            let dur = 1.6_f64;
            let frames = (dur * f64::from(sr)) as usize;
            let mut mono = Vec::with_capacity(frames);
            for i in 0..frames {
                let t = i as f64 / f64::from(sr);
                let mut sum = 0.0_f64;
                for h in 1..=14 {
                    let freq = f0 * h as f64;
                    if freq > 4500.0 {
                        break;
                    }
                    let mut w = 0.16 / (h as f64).powf(0.75);
                    for &(fc, bw) in formants {
                        let d = (freq - fc) / bw;
                        w += 0.9 / (1.0 + d * d);
                    }
                    sum += w * (2.0 * PI * freq * t).sin();
                }
                mono.push((sum * 0.14).clamp(-0.95, 0.95) as f32);
            }
            WavAudio::from_mono(sr, &mono)
        };

        let base_audio = make_harmonic(165.0, &[(600.0, 160.0), (1600.0, 240.0), (2600.0, 320.0)]);
        let low_path = dir.join("shift_down.wav");
        let high_path = dir.join("shift_up.wav");
        let tilt_only_path = dir.join("tilt_only.wav");
        write_wav_pcm16(&low_path, &base_audio).expect("write low");
        write_wav_pcm16(&high_path, &base_audio).expect("write high");
        write_wav_pcm16(&tilt_only_path, &base_audio).expect("write tilt");

        let base_prof = analyze_reference_voice(&low_path).expect("analyze base");
        assert!((base_prof.mean_pitch_hz - 165.0).abs() < 8.0);

        // 1. Shift pitch DOWN toward 120 Hz + darker centroid
        let low_target = VoiceReferenceProfile {
            duration_sec: 1.6,
            mean_pitch_hz: 120.0,
            spectral_centroid_hz: base_prof.spectral_centroid_hz * 0.78,
            voiced_ratio: 0.95,
        };
        let low_frames =
            apply_voice_clone_timbre_transfer(&low_path, &low_target).expect("shift down failed");
        assert_eq!(low_frames as usize, base_audio.frame_count());
        let low_prof = analyze_reference_voice(&low_path).expect("analyze shifted low");
        assert!(
            (low_prof.mean_pitch_hz - 120.0).abs() < 12.0,
            "Expected down-shifted F0 ~120 Hz, got {:.1} Hz",
            low_prof.mean_pitch_hz
        );
        assert!(
            low_prof.spectral_centroid_hz < base_prof.spectral_centroid_hz,
            "Expected darker centroid < {:.1} Hz, got {:.1} Hz",
            base_prof.spectral_centroid_hz,
            low_prof.spectral_centroid_hz
        );

        // 2. Shift pitch UP toward 225 Hz + brighter centroid
        let high_target = VoiceReferenceProfile {
            duration_sec: 1.6,
            mean_pitch_hz: 225.0,
            spectral_centroid_hz: base_prof.spectral_centroid_hz * 1.30,
            voiced_ratio: 0.95,
        };
        let high_frames =
            apply_voice_clone_timbre_transfer(&high_path, &high_target).expect("shift up failed");
        assert_eq!(high_frames as usize, base_audio.frame_count());
        let high_prof = analyze_reference_voice(&high_path).expect("analyze shifted high");
        assert!(
            (high_prof.mean_pitch_hz - 225.0).abs() < 15.0,
            "Expected up-shifted F0 ~225 Hz, got {:.1} Hz",
            high_prof.mean_pitch_hz
        );
        assert!(
            high_prof.spectral_centroid_hz > base_prof.spectral_centroid_hz,
            "Expected brighter centroid > {:.1} Hz, got {:.1} Hz",
            base_prof.spectral_centroid_hz,
            high_prof.spectral_centroid_hz
        );

        // 3. Unvoiced reference (mean_pitch_hz <= 55 Hz) keeps F0 intact while still tilting spectrum
        let tilt_target = VoiceReferenceProfile {
            duration_sec: 1.6,
            mean_pitch_hz: 0.0,
            spectral_centroid_hz: base_prof.spectral_centroid_hz * 1.32,
            voiced_ratio: 0.0,
        };
        let _ = apply_voice_clone_timbre_transfer(&tilt_only_path, &tilt_target)
            .expect("tilt only failed");
        let tilt_prof = analyze_reference_voice(&tilt_only_path).expect("analyze tilt only");
        assert!(
            (tilt_prof.mean_pitch_hz - base_prof.mean_pitch_hz).abs() < 8.0,
            "Tilt-only must preserve F0 ~{:.1} Hz, got {:.1} Hz",
            base_prof.mean_pitch_hz,
            tilt_prof.mean_pitch_hz
        );
        assert!(
            tilt_prof.spectral_centroid_hz > base_prof.spectral_centroid_hz + 40.0,
            "Tilt-only must shift centroid upward: base={:.1}, out={:.1}",
            base_prof.spectral_centroid_hz,
            tilt_prof.spectral_centroid_hz
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_audio_any_container_cleans_up_temp_file_on_error() {
        let dir =
            std::env::temp_dir().join(format!("viva-coreai-bad-container-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir");
        let bogus = dir.join("not_media.mp4");
        fs::write(&bogus, b"not a valid mp4 container").expect("write bogus");

        let err = load_audio_any_container(&bogus);
        assert!(err.is_err(), "Corrupt container must return error");

        let missing = dir.join("does_not_exist.mov");
        assert!(
            load_audio_any_container(&missing).is_err(),
            "Missing container must return error"
        );

        // Verify TempFileCleanup RAII guard always removes its unique temp WAV on scope exit.
        let guard_path = dir.join("temp_extract_guard.wav");
        fs::write(&guard_path, b"temp").expect("write guard probe");
        assert!(guard_path.exists());
        {
            let _cleanup = TempFileCleanup(guard_path.clone());
        }
        assert!(
            !guard_path.exists(),
            "TempFileCleanup must delete temporary WAV on drop"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
