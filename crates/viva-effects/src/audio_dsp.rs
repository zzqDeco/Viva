//! Real-time 15-Node Audio DSP Engine (Biquad EQ, Dynamics, Schroeder Reverb, Modulation & Routing).
//!
//! All 15 `builtin.*@1` audio effects execute deterministic, sample-rate-accurate DSP without
//! heap allocation in inner per-sample loops.

use crate::processor::{num, str_param};
use std::f32::consts::{FRAC_PI_2, TAU};
use viva_timeline::EffectInstance;

/// Direct Form II Transposed stereo biquad filter (RBJ Audio EQ Cookbook).
#[derive(Debug, Clone, Copy)]
struct StereoBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
}

impl StereoBiquad {
    fn from_normalized(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        let inv = if a0.abs() > 1e-12 { 1.0 / a0 } else { 1.0 };
        Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    fn low_shelf(sr: f32, freq_hz: f32, gain_db: f32, slope: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0
            * 0.5
            * ((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0)
                .max(1e-6)
                .sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn high_shelf(sr: f32, freq_hz: f32, gain_db: f32, slope: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0
            * 0.5
            * ((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0)
                .max(1e-6)
                .sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn peaking(sr: f32, freq_hz: f32, gain_db: f32, q: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn low_pass(sr: f32, freq_hz: f32, q: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn high_pass(sr: f32, freq_hz: f32, q: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));

        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn band_pass(sr: f32, freq_hz: f32, q: f32) -> Self {
        let f = freq_hz.clamp(20.0, sr * 0.45);
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));

        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    #[inline]
    fn process_sample(&mut self, ch: usize, x: f32) -> f32 {
        let y = self.b0 * x + self.z1[ch];
        self.z1[ch] = self.b1 * x - self.a1 * y + self.z2[ch];
        self.z2[ch] = self.b2 * x - self.a2 * y;
        y
    }

    #[inline]
    fn process_stereo(&mut self, frame: [f32; 2]) -> [f32; 2] {
        [
            self.process_sample(0, frame[0]),
            self.process_sample(1, frame[1]),
        ]
    }
}

/// Damped feedback comb filter (Freeverb / Schroeder architecture).
struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; delay_samples.max(1)],
            idx: 0,
            filter_store: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let out = self.buf[self.idx];
        self.filter_store = out * damp2 + self.filter_store * damp1;
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Schroeder allpass diffuser filter.
struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; delay_samples.max(1)],
            idx: 0,
        }
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32) -> f32 {
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        self.buf[self.idx] = input + buf_out * feedback;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        out
    }
}

/// Returns true if `slug` is one of the 15 supported built-in Audio DSP effects.
pub fn is_supported_audio_slug(slug: &str) -> bool {
    matches!(
        slug,
        "audio-compressor"
            | "audio-deesser"
            | "audio-delay"
            | "audio-distortion"
            | "audio-flanger"
            | "audio-gate"
            | "audio-modulator"
            | "audio-pulse"
            | "audio-reverb"
            | "audio-reverse"
            | "audio-tone"
            | "bass-treble"
            | "high-low-pass"
            | "parametric-eq"
            | "stereo-mixer"
    )
}

/// Executes any of Viva's 15 built-in Audio DSP effects on stereo interleaved float32 PCM frames.
pub fn apply_audio_effect(samples_lr: &mut [[f32; 2]], sample_rate: u32, fx: &EffectInstance) {
    if !fx.enabled || samples_lr.is_empty() {
        return;
    }
    let slug = fx
        .effect_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(&fx.effect_type);
    let p = &fx.params;
    let sr = sample_rate.max(8000) as f32;

    match slug {
        // 1. Reverse
        "audio-reverse" => {
            samples_lr.reverse();
        }

        // 2. Soft-Knee Feed-Forward Stereo Compressor
        "audio-compressor" => {
            let thresh_db = num(p, "threshold_db", -18.0) as f32;
            let ratio = (num(p, "ratio", 4.0) as f32).max(1.0);
            let attack_ms = (num(p, "attack_ms", 10.0) as f32).clamp(0.1, 500.0);
            let release_ms = (num(p, "release_ms", 120.0) as f32).clamp(5.0, 4000.0);
            let makeup = 10.0_f32.powf(num(p, "makeup_db", 3.0) as f32 / 20.0);
            let knee_db = (num(p, "knee_db", 4.0) as f32).clamp(0.0, 24.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            let att_coeff = (-1.0 / (attack_ms * 0.001 * sr)).exp();
            let rel_coeff = (-1.0 / (release_ms * 0.001 * sr)).exp();
            let mut env_db = -96.0_f32;

            for frame in samples_lr.iter_mut() {
                let peak = frame[0].abs().max(frame[1].abs()).max(1e-6);
                let in_db = 20.0 * peak.log10();
                let coeff = if in_db > env_db { att_coeff } else { rel_coeff };
                env_db = coeff * env_db + (1.0 - coeff) * in_db;

                let over = env_db - thresh_db;
                let gr_db = if knee_db > 0.01 && over.abs() < knee_db * 0.5 {
                    let x = over + knee_db * 0.5;
                    (1.0 / ratio - 1.0) * (x * x) / (2.0 * knee_db)
                } else if over > 0.0 {
                    over * (1.0 / ratio - 1.0)
                } else {
                    0.0
                };
                let gain = 10.0_f32.powf(gr_db / 20.0) * makeup;
                for s in frame.iter_mut() {
                    let wet = (*s * gain).clamp(-1.0, 1.0);
                    *s = (*s * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 3. Split-Band Sibilance De-Esser
        "audio-deesser" => {
            let freq = (num(p, "frequency_hz", 6500.0) as f32).clamp(2000.0, sr * 0.44);
            let thresh_db = num(p, "threshold_db", -20.0) as f32;
            let max_cut_db = (num(p, "amount", 6.0) as f32).abs().clamp(0.5, 24.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            let mut sidechain_bp = StereoBiquad::band_pass(sr, freq, 2.0);
            let mut sibilance_bp = StereoBiquad::band_pass(sr, freq, 1.4);
            let att = (-1.0 / (0.002 * sr)).exp();
            let rel = (-1.0 / (0.045 * sr)).exp();
            let mut env = 0.0_f32;

            for frame in samples_lr.iter_mut() {
                let sc = sidechain_bp.process_stereo(*frame);
                let sib = sibilance_bp.process_stereo(*frame);
                let level = sc[0].abs().max(sc[1].abs()).max(1e-6);
                let coeff = if level > env { att } else { rel };
                env = coeff * env + (1.0 - coeff) * level;
                let env_db = 20.0 * env.max(1e-6).log10();

                let reduction = if env_db > thresh_db {
                    let cut_db = ((env_db - thresh_db) * 0.75).min(max_cut_db);
                    1.0 - 10.0_f32.powf(-cut_db / 20.0)
                } else {
                    0.0
                };
                for ch in 0..2 {
                    let wet = frame[ch] - sib[ch] * reduction;
                    frame[ch] = (frame[ch] * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 4. Stereo Circular-Buffer Feedback Delay with Tone Damping
        "audio-delay" => {
            let delay_ms = (num(p, "delay_ms", 240.0) as f32).clamp(1.0, 2000.0);
            let feedback = (num(p, "feedback", 0.38) as f32).clamp(0.0, 0.92);
            let mix = (num(p, "mix", 0.35) as f32).clamp(0.0, 1.0);
            let damp_hz = (num(p, "frequency_hz", 5500.0) as f32).clamp(200.0, sr * 0.44);

            let delay_samples =
                ((delay_ms * 0.001 * sr).round() as usize).clamp(1, sr as usize * 2);
            let mut buf = vec![[0.0_f32; 2]; delay_samples];
            let mut lp = StereoBiquad::low_pass(sr, damp_hz, 0.707);
            let mut idx = 0usize;

            for frame in samples_lr.iter_mut() {
                let delayed = buf[idx];
                let damped = lp.process_stereo(delayed);
                let dry = *frame;
                buf[idx] = [
                    (dry[0] + damped[0] * feedback).clamp(-2.0, 2.0),
                    (dry[1] + damped[1] * feedback).clamp(-2.0, 2.0),
                ];
                idx += 1;
                if idx >= delay_samples {
                    idx = 0;
                }
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + delayed[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 5. Soft-Clip Tanh Overdrive Distortion
        "audio-distortion" => {
            let amount = num(p, "amount", 6.0) as f32;
            let drive =
                (num(p, "drive", (1.0 + amount.abs() * 0.65) as f64) as f32).clamp(1.0, 30.0);
            let tone_hz = (num(p, "frequency_hz", 6500.0) as f32).clamp(400.0, sr * 0.44);
            let mix = (num(p, "mix", 0.75) as f32).clamp(0.0, 1.0);
            let norm = drive.tanh().max(1e-4);
            let mut tone = StereoBiquad::low_pass(sr, tone_hz, 0.707);

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let shaped = [
                    ((dry[0] * drive + 0.08 * dry[0] * dry[0]).tanh()) / norm,
                    ((dry[1] * drive + 0.08 * dry[1] * dry[1]).tanh()) / norm,
                ];
                let filtered = tone.process_stereo(shaped);
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + filtered[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 6. Modulated Quadrature Stereo Flanger
        "audio-flanger" => {
            let rate_hz = (num(p, "rate_hz", 0.45) as f32).clamp(0.05, 12.0);
            let depth_ms = (num(p, "depth_ms", 3.5) as f32).clamp(0.2, 12.0);
            let feedback = (num(p, "feedback", 0.45) as f32).clamp(-0.85, 0.85);
            let mix = (num(p, "mix", 0.5) as f32).clamp(0.0, 1.0);

            let max_delay = ((depth_ms * 2.5 * 0.001 * sr).ceil() as usize).max(16) + 4;
            let mut buf = vec![[0.0_f32; 2]; max_delay];
            let mut write_idx = 0usize;
            let mut phase = 0.0_f32;
            let phase_inc = TAU * rate_hz / sr;
            let base_delay = (0.001 * sr).max(1.0);
            let sweep = (depth_ms * 0.001 * sr).min((max_delay - 3) as f32);

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let mut wet = [0.0_f32; 2];
                for ch in 0..2 {
                    let lfo = 0.5 + 0.5 * (phase + if ch == 1 { FRAC_PI_2 } else { 0.0 }).sin();
                    let d = (base_delay + lfo * sweep).clamp(1.0, (max_delay - 2) as f32);
                    let d_floor = d.floor() as usize;
                    let frac = d - d_floor as f32;
                    let i0 = (write_idx + max_delay - d_floor) % max_delay;
                    let i1 = (i0 + max_delay - 1) % max_delay;
                    let delayed = buf[i0][ch] * (1.0 - frac) + buf[i1][ch] * frac;
                    buf[write_idx][ch] = (dry[ch] + delayed * feedback).clamp(-2.0, 2.0);
                    wet[ch] = delayed;
                }
                write_idx += 1;
                if write_idx >= max_delay {
                    write_idx = 0;
                }
                phase = (phase + phase_inc) % TAU;
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + wet[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 7. Hysteresis Noise Gate
        "audio-gate" => {
            let open_db = num(p, "threshold_db", -36.0) as f32;
            let hyst_db = (num(p, "hysteresis_db", 4.0) as f32).clamp(0.5, 18.0);
            let close_db = open_db - hyst_db;
            let attack_ms = (num(p, "attack_ms", 2.0) as f32).clamp(0.1, 100.0);
            let hold_ms = (num(p, "hold_ms", 25.0) as f32).clamp(0.0, 500.0);
            let release_ms = (num(p, "release_ms", 80.0) as f32).clamp(5.0, 2000.0);
            let floor_gain =
                10.0_f32.powf((num(p, "floor_db", -60.0) as f32).clamp(-96.0, 0.0) / 20.0);

            let att = (-1.0 / (attack_ms * 0.001 * sr)).exp();
            let rel = (-1.0 / (release_ms * 0.001 * sr)).exp();
            let hold_samples = (hold_ms * 0.001 * sr).round() as usize;

            let mut is_open = false;
            let mut hold_left = 0usize;
            let mut gain = floor_gain;

            for frame in samples_lr.iter_mut() {
                let peak = frame[0].abs().max(frame[1].abs()).max(1e-6);
                let db = 20.0 * peak.log10();
                if is_open {
                    if db < close_db {
                        if hold_left > 0 {
                            hold_left -= 1;
                        } else {
                            is_open = false;
                        }
                    } else {
                        hold_left = hold_samples;
                    }
                } else if db >= open_db {
                    is_open = true;
                    hold_left = hold_samples;
                }
                let target = if is_open { 1.0 } else { floor_gain };
                let coeff = if target > gain { att } else { rel };
                gain = coeff * gain + (1.0 - coeff) * target;
                frame[0] = (frame[0] * gain).clamp(-1.0, 1.0);
                frame[1] = (frame[1] * gain).clamp(-1.0, 1.0);
            }
        }

        // 8. Ring / AM Modulator
        "audio-modulator" => {
            let freq_hz = (num(p, "frequency_hz", 120.0) as f32).clamp(0.5, sr * 0.4);
            let depth = (num(p, "depth", 0.85) as f32).clamp(0.0, 1.0);
            let mix = (num(p, "mix", 0.8) as f32).clamp(0.0, 1.0);
            let am_mode = str_param(p, "mode", "ring") == "am";
            let mut phase = 0.0_f32;
            let inc = TAU * freq_hz / sr;

            for frame in samples_lr.iter_mut() {
                let osc = phase.sin();
                let mod_factor = if am_mode {
                    1.0 - depth * 0.5 * (1.0 - osc)
                } else {
                    (1.0 - depth) + depth * osc
                };
                for s in frame.iter_mut() {
                    let wet = *s * mod_factor;
                    *s = (*s * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
                phase = (phase + inc) % TAU;
            }
        }

        // 9. Rhythmic Audio Pulse Chopper (Anti-Click Smoothed)
        "audio-pulse" => {
            let rate_hz = (num(p, "rate_hz", 6.0) as f32).clamp(0.25, 40.0);
            let duty = (num(p, "duty", 0.5) as f32).clamp(0.05, 0.95);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);
            let smooth = (-1.0 / (0.004 * sr)).exp();
            let mut phase = 0.0_f32;
            let inc = rate_hz / sr;
            let mut env = 1.0_f32;

            for frame in samples_lr.iter_mut() {
                let target = if phase < duty { 1.0 } else { 0.05 };
                env = smooth * env + (1.0 - smooth) * target;
                for s in frame.iter_mut() {
                    let wet = *s * env;
                    *s = (*s * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
                phase += inc;
                if phase >= 1.0 {
                    phase -= 1.0;
                }
            }
        }

        // 10. Schroeder / Freeverb Stereo Reverb (4 Comb + 2 Allpass per channel)
        "audio-reverb" => {
            let room_size = (num(p, "room_size", 0.45) as f32).clamp(0.0, 1.0);
            let damping = (num(p, "damping", 0.5) as f32).clamp(0.0, 1.0);
            let mix = (num(p, "mix", 0.22) as f32).clamp(0.0, 1.0);

            let feedback = 0.70 + room_size * 0.26;
            let damp1 = damping * 0.45;
            let damp2 = 1.0 - damp1;
            let scale = sr / 44100.0;
            let comb_lens_l = [1116, 1188, 1277, 1356];
            let comb_lens_r = [1139, 1211, 1300, 1379];
            let ap_lens_l = [556, 441];
            let ap_lens_r = [579, 464];

            let mut combs_l: [CombFilter; 4] =
                comb_lens_l.map(|n| CombFilter::new((n as f32 * scale).round() as usize));
            let mut combs_r: [CombFilter; 4] =
                comb_lens_r.map(|n| CombFilter::new((n as f32 * scale).round() as usize));
            let mut aps_l: [AllpassFilter; 2] =
                ap_lens_l.map(|n| AllpassFilter::new((n as f32 * scale).round() as usize));
            let mut aps_r: [AllpassFilter; 2] =
                ap_lens_r.map(|n| AllpassFilter::new((n as f32 * scale).round() as usize));

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let mono_in = (dry[0] + dry[1]) * 0.15;

                let mut out_l = 0.0_f32;
                let mut out_r = 0.0_f32;
                for i in 0..4 {
                    out_l += combs_l[i].process(mono_in, feedback, damp1, damp2);
                    out_r += combs_r[i].process(mono_in, feedback, damp1, damp2);
                }
                for i in 0..2 {
                    out_l = aps_l[i].process(out_l, 0.5);
                    out_r = aps_r[i].process(out_r, 0.5);
                }

                frame[0] = (dry[0] * (1.0 - mix) + out_l * mix).clamp(-1.0, 1.0);
                frame[1] = (dry[1] * (1.0 - mix) + out_r * mix).clamp(-1.0, 1.0);
            }
        }

        // 11. Precision Audio Tone Oscillator
        "audio-tone" => {
            let freq_hz = (num(p, "frequency_hz", 440.0) as f32).clamp(20.0, sr * 0.45);
            let level = 10.0_f32.powf((num(p, "level_db", -12.0) as f32).clamp(-60.0, 0.0) / 20.0);
            let mix = (num(p, "mix", 0.5) as f32).clamp(0.0, 1.0);
            let wave = str_param(p, "waveform", "sine");
            let mut phase = 0.0_f32;
            let inc = freq_hz / sr;

            for frame in samples_lr.iter_mut() {
                let osc = match wave {
                    "square" => {
                        if phase < 0.5 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    "sawtooth" => 2.0 * phase - 1.0,
                    "triangle" => 1.0 - 4.0 * (phase - 0.5).abs(),
                    _ => (TAU * phase).sin(),
                } * level;
                for s in frame.iter_mut() {
                    *s = (*s * (1.0 - mix) + osc * mix).clamp(-1.0, 1.0);
                }
                phase += inc;
                if phase >= 1.0 {
                    phase -= 1.0;
                }
            }
        }

        // 12. Dual-Shelf Bass & Treble (RBJ Low Shelf + High Shelf)
        "bass-treble" => {
            let default_amt = num(p, "amount", 0.0) as f32;
            let bass_db = (num(p, "bass_db", default_amt as f64) as f32).clamp(-24.0, 24.0);
            let treble_db = (num(p, "treble_db", default_amt as f64) as f32).clamp(-24.0, 24.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            let mut low = StereoBiquad::low_shelf(sr, 200.0, bass_db, 0.85);
            let mut high = StereoBiquad::high_shelf(sr, 4000.0, treble_db, 0.85);
            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let wet = high.process_stereo(low.process_stereo(dry));
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + wet[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 13. Butterworth High-Pass / Low-Pass Filter
        "high-low-pass" => {
            let mode = str_param(p, "mode", "lowpass");
            let freq = (num(p, "frequency_hz", 1200.0) as f32).clamp(20.0, sr * 0.45);
            let q = (num(p, "q", std::f64::consts::FRAC_1_SQRT_2) as f32).clamp(0.3, 10.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            let mut f1 = if mode == "highpass" {
                StereoBiquad::high_pass(sr, freq, q)
            } else {
                StereoBiquad::low_pass(sr, freq, q)
            };
            let mut f2 = if mode == "bandpass" {
                Some(StereoBiquad::high_pass(
                    sr,
                    (num(p, "low_cut_hz", 120.0) as f32).clamp(20.0, freq * 0.9),
                    q,
                ))
            } else {
                None
            };

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let mut wet = f1.process_stereo(dry);
                if let Some(ref mut hp) = f2 {
                    wet = hp.process_stereo(wet);
                }
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + wet[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 14. 3-Band Parametric EQ (Low Shelf + Peaking Presence + High Shelf)
        "parametric-eq" => {
            let low_db = (num(p, "low_gain_db", 0.0) as f32).clamp(-24.0, 24.0);
            let mid_freq = (num(p, "presence_freq_hz", 3200.0) as f32).clamp(100.0, sr * 0.44);
            let mid_db = (num(p, "presence_cut_db", 0.0) as f32).clamp(-24.0, 24.0);
            let mid_q = (num(p, "q", 1.1) as f32).clamp(0.3, 12.0);
            let high_db = (num(p, "high_gain_db", 0.0) as f32).clamp(-24.0, 24.0);

            let mut low = StereoBiquad::low_shelf(sr, 180.0, low_db, 0.85);
            let mut mid = StereoBiquad::peaking(sr, mid_freq, mid_db, mid_q);
            let mut high = StereoBiquad::high_shelf(sr, 6500.0, high_db, 0.85);

            for frame in samples_lr.iter_mut() {
                let y = high.process_stereo(mid.process_stereo(low.process_stereo(*frame)));
                frame[0] = y[0].clamp(-1.0, 1.0);
                frame[1] = y[1].clamp(-1.0, 1.0);
            }
        }

        // 15. Stereo Mixer (Constant-Power Pan + Mid/Side Stereo Width + Gain)
        "stereo-mixer" => {
            let gain = 10.0_f32.powf((num(p, "amount", 0.0) as f32).clamp(-36.0, 24.0) / 20.0);
            let pan = (num(p, "pan", 0.0) as f32).clamp(-1.0, 1.0);
            let width = (num(p, "width", 1.0) as f32).clamp(0.0, 2.5);
            let theta = (pan + 1.0) * 0.5 * FRAC_PI_2;
            let pan_l = theta.cos() * std::f32::consts::SQRT_2;
            let pan_r = theta.sin() * std::f32::consts::SQRT_2;

            for frame in samples_lr.iter_mut() {
                let m = 0.5 * (frame[0] + frame[1]);
                let s = 0.5 * (frame[0] - frame[1]) * width;
                let l = (m + s) * pan_l * gain;
                let r = (m - s) * pan_r * gain;
                frame[0] = l.clamp(-1.0, 1.0);
                frame[1] = r.clamp(-1.0, 1.0);
            }
        }

        _ => {}
    }
}
