//! Real-time 15-Node Audio DSP Engine (Biquad EQ, Dynamics, Schroeder Reverb, Modulation & Routing).
//!
//! All 15 `builtin.*@1` audio effects execute deterministic, sample-rate-accurate DSP via
//! pre-allocated [`AudioDspState`] and [`process_audio_block_no_alloc`] with **zero heap
//! allocations** and **zero mutex locks** in real-time audio callbacks while preserving continuous
//! filter, delay, reverb, oscillator, and dynamics state across consecutive streaming blocks.

use crate::processor::{num, str_param};
use std::f32::consts::{FRAC_PI_2, TAU};
use viva_timeline::EffectInstance;

const COMB_LENS_L: [usize; 4] = [1116, 1188, 1277, 1356];
const COMB_LENS_R: [usize; 4] = [1139, 1211, 1300, 1379];
const AP_LENS_L: [usize; 2] = [556, 441];
const AP_LENS_R: [usize; 2] = [579, 464];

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
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    #[inline]
    fn set_normalized(&mut self, b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) {
        let inv = if a0.abs() > 1e-12 { 1.0 / a0 } else { 1.0 };
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
    }

    fn set_low_shelf(&mut self, sr: f32, freq_hz: f32, gain_db: f32, slope: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    fn set_high_shelf(&mut self, sr: f32, freq_hz: f32, gain_db: f32, slope: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    fn set_peaking(&mut self, sr: f32, freq_hz: f32, gain_db: f32, q: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    fn set_low_pass(&mut self, sr: f32, freq_hz: f32, q: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    fn set_high_pass(&mut self, sr: f32, freq_hz: f32, q: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
    }

    fn set_band_pass(&mut self, sr: f32, freq_hz: f32, q: f32) {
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
        self.set_normalized(b0, b1, b2, a0, a1, a2);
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

/// Damped feedback comb filter with fixed pre-allocated ring buffer (Freeverb / Schroeder architecture).
#[derive(Debug, Clone)]
struct CombFilter {
    buf: Vec<f32>,
    idx: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(max_delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; max_delay_samples.max(1)],
            idx: 0,
            filter_store: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
        self.filter_store = 0.0;
    }

    #[inline]
    fn process_with_len(
        &mut self,
        input: f32,
        active_len: usize,
        feedback: f32,
        damp1: f32,
        damp2: f32,
    ) -> f32 {
        let len = active_len.clamp(1, self.buf.len());
        if self.idx >= len {
            self.idx = 0;
        }
        let out = self.buf[self.idx];
        self.filter_store = out * damp2 + self.filter_store * damp1;
        self.buf[self.idx] = input + self.filter_store * feedback;
        self.idx += 1;
        if self.idx >= len {
            self.idx = 0;
        }
        out
    }
}

/// Schroeder allpass diffuser filter with fixed pre-allocated ring buffer.
#[derive(Debug, Clone)]
struct AllpassFilter {
    buf: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(max_delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; max_delay_samples.max(1)],
            idx: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process_with_len(&mut self, input: f32, active_len: usize, feedback: f32) -> f32 {
        let len = active_len.clamp(1, self.buf.len());
        if self.idx >= len {
            self.idx = 0;
        }
        let buf_out = self.buf[self.idx];
        let out = -input + buf_out;
        self.buf[self.idx] = input + buf_out * feedback;
        self.idx += 1;
        if self.idx >= len {
            self.idx = 0;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct ReverbBank {
    combs_l: [CombFilter; 4],
    combs_r: [CombFilter; 4],
    aps_l: [AllpassFilter; 2],
    aps_r: [AllpassFilter; 2],
}

impl ReverbBank {
    fn new(max_sample_rate: u32) -> Self {
        let scale = max_sample_rate.max(8000) as f32 / 44100.0;
        Self {
            combs_l: COMB_LENS_L.map(|n| CombFilter::new((n as f32 * scale).ceil() as usize + 1)),
            combs_r: COMB_LENS_R.map(|n| CombFilter::new((n as f32 * scale).ceil() as usize + 1)),
            aps_l: AP_LENS_L.map(|n| AllpassFilter::new((n as f32 * scale).ceil() as usize + 1)),
            aps_r: AP_LENS_R.map(|n| AllpassFilter::new((n as f32 * scale).ceil() as usize + 1)),
        }
    }

    fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.reset();
        }
        for c in &mut self.combs_r {
            c.reset();
        }
        for a in &mut self.aps_l {
            a.reset();
        }
        for a in &mut self.aps_r {
            a.reset();
        }
    }
}

/// Pre-allocated, real-time-safe stateful DSP context for any of Viva's 15 built-in audio effects.
///
/// Construct once at prepare/playback-setup time with [`AudioDspState::new`], then stream
/// consecutive audio blocks through [`process_audio_block_no_alloc`] with **zero heap allocations**
/// and continuous delay/reverb/filter/dynamics state across block boundaries.
#[derive(Debug, Clone)]
pub struct AudioDspState {
    max_sample_rate: u32,
    delay_buf: Vec<[f32; 2]>,
    delay_write_idx: usize,
    reverb: Option<ReverbBank>,
    biquad_a: StereoBiquad,
    biquad_b: StereoBiquad,
    biquad_c: StereoBiquad,
    env_db: f32,
    deesser_env: f32,
    pulse_env: f32,
    phase: f32,
    gate_is_open: bool,
    gate_hold_left: usize,
    gate_gain: f32,
    gate_initial_gain: f32,
}

impl AudioDspState {
    /// Pre-allocates all required delay lines, Schroeder comb/allpass banks, and stereo biquad
    /// states for `fx` up to `max_sample_rate` Hz. Never allocates again during block processing.
    pub fn new(max_sample_rate: u32, fx: &EffectInstance) -> Self {
        let max_sr = max_sample_rate.max(8000);
        let slug = effect_slug(&fx.effect_type);

        let delay_buf = match slug {
            "audio-delay" => {
                // Fixed capacity covering the full [1ms, 2000ms] delay range at max_sample_rate.
                let cap = (max_sr as usize).saturating_mul(2).saturating_add(4);
                vec![[0.0_f32; 2]; cap]
            }
            "audio-flanger" => {
                // Covers max depth_ms=12ms * 2.5 = 30ms plus fractional interpolation guard.
                let cap = ((0.035 * max_sr as f32).ceil() as usize).max(64) + 8;
                vec![[0.0_f32; 2]; cap]
            }
            _ => Vec::new(),
        };

        let reverb = if slug == "audio-reverb" {
            Some(ReverbBank::new(max_sr))
        } else {
            None
        };

        let floor_db = (num(&fx.params, "floor_db", -60.0) as f32).clamp(-96.0, 0.0);
        let gate_initial_gain = 10.0_f32.powf(floor_db / 20.0);

        Self {
            max_sample_rate: max_sr,
            delay_buf,
            delay_write_idx: 0,
            reverb,
            biquad_a: StereoBiquad::identity(),
            biquad_b: StereoBiquad::identity(),
            biquad_c: StereoBiquad::identity(),
            env_db: -96.0,
            deesser_env: 0.0,
            pulse_env: 1.0,
            phase: 0.0,
            gate_is_open: false,
            gate_hold_left: 0,
            gate_gain: gate_initial_gain,
            gate_initial_gain,
        }
    }

    /// Clears all delay lines, biquad memories, and envelope states in-place without allocating.
    pub fn reset(&mut self) {
        self.delay_buf.fill([0.0; 2]);
        self.delay_write_idx = 0;
        if let Some(ref mut rev) = self.reverb {
            rev.reset();
        }
        self.biquad_a.reset();
        self.biquad_b.reset();
        self.biquad_c.reset();
        self.env_db = -96.0;
        self.deesser_env = 0.0;
        self.pulse_env = 1.0;
        self.phase = 0.0;
        self.gate_is_open = false;
        self.gate_hold_left = 0;
        self.gate_gain = self.gate_initial_gain;
    }

    /// Returns the prepared maximum sample rate in Hz.
    pub fn max_sample_rate(&self) -> u32 {
        self.max_sample_rate
    }

    #[cfg(test)]
    pub(crate) fn delay_buffer_ptr_and_cap(&self) -> (*const [f32; 2], usize) {
        (self.delay_buf.as_ptr(), self.delay_buf.capacity())
    }

    #[cfg(test)]
    pub(crate) fn reverb_comb0_ptr_and_cap(&self) -> Option<(*const f32, usize)> {
        self.reverb
            .as_ref()
            .map(|r| (r.combs_l[0].buf.as_ptr(), r.combs_l[0].buf.capacity()))
    }
}

#[inline]
fn effect_slug(effect_type: &str) -> &str {
    effect_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(effect_type)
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

/// Processes a stereo float32 PCM block through `fx` using pre-allocated `state` with **strictly
/// zero heap allocations** and full state continuity across consecutive streaming blocks.
pub fn process_audio_block_no_alloc(
    state: &mut AudioDspState,
    samples_lr: &mut [[f32; 2]],
    sample_rate: u32,
    fx: &EffectInstance,
) {
    if !fx.enabled || samples_lr.is_empty() {
        return;
    }
    let slug = effect_slug(&fx.effect_type);
    let p = &fx.params;
    let sr = sample_rate.max(8000) as f32;

    match slug {
        // 1. Reverse (in-place zero-alloc reversal or wet/dry crossfade)
        "audio-reverse" => {
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);
            if mix >= 0.999 {
                samples_lr.reverse();
            } else if mix > 1e-4 {
                let n = samples_lr.len();
                let half = n / 2;
                for i in 0..half {
                    let j = n - 1 - i;
                    let a = samples_lr[i];
                    let b = samples_lr[j];
                    samples_lr[i] = [
                        (a[0] * (1.0 - mix) + b[0] * mix).clamp(-1.0, 1.0),
                        (a[1] * (1.0 - mix) + b[1] * mix).clamp(-1.0, 1.0),
                    ];
                    samples_lr[j] = [
                        (b[0] * (1.0 - mix) + a[0] * mix).clamp(-1.0, 1.0),
                        (b[1] * (1.0 - mix) + a[1] * mix).clamp(-1.0, 1.0),
                    ];
                }
            }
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

            for frame in samples_lr.iter_mut() {
                let peak = frame[0].abs().max(frame[1].abs()).max(1e-6);
                let in_db = 20.0 * peak.log10();
                let coeff = if in_db > state.env_db {
                    att_coeff
                } else {
                    rel_coeff
                };
                state.env_db = coeff * state.env_db + (1.0 - coeff) * in_db;

                let over = state.env_db - thresh_db;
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

            state.biquad_a.set_band_pass(sr, freq, 2.0);
            state.biquad_b.set_band_pass(sr, freq, 1.4);
            let att = (-1.0 / (0.002 * sr)).exp();
            let rel = (-1.0 / (0.045 * sr)).exp();

            for frame in samples_lr.iter_mut() {
                let sc = state.biquad_a.process_stereo(*frame);
                let sib = state.biquad_b.process_stereo(*frame);
                let level = sc[0].abs().max(sc[1].abs()).max(1e-6);
                let coeff = if level > state.deesser_env { att } else { rel };
                state.deesser_env = coeff * state.deesser_env + (1.0 - coeff) * level;
                let env_db = 20.0 * state.deesser_env.max(1e-6).log10();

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
            let cap = state.delay_buf.len();
            if cap < 2 {
                return;
            }
            let delay_ms = (num(p, "delay_ms", 240.0) as f32).clamp(1.0, 2000.0);
            let feedback = (num(p, "feedback", 0.38) as f32).clamp(0.0, 0.92);
            let mix = (num(p, "mix", 0.35) as f32).clamp(0.0, 1.0);
            let damp_hz = (num(p, "frequency_hz", 5500.0) as f32).clamp(200.0, sr * 0.44);

            let delay_samples = ((delay_ms * 0.001 * sr).round() as usize).clamp(1, cap - 1);
            state.biquad_a.set_low_pass(sr, damp_hz, 0.707);

            for frame in samples_lr.iter_mut() {
                let w_idx = state.delay_write_idx % cap;
                let r_idx = (w_idx + cap - delay_samples) % cap;
                let delayed = state.delay_buf[r_idx];
                let damped = state.biquad_a.process_stereo(delayed);
                let dry = *frame;
                state.delay_buf[w_idx] = [
                    (dry[0] + damped[0] * feedback).clamp(-2.0, 2.0),
                    (dry[1] + damped[1] * feedback).clamp(-2.0, 2.0),
                ];
                state.delay_write_idx = w_idx + 1;
                if state.delay_write_idx >= cap {
                    state.delay_write_idx = 0;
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
            state.biquad_a.set_low_pass(sr, tone_hz, 0.707);

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let shaped = [
                    ((dry[0] * drive + 0.08 * dry[0] * dry[0]).tanh()) / norm,
                    ((dry[1] * drive + 0.08 * dry[1] * dry[1]).tanh()) / norm,
                ];
                let filtered = state.biquad_a.process_stereo(shaped);
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + filtered[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 6. Modulated Quadrature Stereo Flanger
        "audio-flanger" => {
            let max_delay = state.delay_buf.len();
            if max_delay < 4 {
                return;
            }
            let rate_hz = (num(p, "rate_hz", 0.45) as f32).clamp(0.05, 12.0);
            let depth_ms = (num(p, "depth_ms", 3.5) as f32).clamp(0.2, 12.0);
            let feedback = (num(p, "feedback", 0.45) as f32).clamp(-0.85, 0.85);
            let mix = (num(p, "mix", 0.5) as f32).clamp(0.0, 1.0);

            let phase_inc = TAU * rate_hz / sr;
            let base_delay = (0.001 * sr).max(1.0);
            let sweep = (depth_ms * 0.001 * sr).min((max_delay - 3) as f32);

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let w_idx = state.delay_write_idx % max_delay;
                let mut wet = [0.0_f32; 2];
                for ch in 0..2 {
                    let lfo =
                        0.5 + 0.5 * (state.phase + if ch == 1 { FRAC_PI_2 } else { 0.0 }).sin();
                    let d = (base_delay + lfo * sweep).clamp(1.0, (max_delay - 2) as f32);
                    let d_floor = d.floor() as usize;
                    let frac = d - d_floor as f32;
                    let i0 = (w_idx + max_delay - d_floor) % max_delay;
                    let i1 = (i0 + max_delay - 1) % max_delay;
                    let delayed =
                        state.delay_buf[i0][ch] * (1.0 - frac) + state.delay_buf[i1][ch] * frac;
                    state.delay_buf[w_idx][ch] = (dry[ch] + delayed * feedback).clamp(-2.0, 2.0);
                    wet[ch] = delayed;
                }
                state.delay_write_idx = w_idx + 1;
                if state.delay_write_idx >= max_delay {
                    state.delay_write_idx = 0;
                }
                state.phase = (state.phase + phase_inc) % TAU;
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + wet[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 7. Hysteresis Noise Gate
        "audio-gate" => {
            let open_db = num(p, "threshold_db", -38.0) as f32;
            let hyst_db = (num(p, "hysteresis_db", 4.0) as f32).clamp(0.5, 18.0);
            let close_db = open_db - hyst_db;
            let attack_ms = (num(p, "attack_ms", 3.0) as f32).clamp(0.1, 100.0);
            let hold_ms = (num(p, "hold_ms", 25.0) as f32).clamp(0.0, 500.0);
            let release_ms = (num(p, "release_ms", 90.0) as f32).clamp(5.0, 2000.0);
            let floor_gain =
                10.0_f32.powf((num(p, "floor_db", -60.0) as f32).clamp(-96.0, 0.0) / 20.0);

            let att = (-1.0 / (attack_ms * 0.001 * sr)).exp();
            let rel = (-1.0 / (release_ms * 0.001 * sr)).exp();
            let hold_samples = (hold_ms * 0.001 * sr).round() as usize;

            for frame in samples_lr.iter_mut() {
                let peak = frame[0].abs().max(frame[1].abs()).max(1e-6);
                let db = 20.0 * peak.log10();
                if state.gate_is_open {
                    if db < close_db {
                        if state.gate_hold_left > 0 {
                            state.gate_hold_left -= 1;
                        } else {
                            state.gate_is_open = false;
                        }
                    } else {
                        state.gate_hold_left = hold_samples;
                    }
                } else if db >= open_db {
                    state.gate_is_open = true;
                    state.gate_hold_left = hold_samples;
                }
                let target = if state.gate_is_open { 1.0 } else { floor_gain };
                let coeff = if target > state.gate_gain { att } else { rel };
                state.gate_gain = coeff * state.gate_gain + (1.0 - coeff) * target;
                frame[0] = (frame[0] * state.gate_gain).clamp(-1.0, 1.0);
                frame[1] = (frame[1] * state.gate_gain).clamp(-1.0, 1.0);
            }
        }

        // 8. Ring / AM Modulator
        "audio-modulator" => {
            let freq_hz = (num(p, "frequency_hz", 120.0) as f32).clamp(0.5, sr * 0.4);
            let depth = (num(p, "depth", 0.85) as f32).clamp(0.0, 1.0);
            let mix = (num(p, "mix", 0.8) as f32).clamp(0.0, 1.0);
            let am_mode = str_param(p, "mode", "ring") == "am";
            let inc = TAU * freq_hz / sr;

            for frame in samples_lr.iter_mut() {
                let osc = state.phase.sin();
                let mod_factor = if am_mode {
                    1.0 - depth * 0.5 * (1.0 - osc)
                } else {
                    (1.0 - depth) + depth * osc
                };
                for s in frame.iter_mut() {
                    let wet = *s * mod_factor;
                    *s = (*s * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
                state.phase = (state.phase + inc) % TAU;
            }
        }

        // 9. Rhythmic Audio Pulse Chopper (Anti-Click Smoothed)
        "audio-pulse" => {
            let rate_hz = (num(p, "rate_hz", 6.0) as f32).clamp(0.25, 40.0);
            let duty = (num(p, "duty", 0.5) as f32).clamp(0.05, 0.95);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);
            let smooth = (-1.0 / (0.004 * sr)).exp();
            let inc = rate_hz / sr;

            for frame in samples_lr.iter_mut() {
                let target = if state.phase < duty { 1.0 } else { 0.05 };
                state.pulse_env = smooth * state.pulse_env + (1.0 - smooth) * target;
                for s in frame.iter_mut() {
                    let wet = *s * state.pulse_env;
                    *s = (*s * (1.0 - mix) + wet * mix).clamp(-1.0, 1.0);
                }
                state.phase += inc;
                if state.phase >= 1.0 {
                    state.phase -= 1.0;
                }
            }
        }

        // 10. Schroeder / Freeverb Stereo Reverb (4 Comb + 2 Allpass per channel, zero-alloc)
        "audio-reverb" => {
            let Some(ref mut rev) = state.reverb else {
                return;
            };
            let room_size = (num(p, "room_size", 0.65) as f32).clamp(0.0, 1.0);
            let damping = (num(p, "damping", 0.45) as f32).clamp(0.0, 1.0);
            let mix = (num(p, "mix", 0.28) as f32).clamp(0.0, 1.0);

            let feedback = 0.70 + room_size * 0.26;
            let damp1 = damping * 0.45;
            let damp2 = 1.0 - damp1;
            let scale = sr / 44100.0;
            let comb_active_l = COMB_LENS_L.map(|n| (n as f32 * scale).round() as usize);
            let comb_active_r = COMB_LENS_R.map(|n| (n as f32 * scale).round() as usize);
            let ap_active_l = AP_LENS_L.map(|n| (n as f32 * scale).round() as usize);
            let ap_active_r = AP_LENS_R.map(|n| (n as f32 * scale).round() as usize);

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let mono_in = (dry[0] + dry[1]) * 0.15;

                let mut out_l = 0.0_f32;
                let mut out_r = 0.0_f32;
                for i in 0..4 {
                    out_l += rev.combs_l[i].process_with_len(
                        mono_in,
                        comb_active_l[i],
                        feedback,
                        damp1,
                        damp2,
                    );
                    out_r += rev.combs_r[i].process_with_len(
                        mono_in,
                        comb_active_r[i],
                        feedback,
                        damp1,
                        damp2,
                    );
                }
                for i in 0..2 {
                    out_l = rev.aps_l[i].process_with_len(out_l, ap_active_l[i], 0.5);
                    out_r = rev.aps_r[i].process_with_len(out_r, ap_active_r[i], 0.5);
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
            let inc = freq_hz / sr;

            for frame in samples_lr.iter_mut() {
                let osc = match wave {
                    "square" => {
                        if state.phase < 0.5 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    "sawtooth" => 2.0 * state.phase - 1.0,
                    "triangle" => 1.0 - 4.0 * (state.phase - 0.5).abs(),
                    _ => (TAU * state.phase).sin(),
                } * level;
                for s in frame.iter_mut() {
                    *s = (*s * (1.0 - mix) + osc * mix).clamp(-1.0, 1.0);
                }
                state.phase += inc;
                if state.phase >= 1.0 {
                    state.phase -= 1.0;
                }
            }
        }

        // 12. Dual-Shelf Bass & Treble (RBJ Low Shelf + High Shelf)
        "bass-treble" => {
            let default_amt = num(p, "amount", 0.0) as f32;
            let bass_db = (num(p, "bass_db", default_amt as f64) as f32).clamp(-24.0, 24.0);
            let treble_db = (num(p, "treble_db", default_amt as f64) as f32).clamp(-24.0, 24.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            state.biquad_a.set_low_shelf(sr, 200.0, bass_db, 0.85);
            state.biquad_b.set_high_shelf(sr, 4000.0, treble_db, 0.85);
            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let wet = state
                    .biquad_b
                    .process_stereo(state.biquad_a.process_stereo(dry));
                for ch in 0..2 {
                    frame[ch] = (dry[ch] * (1.0 - mix) + wet[ch] * mix).clamp(-1.0, 1.0);
                }
            }
        }

        // 13. Butterworth High-Pass / Low-Pass / Band-Pass Filter
        "high-low-pass" => {
            let mode = str_param(p, "mode", "lowpass");
            let freq = (num(p, "frequency_hz", 1200.0) as f32).clamp(20.0, sr * 0.45);
            let q = (num(p, "q", std::f64::consts::FRAC_1_SQRT_2) as f32).clamp(0.3, 10.0);
            let mix = (num(p, "mix", 1.0) as f32).clamp(0.0, 1.0);

            if mode == "highpass" {
                state.biquad_a.set_high_pass(sr, freq, q);
            } else {
                state.biquad_a.set_low_pass(sr, freq, q);
            }
            let use_bandpass = mode == "bandpass";
            if use_bandpass {
                let low_cut =
                    (num(p, "low_cut_hz", 120.0) as f32).clamp(20.0, (freq * 0.9).max(20.0));
                state.biquad_b.set_high_pass(sr, low_cut, q);
            }

            for frame in samples_lr.iter_mut() {
                let dry = *frame;
                let mut wet = state.biquad_a.process_stereo(dry);
                if use_bandpass {
                    wet = state.biquad_b.process_stereo(wet);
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

            state.biquad_a.set_low_shelf(sr, 180.0, low_db, 0.85);
            state.biquad_b.set_peaking(sr, mid_freq, mid_db, mid_q);
            state.biquad_c.set_high_shelf(sr, 6500.0, high_db, 0.85);

            for frame in samples_lr.iter_mut() {
                let y = state.biquad_c.process_stereo(
                    state
                        .biquad_b
                        .process_stereo(state.biquad_a.process_stereo(*frame)),
                );
                frame[0] = y[0].clamp(-1.0, 1.0);
                frame[1] = y[1].clamp(-1.0, 1.0);
            }
        }

        // 15. Stereo Mixer (Constant-Power Pan + Mid/Side Stereo Width + Gain)
        "stereo-mixer" => {
            let gain_db = num(p, "gain_db", num(p, "amount", 0.0)) as f32;
            let gain = 10.0_f32.powf(gain_db.clamp(-36.0, 24.0) / 20.0);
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

/// Executes any of Viva's 15 built-in Audio DSP effects on stereo interleaved float32 PCM frames.
///
/// Delegates directly through [`AudioDspState`] and [`process_audio_block_no_alloc`] so offline
/// single-shot callers and real-time streaming callbacks share one canonical DSP implementation.
pub fn apply_audio_effect(samples_lr: &mut [[f32; 2]], sample_rate: u32, fx: &EffectInstance) {
    if !fx.enabled || samples_lr.is_empty() {
        return;
    }
    let mut state = AudioDspState::new(sample_rate.max(8000), fx);
    process_audio_block_no_alloc(&mut state, samples_lr, sample_rate, fx);
}
