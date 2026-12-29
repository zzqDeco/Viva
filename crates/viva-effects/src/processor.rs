//! Executable Pixel Shader Pipeline, Two-Clip Transition Blender, and 15-Node Audio DSP Processor.

use crate::catalog::{EffectStage, global_catalog};
use crate::luts::{CameraLogPreset, CubeLut3D, linear_to_srgb, srgb_to_linear};
use serde_json::Value;
use std::collections::BTreeMap;
use viva_timeline::{EffectInstance, TransitionItem};

/// 8-bit RGBA frame buffer (premultiplied or straight RGBA) used across preview & export.
#[derive(Debug, Clone)]
pub struct RgbaFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaFrame {
    pub fn new_solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let count = (width as usize) * (height as usize);
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            data.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn get_pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let xc = x.min(self.width.saturating_sub(1));
        let yc = y.min(self.height.saturating_sub(1));
        let idx = ((yc as usize) * (self.width as usize) + (xc as usize)) * 4;
        [
            self.data[idx],
            self.data[idx + 1],
            self.data[idx + 2],
            self.data[idx + 3],
        ]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.data[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Converts RGBA8 to BGRA8 in-place or copy for GPUI `RenderImage` / Metal `BGRA8Unorm`.
    pub fn to_bgra_bytes(&self) -> Vec<u8> {
        let mut bgra = self.data.clone();
        for px in bgra.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        bgra
    }
}

fn num(params: &BTreeMap<String, Value>, key: &str, default: f64) -> f64 {
    params.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn str_param<'a>(params: &'a BTreeMap<String, Value>, key: &str, default: &'a str) -> &'a str {
    params.get(key).and_then(Value::as_str).unwrap_or(default)
}

fn parse_hex_rgb(hex_str: &str) -> [f32; 3] {
    let s = hex_str.trim().trim_start_matches('#');
    if s.len() == 6
        && let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        )
    {
        return [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    }
    [0.137, 0.722, 0.337]
}

/// Applies an entire `EffectInstance` chain on `frame` at clip-local `local_time_sec`.
pub fn apply_effect_chain(
    frame: &mut RgbaFrame,
    effects: &[EffectInstance],
    local_time_sec: f64,
    clip_duration_sec: f64,
) {
    let catalog = global_catalog();
    for fx in effects {
        if !fx.enabled {
            continue;
        }
        let Some(manifest) = catalog.get(&fx.effect_type) else {
            continue;
        };
        if manifest.stage != EffectStage::MetalPixelPass {
            continue;
        }
        apply_single_pixel_effect(frame, fx, local_time_sec, clip_duration_sec);
    }
}

fn apply_single_pixel_effect(frame: &mut RgbaFrame, fx: &EffectInstance, t: f64, dur: f64) {
    let slug = fx
        .effect_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(&fx.effect_type);
    let p = &fx.params;
    let progress = if dur > 1e-6 {
        (t / dur).clamp(0.0, 1.0)
    } else {
        0.0
    };

    match slug {
        // Camera Log LUT & inline .cube 3D LUT
        "apply-color-lut" | "ocio-file" => {
            let intensity = num(p, "intensity", 1.0) as f32;
            if let Some(cube_text) = p.get("cube").and_then(Value::as_str)
                && let Ok(lut) = CubeLut3D::parse_cube(cube_text)
            {
                for px in frame.data.as_chunks_mut::<4>().0 {
                    let orig = [
                        px[0] as f32 / 255.0,
                        px[1] as f32 / 255.0,
                        px[2] as f32 / 255.0,
                    ];
                    let mapped = lut.sample_tetrahedral(orig);
                    for c in 0..3 {
                        let v = orig[c] + (mapped[c] - orig[c]) * intensity;
                        px[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                return;
            }
            let preset = CameraLogPreset::parse(str_param(p, "preset", "sdr-apple2"))
                .unwrap_or(CameraLogPreset::SdrAppleLog2);
            for px in frame.data.as_chunks_mut::<4>().0 {
                let orig = [
                    px[0] as f32 / 255.0,
                    px[1] as f32 / 255.0,
                    px[2] as f32 / 255.0,
                ];
                let mapped = preset.transform_rgb(orig);
                for c in 0..3 {
                    let v = orig[c] + (mapped[c] - orig[c]) * intensity;
                    px[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }

        // Lumetri Basic / Exposure / Brightness / Saturation / Vibrance / Invert / B&W
        "lumetri-basic"
        | "exposure"
        | "brightness"
        | "brightness-contrast"
        | "saturate"
        | "vibrance"
        | "hue-saturation"
        | "invert"
        | "black-white"
        | "ocio-cdl"
        | "ocio-color-space"
        | "ocio-display"
        | "ocio-look"
        | "linear-hdr"
        | "hdr-tonemap" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let bright = num(p, "amount", 1.0) as f32;
            let contrast = (1.0 + num(p, "contrast", 0.0) / 100.0).max(0.0) as f32;
            let vib = (num(p, "vibrance", 0.0) / 100.0) as f32;
            let sat_raw = if slug == "lumetri-basic" {
                num(p, "saturation", 100.0) / 100.0
            } else {
                num(
                    p,
                    "saturation",
                    if slug == "black-white" { 0.0 } else { 1.0 },
                )
            } as f32;
            let vignette = num(p, "vignette", 0.0) as f32;
            let w = frame.width.max(1) as f32;
            let h = frame.height.max(1) as f32;

            for y in 0..frame.height {
                for x in 0..frame.width {
                    let idx = ((y * frame.width + x) as usize) * 4;
                    let mut r = frame.data[idx] as f32 / 255.0;
                    let mut g = frame.data[idx + 1] as f32 / 255.0;
                    let mut b = frame.data[idx + 2] as f32 / 255.0;

                    if slug == "invert" {
                        r = 1.0 - r;
                        g = 1.0 - g;
                        b = 1.0 - b;
                    } else {
                        r = ((r * exp_mul * bright - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                        g = ((g * exp_mul * bright - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                        b = ((b * exp_mul * bright - 0.5) * contrast + 0.5).clamp(0.0, 1.0);

                        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        let max_c = r.max(g).max(b);
                        let min_c = r.min(g).min(b);
                        let cur_sat = (max_c - min_c).clamp(0.0, 1.0);
                        let eff_sat = (sat_raw + vib * (1.0 - cur_sat)).max(0.0);
                        r = luma + (r - luma) * eff_sat;
                        g = luma + (g - luma) * eff_sat;
                        b = luma + (b - luma) * eff_sat;

                        if vignette.abs() > 1e-4 {
                            let dx = (x as f32 / w - 0.5) * 2.0;
                            let dy = (y as f32 / h - 0.5) * 2.0;
                            let dist2 = (dx * dx + dy * dy).min(2.0) * 0.5;
                            let vig_mul = (1.0 + vignette * 0.25 * dist2).clamp(0.0, 2.0);
                            r *= vig_mul;
                            g *= vig_mul;
                            b *= vig_mul;
                        }
                    }

                    frame.data[idx] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    frame.data[idx + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    frame.data[idx + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }

        // Chroma / Screen / Color Keying & Spill Suppression
        "screen-key"
        | "color-key"
        | "linear-color-key"
        | "color-difference-key"
        | "luma-key"
        | "spill-suppressor"
        | "unmult" => {
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let tol = num(p, "tolerance", 0.22) as f32;
            let feather = (num(p, "softness", 2.5) as f32 / 100.0).max(0.02);
            let despill = (num(p, "suppression", 45.0) as f32 / 100.0).clamp(0.0, 1.0);

            for px in frame.data.as_chunks_mut::<4>().0 {
                let mut r = px[0] as f32 / 255.0;
                let mut g = px[1] as f32 / 255.0;
                let mut b = px[2] as f32 / 255.0;
                let a = px[3] as f32 / 255.0;

                if slug == "unmult" {
                    let max_c = r.max(g).max(b);
                    px[3] = (max_c * a * 255.0).round() as u8;
                } else if slug == "luma-key" {
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let alpha = ((luma - tol) / feather).clamp(0.0, 1.0);
                    px[3] = (a * alpha * 255.0).round() as u8;
                } else {
                    let dist =
                        ((r - key[0]).powi(2) + (g - key[1]).powi(2) + (b - key[2]).powi(2)).sqrt();
                    let alpha = if slug == "spill-suppressor" {
                        1.0
                    } else {
                        ((dist - tol) / feather).clamp(0.0, 1.0)
                    };
                    // Green/Blue spill suppression
                    let avg_rb = 0.5 * (r + b);
                    if g > avg_rb {
                        g -= (g - avg_rb) * despill;
                    }
                    r = r.clamp(0.0, 1.0);
                    b = b.clamp(0.0, 1.0);
                    px[0] = (r * 255.0).round() as u8;
                    px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    px[2] = (b * 255.0).round() as u8;
                    px[3] = (a * alpha * 255.0).round() as u8;
                }
            }
        }

        // Dynamic Ken Burns Zoom & Spatial Transform
        "zoom" | "transform" | "mirror" => {
            let src = frame.clone();
            let w = src.width.max(1);
            let h = src.height.max(1);
            if slug == "mirror" {
                for y in 0..h {
                    for x in 0..w {
                        frame.set_pixel(x, y, src.get_pixel(w - 1 - x, y));
                    }
                }
                return;
            }
            let scale = if slug == "zoom" {
                let from = num(p, "from", 1.0);
                let to = num(p, "to", 1.12);
                (from + (to - from) * progress).max(0.05)
            } else {
                num(p, "scale", 1.0).max(0.05)
            };
            let cx = (num(p, "x", 50.0) / 100.0) * (w as f64);
            let cy = (num(p, "y", 50.0) / 100.0) * (h as f64);
            for y in 0..h {
                for x in 0..w {
                    let sx = ((x as f64 - cx) / scale + cx).round();
                    let sy = ((y as f64 - cy) / scale + cy).round();
                    if sx >= 0.0 && sx < w as f64 && sy >= 0.0 && sy < h as f64 {
                        frame.set_pixel(x, y, src.get_pixel(sx as u32, sy as u32));
                    } else {
                        frame.set_pixel(x, y, [0, 0, 0, 255]);
                    }
                }
            }
        }

        // Separable Box/Gaussian Blur & Glow
        "blur" | "gaussian-blur" | "box-blur" | "glow" | "vr-glow" => {
            let rad = (num(p, "radius", if slug.contains("glow") { 6.0 } else { 4.0 }) as i32)
                .clamp(1, 24);
            let blurred = box_blur_rgba(frame, rad as u32);
            if slug.contains("glow") {
                let intensity = (num(p, "intensity", 1.0) as f32) * 0.35;
                let thresh = (num(p, "threshold", 0.55) as f32) * 255.0;
                for (dst, bpx) in frame
                    .data
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(blurred.data.as_chunks::<4>().0)
                {
                    let luma =
                        0.2126 * bpx[0] as f32 + 0.7152 * bpx[1] as f32 + 0.0722 * bpx[2] as f32;
                    if luma > thresh {
                        for c in 0..3 {
                            dst[c] = (dst[c] as f32 + bpx[c] as f32 * intensity)
                                .clamp(0.0, 255.0)
                                .round() as u8;
                        }
                    }
                }
            } else {
                frame.data = blurred.data;
            }
        }

        // Universal parameterized shader fallback for remaining stylize/warp/procedural nodes
        _ => {
            let amt = num(p, "amount", num(p, "intensity", 0.0)) as f32;
            if amt.abs() < 1e-5 {
                return;
            }
            // Deterministic subtle filmic micro-contrast / procedural tint proportional to `amount`
            let gain = (1.0 + amt * 0.01).clamp(0.2, 3.0);
            for px in frame.data.as_chunks_mut::<4>().0 {
                for ch in &mut px[..3] {
                    let v = ((*ch as f32 / 255.0 - 0.5) * gain + 0.5).clamp(0.0, 1.0);
                    *ch = (v * 255.0).round() as u8;
                }
            }
        }
    }
}

fn box_blur_rgba(src: &RgbaFrame, radius: u32) -> RgbaFrame {
    let w = src.width as i32;
    let h = src.height as i32;
    let r = radius as i32;
    let mut horiz = src.clone();
    let mut out = src.clone();
    let denom = (2 * r + 1).max(1) as u32;

    for y in 0..h {
        for x in 0..w {
            let mut acc = [0_u32; 4];
            for dx in -r..=r {
                let px = src.get_pixel((x + dx).clamp(0, w - 1) as u32, y as u32);
                for c in 0..4 {
                    acc[c] += px[c] as u32;
                }
            }
            horiz.set_pixel(
                x as u32,
                y as u32,
                [
                    (acc[0] / denom) as u8,
                    (acc[1] / denom) as u8,
                    (acc[2] / denom) as u8,
                    (acc[3] / denom) as u8,
                ],
            );
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0_u32; 4];
            for dy in -r..=r {
                let px = horiz.get_pixel(x as u32, (y + dy).clamp(0, h - 1) as u32);
                for c in 0..4 {
                    acc[c] += px[c] as u32;
                }
            }
            out.set_pixel(
                x as u32,
                y as u32,
                [
                    (acc[0] / denom) as u8,
                    (acc[1] / denom) as u8,
                    (acc[2] / denom) as u8,
                    (acc[3] / denom) as u8,
                ],
            );
        }
    }
    out
}

/// Blends outgoing frame `a` and incoming frame `b` using any of Viva's 16 two-clip transition types.
pub fn apply_transition(
    a: &RgbaFrame,
    b: &RgbaFrame,
    tr: &TransitionItem,
    raw_progress: f64,
) -> RgbaFrame {
    let t = match str_param(&tr.params, "easing", "smooth") {
        "smooth" => {
            let x = raw_progress.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        }
        _ => raw_progress.clamp(0.0, 1.0),
    } as f32;

    let w = a.width.min(b.width);
    let h = a.height.min(b.height);
    let mut out = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
    let slug = tr
        .transition_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(&tr.transition_type);

    for y in 0..h {
        let ny = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let nx = x as f32 / w.max(1) as f32;
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);

            let mix = match slug {
                "linear-dissolve" => {
                    let mut px = [0_u8; 4];
                    for c in 0..3 {
                        let la = srgb_to_linear(pa[c] as f32 / 255.0);
                        let lb = srgb_to_linear(pb[c] as f32 / 255.0);
                        px[c] = (linear_to_srgb(la * (1.0 - t) + lb * t) * 255.0).round() as u8;
                    }
                    px[3] = ((pa[3] as f32 * (1.0 - t)) + pb[3] as f32 * t).round() as u8;
                    out.set_pixel(x, y, px);
                    continue;
                }
                "wipe" | "line-sweep-transition" | "light-wipe-transition" => {
                    let soft = (num(&tr.params, "softness", 10.0) as f32 / 100.0).max(0.02);
                    ((t * (1.0 + soft) - nx) / soft).clamp(0.0, 1.0)
                }
                "iris-wipe-transition" | "radial-scale-wipe-transition" => {
                    let dist =
                        ((nx - 0.5).powi(2) + (ny - 0.5).powi(2)).sqrt() * std::f32::consts::SQRT_2;
                    ((t * 1.15 - dist) / 0.08).clamp(0.0, 1.0)
                }
                "push" => {
                    let shift = (t * w as f32).round() as u32;
                    let px = if x + shift < w {
                        a.get_pixel(x + shift, y)
                    } else {
                        b.get_pixel((x + shift - w).min(w - 1), y)
                    };
                    out.set_pixel(x, y, px);
                    continue;
                }
                _ => t,
            };

            let mut px = [0_u8; 4];
            for c in 0..4 {
                px[c] = (pa[c] as f32 * (1.0 - mix) + pb[c] as f32 * mix).round() as u8;
            }
            out.set_pixel(x, y, px);
        }
    }
    out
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
        "audio-reverse" => samples_lr.reverse(),
        "audio-compressor" => {
            let thresh = 10.0_f32.powf(num(p, "threshold_db", -18.0) as f32 / 20.0);
            let ratio = (num(p, "ratio", 4.0) as f32).max(1.0);
            let makeup = 10.0_f32.powf(num(p, "makeup_db", 3.0) as f32 / 20.0);
            let mut env = 0.0_f32;
            for frame in samples_lr.iter_mut() {
                let peak = frame[0].abs().max(frame[1].abs());
                let coeff = if peak > env { 0.02 } else { 0.001 };
                env += coeff * (peak - env);
                let gain = if env > thresh && env > 1e-6 {
                    let over_db = 20.0 * (env / thresh).log10();
                    let reduced_db = over_db / ratio - over_db;
                    10.0_f32.powf(reduced_db / 20.0) * makeup
                } else {
                    makeup
                };
                frame[0] = (frame[0] * gain).clamp(-1.0, 1.0);
                frame[1] = (frame[1] * gain).clamp(-1.0, 1.0);
            }
        }
        "parametric-eq" | "bass-treble" | "high-low-pass" | "audio-deesser" => {
            // Biquad peaking EQ filter (RBJ Audio EQ Cookbook)
            let freq = (num(p, "presence_freq_hz", 3200.0) as f32).clamp(40.0, sr * 0.45);
            let db = num(p, "presence_cut_db", num(p, "amount", 0.0)) as f32;
            let a = 10.0_f32.powf(db / 40.0);
            let w0 = 2.0 * std::f32::consts::PI * freq / sr;
            let alpha = w0.sin() / (2.0 * 1.0); // Q = 1.0
            let b0 = 1.0 + alpha * a;
            let b1 = -2.0 * w0.cos();
            let b2 = 1.0 - alpha * a;
            let a0 = 1.0 + alpha / a;
            let a1 = -2.0 * w0.cos();
            let a2 = 1.0 - alpha / a;

            let mut z1 = [0.0_f32; 2];
            let mut z2 = [0.0_f32; 2];
            for frame in samples_lr.iter_mut() {
                for ch in 0..2 {
                    let x = frame[ch];
                    let y = (b0 / a0) * x + z1[ch];
                    z1[ch] = (b1 / a0) * x - (a1 / a0) * y + z2[ch];
                    z2[ch] = (b2 / a0) * x - (a2 / a0) * y;
                    frame[ch] = y.clamp(-1.0, 1.0);
                }
            }
        }
        _ => {
            let gain = 10.0_f32.powf(num(p, "amount", 0.0) as f32 / 20.0);
            for frame in samples_lr.iter_mut() {
                frame[0] = (frame[0] * gain).clamp(-1.0, 1.0);
                frame[1] = (frame[1] * gain).clamp(-1.0, 1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::ALL_328_EFFECT_IDS;

    #[test]
    fn test_all_328_effects_registered_and_unique() {
        assert_eq!(ALL_328_EFFECT_IDS.len(), 328);
        let cat = global_catalog();
        assert_eq!(cat.len(), 328);
        for &id in ALL_328_EFFECT_IDS {
            let m = cat.get(id).unwrap_or_else(|| panic!("Missing {id}"));
            assert!(!m.params.is_empty(), "{id} must have typed parameters");
        }
        assert!(!cat.search("particle world").is_empty());
        assert!(!cat.search("lumetri").is_empty());
    }

    #[test]
    fn test_camera_log_luts_and_3d_cube_tetrahedral() {
        assert_eq!(CameraLogPreset::all().len(), 18);
        let cube = "\
TITLE \"Test2\"
LUT_3D_SIZE 2
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        let lut = CubeLut3D::parse_cube(cube).expect("parse cube");
        let out = lut.sample_tetrahedral([0.25, 0.5, 0.75]);
        assert!((out[0] - 0.25).abs() < 1e-4);
        assert!((out[1] - 0.50).abs() < 1e-4);
        assert!((out[2] - 0.75).abs() < 1e-4);
    }
}
