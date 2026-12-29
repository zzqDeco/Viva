//! Executable Pixel Shader Pipeline, Two-Clip Transition Blender, and 15-Node Audio DSP Processor.
//!
//! Dispatches all 328 `builtin.*@1` effects and transitions across dedicated modular sub-engines
//! parallelized with `rayon`, with zero generic fallback stubs.

use crate::catalog::{EffectStage, global_catalog};
use crate::luts::srgb_to_linear;
use crate::shaders_color::apply_color_effect;
use crate::shaders_key_channel::apply_key_channel_effect;
use crate::shaders_sim_vr_time::apply_sim_vr_time_effect;
use crate::shaders_spatial::apply_spatial_effect;
use crate::shaders_stylize_gen::apply_stylize_gen_effect;
use crate::transitions::apply_single_clip_wipe;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use viva_timeline::EffectInstance;

pub use crate::audio_dsp::apply_audio_effect;
pub use crate::transitions::apply_transition;

/// 8-bit RGBA frame buffer (premultiplied or straight RGBA) used across preview & export.
#[derive(Debug, Clone, PartialEq, Eq)]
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

    #[inline]
    pub(crate) fn get_pixel_clamped_f(&self, x: i32, y: i32) -> [f32; 4] {
        let xc = x.clamp(0, (self.width as i32 - 1).max(0)) as u32;
        let yc = y.clamp(0, (self.height as i32 - 1).max(0)) as u32;
        rgba_u8_to_f(self.get_pixel(xc, yc))
    }

    /// Bilinear interpolation in pixel coordinates `[0..width-1, 0..height-1]` with edge clamp.
    #[inline]
    pub(crate) fn sample_bilinear(&self, x: f32, y: f32) -> [f32; 4] {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let c00 = self.get_pixel_clamped_f(x0, y0);
        let c10 = self.get_pixel_clamped_f(x0 + 1, y0);
        let c01 = self.get_pixel_clamped_f(x0, y0 + 1);
        let c11 = self.get_pixel_clamped_f(x0 + 1, y0 + 1);
        let mut out = [0.0_f32; 4];
        for c in 0..4 {
            let top = lerp(c00[c], c10[c], fx);
            let bot = lerp(c01[c], c11[c], fx);
            out[c] = lerp(top, bot, fy);
        }
        out
    }

    /// Bilinear interpolation in normalized UV coordinates `[0..1]`, edge-clamped.
    #[inline]
    pub(crate) fn sample_bilinear_uv(&self, u: f32, v: f32) -> [f32; 4] {
        let x = u * (self.width.saturating_sub(1)) as f32;
        let y = v * (self.height.saturating_sub(1)) as f32;
        self.sample_bilinear(x, y)
    }

    /// Bilinear interpolation returning transparent black `[0, 0, 0, 0]` outside `[0..1]`.
    #[inline]
    pub(crate) fn sample_bilinear_uv_zero(&self, u: f32, v: f32) -> [f32; 4] {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return [0.0, 0.0, 0.0, 0.0];
        }
        self.sample_bilinear_uv(u, v)
    }

    /// Bilinear interpolation wrapping longitude `u` seamlessly modulo 1.0 (ideal for VR 360).
    #[inline]
    pub(crate) fn sample_bilinear_uv_wrap_x(&self, u: f32, v: f32) -> [f32; 4] {
        let w = self.width.max(1) as i32;
        let h = self.height.max(1) as i32;
        let xf = u.rem_euclid(1.0) * w as f32 - 0.5;
        let yf = v.clamp(0.0, 1.0) * (h - 1).max(0) as f32;
        let x0 = xf.floor() as i32;
        let y0 = yf.floor() as i32;
        let fx = xf - x0 as f32;
        let fy = yf - y0 as f32;
        let sx0 = x0.rem_euclid(w) as u32;
        let sx1 = (x0 + 1).rem_euclid(w) as u32;
        let sy0 = y0.clamp(0, h - 1) as u32;
        let sy1 = (y0 + 1).clamp(0, h - 1) as u32;
        let c00 = rgba_u8_to_f(self.get_pixel(sx0, sy0));
        let c10 = rgba_u8_to_f(self.get_pixel(sx1, sy0));
        let c01 = rgba_u8_to_f(self.get_pixel(sx0, sy1));
        let c11 = rgba_u8_to_f(self.get_pixel(sx1, sy1));
        let mut out = [0.0_f32; 4];
        for c in 0..4 {
            out[c] = lerp(lerp(c00[c], c10[c], fx), lerp(c01[c], c11[c], fx), fy);
        }
        out
    }

    /// Bilinear interpolation repeating seamlessly on both U and V axes.
    #[inline]
    pub(crate) fn sample_bilinear_uv_repeat(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_bilinear_uv(u.rem_euclid(1.0), v.rem_euclid(1.0))
    }

    /// Bilinear interpolation mirroring seamlessly on both U and V axes.
    #[inline]
    pub(crate) fn sample_bilinear_uv_mirror(&self, u: f32, v: f32) -> [f32; 4] {
        let mirror = |t: f32| {
            let m = t.rem_euclid(2.0);
            if m > 1.0 { 2.0 - m } else { m }
        };
        self.sample_bilinear_uv(mirror(u), mirror(v))
    }

    /// Exact 4x4 Catmull-Rom bicubic interpolation in pixel coordinates.
    pub(crate) fn sample_catmull_rom(&self, x: f32, y: f32) -> [f32; 4] {
        let ix = x.floor() as i32;
        let iy = y.floor() as i32;
        let fx = x - ix as f32;
        let fy = y - iy as f32;

        let cr_weights = |t: f32| -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * t + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3,
            ]
        };
        let wx = cr_weights(fx);
        let wy = cr_weights(fy);

        let mut out = [0.0_f32; 4];
        for (j, &wyj) in wy.iter().enumerate() {
            let sy = iy + j as i32 - 1;
            let mut row = [0.0_f32; 4];
            for (i, &wxi) in wx.iter().enumerate() {
                let c = self.get_pixel_clamped_f(ix + i as i32 - 1, sy);
                for ch in 0..4 {
                    row[ch] += c[ch] * wxi;
                }
            }
            for ch in 0..4 {
                out[ch] += row[ch] * wyj;
            }
        }
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
            out[3].clamp(0.0, 1.0),
        ]
    }

    #[inline]
    pub(crate) fn sample_catmull_rom_uv(&self, u: f32, v: f32) -> [f32; 4] {
        let x = u * (self.width.saturating_sub(1)) as f32;
        let y = v * (self.height.saturating_sub(1)) as f32;
        self.sample_catmull_rom(x, y)
    }
}

// =============================================================================
// Parameter Parsing & Color/Math/Noise Utilities Shared by All Sub-Engines
// =============================================================================

#[inline]
pub(crate) fn num(params: &BTreeMap<String, Value>, key: &str, default: f64) -> f64 {
    params.get(key).and_then(Value::as_f64).unwrap_or(default)
}

#[inline]
pub(crate) fn num_opt(params: &BTreeMap<String, Value>, key: &str) -> Option<f64> {
    params.get(key).and_then(Value::as_f64)
}

#[inline]
pub(crate) fn str_param<'a>(
    params: &'a BTreeMap<String, Value>,
    key: &str,
    default: &'a str,
) -> &'a str {
    params.get(key).and_then(Value::as_str).unwrap_or(default)
}

#[inline]
pub(crate) fn bool_param_val(params: &BTreeMap<String, Value>, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

pub(crate) fn parse_hex_rgb(hex_str: &str) -> [f32; 3] {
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

#[inline]
pub(crate) fn f_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(crate) fn rgba_f_to_u8(c: [f32; 4]) -> [u8; 4] {
    [f_to_u8(c[0]), f_to_u8(c[1]), f_to_u8(c[2]), f_to_u8(c[3])]
}

#[inline]
pub(crate) fn rgba_u8_to_f(c: [u8; 4]) -> [f32; 4] {
    [
        c[0] as f32 / 255.0,
        c[1] as f32 / 255.0,
        c[2] as f32 / 255.0,
        c[3] as f32 / 255.0,
    ]
}

#[inline]
pub(crate) fn luma_709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(crate) fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub(crate) fn rgb_to_hsl(r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d < 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let h = if (max - r).abs() < 1e-6 {
        ((g - b) / d + if g < b { 6.0 } else { 0.0 }) / 6.0
    } else if (max - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    [h.rem_euclid(1.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0)]
}

#[inline]
pub(crate) fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    if s < 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    [
        hue2rgb(h + 1.0 / 3.0).clamp(0.0, 1.0),
        hue2rgb(h).clamp(0.0, 1.0),
        hue2rgb(h - 1.0 / 3.0).clamp(0.0, 1.0),
    ]
}

#[inline]
pub(crate) fn rgb_to_yuv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let u = -0.1146 * r - 0.3854 * g + 0.5 * b;
    let v = 0.5 * r - 0.4542 * g - 0.0458 * b;
    [y, u, v]
}

#[inline]
pub(crate) fn yuv_to_rgb(y: f32, u: f32, v: f32) -> [f32; 3] {
    let r = y + 1.5748 * v;
    let g = y - 0.1873 * u - 0.4681 * v;
    let b = y + 1.8556 * u;
    [r, g, b]
}

#[inline]
pub(crate) fn rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);
    let x = (0.412_456_4 * lr + 0.357_576_1 * lg + 0.180_437_5 * lb) / 0.950_47;
    let y = 0.212_672_9 * lr + 0.715_152_2 * lg + 0.072_175_0 * lb;
    let z = (0.019_333_9 * lr + 0.119_192 * lg + 0.950_304_1 * lb) / 1.088_83;
    let f = |t: f32| {
        if t > 0.008_856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub(crate) fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
pub(crate) fn hash2f(x: i32, y: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(374_761_393)
            ^ (y as u32).wrapping_mul(668_265_263)
            ^ seed.wrapping_mul(2_246_822_519),
    );
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
pub(crate) fn hash3f(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(374_761_393)
            ^ (y as u32).wrapping_mul(668_265_263)
            ^ (z as u32).wrapping_mul(1_274_126_177)
            ^ seed.wrapping_mul(2_246_822_519),
    );
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// 2D gradient Perlin noise returning values roughly in `[-1, 1]`.
#[inline]
pub(crate) fn perlin_2d(x: f32, y: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);

    let grad = |ix: i32, iy: i32, dx: f32, dy: f32| -> f32 {
        let ang = hash2f(ix, iy, seed) * TAU;
        ang.cos() * dx + ang.sin() * dy
    };

    let n00 = grad(x0, y0, fx, fy);
    let n10 = grad(x0 + 1, y0, fx - 1.0, fy);
    let n01 = grad(x0, y0 + 1, fx, fy - 1.0);
    let n11 = grad(x0 + 1, y0 + 1, fx - 1.0, fy - 1.0);
    lerp(lerp(n00, n10, ux), lerp(n01, n11, ux), uy)
}

/// Multi-octave 2D Perlin FBM normalized into `[0, 1]`.
pub(crate) fn fbm_2d(x: f32, y: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut freq = 1.0_f32;
    for i in 0..octaves.max(1) {
        sum += (0.5 + 0.5 * perlin_2d(x * freq, y * freq, seed.wrapping_add(i * 31))) * amp;
        norm += amp;
        freq *= 2.02;
        amp *= 0.5;
    }
    (sum / norm.max(1e-5)).clamp(0.0, 1.0)
}

/// Seamless 3D value-noise FBM (ideal for 360 spherical noise without seams or polar pinch).
pub(crate) fn fbm_3d(x: f32, y: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let value3 = |px: f32, py: f32, pz: f32, s: u32| -> f32 {
        let x0 = px.floor() as i32;
        let y0 = py.floor() as i32;
        let z0 = pz.floor() as i32;
        let fx = px - x0 as f32;
        let fy = py - y0 as f32;
        let fz = pz - z0 as f32;
        let ux = fx * fx * (3.0 - 2.0 * fx);
        let uy = fy * fy * (3.0 - 2.0 * fy);
        let uz = fz * fz * (3.0 - 2.0 * fz);

        let c000 = hash3f(x0, y0, z0, s);
        let c100 = hash3f(x0 + 1, y0, z0, s);
        let c010 = hash3f(x0, y0 + 1, z0, s);
        let c110 = hash3f(x0 + 1, y0 + 1, z0, s);
        let c001 = hash3f(x0, y0, z0 + 1, s);
        let c101 = hash3f(x0 + 1, y0, z0 + 1, s);
        let c011 = hash3f(x0, y0 + 1, z0 + 1, s);
        let c111 = hash3f(x0 + 1, y0 + 1, z0 + 1, s);

        let c00 = lerp(c000, c100, ux);
        let c10 = lerp(c010, c110, ux);
        let c01 = lerp(c001, c101, ux);
        let c11 = lerp(c011, c111, ux);
        lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz)
    };

    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut freq = 1.0_f32;
    for i in 0..octaves.max(1) {
        sum += value3(x * freq, y * freq, z * freq, seed.wrapping_add(i * 47)) * amp;
        norm += amp;
        freq *= 2.03;
        amp *= 0.5;
    }
    (sum / norm.max(1e-5)).clamp(0.0, 1.0)
}

/// 2D Worley / Voronoi cellular distance `(f1, f2, nearest_cell_hash)`.
pub(crate) fn voronoi_2d(x: f32, y: f32, seed: u32) -> (f32, f32, f32) {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let mut f1 = 10.0_f32;
    let mut f2 = 10.0_f32;
    let mut cell_h = 0.0_f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let px = cx as f32 + hash2f(cx, cy, seed);
            let py = cy as f32 + hash2f(cx, cy, seed ^ 0x55AA);
            let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
                cell_h = hash2f(cx, cy, seed ^ 0x1234);
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2, cell_h)
}

/// Parallel per-pixel transform over `frame` using `rayon`.
pub(crate) fn map_pixels_par<F>(frame: &mut RgbaFrame, f: F)
where
    F: Fn([f32; 4]) -> [f32; 4] + Sync + Send,
{
    frame
        .data
        .as_chunks_mut::<4>()
        .0
        .par_iter_mut()
        .for_each(|px| {
            let out = f(rgba_u8_to_f(*px));
            *px = rgba_f_to_u8(out);
        });
}

/// Parallel scanline renderer computing `(x, y) -> [u8; 4]` across rows using `rayon`.
pub(crate) fn render_xy_par<F>(frame: &mut RgbaFrame, f: F)
where
    F: Fn(u32, u32) -> [u8; 4] + Sync + Send,
{
    let w = frame.width as usize;
    if w == 0 || frame.height == 0 {
        return;
    }
    let row_bytes = w * 4;
    frame
        .data
        .par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, row)| {
            let yu = y as u32;
            for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *px = f(x as u32, yu);
            }
        });
}

// =============================================================================
// Public Effect Chain Entry Point & Modular Sub-Engine Dispatcher
// =============================================================================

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
        let _ = dispatch_pixel_effect(frame, fx, local_time_sec, clip_duration_sec);
    }
}

/// Dispatches a single pixel-pass `EffectInstance` across all modular shader sub-engines.
/// Returns `true` if handled by an explicit domain-accurate shader (no generic fallback).
pub(crate) fn dispatch_pixel_effect(
    frame: &mut RgbaFrame,
    fx: &EffectInstance,
    t: f64,
    dur: f64,
) -> bool {
    if frame.width == 0 || frame.height == 0 {
        return true;
    }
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

    apply_color_effect(frame, slug, p, t)
        || apply_spatial_effect(frame, slug, p, t, progress)
        || apply_key_channel_effect(frame, slug, p)
        || apply_stylize_gen_effect(frame, slug, p, t, progress)
        || apply_sim_vr_time_effect(frame, slug, p, t, progress)
        || apply_single_clip_wipe(frame, slug, p, progress)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_dsp::is_supported_audio_slug;
    use crate::catalog::{ALL_328_EFFECT_IDS, EffectParamKind};
    use crate::luts::{CameraLogPreset, CubeLut3D};
    use crate::metal_kernels::{
        METAL_EFFECT_SHADERS, combined_metal_library_source, metal_kernel_for_effect,
    };
    use crate::shaders_color::{aces13_gamut_compress, eval_monotone_cubic_spline};
    use crate::transitions::is_transition_slug;
    use serde_json::json;
    use viva_timeline::TransitionItem;

    fn make_test_frame(w: u32, h: u32) -> RgbaFrame {
        let mut frame = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / w.max(1)) as u8;
                let g = ((y * 255) / h.max(1)) as u8;
                let b = (((x + y) * 127) / (w + h).max(1)) as u8;
                let a = if x > 2 && x + 2 < w && y > 2 && y + 2 < h {
                    255
                } else {
                    180
                };
                frame.set_pixel(x, y, [r, g, b, a]);
            }
        }
        frame
    }

    fn default_params_for(id: &str) -> BTreeMap<String, Value> {
        let mut map = BTreeMap::new();
        if let Some(m) = global_catalog().get(id) {
            for spec in &m.params {
                let val = match &spec.kind {
                    EffectParamKind::Float { default, .. } => json!(default),
                    EffectParamKind::Int { default, .. } => json!(default),
                    EffectParamKind::Bool { default } => json!(default),
                    EffectParamKind::ColorHex { default } => json!(default),
                    EffectParamKind::Enum { default, .. } => json!(default),
                    EffectParamKind::String { default } => json!(default),
                };
                map.insert(spec.name.clone(), val);
            }
        }
        map
    }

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

    #[test]
    fn test_exhaustive_all_328_effects_execute_cleanly_and_deterministically() {
        let cat = global_catalog();
        let base_a = make_test_frame(32, 24);
        let mut base_b = RgbaFrame::new_solid(32, 24, [40, 140, 220, 255]);
        for y in 0..24 {
            for x in 0..32 {
                base_b.set_pixel(x, y, [220 - (x * 5) as u8, 80 + (y * 6) as u8, 180, 255]);
            }
        }

        let mut pixel_count = 0usize;
        let mut transition_count = 0usize;
        let mut audio_count = 0usize;
        let mut control_count = 0usize;

        for &id in ALL_328_EFFECT_IDS {
            let manifest = cat.get(id).expect("manifest exists");
            let slug = id
                .strip_prefix("builtin.")
                .and_then(|s| s.strip_suffix("@1"))
                .unwrap();
            let params = default_params_for(id);

            match manifest.stage {
                EffectStage::MetalPixelPass => {
                    pixel_count += 1;
                    let fx = EffectInstance {
                        id: format!("fx-{slug}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params,
                    };
                    let mut f1 = base_a.clone();
                    let mut f2 = base_a.clone();
                    assert!(
                        dispatch_pixel_effect(&mut f1, &fx, 1.25, 4.0),
                        "Pixel effect {id} fell through without an explicit shader!"
                    );
                    assert!(dispatch_pixel_effect(&mut f2, &fx, 1.25, 4.0));
                    assert_eq!(f1.data, f2.data, "Non-deterministic output for {id}");
                    assert_eq!(f1.data.len(), (32 * 24 * 4) as usize);
                    assert!(
                        metal_kernel_for_effect(id).is_some(),
                        "Missing Metal kernel mapping for {id}"
                    );
                }

                EffectStage::TransitionBlendPass => {
                    transition_count += 1;
                    assert!(
                        is_transition_slug(slug),
                        "Transition {id} missing from transitions.rs!"
                    );
                    let tr = TransitionItem {
                        id: format!("tr-{slug}"),
                        from: "a".to_string(),
                        to: "b".to_string(),
                        transition_type: id.to_string(),
                        start: 0.0,
                        duration: 1.0,
                        params,
                        audio: "none".to_string(),
                    };
                    let out1 = apply_transition(&base_a, &base_b, &tr, 0.5);
                    let out2 = apply_transition(&base_a, &base_b, &tr, 0.5);
                    assert_eq!(out1.data, out2.data, "Non-deterministic transition {id}");
                    assert_eq!(out1.data.len(), (32 * 24 * 4) as usize);
                    assert!(metal_kernel_for_effect(id).is_some());
                }

                EffectStage::AudioAcceleratePass => {
                    audio_count += 1;
                    assert!(
                        is_supported_audio_slug(slug),
                        "Audio effect {id} missing from audio_dsp.rs!"
                    );
                    let fx = EffectInstance {
                        id: format!("aud-{slug}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params,
                    };
                    let make_pcm = || -> Vec<[f32; 2]> {
                        (0..1024)
                            .map(|i| {
                                let t = i as f32 / 48_000.0;
                                let l =
                                    0.45 * (TAU * 440.0 * t).sin() + 0.2 * (TAU * 6500.0 * t).sin();
                                let r = 0.40 * (TAU * 660.0 * t).cos();
                                [l, r]
                            })
                            .collect()
                    };
                    let mut s1 = make_pcm();
                    let mut s2 = make_pcm();
                    apply_audio_effect(&mut s1, 48_000, &fx);
                    apply_audio_effect(&mut s2, 48_000, &fx);
                    assert_eq!(s1, s2, "Non-deterministic audio DSP for {id}");
                    for sample in &s1 {
                        assert!(
                            sample[0].is_finite() && sample[1].is_finite(),
                            "NaN in {id}"
                        );
                        assert!(
                            sample[0].abs() <= 1.0001 && sample[1].abs() <= 1.0001,
                            "Unclamped sample in {id}"
                        );
                    }
                }

                EffectStage::MetadataControlPass => {
                    control_count += 1;
                    let fx = EffectInstance {
                        id: format!("ctrl-{slug}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params,
                    };
                    let mut f1 = base_a.clone();
                    apply_effect_chain(&mut f1, &[fx], 0.5, 2.0);
                    assert_eq!(
                        f1.data, base_a.data,
                        "Control node {id} should not alter pixels"
                    );
                }
            }
        }

        assert_eq!(pixel_count, 287);
        assert_eq!(transition_count, 16);
        assert_eq!(audio_count, 15);
        assert_eq!(control_count, 10);
        assert_eq!(
            pixel_count + transition_count + audio_count + control_count,
            328
        );
    }

    #[test]
    fn test_aces13_rgc_and_monotone_spline_properties() {
        // Out-of-gamut negative blue component in ACEScg is compressed inward toward achromatic axis
        let out_of_gamut = [1.0_f32, 0.25, -0.18];
        let compressed = aces13_gamut_compress(out_of_gamut);
        assert!(compressed[2] > out_of_gamut[2]);
        assert!(compressed[0] <= 1.0001);

        // Fritsch-Carlson spline must remain monotone for non-decreasing control points
        let pts = [
            (0.0, 0.0),
            (0.25, 0.15),
            (0.5, 0.55),
            (0.75, 0.88),
            (1.0, 1.0),
        ];
        let mut prev = -1.0_f32;
        for i in 0..=100 {
            let y = eval_monotone_cubic_spline(&pts, i as f32 / 100.0);
            assert!(y >= prev - 1e-5, "Spline violated monotonicity at i={i}");
            prev = y;
        }
    }

    #[test]
    fn test_vr_rotate_sphere_exact_yaw_and_identity() {
        let mut frame = RgbaFrame::new_solid(64, 32, [0, 0, 0, 255]);
        // Paint left half red, right half blue
        for y in 0..32 {
            for x in 0..64 {
                if x < 32 {
                    frame.set_pixel(x, y, [240, 20, 20, 255]);
                } else {
                    frame.set_pixel(x, y, [20, 40, 240, 255]);
                }
            }
        }
        let mut rotated = frame.clone();
        let fx_180 = EffectInstance {
            id: "vr180".to_string(),
            effect_type: "builtin.vr-rotate-sphere@1".to_string(),
            enabled: true,
            params: BTreeMap::from([("yaw".to_string(), json!(180.0))]),
        };
        apply_effect_chain(&mut rotated, &[fx_180], 0.0, 1.0);
        // After 180° yaw rotation, left-middle pixel should now be blue and right-middle should be red!
        let left_mid = rotated.get_pixel(16, 16);
        let right_mid = rotated.get_pixel(48, 16);
        assert!(left_mid[2] > 200 && left_mid[0] < 60, "got {left_mid:?}");
        assert!(right_mid[0] > 200 && right_mid[2] < 60, "got {right_mid:?}");
    }

    #[test]
    fn test_metal_shader_library_completeness() {
        assert_eq!(METAL_EFFECT_SHADERS.len(), 7);
        let lib_src = combined_metal_library_source();
        assert!(lib_src.contains("aces13_reference_gamut_compress"));
        assert!(lib_src.contains("kernel void viva_color_grade_aces"));
        assert!(lib_src.contains("kernel void viva_vr360_equirect"));
        assert!(lib_src.contains("kernel void viva_transition_blend"));
    }

    #[test]
    fn test_audio_dsp_distinct_behaviors() {
        // Reverse actually reverses buffer
        let mut rev = vec![[0.1, 0.2], [0.5, 0.6], [0.9, 1.0]];
        let fx_rev = EffectInstance {
            id: "rev".to_string(),
            effect_type: "builtin.audio-reverse@1".to_string(),
            enabled: true,
            params: BTreeMap::new(),
        };
        apply_audio_effect(&mut rev, 48_000, &fx_rev);
        assert_eq!(rev[0], [0.9, 1.0]);
        assert_eq!(rev[2], [0.1, 0.2]);

        // Reverb adds wet tail after impulse
        let mut imp = vec![[0.0_f32; 2]; 4096];
        imp[0] = [0.9, 0.9];
        let fx_reverb = EffectInstance {
            id: "verb".to_string(),
            effect_type: "builtin.audio-reverb@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("room_size".to_string(), json!(0.7)),
                ("mix".to_string(), json!(0.5)),
            ]),
        };
        apply_audio_effect(&mut imp, 48_000, &fx_reverb);
        let tail_energy: f32 = imp[1000..4000]
            .iter()
            .map(|s| s[0] * s[0] + s[1] * s[1])
            .sum();
        assert!(
            tail_energy > 1e-4,
            "Reverb must produce audible comb/allpass tail"
        );

        // Stereo mixer hard-right pan attenuates left channel
        let mut pan_buf = vec![[0.5_f32, 0.5_f32]; 64];
        let fx_pan = EffectInstance {
            id: "mix".to_string(),
            effect_type: "builtin.stereo-mixer@1".to_string(),
            enabled: true,
            params: BTreeMap::from([("pan".to_string(), json!(1.0))]),
        };
        apply_audio_effect(&mut pan_buf, 48_000, &fx_pan);
        assert!(pan_buf[10][0].abs() < 1e-4 && pan_buf[10][1] > 0.5);

        // High-pass / low-pass attenuates high frequencies on low-pass
        let mut hf_buf: Vec<[f32; 2]> = (0..1024)
            .map(|i| {
                let s = (TAU * 10_000.0 * i as f32 / 48_000.0).sin() * 0.8;
                [s, s]
            })
            .collect();
        let fx_lp = EffectInstance {
            id: "lp".to_string(),
            effect_type: "builtin.high-low-pass@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("mode".to_string(), json!("lowpass")),
                ("frequency_hz".to_string(), json!(500.0)),
            ]),
        };
        apply_audio_effect(&mut hf_buf, 48_000, &fx_lp);
        let peak_after = hf_buf[256..]
            .iter()
            .map(|s| s[0].abs())
            .fold(0.0_f32, f32::max);
        assert!(
            peak_after < 0.08,
            "500Hz low-pass must heavily attenuate 10kHz sine"
        );
    }

    #[test]
    fn test_domain_accuracy_color_keying_spatial_and_transitions() {
        // 1. Video limiter clamps all RGB into broadcast legal studio swing [16, 235]
        let mut lim = make_test_frame(32, 24);
        lim.set_pixel(0, 0, [0, 0, 0, 255]);
        lim.set_pixel(1, 0, [255, 255, 255, 255]);
        apply_effect_chain(
            &mut lim,
            &[EffectInstance {
                id: "vl".to_string(),
                effect_type: "builtin.video-limiter@1".to_string(),
                enabled: true,
                params: BTreeMap::new(),
            }],
            0.0,
            1.0,
        );
        for px in lim.data.as_chunks::<4>().0 {
            assert!(px[0] >= 16 && px[0] <= 235);
            assert!(px[1] >= 16 && px[1] <= 235);
            assert!(px[2] >= 16 && px[2] <= 235);
        }

        // 2. Screen-key removes pure green screen pixels while keeping red foreground opaque
        let mut gs = RgbaFrame::new_solid(16, 16, [35, 184, 86, 255]);
        gs.set_pixel(8, 8, [230, 30, 40, 255]);
        apply_effect_chain(
            &mut gs,
            &[EffectInstance {
                id: "sk".to_string(),
                effect_type: "builtin.screen-key@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("screen".to_string(), json!("#23B856"))]),
            }],
            0.0,
            1.0,
        );
        assert!(
            gs.get_pixel(0, 0)[3] < 10,
            "Green screen background must key transparent"
        );
        assert!(
            gs.get_pixel(8, 8)[3] > 240,
            "Red subject must remain opaque"
        );

        // 3. All 14 single-clip wipes produce partial alpha transparency at completion=50%
        let wipe_slugs = [
            "linear-wipe",
            "radial-wipe",
            "venetian-blinds",
            "block-dissolve",
            "grid-wipe",
            "iris-wipe",
            "jaws",
            "light-wipe",
            "line-sweep",
            "scale-wipe",
            "radial-scale-wipe",
            "image-wipe",
            "gradient-wipe",
            "twister",
        ];
        for slug in wipe_slugs {
            let mut wf = make_test_frame(32, 24);
            apply_effect_chain(
                &mut wf,
                &[EffectInstance {
                    id: format!("w-{slug}"),
                    effect_type: format!("builtin.{slug}@1"),
                    enabled: true,
                    params: BTreeMap::from([("completion".to_string(), json!(50.0))]),
                }],
                0.5,
                1.0,
            );
            let min_a = wf
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[3])
                .min()
                .unwrap();
            let max_a = wf
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| p[3])
                .max()
                .unwrap();
            assert!(
                min_a < 180 && max_a > 120,
                "Wipe {slug} at 50% completion should have both wiped & visible regions (min={min_a}, max={max_a})"
            );
        }

        // 4. Card-wipe-transition and glass-wipe-transition produce distinct outputs at t=0.5
        let fa = RgbaFrame::new_solid(32, 24, [240, 60, 40, 255]);
        let fb = RgbaFrame::new_solid(32, 24, [40, 120, 240, 255]);
        let make_tr = |slug: &str| TransitionItem {
            id: slug.to_string(),
            from: "a".to_string(),
            to: "b".to_string(),
            transition_type: format!("builtin.{slug}@1"),
            start: 0.0,
            duration: 1.0,
            params: BTreeMap::new(),
            audio: "none".to_string(),
        };
        let out_card = apply_transition(&fa, &fb, &make_tr("card-wipe-transition"), 0.5);
        let out_glass = apply_transition(&fa, &fb, &make_tr("glass-wipe-transition"), 0.5);
        let out_diss = apply_transition(&fa, &fb, &make_tr("dissolve"), 0.5);
        assert_ne!(out_card.data, out_diss.data);
        assert_ne!(out_glass.data, out_diss.data);
        assert_ne!(out_card.data, out_glass.data);
    }
}
