//! Executable Pixel Shader Pipeline, Two-Clip Transition Blender, and 15-Node Audio DSP Processor.
//!
//! Dispatches all 328 `builtin.*@1` effects and transitions across dedicated modular sub-engines
//! parallelized with `rayon`, with zero generic fallback stubs.

use crate::catalog::{EffectStage, global_catalog};
use crate::luts::srgb_to_linear;
#[cfg(test)]
use crate::metal_kernels::try_apply_metal_gpu_effect;
use crate::metal_kernels::{build_metal_gpu_passes_for_effect, dispatch_metal_gpu_pass_chain};
use crate::shaders_color::apply_color_effect_with_temporal;
use crate::shaders_key_channel::apply_key_channel_effect;
use crate::shaders_sim_vr_time::apply_sim_vr_time_effect_with_temporal;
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

/// Returns `true` if `effect_id` (either full `builtin.<slug>@1` or bare `<slug>`) consumes
/// multi-frame temporal neighbors when rendered via `apply_effect_chain_with_temporal`.
pub fn is_temporal_effect(effect_id: &str) -> bool {
    let slug = effect_id
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(effect_id);
    matches!(
        slug,
        "echo"
            | "wide-time"
            | "timewarp"
            | "posterize-time"
            | "time-difference"
            | "time-displacement"
            | "warp-stabilizer"
            | "cc-wire-frame-offset"
            | "auto-contrast-temporal"
            | "auto-color-temporal"
            | "auto-levels-temporal"
    )
}

/// Applies an entire `EffectInstance` chain on `frame` at clip-local `local_time_sec`.
///
/// Consecutive enabled `MetalPixelPass` effects that map to Metal GPU compute kernels are
/// automatically batched into **one** `viva_apple_sys::metal_dispatch_rgba_chain` call
/// (1 upload, ping-pong GPU textures inside 1 `MTLCommandBuffer`, 1 readback) while preserving
/// exact stack order with interleaved CPU/temporal effects.
pub fn apply_effect_chain(
    frame: &mut RgbaFrame,
    effects: &[EffectInstance],
    local_time_sec: f64,
    clip_duration_sec: f64,
) {
    apply_effect_chain_inner(frame, effects, local_time_sec, clip_duration_sec, None);
}

/// Applies an entire `EffectInstance` chain on `frame` at clip-local `local_time_sec`, providing a
/// multi-frame temporal source sampler `sample_frame_at(tau_sec) -> RgbaFrame` so temporal effects
/// (`echo`, `wide-time`, `timewarp`, `posterize-time`, `time-difference`, `time-displacement`,
/// `warp-stabilizer`, `cc-wire-frame-offset`, `auto-contrast-temporal`, `auto-color-temporal`,
/// `auto-levels-temporal`) sample genuine historical/neighbor frames, while batching consecutive
/// GPU-accelerated effects inside **one** `MTLCommandBuffer` per contiguous GPU run.
pub fn apply_effect_chain_with_temporal<F>(
    frame: &mut RgbaFrame,
    effects: &[EffectInstance],
    local_time_sec: f64,
    clip_duration_sec: f64,
    sample_frame_at: F,
) where
    F: Fn(f64) -> RgbaFrame,
{
    apply_effect_chain_inner(
        frame,
        effects,
        local_time_sec,
        clip_duration_sec,
        Some(&sample_frame_at),
    );
}

fn apply_effect_chain_inner(
    frame: &mut RgbaFrame,
    effects: &[EffectInstance],
    local_time_sec: f64,
    clip_duration_sec: f64,
    sample_frame_at: Option<&dyn Fn(f64) -> RgbaFrame>,
) {
    if frame.width == 0 || frame.height == 0 {
        return;
    }
    let catalog = global_catalog();
    let progress = if clip_duration_sec > 1e-6 {
        (local_time_sec / clip_duration_sec).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let expected = (frame.width as usize)
        .saturating_mul(frame.height as usize)
        .saturating_mul(4);
    let gpu_eligible = frame.width >= 16 && frame.height >= 16 && frame.data.len() == expected;

    let mut pending_passes: Vec<(&'static str, &'static str, Vec<u8>)> = Vec::new();
    let mut pending_effects: Vec<&EffectInstance> = Vec::new();

    let flush_gpu_run = |frame: &mut RgbaFrame,
                         passes: &mut Vec<(&'static str, &'static str, Vec<u8>)>,
                         fx_run: &mut Vec<&EffectInstance>| {
        if passes.is_empty() {
            return;
        }
        if !dispatch_metal_gpu_pass_chain(frame, passes) {
            for fx in fx_run.iter() {
                let _ = dispatch_pixel_effect_cpu_with_temporal(
                    frame,
                    fx,
                    local_time_sec,
                    clip_duration_sec,
                    sample_frame_at,
                );
            }
        }
        passes.clear();
        fx_run.clear();
    };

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
        let slug = fx
            .effect_type
            .strip_prefix("builtin.")
            .and_then(|s| s.strip_suffix("@1"))
            .unwrap_or(&fx.effect_type);

        if gpu_eligible
            && let Some(passes) = build_metal_gpu_passes_for_effect(
                slug,
                &fx.params,
                frame.width,
                frame.height,
                local_time_sec,
                progress,
            )
        {
            pending_passes.extend(passes);
            pending_effects.push(fx);
        } else {
            flush_gpu_run(frame, &mut pending_passes, &mut pending_effects);
            let _ = dispatch_pixel_effect_cpu_with_temporal(
                frame,
                fx,
                local_time_sec,
                clip_duration_sec,
                sample_frame_at,
            );
        }
    }

    flush_gpu_run(frame, &mut pending_passes, &mut pending_effects);
}

/// Dispatches a single pixel-pass `EffectInstance` across Apple Metal GPU kernels and modular
/// `rayon` shader sub-engines. Returns `true` if handled (no generic fallback).
#[cfg(test)]
pub(crate) fn dispatch_pixel_effect(
    frame: &mut RgbaFrame,
    fx: &EffectInstance,
    t: f64,
    dur: f64,
) -> bool {
    dispatch_pixel_effect_with_temporal(frame, fx, t, dur, None)
}

#[cfg(test)]
pub(crate) fn dispatch_pixel_effect_with_temporal(
    frame: &mut RgbaFrame,
    fx: &EffectInstance,
    t: f64,
    dur: f64,
    sample_frame_at: Option<&dyn Fn(f64) -> RgbaFrame>,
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

    try_apply_metal_gpu_effect(frame, slug, p, t, progress)
        || dispatch_pixel_effect_cpu_with_temporal(frame, fx, t, dur, sample_frame_at)
}

fn dispatch_pixel_effect_cpu_with_temporal(
    frame: &mut RgbaFrame,
    fx: &EffectInstance,
    t: f64,
    dur: f64,
    sample_frame_at: Option<&dyn Fn(f64) -> RgbaFrame>,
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

    apply_color_effect_with_temporal(frame, slug, p, t, dur, sample_frame_at)
        || apply_spatial_effect(frame, slug, p, t, progress)
        || apply_key_channel_effect(frame, slug, p)
        || apply_stylize_gen_effect(frame, slug, p, t, progress)
        || apply_sim_vr_time_effect_with_temporal(frame, slug, p, t, dur, progress, sample_frame_at)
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

    #[test]
    fn test_all_7_metal_gpu_kernels_live_and_gpu_routing() {
        use crate::metal_kernels::{
            ColorGradeUniforms, DistortWarpUniforms, KeyingChannelUniforms, SpatialBlurUniforms,
            Stylize3DGenUniforms, TransitionUniforms, Vr360SimUniforms,
            dispatch_all_7_metal_kernels_self_test, try_apply_metal_gpu_effect,
            try_apply_metal_gpu_transition,
        };
        use std::mem::{align_of, offset_of, size_of};

        // 1. Verify exact MSL 3.x ABI sizes, alignments, and byte offsets
        assert_eq!(size_of::<ColorGradeUniforms>(), 36);
        assert_eq!(offset_of!(ColorGradeUniforms, color_space_mode), 32);

        assert_eq!(size_of::<SpatialBlurUniforms>(), 24);
        assert_eq!(align_of::<SpatialBlurUniforms>(), 8);
        assert_eq!(offset_of!(SpatialBlurUniforms, radius), 8);
        assert_eq!(offset_of!(SpatialBlurUniforms, mode), 20);

        assert_eq!(size_of::<DistortWarpUniforms>(), 80);
        assert_eq!(align_of::<DistortWarpUniforms>(), 16);
        assert_eq!(offset_of!(DistortWarpUniforms, center), 48);
        assert_eq!(offset_of!(DistortWarpUniforms, mode), 72);

        assert_eq!(size_of::<KeyingChannelUniforms>(), 32);
        assert_eq!(align_of::<KeyingChannelUniforms>(), 16);
        assert_eq!(offset_of!(KeyingChannelUniforms, tolerance), 16);
        assert_eq!(offset_of!(KeyingChannelUniforms, mode), 28);

        assert_eq!(size_of::<Stylize3DGenUniforms>(), 64);
        assert_eq!(align_of::<Stylize3DGenUniforms>(), 16);
        assert_eq!(offset_of!(Stylize3DGenUniforms, secondary_color), 16);
        assert_eq!(offset_of!(Stylize3DGenUniforms, intensity), 32);
        assert_eq!(offset_of!(Stylize3DGenUniforms, mode), 52);

        assert_eq!(size_of::<Vr360SimUniforms>(), 64);
        assert_eq!(align_of::<Vr360SimUniforms>(), 16);
        assert_eq!(offset_of!(Vr360SimUniforms, amount), 48);
        assert_eq!(offset_of!(Vr360SimUniforms, mode), 56);

        assert_eq!(size_of::<TransitionUniforms>(), 20);
        assert_eq!(offset_of!(TransitionUniforms, mode), 16);

        // 2. Execute ALL 7 MSL compute shaders live on the Apple Silicon Metal GPU
        let ran = dispatch_all_7_metal_kernels_self_test()
            .expect("All 7 Metal GPU compute kernels must execute cleanly on Apple Silicon");
        assert_eq!(
            ran,
            vec![
                "viva_color_grade_aces",
                "viva_spatial_blur",
                "viva_distort_warp",
                "viva_keying_channel",
                "viva_stylize_3d_gen",
                "viva_vr360_equirect",
                "viva_transition_blend",
            ]
        );

        // 3. Verify combined library source also compiles and runs on Metal GPU
        let combined = combined_metal_library_source();
        let gray = RgbaFrame::new_solid(32, 32, [100, 100, 100, 255]);
        let cg = ColorGradeUniforms {
            exposure_mul: 2.0,
            contrast: 1.0,
            saturation: 1.0,
            vibrance: 0.0,
            gamma_inv: 1.0,
            vignette: 0.0,
            aces_rgc_mix: 1.0,
            amount: 1.0,
            color_space_mode: 4,
        };
        let combined_out = viva_apple_sys::metal_dispatch_rgba_kernel(
            &combined,
            "viva_color_grade_aces",
            &gray.data,
            32,
            32,
            &cg.to_bytes(),
        )
        .expect("Combined 7-kernel MSL library must compile and run cleanly");
        assert_eq!(combined_out.len(), 32 * 32 * 4);

        // 4. Verify GPU-native effect routing for all core slugs & <16 fallback
        let mut small = RgbaFrame::new_solid(8, 8, [120, 120, 120, 255]);
        assert!(!try_apply_metal_gpu_effect(
            &mut small,
            "lumetri-basic",
            &BTreeMap::new(),
            0.0,
            0.0
        ));

        for (slug, params) in [
            (
                "lumetri-basic",
                BTreeMap::from([("exposure".to_string(), json!(1.0))]),
            ),
            (
                "ocio-color-space",
                BTreeMap::from([("target_space".to_string(), json!("p3-d65"))]),
            ),
            (
                "ocio-display",
                BTreeMap::from([("display".to_string(), json!("srgb"))]),
            ),
            (
                "ocio-aces-tonemap",
                BTreeMap::from([("exposure".to_string(), json!(0.5))]),
            ),
            (
                "gaussian-blur",
                BTreeMap::from([("radius".to_string(), json!(4.0))]),
            ),
            (
                "box-blur",
                BTreeMap::from([
                    ("radius".to_string(), json!(3.0)),
                    ("iterations".to_string(), json!(2.0)),
                ]),
            ),
            (
                "vr-rotate-sphere",
                BTreeMap::from([("yaw".to_string(), json!(90.0))]),
            ),
        ] {
            let mut f = make_test_frame(32, 32);
            let before = f.data.clone();
            assert!(
                try_apply_metal_gpu_effect(&mut f, slug, &params, 0.25, 0.5),
                "Expected Metal GPU dispatch to succeed for slug '{slug}'"
            );
            assert_ne!(
                f.data, before,
                "GPU kernel for '{slug}' should transform non-trivial pixels"
            );
        }

        // 5. Verify GPU-native two-clip transition routing & distinct blend math
        let fa = RgbaFrame::new_solid(32, 32, [240, 20, 20, 255]);
        let fb = RgbaFrame::new_solid(32, 32, [20, 20, 240, 255]);
        let pa = make_test_frame(32, 32);
        let mut pb = RgbaFrame::new_solid(32, 32, [30, 200, 230, 255]);
        for y in 0..32 {
            for x in 0..32 {
                pb.set_pixel(x, y, [30, ((x * 7) % 255) as u8, 220, 255]);
            }
        }

        let small_a = RgbaFrame::new_solid(8, 8, [255, 0, 0, 255]);
        let small_b = RgbaFrame::new_solid(8, 8, [0, 0, 255, 255]);
        assert!(
            try_apply_metal_gpu_transition(
                &small_a,
                &small_b,
                "cross-dissolve",
                &BTreeMap::new(),
                0.5
            )
            .is_none()
        );

        let gpu_diss =
            try_apply_metal_gpu_transition(&fa, &fb, "cross-dissolve", &BTreeMap::new(), 0.5)
                .expect("cross-dissolve GPU transition");
        let mid_d = gpu_diss.get_pixel(16, 16);
        assert!(
            (mid_d[0] as i32 - 130).abs() <= 4 && (mid_d[2] as i32 - 130).abs() <= 4,
            "cross-dissolve expected ~[130, 20, 130], got {mid_d:?}"
        );

        // Linear dissolve of pure black & pure white at t=0.5 is ~187 in sRGB (brighter than 128!)
        let black = RgbaFrame::new_solid(32, 32, [0, 0, 0, 255]);
        let white = RgbaFrame::new_solid(32, 32, [255, 255, 255, 255]);
        let gpu_lin = try_apply_metal_gpu_transition(
            &black,
            &white,
            "linear-dissolve",
            &BTreeMap::new(),
            0.5,
        )
        .expect("linear-dissolve GPU transition");
        assert!(
            gpu_lin.get_pixel(16, 16)[0] > 175,
            "scene-linear 50% mix of black+white should be ~187 sRGB, got {:?}",
            gpu_lin.get_pixel(16, 16)
        );

        let gpu_wipe = try_apply_metal_gpu_transition(
            &fa,
            &fb,
            "directional-wipe-transition",
            &BTreeMap::from([("softness".to_string(), json!(5.0))]),
            0.5,
        )
        .expect("directional-wipe-transition GPU");
        assert!(gpu_wipe.get_pixel(2, 16)[2] > 200);
        assert!(gpu_wipe.get_pixel(30, 16)[0] > 200);

        let gpu_iris = try_apply_metal_gpu_transition(
            &fa,
            &fb,
            "iris-wipe-transition",
            &BTreeMap::from([("softness".to_string(), json!(5.0))]),
            0.5,
        )
        .expect("iris-wipe-transition GPU");
        assert!(gpu_iris.get_pixel(16, 16)[2] > 200);
        assert!(gpu_iris.get_pixel(1, 1)[0] > 200);

        let gpu_warp = try_apply_metal_gpu_transition(
            &pa,
            &pb,
            "warpomatic-transition",
            &BTreeMap::from([("displacement".to_string(), json!(50.0))]),
            0.5,
        )
        .expect("warpomatic-transition GPU");
        let gpu_plain =
            try_apply_metal_gpu_transition(&pa, &pb, "cross-dissolve", &BTreeMap::new(), 0.5)
                .expect("cross-dissolve GPU");
        assert_ne!(
            gpu_warp.data, gpu_plain.data,
            "warpomatic-transition must warp geometry rather than plain dissolve"
        );
    }

    #[test]
    fn test_multi_frame_temporal_effects_sample_historical_frames() {
        assert!(is_temporal_effect("builtin.echo@1"));
        assert!(is_temporal_effect("posterize-time"));
        assert!(is_temporal_effect("builtin.wide-time@1"));
        assert!(is_temporal_effect("builtin.timewarp@1"));
        assert!(is_temporal_effect("builtin.time-difference@1"));
        assert!(is_temporal_effect("builtin.time-displacement@1"));
        assert!(is_temporal_effect("builtin.warp-stabilizer@1"));
        assert!(!is_temporal_effect("builtin.lumetri-basic@1"));
        assert!(!is_temporal_effect("gaussian-blur"));

        // Moving 6x6 white block traveling left-to-right at 40 px/s on a 64x32 black canvas
        let moving_dot = |tau: f64| -> RgbaFrame {
            let mut f = RgbaFrame::new_solid(64, 32, [0, 0, 0, 255]);
            let cx = (8.0 + tau * 40.0).round() as i32;
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let x = cx + dx;
                    let y = 16 + dy;
                    if (0..64).contains(&x) && (0..32).contains(&y) {
                        f.set_pixel(x as u32, y as u32, [255, 255, 255, 255]);
                    }
                }
            }
            f
        };

        // 1. Posterize-Time freezes frames onto quantized 1/fps cadence
        let post_fx = vec![EffectInstance {
            id: "pt".to_string(),
            effect_type: "builtin.posterize-time@1".to_string(),
            enabled: true,
            params: BTreeMap::from([("fps".to_string(), json!(4.0))]),
        }];
        let mut pf1 = moving_dot(0.30);
        let mut pf2 = moving_dot(0.45);
        apply_effect_chain_with_temporal(&mut pf1, &post_fx, 0.30, 1.0, moving_dot);
        apply_effect_chain_with_temporal(&mut pf2, &post_fx, 0.45, 1.0, moving_dot);
        let expected_q = moving_dot(0.25);
        assert_eq!(pf1.data, expected_q.data);
        assert_eq!(pf2.data, expected_q.data);
        assert_ne!(pf2.data, moving_dot(0.45).data);

        // 2. Echo composites genuinely distinct historical frames with decaying brightness
        for op in ["screen", "add", "average", "maximum"] {
            let echo_fx = vec![EffectInstance {
                id: "ec".to_string(),
                effect_type: "builtin.echo@1".to_string(),
                enabled: true,
                params: BTreeMap::from([
                    ("samples".to_string(), json!(4.0)),
                    ("echo_time".to_string(), json!(0.1)),
                    ("decay".to_string(), json!(0.7)),
                    ("operator".to_string(), json!(op)),
                ]),
            }];
            let mut ef = moving_dot(0.5);
            apply_effect_chain_with_temporal(&mut ef, &echo_fx, 0.5, 1.0, moving_dot);
            // At t=0.5, centers are x = 28 (t=0.5), 24 (t=0.4), 20 (t=0.3), 16 (t=0.2)
            let p_cur = ef.get_pixel(28, 16)[0];
            let p_h1 = ef.get_pixel(24, 16)[0];
            let p_h2 = ef.get_pixel(20, 16)[0];
            let p_h3 = ef.get_pixel(16, 16)[0];
            let p_empty = ef.get_pixel(55, 16)[0];
            assert!(
                p_cur > p_h1 && p_h1 > p_h2 && p_h2 > p_h3 && p_h3 > 15 && p_empty == 0,
                "Echo ({op}) expected decaying trails at x=28,24,20,16: got [{p_cur}, {p_h1}, {p_h2}, {p_h3}], empty={p_empty}"
            );
        }

        // 3. Time-Difference highlights moving object at both t and t-dt while keeping static bg black
        let diff_fx = vec![EffectInstance {
            id: "td".to_string(),
            effect_type: "builtin.time-difference@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("time_offset".to_string(), json!(0.2)),
                ("gain".to_string(), json!(2.0)),
            ]),
        }];
        let mut df = moving_dot(0.5);
        apply_effect_chain_with_temporal(&mut df, &diff_fx, 0.5, 1.0, moving_dot);
        assert_eq!(df.get_pixel(5, 5)[0], 0, "Static background must be black");
        assert!(
            df.get_pixel(28, 16)[0] > 200,
            "Current object position must highlight"
        );
        assert!(
            df.get_pixel(20, 16)[0] > 200,
            "Vacated previous object position must highlight"
        );

        // 4. Time-Displacement looks up distinct timestamps according to pixel luminance l in [-0.5, 0.5]
        let time_color = |tau: f64| -> RgbaFrame {
            let r = (tau * 200.0).round().clamp(0.0, 255.0) as u8;
            RgbaFrame::new_solid(32, 32, [r, 40, 255 - r, 255])
        };
        let mut guide = RgbaFrame::new_solid(32, 32, [0, 0, 0, 255]);
        for y in 16..32 {
            for x in 0..32 {
                guide.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let disp_fx = vec![EffectInstance {
            id: "tdisp".to_string(),
            effect_type: "builtin.time-displacement@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("max_displacement".to_string(), json!(0.6)),
                ("samples".to_string(), json!(17.0)),
            ]),
        }];
        apply_effect_chain_with_temporal(&mut guide, &disp_fx, 0.5, 1.0, time_color);
        // Top half (l=-0.5) samples tau=0.2 -> R=40; bottom half (l=+0.5) samples tau=0.8 -> R=160
        let top_r = guide.get_pixel(16, 4)[0];
        let bot_r = guide.get_pixel(16, 24)[0];
        assert!(
            (top_r as i32 - 40).abs() <= 2 && (bot_r as i32 - 160).abs() <= 2,
            "Time-displacement expected top R~40 (t-0.3) and bottom R~160 (t+0.3), got top={top_r}, bot={bot_r}"
        );

        // 5. Wide-Time & Timewarp accumulate genuine past + future neighbor frames
        for slug in ["wide-time", "timewarp"] {
            let wt_fx = vec![EffectInstance {
                id: slug.to_string(),
                effect_type: format!("builtin.{slug}@1"),
                enabled: true,
                params: BTreeMap::from([
                    ("samples".to_string(), json!(5.0)),
                    ("frame_step".to_string(), json!(0.1)),
                ]),
            }];
            let mut wf = moving_dot(0.5);
            apply_effect_chain_with_temporal(&mut wf, &wt_fx, 0.5, 1.0, moving_dot);
            // Neighbors span t=0.3 (x=20) to t=0.7 (x=36)
            assert!(
                wf.get_pixel(20, 16)[0] > 10 && wf.get_pixel(36, 16)[0] > 10,
                "{slug} must blend both past (x=20) and future (x=36) temporal frames"
            );
        }
    }

    #[test]
    fn test_warp_stabilizer_reduces_camera_jitter_centroid_variance() {
        // Synthetic 12-frame 30fps sequence of a bright textured rectangle under severe camera shake
        let fps = 30.0_f64;
        let jitter: [(i32, i32); 12] = [
            (0, 0),
            (5, -4),
            (-6, 5),
            (6, -3),
            (-5, 4),
            (4, -5),
            (-6, 4),
            (5, -4),
            (-4, 5),
            (6, -3),
            (-3, 3),
            (0, 0),
        ];

        let render_shaky = |tau: f64| -> RgbaFrame {
            let idx = (tau * fps).round().clamp(0.0, (jitter.len() - 1) as f64) as usize;
            let (jx, jy) = jitter[idx];
            let mut f = RgbaFrame::new_solid(96, 96, [10, 12, 16, 255]);
            let cx = 48 + jx;
            let cy = 48 + jy;
            for dy in -10..=10 {
                for dx in -10..=10 {
                    let x = cx + dx;
                    let y = cy + dy;
                    if (0..96).contains(&x) && (0..96).contains(&y) {
                        let px = if dx.abs() <= 2 || dy.abs() <= 2 {
                            [255, 255, 255, 255]
                        } else {
                            [215, 225, 235, 255]
                        };
                        f.set_pixel(x as u32, y as u32, px);
                    }
                }
            }
            f
        };

        let bright_centroid = |f: &RgbaFrame| -> (f64, f64) {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            let mut sw = 0.0_f64;
            for y in 0..f.height {
                for x in 0..f.width {
                    let px = f.get_pixel(x, y);
                    if px[0] > 120 {
                        let w = px[0] as f64;
                        sx += x as f64 * w;
                        sy += y as f64 * w;
                        sw += w;
                    }
                }
            }
            (sx / sw.max(1.0), sy / sw.max(1.0))
        };

        let rms_jitter = |pts: &[(f64, f64)]| -> f64 {
            let n = pts.len().max(1) as f64;
            let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
            let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
            let var = pts
                .iter()
                .map(|p| (p.0 - mx).powi(2) + (p.1 - my).powi(2))
                .sum::<f64>()
                / n;
            var.sqrt()
        };

        let stab_fx = vec![EffectInstance {
            id: "ws".to_string(),
            effect_type: "builtin.warp-stabilizer@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("smoothness".to_string(), json!(100.0)),
                ("fps".to_string(), json!(30.0)),
            ]),
        }];

        let dur = (jitter.len() - 1) as f64 / fps;
        let mut raw_centroids = Vec::new();
        let mut stab_centroids = Vec::new();

        for i in 2..10 {
            let t = i as f64 / fps;
            let raw = render_shaky(t);
            raw_centroids.push(bright_centroid(&raw));

            let mut stabilized = raw;
            apply_effect_chain_with_temporal(&mut stabilized, &stab_fx, t, dur, render_shaky);
            stab_centroids.push(bright_centroid(&stabilized));
        }

        let raw_rms = rms_jitter(&raw_centroids);
        let stab_rms = rms_jitter(&stab_centroids);
        assert!(
            raw_rms > 5.0 && stab_rms < raw_rms * 0.35,
            "warp-stabilizer must measurably cancel camera jitter: raw_rms={raw_rms:.2}px, stab_rms={stab_rms:.2}px"
        );
    }

    #[test]
    fn test_parameterized_wire_removal_vertical_arbitrary_and_clean_plate() {
        // 1. Vertical red wire at x=32 specified via [0..100]% params
        let mut vert = RgbaFrame::new_solid(64, 64, [40, 140, 210, 255]);
        for y in 0..64 {
            for x in 31..=33 {
                vert.set_pixel(x, y, [250, 15, 15, 255]);
            }
        }
        let fx_vert = EffectInstance {
            id: "wr-v".to_string(),
            effect_type: "builtin.cc-wire-removal@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("from_x".to_string(), json!(50.0)),
                ("from_y".to_string(), json!(0.0)),
                ("to_x".to_string(), json!(50.0)),
                ("to_y".to_string(), json!(100.0)),
                ("thickness".to_string(), json!(6.0)),
            ]),
        };
        apply_effect_chain(&mut vert, &[fx_vert], 0.0, 1.0);
        let healed_v = vert.get_pixel(32, 32);
        assert!(
            healed_v[0] < 60 && healed_v[1] > 125 && healed_v[2] > 195,
            "Vertical red wire should be cleanly erased: got {healed_v:?}"
        );
        assert_eq!(vert.get_pixel(8, 8), [40, 140, 210, 255]);

        // 2. Arbitrary-angle diagonal red wire using [0..1] normalized coordinates
        let mut diag = RgbaFrame::new_solid(64, 64, [60, 120, 185, 255]);
        // Draw red wire from (0.15, 0.80) -> (0.85, 0.20)
        for s in 0..=200 {
            let k = s as f32 / 200.0;
            let wx = (0.15 + 0.70 * k) * 64.0;
            let wy = (0.80 - 0.60 * k) * 64.0;
            for oy in -1i32..=1 {
                for ox in -1i32..=1 {
                    let px = (wx.round() as i32 + ox).clamp(0, 63) as u32;
                    let py = (wy.round() as i32 + oy).clamp(0, 63) as u32;
                    diag.set_pixel(px, py, [245, 20, 20, 255]);
                }
            }
        }
        // Unrelated red marker far from wire must remain untouched
        diag.set_pixel(8, 8, [245, 20, 20, 255]);

        let fx_diag = EffectInstance {
            id: "wr-d".to_string(),
            effect_type: "builtin.cc-wire-removal@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("from_x".to_string(), json!(0.15)),
                ("from_y".to_string(), json!(0.80)),
                ("to_x".to_string(), json!(0.85)),
                ("to_y".to_string(), json!(0.20)),
                ("thickness".to_string(), json!(8.0)),
            ]),
        };
        apply_effect_chain(&mut diag, &[fx_diag], 0.0, 1.0);
        let healed_d = diag.get_pixel(32, 32);
        assert!(
            healed_d[0] < 80 && healed_d[1] > 105 && healed_d[2] > 170,
            "Diagonal red wire at midpoint (32,32) should be erased: got {healed_d:?}"
        );
        assert_eq!(
            diag.get_pixel(8, 8),
            [245, 20, 20, 255],
            "Pixels outside the finite wire capsule must remain untouched"
        );

        // 3. cc-wire-frame-offset fills wire capsule from temporal clean plate when sampler is given
        let make_checker_plate = |with_wire: bool| -> RgbaFrame {
            let mut f = RgbaFrame::new_solid(64, 64, [0, 0, 0, 255]);
            for y in 0..64 {
                for x in 0..64 {
                    let bright = ((x / 4) + (y / 4)) % 2 == 0;
                    let c = if bright {
                        [50, 200, 120, 255]
                    } else {
                        [30, 80, 190, 255]
                    };
                    f.set_pixel(x, y, c);
                }
            }
            if with_wire {
                for y in 0..64 {
                    for x in 31..=33 {
                        f.set_pixel(x, y, [255, 10, 10, 255]);
                    }
                }
            }
            f
        };

        let clean_ref = make_checker_plate(false);
        let mut dirty = make_checker_plate(true);
        let fx_offset = vec![EffectInstance {
            id: "wfo".to_string(),
            effect_type: "builtin.cc-wire-frame-offset@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("from_x".to_string(), json!(50.0)),
                ("from_y".to_string(), json!(0.0)),
                ("to_x".to_string(), json!(50.0)),
                ("to_y".to_string(), json!(100.0)),
                ("thickness".to_string(), json!(6.0)),
                ("time_offset".to_string(), json!(0.1)),
            ]),
        }];
        apply_effect_chain_with_temporal(&mut dirty, &fx_offset, 0.0, 1.0, |tau| {
            make_checker_plate(tau < 0.05)
        });
        assert_eq!(
            dirty.get_pixel(32, 10),
            clean_ref.get_pixel(32, 10),
            "cc-wire-frame-offset must fill from time-shifted clean plate"
        );
        assert_eq!(dirty.get_pixel(32, 14), clean_ref.get_pixel(32, 14));
    }

    #[test]
    fn test_issue31_multipass_metal_gpu_chain_batching_and_expanded_coverage() {
        use crate::metal_kernels::{
            build_metal_gpu_pass, metal_chain_metrics, reset_metal_chain_metrics,
        };

        // 1. Verify ALL 46 expanded GPU slugs across all 6 single-frame MSL kernels produce valid passes
        //    and execute cleanly on Apple Silicon Metal GPU via metal_dispatch_rgba_chain.
        let gpu_slugs: &[(&str, &str)] = &[
            // Kernel 0: viva_color_grade_aces
            ("lumetri-basic", "viva_color_grade_aces"),
            ("brightness-contrast", "viva_color_grade_aces"),
            ("exposure", "viva_color_grade_aces"),
            ("hue-saturation", "viva_color_grade_aces"),
            ("vibrance", "viva_color_grade_aces"),
            ("tint", "viva_color_grade_aces"),
            ("ocio-color-space", "viva_color_grade_aces"),
            ("ocio-display", "viva_color_grade_aces"),
            ("ocio-aces-tonemap", "viva_color_grade_aces"),
            ("hdr-tonemap", "viva_color_grade_aces"),
            // Kernel 1: viva_spatial_blur
            ("gaussian-blur", "viva_spatial_blur"),
            ("blur", "viva_spatial_blur"),
            ("box-blur", "viva_spatial_blur"),
            ("fast-box-blur", "viva_spatial_blur"),
            ("directional-blur", "viva_spatial_blur"),
            ("sharpen", "viva_spatial_blur"),
            ("unsharp-mask", "viva_spatial_blur"),
            // Kernel 2: viva_distort_warp
            ("transform", "viva_distort_warp"),
            ("zoom", "viva_distort_warp"),
            ("mirror", "viva_distort_warp"),
            ("offset", "viva_distort_warp"),
            ("twirl", "viva_distort_warp"),
            ("bulge", "viva_distort_warp"),
            ("spherize", "viva_distort_warp"),
            ("wave-warp", "viva_distort_warp"),
            ("ripple", "viva_distort_warp"),
            ("turbulent-displace", "viva_distort_warp"),
            // Kernel 3: viva_keying_channel
            ("screen-key", "viva_keying_channel"),
            ("color-key", "viva_keying_channel"),
            ("luma-key", "viva_keying_channel"),
            ("spill-suppressor", "viva_keying_channel"),
            ("invert", "viva_keying_channel"),
            ("grayscale", "viva_keying_channel"),
            // Kernel 4: viva_stylize_3d_gen
            ("glow", "viva_stylize_3d_gen"),
            ("vignette", "viva_stylize_3d_gen"),
            ("cc-vignette", "viva_stylize_3d_gen"),
            ("add-grain", "viva_stylize_3d_gen"),
            ("noise", "viva_stylize_3d_gen"),
            ("posterize", "viva_stylize_3d_gen"),
            ("threshold", "viva_stylize_3d_gen"),
            ("find-edges", "viva_stylize_3d_gen"),
            ("emboss", "viva_stylize_3d_gen"),
            // Kernel 5: viva_vr360_equirect
            ("vr-rotate-sphere", "viva_vr360_equirect"),
            ("vr-plane-to-sphere", "viva_vr360_equirect"),
            ("vr-sphere-to-plane", "viva_vr360_equirect"),
            ("vr-chromatic-aberrations", "viva_vr360_equirect"),
            ("vr-chromatic-aberration", "viva_vr360_equirect"),
            ("vr-glow", "viva_vr360_equirect"),
        ];

        let base = make_test_frame(32, 32);
        for &(slug, expected_entry) in gpu_slugs {
            let (msl, entry, uniforms) =
                build_metal_gpu_pass(slug, &BTreeMap::new(), 32, 32, 0.5, 0.5)
                    .unwrap_or_else(|| panic!("build_metal_gpu_pass returned None for '{slug}'"));
            assert_eq!(entry, expected_entry, "wrong entry point for '{slug}'");
            assert!(!uniforms.is_empty());
            let spec = [viva_apple_sys::MetalPassSpec {
                msl_source: msl,
                entry_point: entry,
                uniform_bytes: &uniforms,
            }];
            let out = viva_apple_sys::metal_dispatch_rgba_chain(&base.data, 32, 32, &spec)
                .unwrap_or_else(|e| panic!("Metal GPU dispatch failed for '{slug}': {e}"));
            assert_eq!(out.len(), base.data.len());
        }

        // 2. Batch 3 consecutive GPU effects into EXACTLY ONE metal_dispatch_rgba_chain call
        let chain_3 = vec![
            EffectInstance {
                id: "g1".to_string(),
                effect_type: "builtin.exposure@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("exposure".to_string(), json!(0.8))]),
            },
            EffectInstance {
                id: "g2".to_string(),
                effect_type: "builtin.gaussian-blur@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("radius".to_string(), json!(4.0))]),
            },
            EffectInstance {
                id: "g3".to_string(),
                effect_type: "builtin.cc-vignette@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("amount".to_string(), json!(0.85))]),
            },
        ];

        let mut batched = make_test_frame(32, 32);
        reset_metal_chain_metrics();
        apply_effect_chain(&mut batched, &chain_3, 0.5, 2.0);
        let (dispatch_calls, pass_count) = metal_chain_metrics();
        assert_eq!(
            dispatch_calls, 1,
            "3 consecutive GPU effects MUST execute inside 1 MTLCommandBuffer chain call, got {dispatch_calls}"
        );
        // exposure (1) + separable gaussian-blur H+V (2) + cc-vignette (1) = 4 passes in 1 command buffer
        assert_eq!(
            pass_count, 4,
            "Expected 4 GPU passes inside 1 command buffer, got {pass_count}"
        );

        // Verify batched result equals running each effect sequentially one by one
        let mut sequential = make_test_frame(32, 32);
        for fx in &chain_3 {
            apply_effect_chain(&mut sequential, std::slice::from_ref(fx), 0.5, 2.0);
        }
        assert_eq!(
            batched.data, sequential.data,
            "Batched single-MTLCommandBuffer chain must match sequential per-effect output bit-for-bit"
        );

        // 3. Interleaved stack order: [GPU_1, GPU_2, CPU_temporal, GPU_3, GPU_4] -> exactly 2 GPU chain calls
        let interleaved = vec![
            EffectInstance {
                id: "i1".to_string(),
                effect_type: "builtin.brightness-contrast@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("brightness".to_string(), json!(15.0))]),
            },
            EffectInstance {
                id: "i2".to_string(),
                effect_type: "builtin.sharpen@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("amount".to_string(), json!(1.2))]),
            },
            EffectInstance {
                id: "i3".to_string(),
                effect_type: "builtin.auto-contrast-temporal@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("amount".to_string(), json!(1.0))]),
            },
            EffectInstance {
                id: "i4".to_string(),
                effect_type: "builtin.twirl@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("angle".to_string(), json!(45.0))]),
            },
            EffectInstance {
                id: "i5".to_string(),
                effect_type: "builtin.invert@1".to_string(),
                enabled: true,
                params: BTreeMap::from([("amount".to_string(), json!(0.5))]),
            },
        ];
        assert!(is_temporal_effect("builtin.auto-contrast-temporal@1"));
        assert!(is_temporal_effect("builtin.auto-color-temporal@1"));
        assert!(is_temporal_effect("builtin.auto-levels-temporal@1"));

        let mut inter_frame = make_test_frame(32, 32);
        reset_metal_chain_metrics();
        apply_effect_chain_with_temporal(&mut inter_frame, &interleaved, 0.5, 2.0, |_| {
            make_test_frame(32, 32)
        });
        let (inter_calls, last_passes) = metal_chain_metrics();
        assert_eq!(
            inter_calls, 2,
            "Interleaved [GPU, GPU, CPU, GPU, GPU] should issue exactly 2 batched GPU chain calls"
        );
        assert_eq!(last_passes, 2);

        // 4. Temporal auto-exposure flicker smoothing: a bright spike frame at t=0.5 surrounded by
        //    dark steady neighbor frames produces a distinctly smoothed histogram vs single-frame mode.
        let steady_dark = RgbaFrame::new_solid(32, 32, [45, 55, 65, 255]);
        let mut spike = RgbaFrame::new_solid(32, 32, [190, 195, 200, 255]);
        for y in 0..16 {
            for x in 0..32 {
                spike.set_pixel(x, y, [80, 90, 100, 255]);
            }
        }
        for slug in [
            "auto-contrast-temporal",
            "auto-levels-temporal",
            "auto-color-temporal",
        ] {
            let fx = vec![EffectInstance {
                id: format!("t-{slug}"),
                effect_type: format!("builtin.{slug}@1"),
                enabled: true,
                params: BTreeMap::from([("amount".to_string(), json!(1.0))]),
            }];
            let mut single = spike.clone();
            apply_effect_chain(&mut single, &fx, 0.5, 1.0);
            let mut temporal = spike.clone();
            apply_effect_chain_with_temporal(&mut temporal, &fx, 0.5, 1.0, |_| steady_dark.clone());
            assert_ne!(
                single.data, temporal.data,
                "{slug} must incorporate temporal neighbor histograms when sampler is provided"
            );
        }
    }

    #[test]
    fn test_issue31_all_328_manifest_schemas_aligned_and_first_param_effective() {
        let cat = global_catalog();

        // 1. Verify audio-delay default mix = 0.35 preserves dry signal
        let delay_manifest = cat
            .get("builtin.audio-delay@1")
            .expect("audio-delay manifest");
        let mix_spec = delay_manifest
            .params
            .iter()
            .find(|p| p.name == "mix")
            .expect("audio-delay must expose `mix`");
        match mix_spec.kind {
            EffectParamKind::Float { default, .. } => {
                assert!(
                    (default - 0.35).abs() < 1e-6,
                    "audio-delay default mix must be 0.35, got {default}"
                );
            }
            ref other => panic!("audio-delay mix must be Float, got {other:?}"),
        }
        let delay_fx = EffectInstance {
            id: "dly".to_string(),
            effect_type: "builtin.audio-delay@1".to_string(),
            enabled: true,
            params: default_params_for("builtin.audio-delay@1"),
        };
        let mut dry_check = vec![[0.0_f32; 2]; 256];
        dry_check[0] = [1.0, 1.0];
        apply_audio_effect(&mut dry_check, 48_000, &delay_fx);
        assert!(
            (dry_check[0][0] - 0.65).abs() < 1e-3,
            "audio-delay default mix=0.35 must preserve 65% dry impulse at sample 0, got {}",
            dry_check[0][0]
        );

        // Verify explicit Issue #31 schema keys on critical audio, temporal, and color manifests
        let check_keys = |id: &str, required: &[&str]| {
            let m = cat.get(id).unwrap_or_else(|| panic!("missing {id}"));
            let names: Vec<&str> = m.params.iter().map(|p| p.name.as_str()).collect();
            for &k in required {
                assert!(
                    names.contains(&k),
                    "{id} missing expected param '{k}' (has {names:?})"
                );
            }
        };
        check_keys(
            "builtin.audio-delay@1",
            &["delay_ms", "feedback", "mix", "frequency_hz"],
        );
        check_keys("builtin.audio-reverb@1", &["room_size", "damping", "mix"]);
        check_keys(
            "builtin.audio-flanger@1",
            &["rate_hz", "depth_ms", "feedback", "mix"],
        );
        check_keys(
            "builtin.audio-gate@1",
            &["threshold_db", "attack_ms", "release_ms", "floor_db"],
        );
        check_keys(
            "builtin.echo@1",
            &["echo_time", "samples", "decay", "operator"],
        );
        check_keys("builtin.posterize-time@1", &["fps"]);
        check_keys(
            "builtin.wide-time@1",
            &["samples", "frame_step", "smoothness"],
        );
        check_keys(
            "builtin.timewarp@1",
            &["samples", "frame_step", "smoothness"],
        );
        check_keys("builtin.time-difference@1", &["frame_step", "smoothness"]);
        check_keys("builtin.time-displacement@1", &["max_shift_sec", "samples"]);
        check_keys("builtin.warp-stabilizer@1", &["smoothness", "fps"]);
        check_keys(
            "builtin.cc-wire-removal@1",
            &["from_x", "from_y", "to_x", "to_y", "thickness"],
        );
        check_keys(
            "builtin.levels@1",
            &["in_black", "in_white", "gamma", "out_black", "out_white"],
        );
        check_keys("builtin.curves@1", &["lift", "gamma", "gain", "s_contrast"]);
        check_keys("builtin.threshold@1", &["threshold"]);
        check_keys("builtin.posterize@1", &["levels"]);
        check_keys("builtin.exposure@1", &["exposure", "offset", "gamma"]);
        check_keys("builtin.brightness-contrast@1", &["brightness", "contrast"]);
        check_keys(
            "builtin.hue-saturation@1",
            &["hue_deg", "saturation", "lightness"],
        );
        check_keys(
            "builtin.color-balance@1",
            &["shadows_r", "midtones_g", "highlights_b"],
        );
        check_keys("builtin.tint@1", &["amount", "map_white"]);
        check_keys(
            "builtin.tritone@1",
            &["highlights", "midtones", "shadows", "blend"],
        );
        check_keys(
            "builtin.cc-vignette@1",
            &["amount", "midpoint", "roundness", "feather"],
        );

        // 2. Exhaustive test across ALL 328 EffectManifests:
        //    Tweaking the declared first parameter away from its default produces a measurable
        //    change (or valid metadata state for MetadataControlPass nodes).
        let mut rich_frame = make_test_frame(32, 24);
        // Add a transparent matte corner, green-screen patch, bright highlight, and sharp impulse
        // pixel so matte chokers, keying, overbrights, dust-scratches, and selective color respond.
        for y in 0..3 {
            for x in 0..3 {
                rich_frame.set_pixel(x, y, [20, 40, 60, 0]);
            }
        }
        for y in 4..10 {
            for x in 4..10 {
                rich_frame.set_pixel(x, y, [35, 184, 86, 255]);
            }
        }
        rich_frame.set_pixel(16, 12, [255, 255, 255, 255]);
        rich_frame.set_pixel(17, 12, [255, 20, 20, 255]);
        rich_frame.set_pixel(24, 18, [56, 189, 248, 255]);

        let mut base_b = RgbaFrame::new_solid(32, 24, [40, 140, 220, 255]);
        for y in 0..24 {
            for x in 0..32 {
                base_b.set_pixel(x, y, [220 - (x * 5) as u8, 80 + (y * 6) as u8, 180, 255]);
            }
        }

        let tweak_value = |kind: &EffectParamKind| -> Value {
            match kind {
                EffectParamKind::Float { min, max, default } => {
                    let span = max - min;
                    let hi = (*default + span * 0.45).min(*max);
                    let lo = (*default - span * 0.45).max(*min);
                    if (hi - default).abs() >= (lo - default).abs() {
                        json!(hi)
                    } else {
                        json!(lo)
                    }
                }
                EffectParamKind::Int { min, max, default } => {
                    if *default < *max {
                        json!(*max)
                    } else {
                        json!(*min)
                    }
                }
                EffectParamKind::Bool { default } => json!(!default),
                EffectParamKind::ColorHex { default } => {
                    if default.eq_ignore_ascii_case("#EF4444") {
                        json!("#10B981")
                    } else {
                        json!("#EF4444")
                    }
                }
                EffectParamKind::Enum { options, default } => {
                    let alt = options
                        .iter()
                        .find(|o| *o != default)
                        .cloned()
                        .unwrap_or_else(|| default.clone());
                    json!(alt)
                }
                EffectParamKind::String { default } => json!(format!("{default}_ALT")),
            }
        };

        let mut failures: Vec<String> = Vec::new();
        for &id in ALL_328_EFFECT_IDS {
            let manifest = cat.get(id).expect("manifest exists");
            let first = &manifest.params[0];
            let defaults = default_params_for(id);
            let mut tweaked = defaults.clone();
            tweaked.insert(first.name.clone(), tweak_value(&first.kind));

            match manifest.stage {
                EffectStage::MetalPixelPass => {
                    let fx_def = EffectInstance {
                        id: format!("def-{id}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params: defaults,
                    };
                    let fx_twk = EffectInstance {
                        id: format!("twk-{id}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params: tweaked,
                    };
                    let mut f_def = rich_frame.clone();
                    let mut f_twk = rich_frame.clone();
                    apply_effect_chain(&mut f_def, &[fx_def], 1.25, 4.0);
                    apply_effect_chain(&mut f_twk, &[fx_twk], 1.25, 4.0);
                    if f_def.data == f_twk.data {
                        failures.push(format!("pixel {id} (first param '{}')", first.name));
                    }
                }

                EffectStage::TransitionBlendPass => {
                    let tr_def = TransitionItem {
                        id: format!("tdef-{id}"),
                        from: "a".to_string(),
                        to: "b".to_string(),
                        transition_type: id.to_string(),
                        start: 0.0,
                        duration: 1.0,
                        params: defaults,
                        audio: "none".to_string(),
                    };
                    let tr_twk = TransitionItem {
                        params: tweaked,
                        ..tr_def.clone()
                    };
                    // Use progress=0.25 where smooth vs linear/ease-in/ease-out all diverge
                    let out_def = apply_transition(&rich_frame, &base_b, &tr_def, 0.25);
                    let out_twk = apply_transition(&rich_frame, &base_b, &tr_twk, 0.25);
                    if out_def.data == out_twk.data {
                        failures.push(format!("transition {id} (first param '{}')", first.name));
                    }
                }

                EffectStage::AudioAcceleratePass => {
                    let make_pcm = || -> Vec<[f32; 2]> {
                        // 16384 frames (~341ms at 48kHz) with loud speech, quiet -46dB noise floor,
                        // and mid-level tail so delay, compressor, deesser, and noise gate all engage.
                        (0..16_384)
                            .map(|i| {
                                let t = i as f32 / 48_000.0;
                                let env = if i < 5_000 {
                                    1.0
                                } else if i < 12_000 {
                                    0.005
                                } else {
                                    0.2
                                };
                                let l = env
                                    * (0.45 * (TAU * 440.0 * t).sin()
                                        + 0.22 * (TAU * 6500.0 * t).sin());
                                let r = env * 0.40 * (TAU * 660.0 * t).cos();
                                [l, r]
                            })
                            .collect()
                    };
                    let fx_def = EffectInstance {
                        id: format!("adef-{id}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params: defaults,
                    };
                    let fx_twk = EffectInstance {
                        id: format!("atwk-{id}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params: tweaked,
                    };
                    let mut s_def = make_pcm();
                    let mut s_twk = make_pcm();
                    apply_audio_effect(&mut s_def, 48_000, &fx_def);
                    apply_audio_effect(&mut s_twk, 48_000, &fx_twk);
                    let max_diff = s_def
                        .iter()
                        .zip(s_twk.iter())
                        .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                        .fold(0.0_f32, f32::max);
                    if max_diff <= 1e-4 {
                        failures.push(format!(
                            "audio {id} (first param '{}', max_diff={max_diff})",
                            first.name
                        ));
                    }
                }

                EffectStage::MetadataControlPass => {
                    // Metadata control nodes must validate and leave pixels untouched cleanly
                    let fx_twk = EffectInstance {
                        id: format!("ctwk-{id}"),
                        effect_type: id.to_string(),
                        enabled: true,
                        params: tweaked,
                    };
                    let mut f = rich_frame.clone();
                    apply_effect_chain(&mut f, &[fx_twk], 0.5, 2.0);
                    assert_eq!(f.data, rich_frame.data);
                }
            }
        }
        assert!(
            failures.is_empty(),
            "Effects whose declared first parameter had no measurable effect ({}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn test_issue31_all_16_transitions_exact_endpoints_and_zero_ghosting() {
        let a = make_test_frame(40, 32);
        let mut b = RgbaFrame::new_solid(40, 32, [20, 180, 240, 255]);
        for y in 0..32 {
            for x in 0..40 {
                b.set_pixel(x, y, [20 + (x * 3) as u8, 180 - (y * 2) as u8, 240, 255]);
            }
        }

        let transition_slugs = [
            "dissolve",
            "linear-dissolve",
            "push",
            "wipe",
            "card-wipe-transition",
            "glass-wipe-transition",
            "block-dissolve-transition",
            "grid-wipe-transition",
            "iris-wipe-transition",
            "jaws-transition",
            "light-wipe-transition",
            "line-sweep-transition",
            "radial-scale-wipe-transition",
            "image-wipe-transition",
            "twister-transition",
            "warpomatic-transition",
        ];
        assert_eq!(transition_slugs.len(), 16);

        for slug in transition_slugs {
            let tr = TransitionItem {
                id: format!("tr-{slug}"),
                from: "a".to_string(),
                to: "b".to_string(),
                transition_type: format!("builtin.{slug}@1"),
                start: 0.0,
                duration: 1.0,
                params: BTreeMap::from([("easing".to_string(), json!("linear"))]),
                audio: "none".to_string(),
            };

            let at_start = apply_transition(&a, &b, &tr, 0.0);
            let at_neg = apply_transition(&a, &b, &tr, -0.25);
            let at_end = apply_transition(&a, &b, &tr, 1.0);
            let at_over = apply_transition(&a, &b, &tr, 1.25);

            assert_eq!(
                at_start.data, a.data,
                "Transition '{slug}' at progress=0.0 must equal exact clip A"
            );
            assert_eq!(
                at_neg.data, a.data,
                "Transition '{slug}' at progress<0.0 must equal exact clip A"
            );
            assert_eq!(
                at_end.data, b.data,
                "Transition '{slug}' at progress=1.0 must equal exact clip B"
            );
            assert_eq!(
                at_over.data, b.data,
                "Transition '{slug}' at progress>1.0 must equal exact clip B"
            );
        }

        // Specifically verify zero ghost pixels of A on grid-wipe-transition & jaws-transition near 0.999
        let solid_a = RgbaFrame::new_solid(48, 36, [255, 0, 0, 255]);
        let solid_b = RgbaFrame::new_solid(48, 36, [0, 0, 255, 255]);
        for slug in ["grid-wipe-transition", "jaws-transition"] {
            let tr = TransitionItem {
                id: format!("ghost-{slug}"),
                from: "a".to_string(),
                to: "b".to_string(),
                transition_type: format!("builtin.{slug}@1"),
                start: 0.0,
                duration: 1.0,
                params: BTreeMap::from([
                    ("easing".to_string(), json!("linear")),
                    ("softness".to_string(), json!(12.0)),
                ]),
                audio: "none".to_string(),
            };
            let near_end = apply_transition(&solid_a, &solid_b, &tr, 0.999);
            assert_eq!(
                near_end.data, solid_b.data,
                "Transition '{slug}' at progress=0.999 must leave zero ghost pixels of clip A!"
            );
            let near_start = apply_transition(&solid_a, &solid_b, &tr, 0.001);
            assert_eq!(
                near_start.data, solid_a.data,
                "Transition '{slug}' at progress=0.001 must leave zero premature pixels of clip B!"
            );
        }
    }

    #[test]
    fn test_issue31_all_18_camera_log_presets_distinct_and_monotone() {
        use crate::luts::{
            arri_logc3_to_linear, arri_logc4_to_linear, bmd_film_gen5_to_linear,
            red_log3g10_to_linear,
        };

        let all = CameraLogPreset::all();
        assert_eq!(all.len(), 18);

        let mut signatures: Vec<(CameraLogPreset, f32, f32)> = Vec::with_capacity(18);
        for &preset in all {
            // Verify monotonicity across [0.0, 1.0]
            let mut prev = -1.0_f32;
            for step in 0..=20 {
                let v = step as f32 / 20.0;
                let out = preset.transform_rgb([v, v, v]);
                assert!(
                    out[0].is_finite() && (0.0..=1.0).contains(&out[0]),
                    "Preset {:?} produced out-of-range value {:?}",
                    preset,
                    out
                );
                assert!(
                    out[0] >= prev - 1e-4,
                    "Preset {:?} violated monotonicity at v={v}: {} < {prev}",
                    preset,
                    out[0]
                );
                prev = out[0];
            }

            let mid = preset.transform_rgb([0.50, 0.50, 0.50])[0];
            let hi = preset.transform_rgb([0.85, 0.85, 0.85])[0];
            signatures.push((preset, mid, hi));
        }

        // Every single pair among the 18 CameraLogPreset curves must produce distinct mid-grey / highlight mappings
        for i in 0..signatures.len() {
            for j in (i + 1)..signatures.len() {
                let (pi, mid_i, hi_i) = signatures[i];
                let (pj, mid_j, hi_j) = signatures[j];
                let diff = (mid_i - mid_j).abs() + (hi_i - hi_j).abs();
                assert!(
                    diff > 0.005,
                    "CameraLogPreset {:?} (mid={mid_i:.4}, hi={hi_i:.4}) and {:?} (mid={mid_j:.4}, hi={hi_j:.4}) are too close (diff={diff:.5})",
                    pi,
                    pj
                );
            }
        }

        // Also verify the 4 standalone cinema Log transfer functions (ARRI LogC3/4, RED Log3G10, BMD Gen5)
        let cinema_mids = [
            arri_logc3_to_linear(0.50),
            arri_logc4_to_linear(0.50),
            red_log3g10_to_linear(0.50),
            bmd_film_gen5_to_linear(0.50),
        ];
        for i in 0..cinema_mids.len() {
            assert!(cinema_mids[i].is_finite() && cinema_mids[i] > 0.0);
            for j in (i + 1)..cinema_mids.len() {
                assert!((cinema_mids[i] - cinema_mids[j]).abs() > 0.02);
            }
        }
    }

    #[test]
    fn test_issue31_audio_dsp_state_zero_alloc_and_multiblock_continuity() {
        use crate::audio_dsp::{AudioDspState, process_audio_block_no_alloc};

        let sr = 48_000_u32;

        // 1. Delay: impulse in block 0 (512 samples) at delay_ms = 20ms (960 samples) rings cleanly
        //    at sample index 960 - 512 = 448 inside block 1, with identical buffer pointer & capacity.
        let fx_delay = EffectInstance {
            id: "dly-rt".to_string(),
            effect_type: "builtin.audio-delay@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("delay_ms".to_string(), json!(20.0)),
                ("feedback".to_string(), json!(0.5)),
                ("mix".to_string(), json!(0.4)),
                ("frequency_hz".to_string(), json!(8000.0)),
            ]),
        };
        let mut delay_state = AudioDspState::new(sr, &fx_delay);
        let (ptr_before, cap_before) = delay_state.delay_buffer_ptr_and_cap();
        assert!(cap_before >= sr as usize * 2);

        let mut blk0 = vec![[0.0_f32; 2]; 512];
        blk0[0] = [1.0, 1.0];
        let mut blk1 = vec![[0.0_f32; 2]; 512];
        let mut blk2 = vec![[0.0_f32; 2]; 1024];

        process_audio_block_no_alloc(&mut delay_state, &mut blk0, sr, &fx_delay);
        process_audio_block_no_alloc(&mut delay_state, &mut blk1, sr, &fx_delay);
        process_audio_block_no_alloc(&mut delay_state, &mut blk2, sr, &fx_delay);

        // Zero reallocation proof: backing pointer & capacity strictly unchanged
        assert_eq!(
            delay_state.delay_buffer_ptr_and_cap(),
            (ptr_before, cap_before)
        );

        // Sample 0 preserves 60% dry signal (mix=0.4)
        assert!((blk0[0][0] - 0.6).abs() < 1e-4);
        // Sample 960 (= blk1[448]) receives the exact first delayed repeat (0.4 * 1.0 = 0.4)!
        assert!(
            (blk1[448][0] - 0.4).abs() < 1e-3,
            "Expected delayed impulse 0.4 at blk1[448], got {}",
            blk1[448][0]
        );
        // Verify streaming 3 blocks matches single-shot apply_audio_effect bit-for-bit!
        let mut single_shot = vec![[0.0_f32; 2]; 2048];
        single_shot[0] = [1.0, 1.0];
        apply_audio_effect(&mut single_shot, sr, &fx_delay);
        let mut streamed = Vec::with_capacity(2048);
        streamed.extend_from_slice(&blk0);
        streamed.extend_from_slice(&blk1);
        streamed.extend_from_slice(&blk2);
        assert_eq!(
            streamed, single_shot,
            "Streaming AudioDspState delay must match single-shot output bit-for-bit"
        );

        // 2. Schroeder Reverb: impulse in block 0 rings cleanly into block 1 & block 2 with zero realloc
        let fx_reverb = EffectInstance {
            id: "rev-rt".to_string(),
            effect_type: "builtin.audio-reverb@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("room_size".to_string(), json!(0.65)),
                ("damping".to_string(), json!(0.45)),
                ("mix".to_string(), json!(0.35)),
            ]),
        };
        let mut rev_state = AudioDspState::new(sr, &fx_reverb);
        let rev_ptr_before = rev_state
            .reverb_comb0_ptr_and_cap()
            .expect("reverb pre-allocated");

        let mut r0 = vec![[0.0_f32; 2]; 1024];
        r0[0] = [0.95, 0.95];
        let mut r1 = vec![[0.0_f32; 2]; 1536];
        let mut r2 = vec![[0.0_f32; 2]; 1536];

        process_audio_block_no_alloc(&mut rev_state, &mut r0, sr, &fx_reverb);
        process_audio_block_no_alloc(&mut rev_state, &mut r1, sr, &fx_reverb);
        process_audio_block_no_alloc(&mut rev_state, &mut r2, sr, &fx_reverb);

        assert_eq!(rev_state.reverb_comb0_ptr_and_cap(), Some(rev_ptr_before));

        let tail_r1: f32 = r1.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum();
        let tail_r2: f32 = r2.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum();
        assert!(
            tail_r1 > 1e-4 && tail_r2 > 1e-5,
            "Reverb impulse from block 0 must ring cleanly across block 1 ({tail_r1}) and block 2 ({tail_r2})"
        );

        let mut rev_single = vec![[0.0_f32; 2]; 4096];
        rev_single[0] = [0.95, 0.95];
        apply_audio_effect(&mut rev_single, sr, &fx_reverb);
        let mut rev_streamed = Vec::with_capacity(4096);
        rev_streamed.extend_from_slice(&r0);
        rev_streamed.extend_from_slice(&r1);
        rev_streamed.extend_from_slice(&r2);
        assert_eq!(
            rev_streamed, rev_single,
            "Streaming AudioDspState reverb must match single-shot output bit-for-bit"
        );

        // 3. Biquad EQ streaming continuity across block boundary matches single-shot bit-for-bit
        let fx_eq = EffectInstance {
            id: "eq-rt".to_string(),
            effect_type: "builtin.parametric-eq@1".to_string(),
            enabled: true,
            params: BTreeMap::from([
                ("low_gain_db".to_string(), json!(6.0)),
                ("presence_freq_hz".to_string(), json!(3000.0)),
                ("presence_cut_db".to_string(), json!(-4.5)),
                ("high_gain_db".to_string(), json!(3.0)),
            ]),
        };
        let src_wave: Vec<[f32; 2]> = (0..1024)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let s = 0.4 * (TAU * 150.0 * t).sin() + 0.3 * (TAU * 3000.0 * t).cos();
                [s, -s]
            })
            .collect();
        let mut eq_single = src_wave.clone();
        apply_audio_effect(&mut eq_single, sr, &fx_eq);

        let mut eq_state = AudioDspState::new(sr, &fx_eq);
        let mut eq_streamed = src_wave;
        for chunk in eq_streamed.chunks_mut(128) {
            process_audio_block_no_alloc(&mut eq_state, chunk, sr, &fx_eq);
        }
        assert_eq!(
            eq_streamed, eq_single,
            "Streaming AudioDspState biquad EQ must match single-shot bit-for-bit across 128-sample blocks"
        );
    }
}
