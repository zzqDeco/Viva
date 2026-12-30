//! Perspective & 3D Lighting (15 nodes), Stylize & Film Grain (33 nodes),
//! and Procedural Generators, Lighting & Text HUDs (32 nodes) = 80 nodes.

use crate::processor::{
    RgbaFrame, bool_param_val, fbm_2d, hash2f, hsl_to_rgb, lerp, luma_709, map_pixels_par, num,
    parse_hex_rgb, perlin_2d, render_xy_par, rgb_to_hsl, rgba_f_to_u8, rgba_u8_to_f, smoothstep,
    str_param, voronoi_2d,
};
use crate::shaders_spatial::gaussian_blur_separable;
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};

/// Minimal crisp 5x7 uppercase + digit + punctuation bitmap glyph rows (MSB = leftmost pixel).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        _ => [0x00; 7],
    }
}

type LightningSegment = ((f32, f32), (f32, f32), f32);

struct TextDrawStyle {
    origin: (i32, i32),
    scale: i32,
    color: [f32; 3],
    opacity: f32,
    curved: bool,
}

fn draw_bitmap_text(frame: &mut RgbaFrame, text: &str, style: TextDrawStyle) {
    let sc = style.scale.max(1);
    let w = frame.width as i32;
    let h = frame.height as i32;
    let n = text.chars().count().max(1) as f32;

    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let curve_dy = if style.curved {
            let phase = (ci as f32 / n) * PI;
            -(phase.sin() * (sc as f32 * 5.0)).round() as i32
        } else {
            0
        };
        let gx = style.origin.0 + (ci as i32) * 6 * sc;
        let gy = style.origin.1 + curve_dy;

        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 0 {
                    continue;
                }
                // Drop shadow + crisp foreground block
                for sy in 0..sc {
                    for sx in 0..sc {
                        let px = gx + rx * sc + sx;
                        let py = gy + (ry as i32) * sc + sy;
                        let shx = px + (sc / 2).max(1);
                        let shy = py + (sc / 2).max(1);
                        if shx >= 0 && shx < w && shy >= 0 && shy < h {
                            let bg = rgba_u8_to_f(frame.get_pixel(shx as u32, shy as u32));
                            frame.set_pixel(
                                shx as u32,
                                shy as u32,
                                rgba_f_to_u8([
                                    bg[0] * (1.0 - 0.5 * style.opacity),
                                    bg[1] * (1.0 - 0.5 * style.opacity),
                                    bg[2] * (1.0 - 0.5 * style.opacity),
                                    bg[3],
                                ]),
                            );
                        }
                        if px >= 0 && px < w && py >= 0 && py < h {
                            let bg = rgba_u8_to_f(frame.get_pixel(px as u32, py as u32));
                            frame.set_pixel(
                                px as u32,
                                py as u32,
                                rgba_f_to_u8([
                                    lerp(bg[0], style.color[0], style.opacity),
                                    lerp(bg[1], style.color[1], style.opacity),
                                    lerp(bg[2], style.color[2], style.opacity),
                                    bg[3].max(style.opacity),
                                ]),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Minimum distance from point `(px, py)` to line segment `(ax, ay)-(bx, by)`.
#[inline]
fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let l2 = vx * vx + vy * vy;
    let t = if l2 > 1e-8 {
        ((wx * vx + wy * vy) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + t * vx);
    let dy = py - (ay + t * vy);
    (dx * dx + dy * dy).sqrt()
}

/// Recursive midpoint displacement polyline generator for procedural lightning bolts.
fn subdivide_lightning(
    a: (f32, f32),
    b: (f32, f32),
    depth: u32,
    disp: f32,
    seed: u32,
    out: &mut Vec<LightningSegment>,
    thickness: f32,
) {
    if depth == 0 {
        out.push((a, b, thickness));
        return;
    }
    let mx = 0.5 * (a.0 + b.0);
    let my = 0.5 * (a.1 + b.1);
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = (dx * dx + dy * dy).sqrt().max(1e-5);
    let nx = -dy / len;
    let ny = dx / len;
    let jitter = (hash2f((mx * 1000.0) as i32, (my * 1000.0) as i32, seed ^ depth) - 0.5) * 2.0;
    let mid = (mx + nx * jitter * disp, my + ny * jitter * disp);
    subdivide_lightning(
        a,
        mid,
        depth - 1,
        disp * 0.55,
        seed.wrapping_mul(31),
        out,
        thickness,
    );
    subdivide_lightning(
        mid,
        b,
        depth - 1,
        disp * 0.55,
        seed.wrapping_mul(17) ^ 0x9E37,
        out,
        thickness,
    );
}

#[inline]
fn median_of_slice(vals: &mut [u8]) -> u8 {
    vals.sort_unstable();
    vals[vals.len() / 2]
}

/// Computes 24 log-spaced frequency band bar heights in `[0.0, 0.46]` via a real
/// Hann-windowed in-place radix-2 Cooley-Tukey FFT on a stereo PCM slice (`len >= 64`).
fn compute_log_spectrum_bands(pcm: &[[f32; 2]], num_bands: usize) -> Vec<f32> {
    let mut n_fft = 1024usize;
    while n_fft > pcm.len() && n_fft > 64 {
        n_fft >>= 1;
    }
    let start = (pcm.len() - n_fft) / 2;
    let denom = (n_fft.saturating_sub(1)).max(1) as f32;
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];
    for k in 0..n_fft {
        let hann = 0.5 * (1.0 - (TAU * k as f32 / denom).cos());
        let mono = 0.5 * (pcm[start + k][0] + pcm[start + k][1]);
        re[k] = mono * hann;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n_fft {
        let mut bit = n_fft >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Iterative radix-2 butterflies
    let mut len = 2usize;
    while len <= n_fft {
        let half = len >> 1;
        let ang = -TAU / len as f32;
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let mut i = 0usize;
        while i < n_fft {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }

    // Single-sided Hann-coherent-gain-normalized magnitudes for bins 0..=n_fft/2
    let nyquist_bin = n_fft / 2;
    let scale = 4.0 / n_fft as f32;
    let mut mag = vec![0.0_f32; nyquist_bin + 1];
    for (k, m) in mag.iter_mut().enumerate() {
        *m = (re[k] * re[k] + im[k] * im[k]).sqrt() * scale;
    }

    let mut bands = vec![0.0_f32; num_bands];
    let nb = num_bands.max(1) as f32;
    for (b, amp_slot) in bands.iter_mut().enumerate() {
        let f_lo = (nyquist_bin as f32).powf(b as f32 / nb);
        let f_hi = (nyquist_bin as f32).powf((b + 1) as f32 / nb);
        let k0 = (f_lo.floor() as usize).clamp(1, nyquist_bin);
        let k1 = (f_hi.ceil() as usize).clamp(k0, nyquist_bin);
        let mut peak = 0.0_f32;
        for &v in &mag[k0..=k1] {
            if v > peak {
                peak = v;
            }
        }
        let db = 20.0 * peak.max(1e-6).log10();
        let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        *amp_slot = norm * 0.46;
    }
    bands
}

/// Dispatches all 15 Perspective/3D + 33 Stylize/Grain + 32 Generate/Text effects. Returns `true` if handled.
pub(crate) fn apply_stylize_gen_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    t: f64,
    progress: f64,
    audio_pcm_window: Option<&[[f32; 2]]>,
) -> bool {
    let w = frame.width.max(1);
    let h = frame.height.max(1);
    let wf = w as f32;
    let hf = h as f32;
    let wi = w as i32;
    let hi = h as i32;

    match slug {
        // =====================================================================
        // Perspective & 3D Lighting (15 nodes)
        // =====================================================================
        "basic-3d" => {
            // Exact ray-plane intersection of a 3D tilted/swiveled quad with Phong shading
            let rx = (num(p, "rx", 18.0) as f32).to_radians();
            let ry = (num(p, "ry", -22.0) as f32).to_radians();
            let dist = (num(p, "distance", 150.0) as f32 / 150.0).clamp(0.3, 4.0) * 1.8;
            let spec_on = num(p, "opacity", 0.75) as f32;
            let (cx, sx) = (rx.cos(), rx.sin());
            let (cy, sy) = (ry.cos(), ry.sin());
            // Rotated plane basis vectors (U, V) and normal N = Ry * Rx * basis
            let u_vec = [cy, 0.0, -sy];
            let v_vec = [sy * sx, cx, cy * sx];
            let n_vec = [sy * cx, -sx, cy * cx];
            let light = [0.4_f32, -0.45, 0.8];
            let l_len = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
            let light = [light[0] / l_len, light[1] / l_len, light[2] / l_len];
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let ray = [
                    (x as f32 / wf - 0.5) * 2.0,
                    (y as f32 / hf - 0.5) * 2.0,
                    -dist,
                ];
                let denom = ray[0] * n_vec[0] + ray[1] * n_vec[1] + ray[2] * n_vec[2];
                if denom.abs() < 1e-4 {
                    return [0, 0, 0, 0];
                }
                // Camera at (0,0,dist), plane through origin
                let t_hit = -(dist * n_vec[2]) / denom;
                if t_hit <= 0.0 {
                    return [0, 0, 0, 0];
                }
                let hit = [ray[0] * t_hit, ray[1] * t_hit, dist + ray[2] * t_hit];
                let pu = hit[0] * u_vec[0] + hit[1] * u_vec[1] + hit[2] * u_vec[2];
                let pv = hit[0] * v_vec[0] + hit[1] * v_vec[1] + hit[2] * v_vec[2];
                let su = pu * 0.5 + 0.5;
                let sv = pv * 0.5 + 0.5;
                if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) {
                    return [0, 0, 0, 0];
                }
                let mut c = src.sample_catmull_rom_uv(su, sv);
                let ndotl = (n_vec[0] * light[0] + n_vec[1] * light[1] + n_vec[2] * light[2]).abs();
                let diff = 0.45 + 0.55 * ndotl;
                let spec = ndotl.powi(18) * 0.32 * spec_on;
                for ch in &mut c[..3] {
                    *ch = (*ch * diff + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "bevel-alpha" => {
            let intensity = (num(p, "opacity", 0.75) as f32).clamp(0.0, 2.0);
            let light_ang = (num(p, "ry", -45.0) as f32).to_radians();
            let lx = light_ang.cos();
            let ly = light_ang.sin();
            let blurred = gaussian_blur_separable(frame, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let al =
                    blurred.get_pixel((x as i32 - 1).clamp(0, wi - 1) as u32, y)[3] as f32 / 255.0;
                let ar =
                    blurred.get_pixel((x as i32 + 1).clamp(0, wi - 1) as u32, y)[3] as f32 / 255.0;
                let au =
                    blurred.get_pixel(x, (y as i32 - 1).clamp(0, hi - 1) as u32)[3] as f32 / 255.0;
                let ad =
                    blurred.get_pixel(x, (y as i32 + 1).clamp(0, hi - 1) as u32)[3] as f32 / 255.0;
                let gx = ar - al;
                let gy = ad - au;
                let bevel = (gx * lx + gy * ly) * 2.2 * intensity;
                rgba_f_to_u8([
                    (c[0] + bevel).clamp(0.0, 1.0),
                    (c[1] + bevel).clamp(0.0, 1.0),
                    (c[2] + bevel).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "bevel-edges" => {
            let thick = (num(p, "distance", 12.0) as f32 * 0.08).clamp(2.0, wf.min(hf) * 0.25);
            let strength = (num(p, "opacity", 0.75) as f32).clamp(0.0, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let xf = x as f32;
                let yf = y as f32;
                let d_l = xf;
                let d_r = wf - 1.0 - xf;
                let d_t = yf;
                let d_b = hf - 1.0 - yf;
                let min_d = d_l.min(d_r).min(d_t).min(d_b);
                let mut shade = 0.0_f32;
                if min_d < thick {
                    let w_edge = 1.0 - min_d / thick;
                    if (min_d - d_t).abs() < 1e-3 || (min_d - d_l).abs() < 1e-3 {
                        shade = 0.38 * w_edge * strength;
                    } else {
                        shade = -0.38 * w_edge * strength;
                    }
                }
                rgba_f_to_u8([
                    (c[0] + shade).clamp(0.0, 1.0),
                    (c[1] + shade).clamp(0.0, 1.0),
                    (c[2] + shade).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "drop-shadow" => {
            let dist = (num(p, "distance", 10.0) as f32 * 0.08).clamp(1.0, 48.0);
            let ang = (num(p, "ry", 135.0) as f32).to_radians();
            let opacity = (num(p, "opacity", 0.65) as f32).clamp(0.0, 1.0);
            let ox = ang.cos() * dist;
            let oy = ang.sin() * dist;
            let blurred = gaussian_blur_separable(frame, 3.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let fg = rgba_u8_to_f(src.get_pixel(x, y));
                let sh = blurred.sample_bilinear(x as f32 - ox, y as f32 - oy)[3] * opacity;
                // Source-over foreground on top of black drop shadow
                let out_a = fg[3] + sh * (1.0 - fg[3]);
                let out_r = fg[0] * fg[3];
                let out_g = fg[1] * fg[3];
                let out_b = fg[2] * fg[3];
                if out_a > 1e-4 {
                    rgba_f_to_u8([out_r / out_a, out_g / out_a, out_b / out_a, out_a])
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "radial-shadow" => {
            let opacity = (num(p, "opacity", 0.65) as f32).clamp(0.0, 1.0);
            let lx = wf * 0.25;
            let ly = hf * 0.25;
            let blurred = gaussian_blur_separable(frame, 2.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let fg = rgba_u8_to_f(src.get_pixel(x, y));
                let sx = lerp(x as f32, lx, 0.12);
                let sy = lerp(y as f32, ly, 0.12);
                let sh = blurred.sample_bilinear(sx, sy)[3] * opacity;
                let out_a = fg[3] + sh * (1.0 - fg[3]);
                if out_a > 1e-4 {
                    rgba_f_to_u8([
                        (fg[0] * fg[3]) / out_a,
                        (fg[1] * fg[3]) / out_a,
                        (fg[2] * fg[3]) / out_a,
                        out_a,
                    ])
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "cc-sphere" => {
            // Exact analytic ray-sphere intersection + spherical UV + Blinn-Phong lighting
            let rx = (num(p, "rx", 0.0) as f32).to_radians();
            let ry = (num(p, "ry", t * 35.0) as f32).to_radians();
            let radius = (num(p, "distance", 150.0) as f32 / 180.0).clamp(0.2, 0.98);
            let light_str = (num(p, "opacity", 0.85) as f32).clamp(0.0, 2.0);
            let light = [0.45_f32, -0.45, 0.77];
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let px = (x as f32 / wf - 0.5) * 2.0 / radius;
                let py = (y as f32 / hf - 0.5) * 2.0 / radius;
                let r2 = px * px + py * py;
                if r2 > 1.0 {
                    return [0, 0, 0, 0];
                }
                let pz = (1.0 - r2).sqrt();
                let n = [px, py, pz];
                // Rotate normal for texture lookup
                let nx1 = n[0] * ry.cos() + n[2] * ry.sin();
                let nz1 = -n[0] * ry.sin() + n[2] * ry.cos();
                let ny2 = n[1] * rx.cos() - nz1 * rx.sin();
                let nz2 = n[1] * rx.sin() + nz1 * rx.cos();
                let u = (nx1.atan2(nz2) / TAU + 0.5).rem_euclid(1.0);
                let v = (ny2.clamp(-1.0, 1.0).asin() / PI + 0.5).clamp(0.0, 1.0);
                let mut c = src.sample_bilinear_uv_wrap_x(u, v);
                let diff = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).max(0.0);
                let half = [light[0], light[1], light[2] + 1.0];
                let hlen = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
                let ndoth = ((n[0] * half[0] + n[1] * half[1] + n[2] * half[2]) / hlen).max(0.0);
                let spec = ndoth.powi(32) * 0.55 * light_str;
                let shade = 0.22 + 0.78 * diff * light_str;
                for ch in &mut c[..3] {
                    *ch = (*ch * shade + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "cc-cylinder" => {
            // Exact analytic ray-cylinder intersection + cylindrical UV + Phong lighting
            let ry = (num(p, "ry", t * 35.0) as f32).to_radians();
            let radius = (num(p, "distance", 150.0) as f32 / 190.0).clamp(0.2, 0.98);
            let light_str = (num(p, "opacity", 0.85) as f32).clamp(0.0, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let px = (x as f32 / wf - 0.5) * 2.0 / radius;
                let v = y as f32 / hf;
                if px.abs() > 1.0 {
                    return [0, 0, 0, 0];
                }
                let pz = (1.0 - px * px).sqrt();
                let theta = px.atan2(pz) + ry;
                let u = (theta / TAU + 0.5).rem_euclid(1.0);
                let mut c = src.sample_bilinear_uv_wrap_x(u, v);
                let diff = (px * 0.45 + pz * 0.89).max(0.0);
                let spec = (px * 0.24 + pz * 0.97).max(0.0).powi(24) * 0.45 * light_str;
                let shade = 0.25 + 0.75 * diff * light_str;
                for ch in &mut c[..3] {
                    *ch = (*ch * shade + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "cc-environment" => {
            // Spherical environment reflection lighting modulation
            let strength = (num(p, "opacity", 0.55) as f32).clamp(0.0, 2.0);
            let yaw = (num(p, "ry", t * 25.0) as f32).to_radians();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let u = (x as f32 / wf + yaw / TAU).rem_euclid(1.0);
                let v = y as f32 / hf;
                // Procedural sky/horizon/ground studio HDRI reflection
                let sky = [0.22, 0.48, 0.85];
                let horizon = [0.95, 0.88, 0.76];
                let ground = [0.14, 0.16, 0.22];
                let env = if v < 0.5 {
                    let k = (v * 2.0).powf(1.6);
                    [
                        lerp(sky[0], horizon[0], k),
                        lerp(sky[1], horizon[1], k),
                        lerp(sky[2], horizon[2], k),
                    ]
                } else {
                    let k = ((v - 0.5) * 2.0).powf(0.7);
                    [
                        lerp(horizon[0], ground[0], k),
                        lerp(horizon[1], ground[1], k),
                        lerp(horizon[2], ground[2], k),
                    ]
                };
                let sun = (-(u - 0.5).powi(2) * 30.0 - (v - 0.35).powi(2) * 40.0).exp() * 0.6;
                rgba_f_to_u8([
                    lerp(
                        c[0],
                        (c[0] * env[0] * 1.4 + sun).clamp(0.0, 1.0),
                        strength * 0.6,
                    ),
                    lerp(
                        c[1],
                        (c[1] * env[1] * 1.4 + sun).clamp(0.0, 1.0),
                        strength * 0.6,
                    ),
                    lerp(
                        c[2],
                        (c[2] * env[2] * 1.4 + sun).clamp(0.0, 1.0),
                        strength * 0.6,
                    ),
                    c[3],
                ])
            });
        }

        "cc-spotlight" => {
            let intensity = (num(p, "opacity", 1.1) as f32).clamp(0.0, 3.0);
            let cone = (num(p, "distance", 150.0) as f32 / 300.0).clamp(0.1, 1.2);
            let lx = 0.2_f32;
            let ly = 0.15_f32;
            let tx = 0.55_f32;
            let ty = 0.55_f32;
            let dtx = tx - lx;
            let dty = ty - ly;
            let dlen = (dtx * dtx + dty * dty).sqrt().max(1e-4);
            let dir = (dtx / dlen, dty / dlen);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let vx = u - lx;
                let vy = v - ly;
                let dist = (vx * vx + vy * vy).sqrt().max(1e-4);
                let cos_ang = (vx * dir.0 + vy * dir.1) / dist;
                let spot = smoothstep(1.0 - cone * 0.55, 1.0 - cone * 0.12, cos_ang);
                let atten = 1.0 / (1.0 + dist * dist * 1.6);
                let light = 0.18 + spot * atten * 1.65 * intensity;
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c[0] * light).clamp(0.0, 1.0),
                    (c[1] * light * 0.98).clamp(0.0, 1.0),
                    (c[2] * light * 0.92).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "3d-glasses" => {
            // Red/Cyan stereoscopic anaglyph convergence offset
            let shift = (num(p, "distance", 150.0) as f32 * 0.035).clamp(1.0, 24.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let left = src.sample_bilinear(x as f32 - shift, y as f32);
                let right = src.sample_bilinear(x as f32 + shift, y as f32);
                rgba_f_to_u8([left[0], right[1], right[2], left[3].max(right[3])])
            });
        }

        "depth-field" => {
            // Synthetic tilt-shift / depth-plane focus blur
            let focus_y = (num(p, "rx", 0.0) as f32 / 180.0 + 0.5).clamp(0.1, 0.9);
            let max_blur = (num(p, "opacity", 0.75) as f32 * 6.0).clamp(1.0, 14.0);
            let mid = gaussian_blur_separable(frame, (max_blur * 0.45).max(0.6));
            let far = gaussian_blur_separable(frame, max_blur.max(1.2));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let v = y as f32 / hf;
                let coc = ((v - focus_y).abs() * 2.4).clamp(0.0, 1.0);
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let c1 = rgba_u8_to_f(mid.get_pixel(x, y));
                let c2 = rgba_u8_to_f(far.get_pixel(x, y));
                let out = if coc < 0.5 {
                    let u = coc * 2.0;
                    [
                        lerp(c0[0], c1[0], u),
                        lerp(c0[1], c1[1], u),
                        lerp(c0[2], c1[2], u),
                        c0[3],
                    ]
                } else {
                    let u = (coc - 0.5) * 2.0;
                    [
                        lerp(c1[0], c2[0], u),
                        lerp(c1[1], c2[1], u),
                        lerp(c1[2], c2[2], u),
                        c0[3],
                    ]
                };
                rgba_f_to_u8(out)
            });
        }

        "fog-3d" => {
            // Exponential depth atmospheric haze
            let density = (num(p, "opacity", 0.75) as f32 * 1.4).clamp(0.05, 4.0);
            let fog_col = parse_hex_rgb(str_param(p, "fog_color", "#CBD5E1"));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let z = (1.0 - y as f32 / hf) * 0.65 + (1.0 - luma_709(c[0], c[1], c[2])) * 0.35;
                let fog = 1.0 - (-density * z).exp();
                rgba_f_to_u8([
                    lerp(c[0], fog_col[0], fog),
                    lerp(c[1], fog_col[1], fog),
                    lerp(c[2], fog_col[2], fog),
                    c[3],
                ])
            });
        }

        "aux-channel-extract" | "extractor" => {
            // Extracts surface normal RGB proxy (aux-channel-extract) or specular/depth pass (extractor)
            let is_normal = slug == "aux-channel-extract";
            let strength = (num(p, "opacity", 1.0) as f32).clamp(0.1, 4.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(src.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                if is_normal {
                    let gx = (lum(1, 0) - lum(-1, 0)) * 2.5 * strength;
                    let gy = (lum(0, 1) - lum(0, -1)) * 2.5 * strength;
                    let len = (gx * gx + gy * gy + 1.0).sqrt();
                    rgba_f_to_u8([
                        (0.5 + 0.5 * (-gx / len)).clamp(0.0, 1.0),
                        (0.5 + 0.5 * (-gy / len)).clamp(0.0, 1.0),
                        (0.5 + 0.5 * (1.0 / len)).clamp(0.0, 1.0),
                        c[3],
                    ])
                } else {
                    // Depth/luminance pass extraction
                    let z = ((0.7 * luma_709(c[0], c[1], c[2]) + 0.3 * (1.0 - y as f32 / hf))
                        * strength)
                        .clamp(0.0, 1.0);
                    rgba_f_to_u8([z, z, z, c[3]])
                }
            });
        }

        "identifier" => {
            // Quantized region/object false-color ID visualization
            let seed = num(p, "distance", 17.0).round() as i32;
            map_pixels_par(frame, |px| {
                let q = ((px[0] * 3.0).floor() * 16.0
                    + (px[1] * 3.0).floor() * 4.0
                    + (px[2] * 3.0).floor()) as i32;
                let h = hash2f(q, seed, 409);
                let [r, g, b] = hsl_to_rgb(h, 0.78, 0.52);
                [r, g, b, px[3]]
            });
        }

        // =====================================================================
        // Stylize & Grain (33 nodes)
        // =====================================================================
        "glow" => {
            let rad = (num(p, "radius", 10.0) as f32).clamp(1.0, 32.0);
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 4.0);
            let thresh = (num(p, "threshold", 0.55) as f32).clamp(0.0, 0.99);
            let mut hi = frame.clone();
            map_pixels_par(&mut hi, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let k = smoothstep(thresh, (thresh + 0.25).min(1.0), l);
                [px[0] * k, px[1] * k, px[2] * k, px[3]]
            });
            let bloom = gaussian_blur_separable(&hi, (rad * 0.5).max(0.8));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let a = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(bloom.get_pixel(x, y));
                rgba_f_to_u8([
                    (a[0] + b[0] * intensity * 0.75).clamp(0.0, 1.0),
                    (a[1] + b[1] * intensity * 0.75).clamp(0.0, 1.0),
                    (a[2] + b[2] * intensity * 0.75).clamp(0.0, 1.0),
                    a[3],
                ])
            });
        }

        "find-edges" => {
            let intensity = (num(p, "intensity", 1.4) as f32).clamp(0.1, 5.0);
            let invert = bool_param_val(p, "invert", false);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(src.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let gx = -lum(-1, -1) + lum(1, -1) - 2.0 * lum(-1, 0) + 2.0 * lum(1, 0)
                    - lum(-1, 1)
                    + lum(1, 1);
                let gy = -lum(-1, -1) - 2.0 * lum(0, -1) - lum(1, -1)
                    + lum(-1, 1)
                    + 2.0 * lum(0, 1)
                    + lum(1, 1);
                let mag = ((gx * gx + gy * gy).sqrt() * intensity).clamp(0.0, 1.0);
                let v = if invert { mag } else { 1.0 - mag };
                let a = src.get_pixel(x, y)[3];
                rgba_f_to_u8([v, v, v, a as f32 / 255.0])
            });
        }

        "emboss" | "color-emboss" => {
            let ang = (num(p, "angle", 135.0) as f32).to_radians();
            let relief = (num(p, "intensity", 1.5) as f32).clamp(0.1, 6.0);
            let dx = ang.cos();
            let dy = ang.sin();
            let keep_color = slug == "color-emboss";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let p1 = src.sample_bilinear(x as f32 + dx, y as f32 + dy);
                let p2 = src.sample_bilinear(x as f32 - dx, y as f32 - dy);
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let diff = (luma_709(p1[0], p1[1], p1[2]) - luma_709(p2[0], p2[1], p2[2])) * relief;
                if keep_color {
                    rgba_f_to_u8([
                        (c0[0] + diff).clamp(0.0, 1.0),
                        (c0[1] + diff).clamp(0.0, 1.0),
                        (c0[2] + diff).clamp(0.0, 1.0),
                        c0[3],
                    ])
                } else {
                    let g = (0.5 + diff).clamp(0.0, 1.0);
                    rgba_f_to_u8([g, g, g, c0[3]])
                }
            });
        }

        "mosaic" => {
            let block = (num(p, "radius", 8.0) as u32).clamp(2, 64);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let bx = (x / block) * block;
                let by = (y / block) * block;
                let x_end = (bx + block).min(w);
                let y_end = (by + block).min(h);
                let mut acc = [0u32; 4];
                let mut cnt = 0u32;
                for sy in by..y_end {
                    for sx in bx..x_end {
                        let px = src.get_pixel(sx, sy);
                        for c in 0..4 {
                            acc[c] += px[c] as u32;
                        }
                        cnt += 1;
                    }
                }
                let d = cnt.max(1);
                [
                    (acc[0] / d) as u8,
                    (acc[1] / d) as u8,
                    (acc[2] / d) as u8,
                    (acc[3] / d) as u8,
                ]
            });
        }

        "cartoon" => {
            // Bilateral smooth + cel color quantization + Sobel dark ink outlines
            let edge_str = (num(p, "intensity", 1.2) as f32).clamp(0.0, 3.0);
            let levels = 5.0_f32;
            let src = frame.clone();
            let rad = 2i32;
            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let c = rgba_u8_to_f(src.get_pixel(sx, sy));
                        let dr2 = (c[0] - c0[0]).powi(2)
                            + (c[1] - c0[1]).powi(2)
                            + (c[2] - c0[2]).powi(2);
                        let wt = (-dr2 * 22.0).exp();
                        for ch in 0..3 {
                            acc[ch] += c[ch] * wt;
                        }
                        wsum += wt;
                    }
                }
                let mut r = ((acc[0] / wsum) * levels).round() / levels;
                let mut g = ((acc[1] / wsum) * levels).round() / levels;
                let mut b = ((acc[2] / wsum) * levels).round() / levels;

                // Sobel ink edges
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(src.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let gx = -lum(-1, -1) + lum(1, -1) - 2.0 * lum(-1, 0) + 2.0 * lum(1, 0)
                    - lum(-1, 1)
                    + lum(1, 1);
                let gy = -lum(-1, -1) - 2.0 * lum(0, -1) - lum(1, -1)
                    + lum(-1, 1)
                    + 2.0 * lum(0, 1)
                    + lum(1, 1);
                let ink = smoothstep(0.22, 0.55, (gx * gx + gy * gy).sqrt() * edge_str);
                r *= 1.0 - ink * 0.88;
                g *= 1.0 - ink * 0.88;
                b *= 1.0 - ink * 0.88;
                rgba_f_to_u8([r, g, b, c0[3]])
            });
        }

        "add-grain" | "match-grain" => {
            // Silver-halide midtone-weighted organic dye-cloud film grain
            let intensity = (num(p, "intensity", 0.65) as f32 * 0.14).clamp(0.0, 0.45);
            let grain_size = (num(p, "radius", 1.5) as f32 * 0.12).clamp(0.5, 4.0);
            let seed = ((t * 24.0).floor() as u32).wrapping_mul(2654435761)
                ^ if slug == "match-grain" {
                    0xA5A5
                } else {
                    0x1337
                };
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = luma_709(c[0], c[1], c[2]);
                // Midtone silver-halide bell curve
                let response = (0.35 + 2.6 * l * (1.0 - l)).clamp(0.2, 1.0);
                let gx = (x as f32 / grain_size).floor() as i32;
                let gy = (y as f32 / grain_size).floor() as i32;
                let n_luma =
                    (hash2f(gx, gy, seed) + hash2f(gx + 13, gy - 7, seed ^ 99) - 1.0) * 0.7;
                let n_r = (hash2f(gx, gy, seed ^ 17) - 0.5) * 0.35 + n_luma;
                let n_g = (hash2f(gx, gy, seed ^ 43) - 0.5) * 0.25 + n_luma;
                let n_b = (hash2f(gx, gy, seed ^ 89) - 0.5) * 0.45 + n_luma;
                rgba_f_to_u8([
                    (c[0] + n_r * intensity * response).clamp(0.0, 1.0),
                    (c[1] + n_g * intensity * response).clamp(0.0, 1.0),
                    (c[2] + n_b * intensity * response).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "remove-grain" => {
            // Edge-preserving chroma-strong + luma-gentle denoiser
            let rad = 2i32;
            let sigma_r = (num(p, "threshold", 0.16) as f32).clamp(0.03, 0.6);
            let inv_r = 1.0 / (2.0 * sigma_r * sigma_r);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let c = rgba_u8_to_f(src.get_pixel(sx, sy));
                        let dr2 = (c[0] - c0[0]).powi(2)
                            + (c[1] - c0[1]).powi(2)
                            + (c[2] - c0[2]).powi(2);
                        let wt = (-dr2 * inv_r).exp();
                        for ch in 0..3 {
                            acc[ch] += c[ch] * wt;
                        }
                        wsum += wt;
                    }
                }
                rgba_f_to_u8([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, c0[3]])
            });
        }

        "dust-scratches" => {
            // Median-thresholded impulse noise remover
            let thresh = ((num(p, "threshold", 0.12) as f32) * 255.0).clamp(4.0, 200.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c0 = src.get_pixel(x, y);
                let mut rs = [0u8; 9];
                let mut gs = [0u8; 9];
                let mut bs = [0u8; 9];
                let mut idx = 0usize;
                for dy in -1..=1 {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -1..=1 {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let px = src.get_pixel(sx, sy);
                        rs[idx] = px[0];
                        gs[idx] = px[1];
                        bs[idx] = px[2];
                        idx += 1;
                    }
                }
                let mr = median_of_slice(&mut rs);
                let mg = median_of_slice(&mut gs);
                let mb = median_of_slice(&mut bs);
                let diff = ((c0[0] as f32 - mr as f32).abs())
                    .max((c0[1] as f32 - mg as f32).abs())
                    .max((c0[2] as f32 - mb as f32).abs());
                if diff > thresh {
                    [mr, mg, mb, c0[3]]
                } else {
                    c0
                }
            });
        }

        "noise" => {
            let amt = (num(p, "intensity", 0.35) as f32 * 0.35).clamp(0.0, 1.0);
            let seed = ((t * 30.0).floor() as u32).wrapping_mul(747796405);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let nr = (hash2f(x as i32, y as i32, seed ^ 1) - 0.5) * 2.0 * amt;
                let ng = (hash2f(x as i32, y as i32, seed ^ 2) - 0.5) * 2.0 * amt;
                let nb = (hash2f(x as i32, y as i32, seed ^ 3) - 0.5) * 2.0 * amt;
                rgba_f_to_u8([
                    (c[0] + nr).clamp(0.0, 1.0),
                    (c[1] + ng).clamp(0.0, 1.0),
                    (c[2] + nb).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "noise-alpha" => {
            let amt = (num(p, "intensity", 0.45) as f32 * 0.5).clamp(0.0, 1.0);
            let seed = ((t * 30.0).floor() as u32).wrapping_mul(374761393);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let na = (hash2f(x as i32, y as i32, seed) - 0.5) * 2.0 * amt;
                rgba_f_to_u8([c[0], c[1], c[2], (c[3] + na).clamp(0.0, 1.0)])
            });
        }

        "noise-hls" | "noise-hls-auto" => {
            let amt = (num(p, "intensity", 0.35) as f32 * 0.25).clamp(0.0, 0.8);
            let phase = if slug == "noise-hls-auto" {
                (t * 24.0).floor() as u32
            } else {
                1u32
            };
            let seed = phase.wrapping_mul(1597334677);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let [h_v, s_v, l_v] = rgb_to_hsl(c[0], c[1], c[2]);
                let dh = (hash2f(x as i32, y as i32, seed ^ 11) - 0.5) * amt;
                let dl = (hash2f(x as i32, y as i32, seed ^ 23) - 0.5) * amt;
                let ds = (hash2f(x as i32, y as i32, seed ^ 37) - 0.5) * amt;
                let [r, g, b] = hsl_to_rgb(
                    (h_v + dh).rem_euclid(1.0),
                    (s_v + ds).clamp(0.0, 1.0),
                    (l_v + dl).clamp(0.0, 1.0),
                );
                rgba_f_to_u8([r, g, b, c[3]])
            });
        }

        "median" | "median-legacy" => {
            let rad = (num(p, "radius", 4.0) as f32 * 0.25)
                .round()
                .clamp(1.0, 3.0) as i32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let mut rs = Vec::with_capacity(49);
                let mut gs = Vec::with_capacity(49);
                let mut bs = Vec::with_capacity(49);
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        if slug == "median-legacy" && dx.abs() + dy.abs() > rad + 1 {
                            continue;
                        }
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let px = src.get_pixel(sx, sy);
                        rs.push(px[0]);
                        gs.push(px[1]);
                        bs.push(px[2]);
                    }
                }
                [
                    median_of_slice(&mut rs),
                    median_of_slice(&mut gs),
                    median_of_slice(&mut bs),
                    src.get_pixel(x, y)[3],
                ]
            });
        }

        "minimax" => {
            let rad = (num(p, "radius", 4.0) as f32 * 0.25)
                .round()
                .clamp(1.0, 4.0) as i32;
            let use_max = str_param(p, "operation", "maximum") != "minimum";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let mut best = if use_max { [0u8; 4] } else { [255u8; 4] };
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let px = src.get_pixel(sx, sy);
                        for ch in 0..4 {
                            best[ch] = if use_max {
                                best[ch].max(px[ch])
                            } else {
                                best[ch].min(px[ch])
                            };
                        }
                    }
                }
                best
            });
        }

        "cc-vignette" | "vignette" => {
            // Optical radial lens vignetting supporting `amount`/`midpoint`/`roundness`/`feather`
            // as well as legacy `intensity`/`radius`.
            let amt = num(p, "amount", num(p, "intensity", 1.0) * 0.65) as f32;
            let midpoint =
                (num(p, "midpoint", num(p, "radius", 12.0) / 24.0) as f32).clamp(0.05, 2.0);
            let roundness = (num(p, "roundness", 1.0) as f32).clamp(0.1, 2.0);
            let feather = (num(p, "feather", 0.5) as f32).clamp(0.02, 1.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = (x as f32 / wf - 0.5) * 2.0;
                let dv = (y as f32 / hf - 0.5) * 2.0 / roundness;
                let r = (du * du + dv * dv).sqrt();
                let edge = smoothstep(midpoint - feather * 0.5, midpoint + feather * 0.5 + 0.01, r);
                let falloff = (1.0 - edge * amt).clamp(0.0, 2.0);
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c[0] * falloff).clamp(0.0, 1.0),
                    (c[1] * falloff).clamp(0.0, 1.0),
                    (c[2] * falloff).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "cc-glass" => {
            // Luminance bump-map normal refraction + Phong glass specular
            let disp = (num(p, "radius", 12.0) as f32 * 0.004).clamp(0.005, 0.12);
            let spec_str = (num(p, "intensity", 1.0) as f32).clamp(0.0, 3.0);
            let blurred = gaussian_blur_separable(frame, 2.2);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(blurred.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let gx = (lum(1, 0) - lum(-1, 0)) * 3.0;
                let gy = (lum(0, 1) - lum(0, -1)) * 3.0;
                let mut c =
                    src.sample_bilinear_uv(x as f32 / wf + gx * disp, y as f32 / hf + gy * disp);
                let nlen = (gx * gx + gy * gy + 1.0).sqrt();
                let ndotl = ((-gx * 0.5 - gy * 0.5 + 0.7) / nlen).max(0.0);
                let spec = ndotl.powi(16) * 0.35 * spec_str;
                for ch in &mut c[..3] {
                    *ch = (*ch + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "cc-burn-film" => {
            // Procedural FBM film burn/melt-through with glowing amber flame rim
            let burn = (num(p, "threshold", 0.42) as f32).clamp(0.0, 1.0);
            let intensity = (num(p, "intensity", 1.2) as f32).clamp(0.2, 3.0);
            let evo = t as f32 * 0.3;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let n = fbm_2d(u * 5.0 + evo, v * 5.0, 5, 613);
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                if n < burn - 0.08 {
                    // Burned completely through
                    [10, 6, 4, 0]
                } else if n < burn + 0.06 {
                    // Glowing molten amber/char rim
                    let edge = ((n - (burn - 0.08)) / 0.14).clamp(0.0, 1.0);
                    let flame = (edge * PI).sin() * intensity;
                    rgba_f_to_u8([
                        (c[0] * 0.35 + flame * 1.0).clamp(0.0, 1.0),
                        (c[1] * 0.25 + flame * 0.42).clamp(0.0, 1.0),
                        (c[2] * 0.15 + flame * 0.06).clamp(0.0, 1.0),
                        c[3] * smoothstep(0.0, 0.35, edge),
                    ])
                } else {
                    rgba_f_to_u8(c)
                }
            });
        }

        "cc-kernel" => {
            // Programmable 3x3 convolution kernel
            let k = [
                [
                    num(p, "k00", 0.0) as f32,
                    num(p, "k01", -1.0) as f32,
                    num(p, "k02", 0.0) as f32,
                ],
                [
                    num(p, "k10", -1.0) as f32,
                    num(p, "k11", 5.0) as f32,
                    num(p, "k12", -1.0) as f32,
                ],
                [
                    num(p, "k20", 0.0) as f32,
                    num(p, "k21", -1.0) as f32,
                    num(p, "k22", 0.0) as f32,
                ],
            ];
            let ksum: f32 = k.iter().flatten().sum();
            let norm = if ksum.abs() > 1e-4 { 1.0 / ksum } else { 1.0 };
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let mut acc = [0.0_f32; 3];
                for dy in -1..=1 {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -1..=1 {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let wt = k[(dy + 1) as usize][(dx + 1) as usize] * norm;
                        let c = rgba_u8_to_f(src.get_pixel(sx, sy));
                        for ch in 0..3 {
                            acc[ch] += c[ch] * wt;
                        }
                    }
                }
                rgba_f_to_u8([
                    acc[0].clamp(0.0, 1.0),
                    acc[1].clamp(0.0, 1.0),
                    acc[2].clamp(0.0, 1.0),
                    src.get_pixel(x, y)[3] as f32 / 255.0,
                ])
            });
        }

        "cc-plastic" => {
            // Glossy sculpted plastic heightfield lighting
            let spec_str = (num(p, "intensity", 1.2) as f32).clamp(0.0, 3.0);
            let smooth = gaussian_blur_separable(frame, 1.8);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(smooth.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let gx = (lum(1, 0) - lum(-1, 0)) * 5.0;
                let gy = (lum(0, 1) - lum(0, -1)) * 5.0;
                let nlen = (gx * gx + gy * gy + 1.0).sqrt();
                let nx = -gx / nlen;
                let ny = -gy / nlen;
                let nz = 1.0 / nlen;
                let ndotl = (nx * 0.45 - ny * 0.45 + nz * 0.77).max(0.0);
                let spec = ndotl.powi(28) * 0.65 * spec_str;
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c[0] * (0.45 + 0.55 * ndotl) + spec).clamp(0.0, 1.0),
                    (c[1] * (0.45 + 0.55 * ndotl) + spec).clamp(0.0, 1.0),
                    (c[2] * (0.45 + 0.55 * ndotl) + spec).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "cc-threads" => {
            // Woven textile fabric warp/weft relief pattern
            let freq = (num(p, "radius", 12.0) as f32 * 0.25).clamp(1.0, 8.0);
            let intensity = (num(p, "intensity", 0.8) as f32).clamp(0.0, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let cx = ((x as f32 / freq).floor() as i32) & 1;
                let cy = ((y as f32 / freq).floor() as i32) & 1;
                let fx = (x as f32 / freq).fract();
                let fy = (y as f32 / freq).fract();
                let weave = if (cx ^ cy) == 0 {
                    (fx * PI).sin()
                } else {
                    (fy * PI).sin()
                };
                let shade = lerp(1.0, 0.55 + 0.55 * weave, intensity.clamp(0.0, 1.0));
                rgba_f_to_u8([
                    (c[0] * shade).clamp(0.0, 1.0),
                    (c[1] * shade).clamp(0.0, 1.0),
                    (c[2] * shade).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "cc-block-load" => {
            // Progressive retro scan-block quantization reveal
            let completion = (num(p, "threshold", 0.55) as f32).clamp(0.05, 0.99);
            let max_block = (num(p, "radius", 16.0) as f32).clamp(4.0, 64.0);
            let block = (max_block * (1.0 - completion)).round().max(1.0) as u32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let sx = (x / block) * block + block / 2;
                let sy = (y / block) * block + block / 2;
                src.get_pixel(sx.min(w - 1), sy.min(h - 1))
            });
        }

        "cc-glue-gun" => {
            // Raised glossy glue ridge highlight along luminance edges
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 3.0);
            let smooth = gaussian_blur_separable(frame, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = rgba_u8_to_f(smooth.get_pixel((x as i32 - 1).clamp(0, wi - 1) as u32, y));
                let r = rgba_u8_to_f(smooth.get_pixel((x as i32 + 1).clamp(0, wi - 1) as u32, y));
                let u = rgba_u8_to_f(smooth.get_pixel(x, (y as i32 - 1).clamp(0, hi - 1) as u32));
                let d = rgba_u8_to_f(smooth.get_pixel(x, (y as i32 + 1).clamp(0, hi - 1) as u32));
                let gx = luma_709(r[0], r[1], r[2]) - luma_709(l[0], l[1], l[2]);
                let gy = luma_709(d[0], d[1], d[2]) - luma_709(u[0], u[1], u[2]);
                let bead = ((gx * gx + gy * gy).sqrt() * 4.0).clamp(0.0, 1.0);
                let gloss = (bead * (1.0 - bead) * 4.0) * 0.45 * intensity;
                rgba_f_to_u8([
                    (c[0] + gloss).clamp(0.0, 1.0),
                    (c[1] + gloss * 0.96).clamp(0.0, 1.0),
                    (c[2] + gloss * 0.9).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "cc-mr-smoothie" => {
            // Liquid luminance-remapped color smoothing
            let rad = (num(p, "radius", 6.0) as f32 * 0.4).clamp(0.8, 10.0);
            let smooth = gaussian_blur_separable(frame, rad);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let cs = rgba_u8_to_f(smooth.get_pixel(x, y));
                let l = luma_709(cs[0], cs[1], cs[2]);
                let mapped = src.sample_bilinear_uv(l, (y as f32 / hf + l * 0.15).rem_euclid(1.0));
                rgba_f_to_u8([
                    lerp(cs[0], mapped[0], 0.45),
                    lerp(cs[1], mapped[1], 0.45),
                    lerp(cs[2], mapped[2], 0.45),
                    c0[3],
                ])
            });
        }

        "brush-strokes" => {
            // Directional painterly bristle strokes
            let len = (num(p, "radius", 8.0) as f32 * 0.6).clamp(1.0, 16.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let ang = perlin_2d(u * 6.0, v * 6.0, 77) * TAU;
                let bristle = (perlin_2d(u * 40.0, v * 40.0, 88) - 0.5) * 0.18;
                let c = src.sample_bilinear(x as f32 + ang.cos() * len, y as f32 + ang.sin() * len);
                rgba_f_to_u8([
                    (c[0] + bristle).clamp(0.0, 1.0),
                    (c[1] + bristle).clamp(0.0, 1.0),
                    (c[2] + bristle).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "contour-paint" => {
            // Iso-luminance topographic contour ink lines over softened paint
            let bands = (num(p, "radius", 10.0) as f32).clamp(4.0, 24.0);
            let smooth = gaussian_blur_separable(frame, 1.6);
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(smooth.get_pixel(x, y));
                let l = luma_709(c[0], c[1], c[2]);
                let frac = (l * bands).fract();
                let line = 1.0 - smoothstep(0.0, 0.12, frac.min(1.0 - frac));
                rgba_f_to_u8([
                    c[0] * (1.0 - line * 0.78),
                    c[1] * (1.0 - line * 0.78),
                    c[2] * (1.0 - line * 0.78),
                    c[3],
                ])
            });
        }

        "roughen-edges" => {
            // Fractal noise displacement of alpha silhouette & frame border
            let border = (num(p, "radius", 12.0) as f32 / 120.0).clamp(0.02, 0.35);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let n = fbm_2d(u * 14.0, v * 14.0, 4, 901);
                let edge_d = u.min(1.0 - u).min(v).min(1.0 - v);
                let c = src.sample_bilinear_uv(
                    u + (n - 0.5) * border * 0.25,
                    v + (n - 0.5) * border * 0.25,
                );
                let mask = smoothstep(border * 0.3, border * 1.1, edge_d + (n - 0.5) * border);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * mask])
            });
        }

        "scatter" | "scatterize" => {
            let rad = (num(p, "radius", 8.0) as f32).clamp(1.0, 40.0);
            let grid_coherent = slug == "scatterize";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let (hx, hy) = if grid_coherent {
                    ((x / 4) as i32, (y / 4) as i32)
                } else {
                    (x as i32, y as i32)
                };
                let ox = (hash2f(hx, hy, 5151) - 0.5) * 2.0 * rad;
                let oy = (hash2f(hx, hy, 9191) - 0.5) * 2.0 * rad;
                rgba_f_to_u8(src.sample_bilinear(x as f32 + ox, y as f32 + oy))
            });
        }

        "texturize" => {
            // Embossed procedural canvas/stone relief texture
            let depth = (num(p, "intensity", 0.8) as f32 * 0.35).clamp(0.0, 1.0);
            let scale = (num(p, "radius", 12.0) as f32 * 2.5).clamp(6.0, 80.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let n0 = fbm_2d(u * scale, v * scale, 3, 307);
                let n1 = fbm_2d(u * scale + 0.25, v * scale + 0.25, 3, 307);
                let relief = (n1 - n0) * 3.0 * depth;
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c[0] + relief).clamp(0.0, 1.0),
                    (c[1] + relief).clamp(0.0, 1.0),
                    (c[2] + relief).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "strobe" => {
            // Periodic quantized strobe pulse
            let period = (num(p, "radius", 12.0) / 24.0).clamp(0.05, 4.0);
            let duty = num(p, "threshold", 0.35).clamp(0.05, 0.95);
            let amt = (num(p, "intensity", 0.75) as f32).clamp(0.0, 1.0);
            let on = (t.rem_euclid(period) / period) < duty;
            if on {
                let col = parse_hex_rgb(str_param(p, "color", "#FFFFFF"));
                map_pixels_par(frame, |px| {
                    [
                        lerp(px[0], col[0], amt),
                        lerp(px[1], col[1], amt),
                        lerp(px[2], col[2], amt),
                        px[3],
                    ]
                });
            }
        }

        // =====================================================================
        // Generate, Light & Procedural Text (32 nodes)
        // =====================================================================
        "ramp" => {
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let radial = str_param(p, "shape", "linear") == "radial";
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let k = if radial {
                    (((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * std::f32::consts::SQRT_2)
                        .clamp(0.0, 1.0)
                } else {
                    v
                };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], lerp(c1[0], c2[0], k), opacity),
                    lerp(bg[1], lerp(c1[1], c2[1], k), opacity),
                    lerp(bg[2], lerp(c1[2], c2[2], k), opacity),
                    bg[3],
                ])
            });
        }

        "four-color-gradient" => {
            let c00 = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let c10 = parse_hex_rgb(str_param(p, "color_2", "#A855F7"));
            let c01 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let c11 = parse_hex_rgb(str_param(p, "color_4", "#F43F5E"));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                let mut g = [0.0_f32; 3];
                for ch in 0..3 {
                    let top = lerp(c00[ch], c10[ch], u);
                    let bot = lerp(c01[ch], c11[ch], u);
                    g[ch] = lerp(top, bot, v);
                }
                rgba_f_to_u8([
                    lerp(bg[0], g[0], opacity),
                    lerp(bg[1], g[1], opacity),
                    lerp(bg[2], g[2], opacity),
                    bg[3],
                ])
            });
        }

        "fill" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], col[0], opacity),
                    lerp(px[1], col[1], opacity),
                    lerp(px[2], col[2], opacity),
                    px[3],
                ]
            });
        }

        "eyedropper-fill" => {
            let sx = ((num(p, "x", 50.0) / 100.0) * (w - 1) as f64).round() as u32;
            let sy = ((num(p, "y", 50.0) / 100.0) * (h - 1) as f64).round() as u32;
            let sampled = rgba_u8_to_f(frame.get_pixel(sx.min(w - 1), sy.min(h - 1)));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], sampled[0], opacity),
                    lerp(px[1], sampled[1], opacity),
                    lerp(px[2], sampled[2], opacity),
                    px[3],
                ]
            });
        }

        "paint-bucket" => {
            // Tolerance-based BFS region flood fill from seed pixel
            let fill_c = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let tol = (num(p, "tolerance", 0.18) as f32).clamp(0.02, 0.9);
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let sx = ((num(p, "x", 50.0) / 100.0) * (w - 1) as f64).round() as u32;
            let sy = ((num(p, "y", 50.0) / 100.0) * (h - 1) as f64).round() as u32;
            let seed_px = rgba_u8_to_f(frame.get_pixel(sx.min(w - 1), sy.min(h - 1)));

            let mut visited = vec![false; (w * h) as usize];
            let mut q = VecDeque::new();
            q.push_back((sx.min(w - 1), sy.min(h - 1)));
            visited[(sy.min(h - 1) * w + sx.min(w - 1)) as usize] = true;

            while let Some((cx, cy)) = q.pop_front() {
                let c = rgba_u8_to_f(frame.get_pixel(cx, cy));
                frame.set_pixel(
                    cx,
                    cy,
                    rgba_f_to_u8([
                        lerp(c[0], fill_c[0], opacity),
                        lerp(c[1], fill_c[1], opacity),
                        lerp(c[2], fill_c[2], opacity),
                        c[3],
                    ]),
                );
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && nx < wi && ny >= 0 && ny < hi {
                        let idx = (ny as u32 * w + nx as u32) as usize;
                        if !visited[idx] {
                            let nc = rgba_u8_to_f(frame.get_pixel(nx as u32, ny as u32));
                            let d = ((nc[0] - seed_px[0]).powi(2)
                                + (nc[1] - seed_px[1]).powi(2)
                                + (nc[2] - seed_px[2]).powi(2))
                            .sqrt();
                            if d <= tol {
                                visited[idx] = true;
                                q.push_back((nx as u32, ny as u32));
                            }
                        }
                    }
                }
            }
        }

        "checkerboard" => {
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#E2E8F0"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#1E293B"));
            let size = (num(p, "size", 16.0) as f32).clamp(2.0, 128.0);
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let even =
                    (((x as f32 / size).floor() as i32) + ((y as f32 / size).floor() as i32)) & 1
                        == 0;
                let col = if even { c1 } else { c2 };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], col[0], opacity),
                    lerp(bg[1], col[1], opacity),
                    lerp(bg[2], col[2], opacity),
                    bg[3],
                ])
            });
        }

        "grid" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let spacing = (num(p, "spacing", 24.0) as f32).clamp(4.0, 128.0);
            let border = (num(p, "border", 1.5) as f32).clamp(0.5, 8.0);
            let opacity = (num(p, "intensity", 0.85) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let fx = (x as f32).rem_euclid(spacing);
                let fy = (y as f32).rem_euclid(spacing);
                let dx = fx.min(spacing - fx);
                let dy = fy.min(spacing - fy);
                let line = 1.0 - smoothstep(border * 0.5, border + 0.75, dx.min(dy));
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], col[0], line * opacity),
                    lerp(bg[1], col[1], line * opacity),
                    lerp(bg[2], col[2], line * opacity),
                    bg[3],
                ])
            });
        }

        "circle" | "ellipse" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let opacity = (num(p, "intensity", 0.9) as f32).clamp(0.0, 1.0);
            let rx = (num(p, "radius_x", 0.32) as f32).clamp(0.03, 0.95);
            let ry = if slug == "ellipse" {
                (num(p, "radius_y", 0.20) as f32).clamp(0.03, 0.95)
            } else {
                rx * (wf / hf)
            };
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = (x as f32 / wf - 0.5) / rx;
                let dv = (y as f32 / hf - 0.5) / ry;
                let d = (du * du + dv * dv).sqrt();
                let mask = if slug == "ellipse" {
                    // Glowing ellipse ring
                    1.0 - smoothstep(0.02, 0.08, (d - 1.0).abs())
                } else {
                    1.0 - smoothstep(0.94, 1.02, d)
                };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], col[0], mask * opacity),
                    lerp(bg[1], col[1], mask * opacity),
                    lerp(bg[2], col[2], mask * opacity),
                    bg[3],
                ])
            });
        }

        "beam" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let intensity = (num(p, "intensity", 1.2) as f32).clamp(0.0, 4.0);
            let ax = 0.15_f32;
            let ay = 0.78_f32;
            let bx = 0.85_f32;
            let by = 0.22_f32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let d = dist_to_segment(u, v, ax, ay, bx, by);
                let core = (-d * 95.0).exp();
                let halo = (-d * 20.0).exp() * 0.85;
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + (col[0] * halo + core) * intensity).clamp(0.0, 1.0),
                    (bg[1] + (col[1] * halo + core) * intensity).clamp(0.0, 1.0),
                    (bg[2] + (col[2] * halo + core) * intensity).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "lens-flare" => {
            // Optical flare: central sunburst + anamorphic horizontal streak + chromatic axis ghosts
            let tint = parse_hex_rgb(str_param(p, "primary_color", "#FDE68A"));
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 4.0);
            let fx = (num(p, "x", 32.0) as f32 / 100.0).clamp(0.05, 0.95);
            let fy = (num(p, "y", 30.0) as f32 / 100.0).clamp(0.05, 0.95);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let dx = u - fx;
                let dy = v - fy;
                let r = (dx * dx + dy * dy).sqrt();
                let ang = dy.atan2(dx);
                let rays = (0.5 + 0.5 * (ang * 6.0).cos()).powi(6) * (-r * 5.0).exp();
                let core = (-r * 16.0).exp() * 1.1 + (-r * 4.5).exp() * 0.35;
                let streak = (-dy.abs() * 48.0).exp() * (-dx.abs() * 2.5).exp() * 0.55;
                // Secondary lens ghost mirrored through frame center
                let gx = 1.0 - fx;
                let gy = 1.0 - fy;
                let gr = ((u - gx).powi(2) + (v - gy).powi(2)).sqrt();
                let ghost_ring = (-((gr - 0.11).abs() * 38.0).powi(2)).exp() * 0.35;
                let gx2 = lerp(fx, gx, 0.65);
                let gy2 = lerp(fy, gy, 0.65);
                let gr2 = ((u - gx2).powi(2) + (v - gy2).powi(2)).sqrt();
                let ghost2 = (1.0 - smoothstep(0.04, 0.06, gr2)) * 0.22;

                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                let add_r = (core + rays * 0.5 + streak * 0.6 + ghost_ring * 0.4 + ghost2 * 0.9)
                    * tint[0]
                    * intensity;
                let add_g = (core + rays * 0.5 + streak * 0.8 + ghost_ring * 0.8 + ghost2 * 0.6)
                    * tint[1]
                    * intensity;
                let add_b = (core + rays * 0.5 + streak * 1.1 + ghost_ring * 1.0 + ghost2 * 0.3)
                    * tint[2]
                    * intensity;
                rgba_f_to_u8([
                    (bg[0] + add_r).clamp(0.0, 1.0),
                    (bg[1] + add_g).clamp(0.0, 1.0),
                    (bg[2] + add_b).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "lightning" | "advanced-lightning" => {
            // Recursive midpoint-displacement fractal lightning bolt + secondary plasma forks
            let col = parse_hex_rgb(str_param(p, "primary_color", "#60A5FA"));
            let intensity = (num(p, "intensity", 1.2) as f32).clamp(0.0, 4.0);
            let evo = (num(p, "evolution", t * 30.0) as u32).wrapping_mul(131);
            let mut segs = Vec::with_capacity(64);
            subdivide_lightning(
                (0.15, 0.12),
                (0.85, 0.88),
                4,
                0.12,
                701 ^ evo,
                &mut segs,
                1.0,
            );
            if slug == "advanced-lightning" {
                subdivide_lightning(
                    (0.42, 0.44),
                    (0.82, 0.32),
                    3,
                    0.08,
                    919 ^ evo,
                    &mut segs,
                    0.55,
                );
                subdivide_lightning(
                    (0.55, 0.58),
                    (0.28, 0.82),
                    3,
                    0.08,
                    353 ^ evo,
                    &mut segs,
                    0.5,
                );
            }
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut best_core = 0.0_f32;
                let mut best_halo = 0.0_f32;
                for &(a, b, th) in &segs {
                    let d = dist_to_segment(u, v, a.0, a.1, b.0, b.1);
                    best_core = best_core.max((-d * 140.0 / th).exp() * th);
                    best_halo = best_halo.max((-d * 28.0 / th).exp() * 0.75 * th);
                }
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + (col[0] * best_halo + best_core) * intensity).clamp(0.0, 1.0),
                    (bg[1] + (col[1] * best_halo + best_core) * intensity).clamp(0.0, 1.0),
                    (bg[2] + (col[2] * best_halo + best_core) * intensity).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "cell-pattern" => {
            // Exact Worley / Voronoi cellular texture
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let evo = (num(p, "evolution", t * 20.0) as f32) * 0.01;
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let crystal = str_param(p, "pattern", "bubbles") == "crystal";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf * 6.0 + evo;
                let v = y as f32 / hf * 6.0;
                let (f1, f2, _) = voronoi_2d(u, v, 313);
                let val = if crystal {
                    (f2 - f1).clamp(0.0, 1.0)
                } else {
                    (1.0 - f1).clamp(0.0, 1.0)
                };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], lerp(c2[0], c1[0], val), opacity),
                    lerp(bg[1], lerp(c2[1], c1[1], val), opacity),
                    lerp(bg[2], lerp(c2[2], c1[2], val), opacity),
                    bg[3],
                ])
            });
        }

        "fractal" => {
            // Smooth continuous escape-time Mandelbrot / Julia complex-plane fractal
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let evo = (num(p, "evolution", t * 20.0) as f32) * 0.005;
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let mut zx = (x as f32 / wf - 0.5) * 3.0;
                let mut zy = (y as f32 / hf - 0.5) * 2.2;
                let cx = -0.745 + evo.sin() * 0.04;
                let cy = 0.186 + evo.cos() * 0.04;
                let max_it = 28u32;
                let mut it = 0u32;
                while zx * zx + zy * zy <= 4.0 && it < max_it {
                    let nx = zx * zx - zy * zy + cx;
                    zy = 2.0 * zx * zy + cy;
                    zx = nx;
                    it += 1;
                }
                let val = if it == max_it {
                    0.0
                } else {
                    let zn = (zx * zx + zy * zy).sqrt().max(1.0001);
                    let nu = (it as f32 + 1.0 - zn.ln().ln() / 2.0_f32.ln()) / max_it as f32;
                    nu.clamp(0.0, 1.0)
                };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], lerp(c2[0], c1[0], val), opacity),
                    lerp(bg[1], lerp(c2[1], c1[1], val), opacity),
                    lerp(bg[2], lerp(c2[2], c1[2], val), opacity),
                    bg[3],
                ])
            });
        }

        "fractal-noise" | "turbulent-noise" => {
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#E2E8F0"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let evo = (num(p, "evolution", t * 30.0) as f32) * 0.02;
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let ridged = slug == "turbulent-noise";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf * 5.0 + evo;
                let v = y as f32 / hf * 5.0;
                let val = if ridged {
                    let mut sum = 0.0_f32;
                    let mut amp = 0.55;
                    let mut freq = 1.0;
                    for oct in 0..5u32 {
                        let n = perlin_2d(u * freq, v * freq, 41 + oct * 19).abs();
                        sum += (1.0 - n).powi(2) * amp;
                        freq *= 2.05;
                        amp *= 0.5;
                    }
                    sum.clamp(0.0, 1.0)
                } else {
                    fbm_2d(u, v, 5, 73).clamp(0.0, 1.0)
                };
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], lerp(c2[0], c1[0], val), opacity),
                    lerp(bg[1], lerp(c2[1], c1[1], val), opacity),
                    lerp(bg[2], lerp(c2[2], c1[2], val), opacity),
                    bg[3],
                ])
            });
        }

        "curl-noise" => {
            // Divergence-free 2D curl-of-potential fluid filament field
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#22D3EE"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#0F172A"));
            let evo = (num(p, "evolution", t * 25.0) as f32) * 0.015;
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let eps = 0.04_f32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf * 4.5 + evo;
                let v = y as f32 / hf * 4.5;
                let dp_dy = (fbm_2d(u, v + eps, 4, 83) - fbm_2d(u, v - eps, 4, 83)) / (2.0 * eps);
                let dp_dx = (fbm_2d(u + eps, v, 4, 83) - fbm_2d(u - eps, v, 4, 83)) / (2.0 * eps);
                let curl_mag = (dp_dy * dp_dy + dp_dx * dp_dx).sqrt().clamp(0.0, 1.0);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], lerp(c2[0], c1[0], curl_mag), opacity),
                    lerp(bg[1], lerp(c2[1], c1[1], curl_mag), opacity),
                    lerp(bg[2], lerp(c2[2], c1[2], curl_mag), opacity),
                    bg[3],
                ])
            });
        }

        "radio-waves" => {
            // Time-propagating expanding concentric wave rings
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 2.0);
            let phase = t as f32 * 0.8 + (num(p, "evolution", 0.0) as f32 / 360.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = (y as f32 / hf - 0.5) * (hf / wf);
                let r = (du * du + dv * dv).sqrt();
                let ring_coord = (r * 9.0 - phase).fract();
                let ring = (1.0 - smoothstep(0.04, 0.14, (ring_coord - 0.5).abs() * 2.0))
                    * (1.0 - (r * 1.7).min(1.0));
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + col[0] * ring * opacity).clamp(0.0, 1.0),
                    (bg[1] + col[1] * ring * opacity).clamp(0.0, 1.0),
                    (bg[2] + col[2] * ring * opacity).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "vegas" => {
            // Dashed neon chase lights marching along detected Sobel image contours
            let col = parse_hex_rgb(str_param(p, "primary_color", "#F472B6"));
            let intensity = (num(p, "intensity", 1.2) as f32).clamp(0.0, 4.0);
            let chase = t as f32 * 8.0;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let lum = |dx: i32, dy: i32| {
                    let c = rgba_u8_to_f(src.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    luma_709(c[0], c[1], c[2])
                };
                let gx = lum(1, 0) - lum(-1, 0);
                let gy = lum(0, 1) - lum(0, -1);
                let edge = ((gx * gx + gy * gy).sqrt() * 3.5).clamp(0.0, 1.0);
                let dash = (0.5 + 0.5 * ((x as f32 + y as f32) * 0.25 - chase).sin()).powi(2);
                let glow = edge * dash * intensity;
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + col[0] * glow).clamp(0.0, 1.0),
                    (bg[1] + col[1] * glow).clamp(0.0, 1.0),
                    (bg[2] + col[2] * glow).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "stroke" => {
            // Glowing parametric elliptical path stroke
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 3.0);
            let end_ang = (0.35 + progress as f32 * 0.65) * TAU;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = (x as f32 / wf - 0.5) / 0.36;
                let dv = (y as f32 / hf - 0.5) / 0.32;
                let r = (du * du + dv * dv).sqrt();
                let ang = (dv.atan2(du) + PI).rem_euclid(TAU);
                let on_arc = if ang <= end_ang { 1.0 } else { 0.0 };
                let s = (1.0 - smoothstep(0.03, 0.09, (r - 1.0).abs())) * on_arc;
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], col[0], (s * intensity).clamp(0.0, 1.0)),
                    lerp(bg[1], col[1], (s * intensity).clamp(0.0, 1.0)),
                    lerp(bg[2], col[2], (s * intensity).clamp(0.0, 1.0)),
                    bg[3],
                ])
            });
        }

        "scribble" => {
            // Diagonal hand-drawn zig-zag hatch scribble
            let col = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let opacity = (num(p, "intensity", 0.85) as f32).clamp(0.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let diag = u * 18.0 + v * 14.0 + (perlin_2d(u * 8.0, v * 8.0, 29) * 1.4);
                let line = 1.0 - smoothstep(0.08, 0.22, (diag.fract() - 0.5).abs() * 2.0);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                let mask = line * bg[3] * opacity;
                rgba_f_to_u8([
                    lerp(bg[0], col[0], mask),
                    lerp(bg[1], col[1], mask),
                    lerp(bg[2], col[2], mask),
                    bg[3],
                ])
            });
        }

        "write-on" => {
            // Time-animated progressive brush trail along Lissajous spline
            let col = parse_hex_rgb(str_param(p, "primary_color", "#FACC15"));
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 2.0);
            let max_s = (0.25 + progress as f32 * 0.75).clamp(0.1, 1.0);
            let steps = 28usize;
            let mut pts = Vec::with_capacity(steps);
            for i in 0..steps {
                let s = (i as f32 / (steps - 1) as f32) * max_s * TAU;
                pts.push((0.5 + 0.34 * (s * 1.0).sin(), 0.5 + 0.26 * (s * 2.0).sin()));
            }
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut dmin = 10.0_f32;
                for seg in pts.windows(2) {
                    dmin = dmin.min(dist_to_segment(
                        u, v, seg[0].0, seg[0].1, seg[1].0, seg[1].1,
                    ));
                }
                let brush = 1.0 - smoothstep(0.012, 0.028, dmin);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], col[0], (brush * intensity).clamp(0.0, 1.0)),
                    lerp(bg[1], col[1], (brush * intensity).clamp(0.0, 1.0)),
                    lerp(bg[2], col[2], (brush * intensity).clamp(0.0, 1.0)),
                    bg[3],
                ])
            });
        }

        "cc-light-burst" | "cc-light-rays" => {
            // Volumetric radial god-rays marching toward light source center
            let intensity = (num(p, "intensity", 1.0) as f32 * 0.7).clamp(0.0, 3.0);
            let cx = if slug == "cc-light-rays" {
                0.35_f32
            } else {
                0.5_f32
            };
            let cy = if slug == "cc-light-rays" {
                0.30_f32
            } else {
                0.5_f32
            };
            let tint = parse_hex_rgb(str_param(p, "primary_color", "#FFF7ED"));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut ray = [0.0_f32; 3];
                let taps = 10usize;
                for i in 1..=taps {
                    let frac = i as f32 / taps as f32;
                    let su = lerp(u, cx, frac * 0.55);
                    let sv = lerp(v, cy, frac * 0.55);
                    let s = src.sample_bilinear_uv(su, sv);
                    let l = luma_709(s[0], s[1], s[2]);
                    let w_bright = (l - 0.35).max(0.0) * (1.0 - frac * 0.65);
                    ray[0] += s[0] * w_bright;
                    ray[1] += s[1] * w_bright;
                    ray[2] += s[2] * w_bright;
                }
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                let scale = intensity / taps as f32 * 2.2;
                rgba_f_to_u8([
                    (bg[0] + ray[0] * tint[0] * scale).clamp(0.0, 1.0),
                    (bg[1] + ray[1] * tint[1] * scale).clamp(0.0, 1.0),
                    (bg[2] + ray[2] * tint[2] * scale).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "cc-light-sweep" => {
            // Animated diagonal specular sheen band
            let col = parse_hex_rgb(str_param(p, "primary_color", "#FFFFFF"));
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 3.0);
            let sweep_pos =
                (progress as f32 * 1.4 - 0.2) + (num(p, "evolution", 0.0) as f32 / 360.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let proj = u * 0.8 + v * 0.45 - 0.1;
                let band = (-((proj - sweep_pos.rem_euclid(1.2)) / 0.08).powi(2)).exp();
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + col[0] * band * 0.65 * intensity).clamp(0.0, 1.0),
                    (bg[1] + col[1] * band * 0.65 * intensity).clamp(0.0, 1.0),
                    (bg[2] + col[2] * band * 0.65 * intensity).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "audio-spectrum" => {
            // Multi-band glowing frequency equalizer bar spectrum.
            // When real PCM audio (`len >= 64`) is provided via `EffectChainContext`,
            // runs a Hann-windowed radix-2 FFT and draws log-frequency magnitude bars.
            let c1 = parse_hex_rgb(str_param(p, "primary_color", "#38BDF8"));
            let c2 = parse_hex_rgb(str_param(p, "secondary_color", "#A855F7"));
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 2.0);
            const BAND_COUNT: usize = 24;
            let bands = BAND_COUNT as f32;
            let tf = t as f32;
            let fft_amps = audio_pcm_window
                .filter(|pcm| pcm.len() >= 64)
                .map(|pcm| compute_log_spectrum_bands(pcm, BAND_COUNT));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let band_pos = u * bands;
                let band_idx_f = band_pos.floor();
                let band_idx = (band_idx_f as usize).min(BAND_COUNT - 1);
                let frac_in_band = band_pos - band_idx_f;
                let in_bar = frac_in_band > 0.16 && frac_in_band < 0.84;
                let amp = if let Some(ref amps) = fft_amps {
                    amps[band_idx]
                } else {
                    (0.12
                        + 0.28 * (band_idx_f * 0.55 + tf * 5.0).sin().abs()
                        + 0.16 * (band_idx_f * 1.1 - tf * 3.2).cos().abs())
                        * (1.0 - (band_idx_f / bands - 0.35).abs() * 0.8)
                };
                let dist_mid = (v - 0.5).abs();
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                if in_bar && amp > 1e-4 && dist_mid <= amp {
                    let frac = (dist_mid / amp.max(0.01)).clamp(0.0, 1.0);
                    let bar_c = [
                        lerp(c1[0], c2[0], frac),
                        lerp(c1[1], c2[1], frac),
                        lerp(c1[2], c2[2], frac),
                    ];
                    rgba_f_to_u8([
                        lerp(bg[0], bar_c[0], intensity.clamp(0.0, 1.0)),
                        lerp(bg[1], bar_c[1], intensity.clamp(0.0, 1.0)),
                        lerp(bg[2], bar_c[2], intensity.clamp(0.0, 1.0)),
                        bg[3],
                    ])
                } else {
                    rgba_f_to_u8(bg)
                }
            });
        }

        "audio-waveform" => {
            // Smooth glowing oscilloscope audio waveform trace.
            // When real PCM audio (`len >= 64`) is provided via `EffectChainContext`,
            // renders the actual time-domain mono mix `(L + R) * 0.5` across `0..width`.
            let col = parse_hex_rgb(str_param(p, "primary_color", "#22D3EE"));
            let intensity = (num(p, "intensity", 1.1) as f32).clamp(0.0, 3.0);
            let tf = t as f32;
            let pcm_wave_cols: Option<Vec<(f32, f32)>> =
                audio_pcm_window.filter(|pcm| pcm.len() >= 64).map(|pcm| {
                    let max_idx = (pcm.len() - 1) as f32;
                    let w_denom = (w.saturating_sub(1)).max(1) as f32;
                    let centers: Vec<f32> = (0..w)
                        .map(|x| {
                            let pos = (x as f32 / w_denom) * max_idx;
                            let i0 = (pos.floor() as usize).min(pcm.len() - 1);
                            let i1 = (i0 + 1).min(pcm.len() - 1);
                            let f = pos - i0 as f32;
                            let s0 = 0.5 * (pcm[i0][0] + pcm[i0][1]);
                            let s1 = 0.5 * (pcm[i1][0] + pcm[i1][1]);
                            let sample = (s0 + (s1 - s0) * f).clamp(-1.0, 1.0);
                            (0.5 - sample * 0.42).clamp(0.04, 0.96)
                        })
                        .collect();
                    (0..w as usize)
                        .map(|xi| {
                            let c = centers[xi];
                            let prev = if xi > 0 {
                                0.5 * (c + centers[xi - 1])
                            } else {
                                c
                            };
                            let next = if xi + 1 < centers.len() {
                                0.5 * (c + centers[xi + 1])
                            } else {
                                c
                            };
                            (c.min(prev).min(next), c.max(prev).max(next))
                        })
                        .collect()
                });
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let d = if let Some(ref cols) = pcm_wave_cols {
                    let (y_lo, y_hi) = cols[x as usize];
                    if v < y_lo {
                        y_lo - v
                    } else if v > y_hi {
                        v - y_hi
                    } else {
                        0.0
                    }
                } else {
                    let env = (u * PI).sin();
                    let wave = 0.5
                        + env
                            * (0.16 * (u * 24.0 + tf * 8.0).sin()
                                + 0.08 * (u * 58.0 - tf * 13.0).sin()
                                + 0.05 * (u * 105.0 + tf * 19.0).cos());
                    (v - wave).abs()
                };
                let glow = (-d * 110.0).exp() + (-d * 24.0).exp() * 0.45;
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + col[0] * glow * intensity).clamp(0.0, 1.0),
                    (bg[1] + col[1] * glow * intensity).clamp(0.0, 1.0),
                    (bg[2] + col[2] * glow * intensity).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "basic-text" | "path-text" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#F8FAFC"));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let text = str_param(p, "text", "VIVA STUDIO");
            let scale = ((h as i32) / 28).clamp(1, 6);
            let tw = (text.chars().count() as i32) * 6 * scale;
            let ox = ((w as i32 - tw) / 2).max(2);
            let oy = ((h as i32 - 7 * scale) / 2).max(2);
            draw_bitmap_text(
                frame,
                text,
                TextDrawStyle {
                    origin: (ox, oy),
                    scale,
                    color: col,
                    opacity,
                    curved: slug == "path-text",
                },
            );
        }

        "numbers" => {
            let col = parse_hex_rgb(str_param(p, "primary_color", "#F8FAFC"));
            let opacity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 1.0);
            let val = num(p, "value", t * 100.0);
            let formatted = format!("{val:06.1}");
            let scale = ((h as i32) / 28).clamp(1, 6);
            let tw = (formatted.len() as i32) * 6 * scale;
            let ox = ((w as i32 - tw) / 2).max(2);
            let oy = ((h as i32 - 7 * scale) / 2).max(2);
            draw_bitmap_text(
                frame,
                &formatted,
                TextDrawStyle {
                    origin: (ox, oy),
                    scale,
                    color: col,
                    opacity,
                    curved: false,
                },
            );
        }

        "timecode" => {
            // Broadcast SMPTE HH:MM:SS:FF timecode HUD pill
            let col = parse_hex_rgb(str_param(p, "primary_color", "#F8FAFC"));
            let fps = (num(p, "fps", 30.0) as u32).clamp(1, 120);
            let total_frames = (t.max(0.0) * fps as f64).floor() as u64;
            let ff = total_frames % fps as u64;
            let secs = total_frames / fps as u64;
            let ss = secs % 60;
            let mm = (secs / 60) % 60;
            let hh = (secs / 3600) % 24;
            let tc = format!("{hh:02}:{mm:02}:{ss:02}:{ff:02}");
            let scale = ((h as i32) / 36).clamp(1, 5);
            let tw = (tc.len() as i32) * 6 * scale;
            let th = 7 * scale;
            let ox = ((w as i32 - tw) / 2).max(4);
            let oy = (h as i32 - th - (scale * 3)).max(2);
            // Translucent dark HUD pill background
            let pad = scale * 2;
            for py in (oy - pad).max(0)..(oy + th + pad).min(hi) {
                for px in (ox - pad).max(0)..(ox + tw + pad).min(wi) {
                    let bg = rgba_u8_to_f(frame.get_pixel(px as u32, py as u32));
                    frame.set_pixel(
                        px as u32,
                        py as u32,
                        rgba_f_to_u8([bg[0] * 0.35, bg[1] * 0.35, bg[2] * 0.35, bg[3]]),
                    );
                }
            }
            draw_bitmap_text(
                frame,
                &tc,
                TextDrawStyle {
                    origin: (ox, oy),
                    scale,
                    color: col,
                    opacity: 1.0,
                    curved: false,
                },
            );
        }

        _ => return false,
    }
    true
}
