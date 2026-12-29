//! Spatial Convolution (Blur & Sharpen, 19 nodes) & Geometric Distortion / Transform (40 nodes) = 59 nodes.
//!
//! Includes separable Gaussian/Box/Bilateral/Hexagonal Bokeh/Wiener-like Shake Deblur,
//! exact 8-DOF 3x3 Projective Homography solver for Corner Pin & Power Pin, 3D Cylindrical
//! Page Turn, Hexagonal Tiling, Kaleidoscope folding, Catmull-Rom 4x4 Super-Resolution Upscale,
//! and multi-octave Perlin/FBM Turbulent Displace, all parallelized with `rayon`.

use crate::processor::{
    RgbaFrame, bool_param_val, fbm_2d, lerp, luma_709, num, render_xy_par, rgba_f_to_u8,
    rgba_u8_to_f, smoothstep, str_param,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

/// Exact separable 1D Gaussian blur parallelized per-row with `rayon`.
pub(crate) fn gaussian_blur_separable(src: &RgbaFrame, sigma: f32) -> RgbaFrame {
    let s = sigma.clamp(0.25, 32.0);
    let rad = (s * 2.5).ceil() as i32;
    let rad = rad.clamp(1, 48);
    let mut weights = Vec::with_capacity((2 * rad + 1) as usize);
    let mut sum = 0.0_f32;
    let inv2s2 = 1.0 / (2.0 * s * s);
    for i in -rad..=rad {
        let w = (-(i * i) as f32 * inv2s2).exp();
        weights.push(w);
        sum += w;
    }
    for w in &mut weights {
        *w /= sum;
    }

    let w = src.width.max(1);
    let h = src.height.max(1);
    let wi = w as i32;
    let hi = h as i32;

    let mut horiz = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
    render_xy_par(&mut horiz, |x, y| {
        let mut acc = [0.0_f32; 4];
        let xi = x as i32;
        for (k, &wt) in weights.iter().enumerate() {
            let sx = (xi + k as i32 - rad).clamp(0, wi - 1) as u32;
            let px = src.get_pixel(sx, y);
            for c in 0..4 {
                acc[c] += px[c] as f32 * wt;
            }
        }
        [
            acc[0].round().clamp(0.0, 255.0) as u8,
            acc[1].round().clamp(0.0, 255.0) as u8,
            acc[2].round().clamp(0.0, 255.0) as u8,
            acc[3].round().clamp(0.0, 255.0) as u8,
        ]
    });

    let mut out = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
    render_xy_par(&mut out, |x, y| {
        let mut acc = [0.0_f32; 4];
        let yi = y as i32;
        for (k, &wt) in weights.iter().enumerate() {
            let sy = (yi + k as i32 - rad).clamp(0, hi - 1) as u32;
            let px = horiz.get_pixel(x, sy);
            for c in 0..4 {
                acc[c] += px[c] as f32 * wt;
            }
        }
        [
            acc[0].round().clamp(0.0, 255.0) as u8,
            acc[1].round().clamp(0.0, 255.0) as u8,
            acc[2].round().clamp(0.0, 255.0) as u8,
            acc[3].round().clamp(0.0, 255.0) as u8,
        ]
    });
    out
}

/// Fast separable box blur parallelized with `rayon`.
pub(crate) fn box_blur_separable(src: &RgbaFrame, radius: u32) -> RgbaFrame {
    let r = (radius as i32).clamp(1, 32);
    let w = src.width.max(1);
    let h = src.height.max(1);
    let wi = w as i32;
    let hi = h as i32;
    let denom = (2 * r + 1) as f32;

    let mut horiz = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
    render_xy_par(&mut horiz, |x, y| {
        let mut acc = [0.0_f32; 4];
        let xi = x as i32;
        for dx in -r..=r {
            let px = src.get_pixel((xi + dx).clamp(0, wi - 1) as u32, y);
            for c in 0..4 {
                acc[c] += px[c] as f32;
            }
        }
        [
            (acc[0] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[1] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[2] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[3] / denom).round().clamp(0.0, 255.0) as u8,
        ]
    });

    let mut out = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
    render_xy_par(&mut out, |x, y| {
        let mut acc = [0.0_f32; 4];
        let yi = y as i32;
        for dy in -r..=r {
            let px = horiz.get_pixel(x, (yi + dy).clamp(0, hi - 1) as u32);
            for c in 0..4 {
                acc[c] += px[c] as f32;
            }
        }
        [
            (acc[0] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[1] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[2] / denom).round().clamp(0.0, 255.0) as u8,
            (acc[3] / denom).round().clamp(0.0, 255.0) as u8,
        ]
    });
    out
}

/// Solves 8x8 linear system `A x = b` via Gaussian elimination with partial pivoting for 3x3 homography.
fn solve_homography(dst: [(f32, f32); 4], src: [(f32, f32); 4]) -> [[f32; 3]; 3] {
    let mut a = [[0.0_f64; 9]; 8];
    for i in 0..4 {
        let (x, y) = (dst[i].0 as f64, dst[i].1 as f64);
        let (u, v) = (src[i].0 as f64, src[i].1 as f64);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    for col in 0..8 {
        let mut piv = col;
        for row in (col + 1)..8 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        for cell in a[col].iter_mut().skip(col) {
            *cell /= diag;
        }
        for row in 0..8 {
            if row != col {
                let factor = a[row][col];
                for j in col..9 {
                    a[row][j] -= factor * a[col][j];
                }
            }
        }
    }

    [
        [a[0][8] as f32, a[1][8] as f32, a[2][8] as f32],
        [a[3][8] as f32, a[4][8] as f32, a[5][8] as f32],
        [a[6][8] as f32, a[7][8] as f32, 1.0],
    ]
}

#[inline]
fn apply_homography(h: [[f32; 3]; 3], u: f32, v: f32) -> (f32, f32) {
    let x = h[0][0] * u + h[0][1] * v + h[0][2];
    let y = h[1][0] * u + h[1][1] * v + h[1][2];
    let w = h[2][0] * u + h[2][1] * v + h[2][2];
    let inv = if w.abs() > 1e-5 { 1.0 / w } else { 1.0 };
    (x * inv, y * inv)
}

#[inline]
fn bernstein3(i: usize, t: f32) -> f32 {
    let u = 1.0 - t;
    match i {
        0 => u * u * u,
        1 => 3.0 * u * u * t,
        2 => 3.0 * u * t * t,
        _ => t * t * t,
    }
}

/// Dispatches all 19 Blur & Sharpen + 40 Distort & Transform effects. Returns `true` if handled.
pub(crate) fn apply_spatial_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    t: f64,
    progress: f64,
) -> bool {
    let w = frame.width.max(1);
    let h = frame.height.max(1);
    let wf = w as f32;
    let hf = h as f32;

    match slug {
        // =====================================================================
        // Blur & Sharpen (19 nodes)
        // =====================================================================
        "gaussian-blur" | "blur" => {
            let rad = (num(p, "radius", 6.0) as f32).clamp(0.5, 48.0);
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let blurred = gaussian_blur_separable(frame, (rad * 0.45).max(0.4));
            if amt >= 0.999 {
                frame.data = blurred.data;
            } else {
                let src = frame.clone();
                render_xy_par(frame, |x, y| {
                    let a = rgba_u8_to_f(src.get_pixel(x, y));
                    let b = rgba_u8_to_f(blurred.get_pixel(x, y));
                    rgba_f_to_u8([
                        lerp(a[0], b[0], amt),
                        lerp(a[1], b[1], amt),
                        lerp(a[2], b[2], amt),
                        lerp(a[3], b[3], amt),
                    ])
                });
            }
        }

        "gaussian-blur-legacy" => {
            let rad = ((num(p, "radius", 6.0) as f32) * 0.5)
                .round()
                .clamp(1.0, 18.0) as u32;
            let p1 = box_blur_separable(frame, rad);
            let p2 = box_blur_separable(&p1, rad);
            let p3 = box_blur_separable(&p2, rad);
            frame.data = p3.data;
        }

        "box-blur" => {
            let rad = (num(p, "radius", 5.0) as f32).round().clamp(1.0, 24.0) as u32;
            let iters = (num(p, "iterations", 1.0) as u32).clamp(1, 3);
            let mut cur = frame.clone();
            for _ in 0..iters {
                cur = box_blur_separable(&cur, rad);
            }
            frame.data = cur.data;
        }

        "bilateral-blur" => {
            let rad = (num(p, "radius", 4.0) as i32).clamp(1, 8);
            let sigma_s = (rad as f32 * 0.7).max(0.8);
            let sigma_r = (num(p, "threshold", 0.16) as f32).clamp(0.02, 0.8);
            let inv_s = 1.0 / (2.0 * sigma_s * sigma_s);
            let inv_r = 1.0 / (2.0 * sigma_r * sigma_r);
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;

            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let mut acc = [0.0_f32; 4];
                let mut wsum = 0.0_f32;
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let c = rgba_u8_to_f(src.get_pixel(sx, sy));
                        let ds2 = (dx * dx + dy * dy) as f32;
                        let dr2 = (c[0] - c0[0]).powi(2)
                            + (c[1] - c0[1]).powi(2)
                            + (c[2] - c0[2]).powi(2);
                        let wt = (-ds2 * inv_s - dr2 * inv_r).exp();
                        for ch in 0..4 {
                            acc[ch] += c[ch] * wt;
                        }
                        wsum += wt;
                    }
                }
                let inv = 1.0 / wsum.max(1e-5);
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "directional-blur" => {
            let len = (num(p, "radius", 12.0) as f32).clamp(1.0, 64.0);
            let ang = (num(p, "angle", 0.0) as f32).to_radians();
            let dx = ang.cos();
            let dy = ang.sin();
            let taps = (len.ceil() as i32).clamp(3, 25);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let mut acc = [0.0_f32; 4];
                let xf = x as f32;
                let yf = y as f32;
                let denom = (2 * taps + 1) as f32;
                for i in -taps..=taps {
                    let s = (i as f32 / taps as f32) * len;
                    let c = src.sample_bilinear(xf + dx * s, yf + dy * s);
                    for ch in 0..4 {
                        acc[ch] += c[ch];
                    }
                }
                rgba_f_to_u8([
                    acc[0] / denom,
                    acc[1] / denom,
                    acc[2] / denom,
                    acc[3] / denom,
                ])
            });
        }

        "radial-blur" | "cc-radial-blur" => {
            let amt = (num(p, "radius", 10.0) as f32).clamp(1.0, 60.0);
            let zoom_mode = str_param(
                p,
                "mode",
                if slug == "cc-radial-blur" {
                    "zoom"
                } else {
                    "spin"
                },
            ) == "zoom";
            let cx = (num(p, "center_x", 50.0) as f32 / 100.0) * wf;
            let cy = (num(p, "center_y", 50.0) as f32 / 100.0) * hf;
            let samples = 11i32;
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let mut acc = [0.0_f32; 4];
                let denom = samples as f32;
                for i in 0..samples {
                    let f = (i as f32 / (samples - 1) as f32) - 0.5;
                    let c = if zoom_mode {
                        let sc = 1.0 - f * (amt * 0.012);
                        src.sample_bilinear(cx + dx * sc, cy + dy * sc)
                    } else {
                        let theta = f * (amt * 0.015);
                        let ct = theta.cos();
                        let st = theta.sin();
                        src.sample_bilinear(cx + dx * ct - dy * st, cy + dx * st + dy * ct)
                    };
                    for ch in 0..4 {
                        acc[ch] += c[ch];
                    }
                }
                rgba_f_to_u8([
                    acc[0] / denom,
                    acc[1] / denom,
                    acc[2] / denom,
                    acc[3] / denom,
                ])
            });
        }

        "cc-radial-fast-blur" => {
            // Exponential light-streak zoom blur toward center
            let strength = (num(p, "radius", 18.0) as f32 / 100.0).clamp(0.02, 0.85);
            let cx = (num(p, "center_x", 50.0) as f32 / 100.0) * wf;
            let cy = (num(p, "center_y", 50.0) as f32 / 100.0) * hf;
            let brightest = str_param(p, "mode", "standard") == "brightest";
            let src = frame.clone();
            let taps = 12usize;

            render_xy_par(frame, |x, y| {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let mut acc = [0.0_f32; 4];
                let mut wsum = 0.0_f32;
                for i in 0..taps {
                    let frac = i as f32 / (taps - 1) as f32;
                    let sc = 1.0 - frac * strength;
                    let wt = 1.0 - frac * 0.65;
                    let c = src.sample_bilinear(cx + dx * sc, cy + dy * sc);
                    if brightest {
                        for ch in 0..4 {
                            acc[ch] = acc[ch].max(c[ch] * wt);
                        }
                    } else {
                        for ch in 0..4 {
                            acc[ch] += c[ch] * wt;
                        }
                        wsum += wt;
                    }
                }
                if brightest {
                    rgba_f_to_u8(acc)
                } else {
                    rgba_f_to_u8([acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, acc[3] / wsum])
                }
            });
        }

        "cc-cross-blur" => {
            let rad = (num(p, "radius", 8.0) as i32).clamp(1, 28);
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;
            let denom = (2 * rad + 1) as f32;
            render_xy_par(frame, |x, y| {
                let mut ah = [0.0_f32; 4];
                let mut av = [0.0_f32; 4];
                for i in -rad..=rad {
                    let ph = rgba_u8_to_f(src.get_pixel((x as i32 + i).clamp(0, wi - 1) as u32, y));
                    let pv = rgba_u8_to_f(src.get_pixel(x, (y as i32 + i).clamp(0, hi - 1) as u32));
                    for c in 0..4 {
                        ah[c] += ph[c];
                        av[c] += pv[c];
                    }
                }
                rgba_f_to_u8([
                    0.5 * (ah[0] + av[0]) / denom,
                    0.5 * (ah[1] + av[1]) / denom,
                    0.5 * (ah[2] + av[2]) / denom,
                    0.5 * (ah[3] + av[3]) / denom,
                ])
            });
        }

        "cc-vector-blur" => {
            // Sobel gradient flow-tangent line-integral blur
            let amt = (num(p, "radius", 8.0) as f32).clamp(1.0, 24.0);
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;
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
                // Tangent perpendicular to gradient (contours flow smoothly)
                let len = (gx * gx + gy * gy).sqrt().max(1e-4);
                let vx = -gy / len;
                let vy = gx / len;
                let taps = 5i32;
                let mut acc = [0.0_f32; 4];
                for i in -taps..=taps {
                    let step = (i as f32 / taps as f32) * amt;
                    let c = src.sample_bilinear(x as f32 + vx * step, y as f32 + vy * step);
                    for ch in 0..4 {
                        acc[ch] += c[ch];
                    }
                }
                let inv = 1.0 / (2 * taps + 1) as f32;
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "channel-blur" => {
            let base = (num(p, "radius", 6.0) as f32).clamp(0.5, 24.0);
            let rr = (num(p, "r_radius", base as f64) as f32).clamp(0.5, 24.0);
            let gr = (num(p, "g_radius", (base * 0.5) as f64) as f32).clamp(0.5, 24.0);
            let br = (num(p, "b_radius", (base * 0.25) as f64) as f32).clamp(0.5, 24.0);
            let fr = gaussian_blur_separable(frame, rr * 0.45);
            let fg = gaussian_blur_separable(frame, gr * 0.45);
            let fb = gaussian_blur_separable(frame, br * 0.45);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                [
                    fr.get_pixel(x, y)[0],
                    fg.get_pixel(x, y)[1],
                    fb.get_pixel(x, y)[2],
                    src.get_pixel(x, y)[3],
                ]
            });
        }

        "compound-blur" => {
            // Luminance-driven multi-scale blur pyramid blend
            let max_r = (num(p, "radius", 10.0) as f32).clamp(1.0, 28.0);
            let mid = gaussian_blur_separable(frame, (max_r * 0.25).max(0.5));
            let heavy = gaussian_blur_separable(frame, (max_r * 0.6).max(1.0));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let c1 = rgba_u8_to_f(mid.get_pixel(x, y));
                let c2 = rgba_u8_to_f(heavy.get_pixel(x, y));
                let w_l = luma_709(c0[0], c0[1], c0[2]).clamp(0.0, 1.0);
                let out = if w_l < 0.5 {
                    let u = w_l * 2.0;
                    [
                        lerp(c0[0], c1[0], u),
                        lerp(c0[1], c1[1], u),
                        lerp(c0[2], c1[2], u),
                        c0[3],
                    ]
                } else {
                    let u = (w_l - 0.5) * 2.0;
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

        "smart-blur" => {
            // Edge-aware thresholded smoothing
            let rad = (num(p, "radius", 3.0) as i32).clamp(1, 7);
            let thresh = (num(p, "threshold", 0.14) as f32).clamp(0.02, 0.8);
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;
            render_xy_par(frame, |x, y| {
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                let mut acc = [0.0_f32; 4];
                let mut cnt = 0.0_f32;
                for dy in -rad..=rad {
                    let sy = (y as i32 + dy).clamp(0, hi - 1) as u32;
                    for dx in -rad..=rad {
                        let sx = (x as i32 + dx).clamp(0, wi - 1) as u32;
                        let c = rgba_u8_to_f(src.get_pixel(sx, sy));
                        let d = (c[0] - c0[0])
                            .abs()
                            .max((c[1] - c0[1]).abs())
                            .max((c[2] - c0[2]).abs());
                        if d <= thresh {
                            for ch in 0..4 {
                                acc[ch] += c[ch];
                            }
                            cnt += 1.0;
                        }
                    }
                }
                let inv = 1.0 / cnt.max(1.0);
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "camera-lens-blur" => {
            // Hexagonal iris aperture bokeh convolution with specular highlight bloom
            let rad = (num(p, "radius", 6.0) as i32).clamp(1, 10);
            let gain = (num(p, "amount", 1.2) as f32).clamp(0.2, 4.0);
            let blades = (num(p, "blades", 6.0) as f32).clamp(5.0, 9.0).round();
            let sector = TAU / blades;
            let rf = rad as f32;
            let mut offsets = Vec::new();
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let dist = ((dx * dx + dy * dy) as f32).sqrt();
                    let ang = (dy as f32).atan2(dx as f32);
                    let poly = dist * (ang.rem_euclid(sector) - sector * 0.5).cos();
                    if poly <= rf * 0.88 {
                        offsets.push((dx, dy));
                    }
                }
            }
            if offsets.is_empty() {
                offsets.push((0, 0));
            }
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;
            render_xy_par(frame, |x, y| {
                let mut acc = [0.0_f32; 4];
                let mut wsum = 0.0_f32;
                for &(dx, dy) in &offsets {
                    let c = rgba_u8_to_f(src.get_pixel(
                        (x as i32 + dx).clamp(0, wi - 1) as u32,
                        (y as i32 + dy).clamp(0, hi - 1) as u32,
                    ));
                    let l = luma_709(c[0], c[1], c[2]);
                    // Highlight bokeh disc energy boost
                    let wt = 1.0 + (l - 0.72).max(0.0).powi(2) * 6.0 * gain;
                    for ch in 0..4 {
                        acc[ch] += c[ch] * wt;
                    }
                    wsum += wt;
                }
                let inv = 1.0 / wsum.max(1e-5);
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "camera-shake-deblur" => {
            // Regularized directional Wiener-like iterative deconvolution along shake vector
            let len = (num(p, "radius", 5.0) as f32).clamp(1.0, 14.0);
            let ang = (num(p, "angle", 0.0) as f32).to_radians();
            let strength = (num(p, "amount", 1.2) as f32).clamp(0.1, 3.0);
            let dx = ang.cos();
            let dy = ang.sin();
            let mut cur = frame.clone();
            let taps = (len.round() as i32).clamp(2, 7);
            for _ in 0..2 {
                let prev = cur.clone();
                render_xy_par(&mut cur, |x, y| {
                    let c0 = rgba_u8_to_f(prev.get_pixel(x, y));
                    let mut blurred = [0.0_f32; 4];
                    let denom = (2 * taps + 1) as f32;
                    for i in -taps..=taps {
                        let s = (i as f32 / taps as f32) * len;
                        let c = prev.sample_bilinear(x as f32 + dx * s, y as f32 + dy * s);
                        for ch in 0..4 {
                            blurred[ch] += c[ch];
                        }
                    }
                    let mut out = [0.0_f32; 4];
                    for ch in 0..3 {
                        let est = blurred[ch] / denom;
                        let detail = (c0[ch] - est).clamp(-0.35, 0.35);
                        out[ch] = (c0[ch] + detail * strength * 0.75).clamp(0.0, 1.0);
                    }
                    out[3] = c0[3];
                    rgba_f_to_u8(out)
                });
            }
            frame.data = cur.data;
        }

        "sharpen" => {
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 5.0);
            let src = frame.clone();
            let wi = w as i32;
            let hi = h as i32;
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = rgba_u8_to_f(src.get_pixel((x as i32 - 1).clamp(0, wi - 1) as u32, y));
                let r = rgba_u8_to_f(src.get_pixel((x as i32 + 1).clamp(0, wi - 1) as u32, y));
                let u = rgba_u8_to_f(src.get_pixel(x, (y as i32 - 1).clamp(0, hi - 1) as u32));
                let d = rgba_u8_to_f(src.get_pixel(x, (y as i32 + 1).clamp(0, hi - 1) as u32));
                let mut out = [0.0_f32; 4];
                for ch in 0..3 {
                    let lap = 4.0 * c[ch] - l[ch] - r[ch] - u[ch] - d[ch];
                    out[ch] = (c[ch] + lap * amt * 0.45).clamp(0.0, 1.0);
                }
                out[3] = c[3];
                rgba_f_to_u8(out)
            });
        }

        "unsharp-mask" => {
            let rad = (num(p, "radius", 3.0) as f32).clamp(0.5, 24.0);
            let amt = (num(p, "amount", 1.2) as f32).clamp(0.0, 5.0);
            let thresh = (num(p, "threshold", 0.02) as f32).clamp(0.0, 0.5);
            let blurred = gaussian_blur_separable(frame, (rad * 0.5).max(0.4));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(blurred.get_pixel(x, y));
                let mut out = [0.0_f32; 4];
                for ch in 0..3 {
                    let diff = c[ch] - b[ch];
                    out[ch] = if diff.abs() > thresh {
                        (c[ch] + diff * amt).clamp(0.0, 1.0)
                    } else {
                        c[ch]
                    };
                }
                out[3] = c[3];
                rgba_f_to_u8(out)
            });
        }

        "reduce-interlace-flicker" => {
            // Vertical [0.25, 0.5, 0.25] interlace anti-flicker low-pass filter
            let softness = (num(p, "amount", 1.0) as f32).clamp(0.0, 2.0);
            let w_side = (0.25 * softness).clamp(0.0, 0.45);
            let w_mid = 1.0 - 2.0 * w_side;
            let src = frame.clone();
            let hi = h as i32;
            render_xy_par(frame, |x, y| {
                let up = rgba_u8_to_f(src.get_pixel(x, (y as i32 - 1).clamp(0, hi - 1) as u32));
                let mid = rgba_u8_to_f(src.get_pixel(x, y));
                let dn = rgba_u8_to_f(src.get_pixel(x, (y as i32 + 1).clamp(0, hi - 1) as u32));
                rgba_f_to_u8([
                    up[0] * w_side + mid[0] * w_mid + dn[0] * w_side,
                    up[1] * w_side + mid[1] * w_mid + dn[1] * w_side,
                    up[2] * w_side + mid[2] * w_mid + dn[2] * w_side,
                    mid[3],
                ])
            });
        }

        // =====================================================================
        // Distort & Transform (40 nodes)
        // =====================================================================
        "transform" => {
            let scale_x = (num(p, "scale_x", num(p, "scale", 1.0)) as f32).max(0.02);
            let scale_y = (num(p, "scale_y", num(p, "scale", 1.0)) as f32).max(0.02);
            let rot = (num(p, "angle", 0.0) as f32).to_radians();
            let skew = (num(p, "skew", 0.0) as f32).to_radians().tan();
            let cx = (num(p, "x", 50.0) as f32 / 100.0) * wf;
            let cy = (num(p, "y", 50.0) as f32 / 100.0) * hf;
            let tx = num(p, "translate_x", 0.0) as f32;
            let ty = num(p, "translate_y", 0.0) as f32;
            let ca = (-rot).cos();
            let sa = (-rot).sin();
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let dx = x as f32 - cx - tx;
                let dy = y as f32 - cy - ty;
                let rx = dx * ca - dy * sa;
                let ry = dx * sa + dy * ca;
                let sx = (rx - skew * ry) / scale_x + cx;
                let sy = ry / scale_y + cy;
                if sx >= 0.0 && sx < wf && sy >= 0.0 && sy < hf {
                    rgba_f_to_u8(src.sample_catmull_rom(sx, sy))
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "zoom" => {
            let from = num(p, "from", 1.0);
            let to = num(p, "to", 1.15);
            let scale = (from + (to - from) * progress).max(0.05) as f32;
            let cx = (num(p, "x", 50.0) as f32 / 100.0) * wf;
            let cy = (num(p, "y", 50.0) as f32 / 100.0) * hf;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let sx = (x as f32 - cx) / scale + cx;
                let sy = (y as f32 - cy) / scale + cy;
                if sx >= 0.0 && sx < wf && sy >= 0.0 && sy < hf {
                    rgba_f_to_u8(src.sample_catmull_rom(sx, sy))
                } else {
                    [0, 0, 0, 255]
                }
            });
        }

        "mirror" => {
            let ang = (num(p, "angle", 0.0) as f32).to_radians();
            let cx = (num(p, "x", 50.0) as f32 / 100.0) * wf;
            let cy = (num(p, "y", 50.0) as f32 / 100.0) * hf;
            let nx = ang.cos();
            let ny = ang.sin();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let side = dx * nx + dy * ny;
                let (sx, sy) = if side > 0.0 {
                    (x as f32 - 2.0 * side * nx, y as f32 - 2.0 * side * ny)
                } else {
                    (x as f32, y as f32)
                };
                rgba_f_to_u8(src.sample_bilinear(sx, sy))
            });
        }

        "offset" => {
            let ox = (num(p, "shift_x", num(p, "amount", 25.0)) as f32) / wf;
            let oy = (num(p, "shift_y", 0.0) as f32) / hf;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - ox;
                let v = y as f32 / hf - oy;
                rgba_f_to_u8(src.sample_bilinear_uv_repeat(u, v))
            });
        }

        "motion-tile" => {
            let scale = (num(p, "scale", 1.0) as f32).clamp(0.15, 8.0);
            let phase = (num(p, "amount", 0.0) as f32) / 100.0;
            let mirror = bool_param_val(p, "mirror_edges", true);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 / wf - 0.5) * scale + 0.5 + phase;
                let v = (y as f32 / hf - 0.5) * scale + 0.5;
                let c = if mirror {
                    src.sample_bilinear_uv_mirror(u, v)
                } else {
                    src.sample_bilinear_uv_repeat(u, v)
                };
                rgba_f_to_u8(c)
            });
        }

        "corner-pin" | "cc-power-pin" => {
            let amt = (num(p, "amount", 20.0) as f32 / 250.0).clamp(-0.38, 0.38);
            let inset = if slug == "cc-power-pin" {
                amt * 1.15
            } else {
                amt
            };
            let tl = (
                num(p, "tl_x", inset.max(0.0) as f64) as f32,
                num(p, "tl_y", (inset * 0.5).max(0.0) as f64) as f32,
            );
            let tr = (
                num(p, "tr_x", (1.0 - inset.max(0.0)) as f64) as f32,
                num(p, "tr_y", (inset * 0.5).max(0.0) as f64) as f32,
            );
            let bl = (
                num(p, "bl_x", (-inset).max(0.0) as f64) as f32,
                num(p, "bl_y", 1.0) as f32,
            );
            let br = (
                num(p, "br_x", (1.0 - (-inset).max(0.0)) as f64) as f32,
                num(p, "br_y", 1.0) as f32,
            );
            let hmat = solve_homography(
                [tl, tr, br, bl],
                [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            );
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let (su, sv) = apply_homography(hmat, u, v);
                if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                    rgba_f_to_u8(src.sample_catmull_rom_uv(su, sv))
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "bezier-warp" => {
            // 4x4 bicubic Bezier UV patch deformation
            let k = (num(p, "amount", 25.0) as f32 / 220.0).clamp(-0.45, 0.45);
            let mut ctrl = [[(0.0_f32, 0.0_f32); 4]; 4];
            for (j, row) in ctrl.iter_mut().enumerate() {
                for (i, cell) in row.iter_mut().enumerate() {
                    let u = i as f32 / 3.0;
                    let v = j as f32 / 3.0;
                    let bow_u = if j == 1 || j == 2 { (u - 0.5) * k } else { 0.0 };
                    let bow_v = if i == 1 || i == 2 { (v - 0.5) * k } else { 0.0 };
                    *cell = (u + bow_u, v + bow_v);
                }
            }
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut su = 0.0_f32;
                let mut sv = 0.0_f32;
                for (j, row) in ctrl.iter().enumerate() {
                    let bv = bernstein3(j, v);
                    for (i, &(cx, cy)) in row.iter().enumerate() {
                        let w_ij = bernstein3(i, u) * bv;
                        su += cx * w_ij;
                        sv += cy * w_ij;
                    }
                }
                rgba_f_to_u8(src.sample_bilinear_uv_zero(su, sv))
            });
        }

        "mesh-warp" => {
            let amp = (num(p, "amount", 25.0) as f32 / 400.0).clamp(-0.35, 0.35);
            let cells = (num(p, "rows", 4.0) as f32).clamp(2.0, 12.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = (v * cells * PI).sin() * (u * (1.0 - u) * 4.0) * amp;
                let dv = (u * cells * PI).sin() * (v * (1.0 - v) * 4.0) * amp;
                rgba_f_to_u8(src.sample_bilinear_uv(u + du, v + dv))
            });
        }

        "reshape" => {
            let amt = (num(p, "amount", 25.0) as f32 / 100.0).clamp(-1.0, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt().max(1e-5);
                let env = (1.0 - (r * 2.0).min(1.0)).powi(2);
                let su = 0.5 + du * (1.0 + amt * 0.35 * env);
                let sv = 0.5 + dv * (1.0 - amt * 0.25 * env);
                rgba_f_to_u8(src.sample_bilinear_uv(su, sv))
            });
        }

        "liquify" => {
            let amt = (num(p, "amount", 30.0) as f32 / 100.0).clamp(-2.0, 2.0);
            let rad = (num(p, "scale", 1.0) as f32 * 0.35).clamp(0.08, 0.75);
            let ang = (num(p, "angle", 35.0) as f32).to_radians();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = u - 0.5;
                let dv = v - 0.5;
                let d = (du * du + dv * dv).sqrt();
                if d < rad {
                    let k = (1.0 - d / rad).powi(2);
                    let su = u - ang.cos() * amt * 0.18 * k;
                    let sv = v - ang.sin() * amt * 0.18 * k;
                    rgba_f_to_u8(src.sample_bilinear_uv(su, sv))
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "bulge" => {
            let height = (num(p, "amount", 35.0) as f32 / 100.0).clamp(-1.5, 1.5);
            let rad = (num(p, "scale", 1.0) as f32 * 0.45).clamp(0.1, 0.9);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                if r < rad && r > 1e-5 {
                    let rn = r / rad;
                    let factor = 1.0 - height * 0.55 * (1.0 - rn * rn);
                    rgba_f_to_u8(src.sample_bilinear_uv(0.5 + du * factor, 0.5 + dv * factor))
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "twirl" => {
            let twist = (num(p, "angle", num(p, "amount", 60.0)) as f32).to_radians();
            let rad = (num(p, "scale", 1.0) as f32 * 0.5).clamp(0.08, 1.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                if r < rad {
                    let k = 1.0 - r / rad;
                    let a = twist * k * k;
                    let ca = a.cos();
                    let sa = a.sin();
                    rgba_f_to_u8(
                        src.sample_bilinear_uv(0.5 + du * ca - dv * sa, 0.5 + du * sa + dv * ca),
                    )
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "ripple" => {
            let amp = (num(p, "amount", 20.0) as f32 / 1000.0).clamp(-0.15, 0.15);
            let freq = (num(p, "scale", 1.0) as f32 * 28.0).clamp(4.0, 120.0);
            let phase = t as f32 * 6.0;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt().max(1e-5);
                let wave = (r * freq - phase).sin() * (-r * 2.2).exp() * amp;
                rgba_f_to_u8(
                    src.sample_bilinear_uv(0.5 + du + (du / r) * wave, 0.5 + dv + (dv / r) * wave),
                )
            });
        }

        "wave-warp" => {
            let height = (num(p, "amount", 20.0) as f32 / 600.0).clamp(-0.25, 0.25);
            let width = (num(p, "scale", 1.0) as f32 * 18.0).clamp(2.0, 90.0);
            let dir = (num(p, "angle", 0.0) as f32).to_radians();
            let phase = t as f32 * 5.0;
            let wave_type = str_param(p, "wave_type", "sine");
            let cd = dir.cos();
            let sd = dir.sin();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let arg = (u * cd + v * sd) * width + phase;
                let wval = match wave_type {
                    "square" => arg.sin().signum(),
                    "triangle" => 1.0 - 4.0 * ((arg / TAU).rem_euclid(1.0) - 0.5).abs(),
                    "sawtooth" => 2.0 * (arg / TAU).rem_euclid(1.0) - 1.0,
                    _ => arg.sin(),
                };
                rgba_f_to_u8(src.sample_bilinear_uv(u - sd * wval * height, v + cd * wval * height))
            });
        }

        "turbulent-displace" => {
            let amt = (num(p, "amount", 25.0) as f32 / 400.0).clamp(-0.35, 0.35);
            let freq = (num(p, "scale", 1.0) as f32 * 5.5).clamp(1.0, 28.0);
            let evo = (t as f32) * 0.45;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let nx = fbm_2d(u * freq + evo, v * freq, 4, 101) - 0.5;
                let ny = fbm_2d(u * freq + 19.3, v * freq + evo + 7.1, 4, 211) - 0.5;
                rgba_f_to_u8(src.sample_bilinear_uv(u + nx * amt, v + ny * amt))
            });
        }

        "displacement-map" => {
            let max_d = (num(p, "amount", 25.0) as f32 / 400.0).clamp(-0.35, 0.35);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let dx = (c[0] - 0.5) * max_d;
                let dy = (c[1] - 0.5) * max_d;
                rgba_f_to_u8(src.sample_bilinear_uv(x as f32 / wf + dx, y as f32 / hf + dy))
            });
        }

        "spherize" => {
            let rad = (num(p, "scale", 1.0) as f32 * 0.45).clamp(0.1, 0.9);
            let amt = (num(p, "amount", 50.0) as f32 / 100.0).clamp(-1.0, 1.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                if r < rad && r > 1e-5 {
                    let rn = (r / rad).clamp(0.0, 0.9999);
                    let sph = (rn.asin() / (PI * 0.5)) / rn;
                    let k = lerp(1.0, sph, amt.clamp(-1.0, 1.0));
                    rgba_f_to_u8(src.sample_bilinear_uv(0.5 + du * k, 0.5 + dv * k))
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "polar" => {
            // Exact Rect <-> Polar coordinate transformation
            let interp = (num(p, "amount", 100.0) as f32 / 100.0).clamp(0.0, 1.0);
            let rect_to_polar = str_param(p, "mode", "rect-to-polar") != "polar-to-rect";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let (pu, pv) = if rect_to_polar {
                    let dx = u - 0.5;
                    let dy = v - 0.5;
                    let r = ((dx * dx + dy * dy).sqrt() * 2.0).clamp(0.0, 1.0);
                    let a = (dy.atan2(dx) + PI) / TAU;
                    (a, r)
                } else {
                    let theta = u * TAU - PI;
                    let r = v * 0.5;
                    (0.5 + r * theta.cos(), 0.5 + r * theta.sin())
                };
                rgba_f_to_u8(src.sample_bilinear_uv(lerp(u, pu, interp), lerp(v, pv, interp)))
            });
        }

        "magnify" => {
            let mag = (num(p, "scale", 1.8) as f32).clamp(0.25, 8.0);
            let rad = (num(p, "amount", 30.0) as f32 / 120.0).clamp(0.06, 0.6);
            let cx = num(p, "center_x", 50.0) as f32 / 100.0;
            let cy = num(p, "center_y", 50.0) as f32 / 100.0;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = u - cx;
                let dv = v - cy;
                let r = (du * du + dv * dv).sqrt();
                if r < rad {
                    let edge = smoothstep(rad, rad * 0.88, r);
                    let su = cx + du / lerp(1.0, mag, edge);
                    let sv = cy + dv / lerp(1.0, mag, edge);
                    let mut c = src.sample_catmull_rom_uv(su, sv);
                    let rim =
                        smoothstep(rad * 0.88, rad, r) * (1.0 - smoothstep(rad * 0.98, rad, r));
                    for ch in &mut c[..3] {
                        *ch = (*ch + rim * 0.2).clamp(0.0, 1.0);
                    }
                    rgba_f_to_u8(c)
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "optics-compensation" => {
            // Brown-Conrady radial barrel/pincushion lens model
            let k1 = (num(p, "amount", 35.0) as f32 / 100.0).clamp(-1.8, 1.8);
            let k2 = k1 * k1 * 0.25;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = (x as f32 / wf - 0.5) * 2.0;
                let dv = (y as f32 / hf - 0.5) * 2.0;
                let r2 = du * du + dv * dv;
                let dist = 1.0 + k1 * r2 + k2 * r2 * r2;
                let su = 0.5 + du * dist * 0.5;
                let sv = 0.5 + dv * dist * 0.5;
                rgba_f_to_u8(src.sample_catmull_rom_uv(su, sv))
            });
        }

        "rolling-shutter" => {
            // CMOS scanline shear/wobble distortion
            let skew = (num(p, "amount", 25.0) as f32 / 350.0).clamp(-0.35, 0.35);
            let phase = t as f32 * 8.0;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let shift = (v - 0.5) * skew + (v * 6.0 + phase).sin() * skew * 0.25;
                rgba_f_to_u8(src.sample_bilinear_uv(u + shift, v))
            });
        }

        "warp" => {
            let bend = (num(p, "amount", 30.0) as f32 / 150.0).clamp(-1.2, 1.2);
            let style = str_param(p, "style", "arc");
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let (su, sv) = match style {
                    "flag" => (u, v - (u * TAU).sin() * bend * 0.15),
                    "fisheye" => {
                        let du = u - 0.5;
                        let dv = v - 0.5;
                        let r2 = du * du + dv * dv;
                        (0.5 + du * (1.0 - bend * r2), 0.5 + dv * (1.0 - bend * r2))
                    }
                    _ => {
                        // Arc bend
                        let arch = (1.0 - (2.0 * u - 1.0).powi(2)) * bend * 0.25;
                        (u, v + arch)
                    }
                };
                rgba_f_to_u8(src.sample_bilinear_uv_zero(su, sv))
            });
        }

        "cc-bend-it" => {
            let bend = (num(p, "amount", 30.0) as f32 / 100.0).clamp(-2.0, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let curv = (1.0 - v).powi(2) * bend * 0.35;
                rgba_f_to_u8(src.sample_bilinear_uv_zero(u - curv, v))
            });
        }

        "cc-bender" => {
            let bend = (num(p, "amount", 30.0) as f32 / 120.0).clamp(-1.5, 1.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let s_curve = ((v - 0.5) * PI).sin() * bend * 0.22;
                rgba_f_to_u8(src.sample_bilinear_uv_zero(u - s_curve, v))
            });
        }

        "cc-flo-motion" => {
            // Dual-knot gravitational vortex warp
            let amt = (num(p, "amount", 30.0) as f32 / 180.0).clamp(-0.6, 0.6);
            let k1 = (0.3_f32, 0.5_f32);
            let k2 = (0.7_f32, 0.5_f32);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let d1x = u - k1.0;
                let d1y = v - k1.1;
                let r1 = (d1x * d1x + d1y * d1y).sqrt().max(0.05);
                let d2x = u - k2.0;
                let d2y = v - k2.1;
                let r2 = (d2x * d2x + d2y * d2y).sqrt().max(0.05);
                let su = u - (d1x / r1 * (-r1 * 4.0).exp() - d2x / r2 * (-r2 * 4.0).exp()) * amt;
                let sv = v - (d1y / r1 * (-r1 * 4.0).exp() - d2y / r2 * (-r2 * 4.0).exp()) * amt;
                rgba_f_to_u8(src.sample_bilinear_uv(su, sv))
            });
        }

        "cc-griddler" => {
            let tiles = (num(p, "scale", 1.0) as f32 * 6.0).clamp(2.0, 24.0).round();
            let rot = (num(p, "angle", 15.0) as f32).to_radians();
            let scale_tile = (1.0 - (num(p, "amount", 15.0) as f32 / 150.0)).clamp(0.3, 1.8);
            let ca = rot.cos();
            let sa = rot.sin();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let gx = (u * tiles).floor();
                let gy = (v * tiles).floor();
                let lu = (u * tiles - gx) - 0.5;
                let lv = (v * tiles - gy) - 0.5;
                let rlu = (lu * ca - lv * sa) / scale_tile;
                let rlv = (lu * sa + lv * ca) / scale_tile;
                if rlu.abs() <= 0.5 && rlv.abs() <= 0.5 {
                    rgba_f_to_u8(
                        src.sample_bilinear_uv((gx + 0.5 + rlu) / tiles, (gy + 0.5 + rlv) / tiles),
                    )
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "cc-hextile" => {
            // Exact hexagonal axial-coordinate seamless tiling
            let freq = (num(p, "scale", 1.0) as f32 * 5.0).clamp(1.5, 24.0);
            let rot = (num(p, "angle", 0.0) as f32).to_radians();
            let ca = rot.cos();
            let sa = rot.sin();
            let src = frame.clone();
            let s3 = 3.0_f32.sqrt();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - 0.5;
                let v = y as f32 / hf - 0.5;
                let px = (u * ca - v * sa) * freq;
                let py = (u * sa + v * ca) * freq;
                // Two shifted rectangular hex lattices -> pick nearer hex center
                let r_w = 1.0_f32;
                let r_h = s3;
                let ax = (px / r_w).round() * r_w;
                let ay = (py / r_h).round() * r_h;
                let bx = ((px - 0.5 * r_w) / r_w).round() * r_w + 0.5 * r_w;
                let by = ((py - 0.5 * r_h) / r_h).round() * r_h + 0.5 * r_h;
                let da = (px - ax).powi(2) + (py - ay).powi(2);
                let db = (px - bx).powi(2) + (py - by).powi(2);
                let (lx, ly) = if da < db {
                    (px - ax, py - ay)
                } else {
                    (px - bx, py - by)
                };
                rgba_f_to_u8(src.sample_bilinear_uv_mirror(0.5 + lx, 0.5 + ly))
            });
        }

        "cc-kaleida" => {
            // Multi-mirror kaleidoscopic angular folding
            let mirrors = (num(p, "amount", 25.0) as f32 / 4.0)
                .round()
                .clamp(3.0, 16.0);
            let rot = (num(p, "angle", 0.0) as f32).to_radians();
            let sector = TAU / mirrors;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                let theta = (dv.atan2(du) - rot).rem_euclid(TAU);
                let mut local = theta.rem_euclid(sector);
                if local > sector * 0.5 {
                    local = sector - local;
                }
                let su = 0.5 + r * (local + rot).cos();
                let sv = 0.5 + r * (local + rot).sin();
                rgba_f_to_u8(src.sample_bilinear_uv_mirror(su, sv))
            });
        }

        "cc-lens" => {
            let size = (num(p, "amount", 45.0) as f32 / 100.0).clamp(0.05, 1.5);
            let conv = (num(p, "scale", 1.0) as f32).clamp(-2.0, 3.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = (x as f32 / wf - 0.5) * 2.0;
                let dv = (y as f32 / hf - 0.5) * 2.0;
                let r = (du * du + dv * dv).sqrt();
                if r < size && r > 1e-5 {
                    let rn = r / size;
                    let z = (1.0 - rn * rn).max(0.0).sqrt();
                    let factor = 1.0 / (1.0 + conv * z);
                    rgba_f_to_u8(
                        src.sample_bilinear_uv(0.5 + du * factor * 0.5, 0.5 + dv * factor * 0.5),
                    )
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "cc-page-turn" => {
            // Real 3D cylindrical curl page-turn with backside shading & cast drop shadow
            let fold = (num(p, "amount", 35.0) as f32 / 100.0).clamp(0.0, 1.0);
            let radius = (num(p, "scale", 1.0) as f32 * 0.12).clamp(0.03, 0.35);
            let ang = (num(p, "angle", -35.0) as f32).to_radians();
            let dx = ang.cos();
            let dy = ang.sin();
            let fold_pos = lerp(1.15, -0.15, fold);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                // Signed coordinate along fold normal
                let s = (u - 0.5) * dx + (v - 0.5) * dy + 0.5;
                let d = s - fold_pos;
                if d > radius {
                    // Curled away -> revealed transparent/shadow region
                    let shadow = (-(d - radius) * 14.0).exp() * 0.45;
                    [0, 0, 0, (shadow * 255.0).round() as u8]
                } else if d > 0.0 {
                    // Wrapped onto cylindrical curl front/back
                    let theta = (d / radius).clamp(0.0, 1.0).asin();
                    let arc = radius * (PI - theta);
                    let delta = arc - d;
                    let su = u + dx * delta;
                    let sv = v + dy * delta;
                    if (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv) {
                        let mut c = src.sample_bilinear_uv(su, sv);
                        // Backside lighting highlight along cylinder crest
                        let shade = 0.45 + 0.55 * theta.cos();
                        for ch in &mut c[..3] {
                            *ch = (*ch * shade + 0.12 * theta.sin()).clamp(0.0, 1.0);
                        }
                        rgba_f_to_u8(c)
                    } else {
                        let mut c = src.sample_bilinear_uv(u, v);
                        let shade = 0.75 + 0.25 * theta.cos();
                        for ch in &mut c[..3] {
                            *ch *= shade;
                        }
                        rgba_f_to_u8(c)
                    }
                } else {
                    // Flat uncurled page with subtle crease shadow near cylinder
                    let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                    let shadow = 1.0 - (-d.abs() * 18.0).exp() * 0.22;
                    for ch in &mut c[..3] {
                        *ch *= shadow;
                    }
                    rgba_f_to_u8(c)
                }
            });
        }

        "cc-repetile" => {
            let expand = (num(p, "scale", 1.5) as f32).clamp(1.0, 6.0);
            let unfold = str_param(p, "tiling", "unfold") == "unfold";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 / wf - 0.5) * expand + 0.5;
                let v = (y as f32 / hf - 0.5) * expand + 0.5;
                let c = if unfold {
                    src.sample_bilinear_uv_mirror(u, v)
                } else {
                    src.sample_bilinear_uv_repeat(u, v)
                };
                rgba_f_to_u8(c)
            });
        }

        "cc-ripple-pulse" => {
            // Propagating Gaussian-envelope ring shockwave pulse
            let amp = (num(p, "amount", 25.0) as f32 / 500.0).clamp(-0.2, 0.2);
            let ring_r = ((t as f32 * 0.45) % 0.85) + 0.08;
            let width = (num(p, "scale", 1.0) as f32 * 0.08).clamp(0.02, 0.25);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt().max(1e-5);
                let delta = r - ring_r;
                let env = (-(delta * delta) / (2.0 * width * width)).exp();
                let disp = (delta / width * PI).sin() * env * amp;
                rgba_f_to_u8(
                    src.sample_bilinear_uv(0.5 + du + (du / r) * disp, 0.5 + dv + (dv / r) * disp),
                )
            });
        }

        "cc-slant" => {
            let slant = (num(p, "amount", 25.0) as f32 / 100.0).clamp(-2.0, 2.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let su = u - (1.0 - v) * slant * 0.5;
                rgba_f_to_u8(src.sample_bilinear_uv_zero(su, v))
            });
        }

        "cc-smear" | "smear" => {
            let amt = (num(p, "amount", 30.0) as f32 / 250.0).clamp(-0.5, 0.5);
            let ang = (num(p, "angle", 0.0) as f32).to_radians();
            let dx = ang.cos();
            let dy = ang.sin();
            let organic = slug == "smear";
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = u - 0.5;
                let dv = v - 0.5;
                let falloff = (-(du * du + dv * dv) * 5.0).exp();
                let n = if organic {
                    0.5 + fbm_2d(u * 8.0, v * 8.0, 3, 55)
                } else {
                    1.0
                };
                let su = u - dx * amt * falloff * n;
                let sv = v - dy * amt * falloff * n;
                rgba_f_to_u8(src.sample_bilinear_uv(su, sv))
            });
        }

        "cc-split" | "cc-split-2" => {
            let split_a = (num(p, "amount", 25.0) as f32 / 150.0).clamp(0.0, 0.5);
            let split_b = if slug == "cc-split-2" {
                split_a * 0.65
            } else {
                split_a
            };
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let arch = (v * PI).sin();
                let open_l = split_a * arch;
                let open_r = split_b * arch;
                let du = u - 0.5;
                if du < -open_l {
                    rgba_f_to_u8(src.sample_bilinear_uv(u + open_l, v))
                } else if du > open_r {
                    rgba_f_to_u8(src.sample_bilinear_uv(u - open_r, v))
                } else {
                    [0, 0, 0, 0]
                }
            });
        }

        "cc-tiler" => {
            let tiles = (num(p, "scale", 2.0) as f32).clamp(0.5, 16.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 / wf - 0.5) * tiles + 0.5;
                let v = (y as f32 / hf - 0.5) * tiles + 0.5;
                rgba_f_to_u8(src.sample_bilinear_uv_repeat(u, v))
            });
        }

        "upscale" => {
            // Catmull-Rom 4x4 bicubic super-resolution resample + local contrast detail sharpening
            let scale = (num(p, "scale", 1.25) as f32).clamp(1.0, 4.0);
            let detail = (num(p, "amount", 25.0) as f32 / 100.0).clamp(0.0, 1.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let sx = (x as f32 - wf * 0.5) / scale + wf * 0.5;
                let sy = (y as f32 - hf * 0.5) / scale + hf * 0.5;
                let hi = src.sample_catmull_rom(sx, sy);
                let lo = src.sample_bilinear(sx, sy);
                rgba_f_to_u8([
                    (hi[0] + (hi[0] - lo[0]) * detail * 1.6).clamp(0.0, 1.0),
                    (hi[1] + (hi[1] - lo[1]) * detail * 1.6).clamp(0.0, 1.0),
                    (hi[2] + (hi[2] - lo[2]) * detail * 1.6).clamp(0.0, 1.0),
                    hi[3],
                ])
            });
        }

        _ => return false,
    }
    true
}
