//! Keying & Matte Cleanup (22 nodes) + Channel & Composite Operations (13 nodes) = 35 nodes.
//!
//! Includes chroma/YCbCr/RGB/YUV/Lab keyers, dual-matte Color Difference Key, Cryptomatte ID
//! coverage extraction, morphological circular-disk erosion/dilation + Gaussian feather chokers,
//! spill suppression, color-matting decontamination, channel swizzling/matrices, and selective color isolation.

use crate::processor::{
    RgbaFrame, bool_param_val, hash_u32, hsl_to_rgb, lerp, luma_709, map_pixels_par, num,
    parse_hex_rgb, render_xy_par, rgb_to_hsl, rgb_to_lab, rgb_to_yuv, rgba_f_to_u8, rgba_u8_to_f,
    smoothstep, str_param,
};
use crate::shaders_spatial::gaussian_blur_separable;
use serde_json::Value;
use std::collections::BTreeMap;

/// Circular-disk morphological erosion (`choke > 0`) or dilation (`choke < 0`) on alpha channel.
fn morph_alpha_disk(src: &RgbaFrame, choke_px: f32) -> RgbaFrame {
    let rad = choke_px.abs().round().clamp(1.0, 12.0) as i32;
    let erode = choke_px > 0.0;
    let mut offsets = Vec::new();
    let r2 = (rad * rad) as f32 + 0.5;
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            if (dx * dx + dy * dy) as f32 <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    let w = src.width.max(1);
    let h = src.height.max(1);
    let wi = w as i32;
    let hi = h as i32;
    let mut out = src.clone();
    render_xy_par(&mut out, |x, y| {
        let mut px = src.get_pixel(x, y);
        let mut best = if erode { 255u8 } else { 0u8 };
        for &(dx, dy) in &offsets {
            let a = src.get_pixel(
                (x as i32 + dx).clamp(0, wi - 1) as u32,
                (y as i32 + dy).clamp(0, hi - 1) as u32,
            )[3];
            best = if erode { best.min(a) } else { best.max(a) };
        }
        px[3] = best;
        px
    });
    out
}

fn feather_alpha_only(frame: &mut RgbaFrame, radius: f32) {
    if radius < 0.3 {
        return;
    }
    let blurred = gaussian_blur_separable(frame, (radius * 0.5).clamp(0.4, 16.0));
    let src = frame.clone();
    render_xy_par(frame, |x, y| {
        let mut px = src.get_pixel(x, y);
        px[3] = blurred.get_pixel(x, y)[3];
        px
    });
}

#[inline]
fn blend_channel(a: f32, b: f32, mode: &str) -> f32 {
    match mode {
        "multiply" => a * b,
        "screen" => 1.0 - (1.0 - a) * (1.0 - b),
        "overlay" => {
            if a < 0.5 {
                2.0 * a * b
            } else {
                1.0 - 2.0 * (1.0 - a) * (1.0 - b)
            }
        }
        "soft-light" => (1.0 - 2.0 * b) * a * a + 2.0 * b * a,
        "difference" => (a - b).abs(),
        "add" => (a + b).min(1.0),
        "subtract" => (a - b).max(0.0),
        "darken" => a.min(b),
        "lighten" => a.max(b),
        _ => b,
    }
}

#[inline]
fn pick_channel(px: [f32; 4], sel: &str) -> f32 {
    match sel {
        "red" | "r" => px[0],
        "green" | "g" => px[1],
        "blue" | "b" => px[2],
        "alpha" | "a" => px[3],
        "luma" | "luminance" => luma_709(px[0], px[1], px[2]),
        "full" | "one" => 1.0,
        "off" | "zero" => 0.0,
        "invert-luma" => 1.0 - luma_709(px[0], px[1], px[2]),
        _ => px[0],
    }
}

/// Dispatches all 22 Keying/Matte + 13 Channel/Composite effects. Returns `true` if handled.
pub(crate) fn apply_key_channel_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    orig_frame: Option<&RgbaFrame>,
) -> bool {
    let w = frame.width.max(1);
    let h = frame.height.max(1);

    match slug {
        // =====================================================================
        // Keying & Matte (22 nodes)
        // =====================================================================
        "screen-key" => {
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let key_yuv = rgb_to_yuv(key[0], key[1], key[2]);
            let tol = (num(p, "tolerance", 0.22) as f32).clamp(0.01, 1.0);
            let soft = (num(p, "softness", 2.5) as f32 / 30.0).clamp(0.01, 0.8);
            let choke = num(p, "choke", 0.0) as f32;
            let despill = (num(p, "suppression", 45.0) as f32 / 100.0).clamp(0.0, 1.0);
            let green_screen = key[1] >= key[2];

            map_pixels_par(frame, |px| {
                let yuv = rgb_to_yuv(px[0], px[1], px[2]);
                let chroma_dist =
                    ((yuv[1] - key_yuv[1]).powi(2) + (yuv[2] - key_yuv[2]).powi(2)).sqrt() * 2.2;
                let rgb_dist = ((px[0] - key[0]).powi(2)
                    + (px[1] - key[1]).powi(2)
                    + (px[2] - key[2]).powi(2))
                .sqrt();
                let dist = 0.65 * chroma_dist + 0.35 * rgb_dist;
                let alpha = smoothstep(tol, tol + soft, dist);

                let mut r = px[0];
                let mut g = px[1];
                let mut b = px[2];
                if green_screen {
                    let avg_rb = 0.5 * (r + b);
                    if g > avg_rb {
                        g -= (g - avg_rb) * despill;
                    }
                } else {
                    let avg_rg = 0.5 * (r + g);
                    if b > avg_rg {
                        b -= (b - avg_rg) * despill;
                    }
                }
                r = r.clamp(0.0, 1.0);
                [r, g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), px[3] * alpha]
            });

            if choke.abs() >= 0.5 {
                *frame = morph_alpha_disk(frame, choke * 0.15);
            }
        }

        "color-key" => {
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let tol = (num(p, "tolerance", 0.22) as f32).clamp(0.01, 1.5);
            let soft = (num(p, "softness", 2.5) as f32 / 40.0).clamp(0.005, 0.5);
            map_pixels_par(frame, |px| {
                let d = ((px[0] - key[0]).powi(2)
                    + (px[1] - key[1]).powi(2)
                    + (px[2] - key[2]).powi(2))
                .sqrt();
                let a = smoothstep(tol, tol + soft, d);
                [px[0], px[1], px[2], px[3] * a]
            });
        }

        "linear-color-key" => {
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let key_hsl = rgb_to_hsl(key[0], key[1], key[2]);
            let tol = (num(p, "tolerance", 0.22) as f32).clamp(0.01, 1.0);
            let soft = (num(p, "softness", 4.0) as f32 / 40.0).clamp(0.01, 0.6);
            let keep = bool_param_val(p, "keep", false);
            map_pixels_par(frame, |px| {
                let hsl = rgb_to_hsl(px[0], px[1], px[2]);
                let dh = ((hsl[0] - key_hsl[0]).abs()).min(1.0 - (hsl[0] - key_hsl[0]).abs()) * 2.5;
                let ds = (hsl[1] - key_hsl[1]).abs() * 0.6;
                let dl = (hsl[2] - key_hsl[2]).abs() * 0.5;
                let d = (dh * dh + ds * ds + dl * dl).sqrt();
                let mut a = ((d - tol) / soft).clamp(0.0, 1.0);
                if keep {
                    a = 1.0 - a;
                }
                [px[0], px[1], px[2], px[3] * a]
            });
        }

        "color-difference-key" => {
            // Dual-matte AE Color Difference Key (Partial Matte A & Partial Matte B)
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let green_mode = key[1] >= key[2];
            let black_clip = (num(p, "tolerance", 0.12) as f32).clamp(0.0, 0.7);
            let white_clip =
                (1.0 - (num(p, "softness", 2.5) as f32 / 100.0)).clamp(black_clip + 0.05, 1.0);
            let despill = (num(p, "suppression", 45.0) as f32 / 100.0).clamp(0.0, 1.0);

            map_pixels_par(frame, |px| {
                let (r, g, b) = (px[0], px[1], px[2]);
                let (matte_a, matte_b) = if green_mode {
                    (
                        1.0 - (g - r.max(b)).max(0.0) * 2.5,
                        1.0 - (g - r.min(b)).max(0.0) * 1.4,
                    )
                } else {
                    (
                        1.0 - (b - r.max(g)).max(0.0) * 2.5,
                        1.0 - (b - r.min(g)).max(0.0) * 1.4,
                    )
                };
                let combined = (0.65 * matte_a + 0.35 * matte_b).clamp(0.0, 1.0);
                let alpha =
                    ((combined - black_clip) / (white_clip - black_clip).max(0.02)).clamp(0.0, 1.0);
                let mut out_g = g;
                let mut out_b = b;
                if green_mode {
                    let lim = r.max(b);
                    if out_g > lim {
                        out_g -= (out_g - lim) * despill;
                    }
                } else {
                    let lim = r.max(g);
                    if out_b > lim {
                        out_b -= (out_b - lim) * despill;
                    }
                }
                [
                    r,
                    out_g.clamp(0.0, 1.0),
                    out_b.clamp(0.0, 1.0),
                    px[3] * alpha,
                ]
            });
        }

        "color-range" => {
            // Multi-space (RGB / YUV / CIE Lab) bounding color range keyer
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let space = str_param(p, "color_space", "lab");
            let fuzz = (num(p, "tolerance", 0.25) as f32).clamp(0.02, 1.0);
            let soft = (num(p, "softness", 3.0) as f32 / 40.0).clamp(0.01, 0.5);
            let key_lab = rgb_to_lab(key[0], key[1], key[2]);
            let key_yuv = rgb_to_yuv(key[0], key[1], key[2]);

            map_pixels_par(frame, |px| {
                let d = match space {
                    "yuv" => {
                        let yuv = rgb_to_yuv(px[0], px[1], px[2]);
                        ((yuv[0] - key_yuv[0]).powi(2)
                            + 4.0 * (yuv[1] - key_yuv[1]).powi(2)
                            + 4.0 * (yuv[2] - key_yuv[2]).powi(2))
                        .sqrt()
                    }
                    "rgb" => ((px[0] - key[0]).powi(2)
                        + (px[1] - key[1]).powi(2)
                        + (px[2] - key[2]).powi(2))
                    .sqrt(),
                    _ => {
                        let lab = rgb_to_lab(px[0], px[1], px[2]);
                        (((lab[0] - key_lab[0]) / 100.0).powi(2)
                            + ((lab[1] - key_lab[1]) / 110.0).powi(2)
                            + ((lab[2] - key_lab[2]) / 110.0).powi(2))
                        .sqrt()
                    }
                };
                let alpha = smoothstep(fuzz, fuzz + soft, d);
                [px[0], px[1], px[2], px[3] * alpha]
            });
        }

        "luma-key" => {
            let tol = (num(p, "tolerance", 0.22) as f32).clamp(0.0, 1.0);
            let feather = (num(p, "softness", 2.5) as f32 / 50.0).clamp(0.005, 0.5);
            let key_brighter = str_param(p, "mode", "darker") == "brighter";
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let alpha = if key_brighter {
                    1.0 - smoothstep(tol - feather, tol + feather, l)
                } else {
                    smoothstep(tol - feather, tol + feather, l)
                };
                [px[0], px[1], px[2], px[3] * alpha]
            });
        }

        "extract" => {
            let black_pt =
                (num(p, "black_point", num(p, "tolerance", 0.15)) as f32).clamp(0.0, 0.9);
            let white_pt = (num(p, "white_point", 0.92) as f32).clamp(black_pt + 0.05, 1.0);
            let soft = (num(p, "softness", 4.0) as f32 / 60.0).clamp(0.01, 0.35);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let lo = smoothstep(black_pt - soft, black_pt + soft, l);
                let hi = 1.0 - smoothstep(white_pt - soft, white_pt + soft, l);
                [px[0], px[1], px[2], px[3] * (lo * hi)]
            });
        }

        "inner-outer-key" => {
            // Estimates FG mean from central core & BG mean from frame border, solves soft alpha affinity
            let mut fg = [0.0_f64; 3];
            let mut fg_n = 0.0_f64;
            let mut bg = [0.0_f64; 3];
            let mut bg_n = 0.0_f64;
            let x0 = w / 3;
            let x1 = (2 * w / 3).max(x0 + 1);
            let y0 = h / 3;
            let y1 = (2 * h / 3).max(y0 + 1);
            for y in 0..h {
                for x in 0..w {
                    let px = frame.get_pixel(x, y);
                    if x >= x0 && x < x1 && y >= y0 && y < y1 {
                        fg[0] += px[0] as f64 / 255.0;
                        fg[1] += px[1] as f64 / 255.0;
                        fg[2] += px[2] as f64 / 255.0;
                        fg_n += 1.0;
                    } else if x == 0 || y == 0 || x == w - 1 || y == h - 1 {
                        bg[0] += px[0] as f64 / 255.0;
                        bg[1] += px[1] as f64 / 255.0;
                        bg[2] += px[2] as f64 / 255.0;
                        bg_n += 1.0;
                    }
                }
            }
            let fgc = [
                (fg[0] / fg_n.max(1.0)) as f32,
                (fg[1] / fg_n.max(1.0)) as f32,
                (fg[2] / fg_n.max(1.0)) as f32,
            ];
            let bgc = [
                (bg[0] / bg_n.max(1.0)) as f32,
                (bg[1] / bg_n.max(1.0)) as f32,
                (bg[2] / bg_n.max(1.0)) as f32,
            ];
            let tol = (num(p, "tolerance", 0.25) as f32).clamp(0.02, 1.0);
            map_pixels_par(frame, |px| {
                let df = ((px[0] - fgc[0]).powi(2)
                    + (px[1] - fgc[1]).powi(2)
                    + (px[2] - fgc[2]).powi(2))
                .sqrt();
                let db = ((px[0] - bgc[0]).powi(2)
                    + (px[1] - bgc[1]).powi(2)
                    + (px[2] - bgc[2]).powi(2))
                .sqrt();
                let score = db / (df + db + 1e-4);
                let alpha = smoothstep(0.5 - tol * 0.5, 0.5 + tol * 0.5, score);
                [px[0], px[1], px[2], px[3] * alpha]
            });
        }

        "difference-matte" => {
            // Difference against clean-plate reference color or low-frequency background model
            let tol = (num(p, "tolerance", 0.15) as f32).clamp(0.01, 1.0);
            let soft = (num(p, "softness", 3.0) as f32 / 40.0).clamp(0.01, 0.5);
            let bg_model = gaussian_blur_separable(frame, 8.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let r = rgba_u8_to_f(bg_model.get_pixel(x, y));
                let diff =
                    ((c[0] - r[0]).powi(2) + (c[1] - r[1]).powi(2) + (c[2] - r[2]).powi(2)).sqrt();
                let a = smoothstep(tol, tol + soft, diff);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * a])
            });
        }

        "depth-matte" => {
            let depth_slice = (num(p, "tolerance", 0.45) as f32).clamp(0.0, 1.0);
            let feather = (num(p, "softness", 4.0) as f32 / 40.0).clamp(0.01, 0.5);
            let src = frame.clone();
            let hf = h as f32;
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let pseudo_z = 0.7 * luma_709(c[0], c[1], c[2]) + 0.3 * (1.0 - y as f32 / hf);
                let a = smoothstep(depth_slice - feather, depth_slice + feather, pseudo_z);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * a])
            });
        }

        "id-matte" => {
            let target = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let tol = (num(p, "tolerance", 0.25) as f32).clamp(0.02, 1.0);
            map_pixels_par(frame, |px| {
                // Quantize into 16-level object ID buckets
                let q = |v: f32| (v * 15.0).round() / 15.0;
                let d = ((q(px[0]) - q(target[0])).powi(2)
                    + (q(px[1]) - q(target[1])).powi(2)
                    + (q(px[2]) - q(target[2])).powi(2))
                .sqrt();
                let a = if d <= tol { 1.0 } else { 0.0 };
                [px[0], px[1], px[2], px[3] * a]
            });
        }

        "cryptomatte" => {
            // Deterministic hash-bucket ID matte extraction with smooth anti-aliased coverage
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let tol = (num(p, "tolerance", 0.3) as f32).clamp(0.02, 1.0);
            let target_bucket = ((key[0] * 7.0).round() as u32) << 8
                | ((key[1] * 7.0).round() as u32) << 4
                | ((key[2] * 7.0).round() as u32);
            let target_hash = hash_u32(target_bucket);
            map_pixels_par(frame, |px| {
                let b = ((px[0] * 7.0).round() as u32) << 8
                    | ((px[1] * 7.0).round() as u32) << 4
                    | ((px[2] * 7.0).round() as u32);
                let dist = ((px[0] - key[0]).powi(2)
                    + (px[1] - key[1]).powi(2)
                    + (px[2] - key[2]).powi(2))
                .sqrt();
                let exact = hash_u32(b) == target_hash;
                let cov = if exact {
                    1.0
                } else {
                    1.0 - smoothstep(tol * 0.5, tol, dist)
                };
                [px[0], px[1], px[2], px[3] * cov]
            });
        }

        "set-matte" => {
            let source = str_param(p, "source", "luma");
            let invert = bool_param_val(p, "invert", false);
            map_pixels_par(frame, |px| {
                let mut m = pick_channel(px, source).clamp(0.0, 1.0);
                if invert {
                    m = 1.0 - m;
                }
                [px[0], px[1], px[2], m]
            });
        }

        "simple-choker" => {
            let choke = num(p, "choke", 2.0) as f32;
            let amt = if choke.abs() < 0.25 { 2.0 } else { choke * 0.2 };
            *frame = morph_alpha_disk(frame, amt);
        }

        "matte-choker" => {
            // Two-stage geometric choke + Gaussian feather + gray-level softness tightening
            let choke = num(p, "choke", 3.0) as f32;
            let soft = (num(p, "softness", 2.5) as f32).clamp(0.5, 16.0);
            *frame = morph_alpha_disk(frame, if choke.abs() < 0.25 { 2.0 } else { choke * 0.2 });
            feather_alpha_only(frame, soft);
            map_pixels_par(frame, |px| {
                let tightened = smoothstep(0.15, 0.85, px[3]);
                [px[0], px[1], px[2], tightened]
            });
        }

        "refine-hard-matte" => {
            let choke = num(p, "choke", 1.5) as f32;
            let soft = (num(p, "softness", 1.5) as f32).clamp(0.5, 10.0);
            if choke.abs() >= 0.25 {
                *frame = morph_alpha_disk(frame, choke * 0.15);
            }
            feather_alpha_only(frame, soft);
            map_pixels_par(frame, |px| {
                // High-contrast crisp edge ramp
                let a = smoothstep(0.32, 0.68, px[3]);
                [px[0], px[1], px[2], a]
            });
        }

        "refine-soft-matte" => {
            let soft = (num(p, "softness", 4.0) as f32).clamp(1.0, 16.0);
            let blurred = gaussian_blur_separable(frame, (soft * 0.5).clamp(0.6, 10.0));
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(blurred.get_pixel(x, y));
                // Preserve interior alpha & smooth translucent edge band
                let edge_band = 4.0 * c[3] * (1.0 - c[3]);
                let na = lerp(c[3], b[3], edge_band.clamp(0.25, 1.0));
                rgba_f_to_u8([c[0], c[1], c[2], na])
            });
        }

        "key-cleaner" => {
            // Edge-guided alpha noise suppression + subtle color decontamination
            let rad = (num(p, "softness", 3.0) as f32 * 0.45).clamp(0.6, 8.0);
            let smoothed = gaussian_blur_separable(frame, rad);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let s = rgba_u8_to_f(smoothed.get_pixel(x, y));
                let a = lerp(c[3], s[3], 0.55);
                // Pull semi-transparent edge colors gently toward clean foreground interior
                let fringe = (1.0 - a) * a * 4.0;
                rgba_f_to_u8([
                    lerp(c[0], s[0], fringe * 0.45),
                    lerp(c[1], s[1], fringe * 0.45),
                    lerp(c[2], s[2], fringe * 0.45),
                    a,
                ])
            });
        }

        "spill-suppressor" => {
            // Luminance-preserving adaptive green/blue/custom screen spill suppressor
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let despill = (num(p, "suppression", 65.0) as f32 / 100.0).clamp(0.0, 1.0);
            let green_key = key[1] >= key[2];
            map_pixels_par(frame, |px| {
                let (mut r, mut g, mut b) = (px[0], px[1], px[2]);
                let l0 = luma_709(r, g, b);
                if green_key {
                    let limit = 0.5 * (r + b);
                    if g > limit {
                        let excess = (g - limit) * despill;
                        g -= excess;
                        // Compensate luminance smoothly across R & B
                        let dl = l0 - luma_709(r, g, b);
                        r = (r + dl * 0.65).clamp(0.0, 1.0);
                        b = (b + dl * 0.35).clamp(0.0, 1.0);
                    }
                } else {
                    let limit = 0.5 * (r + g);
                    if b > limit {
                        let excess = (b - limit) * despill;
                        b -= excess;
                        let dl = l0 - luma_709(r, g, b);
                        r = (r + dl * 0.45).clamp(0.0, 1.0);
                        g = (g + dl * 0.55).clamp(0.0, 1.0);
                    }
                }
                [r, g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), px[3]]
            });
        }

        "legacy-spill-suppressor" => {
            let key = parse_hex_rgb(str_param(p, "screen", "#23B856"));
            let despill = (num(p, "suppression", 65.0) as f32 / 100.0).clamp(0.0, 1.0);
            let green_key = key[1] >= key[2];
            map_pixels_par(frame, |px| {
                let (r, mut g, mut b) = (px[0], px[1], px[2]);
                if green_key {
                    let cap = r.max(b);
                    if g > cap {
                        g = lerp(g, cap, despill);
                    }
                } else {
                    let cap = r.max(g);
                    if b > cap {
                        b = lerp(b, cap, despill);
                    }
                }
                [r, g, b, px[3]]
            });
        }

        "remove-color-matting" => {
            // Exact un-premultiplication against background matte color
            let bg = parse_hex_rgb(str_param(p, "screen", "#000000"));
            map_pixels_par(frame, |px| {
                let a = px[3];
                if a <= 1e-3 {
                    [0.0, 0.0, 0.0, 0.0]
                } else {
                    let inv_a = 1.0 / a;
                    [
                        ((px[0] - (1.0 - a) * bg[0]) * inv_a).clamp(0.0, 1.0),
                        ((px[1] - (1.0 - a) * bg[1]) * inv_a).clamp(0.0, 1.0),
                        ((px[2] - (1.0 - a) * bg[2]) * inv_a).clamp(0.0, 1.0),
                        a,
                    ]
                }
            });
        }

        "unmult" => {
            // Knoll Unmult: alpha = max(R, G, B), un-premultiply RGB by alpha
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let max_c = px[0].max(px[1]).max(px[2]);
                let unm = if max_c <= 1e-4 {
                    [0.0, 0.0, 0.0, 0.0]
                } else {
                    [
                        (px[0] / max_c).clamp(0.0, 1.0),
                        (px[1] / max_c).clamp(0.0, 1.0),
                        (px[2] / max_c).clamp(0.0, 1.0),
                        px[3] * max_c,
                    ]
                };
                [
                    lerp(px[0], unm[0], amt),
                    lerp(px[1], unm[1], amt),
                    lerp(px[2], unm[2], amt),
                    lerp(px[3], unm[3], amt),
                ]
            });
        }

        // =====================================================================
        // Channel & Composite (13 nodes)
        // =====================================================================
        "arithmetic" => {
            let op = str_param(p, "operator", "add");
            let col = parse_hex_rgb(str_param(p, "color", "#38BDF8"));
            let blend = (num(p, "blend", 0.35) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let mut out = [0.0_f32; 3];
                for c in 0..3 {
                    let v = match op {
                        "subtract" => (px[c] - col[c]).max(0.0),
                        "multiply" => px[c] * col[c],
                        "max" => px[c].max(col[c]),
                        "min" => px[c].min(col[c]),
                        "difference" => (px[c] - col[c]).abs(),
                        _ => (px[c] + col[c]).min(1.0),
                    };
                    out[c] = lerp(px[c], v, blend).clamp(0.0, 1.0);
                }
                [out[0], out[1], out[2], px[3]]
            });
        }

        "compound-arithmetic" => {
            let op = str_param(p, "operator", "screen");
            let blend = (num(p, "blend", 0.5) as f32).clamp(0.0, 1.0);
            let blurred = gaussian_blur_separable(frame, 3.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let a = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(blurred.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(a[0], blend_channel(a[0], b[0], op), blend).clamp(0.0, 1.0),
                    lerp(a[1], blend_channel(a[1], b[1], op), blend).clamp(0.0, 1.0),
                    lerp(a[2], blend_channel(a[2], b[2], op), blend).clamp(0.0, 1.0),
                    a[3],
                ])
            });
        }

        "calculations" => {
            let op = str_param(p, "operator", "overlay");
            let blend = (num(p, "blend", 0.5) as f32).clamp(0.0, 1.0);
            let col = parse_hex_rgb(str_param(p, "color", "#38BDF8"));
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                [
                    lerp(px[0], blend_channel(px[0], l * col[0], op), blend).clamp(0.0, 1.0),
                    lerp(px[1], blend_channel(px[1], l * col[1], op), blend).clamp(0.0, 1.0),
                    lerp(px[2], blend_channel(px[2], l * col[2], op), blend).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "blend" => {
            let mode = str_param(p, "mode", "overlay");
            let col = parse_hex_rgb(str_param(p, "color", "#38BDF8"));
            let amt = (num(p, "blend", 0.4) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], blend_channel(px[0], col[0], mode), amt).clamp(0.0, 1.0),
                    lerp(px[1], blend_channel(px[1], col[1], mode), amt).clamp(0.0, 1.0),
                    lerp(px[2], blend_channel(px[2], col[2], mode), amt).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "channel-combiner" => {
            let mode = str_param(p, "mode", "rgb-to-hls");
            let blend = (num(p, "blend", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let mapped = match mode {
                    "rgb-to-yuv" => {
                        let yuv = rgb_to_yuv(px[0], px[1], px[2]);
                        [
                            yuv[0],
                            (yuv[1] + 0.5).clamp(0.0, 1.0),
                            (yuv[2] + 0.5).clamp(0.0, 1.0),
                        ]
                    }
                    "max-rgb" => {
                        let m = px[0].max(px[1]).max(px[2]);
                        [m, m, m]
                    }
                    _ => rgb_to_hsl(px[0], px[1], px[2]),
                };
                [
                    lerp(px[0], mapped[0], blend),
                    lerp(px[1], mapped[1], blend),
                    lerp(px[2], mapped[2], blend),
                    px[3],
                ]
            });
        }

        "channel-mixer" => {
            let rr = num(p, "r_r", 1.0) as f32;
            let rg = num(p, "r_g", 0.0) as f32;
            let rb = num(p, "r_b", 0.0) as f32;
            let gr = num(p, "g_r", 0.0) as f32;
            let gg = num(p, "g_g", 1.0) as f32;
            let gb = num(p, "g_b", 0.0) as f32;
            let br = num(p, "b_r", 0.0) as f32;
            let bg = num(p, "b_g", 0.0) as f32;
            let bb = num(p, "b_b", 1.0) as f32;
            let mono = bool_param_val(p, "monochrome", false);
            let tint = parse_hex_rgb(str_param(p, "color", "#FFFFFF"));
            let mix_amt = (num(p, "blend", 0.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let mut r = (px[0] * rr + px[1] * rg + px[2] * rb).clamp(0.0, 1.0);
                let mut g = (px[0] * gr + px[1] * gg + px[2] * gb).clamp(0.0, 1.0);
                let mut b = (px[0] * br + px[1] * bg + px[2] * bb).clamp(0.0, 1.0);
                if mono {
                    let l = luma_709(r, g, b);
                    r = l;
                    g = l;
                    b = l;
                } else if mix_amt > 1e-4 {
                    r = lerp(r, r * tint[0], mix_amt);
                    g = lerp(g, g * tint[1], mix_amt);
                    b = lerp(b, b * tint[2], mix_amt);
                }
                [r, g, b, px[3]]
            });
        }

        "set-channels" => {
            let sr = str_param(p, "r", "r");
            let sg = str_param(p, "g", "g");
            let sb = str_param(p, "b", "b");
            let sa = str_param(p, "a", "a");
            map_pixels_par(frame, |px| {
                [
                    pick_channel(px, sr),
                    pick_channel(px, sg),
                    pick_channel(px, sb),
                    pick_channel(px, sa),
                ]
            });
        }

        "shift-channels" => {
            let sr = str_param(p, "take_red", "g");
            let sg = str_param(p, "take_green", "b");
            let sb = str_param(p, "take_blue", "r");
            let sa = str_param(p, "take_alpha", "a");
            let amt = (num(p, "blend", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], pick_channel(px, sr), amt),
                    lerp(px[1], pick_channel(px, sg), amt),
                    lerp(px[2], pick_channel(px, sb), amt),
                    lerp(px[3], pick_channel(px, sa), amt),
                ]
            });
        }

        "solid-composite" => {
            let bg = parse_hex_rgb(str_param(p, "color", "#0F172A"));
            let opacity = (num(p, "blend", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let a = px[3];
                let out_r = px[0] * a + bg[0] * (1.0 - a);
                let out_g = px[1] * a + bg[1] * (1.0 - a);
                let out_b = px[2] * a + bg[2] * (1.0 - a);
                [
                    lerp(px[0], out_r, opacity).clamp(0.0, 1.0),
                    lerp(px[1], out_g, opacity).clamp(0.0, 1.0),
                    lerp(px[2], out_b, opacity).clamp(0.0, 1.0),
                    lerp(a, 1.0, opacity),
                ]
            });
        }

        "cc-composite" => {
            let mode = str_param(p, "mode", "screen");
            let opacity = (num(p, "opacity", num(p, "blend", 0.5)) as f32).clamp(0.0, 1.0);
            let rgb_only = bool_param_val(p, "rgb_only", true);
            let cur = frame.clone();
            let orig = orig_frame.unwrap_or(&cur);
            let same_dims = orig.width == cur.width && orig.height == cur.height;
            let wf = cur.width.max(1) as f32;
            let hf = cur.height.max(1) as f32;
            render_xy_par(frame, |x, y| {
                let cur_px = rgba_u8_to_f(cur.get_pixel(x, y));
                let orig_px = if same_dims {
                    rgba_u8_to_f(orig.get_pixel(x, y))
                } else {
                    orig.sample_bilinear_uv((x as f32 + 0.5) / wf, (y as f32 + 0.5) / hf)
                };
                let blend_ch = |o: f32, c: f32| match mode {
                    "normal" | "in-front" | "copy" => o,
                    _ => blend_channel(o, c, mode),
                };
                let out_r =
                    lerp(cur_px[0], blend_ch(orig_px[0], cur_px[0]), opacity).clamp(0.0, 1.0);
                let out_g =
                    lerp(cur_px[1], blend_ch(orig_px[1], cur_px[1]), opacity).clamp(0.0, 1.0);
                let out_b =
                    lerp(cur_px[2], blend_ch(orig_px[2], cur_px[2]), opacity).clamp(0.0, 1.0);
                let out_a = if rgb_only {
                    cur_px[3]
                } else {
                    lerp(cur_px[3], blend_ch(orig_px[3], cur_px[3]), opacity).clamp(0.0, 1.0)
                };
                rgba_f_to_u8([out_r, out_g, out_b, out_a])
            });
        }

        "leave-color" => {
            // Keeps target color saturated and smoothly desaturates all other colors to monochrome
            let target = parse_hex_rgb(str_param(p, "color", "#38BDF8"));
            let tol = (num(p, "blend", 0.35) as f32).clamp(0.02, 1.0);
            let soft = (num(p, "softness", 0.15) as f32).clamp(0.02, 0.5);
            let desat = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let d = ((px[0] - target[0]).powi(2)
                    + (px[1] - target[1]).powi(2)
                    + (px[2] - target[2]).powi(2))
                .sqrt();
                let keep = 1.0 - smoothstep(tol, tol + soft, d);
                let l = luma_709(px[0], px[1], px[2]);
                let sat = lerp(1.0 - desat, 1.0, keep);
                [
                    lerp(l, px[0], sat).clamp(0.0, 1.0),
                    lerp(l, px[1], sat).clamp(0.0, 1.0),
                    lerp(l, px[2], sat).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "change-color" => {
            let target = parse_hex_rgb(str_param(p, "color", "#38BDF8"));
            let target_hsl = rgb_to_hsl(target[0], target[1], target[2]);
            let tol = (num(p, "blend", 0.3) as f32).clamp(0.02, 1.0);
            let hue_shift = (num(p, "hue_shift", 90.0) as f32) / 360.0;
            let sat_shift = num(p, "sat_shift", 0.0) as f32;
            let light_shift = num(p, "light_shift", 0.0) as f32;
            map_pixels_par(frame, |px| {
                let hsl = rgb_to_hsl(px[0], px[1], px[2]);
                let dh = ((hsl[0] - target_hsl[0]).abs()).min(1.0 - (hsl[0] - target_hsl[0]).abs());
                let w_match = 1.0 - smoothstep(tol * 0.3, tol * 0.65, dh);
                let [r, g, b] = hsl_to_rgb(
                    (hsl[0] + hue_shift * w_match).rem_euclid(1.0),
                    (hsl[1] + sat_shift * w_match).clamp(0.0, 1.0),
                    (hsl[2] + light_shift * w_match).clamp(0.0, 1.0),
                );
                [r, g, b, px[3]]
            });
        }

        "change-to-color" => {
            let from_c =
                parse_hex_rgb(str_param(p, "from_color", str_param(p, "color", "#38BDF8")));
            let to_c = parse_hex_rgb(str_param(p, "to_color", "#F97316"));
            let from_hsl = rgb_to_hsl(from_c[0], from_c[1], from_c[2]);
            let to_hsl = rgb_to_hsl(to_c[0], to_c[1], to_c[2]);
            let tol = (num(p, "blend", 0.35) as f32).clamp(0.02, 1.0);
            map_pixels_par(frame, |px| {
                let hsl = rgb_to_hsl(px[0], px[1], px[2]);
                let dh = ((hsl[0] - from_hsl[0]).abs()).min(1.0 - (hsl[0] - from_hsl[0]).abs());
                let d = (dh * dh * 4.0 + (hsl[1] - from_hsl[1]).powi(2) * 0.3).sqrt();
                let w_match = 1.0 - smoothstep(tol * 0.4, tol, d);
                // Preserve original luminance shading while replacing hue & saturation
                let [r, g, b] = hsl_to_rgb(
                    lerp(hsl[0], to_hsl[0], w_match).rem_euclid(1.0),
                    lerp(hsl[1], to_hsl[1], w_match).clamp(0.0, 1.0),
                    hsl[2],
                );
                [r, g, b, px[3]]
            });
        }

        _ => return false,
    }
    true
}
