//! Single-Clip Procedural Wipes (14 nodes) & Two-Clip GPU Transitions (16 nodes),
//! parallelized across scanlines with `rayon`.

use crate::luts::{linear_to_srgb, srgb_to_linear};
use crate::metal_kernels::try_apply_metal_gpu_transition;
use crate::processor::{
    RgbaFrame, f_to_u8, hash2f, lerp, luma_709, num, num_opt, render_xy_par, rgba_f_to_u8,
    rgba_u8_to_f, smoothstep, str_param,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};
use viva_timeline::TransitionItem;

/// Returns true if `slug` is one of the 14 single-clip procedural wipes.
pub fn is_single_clip_wipe_slug(slug: &str) -> bool {
    matches!(
        slug,
        "linear-wipe"
            | "radial-wipe"
            | "venetian-blinds"
            | "block-dissolve"
            | "grid-wipe"
            | "iris-wipe"
            | "jaws"
            | "light-wipe"
            | "line-sweep"
            | "scale-wipe"
            | "radial-scale-wipe"
            | "image-wipe"
            | "gradient-wipe"
            | "twister"
    )
}

/// Returns true if `slug` is one of the 16 two-clip transitions.
pub fn is_transition_slug(slug: &str) -> bool {
    matches!(
        slug,
        "dissolve"
            | "linear-dissolve"
            | "push"
            | "wipe"
            | "card-wipe-transition"
            | "glass-wipe-transition"
            | "block-dissolve-transition"
            | "grid-wipe-transition"
            | "iris-wipe-transition"
            | "jaws-transition"
            | "light-wipe-transition"
            | "line-sweep-transition"
            | "radial-scale-wipe-transition"
            | "image-wipe-transition"
            | "twister-transition"
            | "warpomatic-transition"
    )
}

/// Executes any of the 14 single-clip alpha wipe effects. Returns `true` if handled.
pub(crate) fn apply_single_clip_wipe(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    progress: f64,
) -> bool {
    if !is_single_clip_wipe_slug(slug) {
        return false;
    }
    let w = frame.width.max(1);
    let h = frame.height.max(1);
    let wf = w as f32;
    let hf = h as f32;

    // Explicit completion (0..100%) takes priority; if omitted, animate subtly with clip progress.
    let completion = match num_opt(p, "completion") {
        Some(c) => (c / 100.0).clamp(0.0, 1.0) as f32,
        None => (progress as f32 * 0.5).clamp(0.0, 1.0),
    };
    let angle_rad = (num(p, "angle", 90.0) as f32).to_radians();
    let feather_px = (num(p, "feather", 8.0) as f32).clamp(0.0, 200.0);
    let feather = (feather_px / wf.min(hf).max(1.0)).max(0.004);
    let src = frame.clone();

    match slug {
        "linear-wipe" => {
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - 0.5;
                let v = y as f32 / hf - 0.5;
                let proj = (u * dx + v * dy) + 0.5;
                let edge = completion * (1.0 + 2.0 * feather) - feather;
                let keep = smoothstep(edge - feather, edge + feather, proj);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "radial-wipe" => {
            let start_ang = angle_rad;
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - 0.5;
                let v = y as f32 / hf - 0.5;
                let theta = (v.atan2(u) - start_ang).rem_euclid(TAU) / TAU;
                let edge = completion * (1.0 + 2.0 * feather) - feather;
                let keep = smoothstep(edge - feather, edge + feather, theta);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "venetian-blinds" => {
            let slats = (num(p, "width", 12.0) as f32).clamp(2.0, 64.0);
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let local = ((u * dx + v * dy) * slats).rem_euclid(1.0);
                let keep = smoothstep(completion - feather, completion + feather, local);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "block-dissolve" => {
            let block = (num(p, "block_size", 8.0) as f32).clamp(2.0, 64.0);
            render_xy_par(frame, |x, y| {
                let bx = (x as f32 / block).floor() as i32;
                let by = (y as f32 / block).floor() as i32;
                let hval = hash2f(bx, by, 7919);
                let keep = smoothstep(completion - feather * 0.5, completion + feather * 0.5, hval);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "grid-wipe" => {
            let cols = (num(p, "tiles", 8.0) as f32).clamp(2.0, 32.0);
            let rows = (cols * hf / wf).max(2.0).round();
            render_xy_par(frame, |x, y| {
                let gx = (x as f32 / wf) * cols;
                let gy = (y as f32 / hf) * rows;
                let cx = (gx.fract() - 0.5).abs() * 2.0;
                let cy = (gy.fract() - 0.5).abs() * 2.0;
                let d = cx.max(cy);
                let stagger = (gx.floor() + gy.floor()) / (cols + rows);
                let local_c = (completion * 1.4 - stagger * 0.4).clamp(0.0, 1.0);
                let keep = smoothstep(local_c - feather, local_c + feather, d);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "iris-wipe" => {
            let sides = (num(p, "points", 6.0) as f32).clamp(3.0, 16.0).round();
            render_xy_par(frame, |x, y| {
                let dx = (x as f32 / wf - 0.5) * 2.0;
                let dy = (y as f32 / hf - 0.5) * 2.0;
                let r = (dx * dx + dy * dy).sqrt();
                let theta = dy.atan2(dx) + angle_rad;
                let sector = TAU / sides;
                let poly_r = r * ((theta.rem_euclid(sector) - sector * 0.5).cos());
                let thresh = completion * 1.45;
                let keep = smoothstep(thresh - feather, thresh + feather, poly_r);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "jaws" => {
            let teeth = (num(p, "teeth", 10.0) as f32).clamp(2.0, 40.0);
            let tooth_h = (num(p, "height", 0.12) as f32).clamp(0.02, 0.35);
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let saw = ((u * teeth).fract() - 0.5).abs() * 2.0 - 0.5;
                let dist_center = (v - 0.5).abs() * 2.0 + saw * tooth_h;
                let keep = smoothstep(completion - feather, completion + feather, dist_center);
                let mut px = src.get_pixel(x, y);
                px[3] = ((px[3] as f32) * keep).round().clamp(0.0, 255.0) as u8;
                px
            });
        }

        "light-wipe" => {
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - 0.5;
                let v = y as f32 / hf - 0.5;
                let proj = (u * dx + v * dy) + 0.5;
                let edge = completion * (1.0 + 2.0 * feather) - feather;
                let keep = smoothstep(edge - feather, edge + feather, proj);
                let glow = (-((proj - edge) / (feather * 1.8).max(0.02)).powi(2)).exp();
                let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                for ch in &mut c[..3] {
                    *ch = (*ch + glow * 0.65 * (1.0 - completion * 0.4)).clamp(0.0, 1.0);
                }
                c[3] *= keep;
                rgba_f_to_u8(c)
            });
        }

        "line-sweep" => {
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf - 0.5;
                let v = y as f32 / hf - 0.5;
                let proj = (u * dx + v * dy) + 0.5;
                let band_w = (feather * 1.4).max(0.02);
                let keep = smoothstep(completion - band_w, completion + band_w, proj);
                let streak = (-((proj - completion) / band_w).powi(2)).exp();
                let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                for ch in &mut c[..3] {
                    *ch = (*ch + streak * 0.25).clamp(0.0, 1.0);
                }
                c[3] *= keep;
                rgba_f_to_u8(c)
            });
        }

        "scale-wipe" => {
            let stretch = (num(p, "stretch", 6.0) as f32).clamp(1.0, 24.0);
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let proj = (u - 0.5) * dx + (v - 0.5) * dy + 0.5;
                if proj < completion {
                    let delta = completion - proj;
                    let su = u + dx * delta * (1.0 - 1.0 / stretch);
                    let sv = v + dy * delta * (1.0 - 1.0 / stretch);
                    let mut c = src.sample_bilinear_uv(su, sv);
                    let fade = (1.0 - delta / (completion.max(0.05) + 0.15)).clamp(0.0, 1.0);
                    c[3] *= fade;
                    rgba_f_to_u8(c)
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "radial-scale-wipe" => {
            let stretch = (num(p, "stretch", 5.0) as f32).clamp(1.0, 20.0);
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = u - 0.5;
                let dv = v - 0.5;
                let r = (du * du + dv * dv).sqrt() * std::f32::consts::SQRT_2;
                if r < completion {
                    let dir_len = (du * du + dv * dv).sqrt().max(1e-5);
                    let pull = (completion - r) * (1.0 - 1.0 / stretch) * 0.5;
                    let su = u + (du / dir_len) * pull;
                    let sv = v + (dv / dir_len) * pull;
                    let mut c = src.sample_bilinear_uv(su, sv);
                    let fade = smoothstep(0.0, completion.max(0.05), r);
                    c[3] *= fade;
                    rgba_f_to_u8(c)
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "image-wipe" => {
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = luma_709(c[0], c[1], c[2]);
                let keep = smoothstep(completion - feather, completion + feather, l);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * keep])
            });
        }

        "gradient-wipe" => {
            let dx = angle_rad.cos();
            let dy = angle_rad.sin();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = luma_709(c[0], c[1], c[2]);
                let grad = (((u - 0.5) * dx + (v - 0.5) * dy) + 0.5).clamp(0.0, 1.0);
                let map_v = 0.6 * grad + 0.4 * l;
                let keep = smoothstep(completion - feather, completion + feather, map_v);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * keep])
            });
        }

        "twister" => {
            let twists = completion * 4.5 * PI;
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                let twist_ang = twists * (1.0 - r * 1.1).max(0.0);
                let ca = twist_ang.cos();
                let sa = twist_ang.sin();
                let su = 0.5 + du * ca - dv * sa;
                let sv = 0.5 + du * sa + dv * ca;
                let mut c = src.sample_bilinear_uv(su, sv);
                let keep = smoothstep(
                    completion * 0.9 - feather,
                    completion * 0.9 + feather,
                    r * std::f32::consts::SQRT_2,
                );
                c[3] *= keep;
                rgba_f_to_u8(c)
            });
        }

        _ => return false,
    }
    true
}

fn eval_easing(raw: f64, easing: &str) -> f32 {
    let x = raw.clamp(0.0, 1.0);
    let y = match easing {
        "linear" => x,
        "ease-in" => x * x * x,
        "ease-out" => {
            let inv = 1.0 - x;
            1.0 - inv * inv * inv
        }
        _ => x * x * (3.0 - 2.0 * x), // smoothstep default
    };
    y as f32
}

#[inline]
fn directional_axis(nx: f32, ny: f32, dir: &str) -> f32 {
    match dir {
        "right" => 1.0 - nx,
        "up" => ny,
        "down" => 1.0 - ny,
        _ => nx,
    }
}

#[inline]
fn mix_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [u8; 4] {
    rgba_f_to_u8([
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ])
}

/// Blends outgoing frame `a` and incoming frame `b` using any of Viva's 16 two-clip transition types.
pub fn apply_transition(
    a: &RgbaFrame,
    b: &RgbaFrame,
    tr: &TransitionItem,
    raw_progress: f64,
) -> RgbaFrame {
    // Exact boundary identity guarantees zero ghosting or quantization drift at transition endpoints.
    if raw_progress <= 0.0 {
        return a.clone();
    }
    if raw_progress >= 1.0 {
        return b.clone();
    }

    let t = eval_easing(raw_progress, str_param(&tr.params, "easing", "smooth"));
    if t <= 0.0 {
        return a.clone();
    }
    if t >= 1.0 {
        return b.clone();
    }
    let dir = str_param(&tr.params, "direction", "left");
    let soft = (num(&tr.params, "softness", 10.0) as f32 / 100.0).clamp(0.005, 0.5);
    let disp = (num(&tr.params, "displacement", 25.0) as f32 / 100.0).clamp(0.0, 2.0);

    let slug = tr
        .transition_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(&tr.transition_type);

    if let Some(gpu_out) = try_apply_metal_gpu_transition(a, b, slug, &tr.params, t as f64) {
        return gpu_out;
    }

    let w = a.width.min(b.width).max(1);
    let h = a.height.min(b.height).max(1);
    let wf = w as f32;
    let hf = h as f32;
    let mut out = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);

    match slug {
        // 1. Standard sRGB Cross-Dissolve
        "dissolve" => {
            render_xy_par(&mut out, |x, y| {
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                mix_rgba(pa, pb, t)
            });
        }

        // 2. Scene-Linear Optical Cross-Dissolve
        "linear-dissolve" => {
            render_xy_par(&mut out, |x, y| {
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                let r = linear_to_srgb(lerp(srgb_to_linear(pa[0]), srgb_to_linear(pb[0]), t));
                let g = linear_to_srgb(lerp(srgb_to_linear(pa[1]), srgb_to_linear(pb[1]), t));
                let bl = linear_to_srgb(lerp(srgb_to_linear(pa[2]), srgb_to_linear(pb[2]), t));
                let al = lerp(pa[3], pb[3], t);
                rgba_f_to_u8([r, g, bl, al])
            });
        }

        // 3. Directional Push Slide (left / right / up / down)
        "push" => {
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let px = match dir {
                    "right" => {
                        let su = u - t;
                        if su >= 0.0 {
                            a.sample_bilinear_uv(su, v)
                        } else {
                            b.sample_bilinear_uv(su + 1.0, v)
                        }
                    }
                    "up" => {
                        let sv = v + t;
                        if sv < 1.0 {
                            a.sample_bilinear_uv(u, sv)
                        } else {
                            b.sample_bilinear_uv(u, sv - 1.0)
                        }
                    }
                    "down" => {
                        let sv = v - t;
                        if sv >= 0.0 {
                            a.sample_bilinear_uv(u, sv)
                        } else {
                            b.sample_bilinear_uv(u, sv + 1.0)
                        }
                    }
                    _ => {
                        let su = u + t;
                        if su < 1.0 {
                            a.sample_bilinear_uv(su, v)
                        } else {
                            b.sample_bilinear_uv(su - 1.0, v)
                        }
                    }
                };
                rgba_f_to_u8(px)
            });
        }

        // 4. Soft Directional Wipe
        "wipe" => {
            render_xy_par(&mut out, |x, y| {
                let nx = x as f32 / wf;
                let ny = y as f32 / hf;
                let axis = directional_axis(nx, ny, dir);
                let m = ((t * (1.0 + soft) - axis) / soft).clamp(0.0, 1.0);
                mix_rgba(
                    rgba_u8_to_f(a.get_pixel(x, y)),
                    rgba_u8_to_f(b.get_pixel(x, y)),
                    m,
                )
            });
        }

        // 5. 3D Perspective Card Flip Transition (tiled staggered 180-degree rotating cards)
        "card-wipe-transition" => {
            let cols = (num(&tr.params, "columns", 6.0) as f32)
                .clamp(2.0, 16.0)
                .round();
            let rows = (num(&tr.params, "rows", 4.0) as f32)
                .clamp(2.0, 12.0)
                .round();
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let gx = (u * cols).floor().min(cols - 1.0);
                let gy = (v * rows).floor().min(rows - 1.0);
                let cell_u = (u * cols - gx) - 0.5; // [-0.5, 0.5]
                let cell_v = (v * rows - gy) - 0.5;

                // Stagger wave across grid according to direction
                let order = directional_axis(gx / cols, gy / rows, dir);
                let local_t = (t * 1.65 - order * 0.65).clamp(0.0, 1.0);
                let angle = local_t * PI;
                let cos_a = angle.cos();
                let sin_a = angle.sin();
                let abs_cos = cos_a.abs();

                if abs_cos < 0.04 {
                    // Thin card edge highlight
                    return [35, 40, 52, 255];
                }
                // Inverse perspective projection of card rotated around its vertical center axis
                let z_persp = 1.0 + 0.35 * sin_a * cell_u;
                let src_local_u = (cell_u * z_persp) / abs_cos;
                let src_local_v = cell_v * z_persp;
                if src_local_u.abs() > 0.5 || src_local_v.abs() > 0.5 {
                    return [12, 14, 20, 255];
                }

                let (src_frame, mapped_u) = if angle <= PI * 0.5 {
                    (a, (gx + 0.5 + src_local_u) / cols)
                } else {
                    (b, (gx + 0.5 - src_local_u) / cols)
                };
                let mapped_v = (gy + 0.5 + src_local_v) / rows;
                let mut c = src_frame.sample_bilinear_uv(mapped_u, mapped_v);
                // Lambertian card shading as it tilts away from light
                let shade = 0.55 + 0.45 * abs_cos;
                for ch in &mut c[..3] {
                    *ch = (*ch * shade).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        // 6. Refractive Glass Wipe Transition (fluted optical glass displacement + specular rim)
        "glass-wipe-transition" => {
            let rim_fade = (t * PI).sin();
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let axis = directional_axis(u, v, dir);
                let dist = axis - t;
                let band_w = (soft * 1.6 + 0.08).clamp(0.06, 0.35);
                let env = (-(dist / band_w).powi(2)).exp() * rim_fade;
                let flutes = (v * 34.0 + u * 18.0 + t * 8.0).sin();
                let refr = env * disp * 0.14 * flutes;
                let ca = a.sample_bilinear_uv(u + refr, v + refr * 0.55);
                let cb = b.sample_bilinear_uv(u - refr, v - refr * 0.55);
                let m = ((t * (1.0 + soft) - axis) / soft).clamp(0.0, 1.0);
                let spec = env * (flutes * 0.5 + 0.5).powi(3) * 0.35;
                rgba_f_to_u8([
                    (lerp(ca[0], cb[0], m) + spec).clamp(0.0, 1.0),
                    (lerp(ca[1], cb[1], m) + spec).clamp(0.0, 1.0),
                    (lerp(ca[2], cb[2], m) + spec * 1.15).clamp(0.0, 1.0),
                    lerp(ca[3], cb[3], m),
                ])
            });
        }

        // 7. Block Dissolve Transition
        "block-dissolve-transition" => {
            let block = (num(&tr.params, "block_size", 10.0) as f32).clamp(2.0, 64.0);
            let half_s = soft * 0.35;
            let sweep = t * (1.0 + 2.0 * half_s + 0.01) - half_s - 0.005;
            render_xy_par(&mut out, |x, y| {
                let bx = (x as f32 / block).floor() as i32;
                let by = (y as f32 / block).floor() as i32;
                let hval = hash2f(bx, by, 4127);
                let m = smoothstep(hval - half_s, hval + half_s, sweep);
                mix_rgba(
                    rgba_u8_to_f(a.get_pixel(x, y)),
                    rgba_u8_to_f(b.get_pixel(x, y)),
                    m,
                )
            });
        }

        // 8. Grid Wipe Transition
        "grid-wipe-transition" => {
            let cols = (num(&tr.params, "tiles", 8.0) as f32).clamp(2.0, 24.0);
            let rows = (cols * hf / wf).max(2.0).round();
            let half_s = soft * 0.5;
            let stagger = 0.45_f32;
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let gx = u * cols;
                let gy = v * rows;
                let d = ((gx.fract() - 0.5).abs() * 2.0).max((gy.fract() - 0.5).abs() * 2.0);
                let norm_gx = gx.floor() / (cols - 1.0).max(1.0);
                let norm_gy = gy.floor() / (rows - 1.0).max(1.0);
                let order = directional_axis(norm_gx, norm_gy, dir).clamp(0.0, 1.0);
                let lt = (t * (1.0 + stagger) - order * stagger).clamp(0.0, 1.0);
                let thresh = lt * (1.0 + 2.0 * half_s + 0.02) - half_s - 0.01;
                let m = 1.0 - smoothstep(thresh - half_s, thresh + half_s, d);
                mix_rgba(
                    rgba_u8_to_f(a.get_pixel(x, y)),
                    rgba_u8_to_f(b.get_pixel(x, y)),
                    m,
                )
            });
        }

        // 9. Iris Wipe Transition
        "iris-wipe-transition" => {
            render_xy_par(&mut out, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let dist = (du * du + dv * dv).sqrt() * std::f32::consts::SQRT_2;
                let m = ((t * (1.0 + soft) - dist) / soft).clamp(0.0, 1.0);
                mix_rgba(
                    rgba_u8_to_f(a.get_pixel(x, y)),
                    rgba_u8_to_f(b.get_pixel(x, y)),
                    m,
                )
            });
        }

        // 10. Jaws Transition (Interlocking sawtooth jaws opening from center)
        "jaws-transition" => {
            let teeth = 10.0_f32;
            let tooth_h = 0.10_f32;
            let half_s = soft * 0.5;
            let thresh = t * (1.0 + 2.0 * half_s + 0.01) - half_s - 0.005;
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let saw = ((u * teeth).fract() - 0.5).abs() * 2.0 - 0.5;
                // Normalize sawtooth jaw distance strictly into [0.0, 1.0] so progress=1.0
                // (and near 0.999) leaves zero ghost pixels of clip A at the frame edges.
                let dist = (((v - 0.5).abs() * 2.0 + saw * tooth_h + 0.5 * tooth_h)
                    / (1.0 + tooth_h))
                    .clamp(0.0, 1.0);
                let m = 1.0 - smoothstep(thresh - half_s, thresh + half_s, dist);
                mix_rgba(
                    rgba_u8_to_f(a.get_pixel(x, y)),
                    rgba_u8_to_f(b.get_pixel(x, y)),
                    m,
                )
            });
        }

        // 11. Light Wipe Transition (Luminous bloom frontier)
        "light-wipe-transition" => {
            render_xy_par(&mut out, |x, y| {
                let nx = x as f32 / wf;
                let ny = y as f32 / hf;
                let axis = directional_axis(nx, ny, dir);
                let edge = t * (1.0 + 2.0 * soft) - soft;
                let m = smoothstep(edge + soft, edge - soft, axis);
                let flash = (-((axis - edge) / (soft * 1.6).max(0.03)).powi(2)).exp()
                    * (4.0 * t * (1.0 - t));
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                rgba_f_to_u8([
                    (lerp(pa[0], pb[0], m) + flash * 0.85).clamp(0.0, 1.0),
                    (lerp(pa[1], pb[1], m) + flash * 0.78).clamp(0.0, 1.0),
                    (lerp(pa[2], pb[2], m) + flash * 0.65).clamp(0.0, 1.0),
                    lerp(pa[3], pb[3], m),
                ])
            });
        }

        // 12. Line Sweep Transition (Diagonal luminous scanline curtain)
        "line-sweep-transition" => {
            let line_fade = (t * PI).sin();
            render_xy_par(&mut out, |x, y| {
                let nx = x as f32 / wf;
                let ny = y as f32 / hf;
                let diag = directional_axis(nx, ny, dir) * 0.8 + ny * 0.2;
                let m = ((t * (1.0 + soft) - diag) / soft).clamp(0.0, 1.0);
                let edge_line =
                    (-((diag - t) / (soft * 0.7).max(0.015)).powi(2)).exp() * 0.35 * line_fade;
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                rgba_f_to_u8([
                    (lerp(pa[0], pb[0], m) + edge_line).clamp(0.0, 1.0),
                    (lerp(pa[1], pb[1], m) + edge_line).clamp(0.0, 1.0),
                    (lerp(pa[2], pb[2], m) + edge_line).clamp(0.0, 1.0),
                    lerp(pa[3], pb[3], m),
                ])
            });
        }

        // 13. Radial Scale Wipe Transition (Expanding center reveal with radial smear)
        "radial-scale-wipe-transition" => {
            render_xy_par(&mut out, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let du = u - 0.5;
                let dv = v - 0.5;
                let r = (du * du + dv * dv).sqrt() * std::f32::consts::SQRT_2;
                let scale_a = 1.0 + t * (0.4 + disp);
                let pa = a.sample_bilinear_uv(0.5 + du / scale_a, 0.5 + dv / scale_a);
                let scale_b = (0.5 + 0.5 * t).max(0.1);
                let pb = b.sample_bilinear_uv(0.5 + du / scale_b, 0.5 + dv / scale_b);
                let m = ((t * (1.0 + soft) - r) / soft).clamp(0.0, 1.0);
                mix_rgba(pa, pb, m)
            });
        }

        // 14. Image Wipe Transition (Luminance-map thresholded transition)
        "image-wipe-transition" => {
            render_xy_par(&mut out, |x, y| {
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                let map_l = luma_709(pa[0], pa[1], pa[2]);
                let m = smoothstep(map_l - soft, map_l + soft, t * (1.0 + 2.0 * soft) - soft);
                mix_rgba(pa, pb, m)
            });
        }

        // 15. Twister Transition (Spiraling vortex rotation between A and B)
        "twister-transition" => {
            let envelope = 4.0 * t * (1.0 - t);
            let spin = envelope * (2.5 + disp * 4.0) * PI;
            render_xy_par(&mut out, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r = (du * du + dv * dv).sqrt();
                let ang_a = spin * (1.0 - r * 0.9).max(0.0);
                let ang_b = -spin * (1.0 - r * 0.9).max(0.0);
                let pa = a.sample_bilinear_uv(
                    0.5 + du * ang_a.cos() - dv * ang_a.sin(),
                    0.5 + du * ang_a.sin() + dv * ang_a.cos(),
                );
                let pb = b.sample_bilinear_uv(
                    0.5 + du * ang_b.cos() - dv * ang_b.sin(),
                    0.5 + du * ang_b.sin() + dv * ang_b.cos(),
                );
                mix_rgba(pa, pb, t)
            });
        }

        // 16. Warpomatic Transition (Elastic fluid bulge-swirl zoom warp into B)
        "warpomatic-transition" => {
            let env = (t * PI).sin();
            render_xy_par(&mut out, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let r2 = du * du + dv * dv;
                let k = (0.65 + disp * 1.6) * env;
                let swirl = env * 1.8 * (1.0 - r2.sqrt()).max(0.0);
                let cs = swirl.cos();
                let sn = swirl.sin();
                let rdu = du * cs - dv * sn;
                let rdv = du * sn + dv * cs;
                let bulge_a = 1.0 / (1.0 + k * (1.0 + 2.0 * r2));
                let bulge_b = 1.0 + k * (1.0 - r2).max(0.0);
                let pa = a.sample_bilinear_uv(0.5 + rdu * bulge_a, 0.5 + rdv * bulge_a);
                let pb = b.sample_bilinear_uv(0.5 + rdu * bulge_b, 0.5 + rdv * bulge_b);
                mix_rgba(pa, pb, t)
            });
        }

        // Fallback only for unknown custom third-party transition types (never hit by any of the 16 built-ins)
        _ => {
            render_xy_par(&mut out, |x, y| {
                let pa = rgba_u8_to_f(a.get_pixel(x, y));
                let pb = rgba_u8_to_f(b.get_pixel(x, y));
                let r = f_to_u8(lerp(pa[0], pb[0], t));
                let g = f_to_u8(lerp(pa[1], pb[1], t));
                let bl = f_to_u8(lerp(pa[2], pb[2], t));
                let al = f_to_u8(lerp(pa[3], pb[3], t));
                [r, g, bl, al]
            });
        }
    }

    out
}
