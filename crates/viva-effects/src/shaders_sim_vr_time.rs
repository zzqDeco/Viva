//! Simulation & Particles (18 nodes), Time, Motion & Tracking (16 nodes),
//! and Immersive VR 360 Equirectangular Shaders (12 nodes) = 46 nodes.
//!
//! All particle/physics simulations are 100% time-seeded and deterministic, and all VR 360
//! shaders perform seam-wrapping spherical projection with exact 3D Euler rotation.

use crate::processor::{
    RgbaFrame, fbm_2d, fbm_3d, hash2f, hsl_to_rgb, lerp, luma_709, mat3_mul, num, perlin_2d,
    render_xy_par, rgba_f_to_u8, rgba_u8_to_f, smoothstep, str_param, voronoi_2d,
};
use crate::shaders_spatial::gaussian_blur_separable;
use serde_json::Value;
use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Builds exact 3x3 inverse Euler rotation matrix `(R_y(yaw) * R_x(pitch) * R_z(roll))^T`.
pub(crate) fn euler_inv_rotation_matrix(
    yaw_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
) -> [[f32; 3]; 3] {
    let (cy, sy) = (yaw_deg.to_radians().cos(), yaw_deg.to_radians().sin());
    let (cp, sp) = (pitch_deg.to_radians().cos(), pitch_deg.to_radians().sin());
    let (cr, sr) = (roll_deg.to_radians().cos(), roll_deg.to_radians().sin());

    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    let rz = [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]];

    let mat_mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let mut out = [[0.0_f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            }
        }
        out
    };
    let fwd = mat_mul(mat_mul(ry, rx), rz);
    // Transpose for orthogonal inverse
    [
        [fwd[0][0], fwd[1][0], fwd[2][0]],
        [fwd[0][1], fwd[1][1], fwd[2][1]],
        [fwd[0][2], fwd[1][2], fwd[2][2]],
    ]
}

#[inline]
fn equirect_uv_to_dir(u: f32, v: f32) -> [f32; 3] {
    let lon = (u - 0.5) * TAU;
    let lat = (0.5 - v) * PI;
    let clat = lat.cos();
    [clat * lon.sin(), lat.sin(), clat * lon.cos()]
}

#[inline]
fn dir_to_equirect_uv(d: [f32; 3]) -> (f32, f32) {
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
    let nx = d[0] / len;
    let ny = (d[1] / len).clamp(-1.0, 1.0);
    let nz = d[2] / len;
    let lon = nx.atan2(nz);
    let lat = ny.asin();
    (
        (lon / TAU + 0.5).rem_euclid(1.0),
        (0.5 - lat / PI).clamp(0.0, 1.0),
    )
}

/// Evaluates wave interference heightfield at `(u, v, t)` for `wave-world` and `caustics`.
#[inline]
fn wave_heightfield(u: f32, v: f32, tf: f32, freq: f32) -> f32 {
    let sources = [(0.28_f32, 0.35_f32), (0.72, 0.42), (0.48, 0.74)];
    let mut sum = 0.0_f32;
    for (i, &(sx, sy)) in sources.iter().enumerate() {
        let r = ((u - sx).powi(2) + (v - sy).powi(2)).sqrt();
        let phase = r * freq - tf * (4.0 + i as f32 * 0.7);
        sum += phase.sin() * (-r * 2.1).exp();
    }
    sum / sources.len() as f32
}

/// Dispatches all 18 Simulation/Particle + 16 Time/Tracking + 12 VR 360 effects. Returns `true` if handled.
pub(crate) fn apply_sim_vr_time_effect(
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
    let wi = w as i32;
    let hi = h as i32;

    match slug {
        // =====================================================================
        // Simulation & Particles (18 nodes, strictly deterministic & time-seeded)
        // =====================================================================
        "particle-world" | "particle-systems" | "particle-playground" => {
            let count = (num(p, "birth_rate", 40.0) as usize).clamp(8, 120);
            let vel = (num(p, "velocity", 1.2) as f32).clamp(0.1, 8.0) * 0.25;
            let grav = (num(p, "gravity", 0.98) as f32) * 0.18;
            let seed = num(p, "seed", 42.0) as u32;
            let tf = (t as f32).max(0.0) + 0.65;
            let is_world_3d = slug == "particle-world";
            let is_playground = slug == "particle-playground";

            // Deterministic ballistic particle descriptors: (px, py, radius, [r,g,b], alpha)
            let mut particles = Vec::with_capacity(count);
            for i in 0..count {
                let id = i as i32;
                let life_len = 0.8 + hash2f(id, 1, seed) * 1.6;
                let birth_offset = hash2f(id, 2, seed) * 2.0;
                let age = (tf + birth_offset).rem_euclid(life_len);
                let norm_age = age / life_len;

                let ang = hash2f(id, 3, seed) * TAU;
                let spd = (0.35 + hash2f(id, 4, seed) * 0.9) * vel;
                let vx = if is_playground {
                    (hash2f(id, 5, seed) - 0.5) * vel * 1.4
                } else {
                    ang.cos() * spd
                };
                let vy = if is_playground {
                    -spd * 1.2
                } else {
                    ang.sin() * spd - 0.18 * vel
                };
                let vz = if is_world_3d {
                    (hash2f(id, 6, seed) - 0.5) * vel * 1.6
                } else {
                    0.0
                };
                let z = (1.2 + vz * age).max(0.25);
                let origin_x = if is_playground {
                    0.5
                } else {
                    0.5 + (hash2f(id, 7, seed) - 0.5) * 0.08
                };
                let origin_y = if is_playground { 0.82 } else { 0.45 };
                let px = origin_x + (vx * age) / z;
                let py = origin_y + (vy * age + 0.5 * grav * age * age) / z;
                let rad = ((0.012 + hash2f(id, 8, seed) * 0.022) / z) * (1.0 - norm_age * 0.5);
                let hue = match slug {
                    "particle-world" => lerp(0.06, 0.15, norm_age),
                    "particle-systems" => lerp(0.55, 0.82, norm_age),
                    _ => hash2f(id, 9, seed),
                };
                let col = hsl_to_rgb(hue, 0.9, 0.62);
                let alpha = (norm_age * PI).sin().clamp(0.0, 1.0);
                particles.push((px, py, rad, col, alpha));
            }

            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                for &(px, py, rad, col, alpha) in &particles {
                    let dx = u - px;
                    let dy = (v - py) * (hf / wf);
                    let d2 = dx * dx + dy * dy;
                    if d2 < rad * rad * 4.0 {
                        let glow = (-d2 / (rad * rad).max(1e-5)).exp() * alpha;
                        c[0] = (c[0] + col[0] * glow).clamp(0.0, 1.0);
                        c[1] = (c[1] + col[1] * glow).clamp(0.0, 1.0);
                        c[2] = (c[2] + col[2] * glow).clamp(0.0, 1.0);
                    }
                }
                rgba_f_to_u8(c)
            });
        }

        "shatter" | "pixel-polly" => {
            // Voronoi/grid 3D flying shard fracture simulation
            let force =
                (num(p, "velocity", 1.2) as f32 * (0.25 + progress as f32)).clamp(0.05, 3.0);
            let grav = (num(p, "gravity", 0.98) as f32) * 0.25;
            let seed = num(p, "seed", 42.0) as u32;
            let cells = if slug == "pixel-polly" {
                10.0_f32
            } else {
                6.0_f32
            };
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let (f1, f2, chash) = voronoi_2d(u * cells, v * cells, seed);
                let edge_gap = f2 - f1;
                if edge_gap < (0.04 * force).min(0.22) {
                    // Crack gap between fractured shards
                    return [8, 10, 14, 0];
                }
                // Shard outward radial displacement + gravity + spin
                let rx = (chash - 0.5) * 2.0;
                let ry = (hash2f((chash * 997.0) as i32, 13, seed) - 0.5) * 2.0;
                let su = u - rx * 0.08 * force;
                let sv = v - (ry * 0.08 * force + grav * 0.06 * force * force);
                let mut c = src.sample_bilinear_uv_zero(su, sv);
                let bevel = 0.78 + 0.22 * (chash * PI).sin();
                for ch in &mut c[..3] {
                    *ch = (*ch * bevel).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "ball-action" => {
            // Decomposes frame into a 3D shaded grid of spheres colored by source cells
            let grid = (num(p, "birth_rate", 40.0) as f32 * 0.35)
                .clamp(6.0, 36.0)
                .round();
            let scatter =
                (num(p, "velocity", 1.2) as f32 * 0.06 * (progress as f32 + 0.2)).clamp(0.0, 0.35);
            let seed = num(p, "seed", 42.0) as u32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let gx = (u * grid).floor();
                let gy = (v * grid).floor();
                let ox = (hash2f(gx as i32, gy as i32, seed) - 0.5) * scatter;
                let oy = (hash2f(gx as i32, gy as i32, seed ^ 19) - 0.5) * scatter;
                let lu = ((u * grid - gx) - 0.5 + ox) * 2.0;
                let lv = ((v * grid - gy) - 0.5 + oy) * 2.0;
                let r2 = lu * lu + lv * lv;
                if r2 > 0.78 {
                    return [0, 0, 0, 0];
                }
                let nz = (1.0 - r2 / 0.78).sqrt();
                let diff = (lu * -0.45 + lv * -0.45 + nz * 0.77).max(0.15);
                let spec = diff.powi(16) * 0.5;
                let cell_c = src.sample_bilinear_uv((gx + 0.5) / grid, (gy + 0.5) / grid);
                rgba_f_to_u8([
                    (cell_c[0] * diff + spec).clamp(0.0, 1.0),
                    (cell_c[1] * diff + spec).clamp(0.0, 1.0),
                    (cell_c[2] * diff + spec).clamp(0.0, 1.0),
                    cell_c[3],
                ])
            });
        }

        "card-dance" => {
            // Grid of 3D tilting cards animated by luminance + sinusoidal wave
            let cols = 8.0_f32;
            let rows = 5.0_f32;
            let tf = t as f32;
            let vel = (num(p, "velocity", 1.2) as f32).clamp(0.1, 5.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let gx = (u * cols).floor();
                let gy = (v * rows).floor();
                let cell_c = src.sample_bilinear_uv((gx + 0.5) / cols, (gy + 0.5) / rows);
                let l = luma_709(cell_c[0], cell_c[1], cell_c[2]);
                let ang = (l * 1.4 + tf * vel + gx * 0.35 + gy * 0.25).sin() * 0.95;
                let cos_a = ang.cos().abs().max(0.18);
                let lu = (u * cols - gx) - 0.5;
                let lv = (v * rows - gy) - 0.5;
                let su_l = lu / cos_a;
                if su_l.abs() > 0.48 || lv.abs() > 0.48 {
                    return [8, 10, 16, 0];
                }
                let mut c =
                    src.sample_bilinear_uv((gx + 0.5 + su_l) / cols, (gy + 0.5 + lv) / rows);
                let shade = 0.55 + 0.45 * cos_a;
                for ch in &mut c[..3] {
                    *ch *= shade;
                }
                rgba_f_to_u8(c)
            });
        }

        "wave-world" => {
            // 2D multi-source circular wave interference heightfield
            let freq = (num(p, "birth_rate", 40.0) as f32).clamp(10.0, 120.0);
            let tf = t as f32 * (num(p, "velocity", 1.2) as f32).clamp(0.1, 5.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let hval = (0.5 + 0.5 * wave_heightfield(u, v, tf, freq)).clamp(0.0, 1.0);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], hval, 0.85),
                    lerp(bg[1], hval, 0.85),
                    lerp(bg[2], hval, 0.85),
                    bg[3],
                ])
            });
        }

        "caustics" => {
            // Snell's law refractive light-focusing caustic web with RGB chromatic dispersion
            let freq = (num(p, "birth_rate", 36.0) as f32).clamp(10.0, 100.0);
            let tf = t as f32 * (num(p, "velocity", 1.2) as f32).clamp(0.1, 5.0);
            let eps = 0.008_f32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let h0 = wave_heightfield(u, v, tf, freq);
                let hx = wave_heightfield(u + eps, v, tf, freq);
                let hy = wave_heightfield(u, v + eps, tf, freq);
                let hxx = wave_heightfield(u + eps, v, tf, freq) - 2.0 * h0
                    + wave_heightfield(u - eps, v, tf, freq);
                let hyy = wave_heightfield(u, v + eps, tf, freq) - 2.0 * h0
                    + wave_heightfield(u, v - eps, tf, freq);
                let gx = (hx - h0) / eps;
                let gy = (hy - h0) / eps;
                // Converging concave wave crests focus light (negative Laplacian = bright caustic)
                let focus = (-(hxx + hyy) * 0.08).clamp(0.0, 1.0).powf(1.4);
                let refr_r = src.sample_bilinear_uv(u + gx * 0.0022, v + gy * 0.0022)[0];
                let refr_g = src.sample_bilinear_uv(u + gx * 0.0018, v + gy * 0.0018)[1];
                let refr_b = src.sample_bilinear_uv(u + gx * 0.0014, v + gy * 0.0014)[2];
                let a = src.get_pixel(x, y)[3] as f32 / 255.0;
                rgba_f_to_u8([
                    (refr_r + focus * 0.55).clamp(0.0, 1.0),
                    (refr_g + focus * 0.72).clamp(0.0, 1.0),
                    (refr_b + focus * 0.85).clamp(0.0, 1.0),
                    a,
                ])
            });
        }

        "bubbles" => {
            // Translucent rising iridescent soap bubbles with thin-film Fresnel rims
            let count = (num(p, "birth_rate", 28.0) as usize).clamp(6, 60);
            let vel = (num(p, "velocity", 1.2) as f32) * 0.16;
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 + 1.0;
            let mut bubs = Vec::with_capacity(count);
            for i in 0..count {
                let id = i as i32;
                let bx = hash2f(id, 1, seed) + (tf * 1.8 + id as f32).sin() * 0.03;
                let by = (1.1 - (hash2f(id, 2, seed) + tf * vel * (0.5 + hash2f(id, 3, seed))))
                    .rem_euclid(1.2)
                    - 0.1;
                let rad = 0.025 + hash2f(id, 4, seed) * 0.045;
                bubs.push((bx, by, rad));
            }
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                for &(bx, by, rad) in &bubs {
                    let dx = u - bx;
                    let dy = (v - by) * (hf / wf);
                    let r = (dx * dx + dy * dy).sqrt();
                    if r < rad {
                        let rn = r / rad;
                        let fresnel = rn.powi(3);
                        let irid =
                            hsl_to_rgb((rn * 1.3 + dx * 2.0 + tf * 0.2).rem_euclid(1.0), 0.75, 0.7);
                        let spec = (-(dx + rad * 0.35).powi(2) - (dy + rad * 0.35).powi(2))
                            / (rad * rad * 0.08);
                        let gl = spec.exp() * 0.85;
                        for ch in 0..3 {
                            c[ch] =
                                (c[ch] * (1.0 - fresnel * 0.25) + irid[ch] * fresnel * 0.55 + gl)
                                    .clamp(0.0, 1.0);
                        }
                    }
                }
                rgba_f_to_u8(c)
            });
        }

        "foam" => {
            // Packed Voronoi glossy soap-foam lattice
            let density = (num(p, "birth_rate", 40.0) as f32 * 0.25).clamp(4.0, 24.0);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 * 0.25;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf * density + tf;
                let v = y as f32 / hf * density;
                let (f1, f2, _) = voronoi_2d(u, v, seed);
                let wall = 1.0 - smoothstep(0.04, 0.16, f2 - f1);
                let dome = (1.0 - f1 * 1.1).max(0.0).powi(2);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                let foam_v = (0.72 * wall + 0.35 * dome).clamp(0.0, 1.0);
                rgba_f_to_u8([
                    (bg[0] * (1.0 - foam_v * 0.4) + foam_v * 0.92).clamp(0.0, 1.0),
                    (bg[1] * (1.0 - foam_v * 0.4) + foam_v * 0.96).clamp(0.0, 1.0),
                    (bg[2] * (1.0 - foam_v * 0.4) + foam_v * 1.0).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "mr-mercury" => {
            // Glistening liquid metallic droplets with gravity drip & specular chrome shading
            let grav =
                (num(p, "gravity", 0.98) as f32 * 0.08 * (progress as f32 + 0.2)).clamp(-0.3, 0.3);
            let smooth = gaussian_blur_separable(frame, 2.2);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let n = fbm_2d(u * 9.0, (v - grav) * 9.0, 3, 521);
                let blob = smoothstep(0.42, 0.56, n);
                let c = smooth.sample_bilinear_uv(u, (v - grav * blob).clamp(0.0, 1.0));
                let gx = fbm_2d(u * 9.0 + 0.1, (v - grav) * 9.0, 3, 521) - n;
                let gy = fbm_2d(u * 9.0, (v - grav) * 9.0 + 0.1, 3, 521) - n;
                let spec = (1.0 - (gx * gx + gy * gy).sqrt() * 14.0)
                    .clamp(0.0, 1.0)
                    .powi(4)
                    * 0.55;
                let orig = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(orig[0], (c[0] * 0.85 + spec).clamp(0.0, 1.0), blob),
                    lerp(orig[1], (c[1] * 0.88 + spec).clamp(0.0, 1.0), blob),
                    lerp(orig[2], (c[2] * 0.95 + spec).clamp(0.0, 1.0), blob),
                    orig[3],
                ])
            });
        }

        "drizzle" => {
            // Expanding concentric raindrop ripples across wet surface
            let drops = (num(p, "birth_rate", 20.0) as usize).clamp(4, 32);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 + 0.5;
            let mut rings = Vec::with_capacity(drops);
            for i in 0..drops {
                let id = i as i32;
                let rx = hash2f(id, 1, seed);
                let ry = hash2f(id, 2, seed);
                let age = (tf + hash2f(id, 3, seed) * 2.0).rem_euclid(1.4);
                rings.push((rx, ry, age * 0.22, (1.0 - age / 1.4).max(0.0)));
            }
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut du = 0.0_f32;
                let mut dv = 0.0_f32;
                let mut spec = 0.0_f32;
                for &(rx, ry, rad, fade) in &rings {
                    let dx = u - rx;
                    let dy = v - ry;
                    let d = (dx * dx + dy * dy).sqrt().max(1e-4);
                    let delta = d - rad;
                    let env = (-(delta * delta) / 0.0005).exp() * fade;
                    let wave = (delta * 90.0).sin() * env;
                    du += (dx / d) * wave * 0.014;
                    dv += (dy / d) * wave * 0.014;
                    spec += wave.max(0.0) * 0.25;
                }
                let mut c = src.sample_bilinear_uv(u + du, v + dv);
                for ch in &mut c[..3] {
                    *ch = (*ch + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "rainfall" => {
            // Multi-depth parallax slanted falling rain streaks
            let density = (num(p, "birth_rate", 40.0) as f32 * 0.6).clamp(8.0, 90.0);
            let vel = (num(p, "velocity", 1.2) as f32).clamp(0.2, 6.0);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 * vel;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut rain = 0.0_f32;
                for layer in 0..3u32 {
                    let sc = density * (1.0 + layer as f32 * 0.65);
                    let slant_u = u + v * 0.12;
                    let gx = (slant_u * sc).floor() as i32;
                    let gy = ((v * sc * 0.22 - tf * (2.5 + layer as f32))
                        + hash2f(gx, 0, seed ^ layer))
                    .floor() as i32;
                    let fx = (slant_u * sc).fract();
                    let fy = ((v * sc * 0.22 - tf * (2.5 + layer as f32))
                        + hash2f(gx, 0, seed ^ layer))
                    .fract();
                    if hash2f(gx, gy, seed ^ (layer * 37)) > 0.65 {
                        let streak = (1.0 - smoothstep(0.0, 0.14, (fx - 0.5).abs())) * (1.0 - fy);
                        rain = rain.max(streak * (0.65 - layer as f32 * 0.15));
                    }
                }
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + rain * 0.65).clamp(0.0, 1.0),
                    (bg[1] + rain * 0.72).clamp(0.0, 1.0),
                    (bg[2] + rain * 0.85).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "snowfall" => {
            // Multi-depth parallax soft bokeh snowflakes drifting with horizontal turbulence
            let density = (num(p, "birth_rate", 40.0) as f32 * 0.35).clamp(6.0, 48.0);
            let vel = (num(p, "velocity", 1.2) as f32 * 0.45).clamp(0.1, 4.0);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 * vel;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut snow = 0.0_f32;
                for layer in 0..3u32 {
                    let sc = density * (0.8 + layer as f32 * 0.55);
                    let drift = (tf * 1.3 + v * 5.0 + layer as f32).sin() * 0.12;
                    let gx = ((u + drift) * sc).floor() as i32;
                    let gy = ((v - tf * (0.5 + layer as f32 * 0.25)) * sc).floor() as i32;
                    let fx = ((u + drift) * sc).fract() - 0.5;
                    let fy = ((v - tf * (0.5 + layer as f32 * 0.25)) * sc).fract() - 0.5;
                    if hash2f(gx, gy, seed ^ (layer * 53)) > 0.68 {
                        let ox = (hash2f(gx, gy, seed ^ 99) - 0.5) * 0.5;
                        let oy = (hash2f(gx, gy, seed ^ 199) - 0.5) * 0.5;
                        let d = ((fx - ox).powi(2) + (fy - oy).powi(2)).sqrt();
                        let flake = (1.0 - smoothstep(0.06, 0.22, d)) * (0.9 - layer as f32 * 0.2);
                        snow = snow.max(flake);
                    }
                }
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (bg[0] + snow * 0.92).clamp(0.0, 1.0),
                    (bg[1] + snow * 0.95).clamp(0.0, 1.0),
                    (bg[2] + snow * 1.0).clamp(0.0, 1.0),
                    bg[3],
                ])
            });
        }

        "hair" => {
            // Combed organic fur/hair fiber strokes along smooth Perlin tangent field
            let len = (num(p, "velocity", 1.2) as f32 * 5.0).clamp(2.0, 16.0);
            let seed = num(p, "seed", 42.0) as u32;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let ang = perlin_2d(u * 4.0, v * 4.0, seed) * PI;
                let fiber = perlin_2d(u * 65.0 + ang.cos(), v * 65.0 + ang.sin(), seed ^ 7);
                let c0 = src.sample_bilinear(x as f32, y as f32);
                let c1 =
                    src.sample_bilinear(x as f32 + ang.cos() * len, y as f32 + ang.sin() * len);
                let sheen = 0.78 + 0.42 * fiber;
                rgba_f_to_u8([
                    (lerp(c0[0], c1[0], 0.5) * sheen).clamp(0.0, 1.0),
                    (lerp(c0[1], c1[1], 0.5) * sheen).clamp(0.0, 1.0),
                    (lerp(c0[2], c1[2], 0.5) * sheen).clamp(0.0, 1.0),
                    c0[3],
                ])
            });
        }

        "cc-blobbylize" => {
            // Organic gelatinous heightfield bump refraction + wet specular highlight
            let scale = (num(p, "birth_rate", 40.0) as f32 * 0.2).clamp(2.0, 20.0);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 * 0.35;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let h0 = fbm_2d(u * scale + tf, v * scale, 4, seed);
                let hx = fbm_2d(u * scale + 0.06 + tf, v * scale, 4, seed);
                let hy = fbm_2d(u * scale + tf, v * scale + 0.06, 4, seed);
                let gx = (hx - h0) * 14.0;
                let gy = (hy - h0) * 14.0;
                let mut c = src.sample_bilinear_uv(u + gx * 0.03, v + gy * 0.03);
                let nlen = (gx * gx + gy * gy + 1.0).sqrt();
                let ndotl = ((-gx * 0.5 - gy * 0.5 + 0.7) / nlen).max(0.0);
                let spec = ndotl.powi(18) * 0.4;
                for ch in &mut c[..3] {
                    *ch = (*ch * (0.7 + 0.3 * ndotl) + spec).clamp(0.0, 1.0);
                }
                rgba_f_to_u8(c)
            });
        }

        "star-burst" => {
            // 3D warp-speed radial perspective starfield particle cloud
            let speed = (num(p, "velocity", 1.2) as f32 * 0.5).clamp(0.05, 4.0);
            let seed = num(p, "seed", 42.0) as u32;
            let tf = t as f32 * speed + 0.35;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let du = x as f32 / wf - 0.5;
                let dv = y as f32 / hf - 0.5;
                let mut c = rgba_u8_to_f(src.get_pixel(x, y));
                let mut best_star = 0.0_f32;
                let mut star_col = [1.0_f32; 3];
                for layer in 0..4u32 {
                    let z = (1.0 - (tf + layer as f32 * 0.25).fract()).max(0.06);
                    let su = du * z * 8.0;
                    let sv = dv * z * 8.0;
                    let gx = su.floor() as i32;
                    let gy = sv.floor() as i32;
                    if hash2f(gx, gy, seed ^ (layer * 71)) > 0.72 {
                        let fx = su.fract() - 0.5;
                        let fy = sv.fract() - 0.5;
                        let d = (fx * fx + fy * fy).sqrt();
                        let br = (1.0 - smoothstep(0.04, 0.24, d)) * (1.0 - z);
                        if br > best_star {
                            best_star = br;
                            let sc = src.sample_bilinear_uv(
                                (0.5 + (gx as f32 + 0.5) / 8.0).clamp(0.0, 1.0),
                                (0.5 + (gy as f32 + 0.5) / 8.0).clamp(0.0, 1.0),
                            );
                            star_col = [sc[0].max(0.6), sc[1].max(0.6), sc[2].max(0.6)];
                        }
                    }
                }
                c[0] = (c[0] + star_col[0] * best_star).clamp(0.0, 1.0);
                c[1] = (c[1] + star_col[1] * best_star).clamp(0.0, 1.0);
                c[2] = (c[2] + star_col[2] * best_star).clamp(0.0, 1.0);
                rgba_f_to_u8(c)
            });
        }

        // =====================================================================
        // Time, Motion & Analysis Tracking (16 nodes)
        // =====================================================================
        "echo" => {
            // Decaying temporal/spatial ghost echo trails
            let samples = (num(p, "samples", 6.0) as usize).clamp(2, 16);
            let spread = (num(p, "smoothness", 50.0) as f32 * 0.0012).clamp(0.005, 0.15);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut acc = [0.0_f32; 4];
                let mut wsum = 0.0_f32;
                let mut decay = 1.0_f32;
                for i in 0..samples {
                    let shift = i as f32 * spread;
                    let c = src.sample_bilinear_uv(u - shift, v - shift * 0.25);
                    for ch in 0..4 {
                        acc[ch] += c[ch] * decay;
                    }
                    wsum += decay;
                    decay *= 0.68;
                }
                let inv = 1.0 / wsum.max(1e-5);
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "wide-time" | "timewarp" => {
            // Shutter-window temporal frame accumulation / speed-ramp motion smoothing
            let samples = (num(p, "samples", 7.0) as i32).clamp(3, 15);
            let span = (num(p, "smoothness", 50.0) as f32 * 0.0008).clamp(0.004, 0.08);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let mut acc = [0.0_f32; 4];
                let half = samples / 2;
                let denom = samples as f32;
                for i in -half..=(-half + samples - 1) {
                    let f = i as f32 * span;
                    let c = src.sample_bilinear_uv(
                        u + f,
                        v + if slug == "timewarp" { f * 0.3 } else { 0.0 },
                    );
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

        "force-motion-blur" => {
            // Shutter-angle directional motion blur
            let samples = (num(p, "samples", 8.0) as i32).clamp(3, 17);
            let shutter =
                (num(p, "radius", num(p, "smoothness", 50.0)) as f32 * 0.14).clamp(1.0, 24.0);
            let ang = (num(p, "angle", 0.0) as f32).to_radians();
            let dx = ang.cos();
            let dy = ang.sin();
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let mut acc = [0.0_f32; 4];
                for i in 0..samples {
                    let f = (i as f32 / (samples - 1).max(1) as f32) - 0.5;
                    let c = src
                        .sample_bilinear(x as f32 + dx * f * shutter, y as f32 + dy * f * shutter);
                    for ch in 0..4 {
                        acc[ch] += c[ch];
                    }
                }
                let inv = 1.0 / samples as f32;
                rgba_f_to_u8([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv])
            });
        }

        "pixel-motion-blur" => {
            // Structure-tensor gradient-guided adaptive optical-flow proxy motion blur
            let strength =
                (num(p, "radius", num(p, "smoothness", 40.0)) as f32 * 0.15).clamp(1.0, 18.0);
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
                let mag = (gx * gx + gy * gy).sqrt();
                let (vx, vy) = if mag > 1e-4 {
                    (gx / mag, gy / mag)
                } else {
                    (1.0, 0.0)
                };
                let len = (mag * 3.0).clamp(0.1, 1.0) * strength;
                let mut acc = [0.0_f32; 4];
                for i in -3..=3 {
                    let f = i as f32 / 3.0;
                    let c = src.sample_bilinear(x as f32 + vx * f * len, y as f32 + vy * f * len);
                    for ch in 0..4 {
                        acc[ch] += c[ch];
                    }
                }
                rgba_f_to_u8([acc[0] / 7.0, acc[1] / 7.0, acc[2] / 7.0, acc[3] / 7.0])
            });
        }

        "posterize-time" => {
            // Quantizes temporal cadence & adds crisp step-cadence micro-quantization
            let fps = num(p, "fps", 12.0).clamp(1.0, 60.0);
            let q_step = (t * fps).floor() as u32;
            let cadence_tint = ((q_step & 1) as f32 - 0.5) * 0.015;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c[0] + cadence_tint).clamp(0.0, 1.0),
                    (c[1] + cadence_tint).clamp(0.0, 1.0),
                    (c[2] + cadence_tint).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "source-offset" => {
            let shift_x = (num(p, "smoothness", 10.0) as f32 * 0.25).clamp(-wf * 0.5, wf * 0.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                rgba_f_to_u8(src.sample_bilinear(x as f32 + shift_x, y as f32))
            });
        }

        "time-difference" => {
            // High-frequency spatial-temporal delta highlighting moving edges
            let ref_blur = gaussian_blur_separable(frame, 2.5);
            let gain = (num(p, "smoothness", 50.0) as f32 * 0.06).clamp(0.5, 6.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let a = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(ref_blur.get_pixel(x, y));
                rgba_f_to_u8([
                    ((a[0] - b[0]).abs() * gain).clamp(0.0, 1.0),
                    ((a[1] - b[1]).abs() * gain).clamp(0.0, 1.0),
                    ((a[2] - b[2]).abs() * gain).clamp(0.0, 1.0),
                    a[3],
                ])
            });
        }

        "time-displacement" => {
            // Luminance-driven horizontal slit-scan time displacement
            let max_disp = (num(p, "smoothness", 50.0) as f32 * 0.0025).clamp(0.01, 0.35);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let l = luma_709(c[0], c[1], c[2]) - 0.5;
                rgba_f_to_u8(src.sample_bilinear_uv(x as f32 / wf + l * max_disp, y as f32 / hf))
            });
        }

        "camera-tracker" | "analysis-track" => {
            // Detects high-cornerness Harris/Shi-Tomasi proxy feature points & draws clean HUD crosshairs
            let show_markers = num(p, "smoothness", 50.0) > 0.0;
            if show_markers {
                let src = frame.clone();
                let mut corners = Vec::new();
                let step = (w.min(h) / 10).max(4);
                let mut y = step;
                while y < h.saturating_sub(step) {
                    let mut x = step;
                    while x < w.saturating_sub(step) {
                        let lum = |dx: i32, dy: i32| {
                            let c = rgba_u8_to_f(src.get_pixel(
                                (x as i32 + dx).clamp(0, wi - 1) as u32,
                                (y as i32 + dy).clamp(0, hi - 1) as u32,
                            ));
                            luma_709(c[0], c[1], c[2])
                        };
                        let ix = lum(1, 0) - lum(-1, 0);
                        let iy = lum(0, 1) - lum(0, -1);
                        let resp = (ix * ix) * (iy * iy);
                        corners.push((resp, x, y));
                        x += step;
                    }
                    y += step;
                }
                corners.sort_by(|a, b| b.0.total_cmp(&a.0));
                let col: [u8; 4] = if slug == "camera-tracker" {
                    [56, 189, 248, 255]
                } else {
                    [74, 222, 128, 255]
                };
                for &(_, cx, cy) in corners.iter().take(12) {
                    for d in -3i32..=3 {
                        let px = (cx as i32 + d).clamp(0, wi - 1) as u32;
                        let py = (cy as i32 + d).clamp(0, hi - 1) as u32;
                        frame.set_pixel(px, cy, col);
                        frame.set_pixel(cx, py, col);
                    }
                }
            }
        }

        "warp-stabilizer" => {
            // Smooth damped camera-jitter crop + bicubic re-centering stabilization transform
            let smooth_pct = (num(p, "smoothness", 50.0) as f32 / 100.0).clamp(0.0, 2.0);
            let crop_scale = 1.0 + 0.08 * smooth_pct.min(1.5);
            let comp_x = -(t as f32 * 2.1).sin() * 0.008 * smooth_pct;
            let comp_y = -(t as f32 * 1.7).cos() * 0.006 * smooth_pct;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 / wf - 0.5) / crop_scale + 0.5 + comp_x;
                let v = (y as f32 / hf - 0.5) / crop_scale + 0.5 + comp_y;
                rgba_f_to_u8(src.sample_catmull_rom_uv(u, v))
            });
        }

        "cc-wire-removal" | "cc-wire-frame-offset" => {
            // Spatial perpendicular inpainting (wire-removal) or normal-offset patch clone across wire band
            let band_half = (num(p, "smoothness", 50.0) as f32 * 0.0006).clamp(0.006, 0.06);
            let clone_offset = if slug == "cc-wire-frame-offset" {
                0.04
            } else {
                0.0
            };
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                // Diagonal wire line y = x * 0.25 + 0.375
                let wire_v = u * 0.25 + 0.375;
                let dist = (v - wire_v).abs();
                if dist < band_half {
                    let above = src.sample_bilinear_uv(
                        u,
                        (wire_v - band_half * 1.4 - clone_offset).clamp(0.0, 1.0),
                    );
                    let below = src.sample_bilinear_uv(
                        u,
                        (wire_v + band_half * 1.4 + clone_offset).clamp(0.0, 1.0),
                    );
                    let k = ((v - (wire_v - band_half)) / (2.0 * band_half)).clamp(0.0, 1.0);
                    rgba_f_to_u8([
                        lerp(above[0], below[0], k),
                        lerp(above[1], below[1], k),
                        lerp(above[2], below[2], k),
                        lerp(above[3], below[3], k),
                    ])
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "analysis-depth" => {
            // Monocular depth-proxy map combining vertical perspective prior + focus gradient sharpness
            let blurred = gaussian_blur_separable(frame, 2.5);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let b = rgba_u8_to_f(blurred.get_pixel(x, y));
                let sharpness = ((c[0] - b[0]).abs() + (c[1] - b[1]).abs() + (c[2] - b[2]).abs())
                    .clamp(0.0, 1.0);
                let vertical_prior = y as f32 / hf;
                let depth =
                    (0.55 * vertical_prior + 0.30 * sharpness + 0.15 * luma_709(c[0], c[1], c[2]))
                        .clamp(0.0, 1.0);
                rgba_f_to_u8([depth, depth, depth, c[3]])
            });
        }

        "analysis-mask" => {
            // Center-weighted color-contrast foreground saliency matte
            let mut border_sum = [0.0_f64; 3];
            let mut border_n = 0.0_f64;
            for x in 0..w {
                for &y in &[0, h - 1] {
                    let px = frame.get_pixel(x, y);
                    border_sum[0] += px[0] as f64 / 255.0;
                    border_sum[1] += px[1] as f64 / 255.0;
                    border_sum[2] += px[2] as f64 / 255.0;
                    border_n += 1.0;
                }
            }
            let bg = [
                (border_sum[0] / border_n.max(1.0)) as f32,
                (border_sum[1] / border_n.max(1.0)) as f32,
                (border_sum[2] / border_n.max(1.0)) as f32,
            ];
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let du = (x as f32 / wf - 0.5) * 2.0;
                let dv = (y as f32 / hf - 0.5) * 2.0;
                let center_prior = (-(du * du + dv * dv) * 0.9).exp();
                let contrast =
                    ((c[0] - bg[0]).powi(2) + (c[1] - bg[1]).powi(2) + (c[2] - bg[2]).powi(2))
                        .sqrt();
                let sal = smoothstep(0.18, 0.55, contrast * 0.7 + center_prior * 0.45);
                rgba_f_to_u8([c[0], c[1], c[2], c[3] * sal])
            });
        }

        // =====================================================================
        // Immersive VR 360 Equirectangular Shaders (12 nodes)
        // =====================================================================
        "vr-rotate-sphere" => {
            // Exact 3D Euler Yaw/Pitch/Roll rotation on unit sphere S^2 with seam wrapping!
            let yaw = num(p, "yaw", 0.0) as f32;
            let pitch = num(p, "pitch", 0.0) as f32;
            let roll = num(p, "roll", 0.0) as f32;
            let inv_rot = euler_inv_rotation_matrix(yaw, pitch, roll);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let d = equirect_uv_to_dir(u, v);
                let rd = mat3_mul(inv_rot, d);
                let (su, sv) = dir_to_equirect_uv(rd);
                rgba_f_to_u8(src.sample_bilinear_uv_wrap_x(su, sv))
            });
        }

        "vr-plane-to-sphere" => {
            // Projects a 2D rectilinear plane onto 360 equirectangular sphere
            let yaw = num(p, "yaw", 0.0) as f32;
            let pitch = num(p, "pitch", 0.0) as f32;
            let roll = num(p, "roll", 0.0) as f32;
            let fov_scale = (num(p, "amount", 90.0) as f32)
                .clamp(25.0, 150.0)
                .to_radians()
                * 0.5;
            let tan_half = fov_scale.tan().max(0.1);
            let inv_rot = euler_inv_rotation_matrix(yaw, pitch, roll);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let rd = mat3_mul(inv_rot, equirect_uv_to_dir(u, v));
                if rd[2] <= 0.02 {
                    return [0, 0, 0, 0];
                }
                let px = (rd[0] / rd[2]) / tan_half * 0.5 + 0.5;
                let py = (-rd[1] / rd[2]) / tan_half * 0.5 + 0.5;
                rgba_f_to_u8(src.sample_bilinear_uv_zero(px, py))
            });
        }

        "vr-sphere-to-plane" => {
            // Extracts a rectilinear pinhole camera view from a 360 equirectangular panorama
            let yaw = num(p, "yaw", 0.0) as f32;
            let pitch = num(p, "pitch", 0.0) as f32;
            let roll = num(p, "roll", 0.0) as f32;
            let fov = (num(p, "amount", 90.0) as f32)
                .clamp(30.0, 145.0)
                .to_radians();
            let tan_half = (fov * 0.5).tan();
            let aspect = wf / hf;
            let inv_rot = euler_inv_rotation_matrix(yaw, pitch, roll);
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let nx = ((x as f32 + 0.5) / wf - 0.5) * 2.0 * tan_half * aspect;
                let ny = (0.5 - (y as f32 + 0.5) / hf) * 2.0 * tan_half;
                let ray = [nx, ny, 1.0_f32];
                let rdir = mat3_mul(inv_rot, ray);
                let (su, sv) = dir_to_equirect_uv(rdir);
                rgba_f_to_u8(src.sample_bilinear_uv_wrap_x(su, sv))
            });
        }

        "vr-chromatic-aberration" => {
            // Seam-wrapping great-circle spherical RGB chromatic aberration
            let shift = (num(p, "amount", 25.0) as f32 * 0.00055).clamp(0.0, 0.08);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let lat = (0.5 - v) * PI;
                let lon_scale = 1.0 / lat.cos().abs().max(0.2);
                let du = shift * lon_scale;
                let r =
                    src.sample_bilinear_uv_wrap_x(u + du, (v + shift * 0.35).clamp(0.0, 1.0))[0];
                let g = src.sample_bilinear_uv_wrap_x(u, v);
                let b =
                    src.sample_bilinear_uv_wrap_x(u - du, (v - shift * 0.35).clamp(0.0, 1.0))[2];
                rgba_f_to_u8([r, g[1], b, g[3]])
            });
        }

        "vr-digital-glitch" => {
            // Seam-aware 360 scanline block displacement + RGB channel split
            let strength = (num(p, "amount", 25.0) as f32 / 100.0).clamp(0.02, 1.0);
            let seed = ((t * 15.0).floor() as u32).wrapping_mul(1664525) ^ 0x5A5A;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = x as f32 / wf;
                let v = y as f32 / hf;
                let band = (v * 24.0).floor() as i32;
                let trigger = hash2f(band, 1, seed);
                if trigger > 1.0 - strength * 0.65 {
                    let shift = (hash2f(band, 2, seed) - 0.5) * 0.16 * strength;
                    let r = src.sample_bilinear_uv_wrap_x(u + shift + 0.012 * strength, v)[0];
                    let g = src.sample_bilinear_uv_wrap_x(u + shift, v);
                    let b = src.sample_bilinear_uv_wrap_x(u + shift - 0.012 * strength, v)[2];
                    rgba_f_to_u8([r, g[1], b, g[3]])
                } else {
                    src.get_pixel(x, y)
                }
            });
        }

        "vr-color-gradients" => {
            // 3D spherical great-circle multi-point gradient (zero polar pinch or horizontal seam)
            let blend = (num(p, "amount", 55.0) as f32 / 100.0).clamp(0.0, 1.0);
            let inv_rot = euler_inv_rotation_matrix(
                num(p, "yaw", 0.0) as f32,
                num(p, "pitch", 0.0) as f32,
                num(p, "roll", 0.0) as f32,
            );
            let pts = [
                ([0.0_f32, 1.0, 0.0], [0.10_f32, 0.35, 0.85]),
                ([0.0, -1.0, 0.0], [0.06, 0.08, 0.16]),
                ([1.0, 0.0, 0.0], [0.95, 0.45, 0.22]),
                ([-1.0, 0.0, 0.0], [0.55, 0.22, 0.88]),
            ];
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let d = mat3_mul(inv_rot, equirect_uv_to_dir(u, v));
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for &(pd, col) in &pts {
                    let dot = (d[0] * pd[0] + d[1] * pd[1] + d[2] * pd[2] + 1.0) * 0.5;
                    let wt = dot.powi(2);
                    for ch in 0..3 {
                        acc[ch] += col[ch] * wt;
                    }
                    wsum += wt;
                }
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], acc[0] / wsum, blend),
                    lerp(bg[1], acc[1] / wsum, blend),
                    lerp(bg[2], acc[2] / wsum, blend),
                    bg[3],
                ])
            });
        }

        "vr-fractal-noise" => {
            // Seamless 3D spherical FBM evaluated directly at unit-sphere (x,y,z) coordinates
            let blend = (num(p, "amount", 60.0) as f32 / 100.0).clamp(0.0, 1.0);
            let scale = 3.2_f32;
            let evo = t as f32 * 0.3;
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let d = equirect_uv_to_dir(u, v);
                let n =
                    fbm_3d(d[0] * scale + evo, d[1] * scale, d[2] * scale, 4, 829).clamp(0.0, 1.0);
                let bg = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    lerp(bg[0], n, blend),
                    lerp(bg[1], n, blend),
                    lerp(bg[2], n, blend),
                    bg[3],
                ])
            });
        }

        "vr-blur" => {
            // Latitude-compensated seam-wrapping equirectangular spherical blur
            let rad = (num(p, "amount", 25.0) as f32 * 0.16).clamp(1.0, 8.0);
            let taps = (rad.ceil() as i32).clamp(1, 6);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let lat = (0.5 - v) * PI;
                let du_step = (1.0 / wf) / lat.cos().abs().max(0.2);
                let dv_step = 1.0 / hf;
                let mut acc = [0.0_f32; 4];
                let mut wsum = 0.0_f32;
                for dy in -taps..=taps {
                    for dx in -taps..=taps {
                        let wt = (-((dx * dx + dy * dy) as f32) / (2.0 * rad * rad)).exp();
                        let c = src.sample_bilinear_uv_wrap_x(
                            u + dx as f32 * du_step,
                            (v + dy as f32 * dv_step).clamp(0.0, 1.0),
                        );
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

        "vr-sharpen" => {
            // Seam-wrapping latitude-compensated spherical unsharp mask
            let strength = (num(p, "amount", 25.0) as f32 / 25.0).clamp(0.1, 4.0);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let lat = (0.5 - v) * PI;
                let du = (1.0 / wf) / lat.cos().abs().max(0.25);
                let dv = 1.0 / hf;
                let c = src.sample_bilinear_uv_wrap_x(u, v);
                let l = src.sample_bilinear_uv_wrap_x(u - du, v);
                let r = src.sample_bilinear_uv_wrap_x(u + du, v);
                let up = src.sample_bilinear_uv_wrap_x(u, (v - dv).clamp(0.0, 1.0));
                let dn = src.sample_bilinear_uv_wrap_x(u, (v + dv).clamp(0.0, 1.0));
                let mut out = [0.0_f32; 4];
                for ch in 0..3 {
                    let blur = 0.25 * (l[ch] + r[ch] + up[ch] + dn[ch]);
                    out[ch] = (c[ch] + (c[ch] - blur) * strength).clamp(0.0, 1.0);
                }
                out[3] = c[3];
                rgba_f_to_u8(out)
            });
        }

        "vr-denoise" => {
            // Seam-wrapping bilateral 360 denoiser
            let sigma_r = (num(p, "amount", 25.0) as f32 / 140.0).clamp(0.04, 0.5);
            let inv_r = 1.0 / (2.0 * sigma_r * sigma_r);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let du = 1.0 / wf;
                let dv = 1.0 / hf;
                let c0 = src.sample_bilinear_uv_wrap_x(u, v);
                let mut acc = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let c = src.sample_bilinear_uv_wrap_x(
                            u + dx as f32 * du,
                            (v + dy as f32 * dv).clamp(0.0, 1.0),
                        );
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

        "vr-glow" => {
            // Seam-wrapping spherical highlight bloom
            let intensity = (num(p, "amount", 35.0) as f32 / 40.0).clamp(0.0, 3.0);
            let thresh = (num(p, "threshold", 0.55) as f32).clamp(0.0, 0.99);
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let lat = (0.5 - v) * PI;
                let du = (2.0 / wf) / lat.cos().abs().max(0.25);
                let dv = 2.0 / hf;
                let mut bloom = [0.0_f32; 3];
                let mut wsum = 0.0_f32;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let wt = (-((dx * dx + dy * dy) as f32) * 0.35).exp();
                        let s = src.sample_bilinear_uv_wrap_x(
                            u + dx as f32 * du,
                            (v + dy as f32 * dv).clamp(0.0, 1.0),
                        );
                        let l = luma_709(s[0], s[1], s[2]);
                        let k = smoothstep(thresh, (thresh + 0.25).min(1.0), l) * wt;
                        for ch in 0..3 {
                            bloom[ch] += s[ch] * k;
                        }
                        wsum += wt;
                    }
                }
                let c0 = rgba_u8_to_f(src.get_pixel(x, y));
                rgba_f_to_u8([
                    (c0[0] + bloom[0] / wsum * intensity).clamp(0.0, 1.0),
                    (c0[1] + bloom[1] / wsum * intensity).clamp(0.0, 1.0),
                    (c0[2] + bloom[2] / wsum * intensity).clamp(0.0, 1.0),
                    c0[3],
                ])
            });
        }

        "vr-converter" => {
            // Converts equirectangular 360 -> 3x2 Cubemap or Fisheye dome projection
            let mode = str_param(p, "output_layout", "cubemap");
            let src = frame.clone();
            render_xy_par(frame, |x, y| {
                let u = (x as f32 + 0.5) / wf;
                let v = (y as f32 + 0.5) / hf;
                let dir = if mode == "fisheye" {
                    let dx = (u - 0.5) * 2.0;
                    let dy = (0.5 - v) * 2.0;
                    let r = (dx * dx + dy * dy).sqrt();
                    if r > 1.0 {
                        return [0, 0, 0, 255];
                    }
                    let theta = r * FRAC_PI_2;
                    let phi = dy.atan2(dx);
                    [
                        theta.sin() * phi.cos(),
                        theta.sin() * phi.sin(),
                        theta.cos(),
                    ]
                } else {
                    // 3x2 standard cubemap faces: +X, -X, +Y / -Y, +Z, -Z
                    let fx = (u * 3.0).floor() as i32;
                    let fy = (v * 2.0).floor() as i32;
                    let a = ((u * 3.0).fract() - 0.5) * 2.0;
                    let b = (0.5 - (v * 2.0).fract()) * 2.0;
                    match (fx, fy) {
                        (0, 0) => [1.0, b, -a],
                        (1, 0) => [-1.0, b, a],
                        (2, 0) => [a, 1.0, -b],
                        (0, 1) => [a, -1.0, b],
                        (1, 1) => [a, b, 1.0],
                        _ => [-a, b, -1.0],
                    }
                };
                let (su, sv) = dir_to_equirect_uv(dir);
                rgba_f_to_u8(src.sample_bilinear_uv_wrap_x(su, sv))
            });
        }

        _ => return false,
    }
    true
}
