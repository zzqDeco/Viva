//! Color Correction (42 nodes) & OCIO / ACES / Camera Log / HDR Color Management (11 nodes) = 53 nodes.
//!
//! Implements true ACES AP0 / ACEScg (AP1) / Rec.709 / Rec.2020 / P3-D65 3x3 chromatic matrices,
//! ACES 1.3 Reference Gamut Compression (RGC), Fritsch-Carlson monotone cubic spline curves,
//! histogram CDF auto-levels/contrast/color/equalize, spatial shadow/highlight recovery,
//! broadcast YUV chroma limiting, and full rayon parallelism.

use crate::luts::{CameraLogPreset, CubeLut3D, linear_to_srgb, srgb_to_linear};
use crate::processor::{
    RgbaFrame, bool_param_val, hsl_to_rgb, lerp, luma_709, map_pixels_par, mat3_mul, num, num_opt,
    parse_hex_rgb, render_xy_par, rgb_to_hsl, rgb_to_yuv, rgba_f_to_u8, rgba_u8_to_f, smoothstep,
    str_param, yuv_to_rgb,
};
use crate::shaders_spatial::gaussian_blur_separable;
use serde_json::Value;
use std::collections::BTreeMap;
use std::f32::consts::TAU;

// Industry-standard 3x3 linear primary conversion matrices (Bradford-adapted D65 <-> D60 for ACES).
const REC709_TO_ACESCG: [[f32; 3]; 3] = [
    [0.613_097_4, 0.339_523_1, 0.047_379_5],
    [0.070_193_7, 0.916_353_9, 0.013_452_4],
    [0.020_615_6, 0.109_569_8, 0.869_814_6],
];

const ACESCG_TO_REC709: [[f32; 3]; 3] = [
    [1.705_051, -0.621_792_1, -0.083_258_9],
    [-0.130_256_4, 1.140_804_7, -0.010_548_3],
    [-0.024_003_4, -0.128_969, 1.152_972_4],
];

const AP0_TO_AP1: [[f32; 3]; 3] = [
    [1.451_439_3, -0.236_510_7, -0.214_928_6],
    [-0.076_553_8, 1.176_229_7, -0.099_675_9],
    [0.008_316_1, -0.006_032_4, 0.997_716_3],
];

const AP1_TO_AP0: [[f32; 3]; 3] = [
    [0.695_452_2, 0.140_678_7, 0.163_869_1],
    [0.044_794_6, 0.859_671_1, 0.095_534_3],
    [-0.005_525_9, 0.004_025_2, 1.001_500_7],
];

const REC709_TO_P3D65: [[f32; 3]; 3] = [
    [0.822_462, 0.177_538, 0.0],
    [0.033_194_2, 0.966_805_8, 0.0],
    [0.017_082_6, 0.072_397_4, 0.910_52],
];

const P3D65_TO_REC709: [[f32; 3]; 3] = [
    [1.224_940_1, -0.224_940_1, 0.0],
    [-0.042_056_9, 1.042_056_9, 0.0],
    [-0.019_637_6, -0.078_636, 1.098_273_6],
];

const REC709_TO_REC2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283, 0.043_313_1],
    [0.069_097_3, 0.919_540_4, 0.011_362_3],
    [0.016_391_4, 0.088_013_3, 0.895_595_3],
];

const REC2020_TO_REC709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
];

/// ACES 1.3 Reference Gamut Compression (RGC) in ACEScg (AP1).
#[inline]
pub(crate) fn aces13_gamut_compress(ap1: [f32; 3]) -> [f32; 3] {
    let ach = ap1[0].max(ap1[1]).max(ap1[2]);
    if ach <= 1e-6 {
        return ap1;
    }
    let lim = [1.147_f32, 1.264, 1.312];
    let thr = [0.815_f32, 0.803, 0.880];
    let pwr = 1.2_f32;
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let dist = (ach - ap1[c]) / ach;
        let cd = if dist < thr[c] {
            dist
        } else {
            let sc = (lim[c] - thr[c])
                / (((1.0 - thr[c]) / (lim[c] - thr[c])).powf(-pwr) - 1.0).powf(1.0 / pwr);
            let nd = (dist - thr[c]) / sc.max(1e-5);
            thr[c] + sc * nd / (1.0 + nd.powf(pwr)).powf(1.0 / pwr)
        };
        out[c] = ach - cd * ach;
    }
    out
}

/// Fitted ACES RRT+ODT filmic curve (Stephen Hill / Krzysztof Narkowicz) in ACEScg -> linear display.
#[inline]
fn aces_filmic_tonemap_ap1(ap1: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let v = ap1[c].max(0.0);
        let a = v * (v + 0.024_578_6) - 0.000_090_537;
        let b = v * (0.983_729 * v + 0.432_951) + 0.238_081;
        out[c] = (a / b.max(1e-6)).clamp(0.0, 1.0);
    }
    out
}

fn to_linear_rec709_from_space(rgb: [f32; 3], space: &str) -> [f32; 3] {
    match space {
        "aces-ap0" | "aces2065-1" => mat3_mul(ACESCG_TO_REC709, mat3_mul(AP0_TO_AP1, rgb)),
        "acescg" | "ap1" => mat3_mul(ACESCG_TO_REC709, rgb),
        "rec2020" => mat3_mul(REC2020_TO_REC709, rgb),
        "p3-d65" | "display-p3" => mat3_mul(P3D65_TO_REC709, rgb),
        _ => rgb,
    }
}

fn from_linear_rec709_to_space(rgb: [f32; 3], space: &str) -> [f32; 3] {
    match space {
        "aces-ap0" | "aces2065-1" => mat3_mul(AP1_TO_AP0, mat3_mul(REC709_TO_ACESCG, rgb)),
        "acescg" | "ap1" => mat3_mul(REC709_TO_ACESCG, rgb),
        "rec2020" => mat3_mul(REC709_TO_REC2020, rgb),
        "p3-d65" | "display-p3" => mat3_mul(REC709_TO_P3D65, rgb),
        _ => rgb,
    }
}

/// Evaluates a Fritsch-Carlson monotone cubic Hermite spline for sorted `(x, y)` control points.
pub(crate) fn eval_monotone_cubic_spline(pts: &[(f32, f32)], x: f32) -> f32 {
    if pts.is_empty() {
        return x.clamp(0.0, 1.0);
    }
    if pts.len() == 1 || x <= pts[0].0 {
        return pts[0].1.clamp(0.0, 1.0);
    }
    let n = pts.len();
    if x >= pts[n - 1].0 {
        return pts[n - 1].1.clamp(0.0, 1.0);
    }

    // Compute secant slopes
    let mut d = vec![0.0_f32; n - 1];
    for i in 0..n - 1 {
        let dx = (pts[i + 1].0 - pts[i].0).max(1e-5);
        d[i] = (pts[i + 1].1 - pts[i].1) / dx;
    }
    // Fritsch-Carlson monotone tangents
    let mut m = vec![0.0_f32; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        if d[i - 1] * d[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (d[i - 1] + d[i]);
        }
    }
    for i in 0..n - 1 {
        if d[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / d[i];
            let b = m[i + 1] / d[i];
            let h = (a * a + b * b).sqrt();
            if h > 3.0 {
                let t = 3.0 / h;
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }

    let mut idx = 0usize;
    for i in 0..n - 1 {
        if x >= pts[i].0 && x <= pts[i + 1].0 {
            idx = i;
            break;
        }
    }
    let h = (pts[idx + 1].0 - pts[idx].0).max(1e-5);
    let t = ((x - pts[idx].0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    (h00 * pts[idx].1 + h10 * h * m[idx] + h01 * pts[idx + 1].1 + h11 * h * m[idx + 1])
        .clamp(0.0, 1.0)
}

fn parse_curve_points(p: &BTreeMap<String, Value>, key: &str) -> Option<Vec<(f32, f32)>> {
    let arr = p.get(key)?.as_array()?;
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(pair) = item.as_array()
            && pair.len() >= 2
            && let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64())
        {
            pts.push((x.clamp(0.0, 1.0) as f32, y.clamp(0.0, 1.0) as f32));
        }
    }
    if pts.len() >= 2 {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(pts)
    } else {
        None
    }
}

/// Computes `(low_val, high_val)` in `[0, 1]` from a 256-bin histogram using percentile clipping.
fn histogram_percentiles(
    hist: &[u32; 256],
    total: u32,
    low_clip: f32,
    high_clip: f32,
) -> (f32, f32) {
    if total == 0 {
        return (0.0, 1.0);
    }
    let lo_target = (total as f32 * low_clip).round() as u32;
    let hi_target = (total as f32 * (1.0 - high_clip)).round() as u32;
    let mut acc = 0u32;
    let mut lo = 0u8;
    let mut hi = 255u8;
    let mut found_lo = false;
    for (i, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !found_lo && acc >= lo_target {
            lo = i as u8;
            found_lo = true;
        }
        if acc >= hi_target {
            hi = i as u8;
            break;
        }
    }
    if hi <= lo {
        (0.0, 1.0)
    } else {
        (lo as f32 / 255.0, hi as f32 / 255.0)
    }
}

fn sample_palette(stops: &[[f32; 3]], t: f32) -> [f32; 3] {
    let u = t.rem_euclid(1.0) * (stops.len() - 1) as f32;
    let i0 = (u.floor() as usize).min(stops.len() - 1);
    let i1 = (i0 + 1).min(stops.len() - 1);
    let f = u - i0 as f32;
    [
        lerp(stops[i0][0], stops[i1][0], f),
        lerp(stops[i0][1], stops[i1][1], f),
        lerp(stops[i0][2], stops[i1][2], f),
    ]
}

/// Dispatches all 53 Color Correction & OCIO/ACES effects (single-frame path). Returns `true` if handled.
#[allow(dead_code)]
pub(crate) fn apply_color_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    t: f64,
) -> bool {
    apply_color_effect_with_temporal(frame, slug, p, t, t.max(1.0), None)
}

/// Dispatches all 53 Color Correction & OCIO/ACES effects with optional multi-frame temporal
/// neighbor sampling for `auto-levels-temporal`, `auto-contrast-temporal`, `auto-color-temporal`,
/// and `shadow-highlight-temporal`.
pub(crate) fn apply_color_effect_with_temporal(
    frame: &mut RgbaFrame,
    slug: &str,
    p: &BTreeMap<String, Value>,
    t: f64,
    dur: f64,
    sample_frame_at: Option<&dyn Fn(f64) -> RgbaFrame>,
) -> bool {
    let max_t = dur.max(t).max(0.0);
    match slug {
        // =====================================================================
        // OCIO / ACES / Camera Log / HDR Color Management (11 nodes)
        // =====================================================================
        "apply-color-lut" | "ocio-file" => {
            let intensity = (num(p, "intensity", 1.0) as f32).clamp(0.0, 2.0);
            let use_trilinear = str_param(p, "interpolation", "tetrahedral") == "trilinear";
            if let Some(cube_text) = p.get("cube").and_then(Value::as_str)
                && let Ok(lut) = CubeLut3D::parse_cube(cube_text)
            {
                map_pixels_par(frame, |px| {
                    let mapped = if use_trilinear {
                        lut.sample_trilinear([px[0], px[1], px[2]])
                    } else {
                        lut.sample_tetrahedral([px[0], px[1], px[2]])
                    };
                    [
                        lerp(px[0], mapped[0], intensity).clamp(0.0, 1.0),
                        lerp(px[1], mapped[1], intensity).clamp(0.0, 1.0),
                        lerp(px[2], mapped[2], intensity).clamp(0.0, 1.0),
                        px[3],
                    ]
                });
                return true;
            }
            let preset = CameraLogPreset::parse(str_param(p, "preset", "sdr-apple2"))
                .unwrap_or(CameraLogPreset::SdrAppleLog2);
            map_pixels_par(frame, |px| {
                let mapped = if use_trilinear {
                    preset.transform_rgb_trilinear([px[0], px[1], px[2]])
                } else {
                    preset.transform_rgb([px[0], px[1], px[2]])
                };
                [
                    lerp(px[0], mapped[0], intensity).clamp(0.0, 1.0),
                    lerp(px[1], mapped[1], intensity).clamp(0.0, 1.0),
                    lerp(px[2], mapped[2], intensity).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "ocio-color-space" => {
            let src_space = str_param(p, "source_space", "rec709");
            let dst_space = str_param(p, "target_space", "acescg");
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            let inv = bool_param_val(p, "inverse", false);
            let (from_sp, to_sp) = if inv {
                (dst_space, src_space)
            } else {
                (src_space, dst_space)
            };

            map_pixels_par(frame, |px| {
                let lin = [
                    srgb_to_linear(px[0]) * exp_mul,
                    srgb_to_linear(px[1]) * exp_mul,
                    srgb_to_linear(px[2]) * exp_mul,
                ];
                let rec = to_linear_rec709_from_space(lin, from_sp);
                let ap1 = aces13_gamut_compress(mat3_mul(REC709_TO_ACESCG, rec));
                let rec_clean = mat3_mul(ACESCG_TO_REC709, ap1);
                let mut out_lin = from_linear_rec709_to_space(rec_clean, to_sp);
                let l = luma_709(out_lin[0], out_lin[1], out_lin[2]);
                for c in &mut out_lin {
                    *c = (l + (*c - l) * sat).max(0.0);
                }
                [
                    linear_to_srgb(out_lin[0]),
                    linear_to_srgb(out_lin[1]),
                    linear_to_srgb(out_lin[2]),
                    px[3],
                ]
            });
        }

        "ocio-display" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            let display = str_param(p, "display", "srgb");
            let inv = bool_param_val(p, "inverse", false);
            map_pixels_par(frame, |px| {
                let lin = [
                    srgb_to_linear(px[0]) * exp_mul,
                    srgb_to_linear(px[1]) * exp_mul,
                    srgb_to_linear(px[2]) * exp_mul,
                ];
                let ap1 = mat3_mul(REC709_TO_ACESCG, lin);
                let rgc = aces13_gamut_compress(ap1);
                let mapped_ap1 = if inv {
                    [
                        (rgc[0] / (1.0 - rgc[0] * 0.85).max(0.05)).clamp(0.0, 4.0),
                        (rgc[1] / (1.0 - rgc[1] * 0.85).max(0.05)).clamp(0.0, 4.0),
                        (rgc[2] / (1.0 - rgc[2] * 0.85).max(0.05)).clamp(0.0, 4.0),
                    ]
                } else {
                    aces_filmic_tonemap_ap1(rgc)
                };
                let mut rec = mat3_mul(ACESCG_TO_REC709, mapped_ap1);
                if display == "p3-d65" {
                    rec = mat3_mul(REC709_TO_P3D65, rec);
                } else if display == "rec2020" {
                    rec = mat3_mul(REC709_TO_REC2020, rec);
                }
                let l = luma_709(rec[0], rec[1], rec[2]);
                for c in &mut rec {
                    *c = (l + (*c - l) * sat).clamp(0.0, 1.0);
                }
                [
                    linear_to_srgb(rec[0]),
                    linear_to_srgb(rec[1]),
                    linear_to_srgb(rec[2]),
                    px[3],
                ]
            });
        }

        "ocio-look" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let sat = (num(p, "saturation", 1.1) as f32).max(0.0);
            let inv = bool_param_val(p, "inverse", false);
            let contrast = if inv { 0.86_f32 } else { 1.16_f32 };
            map_pixels_par(frame, |px| {
                let lin = [
                    srgb_to_linear(px[0]) * exp_mul,
                    srgb_to_linear(px[1]) * exp_mul,
                    srgb_to_linear(px[2]) * exp_mul,
                ];
                let mut ap1 = aces13_gamut_compress(mat3_mul(REC709_TO_ACESCG, lin));
                // Filmic pivot contrast around 18% mid-gray in ACEScg
                for c in &mut ap1 {
                    let v = c.max(1e-5);
                    *c = 0.18 * (v / 0.18).powf(contrast);
                }
                let mut rec = mat3_mul(ACESCG_TO_REC709, ap1);
                // Subtle cinematic warm-highlight / cool-shadow split
                let l = luma_709(rec[0], rec[1], rec[2]).clamp(0.0, 1.0);
                let split = if inv { -0.04 } else { 0.04 };
                rec[0] *= 1.0 + split * (l - 0.5);
                rec[2] *= 1.0 - split * (l - 0.5);
                let l2 = luma_709(rec[0], rec[1], rec[2]);
                for c in &mut rec {
                    *c = (l2 + (*c - l2) * sat).clamp(0.0, 1.0);
                }
                [
                    linear_to_srgb(rec[0]),
                    linear_to_srgb(rec[1]),
                    linear_to_srgb(rec[2]),
                    px[3],
                ]
            });
        }

        "ocio-cdl" => {
            // Exact ASC CDL v1.2: out = clamp((in * slope + offset)^power) + luma-preserving saturation
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let slope = [
                num(p, "slope_r", num(p, "slope", 1.0)) as f32 * exp_mul,
                num(p, "slope_g", num(p, "slope", 1.0)) as f32 * exp_mul,
                num(p, "slope_b", num(p, "slope", 1.0)) as f32 * exp_mul,
            ];
            let offset = [
                num(p, "offset_r", num(p, "offset", 0.0)) as f32,
                num(p, "offset_g", num(p, "offset", 0.0)) as f32,
                num(p, "offset_b", num(p, "offset", 0.0)) as f32,
            ];
            let power = [
                (num(p, "power_r", num(p, "power", 1.0)) as f32).clamp(0.1, 4.0),
                (num(p, "power_g", num(p, "power", 1.0)) as f32).clamp(0.1, 4.0),
                (num(p, "power_b", num(p, "power", 1.0)) as f32).clamp(0.1, 4.0),
            ];
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            let inv = bool_param_val(p, "inverse", false);

            map_pixels_par(frame, |px| {
                let mut lin = [
                    srgb_to_linear(px[0]),
                    srgb_to_linear(px[1]),
                    srgb_to_linear(px[2]),
                ];
                if !inv {
                    for c in 0..3 {
                        lin[c] = (lin[c] * slope[c] + offset[c]).max(0.0).powf(power[c]);
                    }
                    let l = luma_709(lin[0], lin[1], lin[2]);
                    for c in &mut lin {
                        *c = (l + (*c - l) * sat).clamp(0.0, 1.0);
                    }
                } else {
                    let inv_sat = if sat > 1e-4 { 1.0 / sat } else { 1.0 };
                    let l = luma_709(lin[0], lin[1], lin[2]);
                    for c in &mut lin {
                        *c = (l + (*c - l) * inv_sat).max(0.0);
                    }
                    for c in 0..3 {
                        let base = lin[c].powf(1.0 / power[c]);
                        lin[c] = ((base - offset[c]) / slope[c].max(1e-4)).clamp(0.0, 1.0);
                    }
                }
                [
                    linear_to_srgb(lin[0]),
                    linear_to_srgb(lin[1]),
                    linear_to_srgb(lin[2]),
                    px[3],
                ]
            });
        }

        "cineon-converter" => {
            // Kodak 10-bit Cineon Log <-> Scene Linear (RefBlack=95, RefWhite=685, Gamma=0.6)
            let ref_black = num(p, "ref_black", 95.0) as f32;
            let ref_white = num(p, "ref_white", 685.0) as f32;
            let film_gamma = (num(p, "gamma", 0.6) as f32).clamp(0.2, 2.0);
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let inv = bool_param_val(p, "inverse", false);
            let black_lin = 10.0_f32.powf((ref_black - ref_white) * 0.002 / film_gamma);
            let gain = 1.0 / (1.0 - black_lin).max(1e-4);

            map_pixels_par(frame, |px| {
                let mut out = [0.0_f32; 3];
                for c in 0..3 {
                    out[c] = if !inv {
                        // Log -> Linear -> sRGB display
                        let code = px[c] * 1023.0;
                        let lin = (10.0_f32.powf((code - ref_white) * 0.002 / film_gamma)
                            - black_lin)
                            * gain
                            * exp_mul;
                        linear_to_srgb(lin.clamp(0.0, 1.0))
                    } else {
                        // Linear -> Cineon 10-bit Log
                        let lin = (srgb_to_linear(px[c]) * exp_mul).max(0.0);
                        let code = ref_white
                            + (film_gamma / 0.002) * (lin / gain + black_lin).max(1e-6).log10();
                        (code / 1023.0).clamp(0.0, 1.0)
                    };
                }
                [out[0], out[1], out[2], px[3]]
            });
        }

        "hdr-compander" => {
            let gain = (num(p, "gain", 2.0) as f32).clamp(0.5, 16.0);
            let gamma = (num(p, "gamma", 1.0) as f32).clamp(0.2, 4.0);
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let inv = bool_param_val(p, "inverse", false);
            map_pixels_par(frame, |px| {
                let mut out = [0.0_f32; 3];
                for c in 0..3 {
                    let lin = (srgb_to_linear(px[c]) * exp_mul).max(0.0);
                    let mapped = if !inv {
                        // Compress dynamic range
                        let g = lin.powf(1.0 / gamma);
                        (g / (1.0 + g / gain)).clamp(0.0, 1.0)
                    } else {
                        // Expand dynamic range
                        let d = (1.0 - lin / gain).max(0.05);
                        (lin / d).powf(gamma).clamp(0.0, 1.0)
                    };
                    out[c] = linear_to_srgb(mapped);
                }
                [out[0], out[1], out[2], px[3]]
            });
        }

        "hdr-tonemap" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            let op = str_param(p, "operator", "aces");
            map_pixels_par(frame, |px| {
                let lin = [
                    srgb_to_linear(px[0]) * exp_mul,
                    srgb_to_linear(px[1]) * exp_mul,
                    srgb_to_linear(px[2]) * exp_mul,
                ];
                let mut mapped = match op {
                    "reinhard" => [
                        lin[0] / (1.0 + lin[0]),
                        lin[1] / (1.0 + lin[1]),
                        lin[2] / (1.0 + lin[2]),
                    ],
                    "hable" => {
                        let f = |x: f32| {
                            ((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06))
                                - 0.02 / 0.30
                        };
                        let w = f(11.2).max(1e-4);
                        [f(lin[0]) / w, f(lin[1]) / w, f(lin[2]) / w]
                    }
                    _ => {
                        let ap1 = aces13_gamut_compress(mat3_mul(REC709_TO_ACESCG, lin));
                        mat3_mul(ACESCG_TO_REC709, aces_filmic_tonemap_ap1(ap1))
                    }
                };
                let l = luma_709(mapped[0], mapped[1], mapped[2]);
                for c in &mut mapped {
                    *c = (l + (*c - l) * sat).clamp(0.0, 1.0);
                }
                [
                    linear_to_srgb(mapped[0]),
                    linear_to_srgb(mapped[1]),
                    linear_to_srgb(mapped[2]),
                    px[3],
                ]
            });
        }

        "linear-hdr" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            let inv = bool_param_val(p, "inverse", false);
            map_pixels_par(frame, |px| {
                let mut c = if !inv {
                    [
                        srgb_to_linear(px[0]) * exp_mul,
                        srgb_to_linear(px[1]) * exp_mul,
                        srgb_to_linear(px[2]) * exp_mul,
                    ]
                } else {
                    [
                        linear_to_srgb((px[0] * exp_mul).clamp(0.0, 1.0)),
                        linear_to_srgb((px[1] * exp_mul).clamp(0.0, 1.0)),
                        linear_to_srgb((px[2] * exp_mul).clamp(0.0, 1.0)),
                    ]
                };
                let l = luma_709(c[0], c[1], c[2]);
                for ch in &mut c {
                    *ch = (l + (*ch - l) * sat).clamp(0.0, 1.0);
                }
                [c[0], c[1], c[2], px[3]]
            });
        }

        "profile-convert" => {
            let src_prof = str_param(p, "input_profile", "srgb");
            let dst_prof = str_param(p, "output_profile", "p3-d65");
            let inv = bool_param_val(p, "inverse", false);
            let (from_p, to_p) = if inv {
                (dst_prof, src_prof)
            } else {
                (src_prof, dst_prof)
            };
            map_pixels_par(frame, |px| {
                let lin = [
                    srgb_to_linear(px[0]),
                    srgb_to_linear(px[1]),
                    srgb_to_linear(px[2]),
                ];
                let rec = to_linear_rec709_from_space(lin, from_p);
                let out_lin = from_linear_rec709_to_space(rec, to_p);
                [
                    linear_to_srgb(out_lin[0].clamp(0.0, 1.0)),
                    linear_to_srgb(out_lin[1].clamp(0.0, 1.0)),
                    linear_to_srgb(out_lin[2].clamp(0.0, 1.0)),
                    px[3],
                ]
            });
        }

        // =====================================================================
        // Color Correction (42 nodes)
        // =====================================================================
        "lumetri-basic" => {
            let exp_mul = 2.0_f32.powf(num(p, "exposure", 0.0) as f32);
            let contrast = (1.0 + num(p, "contrast", 0.0) / 100.0).max(0.0) as f32;
            let highlights = (num(p, "highlights", 0.0) / 100.0) as f32;
            let shadows = (num(p, "shadows", 0.0) / 100.0) as f32;
            let temp = (num(p, "temperature", 0.0) / 100.0) as f32;
            let tint = (num(p, "tint", 0.0) / 100.0) as f32;
            let vib = (num(p, "vibrance", 0.0) / 100.0) as f32;
            let sat = (num(p, "saturation", 100.0) / 100.0).max(0.0) as f32;
            let vignette = num(p, "vignette", 0.0) as f32;
            let w = frame.width.max(1) as f32;
            let h = frame.height.max(1) as f32;
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let px = rgba_u8_to_f(src.get_pixel(x, y));
                // Linear exposure + white balance
                let mut r = srgb_to_linear(px[0]) * exp_mul * (1.0 + temp * 0.25);
                let mut g = srgb_to_linear(px[1]) * exp_mul * (1.0 - tint * 0.18);
                let mut b = srgb_to_linear(px[2]) * exp_mul * (1.0 - temp * 0.25);

                r = linear_to_srgb(r.clamp(0.0, 1.0));
                g = linear_to_srgb(g.clamp(0.0, 1.0));
                b = linear_to_srgb(b.clamp(0.0, 1.0));

                // Tonal highlight/shadow masks
                let l0 = luma_709(r, g, b);
                let sh_w = (1.0 - l0).powi(2);
                let hi_w = l0 * l0;
                let lift = shadows * 0.35 * sh_w + highlights * 0.35 * hi_w;
                r = ((r + lift - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                g = ((g + lift - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                b = ((b + lift - 0.5) * contrast + 0.5).clamp(0.0, 1.0);

                // Skin-aware vibrance + Rec.709 saturation
                let l = luma_709(r, g, b);
                let cur_sat = r.max(g).max(b) - r.min(g).min(b);
                let skin_guard = if r > g && g > b { 0.55 } else { 1.0 };
                let eff_sat = (sat + vib * skin_guard * (1.0 - cur_sat)).max(0.0);
                r = l + (r - l) * eff_sat;
                g = l + (g - l) * eff_sat;
                b = l + (b - l) * eff_sat;

                if vignette.abs() > 1e-4 {
                    let dx = (x as f32 / w - 0.5) * 2.0;
                    let dy = (y as f32 / h - 0.5) * 2.0;
                    let dist2 = (dx * dx + dy * dy).min(2.0) * 0.5;
                    let vm = (1.0 + vignette * 0.25 * dist2).clamp(0.0, 2.0);
                    r *= vm;
                    g *= vm;
                    b *= vm;
                }
                rgba_f_to_u8([
                    r.clamp(0.0, 1.0),
                    g.clamp(0.0, 1.0),
                    b.clamp(0.0, 1.0),
                    px[3],
                ])
            });
        }

        "curves" => {
            let lift = (num(p, "lift", 0.0) as f32).clamp(-0.5, 0.5);
            let gamma = (num(p, "gamma", 1.0) as f32).clamp(0.2, 4.0);
            let gain = (num(p, "gain", num(p, "amount", 1.0)) as f32).clamp(0.2, 4.0);
            let s_contrast =
                (num(p, "s_contrast", num(p, "contrast", 0.0) / 100.0) as f32).clamp(-1.0, 1.0);
            let inv_g = 1.0 / gamma;
            let master_pts = parse_curve_points(p, "points").unwrap_or_else(|| {
                let eval_pt = |x: f32| -> f32 {
                    let base = (x * gain + lift).clamp(0.0, 1.0).powf(inv_g);
                    let s = s_contrast * 0.22;
                    (base - s * (base * TAU).sin() / TAU).clamp(0.0, 1.0)
                };
                vec![
                    (0.0, eval_pt(0.0)),
                    (0.25, eval_pt(0.25)),
                    (0.5, eval_pt(0.5)),
                    (0.75, eval_pt(0.75)),
                    (1.0, eval_pt(1.0)),
                ]
            });
            let r_pts = parse_curve_points(p, "r_points");
            let g_pts = parse_curve_points(p, "g_points");
            let b_pts = parse_curve_points(p, "b_points");

            // Precompute 256-entry monotone cubic Hermite LUTs per channel
            let mut lut_r = [0u8; 256];
            let mut lut_g = [0u8; 256];
            let mut lut_b = [0u8; 256];
            for i in 0..256 {
                let x = i as f32 / 255.0;
                let xm = eval_monotone_cubic_spline(&master_pts, x);
                let rv = r_pts
                    .as_deref()
                    .map_or(xm, |pts| eval_monotone_cubic_spline(pts, xm));
                let gv = g_pts
                    .as_deref()
                    .map_or(xm, |pts| eval_monotone_cubic_spline(pts, xm));
                let bv = b_pts
                    .as_deref()
                    .map_or(xm, |pts| eval_monotone_cubic_spline(pts, xm));
                lut_r[i] = (rv.clamp(0.0, 1.0) * 255.0).round() as u8;
                lut_g[i] = (gv.clamp(0.0, 1.0) * 255.0).round() as u8;
                lut_b[i] = (bv.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            use rayon::prelude::*;
            frame
                .data
                .as_chunks_mut::<4>()
                .0
                .par_iter_mut()
                .for_each(|px| {
                    px[0] = lut_r[px[0] as usize];
                    px[1] = lut_g[px[1] as usize];
                    px[2] = lut_b[px[2] as usize];
                });
        }

        "levels" => {
            let black_in = (num(p, "in_black", num(p, "black_in", 0.0)) as f32).clamp(0.0, 0.95);
            let white_in =
                (num(p, "in_white", num(p, "white_in", 1.0)) as f32).clamp(black_in + 0.01, 1.0);
            let gamma = (num(p, "gamma", num(p, "amount", 1.0)) as f32).clamp(0.1, 10.0);
            let black_out = (num(p, "out_black", num(p, "black_out", 0.0)) as f32).clamp(0.0, 1.0);
            let white_out = (num(p, "out_white", num(p, "white_out", 1.0)) as f32).clamp(0.0, 1.0);
            let inv_span = 1.0 / (white_in - black_in).max(1e-4);
            let inv_gamma = 1.0 / gamma;

            map_pixels_par(frame, |px| {
                let map = |v: f32| {
                    let n = ((v - black_in) * inv_span).clamp(0.0, 1.0).powf(inv_gamma);
                    lerp(black_out, white_out, n).clamp(0.0, 1.0)
                };
                [map(px[0]), map(px[1]), map(px[2]), px[3]]
            });
        }

        "levels-individual" => {
            let ch_params = |prefix: &str| {
                let bi = (num(
                    p,
                    &format!("{prefix}_in_black"),
                    num(p, &format!("{prefix}_black_in"), 0.0),
                ) as f32)
                    .clamp(0.0, 0.95);
                let wi = (num(
                    p,
                    &format!("{prefix}_in_white"),
                    num(p, &format!("{prefix}_white_in"), 1.0),
                ) as f32)
                    .clamp(bi + 0.01, 1.0);
                let gm = (num(p, &format!("{prefix}_gamma"), num(p, "amount", 1.0)) as f32)
                    .clamp(0.1, 10.0);
                let bo = (num(
                    p,
                    &format!("{prefix}_out_black"),
                    num(p, &format!("{prefix}_black_out"), 0.0),
                ) as f32)
                    .clamp(0.0, 1.0);
                let wo = (num(
                    p,
                    &format!("{prefix}_out_white"),
                    num(p, &format!("{prefix}_white_out"), 1.0),
                ) as f32)
                    .clamp(0.0, 1.0);
                (bi, 1.0 / (wi - bi).max(1e-4), 1.0 / gm, bo, wo)
            };
            let rp = ch_params("r");
            let gp = ch_params("g");
            let bp = ch_params("b");
            let apply_ch = |v: f32, pr: (f32, f32, f32, f32, f32)| {
                let n = ((v - pr.0) * pr.1).clamp(0.0, 1.0).powf(pr.2);
                lerp(pr.3, pr.4, n).clamp(0.0, 1.0)
            };
            map_pixels_par(frame, |px| {
                [
                    apply_ch(px[0], rp),
                    apply_ch(px[1], gp),
                    apply_ch(px[2], bp),
                    px[3],
                ]
            });
        }

        "exposure" => {
            let stops = num(p, "exposure", num(p, "amount", 0.0)) as f32;
            let mul = 2.0_f32.powf(stops);
            let offset = num(p, "offset", 0.0) as f32;
            let gamma = (num(p, "gamma", 1.0) as f32).clamp(0.1, 6.0);
            map_pixels_par(frame, |px| {
                let map = |v: f32| {
                    let lin = (srgb_to_linear(v) * mul + offset)
                        .max(0.0)
                        .powf(1.0 / gamma);
                    linear_to_srgb(lin.clamp(0.0, 1.0))
                };
                [map(px[0]), map(px[1]), map(px[2]), px[3]]
            });
        }

        "brightness" => {
            let amt = num(p, "amount", 1.0) as f32;
            map_pixels_par(frame, |px| {
                [
                    (px[0] * amt).clamp(0.0, 1.0),
                    (px[1] * amt).clamp(0.0, 1.0),
                    (px[2] * amt).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "brightness-contrast" => {
            let bright =
                (num(p, "brightness", (num(p, "amount", 1.0) - 1.0) * 100.0) / 100.0) as f32;
            let contrast = (1.0 + num(p, "contrast", 0.0) / 100.0).max(0.0) as f32;
            map_pixels_par(frame, |px| {
                let map = |v: f32| ((v + bright - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
                [map(px[0]), map(px[1]), map(px[2]), px[3]]
            });
        }

        "saturate" => {
            let sat = (num(p, "saturation", num(p, "amount", 1.0)) as f32).max(0.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                [
                    (l + (px[0] - l) * sat).clamp(0.0, 1.0),
                    (l + (px[1] - l) * sat).clamp(0.0, 1.0),
                    (l + (px[2] - l) * sat).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "vibrance" => {
            let vib = (num(p, "vibrance", num(p, "amount", 0.35)) as f32).clamp(-2.0, 2.0);
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let cur_sat = px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);
                let skin_protect = if px[0] > px[1] && px[1] > px[2] {
                    0.5
                } else {
                    1.0
                };
                let eff = (sat + vib * skin_protect * (1.0 - cur_sat)).max(0.0);
                [
                    (l + (px[0] - l) * eff).clamp(0.0, 1.0),
                    (l + (px[1] - l) * eff).clamp(0.0, 1.0),
                    (l + (px[2] - l) * eff).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "hue-saturation" => {
            let hue_shift = (num(p, "hue_deg", num(p, "hue", num(p, "angle", 0.0))) as f32) / 360.0;
            let sat_scale = (num(p, "saturation", 1.0) as f32).max(0.0);
            let light_shift = (num(p, "lightness", 0.0) as f32).clamp(-1.0, 1.0);
            let colorize = bool_param_val(p, "colorize", false);
            map_pixels_par(frame, |px| {
                let [h, s, l] = rgb_to_hsl(px[0], px[1], px[2]);
                let nh = if colorize {
                    hue_shift.rem_euclid(1.0)
                } else {
                    (h + hue_shift).rem_euclid(1.0)
                };
                let ns = if colorize {
                    (0.5 * sat_scale).clamp(0.0, 1.0)
                } else {
                    (s * sat_scale).clamp(0.0, 1.0)
                };
                let nl = (l + light_shift).clamp(0.0, 1.0);
                let [r, g, b] = hsl_to_rgb(nh, ns, nl);
                [r, g, b, px[3]]
            });
        }

        "color-balance" => {
            let sh = [
                num(p, "shadows_r", num(p, "shadow_r", 0.0)) as f32 / 100.0,
                num(p, "shadows_g", num(p, "shadow_g", 0.0)) as f32 / 100.0,
                num(p, "shadows_b", num(p, "shadow_b", 0.0)) as f32 / 100.0,
            ];
            let md = [
                num(
                    p,
                    "midtones_r",
                    num(p, "midtone_r", (num(p, "amount", 1.0) - 1.0) * 20.0),
                ) as f32
                    / 100.0,
                num(p, "midtones_g", num(p, "midtone_g", 0.0)) as f32 / 100.0,
                num(
                    p,
                    "midtones_b",
                    num(p, "midtone_b", -(num(p, "amount", 1.0) - 1.0) * 20.0),
                ) as f32
                    / 100.0,
            ];
            let hi = [
                num(p, "highlights_r", num(p, "highlight_r", 0.0)) as f32 / 100.0,
                num(p, "highlights_g", num(p, "highlight_g", 0.0)) as f32 / 100.0,
                num(p, "highlights_b", num(p, "highlight_b", 0.0)) as f32 / 100.0,
            ];
            let preserve_luma = bool_param_val(p, "preserve_luminosity", true);
            map_pixels_par(frame, |px| {
                let l0 = luma_709(px[0], px[1], px[2]);
                let w_sh = (1.0 - smoothstep(0.0, 0.6, l0)).powi(2);
                let w_hi = smoothstep(0.4, 1.0, l0).powi(2);
                let w_md = (1.0 - w_sh - w_hi).max(0.0);
                let mut r = (px[0] + sh[0] * w_sh + md[0] * w_md + hi[0] * w_hi).clamp(0.0, 1.0);
                let mut g = (px[1] + sh[1] * w_sh + md[1] * w_md + hi[1] * w_hi).clamp(0.0, 1.0);
                let mut b = (px[2] + sh[2] * w_sh + md[2] * w_md + hi[2] * w_hi).clamp(0.0, 1.0);
                if preserve_luma {
                    let l1 = luma_709(r, g, b).max(1e-5);
                    let ratio = (l0 / l1).clamp(0.25, 4.0);
                    r = (r * ratio).clamp(0.0, 1.0);
                    g = (g * ratio).clamp(0.0, 1.0);
                    b = (b * ratio).clamp(0.0, 1.0);
                }
                [r, g, b, px[3]]
            });
        }

        "color-balance-hls" => {
            let hue = (num(p, "hue", 0.0) as f32) / 360.0;
            let light = (num(p, "lightness", num(p, "contrast", 0.0) * 0.5) as f32) / 100.0;
            let sat = (num(p, "saturation", 1.0) as f32).max(0.0);
            map_pixels_par(frame, |px| {
                let [h, s, l] = rgb_to_hsl(px[0], px[1], px[2]);
                let [r, g, b] = hsl_to_rgb(
                    (h + hue).rem_euclid(1.0),
                    (s * sat).clamp(0.0, 1.0),
                    (l + light).clamp(0.0, 1.0),
                );
                [r, g, b, px[3]]
            });
        }

        "selective-color" => {
            // 6-sector CMYK subtractive selective adjustment
            let target_sector = str_param(p, "target", "reds");
            let cyan = (num(p, "cyan", 0.0) as f32 / 100.0).clamp(-1.0, 1.0);
            let magenta = (num(p, "magenta", 0.0) as f32 / 100.0).clamp(-1.0, 1.0);
            let yellow =
                (num(p, "yellow", num(p, "contrast", 0.0) * 0.5) as f32 / 100.0).clamp(-1.0, 1.0);
            let black = (num(p, "black", 0.0) as f32 / 100.0).clamp(-1.0, 1.0);
            map_pixels_par(frame, |px| {
                let (r, g, b) = (px[0], px[1], px[2]);
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let med_c = r + g + b - max_c - min_c;
                let w = match target_sector {
                    "yellows" => (r.min(g) - b).max(0.0),
                    "greens" => (g - r.max(b)).max(0.0),
                    "cyans" => (g.min(b) - r).max(0.0),
                    "blues" => (b - r.max(g)).max(0.0),
                    "magentas" => (r.min(b) - g).max(0.0),
                    "whites" => (min_c - 0.5).max(0.0) * 2.0,
                    "blacks" => (0.5 - max_c).max(0.0) * 2.0,
                    "neutrals" => 1.0 - (max_c - min_c),
                    _ => (r - med_c).max(0.0), // reds
                };
                let nr = (r - w * (cyan + black) * 0.5).clamp(0.0, 1.0);
                let ng = (g - w * (magenta + black) * 0.5).clamp(0.0, 1.0);
                let nb = (b - w * (yellow + black) * 0.5).clamp(0.0, 1.0);
                [nr, ng, nb, px[3]]
            });
        }

        "photo-filter" => {
            let filter_rgb = match str_param(p, "filter", "warming-85") {
                "cooling-80" => [0.0, 0.427, 1.0],
                "cooling-82" => [0.0, 0.71, 1.0],
                "warming-81" => [0.922, 0.694, 0.075],
                "sepia" => [0.675, 0.478, 0.2],
                "emerald" => [0.0, 0.757, 0.298],
                custom if custom.starts_with('#') => parse_hex_rgb(custom),
                _ => [0.925, 0.541, 0.0], // Wratten 85 warming filter
            };
            let density = (num(p, "density", num(p, "amount", 0.25)) as f32).clamp(0.0, 1.0);
            let preserve_luma = bool_param_val(p, "preserve_luminosity", true);
            map_pixels_par(frame, |px| {
                let l0 = luma_709(px[0], px[1], px[2]);
                let mut r = lerp(px[0], px[0] * filter_rgb[0], density);
                let mut g = lerp(px[1], px[1] * filter_rgb[1], density);
                let mut b = lerp(px[2], px[2] * filter_rgb[2], density);
                if preserve_luma {
                    let l1 = luma_709(r, g, b).max(1e-5);
                    let scale = (l0 / l1).clamp(0.0, 4.0);
                    r = (r * scale).clamp(0.0, 1.0);
                    g = (g * scale).clamp(0.0, 1.0);
                    b = (b * scale).clamp(0.0, 1.0);
                }
                [r, g, b, px[3]]
            });
        }

        "tint" => {
            let black_c = parse_hex_rgb(str_param(
                p,
                "map_black",
                str_param(p, "black_color", "#0A0F1E"),
            ));
            let white_c = parse_hex_rgb(str_param(
                p,
                "map_white",
                str_param(p, "white_color", "#F5E6D3"),
            ));
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                [
                    lerp(px[0], lerp(black_c[0], white_c[0], l), amt).clamp(0.0, 1.0),
                    lerp(px[1], lerp(black_c[1], white_c[1], l), amt).clamp(0.0, 1.0),
                    lerp(px[2], lerp(black_c[2], white_c[2], l), amt).clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "tritone" => {
            let sh = parse_hex_rgb(str_param(p, "shadows", "#0F172A"));
            let md = parse_hex_rgb(str_param(p, "midtones", "#B45309"));
            let hi = parse_hex_rgb(str_param(p, "highlights", "#FEF3C7"));
            let blend = (num(p, "blend", num(p, "amount", 1.0)) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]).clamp(0.0, 1.0);
                let mapped = if l < 0.5 {
                    let u = l * 2.0;
                    [
                        lerp(sh[0], md[0], u),
                        lerp(sh[1], md[1], u),
                        lerp(sh[2], md[2], u),
                    ]
                } else {
                    let u = (l - 0.5) * 2.0;
                    [
                        lerp(md[0], hi[0], u),
                        lerp(md[1], hi[1], u),
                        lerp(md[2], hi[2], u),
                    ]
                };
                [
                    lerp(px[0], mapped[0], blend),
                    lerp(px[1], mapped[1], blend),
                    lerp(px[2], mapped[2], blend),
                    px[3],
                ]
            });
        }

        "colorama" => {
            let phase = (num(p, "phase_shift", t * 30.0) as f32) / 360.0;
            let cycles = (num(p, "cycles", 1.0) as f32).clamp(0.25, 8.0);
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let palette: &[[f32; 3]] = match str_param(p, "palette", "rainbow") {
                "fire" => &[
                    [0.04, 0.0, 0.02],
                    [0.65, 0.05, 0.0],
                    [0.98, 0.45, 0.02],
                    [1.0, 0.92, 0.35],
                    [1.0, 1.0, 1.0],
                ],
                "ocean" => &[
                    [0.01, 0.06, 0.18],
                    [0.02, 0.32, 0.55],
                    [0.08, 0.72, 0.78],
                    [0.82, 0.97, 0.99],
                ],
                "solarize" => &[
                    [0.0, 0.0, 0.0],
                    [0.95, 0.25, 0.15],
                    [1.0, 0.95, 0.85],
                    [0.15, 0.45, 0.95],
                    [0.0, 0.0, 0.0],
                ],
                _ => &[
                    [0.92, 0.15, 0.22],
                    [0.98, 0.65, 0.08],
                    [0.18, 0.82, 0.36],
                    [0.08, 0.65, 0.95],
                    [0.58, 0.22, 0.92],
                    [0.92, 0.15, 0.22],
                ],
            };
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let c = sample_palette(palette, l * cycles + phase);
                [
                    lerp(px[0], c[0], amt),
                    lerp(px[1], c[1], amt),
                    lerp(px[2], c[2], amt),
                    px[3],
                ]
            });
        }

        "black-white" => {
            // 6-color-band monochrome channel mixer
            let w_r = num(p, "reds", 0.40) as f32;
            let w_y = num(p, "yellows", 0.60) as f32;
            let w_g = num(p, "greens", 0.40) as f32;
            let w_c = num(p, "cyans", 0.60) as f32;
            let w_b = num(p, "blues", 0.20) as f32;
            let w_m = num(p, "magentas", 0.80) as f32;
            map_pixels_par(frame, |px| {
                let [h, s, _] = rgb_to_hsl(px[0], px[1], px[2]);
                let base = luma_709(px[0], px[1], px[2]);
                let sector = (h * 6.0).rem_euclid(6.0);
                let weights = [w_r, w_y, w_g, w_c, w_b, w_m];
                let i0 = sector.floor() as usize % 6;
                let i1 = (i0 + 1) % 6;
                let f = sector.fract();
                let band_w = lerp(weights[i0], weights[i1], f);
                let gray = (base + (band_w - 0.5) * s * 0.45).clamp(0.0, 1.0);
                [gray, gray, gray, px[3]]
            });
        }

        "invert" => {
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let channel = str_param(p, "channel", "rgb");
            map_pixels_par(frame, |px| {
                let mut inv = px;
                match channel {
                    "r" => inv[0] = 1.0 - px[0],
                    "g" => inv[1] = 1.0 - px[1],
                    "b" => inv[2] = 1.0 - px[2],
                    "alpha" => inv[3] = 1.0 - px[3],
                    "hls" => {
                        let [h, s, l] = rgb_to_hsl(px[0], px[1], px[2]);
                        let [r, g, b] = hsl_to_rgb((h + 0.5).rem_euclid(1.0), s, 1.0 - l);
                        inv = [r, g, b, px[3]];
                    }
                    _ => {
                        inv[0] = 1.0 - px[0];
                        inv[1] = 1.0 - px[1];
                        inv[2] = 1.0 - px[2];
                    }
                }
                [
                    lerp(px[0], inv[0], amt),
                    lerp(px[1], inv[1], amt),
                    lerp(px[2], inv[2], amt),
                    lerp(px[3], inv[3], amt),
                ]
            });
        }

        "posterize" => {
            let levels = (num(p, "levels", 6.0) as f32).clamp(2.0, 64.0).round();
            let step = levels - 1.0;
            map_pixels_par(frame, |px| {
                [
                    (px[0] * step).round() / step,
                    (px[1] * step).round() / step,
                    (px[2] * step).round() / step,
                    px[3],
                ]
            });
        }

        "threshold" => {
            let thr = (num(p, "threshold", num(p, "level", 0.5)) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let v = if luma_709(px[0], px[1], px[2]) >= thr {
                    1.0
                } else {
                    0.0
                };
                [v, v, v, px[3]]
            });
        }

        "cc-threshold" => {
            let thr = (num(p, "threshold", 0.5) as f32).clamp(0.0, 1.0);
            let soft = (num(p, "softness", 0.04) as f32).clamp(0.001, 0.5);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]);
                let v = smoothstep(thr - soft, thr + soft, l);
                [v, v, v, px[3]]
            });
        }

        "cc-threshold-rgb" => {
            let tr = (num(p, "r_threshold", 0.5) as f32).clamp(0.0, 1.0);
            let tg = (num(p, "g_threshold", 0.5) as f32).clamp(0.0, 1.0);
            let tb = (num(p, "b_threshold", 0.5) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    if px[0] >= tr { 1.0 } else { 0.0 },
                    if px[1] >= tg { 1.0 } else { 0.0 },
                    if px[2] >= tb { 1.0 } else { 0.0 },
                    px[3],
                ]
            });
        }

        "cc-toner" => {
            // 5-stop Pentone tonal colorizer
            let stops = [
                parse_hex_rgb(str_param(p, "shadows", "#081226")),
                parse_hex_rgb(str_param(p, "darktones", "#1E3A5F")),
                parse_hex_rgb(str_param(p, "midtones", "#64748B")),
                parse_hex_rgb(str_param(p, "brights", "#E2B887")),
                parse_hex_rgb(str_param(p, "highlights", "#FFFBEB")),
            ];
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]).clamp(0.0, 1.0);
                let c = sample_palette(&stops, l * 0.999);
                [
                    lerp(px[0], c[0], amt),
                    lerp(px[1], c[1], amt),
                    lerp(px[2], c[2], amt),
                    px[3],
                ]
            });
        }

        "cc-color-offset" => {
            let ro = num(p, "r_offset", (num(p, "amount", 1.0) - 1.0) * 0.25) as f32;
            let go = num(p, "g_offset", 0.0) as f32;
            let bo = num(p, "b_offset", -(num(p, "amount", 1.0) - 1.0) * 0.25) as f32;
            let wrap = bool_param_val(p, "wrap", false);
            map_pixels_par(frame, |px| {
                let adj = |v: f32, off: f32| {
                    if wrap {
                        (v + off).rem_euclid(1.0)
                    } else {
                        (v + off).clamp(0.0, 1.0)
                    }
                };
                [adj(px[0], ro), adj(px[1], go), adj(px[2], bo), px[3]]
            });
        }

        "cc-color-neutralizer" => {
            // Gray-world cast neutralizer across frame mean RGB
            let mut sum = [0.0_f64; 3];
            let count = (frame.width as usize * frame.height as usize).max(1) as f64;
            for px in frame.data.as_chunks::<4>().0 {
                sum[0] += px[0] as f64 / 255.0;
                sum[1] += px[1] as f64 / 255.0;
                sum[2] += px[2] as f64 / 255.0;
            }
            let mean = [
                (sum[0] / count) as f32,
                (sum[1] / count) as f32,
                (sum[2] / count) as f32,
            ];
            let avg_gray = (mean[0] + mean[1] + mean[2]) / 3.0;
            let gains = [
                (avg_gray / mean[0].max(0.05)).clamp(0.5, 2.0),
                (avg_gray / mean[1].max(0.05)).clamp(0.5, 2.0),
                (avg_gray / mean[2].max(0.05)).clamp(0.5, 2.0),
            ];
            let amt = (num(p, "amount", 0.85) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], (px[0] * gains[0]).clamp(0.0, 1.0), amt),
                    lerp(px[1], (px[1] * gains[1]).clamp(0.0, 1.0), amt),
                    lerp(px[2], (px[2] * gains[2]).clamp(0.0, 1.0), amt),
                    px[3],
                ]
            });
        }

        "cc-overbrights" => {
            let ceiling = (num(p, "ceiling", 0.88) as f32).clamp(0.3, 0.99);
            let knee = (num(p, "knee", 0.12) as f32).clamp(0.01, 0.4);
            map_pixels_par(frame, |px| {
                let compress = |v: f32| {
                    if v <= ceiling {
                        v
                    } else {
                        let excess = v - ceiling;
                        ceiling + knee * (1.0 - (-excess / knee).exp())
                    }
                    .clamp(0.0, 1.0)
                };
                [compress(px[0]), compress(px[1]), compress(px[2]), px[3]]
            });
        }

        "gamma-pedestal-gain" => {
            let pedestal = (num(p, "pedestal", 0.0) as f32).clamp(-0.5, 0.5);
            let gain = (num(p, "gain", num(p, "amount", 1.0)) as f32).clamp(0.1, 4.0);
            let gamma = (num(p, "gamma", 1.0) as f32).clamp(0.1, 5.0);
            let inv_g = 1.0 / gamma;
            map_pixels_par(frame, |px| {
                let m = |v: f32| (v * gain + pedestal).clamp(0.0, 1.0).powf(inv_g);
                [m(px[0]), m(px[1]), m(px[2]), px[3]]
            });
        }

        "auto-levels" | "auto-levels-temporal" => {
            let mut hist = [[0u32; 256]; 3];
            let mut total = 0u32;
            let is_temporal = slug.ends_with("-temporal");
            let accumulate_rgb =
                |f: &RgbaFrame, wt: u32, hist: &mut [[u32; 256]; 3], tot: &mut u32| {
                    for px in f.data.as_chunks::<4>().0 {
                        hist[0][px[0] as usize] += wt;
                        hist[1][px[1] as usize] += wt;
                        hist[2][px[2] as usize] += wt;
                    }
                    *tot += f.width * f.height * wt;
                };
            if is_temporal && let Some(sampler) = sample_frame_at {
                // Gaussian-weighted temporal window [-2, -1, 0, +1, +2] suppresses exposure flicker
                let dt = num(p, "frame_step", 1.0 / 30.0)
                    .abs()
                    .clamp(1.0 / 120.0, 0.5);
                let taps: [(f64, u32); 5] = [(-2.0, 1), (-1.0, 2), (0.0, 4), (1.0, 2), (2.0, 1)];
                for (k, wt) in taps {
                    if k == 0.0 {
                        accumulate_rgb(frame, wt, &mut hist, &mut total);
                    } else {
                        let tau = (t + k * dt).clamp(0.0, max_t);
                        if (tau - t).abs() <= 1e-5 {
                            accumulate_rgb(frame, wt, &mut hist, &mut total);
                        } else {
                            let nbr = sampler(tau);
                            accumulate_rgb(&nbr, wt, &mut hist, &mut total);
                        }
                    }
                }
            } else {
                accumulate_rgb(frame, 1, &mut hist, &mut total);
            }
            let clip = (num(p, "clip", 0.005) as f32).clamp(0.0, 0.1);
            let temporal_damp = if is_temporal && sample_frame_at.is_none() {
                0.75_f32
            } else {
                1.0_f32
            };
            let blend = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0) * temporal_damp;
            let bounds = [
                histogram_percentiles(&hist[0], total, clip, clip),
                histogram_percentiles(&hist[1], total, clip, clip),
                histogram_percentiles(&hist[2], total, clip, clip),
            ];
            map_pixels_par(frame, |px| {
                let mut out = [0.0_f32; 3];
                for c in 0..3 {
                    let (lo, hi) = bounds[c];
                    let stretched = ((px[c] - lo) / (hi - lo).max(0.02)).clamp(0.0, 1.0);
                    out[c] = lerp(px[c], stretched, blend);
                }
                [out[0], out[1], out[2], px[3]]
            });
        }

        "auto-contrast" | "auto-contrast-temporal" => {
            let mut hist = [0u32; 256];
            let mut total = 0u32;
            let is_temporal = slug.ends_with("-temporal");
            let accumulate_luma = |f: &RgbaFrame, wt: u32, hist: &mut [u32; 256], tot: &mut u32| {
                for px in f.data.as_chunks::<4>().0 {
                    let l = luma_709(
                        px[0] as f32 / 255.0,
                        px[1] as f32 / 255.0,
                        px[2] as f32 / 255.0,
                    );
                    hist[(l.clamp(0.0, 1.0) * 255.0).round() as usize] += wt;
                }
                *tot += f.width * f.height * wt;
            };
            if is_temporal && let Some(sampler) = sample_frame_at {
                let dt = num(p, "frame_step", 1.0 / 30.0)
                    .abs()
                    .clamp(1.0 / 120.0, 0.5);
                let taps: [(f64, u32); 5] = [(-2.0, 1), (-1.0, 2), (0.0, 4), (1.0, 2), (2.0, 1)];
                for (k, wt) in taps {
                    if k == 0.0 {
                        accumulate_luma(frame, wt, &mut hist, &mut total);
                    } else {
                        let tau = (t + k * dt).clamp(0.0, max_t);
                        if (tau - t).abs() <= 1e-5 {
                            accumulate_luma(frame, wt, &mut hist, &mut total);
                        } else {
                            let nbr = sampler(tau);
                            accumulate_luma(&nbr, wt, &mut hist, &mut total);
                        }
                    }
                }
            } else {
                accumulate_luma(frame, 1, &mut hist, &mut total);
            }
            let clip = (num(p, "clip", 0.005) as f32).clamp(0.0, 0.1);
            let (lo, hi) = histogram_percentiles(&hist, total, clip, clip);
            let damp = if is_temporal && sample_frame_at.is_none() {
                0.78
            } else {
                1.0
            };
            let blend = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0) * damp;
            let inv_span = 1.0 / (hi - lo).max(0.02);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], ((px[0] - lo) * inv_span).clamp(0.0, 1.0), blend),
                    lerp(px[1], ((px[1] - lo) * inv_span).clamp(0.0, 1.0), blend),
                    lerp(px[2], ((px[2] - lo) * inv_span).clamp(0.0, 1.0), blend),
                    px[3],
                ]
            });
        }

        "auto-color" | "auto-color-temporal" => {
            let mut hist = [[0u32; 256]; 3];
            let mut sum = [0.0_f64; 3];
            let mut total = 0u32;
            let is_temporal = slug.ends_with("-temporal");
            let accumulate_color = |f: &RgbaFrame,
                                    wt: u32,
                                    hist: &mut [[u32; 256]; 3],
                                    sum: &mut [f64; 3],
                                    tot: &mut u32| {
                let wf64 = wt as f64;
                for px in f.data.as_chunks::<4>().0 {
                    hist[0][px[0] as usize] += wt;
                    hist[1][px[1] as usize] += wt;
                    hist[2][px[2] as usize] += wt;
                    sum[0] += (px[0] as f64 / 255.0) * wf64;
                    sum[1] += (px[1] as f64 / 255.0) * wf64;
                    sum[2] += (px[2] as f64 / 255.0) * wf64;
                }
                *tot += f.width * f.height * wt;
            };
            if is_temporal && let Some(sampler) = sample_frame_at {
                let dt = num(p, "frame_step", 1.0 / 30.0)
                    .abs()
                    .clamp(1.0 / 120.0, 0.5);
                let taps: [(f64, u32); 5] = [(-2.0, 1), (-1.0, 2), (0.0, 4), (1.0, 2), (2.0, 1)];
                for (k, wt) in taps {
                    if k == 0.0 {
                        accumulate_color(frame, wt, &mut hist, &mut sum, &mut total);
                    } else {
                        let tau = (t + k * dt).clamp(0.0, max_t);
                        if (tau - t).abs() <= 1e-5 {
                            accumulate_color(frame, wt, &mut hist, &mut sum, &mut total);
                        } else {
                            let nbr = sampler(tau);
                            accumulate_color(&nbr, wt, &mut hist, &mut sum, &mut total);
                        }
                    }
                }
            } else {
                accumulate_color(frame, 1, &mut hist, &mut sum, &mut total);
            }
            let count = (total as f64).max(1.0);
            let mean = [
                (sum[0] / count) as f32,
                (sum[1] / count) as f32,
                (sum[2] / count) as f32,
            ];
            let mid = (mean[0] + mean[1] + mean[2]) / 3.0;
            let wb = [
                (mid / mean[0].max(0.05)).clamp(0.7, 1.4),
                (mid / mean[1].max(0.05)).clamp(0.7, 1.4),
                (mid / mean[2].max(0.05)).clamp(0.7, 1.4),
            ];
            let clip = (num(p, "clip", 0.005) as f32).clamp(0.0, 0.1);
            let bounds = [
                histogram_percentiles(&hist[0], total, clip, clip),
                histogram_percentiles(&hist[1], total, clip, clip),
                histogram_percentiles(&hist[2], total, clip, clip),
            ];
            let damp = if is_temporal && sample_frame_at.is_none() {
                0.72
            } else {
                1.0
            };
            let blend = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0) * damp;
            map_pixels_par(frame, |px| {
                let mut out = [0.0_f32; 3];
                for c in 0..3 {
                    let (lo, hi) = bounds[c];
                    let norm = ((px[c] - lo) / (hi - lo).max(0.02)).clamp(0.0, 1.0);
                    let balanced = (norm * wb[c]).clamp(0.0, 1.0);
                    out[c] = lerp(px[c], balanced, blend);
                }
                [out[0], out[1], out[2], px[3]]
            });
        }

        "equalize" => {
            let mut hist = [0u32; 256];
            let total = (frame.width * frame.height).max(1);
            for px in frame.data.as_chunks::<4>().0 {
                let l = luma_709(
                    px[0] as f32 / 255.0,
                    px[1] as f32 / 255.0,
                    px[2] as f32 / 255.0,
                );
                hist[(l.clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
            }
            let mut cdf = [0.0_f32; 256];
            let mut acc = 0u32;
            let mut cdf_min = None;
            for i in 0..256 {
                acc += hist[i];
                if cdf_min.is_none() && acc > 0 {
                    cdf_min = Some(acc);
                }
                let cmin = cdf_min.unwrap_or(0);
                cdf[i] = ((acc.saturating_sub(cmin)) as f32
                    / (total.saturating_sub(cmin)).max(1) as f32)
                    .clamp(0.0, 1.0);
            }
            let amt = (num(p, "amount", 1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let l = luma_709(px[0], px[1], px[2]).clamp(0.0, 1.0);
                let eq_l = cdf[(l * 255.0).round() as usize];
                let scale = if l > 1e-4 {
                    (eq_l / l).clamp(0.25, 4.0)
                } else {
                    1.0
                };
                [
                    lerp(px[0], (px[0] * scale).clamp(0.0, 1.0), amt),
                    lerp(px[1], (px[1] * scale).clamp(0.0, 1.0), amt),
                    lerp(px[2], (px[2] * scale).clamp(0.0, 1.0), amt),
                    px[3],
                ]
            });
        }

        "shadow-highlight" | "shadow-highlight-temporal" => {
            // Local spatial Gaussian luminance mask to lift deep shadows & recover blown highlights.
            // For `shadow-highlight-temporal`, samples 5 Gaussian-weighted temporal neighbor frames
            // (t - 2*dt .. t + 2*dt) to compute flicker-free temporally smoothed tonal adaptation.
            let shadow_amt = (num(p, "shadow_amount", 35.0) as f32 / 100.0).clamp(0.0, 1.0);
            let high_amt = (num(p, "highlight_amount", 25.0) as f32 / 100.0).clamp(0.0, 1.0);
            let is_temporal = slug.ends_with("-temporal");
            let damp = if is_temporal && sample_frame_at.is_none() {
                0.8
            } else {
                1.0
            };
            let local_mask = if is_temporal && let Some(sampler) = sample_frame_at {
                let dt = num(p, "frame_step", 1.0 / 30.0)
                    .abs()
                    .clamp(1.0 / 120.0, 0.5);
                let taps: [(f64, f32); 5] =
                    [(-2.0, 1.0), (-1.0, 2.0), (0.0, 4.0), (1.0, 2.0), (2.0, 1.0)];
                let mut tap_frames: Vec<(Option<RgbaFrame>, f32)> = Vec::with_capacity(5);
                let mut w_total = 0.0_f32;
                for (k, wt) in taps {
                    w_total += wt;
                    if k == 0.0 {
                        tap_frames.push((None, wt));
                    } else {
                        let tau = (t + k * dt).clamp(0.0, max_t);
                        if (tau - t).abs() <= 1e-5 {
                            tap_frames.push((None, wt));
                        } else {
                            tap_frames.push((Some(sampler(tau)), wt));
                        }
                    }
                }
                let inv_w = 1.0 / w_total.max(1e-5);
                let wf = frame.width.max(1) as f32;
                let hf = frame.height.max(1) as f32;
                let mut temporal_avg =
                    RgbaFrame::new_solid(frame.width, frame.height, [0, 0, 0, 255]);
                render_xy_par(&mut temporal_avg, |x, y| {
                    let mut acc = [0.0_f32; 3];
                    for (opt_f, wt) in &tap_frames {
                        let px = match opt_f {
                            None => rgba_u8_to_f(frame.get_pixel(x, y)),
                            Some(nbr) if nbr.width == frame.width && nbr.height == frame.height => {
                                rgba_u8_to_f(nbr.get_pixel(x, y))
                            }
                            Some(nbr) => {
                                nbr.sample_bilinear_uv((x as f32 + 0.5) / wf, (y as f32 + 0.5) / hf)
                            }
                        };
                        acc[0] += px[0] * *wt;
                        acc[1] += px[1] * *wt;
                        acc[2] += px[2] * *wt;
                    }
                    rgba_f_to_u8([acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w, 1.0])
                });
                gaussian_blur_separable(&temporal_avg, 4.0)
            } else {
                gaussian_blur_separable(frame, 4.0)
            };
            let src = frame.clone();

            render_xy_par(frame, |x, y| {
                let c = rgba_u8_to_f(src.get_pixel(x, y));
                let m = rgba_u8_to_f(local_mask.get_pixel(x, y));
                let mask_l = luma_709(m[0], m[1], m[2]);
                let sh_boost = (1.0 - mask_l).powi(2) * shadow_amt * damp;
                let hi_recover = mask_l * mask_l * high_amt * damp;
                let gamma_exp = 2.0_f32.powf(hi_recover - sh_boost);
                rgba_f_to_u8([
                    c[0].powf(gamma_exp).clamp(0.0, 1.0),
                    c[1].powf(gamma_exp).clamp(0.0, 1.0),
                    c[2].powf(gamma_exp).clamp(0.0, 1.0),
                    c[3],
                ])
            });
        }

        "color-link" => {
            // Samples frame average color and blends via selected mode
            let mut sum = [0.0_f64; 3];
            let count = (frame.width as usize * frame.height as usize).max(1) as f64;
            for px in frame.data.as_chunks::<4>().0 {
                sum[0] += px[0] as f64 / 255.0;
                sum[1] += px[1] as f64 / 255.0;
                sum[2] += px[2] as f64 / 255.0;
            }
            let avg = [
                (sum[0] / count) as f32,
                (sum[1] / count) as f32,
                (sum[2] / count) as f32,
            ];
            let opacity = (num(p, "opacity", num(p, "amount", 0.5)) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], avg[0], opacity),
                    lerp(px[1], avg[1], opacity),
                    lerp(px[2], avg[2], opacity),
                    px[3],
                ]
            });
        }

        "color-stabilizer" => {
            // Anchors black/mid/white reference points to eliminate exposure/white-balance flicker
            let target_mid = num(p, "target_mid", 0.5) as f32;
            let mut sum_l = 0.0_f64;
            let count = (frame.width as usize * frame.height as usize).max(1) as f64;
            for px in frame.data.as_chunks::<4>().0 {
                sum_l += luma_709(
                    px[0] as f32 / 255.0,
                    px[1] as f32 / 255.0,
                    px[2] as f32 / 255.0,
                ) as f64;
            }
            let cur_mid = (sum_l / count) as f32;
            let gain = (target_mid / cur_mid.max(0.05)).clamp(0.5, 2.0);
            let blend = (num(p, "amount", 0.75) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                [
                    lerp(px[0], (px[0] * gain).clamp(0.0, 1.0), blend),
                    lerp(px[1], (px[1] * gain).clamp(0.0, 1.0), blend),
                    lerp(px[2], (px[2] * gain).clamp(0.0, 1.0), blend),
                    px[3],
                ]
            });
        }

        "broadcast-colors" => {
            // NTSC/PAL/Rec.709 composite YUV chroma amplitude limiter (110 IRE max composite swing)
            let max_ire = (num(p, "max_signal", 110.0) as f32 / 100.0).clamp(0.95, 1.3);
            map_pixels_par(frame, |px| {
                let [y, mut u, mut v] = rgb_to_yuv(px[0], px[1], px[2]);
                let chroma = (u * u + v * v).sqrt();
                let peak = y + chroma;
                if peak > max_ire && chroma > 1e-4 {
                    let allowed = (max_ire - y).max(0.0);
                    let scale = (allowed / chroma).clamp(0.0, 1.0);
                    u *= scale;
                    v *= scale;
                }
                let [r, g, b] = yuv_to_rgb(y.clamp(0.0, 1.0), u, v);
                [
                    r.clamp(0.0, 1.0),
                    g.clamp(0.0, 1.0),
                    b.clamp(0.0, 1.0),
                    px[3],
                ]
            });
        }

        "video-limiter" => {
            // Broadcast Rec.709 studio swing limiter [16/255, 235/255] with soft-knee rolloff
            let lo = 16.0_f32 / 255.0;
            let hi = 235.0_f32 / 255.0;
            let compress_mode = bool_param_val(p, "compress", true);
            map_pixels_par(frame, |px| {
                let map = |v: f32| {
                    if compress_mode {
                        lerp(lo, hi, v.clamp(0.0, 1.0))
                    } else {
                        v.clamp(lo, hi)
                    }
                };
                [map(px[0]), map(px[1]), map(px[2]), px[3]]
            });
        }

        "arbitrary-map" => {
            // Arbitrary periodic/wave tonal transfer table (phase-shifted sine or custom curve)
            let phase = num(p, "phase", 0.0) as f32;
            let freq = (num(p, "frequency", 1.0) as f32).clamp(0.25, 8.0);
            let amt = (num_opt(p, "amount").unwrap_or(1.0) as f32).clamp(0.0, 1.0);
            map_pixels_par(frame, |px| {
                let map = |v: f32| {
                    let wave = 0.5 - 0.5 * ((v * freq * TAU * 0.5) + phase).cos();
                    lerp(v, wave, amt).clamp(0.0, 1.0)
                };
                [map(px[0]), map(px[1]), map(px[2]), px[3]]
            });
        }

        _ => return false,
    }
    true
}
