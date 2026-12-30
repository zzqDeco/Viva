//! Embedded Apple Silicon Metal Shading Language (MSL 3.x) Compute Kernel Library & Live GPU Dispatcher.
//!
//! Provides compile-ready `.metal` shader source modules for every major GPU effect family
//! in Viva's 328-node effect graph plus live Apple Silicon `MTLCommandQueue` single- and
//! multi-pass execution via `viva_apple_sys::metal_dispatch_rgba_chain`,
//! `metal_dispatch_rgba_kernel`, and `metal_dispatch_rgba_transition_kernel`.

use crate::processor::{RgbaFrame, bool_param_val, num, parse_hex_rgb, str_param};
use crate::shaders_sim_vr_time::euler_inv_rotation_matrix;
use anyhow::{Result, bail};
use serde_json::Value;
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::OnceLock;

#[cfg(test)]
thread_local! {
    static METAL_CHAIN_DISPATCH_COUNT: Cell<usize> = const { Cell::new(0) };
    static METAL_LAST_CHAIN_PASS_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_metal_chain_metrics() {
    METAL_CHAIN_DISPATCH_COUNT.with(|c| c.set(0));
    METAL_LAST_CHAIN_PASS_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn metal_chain_metrics() -> (usize, usize) {
    (
        METAL_CHAIN_DISPATCH_COUNT.with(Cell::get),
        METAL_LAST_CHAIN_PASS_COUNT.with(Cell::get),
    )
}

/// Metadata and MSL source for one embedded Metal compute shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalKernelEntry {
    pub name: &'static str,
    pub category: &'static str,
    pub entry_point: &'static str,
    pub source: &'static str,
}

/// Shared MSL header containing color-space matrices (ACES AP0 / ACEScg / Rec.709 / Rec.2020 / P3-D65),
/// ACES 1.3 Reference Gamut Compression, sRGB & HSL transfer functions, and 2D procedural noise.
pub const METAL_COMMON_HEADER: &str = r#"#include <metal_stdlib>
using namespace metal;

constant float3 LUMA_709 = float3(0.2126f, 0.7152f, 0.0722f);

// ACEScg (AP1) <-> Linear Rec.709 / sRGB (Bradford D60 -> D65 adapted)
constant float3x3 REC709_TO_ACESCG = float3x3(
    float3(0.613097f, 0.070194f, 0.020616f),
    float3(0.339523f, 0.916354f, 0.109570f),
    float3(0.047379f, 0.013452f, 0.869815f)
);

constant float3x3 ACESCG_TO_REC709 = float3x3(
    float3( 1.705051f, -0.130256f, -0.024003f),
    float3(-0.621792f,  1.140805f, -0.128969f),
    float3(-0.083259f, -0.010548f,  1.152972f)
);

// ACES AP0 <-> ACEScg (AP1)
constant float3x3 AP0_TO_AP1 = float3x3(
    float3( 1.451439f, -0.076554f,  0.008316f),
    float3(-0.236511f,  1.176230f, -0.006032f),
    float3(-0.214929f, -0.099676f,  0.997716f)
);

constant float3x3 AP1_TO_AP0 = float3x3(
    float3(0.695452f, 0.044795f, -0.005526f),
    float3(0.140679f, 0.859671f,  0.004025f),
    float3(0.163869f, 0.095534f,  1.001501f)
);

// Linear Rec.709 <-> Display P3-D65 & Rec.2020
constant float3x3 REC709_TO_P3D65 = float3x3(
    float3(0.822462f, 0.033194f, 0.017083f),
    float3(0.177538f, 0.966806f, 0.072397f),
    float3(0.000000f, 0.000000f, 0.910520f)
);

constant float3x3 REC709_TO_REC2020 = float3x3(
    float3(0.627404f, 0.069097f, 0.016391f),
    float3(0.329283f, 0.919540f, 0.088013f),
    float3(0.043313f, 0.011362f, 0.895595f)
);

inline float3 srgb_to_linear_rgb(float3 c) {
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 0.0f), float3(2.4f));
    return select(hi, lo, c <= 0.04045f);
}

inline float3 linear_to_srgb_rgb(float3 c) {
    float3 clamped = clamp(c, 0.0f, 1.0f);
    float3 lo = clamped * 12.92f;
    float3 hi = 1.055f * pow(max(clamped, 0.0f), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, clamped <= 0.0031308f);
}

inline float3 rgb_to_hsl_f3(float3 c) {
    float mx = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float l = 0.5f * (mx + mn);
    float d = mx - mn;
    if (d < 1e-6f) {
        return float3(0.0f, 0.0f, l);
    }
    float s = (l > 0.5f) ? (d / max(2.0f - mx - mn, 1e-6f)) : (d / max(mx + mn, 1e-6f));
    float h = 0.0f;
    if (abs(mx - c.r) < 1e-6f) {
        h = ((c.g - c.b) / d + (c.g < c.b ? 6.0f : 0.0f)) / 6.0f;
    } else if (abs(mx - c.g) < 1e-6f) {
        h = ((c.b - c.r) / d + 2.0f) / 6.0f;
    } else {
        h = ((c.r - c.g) / d + 4.0f) / 6.0f;
    }
    return float3(fract(h), clamp(s, 0.0f, 1.0f), clamp(l, 0.0f, 1.0f));
}

inline float hue2rgb_f(float p, float q, float t) {
    t = fract(t);
    if (t < 1.0f / 6.0f) return p + (q - p) * 6.0f * t;
    if (t < 0.5f) return q;
    if (t < 2.0f / 3.0f) return p + (q - p) * (2.0f / 3.0f - t) * 6.0f;
    return p;
}

inline float3 hsl_to_rgb_f3(float3 hsl) {
    if (hsl.y < 1e-6f) {
        return float3(hsl.z);
    }
    float q = (hsl.z < 0.5f) ? (hsl.z * (1.0f + hsl.y)) : (hsl.z + hsl.y - hsl.z * hsl.y);
    float p = 2.0f * hsl.z - q;
    return clamp(float3(
        hue2rgb_f(p, q, hsl.x + 1.0f / 3.0f),
        hue2rgb_f(p, q, hsl.x),
        hue2rgb_f(p, q, hsl.x - 1.0f / 3.0f)
    ), 0.0f, 1.0f);
}

// ACES 1.3 Reference Gamut Compression (RGC) in ACEScg
inline float aces_rgc_compress(float dist, float lim, float thr, float pwr) {
    if (dist < thr) return dist;
    float sc = (lim - thr) / pow(pow((1.0f - thr) / (lim - thr), -pwr) - 1.0f, 1.0f / pwr);
    float nd = (dist - thr) / max(sc, 1e-5f);
    return thr + sc * nd / pow(1.0f + pow(nd, pwr), 1.0f / pwr);
}

inline float3 aces13_reference_gamut_compress(float3 ap1) {
    float ach = max(ap1.r, max(ap1.g, ap1.b));
    if (ach <= 1e-6f) return ap1;
    float3 dist = (ach - ap1) / ach;
    float3 cd = float3(
        aces_rgc_compress(dist.r, 1.147f, 0.815f, 1.2f),
        aces_rgc_compress(dist.g, 1.264f, 0.803f, 1.2f),
        aces_rgc_compress(dist.b, 1.312f, 0.880f, 1.2f)
    );
    return ach - cd * ach;
}

// Fitted ACES RRT+ODT filmic curve (Stephen Hill / Krzysztof Narkowicz) in ACEScg -> linear display
inline float3 aces_filmic_tonemap_ap1(float3 ap1) {
    float3 v = max(ap1, 0.0f);
    float3 a = v * (v + 0.0245786f) - 0.000090537f;
    float3 b = v * (0.983729f * v + 0.432951f) + 0.238081f;
    return clamp(a / max(b, 1e-6f), 0.0f, 1.0f);
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

inline float value_noise_2d(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f));
    float d = hash21(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
"#;

const KERNEL_COLOR_GRADE: &str = r#"
struct ColorGradeUniforms {
    float exposure_mul;
    float contrast;
    float saturation;
    float vibrance;
    float gamma_inv;
    float vignette;
    float aces_rgc_mix;
    float amount;
    // 0=Rec709, 1=ACES-AP0, 2=P3-D65, 3=Rec2020, 4=ACES-Filmic->Rec709, 5=ACES-Filmic->P3,
    // 6=ACES-Filmic->Rec2020, 7=ACEScg, 8=BrightnessContrast, 9=ExposureOffsetGamma,
    // 10=HueSaturation, 11=VibranceSkinProtect, 12=TintDuotone
    int color_space_mode;
};

kernel void viva_color_grade_aces(
    texture2d<float, access::read> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant ColorGradeUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
    float4 px = in_tex.read(gid);

    if (u.color_space_mode == 8) {
        float3 srgb = clamp((px.rgb + u.exposure_mul - 0.5f) * u.contrast + 0.5f, 0.0f, 1.0f);
        out_tex.write(float4(mix(px.rgb, srgb, u.amount), px.a), gid);
        return;
    }
    if (u.color_space_mode == 9) {
        float3 lin = pow(max(srgb_to_linear_rgb(px.rgb) * u.exposure_mul + u.vignette, 0.0f), float3(u.gamma_inv));
        float3 srgb = linear_to_srgb_rgb(clamp(lin, 0.0f, 1.0f));
        out_tex.write(float4(mix(px.rgb, srgb, u.amount), px.a), gid);
        return;
    }
    if (u.color_space_mode == 10) {
        float3 hsl = rgb_to_hsl_f3(px.rgb);
        bool colorize = u.aces_rgc_mix > 0.5f;
        float nh = colorize ? fract(u.exposure_mul) : fract(hsl.x + u.exposure_mul);
        float ns = colorize ? clamp(0.5f * u.saturation, 0.0f, 1.0f) : clamp(hsl.y * u.saturation, 0.0f, 1.0f);
        float nl = clamp(hsl.z + u.contrast, 0.0f, 1.0f);
        float3 srgb = hsl_to_rgb_f3(float3(nh, ns, nl));
        out_tex.write(float4(mix(px.rgb, srgb, u.amount), px.a), gid);
        return;
    }
    if (u.color_space_mode == 11) {
        float l = dot(px.rgb, LUMA_709);
        float cur_sat = max(px.r, max(px.g, px.b)) - min(px.r, min(px.g, px.b));
        float skin_protect = (px.r > px.g && px.g > px.b) ? 0.5f : 1.0f;
        float eff = max(0.0f, u.saturation + u.vibrance * skin_protect * (1.0f - cur_sat));
        float3 srgb = clamp(mix(float3(l), px.rgb, eff), 0.0f, 1.0f);
        out_tex.write(float4(mix(px.rgb, srgb, u.amount), px.a), gid);
        return;
    }
    if (u.color_space_mode == 12) {
        float3 black_c = float3(u.exposure_mul, u.contrast, u.saturation);
        float3 white_c = float3(u.vibrance, u.gamma_inv, u.vignette);
        float l = dot(px.rgb, LUMA_709);
        float3 tinted = mix(black_c, white_c, l);
        out_tex.write(float4(clamp(mix(px.rgb, tinted, u.amount), 0.0f, 1.0f), px.a), gid);
        return;
    }

    float3 lin = srgb_to_linear_rgb(px.rgb) * u.exposure_mul;
    float3 ap1 = REC709_TO_ACESCG * lin;
    if (u.color_space_mode == 1) {
        ap1 = AP0_TO_AP1 * (AP1_TO_AP0 * ap1);
    }
    if (u.aces_rgc_mix > 0.001f) {
        ap1 = mix(ap1, aces13_reference_gamut_compress(ap1), u.aces_rgc_mix);
    }
    if (u.color_space_mode == 4 || u.color_space_mode == 5 || u.color_space_mode == 6) {
        ap1 = aces_filmic_tonemap_ap1(ap1);
    }
    float3 graded = (u.color_space_mode == 7) ? ap1 : (ACESCG_TO_REC709 * ap1);
    if (u.color_space_mode == 2 || u.color_space_mode == 5) {
        graded = REC709_TO_P3D65 * graded;
    } else if (u.color_space_mode == 3 || u.color_space_mode == 6) {
        graded = REC709_TO_REC2020 * graded;
    }
    graded = pow(max(graded, 0.0f), float3(u.gamma_inv));
    float3 srgb = linear_to_srgb_rgb(graded);
    srgb = clamp((srgb - 0.5f) * u.contrast + 0.5f, 0.0f, 1.0f);
    float l = dot(srgb, LUMA_709);
    float sat_cur = max(srgb.r, max(srgb.g, srgb.b)) - min(srgb.r, min(srgb.g, srgb.b));
    float eff_sat = max(0.0f, u.saturation + u.vibrance * (1.0f - sat_cur));
    srgb = clamp(mix(float3(l), srgb, eff_sat), 0.0f, 1.0f);
    if (abs(u.vignette) > 1e-4f) {
        float2 uv = (float2(gid) / float2(max(1u, out_tex.get_width()), max(1u, out_tex.get_height())) - 0.5f) * 2.0f;
        float vig = clamp(1.0f + u.vignette * 0.25f * min(2.0f, dot(uv, uv)) * 0.5f, 0.0f, 2.0f);
        srgb = clamp(srgb * vig, 0.0f, 1.0f);
    }
    out_tex.write(float4(mix(px.rgb, srgb, u.amount), px.a), gid);
}
"#;

const KERNEL_SPATIAL_BLUR: &str = r#"
struct BlurUniforms {
    float2 direction;
    float radius;
    float range_sigma;
    float amount;
    // 0=1D gaussian, 1=1D bilateral, 5=1D box, 6=2D gaussian, 7=2D box,
    // 8=directional blur, 9=laplacian sharpen, 10=unsharp mask,
    // 11=hexagonal/polygonal 37-tap bokeh lens blur
    int mode;
};

inline float4 read_bilinear_blur(texture2d<float, access::sample> tex, float2 pos, int w, int h) {
    float2 fl = floor(pos);
    float2 f = pos - fl;
    int2 p0 = int2(fl);
    int2 p00 = clamp(p0, int2(0), int2(w - 1, h - 1));
    int2 p10 = clamp(p0 + int2(1, 0), int2(0), int2(w - 1, h - 1));
    int2 p01 = clamp(p0 + int2(0, 1), int2(0), int2(w - 1, h - 1));
    int2 p11 = clamp(p0 + int2(1, 1), int2(0), int2(w - 1, h - 1));
    float4 top = mix(tex.read(uint2(p00)), tex.read(uint2(p10)), f.x);
    float4 bot = mix(tex.read(uint2(p01)), tex.read(uint2(p11)), f.x);
    return mix(top, bot, f.y);
}

constant float2 BOKEH_HEX_36[36] = {
    float2(-0.166667f, -0.288675f),
    float2( 0.166667f, -0.288675f),
    float2( 0.333333f,  0.000000f),
    float2( 0.166667f,  0.288675f),
    float2(-0.166667f,  0.288675f),
    float2(-0.333333f,  0.000000f),
    float2(-0.500000f, -0.288675f),
    float2( 0.000000f, -0.577350f),
    float2( 0.500000f, -0.288675f),
    float2( 0.500000f,  0.288675f),
    float2( 0.000000f,  0.577350f),
    float2(-0.500000f,  0.288675f),
    float2(-0.333333f, -0.577350f),
    float2( 0.333333f, -0.577350f),
    float2( 0.666667f,  0.000000f),
    float2( 0.333333f,  0.577350f),
    float2(-0.333333f,  0.577350f),
    float2(-0.666667f,  0.000000f),
    float2(-0.833333f, -0.288675f),
    float2(-0.666667f, -0.577350f),
    float2(-0.166667f, -0.866025f),
    float2( 0.166667f, -0.866025f),
    float2( 0.666667f, -0.577350f),
    float2( 0.833333f, -0.288675f),
    float2( 0.833333f,  0.288675f),
    float2( 0.666667f,  0.577350f),
    float2( 0.166667f,  0.866025f),
    float2(-0.166667f,  0.866025f),
    float2(-0.666667f,  0.577350f),
    float2(-0.833333f,  0.288675f),
    float2(-0.500000f, -0.866025f),
    float2( 0.500000f, -0.866025f),
    float2( 1.000000f,  0.000000f),
    float2( 0.500000f,  0.866025f),
    float2(-0.500000f,  0.866025f),
    float2(-1.000000f,  0.000000f),
};

kernel void viva_spatial_blur(
    texture2d<float, access::sample> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant BlurUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(out_tex.get_width());
    int h = int(out_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 center = in_tex.read(gid);

    if (u.mode == 11) {
        // Multi-ring hexagonal / Golden-angle 37-tap hardware-sampled bokeh disc
        // with specular highlight bloom (`camera-lens-blur`).
        constexpr sampler lin_samp(coord::normalized, address::clamp_to_edge, filter::linear);
        float rad = clamp(u.radius, 0.5f, 24.0f);
        float gain = clamp(u.amount, 0.2f, 4.0f);
        float blades = clamp(round(u.range_sigma), 5.0f, 9.0f);
        float2 inv_dim = float2(1.0f / float(w), 1.0f / float(h));
        float2 base_uv = (float2(gid) + 0.5f) * inv_dim;
        float2 rad_uv = float2(rad) * inv_dim;

        float l0 = dot(center.rgb, LUMA_709);
        float hi0 = max(l0 - 0.72f, 0.0f);
        float wt0 = 1.0f + hi0 * hi0 * 6.0f * gain;
        float4 acc = center * wt0;
        float wsum = wt0;

        if (abs(blades - 6.0f) < 0.5f) {
            for (int i = 0; i < 36; ++i) {
                float4 c = in_tex.sample(lin_samp, base_uv + BOKEH_HEX_36[i] * rad_uv);
                float l = dot(c.rgb, LUMA_709);
                float hi = max(l - 0.72f, 0.0f);
                float wt = 1.0f + hi * hi * 6.0f * gain;
                acc += c * wt;
                wsum += wt;
            }
        } else {
            float sector = (2.0f * M_PI_F) / blades;
            float cos_half = cos(0.5f * sector);
            for (int i = 1; i <= 36; ++i) {
                float r_norm = sqrt(float(i) / 36.0f);
                float theta = float(i) * 2.39996323f;
                float rel = fmod(theta, sector) - 0.5f * sector;
                float poly_scale = cos_half / max(cos(rel), 0.35f);
                float2 off = float2(cos(theta), sin(theta)) * (r_norm * poly_scale);
                float4 c = in_tex.sample(lin_samp, base_uv + off * rad_uv);
                float l = dot(c.rgb, LUMA_709);
                float hi = max(l - 0.72f, 0.0f);
                float wt = 1.0f + hi * hi * 6.0f * gain;
                acc += c * wt;
                wsum += wt;
            }
        }
        out_tex.write(clamp(acc / max(wsum, 1e-5f), 0.0f, 1.0f), gid);
        return;
    }

    if (u.mode == 9) {
        int2 b = int2(gid);
        float4 l = in_tex.read(uint2(clamp(b + int2(-1, 0), int2(0), int2(w - 1, h - 1))));
        float4 r = in_tex.read(uint2(clamp(b + int2( 1, 0), int2(0), int2(w - 1, h - 1))));
        float4 up = in_tex.read(uint2(clamp(b + int2(0, -1), int2(0), int2(w - 1, h - 1))));
        float4 dn = in_tex.read(uint2(clamp(b + int2(0,  1), int2(0), int2(w - 1, h - 1))));
        float3 lap = 4.0f * center.rgb - l.rgb - r.rgb - up.rgb - dn.rgb;
        float3 out_rgb = clamp(center.rgb + lap * u.amount * 0.45f, 0.0f, 1.0f);
        out_tex.write(float4(out_rgb, center.a), gid);
        return;
    }

    if (u.mode == 6 || u.mode == 7 || u.mode == 10) {
        float rad_f = clamp(u.radius, 0.5f, 32.0f);
        int k = clamp(int(round(rad_f)), 1, 6);
        float step = max(1.0f, rad_f / float(k));
        float sigma = max(0.5f, rad_f * 0.5f);
        float inv2s2 = 1.0f / (2.0f * sigma * sigma);
        float4 acc = float4(0.0f);
        float wsum = 0.0f;
        for (int dy = -k; dy <= k; ++dy) {
            for (int dx = -k; dx <= k; ++dx) {
                float fx = float(dx) * step;
                float fy = float(dy) * step;
                int2 p = clamp(int2(gid) + int2(int(round(fx)), int(round(fy))), int2(0), int2(w - 1, h - 1));
                float wt = (u.mode == 7) ? 1.0f : exp(-(fx * fx + fy * fy) * inv2s2);
                acc += in_tex.read(uint2(p)) * wt;
                wsum += wt;
            }
        }
        float4 blurred = acc / max(wsum, 1e-5f);
        if (u.mode == 10) {
            float3 diff = center.rgb - blurred.rgb;
            float3 sharp = clamp(center.rgb + diff * u.amount, 0.0f, 1.0f);
            float3 out_rgb = select(center.rgb, sharp, abs(diff) > float3(u.range_sigma));
            out_tex.write(float4(out_rgb, center.a), gid);
        } else {
            out_tex.write(mix(center, blurred, clamp(u.amount, 0.0f, 1.0f)), gid);
        }
        return;
    }

    if (u.mode == 8) {
        float len = clamp(u.radius, 1.0f, 64.0f);
        int taps = clamp(int(ceil(len)), 3, 25);
        float4 acc = float4(0.0f);
        float denom = float(2 * taps + 1);
        float2 base = float2(gid);
        for (int i = -taps; i <= taps; ++i) {
            float s = (float(i) / float(taps)) * len;
            acc += read_bilinear_blur(in_tex, base + u.direction * s, w, h);
        }
        float4 out_c = acc / denom;
        out_tex.write(mix(center, out_c, clamp(u.amount, 0.0f, 1.0f)), gid);
        return;
    }

    int rad = clamp(int(round(u.radius)), 1, 32);
    float sigma = max(0.5f, u.radius * 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    float4 acc = float4(0.0f);
    float wsum = 0.0f;

    for (int i = -rad; i <= rad; ++i) {
        int2 p = int2(gid) + int2(round(u.direction * float(i)));
        p = clamp(p, int2(0), int2(w - 1, h - 1));
        float4 c = in_tex.read(uint2(p));
        float wt = (u.mode == 5) ? 1.0f : exp(-float(i * i) * inv2s2);
        if (u.mode == 1) {
            float3 diff = c.rgb - center.rgb;
            wt *= exp(-dot(diff, diff) / max(1e-4f, 2.0f * u.range_sigma * u.range_sigma));
        }
        acc += c * wt;
        wsum += wt;
    }
    float4 out_c = acc / max(wsum, 1e-5f);
    out_tex.write(mix(center, out_c, clamp(u.amount, 0.0f, 1.0f)), gid);
}
"#;

const KERNEL_DISTORT_WARP: &str = r#"
struct DistortUniforms {
    float3x3 homography;
    float2 center;
    float amount;
    float angle;
    float scale;
    float time_sec;
    // 0=homography, 1=twirl, 2=bulge, 3=turbulent, 5=optics,
    // 6=transform_alpha_zero, 7=zoom_black, 8=mirror, 9=offset_repeat,
    // 10=spherize, 11=wave_warp, 12=ripple
    int mode;
};

kernel void viva_distort_warp(
    texture2d<float, access::sample> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant DistortUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = out_tex.get_width();
    uint h = out_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler lin_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler rep_samp(coord::normalized, address::repeat, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float2 d = uv - u.center;
    float2 src_uv = uv;

    if (u.mode == 0) {
        float3 p = u.homography * float3(uv, 1.0f);
        src_uv = p.xy / max(abs(p.z), 1e-5f);
    } else if (u.mode == 6) {
        float3 p = u.homography * float3(uv, 1.0f);
        src_uv = p.xy / max(abs(p.z), 1e-5f);
        if (src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f || src_uv.y > 1.0f) {
            out_tex.write(float4(0.0f), gid);
            return;
        }
    } else if (u.mode == 7) {
        src_uv = (uv - u.center) / max(u.scale, 0.05f) + u.center;
        if (src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f || src_uv.y > 1.0f) {
            out_tex.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
            return;
        }
    } else if (u.mode == 8) {
        float2 px = float2(gid) + 0.5f;
        float2 cpx = u.center * float2(w, h);
        float2 n = float2(cos(u.angle), sin(u.angle));
        float side = dot(px - cpx, n);
        if (side > 0.0f) {
            px -= 2.0f * side * n;
        }
        src_uv = px / float2(w, h);
    } else if (u.mode == 9) {
        out_tex.write(in_tex.sample(rep_samp, uv - u.center), gid);
        return;
    } else if (u.mode == 1) {
        float r = length(d);
        float max_r = max(0.05f, u.scale * 0.5f);
        if (r < max_r) {
            float k = 1.0f - r / max_r;
            float a = u.angle * k * k;
            float ca = cos(a), sa = sin(a);
            src_uv = u.center + float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
        }
    } else if (u.mode == 2) {
        float r = length(d);
        float max_r = max(0.05f, u.scale * 0.5f);
        if (r < max_r && r > 1e-5f) {
            float rn = r / max_r;
            float rp = pow(rn, max(0.1f, 1.0f - u.amount * 0.5f)) * max_r;
            src_uv = u.center + d * (rp / r);
        }
    } else if (u.mode == 3) {
        float nx = value_noise_2d(uv * max(1.0f, u.scale * 8.0f) + u.time_sec) - 0.5f;
        float ny = value_noise_2d(uv * max(1.0f, u.scale * 8.0f) + float2(17.3f, 9.2f) + u.time_sec) - 0.5f;
        src_uv = uv + float2(nx, ny) * u.amount * 0.1f;
    } else if (u.mode == 5) {
        float r2 = dot(d, d);
        src_uv = u.center + d * (1.0f + u.amount * r2);
    } else if (u.mode == 10) {
        float r = length(d);
        float max_r = clamp(u.scale, 0.1f, 0.9f);
        if (r < max_r && r > 1e-5f) {
            float rn = clamp(r / max_r, 0.0f, 0.9999f);
            float sph = (asin(rn) / (M_PI_F * 0.5f)) / rn;
            float k = mix(1.0f, sph, clamp(u.amount, -1.0f, 1.0f));
            src_uv = u.center + d * k;
        }
    } else if (u.mode == 11) {
        float2 dir = float2(cos(u.angle), sin(u.angle));
        float arg = dot(uv, dir) * u.scale + u.time_sec;
        int wtype = int(round(u.homography[0][0]));
        float wval = sin(arg);
        if (wtype == 1) {
            wval = (sin(arg) >= 0.0f) ? 1.0f : -1.0f;
        } else if (wtype == 2) {
            wval = 1.0f - 4.0f * abs(fract(arg / (2.0f * M_PI_F)) - 0.5f);
        } else if (wtype == 3) {
            wval = 2.0f * fract(arg / (2.0f * M_PI_F)) - 1.0f;
        }
        src_uv = uv + float2(-dir.y, dir.x) * wval * u.amount;
    } else if (u.mode == 12) {
        float r = max(length(d), 1e-5f);
        float wave = sin(r * u.scale - u.time_sec) * exp(-r * 2.2f) * u.amount;
        src_uv = u.center + d + (d / r) * wave;
    }

    float4 px = in_tex.sample(lin_samp, src_uv);
    out_tex.write(px, gid);
}
"#;

const KERNEL_KEYING_CHANNEL: &str = r#"
struct KeyChannelUniforms {
    float3 key_color;
    float tolerance;
    float softness;
    float despill;
    // 0=screen_key, 1=luma_key, 2=unmult, 3=spill_suppress, 4=leave_color,
    // 5=color_key, 6=invert, 7=grayscale
    int mode;
};

kernel void viva_keying_channel(
    texture2d<float, access::read> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant KeyChannelUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
    float4 px = in_tex.read(gid);
    float3 c = px.rgb;
    float a = px.a;

    if (u.mode == 2) {
        float m = max(c.r, max(c.g, c.b));
        c = m > 1e-4f ? clamp(c / m, 0.0f, 1.0f) : float3(0.0f);
        a *= m;
    } else if (u.mode == 1) {
        float l = dot(c, LUMA_709);
        float s = max(0.005f, u.softness);
        float m = smoothstep(u.tolerance - s, u.tolerance + s, l);
        a *= (u.despill > 0.5f) ? (1.0f - m) : m;
    } else if (u.mode == 4) {
        float d = length(c - u.key_color);
        float keep = 1.0f - smoothstep(u.tolerance, u.tolerance + max(0.02f, u.softness), d);
        float l = dot(c, LUMA_709);
        c = mix(float3(l), c, keep);
    } else if (u.mode == 5) {
        float d = length(c - u.key_color);
        a *= smoothstep(u.tolerance, u.tolerance + max(0.005f, u.softness), d);
    } else if (u.mode == 6) {
        float amt = clamp(u.tolerance, 0.0f, 1.0f);
        int ch = int(round(u.softness));
        float3 inv_c = c;
        float inv_a = a;
        if (ch == 1) {
            inv_c.r = 1.0f - c.r;
        } else if (ch == 2) {
            inv_c.g = 1.0f - c.g;
        } else if (ch == 3) {
            inv_c.b = 1.0f - c.b;
        } else if (ch == 4) {
            inv_a = 1.0f - a;
        } else if (ch == 5) {
            float3 hsl = rgb_to_hsl_f3(c);
            inv_c = hsl_to_rgb_f3(float3(fract(hsl.x + 0.5f), hsl.y, 1.0f - hsl.z));
        } else {
            inv_c = float3(1.0f) - c;
        }
        c = mix(c, inv_c, amt);
        a = mix(a, inv_a, amt);
    } else if (u.mode == 7) {
        float l = dot(c, LUMA_709);
        c = mix(c, float3(l), clamp(u.tolerance, 0.0f, 1.0f));
    } else {
        float d = length(c - u.key_color);
        if (u.mode == 0) {
            a *= smoothstep(u.tolerance, u.tolerance + max(0.02f, u.softness), d);
        }
        bool green_key = u.key_color.g >= u.key_color.b;
        if (u.mode == 3) {
            float l0 = dot(c, LUMA_709);
            if (green_key) {
                float lim = 0.5f * (c.r + c.b);
                if (c.g > lim) {
                    c.g -= (c.g - lim) * u.despill;
                    float dl = l0 - dot(c, LUMA_709);
                    c.r = clamp(c.r + dl * 0.65f, 0.0f, 1.0f);
                    c.b = clamp(c.b + dl * 0.35f, 0.0f, 1.0f);
                }
            } else {
                float lim = 0.5f * (c.r + c.g);
                if (c.b > lim) {
                    c.b -= (c.b - lim) * u.despill;
                    float dl = l0 - dot(c, LUMA_709);
                    c.r = clamp(c.r + dl * 0.45f, 0.0f, 1.0f);
                    c.g = clamp(c.g + dl * 0.55f, 0.0f, 1.0f);
                }
            }
        } else {
            if (green_key) {
                float avg_rb = 0.5f * (c.r + c.b);
                if (c.g > avg_rb) {
                    c.g -= (c.g - avg_rb) * u.despill;
                }
            } else {
                float avg_rg = 0.5f * (c.r + c.g);
                if (c.b > avg_rg) {
                    c.b -= (c.b - avg_rg) * u.despill;
                }
            }
        }
    }
    out_tex.write(float4(clamp(c, 0.0f, 1.0f), clamp(a, 0.0f, 1.0f)), gid);
}
"#;

const KERNEL_STYLIZE_3D_GEN: &str = r#"
struct Stylize3DUniforms {
    float3 primary_color;
    float3 secondary_color;
    float intensity;
    float radius;
    float rx;
    float ry;
    float time_sec;
    // 0=sobel_edges, 1=emboss, 2=sphere_raycast, 3=vignette, 4=fractal_noise,
    // 5=glow, 6=add_grain, 7=noise, 8=posterize, 9=threshold
    int mode;
};

inline float read_luma(texture2d<float, access::read> tex, int2 base, int dx, int dy, int w, int h) {
    int2 p = clamp(base + int2(dx, dy), int2(0), int2(w - 1, h - 1));
    return dot(tex.read(uint2(p)).rgb, LUMA_709);
}

kernel void viva_stylize_3d_gen(
    texture2d<float, access::read> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant Stylize3DUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(out_tex.get_width());
    int h = int(out_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    float4 orig = in_tex.read(gid);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    if (u.mode == 0) {
        int2 b = int2(gid);
        float gx = -read_luma(in_tex, b, -1, -1, w, h) + read_luma(in_tex, b, 1, -1, w, h)
            - 2.0f * read_luma(in_tex, b, -1, 0, w, h) + 2.0f * read_luma(in_tex, b, 1, 0, w, h)
            - read_luma(in_tex, b, -1, 1, w, h) + read_luma(in_tex, b, 1, 1, w, h);
        float gy = -read_luma(in_tex, b, -1, -1, w, h) - 2.0f * read_luma(in_tex, b, 0, -1, w, h)
            - read_luma(in_tex, b, 1, -1, w, h) + read_luma(in_tex, b, -1, 1, w, h)
            + 2.0f * read_luma(in_tex, b, 0, 1, w, h) + read_luma(in_tex, b, 1, 1, w, h);
        float mag = clamp(sqrt(gx * gx + gy * gy) * u.intensity, 0.0f, 1.0f);
        float v = (u.rx > 0.5f) ? mag : (1.0f - mag);
        out_tex.write(float4(float3(v), orig.a), gid);
    } else if (u.mode == 1) {
        int2 b = int2(gid);
        int dx = int(round(cos(u.rx)));
        int dy = int(round(sin(u.rx)));
        if (dx == 0 && dy == 0) dx = 1;
        float l1 = read_luma(in_tex, b, dx, dy, w, h);
        float l2 = read_luma(in_tex, b, -dx, -dy, w, h);
        float diff = (l1 - l2) * u.intensity;
        if (u.ry > 0.5f) {
            out_tex.write(float4(clamp(orig.rgb + diff, 0.0f, 1.0f), orig.a), gid);
        } else {
            float g = clamp(0.5f + diff, 0.0f, 1.0f);
            out_tex.write(float4(float3(g), orig.a), gid);
        }
    } else if (u.mode == 2) {
        float2 p = (uv - 0.5f) * 2.0f;
        float r2 = dot(p, p);
        if (r2 > 1.0f) {
            out_tex.write(float4(0.0f, 0.0f, 0.0f, 0.0f), gid);
            return;
        }
        float z = sqrt(1.0f - r2);
        float3 n = normalize(float3(p.x, p.y, z));
        float3 light = normalize(float3(0.45f, -0.45f, 0.77f));
        float diff = max(0.15f, dot(n, light));
        float spec = pow(max(0.0f, dot(reflect(-light, n), float3(0.0f, 0.0f, 1.0f))), 24.0f) * 0.45f;
        float lon = atan2(n.x, n.z) / (2.0f * M_PI_F) + 0.5f + u.ry / 360.0f;
        float lat = asin(clamp(n.y, -1.0f, 1.0f)) / M_PI_F + 0.5f + u.rx / 180.0f;
        uint2 sp = uint2(uint(fract(lon) * float(w - 1)), uint(clamp(lat, 0.0f, 1.0f) * float(h - 1)));
        float4 tex = in_tex.read(sp);
        out_tex.write(float4(clamp(tex.rgb * diff + spec, 0.0f, 1.0f), tex.a), gid);
    } else if (u.mode == 3) {
        float du = (uv.x - 0.5f) * 2.0f;
        float dv = (uv.y - 0.5f) * 2.0f / max(0.1f, u.rx);
        float r = length(float2(du, dv));
        float feather = max(0.02f, u.ry);
        float edge = smoothstep(u.radius - feather * 0.5f, u.radius + feather * 0.5f + 0.01f, r);
        float falloff = clamp(1.0f - edge * u.intensity, 0.0f, 2.0f);
        out_tex.write(float4(clamp(orig.rgb * falloff, 0.0f, 1.0f), orig.a), gid);
    } else if (u.mode == 5) {
        float rad = clamp(u.radius, 1.0f, 32.0f);
        int k = clamp(int(round(rad * 0.4f)), 1, 5);
        float step = max(1.0f, rad / float(k));
        float sigma = max(0.8f, rad * 0.5f);
        float inv2s2 = 1.0f / (2.0f * sigma * sigma);
        float thresh = clamp(u.rx, 0.0f, 0.99f);
        float3 bloom = float3(0.0f);
        float wsum = 0.0f;
        for (int dy = -k; dy <= k; ++dy) {
            for (int dx = -k; dx <= k; ++dx) {
                float fx = float(dx) * step;
                float fy = float(dy) * step;
                int2 p = clamp(int2(gid) + int2(int(round(fx)), int(round(fy))), int2(0), int2(w - 1, h - 1));
                float3 s = in_tex.read(uint2(p)).rgb;
                float l = dot(s, LUMA_709);
                float mask = smoothstep(thresh, min(1.0f, thresh + 0.25f), l);
                float wt = exp(-(fx * fx + fy * fy) * inv2s2);
                bloom += s * mask * wt;
                wsum += wt;
            }
        }
        bloom /= max(wsum, 1e-5f);
        out_tex.write(float4(clamp(orig.rgb + bloom * u.intensity * 0.75f, 0.0f, 1.0f), orig.a), gid);
    } else if (u.mode == 6) {
        float grain_size = clamp(u.radius, 0.5f, 4.0f);
        float2 cell = floor(float2(gid) / grain_size);
        float l = dot(orig.rgb, LUMA_709);
        float resp = clamp(0.35f + 2.6f * l * (1.0f - l), 0.2f, 1.0f);
        float t_off = fract(u.time_sec * 0.137f) * 97.0f;
        float n_luma = (hash21(cell + float2(11.3f, 27.1f) + t_off) + hash21(cell + float2(43.7f, 19.9f) - t_off) - 1.0f) * 0.7f;
        float3 n_rgb = float3(
            (hash21(cell + float2(7.1f, 3.3f) + t_off) - 0.5f) * 0.35f + n_luma,
            (hash21(cell + float2(19.7f, 5.9f) + t_off) - 0.5f) * 0.25f + n_luma,
            (hash21(cell + float2(31.3f, 13.7f) + t_off) - 0.5f) * 0.45f + n_luma
        );
        out_tex.write(float4(clamp(orig.rgb + n_rgb * u.intensity * resp, 0.0f, 1.0f), orig.a), gid);
    } else if (u.mode == 7) {
        float2 p = float2(gid) + float2(17.3f, 31.7f) + fract(u.time_sec * 0.173f) * 113.0f;
        float3 n_rgb = (float3(
            hash21(p + float2(1.0f, 2.0f)),
            hash21(p + float2(13.0f, 29.0f)),
            hash21(p + float2(41.0f, 53.0f))
        ) - 0.5f) * 2.0f * u.intensity;
        out_tex.write(float4(clamp(orig.rgb + n_rgb, 0.0f, 1.0f), orig.a), gid);
    } else if (u.mode == 8) {
        float lv = clamp(round(u.intensity), 2.0f, 64.0f);
        float step = max(1.0f, lv - 1.0f);
        out_tex.write(float4(round(orig.rgb * step) / step, orig.a), gid);
    } else if (u.mode == 9) {
        float l = dot(orig.rgb, LUMA_709);
        float v = (l >= u.intensity) ? 1.0f : 0.0f;
        out_tex.write(float4(float3(v), orig.a), gid);
    } else {
        float n = value_noise_2d(uv * max(2.0f, u.radius) + u.time_sec);
        float3 c = mix(u.secondary_color, u.primary_color, n);
        out_tex.write(float4(mix(orig.rgb, c, clamp(u.intensity, 0.0f, 1.0f)), orig.a), gid);
    }
}
"#;

const KERNEL_VR360_SIM_TIME: &str = r#"
struct Vr360Uniforms {
    float3x3 inv_rot;
    float amount;
    float time_sec;
    // 0=rotate_sphere, 1=chromatic_aberration, 4=plane_to_sphere, 5=sphere_to_plane, 6=vr_glow
    int mode;
};

kernel void viva_vr360_equirect(
    texture2d<float, access::sample> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant Vr360Uniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = out_tex.get_width();
    uint h = out_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler wrap_samp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear);
    constexpr sampler clamp_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);

    if (u.mode == 4) {
        // vr-plane-to-sphere: project 2D rectilinear plane onto 360 equirectangular sphere
        float lon = (uv.x - 0.5f) * 2.0f * M_PI_F;
        float lat = (0.5f - uv.y) * M_PI_F;
        float3 dir = float3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
        float3 rdir = u.inv_rot * dir;
        if (rdir.z <= 0.02f) {
            out_tex.write(float4(0.0f), gid);
            return;
        }
        float tan_half = max(0.1f, u.amount);
        float px = (rdir.x / rdir.z) / tan_half * 0.5f + 0.5f;
        float py = (-rdir.y / rdir.z) / tan_half * 0.5f + 0.5f;
        if (px < 0.0f || px > 1.0f || py < 0.0f || py > 1.0f) {
            out_tex.write(float4(0.0f), gid);
            return;
        }
        out_tex.write(in_tex.sample(clamp_samp, float2(px, py)), gid);
        return;
    }

    if (u.mode == 5) {
        // vr-sphere-to-plane: extract rectilinear pinhole view from 360 equirectangular panorama
        float tan_half = max(0.1f, u.amount);
        float aspect = float(w) / float(max(1u, h));
        float nx = (uv.x - 0.5f) * 2.0f * tan_half * aspect;
        float ny = (0.5f - uv.y) * 2.0f * tan_half;
        float3 rdir = normalize(u.inv_rot * float3(nx, ny, 1.0f));
        float rlon = atan2(rdir.x, rdir.z);
        float rlat = asin(clamp(rdir.y, -1.0f, 1.0f));
        float2 suv = float2(fract(rlon / (2.0f * M_PI_F) + 0.5f), clamp(0.5f - rlat / M_PI_F, 0.0f, 1.0f));
        out_tex.write(in_tex.sample(wrap_samp, suv), gid);
        return;
    }

    if (u.mode == 6) {
        // vr-glow: latitude-compensated seam-wrapping 5x5 spherical highlight bloom
        float lat = (0.5f - uv.y) * M_PI_F;
        float du = (2.0f / float(max(1u, w))) / max(0.25f, abs(cos(lat)));
        float dv = 2.0f / float(max(1u, h));
        float thresh = clamp(u.time_sec, 0.0f, 0.99f);
        float3 bloom = float3(0.0f);
        float wsum = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                float wt = exp(-float(dx * dx + dy * dy) * 0.35f);
                float4 s = in_tex.sample(wrap_samp, float2(fract(uv.x + float(dx) * du), clamp(uv.y + float(dy) * dv, 0.0f, 1.0f)));
                float l = dot(s.rgb, LUMA_709);
                float k = smoothstep(thresh, min(1.0f, thresh + 0.25f), l) * wt;
                bloom += s.rgb * k;
                wsum += wt;
            }
        }
        float4 c0 = in_tex.sample(wrap_samp, uv);
        out_tex.write(float4(clamp(c0.rgb + (bloom / max(wsum, 1e-5f)) * u.amount, 0.0f, 1.0f), c0.a), gid);
        return;
    }

    float lon = (uv.x - 0.5f) * 2.0f * M_PI_F;
    float lat = (0.5f - uv.y) * M_PI_F;
    float3 dir = float3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    float3 rdir = normalize(u.inv_rot * dir);
    float rlon = atan2(rdir.x, rdir.z);
    float rlat = asin(clamp(rdir.y, -1.0f, 1.0f));
    float2 suv = float2(fract(rlon / (2.0f * M_PI_F) + 0.5f), clamp(0.5f - rlat / M_PI_F, 0.0f, 1.0f));

    if (u.mode == 1) {
        float shift = clamp(u.amount * 0.00055f, 0.0f, 0.08f);
        float lon_scale = 1.0f / max(0.2f, abs(cos(lat)));
        float du = shift * lon_scale;
        float r = in_tex.sample(wrap_samp, float2(fract(suv.x + du), clamp(suv.y + shift * 0.35f, 0.0f, 1.0f))).r;
        float4 g = in_tex.sample(wrap_samp, suv);
        float b = in_tex.sample(wrap_samp, float2(fract(suv.x - du), clamp(suv.y - shift * 0.35f, 0.0f, 1.0f))).b;
        out_tex.write(float4(r, g.g, b, g.a), gid);
    } else {
        out_tex.write(in_tex.sample(wrap_samp, suv), gid);
    }
}
"#;

const KERNEL_TRANSITION_WIPE: &str = r#"
struct TransitionUniforms {
    float progress;
    float softness;
    float displacement;
    int direction; // 0=left, 1=right, 2=up, 3=down
    int mode;      // 0=dissolve, 1=linear_dissolve, 2=wipe, 3=iris, 4=warpomatic, 5=glass_wipe
};

kernel void viva_transition_blend(
    texture2d<float, access::sample> tex_a [[texture(0)]],
    texture2d<float, access::sample> tex_b [[texture(1)]],
    texture2d<float, access::write> out_tex [[texture(2)]],
    constant TransitionUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = out_tex.get_width();
    uint h = out_tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler lin_samp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float t = clamp(u.progress, 0.0f, 1.0f);
    if (t <= 0.0f) {
        out_tex.write(tex_a.sample(lin_samp, uv), gid);
        return;
    }
    if (t >= 1.0f) {
        out_tex.write(tex_b.sample(lin_samp, uv), gid);
        return;
    }
    float soft = max(0.01f, u.softness * 0.01f);

    if (u.mode == 4) {
        float env = sin(t * M_PI_F);
        float2 d = uv - 0.5f;
        float r2 = dot(d, d);
        float disp = clamp(u.displacement * 0.01f, 0.0f, 2.0f);
        float k = (0.65f + disp * 1.6f) * env;
        float swirl = env * 1.8f * max(0.0f, 1.0f - sqrt(r2));
        float cs = cos(swirl);
        float sn = sin(swirl);
        float2 rd = float2(d.x * cs - d.y * sn, d.x * sn + d.y * cs);
        float bulge_a = 1.0f / (1.0f + k * (1.0f + 2.0f * r2));
        float bulge_b = 1.0f + k * max(0.0f, 1.0f - r2);
        float4 a = tex_a.sample(lin_samp, float2(0.5f) + rd * bulge_a);
        float4 b = tex_b.sample(lin_samp, float2(0.5f) + rd * bulge_b);
        out_tex.write(mix(a, b, t), gid);
        return;
    }

    if (u.mode == 5) {
        float axis = (u.direction == 1) ? (1.0f - uv.x) : (u.direction == 2) ? uv.y : (u.direction == 3) ? (1.0f - uv.y) : uv.x;
        float band = exp(-pow((axis - t) / max(0.04f, soft), 2.0f)) * sin(t * M_PI_F);
        float wave = sin(uv.y * 28.0f + t * 12.0f) * band * u.displacement * 0.002f;
        float4 a = tex_a.sample(lin_samp, uv + float2(wave, wave * 0.5f));
        float4 b = tex_b.sample(lin_samp, uv - float2(wave, wave * 0.5f));
        float m = clamp((t * (1.0f + soft) - axis) / soft, 0.0f, 1.0f);
        float4 c = mix(a, b, m);
        c.rgb = clamp(c.rgb + band * 0.18f, 0.0f, 1.0f);
        out_tex.write(c, gid);
        return;
    }

    float4 pa = tex_a.sample(lin_samp, uv);
    float4 pb = tex_b.sample(lin_samp, uv);
    if (u.mode == 1) {
        float3 la = srgb_to_linear_rgb(pa.rgb);
        float3 lb = srgb_to_linear_rgb(pb.rgb);
        out_tex.write(float4(linear_to_srgb_rgb(mix(la, lb, t)), mix(pa.a, pb.a, t)), gid);
        return;
    }
    float mix_w = t;
    if (u.mode == 2) {
        float axis = (u.direction == 1) ? (1.0f - uv.x) : (u.direction == 2) ? uv.y : (u.direction == 3) ? (1.0f - uv.y) : uv.x;
        mix_w = clamp((t * (1.0f + soft) - axis) / soft, 0.0f, 1.0f);
    } else if (u.mode == 3) {
        float dist = length(uv - 0.5f) * 1.41421356f;
        mix_w = clamp((t * (1.0f + soft) - dist) / soft, 0.0f, 1.0f);
    }
    out_tex.write(mix(pa, pb, mix_w), gid);
}
"#;

/// All embedded Metal GPU compute shader modules shipped inside `viva-effects`.
pub const METAL_EFFECT_SHADERS: &[MetalKernelEntry] = &[
    MetalKernelEntry {
        name: "color-grade-aces",
        category: "ColorCorrection / OCIO-ACES",
        entry_point: "viva_color_grade_aces",
        source: KERNEL_COLOR_GRADE,
    },
    MetalKernelEntry {
        name: "spatial-blur",
        category: "BlurAndSharpen",
        entry_point: "viva_spatial_blur",
        source: KERNEL_SPATIAL_BLUR,
    },
    MetalKernelEntry {
        name: "distort-warp",
        category: "DistortAndTransform",
        entry_point: "viva_distort_warp",
        source: KERNEL_DISTORT_WARP,
    },
    MetalKernelEntry {
        name: "keying-channel",
        category: "KeyingAndMatte / ChannelAndComposite",
        entry_point: "viva_keying_channel",
        source: KERNEL_KEYING_CHANNEL,
    },
    MetalKernelEntry {
        name: "stylize-3d-gen",
        category: "PerspectiveAnd3D / Stylize / Generate",
        entry_point: "viva_stylize_3d_gen",
        source: KERNEL_STYLIZE_3D_GEN,
    },
    MetalKernelEntry {
        name: "vr360-equirect",
        category: "ImmersiveVr360 / Simulation / Time",
        entry_point: "viva_vr360_equirect",
        source: KERNEL_VR360_SIM_TIME,
    },
    MetalKernelEntry {
        name: "transition-blend",
        category: "TransitionTwoInput / ClipWipeReveal",
        entry_point: "viva_transition_blend",
        source: KERNEL_TRANSITION_WIPE,
    },
];

/// Concatenates the common MSL header with all 7 compute shader modules into a single
/// Metal library source string ready for `MTLDevice::newLibraryWithSource`.
pub fn combined_metal_library_source() -> String {
    let mut out = String::with_capacity(METAL_COMMON_HEADER.len() + 24576);
    out.push_str(METAL_COMMON_HEADER);
    for entry in METAL_EFFECT_SHADERS {
        out.push('\n');
        out.push_str(entry.source);
    }
    out
}

/// Maps any `builtin.*@1` effect ID to its corresponding GPU Metal compute shader module.
pub fn metal_kernel_for_effect(effect_id: &str) -> Option<&'static MetalKernelEntry> {
    let manifest = crate::catalog::global_catalog().get(effect_id)?;
    use crate::catalog::EffectCategory;
    let idx = match manifest.category {
        EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio => 0,
        EffectCategory::BlurAndSharpen => 1,
        EffectCategory::DistortAndTransform => 2,
        EffectCategory::KeyingAndMatte | EffectCategory::ChannelAndComposite => 3,
        EffectCategory::PerspectiveAnd3D
        | EffectCategory::StylizeAndGrain
        | EffectCategory::GenerateAndText => 4,
        EffectCategory::SimulationAndParticles
        | EffectCategory::TimeAndTracking
        | EffectCategory::ImmersiveVr360 => 5,
        EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal => 6,
        EffectCategory::AudioDsp | EffectCategory::UtilityAndControls => return None,
    };
    METAL_EFFECT_SHADERS.get(idx)
}

// =============================================================================
// Exact MSL 3.x ABI-Matched Uniform Structs (Zero Implicit Padding)
// =============================================================================

/// Converts a row-major `[[f32; 3]; 3]` matrix into MSL's column-major `float3x3`
/// memory layout (3 columns, each a 16-byte aligned `float3` padded with a 4th lane `0.0`).
#[inline]
pub fn mat3_rows_to_msl_cols(m: [[f32; 3]; 3]) -> [[f32; 4]; 3] {
    [
        [m[0][0], m[1][0], m[2][0], 0.0],
        [m[0][1], m[1][1], m[2][1], 0.0],
        [m[0][2], m[1][2], m[2][2], 0.0],
    ]
}

/// Uniform buffer layout matching MSL `ColorGradeUniforms` (`viva_color_grade_aces`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorGradeUniforms {
    pub exposure_mul: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub gamma_inv: f32,
    pub vignette: f32,
    pub aces_rgc_mix: f32,
    pub amount: f32,
    pub color_space_mode: i32,
}

const _: () = assert!(std::mem::size_of::<ColorGradeUniforms>() == 36);

impl ColorGradeUniforms {
    pub fn to_bytes(&self) -> [u8; 36] {
        let mut buf = [0u8; 36];
        buf[0..4].copy_from_slice(&self.exposure_mul.to_ne_bytes());
        buf[4..8].copy_from_slice(&self.contrast.to_ne_bytes());
        buf[8..12].copy_from_slice(&self.saturation.to_ne_bytes());
        buf[12..16].copy_from_slice(&self.vibrance.to_ne_bytes());
        buf[16..20].copy_from_slice(&self.gamma_inv.to_ne_bytes());
        buf[20..24].copy_from_slice(&self.vignette.to_ne_bytes());
        buf[24..28].copy_from_slice(&self.aces_rgc_mix.to_ne_bytes());
        buf[28..32].copy_from_slice(&self.amount.to_ne_bytes());
        buf[32..36].copy_from_slice(&self.color_space_mode.to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `BlurUniforms` (`viva_spatial_blur`).
/// MSL `float2` has 8-byte alignment, giving total size 24 bytes.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialBlurUniforms {
    pub direction: [f32; 2],
    pub radius: f32,
    pub range_sigma: f32,
    pub amount: f32,
    pub mode: i32,
}

const _: () = assert!(std::mem::size_of::<SpatialBlurUniforms>() == 24);
const _: () = assert!(std::mem::align_of::<SpatialBlurUniforms>() == 8);

impl SpatialBlurUniforms {
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut buf = [0u8; 24];
        buf[0..4].copy_from_slice(&self.direction[0].to_ne_bytes());
        buf[4..8].copy_from_slice(&self.direction[1].to_ne_bytes());
        buf[8..12].copy_from_slice(&self.radius.to_ne_bytes());
        buf[12..16].copy_from_slice(&self.range_sigma.to_ne_bytes());
        buf[16..20].copy_from_slice(&self.amount.to_ne_bytes());
        buf[20..24].copy_from_slice(&self.mode.to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `DistortUniforms` (`viva_distort_warp`).
/// MSL `float3x3` occupies 48 bytes (3 x 16-byte `float3` columns) with 16-byte struct alignment.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistortWarpUniforms {
    pub homography: [[f32; 4]; 3],
    pub center: [f32; 2],
    pub amount: f32,
    pub angle: f32,
    pub scale: f32,
    pub time_sec: f32,
    pub mode: i32,
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<DistortWarpUniforms>() == 80);
const _: () = assert!(std::mem::align_of::<DistortWarpUniforms>() == 16);

impl DistortWarpUniforms {
    pub fn to_bytes(&self) -> [u8; 80] {
        let mut buf = [0u8; 80];
        for (c, col) in self.homography.iter().enumerate() {
            for (r, &v) in col.iter().enumerate() {
                let off = c * 16 + r * 4;
                buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        buf[48..52].copy_from_slice(&self.center[0].to_ne_bytes());
        buf[52..56].copy_from_slice(&self.center[1].to_ne_bytes());
        buf[56..60].copy_from_slice(&self.amount.to_ne_bytes());
        buf[60..64].copy_from_slice(&self.angle.to_ne_bytes());
        buf[64..68].copy_from_slice(&self.scale.to_ne_bytes());
        buf[68..72].copy_from_slice(&self.time_sec.to_ne_bytes());
        buf[72..76].copy_from_slice(&self.mode.to_ne_bytes());
        buf[76..80].copy_from_slice(&self._pad0.to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `KeyChannelUniforms` (`viva_keying_channel`).
/// MSL `float3` occupies 16 bytes (12 bytes data + 4 bytes padding) with 16-byte alignment.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyingChannelUniforms {
    pub key_color: [f32; 3],
    pub _pad0: f32,
    pub tolerance: f32,
    pub softness: f32,
    pub despill: f32,
    pub mode: i32,
}

const _: () = assert!(std::mem::size_of::<KeyingChannelUniforms>() == 32);
const _: () = assert!(std::mem::align_of::<KeyingChannelUniforms>() == 16);

impl KeyingChannelUniforms {
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&self.key_color[0].to_ne_bytes());
        buf[4..8].copy_from_slice(&self.key_color[1].to_ne_bytes());
        buf[8..12].copy_from_slice(&self.key_color[2].to_ne_bytes());
        buf[12..16].copy_from_slice(&self._pad0.to_ne_bytes());
        buf[16..20].copy_from_slice(&self.tolerance.to_ne_bytes());
        buf[20..24].copy_from_slice(&self.softness.to_ne_bytes());
        buf[24..28].copy_from_slice(&self.despill.to_ne_bytes());
        buf[28..32].copy_from_slice(&self.mode.to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `Stylize3DUniforms` (`viva_stylize_3d_gen`).
/// Two 16-byte `float3` fields followed by 6 scalar 4-byte fields + 8-byte tail pad = 64 bytes.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stylize3DGenUniforms {
    pub primary_color: [f32; 3],
    pub _pad0: f32,
    pub secondary_color: [f32; 3],
    pub _pad1: f32,
    pub intensity: f32,
    pub radius: f32,
    pub rx: f32,
    pub ry: f32,
    pub time_sec: f32,
    pub mode: i32,
    pub _pad2: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<Stylize3DGenUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<Stylize3DGenUniforms>() == 16);

impl Stylize3DGenUniforms {
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut buf = [0u8; 64];
        buf[0..4].copy_from_slice(&self.primary_color[0].to_ne_bytes());
        buf[4..8].copy_from_slice(&self.primary_color[1].to_ne_bytes());
        buf[8..12].copy_from_slice(&self.primary_color[2].to_ne_bytes());
        buf[12..16].copy_from_slice(&self._pad0.to_ne_bytes());
        buf[16..20].copy_from_slice(&self.secondary_color[0].to_ne_bytes());
        buf[20..24].copy_from_slice(&self.secondary_color[1].to_ne_bytes());
        buf[24..28].copy_from_slice(&self.secondary_color[2].to_ne_bytes());
        buf[28..32].copy_from_slice(&self._pad1.to_ne_bytes());
        buf[32..36].copy_from_slice(&self.intensity.to_ne_bytes());
        buf[36..40].copy_from_slice(&self.radius.to_ne_bytes());
        buf[40..44].copy_from_slice(&self.rx.to_ne_bytes());
        buf[44..48].copy_from_slice(&self.ry.to_ne_bytes());
        buf[48..52].copy_from_slice(&self.time_sec.to_ne_bytes());
        buf[52..56].copy_from_slice(&self.mode.to_ne_bytes());
        buf[56..60].copy_from_slice(&self._pad2[0].to_ne_bytes());
        buf[60..64].copy_from_slice(&self._pad2[1].to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `Vr360Uniforms` (`viva_vr360_equirect`).
/// MSL `float3x3` (48 bytes) + 3 scalar 4-byte fields + 4-byte tail pad = 64 bytes.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vr360SimUniforms {
    pub inv_rot: [[f32; 4]; 3],
    pub amount: f32,
    pub time_sec: f32,
    pub mode: i32,
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<Vr360SimUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<Vr360SimUniforms>() == 16);

impl Vr360SimUniforms {
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut buf = [0u8; 64];
        for (c, col) in self.inv_rot.iter().enumerate() {
            for (r, &v) in col.iter().enumerate() {
                let off = c * 16 + r * 4;
                buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        buf[48..52].copy_from_slice(&self.amount.to_ne_bytes());
        buf[52..56].copy_from_slice(&self.time_sec.to_ne_bytes());
        buf[56..60].copy_from_slice(&self.mode.to_ne_bytes());
        buf[60..64].copy_from_slice(&self._pad0.to_ne_bytes());
        buf
    }
}

/// Uniform buffer layout matching MSL `TransitionUniforms` (`viva_transition_blend`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionUniforms {
    pub progress: f32,
    pub softness: f32,
    pub displacement: f32,
    pub direction: i32,
    pub mode: i32,
}

const _: () = assert!(std::mem::size_of::<TransitionUniforms>() == 20);

impl TransitionUniforms {
    pub fn to_bytes(&self) -> [u8; 20] {
        let mut buf = [0u8; 20];
        buf[0..4].copy_from_slice(&self.progress.to_ne_bytes());
        buf[4..8].copy_from_slice(&self.softness.to_ne_bytes());
        buf[8..12].copy_from_slice(&self.displacement.to_ne_bytes());
        buf[12..16].copy_from_slice(&self.direction.to_ne_bytes());
        buf[16..20].copy_from_slice(&self.mode.to_ne_bytes());
        buf
    }
}

// =============================================================================
// Cached MSL Module Assembly & Multi-Pass GPU Chain Builder
// =============================================================================

fn cached_kernel_source(index: usize) -> &'static str {
    static KERNEL_SOURCES: [OnceLock<String>; 7] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    KERNEL_SOURCES[index]
        .get_or_init(|| {
            let entry = &METAL_EFFECT_SHADERS[index];
            let mut src = String::with_capacity(METAL_COMMON_HEADER.len() + entry.source.len() + 2);
            src.push_str(METAL_COMMON_HEADER);
            src.push('\n');
            src.push_str(entry.source);
            src
        })
        .as_str()
}

const IDENTITY_MAT3: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Builds a single GPU compute shader pass `(msl_source, entry_point, uniform_bytes)` for any
/// GPU-accelerated single-frame pixel effect across all 6 single-input MSL compute kernels.
///
/// Returns `None` if `slug` (or its active parameters) requires the CPU `rayon` shader path.
pub fn build_metal_gpu_pass(
    slug: &str,
    params: &BTreeMap<String, Value>,
    width: u32,
    height: u32,
    local_time_sec: f64,
    progress: f64,
) -> Option<(&'static str, &'static str, Vec<u8>)> {
    let wf = width.max(1) as f32;
    let hf = height.max(1) as f32;

    match slug {
        // =====================================================================
        // Kernel 0: viva_color_grade_aces
        // =====================================================================
        "lumetri-basic" => {
            let highlights = num(params, "highlights", 0.0);
            let shadows = num(params, "shadows", 0.0);
            let temp = num(params, "temperature", 0.0);
            let tint = num(params, "tint", 0.0);
            if highlights.abs() > 1e-4
                || shadows.abs() > 1e-4
                || temp.abs() > 1e-4
                || tint.abs() > 1e-4
            {
                return None;
            }
            let u = ColorGradeUniforms {
                exposure_mul: 2.0_f32.powf(num(params, "exposure", 0.0) as f32),
                contrast: (1.0 + num(params, "contrast", 0.0) / 100.0).max(0.0) as f32,
                saturation: (num(params, "saturation", 100.0) / 100.0).max(0.0) as f32,
                vibrance: (num(params, "vibrance", 0.0) / 100.0) as f32,
                gamma_inv: 1.0,
                vignette: num(params, "vignette", 0.0) as f32,
                aces_rgc_mix: 0.0,
                amount: 1.0,
                color_space_mode: 0,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "brightness-contrast" => {
            let bright = (num(
                params,
                "brightness",
                (num(params, "amount", 1.0) - 1.0) * 100.0,
            ) / 100.0) as f32;
            let contrast = (1.0 + num(params, "contrast", 0.0) / 100.0).max(0.0) as f32;
            let u = ColorGradeUniforms {
                exposure_mul: bright,
                contrast,
                saturation: 1.0,
                vibrance: 0.0,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: 0.0,
                amount: 1.0,
                color_space_mode: 8,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "exposure" => {
            let stops = num(params, "exposure", num(params, "amount", 0.0)) as f32;
            let offset = num(params, "offset", 0.0) as f32;
            let gamma = (num(params, "gamma", 1.0) as f32).clamp(0.1, 6.0);
            let u = ColorGradeUniforms {
                exposure_mul: 2.0_f32.powf(stops),
                contrast: 1.0,
                saturation: 1.0,
                vibrance: 0.0,
                gamma_inv: 1.0 / gamma,
                vignette: offset,
                aces_rgc_mix: 0.0,
                amount: 1.0,
                color_space_mode: 9,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "hue-saturation" => {
            let hue_shift = (num(
                params,
                "hue_deg",
                num(params, "hue", num(params, "angle", 0.0)),
            ) as f32)
                / 360.0;
            let sat_scale = (num(params, "saturation", 1.0) as f32).max(0.0);
            let light_shift = (num(params, "lightness", 0.0) as f32).clamp(-1.0, 1.0);
            let colorize = bool_param_val(params, "colorize", false);
            let u = ColorGradeUniforms {
                exposure_mul: hue_shift,
                contrast: light_shift,
                saturation: sat_scale,
                vibrance: 0.0,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: if colorize { 1.0 } else { 0.0 },
                amount: 1.0,
                color_space_mode: 10,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "vibrance" => {
            let vib = (num(params, "vibrance", num(params, "amount", 0.0)) as f32).clamp(-2.0, 2.0);
            let sat = (num(params, "saturation", 1.0) as f32).max(0.0);
            let u = ColorGradeUniforms {
                exposure_mul: 1.0,
                contrast: 1.0,
                saturation: sat,
                vibrance: vib,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: 0.0,
                amount: 1.0,
                color_space_mode: 11,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "tint" => {
            let black_c = parse_hex_rgb(str_param(
                params,
                "map_black",
                str_param(params, "black_color", "#0A0F1E"),
            ));
            let white_c = parse_hex_rgb(str_param(
                params,
                "map_white",
                str_param(params, "white_color", "#F5E6D3"),
            ));
            let amt = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let u = ColorGradeUniforms {
                exposure_mul: black_c[0],
                contrast: black_c[1],
                saturation: black_c[2],
                vibrance: white_c[0],
                gamma_inv: white_c[1],
                vignette: white_c[2],
                aces_rgc_mix: 0.0,
                amount: amt,
                color_space_mode: 12,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "ocio-color-space" => {
            if bool_param_val(params, "inverse", false) {
                return None;
            }
            let src_space = str_param(params, "source_space", "rec709");
            if src_space != "rec709" && src_space != "srgb" {
                return None;
            }
            let dst_space = str_param(params, "target_space", "acescg");
            let mode = match dst_space {
                "aces-ap0" | "aces2065-1" => 1,
                "p3-d65" | "display-p3" => 2,
                "rec2020" => 3,
                "acescg" | "ap1" => 7,
                _ => 0,
            };
            let u = ColorGradeUniforms {
                exposure_mul: 2.0_f32.powf(num(params, "exposure", 0.0) as f32),
                contrast: 1.0,
                saturation: (num(params, "saturation", 1.0) as f32).max(0.0),
                vibrance: 0.0,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: 1.0,
                amount: 1.0,
                color_space_mode: mode,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "ocio-display" => {
            if bool_param_val(params, "inverse", false) {
                return None;
            }
            let display = str_param(params, "display", "srgb");
            let mode = match display {
                "p3-d65" | "display-p3" => 5,
                "rec2020" => 6,
                _ => 4,
            };
            let u = ColorGradeUniforms {
                exposure_mul: 2.0_f32.powf(num(params, "exposure", 0.0) as f32),
                contrast: 1.0,
                saturation: (num(params, "saturation", 1.0) as f32).max(0.0),
                vibrance: 0.0,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: 1.0,
                amount: 1.0,
                color_space_mode: mode,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        "ocio-aces-tonemap" | "hdr-tonemap" => {
            if slug == "hdr-tonemap" && str_param(params, "operator", "aces") != "aces" {
                return None;
            }
            let u = ColorGradeUniforms {
                exposure_mul: 2.0_f32.powf(num(params, "exposure", 0.0) as f32),
                contrast: 1.0,
                saturation: (num(params, "saturation", 1.0) as f32).max(0.0),
                vibrance: 0.0,
                gamma_inv: 1.0,
                vignette: 0.0,
                aces_rgc_mix: 1.0,
                amount: 1.0,
                color_space_mode: 4,
            };
            Some((
                cached_kernel_source(0),
                "viva_color_grade_aces",
                u.to_bytes().to_vec(),
            ))
        }

        // =====================================================================
        // Kernel 1: viva_spatial_blur
        // =====================================================================
        "gaussian-blur" | "blur" => {
            let radius = (num(params, "radius", 6.0) as f32).clamp(0.5, 32.0);
            let amount = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let u = SpatialBlurUniforms {
                direction: [1.0, 1.0],
                radius,
                range_sigma: 0.15,
                amount,
                mode: 6,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        "box-blur" | "fast-box-blur" => {
            let radius = (num(params, "radius", 5.0) as f32).round().clamp(1.0, 24.0);
            let u = SpatialBlurUniforms {
                direction: [1.0, 1.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 7,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        "directional-blur" => {
            let radius = (num(params, "radius", 12.0) as f32).clamp(1.0, 64.0);
            let ang = (num(params, "angle", 0.0) as f32).to_radians();
            let amount = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let u = SpatialBlurUniforms {
                direction: [ang.cos(), ang.sin()],
                radius,
                range_sigma: 0.15,
                amount,
                mode: 8,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        "sharpen" => {
            let amount = (num(params, "amount", 1.0) as f32).clamp(0.0, 5.0);
            let u = SpatialBlurUniforms {
                direction: [0.0, 0.0],
                radius: 1.0,
                range_sigma: 0.0,
                amount,
                mode: 9,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        "unsharp-mask" => {
            let radius = (num(params, "radius", 3.0) as f32).clamp(0.5, 24.0);
            let amount = (num(params, "amount", 1.2) as f32).clamp(0.0, 5.0);
            let threshold = (num(params, "threshold", 0.02) as f32).clamp(0.0, 0.5);
            let u = SpatialBlurUniforms {
                direction: [0.0, 0.0],
                radius,
                range_sigma: threshold,
                amount,
                mode: 10,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        "camera-lens-blur" => {
            let radius = (num(params, "radius", 6.0) as f32).clamp(0.5, 24.0);
            let gain = (num(params, "amount", 1.2) as f32).clamp(0.2, 4.0);
            let blades = (num(params, "blades", 6.0) as f32).clamp(5.0, 9.0).round();
            let u = SpatialBlurUniforms {
                direction: [0.0, 0.0],
                radius,
                range_sigma: blades,
                amount: gain,
                mode: 11,
            };
            Some((
                cached_kernel_source(1),
                "viva_spatial_blur",
                u.to_bytes().to_vec(),
            ))
        }

        // =====================================================================
        // Kernel 2: viva_distort_warp
        // =====================================================================
        "transform" => {
            let scale_x = (num(params, "scale_x", num(params, "scale", 1.0)) as f32).max(0.02);
            let scale_y = (num(params, "scale_y", num(params, "scale", 1.0)) as f32).max(0.02);
            let rot = (num(params, "angle", 0.0) as f32).to_radians();
            let skew = (num(params, "skew", 0.0) as f32).to_radians().tan();
            let cx_uv = num(params, "x", 50.0) as f32 / 100.0;
            let cy_uv = num(params, "y", 50.0) as f32 / 100.0;
            let cx = cx_uv * wf;
            let cy = cy_uv * hf;
            let tx = num(params, "translate_x", 0.0) as f32;
            let ty = num(params, "translate_y", 0.0) as f32;
            let ca = (-rot).cos();
            let sa = (-rot).sin();

            let m00 = (ca - skew * sa) / scale_x;
            let m01 = (-sa - skew * ca) * (hf / wf) / scale_x;
            let m02 = cx_uv
                + ((-ca + skew * sa) * (cx + tx) + (sa + skew * ca) * (cy + ty)) / (scale_x * wf);
            let m10 = sa * (wf / hf) / scale_y;
            let m11 = ca / scale_y;
            let m12 = cy_uv + (-sa * (cx + tx) - ca * (cy + ty)) / (scale_y * hf);
            let hom = [[m00, m01, m02], [m10, m11, m12], [0.0, 0.0, 1.0]];

            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(hom),
                center: [cx_uv, cy_uv],
                amount: 1.0,
                angle: rot,
                scale: scale_x,
                time_sec: local_time_sec as f32,
                mode: 6,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "zoom" => {
            let from = num(params, "from", 1.0);
            let to = num(params, "to", 1.15);
            let scale = (from + (to - from) * progress).max(0.05) as f32;
            let cx = num(params, "x", 50.0) as f32 / 100.0;
            let cy = num(params, "y", 50.0) as f32 / 100.0;
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [cx, cy],
                amount: 1.0,
                angle: 0.0,
                scale,
                time_sec: local_time_sec as f32,
                mode: 7,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "mirror" => {
            let ang = (num(params, "angle", 0.0) as f32).to_radians();
            let cx = num(params, "x", 50.0) as f32 / 100.0;
            let cy = num(params, "y", 50.0) as f32 / 100.0;
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [cx, cy],
                amount: 1.0,
                angle: ang,
                scale: 1.0,
                time_sec: local_time_sec as f32,
                mode: 8,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "offset" => {
            let ox = (num(params, "shift_x", num(params, "amount", 25.0)) as f32) / wf;
            let oy = (num(params, "shift_y", 0.0) as f32) / hf;
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [ox, oy],
                amount: 1.0,
                angle: 0.0,
                scale: 1.0,
                time_sec: local_time_sec as f32,
                mode: 9,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "twirl" => {
            let twist = (num(params, "angle", num(params, "amount", 60.0)) as f32).to_radians();
            let scale = (num(params, "scale", 1.0) as f32).clamp(0.1, 2.0);
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [0.5, 0.5],
                amount: 1.0,
                angle: twist,
                scale,
                time_sec: local_time_sec as f32,
                mode: 1,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "bulge" => {
            let height_amt = (num(params, "amount", 35.0) as f32 / 100.0).clamp(-1.5, 1.5);
            let scale = (num(params, "scale", 1.0) as f32 * 0.9).clamp(0.2, 1.8);
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [0.5, 0.5],
                amount: height_amt,
                angle: 0.0,
                scale,
                time_sec: local_time_sec as f32,
                mode: 2,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "spherize" => {
            let rad = (num(params, "scale", 1.0) as f32 * 0.45).clamp(0.1, 0.9);
            let amt = (num(params, "amount", 50.0) as f32 / 100.0).clamp(-1.0, 1.0);
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [0.5, 0.5],
                amount: amt,
                angle: 0.0,
                scale: rad,
                time_sec: local_time_sec as f32,
                mode: 10,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "wave-warp" => {
            let height_amt = (num(params, "amount", 20.0) as f32 / 600.0).clamp(-0.25, 0.25);
            let freq = (num(params, "scale", 1.0) as f32 * 18.0).clamp(2.0, 90.0);
            let dir = (num(params, "angle", 0.0) as f32).to_radians();
            let wtype = match str_param(params, "wave_type", "sine") {
                "square" => 1.0_f32,
                "triangle" => 2.0_f32,
                "sawtooth" => 3.0_f32,
                _ => 0.0_f32,
            };
            let tag_mat = [[wtype, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(tag_mat),
                center: [0.5, 0.5],
                amount: height_amt,
                angle: dir,
                scale: freq,
                time_sec: (local_time_sec * 5.0) as f32,
                mode: 11,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "ripple" => {
            let amp = (num(params, "amount", 20.0) as f32 / 1000.0).clamp(-0.15, 0.15);
            let freq = (num(params, "scale", 1.0) as f32 * 28.0).clamp(4.0, 120.0);
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [0.5, 0.5],
                amount: amp,
                angle: 0.0,
                scale: freq,
                time_sec: (local_time_sec * 6.0) as f32,
                mode: 12,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        "turbulent-displace" => {
            let amt = (num(params, "amount", 25.0) as f32 / 40.0).clamp(-3.5, 3.5);
            let scale = (num(params, "scale", 1.0) as f32 * 0.7).clamp(0.15, 4.0);
            let u = DistortWarpUniforms {
                homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                center: [0.5, 0.5],
                amount: amt,
                angle: 0.0,
                scale,
                time_sec: (local_time_sec * 0.45) as f32,
                mode: 3,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(2),
                "viva_distort_warp",
                u.to_bytes().to_vec(),
            ))
        }

        // =====================================================================
        // Kernel 3: viva_keying_channel
        // =====================================================================
        "screen-key" => {
            // Fall back to CPU morphological disk choke when choke is non-zero.
            if num(params, "choke", 0.0).abs() >= 0.5 {
                return None;
            }
            let key = parse_hex_rgb(str_param(params, "screen", "#23B856"));
            let tol = (num(params, "tolerance", 0.22) as f32).clamp(0.01, 1.0);
            let soft = (num(params, "softness", 2.5) as f32 / 30.0).clamp(0.02, 0.8);
            let despill = (num(params, "suppression", 45.0) as f32 / 100.0).clamp(0.0, 1.0);
            let u = KeyingChannelUniforms {
                key_color: key,
                _pad0: 0.0,
                tolerance: tol,
                softness: soft,
                despill,
                mode: 0,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        "color-key" => {
            let key = parse_hex_rgb(str_param(params, "screen", "#23B856"));
            let tol = (num(params, "tolerance", 0.22) as f32).clamp(0.01, 1.5);
            let soft = (num(params, "softness", 2.5) as f32 / 40.0).clamp(0.005, 0.5);
            let u = KeyingChannelUniforms {
                key_color: key,
                _pad0: 0.0,
                tolerance: tol,
                softness: soft,
                despill: 0.0,
                mode: 5,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        "luma-key" => {
            let tol = (num(params, "tolerance", 0.22) as f32).clamp(0.0, 1.0);
            let feather = (num(params, "softness", 2.5) as f32 / 50.0).clamp(0.005, 0.5);
            let key_brighter = str_param(params, "mode", "darker") == "brighter";
            let u = KeyingChannelUniforms {
                key_color: [0.0; 3],
                _pad0: 0.0,
                tolerance: tol,
                softness: feather,
                despill: if key_brighter { 1.0 } else { 0.0 },
                mode: 1,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        "spill-suppressor" => {
            let key = parse_hex_rgb(str_param(params, "screen", "#23B856"));
            let despill = (num(params, "suppression", 65.0) as f32 / 100.0).clamp(0.0, 1.0);
            let u = KeyingChannelUniforms {
                key_color: key,
                _pad0: 0.0,
                tolerance: 0.0,
                softness: 0.0,
                despill,
                mode: 3,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        "invert" => {
            let amt = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let ch = match str_param(params, "channel", "rgb") {
                "r" => 1.0_f32,
                "g" => 2.0_f32,
                "b" => 3.0_f32,
                "alpha" => 4.0_f32,
                "hls" => 5.0_f32,
                _ => 0.0_f32,
            };
            let u = KeyingChannelUniforms {
                key_color: [0.0; 3],
                _pad0: 0.0,
                tolerance: amt,
                softness: ch,
                despill: 0.0,
                mode: 6,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        "grayscale" => {
            let amt = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let u = KeyingChannelUniforms {
                key_color: [0.0; 3],
                _pad0: 0.0,
                tolerance: amt,
                softness: 0.0,
                despill: 0.0,
                mode: 7,
            };
            Some((
                cached_kernel_source(3),
                "viva_keying_channel",
                u.to_bytes().to_vec(),
            ))
        }

        // =====================================================================
        // Kernel 4: viva_stylize_3d_gen
        // =====================================================================
        "glow" => {
            let rad = (num(params, "radius", 10.0) as f32).clamp(1.0, 32.0);
            let intensity = (num(params, "intensity", 1.0) as f32).clamp(0.0, 4.0);
            let thresh = (num(params, "threshold", 0.55) as f32).clamp(0.0, 0.99);
            let u = Stylize3DGenUniforms {
                primary_color: [1.0, 1.0, 1.0],
                _pad0: 0.0,
                secondary_color: [0.0, 0.0, 0.0],
                _pad1: 0.0,
                intensity,
                radius: rad,
                rx: thresh,
                ry: 0.0,
                time_sec: local_time_sec as f32,
                mode: 5,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "vignette" | "cc-vignette" => {
            let amt = num(params, "amount", num(params, "intensity", 1.0) * 0.65) as f32;
            let midpoint = (num(params, "midpoint", num(params, "radius", 12.0) / 24.0) as f32)
                .clamp(0.05, 2.0);
            let roundness = (num(params, "roundness", 1.0) as f32).clamp(0.1, 2.0);
            let feather = (num(params, "feather", 0.5) as f32).clamp(0.02, 1.5);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity: amt,
                radius: midpoint,
                rx: roundness,
                ry: feather,
                time_sec: local_time_sec as f32,
                mode: 3,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "add-grain" => {
            let intensity = (num(params, "intensity", 0.65) as f32 * 0.14).clamp(0.0, 0.45);
            let grain_size = (num(params, "radius", 12.0) as f32 * 0.12).clamp(0.5, 4.0);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity,
                radius: grain_size,
                rx: 0.0,
                ry: 0.0,
                time_sec: (local_time_sec * 24.0).floor() as f32,
                mode: 6,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "noise" => {
            let amt = (num(params, "intensity", 0.35) as f32 * 0.35).clamp(0.0, 1.0);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity: amt,
                radius: 1.0,
                rx: 0.0,
                ry: 0.0,
                time_sec: (local_time_sec * 30.0).floor() as f32,
                mode: 7,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "posterize" => {
            let levels = (num(params, "levels", 6.0) as f32).clamp(2.0, 64.0).round();
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity: levels,
                radius: 1.0,
                rx: 0.0,
                ry: 0.0,
                time_sec: 0.0,
                mode: 8,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "threshold" => {
            let thr = (num(params, "threshold", num(params, "level", 0.5)) as f32).clamp(0.0, 1.0);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity: thr,
                radius: 1.0,
                rx: 0.0,
                ry: 0.0,
                time_sec: 0.0,
                mode: 9,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "find-edges" => {
            let intensity = (num(params, "intensity", 1.4) as f32).clamp(0.1, 5.0);
            let invert = bool_param_val(params, "invert", false);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity,
                radius: 1.0,
                rx: if invert { 1.0 } else { 0.0 },
                ry: 0.0,
                time_sec: 0.0,
                mode: 0,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        "emboss" => {
            let ang = (num(params, "angle", 135.0) as f32).to_radians();
            let relief = (num(params, "intensity", 1.5) as f32).clamp(0.1, 6.0);
            let u = Stylize3DGenUniforms {
                primary_color: [0.0; 3],
                _pad0: 0.0,
                secondary_color: [0.0; 3],
                _pad1: 0.0,
                intensity: relief,
                radius: 1.0,
                rx: ang,
                ry: 0.0,
                time_sec: 0.0,
                mode: 1,
                _pad2: [0, 0],
            };
            Some((
                cached_kernel_source(4),
                "viva_stylize_3d_gen",
                u.to_bytes().to_vec(),
            ))
        }

        // =====================================================================
        // Kernel 5: viva_vr360_equirect
        // =====================================================================
        "vr-rotate-sphere" => {
            let yaw = num(params, "yaw", 0.0) as f32;
            let pitch = num(params, "pitch", 0.0) as f32;
            let roll = num(params, "roll", 0.0) as f32;
            let u = Vr360SimUniforms {
                inv_rot: mat3_rows_to_msl_cols(euler_inv_rotation_matrix(yaw, pitch, roll)),
                amount: 1.0,
                time_sec: local_time_sec as f32,
                mode: 0,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(5),
                "viva_vr360_equirect",
                u.to_bytes().to_vec(),
            ))
        }

        "vr-plane-to-sphere" => {
            let yaw = num(params, "yaw", 0.0) as f32;
            let pitch = num(params, "pitch", 0.0) as f32;
            let roll = num(params, "roll", 0.0) as f32;
            let tan_half = ((num(params, "amount", 90.0) as f32)
                .clamp(25.0, 150.0)
                .to_radians()
                * 0.5)
                .tan()
                .max(0.1);
            let u = Vr360SimUniforms {
                inv_rot: mat3_rows_to_msl_cols(euler_inv_rotation_matrix(yaw, pitch, roll)),
                amount: tan_half,
                time_sec: local_time_sec as f32,
                mode: 4,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(5),
                "viva_vr360_equirect",
                u.to_bytes().to_vec(),
            ))
        }

        "vr-sphere-to-plane" => {
            let yaw = num(params, "yaw", 0.0) as f32;
            let pitch = num(params, "pitch", 0.0) as f32;
            let roll = num(params, "roll", 0.0) as f32;
            let tan_half = ((num(params, "amount", 90.0) as f32)
                .clamp(30.0, 145.0)
                .to_radians()
                * 0.5)
                .tan()
                .max(0.1);
            let u = Vr360SimUniforms {
                inv_rot: mat3_rows_to_msl_cols(euler_inv_rotation_matrix(yaw, pitch, roll)),
                amount: tan_half,
                time_sec: local_time_sec as f32,
                mode: 5,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(5),
                "viva_vr360_equirect",
                u.to_bytes().to_vec(),
            ))
        }

        "vr-chromatic-aberration" | "vr-chromatic-aberrations" => {
            let amt = (num(params, "amount", 25.0) as f32).clamp(0.0, 150.0);
            let u = Vr360SimUniforms {
                inv_rot: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                amount: amt,
                time_sec: local_time_sec as f32,
                mode: 1,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(5),
                "viva_vr360_equirect",
                u.to_bytes().to_vec(),
            ))
        }

        "vr-glow" => {
            let intensity = (num(params, "amount", 35.0) as f32 / 40.0).clamp(0.0, 3.0);
            let thresh = (num(params, "threshold", 0.55) as f32).clamp(0.0, 0.99);
            let u = Vr360SimUniforms {
                inv_rot: mat3_rows_to_msl_cols(IDENTITY_MAT3),
                amount: intensity,
                time_sec: thresh,
                mode: 6,
                _pad0: 0,
            };
            Some((
                cached_kernel_source(5),
                "viva_vr360_equirect",
                u.to_bytes().to_vec(),
            ))
        }

        _ => None,
    }
}

/// Expands a GPU-mapped pixel effect into 1 or more Metal passes suitable for execution inside
/// a single `MTLCommandBuffer` via [`viva_apple_sys::metal_dispatch_rgba_chain`].
///
/// Separable Gaussian and box blurs expand into exact horizontal + vertical ping-pong passes in
/// the same command buffer (zero intermediate CPU readbacks).
pub(crate) fn build_metal_gpu_passes_for_effect(
    slug: &str,
    params: &BTreeMap<String, Value>,
    width: u32,
    height: u32,
    local_time_sec: f64,
    progress: f64,
) -> Option<Vec<(&'static str, &'static str, Vec<u8>)>> {
    match slug {
        "gaussian-blur" | "blur" => {
            let radius = (num(params, "radius", 6.0) as f32).clamp(0.5, 32.0);
            let amount = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            if amount >= 0.999 {
                let msl = cached_kernel_source(1);
                let u_h = SpatialBlurUniforms {
                    direction: [1.0, 0.0],
                    radius,
                    range_sigma: 0.15,
                    amount: 1.0,
                    mode: 0,
                };
                let u_v = SpatialBlurUniforms {
                    direction: [0.0, 1.0],
                    radius,
                    range_sigma: 0.15,
                    amount: 1.0,
                    mode: 0,
                };
                Some(vec![
                    (msl, "viva_spatial_blur", u_h.to_bytes().to_vec()),
                    (msl, "viva_spatial_blur", u_v.to_bytes().to_vec()),
                ])
            } else {
                build_metal_gpu_pass(slug, params, width, height, local_time_sec, progress)
                    .map(|p| vec![p])
            }
        }
        "box-blur" | "fast-box-blur" => {
            let radius = (num(params, "radius", 5.0) as f32).round().clamp(1.0, 24.0);
            let iterations = (num(params, "iterations", 1.0) as usize).clamp(1, 3);
            let msl = cached_kernel_source(1);
            let u_h = SpatialBlurUniforms {
                direction: [1.0, 0.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 5,
            }
            .to_bytes()
            .to_vec();
            let u_v = SpatialBlurUniforms {
                direction: [0.0, 1.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 5,
            }
            .to_bytes()
            .to_vec();
            let mut passes = Vec::with_capacity(iterations * 2);
            for _ in 0..iterations {
                passes.push((msl, "viva_spatial_blur", u_h.clone()));
                passes.push((msl, "viva_spatial_blur", u_v.clone()));
            }
            Some(passes)
        }
        _ => build_metal_gpu_pass(slug, params, width, height, local_time_sec, progress)
            .map(|p| vec![p]),
    }
}

/// Dispatches an entire sequence of GPU compute passes inside **ONE** `MTLCommandBuffer` via
/// `viva_apple_sys::metal_dispatch_rgba_chain` (1 upload, ping-pong GPU textures, 1 readback).
pub(crate) fn dispatch_metal_gpu_pass_chain(
    frame: &mut RgbaFrame,
    passes: &[(&'static str, &'static str, Vec<u8>)],
) -> bool {
    let w = frame.width;
    let h = frame.height;
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if passes.is_empty() || w < 16 || h < 16 || frame.data.len() != expected {
        return false;
    }

    let specs: Vec<viva_apple_sys::MetalPassSpec<'_>> = passes
        .iter()
        .map(
            |(msl_source, entry_point, uniform_bytes)| viva_apple_sys::MetalPassSpec {
                msl_source,
                entry_point,
                uniform_bytes: uniform_bytes.as_slice(),
            },
        )
        .collect();

    if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_chain(&frame.data, w, h, &specs) {
        #[cfg(test)]
        {
            METAL_CHAIN_DISPATCH_COUNT.with(|c| c.set(c.get() + 1));
            METAL_LAST_CHAIN_PASS_COUNT.with(|c| c.set(specs.len()));
        }
        frame.data = out;
        true
    } else {
        false
    }
}

/// Attempts to execute a GPU-native pixel effect directly on the Apple Silicon Metal GPU via
/// `viva_apple_sys::metal_dispatch_rgba_chain`.
///
/// Returns `true` if executed on GPU and written into `frame`; returns `false` (for seamless
/// fallback to the `rayon` CPU shader) if dimensions are `< 16`, the slug/parameters require a
/// CPU-only path, or the Metal GPU device is unavailable.
pub fn try_apply_metal_gpu_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    params: &BTreeMap<String, Value>,
    local_time_sec: f64,
    progress: f64,
) -> bool {
    let w = frame.width;
    let h = frame.height;
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if w < 16 || h < 16 || frame.data.len() != expected {
        return false;
    }
    let Some(passes) =
        build_metal_gpu_passes_for_effect(slug, params, w, h, local_time_sec, progress)
    else {
        return false;
    };
    dispatch_metal_gpu_pass_chain(frame, &passes)
}

/// Attempts to execute a GPU-native two-clip transition directly on the Apple Silicon Metal GPU
/// via `viva_apple_sys::metal_dispatch_rgba_transition_kernel`.
///
/// `progress` is the already-eased blend progress in `[0.0, 1.0]`. Returns `None` (for seamless
/// fallback to the `rayon` CPU path) if dimensions mismatch or are `< 16`, the transition slug
/// is not GPU-mapped, or the Metal GPU device is unavailable.
pub fn try_apply_metal_gpu_transition(
    a: &RgbaFrame,
    b: &RgbaFrame,
    slug: &str,
    params: &BTreeMap<String, Value>,
    progress: f64,
) -> Option<RgbaFrame> {
    if a.width != b.width || a.height != b.height || a.width < 16 || a.height < 16 {
        return None;
    }
    let expected = (a.width as usize)
        .saturating_mul(a.height as usize)
        .saturating_mul(4);
    if a.data.len() != expected || b.data.len() != expected {
        return None;
    }

    let mode = match slug {
        "dissolve" | "cross-dissolve" => 0,
        "linear-dissolve" => 1,
        "wipe" | "directional-wipe-transition" => 2,
        "iris-wipe-transition" => 3,
        "warpomatic-transition" => 4,
        "glass-wipe-transition" => 5,
        _ => return None,
    };

    if progress <= 0.0 {
        return Some(a.clone());
    }
    if progress >= 1.0 {
        return Some(b.clone());
    }

    let direction = match str_param(params, "direction", "left") {
        "right" => 1,
        "up" => 2,
        "down" => 3,
        _ => 0,
    };

    let uniforms = TransitionUniforms {
        progress: progress.clamp(0.0, 1.0) as f32,
        softness: (num(params, "softness", 10.0) as f32).clamp(0.0, 100.0),
        displacement: (num(params, "displacement", 25.0) as f32).clamp(0.0, 200.0),
        direction,
        mode,
    };

    let out = viva_apple_sys::metal_dispatch_rgba_transition_kernel(
        cached_kernel_source(6),
        "viva_transition_blend",
        &a.data,
        &b.data,
        a.width,
        a.height,
        &uniforms.to_bytes(),
    )
    .ok()?;

    Some(RgbaFrame {
        width: a.width,
        height: a.height,
        data: out,
    })
}

/// Live end-to-end self-test executing ALL 7 embedded MSL 3.x compute kernels on the Apple Silicon
/// `MTLCommandQueue` and asserting expected pixel transformations for each kernel.
pub fn dispatch_all_7_metal_kernels_self_test() -> Result<Vec<&'static str>> {
    let mut executed = Vec::with_capacity(7);

    // 1. viva_color_grade_aces: +1 stop exposure on mid-gray increases luminance cleanly
    {
        let gray = RgbaFrame::new_solid(32, 32, [128, 128, 128, 255]);
        let u = ColorGradeUniforms {
            exposure_mul: 2.0,
            contrast: 1.0,
            saturation: 1.0,
            vibrance: 0.0,
            gamma_inv: 1.0,
            vignette: 0.0,
            aces_rgc_mix: 1.0,
            amount: 1.0,
            color_space_mode: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(0),
            "viva_color_grade_aces",
            &gray.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let p = out_frame.get_pixel(16, 16);
        if p[0] <= 160 || p[1] <= 160 || p[2] <= 160 {
            bail!("viva_color_grade_aces failed exposure lift: got {p:?}");
        }
        executed.push("viva_color_grade_aces");
    }

    // 2. viva_spatial_blur: horizontal Gaussian blur softens a sharp vertical step edge
    {
        let mut step = RgbaFrame::new_solid(32, 32, [0, 0, 0, 255]);
        for y in 0..32 {
            for x in 16..32 {
                step.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let u = SpatialBlurUniforms {
            direction: [1.0, 0.0],
            radius: 4.0,
            range_sigma: 0.2,
            amount: 1.0,
            mode: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(1),
            "viva_spatial_blur",
            &step.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let edge_px = out_frame.get_pixel(15, 16);
        if edge_px[0] < 30 || edge_px[0] > 200 {
            bail!("viva_spatial_blur failed to blur step edge: got {edge_px:?}");
        }
        executed.push("viva_spatial_blur");
    }

    // 3. viva_distort_warp: horizontal mirror homography (mode=0) swaps left red & right blue halves
    {
        let mut split = RgbaFrame::new_solid(32, 32, [0, 0, 0, 255]);
        for y in 0..32 {
            for x in 0..32 {
                if x < 16 {
                    split.set_pixel(x, y, [240, 20, 20, 255]);
                } else {
                    split.set_pixel(x, y, [20, 40, 240, 255]);
                }
            }
        }
        // Homography u' = 1 - u, v' = v
        let flip_x = [[-1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let u = DistortWarpUniforms {
            homography: mat3_rows_to_msl_cols(flip_x),
            center: [0.5, 0.5],
            amount: 0.5,
            angle: 0.0,
            scale: 1.0,
            time_sec: 0.0,
            mode: 0,
            _pad0: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(2),
            "viva_distort_warp",
            &split.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let left = out_frame.get_pixel(4, 16);
        let right = out_frame.get_pixel(28, 16);
        if left[2] < 200 || left[0] > 60 || right[0] < 200 || right[2] > 60 {
            bail!("viva_distort_warp homography mismatch: left={left:?}, right={right:?}");
        }
        // Also verify mode=1 (twirl) reads center/angle/scale/mode at exact MSL offsets
        let u_twirl = DistortWarpUniforms {
            homography: mat3_rows_to_msl_cols(IDENTITY_MAT3),
            center: [0.5, 0.5],
            amount: 1.0,
            angle: 1.8,
            scale: 1.0,
            time_sec: 0.25,
            mode: 1,
            _pad0: 0,
        };
        let twirl_out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(2),
            "viva_distort_warp",
            &split.data,
            32,
            32,
            &u_twirl.to_bytes(),
        )?;
        if twirl_out == split.data {
            bail!("viva_distort_warp mode=1 twirl produced identity output");
        }
        executed.push("viva_distort_warp");
    }

    // 4. viva_keying_channel: green-screen chroma key keys out green background and retains red subject
    {
        let mut gs = RgbaFrame::new_solid(32, 32, [35, 184, 86, 255]);
        for y in 12..20 {
            for x in 12..20 {
                gs.set_pixel(x, y, [230, 30, 40, 255]);
            }
        }
        let u = KeyingChannelUniforms {
            key_color: [35.0 / 255.0, 184.0 / 255.0, 86.0 / 255.0],
            _pad0: 0.0,
            tolerance: 0.18,
            softness: 0.10,
            despill: 0.8,
            mode: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(3),
            "viva_keying_channel",
            &gs.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let bg = out_frame.get_pixel(2, 2);
        let fg = out_frame.get_pixel(16, 16);
        if bg[3] > 10 || fg[3] < 240 {
            bail!("viva_keying_channel chroma key failed: bg={bg:?}, fg={fg:?}");
        }
        executed.push("viva_keying_channel");
    }

    // 5. viva_stylize_3d_gen: Sobel edge detector (mode=0) darkens high-gradient boundary and leaves flat areas white
    {
        let mut step = RgbaFrame::new_solid(32, 32, [0, 0, 0, 255]);
        for y in 0..32 {
            for x in 16..32 {
                step.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let u = Stylize3DGenUniforms {
            primary_color: [1.0, 0.2, 0.1],
            _pad0: 0.0,
            secondary_color: [0.1, 0.2, 1.0],
            _pad1: 0.0,
            intensity: 2.0,
            radius: 6.0,
            rx: 0.0,
            ry: 0.0,
            time_sec: 0.0,
            mode: 0,
            _pad2: [0, 0],
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(4),
            "viva_stylize_3d_gen",
            &step.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let flat = out_frame.get_pixel(4, 16);
        let edge = out_frame.get_pixel(16, 16);
        if flat[0] < 240 || edge[0] > 40 {
            bail!("viva_stylize_3d_gen Sobel edge detection failed: flat={flat:?}, edge={edge:?}");
        }
        // Also verify mode=4 (fractal noise) reads both float3 colors + intensity/radius/time_sec at exact MSL offsets
        let u_noise = Stylize3DGenUniforms {
            primary_color: [1.0, 0.0, 0.0],
            _pad0: 0.0,
            secondary_color: [0.0, 0.0, 1.0],
            _pad1: 0.0,
            intensity: 1.0,
            radius: 8.0,
            rx: 0.0,
            ry: 0.0,
            time_sec: 0.5,
            mode: 4,
            _pad2: [0, 0],
        };
        let noise_out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(4),
            "viva_stylize_3d_gen",
            &step.data,
            32,
            32,
            &u_noise.to_bytes(),
        )?;
        let noise_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: noise_out,
        };
        let np = noise_frame.get_pixel(10, 10);
        if np[1] > 10 || (np[0] as u32 + np[2] as u32) < 230 {
            bail!("viva_stylize_3d_gen mode=4 primary/secondary float3 mismatch: got {np:?}");
        }
        executed.push("viva_stylize_3d_gen");
    }

    // 6. viva_vr360_equirect: 180-degree yaw rotation swaps left/right hemispheres cleanly
    {
        let mut pano = RgbaFrame::new_solid(64, 32, [0, 0, 0, 255]);
        for y in 0..32 {
            for x in 0..64 {
                if x < 32 {
                    pano.set_pixel(x, y, [240, 20, 20, 255]);
                } else {
                    pano.set_pixel(x, y, [20, 40, 240, 255]);
                }
            }
        }
        let u = Vr360SimUniforms {
            inv_rot: mat3_rows_to_msl_cols(euler_inv_rotation_matrix(180.0, 0.0, 0.0)),
            amount: 1.0,
            time_sec: 0.0,
            mode: 0,
            _pad0: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_kernel(
            cached_kernel_source(5),
            "viva_vr360_equirect",
            &pano.data,
            64,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 64,
            height: 32,
            data: out,
        };
        let left_mid = out_frame.get_pixel(16, 16);
        let right_mid = out_frame.get_pixel(48, 16);
        if left_mid[2] < 200 || left_mid[0] > 60 || right_mid[0] < 200 || right_mid[2] > 60 {
            bail!(
                "viva_vr360_equirect 180-deg yaw mismatch: left={left_mid:?}, right={right_mid:?}"
            );
        }
        executed.push("viva_vr360_equirect");
    }

    // 7. viva_transition_blend: 50% cross-dissolve blends solid red and solid blue into purple
    {
        let a = RgbaFrame::new_solid(32, 32, [240, 20, 20, 255]);
        let b = RgbaFrame::new_solid(32, 32, [20, 20, 240, 255]);
        let u = TransitionUniforms {
            progress: 0.5,
            softness: 10.0,
            displacement: 25.0,
            direction: 0,
            mode: 0,
        };
        let out = viva_apple_sys::metal_dispatch_rgba_transition_kernel(
            cached_kernel_source(6),
            "viva_transition_blend",
            &a.data,
            &b.data,
            32,
            32,
            &u.to_bytes(),
        )?;
        let out_frame = RgbaFrame {
            width: 32,
            height: 32,
            data: out,
        };
        let mid = out_frame.get_pixel(16, 16);
        if (mid[0] as i32 - 130).abs() > 4
            || (mid[1] as i32 - 20).abs() > 4
            || (mid[2] as i32 - 130).abs() > 4
        {
            bail!("viva_transition_blend 50% dissolve mismatch: got {mid:?}");
        }
        executed.push("viva_transition_blend");
    }

    Ok(executed)
}
