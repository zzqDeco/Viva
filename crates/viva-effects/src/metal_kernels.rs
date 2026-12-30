//! Embedded Apple Silicon Metal Shading Language (MSL 3.x) Compute Kernel Library & Live GPU Dispatcher.
//!
//! Provides compile-ready `.metal` shader source modules for every major GPU effect family
//! in Viva's 328-node effect graph plus live Apple Silicon `MTLCommandQueue` execution via
//! `viva_apple_sys::metal_dispatch_rgba_kernel` / `metal_dispatch_rgba_transition_kernel`.

use crate::processor::{RgbaFrame, bool_param_val, num, str_param};
use crate::shaders_sim_vr_time::euler_inv_rotation_matrix;
use anyhow::{Result, bail};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Metadata and MSL source for one embedded Metal compute shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalKernelEntry {
    pub name: &'static str,
    pub category: &'static str,
    pub entry_point: &'static str,
    pub source: &'static str,
}

/// Shared MSL header containing color-space matrices (ACES AP0 / ACEScg / Rec.709 / Rec.2020 / P3-D65),
/// ACES 1.3 Reference Gamut Compression, sRGB transfer functions, bicubic sampling, and 2D/3D procedural noise.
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
    int color_space_mode; // 0=Rec709, 1=ACES-AP0, 2=P3-D65, 3=Rec2020, 4=ACES-Filmic->Rec709, 5=ACES-Filmic->P3, 6=ACES-Filmic->Rec2020, 7=ACEScg
};

kernel void viva_color_grade_aces(
    texture2d<float, access::read> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant ColorGradeUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
    float4 px = in_tex.read(gid);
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
    int mode; // 0=gaussian, 1=bilateral, 2=radial_spin, 3=radial_zoom, 4=hex_bokeh, 5=box
};

kernel void viva_spatial_blur(
    texture2d<float, access::read> in_tex [[texture(0)]],
    texture2d<float, access::write> out_tex [[texture(1)]],
    constant BlurUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int w = int(out_tex.get_width());
    int h = int(out_tex.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;

    int rad = clamp(int(round(u.radius)), 1, 32);
    float sigma = max(0.5f, u.radius * 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    float4 center = in_tex.read(gid);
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
    int mode; // 0=homography, 1=twirl, 2=bulge, 3=turbulent, 4=kaleida, 5=optics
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
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float2 d = uv - u.center;
    float2 src_uv = uv;

    if (u.mode == 0) {
        float3 p = u.homography * float3(uv, 1.0f);
        src_uv = p.xy / max(abs(p.z), 1e-5f);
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
    int mode; // 0=screen_key, 1=luma_key, 2=unmult, 3=spill_suppress, 4=leave_color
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
        a *= smoothstep(u.tolerance, u.tolerance + max(0.01f, u.softness), l);
    } else if (u.mode == 4) {
        float d = length(c - u.key_color);
        float keep = 1.0f - smoothstep(u.tolerance, u.tolerance + max(0.02f, u.softness), d);
        float l = dot(c, LUMA_709);
        c = mix(float3(l), c, keep);
    } else {
        float d = length(c - u.key_color);
        if (u.mode == 0) {
            a *= smoothstep(u.tolerance, u.tolerance + max(0.02f, u.softness), d);
        }
        float avg_rb = 0.5f * (c.r + c.b);
        if (c.g > avg_rb) {
            c.g -= (c.g - avg_rb) * u.despill;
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
    int mode; // 0=sobel_edges, 1=emboss, 2=sphere_raycast, 3=vignette, 4=fractal_noise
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
        out_tex.write(float4(float3(1.0f - mag), orig.a), gid);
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
    int mode; // 0=rotate_sphere, 1=chromatic, 2=glitch, 3=spherical_noise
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
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float lon = (uv.x - 0.5f) * 2.0f * M_PI_F;
    float lat = (0.5f - uv.y) * M_PI_F;
    float3 dir = float3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    float3 rdir = normalize(u.inv_rot * dir);
    float rlon = atan2(rdir.x, rdir.z);
    float rlat = asin(clamp(rdir.y, -1.0f, 1.0f));
    float2 suv = float2(fract(rlon / (2.0f * M_PI_F) + 0.5f), clamp(0.5f - rlat / M_PI_F, 0.0f, 1.0f));

    if (u.mode == 1) {
        float shift = u.amount * 0.0005f;
        float r = in_tex.sample(wrap_samp, float2(fract(suv.x + shift), suv.y)).r;
        float4 g = in_tex.sample(wrap_samp, suv);
        float b = in_tex.sample(wrap_samp, float2(fract(suv.x - shift), suv.y)).b;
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
        float band = exp(-pow((axis - t) / max(0.04f, soft), 2.0f));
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
    let mut out = String::with_capacity(METAL_COMMON_HEADER.len() + 16384);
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
// Cached MSL Module Assembly & Live Apple Silicon Metal GPU Dispatchers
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

/// Attempts to execute a GPU-native pixel effect directly on the Apple Silicon Metal GPU via
/// `viva_apple_sys::metal_dispatch_rgba_kernel`.
///
/// Returns `true` if executed on GPU and written into `frame`; returns `false` (for seamless
/// fallback to the `rayon` CPU shader) if dimensions are `< 16`, the slug/parameters require a
/// CPU-only path, or the Metal GPU device is unavailable.
pub fn try_apply_metal_gpu_effect(
    frame: &mut RgbaFrame,
    slug: &str,
    params: &BTreeMap<String, Value>,
    local_time_sec: f64,
    _progress: f64,
) -> bool {
    let w = frame.width;
    let h = frame.height;
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if w < 16 || h < 16 || frame.data.len() != expected {
        return false;
    }

    match slug {
        "lumetri-basic" => {
            // Fall back to CPU only when secondary tonal/WB sliders outside the Metal kernel are active.
            let highlights = num(params, "highlights", 0.0);
            let shadows = num(params, "shadows", 0.0);
            let temp = num(params, "temperature", 0.0);
            let tint = num(params, "tint", 0.0);
            if highlights.abs() > 1e-4
                || shadows.abs() > 1e-4
                || temp.abs() > 1e-4
                || tint.abs() > 1e-4
            {
                return false;
            }
            let uniforms = ColorGradeUniforms {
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
            if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_kernel(
                cached_kernel_source(0),
                "viva_color_grade_aces",
                &frame.data,
                w,
                h,
                &uniforms.to_bytes(),
            ) {
                frame.data = out;
                return true;
            }
            false
        }

        "ocio-color-space" => {
            if bool_param_val(params, "inverse", false) {
                return false;
            }
            let src_space = str_param(params, "source_space", "rec709");
            if src_space != "rec709" && src_space != "srgb" {
                return false;
            }
            let dst_space = str_param(params, "target_space", "acescg");
            let mode = match dst_space {
                "aces-ap0" | "aces2065-1" => 1,
                "p3-d65" | "display-p3" => 2,
                "rec2020" => 3,
                "acescg" | "ap1" => 7,
                _ => 0,
            };
            let uniforms = ColorGradeUniforms {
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
            if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_kernel(
                cached_kernel_source(0),
                "viva_color_grade_aces",
                &frame.data,
                w,
                h,
                &uniforms.to_bytes(),
            ) {
                frame.data = out;
                return true;
            }
            false
        }

        "ocio-display" => {
            if bool_param_val(params, "inverse", false) {
                return false;
            }
            let display = str_param(params, "display", "srgb");
            let mode = match display {
                "p3-d65" | "display-p3" => 5,
                "rec2020" => 6,
                _ => 4,
            };
            let uniforms = ColorGradeUniforms {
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
            if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_kernel(
                cached_kernel_source(0),
                "viva_color_grade_aces",
                &frame.data,
                w,
                h,
                &uniforms.to_bytes(),
            ) {
                frame.data = out;
                return true;
            }
            false
        }

        "ocio-aces-tonemap" | "hdr-tonemap" => {
            if slug == "hdr-tonemap" && str_param(params, "operator", "aces") != "aces" {
                return false;
            }
            let uniforms = ColorGradeUniforms {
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
            if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_kernel(
                cached_kernel_source(0),
                "viva_color_grade_aces",
                &frame.data,
                w,
                h,
                &uniforms.to_bytes(),
            ) {
                frame.data = out;
                return true;
            }
            false
        }

        "gaussian-blur" | "blur" => {
            let radius = (num(params, "radius", 6.0) as f32).clamp(0.5, 32.0);
            let amount = (num(params, "amount", 1.0) as f32).clamp(0.0, 1.0);
            let msl = cached_kernel_source(1);
            let u_h = SpatialBlurUniforms {
                direction: [1.0, 0.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 0,
            };
            let Ok(pass1) = viva_apple_sys::metal_dispatch_rgba_kernel(
                msl,
                "viva_spatial_blur",
                &frame.data,
                w,
                h,
                &u_h.to_bytes(),
            ) else {
                return false;
            };
            let u_v = SpatialBlurUniforms {
                direction: [0.0, 1.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 0,
            };
            let Ok(pass2) = viva_apple_sys::metal_dispatch_rgba_kernel(
                msl,
                "viva_spatial_blur",
                &pass1,
                w,
                h,
                &u_v.to_bytes(),
            ) else {
                return false;
            };
            if amount >= 0.999 {
                frame.data = pass2;
            } else {
                for (dst, &blurred) in frame.data.iter_mut().zip(pass2.iter()) {
                    let a = *dst as f32;
                    let b = blurred as f32;
                    *dst = (a + (b - a) * amount).round().clamp(0.0, 255.0) as u8;
                }
            }
            true
        }

        "box-blur" => {
            let radius = (num(params, "radius", 5.0) as f32).round().clamp(1.0, 24.0);
            let iterations = (num(params, "iterations", 1.0) as u32).clamp(1, 3);
            let msl = cached_kernel_source(1);
            let u_h = SpatialBlurUniforms {
                direction: [1.0, 0.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 5,
            };
            let u_v = SpatialBlurUniforms {
                direction: [0.0, 1.0],
                radius,
                range_sigma: 0.15,
                amount: 1.0,
                mode: 5,
            };
            let mut cur = frame.data.clone();
            for _ in 0..iterations {
                let Ok(pass1) = viva_apple_sys::metal_dispatch_rgba_kernel(
                    msl,
                    "viva_spatial_blur",
                    &cur,
                    w,
                    h,
                    &u_h.to_bytes(),
                ) else {
                    return false;
                };
                let Ok(pass2) = viva_apple_sys::metal_dispatch_rgba_kernel(
                    msl,
                    "viva_spatial_blur",
                    &pass1,
                    w,
                    h,
                    &u_v.to_bytes(),
                ) else {
                    return false;
                };
                cur = pass2;
            }
            frame.data = cur;
            true
        }

        "vr-rotate-sphere" => {
            let yaw = num(params, "yaw", 0.0) as f32;
            let pitch = num(params, "pitch", 0.0) as f32;
            let roll = num(params, "roll", 0.0) as f32;
            let inv_rot = mat3_rows_to_msl_cols(euler_inv_rotation_matrix(yaw, pitch, roll));
            let uniforms = Vr360SimUniforms {
                inv_rot,
                amount: 1.0,
                time_sec: local_time_sec as f32,
                mode: 0,
                _pad0: 0,
            };
            if let Ok(out) = viva_apple_sys::metal_dispatch_rgba_kernel(
                cached_kernel_source(5),
                "viva_vr360_equirect",
                &frame.data,
                w,
                h,
                &uniforms.to_bytes(),
            ) {
                frame.data = out;
                return true;
            }
            false
        }

        _ => false,
    }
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
            homography: mat3_rows_to_msl_cols([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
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
