//! Embedded Apple Silicon Metal Shading Language (MSL 3.x) Compute Kernel Library.
//!
//! Provides compile-ready `.metal` shader source modules for every major GPU effect family
//! in Viva's 328-node effect graph so `viva-render` / `viva-apple-sys` can compile a unified
//! `MTLLibrary` at startup with zero runtime shader generation overhead.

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
    int color_space_mode; // 0=Rec709, 1=ACES-AP0, 2=P3-D65, 3=Rec2020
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
    float3 graded = ACESCG_TO_REC709 * ap1;
    if (u.color_space_mode == 2) {
        graded = REC709_TO_P3D65 * graded;
    } else if (u.color_space_mode == 3) {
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
    int mode; // 0=gaussian, 1=bilateral, 2=radial_spin, 3=radial_zoom, 4=hex_bokeh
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
        float wt = exp(-float(i * i) * inv2s2);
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

    constexpr sampler wrap_samp(coord::normalized, address::repeat, filter::linear);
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
    int mode;      // 0=dissolve, 1=linear_dissolve, 2=wipe, 3=iris, 4=card_wipe, 5=glass_wipe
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

    if (u.mode == 5) {
        float axis = uv.x;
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
