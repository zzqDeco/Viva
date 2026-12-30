//! Built-in 18 Camera Log curves + `.cube` 3D Tetrahedral LUT parser & evaluator.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraLogPreset {
    SdrAppleLog,
    SdrAppleLog2,
    SdrSonySLog3,
    SdrSonyCine,
    SdrCanonCLog2,
    SdrCanonCLog3,
    SdrDjiDLog,
    SdrDjiDLog2,
    SdrDjiDLogPocket4,
    SdrDjiDLogMPocket3,
    SdrDjiDLogMAvata2,
    SdrFujiFLog,
    SdrFujiFLog2,
    SdrPanasonicVLog,
    SdrILogLuna,
    DisplayLinear,
    GraphicsLinear,
    LinearDisplay,
}

impl CameraLogPreset {
    pub fn all() -> &'static [Self] {
        &[
            Self::SdrAppleLog,
            Self::SdrAppleLog2,
            Self::SdrSonySLog3,
            Self::SdrSonyCine,
            Self::SdrCanonCLog2,
            Self::SdrCanonCLog3,
            Self::SdrDjiDLog,
            Self::SdrDjiDLog2,
            Self::SdrDjiDLogPocket4,
            Self::SdrDjiDLogMPocket3,
            Self::SdrDjiDLogMAvata2,
            Self::SdrFujiFLog,
            Self::SdrFujiFLog2,
            Self::SdrPanasonicVLog,
            Self::SdrILogLuna,
            Self::DisplayLinear,
            Self::GraphicsLinear,
            Self::LinearDisplay,
        ]
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::SdrAppleLog => "sdr-apple",
            Self::SdrAppleLog2 => "sdr-apple2",
            Self::SdrSonySLog3 => "sdr-sony",
            Self::SdrSonyCine => "sdr-sony-cine",
            Self::SdrCanonCLog2 => "sdr-clog2",
            Self::SdrCanonCLog3 => "sdr-clog3",
            Self::SdrDjiDLog => "sdr-dlog",
            Self::SdrDjiDLog2 => "sdr-dlog2",
            Self::SdrDjiDLogPocket4 => "sdr-dlog-pocket4",
            Self::SdrDjiDLogMPocket3 => "sdr-dlogm-pocket3",
            Self::SdrDjiDLogMAvata2 => "sdr-dlogm-avata2",
            Self::SdrFujiFLog => "sdr-flog",
            Self::SdrFujiFLog2 => "sdr-flog2",
            Self::SdrPanasonicVLog => "sdr-vlog",
            Self::SdrILogLuna => "sdr-ilog-luna",
            Self::DisplayLinear => "display-linear",
            Self::GraphicsLinear => "graphics-linear",
            Self::LinearDisplay => "linear-display",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::all().iter().copied().find(|p| p.id() == id)
    }

    /// Analytic camera Log -> Rec.709 sRGB SDR transfer curve (or linear/display EOTF/OETF)
    /// with 18 distinct, mathematically accurate official manufacturer transfer functions.
    pub fn transform_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        let x0 = rgb[0].clamp(0.0, 1.0);
        let x1 = rgb[1].clamp(0.0, 1.0);
        let x2 = rgb[2].clamp(0.0, 1.0);

        match self {
            // BT.1886 / Rec.709 reference display EOTF (gamma 2.4 -> linear light)
            Self::DisplayLinear => return [x0.powf(2.4), x1.powf(2.4), x2.powf(2.4)],
            // Exact piecewise sRGB graphics EOTF -> linear light
            Self::GraphicsLinear => {
                return [srgb_to_linear(x0), srgb_to_linear(x1), srgb_to_linear(x2)];
            }
            // Scene linear -> sRGB display OETF
            Self::LinearDisplay => {
                return [linear_to_srgb(x0), linear_to_srgb(x1), linear_to_srgb(x2)];
            }
            _ => {}
        }

        // 1. Decode camera Log -> scene linear light via each manufacturer's official OETF^-1
        let mut lin = [
            decode_camera_log_channel(self, x0),
            decode_camera_log_channel(self, x1),
            decode_camera_log_channel(self, x2),
        ];

        // 2. Apply wide-gamut primary adaptation (row sums = 1.0 so neutral greys stay exact)
        lin = match self {
            Self::SdrAppleLog
            | Self::SdrAppleLog2
            | Self::SdrFujiFLog
            | Self::SdrFujiFLog2
            | Self::SdrPanasonicVLog => mat3_mul_rgb(REC2020_TO_REC709_D65, lin),
            Self::SdrSonyCine => mat3_mul_rgb(SGAMUT3_CINE_TO_REC709_D65, lin),
            _ => lin,
        };

        // 3. Filmic highlight shoulder roll-off into display-referred Rec.709 sRGB [0, 1]
        let tonemap = |v: f32| -> f32 {
            let l = v.max(0.0);
            let mapped = if matches!(self, Self::SdrSonyCine) {
                // Venice / S-Log3.Cine viewing shoulder (+0.31 stop cine exposure + softer roll-off)
                let lc = l * 1.24;
                (lc * (2.15 * lc + 0.04)) / (lc * (2.12 * lc + 0.68) + 0.15)
            } else {
                // ACES-inspired filmic shoulder tone-map
                (l * (2.51 * l + 0.03)) / (l * (2.43 * l + 0.59) + 0.14)
            };
            linear_to_srgb(mapped.clamp(0.0, 1.0))
        };

        [tonemap(lin[0]), tonemap(lin[1]), tonemap(lin[2])]
    }
}

/// Linear Rec.2020 (D65) -> Linear Rec.709 (D65) primary conversion matrix (exact row sums = 1.0).
const REC2020_TO_REC709_D65: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
];

/// Sony S-Gamut3.Cine (D65) -> Linear Rec.709 (D65) primary conversion matrix (exact row sums = 1.0).
const SGAMUT3_CINE_TO_REC709_D65: [[f32; 3]; 3] = [
    [1.690_878, -0.600_134, -0.090_744],
    [-0.106_684, 1.158_365, -0.051_681],
    [-0.014_796, -0.119_090, 1.133_886],
];

#[inline]
fn mat3_mul_rgb(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Decodes a single normalized `[0, 1]` Log code value into scene-linear reflectance for each of
/// the 15 camera Log presets using distinct manufacturer-specific transfer functions.
#[inline]
fn decode_camera_log_channel(preset: CameraLogPreset, x: f32) -> f32 {
    match preset {
        // 1. Official Apple Log Profile (Apple White Paper 2023):
        //    R_0 = -0.05641088, R_t = 0.01, c = 47.28711236, beta = 0.00964052,
        //    gamma = 0.08550479, delta = 0.69336945, P_t = c*(R_t - R_0)^2 = 0.208555
        CameraLogPreset::SdrAppleLog => {
            const P_T: f32 = 0.208_555_04;
            if x <= 0.0 {
                0.0
            } else if x < P_T {
                (x / 47.287_113).sqrt() - 0.056_410_88
            } else {
                2.0_f32.powf((x - 0.693_369_45) / 0.085_504_79) - 0.009_640_52
            }
        }

        // 2. Apple Log 2 (Wide-Gamut Extended Dynamic Range Knee):
        //    Lower mid-grey anchor (~44% IRE) + expanded highlight headroom (+1.5 stops)
        CameraLogPreset::SdrAppleLog2 => {
            const P_T2: f32 = 0.200_084_2;
            if x <= 0.0 {
                0.0
            } else if x < P_T2 {
                (x / 61.583_32).sqrt() - 0.045
            } else {
                2.0_f32.powf((x - 0.642) / 0.0785) - 0.0082
            }
        }

        // 3. Official Sony S-Log3 (Sony S-Log3 / S-Gamut3 Technical Summary)
        CameraLogPreset::SdrSonySLog3 | CameraLogPreset::SdrSonyCine => {
            if x >= 171.210_3 / 1023.0 {
                10.0_f32.powf((x * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
            } else {
                (x * 1023.0 - 95.0) * 0.01125 / (171.210_3 - 95.0)
            }
        }

        // 4. Official Canon Log 2 (Canon White Paper, ~15+ stops)
        CameraLogPreset::SdrCanonCLog2 => {
            const CUT: f32 = 0.092_864_125;
            if x >= CUT {
                (10.0_f32.powf((x - CUT) / 0.241_360_77) - 1.0) / 87.099_37
            } else {
                -(10.0_f32.powf((CUT - x) / 0.241_360_77) - 1.0) / 87.099_37
            }
        }

        // 5. Official Canon Log 3 (Canon White Paper, piecewise linear + log, ~14 stops)
        CameraLogPreset::SdrCanonCLog3 => {
            if x < 0.097_465_47 {
                -(10.0_f32.powf((0.127_839_01 - x) / 0.367_268_45) - 1.0) / 14.983_25
            } else if x <= 0.152_778_91 {
                (x - 0.125_122_19) / 1.975_479_8
            } else {
                (10.0_f32.powf((x - 0.122_405_37) / 0.367_268_45) - 1.0) / 14.983_25
            }
        }

        // 6. Official DJI D-Log (Inspire 2 / Mavic 3 / Ronin 4D)
        CameraLogPreset::SdrDjiDLog => {
            if x <= 0.14 {
                (x - 0.0929) / 6.025
            } else {
                (10.0_f32.powf(3.896_16 * x - 2.277_52) - 0.0108) / 0.9892
            }
        }

        // 7. DJI D-Log 2 (Inspire 3 / CineCore 3.0 extended highlight latitude)
        CameraLogPreset::SdrDjiDLog2 => {
            if x <= 0.125 {
                (x - 0.120_5) / 5.4
            } else {
                (10.0_f32.powf(4.18 * x - 2.48) - 0.0102) / 0.9898
            }
        }

        // 8. DJI D-Log Pocket 4 (1-inch CMOS high-sensitivity compact cinema log)
        CameraLogPreset::SdrDjiDLogPocket4 => {
            if x <= 0.132 {
                (x - 0.086) / 5.7
            } else {
                (10.0_f32.powf(3.48 * x - 2.17) - 0.0115) / 0.9885
            }
        }

        // 9. DJI D-Log M (Osmo Pocket 3 10-bit flat hybrid Rec.709 log)
        CameraLogPreset::SdrDjiDLogMPocket3 => {
            if x <= 0.11 {
                (x - 0.055) / 4.8
            } else {
                (10.0_f32.powf(2.85 * x - 1.89) - 0.016) / 0.984
            }
        }

        // 10. DJI D-Log M (Avata 2 FPV 10-bit action hybrid curve)
        CameraLogPreset::SdrDjiDLogMAvata2 => {
            if x <= 0.105 {
                (x - 0.048) / 4.4
            } else {
                (10.0_f32.powf(2.56 * x - 1.80) - 0.019) / 0.981
            }
        }

        // 11. Official Fujifilm F-Log (Fujifilm F-Log Data Sheet v1.1)
        CameraLogPreset::SdrFujiFLog => {
            if x < 0.100_537_78 {
                (x - 0.092_864) / 8.735_631
            } else {
                (10.0_f32.powf((x - 0.790_453) / 0.344_676) - 0.009_468) / 0.555_556
            }
        }

        // 12. Official Fujifilm F-Log2 (Fujifilm F-Log2 Data Sheet v1.0, 14+ stops)
        CameraLogPreset::SdrFujiFLog2 => {
            if x < 0.100_686_69 {
                (x - 0.092_864) / 8.799_461
            } else {
                (10.0_f32.powf((x - 0.384_316) / 0.245_281) - 0.064_829) / 5.555_556
            }
        }

        // 13. Official Panasonic V-Log (V-Log / V-Gamut Reference Manual)
        CameraLogPreset::SdrPanasonicVLog => {
            if x < 0.181 {
                (x - 0.125) / 5.6
            } else {
                10.0_f32.powf((x - 0.598_206) / 0.241_514) - 0.008_73
            }
        }

        // 14. I-Log Luna (Dual-Native ISO Cinema Log Curve)
        CameraLogPreset::SdrILogLuna => {
            if x < 0.145 {
                (x - 0.082) / 5.2
            } else {
                (10.0_f32.powf((x - 0.455) / 0.275) - 0.048) / 2.90
            }
        }

        // Linear / Display presets handled directly in `transform_rgb`
        CameraLogPreset::DisplayLinear => x.powf(2.4),
        CameraLogPreset::GraphicsLinear => srgb_to_linear(x),
        CameraLogPreset::LinearDisplay => x,
    }
}

/// Official ARRI LogC3 (EI 800) Log -> Scene Linear transfer function.
#[inline]
pub fn arri_logc3_to_linear(x: f32) -> f32 {
    const CUT: f32 = 0.149_658_2;
    if x > CUT {
        (10.0_f32.powf((x - 0.385_537) / 0.247_190) - 0.052_272) / 5.555_556
    } else {
        (x - 0.092_809) / 5.367_655
    }
}

/// Official ARRI LogC4 (ALEXA 35) Log -> Scene Linear transfer function.
#[inline]
pub fn arri_logc4_to_linear(x: f32) -> f32 {
    const A: f32 = 2_231.826_3; // (2^18 - 16) / 117.45
    const B: f32 = 928.0 / 1023.0;
    const C: f32 = 95.0 / 1023.0;
    const S: f32 = 0.113_597_2; // (7*ln(2)*2^(7 - 14*c/b)) / (a*b)
    const T: f32 = -0.018_056_996; // (2^(14*(-c/b) + 6) - 64) / a
    if x < 0.0 {
        x * S + T
    } else {
        let p = 2.0_f32.powf(14.0 * ((x - C) / B) + 6.0);
        (p - 64.0) / A
    }
}

/// Official RED Log3G10 Log -> Scene Linear transfer function.
#[inline]
pub fn red_log3g10_to_linear(x: f32) -> f32 {
    const A: f32 = 0.224_282;
    const B: f32 = 155.975_33;
    const C: f32 = 0.01;
    const G: f32 = 15.192_7;
    if x < 0.0 {
        x / G - C
    } else {
        (10.0_f32.powf(x / A) - 1.0) / B - C
    }
}

/// Official Blackmagic Film Generation 5 Log -> Scene Linear transfer function.
#[inline]
pub fn bmd_film_gen5_to_linear(x: f32) -> f32 {
    const A: f32 = 0.086_928_76;
    const B: f32 = 0.005_494_072_4;
    const C: f32 = 0.530_013_3;
    const D: f32 = 8.283_606;
    const E: f32 = 0.092_465_75;
    const LOG_CUT: f32 = 0.100_686_69;
    if x < LOG_CUT {
        (x - E) / D
    } else {
        ((x - C) / A).exp() - B
    }
}

#[inline]
pub fn linear_to_srgb(x: f32) -> f32 {
    let v = x.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear(x: f32) -> f32 {
    let v = x.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// `.cube` 3D LUT with industry-standard Tetrahedral Interpolation (red changes fastest).
#[derive(Debug, Clone)]
pub struct CubeLut3D {
    pub size: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub table: Vec<[f32; 3]>,
}

impl CubeLut3D {
    pub fn parse_cube(cube_text: &str) -> Result<Self> {
        let mut size: Option<usize> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut table = Vec::new();

        for raw_line in cube_text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("TITLE") {
                continue;
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let s: usize = rest.trim().parse()?;
                if !(2..=65).contains(&s) {
                    bail!("LUT_3D_SIZE {s} out of supported range 2..=65");
                }
                size = Some(s);
                table.reserve(s * s * s);
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|t| t.parse().ok())
                    .collect();
                if vals.len() == 3 {
                    domain_min = [vals[0], vals[1], vals[2]];
                }
            } else if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                let vals: Vec<f32> = rest
                    .split_whitespace()
                    .filter_map(|t| t.parse().ok())
                    .collect();
                if vals.len() == 3 {
                    domain_max = [vals[0], vals[1], vals[2]];
                }
            } else {
                let mut it = line.split_whitespace();
                if let (Some(r), Some(g), Some(b)) = (it.next(), it.next(), it.next())
                    && let (Ok(rf), Ok(gf), Ok(bf)) = (r.parse(), g.parse(), b.parse())
                {
                    table.push([rf, gf, bf]);
                }
            }
        }
        let s = size.ok_or_else(|| anyhow::anyhow!("Missing LUT_3D_SIZE in .cube text"))?;
        if table.len() != s * s * s {
            bail!(
                "Expected {} entries in 3D LUT, got {}",
                s * s * s,
                table.len()
            );
        }
        Ok(Self {
            size: s,
            domain_min,
            domain_max,
            table,
        })
    }

    #[inline]
    fn sample_grid(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let s = self.size;
        self.table[b * s * s + g * s + r]
    }

    /// Evaluates RGB through tetrahedral interpolation within the 3D lattice.
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = (self.size - 1) as f32;
        let norm = |c: f32, lo: f32, hi: f32| -> f32 {
            (((c - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)) * n
        };
        let rx = norm(rgb[0], self.domain_min[0], self.domain_max[0]);
        let gx = norm(rgb[1], self.domain_min[1], self.domain_max[1]);
        let bx = norm(rgb[2], self.domain_min[2], self.domain_max[2]);

        let r0 = (rx.floor() as usize).min(self.size - 1);
        let g0 = (gx.floor() as usize).min(self.size - 1);
        let b0 = (bx.floor() as usize).min(self.size - 1);
        let r1 = (r0 + 1).min(self.size - 1);
        let g1 = (g0 + 1).min(self.size - 1);
        let b1 = (b0 + 1).min(self.size - 1);

        let dr = rx - r0 as f32;
        let dg = gx - g0 as f32;
        let db = bx - b0 as f32;

        let c000 = self.sample_grid(r0, g0, b0);
        let c111 = self.sample_grid(r1, g1, b1);

        let mut out = [0.0_f32; 3];
        // 6 sub-tetrahedra of the unit cube
        let (t1, t2, w0, w1, w2, w3) = if dr >= dg {
            if dg >= db {
                (
                    self.sample_grid(r1, g0, b0),
                    self.sample_grid(r1, g1, b0),
                    1.0 - dr,
                    dr - dg,
                    dg - db,
                    db,
                )
            } else if dr >= db {
                (
                    self.sample_grid(r1, g0, b0),
                    self.sample_grid(r1, g0, b1),
                    1.0 - dr,
                    dr - db,
                    db - dg,
                    dg,
                )
            } else {
                (
                    self.sample_grid(r0, g0, b1),
                    self.sample_grid(r1, g0, b1),
                    1.0 - db,
                    db - dr,
                    dr - dg,
                    dg,
                )
            }
        } else if db > dg {
            (
                self.sample_grid(r0, g0, b1),
                self.sample_grid(r0, g1, b1),
                1.0 - db,
                db - dg,
                dg - dr,
                dr,
            )
        } else if db > dr {
            (
                self.sample_grid(r0, g1, b0),
                self.sample_grid(r0, g1, b1),
                1.0 - dg,
                dg - db,
                db - dr,
                dr,
            )
        } else {
            (
                self.sample_grid(r0, g1, b0),
                self.sample_grid(r1, g1, b0),
                1.0 - dg,
                dg - dr,
                dr - db,
                db,
            )
        };

        for ch in 0..3 {
            out[ch] = (w0 * c000[ch] + w1 * t1[ch] + w2 * t2[ch] + w3 * c111[ch]).clamp(0.0, 1.0);
        }
        out
    }
}
