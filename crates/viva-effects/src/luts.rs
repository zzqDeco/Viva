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

    /// Analytic camera Log -> Rec.709 sRGB SDR transfer curve with highlight shoulder roll-off.
    pub fn transform_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        let map_channel = |v: f32| -> f32 {
            let x = v.clamp(0.0, 1.0);
            let lin = match self {
                Self::SdrAppleLog | Self::SdrAppleLog2 => {
                    if x < 0.056_410_88 {
                        (x / 47.287_113).max(0.0)
                    } else {
                        2.0_f32.powf((x - 0.693_369_45) / 0.085_504_79) - 0.009_640_52
                    }
                }
                Self::SdrSonySLog3 | Self::SdrSonyCine => {
                    if x >= 171.210_3 / 1023.0 {
                        10.0_f32.powf((x * 1023.0 - 420.0) / 261.5) * (0.18 + 0.01) - 0.01
                    } else {
                        (x * 1023.0 - 95.0) * 0.01125 / (171.210_3 - 95.0)
                    }
                }
                Self::SdrCanonCLog2 | Self::SdrCanonCLog3 => {
                    (10.0_f32.powf((x - 0.092_864_126) / 0.241_360_77) - 1.0) / 87.099_38
                }
                Self::SdrPanasonicVLog => {
                    if x < 0.181 {
                        (x - 0.125) / 5.6
                    } else {
                        10.0_f32.powf((x - 0.598206) / 0.241514) - 0.00873
                    }
                }
                Self::SdrFujiFLog | Self::SdrFujiFLog2 => {
                    (10.0_f32.powf((x - 0.385537) / 0.344676) - 0.037584) / 0.555556
                }
                Self::SdrDjiDLog
                | Self::SdrDjiDLog2
                | Self::SdrDjiDLogPocket4
                | Self::SdrDjiDLogMPocket3
                | Self::SdrDjiDLogMAvata2
                | Self::SdrILogLuna => {
                    if x <= 0.14 {
                        (x - 0.0929) / 6.025
                    } else {
                        (10.0_f32.powf(3.89616 * x - 2.27752) - 0.0108) / 0.9892
                    }
                }
                Self::DisplayLinear | Self::GraphicsLinear => x.powf(2.2),
                Self::LinearDisplay => return linear_to_srgb(x),
            };
            // ACES-inspired filmic shoulder tone-map to [0, 1] then sRGB encode
            let l = lin.max(0.0);
            let mapped = (l * (2.51 * l + 0.03)) / (l * (2.43 * l + 0.59) + 0.14);
            linear_to_srgb(mapped.clamp(0.0, 1.0))
        };
        [
            map_channel(rgb[0]),
            map_channel(rgb[1]),
            map_channel(rgb[2]),
        ]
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
