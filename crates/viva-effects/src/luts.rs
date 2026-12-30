//! Built-in 20 Camera Log & SDR/Linear LUT presets + `.cube` 3D Tetrahedral & Trilinear LUT evaluator.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

const LUT3D_COUNT: usize = 15;
const LUT3D_SIZE: usize = 17;
const LUT3D_ENTRIES: usize = LUT3D_SIZE * LUT3D_SIZE * LUT3D_SIZE;
const LUT3D_BYTES_EACH: usize = LUT3D_ENTRIES * 3 * 2;
const LUT3D_SECTION_BYTES: usize = LUT3D_COUNT * LUT3D_BYTES_EACH;

const LUT1D_COUNT: usize = 5;
const LUT1D_SIZE: usize = 1025;
const LUT1D_BYTES_EACH: usize = LUT1D_SIZE * 2;
const LUT1D_SECTION_BYTES: usize = LUT1D_COUNT * LUT1D_BYTES_EACH;

const BANK_TOTAL_BYTES: usize = LUT3D_SECTION_BYTES + LUT1D_SECTION_BYTES;
const INV_U16_MAX: f32 = 1.0 / 65_535.0;

/// Embedded static binary bank of all 20 Flova Camera Log & SDR/Linear LUTs:
/// - 15 × `17×17×17` RGB `u16` little-endian 3D LUTs (`442,170` bytes)
/// - 5 × `1025` scalar `u16` little-endian 1D LUTs (`10,250` bytes)
///
/// Total: `452,420` bytes (~452 KB), zero runtime heap allocation, zero external file I/O.
static CAMERA_LUTS_BANK: &[u8; BANK_TOTAL_BYTES] = include_bytes!("camera_luts_bank.bin");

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
    SdrLegal,
    SdrSrgb,
}

#[derive(Clone, Copy)]
enum BankSlot {
    Lut3D(usize),
    Lut1D(usize),
}

impl CameraLogPreset {
    pub const ALL: &'static [Self] = &[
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
        Self::SdrLegal,
        Self::SdrSrgb,
    ];

    pub fn all() -> &'static [Self] {
        Self::ALL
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
            Self::SdrLegal => "sdr-legal",
            Self::SdrSrgb => "sdr-srgb",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|p| p.id() == id)
    }

    #[inline]
    fn bank_slot(self) -> BankSlot {
        match self {
            Self::SdrAppleLog => BankSlot::Lut3D(0),
            Self::SdrAppleLog2 => BankSlot::Lut3D(1),
            Self::SdrSonySLog3 => BankSlot::Lut3D(2),
            Self::SdrSonyCine => BankSlot::Lut3D(3),
            Self::SdrCanonCLog2 => BankSlot::Lut3D(4),
            Self::SdrCanonCLog3 => BankSlot::Lut3D(5),
            Self::SdrDjiDLog => BankSlot::Lut3D(6),
            Self::SdrDjiDLog2 => BankSlot::Lut3D(7),
            Self::SdrDjiDLogPocket4 => BankSlot::Lut3D(8),
            Self::SdrDjiDLogMPocket3 => BankSlot::Lut3D(9),
            Self::SdrDjiDLogMAvata2 => BankSlot::Lut3D(10),
            Self::SdrFujiFLog => BankSlot::Lut3D(11),
            Self::SdrFujiFLog2 => BankSlot::Lut3D(12),
            Self::SdrPanasonicVLog => BankSlot::Lut3D(13),
            Self::SdrILogLuna => BankSlot::Lut3D(14),
            Self::DisplayLinear => BankSlot::Lut1D(0),
            Self::GraphicsLinear => BankSlot::Lut1D(1),
            Self::LinearDisplay => BankSlot::Lut1D(2),
            Self::SdrLegal => BankSlot::Lut1D(3),
            Self::SdrSrgb => BankSlot::Lut1D(4),
        }
    }

    /// Evaluates the exact embedded Camera Log / SDR / Linear LUT for `rgb` in `[0.0, 1.0]`
    /// using O(1) tetrahedral interpolation on the 17³ `u16` bank (for the 15 3D presets) and
    /// linear interpolation on the 1025-knot `u16` bank (for the 5 1D presets).
    #[inline]
    pub fn transform_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        match self.bank_slot() {
            BankSlot::Lut3D(idx) => eval_bank_3d_tetrahedral(idx, rgb),
            BankSlot::Lut1D(idx) => [
                eval_bank_1d_linear(idx, rgb[0]),
                eval_bank_1d_linear(idx, rgb[1]),
                eval_bank_1d_linear(idx, rgb[2]),
            ],
        }
    }

    /// Evaluates the exact embedded Camera Log / SDR / Linear LUT for `rgb` in `[0.0, 1.0]`
    /// using standard 8-corner trilinear interpolation on the 17³ `u16` bank (for 3D presets)
    /// and linear interpolation on the 1025-knot `u16` bank (for 1D presets).
    #[inline]
    pub fn transform_rgb_trilinear(self, rgb: [f32; 3]) -> [f32; 3] {
        match self.bank_slot() {
            BankSlot::Lut3D(idx) => eval_bank_3d_trilinear(idx, rgb),
            BankSlot::Lut1D(idx) => [
                eval_bank_1d_linear(idx, rgb[0]),
                eval_bank_1d_linear(idx, rgb[1]),
                eval_bank_1d_linear(idx, rgb[2]),
            ],
        }
    }
}

#[inline]
fn read_bank_3d_knot(lut_idx: usize, r: usize, g: usize, b: usize) -> [f32; 3] {
    let base = lut_idx * LUT3D_BYTES_EACH + (b * LUT3D_SIZE * LUT3D_SIZE + g * LUT3D_SIZE + r) * 6;
    let r_u16 = u16::from_le_bytes([CAMERA_LUTS_BANK[base], CAMERA_LUTS_BANK[base + 1]]);
    let g_u16 = u16::from_le_bytes([CAMERA_LUTS_BANK[base + 2], CAMERA_LUTS_BANK[base + 3]]);
    let b_u16 = u16::from_le_bytes([CAMERA_LUTS_BANK[base + 4], CAMERA_LUTS_BANK[base + 5]]);
    [
        r_u16 as f32 * INV_U16_MAX,
        g_u16 as f32 * INV_U16_MAX,
        b_u16 as f32 * INV_U16_MAX,
    ]
}

#[inline]
fn eval_bank_3d_tetrahedral(lut_idx: usize, rgb: [f32; 3]) -> [f32; 3] {
    const MAX_I: usize = LUT3D_SIZE - 1;
    const N: f32 = MAX_I as f32;
    let rx = rgb[0].clamp(0.0, 1.0) * N;
    let gx = rgb[1].clamp(0.0, 1.0) * N;
    let bx = rgb[2].clamp(0.0, 1.0) * N;

    let r0 = (rx.floor() as usize).min(MAX_I);
    let g0 = (gx.floor() as usize).min(MAX_I);
    let b0 = (bx.floor() as usize).min(MAX_I);
    let r1 = (r0 + 1).min(MAX_I);
    let g1 = (g0 + 1).min(MAX_I);
    let b1 = (b0 + 1).min(MAX_I);

    let dr = rx - r0 as f32;
    let dg = gx - g0 as f32;
    let db = bx - b0 as f32;

    let c000 = read_bank_3d_knot(lut_idx, r0, g0, b0);
    let c111 = read_bank_3d_knot(lut_idx, r1, g1, b1);

    let (t1, t2, w0, w1, w2, w3) = if dr >= dg {
        if dg >= db {
            (
                read_bank_3d_knot(lut_idx, r1, g0, b0),
                read_bank_3d_knot(lut_idx, r1, g1, b0),
                1.0 - dr,
                dr - dg,
                dg - db,
                db,
            )
        } else if dr >= db {
            (
                read_bank_3d_knot(lut_idx, r1, g0, b0),
                read_bank_3d_knot(lut_idx, r1, g0, b1),
                1.0 - dr,
                dr - db,
                db - dg,
                dg,
            )
        } else {
            (
                read_bank_3d_knot(lut_idx, r0, g0, b1),
                read_bank_3d_knot(lut_idx, r1, g0, b1),
                1.0 - db,
                db - dr,
                dr - dg,
                dg,
            )
        }
    } else if db > dg {
        (
            read_bank_3d_knot(lut_idx, r0, g0, b1),
            read_bank_3d_knot(lut_idx, r0, g1, b1),
            1.0 - db,
            db - dg,
            dg - dr,
            dr,
        )
    } else if db > dr {
        (
            read_bank_3d_knot(lut_idx, r0, g1, b0),
            read_bank_3d_knot(lut_idx, r0, g1, b1),
            1.0 - dg,
            dg - db,
            db - dr,
            dr,
        )
    } else {
        (
            read_bank_3d_knot(lut_idx, r0, g1, b0),
            read_bank_3d_knot(lut_idx, r1, g1, b0),
            1.0 - dg,
            dg - dr,
            dr - db,
            db,
        )
    };

    [
        (w0 * c000[0] + w1 * t1[0] + w2 * t2[0] + w3 * c111[0]).clamp(0.0, 1.0),
        (w0 * c000[1] + w1 * t1[1] + w2 * t2[1] + w3 * c111[1]).clamp(0.0, 1.0),
        (w0 * c000[2] + w1 * t1[2] + w2 * t2[2] + w3 * c111[2]).clamp(0.0, 1.0),
    ]
}

#[inline]
fn eval_bank_3d_trilinear(lut_idx: usize, rgb: [f32; 3]) -> [f32; 3] {
    const MAX_I: usize = LUT3D_SIZE - 1;
    const N: f32 = MAX_I as f32;
    let rx = rgb[0].clamp(0.0, 1.0) * N;
    let gx = rgb[1].clamp(0.0, 1.0) * N;
    let bx = rgb[2].clamp(0.0, 1.0) * N;

    let r0 = (rx.floor() as usize).min(MAX_I);
    let g0 = (gx.floor() as usize).min(MAX_I);
    let b0 = (bx.floor() as usize).min(MAX_I);
    let r1 = (r0 + 1).min(MAX_I);
    let g1 = (g0 + 1).min(MAX_I);
    let b1 = (b0 + 1).min(MAX_I);

    let dr = rx - r0 as f32;
    let dg = gx - g0 as f32;
    let db = bx - b0 as f32;

    let c000 = read_bank_3d_knot(lut_idx, r0, g0, b0);
    let c100 = read_bank_3d_knot(lut_idx, r1, g0, b0);
    let c010 = read_bank_3d_knot(lut_idx, r0, g1, b0);
    let c110 = read_bank_3d_knot(lut_idx, r1, g1, b0);
    let c001 = read_bank_3d_knot(lut_idx, r0, g0, b1);
    let c101 = read_bank_3d_knot(lut_idx, r1, g0, b1);
    let c011 = read_bank_3d_knot(lut_idx, r0, g1, b1);
    let c111 = read_bank_3d_knot(lut_idx, r1, g1, b1);

    let mut out = [0.0_f32; 3];
    for ch in 0..3 {
        let c00 = c000[ch] + (c100[ch] - c000[ch]) * dr;
        let c10 = c010[ch] + (c110[ch] - c010[ch]) * dr;
        let c01 = c001[ch] + (c101[ch] - c001[ch]) * dr;
        let c11 = c011[ch] + (c111[ch] - c011[ch]) * dr;
        let c0 = c00 + (c10 - c00) * dg;
        let c1 = c01 + (c11 - c01) * dg;
        out[ch] = (c0 + (c1 - c0) * db).clamp(0.0, 1.0);
    }
    out
}

#[inline]
fn eval_bank_1d_linear(lut_idx: usize, x: f32) -> f32 {
    const MAX_I: usize = LUT1D_SIZE - 1;
    const N: f32 = MAX_I as f32;
    let fx = x.clamp(0.0, 1.0) * N;
    let i0 = (fx.floor() as usize).min(MAX_I);
    let i1 = (i0 + 1).min(MAX_I);
    let t = fx - i0 as f32;

    let base = LUT3D_SECTION_BYTES + lut_idx * LUT1D_BYTES_EACH;
    let o0 = base + i0 * 2;
    let o1 = base + i1 * 2;
    let v0 =
        u16::from_le_bytes([CAMERA_LUTS_BANK[o0], CAMERA_LUTS_BANK[o0 + 1]]) as f32 * INV_U16_MAX;
    let v1 =
        u16::from_le_bytes([CAMERA_LUTS_BANK[o1], CAMERA_LUTS_BANK[o1 + 1]]) as f32 * INV_U16_MAX;
    (v0 + (v1 - v0) * t).clamp(0.0, 1.0)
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

    /// Evaluates RGB through standard 8-corner trilinear interpolation within the 3D lattice.
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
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
        let c100 = self.sample_grid(r1, g0, b0);
        let c010 = self.sample_grid(r0, g1, b0);
        let c110 = self.sample_grid(r1, g1, b0);
        let c001 = self.sample_grid(r0, g0, b1);
        let c101 = self.sample_grid(r1, g0, b1);
        let c011 = self.sample_grid(r0, g1, b1);
        let c111 = self.sample_grid(r1, g1, b1);

        let mut out = [0.0_f32; 3];
        for ch in 0..3 {
            let c00 = c000[ch] + (c100[ch] - c000[ch]) * dr;
            let c10 = c010[ch] + (c110[ch] - c010[ch]) * dr;
            let c01 = c001[ch] + (c101[ch] - c001[ch]) * dr;
            let c11 = c011[ch] + (c111[ch] - c011[ch]) * dr;
            let c0 = c00 + (c10 - c00) * dg;
            let c1 = c01 + (c11 - c01) * dg;
            out[ch] = (c0 + (c1 - c0) * db).clamp(0.0, 1.0);
        }
        out
    }
}
