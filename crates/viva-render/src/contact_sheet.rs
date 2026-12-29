//! Visual Contact-Sheet Generator (with Platform Safe-Zone Guides & Burned-In Timestamps)
//! and Stateless Component Determinism Verifier (`FC3006`).

use crate::compositor::{CompositorOptions, RouteCCompositor, save_frame_png};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use viva_effects::RgbaFrame;
use viva_timeline::TimelineDocument;

/// Target distribution platform safe-zone overlay presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlatformSafeZone {
    Douyin,
    Xiaohongshu,
    TikTok,
    YouTube,
    Bilibili,
}

/// Fractional unsafe margins (0.0..0.5) on each edge reserved by platform UI chrome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafeZoneMargins {
    pub top: f32,
    pub bottom: f32,
    pub left: f32,
    pub right: f32,
}

impl PlatformSafeZone {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "douyin" => Some(Self::Douyin),
            "xiaohongshu" | "xhs" | "red" => Some(Self::Xiaohongshu),
            "tiktok" => Some(Self::TikTok),
            "youtube" | "yt" => Some(Self::YouTube),
            "bilibili" | "bili" => Some(Self::Bilibili),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Douyin => "DOUYIN",
            Self::Xiaohongshu => "XHS",
            Self::TikTok => "TIKTOK",
            Self::YouTube => "YOUTUBE",
            Self::Bilibili => "BILIBILI",
        }
    }

    pub fn margins(self) -> SafeZoneMargins {
        match self {
            Self::Douyin => SafeZoneMargins {
                top: 0.12,
                bottom: 0.22,
                left: 0.05,
                right: 0.16,
            },
            Self::Xiaohongshu => SafeZoneMargins {
                top: 0.11,
                bottom: 0.18,
                left: 0.05,
                right: 0.14,
            },
            Self::TikTok => SafeZoneMargins {
                top: 0.12,
                bottom: 0.24,
                left: 0.05,
                right: 0.18,
            },
            Self::YouTube => SafeZoneMargins {
                top: 0.08,
                bottom: 0.15,
                left: 0.05,
                right: 0.05,
            },
            Self::Bilibili => SafeZoneMargins {
                top: 0.14,
                bottom: 0.14,
                left: 0.05,
                right: 0.08,
            },
        }
    }
}

/// Summary returned after rendering a tiled contact sheet PNG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactSheetReport {
    pub output_path: PathBuf,
    pub cols: u32,
    pub rows: u32,
    pub width: u32,
    pub height: u32,
    pub platform_safe_zone: PlatformSafeZone,
    pub timestamps: Vec<f64>,
    pub sha256: String,
}

/// Renders an `M × N` tiled contact sheet across `0..doc.duration` with burned-in timestamp bars
/// and platform safe-zone guides, saving to `output_png` and returning timestamps + SHA-256 digest.
pub fn make_contact_sheet(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    cols: u32,
    rows: u32,
    platform_safe_zone: PlatformSafeZone,
    output_png: &Path,
) -> Result<ContactSheetReport> {
    make_contact_sheet_with_root(
        compositor,
        doc,
        cols,
        rows,
        platform_safe_zone,
        output_png,
        None,
    )
}

/// Like [`make_contact_sheet`], resolving `@project/...` media paths relative to `project_root`.
pub fn make_contact_sheet_with_root(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    cols: u32,
    rows: u32,
    platform_safe_zone: PlatformSafeZone,
    output_png: &Path,
    project_root: Option<&Path>,
) -> Result<ContactSheetReport> {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let total_tiles = (cols * rows) as usize;

    let aspect = doc.height.max(1) as f64 / doc.width.max(1) as f64;
    let tile_w = 320_u32;
    let tile_h = (((tile_w as f64 * aspect).round() as u32).clamp(120, 568) / 2) * 2;
    let pad = 4_u32;

    let sheet_w = cols * tile_w + (cols + 1) * pad;
    let sheet_h = rows * tile_h + (rows + 1) * pad;
    let mut sheet = RgbaFrame::new_solid(sheet_w, sheet_h, [8, 10, 16, 255]);

    let render_opts = CompositorOptions {
        width: tile_w,
        height: tile_h,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    let dur = doc.duration.max(0.001);
    let mut timestamps = Vec::with_capacity(total_tiles);

    for idx in 0..total_tiles {
        let t = if total_tiles == 1 {
            (dur * 0.5).min((dur - 0.001).max(0.0))
        } else {
            (idx as f64 / total_tiles as f64) * dur
        };
        timestamps.push(t);

        let mut tile = compositor.render_frame(doc, t, &render_opts);
        draw_platform_safe_zone(&mut tile, platform_safe_zone);
        draw_timestamp_bar(&mut tile, idx + 1, t, platform_safe_zone);

        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = pad + col * (tile_w + pad);
        let oy = pad + row * (tile_h + pad);
        blit_frame(&mut sheet, &tile, ox, oy);
    }

    save_frame_png(&sheet, output_png)?;
    let png_bytes = fs::read(output_png).with_context(|| {
        format!(
            "Failed to read generated contact sheet '{}'",
            output_png.display()
        )
    })?;
    let mut hasher = Sha256::new();
    hasher.update(&png_bytes);
    let sha256 = hex::encode(hasher.finalize());

    Ok(ContactSheetReport {
        output_path: output_png.to_path_buf(),
        cols,
        rows,
        width: sheet_w,
        height: sheet_h,
        platform_safe_zone,
        timestamps,
        sha256,
    })
}

/// Details of a single timestamp that failed bit-identical determinism verification (`FC3006`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterminismMismatch {
    pub timestamp_sec: f64,
    pub forward_sha256: String,
    pub backward_sha256: String,
    pub differing_bytes: usize,
}

/// Result of verifying forward vs. backward stateless rendering determinism (`FC3006`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterminismReport {
    pub passed: bool,
    pub diagnostic_code: Option<String>,
    pub timestamps_checked: Vec<f64>,
    pub forward_order: Vec<f64>,
    pub backward_order: Vec<f64>,
    pub frame_hashes: Vec<String>,
    pub mismatches: Vec<DeterminismMismatch>,
}

/// Verifies bit-identical RGBA rendering determinism (`FC3006` check) by rendering `timestamps`
/// in forward order `(t0, t1, t2, ...)` and backward/permuted order `(t_{n-1}, t0, t1, ...)`
/// across independent compositor states and asserting byte-for-byte identical RGBA output.
pub fn verify_component_determinism(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    timestamps: &[f64],
) -> DeterminismReport {
    verify_component_determinism_with_root(compositor, doc, timestamps, None)
}

/// Like [`verify_component_determinism`], resolving `@project/...` assets relative to `project_root`.
pub fn verify_component_determinism_with_root(
    compositor: &RouteCCompositor,
    doc: &TimelineDocument,
    timestamps: &[f64],
    project_root: Option<&Path>,
) -> DeterminismReport {
    let opts = CompositorOptions {
        width: 320,
        height: 180,
        show_safe_zones: false,
        project_root: project_root.map(Path::to_path_buf),
    };

    let forward_order: Vec<f64> = timestamps.to_vec();
    let n = forward_order.len();
    // For (t0, t1, t2) -> (t2, t0, t1): jumps to last timestamp first, then seeks backward to t0.
    let backward_indices: Vec<usize> = if n <= 1 {
        (0..n).collect()
    } else {
        let mut idxs = Vec::with_capacity(n);
        idxs.push(n - 1);
        idxs.extend(0..n - 1);
        idxs
    };
    let backward_order: Vec<f64> = backward_indices.iter().map(|&i| forward_order[i]).collect();

    // Forward pass on provided compositor
    let mut forward_frames: Vec<RgbaFrame> = Vec::with_capacity(n);
    for &t in &forward_order {
        forward_frames.push(compositor.render_frame(doc, t, &opts));
    }

    // Backward pass on a fresh compositor so cache hits never mask non-determinism
    let fresh_compositor = RouteCCompositor::new();
    let mut backward_frames: HashMap<usize, RgbaFrame> = HashMap::with_capacity(n);
    for &idx in &backward_indices {
        let frame = fresh_compositor.render_frame(doc, forward_order[idx], &opts);
        backward_frames.insert(idx, frame);
    }

    let mut frame_hashes = Vec::with_capacity(n);
    let mut mismatches = Vec::new();
    for (idx, fwd) in forward_frames.iter().enumerate() {
        let fwd_hash = sha256_hex(&fwd.data);
        frame_hashes.push(fwd_hash.clone());
        if let Some(bwd) = backward_frames.get(&idx)
            && fwd.data != bwd.data
        {
            let diff_bytes = fwd
                .data
                .iter()
                .zip(bwd.data.iter())
                .filter(|(a, b)| a != b)
                .count()
                + fwd.data.len().abs_diff(bwd.data.len());
            mismatches.push(DeterminismMismatch {
                timestamp_sec: forward_order[idx],
                forward_sha256: fwd_hash,
                backward_sha256: sha256_hex(&bwd.data),
                differing_bytes: diff_bytes,
            });
        }
    }

    let passed = mismatches.is_empty();
    DeterminismReport {
        passed,
        diagnostic_code: if passed {
            None
        } else {
            Some("FC3006".to_string())
        },
        timestamps_checked: forward_order.clone(),
        forward_order,
        backward_order,
        frame_hashes,
        mismatches,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn blit_frame(dst: &mut RgbaFrame, src: &RgbaFrame, ox: u32, oy: u32) {
    for y in 0..src.height {
        if oy + y >= dst.height {
            break;
        }
        for x in 0..src.width {
            if ox + x >= dst.width {
                break;
            }
            dst.set_pixel(ox + x, oy + y, src.get_pixel(x, y));
        }
    }
}

fn draw_platform_safe_zone(frame: &mut RgbaFrame, platform: PlatformSafeZone) {
    let m = platform.margins();
    let w = frame.width;
    let h = frame.height;
    let x0 = ((w as f32 * m.left).round() as u32).min(w.saturating_sub(1));
    let x1 = ((w as f32 * (1.0 - m.right)).round() as u32).min(w);
    let y0 = ((h as f32 * m.top).round() as u32).min(h.saturating_sub(1));
    let y1 = ((h as f32 * (1.0 - m.bottom)).round() as u32).min(h);

    // Subtle translucent red hazard mask over platform UI chrome zones
    let hazard = [239, 68, 68, 38];
    fill_rect_blend(frame, 0, 0, w, y0, hazard);
    fill_rect_blend(frame, 0, y1, w, h.saturating_sub(y1), hazard);
    fill_rect_blend(frame, 0, y0, x0, y1.saturating_sub(y0), hazard);
    fill_rect_blend(
        frame,
        x1,
        y0,
        w.saturating_sub(x1),
        y1.saturating_sub(y0),
        hazard,
    );

    // Crisp dashed cyan/amber safe-zone border
    let border_top = [56, 189, 248, 220];
    let border_bottom = [250, 204, 21, 225];
    for x in x0..x1 {
        if (x / 4) % 2 == 0 {
            blend_pixel(frame, x, y0, border_top);
            if y1 > 0 {
                blend_pixel(frame, x, y1 - 1, border_bottom);
            }
        }
    }
    for y in y0..y1 {
        if (y / 4) % 2 == 0 {
            blend_pixel(frame, x0, y, border_top);
            if x1 > 0 {
                blend_pixel(frame, x1 - 1, y, border_bottom);
            }
        }
    }
}

fn draw_timestamp_bar(
    frame: &mut RgbaFrame,
    tile_index: usize,
    t_sec: f64,
    platform: PlatformSafeZone,
) {
    let bar_h = 16_u32.min(frame.height);
    let bar_y = frame.height.saturating_sub(bar_h);
    fill_rect_blend(frame, 0, bar_y, frame.width, bar_h, [6, 9, 16, 215]);
    // 1px accent divider line
    fill_rect_blend(frame, 0, bar_y, frame.width, 1, [56, 189, 248, 190]);

    let mins = (t_sec.max(0.0) / 60.0).floor() as u32;
    let secs = t_sec.max(0.0) % 60.0;
    let label = format!(
        "{mins:02}:{secs:05.2} #{tile_index:02} {}",
        platform.label()
    );
    draw_bitmap_text(frame, 5, bar_y + 5, &label, [241, 245, 249, 255]);
}

fn fill_rect_blend(dst: &mut RgbaFrame, rx: u32, ry: u32, rw: u32, rh: u32, src: [u8; 4]) {
    let x_end = (rx.saturating_add(rw)).min(dst.width);
    let y_end = (ry.saturating_add(rh)).min(dst.height);
    for y in ry.min(dst.height)..y_end {
        for x in rx.min(dst.width)..x_end {
            blend_pixel(dst, x, y, src);
        }
    }
}

fn blend_pixel(dst: &mut RgbaFrame, x: u32, y: u32, src: [u8; 4]) {
    if x >= dst.width || y >= dst.height || src[3] == 0 {
        return;
    }
    let a = src[3] as f32 / 255.0;
    let bg = dst.get_pixel(x, y);
    let r = (src[0] as f32 * a + bg[0] as f32 * (1.0 - a)).round() as u8;
    let g = (src[1] as f32 * a + bg[1] as f32 * (1.0 - a)).round() as u8;
    let b = (src[2] as f32 * a + bg[2] as f32 * (1.0 - a)).round() as u8;
    dst.set_pixel(x, y, [r, g, b, 255]);
}

/// Minimal 5×7 pixel bitmap font for crisp burned-in contact sheet timestamps and platform tags.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x13, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        _ => [0x00; 7],
    }
}

fn draw_bitmap_text(frame: &mut RgbaFrame, x0: u32, y0: u32, text: &str, color: [u8; 4]) {
    let mut cursor_x = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5_u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    blend_pixel(frame, cursor_x + rx, y0 + ry as u32, color);
                }
            }
        }
        cursor_x = cursor_x.saturating_add(6);
        if cursor_x + 5 >= frame.width {
            break;
        }
    }
}
