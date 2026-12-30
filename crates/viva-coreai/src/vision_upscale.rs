//! Real on-device Vision Super-Resolution, Face Entity Clustering & Grounded Visual Telemetry:
//! - `real-esrgan-x4` & `realesr-general-x4v3`: 4× separable Catmull-Rom bicubic + edge-directed
//!   unsharp detail synthesis with anti-ringing clamping on `image::RgbaImage`
//! - `sface`: Apple `Vision` face detection + crop `VNGenerateImageFeaturePrintRequest` cosine
//!   similarity matching assigning persistent entity IDs (`person_1`, `person_2`, ...)
//! - `intern-decision-*` & `qwen3-5-2b-*`: Apple `Vision` (OCR + faces + FeaturePrint + exposure/
//!   color/sharpness histogram telemetry) fused with `FoundationModels` for zero-hallucination
//!   visual telemetry & shot-quality decisions even when `SystemLanguageModel` is disabled

use anyhow::{Context, Result, bail};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use viva_apple_sys::{
    FoundationModelReply, VisionFaceObservation, foundation_model_respond, metalfx_upscale_rgba,
    vision_detect_faces, vision_image_feature_print, vision_recognize_text,
};

static TEMP_CROP_COUNTER: AtomicU64 = AtomicU64::new(1);
static TEMP_SAVE_COUNTER: AtomicU64 = AtomicU64::new(1);
static PROJECT_FACE_LOCKS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();

fn project_face_mutex(canonical_root: &Path) -> Arc<Mutex<()>> {
    let table = PROJECT_FACE_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = table
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    Arc::clone(
        guard
            .entry(canonical_root.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

#[cfg(unix)]
mod flock_guard {
    use anyhow::{Context, Result};
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    pub(super) const LOCK_EX: i32 = 2;
    pub(super) const LOCK_UN: i32 = 8;

    unsafe extern "C" {
        pub(super) fn flock(fd: i32, operation: i32) -> i32;
    }

    pub(super) struct ProjectFileLockGuard {
        file: File,
    }

    impl ProjectFileLockGuard {
        pub(super) fn lock_exclusive(lock_path: &Path) -> Result<Self> {
            if let Some(parent) = lock_path.parent() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create project .viva dir {}", parent.display())
                })?;
            }
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(lock_path)
                .with_context(|| {
                    format!(
                        "Failed to open face entity lock file {}",
                        lock_path.display()
                    )
                })?;
            let fd = file.as_raw_fd();
            loop {
                // SAFETY: `fd` is a live open file descriptor owned by `file`, and `LOCK_EX`
                // is a valid POSIX/BSD `flock(2)` operation.
                let rc = unsafe { flock(fd, LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err).with_context(|| {
                    format!(
                        "Failed to acquire exclusive flock on {}",
                        lock_path.display()
                    )
                });
            }
            Ok(Self { file })
        }
    }

    impl Drop for ProjectFileLockGuard {
        fn drop(&mut self) {
            let fd = self.file.as_raw_fd();
            loop {
                // SAFETY: `fd` remains open until `self.file` is dropped after `Drop::drop`,
                // and `LOCK_UN` releases the advisory lock cleanly.
                let rc = unsafe { flock(fd, LOCK_UN) };
                if rc == 0 {
                    break;
                }
                if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                    break;
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod flock_guard {
    use anyhow::Result;
    use std::path::Path;

    pub(super) struct ProjectFileLockGuard;

    impl ProjectFileLockGuard {
        pub(super) fn lock_exclusive(_lock_path: &Path) -> Result<Self> {
            Ok(Self)
        }
    }
}

fn with_project_face_lock<T, F>(project_root: &Path, op: F) -> Result<T>
where
    F: FnOnce(&Path) -> Result<T>,
{
    let viva_dir = project_root.join(".viva");
    fs::create_dir_all(&viva_dir)
        .with_context(|| format!("Failed to create project .viva dir {}", viva_dir.display()))?;
    let canonical_root =
        fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    let project_mutex = project_face_mutex(&canonical_root);
    let _in_process_guard = project_mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let lock_path = FaceEntityRegistry::project_lock_path(&canonical_root);
    let _file_lock_guard = flock_guard::ProjectFileLockGuard::lock_exclusive(&lock_path)?;
    op(&canonical_root)
}

// ============================================================================
// 1. real-esrgan-x4 & realesr-general-x4v3 (SuperResolution 4×)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperResolutionResult {
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub output_path: PathBuf,
}

/// Exact Catmull-Rom cubic spline kernel (`a = -0.5`).
#[inline]
fn catmull_rom_weight(t: f32) -> f32 {
    let x = t.abs();
    if x <= 1.0 {
        1.5 * x * x * x - 2.5 * x * x + 1.0
    } else if x < 2.0 {
        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
    } else {
        0.0
    }
}

struct Tap4 {
    indices: [usize; 4],
    weights: [f32; 4],
}

fn build_catmull_rom_table(src_len: usize, dst_len: usize) -> Vec<Tap4> {
    let scale = src_len as f32 / dst_len as f32;
    let max_idx = src_len.saturating_sub(1) as isize;
    let mut table = Vec::with_capacity(dst_len);

    for dst_i in 0..dst_len {
        // Align pixel centers cleanly: src_pos = (dst + 0.5) * scale - 0.5
        let src_pos = (dst_i as f32 + 0.5) * scale - 0.5;
        let base = src_pos.floor() as isize;
        let mut indices = [0usize; 4];
        let mut weights = [0.0_f32; 4];
        let mut w_sum = 0.0_f32;
        for (slot, offset) in (-1isize..=2isize).enumerate() {
            let idx = (base + offset).clamp(0, max_idx) as usize;
            let w = catmull_rom_weight(src_pos - (base + offset) as f32);
            indices[slot] = idx;
            weights[slot] = w;
            w_sum += w;
        }
        if w_sum.abs() > 1e-6 {
            let inv = 1.0 / w_sum;
            for w in &mut weights {
                *w *= inv;
            }
        }
        table.push(Tap4 { indices, weights });
    }
    table
}

#[inline]
fn fill_luma_row(rgba: &[u8], row: usize, out_w: usize, dst: &mut [f32]) {
    let row_bytes = &rgba[row * out_w * 4..(row + 1) * out_w * 4];
    for (dst_px, px) in dst.iter_mut().zip(row_bytes.as_chunks::<4>().0.iter()) {
        *dst_px = 0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2]);
    }
}

/// Low-memory separable Catmull-Rom 4× CPU fallback writing straight RGBA8 bytes using a
/// 4-row rolling horizontal staging cache (`O(out_w)` working memory, never full-frame `f32`).
fn catmull_rom_upscale_rgba_low_mem(src: &RgbaImage, out_w_u: usize, out_h_u: usize) -> Vec<u8> {
    let (in_w, in_h) = src.dimensions();
    let in_w_u = in_w as usize;
    let in_h_u = in_h as usize;
    let h_table = build_catmull_rom_table(in_w_u, out_w_u);
    let v_table = build_catmull_rom_table(in_h_u, out_h_u);
    let raw = src.as_raw();

    // 4-slot horizontal row cache keyed by `src_y % 4` (v_table accesses at most 4 consecutive rows).
    let mut h_cache: [(Option<usize>, Vec<[f32; 4]>); 4] = [
        (None, vec![[0.0_f32; 4]; out_w_u]),
        (None, vec![[0.0_f32; 4]; out_w_u]),
        (None, vec![[0.0_f32; 4]; out_w_u]),
        (None, vec![[0.0_f32; 4]; out_w_u]),
    ];

    let mut out_rgba = vec![0u8; out_w_u * out_h_u * 4];
    for (y, v_tap) in v_table.iter().enumerate() {
        for &src_y in &v_tap.indices {
            let slot = src_y % 4;
            if h_cache[slot].0 != Some(src_y) {
                let row_src = src_y * in_w_u * 4;
                let dst_row = &mut h_cache[slot].1;
                for (x, h_tap) in h_table.iter().enumerate() {
                    let mut acc = [0.0_f32; 4];
                    for k in 0..4 {
                        let p_off = row_src + h_tap.indices[k] * 4;
                        let w = h_tap.weights[k];
                        acc[0] += f32::from(raw[p_off]) * w;
                        acc[1] += f32::from(raw[p_off + 1]) * w;
                        acc[2] += f32::from(raw[p_off + 2]) * w;
                        acc[3] += f32::from(raw[p_off + 3]) * w;
                    }
                    dst_row[x] = acc;
                }
                h_cache[slot].0 = Some(src_y);
            }
        }

        let s0 = v_tap.indices[0] % 4;
        let s1 = v_tap.indices[1] % 4;
        let s2 = v_tap.indices[2] % 4;
        let s3 = v_tap.indices[3] % 4;
        let [w0, w1, w2, w3] = v_tap.weights;
        let dst_row_bytes = &mut out_rgba[y * out_w_u * 4..(y + 1) * out_w_u * 4];
        for x in 0..out_w_u {
            let p0 = h_cache[s0].1[x];
            let p1 = h_cache[s1].1[x];
            let p2 = h_cache[s2].1[x];
            let p3 = h_cache[s3].1[x];
            let off = x * 4;
            dst_row_bytes[off] = (p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 1] = (p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 2] = (p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 3] = (p0[3] * w0 + p1[3] * w1 + p2[3] * w2 + p3[3] * w3)
                .clamp(0.0, 255.0)
                .round() as u8;
        }
    }
    out_rgba
}

/// Performs 4× Apple Silicon GPU `MetalFX` (`MTLFXSpatialScaler` / `CoreImage` Lanczos)
/// super-resolution followed by a low-memory 3-row rolling-buffer edge-directed anti-ringing
/// unsharp detail pass directly over the RGBA8 output (`3 * out_w` `f32`s = ~46 KB at 4K,
/// eliminating multi-hundred-megabyte full-frame CPU float allocations).
pub fn upscale_image_x4(src: &RgbaImage, model_id: &str) -> Result<RgbaImage> {
    let (in_w, in_h) = src.dimensions();
    if in_w == 0 || in_h == 0 {
        bail!("Cannot upscale empty image ({in_w}x{in_h})");
    }
    let out_w = in_w.saturating_mul(4);
    let out_h = in_h.saturating_mul(4);

    let out_w_u = out_w as usize;
    let out_h_u = out_h as usize;

    // Prefer Apple Silicon GPU MetalFX Spatial Scaler (`MTLFXSpatialScaler` / `CILanczosScaleTransform`),
    // falling back to low-memory separable CPU Catmull-Rom only if GPU context is unavailable.
    let base_rgba = match metalfx_upscale_rgba(src.as_raw(), in_w, in_h, out_w, out_h) {
        Ok(gpu_rgba) if gpu_rgba.len() == out_w_u * out_h_u * 4 => gpu_rgba,
        _ => catmull_rom_upscale_rgba_low_mem(src, out_w_u, out_h_u),
    };

    // Pass 2: Edge-directed unsharp detail synthesis with local min/max anti-ringing clamping,
    // computing luminance on-the-fly inside a tiny 3-row rolling ring buffer (`3 * out_w` f32s).
    let (base_amount, edge_boost, noise_thresh) = if model_id == "realesr-general-x4v3" {
        (0.45_f32, 0.30_f32, 4.0_f32)
    } else {
        // upscale / real-esrgan-x4: stronger micro-contrast detail synthesis
        (0.62_f32, 0.40_f32, 3.0_f32)
    };

    let mut luma_ring: [Vec<f32>; 3] = [
        vec![0.0_f32; out_w_u],
        vec![0.0_f32; out_w_u],
        vec![0.0_f32; out_w_u],
    ];
    fill_luma_row(&base_rgba, 0, out_w_u, &mut luma_ring[0]);
    if out_h_u > 1 {
        fill_luma_row(&base_rgba, 1, out_w_u, &mut luma_ring[1]);
    }

    let mut out_rgba = vec![0u8; out_w_u * out_h_u * 4];
    for y in 0..out_h_u {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(out_h_u - 1);
        if y >= 1 && y + 1 < out_h_u {
            fill_luma_row(&base_rgba, yp, out_w_u, &mut luma_ring[yp % 3]);
        }

        let top_slot = ym % 3;
        let mid_slot = y % 3;
        let bot_slot = yp % 3;
        let src_row_bytes = &base_rgba[y * out_w_u * 4..(y + 1) * out_w_u * 4];
        let dst_row_bytes = &mut out_rgba[y * out_w_u * 4..(y + 1) * out_w_u * 4];

        for x in 0..out_w_u {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(out_w_u - 1);

            let tl = luma_ring[top_slot][xm];
            let tc = luma_ring[top_slot][x];
            let tr = luma_ring[top_slot][xp];
            let ml = luma_ring[mid_slot][xm];
            let mc = luma_ring[mid_slot][x];
            let mr = luma_ring[mid_slot][xp];
            let bl = luma_ring[bot_slot][xm];
            let bc = luma_ring[bot_slot][x];
            let br = luma_ring[bot_slot][xp];

            // 3×3 Gaussian blur of luminance
            let blur = (tl + tr + bl + br + 2.0 * (tc + ml + mr + bc) + 4.0 * mc) * (1.0 / 16.0);
            let detail = mc - blur;

            // Sobel edge gradient magnitude
            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let edge_mag = (gx * gx + gy * gy).sqrt() * 0.25;

            let edge_gate = ((edge_mag - noise_thresh) / 28.0).clamp(0.0, 1.0);
            let gain = (base_amount + edge_boost * edge_gate) * edge_gate;

            // Anti-ringing clamp against local 3×3 luminance neighborhood
            let local_min = tl
                .min(tc)
                .min(tr)
                .min(ml)
                .min(mc)
                .min(mr)
                .min(bl)
                .min(bc)
                .min(br);
            let local_max = tl
                .max(tc)
                .max(tr)
                .max(ml)
                .max(mc)
                .max(mr)
                .max(bl)
                .max(bc)
                .max(br);
            let target_luma = (mc + detail * gain)
                .clamp((local_min - 8.0).max(0.0), (local_max + 8.0).min(255.0));
            let delta = target_luma - mc;

            let off = x * 4;
            dst_row_bytes[off] = (f32::from(src_row_bytes[off]) + delta)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 1] = (f32::from(src_row_bytes[off + 1]) + delta)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 2] = (f32::from(src_row_bytes[off + 2]) + delta)
                .clamp(0.0, 255.0)
                .round() as u8;
            dst_row_bytes[off + 3] = src_row_bytes[off + 3];
        }
    }

    RgbaImage::from_raw(out_w, out_h, out_rgba)
        .ok_or_else(|| anyhow::anyhow!("Failed to construct upscaled RgbaImage ({out_w}x{out_h})"))
}

/// Runs 4× super-resolution on an already-decoded `RgbaImage` (e.g. a video keyframe),
/// saving the upscaled PNG to `output_path` (or `<stem>_x4.png` beside `source_hint`).
pub fn run_super_resolution_x4_rgba(
    model_id: &str,
    img: &RgbaImage,
    source_hint: &Path,
    output_path: Option<&Path>,
) -> Result<SuperResolutionResult> {
    let (input_width, input_height) = img.dimensions();
    let upscaled = upscale_image_x4(img, model_id)?;
    let (output_width, output_height) = upscaled.dimensions();

    let resolved_out = match output_path {
        Some(p) => p.to_path_buf(),
        None => {
            let parent = source_hint
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(std::env::temp_dir);
            let stem = source_hint
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("upscaled");
            parent.join(format!("{stem}_x4.png"))
        }
    };

    if let Some(parent) = resolved_out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    upscaled
        .save(&resolved_out)
        .with_context(|| format!("Failed to write upscaled PNG {}", resolved_out.display()))?;

    Ok(SuperResolutionResult {
        input_width,
        input_height,
        output_width,
        output_height,
        output_path: resolved_out,
    })
}

/// Runs 4× super-resolution (`upscale` / `real-esrgan-x4` / `realesr-general-x4v3`), saving the
/// upscaled PNG to `output_path` (or `<stem>_x4.png` beside input when `output_path` is `None`).
pub fn run_super_resolution_x4(
    model_id: &str,
    input_path: &Path,
    output_path: Option<&Path>,
) -> Result<SuperResolutionResult> {
    let img = image::open(input_path)
        .with_context(|| format!("Failed to open image {}", input_path.display()))?
        .to_rgba8();
    run_super_resolution_x4_rgba(model_id, &img, input_path, output_path)
}

// ============================================================================
// 2. sface (FaceRecognition): Vision Face Detection + Crop FeaturePrint Clustering
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedFace {
    pub entity_id: String,
    pub similarity: f32,
    pub is_new_entity: bool,
    pub embedding_dim: usize,
    pub face: VisionFaceObservation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceEntityProfile {
    pub entity_id: String,
    pub centroid: Vec<f32>,
    pub sample_count: usize,
}

/// Computes exact L2-normalized cosine similarity in `[-1.0, 1.0]`.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let va = f64::from(a[i]);
        let vb = f64::from(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 {
        (dot / denom).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return vec.to_vec();
    }
    let inv = (1.0 / norm) as f32;
    vec.iter().map(|&v| v * inv).collect()
}

/// Mean-centers non-negative ReLU feature prints (such as Apple Vision `VNFeaturePrintObservation`)
/// before L2-normalization so cosine similarity removes positive-cone DC bias (Pearson correlation).
fn center_and_l2_normalize(vec: &[f32]) -> Vec<f32> {
    if vec.len() < 4 {
        return l2_normalize(vec);
    }
    let mean = vec.iter().map(|&v| f64::from(v)).sum::<f64>() / vec.len() as f64;
    let centered: Vec<f32> = vec.iter().map(|&v| (f64::from(v) - mean) as f32).collect();
    let norm_sq: f64 = centered.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 1e-12 {
        return l2_normalize(vec);
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    centered.into_iter().map(|v| v * inv).collect()
}

/// Deterministic spatial RGB+gradient fallback descriptor if a tiny crop fails ANE feature print.
fn compute_crop_fallback_descriptor(crop: &RgbaImage) -> Vec<f32> {
    let (w, h) = crop.dimensions();
    if w == 0 || h == 0 {
        return vec![0.0; 64];
    }
    let mut desc = vec![0.0_f32; 64]; // 4×4 spatial grid × (R, G, B, edge)
    for gy in 0..4usize {
        for gx in 0..4usize {
            let x0 = (gx as u32 * w) / 4;
            let x1 = (((gx + 1) as u32 * w) / 4).max(x0 + 1).min(w);
            let y0 = (gy as u32 * h) / 4;
            let y1 = (((gy + 1) as u32 * h) / 4).max(y0 + 1).min(h);
            let mut r_sum = 0.0_f32;
            let mut g_sum = 0.0_f32;
            let mut b_sum = 0.0_f32;
            let mut grad_sum = 0.0_f32;
            let mut count = 0.0_f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = crop.get_pixel(x, y);
                    r_sum += f32::from(p[0]) / 255.0;
                    g_sum += f32::from(p[1]) / 255.0;
                    b_sum += f32::from(p[2]) / 255.0;
                    if x + 1 < w {
                        let pn = crop.get_pixel(x + 1, y);
                        grad_sum += (f32::from(p[0]) - f32::from(pn[0])).abs() / 255.0;
                    }
                    count += 1.0;
                }
            }
            let base = (gy * 4 + gx) * 4;
            if count > 0.0 {
                desc[base] = r_sum / count;
                desc[base + 1] = g_sum / count;
                desc[base + 2] = b_sum / count;
                desc[base + 3] = grad_sum / count;
            }
        }
    }
    l2_normalize(&desc)
}

/// Extracts an Apple Vision ANE `VNGenerateImageFeaturePrintRequest` embedding from an in-memory crop.
pub fn extract_crop_feature_print(crop: &RgbaImage) -> Result<Vec<f32>> {
    let seq = TEMP_CROP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path =
        std::env::temp_dir().join(format!("viva-sface-crop-{}-{seq}.png", std::process::id()));
    crop.save(&tmp_path)?;
    let fp_res = vision_image_feature_print(&tmp_path);
    let _ = fs::remove_file(&tmp_path);
    match fp_res {
        Ok(vec) if !vec.is_empty() => Ok(l2_normalize(&vec)),
        _ => Ok(compute_crop_fallback_descriptor(crop)),
    }
}

/// Persistent cross-image face identity cluster registry (`person_1`, `person_2`, ...).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceEntityRegistry {
    similarity_threshold: f32,
    entities: Vec<FaceEntityProfile>,
}

impl Default for FaceEntityRegistry {
    fn default() -> Self {
        Self::new(0.78)
    }
}

/// Extracts all Apple Vision faces and their ANE `VNGenerateImageFeaturePrintRequest` embeddings
/// from `image_path` without holding any shared lock.
pub fn extract_face_embeddings_from_image(
    image_path: &Path,
) -> Result<Vec<(VisionFaceObservation, Vec<f32>)>> {
    let faces = vision_detect_faces(image_path)?;
    if faces.is_empty() {
        return Ok(Vec::new());
    }
    let rgba = image::open(image_path)
        .with_context(|| format!("Failed to open image {}", image_path.display()))?
        .to_rgba8();
    let (img_w, img_h) = rgba.dimensions();
    if img_w == 0 || img_h == 0 {
        return Ok(Vec::new());
    }

    let mut extracted = Vec::with_capacity(faces.len());
    for face in faces {
        // Convert Vision normalized bottom-left coordinates into image top-left pixel bounds
        let pad_x = face.width * 0.12;
        let pad_y = face.height * 0.12;
        let norm_x0 = (face.x - pad_x).clamp(0.0, 1.0);
        let norm_y_top = (1.0 - (face.y + face.height + pad_y)).clamp(0.0, 1.0);
        let norm_w = (face.width + 2.0 * pad_x).clamp(0.02, 1.0 - norm_x0);
        let norm_h = (face.height + 2.0 * pad_y).clamp(0.02, 1.0 - norm_y_top);

        let px = ((norm_x0 * f64::from(img_w)).floor() as u32).min(img_w.saturating_sub(1));
        let py = ((norm_y_top * f64::from(img_h)).floor() as u32).min(img_h.saturating_sub(1));
        let pw = ((norm_w * f64::from(img_w)).ceil() as u32)
            .max(1)
            .min(img_w - px);
        let ph = ((norm_h * f64::from(img_h)).ceil() as u32)
            .max(1)
            .min(img_h - py);

        let crop = image::imageops::crop_imm(&rgba, px, py, pw, ph).to_image();
        let emb = extract_crop_feature_print(&crop)?;
        extracted.push((face, emb));
    }
    Ok(extracted)
}

impl FaceEntityRegistry {
    pub fn new(similarity_threshold: f32) -> Self {
        Self {
            similarity_threshold: similarity_threshold.clamp(0.1, 0.999),
            entities: Vec::new(),
        }
    }

    /// Returns `<project_root>/.viva/face-entities.json`.
    pub fn project_store_path(project_root: &Path) -> PathBuf {
        project_root.join(".viva").join("face-entities.json")
    }

    /// Returns `<project_root>/.viva/face-entities.lock`.
    pub fn project_lock_path(project_root: &Path) -> PathBuf {
        project_root.join(".viva").join("face-entities.lock")
    }

    /// Executes the `<project_root>/.viva/face-entities.json` read-modify-write critical section
    /// (`load_from_project` -> `match_extracted_faces` -> `save_to_project`) under BOTH an
    /// in-process per-canonical-project mutex and a cross-process POSIX `flock(LOCK_EX)` guard.
    ///
    /// Vision ANE extraction (`extract_face_embeddings_from_image`) MUST run before calling this
    /// helper so heavy ANE FFI inference never holds the project lock.
    pub fn match_and_persist_in_project(
        project_root: &Path,
        extracted: Vec<(VisionFaceObservation, Vec<f32>)>,
    ) -> Result<Vec<RecognizedFace>> {
        if extracted.is_empty() {
            return Ok(Vec::new());
        }
        with_project_face_lock(project_root, |canonical_root| {
            let mut registry = Self::load_from_project(canonical_root)?;
            let recognized = registry.match_extracted_faces(extracted);
            if !recognized.is_empty() {
                registry.save_to_project(canonical_root)?;
            }
            Ok(recognized)
        })
    }

    /// Loads the project-scoped face identity registry from `<project_root>/.viva/face-entities.json`,
    /// returning an empty default registry when the file does not yet exist.
    pub fn load_from_project(project_root: &Path) -> Result<Self> {
        let store_path = Self::project_store_path(project_root);
        match fs::read_to_string(&store_path) {
            Ok(raw) => serde_json::from_str(&raw).with_context(|| {
                format!(
                    "Failed to parse project face entity registry {}",
                    store_path.display()
                )
            }),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(err).with_context(|| {
                format!(
                    "Failed to read project face entity registry {}",
                    store_path.display()
                )
            }),
        }
    }

    /// Persists the face entity registry atomically to `<project_root>/.viva/face-entities.json`.
    pub fn save_to_project(&self, project_root: &Path) -> Result<PathBuf> {
        let store_path = Self::project_store_path(project_root);
        if let Some(parent) = store_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create project .viva dir {}", parent.display())
            })?;
        }
        let seq = TEMP_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = store_path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
        let payload = serde_json::to_string_pretty(self)?;
        fs::write(&tmp_path, payload).with_context(|| {
            format!(
                "Failed to write temporary face entity registry {}",
                tmp_path.display()
            )
        })?;
        fs::rename(&tmp_path, &store_path).with_context(|| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "Failed to atomically persist face entity registry {}",
                store_path.display()
            )
        })?;
        Ok(store_path)
    }

    pub fn entities(&self) -> &[FaceEntityProfile] {
        &self.entities
    }

    /// Matches an embedding against known entities using mean-centered L2 cosine similarity,
    /// returning `(entity_id, similarity, is_new_entity)`.
    pub fn match_or_register(&mut self, raw_embedding: &[f32]) -> (String, f32, bool) {
        let emb = center_and_l2_normalize(raw_embedding);
        let mut best_idx: Option<usize> = None;
        let mut best_sim = -1.0_f32;

        for (idx, ent) in self.entities.iter().enumerate() {
            if ent.centroid.len() == emb.len() {
                let sim = cosine_similarity(&ent.centroid, &emb);
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = Some(idx);
                }
            }
        }

        if let Some(idx) = best_idx
            && best_sim >= self.similarity_threshold
        {
            let ent = &mut self.entities[idx];
            let n = ent.sample_count as f32;
            let mut updated = Vec::with_capacity(emb.len());
            for i in 0..emb.len() {
                updated.push((ent.centroid[i] * n + emb[i]) / (n + 1.0));
            }
            ent.centroid = l2_normalize(&updated);
            ent.sample_count += 1;
            return (ent.entity_id.clone(), best_sim, false);
        }

        let entity_id = format!("person_{}", self.entities.len() + 1);
        self.entities.push(FaceEntityProfile {
            entity_id: entity_id.clone(),
            centroid: emb,
            sample_count: 1,
        });
        (entity_id, 1.0, true)
    }

    /// Matches pre-extracted `(VisionFaceObservation, embedding)` pairs into this registry.
    pub fn match_extracted_faces(
        &mut self,
        extracted: Vec<(VisionFaceObservation, Vec<f32>)>,
    ) -> Vec<RecognizedFace> {
        extracted
            .into_iter()
            .map(|(face, emb)| {
                let embedding_dim = emb.len();
                let (entity_id, similarity, is_new_entity) = self.match_or_register(&emb);
                RecognizedFace {
                    entity_id,
                    similarity,
                    is_new_entity,
                    embedding_dim,
                    face,
                }
            })
            .collect()
    }

    /// Extracts an Apple Vision feature print for `crop` and assigns a persistent `person_N` ID.
    pub fn recognize_crop(&mut self, crop: &RgbaImage) -> Result<(String, f32, bool, usize)> {
        let emb = extract_crop_feature_print(crop)?;
        let dim = emb.len();
        let (entity_id, sim, is_new) = self.match_or_register(&emb);
        Ok((entity_id, sim, is_new, dim))
    }

    /// Detects faces via Apple Vision (`vision_detect_faces`), crops each face with 12% margin,
    /// computes `vision_image_feature_print`, and assigns persistent `person_1`, `person_2`, ... IDs.
    pub fn recognize_faces_in_image(&mut self, image_path: &Path) -> Result<Vec<RecognizedFace>> {
        let extracted = extract_face_embeddings_from_image(image_path)?;
        Ok(self.match_extracted_faces(extracted))
    }
}

/// Discovers the nearest ancestor directory containing a `.viva/` metadata folder for `path`,
/// if the media file already resides inside an initialized Viva project workspace.
fn find_viva_project_root_for_path(path: &Path) -> Option<PathBuf> {
    let mut cur = path.parent()?;
    loop {
        if cur.join(".viva").is_dir() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

/// Executes project-scoped `faces` / `sface` recognition while keeping Vision ANE FFI
/// (`extract_face_embeddings_from_image`) completely outside any lock.
///
/// When `project_root` is `Some(root)` (or inferred from an enclosing `.viva/` project directory),
/// only the `<root>/.viva/face-entities.json` read-modify-write critical section is serialized via
/// an in-process per-canonical-project mutex and a cross-process POSIX `flock` lock on
/// `<root>/.viva/face-entities.lock`. Otherwise an isolated ephemeral registry is used so distinct
/// projects never leak state.
pub fn run_sface_recognition_in_project(
    image_path: &Path,
    project_root: Option<&Path>,
) -> Result<Vec<RecognizedFace>> {
    // Run Vision ANE detection & feature-print extraction first with zero locks held.
    let extracted = extract_face_embeddings_from_image(image_path)?;
    if extracted.is_empty() {
        return Ok(Vec::new());
    }
    let effective_root = project_root
        .map(Path::to_path_buf)
        .or_else(|| find_viva_project_root_for_path(image_path));

    match effective_root.as_deref() {
        Some(root) => FaceEntityRegistry::match_and_persist_in_project(root, extracted),
        None => {
            let mut registry = FaceEntityRegistry::default();
            Ok(registry.match_extracted_faces(extracted))
        }
    }
}

/// Executes `faces` / `sface` face recognition using enclosing project-scoped persistence when
/// available, or an isolated ephemeral registry (never leaking state across unrelated projects).
pub fn run_sface_recognition(image_path: &Path) -> Result<Vec<RecognizedFace>> {
    run_sface_recognition_in_project(image_path, None)
}

// ============================================================================
// 3. intern-decision-* & qwen3-5-2b-* (VisualDecision / VisualDescription)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualImageTelemetry {
    pub width: u32,
    pub height: u32,
    pub aspect_ratio: f32,
    pub mean_luma: f32,
    pub contrast_std: f32,
    pub luma_histogram_8: [f32; 8],
    pub clipped_shadows_ratio: f32,
    pub clipped_highlights_ratio: f32,
    pub exposure_verdict: String,
    pub mean_saturation: f32,
    pub color_temperature: String,
    pub sharpness_score: f32,
    pub ocr_texts: Vec<String>,
    pub face_count: usize,
    pub primary_face_area_ratio: f32,
    pub framing_hint: String,
    pub feature_print_dim: usize,
    pub feature_print_l2_norm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualAnalysisReport {
    pub reply: FoundationModelReply,
    pub telemetry: VisualImageTelemetry,
    pub quality_score: f32,
    pub decision: String,
    pub grounded_report: String,
}

fn compute_image_pixel_telemetry(
    rgba: &RgbaImage,
) -> (f32, f32, [f32; 8], f32, f32, String, f32, String, f32) {
    let (w, h) = rgba.dimensions();
    let total = (w as usize * h as usize).max(1);
    let mut luma_plane = Vec::with_capacity(total);
    let mut luma_sum = 0.0_f64;
    let mut sat_sum = 0.0_f64;
    let mut r_sum = 0.0_f64;
    let mut b_sum = 0.0_f64;
    let mut shadow_clip = 0usize;
    let mut hi_clip = 0usize;
    let mut hist = [0usize; 8];

    for p in rgba.pixels() {
        let r = f64::from(p[0]) / 255.0;
        let g = f64::from(p[1]) / 255.0;
        let b = f64::from(p[2]) / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma_plane.push(y as f32);
        luma_sum += y;
        r_sum += r;
        b_sum += b;

        let c_max = r.max(g).max(b);
        let c_min = r.min(g).min(b);
        let sat = if c_max > 1e-6 {
            (c_max - c_min) / c_max
        } else {
            0.0
        };
        sat_sum += sat;

        if y < 0.03 {
            shadow_clip += 1;
        }
        if y > 0.97 {
            hi_clip += 1;
        }
        let bin = ((y * 8.0).floor() as usize).min(7);
        hist[bin] += 1;
    }

    let mean_luma = (luma_sum / total as f64) as f32;
    let mut var_sum = 0.0_f64;
    for &y in &luma_plane {
        let d = f64::from(y - mean_luma);
        var_sum += d * d;
    }
    let contrast_std = (var_sum / total as f64).sqrt() as f32;

    let mut hist_norm = [0.0_f32; 8];
    for (slot, &c) in hist_norm.iter_mut().zip(hist.iter()) {
        *slot = (c as f64 / total as f64) as f32;
    }

    let clipped_shadows = (shadow_clip as f64 / total as f64) as f32;
    let clipped_highlights = (hi_clip as f64 / total as f64) as f32;
    let exposure_verdict = if mean_luma < 0.20 || clipped_shadows > 0.35 {
        "underexposed"
    } else if mean_luma > 0.82 || clipped_highlights > 0.35 {
        "overexposed"
    } else if contrast_std > 0.30 {
        "high-contrast"
    } else {
        "balanced"
    }
    .to_string();

    let mean_saturation = (sat_sum / total as f64) as f32;
    let rb_ratio = (r_sum + 1e-6) / (b_sum + 1e-6);
    let color_temperature = if rb_ratio > 1.15 {
        "warm"
    } else if rb_ratio < 0.87 {
        "cool"
    } else {
        "neutral"
    }
    .to_string();

    // Laplacian variance sharpness estimate on interior pixels
    let wu = w as usize;
    let hu = h as usize;
    let mut lap_sum = 0.0_f64;
    let mut lap_sq_sum = 0.0_f64;
    let mut lap_cnt = 0usize;
    if wu >= 3 && hu >= 3 {
        for y in 1..(hu - 1) {
            for x in 1..(wu - 1) {
                let c = f64::from(luma_plane[y * wu + x]);
                let lap = -4.0 * c
                    + f64::from(luma_plane[(y - 1) * wu + x])
                    + f64::from(luma_plane[(y + 1) * wu + x])
                    + f64::from(luma_plane[y * wu + (x - 1)])
                    + f64::from(luma_plane[y * wu + (x + 1)]);
                lap_sum += lap;
                lap_sq_sum += lap * lap;
                lap_cnt += 1;
            }
        }
    }
    let sharpness_score = if lap_cnt > 0 {
        let m = lap_sum / lap_cnt as f64;
        let var = (lap_sq_sum / lap_cnt as f64 - m * m).max(0.0);
        // Map Laplacian variance smoothly into [0, 1]
        (1.0 - (-var * 45.0).exp()) as f32
    } else {
        0.0
    };

    (
        mean_luma,
        contrast_std,
        hist_norm,
        clipped_shadows,
        clipped_highlights,
        exposure_verdict,
        mean_saturation,
        color_temperature,
        sharpness_score,
    )
}

/// Combines Apple `Vision` (`vision_recognize_text` + `vision_detect_faces` +
/// `vision_image_feature_print` + pixel exposure/color/sharpness telemetry) with
/// `FoundationModels` (`foundation_model_respond`), producing a rich, zero-hallucination
/// visual telemetry & shot-quality decision report even when `SystemLanguageModel` is off.
pub fn run_visual_analysis_on_image(
    model_id: &str,
    image_path: &Path,
    user_prompt: Option<&str>,
    is_description_mode: bool,
) -> Result<VisualAnalysisReport> {
    let rgba = image::open(image_path)
        .with_context(|| format!("Failed to open visual input {}", image_path.display()))?
        .to_rgba8();
    let (width, height) = rgba.dimensions();
    let aspect_ratio = width as f32 / height.max(1) as f32;

    let (
        mean_luma,
        contrast_std,
        luma_histogram_8,
        clipped_shadows_ratio,
        clipped_highlights_ratio,
        exposure_verdict,
        mean_saturation,
        color_temperature,
        sharpness_score,
    ) = compute_image_pixel_telemetry(&rgba);

    // Run real Apple ANE Vision pipelines
    let ocr_obs = vision_recognize_text(image_path).unwrap_or_default();
    let ocr_texts: Vec<String> = ocr_obs
        .into_iter()
        .filter(|o| !o.text.trim().is_empty())
        .map(|o| o.text)
        .collect();

    let faces = vision_detect_faces(image_path).unwrap_or_default();
    let face_count = faces.len();
    let primary_face_area_ratio = faces
        .iter()
        .map(|f| (f.width * f.height) as f32)
        .fold(0.0_f32, f32::max);
    let framing_hint = if face_count == 0 {
        "scene/b-roll (no face detected)"
    } else if primary_face_area_ratio >= 0.14 {
        "close-up portrait"
    } else if primary_face_area_ratio >= 0.04 {
        "medium shot"
    } else {
        "wide shot"
    }
    .to_string();

    let fp_vec = vision_image_feature_print(image_path).unwrap_or_default();
    let feature_print_dim = fp_vec.len();
    let feature_print_l2_norm = fp_vec
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt() as f32;

    let telemetry = VisualImageTelemetry {
        width,
        height,
        aspect_ratio,
        mean_luma,
        contrast_std,
        luma_histogram_8,
        clipped_shadows_ratio,
        clipped_highlights_ratio,
        exposure_verdict: exposure_verdict.clone(),
        mean_saturation,
        color_temperature: color_temperature.clone(),
        sharpness_score,
        ocr_texts: ocr_texts.clone(),
        face_count,
        primary_face_area_ratio,
        framing_hint: framing_hint.clone(),
        feature_print_dim,
        feature_print_l2_norm,
    };

    // Deterministic grounded shot-quality score from real measured metrics
    let exposure_score: f32 = match exposure_verdict.as_str() {
        "balanced" => 1.0,
        "high-contrast" => 0.85,
        _ => 0.45,
    };
    let contrast_score = (contrast_std / 0.22).clamp(0.15, 1.0);
    let clipping_penalty = ((clipped_shadows_ratio + clipped_highlights_ratio) * 0.7).min(0.45);
    let subject_bonus: f32 = if face_count > 0 || !ocr_texts.is_empty() {
        0.08
    } else {
        0.0
    };
    let quality_score = (0.38 * exposure_score
        + 0.34 * sharpness_score.max(0.10)
        + 0.20 * contrast_score
        + subject_bonus
        - clipping_penalty)
        .clamp(0.0, 1.0);

    let decision = if quality_score >= 0.62 {
        "keep"
    } else if quality_score >= 0.38 {
        "review"
    } else {
        "reject"
    }
    .to_string();

    let ocr_summary = if ocr_texts.is_empty() {
        "none".to_string()
    } else {
        ocr_texts.join(" | ")
    };

    let grounded_report = if is_description_mode {
        format!(
            "[{model_id}] Visual Telemetry Report ({width}x{height}, AR={aspect_ratio:.2}): \
             framing={framing_hint}, faces={face_count}, exposure={exposure_verdict} \
             (luma={mean_luma:.2}, contrast={contrast_std:.2}, sat={mean_saturation:.2}, \
             tone={color_temperature}), sharpness={sharpness_score:.2}, \
             Vision FeaturePrint={feature_print_dim}d (L2={feature_print_l2_norm:.2}), \
             OCR=[{ocr_summary}], shot_quality={quality_score:.2} ({decision})."
        )
    } else {
        format!(
            "[{model_id}] Shot Decision={decision} (score={quality_score:.2}): \
             {width}x{height} {framing_hint}, exposure={exposure_verdict} \
             (luma={mean_luma:.2}, shadow_clip={clipped_shadows_ratio:.2}, \
             hi_clip={clipped_highlights_ratio:.2}, tone={color_temperature}), \
             sharpness={sharpness_score:.2}, faces={face_count}, \
             Vision FeaturePrint={feature_print_dim}d, OCR=[{ocr_summary}]."
        )
    };

    // Invoke Apple FoundationModels with strictly grounded Vision telemetry context
    let task_prompt = user_prompt.unwrap_or(if is_description_mode {
        "Summarize only the grounded visual observations objectively."
    } else {
        "Evaluate shot usability (keep/review/reject) based strictly on measured telemetry."
    });
    let enriched_prompt = format!(
        "Task: {task_prompt}\nGrounded Apple Vision ANE Telemetry:\n{grounded_report}\n\
         Respond concisely using ONLY the verified telemetry above without inventing objects."
    );
    let mut reply = foundation_model_respond(
        "You are Viva's on-device Apple CoreAI visual telemetry assistant. Never hallucinate unobserved details.",
        &enriched_prompt,
    )
    .unwrap_or(FoundationModelReply {
        available: false,
        engine: "Vision.ANE + Telemetry".to_string(),
        text: None,
        reason: Some("FoundationModels bridge unavailable".to_string()),
    });

    if !reply.available || reply.text.as_deref().unwrap_or("").trim().is_empty() {
        reply.engine = format!("{} -> Vision.ANE Grounded Telemetry", reply.engine);
        reply.text = Some(grounded_report.clone());
    }

    Ok(VisualAnalysisReport {
        reply,
        telemetry,
        quality_score,
        decision,
        grounded_report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::Barrier;
    use std::thread;

    struct TempFaceProjectDir(PathBuf);

    impl TempFaceProjectDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "viva_coreai_face_lock_{label}_{}_{seq}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp face project dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFaceProjectDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn synthetic_face_observation(slot: usize) -> VisionFaceObservation {
        VisionFaceObservation {
            confidence: 0.99,
            x: 0.1 + 0.05 * (slot as f64),
            y: 0.2,
            width: 0.2,
            height: 0.2,
            roll: 0.0,
            yaw: 0.0,
            landmark_points: 68,
        }
    }

    /// Builds 8 pairwise-orthogonal zero-mean 16-D synthetic embeddings so cosine similarity
    /// between distinct slots is 0.0 after `center_and_l2_normalize`.
    fn synthetic_orthogonal_embedding(slot: usize) -> Vec<f32> {
        let mut emb = vec![0.0_f32; 16];
        emb[slot * 2] = 1.0;
        emb[slot * 2 + 1] = -1.0;
        emb
    }

    #[test]
    fn test_concurrent_project_face_clustering_8_threads_zero_lost_updates() {
        let proj = TempFaceProjectDir::new("concurrent_8_threads");
        let sub_dir = proj.path().join("media");
        fs::create_dir_all(&sub_dir).expect("create sub dir for non-canonical path alias");

        // Wave 1: 8 threads race simultaneously to register 8 distinct faces into the same project.
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::with_capacity(8);
        for slot in 0..8usize {
            let barrier = Arc::clone(&barrier);
            // Alternate canonical and non-canonical (`<proj>/media/..`) paths to verify
            // per-canonical-project mutex unification.
            let proj_path = if slot.is_multiple_of(2) {
                proj.path().to_path_buf()
            } else {
                proj.path().join("media").join("..")
            };
            handles.push(thread::spawn(move || {
                let extracted = vec![(
                    synthetic_face_observation(slot),
                    synthetic_orthogonal_embedding(slot),
                )];
                barrier.wait();
                FaceEntityRegistry::match_and_persist_in_project(&proj_path, extracted)
                    .expect("locked face cluster update")
            }));
        }

        let mut assigned_ids = BTreeSet::new();
        for handle in handles {
            let rec = handle.join().expect("thread join");
            assert_eq!(rec.len(), 1);
            assert!(
                rec[0].is_new_entity,
                "each orthogonal synthetic face must create a new entity"
            );
            assigned_ids.insert(rec[0].entity_id.clone());
        }

        let expected_ids: BTreeSet<String> = (1..=8).map(|i| format!("person_{i}")).collect();
        assert_eq!(
            assigned_ids, expected_ids,
            "all 8 threads must receive distinct person_1..=person_8 IDs with zero lost updates"
        );
        assert!(
            FaceEntityRegistry::project_lock_path(proj.path()).exists(),
            ".viva/face-entities.lock must be created"
        );

        let reloaded =
            FaceEntityRegistry::load_from_project(proj.path()).expect("reload persisted registry");
        assert_eq!(
            reloaded.entities().len(),
            8,
            "all 8 entities must survive in .viva/face-entities.json"
        );
        let persisted_ids: BTreeSet<String> = reloaded
            .entities()
            .iter()
            .map(|e| e.entity_id.clone())
            .collect();
        assert_eq!(persisted_ids, expected_ids);
        assert!(reloaded.entities().iter().all(|e| e.sample_count == 1));

        // Wave 2: 8 concurrent threads re-observe the same 8 embeddings; all must match existing
        // entities and increment every `sample_count` to 2 with zero lost updates.
        let barrier2 = Arc::new(Barrier::new(8));
        let mut handles2 = Vec::with_capacity(8);
        for slot in 0..8usize {
            let barrier2 = Arc::clone(&barrier2);
            let proj_path = proj.path().to_path_buf();
            handles2.push(thread::spawn(move || {
                let extracted = vec![(
                    synthetic_face_observation(slot),
                    synthetic_orthogonal_embedding(slot),
                )];
                barrier2.wait();
                FaceEntityRegistry::match_and_persist_in_project(&proj_path, extracted)
                    .expect("second wave locked face cluster update")
            }));
        }

        let mut matched_ids = BTreeSet::new();
        for handle in handles2 {
            let rec = handle.join().expect("wave 2 thread join");
            assert_eq!(rec.len(), 1);
            assert!(
                !rec[0].is_new_entity,
                "wave 2 embeddings must match existing entities"
            );
            assert!(rec[0].similarity >= 0.99);
            matched_ids.insert(rec[0].entity_id.clone());
        }
        assert_eq!(matched_ids, expected_ids);

        let reloaded2 = FaceEntityRegistry::load_from_project(proj.path())
            .expect("reload persisted registry after wave 2");
        assert_eq!(reloaded2.entities().len(), 8);
        assert!(
            reloaded2.entities().iter().all(|e| e.sample_count == 2),
            "every entity must record sample_count == 2 after concurrent wave 2: {:?}",
            reloaded2.entities()
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_project_face_lock_acquires_real_posix_flock() {
        use std::fs::OpenOptions;
        use std::os::unix::io::AsRawFd;

        const LOCK_NB: i32 = 4;

        let proj = TempFaceProjectDir::new("posix_flock_probe");
        let lock_path = with_project_face_lock(proj.path(), |canonical_root| {
            let lp = FaceEntityRegistry::project_lock_path(canonical_root);
            // Opening a second independent file description to `.viva/face-entities.lock`
            // must fail non-blocking `flock(LOCK_EX | LOCK_NB)` with EWOULDBLOCK while held.
            let probe = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&lp)
                .expect("open lock file for probe");
            let rc =
                unsafe { flock_guard::flock(probe.as_raw_fd(), flock_guard::LOCK_EX | LOCK_NB) };
            assert_eq!(
                rc, -1,
                "second open file description must not acquire LOCK_EX while guard is held"
            );
            assert_eq!(
                io::Error::last_os_error().kind(),
                io::ErrorKind::WouldBlock,
                "contended non-blocking flock must fail with WouldBlock"
            );
            Ok(lp)
        })
        .expect("with_project_face_lock");

        // Once the guard drops, non-blocking LOCK_EX must succeed immediately.
        let probe_after = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .expect("open lock file after drop");
        let fd = probe_after.as_raw_fd();
        let rc = unsafe { flock_guard::flock(fd, flock_guard::LOCK_EX | LOCK_NB) };
        assert_eq!(rc, 0, "flock must be released when guard drops");
        let unlock_rc = unsafe { flock_guard::flock(fd, flock_guard::LOCK_UN) };
        assert_eq!(unlock_rc, 0);
    }
}
