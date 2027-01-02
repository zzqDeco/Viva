//! Real Video File Frame Decoder & Bounded 64-Frame LRU Cache.
//!
//! Decodes exact frames from on-disk video files (`.mp4`, `.mov`, `.m4v`, `.webm`, `.mkv`)
//! via macOS native `AVAssetImageGenerator` (with optional `ffmpeg` fallback for non-Apple
//! containers such as `.webm`/`.mkv`) at computed `source_time` (accounting for `media_start`,
//! `playback_rate`, and piecewise `SpeedCurve` integration + `reverse` playback), backed by a
//! thread-safe bounded LRU cache keyed by source video frame index / PTS.

use anyhow::{Context, Result, bail};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use viva_effects::RgbaFrame;
use viva_timeline::{Clip, SpeedCurve};

/// Default bounded LRU cache capacity for decoded video frames.
pub const DEFAULT_VIDEO_CACHE_CAPACITY: usize = 64;

/// Resolves a timeline media `src` attribute (including `@project/...` relative URIs) to a local path.
pub fn resolve_media_path(src: &str, project_root: Option<&Path>) -> Option<PathBuf> {
    if let Some(rel) = src.strip_prefix("@project/") {
        return Some(project_root?.join(rel));
    }
    let path = PathBuf::from(src);
    if path.is_absolute() || path.exists() {
        return Some(path);
    }
    if let Some(root) = project_root {
        let candidate = root.join(src);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    Some(path)
}

/// Returns `true` when `path` has a supported video container extension.
pub fn is_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4" | "mov" | "m4v" | "webm" | "mkv"
            )
        })
        .unwrap_or(false)
}

/// Piecewise integrates `curve` over `[0, local_t]` to compute elapsed source media seconds.
pub fn integrate_speed_curve(curve: &SpeedCurve, local_t: f64) -> f64 {
    let tau = local_t.max(0.0);
    if tau <= 0.0 {
        return 0.0;
    }
    if curve.keys.is_empty() {
        return tau;
    }

    let sorted_storage;
    let keys = if curve.keys.windows(2).all(|w| w[0].t <= w[1].t) {
        curve.keys.as_slice()
    } else {
        let mut cloned = curve.keys.clone();
        cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
        sorted_storage = cloned;
        sorted_storage.as_slice()
    };

    let mut total = 0.0;
    let first = &keys[0];
    if first.t > 0.0 {
        total += tau.min(first.t) * first.rate.max(0.0);
    }

    for pair in keys.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if a.t >= tau {
            break;
        }
        let span = b.t - a.t;
        if span <= 1e-9 {
            continue;
        }
        let end_t = b.t.min(tau);
        let dt = (end_t - a.t).max(0.0);
        let ra = a.rate.max(0.0);
        let rb = b.rate.max(0.0);
        let u = (dt / span).clamp(0.0, 1.0);

        match a.ease.as_str() {
            "hold" => {
                total += dt * ra;
            }
            "ease-in" => {
                total += span * (ra * u + (rb - ra) * (u * u * u / 3.0));
            }
            "ease-out" => {
                total += span * (ra * u + (rb - ra) * (u * u - u * u * u / 3.0));
            }
            "ease-in-out" | "smooth" => {
                total += span * (ra * u + (rb - ra) * (u * u * u - 0.5 * u * u * u * u));
            }
            _ => {
                let r_end = ra + (rb - ra) * u;
                total += dt * 0.5 * (ra + r_end);
            }
        }
    }

    if let Some(last) = keys.last()
        && tau > last.t
    {
        total += (tau - last.t) * last.rate.max(0.0);
    }

    total
}

/// Computes the exact source media timestamp for a video clip at clip-local `local_t`,
/// accounting for `media_start`, constant `playback_rate`, or piecewise `SpeedCurve` + `reverse`.
pub fn compute_video_source_time(clip: &Clip, media_start: f64, local_t: f64) -> f64 {
    let media_start = if media_start.is_finite() {
        media_start.max(0.0)
    } else {
        0.0
    };
    let dur = if clip.duration.is_finite() {
        clip.duration.max(0.0)
    } else {
        0.0
    };
    let clamped_local = if local_t.is_finite() {
        local_t.clamp(0.0, dur)
    } else {
        0.0
    };

    if let Some(ref curve) = clip.speed_curve {
        let offset = integrate_speed_curve(curve, clamped_local);
        if curve.reverse {
            let total_span = integrate_speed_curve(curve, dur);
            (media_start + (total_span - offset).max(0.0)).max(0.0)
        } else {
            (media_start + offset).max(0.0)
        }
    } else {
        let rate = clip.playback_rate.unwrap_or(1.0);
        let rate = if rate.is_finite() { rate } else { 1.0 };
        if rate < 0.0 {
            (media_start + (dur - clamped_local) * rate.abs()).max(0.0)
        } else {
            (media_start + clamped_local * rate).max(0.0)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct VideoProbeTiming {
    nominal_fps: f64,
    duration_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VideoFrameCacheKey {
    path: PathBuf,
    frame_pts_idx: u64,
    width: u32,
    height: u32,
}

struct LruEntry {
    frame: RgbaFrame,
    last_used: u64,
}

struct VideoLruCache {
    capacity: usize,
    clock: u64,
    entries: HashMap<VideoFrameCacheKey, LruEntry>,
    hits: u64,
    misses: u64,
}

impl VideoLruCache {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            clock: 0,
            entries: HashMap::with_capacity(cap),
            hits: 0,
            misses: 0,
        }
    }

    fn get(&mut self, key: &VideoFrameCacheKey) -> Option<RgbaFrame> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            self.hits += 1;
            return Some(entry.frame.clone());
        }
        None
    }

    fn insert(&mut self, key: VideoFrameCacheKey, frame: RgbaFrame) {
        self.misses += 1;
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.capacity
            && let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&evict_key);
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            key,
            LruEntry {
                frame,
                last_used: self.clock,
            },
        );
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Cache telemetry snapshot for diagnostics and verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoCacheStats {
    pub len: usize,
    pub capacity: usize,
    pub hits: u64,
    pub misses: u64,
}

/// Thread-safe video frame decoder backed by macOS `AVFoundation` (with optional `ffmpeg`
/// fallback for non-Apple containers) and a bounded 64-frame source-PTS LRU cache.
pub struct VideoFrameDecoder {
    cache: Mutex<VideoLruCache>,
    probe_cache: Mutex<HashMap<PathBuf, Option<VideoProbeTiming>>>,
}

impl Default for VideoFrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoFrameDecoder {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_VIDEO_CACHE_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            cache: Mutex::new(VideoLruCache::new(capacity)),
            probe_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn stats(&self) -> VideoCacheStats {
        let guard = self.cache.lock();
        VideoCacheStats {
            len: guard.entries.len(),
            capacity: guard.capacity,
            hits: guard.hits,
            misses: guard.misses,
        }
    }

    pub fn clear_cache(&self) {
        self.cache.lock().clear();
        self.probe_cache.lock().clear();
    }

    /// Probes and caches `(nominal_fps, duration_sec)` for `path` via macOS `AVURLAsset`.
    pub fn probe_media_timing(&self, path: &Path) -> Option<(f64, f64)> {
        self.cached_probe_timing(path)
            .map(|t| (t.nominal_fps, t.duration_sec))
    }

    fn cached_probe_timing(&self, path: &Path) -> Option<VideoProbeTiming> {
        if let Some(hit) = self.probe_cache.lock().get(path).copied() {
            return hit;
        }
        let probed = viva_apple_sys::probe_media_file(path)
            .ok()
            .and_then(|info| {
                let fps = if info.nominal_fps.is_finite()
                    && info.nominal_fps >= 1.0
                    && info.nominal_fps <= 240.0
                {
                    info.nominal_fps
                } else {
                    30.0
                };
                let dur = if info.duration_sec.is_finite() && info.duration_sec > 0.0 {
                    info.duration_sec
                } else {
                    0.0
                };
                if info.has_video || dur > 0.0 {
                    Some(VideoProbeTiming {
                        nominal_fps: fps,
                        duration_sec: dur,
                    })
                } else {
                    None
                }
            });
        let mut cache = self.probe_cache.lock();
        if cache.len() >= 256 {
            cache.clear();
        }
        cache.insert(path.to_path_buf(), probed);
        probed
    }

    /// Decodes a single RGBA8 frame at `source_time_sec` scaled to `width × height`,
    /// quantizing cache lookups by source video frame index / PTS (`floor(t * nominal_fps)`).
    pub fn decode_frame(
        &self,
        path: &Path,
        source_time_sec: f64,
        width: u32,
        height: u32,
    ) -> Result<RgbaFrame> {
        let mut clamped_t = if source_time_sec.is_finite() {
            source_time_sec.max(0.0)
        } else {
            0.0
        };

        let (frame_pts_idx, decode_t) = if let Some(timing) = self.cached_probe_timing(path) {
            if timing.duration_sec > 0.0 {
                let max_t = (timing.duration_sec - 0.5 / timing.nominal_fps).max(0.0);
                clamped_t = clamped_t.min(max_t);
            }
            let idx = ((clamped_t * timing.nominal_fps) + 1e-6).floor().max(0.0) as u64;
            let canonical_t = (idx as f64) / timing.nominal_fps;
            let safe_t = if timing.duration_sec > 0.0 {
                canonical_t.min((timing.duration_sec - 1e-4).max(0.0))
            } else {
                canonical_t
            };
            (idx, safe_t)
        } else {
            let idx = (clamped_t * 1000.0).round().max(0.0) as u64;
            (idx, clamped_t)
        };

        let key = VideoFrameCacheKey {
            path: path.to_path_buf(),
            frame_pts_idx,
            width,
            height,
        };

        if let Some(hit) = self.cache.lock().get(&key) {
            return Ok(hit);
        }

        let frame = decode_frame_avfoundation_or_ffmpeg(path, decode_t, width, height)?;
        self.cache.lock().insert(key, frame.clone());
        Ok(frame)
    }
}

fn decode_frame_avfoundation_once(
    path: &Path,
    source_time_sec: f64,
    width: u32,
    height: u32,
) -> Result<RgbaFrame> {
    let decoded = viva_apple_sys::decode_video_frame_rgba(path, source_time_sec, width, height)?;
    if decoded.width == width && decoded.height == height {
        return Ok(RgbaFrame {
            width,
            height,
            data: decoded.rgba,
        });
    }
    let buf = image::RgbaImage::from_raw(decoded.width, decoded.height, decoded.rgba)
        .ok_or_else(|| anyhow::anyhow!("Invalid decoded RGBA buffer dimensions"))?;
    let resized = image::DynamicImage::ImageRgba8(buf)
        .resize_exact(width, height, image::imageops::FilterType::Triangle)
        .to_rgba8();
    Ok(RgbaFrame {
        width,
        height,
        data: resized.into_raw(),
    })
}

fn decode_frame_avfoundation_or_ffmpeg(
    path: &Path,
    source_time_sec: f64,
    width: u32,
    height: u32,
) -> Result<RgbaFrame> {
    let is_native_qt = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "mp4" | "mov" | "m4v"))
        .unwrap_or(false);

    if is_native_qt {
        match decode_frame_avfoundation_once(path, source_time_sec, width, height) {
            Ok(frame) => return Ok(frame),
            Err(native_err) => {
                // Native EOF backoff retries before ever touching ffmpeg
                if source_time_sec > 0.0 {
                    for backoff in [0.05_f64, 0.25_f64] {
                        let retry_t = (source_time_sec - backoff).max(0.0);
                        if let Ok(frame) =
                            decode_frame_avfoundation_once(path, retry_t, width, height)
                        {
                            return Ok(frame);
                        }
                    }
                    if let Ok(frame) = decode_frame_avfoundation_once(path, 0.0, width, height) {
                        return Ok(frame);
                    }
                }
                tracing::warn!(
                    path = %path.display(),
                    time_sec = source_time_sec,
                    width,
                    height,
                    error = %native_err,
                    "Native AVFoundation video frame decode failed; falling back to ffmpeg"
                );
            }
        }
    }

    let res = decode_frame_ffmpeg_with_eof_retry(path, source_time_sec, width, height);
    if let Err(ref err) = res {
        tracing::warn!(
            path = %path.display(),
            time_sec = source_time_sec,
            width,
            height,
            error = %err,
            "Video frame decode failed across native and ffmpeg backends"
        );
    }
    res
}

fn decode_frame_ffmpeg_with_eof_retry(
    path: &Path,
    source_time_sec: f64,
    width: u32,
    height: u32,
) -> Result<RgbaFrame> {
    match decode_frame_ffmpeg(path, source_time_sec, width, height) {
        Ok(frame) => Ok(frame),
        Err(first_err) if source_time_sec > 0.0 => {
            // Reversed clips or rounding at exact media duration can land right on EOF.
            for backoff in [0.05_f64, 0.25_f64] {
                let retry_t = (source_time_sec - backoff).max(0.0);
                if let Ok(frame) = decode_frame_ffmpeg(path, retry_t, width, height) {
                    return Ok(frame);
                }
            }
            if let Ok(frame) = decode_frame_ffmpeg(path, 0.0, width, height) {
                return Ok(frame);
            }
            Err(first_err)
        }
        Err(err) => Err(err),
    }
}

fn decode_frame_ffmpeg(
    path: &Path,
    source_time_sec: f64,
    width: u32,
    height: u32,
) -> Result<RgbaFrame> {
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("Frame dimensions overflow: {width}x{height}"))?;

    let ss = format!("{:.6}", source_time_sec.max(0.0));
    let scale = format!("scale={width}:{height}");

    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-ss", &ss, "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &scale,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Failed to invoke ffmpeg for '{}'", path.display()))?;

    if !output.status.success() {
        bail!(
            "ffmpeg frame decode failed for '{}' at {ss}s: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    if output.stdout.len() < expected_bytes {
        bail!(
            "ffmpeg returned {} RGBA bytes for '{}' at {ss}s (expected {expected_bytes})",
            output.stdout.len(),
            path.display()
        );
    }

    let mut data = output.stdout;
    data.truncate(expected_bytes);
    Ok(RgbaFrame {
        width,
        height,
        data,
    })
}
