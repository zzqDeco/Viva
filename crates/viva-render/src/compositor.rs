//! Route-C Hybrid Frame Compositor:
//! - Track 1 (Native Metal / CoreText / SIMD Vector Compositor): Multi-track video/image layers,
//!   328 GPU pixel effects in exact stack order, 16 two-clip transitions, CoreText Hero Titles /
//!   Lower-Thirds / Karaoke Captions, full 2D affine ADR-042 canvas overrides, and safe zones.
//! - Track 2 (macOS System `WKWebView` Deterministic Offscreen Backend): Renders `data-fc-backend="web"`
//!   HTML/CSS/Canvas components via `viva_apple_sys::webkit_render_html_component_rgba_with_base_dir`
//!   with a content-hashed 128-entry LRU cache at 1 ms temporal precision.

use crate::captions::{
    blend_straight_pixel, is_caption_clip, is_caption_track, parse_css_color,
    render_adr095_caption_with_duration,
};
use crate::video_decoder::{
    VideoCacheStats, VideoFrameDecoder, compute_video_source_time, is_video_file,
    resolve_media_path,
};
use anyhow::Result;
use parking_lot::Mutex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use viva_apple_sys::{
    coretext_render_caption_ex_rgba, webkit_render_html_component_rgba_with_base_dir,
};
use viva_effects::{
    RgbaFrame, apply_effect_chain, apply_effect_chain_with_temporal, apply_transition,
    is_temporal_effect,
};
use viva_timeline::{Clip, ClipKind, ComponentBackend, TimelineDocument};

/// Bounded LRU capacity for Track-2 `WKWebView` offscreen rendered frames.
const WEBKIT_LRU_CAPACITY: usize = 128;

/// Bounded LRU capacity for decoded local still images.
const IMAGE_LRU_CAPACITY: usize = 64;

#[derive(Debug, Clone)]
pub struct CompositorOptions {
    pub width: u32,
    pub height: u32,
    pub show_safe_zones: bool,
    pub project_root: Option<std::path::PathBuf>,
}

impl Default for CompositorOptions {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            show_safe_zones: true,
            project_root: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct WebKitCacheKey {
    html_sha256: [u8; 32],
    props_sha256: [u8; 32],
    width: u32,
    height: u32,
    time_ms: i64,
}

struct LruFrameEntry {
    frame: RgbaFrame,
    last_used: u64,
}

struct BoundedFrameLru<K> {
    capacity: usize,
    clock: u64,
    entries: HashMap<K, LruFrameEntry>,
}

impl<K: Eq + std::hash::Hash + Clone> BoundedFrameLru<K> {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            clock: 0,
            entries: HashMap::with_capacity(cap),
        }
    }

    fn get(&mut self, key: &K) -> Option<RgbaFrame> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return Some(entry.frame.clone());
        }
        None
    }

    fn insert(&mut self, key: K, frame: RgbaFrame) {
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
            LruFrameEntry {
                frame,
                last_used: self.clock,
            },
        );
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

pub struct RouteCCompositor {
    webkit_cache: Mutex<BoundedFrameLru<WebKitCacheKey>>,
    image_cache: Mutex<BoundedFrameLru<String>>,
    video_decoder: VideoFrameDecoder,
}

impl Default for RouteCCompositor {
    fn default() -> Self {
        Self::new()
    }
}

impl RouteCCompositor {
    pub fn new() -> Self {
        Self {
            webkit_cache: Mutex::new(BoundedFrameLru::new(WEBKIT_LRU_CAPACITY)),
            image_cache: Mutex::new(BoundedFrameLru::new(IMAGE_LRU_CAPACITY)),
            video_decoder: VideoFrameDecoder::new(),
        }
    }

    /// Returns bounded video frame LRU cache telemetry.
    pub fn video_cache_stats(&self) -> VideoCacheStats {
        self.video_decoder.stats()
    }

    /// Clears internal video, image, and WebKit offscreen frame caches.
    pub fn clear_caches(&self) {
        self.webkit_cache.lock().clear();
        self.image_cache.lock().clear();
        self.video_decoder.clear_cache();
    }

    /// Renders one complete composited RGBA8 frame of `doc` at `time_sec`.
    pub fn render_frame(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        opts: &CompositorOptions,
    ) -> RgbaFrame {
        self.render_frame_ext(doc, time_sec, opts, true, false)
    }

    /// Renders one composited RGBA8 frame with explicit subtitle burn-in and transparent-canvas
    /// alpha control (used by ADR-095 `burnSubtitles` toggle and ProRes 4444 alpha `.mov` export).
    pub fn render_frame_ext(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        opts: &CompositorOptions,
        burn_subtitles: bool,
        transparent_bg: bool,
    ) -> RgbaFrame {
        let w = opts.width.max(64);
        let h = opts.height.max(36);
        let bg = if transparent_bg {
            [0, 0, 0, 0]
        } else {
            [10, 12, 18, 255]
        };
        let mut canvas = RgbaFrame::new_solid(w, h, bg);

        // Iterate tracks bottom-to-top (in Protocol v2 HTML, first `<section>` is topmost!)
        for track in doc.tracks.iter().rev() {
            if track.hidden {
                continue;
            }
            let on_caption_track = is_caption_track(track);
            if !burn_subtitles && on_caption_track {
                continue;
            }

            // Check if a two-clip transition is active at `time_sec` on this track
            let active_tr = doc.transitions.iter().find(|tr| {
                time_sec >= tr.start
                    && time_sec <= tr.start + tr.duration
                    && track.clips.iter().any(|c| c.id == tr.from)
                    && track.clips.iter().any(|c| c.id == tr.to)
            });

            if let Some(tr) = active_tr
                && let (Some(from_clip), Some(to_clip)) = (
                    track.clips.iter().find(|c| c.id == tr.from),
                    track.clips.iter().find(|c| c.id == tr.to),
                )
            {
                if !burn_subtitles
                    && (is_caption_clip(from_clip, on_caption_track)
                        || is_caption_clip(to_clip, on_caption_track))
                {
                    continue;
                }
                let mut fa = self.render_clip_with_effects(
                    from_clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                let mut fb = self.render_clip_with_effects(
                    to_clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                let prog = ((time_sec - tr.start) / tr.duration.max(1e-4)).clamp(0.0, 1.0);
                apply_canvas_overrides_to_layer(from_clip, &mut fa, doc.width, doc.height);
                apply_canvas_overrides_to_layer(to_clip, &mut fb, doc.width, doc.height);
                let blended = apply_transition(&fa, &fb, tr, prog);
                alpha_over(&mut canvas, &blended);
                continue;
            }

            for clip in &track.clips {
                if clip.disabled || time_sec < clip.start || time_sec >= clip.end() {
                    continue;
                }
                if matches!(clip.kind, ClipKind::Audio { .. }) {
                    continue;
                }
                if !burn_subtitles && is_caption_clip(clip, on_caption_track) {
                    continue;
                }
                let mut layer = self.render_clip_with_effects(
                    clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                apply_canvas_overrides_to_layer(clip, &mut layer, doc.width, doc.height);
                alpha_over(&mut canvas, &layer);
            }
        }

        if opts.show_safe_zones {
            draw_safe_zone_guides(&mut canvas);
        }
        canvas
    }

    #[allow(clippy::too_many_arguments)]
    fn render_clip_with_effects(
        &self,
        clip: &Clip,
        timeline_t: f64,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
        on_caption_track: bool,
        doc_height: u32,
    ) -> RgbaFrame {
        let local_t = (timeline_t - clip.start).max(0.0);
        let mut layer =
            self.render_clip_layer_ctx(clip, timeline_t, w, h, opts, on_caption_track, doc_height);

        let has_enabled = clip.effects.iter().any(|fx| fx.enabled);
        if !has_enabled {
            return layer;
        }

        let has_temporal = clip
            .effects
            .iter()
            .any(|fx| fx.enabled && is_temporal_effect(&fx.effect_type));

        if has_temporal {
            let dur = clip.duration.max(0.0);
            let sample_cache: Mutex<HashMap<i64, RgbaFrame>> = Mutex::new(HashMap::new());
            let base_key = (local_t.clamp(0.0, dur) * 1_000_000.0).round() as i64;
            sample_cache.lock().insert(base_key, layer.clone());

            apply_effect_chain_with_temporal(
                &mut layer,
                &clip.effects,
                local_t,
                clip.duration,
                |tau| {
                    let clamped_tau = if tau.is_finite() {
                        tau.clamp(0.0, dur)
                    } else {
                        0.0
                    };
                    let key = (clamped_tau * 1_000_000.0).round() as i64;
                    if let Some(hit) = sample_cache.lock().get(&key).cloned() {
                        return hit;
                    }
                    let sampled = self.render_clip_layer_ctx(
                        clip,
                        clip.start + clamped_tau,
                        w,
                        h,
                        opts,
                        on_caption_track,
                        doc_height,
                    );
                    sample_cache.lock().insert(key, sampled.clone());
                    sampled
                },
            );
        } else {
            apply_effect_chain(&mut layer, &clip.effects, local_t, clip.duration);
        }
        layer
    }

    #[allow(clippy::too_many_arguments)]
    fn render_clip_layer_ctx(
        &self,
        clip: &Clip,
        timeline_t: f64,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
        on_caption_track: bool,
        doc_height: u32,
    ) -> RgbaFrame {
        let local_t = (timeline_t - clip.start).max(0.0);
        match &clip.kind {
            ClipKind::Image { src } => {
                if let Some(loaded) = self.try_load_local_image(src, w, h, opts) {
                    return loaded;
                }
                render_procedural_shot(clip, src, local_t, w, h)
            }
            ClipKind::Video {
                src, media_start, ..
            } => {
                let source_t = compute_video_source_time(clip, *media_start, local_t);
                if let Some(resolved) = resolve_media_path(src, opts.project_root.as_deref())
                    && resolved.exists()
                {
                    if is_video_file(&resolved) {
                        if let Ok(frame) =
                            self.video_decoder.decode_frame(&resolved, source_t, w, h)
                        {
                            return frame;
                        }
                    } else if let Some(loaded) = self.try_load_local_image(src, w, h, opts) {
                        return loaded;
                    }
                }
                render_procedural_shot(clip, src, source_t, w, h)
            }
            ClipKind::Audio { .. } => RgbaFrame::new_solid(w, h, [0, 0, 0, 0]),
            ClipKind::Component {
                composition_src,
                backend,
                playback_start,
                variables,
            } => {
                let comp_t = playback_start + local_t;
                let caption_clip = is_caption_clip(clip, on_caption_track);
                match backend {
                    ComponentBackend::Web
                    | ComponentBackend::Hyperframes
                    | ComponentBackend::Remotion => {
                        if let Some(ref root) = opts.project_root {
                            let primary = root.join("source").join(composition_src);
                            let comp_path = if primary.exists() {
                                primary
                            } else {
                                root.join(composition_src)
                            };
                            if comp_path.exists()
                                && let Ok(html) = std::fs::read_to_string(&comp_path)
                            {
                                let props = serde_json::to_string(variables)
                                    .unwrap_or_else(|_| "{}".into());
                                let cache_key = WebKitCacheKey {
                                    html_sha256: Sha256::digest(html.as_bytes()).into(),
                                    props_sha256: Sha256::digest(props.as_bytes()).into(),
                                    width: w,
                                    height: h,
                                    time_ms: (comp_t * 1000.0).round() as i64,
                                };
                                if let Some(hit) = self.webkit_cache.lock().get(&cache_key) {
                                    return hit;
                                }
                                if let Ok(rgba) = webkit_render_html_component_rgba_with_base_dir(
                                    &html,
                                    &props,
                                    comp_t,
                                    w,
                                    h,
                                    comp_path.parent(),
                                ) {
                                    let frame = RgbaFrame {
                                        width: w,
                                        height: h,
                                        data: rgba,
                                    };
                                    self.webkit_cache.lock().insert(cache_key, frame.clone());
                                    return frame;
                                }
                            }
                        }
                        if caption_clip {
                            render_adr095_caption_with_duration(
                                variables,
                                None,
                                comp_t,
                                clip.duration,
                                w,
                                h,
                                doc_height,
                            )
                        } else {
                            render_native_vector_component(
                                composition_src,
                                variables,
                                comp_t,
                                clip.duration,
                                w,
                                h,
                                doc_height,
                            )
                        }
                    }
                    ComponentBackend::Native | ComponentBackend::Timeline => {
                        if caption_clip {
                            render_adr095_caption_with_duration(
                                variables,
                                None,
                                comp_t,
                                clip.duration,
                                w,
                                h,
                                doc_height,
                            )
                        } else {
                            render_native_vector_component(
                                composition_src,
                                variables,
                                comp_t,
                                clip.duration,
                                w,
                                h,
                                doc_height,
                            )
                        }
                    }
                }
            }
        }
    }

    fn try_load_local_image(
        &self,
        src: &str,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
    ) -> Option<RgbaFrame> {
        let resolved = resolve_media_path(src, opts.project_root.as_deref())?;
        if !resolved.exists() {
            return None;
        }
        let key = format!("{}:{w}x{h}", resolved.display());
        if let Some(cached) = self.image_cache.lock().get(&key) {
            return Some(cached);
        }
        let img = image::open(&resolved).ok()?;
        let resized = img
            .resize_exact(w, h, image::imageops::FilterType::Triangle)
            .to_rgba8();
        let frame = RgbaFrame {
            width: w,
            height: h,
            data: resized.into_raw(),
        };
        self.image_cache.lock().insert(key, frame.clone());
        Some(frame)
    }
}

/// Renders a rich procedural studio camera shot so preview, effects, LUTs, keys, and transitions
/// are visually dynamic even before raw camera footage is imported.
fn render_procedural_shot(clip: &Clip, src: &str, media_t: f64, w: u32, h: u32) -> RgbaFrame {
    let mut frame = RgbaFrame::new_solid(w, h, [14, 18, 28, 255]);
    // Hash clip ID into deterministic cinema palette
    let seed = clip.id.bytes().fold(0x1357_9BDF_u32, |acc, b| {
        acc.wrapping_mul(16777619) ^ (b as u32)
    });
    let hue_shift = (seed % 360) as f32;
    let phase = media_t as f32;

    let wf = w as f32;
    let hf = h as f32;
    let orb_x = 0.5 + 0.22 * (phase * 0.9 + hue_shift * 0.01).cos();
    let orb_y = 0.48 + 0.14 * (phase * 1.15).sin();

    for y in 0..h {
        let ny = y as f32 / hf;
        for x in 0..w {
            let nx = x as f32 / wf;
            let dx = nx - orb_x;
            let dy = (ny - orb_y) * (hf / wf);
            let dist = (dx * dx + dy * dy).sqrt();
            let glow = (1.0 - dist * 2.4).clamp(0.0, 1.0).powi(2);
            let horizon = (1.0 - (ny - 0.62).abs() * 3.5).clamp(0.0, 1.0) * 0.25;

            let base_r =
                0.07 + 0.18 * (1.0 - ny) + glow * (0.18 + 0.35 * ((hue_shift * 0.017).cos().abs()));
            let base_g = 0.10 + 0.24 * ny + glow * 0.48 + horizon;
            let base_b = 0.18 + 0.32 * (1.0 - nx * 0.5) + glow * 0.72 + horizon * 0.8;

            // Subtle studio grid lines
            let grid = if x % 48 == 0 || y % 48 == 0 {
                0.04
            } else {
                0.0
            };
            let r = ((base_r + grid).clamp(0.0, 1.0) * 255.0) as u8;
            let g = ((base_g + grid).clamp(0.0, 1.0) * 255.0) as u8;
            let b = ((base_b + grid).clamp(0.0, 1.0) * 255.0) as u8;
            frame.set_pixel(x, y, [r, g, b, 255]);
        }
    }

    // Subject focal card & progress bar inside the shot
    let _ = src;
    let bar_w = ((w as f32 * 0.5) * ((media_t % 5.0) as f32 / 5.0)) as u32;
    let bar_x = w / 4;
    let bar_y = (h * 58) / 100;
    fill_rect_alpha(&mut frame, bar_x, bar_y, w / 2, 4, [255, 255, 255, 45]);
    fill_rect_alpha(&mut frame, bar_x, bar_y, bar_w, 4, [56, 189, 248, 220]);
    frame
}

fn non_empty_var<'a>(variables: &'a BTreeMap<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = variables
            .get(*key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(s);
        }
    }
    None
}

/// Route-C Track 1: Native CoreText + vector renderer for Hero Title Cards, Lower-Thirds,
/// Chapter Cards & Captions.
fn render_native_vector_component(
    composition_src: &str,
    variables: &BTreeMap<String, Value>,
    local_t: f64,
    duration: f64,
    w: u32,
    h: u32,
    doc_height: u32,
) -> RgbaFrame {
    let src_lower = composition_src.to_ascii_lowercase();
    let has_title_vars =
        non_empty_var(variables, &["title", "headline", "heading", "subtitle"]).is_some();
    let is_caption = src_lower.contains("caption")
        || (!has_title_vars && non_empty_var(variables, &["text"]).is_some());
    if is_caption {
        return render_adr095_caption_with_duration(
            variables, None, local_t, duration, w, h, doc_height,
        );
    }

    let mut layer = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
    let enter_u = (local_t.max(0.0) / 0.35).clamp(0.0, 1.0) as f32;
    let enter = 1.0 - (1.0 - enter_u).powi(3);
    let exit = if duration.is_finite() && duration > 0.05 {
        ((duration - local_t) / 0.30).clamp(0.0, 1.0) as f32
    } else {
        1.0
    };
    let alpha = (enter * exit).clamp(0.0, 1.0);
    if alpha <= 0.01 {
        return layer;
    }

    let primary_text = non_empty_var(variables, &["title", "headline", "heading", "text"]);
    let secondary_text = non_empty_var(variables, &["subtitle", "subheadline", "kicker", "label"]);

    let accent = non_empty_var(variables, &["accent", "accentColor", "accent_color"])
        .and_then(parse_css_color)
        .filter(|c| c[3] > 0)
        .unwrap_or([56, 189, 248, 255]);
    let title_color = non_empty_var(variables, &["color", "textColor", "text_color"])
        .and_then(parse_css_color)
        .filter(|c| c[3] > 0)
        .unwrap_or([248, 250, 252, 255]);
    let card_bg = non_empty_var(variables, &["background", "backgroundColor", "bg"])
        .and_then(parse_css_color)
        .unwrap_or([12, 17, 29, 215]);

    let is_lower_third = src_lower.contains("lower-third")
        || src_lower.contains("lower_third")
        || src_lower.contains("lowerthird")
        || non_empty_var(variables, &["position"])
            .is_some_and(|p| p.eq_ignore_ascii_case("bottom") || p.eq_ignore_ascii_case("lower"));
    let is_chapter = src_lower.contains("chapter") || src_lower.contains("card");

    let wf = w as f32;
    let hf = h as f32;
    let slide_px = (1.0 - enter) * (wf * 0.035);

    let (card_w, card_h, card_x, card_y) = if is_lower_third {
        let cw = (wf * 0.68).round() as u32;
        let ch = (hf * 0.22).round().max(28.0) as u32;
        let cx = ((wf * 0.06) + slide_px).round() as u32;
        let cy = (hf * 0.72).round() as u32;
        (cw, ch, cx, cy)
    } else if is_chapter {
        let cw = (wf * 0.76).round() as u32;
        let ch = (hf * 0.30).round().max(34.0) as u32;
        let cx = ((wf - cw as f32) * 0.5 + slide_px).round().max(0.0) as u32;
        let cy = ((hf - ch as f32) * 0.5).round().max(0.0) as u32;
        (cw, ch, cx, cy)
    } else {
        // Hero Title card
        let cw = (wf * 0.76).round() as u32;
        let ch = (hf * 0.28).round().max(32.0) as u32;
        let cx = ((wf - cw as f32) * 0.5 + slide_px).round().max(0.0) as u32;
        let cy = (hf * 0.14).round() as u32;
        (cw, ch, cx, cy)
    };

    // Translucent glass card backdrop + accent vertical stripe
    if card_bg[3] > 0 {
        let bg_a = ((card_bg[3] as f32) * alpha).round().clamp(0.0, 255.0) as u8;
        fill_rect_alpha(
            &mut layer,
            card_x,
            card_y,
            card_w,
            card_h,
            [card_bg[0], card_bg[1], card_bg[2], bg_a],
        );
    }
    let accent_a = ((accent[3] as f32) * alpha).round().clamp(0.0, 255.0) as u8;
    let stripe_w = ((w as f32 * 0.008).round() as u32).clamp(3, 8);
    fill_rect_alpha(
        &mut layer,
        card_x,
        card_y,
        stripe_w,
        card_h,
        [accent[0], accent[1], accent[2], accent_a],
    );

    if primary_text.is_some() || secondary_text.is_some() {
        let text_cx = card_x as f32 + card_w as f32 * 0.5 + stripe_w as f32 * 0.5;
        let title_font_px = (hf * 0.082).clamp(11.0, (card_h as f32 * 0.42).max(12.0));
        let sub_font_px = (hf * 0.048).clamp(8.5, (card_h as f32 * 0.26).max(9.0));

        let (title_cy, sub_cy) = if primary_text.is_some() && secondary_text.is_some() {
            (
                card_y as f32 + card_h as f32 * 0.36,
                card_y as f32 + card_h as f32 * 0.72,
            )
        } else {
            (
                card_y as f32 + card_h as f32 * 0.50,
                card_y as f32 + card_h as f32 * 0.50,
            )
        };

        if let Some(title) = primary_text {
            let fg_a = ((title_color[3] as f32) * alpha).round().clamp(0.0, 255.0) as u8;
            let fg = [title_color[0], title_color[1], title_color[2], fg_a];
            if let Ok(ct_rgba) = coretext_render_caption_ex_rgba(
                title,
                w,
                h,
                text_cx,
                title_cy,
                title_font_px,
                1.0,
                fg,
                None,
                0.0,
                None,
            ) {
                let text_layer = RgbaFrame {
                    width: w,
                    height: h,
                    data: ct_rgba,
                };
                alpha_over(&mut layer, &text_layer);
            }
        }

        if let Some(subtitle) = secondary_text {
            let sub_a = ((accent[3] as f32) * 0.92 * alpha)
                .round()
                .clamp(0.0, 255.0) as u8;
            let sub_fg = [accent[0], accent[1], accent[2], sub_a];
            if let Ok(ct_rgba) = coretext_render_caption_ex_rgba(
                subtitle,
                w,
                h,
                text_cx,
                sub_cy,
                sub_font_px,
                1.0,
                sub_fg,
                None,
                0.0,
                None,
            ) {
                let sub_layer = RgbaFrame {
                    width: w,
                    height: h,
                    data: ct_rgba,
                };
                alpha_over(&mut layer, &sub_layer);
            }
        }
    } else {
        // Purely graphical accent bar fallback when component supplies no text variables
        fill_rect_alpha(
            &mut layer,
            card_x + stripe_w + 12,
            card_y + card_h / 3,
            (card_w * 55) / 100,
            (card_h / 5).max(6),
            [248, 250, 252, (220.0 * alpha) as u8],
        );
    }

    layer
}

fn fill_rect_alpha(dst: &mut RgbaFrame, rx: u32, ry: u32, rw: u32, rh: u32, src: [u8; 4]) {
    if src[3] == 0 {
        return;
    }
    let x_end = (rx.saturating_add(rw)).min(dst.width);
    let y_end = (ry.saturating_add(rh)).min(dst.height);
    for y in ry.min(dst.height)..y_end {
        for x in rx.min(dst.width)..x_end {
            blend_straight_pixel(dst, x, y, src);
        }
    }
}

fn alpha_over(dst: &mut RgbaFrame, top: &RgbaFrame) {
    let w = dst.width.min(top.width);
    let h = dst.height.min(top.height);
    for y in 0..h {
        for x in 0..w {
            let fg = top.get_pixel(x, y);
            if fg[3] == 0 {
                continue;
            }
            blend_straight_pixel(dst, x, y, fg);
        }
    }
}

fn draw_safe_zone_guides(frame: &mut RgbaFrame) {
    let mx = (frame.width * 5) / 100;
    let my = (frame.height * 5) / 100;
    let my_bottom = (frame.height * 88) / 100;
    for x in (mx..frame.width.saturating_sub(mx)).step_by(6) {
        frame.set_pixel(x, my, [56, 189, 248, 90]);
        frame.set_pixel(x, my_bottom, [250, 204, 21, 95]);
    }
}

pub fn save_frame_png(frame: &RgbaFrame, output_path: &Path) -> Result<()> {
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(
        output_path,
        &frame.data,
        frame.width,
        frame.height,
        image::ColorType::Rgba8,
    )?;
    Ok(())
}

/// Bilinear RGBA8 sampling with clamped source boundary and straight-alpha preservation.
#[inline]
fn sample_bilinear_rgba(
    src: &RgbaFrame,
    x: f64,
    y: f64,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
) -> [u8; 4] {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;

    let sx0 = x0.clamp(min_x, max_x) as u32;
    let sx1 = (x0 + 1).clamp(min_x, max_x) as u32;
    let sy0 = y0.clamp(min_y, max_y) as u32;
    let sy1 = (y0 + 1).clamp(min_y, max_y) as u32;

    let c00 = src.get_pixel(sx0, sy0);
    let c10 = src.get_pixel(sx1, sy0);
    let c01 = src.get_pixel(sx0, sy1);
    let c11 = src.get_pixel(sx1, sy1);

    let mut out = [0u8; 4];
    for ch in 0..4 {
        let top = c00[ch] as f32 + (c10[ch] as f32 - c00[ch] as f32) * fx;
        let bot = c01[ch] as f32 + (c11[ch] as f32 - c01[ch] as f32) * fx;
        out[ch] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Applies ALL ADR-042 `data-fc-overrides` properties onto `layer`:
/// - percentage `crop` insets (`top`, `right`, `bottom`, `left`);
/// - `fitMode` (`"contain"` | `"cover"` | `"fill"` | `"none"` | `"scale-down"`) when target
///   `width`/`height` box differs from canvas;
/// - 2D inverse affine bilinear resampling for `x`/`y` translation, arbitrary positive or negative
///   `scaleX`/`scaleY` (zoom + mirror), `width`/`height` box sizing, `rotation` (degrees around box
///   center), and whole-clip `opacity`.
fn apply_canvas_overrides_to_layer(clip: &Clip, layer: &mut RgbaFrame, doc_w: u32, doc_h: u32) {
    let Ok(Some(ov)) = viva_timeline::parse_clip_overrides(clip) else {
        return;
    };
    let w = layer.width;
    let h = layer.height;
    if w == 0 || h == 0 {
        return;
    }

    let wf = w as f64;
    let hf = h as f64;
    let sx_doc = wf / doc_w.max(1) as f64;
    let sy_doc = hf / doc_h.max(1) as f64;

    // 1. Crop insets in pixel coordinates of the source layer
    let (crop_l, crop_r, crop_t, crop_b) = if let Some(crop) = ov.crop {
        let l = (crop.left.clamp(0.0, 99.0) / 100.0) * wf;
        let r = wf - (crop.right.clamp(0.0, 99.0) / 100.0) * wf;
        let t = (crop.top.clamp(0.0, 99.0) / 100.0) * hf;
        let b = hf - (crop.bottom.clamp(0.0, 99.0) / 100.0) * hf;
        (l, r.max(l), t, b.max(t))
    } else {
        (0.0, wf, 0.0, hf)
    };

    // 2. Target box geometry & fitMode scaling
    let box_w = ov
        .width
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|bw| (bw * sx_doc).max(1.0))
        .unwrap_or(wf);
    let box_h = ov
        .height
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|bh| (bh * sy_doc).max(1.0))
        .unwrap_or(hf);
    let box_left = match ov.x.filter(|v| v.is_finite()) {
        Some(xv) => xv * sx_doc,
        None => (wf - box_w) * 0.5,
    };
    let box_top = match ov.y.filter(|v| v.is_finite()) {
        Some(yv) => yv * sy_doc,
        None => (hf - box_h) * 0.5,
    };
    let box_cx = box_left + box_w * 0.5;
    let box_cy = box_top + box_h * 0.5;

    let fit_mode = ov.fit_mode.as_deref().unwrap_or("fill");
    let (fit_sx, fit_sy) = match fit_mode {
        "contain" => {
            let s = (box_w / wf).min(box_h / hf);
            (s, s)
        }
        "cover" => {
            let s = (box_w / wf).max(box_h / hf);
            (s, s)
        }
        "none" => (1.0, 1.0),
        "scale-down" => {
            let s = (box_w / wf).min(box_h / hf).min(1.0);
            (s, s)
        }
        // "fill" (default)
        _ => (box_w / wf, box_h / hf),
    };

    let scale_x = ov
        .scale_x
        .filter(|v| v.is_finite() && v.abs() >= 1e-4)
        .unwrap_or(1.0);
    let scale_y = ov
        .scale_y
        .filter(|v| v.is_finite() && v.abs() >= 1e-4)
        .unwrap_or(1.0);
    let rot_deg = ov.rotation.filter(|v| v.is_finite()).unwrap_or(0.0);
    let opacity = ov
        .opacity
        .filter(|v| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0) as f32;

    let is_geom_identity = (box_w - wf).abs() < 1e-3
        && (box_h - hf).abs() < 1e-3
        && box_left.abs() < 1e-3
        && box_top.abs() < 1e-3
        && (fit_sx - 1.0).abs() < 1e-6
        && (fit_sy - 1.0).abs() < 1e-6
        && (scale_x - 1.0).abs() < 1e-6
        && (scale_y - 1.0).abs() < 1e-6
        && rot_deg.abs() < 1e-6;

    if is_geom_identity {
        if ov.crop.is_some() {
            let x_min = crop_l.round() as u32;
            let x_max = crop_r.round() as u32;
            let y_min = crop_t.round() as u32;
            let y_max = crop_b.round() as u32;
            for y in 0..h {
                for x in 0..w {
                    if x < x_min || x >= x_max || y < y_min || y >= y_max {
                        layer.set_pixel(x, y, [0, 0, 0, 0]);
                    }
                }
            }
        }
        if opacity < 0.999 {
            for px in layer.data.as_chunks_mut::<4>().0 {
                px[3] = (px[3] as f32 * opacity).round().clamp(0.0, 255.0) as u8;
            }
        }
        return;
    }

    // 3. Full 2D inverse affine resampling (bilinear) into a fresh transparent canvas
    let src = layer.clone();
    let mut dst = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);

    let rot_rad = rot_deg.to_radians();
    let cos_r = rot_rad.cos();
    let sin_r = rot_rad.sin();
    let inv_sx = 1.0 / scale_x;
    let inv_sy = 1.0 / scale_y;
    let inv_fit_sx = 1.0 / fit_sx.max(1e-6);
    let inv_fit_sy = 1.0 / fit_sy.max(1e-6);
    let half_box_w = box_w * 0.5;
    let half_box_h = box_h * 0.5;
    let half_w = wf * 0.5;
    let half_h = hf * 0.5;

    let min_x = (crop_l.floor() as i32).clamp(0, w as i32 - 1);
    let max_x = ((crop_r.ceil() as i32) - 1).clamp(min_x, w as i32 - 1);
    let min_y = (crop_t.floor() as i32).clamp(0, h as i32 - 1);
    let max_y = ((crop_b.ceil() as i32) - 1).clamp(min_y, h as i32 - 1);

    if crop_r <= crop_l || crop_b <= crop_t || opacity <= 0.001 {
        *layer = dst;
        return;
    }

    for py in 0..h {
        let dy = py as f64 + 0.5 - box_cy;
        for px in 0..w {
            let dx = px as f64 + 0.5 - box_cx;
            // Inverse rotate around box center
            let rx = dx * cos_r + dy * sin_r;
            let ry = -dx * sin_r + dy * cos_r;
            // Inverse scale
            let lx = rx * inv_sx;
            let ly = ry * inv_sy;
            // Clip to target box
            if lx.abs() > half_box_w || ly.abs() > half_box_h {
                continue;
            }
            // Inverse fitMode into source pixel coordinates
            let src_x = half_w + lx * inv_fit_sx;
            let src_y = half_h + ly * inv_fit_sy;
            if src_x < crop_l || src_x >= crop_r || src_y < crop_t || src_y >= crop_b {
                continue;
            }
            let mut rgba =
                sample_bilinear_rgba(&src, src_x - 0.5, src_y - 0.5, min_x, max_x, min_y, max_y);
            if opacity < 0.999 {
                rgba[3] = (rgba[3] as f32 * opacity).round().clamp(0.0, 255.0) as u8;
            }
            dst.set_pixel(px, py, rgba);
        }
    }

    *layer = dst;
}
