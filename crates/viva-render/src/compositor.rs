//! Route-C Hybrid Frame Compositor:
//! - Track 1 (Native Metal / SIMD Vector Compositor): Multi-track video/image layers, 328 GPU pixel
//!   effects, 16 two-clip transitions, anti-aliased glass title cards, karaoke captions & safe zones.
//! - Track 2 (macOS System `WKWebView` Deterministic Offscreen Backend): Renders `data-fc-backend="web"`
//!   HTML/CSS/Canvas components via `viva_apple_sys::webkit_render_html_component_rgba` with `frameKey` caching.

use crate::captions::{
    blend_straight_pixel, is_caption_clip, is_caption_track, render_adr095_caption,
};
use crate::video_decoder::{
    VideoCacheStats, VideoFrameDecoder, compute_video_source_time, is_video_file,
    resolve_media_path,
};
use anyhow::Result;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::Path;
use viva_apple_sys::webkit_render_html_component_rgba;
use viva_effects::{RgbaFrame, apply_effect_chain, apply_transition};
use viva_timeline::{Clip, ClipKind, ComponentBackend, EffectInstance, TimelineDocument};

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

pub struct RouteCCompositor {
    webkit_cache: Mutex<HashMap<String, RgbaFrame>>,
    image_cache: Mutex<HashMap<String, RgbaFrame>>,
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
            webkit_cache: Mutex::new(HashMap::new()),
            image_cache: Mutex::new(HashMap::new()),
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
                    doc.fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                let mut fb = self.render_clip_with_effects(
                    to_clip,
                    time_sec,
                    doc.fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                let prog = ((time_sec - tr.start) / tr.duration.max(1e-4)).clamp(0.0, 1.0);
                apply_canvas_overrides_to_layer(from_clip, &mut fa);
                apply_canvas_overrides_to_layer(to_clip, &mut fb);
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
                    doc.fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc.height,
                );
                apply_canvas_overrides_to_layer(clip, &mut layer);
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
        doc_fps: u32,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
        on_caption_track: bool,
        doc_height: u32,
    ) -> RgbaFrame {
        let local_t = (timeline_t - clip.start).max(0.0);

        let mut temporal_effects: Vec<&EffectInstance> = Vec::new();
        let mut non_temporal_effects: Vec<EffectInstance> = Vec::new();
        for fx in &clip.effects {
            if !fx.enabled {
                continue;
            }
            if temporal_effect_slug(&fx.effect_type).is_some() {
                temporal_effects.push(fx);
            } else {
                non_temporal_effects.push(fx.clone());
            }
        }

        let mut layer = if temporal_effects.is_empty() {
            self.render_clip_layer_ctx(clip, timeline_t, w, h, opts, on_caption_track, doc_height)
        } else {
            let mut sample_cache: HashMap<i64, RgbaFrame> = HashMap::new();
            self.eval_temporal_chain(
                clip,
                &temporal_effects,
                local_t,
                doc_fps,
                w,
                h,
                opts,
                on_caption_track,
                doc_height,
                &mut sample_cache,
            )
        };

        if !non_temporal_effects.is_empty() {
            let needs_temporal_sampler = non_temporal_effects
                .iter()
                .any(|fx| viva_effects::is_temporal_effect(&fx.effect_type));
            if needs_temporal_sampler {
                viva_effects::apply_effect_chain_with_temporal(
                    &mut layer,
                    &non_temporal_effects,
                    local_t,
                    clip.duration,
                    |tau| {
                        self.render_clip_layer_ctx(
                            clip,
                            clip.start + tau.clamp(0.0, clip.duration),
                            w,
                            h,
                            opts,
                            on_caption_track,
                            doc_height,
                        )
                    },
                );
            } else {
                apply_effect_chain(&mut layer, &non_temporal_effects, local_t, clip.duration);
            }
        }
        layer
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_temporal_chain(
        &self,
        clip: &Clip,
        effects: &[&EffectInstance],
        local_t: f64,
        doc_fps: u32,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
        on_caption_track: bool,
        doc_height: u32,
        base_cache: &mut HashMap<i64, RgbaFrame>,
    ) -> RgbaFrame {
        let dur = clip.duration.max(0.0);
        let clamped_t = local_t.clamp(0.0, dur);
        let Some((&fx, rest)) = effects.split_last() else {
            let key = (clamped_t * 1_000_000.0).round() as i64;
            if let Some(hit) = base_cache.get(&key) {
                return hit.clone();
            }
            let frame = self.render_clip_layer_ctx(
                clip,
                clip.start + clamped_t,
                w,
                h,
                opts,
                on_caption_track,
                doc_height,
            );
            base_cache.insert(key, frame.clone());
            return frame;
        };

        let frame_dt = 1.0 / doc_fps.max(1) as f64;
        let slug = temporal_effect_slug(&fx.effect_type).unwrap_or("");

        match slug {
            "posterize-time" => {
                let target_fps =
                    effect_param_f64(fx, &["fps", "frame_rate", "rate"], 12.0).clamp(0.5, 60.0);
                let quantized_tau = ((clamped_t * target_fps).floor() / target_fps).clamp(0.0, dur);
                self.eval_temporal_chain(
                    clip,
                    rest,
                    quantized_tau,
                    doc_fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc_height,
                    base_cache,
                )
            }
            "echo" => {
                let samples = effect_param_f64(fx, &["samples", "number_of_echoes", "echoes"], 5.0)
                    .round()
                    .clamp(2.0, 12.0) as usize;
                let echo_time = effect_param_f64_opt(fx, &["echo_time", "delay", "interval"])
                    .map(|v| v.abs().clamp(0.005, 1.0))
                    .unwrap_or_else(|| {
                        (effect_param_f64(fx, &["smoothness"], 50.0) * 0.001).clamp(frame_dt, 0.25)
                    });
                let decay =
                    effect_param_f64(fx, &["decay", "falloff"], 0.65).clamp(0.1, 0.95) as f32;
                let operator = fx
                    .params
                    .get("operator")
                    .and_then(|v| v.as_str())
                    .unwrap_or("average")
                    .to_ascii_lowercase();

                let mut frames = Vec::with_capacity(samples);
                let mut weights = Vec::with_capacity(samples);
                let mut weight = 1.0_f32;
                for i in 0..samples {
                    let sample_tau = (clamped_t - i as f64 * echo_time).clamp(0.0, dur);
                    frames.push(self.eval_temporal_chain(
                        clip,
                        rest,
                        sample_tau,
                        doc_fps,
                        w,
                        h,
                        opts,
                        on_caption_track,
                        doc_height,
                        base_cache,
                    ));
                    weights.push(weight);
                    weight *= decay;
                }
                blend_temporal_frames(&frames, &weights, &operator)
            }
            "wide-time" => {
                let samples = effect_param_f64(fx, &["samples"], 5.0)
                    .round()
                    .clamp(3.0, 11.0) as usize;
                let half_span = effect_param_f64_opt(fx, &["window", "span"])
                    .map(|v| v.abs().clamp(frame_dt, 0.5))
                    .unwrap_or_else(|| {
                        (effect_param_f64(fx, &["smoothness"], 50.0) * 0.0012).clamp(frame_dt, 0.30)
                    });

                let mut frames = Vec::with_capacity(samples);
                let mut weights = Vec::with_capacity(samples);
                for i in 0..samples {
                    let frac = (i as f64 / (samples - 1).max(1) as f64) * 2.0 - 1.0;
                    let sample_tau = (clamped_t + frac * half_span).clamp(0.0, dur);
                    frames.push(self.eval_temporal_chain(
                        clip,
                        rest,
                        sample_tau,
                        doc_fps,
                        w,
                        h,
                        opts,
                        on_caption_track,
                        doc_height,
                        base_cache,
                    ));
                    weights.push((1.0 - 0.5 * frac.abs()) as f32);
                }
                blend_temporal_frames(&frames, &weights, "average")
            }
            "timewarp" => {
                let speed_factor = if let Some(pct) = effect_param_f64_opt(fx, &["speed_percent"]) {
                    (pct / 100.0).clamp(0.05, 8.0)
                } else if let Some(spd) = effect_param_f64_opt(fx, &["speed", "rate"]) {
                    if spd > 5.0 {
                        (spd / 100.0).clamp(0.05, 8.0)
                    } else {
                        spd.clamp(0.05, 8.0)
                    }
                } else {
                    1.0
                };
                let samples = effect_param_f64(fx, &["samples"], 5.0)
                    .round()
                    .clamp(1.0, 9.0) as usize;
                let shutter_span = (effect_param_f64(fx, &["smoothness", "shutter"], 50.0)
                    * 0.0008)
                    .clamp(0.0, 0.15);
                let warped_tau = (clamped_t * speed_factor).clamp(0.0, dur);

                if samples <= 1 || shutter_span < 1e-4 {
                    return self.eval_temporal_chain(
                        clip,
                        rest,
                        warped_tau,
                        doc_fps,
                        w,
                        h,
                        opts,
                        on_caption_track,
                        doc_height,
                        base_cache,
                    );
                }

                let mut frames = Vec::with_capacity(samples);
                let mut weights = Vec::with_capacity(samples);
                for i in 0..samples {
                    let frac = (i as f64 / (samples - 1).max(1) as f64) * 2.0 - 1.0;
                    let sample_tau = (warped_tau + frac * shutter_span).clamp(0.0, dur);
                    frames.push(self.eval_temporal_chain(
                        clip,
                        rest,
                        sample_tau,
                        doc_fps,
                        w,
                        h,
                        opts,
                        on_caption_track,
                        doc_height,
                        base_cache,
                    ));
                    weights.push((-2.0 * (frac as f32) * (frac as f32)).exp());
                }
                blend_temporal_frames(&frames, &weights, "average")
            }
            "time-difference" => {
                let delta = effect_param_f64_opt(fx, &["delta", "time_offset", "offset", "delay"])
                    .map(|v| v.abs().clamp(0.005, 2.0))
                    .unwrap_or_else(|| {
                        (effect_param_f64(fx, &["smoothness"], 50.0) * 0.002).clamp(frame_dt, 0.50)
                    });
                let gain = effect_param_f64_opt(fx, &["gain", "contrast", "intensity"])
                    .unwrap_or_else(|| {
                        (effect_param_f64(fx, &["smoothness"], 50.0) / 25.0).clamp(1.0, 6.0)
                    })
                    .clamp(0.25, 12.0) as f32;
                let absolute = fx
                    .params
                    .get("absolute")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);

                let curr = self.eval_temporal_chain(
                    clip,
                    rest,
                    clamped_t,
                    doc_fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc_height,
                    base_cache,
                );
                let prev_tau = (clamped_t - delta).clamp(0.0, dur);
                let prev = self.eval_temporal_chain(
                    clip,
                    rest,
                    prev_tau,
                    doc_fps,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    doc_height,
                    base_cache,
                );
                compute_time_difference(&curr, &prev, gain, absolute)
            }
            _ => self.eval_temporal_chain(
                clip,
                rest,
                clamped_t,
                doc_fps,
                w,
                h,
                opts,
                on_caption_track,
                doc_height,
                base_cache,
            ),
        }
    }

    #[allow(dead_code)]
    fn render_clip_layer(
        &self,
        clip: &Clip,
        timeline_t: f64,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
    ) -> RgbaFrame {
        self.render_clip_layer_ctx(clip, timeline_t, w, h, opts, false, h)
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
                            let comp_path = root.join("source").join(composition_src);
                            if comp_path.exists()
                                && let Ok(html) = std::fs::read_to_string(&comp_path)
                            {
                                let props = serde_json::to_string(variables)
                                    .unwrap_or_else(|_| "{}".into());
                                let cache_key =
                                    format!("{}:{}:{w}x{h}:{:.2}", composition_src, props, comp_t);
                                if let Some(hit) = self.webkit_cache.lock().get(&cache_key).cloned()
                                {
                                    return hit;
                                }
                                if let Ok(rgba) =
                                    webkit_render_html_component_rgba(&html, &props, comp_t, w, h)
                                {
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
                            render_adr095_caption(variables, None, comp_t, w, h, doc_height)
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
                            render_adr095_caption(variables, None, comp_t, w, h, doc_height)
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
        if let Some(cached) = self.image_cache.lock().get(&key).cloned() {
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

/// Route-C Track 1: Pure native GPU/vector renderer for Title Cards, Lower-Thirds & Captions.
fn render_native_vector_component(
    composition_src: &str,
    variables: &std::collections::BTreeMap<String, serde_json::Value>,
    local_t: f64,
    duration: f64,
    w: u32,
    h: u32,
    doc_height: u32,
) -> RgbaFrame {
    let is_caption =
        composition_src.to_ascii_lowercase().contains("caption") || variables.contains_key("text");
    if is_caption {
        return render_adr095_caption(variables, None, local_t, w, h, doc_height);
    }

    let mut layer = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
    let enter = (local_t / 0.35).clamp(0.0, 1.0) as f32;
    let exit = ((duration - local_t) / 0.30).clamp(0.0, 1.0) as f32;
    let alpha = (enter * exit).clamp(0.0, 1.0);
    if alpha <= 0.01 {
        return layer;
    }

    // Hero Title / Lower-Third motion card with animated slide-in
    let slide = ((1.0 - enter) * 24.0) as u32;
    let card_w = (w * 56) / 100;
    let card_h = (h * 20) / 100;
    let cx = (w * 8) / 100 + slide;
    let cy = (h * 14) / 100;
    fill_rect_alpha(
        &mut layer,
        cx,
        cy,
        card_w,
        card_h,
        [12, 17, 29, (215.0 * alpha) as u8],
    );
    // Accent vertical stripe
    fill_rect_alpha(
        &mut layer,
        cx,
        cy,
        5,
        card_h,
        [56, 189, 248, (255.0 * alpha) as u8],
    );
    // Title & subtitle typographic bars
    fill_rect_alpha(
        &mut layer,
        cx + 18,
        cy + card_h / 4,
        (card_w * 68) / 100,
        (card_h / 4).max(8),
        [248, 250, 252, (240.0 * alpha) as u8],
    );
    fill_rect_alpha(
        &mut layer,
        cx + 18,
        cy + (card_h * 62) / 100,
        (card_w * 48) / 100,
        (card_h / 6).max(5),
        [56, 189, 248, (200.0 * alpha) as u8],
    );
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

fn temporal_effect_slug(effect_type: &str) -> Option<&'static str> {
    let stripped = effect_type
        .trim()
        .strip_prefix("builtin.")
        .unwrap_or(effect_type.trim());
    let slug = stripped.split('@').next().unwrap_or(stripped);
    match slug {
        "echo" => Some("echo"),
        "wide-time" => Some("wide-time"),
        "timewarp" => Some("timewarp"),
        "posterize-time" => Some("posterize-time"),
        "time-difference" => Some("time-difference"),
        _ => None,
    }
}

fn effect_param_f64_opt(fx: &EffectInstance, keys: &[&str]) -> Option<f64> {
    for key in keys {
        if let Some(v) = fx.params.get(*key).and_then(|v| v.as_f64())
            && v.is_finite()
        {
            return Some(v);
        }
    }
    None
}

fn effect_param_f64(fx: &EffectInstance, keys: &[&str], default: f64) -> f64 {
    effect_param_f64_opt(fx, keys).unwrap_or(default)
}

fn blend_temporal_frames(frames: &[RgbaFrame], weights: &[f32], operator: &str) -> RgbaFrame {
    debug_assert!(!frames.is_empty() && frames.len() == weights.len());
    let w = frames[0].width;
    let h = frames[0].height;
    let byte_len = (w as usize) * (h as usize) * 4;
    let mut out = vec![0u8; byte_len];

    match operator {
        "maximum" | "max" => {
            for idx in (0..byte_len).step_by(4) {
                let mut best = [0.0_f32; 4];
                for (frame, &wt) in frames.iter().zip(weights.iter()) {
                    for ch in 0..4 {
                        let v = frame.data[idx + ch] as f32 * wt;
                        if v > best[ch] {
                            best[ch] = v;
                        }
                    }
                }
                for ch in 0..4 {
                    out[idx + ch] = best[ch].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        "add" => {
            for idx in (0..byte_len).step_by(4) {
                let mut acc = [0.0_f32; 4];
                for (frame, &wt) in frames.iter().zip(weights.iter()) {
                    for ch in 0..4 {
                        acc[ch] += frame.data[idx + ch] as f32 * wt;
                    }
                }
                for ch in 0..4 {
                    out[idx + ch] = acc[ch].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        "screen" => {
            for idx in (0..byte_len).step_by(4) {
                let mut inv_prod = [1.0_f32; 4];
                for (frame, &wt) in frames.iter().zip(weights.iter()) {
                    for ch in 0..4 {
                        let v = (frame.data[idx + ch] as f32 / 255.0 * wt).clamp(0.0, 1.0);
                        inv_prod[ch] *= 1.0 - v;
                    }
                }
                for ch in 0..4 {
                    out[idx + ch] = ((1.0 - inv_prod[ch]) * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        _ => {
            let weight_sum: f32 = weights.iter().copied().sum::<f32>().max(1e-6);
            let inv = 1.0 / weight_sum;
            for idx in (0..byte_len).step_by(4) {
                let mut acc = [0.0_f32; 4];
                for (frame, &wt) in frames.iter().zip(weights.iter()) {
                    for ch in 0..4 {
                        acc[ch] += frame.data[idx + ch] as f32 * wt;
                    }
                }
                for ch in 0..4 {
                    out[idx + ch] = (acc[ch] * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    RgbaFrame {
        width: w,
        height: h,
        data: out,
    }
}

fn compute_time_difference(
    curr: &RgbaFrame,
    prev: &RgbaFrame,
    gain: f32,
    absolute: bool,
) -> RgbaFrame {
    let w = curr.width.min(prev.width);
    let h = curr.height.min(prev.height);
    let byte_len = (w as usize) * (h as usize) * 4;
    let mut out = vec![0u8; byte_len];
    for idx in (0..byte_len).step_by(4) {
        for ch in 0..3 {
            let diff = curr.data[idx + ch] as f32 - prev.data[idx + ch] as f32;
            let val = if absolute {
                diff.abs() * gain
            } else {
                127.5 + diff * 0.5 * gain
            };
            out[idx + ch] = val.round().clamp(0.0, 255.0) as u8;
        }
        out[idx + 3] = curr.data[idx + 3].max(prev.data[idx + 3]);
    }
    RgbaFrame {
        width: w,
        height: h,
        data: out,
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

/// Applies ADR-042 `data-fc-overrides` (whole-clip horizontal/vertical mirror, inset crop, opacity).
fn apply_canvas_overrides_to_layer(clip: &Clip, layer: &mut RgbaFrame) {
    let Ok(Some(ov)) = viva_timeline::parse_clip_overrides(clip) else {
        return;
    };
    let w = layer.width;
    let h = layer.height;

    if ov.scale_x.is_some_and(|sx| sx < 0.0) {
        for y in 0..h {
            for x in 0..(w / 2) {
                let left = layer.get_pixel(x, y);
                let right = layer.get_pixel(w - 1 - x, y);
                layer.set_pixel(x, y, right);
                layer.set_pixel(w - 1 - x, y, left);
            }
        }
    }
    if ov.scale_y.is_some_and(|sy| sy < 0.0) {
        for y in 0..(h / 2) {
            for x in 0..w {
                let top = layer.get_pixel(x, y);
                let bot = layer.get_pixel(x, h - 1 - y);
                layer.set_pixel(x, y, bot);
                layer.set_pixel(x, h - 1 - y, top);
            }
        }
    }
    if let Some(crop) = ov.crop {
        let x_min = ((crop.left.clamp(0.0, 99.0) / 100.0) * w as f64).round() as u32;
        let x_max =
            w.saturating_sub(((crop.right.clamp(0.0, 99.0) / 100.0) * w as f64).round() as u32);
        let y_min = ((crop.top.clamp(0.0, 99.0) / 100.0) * h as f64).round() as u32;
        let y_max =
            h.saturating_sub(((crop.bottom.clamp(0.0, 99.0) / 100.0) * h as f64).round() as u32);
        for y in 0..h {
            for x in 0..w {
                if x < x_min || x >= x_max || y < y_min || y >= y_max {
                    layer.set_pixel(x, y, [0, 0, 0, 0]);
                }
            }
        }
    }
    if let Some(op) = ov.opacity {
        let factor = op.clamp(0.0, 1.0) as f32;
        if factor < 0.999 {
            for px in layer.data.as_chunks_mut::<4>().0 {
                px[3] = (px[3] as f32 * factor).round() as u8;
            }
        }
    }
}
