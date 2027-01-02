//! Route-C Hybrid Frame Compositor:
//! - Track 1 (Native Metal / CoreText / SIMD Vector Compositor): Multi-track video/image layers,
//!   328 GPU pixel effects in exact stack order, 16 two-clip transitions, CoreText Hero Titles /
//!   Lower-Thirds / Karaoke Captions, full 2D affine ADR-042 canvas overrides, and safe zones.
//! - Track 2 (macOS System `WKWebView` Deterministic Offscreen Backend): Renders `data-fc-backend="web"`
//!   HTML/CSS/Canvas components via `viva_apple_sys::webkit_render_html_component_rgba_with_base_dir`
//!   with a content-hashed 128-entry LRU cache at 1 ms temporal precision.

use crate::audio_mixer::{MIX_SAMPLE_RATE, mix_timeline_audio};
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
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;
use viva_apple_sys::{
    coretext_render_caption_ex_rgba, webkit_render_html_component_rgba_with_base_dir,
};
use viva_effects::{
    EffectChainContext, RgbaFrame, apply_effect_chain_with_context, apply_transition,
    is_temporal_effect,
};
use viva_timeline::{Clip, ClipKind, ComponentBackend, TimelineDocument};

/// Bounded LRU capacity for Track-2 `WKWebView` offscreen rendered frames.
const WEBKIT_LRU_CAPACITY: usize = 128;

/// Bounded LRU capacity for decoded local still images.
const IMAGE_LRU_CAPACITY: usize = 64;

/// Maximum recursive nesting depth for `ComponentBackend::Timeline` sub-compositions.
pub(crate) const MAX_SUBTIMELINE_DEPTH: usize = 4;

/// Bounded LRU capacity for parsed `ComponentBackend::Timeline` sub-documents.
const SUBTIMELINE_CACHE_CAPACITY: usize = 64;

/// Bounded LRU capacity for cached 48 kHz stereo mixed timeline audio buffers.
const AUDIO_MIX_CACHE_CAPACITY: usize = 8;

/// Real 48 kHz stereo PCM window length supplied to `audio-spectrum` / `audio-waveform`.
const AUDIO_PCM_WINDOW_FRAMES: usize = 1024;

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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ImageCacheKey {
    path: PathBuf,
    width: u32,
    height: u32,
    len: u64,
    mtime_nanos: u128,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SubtimelineCacheKey {
    canonical_path: PathBuf,
    len: u64,
    mtime_nanos: u128,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AudioMixCacheKey {
    bundle_hash: String,
    track_count: usize,
    project_root: Option<PathBuf>,
    media_fingerprint: [u8; 32],
}

struct LruEntry<V> {
    value: V,
    last_used: u64,
}

struct BoundedLru<K, V> {
    capacity: usize,
    clock: u64,
    entries: HashMap<K, LruEntry<V>>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> BoundedLru<K, V> {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            clock: 0,
            entries: HashMap::with_capacity(cap),
        }
    }

    fn get(&mut self, key: &K) -> Option<V> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return Some(entry.value.clone());
        }
        None
    }

    fn insert(&mut self, key: K, value: V) {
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
                value,
                last_used: self.clock,
            },
        );
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

type CachedAudioMix = Option<Arc<Vec<[f32; 2]>>>;

pub struct RouteCCompositor {
    webkit_cache: Mutex<BoundedLru<WebKitCacheKey, RgbaFrame>>,
    image_cache: Mutex<BoundedLru<ImageCacheKey, RgbaFrame>>,
    subtimeline_cache: Mutex<BoundedLru<SubtimelineCacheKey, Arc<TimelineDocument>>>,
    audio_mix_cache: Mutex<BoundedLru<AudioMixCacheKey, CachedAudioMix>>,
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
            webkit_cache: Mutex::new(BoundedLru::new(WEBKIT_LRU_CAPACITY)),
            image_cache: Mutex::new(BoundedLru::new(IMAGE_LRU_CAPACITY)),
            subtimeline_cache: Mutex::new(BoundedLru::new(SUBTIMELINE_CACHE_CAPACITY)),
            audio_mix_cache: Mutex::new(BoundedLru::new(AUDIO_MIX_CACHE_CAPACITY)),
            video_decoder: VideoFrameDecoder::new(),
        }
    }

    /// Returns bounded video frame LRU cache telemetry.
    pub fn video_cache_stats(&self) -> VideoCacheStats {
        self.video_decoder.stats()
    }

    /// Clears internal video, image, sub-timeline, audio mix, and WebKit offscreen frame caches.
    pub fn clear_caches(&self) {
        self.webkit_cache.lock().clear();
        self.image_cache.lock().clear();
        self.subtimeline_cache.lock().clear();
        self.audio_mix_cache.lock().clear();
        self.video_decoder.clear_cache();
    }

    /// Prewarms the Track-2 `WKWebView` offscreen frame cache on the main thread for any active
    /// `Web` / `Hyperframes` / `Remotion` components at `time_sec` (including both `from` and `to`
    /// clips of an active transition and recursive `ComponentBackend::Timeline` subtimelines).
    ///
    /// Returns in `< 1 µs` with zero allocations or locks when no active clip uses a WebKit or
    /// subtimeline backend, and allows subsequent background-thread `render_frame` calls to hit
    /// `self.webkit_cache` directly instead of failing `webkit_offscreen_requires_active_main_runloop`.
    pub fn prewarm_web_components_for_frame(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        opts: &CompositorOptions,
    ) {
        if !time_sec.is_finite() {
            return;
        }
        let Some(root) = opts.project_root.as_deref() else {
            return;
        };
        let w = opts.width.max(64);
        let h = opts.height.max(36);
        let visited = HashSet::new();
        self.prewarm_web_components_inner(doc, time_sec, w, h, root, 0, &visited);
    }

    #[allow(clippy::too_many_arguments)]
    fn prewarm_web_components_inner(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        w: u32,
        h: u32,
        project_root: &Path,
        subcomp_depth: usize,
        visited_subcomps: &HashSet<PathBuf>,
    ) {
        for track in doc.tracks.iter().rev() {
            if track.hidden {
                continue;
            }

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
                self.prewarm_clip_web_components(
                    from_clip,
                    time_sec,
                    w,
                    h,
                    project_root,
                    subcomp_depth,
                    visited_subcomps,
                );
                self.prewarm_clip_web_components(
                    to_clip,
                    time_sec,
                    w,
                    h,
                    project_root,
                    subcomp_depth,
                    visited_subcomps,
                );
                continue;
            }

            for clip in &track.clips {
                if clip.disabled || time_sec < clip.start || time_sec >= clip.end() {
                    continue;
                }
                self.prewarm_clip_web_components(
                    clip,
                    time_sec,
                    w,
                    h,
                    project_root,
                    subcomp_depth,
                    visited_subcomps,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prewarm_clip_web_components(
        &self,
        clip: &Clip,
        timeline_t: f64,
        w: u32,
        h: u32,
        project_root: &Path,
        subcomp_depth: usize,
        visited_subcomps: &HashSet<PathBuf>,
    ) {
        let ClipKind::Component {
            composition_src,
            backend,
            playback_start,
            variables,
        } = &clip.kind
        else {
            return;
        };

        let local_t = (timeline_t - clip.start).max(0.0);
        match backend {
            ComponentBackend::Web | ComponentBackend::Hyperframes | ComponentBackend::Remotion => {
                let comp_path = resolve_web_component_path(project_root, composition_src);
                if !comp_path.is_file() {
                    return;
                }
                let Ok(html) = std::fs::read_to_string(&comp_path) else {
                    return;
                };
                let comp_t = playback_start + local_t;
                let props = serde_json::to_string(variables).unwrap_or_else(|_| "{}".into());
                let cache_key = make_webkit_cache_key(&html, &props, w, h, comp_t);
                if self.webkit_cache.lock().get(&cache_key).is_some() {
                    return;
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
                    self.webkit_cache.lock().insert(cache_key, frame);
                }
            }
            ComponentBackend::Timeline => {
                if subcomp_depth >= MAX_SUBTIMELINE_DEPTH {
                    return;
                }
                let Some(sub_path) = resolve_subtimeline_path(project_root, composition_src) else {
                    return;
                };
                let canonical = std::fs::canonicalize(&sub_path).unwrap_or(sub_path);
                if visited_subcomps.contains(&canonical) {
                    return;
                }
                let Some(sub_doc) = self.load_subtimeline_doc(&canonical) else {
                    return;
                };
                let templated_sub = if variables.is_empty() {
                    None
                } else {
                    Some(apply_parent_variables_to_subtimeline(&sub_doc, variables))
                };
                let effective_sub_doc = templated_sub.as_ref().unwrap_or(sub_doc.as_ref());
                let source_t = compute_video_source_time(clip, *playback_start, local_t);
                let max_t = if effective_sub_doc.duration.is_finite() {
                    effective_sub_doc.duration.max(0.0)
                } else {
                    0.0
                };
                let sub_time = source_t.clamp(0.0, max_t);
                let mut next_visited = visited_subcomps.clone();
                next_visited.insert(canonical);
                self.prewarm_web_components_inner(
                    effective_sub_doc,
                    sub_time,
                    w,
                    h,
                    project_root,
                    subcomp_depth + 1,
                    &next_visited,
                );
            }
            ComponentBackend::Native => {}
        }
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
        let visited = HashSet::new();
        self.render_frame_inner(
            doc,
            time_sec,
            opts,
            burn_subtitles,
            transparent_bg,
            0,
            &visited,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame_inner(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        opts: &CompositorOptions,
        burn_subtitles: bool,
        transparent_bg: bool,
        subcomp_depth: usize,
        visited_subcomps: &HashSet<PathBuf>,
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
                    doc,
                    from_clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    burn_subtitles,
                    subcomp_depth,
                    visited_subcomps,
                );
                let mut fb = self.render_clip_with_effects(
                    doc,
                    to_clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    burn_subtitles,
                    subcomp_depth,
                    visited_subcomps,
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
                    doc,
                    clip,
                    time_sec,
                    w,
                    h,
                    opts,
                    on_caption_track,
                    burn_subtitles,
                    subcomp_depth,
                    visited_subcomps,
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
        doc: &TimelineDocument,
        clip: &Clip,
        timeline_t: f64,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
        on_caption_track: bool,
        burn_subtitles: bool,
        subcomp_depth: usize,
        visited_subcomps: &HashSet<PathBuf>,
    ) -> RgbaFrame {
        let local_t = (timeline_t - clip.start).max(0.0);
        let mut layer = self.render_clip_layer_ctx(
            clip,
            timeline_t,
            w,
            h,
            opts,
            on_caption_track,
            doc.height,
            burn_subtitles,
            subcomp_depth,
            visited_subcomps,
        );

        let has_enabled = clip.effects.iter().any(|fx| fx.enabled);
        if !has_enabled {
            return layer;
        }

        let pre_effect_layer = layer.clone();

        let needs_audio_pcm = clip
            .effects
            .iter()
            .any(|fx| fx.enabled && is_audio_reactive_effect(&fx.effect_type));
        let mut pcm_window_buf = [[0.0_f32; 2]; AUDIO_PCM_WINDOW_FRAMES];
        let audio_pcm_window: Option<&[[f32; 2]]> = if needs_audio_pcm {
            self.extract_timeline_audio_window(
                doc,
                timeline_t,
                opts.project_root.as_deref(),
                &mut pcm_window_buf,
            )
            .then_some(&pcm_window_buf[..])
        } else {
            None
        };

        let needs_temporal_sampler = clip
            .effects
            .iter()
            .any(|fx| fx.enabled && is_temporal_effect(&fx.effect_type));

        if needs_temporal_sampler {
            let dur = clip.duration.max(0.0);
            let sample_cache: Mutex<HashMap<i64, RgbaFrame>> = Mutex::new(HashMap::new());
            let base_key = (local_t.clamp(0.0, dur) * 1_000_000.0).round() as i64;
            sample_cache
                .lock()
                .insert(base_key, pre_effect_layer.clone());

            let sample_fn = |tau: f64| -> RgbaFrame {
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
                    doc.height,
                    burn_subtitles,
                    subcomp_depth,
                    visited_subcomps,
                );
                sample_cache.lock().insert(key, sampled.clone());
                sampled
            };

            let ctx = EffectChainContext {
                original_frame: Some(&pre_effect_layer),
                audio_pcm_window,
                sample_frame_at: Some(&sample_fn),
            };
            apply_effect_chain_with_context(
                &mut layer,
                &clip.effects,
                local_t,
                clip.duration,
                &ctx,
            );
        } else {
            let ctx = EffectChainContext {
                original_frame: Some(&pre_effect_layer),
                audio_pcm_window,
                sample_frame_at: None,
            };
            apply_effect_chain_with_context(
                &mut layer,
                &clip.effects,
                local_t,
                clip.duration,
                &ctx,
            );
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
        burn_subtitles: bool,
        subcomp_depth: usize,
        visited_subcomps: &HashSet<PathBuf>,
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
                            let comp_path = resolve_web_component_path(root, composition_src);
                            if comp_path.exists()
                                && let Ok(html) = std::fs::read_to_string(&comp_path)
                            {
                                let props = serde_json::to_string(variables)
                                    .unwrap_or_else(|_| "{}".into());
                                let cache_key = make_webkit_cache_key(&html, &props, w, h, comp_t);
                                if let Some(hit) = self.webkit_cache.lock().get(&cache_key) {
                                    return hit;
                                }
                                match webkit_render_html_component_rgba_with_base_dir(
                                    &html,
                                    &props,
                                    comp_t,
                                    w,
                                    h,
                                    comp_path.parent(),
                                ) {
                                    Ok(rgba) => {
                                        let frame = RgbaFrame {
                                            width: w,
                                            height: h,
                                            data: rgba,
                                        };
                                        self.webkit_cache.lock().insert(cache_key, frame.clone());
                                        return frame;
                                    }
                                    Err(err) => {
                                        let err_str = err.to_string();
                                        if err_str.contains(
                                            "webkit_offscreen_requires_active_main_runloop",
                                        ) {
                                            tracing::debug!(
                                                component = %composition_src,
                                                width = w,
                                                height = h,
                                                error = %err_str,
                                                "Track-2 WKWebView skipped on headless worker; using fallback"
                                            );
                                        } else {
                                            tracing::warn!(
                                                component = %composition_src,
                                                width = w,
                                                height = h,
                                                error = %err_str,
                                                "Track-2 WKWebView offscreen render failed; using fallback"
                                            );
                                        }
                                    }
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
                    ComponentBackend::Timeline => {
                        if let Some(ref root) = opts.project_root
                            && let Some(sub_path) = resolve_subtimeline_path(root, composition_src)
                        {
                            if subcomp_depth >= MAX_SUBTIMELINE_DEPTH {
                                return RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
                            }
                            let canonical = std::fs::canonicalize(&sub_path).unwrap_or(sub_path);
                            if visited_subcomps.contains(&canonical) {
                                return RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
                            }
                            if let Some(sub_doc) = self.load_subtimeline_doc(&canonical) {
                                let templated_sub = if variables.is_empty() {
                                    None
                                } else {
                                    Some(apply_parent_variables_to_subtimeline(&sub_doc, variables))
                                };
                                let effective_sub_doc =
                                    templated_sub.as_ref().unwrap_or(sub_doc.as_ref());
                                let source_t =
                                    compute_video_source_time(clip, *playback_start, local_t);
                                let max_t = if effective_sub_doc.duration.is_finite() {
                                    effective_sub_doc.duration.max(0.0)
                                } else {
                                    0.0
                                };
                                let sub_time = source_t.clamp(0.0, max_t);
                                let mut next_visited = visited_subcomps.clone();
                                next_visited.insert(canonical);
                                let sub_opts = CompositorOptions {
                                    width: w,
                                    height: h,
                                    show_safe_zones: false,
                                    project_root: opts.project_root.clone(),
                                };
                                return self.render_frame_inner(
                                    effective_sub_doc,
                                    sub_time,
                                    &sub_opts,
                                    burn_subtitles,
                                    true,
                                    subcomp_depth + 1,
                                    &next_visited,
                                );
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
                    ComponentBackend::Native => {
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

    fn load_subtimeline_doc(&self, canonical_path: &Path) -> Option<Arc<TimelineDocument>> {
        let (len, mtime_nanos) = file_len_and_mtime_nanos(canonical_path)?;
        let cache_key = SubtimelineCacheKey {
            canonical_path: canonical_path.to_path_buf(),
            len,
            mtime_nanos,
        };
        if let Some(hit) = self.subtimeline_cache.lock().get(&cache_key) {
            return Some(hit);
        }
        let html_text = std::fs::read_to_string(canonical_path).ok()?;
        let parsed = Arc::new(TimelineDocument::from_html(&html_text).ok()?);
        self.subtimeline_cache
            .lock()
            .insert(cache_key, Arc::clone(&parsed));
        Some(parsed)
    }

    fn compute_audio_sources_fingerprint(
        &self,
        doc: &TimelineDocument,
        project_root: Option<&Path>,
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        let visited = HashSet::new();
        self.hash_audio_sources_into(doc, project_root, 0, &visited, &mut hasher);
        hasher.finalize().into()
    }

    fn hash_audio_sources_into(
        &self,
        doc: &TimelineDocument,
        project_root: Option<&Path>,
        depth: usize,
        visited: &HashSet<PathBuf>,
        hasher: &mut Sha256,
    ) {
        for track in &doc.tracks {
            if track.muted {
                continue;
            }
            for clip in &track.clips {
                if clip.disabled || clip.duration <= 0.0 {
                    continue;
                }
                match &clip.kind {
                    ClipKind::Audio { src, .. }
                    | ClipKind::Video {
                        src, muted: false, ..
                    } => {
                        hasher.update(b"media:");
                        hasher.update(src.as_bytes());
                        hasher.update([0]);
                        if let Some(resolved) = resolve_media_path(src, project_root) {
                            hasher.update(resolved.to_string_lossy().as_bytes());
                            hasher.update([0]);
                            if let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(&resolved) {
                                hasher.update([1]);
                                hasher.update(len.to_le_bytes());
                                hasher.update(mtime_nanos.to_le_bytes());
                            } else {
                                hasher.update([0]);
                            }
                        } else {
                            hasher.update([0]);
                        }
                    }
                    ClipKind::Component {
                        composition_src,
                        backend: ComponentBackend::Timeline,
                        ..
                    } => {
                        hasher.update(b"sub:");
                        hasher.update(composition_src.as_bytes());
                        hasher.update([0]);
                        if depth >= MAX_SUBTIMELINE_DEPTH {
                            continue;
                        }
                        let Some(root) = project_root else {
                            continue;
                        };
                        let Some(sub_path) = resolve_subtimeline_path(root, composition_src) else {
                            continue;
                        };
                        let canonical = std::fs::canonicalize(&sub_path).unwrap_or(sub_path);
                        hasher.update(canonical.to_string_lossy().as_bytes());
                        hasher.update([0]);
                        if let Some((len, mtime_nanos)) = file_len_and_mtime_nanos(&canonical) {
                            hasher.update([1]);
                            hasher.update(len.to_le_bytes());
                            hasher.update(mtime_nanos.to_le_bytes());
                        } else {
                            hasher.update([0]);
                            continue;
                        }
                        if visited.contains(&canonical) {
                            continue;
                        }
                        if let Some(sub_doc) = self.load_subtimeline_doc(&canonical) {
                            let mut next_visited = visited.clone();
                            next_visited.insert(canonical);
                            self.hash_audio_sources_into(
                                &sub_doc,
                                project_root,
                                depth + 1,
                                &next_visited,
                                hasher,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn extract_timeline_audio_window(
        &self,
        doc: &TimelineDocument,
        time_sec: f64,
        project_root: Option<&Path>,
        out_buf: &mut [[f32; 2]; AUDIO_PCM_WINDOW_FRAMES],
    ) -> bool {
        let cache_key = AudioMixCacheKey {
            bundle_hash: doc.seal_bundle_hash(),
            track_count: doc.tracks.len(),
            project_root: project_root.map(Path::to_path_buf),
            media_fingerprint: self.compute_audio_sources_fingerprint(doc, project_root),
        };
        let cached = if let Some(hit) = self.audio_mix_cache.lock().get(&cache_key) {
            hit
        } else {
            let Ok(mix_res) = mix_timeline_audio(doc, project_root) else {
                return false;
            };
            let entry = if mix_res.active_clips_mixed == 0 {
                None
            } else {
                Some(Arc::new(mix_res.samples))
            };
            self.audio_mix_cache.lock().insert(cache_key, entry.clone());
            entry
        };

        let Some(mixed) = cached else {
            return false;
        };

        out_buf.fill([0.0, 0.0]);
        let t_clamped = if time_sec.is_finite() {
            time_sec.max(0.0)
        } else {
            0.0
        };
        let start_frame = (t_clamped * MIX_SAMPLE_RATE as f64) as usize;
        if start_frame < mixed.len() {
            let avail = (mixed.len() - start_frame).min(out_buf.len());
            out_buf[..avail].copy_from_slice(&mixed[start_frame..start_frame + avail]);
        }
        true
    }

    fn try_load_local_image(
        &self,
        src: &str,
        w: u32,
        h: u32,
        opts: &CompositorOptions,
    ) -> Option<RgbaFrame> {
        let resolved = resolve_media_path(src, opts.project_root.as_deref())?;
        let (len, mtime_nanos) = file_len_and_mtime_nanos(&resolved)?;
        let key = ImageCacheKey {
            path: resolved.clone(),
            width: w,
            height: h,
            len,
            mtime_nanos,
        };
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

/// Returns `true` when `effect_type` is an audio-reactive generator effect consuming real stereo
/// PCM via `EffectChainContext::audio_pcm_window`.
fn is_audio_reactive_effect(effect_type: &str) -> bool {
    let slug = effect_type
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(effect_type);
    matches!(slug, "audio-spectrum" | "audio-waveform")
}

fn resolve_web_component_path(root: &Path, composition_src: &str) -> PathBuf {
    let primary = root.join("source").join(composition_src);
    if primary.exists() {
        primary
    } else {
        root.join(composition_src)
    }
}

fn make_webkit_cache_key(
    html: &str,
    props: &str,
    width: u32,
    height: u32,
    comp_t: f64,
) -> WebKitCacheKey {
    WebKitCacheKey {
        html_sha256: Sha256::digest(html.as_bytes()).into(),
        props_sha256: Sha256::digest(props.as_bytes()).into(),
        width,
        height,
        time_ms: (comp_t * 1000.0).round() as i64,
    }
}

fn file_len_and_mtime_nanos(path: &Path) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((meta.len(), mtime_nanos))
}

/// Applies parent `ComponentBackend::Timeline` clip `variables` into a parsed sub-timeline:
/// replaces `"{{key}}"` placeholders inside child component string variables using scalar
/// string/number/bool values from `parent_vars`, and overrides matching keys (or injects
/// `"text"` / `"title"` / `"subtitle"` onto caption/title components when not already substituted
/// via `{{...}}`).
pub(crate) fn apply_parent_variables_to_subtimeline(
    sub_doc: &TimelineDocument,
    parent_vars: &BTreeMap<String, Value>,
) -> TimelineDocument {
    if parent_vars.is_empty() {
        return sub_doc.clone();
    }

    let scalar_replacements: Vec<(String, String, &str)> = parent_vars
        .iter()
        .filter_map(|(k, v)| {
            let rendered = match v {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                Value::Bool(b) => b.to_string(),
                _ => return None,
            };
            Some((format!("{{{{{k}}}}}"), rendered, k.as_str()))
        })
        .collect();

    let mut templated = sub_doc.clone();
    for track in &mut templated.tracks {
        let on_caption_track = is_caption_track(track);
        for clip in &mut track.clips {
            let is_cap_clip = is_caption_clip(clip, on_caption_track);
            if let ClipKind::Component {
                composition_src,
                backend,
                variables: child_vars,
                ..
            } = &mut clip.kind
            {
                let mut replaced_child_keys: HashSet<String> = HashSet::new();
                let mut replaced_parent_keys: HashSet<&str> = HashSet::new();

                if !scalar_replacements.is_empty() {
                    for (ck, cv) in child_vars.iter_mut() {
                        if let Value::String(s) = cv {
                            let mut updated = s.clone();
                            let mut changed = false;
                            for (needle, repl, pk) in &scalar_replacements {
                                if updated.contains(needle.as_str()) {
                                    updated = updated.replace(needle.as_str(), repl);
                                    changed = true;
                                    replaced_parent_keys.insert(*pk);
                                }
                            }
                            if changed {
                                *s = updated;
                                replaced_child_keys.insert(ck.clone());
                            }
                        }
                    }
                }

                let src_lower = composition_src.to_ascii_lowercase();
                let is_caption_or_title = is_cap_clip
                    || (*backend != ComponentBackend::Timeline
                        && (src_lower.contains("caption")
                            || src_lower.contains("subtitle")
                            || src_lower.contains("title")
                            || src_lower.contains("lower-third")
                            || src_lower.contains("lower_third")
                            || src_lower.contains("lowerthird")
                            || src_lower.contains("headline")
                            || src_lower.contains("chapter")
                            || src_lower.contains("card")
                            || child_vars.contains_key("text")
                            || child_vars.contains_key("title")
                            || child_vars.contains_key("subtitle")));

                for (k, v) in parent_vars {
                    if replaced_child_keys.contains(k.as_str()) {
                        continue;
                    }
                    if child_vars.contains_key(k)
                        || (is_caption_or_title
                            && matches!(k.as_str(), "text" | "title" | "subtitle")
                            && !replaced_parent_keys.contains(k.as_str()))
                    {
                        child_vars.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }
    templated
}

/// Resolves a `ComponentBackend::Timeline` `composition_src` under `project_root/source/`
/// (supporting `"components/..."`, `"compositions/..."`, `"source/..."`, and leading `"./"` or
/// `"@project/"`) while rejecting absolute or parent-traversing paths.
pub(crate) fn resolve_subtimeline_path(root: &Path, composition_src: &str) -> Option<PathBuf> {
    let mut trimmed = composition_src.trim().replace('\\', "/");
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest.to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("@project/") {
        trimmed = rest.to_string();
    }
    let rel_in_source = trimmed.strip_prefix("source/").unwrap_or(&trimmed);
    if rel_in_source.is_empty() {
        return None;
    }
    let rel_path = Path::new(rel_in_source);
    if rel_path.is_absolute()
        || rel_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return None;
    }

    let is_html_file = |p: &Path| -> bool {
        p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"))
    };

    let primary = root.join("source").join(rel_in_source);
    if is_html_file(&primary) {
        return Some(primary);
    }
    let secondary = root.join(&trimmed);
    if is_html_file(&secondary) {
        return Some(secondary);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_mixer::write_wav_pcm16_stereo;
    use std::f64::consts::PI;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use viva_timeline::{EffectInstance, Track};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_compositor_test_dir(tag: &str) -> PathBuf {
        let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-compositor-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_clip(id: &str, start: f64, duration: f64, kind: ClipKind) -> Clip {
        Clip {
            id: id.into(),
            label: None,
            start,
            duration,
            playback_rate: None,
            volume: None,
            fade_in: None,
            fade_out: None,
            disabled: false,
            link_group: None,
            anchor_start: None,
            anchor_end: None,
            speed_curve: None,
            volume_envelope: None,
            effects: vec![],
            style: None,
            kind,
        }
    }

    fn make_doc(id: &str, w: u32, h: u32, duration: f64, tracks: Vec<Track>) -> TimelineDocument {
        TimelineDocument {
            id: id.into(),
            composition_id: id.into(),
            title: id.into(),
            format_version: 2,
            fps: 30,
            width: w,
            height: h,
            duration,
            main_magnet_track_id: tracks.last().map(|t| t.id.clone()),
            transitions: vec![],
            markers: vec![],
            tracks,
        }
    }

    fn make_track(id: &str, clips: Vec<Clip>) -> Track {
        Track {
            id: id.into(),
            name: id.into(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips,
        }
    }

    #[test]
    fn test_recursive_subtimeline_compositing_depth_and_cycle_guard() {
        let root = unique_compositor_test_dir("subcomp");
        let w = 160u32;
        let h = 90u32;
        let comp_dir = root.join("source/compositions");
        let badge_dir = root.join("source/components/badge");
        let media_dir = root.join("media");
        fs::create_dir_all(&comp_dir).unwrap();
        fs::create_dir_all(&badge_dir).unwrap();
        fs::create_dir_all(&media_dir).unwrap();

        // Background blue solid
        let bg_png = media_dir.join("bg_blue.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [20, 40, 210, 255]), &bg_png).unwrap();

        // Lower-third overlay PNG: top transparent [0,0,0,0], bottom band solid crimson [230,40,40,255]
        let lt_png = media_dir.join("lower_third_bar.png");
        let mut lt_frame = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 60..85 {
            for x in 15..145 {
                lt_frame.set_pixel(x, y, [230, 40, 40, 255]);
            }
        }
        save_frame_png(&lt_frame, &lt_png).unwrap();

        // Write sub-composition `source/compositions/lower-third.html`
        let lt_doc = make_doc(
            "lower-third",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "lt-bar",
                    0.0,
                    2.0,
                    ClipKind::Image {
                        src: "@project/media/lower_third_bar.png".into(),
                    },
                )],
            )],
        );
        fs::write(comp_dir.join("lower-third.html"), lt_doc.to_html()).unwrap();

        // Main timeline: v1 (top) = ComponentBackend::Timeline lower-third, v2 (bottom) = blue solid
        let main_doc = make_doc(
            "main",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "sub-lt",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/lower-third.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "bg",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/bg_blue.png".into(),
                        },
                    )],
                ),
            ],
        );

        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(root.clone()),
        };
        let frame = comp.render_frame(&main_doc, 0.5, &opts);

        // Top half must preserve underlying blue background (proving transparent_bg = true!)
        assert_eq!(
            frame.get_pixel(80, 20),
            [20, 40, 210, 255],
            "Transparent upper region of sub-timeline must show underlying background track"
        );
        // Bottom band must render the sub-timeline's crimson bar
        assert_eq!(
            frame.get_pixel(80, 72),
            [230, 40, 40, 255],
            "Bottom band must composite recursive sub-timeline content"
        );

        // Test `playback_start` + `source/compositions/...` + `components/...` resolution
        let red_png = media_dir.join("red.png");
        let green_png = media_dir.join("green.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [220, 30, 30, 255]), &red_png).unwrap();
        save_frame_png(&RgbaFrame::new_solid(w, h, [30, 220, 60, 255]), &green_png).unwrap();
        let two_phase_doc = make_doc(
            "two-phase",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![
                    make_clip(
                        "p1",
                        0.0,
                        1.0,
                        ClipKind::Image {
                            src: "@project/media/red.png".into(),
                        },
                    ),
                    make_clip(
                        "p2",
                        1.0,
                        1.0,
                        ClipKind::Image {
                            src: "@project/media/green.png".into(),
                        },
                    ),
                ],
            )],
        );
        fs::write(comp_dir.join("two-phase.html"), two_phase_doc.to_html()).unwrap();
        fs::write(badge_dir.join("index.html"), two_phase_doc.to_html()).unwrap();

        let offset_doc = make_doc(
            "offset-test",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "tp",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "source/compositions/two-phase.html".into(),
                        backend: ComponentBackend::Timeline,
                        playback_start: 1.0,
                        variables: BTreeMap::new(),
                    },
                )],
            )],
        );
        let offset_frame = comp.render_frame(&offset_doc, 0.2, &opts);
        assert_eq!(
            offset_frame.get_pixel(80, 45),
            [30, 220, 60, 255],
            "playback_start=1.0 at t=0.2 must evaluate sub-timeline at t=1.2 (green phase)"
        );

        let badge_doc = make_doc(
            "badge-test",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "bd",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "components/badge/index.html".into(),
                        backend: ComponentBackend::Timeline,
                        playback_start: 0.0,
                        variables: BTreeMap::new(),
                    },
                )],
            )],
        );
        let badge_frame = comp.render_frame(&badge_doc, 0.3, &opts);
        assert_eq!(
            badge_frame.get_pixel(80, 45),
            [220, 30, 30, 255],
            "components/badge/index.html Timeline sub-comp must resolve and render"
        );

        // Fallback when project_root is None -> renders native vector card without panicking
        let no_root_opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: None,
        };
        let fallback_doc = make_doc(
            "fallback",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "fb",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "compositions/lower-third.html".into(),
                        backend: ComponentBackend::Timeline,
                        playback_start: 0.0,
                        variables: BTreeMap::from([(
                            "title".into(),
                            serde_json::json!("FALLBACK CARD"),
                        )]),
                    },
                )],
            )],
        );
        let fb_frame = comp.render_frame_ext(&fallback_doc, 0.5, &no_root_opts, true, true);
        let fb_opaque = fb_frame
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 20)
            .count();
        assert!(
            fb_opaque > 100,
            "Fallback vector card must render when project_root is None (got {fb_opaque} opaque px)"
        );

        // Cyclic sub-composition guard: cycle_a.html -> cycle_b.html -> cycle_a.html
        let yellow_top_png = media_dir.join("yellow_top.png");
        let mut yt = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 4..20 {
            for x in 10..150 {
                yt.set_pixel(x, y, [240, 220, 20, 255]);
            }
        }
        save_frame_png(&yt, &yellow_top_png).unwrap();

        let cyan_bot_png = media_dir.join("cyan_bot.png");
        let mut cb = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 70..86 {
            for x in 10..150 {
                cb.set_pixel(x, y, [20, 210, 230, 255]);
            }
        }
        save_frame_png(&cb, &cyan_bot_png).unwrap();

        let cycle_a = make_doc(
            "cycle-a",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "call-b",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/cycle_b.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "y-top",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/yellow_top.png".into(),
                        },
                    )],
                ),
            ],
        );
        let cycle_b = make_doc(
            "cycle-b",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "call-a",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/cycle_a.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "c-bot",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/cyan_bot.png".into(),
                        },
                    )],
                ),
            ],
        );
        fs::write(comp_dir.join("cycle_a.html"), cycle_a.to_html()).unwrap();
        fs::write(comp_dir.join("cycle_b.html"), cycle_b.to_html()).unwrap();

        let cycle_root = make_doc(
            "cycle-root",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "enter-a",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/cycle_a.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "bg",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/bg_blue.png".into(),
                        },
                    )],
                ),
            ],
        );
        let cyc_frame = comp.render_frame(&cycle_root, 0.5, &opts);
        assert_eq!(cyc_frame.get_pixel(80, 12), [240, 220, 20, 255]);
        assert_eq!(cyc_frame.get_pixel(80, 78), [20, 210, 230, 255]);
        assert_eq!(cyc_frame.get_pixel(80, 45), [20, 40, 210, 255]);

        // Depth cap guard: chain d1 -> d2 -> d3 -> d4 (depth 4 renders) -> d5 (depth 5 capped!)
        let mag_png = media_dir.join("magenta_d4.png");
        let mut mag = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 20..40 {
            for x in 20..140 {
                mag.set_pixel(x, y, [220, 30, 220, 255]);
            }
        }
        save_frame_png(&mag, &mag_png).unwrap();

        let white_png = media_dir.join("white_d5.png");
        let mut wh = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
        for y in 50..70 {
            for x in 20..140 {
                wh.set_pixel(x, y, [250, 250, 250, 255]);
            }
        }
        save_frame_png(&wh, &white_png).unwrap();

        let d5_doc = make_doc(
            "d5",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "w5",
                    0.0,
                    2.0,
                    ClipKind::Image {
                        src: "@project/media/white_d5.png".into(),
                    },
                )],
            )],
        );
        fs::write(comp_dir.join("d5.html"), d5_doc.to_html()).unwrap();

        let d4_doc = make_doc(
            "d4",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "call-d5",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/d5.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "m4",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/magenta_d4.png".into(),
                        },
                    )],
                ),
            ],
        );
        fs::write(comp_dir.join("d4.html"), d4_doc.to_html()).unwrap();

        for (lvl, next) in [(3, "d4.html"), (2, "d3.html"), (1, "d2.html")] {
            let doc_lvl = make_doc(
                &format!("d{lvl}"),
                w,
                h,
                2.0,
                vec![make_track(
                    "v1",
                    vec![make_clip(
                        &format!("call-next-{lvl}"),
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: format!("compositions/{next}"),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                )],
            );
            fs::write(comp_dir.join(format!("d{lvl}.html")), doc_lvl.to_html()).unwrap();
        }

        let depth_root = make_doc(
            "depth-root",
            w,
            h,
            2.0,
            vec![
                make_track(
                    "v1",
                    vec![make_clip(
                        "enter-d1",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/d1.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    )],
                ),
                make_track(
                    "v2",
                    vec![make_clip(
                        "bg",
                        0.0,
                        2.0,
                        ClipKind::Image {
                            src: "@project/media/bg_blue.png".into(),
                        },
                    )],
                ),
            ],
        );
        let depth_frame = comp.render_frame(&depth_root, 0.5, &opts);
        assert_eq!(
            depth_frame.get_pixel(80, 30),
            [220, 30, 220, 255],
            "Depth 4 sub-composition must still render"
        );
        assert_eq!(
            depth_frame.get_pixel(80, 60),
            [20, 40, 210, 255],
            "Depth 5 sub-composition must be capped at MAX_SUBTIMELINE_DEPTH=4"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_effect_chain_context_prefix_echo_cc_composite_and_audio_spectrum() {
        let root = unique_compositor_test_dir("fx-ctx");
        let w = 160u32;
        let h = 90u32;
        let comp_dir = root.join("source/compositions");
        let media_dir = root.join("media");
        fs::create_dir_all(&comp_dir).unwrap();
        fs::create_dir_all(&media_dir).unwrap();

        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(root.clone()),
        };

        // ---------------------------------------------------------------------
        // (a) [tint, echo]: upstream color grade MUST apply to historical echo trails
        // ---------------------------------------------------------------------
        let left_box_png = media_dir.join("left_white.png");
        let mut left_frame = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
        for y in 25..65 {
            for x in 16..56 {
                left_frame.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        save_frame_png(&left_frame, &left_box_png).unwrap();

        let right_box_png = media_dir.join("right_white.png");
        let mut right_frame = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
        for y in 25..65 {
            for x in 104..144 {
                right_frame.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        save_frame_png(&right_frame, &right_box_png).unwrap();

        let moving_doc = make_doc(
            "moving-box",
            w,
            h,
            1.0,
            vec![make_track(
                "v1",
                vec![
                    make_clip(
                        "box-left",
                        0.0,
                        0.5,
                        ClipKind::Image {
                            src: "@project/media/left_white.png".into(),
                        },
                    ),
                    make_clip(
                        "box-right",
                        0.5,
                        0.5,
                        ClipKind::Image {
                            src: "@project/media/right_white.png".into(),
                        },
                    ),
                ],
            )],
        );
        fs::write(comp_dir.join("moving_box.html"), moving_doc.to_html()).unwrap();

        let mut echo_clip = make_clip(
            "moving-echo",
            0.0,
            1.0,
            ClipKind::Component {
                composition_src: "compositions/moving_box.html".into(),
                backend: ComponentBackend::Timeline,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        );
        echo_clip.effects = vec![
            EffectInstance {
                id: "fx-tint".into(),
                effect_type: "builtin.tint@1".into(),
                enabled: true,
                params: BTreeMap::from([
                    ("map_white".into(), serde_json::json!("#FF0000")),
                    ("map_black".into(), serde_json::json!("#000000")),
                    ("amount".into(), serde_json::json!(1.0)),
                ]),
            },
            EffectInstance {
                id: "fx-echo".into(),
                effect_type: "builtin.echo@1".into(),
                enabled: true,
                params: BTreeMap::from([
                    ("echo_time".into(), serde_json::json!(0.25)),
                    ("samples".into(), serde_json::json!(3)),
                    ("decay".into(), serde_json::json!(0.85)),
                    ("operator".into(), serde_json::json!("screen")),
                ]),
            },
        ];
        let echo_doc = make_doc(
            "echo-prefix",
            w,
            h,
            1.0,
            vec![make_track("v1", vec![echo_clip])],
        );
        let echo_frame = comp.render_frame(&echo_doc, 0.6, &opts);
        let right_px = echo_frame.get_pixel(124, 45);
        let trail_px = echo_frame.get_pixel(36, 45);
        assert!(
            right_px[0] > 180 && right_px[1] < 25 && right_px[2] < 25,
            "Current-frame box must be red-tinted, got {right_px:?}"
        );
        assert!(
            trail_px[0] > 140 && trail_px[1] < 25 && trail_px[2] < 25,
            "Historical echo trail at (36,45) MUST inherit upstream red tint (not ungraded white!), got {trail_px:?}"
        );

        // ---------------------------------------------------------------------
        // (b) cc-composite blends processed tint/blur with pre-chain original pixels
        // ---------------------------------------------------------------------
        let green_png = media_dir.join("solid_green.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [20, 220, 40, 255]), &green_png).unwrap();

        let fx_red_tint = EffectInstance {
            id: "tint-red".into(),
            effect_type: "builtin.tint@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("map_white".into(), serde_json::json!("#FF0000")),
                ("map_black".into(), serde_json::json!("#000000")),
                ("amount".into(), serde_json::json!(1.0)),
            ]),
        };
        let fx_cc = EffectInstance {
            id: "cc-comp".into(),
            effect_type: "builtin.cc-composite@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("mode".into(), serde_json::json!("normal")),
                ("opacity".into(), serde_json::json!(0.5)),
                ("rgb_only".into(), serde_json::json!(true)),
            ]),
        };

        let mut tint_only_clip = make_clip(
            "g1",
            0.0,
            1.0,
            ClipKind::Image {
                src: "@project/media/solid_green.png".into(),
            },
        );
        tint_only_clip.effects = vec![fx_red_tint.clone()];
        let tint_only_frame = comp.render_frame(
            &make_doc(
                "tint-only",
                w,
                h,
                1.0,
                vec![make_track("v1", vec![tint_only_clip])],
            ),
            0.2,
            &opts,
        );
        let px_tinted = tint_only_frame.get_pixel(80, 45);
        assert!(
            px_tinted[0] > 100 && px_tinted[1] < 15,
            "Pure red tint on green must strip green channel, got {px_tinted:?}"
        );

        let mut cc_clip = make_clip(
            "g2",
            0.0,
            1.0,
            ClipKind::Image {
                src: "@project/media/solid_green.png".into(),
            },
        );
        cc_clip.effects = vec![fx_red_tint, fx_cc];
        let cc_frame = comp.render_frame(
            &make_doc("tint-cc", w, h, 1.0, vec![make_track("v1", vec![cc_clip])]),
            0.2,
            &opts,
        );
        let px_cc = cc_frame.get_pixel(80, 45);
        assert!(
            px_cc[0] > 55 && px_cc[1] > 95,
            "cc-composite(normal, 0.5) must blend processed red with original pre-chain green, got {px_cc:?}"
        );

        // Also test gaussian-blur + cc-composite(difference) on a sharp split image
        let split_png = media_dir.join("split_bw.png");
        let mut split_img = RgbaFrame::new_solid(w, h, [0, 0, 0, 255]);
        for y in 0..h {
            for x in (w / 2)..w {
                split_img.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        save_frame_png(&split_img, &split_png).unwrap();
        let mut blur_cc_clip = make_clip(
            "blur-cc",
            0.0,
            1.0,
            ClipKind::Image {
                src: "@project/media/split_bw.png".into(),
            },
        );
        blur_cc_clip.effects = vec![
            EffectInstance {
                id: "blur".into(),
                effect_type: "builtin.gaussian-blur@1".into(),
                enabled: true,
                params: BTreeMap::from([("radius".into(), serde_json::json!(6.0))]),
            },
            EffectInstance {
                id: "cc-diff".into(),
                effect_type: "builtin.cc-composite@1".into(),
                enabled: true,
                params: BTreeMap::from([
                    ("mode".into(), serde_json::json!("difference")),
                    ("opacity".into(), serde_json::json!(1.0)),
                ]),
            },
        ];
        let blur_cc_frame = comp.render_frame(
            &make_doc(
                "blur-cc-doc",
                w,
                h,
                1.0,
                vec![make_track("v1", vec![blur_cc_clip])],
            ),
            0.2,
            &opts,
        );
        let edge_diff = blur_cc_frame.get_pixel(w / 2 - 2, h / 2)[0];
        let flat_diff = blur_cc_frame.get_pixel(6, h / 2)[0];
        assert!(
            edge_diff > 15 && flat_diff < 5,
            "gaussian-blur + cc-composite(difference) must highlight blurred boundary (edge={edge_diff}, flat={flat_diff})"
        );

        // ---------------------------------------------------------------------
        // (c) audio-spectrum & audio-waveform with real 440 Hz WAV vs silent track
        // ---------------------------------------------------------------------
        let black_png = media_dir.join("solid_black.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [0, 0, 0, 255]), &black_png).unwrap();

        let sr = MIX_SAMPLE_RATE as usize;
        let samples_440: Vec<[f32; 2]> = (0..sr)
            .map(|i| {
                let s = (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32 * 0.8;
                [s, s]
            })
            .collect();
        let samples_silent = vec![[0.0_f32; 2]; sr];
        let wav_440 = media_dir.join("tone_440.wav");
        let wav_silent = media_dir.join("silent.wav");
        write_wav_pcm16_stereo(&wav_440, &samples_440, MIX_SAMPLE_RATE).unwrap();
        write_wav_pcm16_stereo(&wav_silent, &samples_silent, MIX_SAMPLE_RATE).unwrap();

        let make_audio_fx_doc = |id: &str, fx_type: &str, wav_src: Option<&str>| {
            let mut v_clip = make_clip(
                "black-canvas",
                0.0,
                1.0,
                ClipKind::Image {
                    src: "@project/media/solid_black.png".into(),
                },
            );
            v_clip.effects = vec![EffectInstance {
                id: "aud-fx".into(),
                effect_type: fx_type.into(),
                enabled: true,
                params: BTreeMap::from([
                    ("primary_color".into(), serde_json::json!("#38BDF8")),
                    ("secondary_color".into(), serde_json::json!("#A855F7")),
                    ("intensity".into(), serde_json::json!(1.0)),
                ]),
            }];
            let mut tracks = vec![make_track("v1", vec![v_clip])];
            if let Some(src) = wav_src {
                tracks.push(make_track(
                    "a1",
                    vec![make_clip(
                        "aud-clip",
                        0.0,
                        1.0,
                        ClipKind::Audio {
                            src: src.into(),
                            media_start: 0.0,
                        },
                    )],
                ));
            }
            make_doc(id, w, h, 1.0, tracks)
        };

        let spec_440 = comp.render_frame(
            &make_audio_fx_doc(
                "spec-440",
                "builtin.audio-spectrum@1",
                Some("@project/media/tone_440.wav"),
            ),
            0.5,
            &opts,
        );
        let spec_silent = comp.render_frame(
            &make_audio_fx_doc(
                "spec-sil",
                "builtin.audio-spectrum@1",
                Some("@project/media/silent.wav"),
            ),
            0.5,
            &opts,
        );
        let spec_no_audio = comp.render_frame(
            &make_audio_fx_doc("spec-none", "builtin.audio-spectrum@1", None),
            0.5,
            &opts,
        );

        let count_lit = |f: &RgbaFrame| -> usize {
            f.data
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 20 || px[1] > 20 || px[2] > 20)
                .count()
        };
        let lit_440 = count_lit(&spec_440);
        let lit_silent = count_lit(&spec_silent);
        let lit_no_audio = count_lit(&spec_no_audio);
        assert!(
            lit_440 > 50,
            "audio-spectrum with 440 Hz WAV must render visible FFT bars (lit={lit_440})"
        );
        assert_eq!(
            lit_silent, 0,
            "audio-spectrum with silent WAV must render flat zero bars (lit={lit_silent})"
        );
        assert!(
            lit_no_audio > 50,
            "audio-spectrum with no audio track must fall back to deterministic preview animation bars (lit={lit_no_audio})"
        );
        assert_ne!(spec_440.data, spec_silent.data);

        // Verify FFT spectrum is truly non-flat across frequency bands (peak >> quiet high band)
        let mut band_lit = [0usize; 24];
        for y in 0..h {
            for x in 0..w {
                let px = spec_440.get_pixel(x, y);
                if px[0] > 20 || px[1] > 20 || px[2] > 20 {
                    let b = ((x as usize) * 24 / w as usize).min(23);
                    band_lit[b] += 1;
                }
            }
        }
        let max_band = *band_lit.iter().max().unwrap();
        let min_band = *band_lit.iter().min().unwrap();
        assert!(
            max_band > min_band + 15,
            "440 Hz FFT spectrum must be non-flat across bands (max={max_band}, min={min_band}, bands={band_lit:?})"
        );

        // Verify audio-waveform also responds to real 440 Hz PCM vs silence
        let wave_440 = comp.render_frame(
            &make_audio_fx_doc(
                "wave-440",
                "builtin.audio-waveform@1",
                Some("@project/media/tone_440.wav"),
            ),
            0.5,
            &opts,
        );
        let wave_silent = comp.render_frame(
            &make_audio_fx_doc(
                "wave-sil",
                "builtin.audio-waveform@1",
                Some("@project/media/silent.wav"),
            ),
            0.5,
            &opts,
        );
        let off_center_energy = |f: &RgbaFrame| -> u64 {
            let mut sum = 0u64;
            let mid = h as i32 / 2;
            for y in 0..h {
                if (y as i32 - mid).abs() > 10 {
                    for x in 0..w {
                        let px = f.get_pixel(x, y);
                        sum += u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
                    }
                }
            }
            sum
        };
        assert!(
            off_center_energy(&wave_440) > off_center_energy(&wave_silent) * 2 + 5_000,
            "audio-waveform with 440 Hz WAV must deflect off centerline vs silent track"
        );

        // Verify newly added temporal effects are wired through is_temporal_effect
        for fx_id in [
            "builtin.shadow-highlight-temporal@1",
            "builtin.auto-levels-temporal@1",
            "builtin.auto-contrast-temporal@1",
            "builtin.auto-color-temporal@1",
        ] {
            assert!(
                is_temporal_effect(fx_id),
                "{fx_id} must trigger temporal sampler wiring"
            );
        }
        let mut sh_clip = make_clip(
            "sh-temp",
            0.0,
            1.0,
            ClipKind::Component {
                composition_src: "compositions/moving_box.html".into(),
                backend: ComponentBackend::Timeline,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        );
        sh_clip.effects = vec![EffectInstance {
            id: "sh".into(),
            effect_type: "builtin.shadow-highlight-temporal@1".into(),
            enabled: true,
            params: BTreeMap::new(),
        }];
        let sh_frame = comp.render_frame(
            &make_doc("sh-doc", w, h, 1.0, vec![make_track("v1", vec![sh_clip])]),
            0.6,
            &opts,
        );
        assert_eq!(sh_frame.data.len(), (w * h * 4) as usize);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_audio_spectrum_procedural_fallback_and_mtime_cache_invalidation() {
        let root = unique_compositor_test_dir("mtime-and-spectrum");
        let w = 160u32;
        let h = 90u32;
        let media_dir = root.join("media");
        fs::create_dir_all(&media_dir).unwrap();

        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(root.clone()),
        };

        // 1. Replacing an on-disk PNG invalidates `image_cache` immediately without clear_caches()
        let img_path = media_dir.join("dynamic_card.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [220, 30, 40, 255]), &img_path).unwrap();

        let img_doc = make_doc(
            "img-cache-test",
            w,
            h,
            1.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "card",
                    0.0,
                    1.0,
                    ClipKind::Image {
                        src: "@project/media/dynamic_card.png".into(),
                    },
                )],
            )],
        );
        let first_frame = comp.render_frame(&img_doc, 0.2, &opts);
        assert_eq!(
            first_frame.get_pixel(80, 45),
            [220, 30, 40, 255],
            "initial PNG load must render crimson"
        );

        std::thread::sleep(std::time::Duration::from_millis(15));
        save_frame_png(&RgbaFrame::new_solid(w, h, [25, 210, 75, 255]), &img_path).unwrap();

        let updated_frame = comp.render_frame(&img_doc, 0.2, &opts);
        assert_eq!(
            updated_frame.get_pixel(80, 45),
            [25, 210, 75, 255],
            "replacing on-disk PNG must invalidate image_cache via mtime/size and render green"
        );

        // 2. `builtin.audio-spectrum@1` on a procedural timeline with no on-disk audio files
        //    renders non-blank preview spectrum bars (audio_pcm_window stays None)
        let black_png = media_dir.join("solid_black.png");
        save_frame_png(&RgbaFrame::new_solid(w, h, [0, 0, 0, 255]), &black_png).unwrap();

        let mut proc_clip = make_clip(
            "proc-spec",
            0.0,
            1.0,
            ClipKind::Image {
                src: "@project/media/solid_black.png".into(),
            },
        );
        proc_clip.effects = vec![EffectInstance {
            id: "spec-fx".into(),
            effect_type: "builtin.audio-spectrum@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("primary_color".into(), serde_json::json!("#38BDF8")),
                ("secondary_color".into(), serde_json::json!("#A855F7")),
                ("intensity".into(), serde_json::json!(1.0)),
            ]),
        }];
        let proc_doc = make_doc(
            "proc-spec-doc",
            w,
            h,
            1.0,
            vec![make_track("v1", vec![proc_clip.clone()])],
        );
        let proc_frame = comp.render_frame(&proc_doc, 0.5, &opts);
        let count_lit = |f: &RgbaFrame| -> usize {
            f.data
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 20 || px[1] > 20 || px[2] > 20)
                .count()
        };
        let proc_lit = count_lit(&proc_frame);
        assert!(
            proc_lit > 100,
            "procedural timeline with no audio files must render non-blank audio-spectrum preview bars (lit={proc_lit})"
        );

        // 3. Replacing an on-disk WAV invalidates `audio_mix_cache` via mtime/size fingerprint
        let sr = MIX_SAMPLE_RATE as usize;
        let dyn_wav = media_dir.join("dynamic_audio.wav");
        let silent_pcm = vec![[0.0_f32; 2]; sr];
        write_wav_pcm16_stereo(&dyn_wav, &silent_pcm, MIX_SAMPLE_RATE).unwrap();

        let wav_doc = make_doc(
            "wav-cache-test",
            w,
            h,
            1.0,
            vec![
                make_track("v1", vec![proc_clip]),
                make_track(
                    "a1",
                    vec![make_clip(
                        "dyn-a",
                        0.0,
                        1.0,
                        ClipKind::Audio {
                            src: "@project/media/dynamic_audio.wav".into(),
                            media_start: 0.0,
                        },
                    )],
                ),
            ],
        );
        let silent_frame = comp.render_frame(&wav_doc, 0.5, &opts);
        assert_eq!(
            count_lit(&silent_frame),
            0,
            "real silent WAV must still render true 0-bar silence"
        );

        std::thread::sleep(std::time::Duration::from_millis(15));
        let tone_pcm: Vec<[f32; 2]> = (0..sr)
            .map(|i| {
                let s = (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32 * 0.8;
                [s, s]
            })
            .collect();
        write_wav_pcm16_stereo(&dyn_wav, &tone_pcm, MIX_SAMPLE_RATE).unwrap();

        let tone_frame = comp.render_frame(&wav_doc, 0.5, &opts);
        let tone_lit = count_lit(&tone_frame);
        assert!(
            tone_lit > 50,
            "replacing on-disk silent WAV with 440 Hz tone must invalidate audio_mix_cache (lit={tone_lit})"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_subtimeline_parent_variables_templating_renders_distinct_frames() {
        let root = unique_compositor_test_dir("subcomp-vars");
        let w = 320u32;
        let h = 180u32;
        let comp_dir = root.join("source/compositions");
        fs::create_dir_all(&comp_dir).unwrap();

        // Unit check on apply_parent_variables_to_subtimeline directly
        let sub_doc = make_doc(
            "templated-card",
            w,
            h,
            2.0,
            vec![make_track(
                "captions",
                vec![make_clip(
                    "cap-1",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "components/viva-caption/index.html".into(),
                        backend: ComponentBackend::Native,
                        playback_start: 0.0,
                        variables: BTreeMap::from([
                            (
                                "text".into(),
                                serde_json::json!("Host: {{speaker}} #{{num}}"),
                            ),
                            ("color".into(), serde_json::json!("#FFFFFF")),
                        ]),
                    },
                )],
            )],
        );
        let applied = apply_parent_variables_to_subtimeline(
            &sub_doc,
            &BTreeMap::from([
                ("speaker".into(), serde_json::json!("ALICE")),
                ("num".into(), serde_json::json!(7)),
                ("color".into(), serde_json::json!("#FFFF00")),
            ]),
        );
        if let ClipKind::Component { ref variables, .. } = applied.tracks[0].clips[0].kind {
            assert_eq!(
                variables.get("text").and_then(Value::as_str),
                Some("Host: ALICE #7")
            );
            assert_eq!(
                variables.get("color").and_then(Value::as_str),
                Some("#FFFF00")
            );
        } else {
            panic!("expected component clip");
        }

        // Write sub-timeline once on disk and render with two different parent variable bindings
        fs::write(comp_dir.join("templated_card.html"), sub_doc.to_html()).unwrap();
        let make_parent = |speaker: &str, num: u32| {
            make_doc(
                "parent-vars",
                w,
                h,
                2.0,
                vec![make_track(
                    "v1",
                    vec![make_clip(
                        "call-card",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/templated_card.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::from([
                                ("speaker".into(), serde_json::json!(speaker)),
                                ("num".into(), serde_json::json!(num)),
                            ]),
                        },
                    )],
                )],
            )
        };

        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(root.clone()),
        };
        let frame_a = comp.render_frame(&make_parent("ALICE", 7), 0.8, &opts);
        let frame_b = comp.render_frame(&make_parent("WWWWW_LONG_TITLE", 99), 0.8, &opts);
        assert_ne!(
            frame_a.data, frame_b.data,
            "parent variables templated into ComponentBackend::Timeline must change rendered visual output"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_prewarm_web_components_for_frame() {
        let root = unique_compositor_test_dir("prewarm-web");
        let w = 160u32;
        let h = 90u32;
        let comp = RouteCCompositor::new();
        let opts = CompositorOptions {
            width: w,
            height: h,
            show_safe_zones: false,
            project_root: Some(root.clone()),
        };

        // 1. Video + Native caption timeline: fast no-op leaving webkit_cache untouched.
        let mut hidden_web_track = make_track(
            "hidden-web",
            vec![make_clip(
                "hidden-web-clip",
                0.0,
                2.0,
                ClipKind::Component {
                    composition_src: "components/hero/index.html".into(),
                    backend: ComponentBackend::Web,
                    playback_start: 0.0,
                    variables: BTreeMap::new(),
                },
            )],
        );
        hidden_web_track.hidden = true;

        let native_doc = make_doc(
            "native-fast-noop",
            w,
            h,
            4.0,
            vec![
                hidden_web_track,
                make_track(
                    "captions",
                    vec![make_clip(
                        "cap-native",
                        0.0,
                        4.0,
                        ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("Native caption"),
                            )]),
                        },
                    )],
                ),
                make_track(
                    "v1",
                    vec![make_clip(
                        "vid-1",
                        0.0,
                        4.0,
                        ClipKind::Video {
                            src: "@project/media/missing.mp4".into(),
                            media_start: 0.0,
                            muted: false,
                        },
                    )],
                ),
            ],
        );

        let start = std::time::Instant::now();
        for _ in 0..100 {
            comp.prewarm_web_components_for_frame(&native_doc, 1.0, &opts);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "100 no-op prewarm scans on a video/native timeline should be fast (took {elapsed:?})"
        );
        assert!(
            comp.webkit_cache.lock().entries.is_empty(),
            "video/native timeline prewarm must not populate webkit_cache"
        );

        // 2. Missing HTML file & None project_root must degrade cleanly without panicking.
        let missing_web_doc = make_doc(
            "missing-web",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "web-missing",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "components/does-not-exist/index.html".into(),
                        backend: ComponentBackend::Web,
                        playback_start: 0.0,
                        variables: BTreeMap::new(),
                    },
                )],
            )],
        );
        comp.prewarm_web_components_for_frame(
            &missing_web_doc,
            0.5,
            &CompositorOptions {
                width: w,
                height: h,
                show_safe_zones: false,
                project_root: None,
            },
        );
        comp.prewarm_web_components_for_frame(&missing_web_doc, 0.5, &opts);
        assert!(comp.webkit_cache.lock().entries.is_empty());

        // 3. Existing HTML files across transitions, Hyperframes/Remotion backends, recursive
        //    subtimelines, and cyclic subtimelines execute cleanly without panicking in headless
        //    mode, and cache keys match `render_frame` exactly.
        let web_dir = root.join("source/components/card");
        let sub_dir = root.join("source/compositions");
        fs::create_dir_all(&web_dir).unwrap();
        fs::create_dir_all(&sub_dir).unwrap();
        let html = "<!doctype html><html><body><div>Hello</div></body></html>";
        fs::write(web_dir.join("index.html"), html).unwrap();

        let sub_doc = make_doc(
            "sub-with-web",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![
                    make_clip(
                        "sub-web-1",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "components/card/index.html".into(),
                            backend: ComponentBackend::Hyperframes,
                            playback_start: 0.25,
                            variables: BTreeMap::from([(
                                "title".into(),
                                serde_json::json!("{{headline}}"),
                            )]),
                        },
                    ),
                    // Self-referential subtimeline clip to exercise visited_subcomps cycle guard.
                    make_clip(
                        "sub-cycle",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/sub_with_web.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::new(),
                        },
                    ),
                ],
            )],
        );
        fs::write(sub_dir.join("sub_with_web.html"), sub_doc.to_html()).unwrap();

        let mut web_doc = make_doc(
            "web-and-transition",
            w,
            h,
            4.0,
            vec![
                make_track(
                    "v2",
                    vec![make_clip(
                        "sub-call",
                        0.0,
                        2.0,
                        ClipKind::Component {
                            composition_src: "compositions/sub_with_web.html".into(),
                            backend: ComponentBackend::Timeline,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "headline".into(),
                                serde_json::json!("Prewarmed"),
                            )]),
                        },
                    )],
                ),
                make_track(
                    "v1",
                    vec![
                        make_clip(
                            "web-from",
                            0.0,
                            2.0,
                            ClipKind::Component {
                                composition_src: "components/card/index.html".into(),
                                backend: ComponentBackend::Web,
                                playback_start: 0.0,
                                variables: BTreeMap::from([(
                                    "label".into(),
                                    serde_json::json!("A"),
                                )]),
                            },
                        ),
                        make_clip(
                            "web-to",
                            1.5,
                            2.5,
                            ClipKind::Component {
                                composition_src: "components/card/index.html".into(),
                                backend: ComponentBackend::Remotion,
                                playback_start: 0.0,
                                variables: BTreeMap::from([(
                                    "label".into(),
                                    serde_json::json!("B"),
                                )]),
                            },
                        ),
                    ],
                ),
            ],
        );
        web_doc.transitions.push(viva_timeline::TransitionItem {
            id: "tr-web".into(),
            transition_type: "builtin.cross-dissolve@1".into(),
            from: "web-from".into(),
            to: "web-to".into(),
            start: 1.5,
            duration: 0.5,
            audio: "none".into(),
            params: BTreeMap::new(),
        });

        // Pre-seed a sentinel frame for `web-from` at t = 0.5s and verify prewarm hits the cache
        // and `render_frame` consumes the exact same cached pixels.
        let vars_a = BTreeMap::from([("label".into(), serde_json::json!("A"))]);
        let props_a = serde_json::to_string(&vars_a).unwrap();
        let sentinel_key = make_webkit_cache_key(html, &props_a, w, h, 0.5);
        let sentinel_frame = RgbaFrame::new_solid(w, h, [12, 180, 96, 255]);
        comp.webkit_cache
            .lock()
            .insert(sentinel_key.clone(), sentinel_frame);

        comp.prewarm_web_components_for_frame(&web_doc, 0.5, &opts);
        comp.prewarm_web_components_for_frame(&web_doc, 1.75, &opts);
        comp.prewarm_web_components_for_frame(&web_doc, f64::NAN, &opts);

        assert!(
            comp.webkit_cache.lock().get(&sentinel_key).is_some(),
            "existing cached WebKit frame must remain intact after prewarm"
        );

        let single_web_doc = make_doc(
            "single-web",
            w,
            h,
            2.0,
            vec![make_track(
                "v1",
                vec![make_clip(
                    "web-from",
                    0.0,
                    2.0,
                    ClipKind::Component {
                        composition_src: "components/card/index.html".into(),
                        backend: ComponentBackend::Web,
                        playback_start: 0.0,
                        variables: vars_a,
                    },
                )],
            )],
        );
        let rendered = comp.render_frame(&single_web_doc, 0.5, &opts);
        assert_eq!(
            rendered.get_pixel(w / 2, h / 2),
            [12, 180, 96, 255],
            "render_frame must hit the exact WebKitCacheKey computed by prewarm"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
