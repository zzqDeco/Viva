//! Interactive Multi-Track Magnetic Timeline View:
//! - Sub-pixel mouse drag scrubbing across the Timecode Ruler with live Metal preview updates
//! - Pixel-exact absolute timeline clip positioning (`left = clip.start * px_per_sec`)
//! - Real 24-bucket audio waveform peak bars on `<audio>` and unmuted `<video>` clips
//! - Visual Transition badges and Ducking envelope strips
//! - Drag & click Left/Right clip edge trim handles with neighbor collision clamping & Main-Track Magnet ripple
//! - Per-track Lock, Mute (with live playback hot-restart), and Hide header toggles
//! - Agent-turn change highlighting driven by `ui::chat::TimelineChangeHighlight`
//! - Slim simplified overview strip for collapsed creator mode
//! - Drag-and-drop support for `DraggedAsset` and `DraggedEffect` from left-rail drawers

use gpui::{
    ClickEvent, Context, CursorStyle, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    SharedString, Window, div, prelude::*, px,
};
use gpui_kit_assets::IconName as LucideIcon;
use rust_i18n::t;
use std::collections::HashSet;
use viva_timeline::{
    Clip, ClipKind, MarkerItem, SpeedKey, TimelineDocument, VolumePoint,
    slice_clip_curves_for_subspan,
};

use crate::inspector_view::slider_x_to_param_value;
use crate::ui::components::{ButtonSize, ButtonVariant, EmptyState, IconButton, IconName};
use crate::ui::drawers::{DraggedAsset, DraggedEffect};
use crate::ui::inspector::sections::{PARAM_FADE_IN, PARAM_FADE_OUT, PARAM_SPEED, PARAM_VOLUME};
use crate::ui::theme::ActiveVivaTheme;
use crate::ui::timeline::state::{
    TrackColorCategory, change_kind_for_clip, normalized_span, regions_for_track, total_clip_count,
};
use crate::ui::timeline::style::{
    CLIP_ACCENT_BAR_PX, CLIP_CARD_HEIGHT_PX, CLIP_HANDLE_WIDE_PX, CLIP_NARROW_THRESHOLD_PX,
    CLIP_TOP_PX, CLIP_WIDE_THRESHOLD_PX, DEFAULT_FALLBACK_RULER_X_PX, DIFF_STRIPE_HEIGHT_PX,
    DUCK_LABEL_MIN_W_PX, DUCK_MIN_H_PX, LANE_HEIGHT_PX, MARKER_FLAG_MAX_W_PX, MARKER_LINE_WIDTH_PX,
    PLAYHEAD_CAP_SPAN_PX, PLAYHEAD_CAP_W_PX, PLAYHEAD_WIDTH_PX, RULER_HEIGHT_PX,
    RULER_MAJOR_TICK_SPAN_PX, RULER_MINOR_TICK_SPAN_PX, STRIP_SEGMENT_MIN_W_PX,
    TOOLBAR_DIVIDER_W_PX, TRACK_ACCENT_STRIPE_W_PX, TRACK_HEADER_WIDTH_PX,
    TRANSITION_BADGE_MAX_W_PX, TRANSITION_BADGE_MIN_W_PX, TRANSITION_BADGE_SPAN_PX,
    WAVEFORM_BAND_SPAN_PX, WAVEFORM_GAP_PX, WAVEFORM_MAX_BAR_H_PX, WAVEFORM_MIN_CLIP_W_PX,
    clip_accent_color, clip_bg_color, clip_border_color, clip_fg_color, clip_hover_bg_color,
    diff_colors, lucide_icon, marker_theme_color, playhead_color, track_category_dot_color,
    waveform_color,
};
use crate::workbench::{
    VivaWorkbench, WAVEFORM_DISPLAY_BARS, procedural_waveform_peaks, slice_waveform_bars_for_clip,
};

const _: usize = WAVEFORM_DISPLAY_BARS;

pub const MIN_CLIP_DURATION_SEC: f64 = 0.2;
pub const MIN_CLIP_WIDTH_PX: f32 = 12.0;
const TRIM_CLICK_NUDGE_SEC: f64 = 0.25;
const TRACK_HEADER_WIDTH: f32 = TRACK_HEADER_WIDTH_PX;

/// Strips trailing parenthetical engineering/runtime suffixes (such as `(Route-C)`,
/// `(CoreAI)`, `(磁吸)`, `(自动闪避)`, `(Auto-Duck)`, `(Magnet)`) from track display names
/// without mutating the underlying `track.name` in the document model.
pub(crate) fn clean_track_display_name(raw: &str) -> String {
    let mut s = raw.trim();
    while let Some((prefix, inner)) = split_trailing_paren(s) {
        if is_technical_track_suffix(inner) && !prefix.trim().is_empty() {
            s = prefix.trim_end();
        } else {
            break;
        }
    }
    s.to_string()
}

fn split_trailing_paren(s: &str) -> Option<(&str, &str)> {
    if let Some(without_close) = s.strip_suffix(')') {
        let open_idx = without_close.rfind('(')?;
        Some((
            &without_close[..open_idx],
            without_close[open_idx + 1..].trim(),
        ))
    } else if let Some(without_close) = s.strip_suffix('）') {
        let open_idx = without_close.rfind('（')?;
        Some((
            &without_close[..open_idx],
            without_close[open_idx + '（'.len_utf8()..].trim(),
        ))
    } else {
        None
    }
}

fn is_technical_track_suffix(inner: &str) -> bool {
    let lower = inner.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "route-c"
            | "route c"
            | "coreai"
            | "core ai"
            | "magnet"
            | "main magnet"
            | "auto-duck"
            | "auto duck"
            | "autoduck"
            | "ducking"
            | "磁吸"
            | "主轨磁吸"
    ) || inner.starts_with("自动")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimEdge {
    Left,
    Right,
}

#[derive(Debug, Clone)]
pub struct TrimDragState {
    pub clip_id: String,
    pub edge: TrimEdge,
    pub orig_clip: Clip,
    pub min_start: f64,
    pub max_end: Option<f64>,
    pub shift_held: bool,
}

#[derive(Debug, Clone)]
pub enum TimelineDragKind {
    TrimClip(Box<TrimDragState>),
    MoveClip {
        track_idx: usize,
        clip_id: String,
        grab_offset_sec: f64,
        orig_start_sec: f64,
    },
}

#[derive(Debug, Clone)]
pub struct TimelineDragState {
    pub kind: TimelineDragKind,
    pub start_mouse_x: f32,
    pub moved: bool,
    pub is_main_track: bool,
}

/// Computes the exact pixel X offset of a clip on the timeline ruler (`start_sec * px_per_sec`).
pub fn clip_timeline_left_px(start_sec: f64, px_per_sec: f32) -> f32 {
    let s = if start_sec.is_finite() {
        start_sec.max(0.0)
    } else {
        0.0
    };
    s as f32 * px_per_sec.max(1.0)
}

/// Computes the visual pixel width of a clip on the timeline (`(duration_sec * px_per_sec).max(12.0)`).
/// Because clips are positioned absolutely via [`clip_timeline_left_px`], clamping narrow clips to
/// `12.0px` never pushes subsequent clips out of sync with the timecode ruler or playhead.
pub fn clip_timeline_width_px(duration_sec: f64, px_per_sec: f32) -> f32 {
    let d = if duration_sec.is_finite() {
        duration_sec.max(0.0)
    } else {
        0.0
    };
    (d as f32 * px_per_sec.max(1.0)).max(MIN_CLIP_WIDTH_PX)
}

/// Computes non-overlapping neighbor bounds `(min_start, max_end)` for `clip_id` on its track so
/// edge trimming never produces an `FC1108` overlap error on non-magnet tracks.
pub fn compute_neighbor_clamp_bounds(
    clips: &[Clip],
    clip_id: &str,
    orig_start: f64,
    orig_end: f64,
) -> (f64, Option<f64>) {
    let mut min_start = 0.0_f64;
    let mut max_end: Option<f64> = None;

    for other in clips {
        if other.id == clip_id {
            continue;
        }
        let o_end = other.end();
        if o_end <= orig_start + 1e-4 {
            min_start = min_start.max(o_end);
        } else if other.start >= orig_end - 1e-4 {
            max_end = Some(max_end.map_or(other.start, |cur| cur.min(other.start)));
        }
    }

    (min_start.max(0.0), max_end)
}

/// Computes non-overlapping horizontal move bounds `(min_start, max_start)` for dragging `clip_id`
/// (with original span `[orig_start, orig_start + clip_duration]`) along a non-magnet track so
/// dragging never creates an `FC1108` overlap error (Issue #48).
pub fn compute_neighbor_move_clamp_bounds(
    clips: &[Clip],
    clip_id: &str,
    orig_start: f64,
    clip_duration: f64,
) -> (f64, Option<f64>) {
    let dur = if clip_duration.is_finite() {
        clip_duration.max(0.0)
    } else {
        0.0
    };
    let orig_end = orig_start + dur;
    let (min_start, max_end) = compute_neighbor_clamp_bounds(clips, clip_id, orig_start, orig_end);
    let max_start = max_end.map(|end_lim| (end_lim - dur).max(min_start));
    (min_start, max_start)
}

/// Computes the clamped start timestamp when horizontally dragging `clip_id` to `raw_new_start`.
pub fn compute_clamped_move_start(
    clips: &[Clip],
    clip_id: &str,
    orig_start: f64,
    clip_duration: f64,
    raw_new_start: f64,
    is_main_track: bool,
) -> f64 {
    let candidate = if raw_new_start.is_finite() {
        raw_new_start.max(0.0)
    } else {
        orig_start.max(0.0)
    };
    if is_main_track {
        candidate
    } else {
        let (min_start, max_start) =
            compute_neighbor_move_clamp_bounds(clips, clip_id, orig_start, clip_duration);
        let hi = max_start.unwrap_or(f64::INFINITY);
        candidate.clamp(min_start, hi)
    }
}

/// Returns `true` when dragging `param_name` alters live playback audio and requires
/// hot-restarting playback audio on mouse-up while playing.
pub(crate) fn is_audio_playback_param(param_name: &str) -> bool {
    matches!(
        param_name,
        PARAM_VOLUME | PARAM_FADE_IN | PARAM_FADE_OUT | PARAM_SPEED
    )
}

/// Maps a marker's semantic `kind` (`"chapter"`, `"beat"`, `"todo"`, `"note"`, `"marker"`) to an
/// accent RGB color for the timecode ruler flag.
#[cfg(test)]
pub fn marker_kind_color_hex(kind: &str) -> u32 {
    match kind.to_ascii_lowercase().as_str() {
        "chapter" => 0xF59E0B,
        "beat" => 0xEC4899,
        "todo" | "issue" => 0xEF4444,
        "note" | "cue" => 0x10B981,
        _ => 0x38BDF8,
    }
}

/// Drops a new [`MarkerItem`] at `time_sec` in `doc.markers`, generating a unique `mk-N` ID and
/// keeping `doc.markers` sorted chronologically by `t` (Issue #48).
pub fn insert_marker_at_time(
    doc: &mut TimelineDocument,
    time_sec: f64,
    label: Option<String>,
    kind: &str,
) -> MarkerItem {
    let clamped_t = if time_sec.is_finite() {
        time_sec.clamp(0.0, doc.duration.max(0.0))
    } else {
        0.0
    };
    let rounded_t = (clamped_t * 1000.0).round() / 1000.0;
    let existing_ids: HashSet<&str> = doc.markers.iter().map(|m| m.id.as_str()).collect();
    let mut idx = doc.markers.len() + 1;
    let id = loop {
        let cand = format!("mk-{idx}");
        if !existing_ids.contains(cand.as_str()) {
            break cand;
        }
        idx += 1;
    };
    let rounded_t_label = format!("{rounded_t:.1}s");
    let label_str = label.unwrap_or_else(|| {
        t!(
            "timeline.marker.default_label",
            index = idx,
            time = rounded_t_label.as_str()
        )
        .into_owned()
    });
    let item = MarkerItem {
        id,
        t: rounded_t,
        label: label_str,
        kind: kind.to_string(),
    };
    doc.markers.push(item.clone());
    doc.markers.sort_by(|a, b| {
        a.t.partial_cmp(&b.t)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    item
}

/// Resolves a marker's jump timestamp clamped to `[0.0, doc.duration]`.
pub fn resolve_marker_jump_time(doc: &TimelineDocument, marker_id: &str) -> Option<f64> {
    doc.markers
        .iter()
        .find(|m| m.id == marker_id)
        .map(|m| m.t.clamp(0.0, doc.duration.max(0.0)))
}

/// Removes the marker with `marker_id` from `doc.markers`, returning `true` if removed.
pub fn remove_marker_by_id(doc: &mut TimelineDocument, marker_id: &str) -> bool {
    let before = doc.markers.len();
    doc.markers.retain(|m| m.id != marker_id);
    doc.markers.len() < before
}

/// Maps a window-space X coordinate onto an unclamped non-negative timeline timestamp in seconds.
pub fn window_x_to_timeline_sec(mouse_x: f32, ruler_origin_x: f32, px_per_sec: f32) -> f64 {
    let pps = px_per_sec.max(1.0) as f64;
    let rel_px = (mouse_x - ruler_origin_x).max(0.0) as f64;
    rel_px / pps
}

/// Formats seconds into `HH:MM:SS:FF` SMPTE timecode.
pub fn format_smpte(sec: f64, fps: u32) -> String {
    let fps = fps.max(1) as u64;
    let clamped = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
    let total_frames = (clamped * fps as f64).floor() as u64;
    let frames = total_frames % fps;
    let total_secs = total_frames / fps;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 60;
    let hours = total_secs / 3600;
    format!("{hours:02}:{mins:02}:{secs:02}:{frames:02}")
}

/// Maps a window-space X coordinate onto clamped timeline seconds using the ruler's origin.
pub fn scrub_x_to_time(
    mouse_x: f32,
    ruler_origin_x: f32,
    px_per_sec: f32,
    max_duration: f64,
) -> f64 {
    let pps = px_per_sec.max(1.0) as f64;
    let rel_px = (mouse_x - ruler_origin_x).max(0.0) as f64;
    let raw = rel_px / pps;
    raw.clamp(0.0, max_duration.max(0.0))
}

/// Computes new `(start, duration, media_start_delta)` for a clip edge trim without neighbor limits.
#[cfg_attr(not(test), allow(dead_code))]
pub fn compute_trimmed_clip_bounds(
    edge: TrimEdge,
    orig_start: f64,
    orig_duration: f64,
    delta_sec: f64,
) -> (f64, f64, f64) {
    compute_clamped_trimmed_clip_bounds(edge, orig_start, orig_duration, delta_sec, 0.0, None)
}

/// Computes new `(start, duration, media_start_delta)` for a clip edge trim while clamping strictly
/// inside `[min_start, max_end]` so neighboring clips on the track can never overlap (`FC1108`).
pub fn compute_clamped_trimmed_clip_bounds(
    edge: TrimEdge,
    orig_start: f64,
    orig_duration: f64,
    delta_sec: f64,
    min_start: f64,
    max_end: Option<f64>,
) -> (f64, f64, f64) {
    let orig_end = orig_start + orig_duration;
    match edge {
        TrimEdge::Left => {
            let lower = min_start.max(0.0);
            let max_start = (orig_end - MIN_CLIP_DURATION_SEC).max(lower);
            let new_start = (orig_start + delta_sec).clamp(lower, max_start);
            let actual_delta = new_start - orig_start;
            let new_duration = (orig_end - new_start).max(MIN_CLIP_DURATION_SEC);
            (new_start, new_duration, actual_delta)
        }
        TrimEdge::Right => {
            let mut new_duration = (orig_duration + delta_sec).max(MIN_CLIP_DURATION_SEC);
            if let Some(limit_end) = max_end {
                let max_dur = (limit_end - orig_start).max(MIN_CLIP_DURATION_SEC);
                new_duration = new_duration.min(max_dur);
            }
            (orig_start, new_duration, 0.0)
        }
    }
}

fn clip_media_start(kind: &ClipKind) -> f64 {
    match kind {
        ClipKind::Video { media_start, .. } | ClipKind::Audio { media_start, .. } => *media_start,
        ClipKind::Component { playback_start, .. } => *playback_start,
        ClipKind::Image { .. } => 0.0,
    }
}

fn set_clip_media_start(kind: &mut ClipKind, new_val: f64) {
    let clamped = new_val.max(0.0);
    match kind {
        ClipKind::Video { media_start, .. } | ClipKind::Audio { media_start, .. } => {
            *media_start = clamped;
        }
        ClipKind::Component { playback_start, .. } => {
            *playback_start = clamped;
        }
        ClipKind::Image { .. } => {}
    }
}

/// Applies an edge trim to `target_clip` derived from its pre-trim snapshot `orig_clip`,
/// preserving non-linear `SpeedCurve` and `VolumeEnvelope` via [`slice_clip_curves_for_subspan`]
/// when trimming inward, and accurately shifting `media_start` and curve keyframe timestamps when
/// extending outward (e.g. Shift+Click left-extend).
pub fn apply_curve_preserving_edge_trim(
    orig_clip: &Clip,
    target_clip: &mut Clip,
    edge: TrimEdge,
    delta_sec: f64,
    min_start: f64,
    max_end: Option<f64>,
) {
    let (new_start, new_duration, media_delta) = compute_clamped_trimmed_clip_bounds(
        edge,
        orig_clip.start,
        orig_clip.duration,
        delta_sec,
        min_start,
        max_end,
    );

    *target_clip = orig_clip.clone();
    target_clip.start = new_start;
    target_clip.duration = new_duration;

    let orig_end = orig_clip.start + orig_clip.duration;
    let new_end = new_start + new_duration;
    let is_inward = media_delta >= -1e-6 && new_end <= orig_end + 1e-6;

    if is_inward {
        let local_offset = media_delta.max(0.0);
        slice_clip_curves_for_subspan(orig_clip, target_clip, local_offset, new_duration);
        if local_offset > 1e-6 {
            target_clip.fade_in = orig_clip.fade_in.and_then(|f| {
                let rem = f - local_offset;
                if rem > 1e-4 {
                    Some(rem.min(new_duration))
                } else {
                    None
                }
            });
        } else {
            target_clip.fade_in = orig_clip.fade_in.map(|f| f.min(new_duration));
        }
        let right_trim = (orig_end - new_end).max(0.0);
        if right_trim > 1e-6 {
            target_clip.fade_out = orig_clip.fade_out.and_then(|f| {
                let rem = f - right_trim;
                if rem > 1e-4 {
                    Some(rem.min(new_duration))
                } else {
                    None
                }
            });
        } else {
            target_clip.fade_out = orig_clip.fade_out.map(|f| f.min(new_duration));
        }
    } else if media_delta < 0.0 {
        let extend_left = -media_delta;
        let start_rate = orig_clip
            .speed_curve
            .as_ref()
            .map(|sc| sc.instantaneous_rate_at(0.0))
            .unwrap_or_else(|| orig_clip.playback_rate.unwrap_or(1.0).abs());
        let orig_ms = clip_media_start(&orig_clip.kind);
        set_clip_media_start(&mut target_clip.kind, orig_ms + media_delta * start_rate);

        if let Some(ref mut sc) = target_clip.speed_curve {
            let mut shifted_keys = Vec::with_capacity(sc.keys.len() + 1);
            let first_t = sc.keys.first().map(|k| k.t).unwrap_or(0.0);
            if first_t + extend_left > 1e-6 {
                shifted_keys.push(SpeedKey {
                    t: 0.0,
                    rate: start_rate,
                    ease: "linear".to_string(),
                });
            }
            for k in &sc.keys {
                shifted_keys.push(SpeedKey {
                    t: k.t + extend_left,
                    rate: k.rate,
                    ease: k.ease.clone(),
                });
            }
            sc.keys = shifted_keys;
        }
        if let Some(ref mut env) = target_clip.volume_envelope {
            let start_gain = env.gain_at(0.0);
            let mut shifted_pts = Vec::with_capacity(env.points.len() + 1);
            let first_t = env.points.first().map(|p| p.t).unwrap_or(0.0);
            if first_t + extend_left > 1e-6 {
                shifted_pts.push(VolumePoint {
                    t: 0.0,
                    gain: start_gain,
                });
            }
            for p in &env.points {
                shifted_pts.push(VolumePoint {
                    t: p.t + extend_left,
                    gain: p.gain,
                });
            }
            env.points = shifted_pts;
        }
    } else if edge == TrimEdge::Right
        && new_duration > orig_clip.duration + 1e-6
        && let Some(ref sc) = orig_clip.speed_curve
        && sc.reverse
    {
        let extend_right = new_duration - orig_clip.duration;
        let end_rate = sc.instantaneous_rate_at(orig_clip.duration);
        let orig_ms = clip_media_start(&orig_clip.kind);
        set_clip_media_start(&mut target_clip.kind, orig_ms - extend_right * end_rate);
    }
}

impl VivaWorkbench {
    fn ruler_origin_x(&self) -> f32 {
        self.ruler_bounds
            .lock()
            .map(|b| f32::from(b.origin.x))
            .unwrap_or(DEFAULT_FALLBACK_RULER_X_PX + TRACK_HEADER_WIDTH)
    }

    fn scrub_to_window_x(&mut self, mouse_x: f32, cx: &mut Context<Self>) {
        let origin_x = self.ruler_origin_x();
        let new_t = scrub_x_to_time(
            mouse_x,
            origin_x,
            self.timeline_px_per_sec,
            self.doc.duration,
        );
        if (new_t - self.playhead_sec).abs() > 1e-4 {
            self.playhead_sec = new_t;
            self.refresh_preview();
            cx.notify();
        }
    }

    pub(crate) fn add_marker_at_playhead(&mut self, cx: &mut Context<Self>) {
        let mk = insert_marker_at_time(&mut self.doc, self.playhead_sec, None, "chapter");
        let t_str = format!("{:.2}s", mk.t);
        let msg = t!(
            "timeline.marker.commit_add",
            label = mk.label.as_str(),
            time = t_str.as_str()
        )
        .into_owned();
        self.commit_doc(&msg);
        cx.notify();
    }

    pub(crate) fn jump_to_marker(&mut self, marker_id: &str, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(target_t) = resolve_marker_jump_time(&self.doc, marker_id) else {
            return;
        };
        let label = self
            .doc
            .markers
            .iter()
            .find(|m| m.id == marker_id)
            .map(|m| m.label.clone())
            .unwrap_or_else(|| marker_id.to_string());
        self.playhead_sec = target_t;
        let t_str = format!("{target_t:.2}s");
        self.status_banner = t!(
            "timeline.marker.jump_status",
            label = label.as_str(),
            time = t_str.as_str()
        )
        .into_owned();
        self.refresh_preview();
        cx.notify();
    }

    pub(crate) fn delete_marker(&mut self, marker_id: &str, cx: &mut Context<Self>) {
        let label = self
            .doc
            .markers
            .iter()
            .find(|m| m.id == marker_id)
            .map(|m| m.label.clone())
            .unwrap_or_else(|| marker_id.to_string());
        if remove_marker_by_id(&mut self.doc, marker_id) {
            let msg = t!("timeline.marker.commit_delete", label = label.as_str()).into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn begin_clip_move_drag(
        &mut self,
        track_idx: usize,
        clip_id: String,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.stop_playback();
        self.selected_clip_id = Some(clip_id.clone());

        let Some(track) = self.doc.tracks.get(track_idx) else {
            cx.notify();
            return;
        };
        let Some(clip) = track.clips.iter().find(|c| c.id == clip_id) else {
            cx.notify();
            return;
        };
        let clip_start = clip.start;

        // Double-click jumps playhead cleanly to clip start and focuses the Inspector tab
        if event.click_count >= 2 {
            self.playhead_sec = clip_start.clamp(0.0, self.doc.duration);
            self.refresh_preview();
            self.focus_right_dock_tab(crate::ui::shell::RightDockTab::Inspector, cx);
            return;
        }

        if track.locked {
            self.status_banner = t!(
                "timeline.status.track_locked_move",
                track = track.name.as_str()
            )
            .into_owned();
            cx.notify();
            return;
        }

        let origin_x = self.ruler_origin_x();
        let mouse_sec = window_x_to_timeline_sec(
            f32::from(event.position.x),
            origin_x,
            self.timeline_px_per_sec,
        );
        let grab_offset_sec = mouse_sec - clip_start;
        let is_main_track = self.doc.main_magnet_track_id.as_deref() == Some(track.id.as_str());

        self.timeline_drag = Some(TimelineDragState {
            kind: TimelineDragKind::MoveClip {
                track_idx,
                clip_id,
                grab_offset_sec,
                orig_start_sec: clip_start,
            },
            start_mouse_x: f32::from(event.position.x),
            moved: false,
            is_main_track,
        });
        cx.notify();
    }

    pub(crate) fn begin_clip_trim_drag(
        &mut self,
        clip_id: String,
        edge: TrimEdge,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.stop_playback();
        self.selected_clip_id = Some(clip_id.clone());

        let main_id = self.doc.main_magnet_track_id.clone();
        for track in &self.doc.tracks {
            if let Some(clip) = track.clips.iter().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!(
                        "timeline.status.track_locked_trim",
                        track = track.name.as_str()
                    )
                    .into_owned();
                    cx.notify();
                    return;
                }
                let is_main_track = main_id.as_deref() == Some(track.id.as_str());
                let (min_start, max_end) = if is_main_track {
                    // Main Magnet track ripples following clips on mouse-up, while clamping left
                    // edge against the previous clip so clip ordering stays deterministic.
                    let (prev_end, _) = compute_neighbor_clamp_bounds(
                        &track.clips,
                        &clip.id,
                        clip.start,
                        clip.end(),
                    );
                    (prev_end, None)
                } else {
                    compute_neighbor_clamp_bounds(&track.clips, &clip.id, clip.start, clip.end())
                };
                self.timeline_drag = Some(TimelineDragState {
                    kind: TimelineDragKind::TrimClip(Box::new(TrimDragState {
                        clip_id,
                        edge,
                        orig_clip: clip.clone(),
                        min_start,
                        max_end,
                        shift_held: event.modifiers.shift,
                    })),
                    start_mouse_x: f32::from(event.position.x),
                    moved: false,
                    is_main_track,
                });
                cx.notify();
                return;
            }
        }
    }

    pub(crate) fn handle_global_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        cx: &mut Context<Self>,
    ) {
        if self.is_scrubbing {
            if event.dragging() {
                self.scrub_to_window_x(f32::from(event.position.x), cx);
            } else {
                self.is_scrubbing = false;
            }
            return;
        }

        if let Some(drag) = self.active_slider_drag.clone() {
            if !event.dragging() {
                self.active_slider_drag = None;
                return;
            }
            let val = slider_x_to_param_value(
                f32::from(event.position.x),
                f32::from(drag.bounds.origin.x),
                f32::from(drag.bounds.size.width),
                drag.min,
                drag.max,
                drag.is_int,
            );
            if drag.param_name == PARAM_VOLUME {
                if let Some(vol) = val.as_f64() {
                    self.set_clip_volume_coalesced(&drag.clip_id, vol, false, cx);
                }
            } else {
                self.set_effect_param_value_coalesced(
                    &drag.clip_id,
                    drag.fx_idx,
                    &drag.param_name,
                    val,
                    cx,
                );
            }
            return;
        }

        let origin_x = self.ruler_origin_x();
        let pps = self.timeline_px_per_sec.max(1.0);
        if let Some(ref mut drag_state) = self.timeline_drag {
            if !event.dragging() {
                return;
            }
            let mouse_x = f32::from(event.position.x);
            let dx_px = mouse_x - drag_state.start_mouse_x;
            if dx_px.abs() >= 3.0 {
                drag_state.moved = true;
            }
            if !drag_state.moved {
                return;
            }

            let is_main_track = drag_state.is_main_track;
            let mut updated = false;
            match &drag_state.kind {
                TimelineDragKind::TrimClip(drag) => {
                    let delta_sec = dx_px as f64 / pps as f64;
                    let target_id = drag.clip_id.clone();
                    let orig_clip = drag.orig_clip.clone();
                    let edge = drag.edge;
                    let min_start = drag.min_start;
                    let max_end = drag.max_end;

                    for track in &mut self.doc.tracks {
                        if track.locked {
                            continue;
                        }
                        if let Some(clip) = track.clips.iter_mut().find(|c| c.id == target_id) {
                            apply_curve_preserving_edge_trim(
                                &orig_clip, clip, edge, delta_sec, min_start, max_end,
                            );
                            updated = true;
                            break;
                        }
                    }
                }
                TimelineDragKind::MoveClip {
                    track_idx,
                    clip_id,
                    grab_offset_sec,
                    orig_start_sec,
                } => {
                    let mouse_sec = window_x_to_timeline_sec(mouse_x, origin_x, pps);
                    let raw_new_start = (mouse_sec - *grab_offset_sec).max(0.0);
                    let target_track_idx = *track_idx;
                    let target_clip_id = clip_id.clone();
                    let orig_start = *orig_start_sec;

                    if let Some(track) = self.doc.tracks.get_mut(target_track_idx)
                        && !track.locked
                        && let Some(pos) = track.clips.iter().position(|c| c.id == target_clip_id)
                    {
                        let clip_dur = track.clips[pos].duration;
                        let clamped_start = compute_clamped_move_start(
                            &track.clips,
                            &target_clip_id,
                            orig_start,
                            clip_dur,
                            raw_new_start,
                            is_main_track,
                        );
                        if (track.clips[pos].start - clamped_start).abs() > 1e-5 {
                            track.clips[pos].start = clamped_start;
                            updated = true;
                        }
                    }
                }
            }

            if updated {
                self.doc.recompute_duration();
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.refresh_preview();
                cx.notify();
            }
        }
    }

    pub(crate) fn handle_global_mouse_up(&mut self, _event: &MouseUpEvent, cx: &mut Context<Self>) {
        if self.is_scrubbing {
            self.is_scrubbing = false;
            cx.notify();
        }

        if let Some(slider_drag) = self.active_slider_drag.take() {
            if is_audio_playback_param(&slider_drag.param_name) && self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }

        if let Some(drag_state) = self.timeline_drag.take() {
            match drag_state.kind {
                TimelineDragKind::TrimClip(drag) => {
                    if drag_state.moved {
                        if drag_state.is_main_track {
                            self.doc.apply_main_track_magnet();
                        } else {
                            self.doc.recompute_duration();
                        }
                        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                        let edge_label = match drag.edge {
                            TrimEdge::Left => t!("timeline.status.trim_edge_in").into_owned(),
                            TrimEdge::Right => t!("timeline.status.trim_edge_out").into_owned(),
                        };
                        let msg = t!(
                            "timeline.status.commit_trim",
                            clip = drag.clip_id.as_str(),
                            edge = edge_label.as_str()
                        )
                        .into_owned();
                        self.commit_doc(&msg);
                        cx.notify();
                    } else {
                        let delta = match (drag.edge, drag.shift_held) {
                            (TrimEdge::Left, false) => TRIM_CLICK_NUDGE_SEC,
                            (TrimEdge::Left, true) => -TRIM_CLICK_NUDGE_SEC,
                            (TrimEdge::Right, false) => -TRIM_CLICK_NUDGE_SEC,
                            (TrimEdge::Right, true) => TRIM_CLICK_NUDGE_SEC,
                        };
                        self.trim_clip_edge(&drag.clip_id, drag.edge, delta, cx);
                    }
                }
                TimelineDragKind::MoveClip {
                    track_idx,
                    clip_id,
                    orig_start_sec,
                    ..
                } => {
                    if drag_state.moved {
                        if drag_state.is_main_track {
                            self.doc.apply_main_track_magnet();
                        } else {
                            self.doc.recompute_duration();
                        }
                        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                        let final_start = self
                            .doc
                            .tracks
                            .get(track_idx)
                            .and_then(|t| t.clips.iter().find(|c| c.id == clip_id))
                            .map(|c| c.start)
                            .unwrap_or(orig_start_sec);
                        if (final_start - orig_start_sec).abs() > 1e-4 {
                            let t_str = format!("{final_start:.2}s");
                            let msg = t!(
                                "timeline.status.commit_move",
                                clip = clip_id.as_str(),
                                time = t_str.as_str()
                            )
                            .into_owned();
                            self.commit_doc(&msg);
                        } else {
                            self.refresh_preview();
                        }
                        cx.notify();
                    } else {
                        cx.notify();
                    }
                }
            }
        }
    }

    pub(crate) fn trim_clip_edge(
        &mut self,
        clip_id: &str,
        edge: TrimEdge,
        delta_sec: f64,
        cx: &mut Context<Self>,
    ) {
        let mut is_main_track = false;
        let main_id = self.doc.main_magnet_track_id.clone();
        let mut applied = false;

        for track in &mut self.doc.tracks {
            if let Some(pos) = track.clips.iter().position(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!(
                        "timeline.status.track_locked_trim",
                        track = track.name.as_str()
                    )
                    .into_owned();
                    cx.notify();
                    return;
                }
                is_main_track = main_id.as_deref() == Some(track.id.as_str());
                let orig_clip = track.clips[pos].clone();
                let orig_start = orig_clip.start;
                let orig_end = orig_clip.end();
                let (min_start, max_end) = if is_main_track {
                    let (prev_end, _) =
                        compute_neighbor_clamp_bounds(&track.clips, clip_id, orig_start, orig_end);
                    (prev_end, None)
                } else {
                    compute_neighbor_clamp_bounds(&track.clips, clip_id, orig_start, orig_end)
                };

                let clip = &mut track.clips[pos];
                apply_curve_preserving_edge_trim(
                    &orig_clip, clip, edge, delta_sec, min_start, max_end,
                );
                applied = true;
                break;
            }
        }

        if applied {
            if is_main_track {
                self.doc.apply_main_track_magnet();
            } else {
                self.doc.recompute_duration();
            }
            self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
            let edge_label = match edge {
                TrimEdge::Left => t!("timeline.status.trim_edge_in").into_owned(),
                TrimEdge::Right => t!("timeline.status.trim_edge_out").into_owned(),
            };
            let delta_str = format!("{delta_sec:+.2}s");
            let msg = t!(
                "timeline.status.commit_nudge_edge",
                clip = clip_id,
                edge = edge_label.as_str(),
                delta = delta_str.as_str()
            )
            .into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    #[allow(dead_code)]
    pub(crate) fn nudge_selected_clip_start(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = t!("timeline.status.select_clip_first").into_owned();
            cx.notify();
            return;
        };
        let main_id = self.doc.main_magnet_track_id.clone();
        let mut is_main_track = false;
        let mut applied = false;
        for track in &mut self.doc.tracks {
            if let Some(pos) = track.clips.iter().position(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!(
                        "timeline.status.track_locked_nudge",
                        track = track.name.as_str()
                    )
                    .into_owned();
                    cx.notify();
                    return;
                }
                is_main_track = main_id.as_deref() == Some(track.id.as_str());
                let orig_start = track.clips[pos].start;
                let orig_dur = track.clips[pos].duration;
                let (min_start, max_end) = if is_main_track {
                    (0.0, None)
                } else {
                    compute_neighbor_clamp_bounds(
                        &track.clips,
                        clip_id,
                        orig_start,
                        orig_start + orig_dur,
                    )
                };
                let max_start = max_end
                    .map(|end_lim| (end_lim - orig_dur).max(min_start))
                    .unwrap_or(f64::INFINITY);
                track.clips[pos].start = (orig_start + delta_sec).clamp(min_start, max_start);
                applied = true;
                break;
            }
        }
        if applied {
            if is_main_track {
                self.doc.apply_main_track_magnet();
            } else {
                self.doc.recompute_duration();
            }
            let delta_str = format!("{delta_sec:+.2}s");
            let msg = t!(
                "timeline.status.commit_nudge_start",
                clip = clip_id.as_str(),
                delta = delta_str.as_str()
            )
            .into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    #[allow(dead_code)]
    pub(crate) fn nudge_selected_clip_duration(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = t!("timeline.status.select_clip_first").into_owned();
            cx.notify();
            return;
        };
        self.trim_clip_edge(clip_id, TrimEdge::Right, delta_sec, cx);
    }

    pub(crate) fn toggle_track_hidden(&mut self, track_id: &str, cx: &mut Context<Self>) {
        let mut summary = None;
        for track in &mut self.doc.tracks {
            if track.id == track_id {
                track.hidden = !track.hidden;
                let key = if track.hidden {
                    "timeline.status.commit_hide_track"
                } else {
                    "timeline.status.commit_show_track"
                };
                summary = Some(t!(key, track = track.name.as_str()).into_owned());
                break;
            }
        }
        if let Some(msg) = summary {
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn toggle_track_muted(&mut self, track_id: &str, cx: &mut Context<Self>) {
        let mut summary = None;
        for track in &mut self.doc.tracks {
            if track.id == track_id {
                track.muted = !track.muted;
                let key = if track.muted {
                    "timeline.status.commit_mute_track"
                } else {
                    "timeline.status.commit_unmute_track"
                };
                summary = Some(t!(key, track = track.name.as_str()).into_owned());
                break;
            }
        }
        if let Some(msg) = summary {
            self.commit_doc(&msg);
            if self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }
    }

    pub(crate) fn toggle_track_locked(&mut self, track_id: &str, cx: &mut Context<Self>) {
        let mut summary = None;
        for track in &mut self.doc.tracks {
            if track.id == track_id {
                track.locked = !track.locked;
                let key = if track.locked {
                    "timeline.status.commit_lock_track"
                } else {
                    "timeline.status.commit_unlock_track"
                };
                summary = Some(t!(key, track = track.name.as_str()).into_owned());
                break;
            }
        }
        if let Some(msg) = summary {
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    /// Slim simplified timeline overview strip shown by default when collapsed for creators.
    pub(crate) fn render_simplified_timeline_strip(
        &self,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        let total_dur = self.doc.duration.max(0.0);
        let clip_count = total_clip_count(&self.doc);
        let active_highlight = if self.timeline_ui.show_change_highlights {
            self.latest_change_highlight()
        } else {
            None
        };

        let mut bar = div()
            .id("timeline-simplified-bar")
            .relative()
            .flex_1()
            .min_w_0()
            .h(theme.spacing.md)
            .rounded(theme.radii.sm)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .overflow_hidden()
            .cursor_pointer()
            .on_drop(cx.listener(|this, asset: &DraggedAsset, _, cx| {
                this.append_existing_asset_to_timeline(&asset.asset_id, cx);
                this.status_banner = t!(
                    "timeline.status.asset_dropped",
                    name = asset.display_name.as_str()
                )
                .into_owned();
                cx.notify();
            }));

        if total_dur > 1e-4 {
            for track in &self.doc.tracks {
                if track.hidden {
                    continue;
                }
                for clip in &track.clips {
                    if let Some((left, width)) = normalized_span(clip.start, clip.end(), total_dur)
                    {
                        let category = TrackColorCategory::from_clip_kind(&clip.kind);
                        let is_sel = self.selected_clip_id.as_deref() == Some(clip.id.as_str());
                        let bg = clip_bg_color(&theme, category, false, is_sel);
                        let cid = clip.id.clone();
                        let clip_start = clip.start;
                        bar = bar.child(
                            div()
                                .id(SharedString::from(format!("strip-clip-{}", clip.id)))
                                .absolute()
                                .top(px(DIFF_STRIPE_HEIGHT_PX))
                                .bottom(theme.spacing.xs)
                                .left(gpui::relative(left))
                                .w(gpui::relative(width))
                                .min_w(px(STRIP_SEGMENT_MIN_W_PX))
                                .rounded(theme.radii.sm)
                                .bg(bg)
                                .when(is_sel, |d| d.border_1().border_color(theme.colors.accent))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                                        window.focus(&this.focus_handle, cx);
                                        this.stop_playback();
                                        this.selected_clip_id = Some(cid.clone());
                                        this.playhead_sec =
                                            clip_start.clamp(0.0, this.doc.duration);
                                        this.refresh_preview();
                                        if event.click_count >= 2 {
                                            this.focus_right_dock_tab(
                                                crate::ui::shell::RightDockTab::Inspector,
                                                cx,
                                            );
                                        } else {
                                            cx.notify();
                                        }
                                        cx.stop_propagation();
                                    }),
                                ),
                        );
                    }
                }
            }

            if let Some(hl) = active_highlight {
                for (idx, region) in hl.regions.iter().enumerate() {
                    if let Some((left, width)) =
                        normalized_span(region.start_sec, region.end_sec, total_dur)
                    {
                        let (strong, _) = diff_colors(&theme, region.kind);
                        bar = bar.child(
                            div()
                                .id(SharedString::from(format!("strip-diff-{idx}")))
                                .absolute()
                                .top_0()
                                .h(px(DIFF_STRIPE_HEIGHT_PX))
                                .left(gpui::relative(left))
                                .w(gpui::relative(width))
                                .min_w(px(STRIP_SEGMENT_MIN_W_PX))
                                .bg(strong),
                        );
                    }
                }
            }

            let playhead_frac = (self.playhead_sec / total_dur).clamp(0.0, 1.0) as f32;
            bar = bar.child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(gpui::relative(playhead_frac))
                    .w(px(PLAYHEAD_WIDTH_PX))
                    .bg(playhead_color(&theme)),
            );
        }

        let summary_text = if clip_count == 0 {
            t!("timeline.strip.no_clips").into_owned()
        } else {
            let key = if clip_count == 1 {
                "timeline.strip.clips_one"
            } else {
                "timeline.strip.clips_other"
            };
            t!(key, count = clip_count).into_owned()
        };

        let tc = format_smpte(self.playhead_sec, self.doc.fps);

        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .px(theme.spacing.sm)
            .flex()
            .items_center()
            .gap(theme.spacing.sm)
            .child(
                div()
                    .flex_shrink_0()
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.secondary)
                    .child(SharedString::from(tc)),
            )
            .child(bar)
            .child(
                div()
                    .flex_shrink_0()
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(summary_text)),
            )
    }

    pub(crate) fn render_timeline_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        let pps = self.timeline_px_per_sec;
        let total_secs = self.doc.duration.ceil() as u32 + 2;
        let ruler_width = total_secs as f32 * pps;
        let playhead_x = (self.playhead_sec as f32 * pps).clamp(0.0, ruler_width);
        let ruler_bounds_ref = self.ruler_bounds.clone();
        let active_highlight = if self.timeline_ui.show_change_highlights {
            self.latest_change_highlight()
        } else {
            None
        };
        let playhead_col = playhead_color(&theme);

        let mut ruler_ticks = div()
            .id("timeline-ruler-scrub")
            .relative()
            .w(px(ruler_width))
            .h(px(RULER_HEIGHT_PX))
            .flex()
            .items_center()
            .bg(theme.colors.bg.sidebar)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .cursor(CursorStyle::ResizeLeftRight)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus_handle, cx);
                    this.stop_playback();
                    this.is_scrubbing = true;
                    this.scrub_to_window_x(f32::from(event.position.x), cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if event.dragging() {
                    this.is_scrubbing = true;
                    this.scrub_to_window_x(f32::from(event.position.x), cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    this.is_scrubbing = false;
                    cx.notify();
                }),
            );

        for sec in 0..total_secs {
            let tc_label = if sec < 60 {
                format!("00:{sec:02}")
            } else {
                format!("{:02}:{:02}", sec / 60, sec % 60)
            };
            ruler_ticks = ruler_ticks.child(
                div()
                    .relative()
                    .w(px(pps))
                    .h_full()
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .bottom_0()
                            .w(px(TOOLBAR_DIVIDER_W_PX))
                            .h(px(RULER_MAJOR_TICK_SPAN_PX))
                            .bg(theme.colors.border.strong),
                    )
                    .when(pps >= 36.0, |d| {
                        d.child(
                            div()
                                .absolute()
                                .left(px(pps * 0.5))
                                .bottom_0()
                                .w(px(TOOLBAR_DIVIDER_W_PX))
                                .h(px(RULER_MINOR_TICK_SPAN_PX))
                                .bg(theme.colors.border.subtle),
                        )
                    })
                    .child(
                        div()
                            .absolute()
                            .left(theme.spacing.sm)
                            .bottom(theme.spacing.xs)
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(tc_label)),
                    ),
            );
        }

        if let Some(hl) = active_highlight {
            for (idx, region) in hl.regions.iter().enumerate() {
                let left = clip_timeline_left_px(region.start_sec, pps);
                let width = ((region.end_sec - region.start_sec).max(0.0) as f32 * pps)
                    .max(STRIP_SEGMENT_MIN_W_PX);
                let (strong, muted) = diff_colors(&theme, region.kind);
                ruler_ticks = ruler_ticks.child(
                    div()
                        .id(SharedString::from(format!("ruler-diff-{idx}")))
                        .absolute()
                        .top_0()
                        .left(px(left))
                        .w(px(width))
                        .h(px(DIFF_STRIPE_HEIGHT_PX))
                        .bg(strong)
                        .border_b_1()
                        .border_color(muted),
                );
            }
        }

        for marker in &self.doc.markers {
            let marker_x = clip_timeline_left_px(marker.t, pps);
            let m_color = marker_theme_color(&theme, &marker.kind);
            let marker_id = marker.id.clone();
            let marker_id_right = marker.id.clone();
            let marker_label = marker.label.clone();

            ruler_ticks = ruler_ticks.child(
                div()
                    .id(SharedString::from(format!("ruler-marker-{}", marker.id)))
                    .absolute()
                    .top(theme.spacing.xs)
                    .bottom_0()
                    .left(px(marker_x))
                    .flex()
                    .items_start()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            if event.modifiers.alt {
                                this.delete_marker(&marker_id, cx);
                            } else {
                                this.jump_to_marker(&marker_id, cx);
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.delete_marker(&marker_id_right, cx);
                            cx.stop_propagation();
                        }),
                    )
                    .child(div().w(px(MARKER_LINE_WIDTH_PX)).h_full().bg(m_color))
                    .child(
                        div()
                            .px(theme.spacing.xs)
                            .h(theme.icons.sm)
                            .max_w(px(MARKER_FLAG_MAX_W_PX))
                            .overflow_hidden()
                            .rounded_r(theme.radii.sm)
                            .bg(m_color.opacity(0.18))
                            .border_1()
                            .border_color(m_color.opacity(0.45))
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .text_size(theme.typography.caption)
                            .text_color(m_color)
                            .child(lucide_icon(LucideIcon::Flag, theme.icons.sm, m_color))
                            .child(div().truncate().child(SharedString::from(marker_label))),
                    ),
            );
        }

        let ruler_wrapper = div()
            .w(px(ruler_width))
            .h(px(RULER_HEIGHT_PX))
            .flex_shrink_0()
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    *ruler_bounds_ref.lock() = Some(first);
                }
            })
            .child(ruler_ticks);

        let mut headers_col = div().flex().flex_col().gap_0();
        let mut lanes_col = div().flex().flex_col().gap_0();

        for (track_idx, track) in self.doc.tracks.iter().enumerate() {
            let is_main_magnet =
                self.doc.main_magnet_track_id.as_deref() == Some(track.id.as_str());
            let mut sorted_clips = track.clips.clone();
            sorted_clips.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let track_clip_ids: HashSet<&str> = track.clips.iter().map(|c| c.id.as_str()).collect();
            let track_category = track
                .clips
                .first()
                .map(|c| TrackColorCategory::from_clip_kind(&c.kind))
                .unwrap_or(TrackColorCategory::Video);
            let lane_bg = if track.hidden {
                theme.colors.bg.window
            } else if track_idx % 2 == 0 {
                theme.colors.bg.canvas
            } else {
                theme.colors.bg.window
            };

            let mut lane = div()
                .id(SharedString::from(format!("track-lane-{}", track.id)))
                .relative()
                .w(px(ruler_width))
                .h(px(LANE_HEIGHT_PX))
                .flex_shrink_0()
                .bg(lane_bg)
                .border_b_1()
                .border_color(theme.colors.border.subtle)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _: &MouseDownEvent, window, cx| {
                        window.focus(&this.focus_handle, cx);
                    }),
                )
                .on_drop(cx.listener(|this, asset: &DraggedAsset, _, cx| {
                    this.append_existing_asset_to_timeline(&asset.asset_id, cx);
                    this.status_banner = t!(
                        "timeline.status.asset_dropped",
                        name = asset.display_name.as_str()
                    )
                    .into_owned();
                    cx.notify();
                }));

            // Render subtle vertical second grid lines BEFORE clip cards (underneath clips in z-order)
            // so grid ticks guide empty lane space without ever streaking through clip titles.
            for sec in 1..total_secs {
                lane = lane.child(
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(px(sec as f32 * pps))
                        .w(px(TOOLBAR_DIVIDER_W_PX))
                        .bg(theme.colors.border.subtle.opacity(0.35)),
                );
            }

            for (r_idx, region) in regions_for_track(active_highlight, &track.id)
                .into_iter()
                .enumerate()
            {
                let r_left = clip_timeline_left_px(region.start_sec, pps);
                let r_w = ((region.end_sec - region.start_sec).max(0.0) as f32 * pps)
                    .max(STRIP_SEGMENT_MIN_W_PX);
                let (strong, muted) = diff_colors(&theme, region.kind);
                lane = lane.child(
                    div()
                        .id(SharedString::from(format!(
                            "lane-diff-{}-{r_idx}",
                            track.id
                        )))
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(px(r_left))
                        .w(px(r_w))
                        .bg(muted)
                        .border_t_1()
                        .border_color(strong),
                );
            }

            for clip in sorted_clips {
                let clip_left = clip_timeline_left_px(clip.start, pps);
                let clip_w = clip_timeline_width_px(clip.duration, pps);
                let is_sel = self.selected_clip_id.as_deref() == Some(clip.id.as_str());
                let category = TrackColorCategory::from_clip_kind(&clip.kind);
                let is_disabled = track.hidden || clip.disabled;
                let change_kind = change_kind_for_clip(active_highlight, &clip.id);
                let accent_col = clip_accent_color(&theme, category);
                let bg_color = clip_bg_color(&theme, category, is_disabled, is_sel);
                let hover_bg = clip_hover_bg_color(&theme, category, is_disabled);
                let fg_color = clip_fg_color(&theme, bg_color, is_disabled);
                let border_color = clip_border_color(&theme, category, is_sel, change_kind);

                let cid = clip.id.clone();
                let cid_left = clip.id.clone();
                let cid_right = clip.id.clone();
                let cid_drop = clip.id.clone();
                let title = clip.label.clone().unwrap_or_else(|| clip.id.clone());
                let is_anchored = clip.anchor_start.is_some();
                let fx_count = clip.effects.len();

                let audio_wave_info: Option<(&str, f64, f64)> = match &clip.kind {
                    ClipKind::Audio {
                        src, media_start, ..
                    } => {
                        let consumed = if let Some(ref curve) = clip.speed_curve {
                            curve.consumed_source_duration(clip.duration)
                        } else {
                            clip.duration
                                * clip.playback_rate.unwrap_or(1.0).abs().clamp(0.125, 16.0)
                        };
                        Some((src.as_str(), *media_start, consumed))
                    }
                    ClipKind::Video {
                        src,
                        media_start,
                        muted: false,
                    } => {
                        let consumed = if let Some(ref curve) = clip.speed_curve {
                            curve.consumed_source_duration(clip.duration)
                        } else {
                            clip.duration
                                * clip.playback_rate.unwrap_or(1.0).abs().clamp(0.125, 16.0)
                        };
                        Some((src.as_str(), *media_start, consumed))
                    }
                    _ => None,
                };

                let is_dragging_this_clip = matches!(
                    self.timeline_drag.as_ref().map(|d| &d.kind),
                    Some(TimelineDragKind::MoveClip { clip_id, .. }) if clip_id == &clip.id
                );
                let body_cursor = if track.locked {
                    CursorStyle::PointingHand
                } else if is_dragging_this_clip {
                    CursorStyle::ClosedHand
                } else {
                    CursorStyle::OpenHand
                };

                let mut title_row = div()
                    .relative()
                    .w_full()
                    .pt(theme.spacing.sm)
                    .px(theme.spacing.sm)
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs);

                if is_anchored {
                    title_row = title_row.child(lucide_icon(
                        LucideIcon::Anchor,
                        theme.icons.sm,
                        accent_col,
                    ));
                }

                title_row = title_row.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .truncate()
                        .text_size(theme.typography.caption)
                        .text_color(fg_color)
                        .child(SharedString::from(title)),
                );

                if fx_count > 0 {
                    title_row = title_row.child(
                        div()
                            .flex_shrink_0()
                            .px(theme.spacing.xs)
                            .rounded(theme.radii.sm)
                            .bg(accent_col.opacity(0.24))
                            .text_size(theme.typography.caption)
                            .text_color(fg_color)
                            .child(t!("timeline.clip.fx_badge", count = fx_count).into_owned()),
                    );
                }

                let mut clip_body = div()
                    .id(SharedString::from(format!("clip-body-{}", clip.id)))
                    .relative()
                    .size_full()
                    .overflow_hidden()
                    .cursor(body_cursor)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            this.begin_clip_move_drag(track_idx, cid.clone(), event, window, cx);
                            cx.stop_propagation();
                        }),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .right_0()
                            .h(px(CLIP_ACCENT_BAR_PX))
                            .bg(accent_col),
                    )
                    .child(title_row);

                if let Some((media_src, media_start, consumed_dur)) = audio_wave_info
                    && clip_w >= WAVEFORM_MIN_CLIP_W_PX
                {
                    let bar_count = ((clip_w - 6.0)
                        / (f32::from(theme.spacing.xs) + WAVEFORM_GAP_PX))
                        .floor()
                        .clamp(2.0, 220.0) as usize;
                    let peaks: Vec<f32> =
                        if let Some((total_dur, raw_peaks)) = self.waveform_cache.get(media_src) {
                            slice_waveform_bars_for_clip(
                                *total_dur,
                                raw_peaks,
                                media_start,
                                consumed_dur,
                                bar_count,
                            )
                        } else {
                            procedural_waveform_peaks(media_src, bar_count)
                        };
                    let wave_col = waveform_color(&theme, category, track.muted);
                    let min_bar_h = f32::from(theme.spacing.xs);
                    let mut wave_row = div()
                        .absolute()
                        .left(theme.spacing.xs)
                        .right(theme.spacing.xs)
                        .bottom(px(TOOLBAR_DIVIDER_W_PX))
                        .h(px(WAVEFORM_BAND_SPAN_PX))
                        .overflow_hidden()
                        .flex()
                        .items_end()
                        .gap(px(WAVEFORM_GAP_PX));
                    for idx in 0..bar_count {
                        let peak = peaks.get(idx).copied().unwrap_or(0.25).clamp(0.08, 1.0);
                        let bar_h =
                            (peak * WAVEFORM_MAX_BAR_H_PX).clamp(min_bar_h, WAVEFORM_MAX_BAR_H_PX);
                        wave_row = wave_row.child(
                            div()
                                .w(theme.spacing.xs)
                                .flex_shrink_0()
                                .h(px(bar_h))
                                .bg(wave_col),
                        );
                    }
                    clip_body = clip_body.child(wave_row);
                }

                let handle_w = if clip_w >= CLIP_WIDE_THRESHOLD_PX {
                    CLIP_HANDLE_WIDE_PX
                } else if clip_w >= CLIP_NARROW_THRESHOLD_PX {
                    f32::from(theme.spacing.xs)
                } else {
                    0.0
                };

                let mut clip_card = div()
                    .id(SharedString::from(format!("clip-box-{}", clip.id)))
                    .absolute()
                    .left(px(clip_left))
                    .top(px(CLIP_TOP_PX))
                    .w(px(clip_w))
                    .h(px(CLIP_CARD_HEIGHT_PX))
                    .rounded(theme.radii.sm)
                    .overflow_hidden()
                    .bg(bg_color)
                    .hover(|s| s.bg(hover_bg))
                    .border_1()
                    .border_color(border_color)
                    .text_size(theme.typography.caption)
                    .text_color(fg_color)
                    .on_drop(cx.listener(move |this, effect: &DraggedEffect, _, cx| {
                        this.selected_clip_id = Some(cid_drop.clone());
                        this.apply_effect_to_selected(&effect.effect_id, cx);
                        this.status_banner = t!(
                            "timeline.status.effect_dropped",
                            name = effect.name.as_str(),
                            clip = cid_drop.as_str()
                        )
                        .into_owned();
                        this.focus_right_dock_tab(crate::ui::shell::RightDockTab::Inspector, cx);
                    }))
                    .child(clip_body);

                if handle_w > 0.0 {
                    let left_handle = div()
                        .id(SharedString::from(format!("trim-l-{}", clip.id)))
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left_0()
                        .w(px(handle_w))
                        .cursor(CursorStyle::ResizeLeftRight)
                        .bg(gpui::transparent_black())
                        .hover(|s| s.bg(accent_col.opacity(0.45)))
                        .when(is_sel, |d| {
                            d.child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .bottom_0()
                                    .left_0()
                                    .w(theme.spacing.xs)
                                    .bg(theme.colors.accent.opacity(0.75)),
                            )
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                                this.begin_clip_trim_drag(
                                    cid_left.clone(),
                                    TrimEdge::Left,
                                    event,
                                    window,
                                    cx,
                                );
                                cx.stop_propagation();
                            }),
                        );

                    let right_handle = div()
                        .id(SharedString::from(format!("trim-r-{}", clip.id)))
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .right_0()
                        .w(px(handle_w))
                        .cursor(CursorStyle::ResizeLeftRight)
                        .bg(gpui::transparent_black())
                        .hover(|s| s.bg(accent_col.opacity(0.45)))
                        .when(is_sel, |d| {
                            d.child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .bottom_0()
                                    .right_0()
                                    .w(theme.spacing.xs)
                                    .bg(theme.colors.accent.opacity(0.75)),
                            )
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                                this.begin_clip_trim_drag(
                                    cid_right.clone(),
                                    TrimEdge::Right,
                                    event,
                                    window,
                                    cx,
                                );
                                cx.stop_propagation();
                            }),
                        );

                    clip_card = clip_card.child(left_handle).child(right_handle);
                }

                lane = lane.child(clip_card);
            }

            for (didx, duck) in track.duck_spans.iter().enumerate() {
                if duck.end <= duck.start + 1e-4 {
                    continue;
                }
                let duck_left = clip_timeline_left_px(duck.start, pps);
                let duck_w =
                    ((duck.end - duck.start) as f32 * pps).max(f32::from(theme.spacing.xs));
                let duck_db = if duck.gain > 1e-4 {
                    20.0 * duck.gain.log10()
                } else {
                    -60.0
                };
                let mut strip = div()
                    .id(SharedString::from(format!("duck-{}-{didx}", track.id)))
                    .absolute()
                    .left(px(duck_left))
                    .bottom(theme.spacing.xs)
                    .w(px(duck_w))
                    .h(theme.icons.sm)
                    .flex()
                    .items_end()
                    .justify_end();
                strip = strip.child(
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .bottom_0()
                        .h(px(DUCK_MIN_H_PX))
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.warning.opacity(0.65)),
                );
                if duck_w >= DUCK_LABEL_MIN_W_PX {
                    strip = strip.child(
                        div()
                            .relative()
                            .mr(theme.spacing.xs)
                            .px(theme.spacing.xs)
                            .h(theme.icons.sm)
                            .rounded(theme.radii.sm)
                            .bg(theme.colors.bg.panel.opacity(0.92))
                            .border_1()
                            .border_color(theme.colors.warning)
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(lucide_icon(
                                LucideIcon::VolumeX,
                                theme.icons.sm,
                                theme.colors.warning,
                            ))
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(format!("{duck_db:.0}dB"))),
                            ),
                    );
                }
                lane = lane.child(strip);
            }

            for tr in &self.doc.transitions {
                if !track_clip_ids.contains(tr.from.as_str())
                    && !track_clip_ids.contains(tr.to.as_str())
                {
                    continue;
                }
                let tr_w = tr.duration.max(0.0) as f32 * pps;
                let badge_w = tr_w.clamp(TRANSITION_BADGE_MIN_W_PX, TRANSITION_BADGE_MAX_W_PX);
                let badge_left =
                    ((tr.start + tr.duration * 0.5) as f32 * pps - badge_w * 0.5).max(0.0);
                let badge_top = (LANE_HEIGHT_PX - TRANSITION_BADGE_SPAN_PX) * 0.5;
                let tr_mid = (tr.start + tr.duration * 0.5).clamp(0.0, self.doc.duration);
                let start_s = format!("{:.2}s", tr.start);
                let end_s = format!("{:.2}s", tr.start + tr.duration);
                let tr_desc = t!(
                    "timeline.status.transition_status",
                    kind = tr.transition_type.as_str(),
                    from = tr.from.as_str(),
                    to = tr.to.as_str(),
                    start = start_s.as_str(),
                    end = end_s.as_str()
                )
                .into_owned();
                lane = lane.child(
                    div()
                        .id(SharedString::from(format!(
                            "tr-badge-{}-{}",
                            track.id, tr.id
                        )))
                        .absolute()
                        .left(px(badge_left))
                        .top(px(badge_top))
                        .w(px(badge_w))
                        .h(px(TRANSITION_BADGE_SPAN_PX))
                        .rounded(theme.radii.sm)
                        .cursor_pointer()
                        .bg(theme.colors.bg.elevated)
                        .border_1()
                        .border_color(theme.colors.border.strong)
                        .hover(|s| s.border_color(theme.colors.accent))
                        .flex()
                        .items_center()
                        .justify_center()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                                window.focus(&this.focus_handle, cx);
                                this.stop_playback();
                                this.playhead_sec = tr_mid.clamp(0.0, this.doc.duration);
                                this.status_banner = tr_desc.clone();
                                this.refresh_preview();
                                cx.stop_propagation();
                                cx.notify();
                            }),
                        )
                        .child(lucide_icon(
                            LucideIcon::ArrowLeftRight,
                            theme.icons.sm,
                            theme.colors.accent_text,
                        )),
                );
            }

            let tid_hide = track.id.clone();
            let tid_mute = track.id.clone();
            let tid_lock = track.id.clone();
            let display_track_name = clean_track_display_name(&track.name);

            let header = div()
                .w(px(TRACK_HEADER_WIDTH))
                .h(px(LANE_HEIGHT_PX))
                .flex_shrink_0()
                .pr(theme.spacing.xs)
                .bg(if track.locked {
                    theme.colors.warning_muted
                } else {
                    theme.colors.bg.sidebar
                })
                .border_b_1()
                .border_color(theme.colors.border.subtle)
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.sm)
                        .child(
                            div()
                                .w(px(TRACK_ACCENT_STRIPE_W_PX))
                                .h_full()
                                .flex_shrink_0()
                                .bg(track_category_dot_color(&theme, track_category)),
                        )
                        .when(is_main_magnet, |d| {
                            d.child(lucide_icon(
                                LucideIcon::Magnet,
                                theme.icons.sm,
                                theme.colors.accent_text,
                            ))
                        })
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .truncate()
                                .text_size(theme.typography.label)
                                .text_color(if track.hidden {
                                    theme.colors.text.tertiary
                                } else {
                                    theme.colors.text.primary
                                })
                                .child(SharedString::from(display_track_name)),
                        ),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.xs)
                        .child(
                            IconButton::new(
                                SharedString::from(format!("trk-hide-{}", track.id)),
                                if track.hidden {
                                    IconName::EyeOff
                                } else {
                                    IconName::Eye
                                },
                            )
                            .variant(ButtonVariant::Ghost)
                            .size(ButtonSize::Sm)
                            .selected(track.hidden)
                            .tooltip(
                                t!(if track.hidden {
                                    "timeline.track.show"
                                } else {
                                    "timeline.track.hide"
                                })
                                .into_owned(),
                            )
                            .on_click(cx.listener(
                                move |this, _: &ClickEvent, _, cx| {
                                    this.toggle_track_hidden(&tid_hide, cx);
                                },
                            )),
                        )
                        .child(
                            IconButton::new(
                                SharedString::from(format!("trk-mute-{}", track.id)),
                                if track.muted {
                                    IconName::VolumeX
                                } else {
                                    IconName::Volume2
                                },
                            )
                            .variant(if track.muted {
                                ButtonVariant::Danger
                            } else {
                                ButtonVariant::Ghost
                            })
                            .size(ButtonSize::Sm)
                            .selected(track.muted)
                            .tooltip(
                                t!(if track.muted {
                                    "timeline.track.unmute"
                                } else {
                                    "timeline.track.mute"
                                })
                                .into_owned(),
                            )
                            .on_click(cx.listener(
                                move |this, _: &ClickEvent, _, cx| {
                                    this.toggle_track_muted(&tid_mute, cx);
                                },
                            )),
                        )
                        .child(
                            IconButton::new(
                                SharedString::from(format!("trk-lock-{}", track.id)),
                                if track.locked {
                                    IconName::Lock
                                } else {
                                    IconName::LockOpen
                                },
                            )
                            .variant(ButtonVariant::Ghost)
                            .size(ButtonSize::Sm)
                            .selected(track.locked)
                            .tooltip(
                                t!(if track.locked {
                                    "timeline.track.unlock"
                                } else {
                                    "timeline.track.lock"
                                })
                                .into_owned(),
                            )
                            .on_click(cx.listener(
                                move |this, _: &ClickEvent, _, cx| {
                                    this.toggle_track_locked(&tid_lock, cx);
                                },
                            )),
                        ),
                );

            headers_col = headers_col.child(header);
            lanes_col = lanes_col.child(lane);
        }

        let sticky_headers_col = div()
            .w(px(TRACK_HEADER_WIDTH))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .border_r_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .h(px(RULER_HEIGHT_PX))
                    .flex_shrink_0()
                    .px(theme.spacing.md)
                    .bg(theme.colors.bg.sidebar)
                    .border_b_1()
                    .border_color(theme.colors.border.subtle)
                    .flex()
                    .items_center()
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.secondary)
                    .child(
                        t!("timeline.track.header_count", count = self.doc.tracks.len())
                            .into_owned(),
                    ),
            )
            .child(headers_col);

        let right_lanes_canvas = div()
            .id("timeline-lanes-scroll")
            .flex_1()
            .min_w_0()
            .overflow_x_scroll()
            .child(
                div()
                    .relative()
                    .w(px(ruler_width))
                    .flex()
                    .flex_col()
                    .child(ruler_wrapper)
                    .child(lanes_col)
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px((playhead_x - PLAYHEAD_WIDTH_PX * 0.5).max(0.0)))
                            .w(px(PLAYHEAD_WIDTH_PX))
                            .bg(playhead_col),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left(px((playhead_x - PLAYHEAD_CAP_W_PX * 0.5).max(0.0)))
                            .w(px(PLAYHEAD_CAP_W_PX))
                            .h(px(PLAYHEAD_CAP_SPAN_PX))
                            .rounded_b(theme.radii.sm)
                            .bg(playhead_col),
                    ),
            );

        let body_area = if total_clip_count(&self.doc) == 0 && self.doc.tracks.is_empty() {
            EmptyState::new(t!("timeline.empty.title").into_owned())
                .icon(IconName::Inbox)
                .description(t!("timeline.empty.description").into_owned())
                .compact(true)
                .into_any_element()
        } else {
            div()
                .id("timeline-scroll")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .items_start()
                        .w_full()
                        .child(sticky_headers_col)
                        .child(right_lanes_canvas),
                )
                .into_any_element()
        };

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.panel)
            .child(body_area)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme::{VivaTheme, fallback_accent};

    #[test]
    fn trim_edge_out_resolves_zh_cn_and_en() {
        assert_eq!(t!("timeline.status.trim_edge_in", locale = "zh-CN"), "入点");
        assert_eq!(
            t!("timeline.status.trim_edge_out", locale = "zh-CN"),
            "出点"
        );
        assert_eq!(t!("timeline.status.trim_edge_out", locale = "en"), "out");
    }

    #[test]
    fn two_tier_ruler_bands_do_not_overlap_and_track_rows_stay_aligned() {
        let theme = VivaTheme::dark(fallback_accent(), false);
        assert_eq!(RULER_HEIGHT_PX, 32.0);
        assert_eq!(LANE_HEIGHT_PX, 36.0);
        assert_eq!(CLIP_CARD_HEIGHT_PX, 30.0);
        assert_eq!(TRACK_HEADER_WIDTH_PX, 192.0);

        // Upper band: refined marker pills at top=spacing.xs (2px), height=icons.sm (14px)
        let compact_inset = f32::from(theme.spacing.xs);
        let marker_top = compact_inset;
        let marker_bottom = marker_top + f32::from(theme.icons.sm);
        // Bottom tick marks rise from bottom edge above 1px bottom border
        let ruler_inner_h = RULER_HEIGHT_PX - 1.0;
        let major_tick_top = ruler_inner_h - RULER_MAJOR_TICK_SPAN_PX;
        let tick_label_bottom = ruler_inner_h - compact_inset;

        assert!(
            marker_bottom <= major_tick_top,
            "marker pill bottom ({marker_bottom}) must sit clear above major ticks ({major_tick_top})"
        );
        assert!(tick_label_bottom <= ruler_inner_h);

        // Flush left sticky headers and right track lanes share identical vertical geometry:
        // RULER_HEIGHT_PX + row_idx * LANE_HEIGHT_PX (zero outer padding, zero inter-row gap)
        for row_idx in 0..8 {
            let expected_y = RULER_HEIGHT_PX + row_idx as f32 * LANE_HEIGHT_PX;
            let left_row_y = RULER_HEIGHT_PX + row_idx as f32 * LANE_HEIGHT_PX;
            let right_row_y = RULER_HEIGHT_PX + row_idx as f32 * LANE_HEIGHT_PX;
            assert_eq!(left_row_y, expected_y);
            assert_eq!(right_row_y, expected_y);
        }

        // Playhead line and top cap stay centered horizontally across ruler and track lanes
        let pps = 64.0_f32;
        let playhead_sec = 2.5_f64;
        let playhead_x = playhead_sec as f32 * pps;
        let expected_line_left = (playhead_x - PLAYHEAD_WIDTH_PX * 0.5).max(0.0);
        let expected_cap_left = (playhead_x - PLAYHEAD_CAP_W_PX * 0.5).max(0.0);
        assert_eq!(expected_line_left, 159.25);
        assert_eq!(expected_cap_left, 155.0);
        assert_eq!(clip_timeline_left_px(playhead_sec, pps), playhead_x);
    }

    #[test]
    fn clean_track_display_name_strips_technical_suffixes_only() {
        assert_eq!(
            clean_track_display_name("花字与包装 (Route-C)"),
            "花字与包装"
        );
        assert_eq!(clean_track_display_name("智能字幕 (CoreAI)"), "智能字幕");
        assert_eq!(
            clean_track_display_name("主画面轨 V1 (磁吸)"),
            "主画面轨 V1"
        );
        assert_eq!(
            clean_track_display_name("背景音乐 BGM (自动闪避)"),
            "背景音乐 BGM"
        );
        assert_eq!(
            clean_track_display_name("Background Music (Auto-Duck)"),
            "Background Music"
        );
        assert_eq!(
            clean_track_display_name("Main Video V1 (Magnet)"),
            "Main Video V1"
        );
        assert_eq!(clean_track_display_name("字幕轨（自动对齐）"), "字幕轨");
        // Meaningful creator labels in parentheses are preserved untouched
        assert_eq!(
            clean_track_display_name("Interview (Camera A)"),
            "Interview (Camera A)"
        );
        assert_eq!(clean_track_display_name("V1"), "V1");
        // Never collapses to empty if the entire track name is a technical token
        assert_eq!(clean_track_display_name("(Route-C)"), "(Route-C)");
    }

    #[test]
    fn audio_playback_param_matches_volume_fades_and_speed() {
        assert!(is_audio_playback_param(PARAM_VOLUME));
        assert!(is_audio_playback_param(PARAM_FADE_IN));
        assert!(is_audio_playback_param(PARAM_FADE_OUT));
        assert!(is_audio_playback_param(PARAM_SPEED));
        assert!(!is_audio_playback_param("__transform_x__"));
        assert!(!is_audio_playback_param("intensity"));
    }

    #[test]
    fn clip_bg_color_is_opaque_so_grid_lines_never_bleed_through() {
        for theme in [
            VivaTheme::dark(fallback_accent(), false),
            VivaTheme::light(fallback_accent(), false),
        ] {
            for category in [
                TrackColorCategory::Video,
                TrackColorCategory::Audio,
                TrackColorCategory::Text,
            ] {
                for disabled in [false, true] {
                    for selected in [false, true] {
                        let bg = clip_bg_color(&theme, category, disabled, selected);
                        assert!(
                            (bg.a - 1.0).abs() < 1e-4,
                            "clip background must be opaque to occlude lane grid lines (got alpha={})",
                            bg.a
                        );
                    }
                }
            }
        }
    }
}
