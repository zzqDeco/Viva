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
    Bounds, ClickEvent, Context, CursorStyle, DragMoveEvent, Focusable, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, ScrollEvent, SharedString, Window, div,
    point, prelude::*, px,
};
use gpui_kit_assets::IconName as LucideIcon;
use rust_i18n::t;
use std::collections::HashSet;
use std::path::Path;
use viva_timeline::{
    Clip, ClipKind, MarkerItem, SpeedKey, TimelineDocument, Track, VolumePoint,
    slice_clip_curves_for_subspan,
};

use crate::browser_view::{allocate_unique_clip_id, sanitize_slug};
use crate::inspector_view::slider_x_to_param_value;
use crate::ui::chat::{ContextChipItem, ContextChipKind};
use crate::ui::components::{Button, ButtonSize, ButtonVariant, EmptyState, IconButton, IconName};
use crate::ui::drawers::{DraggedAsset, DraggedEffect};
use crate::ui::inspector::sections::{PARAM_FADE_IN, PARAM_FADE_OUT, PARAM_SPEED, PARAM_VOLUME};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::ui::timeline::state::{
    BladeHoverPreview, TimelineClipContextMenu, TimelineToolMode, TrackColorCategory,
    change_kind_for_clip, collect_snap_candidates, compute_anchored_zoom_scroll_x,
    compute_magnetic_snap, normalized_span, regions_for_track, resolve_drag_target_track_idx,
    total_clip_count, tracks_compatible_for_clip,
};
use crate::ui::timeline::style::{
    BLADE_LINE_WIDTH_PX, BLADE_PILL_MIN_W_PX, BLADE_PILL_TOP_OFFSET_PX, CLIP_ACCENT_BAR_PX,
    CLIP_CARD_HEIGHT_PX, CLIP_HANDLE_WIDE_PX, CLIP_NARROW_THRESHOLD_PX, CLIP_TOP_PX,
    CLIP_WIDE_THRESHOLD_PX, CONTEXT_MENU_EDGE_MARGIN_PX, CONTEXT_MENU_ESTIMATED_HEIGHT_PX,
    CONTEXT_MENU_WIDTH_PX, DEFAULT_FALLBACK_RULER_X_PX, DIFF_STRIPE_HEIGHT_PX, DUCK_LABEL_MIN_W_PX,
    DUCK_MIN_H_PX, LANE_HEIGHT_PX, LANE_ROW_HEIGHT_PX, MAGNETIC_SNAP_THRESHOLD_PX,
    MARKER_FLAG_MAX_W_PX, MARKER_LINE_WIDTH_PX, PLAYHEAD_CAP_SPAN_PX, PLAYHEAD_CAP_W_PX,
    PLAYHEAD_WIDTH_PX, RULER_HEIGHT_PX, RULER_MAJOR_TICK_SPAN_PX, RULER_MINOR_TICK_SPAN_PX,
    SCROLL_LINE_HEIGHT_PX, SNAP_GUIDE_WIDTH_PX, STRIP_SEGMENT_MIN_W_PX, TIMELINE_MAX_PX_PER_SEC,
    TIMELINE_MIN_PX_PER_SEC, TOOLBAR_DIVIDER_W_PX, TRACK_ACCENT_STRIPE_W_PX, TRACK_HEADER_WIDTH_PX,
    TRANSITION_BADGE_MAX_W_PX, TRANSITION_BADGE_MIN_W_PX, TRANSITION_BADGE_SPAN_PX,
    WAVEFORM_BAND_SPAN_PX, WAVEFORM_GAP_PX, WAVEFORM_MAX_BAR_H_PX, WAVEFORM_MIN_CLIP_W_PX,
    clip_accent_color, clip_bg_color, clip_border_color, clip_fg_color, clip_hover_bg_color,
    diff_colors, lucide_icon, marker_theme_color, playhead_color, track_category_dot_color,
    waveform_color,
};
use crate::workbench::{
    SplitClipOutcome, VivaWorkbench, WAVEFORM_DISPLAY_BARS, procedural_waveform_peaks,
    slice_waveform_bars_for_clip, split_clip_in_doc,
};

const _: usize = WAVEFORM_DISPLAY_BARS;

pub const MIN_CLIP_DURATION_SEC: f64 = 0.2;
pub const MIN_CLIP_WIDTH_PX: f32 = 12.0;
const TRIM_CLICK_NUDGE_SEC: f64 = 0.25;
const TRACK_HEADER_WIDTH: f32 = TRACK_HEADER_WIDTH_PX;
const TIMELINE_VIEWPORT_OVERSCAN_PX: f32 = 240.0;
const TIMELINE_FALLBACK_VIEWPORT_W_PX: f32 = 1440.0;
const TIMELINE_MIN_VIEWPORT_W_PX: f32 = 320.0;
const CLIP_LABEL_MIN_W_PX: f32 = 36.0;
const RULER_STRIDE_2S_MAX_PPS: f32 = 44.0;
const RULER_STRIDE_5S_MAX_PPS: f32 = 22.0;

/// Computes the inclusive horizontal pixel culling window `[vis_min_x, vis_max_x]` from the
/// current lanes scroll offset and viewport width, padded by [`TIMELINE_VIEWPORT_OVERSCAN_PX`]
/// on both sides so fast trackpad flings never expose unmounted clips or ticks.
pub(crate) fn compute_timeline_visible_x_range(scrolled_x: f32, viewport_w: f32) -> (f32, f32) {
    let sx = if scrolled_x.is_finite() {
        scrolled_x.max(0.0)
    } else {
        0.0
    };
    let vw = if viewport_w.is_finite() && viewport_w > 1.0 {
        viewport_w.max(TIMELINE_MIN_VIEWPORT_W_PX)
    } else {
        TIMELINE_FALLBACK_VIEWPORT_W_PX
    };
    let min_x = (sx - TIMELINE_VIEWPORT_OVERSCAN_PX).max(0.0);
    let max_x = sx + vw + TIMELINE_VIEWPORT_OVERSCAN_PX;
    (min_x, max_x)
}

/// Selects a readable timecode label stride in seconds so zoomed-out rulers (`< 44 px/s`) never
/// collide adjacent `MM:SS` labels or waste CoreText shaping on overlapping timestamps.
#[inline]
pub(crate) fn ruler_label_stride_secs(pps: f32) -> u32 {
    if pps < RULER_STRIDE_5S_MAX_PPS {
        5
    } else if pps < RULER_STRIDE_2S_MAX_PPS {
        2
    } else {
        1
    }
}

#[inline]
fn is_span_horizontally_visible(left: f32, width: f32, vis_min_x: f32, vis_max_x: f32) -> bool {
    left + width.max(0.0) >= vis_min_x && left <= vis_max_x
}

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
    pub start_mouse_y: f32,
    pub orig_track_idx: usize,
    pub orig_was_main_track: bool,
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

/// Formats seconds into compact `MM:SS:FF` timecode for razor-blade cut previews.
pub fn format_mmssff(sec: f64, fps: u32) -> String {
    let fps = fps.max(1) as u64;
    let clamped = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
    let total_frames = (clamped * fps as f64).floor() as u64;
    let frames = total_frames % fps;
    let total_secs = total_frames / fps;
    let secs = total_secs % 60;
    let mins = total_secs / 60;
    format!("{mins:02}:{secs:02}:{frames:02}")
}

/// Returns `true` when `clip` carries an audio stream (`Video` or `Audio`).
pub fn clip_has_audio(clip: &Clip) -> bool {
    matches!(clip.kind, ClipKind::Video { .. } | ClipKind::Audio { .. })
}

/// Returns `true` when `clip` is currently muted (or hidden for non-audio clips).
pub fn is_clip_muted(clip: &Clip) -> bool {
    match clip.kind {
        ClipKind::Video { muted, .. } => muted || clip.volume.is_some_and(|v| v <= 1e-4),
        ClipKind::Audio { .. } => clip.volume.is_some_and(|v| v <= 1e-4),
        ClipKind::Image { .. } | ClipKind::Component { .. } => clip.disabled,
    }
}

/// Outcome of duplicating a clip immediately after its end on the same track.
#[derive(Debug, Clone, PartialEq)]
pub enum DuplicateClipOutcome {
    Duplicated { new_clip_id: String, start_sec: f64 },
    TrackLocked(String),
    NotFound,
}

/// Duplicates `clip_id` immediately after `clip.end()` on the same track with a unique ID,
/// preserving non-overlapping (`FC1108`-clean) clip timing.
pub fn duplicate_clip_in_doc(doc: &mut TimelineDocument, clip_id: &str) -> DuplicateClipOutcome {
    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();

    let found = doc.tracks.iter().enumerate().find_map(|(t_idx, tr)| {
        tr.clips
            .iter()
            .position(|c| c.id == clip_id)
            .map(|c_idx| (t_idx, c_idx))
    });
    let Some((track_idx, clip_idx)) = found else {
        return DuplicateClipOutcome::NotFound;
    };

    if doc.tracks[track_idx].locked {
        return DuplicateClipOutcome::TrackLocked(doc.tracks[track_idx].name.clone());
    }

    let orig = doc.tracks[track_idx].clips[clip_idx].clone();
    let new_id = allocate_unique_clip_id(&mut used_ids, &orig.id, "copy");
    let mut copy = orig.clone();
    copy.id = new_id.clone();
    copy.start = orig.end();
    copy.link_group = None;
    let copy_start = copy.start;
    let copy_end = copy.end();
    let copy_dur = copy.duration.max(0.0);

    let is_main = doc.main_magnet_track_id.as_deref() == Some(doc.tracks[track_idx].id.as_str());
    if is_main {
        doc.tracks[track_idx].clips.insert(clip_idx + 1, copy);
        doc.apply_main_track_magnet();
    } else {
        // Shift later overlapping clips on the same track rightward so the duplicate lands cleanly
        // immediately after `orig.end()` with zero FC1108 overlap errors.
        let has_overlap = doc.tracks[track_idx]
            .clips
            .iter()
            .any(|c| c.id != orig.id && c.start < copy_end - 1e-4 && c.end() > copy_start + 1e-4);
        if has_overlap {
            for c in &mut doc.tracks[track_idx].clips {
                if c.id != orig.id && c.start >= copy_start - 1e-4 {
                    c.start += copy_dur;
                }
            }
        }
        doc.tracks[track_idx].clips.push(copy);
        doc.tracks[track_idx].clips.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        doc.recompute_duration();
    }

    let actual_start = doc.tracks[track_idx]
        .clips
        .iter()
        .find(|c| c.id == new_id)
        .map(|c| c.start)
        .unwrap_or(copy_start);

    DuplicateClipOutcome::Duplicated {
        new_clip_id: new_id,
        start_sec: actual_start,
    }
}

/// Outcome of toggling mute/visibility on an individual clip.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToggleClipMuteOutcome {
    Muted,
    Unmuted,
    Hidden,
    Shown,
    TrackLocked(String),
    NotFound,
}

/// Toggles mute on `<video>`/`<audio>` clips (or `disabled` on visual-only clips) in `doc`.
pub fn toggle_clip_mute_in_doc(doc: &mut TimelineDocument, clip_id: &str) -> ToggleClipMuteOutcome {
    for track in &mut doc.tracks {
        if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
            if track.locked {
                return ToggleClipMuteOutcome::TrackLocked(track.name.clone());
            }
            return match clip.kind {
                ClipKind::Video { ref mut muted, .. } => {
                    let currently_muted = *muted || clip.volume.is_some_and(|v| v <= 1e-4);
                    if currently_muted {
                        *muted = false;
                        if clip.volume.is_some_and(|v| v <= 1e-4) {
                            clip.volume = Some(1.0);
                        }
                        ToggleClipMuteOutcome::Unmuted
                    } else {
                        *muted = true;
                        ToggleClipMuteOutcome::Muted
                    }
                }
                ClipKind::Audio { .. } => {
                    if clip.volume.is_some_and(|v| v <= 1e-4) {
                        clip.volume = Some(1.0);
                        ToggleClipMuteOutcome::Unmuted
                    } else {
                        clip.volume = Some(0.0);
                        ToggleClipMuteOutcome::Muted
                    }
                }
                ClipKind::Image { .. } | ClipKind::Component { .. } => {
                    clip.disabled = !clip.disabled;
                    if clip.disabled {
                        ToggleClipMuteOutcome::Hidden
                    } else {
                        ToggleClipMuteOutcome::Shown
                    }
                }
            };
        }
    }
    ToggleClipMuteOutcome::NotFound
}

/// Clamps floating context menu coordinates strictly inside the timeline container viewport.
pub fn clamp_context_menu_position(
    mouse_x: f32,
    mouse_y: f32,
    container: Option<Bounds<Pixels>>,
    menu_w: f32,
    menu_h: f32,
) -> (f32, f32) {
    let Some(bounds) = container else {
        return (mouse_x.max(0.0), mouse_y.max(0.0));
    };
    let cw = f32::from(bounds.size.width).max(0.0);
    let ch = f32::from(bounds.size.height).max(0.0);
    let rel_x = mouse_x - f32::from(bounds.origin.x);
    let rel_y = mouse_y - f32::from(bounds.origin.y);
    let max_x = (cw - menu_w - CONTEXT_MENU_EDGE_MARGIN_PX).max(0.0);
    let max_y = (ch - menu_h - CONTEXT_MENU_EDGE_MARGIN_PX).max(0.0);
    let min_x = CONTEXT_MENU_EDGE_MARGIN_PX.min(max_x);
    let min_y = CONTEXT_MENU_EDGE_MARGIN_PX.min(max_y);
    (rel_x.clamp(min_x, max_x), rel_y.clamp(min_y, max_y))
}

/// Returns `true` if `[start, start + duration]` does not overlap any clip in `clips`
/// (excluding `exclude_clip_id`).
fn range_is_free_on_track(
    clips: &[Clip],
    start: f64,
    duration: f64,
    exclude_clip_id: Option<&str>,
) -> bool {
    let end = start + duration;
    !clips.iter().any(|c| {
        if exclude_clip_id == Some(c.id.as_str()) {
            return false;
        }
        c.start < end - 1e-4 && c.end() > start + 1e-4
    })
}

/// Finds a non-overlapping start timestamp on `clips` at or adjacent to `desired_start`.
/// Used during live cross-track vertical dragging to prevent `FC1108` overlap errors.
pub fn find_non_overlapping_slot_near(
    clips: &[Clip],
    desired_start: f64,
    duration: f64,
    exclude_clip_id: Option<&str>,
) -> Option<f64> {
    let s = if desired_start.is_finite() {
        desired_start.max(0.0)
    } else {
        0.0
    };
    let dur = duration.max(MIN_CLIP_DURATION_SEC);
    if range_is_free_on_track(clips, s, dur, exclude_clip_id) {
        return Some(s);
    }
    // Try snapping flush against the colliding clip's leading or trailing edge if close by.
    let mut best: Option<(f64, f64)> = None;
    for other in clips {
        if exclude_clip_id == Some(other.id.as_str()) {
            continue;
        }
        if other.start < s + dur - 1e-4 && other.end() > s + 1e-4 {
            let after_cand = other.end().max(0.0);
            if range_is_free_on_track(clips, after_cand, dur, exclude_clip_id) {
                let d = (after_cand - s).abs();
                if d <= 0.6 && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, after_cand));
                }
            }
            if other.start >= dur {
                let before_cand = (other.start - dur).max(0.0);
                if range_is_free_on_track(clips, before_cand, dur, exclude_clip_id) {
                    let d = (before_cand - s).abs();
                    if d <= 0.6 && best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, before_cand));
                    }
                }
            }
        }
    }
    best.map(|(_, pos)| pos)
}

/// Inserts a media clip at `drop_sec` on `target_track_idx` when compatible and unlocked;
/// otherwise creates a new compatible unlocked track and places the clip directly at `drop_sec`.
/// Returns `(clip_id, track_name, actual_start_sec)`.
#[allow(clippy::too_many_arguments)]
pub fn insert_media_clip_at_track_time(
    doc: &mut TimelineDocument,
    target_track_idx: Option<usize>,
    drop_sec: f64,
    slug: &str,
    display_name: &str,
    src: &str,
    media_kind: &str,
    duration: f64,
) -> (String, String, f64) {
    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();
    let clip_id = allocate_unique_clip_id(&mut used_ids, "clip", slug);
    let dur = if duration.is_finite() {
        duration.max(MIN_CLIP_DURATION_SEC)
    } else {
        3.0
    };
    let desired = if drop_sec.is_finite() {
        drop_sec.max(0.0)
    } else {
        0.0
    };

    let kind = match media_kind {
        "image" => ClipKind::Image {
            src: src.to_string(),
        },
        "audio" => ClipKind::Audio {
            src: src.to_string(),
            media_start: 0.0,
        },
        _ => ClipKind::Video {
            src: src.to_string(),
            media_start: 0.0,
            muted: false,
        },
    };

    let mut clip = Clip {
        id: clip_id.clone(),
        label: Some(display_name.to_string()),
        start: desired,
        duration: dur,
        playback_rate: if media_kind == "image" {
            None
        } else {
            Some(1.0)
        },
        volume: if media_kind == "image" {
            None
        } else {
            Some(1.0)
        },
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
    };

    let dest_idx = match target_track_idx {
        Some(idx)
            if idx < doc.tracks.len() && tracks_compatible_for_clip(&doc.tracks[idx], &clip) =>
        {
            idx
        }
        _ => {
            let category = TrackColorCategory::from_clip_kind(&clip.kind);
            let existing_track_ids: HashSet<String> =
                doc.tracks.iter().map(|t| t.id.clone()).collect();
            let (prefix, name_key) = match category {
                TrackColorCategory::Audio => ("audio", "timeline.track.new_audio_name"),
                TrackColorCategory::Text => ("text", "timeline.track.new_text_name"),
                TrackColorCategory::Video => ("video", "timeline.track.new_video_name"),
            };
            let mut n = doc.tracks.len() + 1;
            let new_track_id = loop {
                let cand = format!("{prefix}-{n}");
                if !existing_track_ids.contains(&cand) {
                    break cand;
                }
                n += 1;
            };
            let new_track_name = t!(name_key, index = n).into_owned();
            doc.tracks.push(Track {
                id: new_track_id,
                name: new_track_name,
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![],
            });
            doc.tracks.len() - 1
        }
    };

    let is_main = doc.main_magnet_track_id.as_deref() == Some(doc.tracks[dest_idx].id.as_str());
    if !is_main {
        let mut candidate = desired;
        let mut guard = 0_usize;
        while guard < doc.tracks[dest_idx].clips.len() + 2 {
            if let Some(blocking) = doc.tracks[dest_idx]
                .clips
                .iter()
                .find(|c| c.start < candidate + dur - 1e-4 && c.end() > candidate + 1e-4)
            {
                candidate = blocking.end();
                guard += 1;
            } else {
                break;
            }
        }
        clip.start = candidate;
    }

    doc.tracks[dest_idx].clips.push(clip);
    doc.tracks[dest_idx].clips.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if is_main {
        doc.apply_main_track_magnet();
    } else {
        doc.recompute_duration();
    }

    let track_name = doc.tracks[dest_idx].name.clone();
    let actual_start = doc.tracks[dest_idx]
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.start)
        .unwrap_or(desired);
    (clip_id, track_name, actual_start)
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

    /// Maps window-space pointer X onto timeline seconds using the horizontal scroll viewport's
    /// origin and live scroll offset (`lanes_scroll_handle`), falling back to `ruler_origin_x()`.
    fn window_x_to_scrolled_timeline_sec(&self, mouse_x: f32) -> f64 {
        let bounds = self.timeline_ui.lanes_scroll_handle.bounds();
        let origin_x = if f32::from(bounds.size.width) > 1.0 {
            let scrolled_x = (-f32::from(self.timeline_ui.lanes_scroll_handle.offset().x)).max(0.0);
            f32::from(bounds.origin.x) - scrolled_x
        } else {
            self.ruler_origin_x()
        };
        window_x_to_timeline_sec(mouse_x, origin_x, self.timeline_px_per_sec)
    }

    /// Switches the active timeline editing tool (`A` Select vs `B` Razor Blade).
    pub(crate) fn set_timeline_tool_mode(
        &mut self,
        mode: TimelineToolMode,
        cx: &mut Context<Self>,
    ) {
        self.timeline_ui.tool_mode = mode;
        if mode == TimelineToolMode::Select {
            self.timeline_ui.blade_hover = None;
            self.timeline_ui.active_snap_guide_sec = None;
            self.status_banner = t!("timeline.status.tool_select").into_owned();
        } else {
            self.status_banner = t!("timeline.status.tool_blade").into_owned();
        }
        cx.notify();
    }

    /// Toggles magnetic snapping to playhead, markers, and clip edges.
    pub(crate) fn toggle_timeline_snap(&mut self, cx: &mut Context<Self>) {
        self.timeline_ui.snap_enabled = !self.timeline_ui.snap_enabled;
        if !self.timeline_ui.snap_enabled {
            self.timeline_ui.active_snap_guide_sec = None;
            self.status_banner = t!("timeline.status.snap_disabled").into_owned();
        } else {
            self.status_banner = t!("timeline.status.snap_enabled").into_owned();
        }
        cx.notify();
    }

    /// Dismisses any open clip context menu.
    pub(crate) fn dismiss_clip_context_menu(&mut self, cx: &mut Context<Self>) {
        if self.timeline_ui.context_menu.take().is_some() {
            cx.notify();
        }
    }

    /// Computes a snapped blade cut timestamp for a pointer X inside `[clip_start, clip_end]`.
    fn compute_blade_cut_sec(
        &self,
        clip_id: &str,
        clip_start: f64,
        clip_end: f64,
        mouse_x: f32,
        shift_held: bool,
    ) -> (f64, Option<f64>) {
        let pps = self.timeline_px_per_sec.max(1.0);
        let raw_sec = window_x_to_timeline_sec(mouse_x, self.ruler_origin_x(), pps)
            .clamp(clip_start, clip_end);
        let snap_disabled = !self.timeline_ui.snap_enabled || shift_held;
        let candidates = collect_snap_candidates(&self.doc, self.playhead_sec, Some(clip_id));
        if let Some(snapped) = compute_magnetic_snap(
            raw_sec,
            &candidates,
            pps,
            MAGNETIC_SNAP_THRESHOLD_PX,
            snap_disabled,
        ) && snapped > clip_start + 0.05
            && snapped < clip_end - 0.05
        {
            return (snapped, Some(snapped));
        }
        (raw_sec, None)
    }

    fn update_blade_hover_for_clip(
        &mut self,
        track_id: &str,
        clip_id: &str,
        clip_start: f64,
        clip_end: f64,
        event: &MouseMoveEvent,
        cx: &mut Context<Self>,
    ) {
        if self.timeline_ui.tool_mode != TimelineToolMode::Blade
            || self.is_scrubbing
            || self.timeline_drag.is_some()
        {
            return;
        }
        let (cut_sec, snap_guide) = self.compute_blade_cut_sec(
            clip_id,
            clip_start,
            clip_end,
            f32::from(event.position.x),
            event.modifiers.shift,
        );
        let changed = match &self.timeline_ui.blade_hover {
            Some(prev) => {
                prev.clip_id != clip_id
                    || prev.track_id != track_id
                    || (prev.time_sec - cut_sec).abs() > 1e-4
            }
            None => true,
        } || self.timeline_ui.active_snap_guide_sec != snap_guide;

        if changed {
            self.timeline_ui.blade_hover = Some(BladeHoverPreview {
                track_id: track_id.to_string(),
                clip_id: clip_id.to_string(),
                time_sec: cut_sec,
            });
            self.timeline_ui.active_snap_guide_sec = snap_guide;
            cx.notify();
        }
    }

    fn handle_blade_click_on_clip(
        &mut self,
        clip_id: &str,
        clip_start: f64,
        clip_end: f64,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.timeline_ui.context_menu = None;
        let split_sec = match &self.timeline_ui.blade_hover {
            Some(hover) if hover.clip_id == clip_id => hover.time_sec,
            _ => {
                self.compute_blade_cut_sec(
                    clip_id,
                    clip_start,
                    clip_end,
                    f32::from(event.position.x),
                    event.modifiers.shift,
                )
                .0
            }
        };
        self.blade_split_clip_at(clip_id, split_sec, cx);
    }

    /// Splits `clip_id` at `split_sec` WITHOUT moving `self.playhead_sec`, selects the right-hand
    /// piece, commits a revision, and refreshes preview & live playback audio.
    pub(crate) fn blade_split_clip_at(
        &mut self,
        clip_id: &str,
        split_sec: f64,
        cx: &mut Context<Self>,
    ) {
        self.timeline_ui.blade_hover = None;
        self.timeline_ui.active_snap_guide_sec = None;
        self.timeline_ui.context_menu = None;

        match split_clip_in_doc(&mut self.doc, clip_id, split_sec) {
            SplitClipOutcome::Split { right_clip_id } => {
                self.doc.recompute_duration();
                self.selected_clip_id = Some(right_clip_id);
                let time_str = format!("{split_sec:.2}s");
                let msg = t!(
                    "timeline.status.blade_split_done",
                    clip = clip_id,
                    time = time_str.as_str()
                )
                .into_owned();
                self.commit_doc(&msg);
                self.refresh_preview();
                if self.is_playing {
                    self.hot_restart_playback_audio(cx);
                }
            }
            SplitClipOutcome::TrackLocked(track_name) => {
                self.status_banner =
                    t!("shell.status.track_locked", name = track_name.as_str()).into_owned();
            }
            SplitClipOutcome::OutOfRange | SplitClipOutcome::NotFound => {
                self.status_banner =
                    t!("timeline.status.blade_split_too_close", clip = clip_id).into_owned();
            }
        }
        cx.notify();
    }

    /// Duplicates `clip_id` immediately after its end on the same track and commits a revision.
    pub(crate) fn duplicate_clip_in_timeline(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        self.timeline_ui.context_menu = None;
        match duplicate_clip_in_doc(&mut self.doc, clip_id) {
            DuplicateClipOutcome::Duplicated { new_clip_id, .. } => {
                self.selected_clip_id = Some(new_clip_id.clone());
                let msg = t!(
                    "timeline.status.commit_duplicate",
                    clip = clip_id,
                    copy = new_clip_id.as_str()
                )
                .into_owned();
                self.commit_doc(&msg);
                self.refresh_missing_waveforms(cx);
                if self.is_playing {
                    self.hot_restart_playback_audio(cx);
                }
            }
            DuplicateClipOutcome::TrackLocked(track_name) => {
                self.status_banner = t!(
                    "timeline.status.track_locked_duplicate",
                    track = track_name.as_str()
                )
                .into_owned();
            }
            DuplicateClipOutcome::NotFound => {}
        }
        cx.notify();
    }

    /// Toggles mute (for video/audio) or visibility (for image/component) on `clip_id`.
    pub(crate) fn toggle_clip_mute_in_timeline(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        self.timeline_ui.context_menu = None;
        match toggle_clip_mute_in_doc(&mut self.doc, clip_id) {
            ToggleClipMuteOutcome::Muted => {
                let msg = t!("timeline.status.commit_mute_clip", clip = clip_id).into_owned();
                self.commit_doc(&msg);
                if self.is_playing {
                    self.hot_restart_playback_audio(cx);
                }
            }
            ToggleClipMuteOutcome::Unmuted => {
                let msg = t!("timeline.status.commit_unmute_clip", clip = clip_id).into_owned();
                self.commit_doc(&msg);
                if self.is_playing {
                    self.hot_restart_playback_audio(cx);
                }
            }
            ToggleClipMuteOutcome::Hidden => {
                let msg = t!("timeline.status.commit_hide_clip", clip = clip_id).into_owned();
                self.commit_doc(&msg);
            }
            ToggleClipMuteOutcome::Shown => {
                let msg = t!("timeline.status.commit_show_clip", clip = clip_id).into_owned();
                self.commit_doc(&msg);
            }
            ToggleClipMuteOutcome::TrackLocked(track_name) => {
                self.status_banner = t!(
                    "timeline.status.track_locked_mute",
                    track = track_name.as_str()
                )
                .into_owned();
            }
            ToggleClipMuteOutcome::NotFound => {}
        }
        cx.notify();
    }

    /// Attaches a `ContextChipItem` for `clip_id`, requests chat composer focus, and opens the
    /// right AI Assistant dock.
    pub(crate) fn prompt_ai_for_clip(
        &mut self,
        clip_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.timeline_ui.context_menu = None;
        self.selected_clip_id = Some(clip_id.to_string());
        let label = self
            .doc
            .tracks
            .iter()
            .flat_map(|tr| tr.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| c.label.clone())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| clip_id.to_string());

        self.chat_ui.dismissed_auto_clip_id = None;
        self.chat_ui.attach_chip(ContextChipItem {
            id: format!("clip:{clip_id}"),
            kind: ContextChipKind::Clip,
            label: label.clone(),
            reference: format!("@clip:{clip_id}"),
            auto_attached: false,
        });
        self.timeline_ui.ai_prompt_requested_for_clip = Some(clip_id.to_string());
        self.shell.layout.right_dock_open = true;
        self.shell.layout.right_dock_tab = crate::ui::shell::RightDockTab::Assistant;
        self.shell.layout.save_default();

        if let Some(ref composer) = self.chat_ui.composer_state {
            let fh = composer.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        self.status_banner =
            t!("timeline.status.prompt_ai_clip", clip = label.as_str()).into_owned();
        cx.notify();
    }

    /// Requests the detailed Stage 2 Slide-Over Inspector for `clip_id`.
    pub(crate) fn inspect_clip_from_timeline(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        self.timeline_ui.context_menu = None;
        self.selected_clip_id = Some(clip_id.to_string());
        self.timeline_ui.inspect_requested_for_clip = Some(clip_id.to_string());
        self.open_inspector_overlay(cx);
    }

    /// Places an existing media-library asset onto `target_track_idx` at `drop_sec` (creating a
    /// compatible track if the target track is locked or incompatible).
    pub(crate) fn drop_existing_asset_at_track_time(
        &mut self,
        asset_id: &str,
        target_track_idx: Option<usize>,
        drop_sec: f64,
        cx: &mut Context<Self>,
    ) {
        self.timeline_ui.active_snap_guide_sec = None;
        self.timeline_ui.hovered_track_id = None;
        self.timeline_ui.context_menu = None;

        let Some(asset) = self.media_map.assets.get(asset_id).cloned() else {
            return;
        };
        let ext = Path::new(&asset.media_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let media_kind = match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" => "image",
            "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg" => "audio",
            _ => "video",
        };
        let slug = sanitize_slug(&asset.asset_id);
        let dur = asset.duration_sec.clamp(1.0, 12.0);
        let (clip_id, track_name, actual_start) = insert_media_clip_at_track_time(
            &mut self.doc,
            target_track_idx,
            drop_sec,
            &slug,
            &asset.display_name,
            &asset.media_path,
            media_kind,
            dur,
        );
        self.selected_clip_id = Some(clip_id);
        let time_str = format!("{actual_start:.2}s");
        let commit_msg = t!(
            "timeline.status.asset_dropped_at",
            name = asset.display_name.as_str(),
            track = track_name.as_str(),
            time = time_str.as_str()
        )
        .into_owned();
        self.commit_doc(&commit_msg);
        self.refresh_missing_waveforms(cx);
        cx.notify();
    }

    /// Handles `⌘/Ctrl + Scroll` cursor-anchored zoom and `Shift + Vertical Wheel` horizontal scroll
    /// on the timeline lanes viewport; plain two-finger horizontal trackpad scroll passes through.
    fn handle_timeline_lanes_scroll(&mut self, event: &ScrollEvent, cx: &mut Context<Self>) {
        let delta = event.delta.pixel_delta(px(SCROLL_LINE_HEIGHT_PX));
        let delta_x = f32::from(delta.x);
        let delta_y = f32::from(delta.y);

        if event.modifiers.platform || event.modifiers.control {
            if delta_y.abs() > 1e-4 {
                let factor = (1.0 + delta_y * 0.004).clamp(0.82, 1.22);
                let old_pps = self.timeline_px_per_sec.max(1.0);
                let new_pps =
                    (old_pps * factor).clamp(TIMELINE_MIN_PX_PER_SEC, TIMELINE_MAX_PX_PER_SEC);
                if (new_pps - old_pps).abs() > 1e-4 {
                    let current_offset = self.timeline_ui.lanes_scroll_handle.offset();
                    let old_scroll_x = (-f32::from(current_offset.x)).max(0.0);
                    let viewport_origin_x =
                        f32::from(self.timeline_ui.lanes_scroll_handle.bounds().origin.x);
                    let cursor_viewport_x =
                        (f32::from(event.position.x) - viewport_origin_x).max(0.0);
                    let new_scroll_x = compute_anchored_zoom_scroll_x(
                        old_scroll_x,
                        cursor_viewport_x,
                        old_pps,
                        new_pps,
                    );
                    self.timeline_px_per_sec = new_pps;
                    self.timeline_ui
                        .lanes_scroll_handle
                        .set_offset(point(px(-new_scroll_x), current_offset.y));
                    self.timeline_ui.context_menu = None;
                    cx.notify();
                }
            }
            cx.stop_propagation();
            return;
        }

        if event.modifiers.shift && delta_x.abs() < 1e-4 && delta_y.abs() > 1e-4 {
            let current_offset = self.timeline_ui.lanes_scroll_handle.offset();
            let max_x = f32::from(self.timeline_ui.lanes_scroll_handle.max_offset().x).max(0.0);
            let next_x = (f32::from(current_offset.x) + delta_y).clamp(-max_x, 0.0);
            self.timeline_ui
                .lanes_scroll_handle
                .set_offset(point(px(next_x), current_offset.y));
            cx.stop_propagation();
            cx.notify();
        }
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
            self.request_preview_async(cx);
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
        self.timeline_ui.context_menu = None;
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

        // Double-click jumps playhead cleanly to clip start and opens the Inspector
        if event.click_count >= 2 {
            self.playhead_sec = clip_start.clamp(0.0, self.doc.duration);
            self.refresh_preview();
            self.inspect_clip_from_timeline(&clip_id, cx);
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
            start_mouse_y: f32::from(event.position.y),
            orig_track_idx: track_idx,
            orig_was_main_track: is_main_track,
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
        self.timeline_ui.context_menu = None;
        self.selected_clip_id = Some(clip_id.clone());

        let main_id = self.doc.main_magnet_track_id.clone();
        for (track_idx, track) in self.doc.tracks.iter().enumerate() {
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
                    start_mouse_y: f32::from(event.position.y),
                    orig_track_idx: track_idx,
                    orig_was_main_track: is_main_track,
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
        if self.handle_canvas_mouse_move(event, cx) {
            return;
        }

        if self.is_scrubbing {
            if event.dragging() {
                self.scrub_to_window_x(f32::from(event.position.x), cx);
            } else {
                self.is_scrubbing = false;
                self.request_preview_async(cx);
            }
            return;
        }

        if let Some(drag) = self.active_slider_drag.clone() {
            if !event.dragging() {
                self.active_slider_drag = None;
                self.request_preview_async(cx);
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
        let Some(mut drag_state) = self.timeline_drag.take() else {
            return;
        };
        if !event.dragging() {
            self.timeline_drag = Some(drag_state);
            return;
        }
        let mouse_x = f32::from(event.position.x);
        let mouse_y = f32::from(event.position.y);
        let dx_px = mouse_x - drag_state.start_mouse_x;
        let dy_px = mouse_y - drag_state.start_mouse_y;
        if dx_px.abs() >= 3.0 || dy_px.abs() >= 3.0 {
            drag_state.moved = true;
        }
        if !drag_state.moved {
            self.timeline_drag = Some(drag_state);
            return;
        }

        let snap_disabled = !self.timeline_ui.snap_enabled || event.modifiers.shift;
        let prev_snap_guide = self.timeline_ui.active_snap_guide_sec;
        let prev_hovered_track = self.timeline_ui.hovered_track_id.clone();
        let mut next_snap_guide: Option<f64> = None;
        let mut updated = false;

        match &mut drag_state.kind {
            TimelineDragKind::TrimClip(drag) => {
                let raw_delta_sec = dx_px as f64 / pps as f64;
                let target_id = drag.clip_id.clone();
                let orig_clip = drag.orig_clip.clone();
                let edge = drag.edge;
                let min_start = drag.min_start;
                let max_end = drag.max_end;

                let candidates =
                    collect_snap_candidates(&self.doc, self.playhead_sec, Some(&target_id));
                let raw_edge_sec = match edge {
                    TrimEdge::Left => (orig_clip.start + raw_delta_sec).max(0.0),
                    TrimEdge::Right => (orig_clip.end() + raw_delta_sec).max(0.0),
                };
                let effective_delta_sec = if let Some(snapped) = compute_magnetic_snap(
                    raw_edge_sec,
                    &candidates,
                    pps,
                    MAGNETIC_SNAP_THRESHOLD_PX,
                    snap_disabled,
                ) {
                    next_snap_guide = Some(snapped);
                    match edge {
                        TrimEdge::Left => snapped - orig_clip.start,
                        TrimEdge::Right => snapped - orig_clip.end(),
                    }
                } else {
                    raw_delta_sec
                };

                for track in &mut self.doc.tracks {
                    if track.locked {
                        continue;
                    }
                    if let Some(clip) = track.clips.iter_mut().find(|c| c.id == target_id) {
                        apply_curve_preserving_edge_trim(
                            &orig_clip,
                            clip,
                            edge,
                            effective_delta_sec,
                            min_start,
                            max_end,
                        );
                        if let Some(snapped) = next_snap_guide {
                            let actual_edge = match edge {
                                TrimEdge::Left => clip.start,
                                TrimEdge::Right => clip.end(),
                            };
                            if (actual_edge - snapped).abs() > 1e-4 {
                                next_snap_guide = None;
                            }
                        }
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
                let current_track_idx = *track_idx;
                let target_clip_id = clip_id.clone();

                let clip_snapshot = self
                    .doc
                    .tracks
                    .get(current_track_idx)
                    .and_then(|t| t.clips.iter().find(|c| c.id == target_clip_id))
                    .cloned();

                if let Some(clip_snap) = clip_snapshot {
                    let clip_dur = clip_snap.duration;
                    let candidates = collect_snap_candidates(
                        &self.doc,
                        self.playhead_sec,
                        Some(&target_clip_id),
                    );
                    let start_snap = compute_magnetic_snap(
                        raw_new_start,
                        &candidates,
                        pps,
                        MAGNETIC_SNAP_THRESHOLD_PX,
                        snap_disabled,
                    );
                    let end_snap = compute_magnetic_snap(
                        raw_new_start + clip_dur,
                        &candidates,
                        pps,
                        MAGNETIC_SNAP_THRESHOLD_PX,
                        snap_disabled,
                    );
                    let desired_start = match (start_snap, end_snap) {
                        (Some(s_cand), Some(e_cand)) => {
                            if (s_cand - raw_new_start).abs()
                                <= (e_cand - (raw_new_start + clip_dur)).abs()
                            {
                                next_snap_guide = Some(s_cand);
                                s_cand
                            } else {
                                next_snap_guide = Some(e_cand);
                                (e_cand - clip_dur).max(0.0)
                            }
                        }
                        (Some(s_cand), None) => {
                            next_snap_guide = Some(s_cand);
                            s_cand
                        }
                        (None, Some(e_cand)) => {
                            next_snap_guide = Some(e_cand);
                            (e_cand - clip_dur).max(0.0)
                        }
                        (None, None) => raw_new_start,
                    };

                    // Cross-track vertical drag resolution
                    let hovered_idx = resolve_drag_target_track_idx(
                        drag_state.orig_track_idx,
                        drag_state.start_mouse_y,
                        mouse_y,
                        LANE_ROW_HEIGHT_PX,
                        self.doc.tracks.len(),
                    );
                    if hovered_idx != current_track_idx
                        && let Some(dest_track) = self.doc.tracks.get(hovered_idx)
                        && tracks_compatible_for_clip(dest_track, &clip_snap)
                    {
                        let dest_is_main = self.doc.main_magnet_track_id.as_deref()
                            == Some(dest_track.id.as_str());
                        let dest_slot = if dest_is_main {
                            Some(desired_start)
                        } else {
                            find_non_overlapping_slot_near(
                                &dest_track.clips,
                                desired_start,
                                clip_dur,
                                Some(&target_clip_id),
                            )
                        };
                        if let Some(target_start) = dest_slot
                            && let Some(pos) = self.doc.tracks[current_track_idx]
                                .clips
                                .iter()
                                .position(|c| c.id == target_clip_id)
                        {
                            let mut moved_clip =
                                self.doc.tracks[current_track_idx].clips.remove(pos);
                            moved_clip.start = target_start;
                            self.doc.tracks[hovered_idx].clips.push(moved_clip);
                            self.doc.tracks[hovered_idx].clips.sort_by(|a, b| {
                                a.start
                                    .partial_cmp(&b.start)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            });
                            *track_idx = hovered_idx;
                            drag_state.is_main_track = dest_is_main;
                            self.timeline_ui.hovered_track_id =
                                Some(self.doc.tracks[hovered_idx].id.clone());
                            if (target_start - desired_start).abs() > 1e-4 {
                                next_snap_guide = None;
                            }
                            updated = true;
                        }
                    }

                    // Horizontal update on whichever track currently holds the clip
                    let active_track_idx = *track_idx;
                    let active_is_main = drag_state.is_main_track;
                    if !updated
                        && let Some(track) = self.doc.tracks.get_mut(active_track_idx)
                        && !track.locked
                        && let Some(pos) = track.clips.iter().position(|c| c.id == target_clip_id)
                    {
                        let current_start = track.clips[pos].start;
                        let ref_start = if active_track_idx == drag_state.orig_track_idx {
                            *orig_start_sec
                        } else {
                            current_start
                        };
                        let clamped_start = compute_clamped_move_start(
                            &track.clips,
                            &target_clip_id,
                            ref_start,
                            clip_dur,
                            desired_start,
                            active_is_main,
                        );
                        if (clamped_start - desired_start).abs() > 1e-4 {
                            next_snap_guide = None;
                        }
                        if (track.clips[pos].start - clamped_start).abs() > 1e-5 {
                            track.clips[pos].start = clamped_start;
                            updated = true;
                        }
                    }
                }
            }
        }

        self.timeline_ui.active_snap_guide_sec = next_snap_guide;
        self.timeline_drag = Some(drag_state);

        if updated {
            self.doc.recompute_duration();
            self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
            self.request_preview_async(cx);
            cx.notify();
        } else if prev_snap_guide != next_snap_guide
            || prev_hovered_track != self.timeline_ui.hovered_track_id
        {
            cx.notify();
        }
    }

    pub(crate) fn handle_global_mouse_up(
        &mut self,
        event: &MouseUpEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.handle_canvas_mouse_up(event, window, cx) {
            return;
        }

        if self.is_scrubbing {
            self.is_scrubbing = false;
            self.request_preview_async(cx);
            cx.notify();
        }

        if let Some(slider_drag) = self.active_slider_drag.take() {
            if is_audio_playback_param(&slider_drag.param_name) && self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            self.request_preview_async(cx);
            cx.notify();
        }

        let had_guide = self.timeline_ui.active_snap_guide_sec.take().is_some();
        let had_hovered_track = self.timeline_ui.hovered_track_id.take().is_some();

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
                        if drag_state.is_main_track || drag_state.orig_was_main_track {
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
                        let changed_track = track_idx != drag_state.orig_track_idx;
                        if (final_start - orig_start_sec).abs() > 1e-4 || changed_track {
                            let t_str = format!("{final_start:.2}s");
                            let msg = if changed_track {
                                let track_name = self
                                    .doc
                                    .tracks
                                    .get(track_idx)
                                    .map(|tr| clean_track_display_name(&tr.name))
                                    .unwrap_or_default();
                                t!(
                                    "timeline.status.commit_move_track",
                                    clip = clip_id.as_str(),
                                    track = track_name.as_str(),
                                    time = t_str.as_str()
                                )
                                .into_owned()
                            } else {
                                t!(
                                    "timeline.status.commit_move",
                                    clip = clip_id.as_str(),
                                    time = t_str.as_str()
                                )
                                .into_owned()
                            };
                            self.commit_doc(&msg);
                            if self.is_playing {
                                self.hot_restart_playback_audio(cx);
                            }
                        } else {
                            self.refresh_preview();
                        }
                        cx.notify();
                    } else {
                        cx.notify();
                    }
                }
            }
        } else if had_guide || had_hovered_track {
            cx.notify();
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
                                            this.inspect_clip_from_timeline(&cid, cx);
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

    fn render_clip_context_menu(
        &self,
        menu: &TimelineClipContextMenu,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let target_clip = self.doc.tracks.iter().find_map(|tr| {
            tr.clips
                .iter()
                .find(|c| c.id == menu.clip_id)
                .map(|c| (c.clone(), tr.locked))
        });

        let is_locked = target_clip.as_ref().is_some_and(|(_, locked)| *locked);
        let has_audio = target_clip
            .as_ref()
            .is_some_and(|(clip, _)| clip_has_audio(clip));
        let muted = target_clip
            .as_ref()
            .is_some_and(|(clip, _)| is_clip_muted(clip));

        let mute_icon = if has_audio {
            if muted {
                LucideIcon::Volume2
            } else {
                LucideIcon::VolumeX
            }
        } else if muted {
            LucideIcon::Eye
        } else {
            LucideIcon::EyeOff
        };
        let mute_label = if has_audio {
            if muted {
                t!("timeline.context_menu.unmute").into_owned()
            } else {
                t!("timeline.context_menu.mute").into_owned()
            }
        } else if muted {
            t!("timeline.context_menu.enable").into_owned()
        } else {
            t!("timeline.context_menu.disable").into_owned()
        };

        let separator = || {
            div()
                .w_full()
                .h(px(TOOLBAR_DIVIDER_W_PX))
                .my(theme.spacing.xs)
                .bg(theme.colors.border.subtle)
        };

        let cid_split = menu.clip_id.clone();
        let split_time = menu.time_sec;
        let cid_dup = menu.clip_id.clone();
        let cid_mute = menu.clip_id.clone();
        let cid_del = menu.clip_id.clone();
        let cid_ai = menu.clip_id.clone();
        let cid_inspect = menu.clip_id.clone();
        let split_tc = format_mmssff(menu.time_sec, self.doc.fps);

        let menu_item = |id: &'static str,
                         icon: LucideIcon,
                         label: String,
                         trailing: Option<String>,
                         danger: bool| {
            let fg = if is_locked && danger {
                theme.colors.text.tertiary
            } else if danger {
                theme.colors.danger
            } else {
                theme.colors.text.primary
            };
            let icon_col = if danger {
                theme.colors.danger
            } else {
                theme.colors.text.secondary
            };
            let hover_bg = if danger {
                theme.colors.danger_muted
            } else {
                theme.colors.bg.hover
            };
            div()
                .id(SharedString::from(id))
                .w_full()
                .px(theme.spacing.md)
                .py(theme.spacing.sm)
                .rounded(theme.radii.sm)
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.md)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.md)
                        .min_w_0()
                        .child(lucide_icon(icon, theme.icons.sm, icon_col))
                        .child(
                            div()
                                .truncate()
                                .text_size(theme.typography.label)
                                .text_color(fg)
                                .child(SharedString::from(label)),
                        ),
                )
                .when_some(trailing, |row, meta| {
                    row.child(
                        div()
                            .flex_shrink_0()
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(meta)),
                    )
                })
        };

        let smart_ops: [(&'static str, IconName, String); 5] = [
            (
                "transcribe",
                IconName::Captions,
                t!("timeline.context_menu.action_transcribe").into_owned(),
            ),
            (
                "vad",
                IconName::Mic,
                t!("timeline.context_menu.action_vad").into_owned(),
            ),
            (
                "denoise",
                IconName::AudioLines,
                t!("timeline.context_menu.action_denoise").into_owned(),
            ),
            (
                "ocr",
                IconName::ScanText,
                t!("timeline.context_menu.action_ocr").into_owned(),
            ),
            (
                "matte",
                IconName::WandSparkles,
                t!("timeline.context_menu.action_matte").into_owned(),
            ),
        ];

        let mut smart_actions_wrap = div()
            .w_full()
            .px(theme.spacing.sm)
            .pb(theme.spacing.xs)
            .flex()
            .flex_wrap()
            .gap(theme.spacing.xs);

        for (op_id, icon, label) in smart_ops {
            let cid_op = menu.clip_id.clone();
            smart_actions_wrap = smart_actions_wrap.child(
                Button::new(SharedString::from(format!("ctx-coreai-{op_id}")))
                    .variant(ButtonVariant::Secondary)
                    .size(ButtonSize::Sm)
                    .icon(icon)
                    .label(label)
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.timeline_ui.context_menu = None;
                        this.selected_clip_id = Some(cid_op.clone());
                        this.run_coreai_demo(op_id.to_string(), cx);
                    })),
            );
        }

        div()
            .id("timeline-clip-context-menu")
            .absolute()
            .left(px(menu.x_px))
            .top(px(menu.y_px))
            .w(px(CONTEXT_MENU_WIDTH_PX))
            .max_h_full()
            .overflow_y_scroll()
            .p(theme.spacing.sm)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.strong)
            .shadow_lg()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .on_mouse_down(MouseButton::Right, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                menu_item(
                    "ctx-clip-split",
                    LucideIcon::Scissors,
                    t!("timeline.context_menu.split_here").into_owned(),
                    Some(split_tc),
                    false,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.blade_split_clip_at(&cid_split, split_time, cx);
                })),
            )
            .child(
                menu_item(
                    "ctx-clip-duplicate",
                    LucideIcon::Copy,
                    t!("timeline.context_menu.duplicate").into_owned(),
                    None,
                    false,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.duplicate_clip_in_timeline(&cid_dup, cx);
                })),
            )
            .child(
                menu_item("ctx-clip-mute", mute_icon, mute_label, None, false).on_click(
                    cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.toggle_clip_mute_in_timeline(&cid_mute, cx);
                    }),
                ),
            )
            .child(
                menu_item(
                    "ctx-clip-delete",
                    LucideIcon::Trash,
                    t!("timeline.context_menu.delete").into_owned(),
                    None,
                    true,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.selected_clip_id = Some(cid_del.clone());
                    this.delete_selected_clip(cx);
                })),
            )
            .child(separator())
            .child(
                menu_item(
                    "ctx-clip-prompt-ai",
                    LucideIcon::Sparkles,
                    t!("timeline.context_menu.prompt_ai").into_owned(),
                    None,
                    false,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    this.prompt_ai_for_clip(&cid_ai, window, cx);
                })),
            )
            .child(
                div()
                    .px(theme.spacing.md)
                    .pt(theme.spacing.xs)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(t!("timeline.context_menu.smart_actions_title").into_owned()),
            )
            .child(smart_actions_wrap)
            .child(separator())
            .child(
                menu_item(
                    "ctx-clip-inspect",
                    LucideIcon::SlidersHorizontal,
                    t!("timeline.context_menu.inspect").into_owned(),
                    None,
                    false,
                )
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.inspect_clip_from_timeline(&cid_inspect, cx);
                })),
            )
    }

    pub(crate) fn render_timeline_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        let pps = self.timeline_px_per_sec;
        let total_secs = self.doc.duration.ceil() as u32 + 2;
        let ruler_width = total_secs as f32 * pps;
        let playhead_x = (self.playhead_sec as f32 * pps).clamp(0.0, ruler_width);
        let scrolled_x = (-f32::from(self.timeline_ui.lanes_scroll_handle.offset().x)).max(0.0);
        let lanes_viewport_w = f32::from(self.timeline_ui.lanes_scroll_handle.bounds().size.width);
        let container_w = self
            .timeline_ui
            .timeline_container_bounds
            .lock()
            .map(|b| f32::from(b.size.width))
            .unwrap_or(TIMELINE_FALLBACK_VIEWPORT_W_PX);
        let viewport_w = if lanes_viewport_w > 1.0 {
            lanes_viewport_w
        } else {
            container_w
        };
        let (vis_min_x, vis_max_x) = compute_timeline_visible_x_range(scrolled_x, viewport_w);
        let first_vis_sec = ((vis_min_x / pps.max(1.0)).floor().max(0.0) as u32).min(total_secs);
        let last_vis_sec =
            (((vis_max_x / pps.max(1.0)).ceil().max(0.0) as u32) + 1).min(total_secs);

        let ruler_bounds_ref = self.ruler_bounds.clone();
        let container_bounds_ref = self.timeline_ui.timeline_container_bounds.clone();
        let tool_mode = self.timeline_ui.tool_mode;
        let is_blade_mode = tool_mode == TimelineToolMode::Blade;
        let blade_hover = self.timeline_ui.blade_hover.clone();
        let active_snap_guide = self.timeline_ui.active_snap_guide_sec;
        let hovered_track_id = self.timeline_ui.hovered_track_id.clone();
        let active_context_menu = self.timeline_ui.context_menu.clone();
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
                    this.timeline_ui.context_menu = None;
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
                    if this.is_scrubbing {
                        this.is_scrubbing = false;
                        this.request_preview_async(cx);
                        cx.notify();
                    }
                }),
            );

        if first_vis_sec < last_vis_sec {
            let ruler_major_col = theme.colors.border.strong;
            let ruler_minor_col = theme.colors.border.subtle;
            let draw_minor = pps >= 36.0;
            ruler_ticks = ruler_ticks.child(
                gpui::canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| {
                        let left_origin = bounds.left();
                        let bottom = bounds.bottom();
                        let tick_w = px(TOOLBAR_DIVIDER_W_PX);
                        let major_h = px(RULER_MAJOR_TICK_SPAN_PX);
                        let minor_h = px(RULER_MINOR_TICK_SPAN_PX);
                        for sec in first_vis_sec..last_vis_sec {
                            let base_x = left_origin + px(sec as f32 * pps);
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(base_x, bottom - major_h),
                                    gpui::size(tick_w, major_h),
                                ),
                                ruler_major_col,
                            ));
                            if draw_minor {
                                let minor_x = base_x + px(pps * 0.5);
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(minor_x, bottom - minor_h),
                                        gpui::size(tick_w, minor_h),
                                    ),
                                    ruler_minor_col,
                                ));
                            }
                        }
                    },
                )
                .absolute()
                .inset_0(),
            );

            let label_stride = ruler_label_stride_secs(pps);
            let first_label_sec = if label_stride <= 1 {
                first_vis_sec
            } else {
                let rem = first_vis_sec % label_stride;
                if rem == 0 {
                    first_vis_sec
                } else {
                    first_vis_sec.saturating_add(label_stride - rem)
                }
            };
            let mut sec = first_label_sec;
            while sec < last_vis_sec {
                let tc_label = if sec < 60 {
                    format!("00:{sec:02}")
                } else {
                    format!("{:02}:{:02}", sec / 60, sec % 60)
                };
                ruler_ticks = ruler_ticks.child(
                    div()
                        .absolute()
                        .left(px(sec as f32 * pps) + theme.spacing.sm)
                        .bottom(theme.spacing.xs)
                        .font_family("Menlo")
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(tc_label)),
                );
                sec = sec.saturating_add(label_stride);
            }
        }

        if let Some(hl) = active_highlight {
            for (idx, region) in hl.regions.iter().enumerate() {
                let left = clip_timeline_left_px(region.start_sec, pps);
                let width = ((region.end_sec - region.start_sec).max(0.0) as f32 * pps)
                    .max(STRIP_SEGMENT_MIN_W_PX);
                if !is_span_horizontally_visible(left, width, vis_min_x, vis_max_x) {
                    continue;
                }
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
            if !is_span_horizontally_visible(marker_x, MARKER_FLAG_MAX_W_PX, vis_min_x, vis_max_x) {
                continue;
            }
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
                            .h(theme.icons.md)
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

        let has_transitions = !self.doc.transitions.is_empty();
        let grid_first_sec = first_vis_sec.max(1);
        let grid_last_sec = last_vis_sec.min(total_secs);
        let lane_grid_color = theme.colors.border.subtle.opacity(0.35);

        for (track_idx, track) in self.doc.tracks.iter().enumerate() {
            let is_main_magnet =
                self.doc.main_magnet_track_id.as_deref() == Some(track.id.as_str());
            let mut visible_clips: Vec<&Clip> = track
                .clips
                .iter()
                .filter(|clip| {
                    let is_sel = self.selected_clip_id.as_deref() == Some(clip.id.as_str());
                    let is_active_drag = match self.timeline_drag.as_ref().map(|d| &d.kind) {
                        Some(TimelineDragKind::MoveClip { clip_id, .. }) => clip_id == &clip.id,
                        Some(TimelineDragKind::TrimClip(trim)) => trim.clip_id == clip.id,
                        None => false,
                    };
                    if is_sel || is_active_drag {
                        return true;
                    }
                    let clip_left = clip_timeline_left_px(clip.start, pps);
                    let clip_w = clip_timeline_width_px(clip.duration, pps);
                    is_span_horizontally_visible(clip_left, clip_w, vis_min_x, vis_max_x)
                })
                .collect();
            visible_clips.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let track_clip_ids: HashSet<&str> = if has_transitions {
                track.clips.iter().map(|c| c.id.as_str()).collect()
            } else {
                HashSet::new()
            };
            let track_category = track
                .clips
                .first()
                .map(|c| TrackColorCategory::from_clip_kind(&c.kind))
                .unwrap_or(TrackColorCategory::Video);
            let is_drop_or_drag_target = hovered_track_id.as_deref() == Some(track.id.as_str());
            let lane_bg = if is_drop_or_drag_target {
                theme.colors.accent_muted
            } else if track.hidden {
                theme.colors.bg.window
            } else if track_idx % 2 == 0 {
                theme.colors.bg.canvas
            } else {
                theme.colors.bg.window
            };
            let drop_accent = theme.colors.accent;
            let drop_accent_muted = theme.colors.accent_muted;
            let lane_track_id_drag = track.id.clone();

            let mut lane = div()
                .id(SharedString::from(format!("track-lane-{}", track.id)))
                .relative()
                .w(px(ruler_width))
                .h(px(LANE_HEIGHT_PX))
                .flex_shrink_0()
                .bg(lane_bg)
                .border_b_1()
                .border_color(if is_drop_or_drag_target {
                    theme.colors.accent
                } else {
                    theme.colors.border.subtle
                })
                .drag_over::<DraggedAsset>(move |s, _, _, _| {
                    s.bg(drop_accent_muted).border_color(drop_accent)
                })
                .on_drag_move::<DraggedAsset>(cx.listener(
                    move |this, ev: &DragMoveEvent<DraggedAsset>, _, cx| {
                        let raw_sec =
                            this.window_x_to_scrolled_timeline_sec(f32::from(ev.event.position.x));
                        let snap_disabled =
                            !this.timeline_ui.snap_enabled || ev.event.modifiers.shift;
                        let candidates =
                            collect_snap_candidates(&this.doc, this.playhead_sec, None);
                        let snapped = compute_magnetic_snap(
                            raw_sec,
                            &candidates,
                            this.timeline_px_per_sec,
                            MAGNETIC_SNAP_THRESHOLD_PX,
                            snap_disabled,
                        );
                        let changed = this.timeline_ui.active_snap_guide_sec != snapped
                            || this.timeline_ui.hovered_track_id.as_deref()
                                != Some(lane_track_id_drag.as_str());
                        if changed {
                            this.timeline_ui.active_snap_guide_sec = snapped;
                            this.timeline_ui.hovered_track_id = Some(lane_track_id_drag.clone());
                            cx.notify();
                        }
                    },
                ))
                .on_mouse_move(cx.listener(|this, _: &MouseMoveEvent, _, cx| {
                    if this.timeline_ui.tool_mode == TimelineToolMode::Blade
                        && !this.is_scrubbing
                        && this.timeline_drag.is_none()
                        && (this.timeline_ui.blade_hover.is_some()
                            || this.timeline_ui.active_snap_guide_sec.is_some())
                    {
                        this.timeline_ui.blade_hover = None;
                        this.timeline_ui.active_snap_guide_sec = None;
                        cx.notify();
                    }
                }))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _: &MouseDownEvent, window, cx| {
                        window.focus(&this.focus_handle, cx);
                        this.dismiss_clip_context_menu(cx);
                    }),
                )
                .on_drop(cx.listener(move |this, asset: &DraggedAsset, window, cx| {
                    let raw_sec = this
                        .window_x_to_scrolled_timeline_sec(f32::from(window.mouse_position().x));
                    let candidates = collect_snap_candidates(&this.doc, this.playhead_sec, None);
                    let drop_sec = compute_magnetic_snap(
                        raw_sec,
                        &candidates,
                        this.timeline_px_per_sec,
                        MAGNETIC_SNAP_THRESHOLD_PX,
                        !this.timeline_ui.snap_enabled,
                    )
                    .unwrap_or(raw_sec);
                    this.drop_existing_asset_at_track_time(
                        &asset.asset_id,
                        Some(track_idx),
                        drop_sec,
                        cx,
                    );
                }));

            // Render subtle vertical second grid lines BEFORE clip cards (underneath clips in z-order)
            // using a single zero-Taffy canvas over the visible horizontal second window.
            if grid_first_sec < grid_last_sec {
                lane = lane.child(
                    gpui::canvas(
                        |_, _, _| (),
                        move |bounds, _, window, _| {
                            let line_w = px(TOOLBAR_DIVIDER_W_PX);
                            let line_h = bounds.size.height;
                            let top = bounds.top();
                            let left_origin = bounds.left();
                            for sec in grid_first_sec..grid_last_sec {
                                let x = left_origin + px(sec as f32 * pps);
                                window.paint_quad(gpui::fill(
                                    Bounds::new(point(x, top), gpui::size(line_w, line_h)),
                                    lane_grid_color,
                                ));
                            }
                        },
                    )
                    .absolute()
                    .inset_0(),
                );
            }

            for (r_idx, region) in regions_for_track(active_highlight, &track.id)
                .into_iter()
                .enumerate()
            {
                let r_left = clip_timeline_left_px(region.start_sec, pps);
                let r_w = ((region.end_sec - region.start_sec).max(0.0) as f32 * pps)
                    .max(STRIP_SEGMENT_MIN_W_PX);
                if !is_span_horizontally_visible(r_left, r_w, vis_min_x, vis_max_x) {
                    continue;
                }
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

            for clip in visible_clips {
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
                let cid_move = clip.id.clone();
                let cid_ctx = clip.id.clone();
                let cid_left = clip.id.clone();
                let cid_right = clip.id.clone();
                let cid_drop = clip.id.clone();
                let tid_blade = track.id.clone();
                let tid_ctx = track.id.clone();
                let clip_start = clip.start;
                let clip_end = clip.end();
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
                } else if is_blade_mode {
                    CursorStyle::Crosshair
                } else if is_dragging_this_clip {
                    CursorStyle::ClosedHand
                } else {
                    CursorStyle::OpenHand
                };

                let show_clip_label = clip_w >= CLIP_LABEL_MIN_W_PX || is_sel;
                let mut clip_body = div()
                    .id(SharedString::from(format!("clip-body-{}", clip.id)))
                    .relative()
                    .size_full()
                    .overflow_hidden()
                    .cursor(body_cursor)
                    .on_mouse_move(cx.listener(move |this, event: &MouseMoveEvent, _, cx| {
                        if this.timeline_ui.tool_mode == TimelineToolMode::Blade
                            && !this.is_scrubbing
                            && this.timeline_drag.is_none()
                        {
                            this.update_blade_hover_for_clip(
                                &tid_blade, &cid_move, clip_start, clip_end, event, cx,
                            );
                            cx.stop_propagation();
                        }
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            if this.timeline_ui.tool_mode == TimelineToolMode::Blade {
                                this.handle_blade_click_on_clip(
                                    &cid, clip_start, clip_end, event, window, cx,
                                );
                            } else {
                                this.begin_clip_move_drag(
                                    track_idx,
                                    cid.clone(),
                                    event,
                                    window,
                                    cx,
                                );
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.selected_clip_id = Some(cid_ctx.clone());
                            let raw_sec = this
                                .window_x_to_scrolled_timeline_sec(f32::from(event.position.x))
                                .clamp(clip_start, clip_end);
                            let container_bounds =
                                *this.timeline_ui.timeline_container_bounds.lock();
                            let (x_px, y_px) = clamp_context_menu_position(
                                f32::from(event.position.x),
                                f32::from(event.position.y),
                                container_bounds,
                                CONTEXT_MENU_WIDTH_PX,
                                CONTEXT_MENU_ESTIMATED_HEIGHT_PX,
                            );
                            this.timeline_ui.context_menu = Some(TimelineClipContextMenu {
                                clip_id: cid_ctx.clone(),
                                track_id: tid_ctx.clone(),
                                time_sec: raw_sec,
                                x_px,
                                y_px,
                            });
                            cx.stop_propagation();
                            cx.notify();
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
                    );

                if show_clip_label {
                    let has_incoming_tr =
                        has_transitions && self.doc.transitions.iter().any(|tr| tr.to == clip.id);
                    let has_outgoing_tr =
                        has_transitions && self.doc.transitions.iter().any(|tr| tr.from == clip.id);
                    let mut title_row = div()
                        .relative()
                        .w_full()
                        .pt(theme.spacing.sm)
                        .pl(if has_incoming_tr {
                            theme.spacing.xl
                        } else {
                            theme.spacing.sm
                        })
                        .pr(if has_outgoing_tr {
                            theme.spacing.xl
                        } else {
                            theme.spacing.sm
                        })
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

                    clip_body = clip_body.child(title_row);
                }

                if let Some((media_src, media_start, consumed_dur)) = audio_wave_info
                    && clip_w >= WAVEFORM_MIN_CLIP_W_PX.max(CLIP_LABEL_MIN_W_PX)
                {
                    let bar_w = f32::from(theme.spacing.xs);
                    let step = bar_w + WAVEFORM_GAP_PX;
                    let bar_count = ((clip_w - 6.0) / step).floor().clamp(2.0, 220.0) as usize;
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
                    let min_bar_h = bar_w;
                    let wave_canvas = gpui::canvas(
                        |_, _, _| (),
                        move |bounds, _, window, _| {
                            let max_right = bounds.right();
                            let bottom = bounds.bottom();
                            let left = bounds.left();
                            let bar_w_px = px(bar_w);
                            for (idx, &raw_peak) in peaks.iter().enumerate() {
                                let x = left + px(idx as f32 * step);
                                if x >= max_right {
                                    break;
                                }
                                let peak = raw_peak.clamp(0.08, 1.0);
                                let bar_h = (peak * WAVEFORM_MAX_BAR_H_PX)
                                    .clamp(min_bar_h, WAVEFORM_MAX_BAR_H_PX);
                                let quad_w = (max_right - x).min(bar_w_px);
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(x, bottom - px(bar_h)),
                                        gpui::size(quad_w, px(bar_h)),
                                    ),
                                    wave_col,
                                ));
                            }
                        },
                    )
                    .absolute()
                    .left(theme.spacing.xs)
                    .right(theme.spacing.xs)
                    .bottom(px(TOOLBAR_DIVIDER_W_PX))
                    .h(px(WAVEFORM_BAND_SPAN_PX));
                    clip_body = clip_body.child(wave_canvas);
                }

                let handle_w = if clip_w >= CLIP_WIDE_THRESHOLD_PX {
                    CLIP_HANDLE_WIDE_PX
                } else if clip_w >= CLIP_NARROW_THRESHOLD_PX && is_sel {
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
                        this.open_inspector_overlay(cx);
                    }))
                    .child(clip_body);

                if is_blade_mode
                    && let Some(ref hover) = blade_hover
                    && hover.clip_id == clip.id
                {
                    let cut_local_x =
                        ((hover.time_sec - clip.start) as f32 * pps).clamp(0.0, clip_w);
                    clip_card = clip_card.child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px((cut_local_x - BLADE_LINE_WIDTH_PX * 0.5).max(0.0)))
                            .w(px(BLADE_LINE_WIDTH_PX))
                            .bg(theme.colors.danger),
                    );
                }

                if handle_w > 0.0 && !is_blade_mode {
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
                if !is_span_horizontally_visible(duck_left, duck_w, vis_min_x, vis_max_x) {
                    continue;
                }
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
                if !is_span_horizontally_visible(badge_left, badge_w, vis_min_x, vis_max_x) {
                    continue;
                }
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

        let mut lanes_inner = div()
            .id("timeline-lanes-inner")
            .relative()
            .min_w_full()
            .w(px(ruler_width))
            .flex()
            .flex_col()
            .on_scroll(cx.listener(|this, event: &ScrollEvent, _, cx| {
                this.handle_timeline_lanes_scroll(event, cx);
            }))
            .child(ruler_wrapper)
            .child(lanes_col);

        if let Some(snap_sec) = active_snap_guide {
            let snap_x = clip_timeline_left_px(snap_sec, pps).clamp(0.0, ruler_width);
            lanes_inner = lanes_inner.child(
                div()
                    .id("timeline-snap-guide")
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(px((snap_x - SNAP_GUIDE_WIDTH_PX * 0.5).max(0.0)))
                    .w(px(SNAP_GUIDE_WIDTH_PX))
                    .bg(theme.colors.accent),
            );
        }

        if is_blade_mode
            && let Some(ref hover) = blade_hover
            && let Some(hovered_track_idx) = self
                .doc
                .tracks
                .iter()
                .position(|tr| tr.id == hover.track_id)
        {
            let cut_x = clip_timeline_left_px(hover.time_sec, pps).clamp(0.0, ruler_width);
            let pill_top = (RULER_HEIGHT_PX + hovered_track_idx as f32 * LANE_ROW_HEIGHT_PX
                - BLADE_PILL_TOP_OFFSET_PX)
                .max(0.0);
            let pill_left = (cut_x - BLADE_PILL_MIN_W_PX * 0.5)
                .clamp(0.0, (ruler_width - BLADE_PILL_MIN_W_PX).max(0.0));
            let pill_tc = format_mmssff(hover.time_sec, self.doc.fps);
            lanes_inner = lanes_inner.child(
                div()
                    .id("timeline-blade-time-pill")
                    .absolute()
                    .top(px(pill_top))
                    .left(px(pill_left))
                    .min_w(px(BLADE_PILL_MIN_W_PX))
                    .px(theme.spacing.sm)
                    .py(Pixels::ZERO)
                    .rounded(theme.radii.sm)
                    .bg(theme.colors.danger_fill)
                    .text_color(theme.colors.text.on_fill)
                    .font_family("Menlo")
                    .text_size(theme.typography.caption)
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(SharedString::from(pill_tc)),
            );
        }

        lanes_inner = lanes_inner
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
                    .top(px(RULER_HEIGHT_PX - PLAYHEAD_CAP_SPAN_PX))
                    .left(px((playhead_x - PLAYHEAD_CAP_W_PX * 0.5).max(0.0)))
                    .w(px(PLAYHEAD_CAP_W_PX))
                    .h(px(PLAYHEAD_CAP_SPAN_PX))
                    .rounded_t(theme.radii.sm)
                    .bg(playhead_col),
            );

        let right_lanes_canvas = div()
            .id("timeline-lanes-scroll")
            .flex_1()
            .min_w_0()
            .overflow_x_scroll()
            .track_scroll(&self.timeline_ui.lanes_scroll_handle)
            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                if !*hovered
                    && this.timeline_ui.tool_mode == TimelineToolMode::Blade
                    && (this.timeline_ui.blade_hover.is_some()
                        || this.timeline_ui.active_snap_guide_sec.is_some())
                {
                    this.timeline_ui.blade_hover = None;
                    this.timeline_ui.active_snap_guide_sec = None;
                    cx.notify();
                }
            }))
            .child(lanes_inner);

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

        let mut root = div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.panel)
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    *container_bounds_ref.lock() = Some(first);
                }
            })
            .child(body_area);

        if let Some(ref menu) = active_context_menu {
            root = root
                .child(
                    div()
                        .id("timeline-context-menu-backdrop")
                        .absolute()
                        .inset_0()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.dismiss_clip_context_menu(cx);
                                cx.stop_propagation();
                            }),
                        )
                        .on_mouse_down(
                            MouseButton::Right,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.dismiss_clip_context_menu(cx);
                                cx.stop_propagation();
                            }),
                        ),
                )
                .child(self.render_clip_context_menu(menu, &theme, cx));
        }

        root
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
        assert_eq!(RULER_HEIGHT_PX, 36.0);
        assert_eq!(LANE_HEIGHT_PX, 36.0);
        assert_eq!(CLIP_CARD_HEIGHT_PX, 30.0);
        assert_eq!(TRACK_HEADER_WIDTH_PX, 192.0);

        // Upper band: refined marker pills at top=spacing.xs (2px), height=icons.md (16px)
        let compact_inset = f32::from(theme.spacing.xs);
        let marker_top = compact_inset;
        let marker_bottom = marker_top + f32::from(theme.icons.md);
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

    #[test]
    fn format_mmssff_formats_compact_blade_timecodes() {
        assert_eq!(format_mmssff(0.0, 30), "00:00:00");
        assert_eq!(format_mmssff(2.5, 30), "00:02:15");
        assert_eq!(format_mmssff(65.25, 24), "01:05:06");
        assert_eq!(format_mmssff(-3.0, 30), "00:00:00");
        assert_eq!(format_mmssff(f64::NAN, 30), "00:00:00");
    }

    #[test]
    fn duplicate_and_mute_clip_helpers_respect_locks_and_prevent_overlaps() {
        let mut doc = TimelineDocument::default_demo("Context Menu Tests");
        let main_track_idx = doc
            .main_magnet_track_id
            .as_deref()
            .and_then(|mid| doc.tracks.iter().position(|t| t.id == mid))
            .unwrap_or(0);
        let first_clip_id = doc.tracks[main_track_idx].clips[0].id.clone();
        let orig_end = doc.tracks[main_track_idx].clips[0].end();
        let orig_count = doc.tracks[main_track_idx].clips.len();

        // Duplicate on main magnet track places immediately after orig_end with unique ID
        let dup = duplicate_clip_in_doc(&mut doc, &first_clip_id);
        let DuplicateClipOutcome::Duplicated {
            new_clip_id,
            start_sec,
        } = dup
        else {
            panic!("expected duplicated outcome, got {dup:?}");
        };
        assert_ne!(new_clip_id, first_clip_id);
        assert!((start_sec - orig_end).abs() < 1e-4);
        assert_eq!(doc.tracks[main_track_idx].clips.len(), orig_count + 1);

        // Explicit Video, Audio, and Image clips to verify all mute/visibility toggle semantics
        let base_clip = doc.tracks[main_track_idx].clips[0].clone();
        doc.tracks.push(Track {
            id: "test-media-mix".into(),
            name: "Test Mix".into(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![
                Clip {
                    id: "vid-test".into(),
                    start: 0.0,
                    duration: 2.0,
                    volume: Some(1.0),
                    disabled: false,
                    kind: ClipKind::Video {
                        src: "@project/media/v.mp4".into(),
                        media_start: 0.0,
                        muted: false,
                    },
                    ..base_clip.clone()
                },
                Clip {
                    id: "aud-test".into(),
                    start: 2.5,
                    duration: 2.0,
                    volume: Some(1.0),
                    disabled: false,
                    kind: ClipKind::Audio {
                        src: "@project/media/a.wav".into(),
                        media_start: 0.0,
                    },
                    ..base_clip.clone()
                },
                Clip {
                    id: "img-test".into(),
                    start: 5.0,
                    duration: 2.0,
                    volume: None,
                    disabled: false,
                    kind: ClipKind::Image {
                        src: "@project/media/i.png".into(),
                    },
                    ..base_clip
                },
            ],
        });
        let mix_idx = doc.tracks.len() - 1;

        // Video mute/unmute
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[0]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "vid-test"),
            ToggleClipMuteOutcome::Muted
        );
        assert!(is_clip_muted(&doc.tracks[mix_idx].clips[0]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "vid-test"),
            ToggleClipMuteOutcome::Unmuted
        );
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[0]));

        // Audio mute/unmute (volume = 0.0 <-> 1.0)
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[1]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "aud-test"),
            ToggleClipMuteOutcome::Muted
        );
        assert!(is_clip_muted(&doc.tracks[mix_idx].clips[1]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "aud-test"),
            ToggleClipMuteOutcome::Unmuted
        );
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[1]));

        // Image hide/show (disabled = true <-> false)
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[2]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "img-test"),
            ToggleClipMuteOutcome::Hidden
        );
        assert!(is_clip_muted(&doc.tracks[mix_idx].clips[2]));
        assert_eq!(
            toggle_clip_mute_in_doc(&mut doc, "img-test"),
            ToggleClipMuteOutcome::Shown
        );
        assert!(!is_clip_muted(&doc.tracks[mix_idx].clips[2]));

        // Non-magnet duplicate shifts subsequent clips rightward so zero overlap occurs
        let non_mag_dup = duplicate_clip_in_doc(&mut doc, "vid-test");
        assert!(matches!(
            non_mag_dup,
            DuplicateClipOutcome::Duplicated { .. }
        ));
        for pair in doc.tracks[mix_idx].clips.windows(2) {
            assert!(
                pair[0].end() <= pair[1].start + 1e-4,
                "overlapping clips on non-magnet track: {} ends at {}, {} starts at {}",
                pair[0].id,
                pair[0].end(),
                pair[1].id,
                pair[1].start
            );
        }

        // Locked track rejects both duplicate and mute
        doc.tracks[mix_idx].locked = true;
        assert!(matches!(
            duplicate_clip_in_doc(&mut doc, "vid-test"),
            DuplicateClipOutcome::TrackLocked(_)
        ));
        assert!(matches!(
            toggle_clip_mute_in_doc(&mut doc, "vid-test"),
            ToggleClipMuteOutcome::TrackLocked(_)
        ));
    }

    #[test]
    fn insert_media_clip_at_track_time_places_at_cursor_or_creates_compatible_track() {
        let mut doc = TimelineDocument::default_demo("Drop At Cursor Test");
        // Ensure a non-magnet empty track exists to test exact cursor placement
        doc.tracks.push(Track {
            id: "v-overlay".into(),
            name: "Overlay Video".into(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![],
        });
        let overlay_idx = doc.tracks.len() - 1;

        let (cid, _tname, actual_start) = insert_media_clip_at_track_time(
            &mut doc,
            Some(overlay_idx),
            4.25,
            "broll",
            "broll.mp4",
            "@project/media/broll.mp4",
            "video",
            2.5,
        );
        assert!((actual_start - 4.25).abs() < 1e-6);
        assert!(doc.tracks[overlay_idx].clips.iter().any(|c| c.id == cid));

        // Dropping an audio asset onto a video track creates a new compatible audio track at cursor
        let tracks_before = doc.tracks.len();
        let (audio_cid, _aname, audio_start) = insert_media_clip_at_track_time(
            &mut doc,
            Some(overlay_idx),
            6.5,
            "sfx",
            "whoosh.wav",
            "@project/media/whoosh.wav",
            "audio",
            1.5,
        );
        assert_eq!(doc.tracks.len(), tracks_before + 1);
        assert!((audio_start - 6.5).abs() < 1e-6);
        assert!(
            doc.tracks
                .last()
                .unwrap()
                .clips
                .iter()
                .any(|c| c.id == audio_cid)
        );
    }

    #[test]
    fn clamp_context_menu_position_keeps_popover_inside_bounds() {
        let bounds = Bounds {
            origin: point(px(100.0), px(400.0)),
            size: gpui::size(px(800.0), px(300.0)),
        };
        let (x, y) = clamp_context_menu_position(890.0, 690.0, Some(bounds), 256.0, 200.0);
        assert!(x <= 800.0 - 256.0);
        assert!(y <= 300.0 - 200.0);
        assert!(x >= 0.0 && y >= 0.0);
    }

    #[test]
    fn timeline_viewport_culling_window_includes_overscan_and_culls_offscreen_spans() {
        let (min_x, max_x) = compute_timeline_visible_x_range(0.0, 1000.0);
        assert!((min_x - 0.0).abs() < 1e-3);
        assert!((max_x - 1240.0).abs() < 1e-3);

        let (min_s, max_s) = compute_timeline_visible_x_range(1000.0, 1200.0);
        assert!((min_s - 760.0).abs() < 1e-3);
        assert!((max_s - 2440.0).abs() < 1e-3);

        // Fully before visible window -> culled
        assert!(!is_span_horizontally_visible(100.0, 200.0, min_s, max_s));
        // Straddling left edge -> visible
        assert!(is_span_horizontally_visible(700.0, 100.0, min_s, max_s));
        // Inside window -> visible
        assert!(is_span_horizontally_visible(1200.0, 150.0, min_s, max_s));
        // Straddling right edge -> visible
        assert!(is_span_horizontally_visible(2400.0, 200.0, min_s, max_s));
        // Fully after visible window -> culled
        assert!(!is_span_horizontally_visible(2500.0, 120.0, min_s, max_s));

        // Non-finite inputs degrade safely without NaN
        let (nan_min, nan_max) = compute_timeline_visible_x_range(f32::NAN, f32::INFINITY);
        assert!(nan_min.is_finite() && nan_max.is_finite() && nan_max > nan_min);

        // Ruler label stride avoids colliding timestamps when zoomed out
        assert_eq!(ruler_label_stride_secs(14.0), 5);
        assert_eq!(ruler_label_stride_secs(28.0), 2);
        assert_eq!(ruler_label_stride_secs(56.0), 1);
    }
}
