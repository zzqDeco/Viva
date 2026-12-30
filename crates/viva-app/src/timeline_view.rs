//! Interactive Multi-Track Magnetic Timeline View:
//! - Sub-pixel mouse drag scrubbing across the Timecode Ruler with live Metal preview updates
//! - Pixel-exact absolute timeline clip positioning (`left = clip.start * px_per_sec`)
//! - Real 24-bucket audio waveform peak bars on `<audio>` and unmuted `<video>` clips
//! - Visual Transition badges (`⇄`) and Ducking envelope strips
//! - Drag & click Left/Right clip edge trim handles (`[`, `]`) with neighbor collision clamping & Main-Track Magnet ripple
//! - Per-track Lock (`🔒`), Mute (`🔇` with live playback hot-restart), and Hide (`👁`) header toggles

use gpui::{
    Context, CursorStyle, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, SharedString,
    Window, div, prelude::*, px, rgb, rgba,
};
use std::collections::HashSet;
use viva_timeline::{
    Clip, ClipKind, MarkerItem, SpeedKey, TimelineDocument, VolumePoint,
    slice_clip_curves_for_subspan,
};

use crate::inspector_view::slider_x_to_param_value;
use crate::workbench::{
    VivaWorkbench, WAVEFORM_DISPLAY_BARS, action_btn, procedural_waveform_peaks,
    slice_waveform_bars_for_clip,
};

pub const MIN_CLIP_DURATION_SEC: f64 = 0.2;
pub const MIN_CLIP_WIDTH_PX: f32 = 12.0;
const TRIM_CLICK_NUDGE_SEC: f64 = 0.25;
const TRACK_HEADER_WIDTH: f32 = 212.0;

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

/// Maps a marker's semantic `kind` (`"chapter"`, `"beat"`, `"todo"`, `"note"`, `"marker"`) to an
/// accent RGB color for the timecode ruler flag.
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
    let label_str = label.unwrap_or_else(|| format!("章节 #{idx} ({:.1}s)", rounded_t));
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
            .unwrap_or(344.0 + TRACK_HEADER_WIDTH + 16.0)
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
        self.commit_doc(&format!("在 {:.2}s 添加章节标记 '{}'", mk.t, mk.label));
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
        self.status_banner = format!("跳转至标记点 '{label}' ({target_t:.2}s)");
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
            self.commit_doc(&format!("删除章节标记 '{label}'"));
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

        // Double-click jumps playhead cleanly to clip start without starting a move drag
        if event.click_count >= 2 {
            self.playhead_sec = clip_start.clamp(0.0, self.doc.duration);
            self.refresh_preview();
            cx.notify();
            return;
        }

        if track.locked {
            self.status_banner = format!("轨道 '{}' 已锁定，解锁后才可拖拽移动片段", track.name);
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
                    self.status_banner =
                        format!("轨道 '{}' 已锁定，解锁后才可裁切边缘", track.name);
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
            if drag.param_name == "__clip_volume__" {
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
            if slider_drag.param_name == "__clip_volume__" && self.is_playing {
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
                            TrimEdge::Left => "入点",
                            TrimEdge::Right => "出点",
                        };
                        self.commit_doc(&format!("拖拽裁切片段 {} {}", drag.clip_id, edge_label));
                        cx.notify();
                    } else {
                        // Single click on `[` or `]` trims inward by 0.25s (Shift+Click extends outward)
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
                            self.commit_doc(&format!(
                                "拖拽移动片段 {clip_id} 至 {:.2}s",
                                final_start
                            ));
                        } else {
                            self.refresh_preview();
                        }
                        cx.notify();
                    } else {
                        // Single-click selects the clip without jumping the playhead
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
                    self.status_banner =
                        format!("轨道 '{}' 已锁定，解锁后才可裁切片段", track.name);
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
                TrimEdge::Left => "入点 [",
                TrimEdge::Right => "出点 ]",
            };
            self.commit_doc(&format!(
                "微调片段 {clip_id} {edge_label} ({delta_sec:+.2}s)"
            ));
            cx.notify();
        }
    }

    pub(crate) fn nudge_selected_clip_start(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在时间线选择一个片段".into();
            cx.notify();
            return;
        };
        let main_id = self.doc.main_magnet_track_id.clone();
        let mut is_main_track = false;
        let mut applied = false;
        for track in &mut self.doc.tracks {
            if let Some(pos) = track.clips.iter().position(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法移动起点", track.name);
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
            self.commit_doc(&format!("微调片段 {clip_id} 起点 ({delta_sec:+.2}s)"));
            cx.notify();
        }
    }

    pub(crate) fn nudge_selected_clip_duration(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在时间线选择一个片段".into();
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
                summary = Some(format!(
                    "{}轨道 {}",
                    if track.hidden { "隐藏" } else { "显示" },
                    track.name
                ));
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
                summary = Some(format!(
                    "{}轨道 {}",
                    if track.muted {
                        "静音"
                    } else {
                        "取消静音"
                    },
                    track.name
                ));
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
                summary = Some(format!(
                    "{}轨道 {}",
                    if track.locked { "锁定" } else { "解锁" },
                    track.name
                ));
                break;
            }
        }
        if let Some(msg) = summary {
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn render_timeline_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let pps = self.timeline_px_per_sec;
        let total_secs = self.doc.duration.ceil() as u32 + 2;
        let ruler_width = total_secs as f32 * pps;
        let playhead_x = (self.playhead_sec as f32 * pps).clamp(0.0, ruler_width);
        let ruler_bounds_ref = self.ruler_bounds.clone();

        // Interactive Timecode Ruler with smooth drag scrubbing
        let mut ruler_ticks = div()
            .id("timeline-ruler-scrub")
            .relative()
            .w(px(ruler_width))
            .h(px(28.0))
            .flex()
            .items_center()
            .bg(rgb(0x111622))
            .border_b_1()
            .border_color(rgb(0x1E293B))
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
            let is_near_playhead = (self.playhead_sec - sec as f64).abs() < 0.5;
            ruler_ticks = ruler_ticks.child(
                div()
                    .w(px(pps))
                    .h_full()
                    .px_1()
                    .flex()
                    .items_center()
                    .border_l_1()
                    .border_color(rgb(if is_near_playhead { 0xEF4444 } else { 0x1E293B }))
                    .bg(rgba(if is_near_playhead {
                        0xEF444422
                    } else {
                        0x00000000
                    }))
                    .text_xs()
                    .text_color(rgb(if is_near_playhead { 0xFCA5A5 } else { 0x64748B }))
                    .child(format!("{sec:02}s")),
            );
        }

        // Clickable Chapter / Cue Markers (`doc.markers`) rendered on the timecode ruler (Issue #48)
        // Left-click jumps to marker; Alt+Left-Click or Right-Click deletes the marker cleanly.
        for marker in &self.doc.markers {
            let marker_x = clip_timeline_left_px(marker.t, pps);
            let marker_color = marker_kind_color_hex(&marker.kind);
            let marker_bg = (marker_color << 8) | 0x2E;
            let marker_id = marker.id.clone();
            let marker_id_right = marker.id.clone();
            let marker_label = marker.label.clone();

            ruler_ticks = ruler_ticks.child(
                div()
                    .id(SharedString::from(format!("ruler-marker-{}", marker.id)))
                    .absolute()
                    .top(px(1.0))
                    .bottom(px(1.0))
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
                    .child(div().w(px(2.0)).h_full().bg(rgb(marker_color)))
                    .child(
                        div()
                            .px_1()
                            .h(px(16.0))
                            .max_w(px(118.0))
                            .overflow_hidden()
                            .rounded_r_sm()
                            .bg(rgba(marker_bg))
                            .border_1()
                            .border_color(rgb(marker_color))
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(rgb(0xFEF3C7))
                            .child(SharedString::from(format!("⚑ {marker_label}"))),
                    ),
            );
        }

        let ruler_wrapper = div()
            .w(px(ruler_width))
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    *ruler_bounds_ref.lock() = Some(first);
                }
            })
            .child(ruler_ticks);

        // 2-Column Sticky-Header Track Headers + Right Track Lanes (aligned row-by-row)
        let mut headers_col = div().p_2().flex().flex_col().gap_1p5();
        let mut lanes_col = div().py_2().flex().flex_col().gap_1p5();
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

            // Absolute-coordinate track lane: every clip sits pixel-exact at `clip.start * pps`
            let mut lane = div().relative().w(px(ruler_width)).h(px(40.0));

            for clip in sorted_clips {
                let clip_left = clip_timeline_left_px(clip.start, pps);
                let clip_w = clip_timeline_width_px(clip.duration, pps);
                let is_sel = self.selected_clip_id.as_deref() == Some(clip.id.as_str());
                let bg_hex = if track.hidden {
                    0x1E293B
                } else {
                    match &clip.kind {
                        ClipKind::Component {
                            composition_src, ..
                        } => {
                            if composition_src.contains("caption") {
                                0x4C1D95
                            } else {
                                0x0369A1
                            }
                        }
                        ClipKind::Video { .. } => 0x065F46,
                        ClipKind::Image { .. } => 0x1E40AF,
                        ClipKind::Audio { .. } => 0x78350F,
                    }
                };
                let cid = clip.id.clone();
                let cid_left = clip.id.clone();
                let cid_right = clip.id.clone();
                let title = clip.label.clone().unwrap_or_else(|| clip.id.clone());
                let badge = if !clip.effects.is_empty() {
                    format!("{title} [FX×{}]", clip.effects.len())
                } else if clip.anchor_start.is_some() {
                    format!("⚓ {title}")
                } else {
                    title
                };

                // Real sub-range `[media_start..media_end]` resampled 24-bar audio waveform (Issue #48)
                let audio_wave_info: Option<(&str, f64, f64, u32)> = match &clip.kind {
                    ClipKind::Audio {
                        src, media_start, ..
                    } => {
                        let consumed = if let Some(ref curve) = clip.speed_curve {
                            curve.consumed_source_duration(clip.duration)
                        } else {
                            clip.duration
                                * clip.playback_rate.unwrap_or(1.0).abs().clamp(0.125, 16.0)
                        };
                        Some((
                            src.as_str(),
                            *media_start,
                            consumed,
                            if track.muted { 0x64748B44 } else { 0xFBBF2466 },
                        ))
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
                        Some((
                            src.as_str(),
                            *media_start,
                            consumed,
                            if track.muted { 0x64748B44 } else { 0x34D39955 },
                        ))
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

                let mut clip_body = div()
                    .id(SharedString::from(format!("clip-body-{}", clip.id)))
                    .relative()
                    .flex_1()
                    .h_full()
                    .px_1()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .cursor(body_cursor)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            this.begin_clip_move_drag(track_idx, cid.clone(), event, window, cx);
                            cx.stop_propagation();
                        }),
                    );

                if let Some((media_src, media_start, consumed_dur, bar_color)) = audio_wave_info
                    && clip_w >= 24.0
                {
                    let peaks: Vec<f32> =
                        if let Some((total_dur, raw_peaks)) = self.waveform_cache.get(media_src) {
                            slice_waveform_bars_for_clip(
                                *total_dur,
                                raw_peaks,
                                media_start,
                                consumed_dur,
                                WAVEFORM_DISPLAY_BARS,
                            )
                        } else {
                            procedural_waveform_peaks(media_src, WAVEFORM_DISPLAY_BARS)
                        };
                    let bar_count = ((clip_w - 14.0) / 3.0).floor().clamp(4.0, 24.0) as usize;
                    let mut wave_row = div()
                        .absolute()
                        .inset_0()
                        .px(px(2.0))
                        .pb(px(2.0))
                        .flex()
                        .items_end()
                        .gap(px(1.0));
                    for idx in 0..bar_count {
                        let src_idx = if peaks.is_empty() {
                            0
                        } else {
                            (idx * peaks.len()) / bar_count.max(1)
                        };
                        let peak = peaks.get(src_idx).copied().unwrap_or(0.25).clamp(0.08, 1.0);
                        let bar_h = (peak * 18.0).clamp(2.0, 18.0);
                        wave_row = wave_row.child(
                            div()
                                .flex_1()
                                .min_w(px(1.0))
                                .h(px(bar_h))
                                .rounded_sm()
                                .bg(rgba(bar_color)),
                        );
                    }
                    clip_body = clip_body.child(wave_row);
                }

                clip_body = clip_body.child(
                    div()
                        .relative()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .truncate()
                        .child(SharedString::from(badge)),
                );

                let handle_w = if clip_w >= 42.0 {
                    12.0
                } else if clip_w >= 20.0 {
                    4.0
                } else {
                    0.0
                };

                let mut clip_card = div()
                    .id(SharedString::from(format!("clip-box-{}", clip.id)))
                    .absolute()
                    .left(px(clip_left))
                    .top(px(3.0))
                    .w(px(clip_w))
                    .h(px(34.0))
                    .rounded_md()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .bg(rgb(bg_hex))
                    .border_2()
                    .border_color(rgb(if is_sel { 0x38BDF8 } else { 0x1E293B }))
                    .text_xs()
                    .text_color(rgb(if track.hidden { 0x94A3B8 } else { 0xF8FAFC }));

                if handle_w > 0.0 {
                    let left_handle = div()
                        .id(SharedString::from(format!("trim-l-{}", clip.id)))
                        .w(px(handle_w))
                        .h_full()
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor(CursorStyle::ResizeLeftRight)
                        .bg(rgba(if is_sel { 0x38BDF844 } else { 0x00000033 }))
                        .hover(|s| s.bg(rgb(0x0284C7)))
                        .text_xs()
                        .text_color(rgb(0xE0F2FE))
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
                        )
                        .child(if handle_w >= 10.0 { "[" } else { "" });

                    let right_handle = div()
                        .id(SharedString::from(format!("trim-r-{}", clip.id)))
                        .w(px(handle_w))
                        .h_full()
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor(CursorStyle::ResizeLeftRight)
                        .bg(rgba(if is_sel { 0x38BDF844 } else { 0x00000033 }))
                        .hover(|s| s.bg(rgb(0x0284C7)))
                        .text_xs()
                        .text_color(rgb(0xE0F2FE))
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
                        )
                        .child(if handle_w >= 10.0 { "]" } else { "" });

                    clip_card = clip_card
                        .child(left_handle)
                        .child(clip_body)
                        .child(right_handle);
                } else {
                    clip_card = clip_card.child(clip_body);
                }

                lane = lane.child(clip_card);
            }

            // Ducking envelope strips for tracks with `duck_spans`
            for (didx, duck) in track.duck_spans.iter().enumerate() {
                if duck.end <= duck.start + 1e-4 {
                    continue;
                }
                let duck_left = clip_timeline_left_px(duck.start, pps);
                let duck_w = ((duck.end - duck.start) as f32 * pps).max(4.0);
                let duck_h =
                    (6.0 + (1.0 - duck.gain.clamp(0.0, 1.0) as f32) * 14.0).clamp(6.0, 20.0);
                let duck_db = if duck.gain > 1e-4 {
                    20.0 * duck.gain.log10()
                } else {
                    -60.0
                };
                let mut strip = div()
                    .id(SharedString::from(format!("duck-{}-{didx}", track.id)))
                    .absolute()
                    .left(px(duck_left))
                    .bottom(px(2.0))
                    .w(px(duck_w))
                    .h(px(duck_h))
                    .rounded_sm()
                    .bg(rgba(0xF59E0B38))
                    .border_t_1()
                    .border_color(rgb(0xF59E0B))
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .px_1();
                if duck_w >= 38.0 {
                    strip = strip.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xFEF3C7))
                            .child(SharedString::from(format!("🔉{duck_db:.0}dB"))),
                    );
                }
                lane = lane.child(strip);
            }

            // Visual Transition badges (`⇄`) at `tr.start * px_per_sec`
            for tr in &self.doc.transitions {
                if !track_clip_ids.contains(tr.from.as_str())
                    && !track_clip_ids.contains(tr.to.as_str())
                {
                    continue;
                }
                let tr_left = clip_timeline_left_px(tr.start, pps);
                let tr_w = (tr.duration.max(0.0) as f32 * pps).max(20.0);
                let tr_mid = (tr.start + tr.duration * 0.5).clamp(0.0, self.doc.duration);
                let tr_desc = format!(
                    "转场 {} ({} -> {}, {:.2}s – {:.2}s)",
                    tr.transition_type,
                    tr.from,
                    tr.to,
                    tr.start,
                    tr.start + tr.duration
                );
                lane = lane.child(
                    div()
                        .id(SharedString::from(format!(
                            "tr-badge-{}-{}",
                            track.id, tr.id
                        )))
                        .absolute()
                        .left(px(tr_left))
                        .top(px(1.0))
                        .w(px(tr_w))
                        .h(px(16.0))
                        .rounded_sm()
                        .cursor_pointer()
                        .bg(rgba(0x0284C744))
                        .border_1()
                        .border_color(rgb(0x38BDF8))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .text_color(rgb(0xE0F2FE))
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
                        .child("⇄"),
                );
            }

            let tid_hide = track.id.clone();
            let tid_mute = track.id.clone();
            let tid_lock = track.id.clone();

            let header = div()
                .w(px(TRACK_HEADER_WIDTH))
                .h(px(40.0))
                .flex_shrink_0()
                .px_2()
                .rounded_md()
                .bg(rgb(if track.locked { 0x1C1917 } else { 0x131926 }))
                .border_1()
                .border_color(rgb(if track.locked {
                    0xB45309
                } else if track.hidden {
                    0x475569
                } else {
                    0x1E293B
                }))
                .flex()
                .items_center()
                .justify_between()
                .gap_1()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .truncate()
                        .text_xs()
                        .text_color(rgb(if track.hidden { 0x64748B } else { 0xCBD5E1 }))
                        .child(SharedString::from(if is_main_magnet {
                            format!("🧲 {}", track.name)
                        } else {
                            track.name.clone()
                        })),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .gap_0p5()
                        .child(track_toggle_btn(
                            format!("trk-hide-{}", track.id),
                            "👁",
                            track.hidden,
                            0x475569,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.toggle_track_hidden(&tid_hide, cx);
                            }),
                        ))
                        .child(track_toggle_btn(
                            format!("trk-mute-{}", track.id),
                            "🔇",
                            track.muted,
                            0x991B1B,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.toggle_track_muted(&tid_mute, cx);
                            }),
                        ))
                        .child(track_toggle_btn(
                            format!("trk-lock-{}", track.id),
                            "🔒",
                            track.locked,
                            0xB45309,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.toggle_track_locked(&tid_lock, cx);
                            }),
                        )),
                );

            headers_col = headers_col.child(header);
            lanes_col = lanes_col.child(
                div()
                    .w(px(ruler_width))
                    .h(px(40.0))
                    .rounded_md()
                    .bg(rgb(if track.hidden { 0x0A0E17 } else { 0x0E131E }))
                    .child(lane),
            );
        }

        let sel_label = self.selected_clip_id.as_deref().unwrap_or("无选中");

        let sticky_headers_col = div()
            .w(px(TRACK_HEADER_WIDTH + 16.0))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .border_r_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .h(px(28.0))
                    .px_2()
                    .bg(rgb(0x111622))
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .flex()
                    .items_center()
                    .text_xs()
                    .text_color(rgb(0x94A3B8))
                    .child(format!("轨道 ({} 轨)", self.doc.tracks.len())),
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
                    // One continuous full-height vertical red playhead spanning ruler + all lanes
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px((playhead_x - 1.0).max(0.0)))
                            .w(px(2.0))
                            .bg(rgb(0xEF4444)),
                    ),
            );

        div()
            .h(px(268.0))
            .flex()
            .flex_col()
            .bg(rgb(0x0B0F18))
            .border_t_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .h(px(34.0))
                    .px_3()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .bg(rgb(0x111622))
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_xs()
                            .text_color(rgb(0x94A3B8))
                            .child(format!(
                                "播放头 {:.2}s · 选中: {}",
                                self.playhead_sec, sel_label
                            )),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(action_btn(
                                "btn-add-marker",
                                "＋ 标记",
                                0x92400E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.add_marker_at_playhead(cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-start-l",
                                "起点-",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_start(-0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-start-r",
                                "起点+",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_start(0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-dur-l",
                                "时长-",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_duration(-0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-dur-r",
                                "时长+",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_duration(0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "zm-out",
                                "－",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.timeline_px_per_sec =
                                        (this.timeline_px_per_sec - 12.0).max(24.0);
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "zm-in",
                                "＋",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.timeline_px_per_sec =
                                        (this.timeline_px_per_sec + 12.0).min(140.0);
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .id("timeline-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .w_full()
                            .child(sticky_headers_col)
                            .child(right_lanes_canvas),
                    ),
            )
    }
}

fn track_toggle_btn<F>(
    id: String,
    icon: &'static str,
    active: bool,
    active_bg: u32,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
{
    div()
        .id(SharedString::from(id))
        .w(px(22.0))
        .h(px(22.0))
        .flex_shrink_0()
        .rounded_sm()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .bg(rgb(if active { active_bg } else { 0x1E293B }))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(icon)
}
