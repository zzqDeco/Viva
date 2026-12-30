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
use viva_timeline::{Clip, ClipKind};

use crate::inspector_view::slider_x_to_param_value;
use crate::workbench::{VivaWorkbench, action_btn, procedural_waveform_peaks};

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
    pub start_mouse_x: f32,
    pub orig_start: f64,
    pub orig_duration: f64,
    pub orig_media_start: f64,
    pub is_main_track: bool,
    pub min_start: f64,
    pub max_end: Option<f64>,
    pub shift_held: bool,
    pub moved: bool,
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

impl VivaWorkbench {
    fn scrub_to_window_x(&mut self, mouse_x: f32, cx: &mut Context<Self>) {
        let origin_x = self
            .ruler_bounds
            .lock()
            .map(|b| f32::from(b.origin.x))
            .unwrap_or(340.0 + TRACK_HEADER_WIDTH);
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
                self.trim_drag = Some(TrimDragState {
                    clip_id,
                    edge,
                    start_mouse_x: f32::from(event.position.x),
                    orig_start: clip.start,
                    orig_duration: clip.duration,
                    orig_media_start: clip_media_start(&clip.kind),
                    is_main_track,
                    min_start,
                    max_end,
                    shift_held: event.modifiers.shift,
                    moved: false,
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

        if let Some(ref mut drag) = self.trim_drag {
            if !event.dragging() {
                return;
            }
            let dx_px = f32::from(event.position.x) - drag.start_mouse_x;
            if dx_px.abs() >= 3.0 {
                drag.moved = true;
            }
            if !drag.moved {
                return;
            }
            let delta_sec = dx_px as f64 / self.timeline_px_per_sec.max(1.0) as f64;
            let (new_start, new_duration, media_delta) = compute_clamped_trimmed_clip_bounds(
                drag.edge,
                drag.orig_start,
                drag.orig_duration,
                delta_sec,
                drag.min_start,
                drag.max_end,
            );
            let target_id = drag.clip_id.clone();
            let orig_media_start = drag.orig_media_start;

            let mut updated = false;
            for track in &mut self.doc.tracks {
                if track.locked {
                    continue;
                }
                if let Some(clip) = track.clips.iter_mut().find(|c| c.id == target_id) {
                    let rate = clip.playback_rate.unwrap_or(1.0);
                    clip.start = new_start;
                    clip.duration = new_duration;
                    if media_delta.abs() > 1e-6 {
                        set_clip_media_start(&mut clip.kind, orig_media_start + media_delta * rate);
                    }
                    updated = true;
                    break;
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

        if let Some(drag) = self.trim_drag.take() {
            if drag.moved {
                if drag.is_main_track {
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
                let orig_start = track.clips[pos].start;
                let orig_duration = track.clips[pos].duration;
                let orig_end = orig_start + orig_duration;
                let (min_start, max_end) = if is_main_track {
                    let (prev_end, _) =
                        compute_neighbor_clamp_bounds(&track.clips, clip_id, orig_start, orig_end);
                    (prev_end, None)
                } else {
                    compute_neighbor_clamp_bounds(&track.clips, clip_id, orig_start, orig_end)
                };

                let clip = &mut track.clips[pos];
                let orig_media = clip_media_start(&clip.kind);
                let rate = clip.playback_rate.unwrap_or(1.0);
                let (new_start, new_duration, media_delta) = compute_clamped_trimmed_clip_bounds(
                    edge,
                    orig_start,
                    orig_duration,
                    delta_sec,
                    min_start,
                    max_end,
                );
                clip.start = new_start;
                clip.duration = new_duration;
                if media_delta.abs() > 1e-6 {
                    set_clip_media_start(&mut clip.kind, orig_media + media_delta * rate);
                }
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

        // Crisp red playhead handle marker on the ruler
        ruler_ticks = ruler_ticks.child(
            div()
                .absolute()
                .top_0()
                .bottom_0()
                .left(px((playhead_x - 1.0).max(0.0)))
                .w(px(2.0))
                .bg(rgb(0xEF4444)),
        );

        let ruler_wrapper = div()
            .pl(px(TRACK_HEADER_WIDTH + 16.0))
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    *ruler_bounds_ref.lock() = Some(first);
                }
            })
            .child(ruler_ticks);

        // Track Rows
        let mut tracks_col = div().flex().flex_col().gap_1p5().p_2();
        for track in &self.doc.tracks {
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
                let jump_start = clip.start + (clip.duration * 0.25).min(0.8);
                let title = clip.label.clone().unwrap_or_else(|| clip.id.clone());
                let badge = if !clip.effects.is_empty() {
                    format!("{title} [FX×{}]", clip.effects.len())
                } else if clip.anchor_start.is_some() {
                    format!("⚓ {title}")
                } else {
                    title
                };

                // Real 24-bucket normalized peak waveform bars for `<audio>` and unmuted `<video>` clips
                let audio_wave_info: Option<(&str, u32)> = match &clip.kind {
                    ClipKind::Audio { src, .. } => Some((
                        src.as_str(),
                        if track.muted { 0x64748B44 } else { 0xFBBF2466 },
                    )),
                    ClipKind::Video {
                        src, muted: false, ..
                    } => Some((
                        src.as_str(),
                        if track.muted { 0x64748B44 } else { 0x34D39955 },
                    )),
                    _ => None,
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
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            this.stop_playback();
                            this.selected_clip_id = Some(cid.clone());
                            this.playhead_sec = jump_start.clamp(0.0, this.doc.duration);
                            this.refresh_preview();
                            cx.notify();
                        }),
                    );

                if let Some((media_src, bar_color)) = audio_wave_info
                    && clip_w >= 24.0
                {
                    let peaks: Vec<f32> = self
                        .waveform_cache
                        .get(media_src)
                        .cloned()
                        .unwrap_or_else(|| procedural_waveform_peaks(media_src, 24));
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
                        .overflow_hidden()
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

            // Subtle vertical playhead line across each track lane
            lane = lane.child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(px((playhead_x - 0.5).max(0.0)))
                    .w(px(1.5))
                    .bg(rgba(0xEF4444AA)),
            );

            let tid_hide = track.id.clone();
            let tid_mute = track.id.clone();
            let tid_lock = track.id.clone();

            let header = div()
                .w(px(TRACK_HEADER_WIDTH))
                .h(px(40.0))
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
                        .overflow_hidden()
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

            tracks_col = tracks_col.child(
                div().flex().items_center().gap_2().child(header).child(
                    div()
                        .flex_1()
                        .h(px(40.0))
                        .rounded_md()
                        .bg(rgb(if track.hidden { 0x0A0E17 } else { 0x0E131E }))
                        .child(lane),
                ),
            );
        }

        let sel_label = self.selected_clip_id.as_deref().unwrap_or("无选中");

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
                    .bg(rgb(0x111622))
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .child(div().text_xs().text_color(rgb(0x94A3B8)).child(format!(
                        "多轨磁性时间线 · 播放头 {:.2}s · 选中: {} · 拖拽刻度尺搓洗 / 拖拽 [ ] 裁切边缘",
                        self.playhead_sec, sel_label
                    )))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(action_btn(
                                "nudge-start-l",
                                "起点-0.2s",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_start(-0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-start-r",
                                "起点+0.2s",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_start(0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-dur-l",
                                "时长-0.2s",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_duration(-0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "nudge-dur-r",
                                "时长+0.2s",
                                0x161E2E,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.nudge_selected_clip_duration(0.2, cx);
                                }),
                            ))
                            .child(action_btn(
                                "zm-out",
                                "缩小 -",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.timeline_px_per_sec =
                                        (this.timeline_px_per_sec - 12.0).max(24.0);
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "zm-in",
                                "放大 +",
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
                    .overflow_scroll()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(ruler_wrapper)
                            .child(tracks_col),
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
        .rounded_sm()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .bg(rgb(if active { active_bg } else { 0x1E293B }))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
        .on_mouse_down(MouseButton::Left, handler)
        .child(icon)
}
