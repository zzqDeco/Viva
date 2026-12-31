//! Contextual clip Inspector (owned by `inspector`).

pub mod property_row;
pub mod sections;
pub mod state;

pub use property_row::{PropertyRow, ScrubSlider, nudge_slider_value, value_differs_from_default};
pub use state::{InspectorSection, InspectorUiState};

use crate::ui::components::{ButtonSize, ButtonVariant, Icon, IconButton, IconName, PanelHeader};
use crate::ui::inspector::sections::{
    PARAM_FADE_IN, PARAM_FADE_OUT, PARAM_SPEED, PARAM_TX_OPACITY, PARAM_TX_ROTATION,
    PARAM_TX_SCALE_X, PARAM_TX_SCALE_Y, PARAM_TX_X, PARAM_TX_Y, PARAM_VOLUME,
    render_ai_analysis_section, render_audio_section, render_captions_section,
    render_color_lut_section, render_effects_section, render_empty_inspector_state,
    render_qa_section, render_transform_section,
};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;
use gpui::{
    ClickEvent, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _,
};
use rust_i18n::t;
use viva_timeline::{
    Clip, ClipKind, SpeedKey, VolumeEnvelope, VolumePoint, clear_clip_overrides,
    parse_clip_overrides, set_clip_overrides,
};

/// Structural default width of the contextual Inspector panel when mounted by `AppShell`.
pub const INSPECTOR_WIDTH_PX: f32 = 300.0;

/// Returns the effective average playback speed for `clip`.
/// When `clip.speed_curve` is present, computes the time-averaged speed over `[0, duration]`
/// from the curve integral instead of reading `clip.playback_rate`.
pub(crate) fn effective_clip_speed(clip: &Clip) -> f64 {
    if let Some(ref curve) = clip.speed_curve {
        if curve.keys.is_empty() {
            return 1.0;
        }
        if clip.duration > 1e-6 {
            curve.consumed_source_duration(clip.duration) / clip.duration
        } else {
            curve.keys.iter().map(|k| k.rate).sum::<f64>() / curve.keys.len() as f64
        }
    } else {
        clip.playback_rate.unwrap_or(1.0)
    }
}

/// Applies a speed adjustment to `clip` without creating `FC1805` conflicts.
/// When `clip.speed_curve` is present, scales keyframe rates proportionally (each clamped to
/// `0.1..=16.0`) and keeps `clip.playback_rate = None`.
pub(crate) fn apply_clip_speed_to_clip(clip: &mut Clip, rate: f64) -> bool {
    let clamped = ((rate.clamp(0.25, 4.0)) * 100.0).round() / 100.0;
    if let Some(ref mut curve) = clip.speed_curve {
        let had_playback_rate = clip.playback_rate.take().is_some();
        if curve.keys.is_empty() {
            if (clamped - 1.0).abs() < 1e-4 && !had_playback_rate {
                return false;
            }
            curve.keys.push(SpeedKey {
                t: 0.0,
                rate: clamped.clamp(0.1, 16.0),
                ease: "linear".to_string(),
            });
            return true;
        }
        let current_avg = if clip.duration > 1e-6 {
            curve.consumed_source_duration(clip.duration) / clip.duration
        } else {
            curve.keys.iter().map(|k| k.rate).sum::<f64>() / curve.keys.len() as f64
        };
        if (current_avg - clamped).abs() < 1e-4 && !had_playback_rate {
            return false;
        }
        if current_avg > 1e-6 {
            let scale = clamped / current_avg;
            for key in &mut curve.keys {
                let scaled = (key.rate * scale).clamp(0.1, 16.0);
                key.rate = (scaled * 1000.0).round() / 1000.0;
            }
        } else {
            let fallback = clamped.clamp(0.1, 16.0);
            for key in &mut curve.keys {
                key.rate = fallback;
            }
        }
        true
    } else {
        let prev = clip.playback_rate.unwrap_or(1.0);
        if (prev - clamped).abs() < 1e-4 {
            return false;
        }
        clip.playback_rate = Some(clamped);
        true
    }
}

/// Reads effective `(fade_in_sec, fade_out_sec)` for `clip`.
/// For curved clips (`clip.speed_curve.is_some()`), derives fades from `clip.volume_envelope`.
pub(crate) fn effective_clip_fades(clip: &Clip) -> (f64, f64) {
    let dur = clip.duration.max(0.0);
    if clip.speed_curve.is_none() {
        return (
            clip.fade_in.unwrap_or(0.0).clamp(0.0, dur),
            clip.fade_out.unwrap_or(0.0).clamp(0.0, dur),
        );
    }
    let Some(ref env) = clip.volume_envelope else {
        return (0.0, 0.0);
    };
    if env.points.len() < 2 {
        return (0.0, 0.0);
    }
    let mut pts = env.points.clone();
    pts.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));

    let fade_in = if pts[0].t <= 1e-4
        && pts[0].gain <= 1e-4
        && pts[1].gain > 1e-4
        && pts[1].t > pts[0].t + 1e-4
    {
        pts[1].t.clamp(0.0, dur)
    } else {
        0.0
    };

    let last = &pts[pts.len() - 1];
    let prev = &pts[pts.len() - 2];
    let fade_out = if dur > 1e-4
        && (last.t - dur).abs() <= 1e-3
        && last.gain <= 1e-4
        && prev.gain > 1e-4
        && last.t > prev.t + 1e-4
    {
        (dur - prev.t).clamp(0.0, dur)
    } else {
        0.0
    };

    (fade_in, fade_out)
}

/// Applies fade-in or fade-out timing to `clip` without triggering `FC1807` on curved clips.
/// When `clip.speed_curve.is_some()`, writes linear ramp points into `clip.volume_envelope`
/// while clearing `clip.fade_in = None` and `clip.fade_out = None`.
pub(crate) fn apply_clip_fade_to_clip(clip: &mut Clip, is_fade_in: bool, sec: f64) -> bool {
    let dur = clip.duration.max(0.0);
    let clamped = ((sec.clamp(0.0, dur)) * 100.0).round() / 100.0;

    if clip.speed_curve.is_some() {
        let had_legacy_fade = clip.fade_in.take().is_some() || clip.fade_out.take().is_some();
        let (cur_in, cur_out) = effective_clip_fades(clip);
        let (new_in, new_out) = if is_fade_in {
            (clamped, cur_out)
        } else {
            (cur_in, clamped)
        };
        if (new_in - cur_in).abs() < 1e-4 && (new_out - cur_out).abs() < 1e-4 && !had_legacy_fade {
            return false;
        }

        let interior_custom: Vec<VolumePoint> = clip
            .volume_envelope
            .as_ref()
            .map(|env| {
                let mut pts = env.points.clone();
                pts.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
                pts.into_iter()
                    .filter(|pt| {
                        pt.t > 1e-4
                            && pt.t < dur - 1e-4
                            && (pt.gain - 1.0).abs() > 1e-3
                            && pt.gain.is_finite()
                    })
                    .collect()
            })
            .unwrap_or_default();

        let has_in = new_in > 1e-4 && dur > 2e-3;
        let has_out = new_out > 1e-4 && dur > 2e-3;

        if !has_in && !has_out {
            if interior_custom.is_empty() {
                clip.volume_envelope = None;
            } else {
                clip.volume_envelope = Some(VolumeEnvelope {
                    version: 1,
                    points: interior_custom,
                });
            }
            return true;
        }

        let mut points: Vec<VolumePoint> = Vec::new();
        if has_in && has_out {
            let in_t = new_in.clamp(1e-3, dur);
            let out_t = (dur - new_out).clamp(0.0, dur);
            if in_t < out_t - 1e-3 {
                points.push(VolumePoint { t: 0.0, gain: 0.0 });
                points.push(VolumePoint { t: in_t, gain: 1.0 });
                for pt in interior_custom {
                    if pt.t > in_t + 1e-3 && pt.t < out_t - 1e-3 {
                        points.push(pt);
                    }
                }
                points.push(VolumePoint {
                    t: out_t,
                    gain: 1.0,
                });
                points.push(VolumePoint { t: dur, gain: 0.0 });
            } else {
                let mid = ((new_in / (new_in + new_out)) * dur).clamp(1e-3, (dur - 1e-3).max(1e-3));
                points.push(VolumePoint { t: 0.0, gain: 0.0 });
                points.push(VolumePoint { t: mid, gain: 1.0 });
                points.push(VolumePoint { t: dur, gain: 0.0 });
            }
        } else if has_in {
            let in_t = new_in.clamp(1e-3, dur);
            points.push(VolumePoint { t: 0.0, gain: 0.0 });
            points.push(VolumePoint { t: in_t, gain: 1.0 });
            for pt in interior_custom {
                if pt.t > in_t + 1e-3 && pt.t < dur - 1e-3 {
                    points.push(pt);
                }
            }
        } else {
            let out_t = (dur - new_out).clamp(0.0, (dur - 1e-3).max(0.0));
            for pt in interior_custom {
                if pt.t > 1e-3 && pt.t < out_t - 1e-3 {
                    points.push(pt);
                }
            }
            points.push(VolumePoint {
                t: out_t,
                gain: 1.0,
            });
            points.push(VolumePoint { t: dur, gain: 0.0 });
        }

        // Enforce strictly increasing timestamps in [0.0, dur] for FC1601 safety.
        let mut sanitized: Vec<VolumePoint> = Vec::with_capacity(points.len());
        for mut pt in points {
            pt.t = pt.t.clamp(0.0, dur);
            pt.gain = pt.gain.clamp(0.0, 4.0);
            if let Some(last) = sanitized.last()
                && pt.t <= last.t + 1e-6
            {
                continue;
            }
            sanitized.push(pt);
        }

        clip.volume_envelope = if sanitized.is_empty() {
            None
        } else {
            Some(VolumeEnvelope {
                version: 1,
                points: sanitized,
            })
        };
        true
    } else {
        let value = if clamped <= 1e-4 { None } else { Some(clamped) };
        if is_fade_in {
            if clip.fade_in == value {
                return false;
            }
            clip.fade_in = value;
        } else {
            if clip.fade_out == value {
                return false;
            }
            clip.fade_out = value;
        }
        true
    }
}

/// Applies a live string edit to a `<component>` clip's `variables` map.
pub(crate) fn apply_component_variable_edit(
    clip: &mut Clip,
    var_key: &str,
    raw_text: &str,
) -> bool {
    let ClipKind::Component {
        ref mut variables, ..
    } = clip.kind
    else {
        return false;
    };
    let next_val = match variables.get(var_key) {
        Some(serde_json::Value::String(prev)) => {
            if prev == raw_text {
                return false;
            }
            serde_json::Value::String(raw_text.to_string())
        }
        Some(prev) => {
            let parsed = serde_json::from_str::<serde_json::Value>(raw_text)
                .unwrap_or_else(|_| serde_json::Value::String(raw_text.to_string()));
            if prev == &parsed {
                return false;
            }
            parsed
        }
        None => serde_json::Value::String(raw_text.to_string()),
    };
    variables.insert(var_key.to_string(), next_val);
    true
}

impl VivaWorkbench {
    /// Returns a reference to the contextual Inspector UI state.
    ///
    /// Note: once `shell` adds `pub(crate) inspector_ui: InspectorUiState` to `VivaWorkbench`,
    /// switch this helper to return `&self.inspector_ui` directly so dismissal & collapse persist
    /// cleanly across frames on the workbench entity.
    pub(crate) fn inspector_ui_state(&self) -> &InspectorUiState {
        &self.inspector_ui
    }

    pub(crate) fn inspector_ui_state_mut(&mut self) -> &mut InspectorUiState {
        &mut self.inspector_ui
    }

    /// Returns whether the contextual Inspector tab is currently active inside the unified Right Dock.
    #[allow(dead_code)]
    pub(crate) fn is_inspector_visible(&self) -> bool {
        self.shell.layout.right_dock_open
            && self.shell.layout.right_dock_tab == crate::ui::shell::RightDockTab::Inspector
    }

    /// Renders the full contextual Inspector panel (`PanelHeader` + collapsible sections).
    pub(crate) fn render_inspector_panel(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let t = cx.viva_theme().clone();
        self.inspector_ui
            .sync_selection(self.selected_clip_id.as_deref());

        let found_clip = self.selected_clip_id.as_ref().and_then(|id| {
            self.doc.tracks.iter().find_map(|tr| {
                tr.clips
                    .iter()
                    .find(|c| &c.id == id)
                    .map(|c| (c.clone(), tr.locked))
            })
        });

        let (header_title, header_subtitle, header_icon) =
            if let Some((ref clip, locked)) = found_clip {
                let kind_icon = match clip.kind {
                    ClipKind::Video { .. } => IconName::Film,
                    ClipKind::Audio { .. } => IconName::Music,
                    ClipKind::Image { .. } => IconName::Image,
                    ClipKind::Component { .. } => IconName::Layers,
                };
                let title = clip
                    .label
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| clip.id.clone());
                let mut sub = t!(
                    "inspector.header.clip_range",
                    start = format!("{:.2}", clip.start),
                    end = format!("{:.2}", clip.end()),
                    duration = format!("{:.2}", clip.duration)
                )
                .into_owned();
                if locked {
                    sub.push_str(" · ");
                    sub.push_str(&t!("inspector.header.locked_hint"));
                }
                (
                    SharedString::from(title),
                    Some(SharedString::from(sub)),
                    kind_icon,
                )
            } else {
                (
                    SharedString::from(t!("inspector.header.title").into_owned()),
                    None,
                    IconName::SlidersHorizontal,
                )
            };

        let dismiss_clip_id = self.selected_clip_id.clone();
        let header = PanelHeader::new(header_title)
            .icon(header_icon)
            .when_some(header_subtitle, |h, sub| h.subtitle(sub))
            .action(
                IconButton::new("btn-inspector-close", IconName::X)
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Sm)
                    .tooltip(t!("inspector.header.close").into_owned())
                    .accessibility_label(t!("inspector.header.close").into_owned())
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.inspector_ui.dismiss_for(dismiss_clip_id.as_deref());
                        if dismiss_clip_id.is_none() {
                            this.last_qa = None;
                        }
                        this.focus_right_dock_tab(crate::ui::shell::RightDockTab::Assistant, cx);
                    })),
            );

        let mut scroll_body = div()
            .id("inspector-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col();

        // Dismissible QA review report card
        if let Some(qa) = self.last_qa.clone() {
            scroll_body = scroll_body.child(render_qa_section(&qa, &self.inspector_ui, window, cx));
        }

        if let Some((ref clip, locked)) = found_clip {
            let is_visual = matches!(
                clip.kind,
                ClipKind::Video { .. } | ClipKind::Image { .. } | ClipKind::Component { .. }
            );
            let has_audio = matches!(clip.kind, ClipKind::Audio { .. } | ClipKind::Video { .. });

            if is_visual {
                scroll_body =
                    scroll_body.child(render_transform_section(self, clip, locked, window, cx));
            }
            scroll_body = scroll_body.child(render_effects_section(self, clip, locked, window, cx));
            if has_audio {
                scroll_body =
                    scroll_body.child(render_audio_section(self, clip, locked, window, cx));
            }
            if is_visual {
                scroll_body =
                    scroll_body.child(render_color_lut_section(self, clip, locked, window, cx));
            }
            scroll_body =
                scroll_body.child(render_captions_section(self, clip, locked, window, cx));
            scroll_body = scroll_body.child(render_ai_analysis_section(self, clip, window, cx));
        } else if self.last_qa.is_none() {
            scroll_body = scroll_body.child(render_empty_inspector_state(cx));
        }

        let locked_banner = found_clip.as_ref().is_some_and(|(_, locked)| *locked);

        div()
            .w_full()
            .h_full()
            .flex()
            .flex_col()
            .bg(t.colors.bg.panel)
            .child(header)
            .when(locked_banner, |el| {
                el.child(
                    div()
                        .w_full()
                        .px(t.spacing.md)
                        .py(t.spacing.xs)
                        .bg(t.colors.warning_muted)
                        .border_b_1()
                        .border_color(t.colors.border.subtle)
                        .flex()
                        .items_center()
                        .gap(t.spacing.xs)
                        .child(Icon::new(IconName::Lock).sm().color(t.colors.warning))
                        .child(
                            div()
                                .text_size(t.typography.caption)
                                .text_color(t.colors.warning)
                                .child(t!("common.error.locked_track").into_owned()),
                        ),
                )
            })
            .child(scroll_body)
    }

    /// Unified parameter write path supporting effect params plus Transform and Audio virtual keys.
    pub(crate) fn apply_inspector_param_value(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        match param_name {
            PARAM_VOLUME => {
                if let Some(vol) = value.as_f64() {
                    self.set_clip_volume_coalesced(clip_id, vol, true, cx);
                }
            }
            PARAM_FADE_IN => {
                if let Some(sec) = value.as_f64() {
                    self.set_clip_fade_sec(clip_id, true, sec, coalesce, cx);
                }
            }
            PARAM_FADE_OUT => {
                if let Some(sec) = value.as_f64() {
                    self.set_clip_fade_sec(clip_id, false, sec, coalesce, cx);
                }
            }
            PARAM_SPEED => {
                if let Some(rate) = value.as_f64() {
                    self.set_clip_playback_rate(clip_id, rate, coalesce, cx);
                }
            }
            PARAM_TX_X | PARAM_TX_Y | PARAM_TX_SCALE_X | PARAM_TX_SCALE_Y | PARAM_TX_ROTATION
            | PARAM_TX_OPACITY => {
                if let Some(v) = value.as_f64() {
                    self.set_clip_transform_field(clip_id, param_name, v, coalesce, cx);
                }
            }
            _ => {
                if coalesce {
                    self.set_effect_param_value_coalesced(clip_id, fx_idx, param_name, value, cx);
                } else {
                    self.set_effect_param_value(clip_id, fx_idx, param_name, value, cx);
                }
            }
        }
    }

    pub(crate) fn set_clip_transform_field(
        &mut self,
        clip_id: &str,
        field: &str,
        value: f64,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                let mut overrides = parse_clip_overrides(clip)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                match field {
                    PARAM_TX_X => overrides.x = Some((value.clamp(-1920.0, 1920.0)).round()),
                    PARAM_TX_Y => overrides.y = Some((value.clamp(-1080.0, 1080.0)).round()),
                    PARAM_TX_SCALE_X => {
                        overrides.scale_x = Some((value.clamp(0.1, 4.0) * 100.0).round() / 100.0)
                    }
                    PARAM_TX_SCALE_Y => {
                        overrides.scale_y = Some((value.clamp(0.1, 4.0) * 100.0).round() / 100.0)
                    }
                    PARAM_TX_ROTATION => {
                        overrides.rotation =
                            Some((value.clamp(-180.0, 180.0) * 10.0).round() / 10.0)
                    }
                    PARAM_TX_OPACITY => {
                        overrides.opacity = Some((value.clamp(0.0, 1.0) * 100.0).round() / 100.0)
                    }
                    _ => return,
                }
                if set_clip_overrides(clip, &overrides).is_ok() {
                    updated = true;
                }
                break;
            }
        }
        if updated {
            let msg = t!("inspector.status.transform_updated", clip = clip_id).into_owned();
            if coalesce {
                self.commit_doc_coalesced(&msg, clip_id, field);
            } else {
                self.commit_doc(&msg);
            }
            cx.notify();
        }
    }

    pub(crate) fn set_clip_fit_mode(
        &mut self,
        clip_id: &str,
        fit_mode: &str,
        cx: &mut Context<Self>,
    ) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                let mut overrides = parse_clip_overrides(clip)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                overrides.fit_mode = Some(fit_mode.to_string());
                if set_clip_overrides(clip, &overrides).is_ok() {
                    updated = true;
                }
                break;
            }
        }
        if updated {
            let msg = t!("inspector.status.transform_updated", clip = clip_id).into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn reset_clip_transform(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                clear_clip_overrides(clip);
                updated = true;
                break;
            }
        }
        if updated {
            let msg = t!("inspector.status.transform_reset", clip = clip_id).into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn set_clip_fade_sec(
        &mut self,
        clip_id: &str,
        is_fade_in: bool,
        sec: f64,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                updated = apply_clip_fade_to_clip(clip, is_fade_in, sec);
                break;
            }
        }
        if updated {
            let msg = t!("inspector.status.fade_updated", clip = clip_id).into_owned();
            let key = if is_fade_in {
                PARAM_FADE_IN
            } else {
                PARAM_FADE_OUT
            };
            if coalesce {
                self.commit_doc_coalesced(&msg, clip_id, key);
            } else {
                self.commit_doc(&msg);
            }
            cx.notify();
        }
    }

    pub(crate) fn set_clip_playback_rate(
        &mut self,
        clip_id: &str,
        rate: f64,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        let clamped = ((rate.clamp(0.25, 4.0)) * 100.0).round() / 100.0;
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                updated = apply_clip_speed_to_clip(clip, clamped);
                break;
            }
        }
        if updated {
            let msg = t!(
                "inspector.status.speed_updated",
                clip = clip_id,
                rate = format!("{clamped:.2}")
            )
            .into_owned();
            if coalesce {
                self.commit_doc_coalesced(&msg, clip_id, PARAM_SPEED);
            } else {
                self.commit_doc(&msg);
            }
            cx.notify();
        }
    }

    pub(crate) fn set_component_variable(
        &mut self,
        clip_id: &str,
        var_key: &str,
        raw_text: String,
        cx: &mut Context<Self>,
    ) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                updated = apply_component_variable_edit(clip, var_key, &raw_text);
                break;
            }
        }
        if updated {
            let msg = t!(
                "inspector.status.component_var_updated",
                clip = clip_id,
                key = var_key
            )
            .into_owned();
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn toggle_clip_muted(&mut self, clip_id: &str, cx: &mut Context<Self>) {
        let mut updated = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                if let ClipKind::Video { ref mut muted, .. } = clip.kind {
                    *muted = !*muted;
                    updated = true;
                }
                break;
            }
        }
        if updated {
            let msg = t!("inspector.status.mute_toggled", clip = clip_id).into_owned();
            self.commit_doc(&msg);
            if self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use viva_timeline::{ComponentBackend, SpeedCurve, TimelineDocument, Track};

    fn make_curved_video_doc() -> TimelineDocument {
        let mut doc = TimelineDocument::default_demo("Curved Clip Test");
        let clip = Clip {
            id: "curved-v1".into(),
            label: Some("Curved Shot".into()),
            start: 0.0,
            duration: 4.0,
            playback_rate: None,
            volume: Some(1.0),
            fade_in: None,
            fade_out: None,
            disabled: false,
            link_group: None,
            anchor_start: None,
            anchor_end: None,
            speed_curve: Some(SpeedCurve {
                version: 1,
                reverse: false,
                keys: vec![
                    SpeedKey {
                        t: 0.0,
                        rate: 1.0,
                        ease: "linear".into(),
                    },
                    SpeedKey {
                        t: 4.0,
                        rate: 3.0,
                        ease: "linear".into(),
                    },
                ],
            }),
            volume_envelope: None,
            effects: vec![],
            style: None,
            kind: ClipKind::Video {
                src: "@project/media/sample.mp4".into(),
                media_start: 0.0,
                muted: false,
            },
        };
        doc.tracks = vec![Track {
            id: "video-1".into(),
            name: "V1".into(),
            muted: false,
            hidden: false,
            locked: false,
            clips: vec![clip],
            duck_spans: vec![],
        }];
        doc.recompute_duration();
        doc
    }

    #[test]
    fn curved_clip_speed_and_fade_produce_zero_fc1805_and_fc1807() {
        let mut doc = make_curved_video_doc();
        {
            let clip = &mut doc.tracks[0].clips[0];
            assert!((effective_clip_speed(clip) - 2.0).abs() < 1e-4);

            // Adjust speed on curved clip -> scales curve keys proportionally, playback_rate stays None.
            assert!(apply_clip_speed_to_clip(clip, 1.0));
            assert!(clip.playback_rate.is_none());
            assert!((effective_clip_speed(clip) - 1.0).abs() < 1e-3);
            let curve = clip.speed_curve.as_ref().unwrap();
            assert!((curve.keys[0].rate - 0.5).abs() < 1e-3);
            assert!((curve.keys[1].rate - 1.5).abs() < 1e-3);

            // Adjust fade-in and fade-out on curved clip -> writes volume_envelope, fades stay None.
            assert!(apply_clip_fade_to_clip(clip, true, 0.75));
            assert!(apply_clip_fade_to_clip(clip, false, 1.25));
            assert!(clip.fade_in.is_none());
            assert!(clip.fade_out.is_none());
            assert!(clip.volume_envelope.is_some());
            let (fi, fo) = effective_clip_fades(clip);
            assert!((fi - 0.75).abs() < 1e-3);
            assert!((fo - 1.25).abs() < 1e-3);
        }

        let diags = doc.validate(|id| viva_effects::global_catalog().get(id).is_some());
        let fc1805: Vec<_> = diags.iter().filter(|d| d.code == "FC1805").collect();
        let fc1807: Vec<_> = diags.iter().filter(|d| d.code == "FC1807").collect();
        let fc1801: Vec<_> = diags.iter().filter(|d| d.code == "FC1801").collect();
        let fc1601: Vec<_> = diags.iter().filter(|d| d.code == "FC1601").collect();
        assert!(fc1805.is_empty(), "expected 0 FC1805, got {fc1805:?}");
        assert!(fc1807.is_empty(), "expected 0 FC1807, got {fc1807:?}");
        assert!(fc1801.is_empty(), "expected 0 FC1801, got {fc1801:?}");
        assert!(fc1601.is_empty(), "expected 0 FC1601, got {fc1601:?}");

        // Overlapping fade-in + fade-out and clearing fades also validate cleanly.
        {
            let clip = &mut doc.tracks[0].clips[0];
            assert!(apply_clip_fade_to_clip(clip, true, 3.0));
            assert!(apply_clip_fade_to_clip(clip, false, 3.0));
        }
        let diags_overlap = doc.validate(|id| viva_effects::global_catalog().get(id).is_some());
        assert!(
            diags_overlap
                .iter()
                .all(|d| !matches!(d.code.as_str(), "FC1805" | "FC1807" | "FC1601" | "FC1602")),
            "overlapping curved fades produced diagnostics: {diags_overlap:?}"
        );

        {
            let clip = &mut doc.tracks[0].clips[0];
            assert!(apply_clip_fade_to_clip(clip, true, 0.0));
            assert!(apply_clip_fade_to_clip(clip, false, 0.0));
            assert!(clip.volume_envelope.is_none());
            assert_eq!(effective_clip_fades(clip), (0.0, 0.0));
        }
    }

    #[test]
    fn component_variable_edit_updates_strings_and_typed_values() {
        let mut clip = Clip {
            id: "comp-1".into(),
            label: Some("Caption".into()),
            start: 0.0,
            duration: 3.0,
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
            kind: ClipKind::Component {
                composition_src: "components/viva-caption/index.html".into(),
                backend: ComponentBackend::Native,
                playback_start: 0.0,
                variables: BTreeMap::from([
                    ("text".into(), serde_json::json!("Hello")),
                    ("size".into(), serde_json::json!(42)),
                ]),
            },
        };

        assert!(!apply_component_variable_edit(&mut clip, "text", "Hello"));
        assert!(apply_component_variable_edit(&mut clip, "text", "123"));
        assert!(apply_component_variable_edit(&mut clip, "size", "64"));

        if let ClipKind::Component { variables, .. } = &clip.kind {
            // Existing string variables stay JSON strings even when numeric text is entered.
            assert_eq!(variables.get("text"), Some(&serde_json::json!("123")));
            assert_eq!(variables.get("size"), Some(&serde_json::json!(64)));
        } else {
            panic!("expected component clip");
        }
    }
}
