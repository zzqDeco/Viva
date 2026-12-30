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
use viva_timeline::{ClipKind, clear_clip_overrides, parse_clip_overrides, set_clip_overrides};

/// Structural default width of the contextual Inspector panel when mounted by `AppShell`.
pub const INSPECTOR_WIDTH_PX: f32 = 300.0;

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

    /// Returns whether the contextual Inspector panel should be shown by `AppShell`.
    pub(crate) fn is_inspector_visible(&self) -> bool {
        self.inspector_ui
            .is_visible(self.selected_clip_id.as_deref(), self.last_qa.is_some())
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
                        cx.notify();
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
            scroll_body = scroll_body.child(render_captions_section(self, clip, window, cx));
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
            .border_l_1()
            .border_color(t.colors.border.subtle)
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
                let clamped = ((sec.clamp(0.0, clip.duration.max(0.0))) * 100.0).round() / 100.0;
                let value = if clamped <= 1e-4 { None } else { Some(clamped) };
                if is_fade_in {
                    if clip.fade_in == value {
                        return;
                    }
                    clip.fade_in = value;
                } else {
                    if clip.fade_out == value {
                        return;
                    }
                    clip.fade_out = value;
                }
                updated = true;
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
                let prev = clip.playback_rate.unwrap_or(1.0);
                if (prev - clamped).abs() < 1e-4 {
                    return;
                }
                clip.playback_rate = Some(clamped);
                updated = true;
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
