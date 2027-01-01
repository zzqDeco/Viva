//! Stage 1 Non-Blocking Quick Property HUD Strip docked at the bottom center of `#preview-stage`,
//! hosting quick volume/speed/text controls, the anchored Compact Effect / LUT Picker,
//! 1-click native CoreAI Smart Actions, and a toggle for the Stage 2 Slide-Over Inspector.

use gpui::{
    AnyElement, AppContext as _, ClickEvent, Context, Focusable, FontWeight, InteractiveElement,
    IntoElement, KeyDownEvent, MouseButton, ParentElement, Pixels, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::input::{Input, InputEvent, InputState};
use rust_i18n::t;
use viva_timeline::{Clip, ClipKind};

use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::inspector::effective_clip_speed;
use crate::ui::shell::canvas_interaction::HudPopover;
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Subtle vertical separator width inside the Quick Property HUD bar.
const HUD_DIVIDER_W_PX: f32 = 1.0;
/// Maximum width of the truncated clip label badge inside the HUD bar.
const HUD_CLIP_LABEL_MAX_W_PX: f32 = 116.0;
/// Width of the anchored Smart Actions popover menu.
const SMART_ACTIONS_MENU_WIDTH_PX: f32 = 224.0;
/// Width of the anchored inline Component text editor popover.
const HUD_TEXT_POPOVER_WIDTH_PX: f32 = 296.0;
/// Width reserved on the right edge when the Stage 2 Slide-Over Inspector is open.
pub(crate) const INSPECTOR_OVERLAY_WIDTH_PX: f32 = 276.0;
/// Vertical offset placing Quick HUD popovers cleanly above the bottom HUD bar.
const HUD_POPOVER_BOTTOM_OFFSET_PX: f32 = 42.0;

/// Speed presets stepped through by the Quick HUD speed control.
pub const QUICK_HUD_SPEED_PRESETS: &[f64] = &[0.5, 0.75, 1.0, 1.25, 1.5, 2.0];

/// High-frequency native macOS CoreAI 1-click actions exposed in the Quick HUD Smart Actions menu.
pub const QUICK_HUD_SMART_ACTIONS: &[(&str, &str, IconName)] = &[
    (
        "transcribe",
        "shell.hud.smart_transcribe",
        IconName::Captions,
    ),
    ("vad", "shell.hud.smart_vad", IconName::Scissors),
    (
        "audio_clean",
        "shell.hud.smart_denoise",
        IconName::AudioLines,
    ),
    ("beats", "shell.hud.smart_beats", IconName::FileMusic),
    ("ocr", "shell.hud.smart_ocr", IconName::ScanText),
    ("matte", "shell.hud.smart_matte", IconName::UserRound),
];

/// Returns the next speed preset strictly greater than `current`, wrapping back to `0.5×`.
pub fn next_quick_speed_preset(current: f64) -> f64 {
    for &preset in QUICK_HUD_SPEED_PRESETS {
        if preset > current + 0.03 {
            return preset;
        }
    }
    QUICK_HUD_SPEED_PRESETS[0]
}

/// Resolves the primary editable text key and current string for a `Component` clip.
pub fn component_primary_text(clip: &Clip) -> Option<(&'static str, String)> {
    let ClipKind::Component { ref variables, .. } = clip.kind else {
        return None;
    };
    for key in ["text", "title", "subtitle", "heading", "caption"] {
        if let Some(val) = variables.get(key) {
            let text = val
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| val.to_string());
            return Some((key, text));
        }
    }
    let fallback = clip.label.clone().unwrap_or_default();
    Some(("text", fallback))
}

impl VivaWorkbench {
    pub(crate) fn ensure_quick_hud_text_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.shell.canvas.quick_hud_text_input.clone() {
            return existing;
        }
        let placeholder = t!("shell.hud.text_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let fh = input.read(cx).focus_handle(cx);
        let sub = cx.subscribe_in(
            &input,
            window,
            |this, state, ev: &InputEvent, window, cx| {
                if matches!(ev, InputEvent::PressEnter { .. }) {
                    let text = state.read(cx).value().to_string();
                    this.commit_quick_hud_text_edit(text, window, cx);
                }
            },
        );
        self.shell.canvas.quick_hud_text_input = Some(input.clone());
        self.shell.canvas.quick_hud_text_sub = Some(sub);
        self.shell.canvas.quick_hud_text_focus = Some(fh);
        input
    }

    pub(crate) fn open_quick_hud_text_editor(
        &mut self,
        clip: &Clip,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.shell.canvas.hud_popover == Some(HudPopover::InlineTextEdit)
            && self.shell.canvas.quick_hud_text_clip_id.as_deref() == Some(clip.id.as_str())
        {
            self.shell.canvas.hud_popover = None;
            window.focus(&self.focus_handle, cx);
            cx.notify();
            return;
        }
        let initial = component_primary_text(clip)
            .map(|(_, s)| s)
            .or_else(|| clip.label.clone())
            .unwrap_or_default();
        let input = self.ensure_quick_hud_text_input(window, cx);
        input.update(cx, |s, cx| s.set_value(initial, window, cx));
        let fh = input.read(cx).focus_handle(cx);
        self.shell.canvas.quick_hud_text_clip_id = Some(clip.id.clone());
        self.shell.canvas.hud_popover = Some(HudPopover::InlineTextEdit);
        window.focus(&fh, cx);
        cx.notify();
    }

    pub(crate) fn commit_quick_hud_text_edit(
        &mut self,
        new_text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(clip_id) = self.shell.canvas.quick_hud_text_clip_id.clone() else {
            self.shell.canvas.hud_popover = None;
            return;
        };
        let key_opt = self
            .doc
            .tracks
            .iter()
            .flat_map(|tr| tr.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| component_primary_text(c).map(|(k, _)| k));
        if let Some(var_key) = key_opt {
            self.set_component_variable(&clip_id, var_key, new_text.clone(), cx);
            let trimmed = new_text.trim();
            if !trimmed.is_empty() {
                for tr in &mut self.doc.tracks {
                    if !tr.locked
                        && let Some(c) = tr.clips.iter_mut().find(|c| c.id == clip_id)
                    {
                        c.label = Some(trimmed.chars().take(40).collect());
                        break;
                    }
                }
            }
        }
        self.shell.canvas.hud_popover = None;
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    /// Renders the Stage 1 floating Quick Property HUD strip (and any anchored popover above it)
    /// when a clip is selected and not hidden by Before/After Compare or Point-to-Fix capture.
    pub(crate) fn render_quick_property_hud(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if self.shell.canvas.compare_before_active || self.shell.canvas.ptf_card.is_some() {
            return None;
        }
        let clip_id = self.selected_clip_id.clone()?;
        let (clip, track_locked) = self.doc.tracks.iter().find_map(|tr| {
            tr.clips
                .iter()
                .find(|c| c.id == clip_id)
                .map(|c| (c.clone(), tr.locked))
        })?;

        let theme = cx.viva_theme().clone();
        let inspector_open = self.shell.inspector_overlay_open;
        let active_popover = self.shell.canvas.hud_popover;

        let clip_icon = match clip.kind {
            ClipKind::Video { .. } => IconName::Film,
            ClipKind::Audio { .. } => IconName::FileMusic,
            ClipKind::Image { .. } => IconName::Image,
            ClipKind::Component { .. } => IconName::Layers,
        };
        let clip_label = clip
            .label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| clip.id.clone());

        let has_audio = matches!(clip.kind, ClipKind::Video { .. } | ClipKind::Audio { .. });
        let is_component = matches!(clip.kind, ClipKind::Component { .. });
        let is_muted = match clip.kind {
            ClipKind::Video { muted, .. } => muted || clip.volume.is_some_and(|v| v <= 1e-4),
            ClipKind::Audio { .. } => clip.volume.is_some_and(|v| v <= 1e-4),
            _ => clip.disabled,
        };
        let vol_pct = (clip.volume.unwrap_or(1.0) * 100.0).round() as i32;
        let speed_val = effective_clip_speed(&clip);
        let speed_label = format!("{speed_val:.2}×")
            .replace(".00×", "×")
            .replace("0×", "×");

        let divider = || {
            div()
                .w(px(HUD_DIVIDER_W_PX))
                .h(theme.icons.sm)
                .flex_shrink_0()
                .bg(theme.colors.border.subtle)
        };

        let mut bar = div()
            .id("quick-property-hud-bar")
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.lg)
            .bg(theme.colors.bg.elevated.opacity(0.95))
            .border_1()
            .border_color(theme.colors.border.strong)
            .shadow_lg()
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .pr(theme.spacing.xs)
                    .child(
                        Icon::new(clip_icon)
                            .size(IconSize::Sm)
                            .color(theme.colors.accent_text),
                    )
                    .child(
                        div()
                            .max_w(px(HUD_CLIP_LABEL_MAX_W_PX))
                            .truncate()
                            .text_size(theme.typography.caption)
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(clip_label)),
                    ),
            );

        // Volume & Speed controls for Video / Audio clips
        if has_audio {
            let cid_mute = clip.id.clone();
            let cid_vol_down = clip.id.clone();
            let cid_vol_up = clip.id.clone();
            let cid_speed = clip.id.clone();
            let next_speed = next_quick_speed_preset(speed_val);

            bar = bar
                .child(divider())
                .child(
                    IconButton::new(
                        "hud-clip-mute",
                        if is_muted {
                            IconName::VolumeX
                        } else {
                            IconName::Volume2
                        },
                    )
                    .size(ButtonSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .selected(is_muted)
                    .disabled(track_locked)
                    .tooltip(t!("shell.hud.mute_tooltip").into_owned())
                    .accessibility_label(t!("shell.hud.mute_tooltip").into_owned())
                    .on_click(cx.listener(
                        move |this, _: &ClickEvent, _, cx| {
                            this.toggle_clip_mute_in_timeline(&cid_mute, cx);
                        },
                    )),
                )
                .child(
                    IconButton::new("hud-vol-down", IconName::Minus)
                        .size(ButtonSize::Sm)
                        .variant(ButtonVariant::Ghost)
                        .disabled(track_locked)
                        .tooltip(t!("shell.hud.volume_down_tooltip").into_owned())
                        .accessibility_label(t!("shell.hud.volume_down_tooltip").into_owned())
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.step_clip_volume(&cid_vol_down, -0.1, cx);
                        })),
                )
                .child(
                    div()
                        .font_family("Menlo")
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(format!("{vol_pct}%"))),
                )
                .child(
                    IconButton::new("hud-vol-up", IconName::Plus)
                        .size(ButtonSize::Sm)
                        .variant(ButtonVariant::Ghost)
                        .disabled(track_locked)
                        .tooltip(t!("shell.hud.volume_up_tooltip").into_owned())
                        .accessibility_label(t!("shell.hud.volume_up_tooltip").into_owned())
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.step_clip_volume(&cid_vol_up, 0.1, cx);
                        })),
                )
                .child(divider())
                .child(
                    Button::new("hud-speed-cycle")
                        .label(speed_label)
                        .icon(IconName::Gauge)
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .disabled(track_locked)
                        .tooltip(t!("shell.hud.speed_tooltip").into_owned())
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.set_clip_playback_rate(&cid_speed, next_speed, false, cx);
                        })),
                );
        }

        // Inline Text / Label editor trigger for Component (title / caption) clips
        if is_component {
            let clip_for_text = clip.clone();
            bar = bar.child(divider()).child(
                Button::new("hud-inline-text-btn")
                    .label(t!("shell.hud.edit_text").into_owned())
                    .icon(IconName::Type)
                    .variant(if active_popover == Some(HudPopover::InlineTextEdit) {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .size(ButtonSize::Sm)
                    .selected(active_popover == Some(HudPopover::InlineTextEdit))
                    .disabled(track_locked)
                    .tooltip(t!("shell.hud.edit_text_tooltip").into_owned())
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.open_quick_hud_text_editor(&clip_for_text, window, cx);
                    })),
            );
        }

        // [+ Effect / LUT], [Smart Actions], and [Details ⌘I]
        bar = bar
            .child(divider())
            .child(
                Button::new("hud-add-effect")
                    .label(t!("shell.hud.add_effect").into_owned())
                    .icon(IconName::Sparkles)
                    .variant(if active_popover == Some(HudPopover::EffectPicker) {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .size(ButtonSize::Sm)
                    .selected(active_popover == Some(HudPopover::EffectPicker))
                    .disabled(track_locked)
                    .tooltip(t!("shell.hud.add_effect_tooltip").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.shell.canvas.hud_popover =
                            if this.shell.canvas.hud_popover == Some(HudPopover::EffectPicker) {
                                None
                            } else {
                                Some(HudPopover::EffectPicker)
                            };
                        cx.notify();
                    })),
            )
            .child(
                Button::new("hud-smart-actions")
                    .label(t!("shell.hud.smart_actions").into_owned())
                    .icon(IconName::WandSparkles)
                    .variant(if active_popover == Some(HudPopover::SmartActions) {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .size(ButtonSize::Sm)
                    .selected(active_popover == Some(HudPopover::SmartActions))
                    .tooltip(t!("shell.hud.smart_actions_tooltip").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.shell.canvas.hud_popover =
                            if this.shell.canvas.hud_popover == Some(HudPopover::SmartActions) {
                                None
                            } else {
                                Some(HudPopover::SmartActions)
                            };
                        cx.notify();
                    })),
            )
            .child(divider())
            .child(
                Button::new("hud-inspector-toggle")
                    .label(t!("shell.hud.details").into_owned())
                    .icon(IconName::SlidersHorizontal)
                    .variant(if inspector_open {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .size(ButtonSize::Sm)
                    .selected(inspector_open)
                    .tooltip(t!("shell.hud.details_tooltip").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.toggle_inspector_overlay(cx);
                    })),
            );

        // Anchored popover mounted cleanly above the HUD strip
        let popover_el: Option<AnyElement> = match active_popover {
            Some(HudPopover::EffectPicker) => Some(
                div()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(self.render_compact_effect_picker(&clip.id, window, cx))
                    .into_any_element(),
            ),
            Some(HudPopover::SmartActions) => {
                let mut list = div()
                    .id("hud-smart-actions-popover")
                    .w(px(SMART_ACTIONS_MENU_WIDTH_PX))
                    .p(theme.spacing.xs)
                    .rounded(theme.radii.lg)
                    .bg(theme.colors.bg.panel)
                    .border_1()
                    .border_color(theme.colors.border.strong)
                    .shadow_lg()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Icon::new(IconName::WandSparkles)
                                            .size(IconSize::Sm)
                                            .color(theme.colors.accent_text),
                                    )
                                    .child(
                                        div()
                                            .text_size(theme.typography.caption)
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.colors.text.primary)
                                            .child(
                                                t!("shell.hud.smart_actions_title").into_owned(),
                                            ),
                                    ),
                            )
                            .child(
                                IconButton::new("hud-smart-close", IconName::X)
                                    .size(ButtonSize::Sm)
                                    .variant(ButtonVariant::Ghost)
                                    .tooltip(t!("common.action.close").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.shell.canvas.hud_popover = None;
                                        cx.notify();
                                    })),
                            ),
                    );

                for &(op_id, label_key, icon) in QUICK_HUD_SMART_ACTIONS {
                    let op_owned = op_id.to_string();
                    list = list.child(
                        div()
                            .id(SharedString::from(format!("hud-smart-op-{op_id}")))
                            .w_full()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .rounded(theme.radii.md)
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.colors.bg.hover))
                            .flex()
                            .items_center()
                            .gap(theme.spacing.sm)
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.shell.canvas.hud_popover = None;
                                this.run_coreai_demo(op_owned.clone(), cx);
                            }))
                            .child(
                                Icon::new(icon)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.accent_text),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .text_color(theme.colors.text.primary)
                                    .child(t!(label_key).into_owned()),
                            ),
                    );
                }
                Some(list.into_any_element())
            }
            Some(HudPopover::InlineTextEdit) => {
                let input_entity = self.ensure_quick_hud_text_input(window, cx);
                let input_for_save = input_entity.clone();
                Some(
                    div()
                        .id("hud-inline-text-popover")
                        .key_context("QuickHudTextEdit")
                        .w(px(HUD_TEXT_POPOVER_WIDTH_PX))
                        .p(theme.spacing.sm)
                        .rounded(theme.radii.lg)
                        .bg(theme.colors.bg.panel)
                        .border_1()
                        .border_color(theme.colors.border.strong)
                        .shadow_lg()
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs)
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                            let ks = &ev.keystroke;
                            let mods = ks.modifiers;
                            if ks.key.as_str() == "escape" {
                                this.shell.canvas.hud_popover = None;
                                window.focus(&this.focus_handle, cx);
                                cx.notify();
                                cx.stop_propagation();
                            } else if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                                && (ks.key_char.is_none() || mods.platform || mods.control)
                            {
                                // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                                // delivers them to the focused `Input`; `handle_stage_key_down` is still
                                // shielded by `is_any_text_input_focused`.
                                cx.stop_propagation();
                            }
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(theme.typography.caption)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.colors.text.primary)
                                        .child(t!("shell.hud.edit_text_title").into_owned()),
                                )
                                .child(
                                    IconButton::new("hud-text-close", IconName::X)
                                        .size(ButtonSize::Sm)
                                        .variant(ButtonVariant::Ghost)
                                        .tooltip(t!("common.action.close").into_owned())
                                        .on_click(cx.listener(
                                            |this, _: &ClickEvent, window, cx| {
                                                this.shell.canvas.hud_popover = None;
                                                window.focus(&this.focus_handle, cx);
                                                cx.notify();
                                            },
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.xs)
                                .child(div().flex_1().min_w_0().child(Input::new(&input_entity)))
                                .child(
                                    Button::new("hud-text-save")
                                        .label(t!("shell.hud.text_apply").into_owned())
                                        .icon(IconName::Check)
                                        .variant(ButtonVariant::Primary)
                                        .size(ButtonSize::Sm)
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, window, cx| {
                                                let val =
                                                    input_for_save.read(cx).value().to_string();
                                                this.commit_quick_hud_text_edit(val, window, cx);
                                            },
                                        )),
                                ),
                        )
                        .into_any_element(),
                )
            }
            None => None,
        };

        let right_inset = if inspector_open {
            px(INSPECTOR_OVERLAY_WIDTH_PX)
        } else {
            Pixels::ZERO
        };

        Some(
            div()
                .id("quick-property-hud-dock")
                .relative()
                .w_full()
                .flex_shrink_0()
                .pl(theme.spacing.lg)
                .pr(if inspector_open {
                    px(INSPECTOR_OVERLAY_WIDTH_PX) + theme.spacing.lg
                } else {
                    theme.spacing.lg
                })
                .pb(theme.spacing.md)
                .flex()
                .items_center()
                .justify_center()
                .when_some(popover_el, |el, pop| {
                    el.child(
                        div()
                            .absolute()
                            .left_0()
                            .right(right_inset)
                            .bottom(px(HUD_POPOVER_BOTTOM_OFFSET_PX))
                            .flex()
                            .justify_center()
                            .child(pop),
                    )
                })
                .child(bar)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viva_coreai::global_model_catalog;

    #[test]
    fn quick_hud_speed_presets_cycle_cleanly() {
        assert!((next_quick_speed_preset(0.5) - 0.75).abs() < 1e-6);
        assert!((next_quick_speed_preset(1.0) - 1.25).abs() < 1e-6);
        assert!((next_quick_speed_preset(1.5) - 2.0).abs() < 1e-6);
        assert!((next_quick_speed_preset(2.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn quick_hud_smart_actions_resolve_to_valid_coreai_operators() {
        let cat = global_model_catalog();
        for &(op_id, _, _) in QUICK_HUD_SMART_ACTIONS {
            assert!(
                cat.get(op_id).is_some(),
                "Smart Action operator '{op_id}' must exist in viva_coreai catalog"
            );
        }
    }
}
