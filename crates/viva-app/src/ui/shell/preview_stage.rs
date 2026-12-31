//! Canvas preview monitor, sequence switcher bar, and transport controls.

use gpui::{
    ClickEvent, Context, ExternalPaths, IntoElement, MouseButton, MouseDownEvent, ObjectFit,
    ParentElement, SharedString, Styled, div, img, prelude::*, px,
};
use rust_i18n::t;
use std::sync::Arc;

use crate::timeline_view::format_smpte;
use crate::ui::components::{Button, ButtonVariant, IconButton, IconName};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::{VivaWorkbench, preview_dimensions_for_doc};

/// Height of the multi-sequence switcher strip above the preview monitor.
const SEQ_BAR_HEIGHT_PX: f32 = 34.0;

impl VivaWorkbench {
    /// Renders the multi-sequence switcher bar (used above both the preview monitor and
    /// empty-sequence onboarding canvas so creating a new sequence never strands the user).
    pub(crate) fn render_sequence_switcher_bar(
        &self,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();

        let mut seq_tabs = div()
            .id("seq-tabs-scroll")
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .overflow_x_scroll();

        for seq in &self.sequences {
            let sid = seq.id.clone();
            let active = seq.is_default;
            let label = if active {
                format!("{} ({}×{})", seq.name, self.doc.width, self.doc.height)
            } else {
                seq.name.clone()
            };

            seq_tabs = seq_tabs.child(
                Button::new(SharedString::from(format!("seq-tab-{}", seq.id)))
                    .sm()
                    .variant(if active {
                        ButtonVariant::Ghost
                    } else {
                        ButtonVariant::Secondary
                    })
                    .selected(active)
                    .label(label)
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        if !active {
                            this.switch_sequence(&sid, cx);
                        }
                    })),
            );
        }

        div()
            .h(px(SEQ_BAR_HEIGHT_PX))
            .px(theme.spacing.md)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .bg(theme.colors.bg.panel)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(seq_tabs)
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("btn-new-seq-9-16")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .icon(IconName::Plus)
                            .label(t!("shell.sequence.new_portrait").into_owned())
                            .tooltip(t!("shell.sequence.new_tooltip_portrait").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.create_quick_sequence(true, cx);
                            })),
                    )
                    .child(
                        Button::new("btn-new-seq-16-9")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .icon(IconName::Plus)
                            .label(t!("shell.sequence.new_landscape").into_owned())
                            .tooltip(t!("shell.sequence.new_tooltip_landscape").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.create_quick_sequence(false, cx);
                            })),
                    ),
            )
    }

    pub(crate) fn render_preview_stage(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let tc = format_smpte(self.playhead_sec, self.doc.fps);
        let total_tc = format_smpte(self.doc.duration, self.doc.fps);
        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let bottom_expanded = self.shell.layout.bottom_expanded;
        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;

        let seq_bar = self.render_sequence_switcher_bar(cx);

        let bottom_tip = if bottom_expanded {
            t!("shell.transport.collapse_bottom").into_owned()
        } else {
            t!("shell.transport.expand_bottom").into_owned()
        };

        div()
            .size_full()
            .min_h_0()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.canvas)
            .child(seq_bar)
            .child(
                div()
                    .id("preview-stage-canvas")
                    .flex_1()
                    .min_h_0()
                    .p(theme.spacing.sm)
                    .overflow_hidden()
                    .border_1()
                    .border_color(theme.colors.bg.canvas)
                    .drag_over::<ExternalPaths>(move |s, _, _, _| {
                        s.bg(accent_muted).border_color(accent)
                    })
                    .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                        this.import_external_paths(paths.paths(), cx);
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseDownEvent, window, cx| {
                            if !window.default_prevented() {
                                window.focus(&this.focus_handle, cx);
                            }
                        }),
                    )
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .w(px(pw as f32))
                            .h(px(ph as f32))
                            .max_w_full()
                            .max_h_full()
                            .rounded(theme.radii.lg)
                            .overflow_hidden()
                            .border_1()
                            .border_color(theme.colors.border.subtle)
                            .bg(theme.colors.bg.canvas)
                            .child(
                                img(Arc::clone(&self.preview_image))
                                    .size_full()
                                    .object_fit(ObjectFit::Contain),
                            ),
                    )
                    .child(
                        div()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .max_w_full()
                            .rounded(theme.radii.md)
                            .bg(theme.colors.bg.elevated)
                            .border_1()
                            .border_color(theme.colors.border.subtle)
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(theme.spacing.xs)
                            .child(
                                IconButton::new("tr-zero", IconName::SkipBack)
                                    .sm()
                                    .variant(ButtonVariant::Secondary)
                                    .tooltip(t!("shell.transport.jump_start").into_owned())
                                    .accessibility_label(
                                        t!("shell.transport.jump_start").into_owned(),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.stop_playback();
                                        this.playhead_sec = 0.0;
                                        this.refresh_preview();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                IconButton::new("tr-frame-b", IconName::ChevronLeft)
                                    .sm()
                                    .variant(ButtonVariant::Secondary)
                                    .tooltip(t!("shell.transport.frame_back").into_owned())
                                    .accessibility_label(
                                        t!("shell.transport.frame_back").into_owned(),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        let step = -1.0 / this.doc.fps.max(1) as f64;
                                        this.step_playhead(step, cx);
                                    })),
                            )
                            .child(
                                Button::new("tr-play")
                                    .sm()
                                    .variant(ButtonVariant::Primary)
                                    .icon(if self.is_playing {
                                        IconName::Pause
                                    } else {
                                        IconName::Play
                                    })
                                    .label(
                                        if self.is_playing {
                                            t!("shell.transport.pause")
                                        } else {
                                            t!("shell.transport.play")
                                        }
                                        .into_owned(),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.toggle_playback(cx);
                                    })),
                            )
                            .child(
                                IconButton::new("tr-frame-f", IconName::ChevronRight)
                                    .sm()
                                    .variant(ButtonVariant::Secondary)
                                    .tooltip(t!("shell.transport.frame_forward").into_owned())
                                    .accessibility_label(
                                        t!("shell.transport.frame_forward").into_owned(),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        let step = 1.0 / this.doc.fps.max(1) as f64;
                                        this.step_playhead(step, cx);
                                    })),
                            )
                            .child(
                                IconButton::new("tr-split", IconName::Scissors)
                                    .sm()
                                    .variant(ButtonVariant::Secondary)
                                    .tooltip(t!("shell.transport.split").into_owned())
                                    .accessibility_label(t!("shell.transport.split").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.split_selected_at_playhead(cx);
                                    })),
                            )
                            .child(
                                IconButton::new("tr-del", IconName::Trash)
                                    .sm()
                                    .variant(ButtonVariant::Danger)
                                    .tooltip(t!("shell.transport.delete").into_owned())
                                    .accessibility_label(t!("shell.transport.delete").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.delete_selected_clip(cx);
                                    })),
                            )
                            .child(
                                IconButton::new("tr-safe", IconName::Frame)
                                    .sm()
                                    .variant(ButtonVariant::Ghost)
                                    .selected(self.show_safe_zones)
                                    .tooltip(t!("shell.transport.safe_zones").into_owned())
                                    .accessibility_label(
                                        t!("shell.transport.safe_zones").into_owned(),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.show_safe_zones = !this.show_safe_zones;
                                        this.refresh_preview();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                IconButton::new("tr-toggle-bottom", IconName::PanelBottom)
                                    .sm()
                                    .variant(ButtonVariant::Ghost)
                                    .selected(bottom_expanded)
                                    .tooltip(bottom_tip.clone())
                                    .accessibility_label(bottom_tip)
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.toggle_bottom_panel();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .ml(theme.spacing.xs)
                                    .flex_shrink_0()
                                    .font_family("Menlo")
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(format!("{tc} / {total_tc}"))),
                            ),
                    ),
            )
    }
}
