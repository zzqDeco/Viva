//! Canvas preview monitor, sequence switcher bar, and transport controls.

use gpui::{
    App, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, ObjectFit,
    ParentElement, SharedString, Styled, Window, div, img, prelude::*, px,
};
use gpui_component::Icon;
use gpui_kit_assets::IconName;
use rust_i18n::t;
use std::sync::Arc;

use crate::timeline_view::format_smpte;
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::{VivaWorkbench, preview_dimensions_for_doc};

/// Height of the multi-sequence switcher strip above the preview monitor.
const SEQ_BAR_HEIGHT_PX: f32 = 34.0;
/// Control button height inside transport/sequence strips.
const TRANSPORT_BTN_HEIGHT_PX: f32 = 28.0;

impl VivaWorkbench {
    pub(crate) fn render_preview_stage(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let tc = format_smpte(self.playhead_sec, self.doc.fps);
        let total_tc = format_smpte(self.doc.duration, self.doc.fps);
        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let bottom_expanded = self.shell.layout.bottom_expanded;

        // Multi-sequence switcher header bar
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
            let bg = if active {
                theme.colors.bg.selected
            } else {
                theme.colors.bg.panel
            };
            let hover_bg = theme.colors.bg.hover;
            let border = if active {
                theme.colors.accent
            } else {
                theme.colors.border.subtle
            };
            let fg = if active {
                theme.colors.text.primary
            } else {
                theme.colors.text.secondary
            };

            seq_tabs = seq_tabs.child(
                div()
                    .id(SharedString::from(format!("seq-tab-{}", seq.id)))
                    .flex_shrink_0()
                    .whitespace_nowrap()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .rounded(theme.radii.sm)
                    .cursor_pointer()
                    .bg(bg)
                    .border_1()
                    .border_color(border)
                    .hover(move |s| s.bg(hover_bg))
                    .text_size(theme.typography.caption)
                    .text_color(fg)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            if !active {
                                this.switch_sequence(&sid, cx);
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .child(SharedString::from(label)),
            );
        }

        let seq_bar = div()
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
                    .child(transport_btn(
                        "btn-new-seq-9-16",
                        IconName::Plus,
                        Some(t!("shell.sequence.new_portrait").into_owned()),
                        TransportTone::Neutral,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.create_quick_sequence(true, cx);
                        }),
                    ))
                    .child(transport_btn(
                        "btn-new-seq-16-9",
                        IconName::Plus,
                        Some(t!("shell.sequence.new_landscape").into_owned()),
                        TransportTone::Neutral,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.create_quick_sequence(false, cx);
                        }),
                    )),
            );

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
                    .flex_1()
                    .min_h_0()
                    .p(theme.spacing.sm)
                    .overflow_hidden()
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
                            .child(transport_btn(
                                "tr-zero",
                                IconName::SkipBack,
                                None,
                                TransportTone::Neutral,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.stop_playback();
                                    this.playhead_sec = 0.0;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(transport_btn(
                                "tr-frame-b",
                                IconName::ChevronLeft,
                                None,
                                TransportTone::Neutral,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = -1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(transport_btn(
                                "tr-play",
                                if self.is_playing {
                                    IconName::Pause
                                } else {
                                    IconName::Play
                                },
                                Some(
                                    if self.is_playing {
                                        t!("shell.transport.pause")
                                    } else {
                                        t!("shell.transport.play")
                                    }
                                    .into_owned(),
                                ),
                                TransportTone::Accent,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.toggle_playback(cx);
                                }),
                            ))
                            .child(transport_btn(
                                "tr-frame-f",
                                IconName::ChevronRight,
                                None,
                                TransportTone::Neutral,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = 1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(transport_btn(
                                "tr-split",
                                IconName::Scissors,
                                Some(t!("shell.transport.split").into_owned()),
                                TransportTone::Neutral,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.split_selected_at_playhead(cx);
                                }),
                            ))
                            .child(transport_btn(
                                "tr-del",
                                IconName::Trash,
                                Some(t!("shell.transport.delete").into_owned()),
                                TransportTone::Danger,
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.delete_selected_clip(cx);
                                }),
                            ))
                            .child(transport_btn(
                                "tr-safe",
                                IconName::Frame,
                                Some(t!("shell.transport.safe_zones").into_owned()),
                                if self.show_safe_zones {
                                    TransportTone::Selected
                                } else {
                                    TransportTone::Neutral
                                },
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.show_safe_zones = !this.show_safe_zones;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(transport_btn(
                                "tr-toggle-bottom",
                                IconName::PanelBottom,
                                None,
                                if bottom_expanded {
                                    TransportTone::Selected
                                } else {
                                    TransportTone::Neutral
                                },
                                &theme,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.toggle_bottom_panel();
                                    cx.notify();
                                }),
                            ))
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportTone {
    Neutral,
    Selected,
    Accent,
    Danger,
}

fn transport_btn<F>(
    id: &'static str,
    icon: IconName,
    label: Option<String>,
    tone: TransportTone,
    theme: &VivaTheme,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    let (bg, hover_bg, fg, border) = match tone {
        TransportTone::Neutral => (
            theme.colors.bg.panel,
            theme.colors.bg.hover,
            theme.colors.text.primary,
            theme.colors.border.subtle,
        ),
        TransportTone::Selected => (
            theme.colors.bg.selected,
            theme.colors.bg.hover,
            theme.colors.accent,
            theme.colors.accent,
        ),
        TransportTone::Accent => (
            theme.colors.accent,
            theme.colors.accent_hover,
            theme.colors.text.on_accent,
            theme.colors.accent,
        ),
        TransportTone::Danger => (
            theme.colors.danger_muted,
            theme.colors.bg.hover,
            theme.colors.danger,
            theme.colors.border.subtle,
        ),
    };
    let focus_color = theme.colors.border.focus;

    let mut btn = div()
        .id(id)
        .h(px(TRANSPORT_BTN_HEIGHT_PX))
        .flex_shrink_0()
        .whitespace_nowrap()
        .px(theme.spacing.sm)
        .rounded(theme.radii.md)
        .cursor_pointer()
        .bg(bg)
        .border_1()
        .border_color(border)
        .hover(move |s| s.bg(hover_bg))
        .focus_visible(move |s| s.border_color(focus_color))
        .flex()
        .items_center()
        .justify_center()
        .gap(theme.spacing.xs)
        .text_size(theme.typography.label)
        .text_color(fg)
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(Icon::new(icon).size(theme.icons.sm).text_color(fg));

    if let Some(text) = label {
        btn = btn.child(SharedString::from(text));
    }
    btn
}
