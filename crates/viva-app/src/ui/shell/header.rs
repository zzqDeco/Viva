//! Slim macOS-native header / title-bar chrome using `ui::components`, `ui::theme`, and `t!()`.

use gpui::{
    ClickEvent, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled, div,
    px,
};
use rust_i18n::t;
use viva_render::ExportFormat;

use crate::ui::components::{Badge, BadgeVariant, Button, ButtonVariant, IconButton, IconName};
use crate::ui::theme::{ActiveVivaTheme, ThemeMode, VivaTheme};
use crate::workbench::VivaWorkbench;

/// Height of the slim macOS-style top bar (structural layout constant).
const HEADER_HEIGHT_PX: f32 = 44.0;
/// Vertical divider thickness inside the header toolbar.
const HAIRLINE_PX: f32 = 1.0;

impl VivaWorkbench {
    pub(crate) fn render_shell_header(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let gpu_badge = self
            .hardware
            .as_ref()
            .map(|h| t!("shell.header.gpu_badge", device = h.metal_device.as_str()).into_owned())
            .unwrap_or_else(|| t!("shell.header.gpu_default").into_owned());
        let is_dark = theme.mode == ThemeMode::Dark;

        div()
            .id("shell-header")
            .h(px(HEADER_HEIGHT_PX))
            .px(theme.spacing.md)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .bg(theme.colors.bg.window)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(
                        Badge::new(t!("shell.brand.name").into_owned())
                            .variant(BadgeVariant::Accent),
                    )
                    .child(
                        div()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_size(theme.typography.body)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(self.doc.title.clone())),
                    )
                    .child(Badge::new(gpu_badge).variant(BadgeVariant::Neutral)),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("btn-magnet")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .icon(IconName::Magnet)
                            .label(t!("shell.header.auto_close_gaps").into_owned())
                            .tooltip(t!("shell.header.auto_close_gaps").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.doc.apply_main_track_magnet();
                                this.commit_doc(&t!("shell.status.magnet_done").into_owned());
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("btn-qa")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .icon(IconName::ShieldCheck)
                            .label(t!("shell.header.review_video").into_owned())
                            .tooltip(t!("shell.header.review_video").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.run_timeline_qa(cx);
                            })),
                    )
                    .child(
                        IconButton::new("btn-undo", IconName::Undo2)
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .tooltip(t!("shell.header.undo_tooltip").into_owned())
                            .accessibility_label(t!("shell.header.undo").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.undo_revision(cx);
                            })),
                    )
                    .child(
                        IconButton::new("btn-redo", IconName::Redo2)
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .tooltip(t!("shell.header.redo_tooltip").into_owned())
                            .accessibility_label(t!("shell.header.redo").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.redo_revision(cx);
                            })),
                    )
                    .child(header_divider(&theme))
                    .child(
                        Button::new("btn-fcpxml")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .label(t!("shell.header.export_fcpxml").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.run_export(ExportFormat::Fcpxml, "viva-sequence.fcpxml", cx);
                            })),
                    )
                    .child(
                        Button::new("btn-otio")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .label(t!("shell.header.export_otio").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.run_export(ExportFormat::Otio, "viva-sequence.otio", cx);
                            })),
                    )
                    .child(
                        Button::new("btn-jy")
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .label(t!("shell.header.export_jianying").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.run_export(ExportFormat::Jianying, "viva-jianying-draft", cx);
                            })),
                    )
                    .child(
                        Button::new("btn-mp4")
                            .sm()
                            .variant(ButtonVariant::Primary)
                            .icon(IconName::Download)
                            .label(t!("shell.header.export_mp4").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                            })),
                    )
                    .child(header_divider(&theme))
                    .child(
                        IconButton::new("btn-command-palette", IconName::Command)
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .tooltip(t!("shell.header.commands_tooltip").into_owned())
                            .accessibility_label(t!("shell.header.commands").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.toggle_command_palette(window, cx);
                            })),
                    )
                    .child(
                        IconButton::new("btn-toggle-locale", IconName::Languages)
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .tooltip(t!("shell.header.toggle_locale").into_owned())
                            .accessibility_label(t!("shell.header.toggle_locale").into_owned())
                            .on_click(cx.listener(|_this, _: &ClickEvent, _window, cx| {
                                crate::ui::i18n::toggle_locale();
                                cx.notify();
                            })),
                    )
                    .child(
                        IconButton::new(
                            "btn-toggle-theme",
                            if is_dark {
                                IconName::Sun
                            } else {
                                IconName::Moon
                            },
                        )
                        .sm()
                        .variant(ButtonVariant::Secondary)
                        .tooltip(t!("shell.header.toggle_theme").into_owned())
                        .accessibility_label(t!("shell.header.toggle_theme").into_owned())
                        .on_click(cx.listener(
                            |_this, _: &ClickEvent, window, cx| {
                                let next = match cx.viva_theme().mode {
                                    ThemeMode::Dark => ThemeMode::Light,
                                    ThemeMode::Light => ThemeMode::Dark,
                                };
                                VivaTheme::set_mode(Some(next), Some(window), cx);
                                cx.notify();
                            },
                        )),
                    ),
            )
    }
}

fn header_divider(theme: &VivaTheme) -> impl IntoElement {
    div()
        .w(px(HAIRLINE_PX))
        .h(theme.icons.sm)
        .mx(theme.spacing.xs)
        .bg(theme.colors.border.subtle)
}
