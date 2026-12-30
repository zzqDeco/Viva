//! Slim macOS-native header / title-bar chrome using `ui::theme` tokens and `t!()`.

use gpui::{
    App, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, ParentElement,
    SharedString, Styled, Window, div, px,
};
use gpui_component::Icon;
use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_render::ExportFormat;

use crate::ui::theme::{ActiveVivaTheme, ThemeMode, VivaTheme};
use crate::workbench::VivaWorkbench;

/// Height of the slim macOS-style top bar (structural layout constant).
const HEADER_HEIGHT_PX: f32 = 44.0;
/// Control height inside the header bar.
const HEADER_CTRL_HEIGHT_PX: f32 = 26.0;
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
                        div()
                            .flex_shrink_0()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .rounded(theme.radii.sm)
                            .bg(theme.colors.accent_muted)
                            .text_color(theme.colors.accent)
                            .text_size(theme.typography.caption)
                            .child(SharedString::from(t!("shell.brand.name").into_owned())),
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
                    .child(
                        div()
                            .flex_shrink_0()
                            .whitespace_nowrap()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .rounded(theme.radii.sm)
                            .bg(theme.colors.bg.elevated)
                            .border_1()
                            .border_color(theme.colors.border.subtle)
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.secondary)
                            .child(SharedString::from(gpu_badge)),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(header_btn(
                        "btn-magnet",
                        Some(IconName::Magnet),
                        t!("shell.header.auto_close_gaps").into_owned(),
                        false,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.doc.apply_main_track_magnet();
                            this.commit_doc(&t!("shell.status.magnet_done").into_owned());
                            cx.notify();
                        }),
                    ))
                    .child(header_btn(
                        "btn-qa",
                        Some(IconName::ShieldCheck),
                        t!("shell.header.review_video").into_owned(),
                        false,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_timeline_qa(cx);
                        }),
                    ))
                    .child(header_icon_btn(
                        "btn-undo",
                        IconName::Undo2,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.undo_revision(cx);
                        }),
                    ))
                    .child(header_icon_btn(
                        "btn-redo",
                        IconName::Redo2,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.redo_revision(cx);
                        }),
                    ))
                    .child(header_divider(&theme))
                    .child(header_btn(
                        "btn-fcpxml",
                        None,
                        t!("shell.header.export_fcpxml").into_owned(),
                        false,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Fcpxml, "viva-sequence.fcpxml", cx);
                        }),
                    ))
                    .child(header_btn(
                        "btn-otio",
                        None,
                        t!("shell.header.export_otio").into_owned(),
                        false,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Otio, "viva-sequence.otio", cx);
                        }),
                    ))
                    .child(header_btn(
                        "btn-jy",
                        None,
                        t!("shell.header.export_jianying").into_owned(),
                        false,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Jianying, "viva-jianying-draft", cx);
                        }),
                    ))
                    .child(header_btn(
                        "btn-mp4",
                        Some(IconName::Download),
                        t!("shell.header.export_mp4").into_owned(),
                        true,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                        }),
                    ))
                    .child(header_divider(&theme))
                    .child(header_icon_btn(
                        "btn-command-palette",
                        IconName::Command,
                        &theme,
                        cx.listener(|this, _: &MouseDownEvent, window, cx| {
                            this.toggle_command_palette(window, cx);
                        }),
                    ))
                    .child(header_icon_btn(
                        "btn-toggle-locale",
                        IconName::Languages,
                        &theme,
                        cx.listener(|_this, _: &MouseDownEvent, _window, cx| {
                            crate::ui::i18n::toggle_locale();
                            cx.notify();
                        }),
                    ))
                    .child(header_icon_btn(
                        "btn-toggle-theme",
                        if is_dark {
                            IconName::Sun
                        } else {
                            IconName::Moon
                        },
                        &theme,
                        cx.listener(|_this, _: &MouseDownEvent, window, cx| {
                            let next = match cx.viva_theme().mode {
                                ThemeMode::Dark => ThemeMode::Light,
                                ThemeMode::Light => ThemeMode::Dark,
                            };
                            VivaTheme::set_mode(Some(next), Some(window), cx);
                            cx.notify();
                        }),
                    )),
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

fn header_btn<F>(
    id: &'static str,
    icon: Option<IconName>,
    label: String,
    primary: bool,
    theme: &VivaTheme,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    let bg = if primary {
        theme.colors.accent
    } else {
        theme.colors.bg.elevated
    };
    let hover_bg = if primary {
        theme.colors.accent_hover
    } else {
        theme.colors.bg.hover
    };
    let fg = if primary {
        theme.colors.text.on_accent
    } else {
        theme.colors.text.primary
    };
    let border = if primary {
        theme.colors.accent
    } else {
        theme.colors.border.subtle
    };
    let focus_color = theme.colors.border.focus;

    div()
        .id(id)
        .h(px(HEADER_CTRL_HEIGHT_PX))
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
        .gap(theme.spacing.xs)
        .text_size(theme.typography.label)
        .text_color(fg)
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .children(icon.map(|name| Icon::new(name).size(theme.icons.sm).text_color(fg)))
        .child(SharedString::from(label))
}

fn header_icon_btn<F>(
    id: &'static str,
    icon: IconName,
    theme: &VivaTheme,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    let bg = theme.colors.bg.elevated;
    let hover_bg = theme.colors.bg.hover;
    let fg = theme.colors.text.secondary;
    let fg_hover = theme.colors.text.primary;
    let border = theme.colors.border.subtle;
    let focus_color = theme.colors.border.focus;

    div()
        .id(id)
        .w(px(HEADER_CTRL_HEIGHT_PX))
        .h(px(HEADER_CTRL_HEIGHT_PX))
        .flex_shrink_0()
        .rounded(theme.radii.md)
        .cursor_pointer()
        .bg(bg)
        .border_1()
        .border_color(border)
        .hover(move |s| s.bg(hover_bg).text_color(fg_hover))
        .focus_visible(move |s| s.border_color(focus_color))
        .flex()
        .items_center()
        .justify_center()
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(Icon::new(icon).size(theme.icons.sm).text_color(fg))
}
