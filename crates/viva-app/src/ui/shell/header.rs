//! Slim macOS-native header / title-bar chrome using `ui::components`, `ui::theme`, and `t!()`.

use gpui::{
    Anchor, App, ClickEvent, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton,
    MouseDownEvent, ParentElement, SharedString, Styled, WindowControlArea, div, px,
};
use gpui_component::button::{Button as GpuiButton, ButtonVariants as _};
use gpui_component::popover::Popover;
use gpui_component::{Disableable as _, Sizable as _};
use rust_i18n::t;
use viva_render::ExportFormat;

use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::theme::{
    ActiveVivaTheme, TITLEBAR_HEIGHT_PX, TITLEBAR_LEFT_INSET_PX, ThemeMode, VivaTheme,
};
use crate::workbench::VivaWorkbench;

/// Vertical divider thickness inside the header toolbar.
const HAIRLINE_PX: f32 = 1.0;
/// Width of the Export dropdown popover menu.
const EXPORT_MENU_WIDTH_PX: f32 = 228.0;

/// Cycles appearance override: Follow System (`None`) -> Light -> Dark -> Follow System.
pub(crate) fn next_theme_override(current: Option<ThemeMode>) -> Option<ThemeMode> {
    match current {
        None => Some(ThemeMode::Light),
        Some(ThemeMode::Light) => Some(ThemeMode::Dark),
        Some(ThemeMode::Dark) => None,
    }
}

impl VivaWorkbench {
    pub(crate) fn render_shell_header(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let bg_busy = self.background_job_busy;
        let wb_entity = cx.entity();
        let export_label = t!("shell.header.export_menu").into_owned();
        let export_menu_theme = theme.clone();

        let export_trigger = GpuiButton::new("btn-export-menu")
            .primary()
            .small()
            .loading(bg_busy)
            .disabled(bg_busy)
            .rounded(theme.radii.md)
            .text_size(theme.typography.label)
            .gap(theme.spacing.xs)
            .icon(
                Icon::new(IconName::Download)
                    .size(IconSize::Sm)
                    .into_gpui_icon(&theme),
            )
            .label(export_label)
            .child(
                Icon::new(IconName::ChevronDown)
                    .size(IconSize::Sm)
                    .color(theme.colors.text.on_fill),
            );

        let export_popover = Popover::new("shell-export-popover")
            .anchor(Anchor::TopRight)
            .trigger(export_trigger)
            .content(move |popover_state, window, cx| {
                let state_entity = cx.entity();
                let items = [
                    (
                        "export-item-mp4",
                        IconName::Film,
                        t!("shell.header.export_mp4").into_owned(),
                        t!("shell.header.export_mp4_hint").into_owned(),
                        ExportFormat::Mp4,
                        "viva-master.mp4",
                        true,
                    ),
                    (
                        "export-item-fcpxml",
                        IconName::FileCode,
                        t!("shell.header.export_fcpxml").into_owned(),
                        t!("shell.header.export_fcpxml_hint").into_owned(),
                        ExportFormat::Fcpxml,
                        "viva-sequence.fcpxml",
                        false,
                    ),
                    (
                        "export-item-otio",
                        IconName::FileBraces,
                        t!("shell.header.export_otio").into_owned(),
                        t!("shell.header.export_otio_hint").into_owned(),
                        ExportFormat::Otio,
                        "viva-sequence.otio",
                        false,
                    ),
                    (
                        "export-item-jianying",
                        IconName::Scissors,
                        t!("shell.header.export_jianying").into_owned(),
                        t!("shell.header.export_jianying_hint").into_owned(),
                        ExportFormat::Jianying,
                        "viva-jianying-draft",
                        false,
                    ),
                ];

                let mut menu = div()
                    .w(px(EXPORT_MENU_WIDTH_PX))
                    .py(export_menu_theme.spacing.xs)
                    .flex()
                    .flex_col()
                    .gap(export_menu_theme.spacing.xs);

                for (id, icon, title, hint, fmt, out_name, is_primary) in items {
                    let wb = wb_entity.clone();
                    let wb_key = wb_entity.clone();
                    let st = state_entity.clone();
                    let st_key = state_entity.clone();
                    let item_focus = window
                        .use_keyed_state(SharedString::from(format!("{id}-focus")), cx, |_, cx| {
                            cx.focus_handle()
                        })
                        .read(cx)
                        .clone();
                    let is_focused = item_focus.is_focused(window);
                    let focus_border = export_menu_theme.colors.border.focus;
                    let hover_bg = export_menu_theme.colors.bg.hover;
                    let fg = export_menu_theme.colors.text.primary;
                    let sub_fg = export_menu_theme.colors.text.secondary;
                    let icon_fg = if is_primary {
                        export_menu_theme.colors.accent_text
                    } else {
                        export_menu_theme.colors.text.secondary
                    };
                    let radius = export_menu_theme.radii.md;
                    let pad_x = export_menu_theme.spacing.sm;
                    let pad_y = export_menu_theme.spacing.xs;
                    let gap = export_menu_theme.spacing.sm;
                    let title_sz = export_menu_theme.typography.label;
                    let hint_sz = export_menu_theme.typography.caption;

                    menu = menu.child(
                        div()
                            .id(id)
                            .track_focus(&item_focus)
                            .tab_index(0)
                            .px(pad_x)
                            .py(pad_y)
                            .rounded(radius)
                            .border_1()
                            .border_color(if is_focused {
                                focus_border
                            } else {
                                gpui::transparent_black()
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(gap)
                            .hover(move |s| s.bg(hover_bg))
                            .on_mouse_down(
                                MouseButton::Left,
                                move |_: &MouseDownEvent, window, cx: &mut App| {
                                    st.update(cx, |p, cx| p.dismiss(window, cx));
                                    wb.update(cx, |this, cx| {
                                        this.run_export(fmt, out_name, cx);
                                    });
                                    cx.stop_propagation();
                                },
                            )
                            .on_key_down(move |ev: &KeyDownEvent, window, cx: &mut App| {
                                if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                                    st_key.update(cx, |p, cx| p.dismiss(window, cx));
                                    wb_key.update(cx, |this, cx| {
                                        this.run_export(fmt, out_name, cx);
                                    });
                                    cx.stop_propagation();
                                }
                            })
                            .child(Icon::new(icon).size(IconSize::Sm).color(icon_fg))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(title_sz)
                                            .text_color(fg)
                                            .child(SharedString::from(title)),
                                    )
                                    .child(
                                        div()
                                            .text_size(hint_sz)
                                            .text_color(sub_fg)
                                            .child(SharedString::from(hint)),
                                    ),
                            ),
                    );
                }
                let _ = popover_state;
                menu
            });

        let (theme_icon, theme_tip) = match theme.appearance_override {
            None => (
                IconName::Monitor,
                t!("shell.header.theme_system").into_owned(),
            ),
            Some(ThemeMode::Light) => (IconName::Sun, t!("shell.header.theme_light").into_owned()),
            Some(ThemeMode::Dark) => (IconName::Moon, t!("shell.header.theme_dark").into_owned()),
        };

        div()
            .id("shell-header")
            .h(px(TITLEBAR_HEIGHT_PX))
            .pl(px(TITLEBAR_LEFT_INSET_PX))
            .pr(theme.spacing.md)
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
                    .h_full()
                    .min_w_0()
                    .overflow_hidden()
                    .window_control_area(WindowControlArea::Drag)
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
                    ),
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
                                this.commit_doc(&t!("shell.status.magnet_done"));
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
                            .loading(bg_busy)
                            .disabled(bg_busy)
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
                    .child(export_popover)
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
                                cx.set_menus(crate::build_macos_menus());
                                cx.notify();
                            })),
                    )
                    .child(
                        IconButton::new("btn-toggle-theme", theme_icon)
                            .sm()
                            .variant(ButtonVariant::Secondary)
                            .tooltip(theme_tip.clone())
                            .accessibility_label(theme_tip)
                            .on_click(cx.listener(|_this, _: &ClickEvent, window, cx| {
                                let next = next_theme_override(cx.viva_theme().appearance_override);
                                VivaTheme::set_mode(next, Some(window), cx);
                                cx.notify();
                            })),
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
