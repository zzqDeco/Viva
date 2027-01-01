//! Slim `36px` macOS-native window header / title-bar chrome with inline Sequence Switcher,
//! Right Dock toggle, and Export menu.

use gpui::{
    Anchor, App, ClickEvent, Context, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, MouseDownEvent, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    WindowControlArea, div, px,
};
use gpui_component::button::{Button as GpuiButton, ButtonVariants as _};
use gpui_component::input::Input;
use gpui_component::popover::Popover;
use gpui_component::tooltip::Tooltip;
use gpui_component::{Disableable as _, Sizable as _};
use rust_i18n::t;
use viva_render::ExportFormat;

use crate::ui::components::{ButtonVariant, Icon, IconButton, IconName, IconSize};
use crate::ui::theme::{ActiveVivaTheme, TITLEBAR_HEIGHT_PX, TITLEBAR_LEFT_INSET_PX};
use crate::workbench::VivaWorkbench;

/// Thin horizontal separator inside popover menus.
const HAIRLINE_PX: f32 = 1.0;
/// Width of the Export dropdown popover menu.
const EXPORT_MENU_WIDTH_PX: f32 = 228.0;
/// Width of the inline Sequence Switcher dropdown popover.
const SEQUENCE_MENU_WIDTH_PX: f32 = 248.0;
/// Compact width of the inline project title rename editor inside `#shell-header`.
const TITLE_RENAME_INPUT_WIDTH_PX: f32 = 220.0;

impl VivaWorkbench {
    pub(crate) fn render_shell_header(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let bg_busy = self.background_job_busy;
        let right_dock_open = self.shell.layout.right_dock_open;
        let wb_entity = cx.entity();
        let wb_seq_entity = cx.entity();

        let active_seq_name = self
            .sequences
            .iter()
            .find(|s| s.is_default)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| t!("shell.sequence.main_default").into_owned());
        let spec_caption = format!(
            "{}×{} · {}fps",
            self.doc.width, self.doc.height, self.doc.fps
        );
        let seq_pill_label = format!("{active_seq_name} · {spec_caption}");

        let seq_trigger = GpuiButton::new("btn-sequence-switcher")
            .ghost()
            .xsmall()
            .rounded(theme.radii.md)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .bg(theme.colors.bg.panel)
            .text_size(theme.typography.caption)
            .text_color(theme.colors.text.secondary)
            .gap(theme.spacing.xs)
            .icon(
                Icon::new(IconName::Layers)
                    .size(IconSize::Sm)
                    .color(theme.colors.text.secondary)
                    .into_gpui_icon(&theme),
            )
            .label(seq_pill_label)
            .tooltip(t!("shell.sequence.switcher_tooltip").into_owned())
            .child(
                Icon::new(IconName::ChevronDown)
                    .size(IconSize::Sm)
                    .color(theme.colors.text.tertiary),
            );

        let seq_entries: Vec<(String, String, bool)> = self
            .sequences
            .iter()
            .map(|s| (s.id.clone(), s.name.clone(), s.is_default))
            .collect();
        let seq_menu_theme = theme.clone();
        let active_spec_for_menu = spec_caption.clone();

        let sequence_popover = Popover::new("shell-sequence-popover")
            .anchor(Anchor::TopLeft)
            .trigger(seq_trigger)
            .content(move |popover_state, window, cx| {
                let state_entity = cx.entity();
                let mut menu = div()
                    .w(px(SEQUENCE_MENU_WIDTH_PX))
                    .py(seq_menu_theme.spacing.xs)
                    .flex()
                    .flex_col()
                    .gap(seq_menu_theme.spacing.xs);

                menu = menu.child(
                    div()
                        .px(seq_menu_theme.spacing.sm)
                        .py(seq_menu_theme.spacing.xs)
                        .text_size(seq_menu_theme.typography.caption)
                        .text_color(seq_menu_theme.colors.text.tertiary)
                        .child(SharedString::from(
                            t!("shell.sequence.switcher_title").into_owned(),
                        )),
                );

                for (sid, sname, is_active) in &seq_entries {
                    let wb = wb_seq_entity.clone();
                    let wb_key = wb_seq_entity.clone();
                    let st = state_entity.clone();
                    let st_key = state_entity.clone();
                    let sid_click = sid.clone();
                    let sid_key = sid.clone();
                    let active_flag = *is_active;
                    let row_id = SharedString::from(format!("seq-menu-item-{sid}"));
                    let item_focus = window
                        .use_keyed_state(
                            SharedString::from(format!("seq-menu-item-{sid}-focus")),
                            cx,
                            |_, cx| cx.focus_handle(),
                        )
                        .read(cx)
                        .clone();
                    let is_focused = item_focus.is_focused(window);
                    let focus_border = seq_menu_theme.colors.border.focus;
                    let hover_bg = seq_menu_theme.colors.bg.hover;
                    let fg = seq_menu_theme.colors.text.primary;
                    let sub_fg = seq_menu_theme.colors.text.tertiary;
                    let accent_fg = seq_menu_theme.colors.accent_text;

                    menu = menu.child(
                        div()
                            .id(row_id)
                            .track_focus(&item_focus)
                            .tab_index(0)
                            .px(seq_menu_theme.spacing.sm)
                            .py(seq_menu_theme.spacing.xs)
                            .rounded(seq_menu_theme.radii.md)
                            .border_1()
                            .border_color(if is_focused {
                                focus_border
                            } else {
                                gpui::transparent_black()
                            })
                            .bg(if active_flag {
                                seq_menu_theme.colors.bg.selected
                            } else {
                                gpui::transparent_black()
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(seq_menu_theme.spacing.sm)
                            .hover(move |s| s.bg(hover_bg))
                            .on_mouse_down(
                                MouseButton::Left,
                                move |_: &MouseDownEvent, window, cx: &mut App| {
                                    st.update(cx, |p, cx| p.dismiss(window, cx));
                                    if !active_flag {
                                        wb.update(cx, |this, cx| {
                                            this.switch_sequence(&sid_click, cx);
                                        });
                                    }
                                    cx.stop_propagation();
                                },
                            )
                            .on_key_down(move |ev: &KeyDownEvent, window, cx: &mut App| {
                                if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                                    st_key.update(cx, |p, cx| p.dismiss(window, cx));
                                    if !active_flag {
                                        wb_key.update(cx, |this, cx| {
                                            this.switch_sequence(&sid_key, cx);
                                        });
                                    }
                                    cx.stop_propagation();
                                }
                            })
                            .child(if active_flag {
                                Icon::new(IconName::Check)
                                    .size(IconSize::Sm)
                                    .color(accent_fg)
                                    .into_any_element()
                            } else {
                                div()
                                    .w(seq_menu_theme.icons.sm)
                                    .h(seq_menu_theme.icons.sm)
                                    .flex_shrink_0()
                                    .into_any_element()
                            })
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .truncate()
                                            .text_size(seq_menu_theme.typography.label)
                                            .text_color(fg)
                                            .child(SharedString::from(sname.clone())),
                                    )
                                    .children(active_flag.then(|| {
                                        div()
                                            .font_family("Menlo")
                                            .text_size(seq_menu_theme.typography.caption)
                                            .text_color(sub_fg)
                                            .child(SharedString::from(active_spec_for_menu.clone()))
                                    })),
                            ),
                    );
                }

                menu = menu.child(
                    div()
                        .h(px(HAIRLINE_PX))
                        .w_full()
                        .my(seq_menu_theme.spacing.xs)
                        .bg(seq_menu_theme.colors.border.subtle),
                );

                let create_items = [
                    (
                        "seq-menu-new-portrait",
                        t!("shell.sequence.new_portrait_item").into_owned(),
                        true,
                    ),
                    (
                        "seq-menu-new-landscape",
                        t!("shell.sequence.new_landscape_item").into_owned(),
                        false,
                    ),
                ];

                for (id, title, is_portrait) in create_items {
                    let wb = wb_seq_entity.clone();
                    let wb_key = wb_seq_entity.clone();
                    let st = state_entity.clone();
                    let st_key = state_entity.clone();
                    let item_focus = window
                        .use_keyed_state(SharedString::from(format!("{id}-focus")), cx, |_, cx| {
                            cx.focus_handle()
                        })
                        .read(cx)
                        .clone();
                    let is_focused = item_focus.is_focused(window);
                    let focus_border = seq_menu_theme.colors.border.focus;
                    let hover_bg = seq_menu_theme.colors.bg.hover;
                    let fg = seq_menu_theme.colors.text.primary;
                    let icon_fg = seq_menu_theme.colors.accent_text;

                    menu = menu.child(
                        div()
                            .id(id)
                            .track_focus(&item_focus)
                            .tab_index(0)
                            .px(seq_menu_theme.spacing.sm)
                            .py(seq_menu_theme.spacing.xs)
                            .rounded(seq_menu_theme.radii.md)
                            .border_1()
                            .border_color(if is_focused {
                                focus_border
                            } else {
                                gpui::transparent_black()
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(seq_menu_theme.spacing.sm)
                            .hover(move |s| s.bg(hover_bg))
                            .on_mouse_down(
                                MouseButton::Left,
                                move |_: &MouseDownEvent, window, cx: &mut App| {
                                    st.update(cx, |p, cx| p.dismiss(window, cx));
                                    wb.update(cx, |this, cx| {
                                        this.create_quick_sequence(is_portrait, cx);
                                    });
                                    cx.stop_propagation();
                                },
                            )
                            .on_key_down(move |ev: &KeyDownEvent, window, cx: &mut App| {
                                if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                                    st_key.update(cx, |p, cx| p.dismiss(window, cx));
                                    wb_key.update(cx, |this, cx| {
                                        this.create_quick_sequence(is_portrait, cx);
                                    });
                                    cx.stop_propagation();
                                }
                            })
                            .child(Icon::new(IconName::Plus).size(IconSize::Sm).color(icon_fg))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(seq_menu_theme.typography.label)
                                    .text_color(fg)
                                    .child(SharedString::from(title)),
                            ),
                    );
                }

                let _ = popover_state;
                menu
            });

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

        let title_el = if self.shell.project.renaming_title
            && let Some(ref input) = self.shell.project.rename_input
        {
            div()
                .id("shell-project-title-rename")
                .key_context("ProjectTitleRename")
                .flex_shrink_0()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                    let ks = &ev.keystroke;
                    let mods = ks.modifiers;
                    if ks.key.as_str() == "escape" {
                        this.cancel_inline_project_rename(Some(window), cx);
                        cx.stop_propagation();
                    } else if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                        && (ks.key_char.is_none() || mods.platform || mods.control)
                    {
                        // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                        // delivers them to the focused `Input`.
                        cx.stop_propagation();
                    }
                }))
                .child(
                    div()
                        .w(px(TITLE_RENAME_INPUT_WIDTH_PX))
                        .child(Input::new(input).xsmall()),
                )
                .child(
                    div()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _: &MouseDownEvent, window, cx| {
                                this.commit_inline_project_rename(Some(window), cx);
                                cx.stop_propagation();
                            }),
                        )
                        .child(
                            IconButton::new("shell-project-title-rename-ok", IconName::Check)
                                .sm()
                                .variant(ButtonVariant::Ghost)
                                .tooltip(t!("common.action.save").into_owned())
                                .accessibility_label(t!("common.action.save").into_owned())
                                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.commit_inline_project_rename(Some(window), cx);
                                    cx.stop_propagation();
                                })),
                        ),
                )
                .child(
                    div()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _: &MouseDownEvent, window, cx| {
                                this.cancel_inline_project_rename(Some(window), cx);
                                cx.stop_propagation();
                            }),
                        )
                        .child(
                            IconButton::new("shell-project-title-rename-cancel", IconName::X)
                                .sm()
                                .variant(ButtonVariant::Ghost)
                                .tooltip(t!("common.action.cancel").into_owned())
                                .accessibility_label(t!("common.action.cancel").into_owned())
                                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.cancel_inline_project_rename(Some(window), cx);
                                    cx.stop_propagation();
                                })),
                        ),
                )
                .into_any_element()
        } else {
            let title_tip = t!("shell.project.rename_tooltip").into_owned();
            div()
                .id("shell-project-title")
                .min_w_0()
                .px(theme.spacing.xs)
                .py(theme.spacing.xs)
                .rounded(theme.radii.sm)
                .cursor_pointer()
                .hover(|s| s.bg(theme.colors.bg.hover))
                .tooltip(move |window, cx| Tooltip::new(title_tip.clone()).build(window, cx))
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                    this.begin_inline_project_rename(window, cx);
                }))
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .truncate()
                        .text_size(theme.typography.body)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(self.doc.title.clone())),
                )
                .into_any_element()
        };

        div()
            .id("shell-header")
            .h(px(TITLEBAR_HEIGHT_PX))
            .pl(px(TITLEBAR_LEFT_INSET_PX))
            .pr(theme.spacing.lg)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .bg(theme.colors.bg.window)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .on_mouse_down(MouseButton::Left, |ev: &MouseDownEvent, window, _cx| {
                if ev.click_count == 2 {
                    window.titlebar_double_click();
                } else if ev.click_count == 1 {
                    window.start_window_move();
                }
            })
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(title_el)
                    .child(
                        div()
                            .flex_shrink_0()
                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                cx.stop_propagation();
                            })
                            .child(sequence_popover),
                    )
                    .child(
                        div()
                            .flex_1()
                            .h_full()
                            .window_control_area(WindowControlArea::Drag),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        IconButton::new("btn-toggle-right-dock", IconName::PanelRight)
                            .sm()
                            .variant(ButtonVariant::Ghost)
                            .selected(right_dock_open)
                            .tooltip(t!("shell.header.toggle_right_dock_tooltip").into_owned())
                            .accessibility_label(t!("shell.header.toggle_right_dock").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.toggle_right_dock(cx);
                            })),
                    )
                    .child(export_popover),
            )
    }
}
