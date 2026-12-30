//! Slim left `IconRail` for opening and toggling the Assets / Effects / AI drawers.

use gpui::{
    Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, ParentElement,
    SharedString, Styled, div, px,
};
use gpui_component::Icon;
use gpui_kit_assets::IconName;
use rust_i18n::t;

use crate::ui::shell::DrawerKind;
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Fixed width of the vertical left `IconRail` (structural chrome constant).
const ICON_RAIL_WIDTH_PX: f32 = 52.0;
/// Square hit target size for each rail button.
const RAIL_BUTTON_SIZE_PX: f32 = 36.0;
/// Active selection indicator pill width on the leading edge.
const RAIL_INDICATOR_WIDTH_PX: f32 = 2.0;
/// Active selection indicator pill height.
const RAIL_INDICATOR_HEIGHT_PX: f32 = 18.0;

impl VivaWorkbench {
    pub(crate) fn render_icon_rail(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let drawer_open = self.shell.layout.drawer_open;
        let active_drawer = self.shell.layout.active_drawer;
        let bottom_expanded = self.shell.layout.bottom_expanded;

        let items = [
            (
                "rail-assets",
                DrawerKind::Assets,
                IconName::FolderOpen,
                t!("shell.rail.assets").into_owned(),
            ),
            (
                "rail-effects",
                DrawerKind::Effects,
                IconName::Sparkles,
                t!("shell.rail.effects").into_owned(),
            ),
            (
                "rail-ai-models",
                DrawerKind::AiModels,
                IconName::Cpu,
                t!("shell.rail.ai_models").into_owned(),
            ),
        ];

        let mut rail = div()
            .id("shell-icon-rail")
            .w(px(ICON_RAIL_WIDTH_PX))
            .flex_shrink_0()
            .h_full()
            .py(theme.spacing.sm)
            .flex()
            .flex_col()
            .items_center()
            .justify_between()
            .bg(theme.colors.bg.sidebar)
            .border_r_1()
            .border_color(theme.colors.border.subtle);

        let mut top_group = div().flex().flex_col().items_center().gap(theme.spacing.xs);

        for (id, kind, icon, label) in items {
            let selected = drawer_open && active_drawer == kind;
            let bg_active = theme.colors.bg.selected;
            let bg_hover = theme.colors.bg.hover;
            let fg_active = theme.colors.accent;
            let fg_idle = theme.colors.text.secondary;
            let fg_hover = theme.colors.text.primary;
            let focus_color = theme.colors.border.focus;

            top_group = top_group.child(
                div()
                    .id(id)
                    .relative()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.toggle_drawer(kind);
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .relative()
                            .w(px(RAIL_BUTTON_SIZE_PX))
                            .h(px(RAIL_BUTTON_SIZE_PX))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(theme.radii.md)
                            .bg(if selected {
                                bg_active
                            } else {
                                theme.colors.bg.sidebar
                            })
                            .border_1()
                            .border_color(if selected {
                                theme.colors.border.subtle
                            } else {
                                theme.colors.bg.sidebar
                            })
                            .hover(move |s| {
                                if selected {
                                    s
                                } else {
                                    s.bg(bg_hover).text_color(fg_hover)
                                }
                            })
                            .focus_visible(move |s| s.border_color(focus_color))
                            .child(
                                Icon::new(icon)
                                    .size(theme.icons.md)
                                    .text_color(if selected { fg_active } else { fg_idle }),
                            )
                            .children(selected.then(|| {
                                div()
                                    .absolute()
                                    .left(px(-f32::from(theme.spacing.sm)))
                                    .w(px(RAIL_INDICATOR_WIDTH_PX))
                                    .h(px(RAIL_INDICATOR_HEIGHT_PX))
                                    .rounded(theme.radii.full)
                                    .bg(theme.colors.accent)
                            })),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(if selected { fg_active } else { fg_idle })
                            .child(SharedString::from(label)),
                    ),
            );
        }

        let bottom_bg_hover = theme.colors.bg.hover;
        let bottom_fg = if bottom_expanded {
            theme.colors.accent
        } else {
            theme.colors.text.secondary
        };

        let bottom_toggle = div()
            .id("rail-toggle-bottom")
            .flex()
            .flex_col()
            .items_center()
            .gap(theme.spacing.xs)
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                    this.toggle_bottom_panel();
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .child(
                div()
                    .w(px(RAIL_BUTTON_SIZE_PX))
                    .h(px(RAIL_BUTTON_SIZE_PX))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(theme.radii.md)
                    .bg(if bottom_expanded {
                        theme.colors.bg.selected
                    } else {
                        theme.colors.bg.sidebar
                    })
                    .hover(move |s| s.bg(bottom_bg_hover))
                    .child(
                        Icon::new(IconName::PanelBottom)
                            .size(theme.icons.md)
                            .text_color(bottom_fg),
                    ),
            )
            .child(
                div()
                    .text_size(theme.typography.caption)
                    .text_color(bottom_fg)
                    .child(SharedString::from(
                        t!("shell.rail.toggle_bottom").into_owned(),
                    )),
            );

        rail = rail.child(top_group).child(bottom_toggle);
        rail
    }
}
