//! Slim left `IconRail` for opening and toggling the Assets / Effects / AI drawers.

use gpui::{
    ClickEvent, Context, InteractiveElement, IntoElement, ParentElement, Pixels, SharedString,
    Styled, div, px,
};
use rust_i18n::t;

use crate::ui::components::{ButtonVariant, IconButton, IconName};
use crate::ui::shell::DrawerKind;
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Fixed width of the vertical left `IconRail` (structural chrome constant).
const ICON_RAIL_WIDTH_PX: f32 = 54.0;
/// Active selection indicator pill width on the leading edge.
const RAIL_INDICATOR_WIDTH_PX: f32 = 2.0;
/// Active selection indicator pill height.
const RAIL_INDICATOR_HEIGHT_PX: f32 = 20.0;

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

        let mut top_group = div().flex().flex_col().items_center().gap(theme.spacing.sm);

        for (id, kind, icon, label) in items {
            let selected = drawer_open && active_drawer == kind;
            let fg = if selected {
                theme.colors.accent_text
            } else {
                theme.colors.text.secondary
            };

            top_group = top_group.child(
                div()
                    .relative()
                    .w_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .children(selected.then(|| {
                        div()
                            .absolute()
                            .left(Pixels::ZERO)
                            .top(theme.spacing.xs)
                            .w(px(RAIL_INDICATOR_WIDTH_PX))
                            .h(px(RAIL_INDICATOR_HEIGHT_PX))
                            .rounded(theme.radii.full)
                            .bg(theme.colors.accent)
                    }))
                    .child(
                        IconButton::new(id, icon)
                            .md()
                            .variant(ButtonVariant::Ghost)
                            .selected(selected)
                            .tooltip(label.clone())
                            .accessibility_label(label.clone())
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.toggle_drawer(kind);
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(fg)
                            .child(SharedString::from(label)),
                    ),
            );
        }

        let bottom_tip = if bottom_expanded {
            t!("shell.rail.toggle_bottom_hide").into_owned()
        } else {
            t!("shell.rail.toggle_bottom_show").into_owned()
        };
        let bottom_fg = if bottom_expanded {
            theme.colors.accent_text
        } else {
            theme.colors.text.secondary
        };

        let bottom_toggle = div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme.spacing.xs)
            .child(
                IconButton::new("rail-toggle-bottom", IconName::PanelBottom)
                    .md()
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
                    .text_size(theme.typography.caption)
                    .text_color(bottom_fg)
                    .child(SharedString::from(
                        t!("shell.rail.toggle_bottom").into_owned(),
                    )),
            );

        div()
            .id("shell-icon-rail")
            .w(px(ICON_RAIL_WIDTH_PX))
            .flex_shrink_0()
            .h_full()
            .py(theme.spacing.sm)
            .flex()
            .flex_col()
            .items_center()
            .justify_between()
            .bg(crate::ui::theme::sidebar_vibrancy_bg(&theme))
            .border_r_1()
            .border_color(theme.colors.border.subtle)
            .child(top_group)
            .child(bottom_toggle)
    }
}
