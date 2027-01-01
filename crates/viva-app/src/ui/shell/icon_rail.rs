//! Slim `40px` pure-icon left `IconRail` for opening and toggling the purified Koda
//! material drawers (`Assets`, `Documents`, `Compositions`).

use gpui::{
    ClickEvent, Context, InteractiveElement, IntoElement, ParentElement, Pixels, Styled, div, px,
};
use rust_i18n::t;

use crate::ui::components::{ButtonVariant, IconButton, IconName};
use crate::ui::shell::DrawerKind;
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Fixed width of the vertical left pure-icon `IconRail` (structural chrome constant).
const ICON_RAIL_WIDTH_PX: f32 = 40.0;

impl VivaWorkbench {
    pub(crate) fn render_icon_rail(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let drawer_open = self.shell.layout.drawer_open;
        let active_drawer = self.shell.layout.active_drawer;

        let items = [
            (
                "rail-assets",
                DrawerKind::Assets,
                IconName::FolderOpen,
                t!("shell.rail.assets").into_owned(),
                t!("shell.rail.assets_tooltip").into_owned(),
            ),
            (
                "rail-documents",
                DrawerKind::Documents,
                IconName::FileText,
                t!("shell.rail.documents").into_owned(),
                t!("shell.rail.documents_tooltip").into_owned(),
            ),
            (
                "rail-compositions",
                DrawerKind::Compositions,
                IconName::Layers,
                t!("shell.rail.compositions").into_owned(),
                t!("shell.rail.compositions_tooltip").into_owned(),
            ),
        ];

        let mut top_group = div()
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme.spacing.sm);

        for (id, kind, icon, label, tooltip) in items {
            let selected = drawer_open && active_drawer == kind;

            top_group = top_group.child(
                div()
                    .relative()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .children(selected.then(|| {
                        div()
                            .absolute()
                            .left(Pixels::ZERO)
                            .w(theme.spacing.xs)
                            .h(theme.icons.lg)
                            .rounded(theme.radii.full)
                            .bg(theme.colors.accent)
                    }))
                    .child(
                        IconButton::new(id, icon)
                            .md()
                            .variant(ButtonVariant::Ghost)
                            .selected(selected)
                            .tooltip(tooltip)
                            .accessibility_label(label)
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.toggle_drawer(kind);
                                cx.notify();
                            })),
                    ),
            );
        }

        div()
            .id("shell-icon-rail")
            .w(px(ICON_RAIL_WIDTH_PX))
            .flex_shrink_0()
            .h_full()
            .py(theme.spacing.sm)
            .flex()
            .flex_col()
            .items_center()
            .justify_start()
            .bg(crate::ui::theme::sidebar_vibrancy_bg(&theme))
            .border_r_1()
            .border_color(theme.colors.border.subtle)
            .child(top_group)
    }
}
