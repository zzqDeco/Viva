//! Standard panel header with optional leading icon, title, subtitle, and actions slot.

use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::{ActiveVivaTheme, SUBHEADER_HEIGHT_PX};
use gpui::{
    AnyElement, App, IntoElement, ParentElement, RenderOnce, SharedString, Styled, Window, div,
    prelude::FluentBuilder as _, px,
};

/// Consistent header bar used across drawers, inspector, chat column, and timeline panel.
#[derive(IntoElement)]
pub struct PanelHeader {
    title: SharedString,
    subtitle: Option<SharedString>,
    icon: Option<IconName>,
    actions: Vec<AnyElement>,
    bordered: bool,
}

impl PanelHeader {
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            subtitle: None,
            icon: None,
            actions: Vec::new(),
            bordered: true,
        }
    }

    pub fn subtitle(mut self, subtitle: impl Into<SharedString>) -> Self {
        self.subtitle = Some(subtitle.into());
        self
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn action(mut self, element: impl IntoElement) -> Self {
        self.actions.push(element.into_any_element());
        self
    }

    pub fn bordered(mut self, bordered: bool) -> Self {
        self.bordered = bordered;
        self
    }
}

impl ParentElement for PanelHeader {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.actions.extend(elements);
    }
}

impl RenderOnce for PanelHeader {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();

        div()
            .w_full()
            .h(px(SUBHEADER_HEIGHT_PX))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_between()
            .gap(t.spacing.sm)
            .px(t.spacing.lg)
            .bg(t.colors.bg.panel)
            .when(self.bordered, |this| {
                this.border_b_1().border_color(t.colors.border.subtle)
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(t.spacing.sm)
                    .when_some(self.icon, |this, icon_name| {
                        this.child(
                            Icon::new(icon_name)
                                .size(IconSize::Sm)
                                .color(t.colors.text.secondary),
                        )
                    })
                    .child(
                        div()
                            .min_w_0()
                            .flex()
                            .items_baseline()
                            .gap(t.spacing.sm)
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_size(t.typography.body)
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(t.colors.text.primary)
                                    .child(self.title),
                            )
                            .when_some(self.subtitle, |this, sub| {
                                this.child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(t.typography.caption)
                                        .text_color(t.colors.text.tertiary)
                                        .child(sub),
                                )
                            }),
                    ),
            )
            .when(!self.actions.is_empty(), |this| {
                this.child(
                    div()
                        .flex_shrink_0()
                        .flex()
                        .items_center()
                        .gap(t.spacing.xs)
                        .children(self.actions),
                )
            })
    }
}
