//! Shared `EmptyState` and `ErrorState` templates.

use crate::ui::components::ClickHandler;
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant};
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::components::section::Section;
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    AnyElement, App, ClickEvent, ElementId, IntoElement, ParentElement, RenderOnce, SharedString,
    Styled, Window, div, prelude::FluentBuilder as _,
};
use rust_i18n::t;
use std::rc::Rc;

/// Centered empty-state template with Lucide icon, title, concise description, and optional action.
#[derive(IntoElement)]
pub struct EmptyState {
    icon: IconName,
    title: Option<SharedString>,
    description: Option<SharedString>,
    actions: Vec<AnyElement>,
    compact: bool,
}

impl EmptyState {
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            icon: IconName::Inbox,
            title: Some(title.into()),
            description: None,
            actions: Vec::new(),
            compact: false,
        }
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = icon.into();
        self
    }

    pub fn description(mut self, description: impl Into<SharedString>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn action(mut self, element: impl IntoElement) -> Self {
        self.actions.push(element.into_any_element());
        self
    }

    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }
}

impl ParentElement for EmptyState {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.actions.extend(elements);
    }
}

impl RenderOnce for EmptyState {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();
        let padding = if self.compact {
            t.spacing.lg
        } else {
            t.spacing.xxl
        };
        let title = self.title.unwrap_or_else(|| {
            SharedString::from(t!("components.empty.default_title").into_owned())
        });

        div()
            .w_full()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .text_center()
            .gap(t.spacing.sm)
            .p(padding)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .p(t.spacing.md)
                    .rounded(t.radii.lg)
                    .bg(t.colors.bg.elevated)
                    .border_1()
                    .border_color(t.colors.border.subtle)
                    .child(
                        Icon::new(self.icon)
                            .size(IconSize::Lg)
                            .color(t.colors.text.secondary),
                    ),
            )
            .child(
                div()
                    .text_size(if self.compact {
                        t.typography.body
                    } else {
                        t.typography.title
                    })
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(t.colors.text.primary)
                    .child(title),
            )
            .when_some(self.description, |this, desc| {
                this.child(
                    div()
                        .text_size(t.typography.label)
                        .text_color(t.colors.text.secondary)
                        .child(desc),
                )
            })
            .when(!self.actions.is_empty(), |this| {
                this.child(
                    div()
                        .pt(t.spacing.xs)
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_center()
                        .gap(t.spacing.sm)
                        .children(self.actions),
                )
            })
    }
}

/// Recoverable error-state template with icon, message, optional collapsible technical
/// details, and optional **Retry** button.
#[derive(IntoElement)]
pub struct ErrorState {
    id: ElementId,
    title: Option<SharedString>,
    message: SharedString,
    details: Option<SharedString>,
    details_open: bool,
    retry_label: Option<SharedString>,
    on_retry: Option<ClickHandler>,
    secondary_actions: Vec<AnyElement>,
    compact: bool,
}

impl ErrorState {
    pub fn new(id: impl Into<ElementId>, message: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            title: None,
            message: message.into(),
            details: None,
            details_open: false,
            retry_label: None,
            on_retry: None,
            secondary_actions: Vec::new(),
            compact: false,
        }
    }

    pub fn title(mut self, title: impl Into<SharedString>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Attach optional collapsible technical details (e.g. stderr, diagnostic code, path).
    pub fn details(mut self, details: impl Into<SharedString>) -> Self {
        self.details = Some(details.into());
        self
    }

    /// Set the initial expanded state of the collapsible technical details section (`false` by default).
    pub fn details_open(mut self, open: bool) -> Self {
        self.details_open = open;
        self
    }

    pub fn retry_label(mut self, label: impl Into<SharedString>) -> Self {
        self.retry_label = Some(label.into());
        self
    }

    pub fn on_retry(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_retry = Some(Rc::new(handler));
        self
    }

    pub fn action(mut self, element: impl IntoElement) -> Self {
        self.secondary_actions.push(element.into_any_element());
        self
    }

    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }
}

impl RenderOnce for ErrorState {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let padding = if self.compact {
            t.spacing.md
        } else {
            t.spacing.xl
        };
        let title = self.title.unwrap_or_else(|| {
            SharedString::from(t!("components.error.default_title").into_owned())
        });
        let retry_label = self
            .retry_label
            .unwrap_or_else(|| SharedString::from(t!("components.error.retry").into_owned()));
        let retry_id: ElementId = (self.id.clone(), "retry").into();
        let details_id: ElementId = (self.id.clone(), "details").into();

        let details_el = self.details.map(|details_text| {
            let initial_open = self.details_open;
            let open_state =
                window.use_keyed_state((self.id.clone(), "details-open"), cx, |_, _| initial_open);
            let is_open = *open_state.read(cx);
            let toggle_label = if is_open {
                t!("components.error.hide_details").into_owned()
            } else {
                t!("components.error.show_details").into_owned()
            };
            let state_for_toggle = open_state.clone();

            div()
                .w_full()
                .text_left()
                .rounded(t.radii.md)
                .bg(t.colors.bg.panel)
                .border_1()
                .border_color(t.colors.border.subtle)
                .overflow_hidden()
                .child(
                    Section::new(details_id, toggle_label)
                        .open(is_open)
                        .on_toggle(move |next_open, _, cx| {
                            state_for_toggle.update(cx, |open, cx| {
                                *open = next_open;
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .w_full()
                                .text_size(t.typography.caption)
                                .text_color(t.colors.text.secondary)
                                .child(details_text),
                        ),
                )
        });

        div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .text_center()
            .gap(t.spacing.sm)
            .p(padding)
            .rounded(t.radii.lg)
            .bg(t.colors.danger_muted)
            .border_1()
            .border_color(t.colors.danger.opacity(0.35))
            .child(
                Icon::new(IconName::CircleX)
                    .size(if self.compact {
                        IconSize::Md
                    } else {
                        IconSize::Lg
                    })
                    .color(t.colors.danger),
            )
            .child(
                div()
                    .text_size(if self.compact {
                        t.typography.body
                    } else {
                        t.typography.title
                    })
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(t.colors.text.primary)
                    .child(title),
            )
            .child(
                div()
                    .text_size(t.typography.label)
                    .text_color(t.colors.text.secondary)
                    .child(self.message),
            )
            .when_some(details_el, |this, el| this.child(el))
            .when(
                self.on_retry.is_some() || !self.secondary_actions.is_empty(),
                |this| {
                    this.child(
                        div()
                            .pt(t.spacing.xs)
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(t.spacing.sm)
                            .when_some(self.on_retry, |row, handler| {
                                row.child(
                                    Button::new(retry_id)
                                        .label(retry_label)
                                        .icon(IconName::RefreshCw)
                                        .variant(ButtonVariant::Secondary)
                                        .size(ButtonSize::Sm)
                                        .on_click(move |ev, window, cx| handler(ev, window, cx)),
                                )
                            })
                            .children(self.secondary_actions),
                    )
                },
            )
    }
}
