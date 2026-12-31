//! Reusable confirmation / dialog primitive (`Modal`) styled with `ui::theme` tokens.

use crate::ui::components::button::{Button, ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::components::{ClickHandler, VoidHandler};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    AnyElement, App, ClickEvent, ElementId, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, Pixels, RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window,
    div, prelude::FluentBuilder as _,
};
use rust_i18n::t;
use std::rc::Rc;

/// Reusable confirmation / dialog primitive supporting title, description, optional
/// custom body children, standard vs danger confirmation styling, `Esc` dismiss,
/// and confirm & cancel [`Button`] controls.
///
/// By default, `Modal` renders as a centered overlay with a dimmed backdrop.
/// Set `.inline(true)` to render only the elevated dialog card (for example in the gallery).
#[derive(IntoElement)]
pub struct Modal {
    id: ElementId,
    title: SharedString,
    description: Option<SharedString>,
    icon: Option<IconName>,
    danger: bool,
    inline: bool,
    max_width: Option<Pixels>,
    confirm_label: Option<SharedString>,
    cancel_label: Option<SharedString>,
    confirm_disabled: bool,
    confirm_loading: bool,
    on_confirm: Option<ClickHandler>,
    on_cancel: Option<VoidHandler>,
    children: Vec<AnyElement>,
}

impl Modal {
    pub fn new(id: impl Into<ElementId>, title: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            description: None,
            icon: None,
            danger: false,
            inline: false,
            max_width: None,
            confirm_label: None,
            cancel_label: None,
            confirm_disabled: false,
            confirm_loading: false,
            on_confirm: None,
            on_cancel: None,
            children: Vec::new(),
        }
    }

    pub fn description(mut self, description: impl Into<SharedString>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    /// Style the confirmation action as destructive (`ButtonVariant::Danger`).
    pub fn danger(mut self, danger: bool) -> Self {
        self.danger = danger;
        self
    }

    /// Render only the dialog card inline without a fullscreen backdrop overlay.
    pub fn inline(mut self, inline: bool) -> Self {
        self.inline = inline;
        self
    }

    /// Override the default maximum width (`spacing.xxl * 20.0`, i.e. `480px`) of the dialog card.
    pub fn max_w(mut self, w: Pixels) -> Self {
        self.max_width = Some(w);
        self
    }

    pub fn confirm_label(mut self, label: impl Into<SharedString>) -> Self {
        self.confirm_label = Some(label.into());
        self
    }

    pub fn cancel_label(mut self, label: impl Into<SharedString>) -> Self {
        self.cancel_label = Some(label.into());
        self
    }

    pub fn confirm_disabled(mut self, disabled: bool) -> Self {
        self.confirm_disabled = disabled;
        self
    }

    pub fn confirm_loading(mut self, loading: bool) -> Self {
        self.confirm_loading = loading;
        self
    }

    pub fn on_confirm(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_confirm = Some(Rc::new(handler));
        self
    }

    pub fn on_cancel(mut self, handler: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_cancel = Some(Rc::new(handler));
        self
    }
}

impl ParentElement for Modal {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.children.extend(elements);
    }
}

impl RenderOnce for Modal {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let card_id: ElementId = (self.id.clone(), "card").into();
        let close_id: ElementId = (self.id.clone(), "close").into();
        let cancel_id: ElementId = (self.id.clone(), "cancel").into();
        let confirm_id: ElementId = (self.id.clone(), "confirm").into();
        let backdrop_id: ElementId = (self.id.clone(), "backdrop").into();

        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();

        let confirm_label = self
            .confirm_label
            .unwrap_or_else(|| SharedString::from(t!("components.modal.confirm").into_owned()));
        let cancel_label = self
            .cancel_label
            .unwrap_or_else(|| SharedString::from(t!("components.modal.cancel").into_owned()));
        let close_label = SharedString::from(t!("components.modal.close").into_owned());

        let leading_icon = self.icon.or(if self.danger {
            Some(IconName::TriangleAlert)
        } else {
            Some(IconName::Info)
        });
        let icon_color = if self.danger {
            t.colors.danger
        } else {
            t.colors.accent_text
        };
        let icon_bg = if self.danger {
            t.colors.danger_muted
        } else {
            t.colors.accent_muted
        };

        let on_cancel_key = self.on_cancel.clone();
        let on_cancel_close = self.on_cancel.clone();
        let on_cancel_btn = self.on_cancel.clone();
        let on_cancel_backdrop = self.on_cancel;
        let on_confirm = self.on_confirm;

        let mut cancel_btn = Button::new(cancel_id)
            .variant(ButtonVariant::Secondary)
            .size(ButtonSize::Sm)
            .label(cancel_label);
        if let Some(handler) = on_cancel_btn {
            cancel_btn = cancel_btn.on_click(move |_, window, cx| {
                handler(window, cx);
                cx.stop_propagation();
            });
        }

        let mut confirm_btn = Button::new(confirm_id)
            .variant(if self.danger {
                ButtonVariant::Danger
            } else {
                ButtonVariant::Primary
            })
            .size(ButtonSize::Sm)
            .disabled(self.confirm_disabled)
            .loading(self.confirm_loading)
            .label(confirm_label);
        if let Some(handler) = on_confirm {
            confirm_btn = confirm_btn.on_click(move |ev, window, cx| {
                handler(ev, window, cx);
                cx.stop_propagation();
            });
        }

        let mut close_btn = IconButton::new(close_id, IconName::Close)
            .variant(ButtonVariant::Ghost)
            .sm()
            .tooltip(close_label);
        if let Some(handler) = on_cancel_close {
            close_btn = close_btn.on_click(move |_, window, cx| {
                handler(window, cx);
                cx.stop_propagation();
            });
        }

        let card = div()
            .id(card_id)
            .w_full()
            .when(!self.inline, |el| {
                el.max_w(self.max_width.unwrap_or(t.spacing.xxl * 20.0))
            })
            .flex()
            .flex_col()
            .gap(t.spacing.md)
            .p(t.spacing.lg)
            .rounded(t.radii.lg)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(if self.danger {
                t.colors.danger.opacity(0.5)
            } else {
                t.colors.border.strong
            })
            .track_focus(&focus_handle)
            .on_click(|_, _, cx| cx.stop_propagation())
            .when_some(on_cancel_key, |el, handler| {
                el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                    if ev.keystroke.key.as_str() == "escape" {
                        handler(window, cx);
                        cx.stop_propagation();
                    }
                })
            })
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(t.spacing.sm)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_start()
                            .gap(t.spacing.sm)
                            .when_some(leading_icon, |row, icon_name| {
                                row.child(
                                    div()
                                        .flex_shrink_0()
                                        .p(t.spacing.xs)
                                        .rounded(t.radii.md)
                                        .bg(icon_bg)
                                        .child(
                                            Icon::new(icon_name)
                                                .size(IconSize::Lg)
                                                .color(icon_color),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap(t.spacing.xs)
                                    .child(
                                        div()
                                            .text_size(t.typography.title)
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.colors.text.primary)
                                            .child(self.title),
                                    )
                                    .when_some(self.description, |col, desc| {
                                        col.child(
                                            div()
                                                .text_size(t.typography.label)
                                                .text_color(t.colors.text.secondary)
                                                .child(desc),
                                        )
                                    }),
                            ),
                    )
                    .child(close_btn),
            )
            .when(!self.children.is_empty(), |el| {
                el.child(
                    div()
                        .w_full()
                        .flex()
                        .flex_col()
                        .gap(t.spacing.sm)
                        .children(self.children),
                )
            })
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap(t.spacing.sm)
                    .pt(t.spacing.xs)
                    .child(cancel_btn)
                    .child(confirm_btn),
            );

        if self.inline {
            card.into_any_element()
        } else {
            div()
                .id(backdrop_id)
                .absolute()
                .inset_0()
                .flex()
                .items_center()
                .justify_center()
                .p(t.spacing.lg)
                .bg(t.colors.bg.canvas.opacity(0.65))
                .when_some(on_cancel_backdrop, |el, handler| {
                    el.on_click(move |_, window, cx| {
                        handler(window, cx);
                        cx.stop_propagation();
                    })
                })
                .child(card)
                .into_any_element()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modal_builder_defaults_and_danger_mode() {
        let modal = Modal::new("confirm-delete", "Delete clip?")
            .description("This removes the selected clip from track V1.")
            .danger(true)
            .confirm_label("Delete")
            .cancel_label("Cancel")
            .inline(true);

        assert_eq!(modal.title, SharedString::from("Delete clip?"));
        assert!(modal.danger);
        assert!(modal.inline);
        assert_eq!(modal.confirm_label, Some(SharedString::from("Delete")));
        assert_eq!(modal.cancel_label, Some(SharedString::from("Cancel")));
        assert_eq!(modal.max_width, None);

        let wide = Modal::new("wide", "Wide modal").max_w(gpui::px(640.0));
        assert_eq!(wide.max_width, Some(gpui::px(640.0)));
    }
}
