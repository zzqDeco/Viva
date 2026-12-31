//! `Badge`, `Chip`, and removable `ContextChip` primitives.

use crate::ui::components::button::{ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::components::{ClickHandler, VoidHandler};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use gpui::{
    App, ClickEvent, ElementId, Hsla, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _,
};
use rust_i18n::t;
use std::rc::Rc;

/// Semantic color variant for [`Badge`] and [`Chip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BadgeVariant {
    #[default]
    Neutral,
    Accent,
    Info,
    Success,
    Warning,
    Danger,
    Outline,
}

impl BadgeVariant {
    /// Resolve `(background, foreground, border)` colors from `theme`.
    pub fn colors(self, theme: &VivaTheme) -> (Hsla, Hsla, Hsla) {
        match self {
            Self::Neutral => (
                theme.colors.bg.elevated,
                theme.colors.text.secondary,
                theme.colors.border.subtle,
            ),
            Self::Accent => (
                theme.colors.accent_muted,
                theme.colors.accent_text,
                theme.colors.border.focus.opacity(0.45),
            ),
            Self::Info => (
                theme.colors.info_muted,
                theme.colors.info,
                theme.colors.info.opacity(0.35),
            ),
            Self::Success => (
                theme.colors.success_muted,
                theme.colors.success,
                theme.colors.success.opacity(0.35),
            ),
            Self::Warning => (
                theme.colors.warning_muted,
                theme.colors.warning,
                theme.colors.warning.opacity(0.35),
            ),
            Self::Danger => (
                theme.colors.danger_muted,
                theme.colors.danger,
                theme.colors.danger.opacity(0.35),
            ),
            Self::Outline => (
                gpui::transparent_black(),
                theme.colors.text.secondary,
                theme.colors.border.strong,
            ),
        }
    }
}

/// Non-interactive status badge or metadata pill.
#[derive(IntoElement)]
pub struct Badge {
    label: SharedString,
    variant: BadgeVariant,
    icon: Option<IconName>,
    dot: bool,
}

impl Badge {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            variant: BadgeVariant::Neutral,
            icon: None,
            dot: false,
        }
    }

    pub fn variant(mut self, variant: BadgeVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn accent(self) -> Self {
        self.variant(BadgeVariant::Accent)
    }

    pub fn info(self) -> Self {
        self.variant(BadgeVariant::Info)
    }

    pub fn success(self) -> Self {
        self.variant(BadgeVariant::Success)
    }

    pub fn warning(self) -> Self {
        self.variant(BadgeVariant::Warning)
    }

    pub fn danger(self) -> Self {
        self.variant(BadgeVariant::Danger)
    }

    pub fn outline(self) -> Self {
        self.variant(BadgeVariant::Outline)
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn dot(mut self, show_dot: bool) -> Self {
        self.dot = show_dot;
        self
    }
}

impl RenderOnce for Badge {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();
        let (bg, fg, border) = self.variant.colors(t);

        div()
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .px(t.spacing.sm)
            .rounded(t.radii.sm)
            .bg(bg)
            .border_1()
            .border_color(border)
            .text_size(t.typography.caption)
            .font_weight(gpui::FontWeight::MEDIUM)
            .text_color(fg)
            .when(self.dot, |this| {
                this.child(
                    div()
                        .flex_shrink_0()
                        .w(t.spacing.xs)
                        .h(t.spacing.xs)
                        .rounded(t.radii.full)
                        .bg(fg),
                )
            })
            .when_some(self.icon, |this, icon_name| {
                this.child(Icon::new(icon_name).size(IconSize::Sm).color(fg))
            })
            .child(self.label)
    }
}

/// Interactive selectable chip (filters, agent selector, quick options).
#[derive(IntoElement)]
pub struct Chip {
    id: ElementId,
    label: SharedString,
    icon: Option<IconName>,
    selected: bool,
    disabled: bool,
    on_click: Option<ClickHandler>,
}

impl Chip {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            icon: None,
            selected: false,
            disabled: false,
            on_click: None,
        }
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for Chip {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let is_focused = focus_handle.is_focused(window);
        let (bg, fg, border) = if self.selected {
            (
                t.colors.accent_muted,
                t.colors.accent_text,
                t.colors.border.focus.opacity(0.55),
            )
        } else {
            (
                t.colors.bg.elevated,
                t.colors.text.secondary,
                t.colors.border.subtle,
            )
        };
        let border = if is_focused {
            t.colors.border.focus
        } else {
            border
        };

        let on_click_mouse = self.on_click.clone();
        let on_click_key = self.on_click;
        let disabled = self.disabled;

        div()
            .id(self.id)
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .px(t.spacing.sm)
            .py(t.spacing.xs)
            .rounded(t.radii.md)
            .bg(bg)
            .border_1()
            .border_color(border)
            .text_size(t.typography.label)
            .font_weight(if self.selected {
                gpui::FontWeight::MEDIUM
            } else {
                gpui::FontWeight::NORMAL
            })
            .text_color(fg)
            .when(disabled, |el| el.opacity(0.5))
            .when(!disabled, |el| {
                el.cursor_pointer()
                    .track_focus(&focus_handle)
                    .tab_index(0)
                    .hover(|s| s.bg(t.colors.bg.hover).text_color(t.colors.text.primary))
                    .active(|s| s.bg(t.colors.bg.selected))
                    .when_some(on_click_mouse, |el, handler| {
                        el.on_click(move |ev, window, cx| handler(ev, window, cx))
                    })
                    .when_some(on_click_key, |el, handler| {
                        el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                            if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                                handler(&ClickEvent::default(), window, cx);
                                cx.stop_propagation();
                            }
                        })
                    })
            })
            .when_some(self.icon, |this, icon_name| {
                this.child(Icon::new(icon_name).size(IconSize::Sm).color(fg))
            })
            .child(self.label)
    }
}

/// Removable context chip used by the chat composer (auto-attached selection,
/// `@clip`, `@asset`, `@effect`, `@time`).
#[derive(IntoElement)]
pub struct ContextChip {
    id: ElementId,
    label: SharedString,
    icon: IconName,
    variant: BadgeVariant,
    on_remove: Option<VoidHandler>,
    on_click: Option<ClickHandler>,
}

impl ContextChip {
    pub fn new(
        id: impl Into<ElementId>,
        icon: impl Into<IconName>,
        label: impl Into<SharedString>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            icon: icon.into(),
            variant: BadgeVariant::Accent,
            on_remove: None,
            on_click: None,
        }
    }

    pub fn variant(mut self, variant: BadgeVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn on_remove(mut self, handler: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_remove = Some(Rc::new(handler));
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for ContextChip {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let (bg, fg, border) = self.variant.colors(&t);
        let remove_id: ElementId = (self.id.clone(), "remove").into();
        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let is_focused = focus_handle.is_focused(window);
        let remove_label = t!(
            "components.context_chip.remove_label",
            label = self.label.as_ref()
        )
        .into_owned();
        let on_click_mouse = self.on_click.clone();
        let on_click_key = self.on_click;
        let on_remove_key = self.on_remove.clone();
        let has_key_actions = on_remove_key.is_some() || on_click_key.is_some();

        div()
            .id(self.id)
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .pl(t.spacing.sm)
            .pr(t.spacing.xs)
            .rounded(t.radii.sm)
            .bg(bg)
            .border_1()
            .border_color(if is_focused {
                t.colors.border.focus
            } else {
                border
            })
            .text_size(t.typography.caption)
            .font_weight(gpui::FontWeight::MEDIUM)
            .text_color(fg)
            .track_focus(&focus_handle)
            .tab_index(0)
            .when_some(on_click_mouse, |el, handler| {
                el.cursor_pointer()
                    .on_click(move |ev, window, cx| handler(ev, window, cx))
            })
            .when(has_key_actions, |el| {
                el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                    match ev.keystroke.key.as_str() {
                        "backspace" | "delete" => {
                            if let Some(handler) = &on_remove_key {
                                handler(window, cx);
                                cx.stop_propagation();
                            }
                        }
                        "enter" | "space" => {
                            if let Some(handler) = &on_click_key {
                                handler(&ClickEvent::default(), window, cx);
                                cx.stop_propagation();
                            }
                        }
                        _ => {}
                    }
                })
            })
            .child(Icon::new(self.icon).size(IconSize::Sm).color(fg))
            .child(
                div()
                    .max_w(t.spacing.xxl * 5.0)
                    .truncate()
                    .child(self.label),
            )
            .when_some(self.on_remove, |el, handler| {
                el.child(
                    IconButton::new(remove_id, IconName::Close)
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .icon_size(IconSize::Sm)
                        .tab_stop(false)
                        .accessibility_label(SharedString::from(remove_label.clone()))
                        .tooltip(SharedString::from(remove_label))
                        .on_click(move |_, window, cx| {
                            handler(window, cx);
                            cx.stop_propagation();
                        }),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme::{VivaTheme, fallback_accent};

    #[test]
    fn badge_variants_resolve_distinct_colors_per_mode() {
        for theme in [
            VivaTheme::light(fallback_accent(), false),
            VivaTheme::dark(fallback_accent(), false),
        ] {
            let (neutral_bg, neutral_fg, _) = BadgeVariant::Neutral.colors(&theme);
            let (accent_bg, accent_fg, _) = BadgeVariant::Accent.colors(&theme);
            let (danger_bg, danger_fg, _) = BadgeVariant::Danger.colors(&theme);
            let (success_bg, success_fg, _) = BadgeVariant::Success.colors(&theme);
            assert_ne!(neutral_fg, danger_fg);
            assert_ne!(success_fg, danger_fg);
            assert_ne!(accent_bg, neutral_bg);
            assert_ne!(danger_bg, success_bg);
            assert_ne!(accent_fg, danger_fg);
        }
    }
}
