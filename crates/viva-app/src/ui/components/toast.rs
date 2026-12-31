//! Toast / notification helpers wrapping `gpui_component::notification::Notification`.

use crate::ui::components::button::Button;
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use gpui::{
    App, ClickEvent, Hsla, IntoElement, ParentElement, RenderOnce, SharedString, Styled, Window,
    div,
};
use gpui_component::WindowExt;
use gpui_component::notification::{Notification, NotificationType};
use rust_i18n::t;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static TOAST_ACTION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_toast_action_id() -> SharedString {
    let seq = TOAST_ACTION_SEQ.fetch_add(1, Ordering::Relaxed);
    SharedString::from(format!("toast-action-{seq}"))
}

/// Severity level for Viva toast notifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToastKind {
    #[default]
    Info,
    Success,
    Warning,
    Error,
}

impl ToastKind {
    fn notification_type(self) -> NotificationType {
        match self {
            Self::Info => NotificationType::Info,
            Self::Success => NotificationType::Success,
            Self::Warning => NotificationType::Warning,
            Self::Error => NotificationType::Error,
        }
    }

    pub fn icon_name(self) -> IconName {
        match self {
            Self::Info => IconName::Info,
            Self::Success => IconName::CircleCheck,
            Self::Warning => IconName::TriangleAlert,
            Self::Error => IconName::CircleX,
        }
    }

    pub fn accent_color(self, theme: &VivaTheme) -> Hsla {
        match self {
            Self::Info => theme.colors.info,
            Self::Success => theme.colors.success,
            Self::Warning => theme.colors.warning,
            Self::Error => theme.colors.danger,
        }
    }

    pub fn muted_bg(self, theme: &VivaTheme) -> Hsla {
        match self {
            Self::Info => theme.colors.info_muted,
            Self::Success => theme.colors.success_muted,
            Self::Warning => theme.colors.warning_muted,
            Self::Error => theme.colors.danger_muted,
        }
    }

    pub fn default_title(self) -> SharedString {
        let key = match self {
            Self::Info => "components.toast.info_title",
            Self::Success => "components.toast.success_title",
            Self::Warning => "components.toast.warning_title",
            Self::Error => "components.toast.error_title",
        };
        SharedString::from(t!(key).into_owned())
    }
}

/// Inline static toast preview card (used in the component gallery and inline status strips).
#[derive(IntoElement)]
pub struct ToastCard {
    kind: ToastKind,
    title: Option<SharedString>,
    message: SharedString,
}

impl ToastCard {
    pub fn new(kind: ToastKind, message: impl Into<SharedString>) -> Self {
        Self {
            kind,
            title: None,
            message: message.into(),
        }
    }

    pub fn title(mut self, title: impl Into<SharedString>) -> Self {
        self.title = Some(title.into());
        self
    }
}

impl RenderOnce for ToastCard {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();
        let accent = self.kind.accent_color(t);
        let title = self.title.unwrap_or_else(|| self.kind.default_title());

        div()
            .flex_1()
            .min_w_0()
            .flex()
            .items_start()
            .gap(t.spacing.sm)
            .p(t.spacing.sm)
            .rounded(t.radii.md)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(accent.opacity(0.45))
            .child(
                div()
                    .flex_shrink_0()
                    .p(t.spacing.xs)
                    .rounded(t.radii.sm)
                    .bg(self.kind.muted_bg(t))
                    .child(
                        Icon::new(self.kind.icon_name())
                            .size(IconSize::Sm)
                            .color(accent),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(t.spacing.xs / 2.0)
                    .child(
                        div()
                            .truncate()
                            .text_size(t.typography.label)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.colors.text.primary)
                            .child(title),
                    )
                    .child(
                        div()
                            .truncate()
                            .text_size(t.typography.caption)
                            .text_color(t.colors.text.secondary)
                            .child(self.message),
                    ),
            )
    }
}

/// Build a Viva-styled `gpui_component::notification::Notification`.
pub fn build_toast(
    kind: ToastKind,
    title: Option<SharedString>,
    message: impl Into<SharedString>,
    cx: &App,
) -> Notification {
    let theme = cx.viva_theme();
    let color = kind.accent_color(theme);
    let timeout = match kind {
        ToastKind::Error => Some(Duration::from_secs(7)),
        ToastKind::Warning => Some(Duration::from_secs(6)),
        ToastKind::Info | ToastKind::Success => Some(Duration::from_secs(4)),
    };

    Notification::new()
        .with_type(kind.notification_type())
        .title(title.unwrap_or_else(|| kind.default_title()))
        .message(message)
        .icon(
            Icon::new(kind.icon_name())
                .size(IconSize::Md)
                .color(color)
                .into_gpui_icon(theme),
        )
        .timeout(timeout)
}

/// Push a toast notification into the window's notification stack.
pub fn push_toast(
    kind: ToastKind,
    message: impl Into<SharedString>,
    window: &mut Window,
    cx: &mut App,
) {
    let note = build_toast(kind, None, message, cx);
    window.push_notification(note, cx);
}

/// Push a toast notification with an explicit title.
pub fn push_toast_titled(
    kind: ToastKind,
    title: impl Into<SharedString>,
    message: impl Into<SharedString>,
    window: &mut Window,
    cx: &mut App,
) {
    let note = build_toast(kind, Some(title.into()), message, cx);
    window.push_notification(note, cx);
}

/// Push a toast notification with a single action button (e.g. Undo / Retry).
pub fn push_toast_with_action(
    kind: ToastKind,
    message: impl Into<SharedString>,
    action_label: impl Into<SharedString>,
    on_action: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    window: &mut Window,
    cx: &mut App,
) {
    let action_id = next_toast_action_id();
    let label: SharedString = action_label.into();
    let handler = std::rc::Rc::new(on_action);
    let note = build_toast(kind, None, message, cx).action(move |_, _, cx| {
        let handler = handler.clone();
        Button::new(action_id.clone())
            .ghost()
            .sm()
            .label(label.clone())
            .on_click(move |ev, window, cx| handler(ev, window, cx))
            .into_gpui_button(cx)
    });
    window.push_notification(note, cx);
}

/// Convenience helper for informational toast.
pub fn toast_info(message: impl Into<SharedString>, window: &mut Window, cx: &mut App) {
    push_toast(ToastKind::Info, message, window, cx);
}

/// Convenience helper for success toast.
pub fn toast_success(message: impl Into<SharedString>, window: &mut Window, cx: &mut App) {
    push_toast(ToastKind::Success, message, window, cx);
}

/// Convenience helper for warning toast.
pub fn toast_warning(message: impl Into<SharedString>, window: &mut Window, cx: &mut App) {
    push_toast(ToastKind::Warning, message, window, cx);
}

/// Convenience helper for error toast.
pub fn toast_error(message: impl Into<SharedString>, window: &mut Window, cx: &mut App) {
    push_toast(ToastKind::Error, message, window, cx);
}

/// Dismiss all notifications registered under type `T`.
pub fn dismiss_toast<T: Sized + 'static>(window: &mut Window, cx: &mut App) {
    window.remove_notification::<T>(cx);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toast_action_ids_are_strictly_monotonic() {
        let a = next_toast_action_id();
        let b = next_toast_action_id();
        let c = next_toast_action_id();
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert!(a.starts_with("toast-action-"));
    }
}
