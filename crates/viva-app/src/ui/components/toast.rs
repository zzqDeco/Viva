//! Toast / notification helpers wrapping `gpui_component::notification::Notification`.

use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{App, ClickEvent, SharedString, Window};
use gpui_component::WindowExt;
use gpui_component::button::{Button as GpuiButton, ButtonVariants};
use gpui_component::notification::{Notification, NotificationType};
use rust_i18n::t;
use std::time::Duration;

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

    fn icon_name(self) -> IconName {
        match self {
            Self::Info => IconName::Info,
            Self::Success => IconName::CircleCheck,
            Self::Warning => IconName::TriangleAlert,
            Self::Error => IconName::CircleX,
        }
    }

    fn default_title(self) -> SharedString {
        let key = match self {
            Self::Info => "components.toast.info_title",
            Self::Success => "components.toast.success_title",
            Self::Warning => "components.toast.warning_title",
            Self::Error => "components.toast.error_title",
        };
        SharedString::from(t!(key).into_owned())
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
    let color = match kind {
        ToastKind::Info => theme.colors.info,
        ToastKind::Success => theme.colors.success,
        ToastKind::Warning => theme.colors.warning,
        ToastKind::Error => theme.colors.danger,
    };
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
    let label: SharedString = action_label.into();
    let handler = std::rc::Rc::new(on_action);
    let note = build_toast(kind, None, message, cx).action(move |_, _, _| {
        let handler = handler.clone();
        GpuiButton::new("toast-action")
            .ghost()
            .label(label.clone())
            .on_click(move |ev, window, cx| handler(ev, window, cx))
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
