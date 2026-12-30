//! Keyboard shortcut hint component (`Kbd`) styled with Viva tokens.

use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    Action, App, IntoElement, Keystroke, ParentElement, RenderOnce, SharedString, Styled, Window,
    div,
};
use gpui_component::kbd::Kbd as GpuiKbd;

/// Compact shortcut cap displaying a keystroke label (`⌘K`, `⇧⌘Z`, `Space`) or an action's
/// bound shortcut via `gpui_component::kbd::Kbd`.
#[derive(IntoElement)]
pub struct Kbd {
    content: KbdContent,
}

enum KbdContent {
    Label(SharedString),
    Keystroke(Keystroke),
    Inner(Box<GpuiKbd>),
}

impl Kbd {
    /// Create a shortcut badge displaying a literal label such as `⌘K` or `Esc`.
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            content: KbdContent::Label(label.into()),
        }
    }

    /// Create a shortcut badge from a GPUI [`Keystroke`].
    pub fn keystroke(stroke: Keystroke) -> Self {
        Self {
            content: KbdContent::Keystroke(stroke),
        }
    }

    /// Look up the highest-precedence keybinding registered for `action`.
    pub fn for_action(action: &dyn Action, context: Option<&str>, window: &Window) -> Option<Self> {
        GpuiKbd::binding_for_action(action, context, window).map(|inner| Self {
            content: KbdContent::Inner(Box::new(inner)),
        })
    }
}

impl RenderOnce for Kbd {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();
        let inner = match self.content {
            KbdContent::Label(label) => GpuiKbd::label(label),
            KbdContent::Keystroke(stroke) => GpuiKbd::new(stroke),
            KbdContent::Inner(k) => *k,
        }
        .appearance(false);

        div()
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_center()
            .px(t.spacing.xs)
            .rounded(t.radii.sm)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(t.colors.border.strong)
            .text_size(t.typography.caption)
            .font_weight(gpui::FontWeight::MEDIUM)
            .text_color(t.colors.text.secondary)
            .child(inner)
    }
}
