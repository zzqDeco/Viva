//! Shared `Button` and `IconButton` primitives wrapping `gpui_component::button::Button`.

use crate::ui::components::ClickHandler;
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    App, ClickEvent, ElementId, FocusHandle, IntoElement, RenderOnce, SharedString, Styled, Window,
    prelude::FluentBuilder as _,
};
use gpui_component::button::{Button as GpuiButton, ButtonVariants};
use gpui_component::{Disableable, FocusableExt, Selectable, Sizable, Size};
use std::rc::Rc;

/// Visual emphasis variants for [`Button`] and [`IconButton`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ButtonVariant {
    Primary,
    #[default]
    Secondary,
    Ghost,
    Danger,
}

/// Control sizes for [`Button`] and [`IconButton`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ButtonSize {
    Sm,
    #[default]
    Md,
}

impl ButtonSize {
    fn gpui_size(self) -> Size {
        match self {
            Self::Sm => Size::Small,
            Self::Md => Size::Medium,
        }
    }

    fn icon_size(self) -> IconSize {
        match self {
            Self::Sm => IconSize::Sm,
            Self::Md => IconSize::Md,
        }
    }
}

/// Shared Viva button supporting `primary` / `secondary` / `ghost` / `danger` × `sm` / `md`.
///
/// Backed by `gpui_component::button::Button` for keyboard activation (`Enter` / `Space`),
/// focus ring, tooltip management, accessibility roles, and loading spinner.
#[derive(IntoElement)]
pub struct Button {
    id: ElementId,
    label: Option<SharedString>,
    icon: Option<IconName>,
    icon_size: Option<IconSize>,
    variant: ButtonVariant,
    size: ButtonSize,
    disabled: bool,
    loading: bool,
    selected: bool,
    tooltip: Option<SharedString>,
    accessibility_label: Option<SharedString>,
    focus_handle: Option<FocusHandle>,
    tab_index: isize,
    tab_stop: bool,
    on_click: Option<ClickHandler>,
}

impl Button {
    pub fn new(id: impl Into<ElementId>) -> Self {
        Self {
            id: id.into(),
            label: None,
            icon: None,
            icon_size: None,
            variant: ButtonVariant::Secondary,
            size: ButtonSize::Md,
            disabled: false,
            loading: false,
            selected: false,
            tooltip: None,
            accessibility_label: None,
            focus_handle: None,
            tab_index: 0,
            tab_stop: true,
            on_click: None,
        }
    }

    pub fn label(mut self, label: impl Into<SharedString>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn icon_size(mut self, size: IconSize) -> Self {
        self.icon_size = Some(size);
        self
    }

    pub fn variant(mut self, variant: ButtonVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn primary(self) -> Self {
        self.variant(ButtonVariant::Primary)
    }

    pub fn secondary(self) -> Self {
        self.variant(ButtonVariant::Secondary)
    }

    pub fn ghost(self) -> Self {
        self.variant(ButtonVariant::Ghost)
    }

    pub fn danger(self) -> Self {
        self.variant(ButtonVariant::Danger)
    }

    pub fn size(mut self, size: ButtonSize) -> Self {
        self.size = size;
        self
    }

    pub fn sm(self) -> Self {
        self.size(ButtonSize::Sm)
    }

    pub fn md(self) -> Self {
        self.size(ButtonSize::Md)
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn loading(mut self, loading: bool) -> Self {
        self.loading = loading;
        self
    }

    pub fn selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    pub fn tooltip(mut self, tooltip: impl Into<SharedString>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }

    pub fn accessibility_label(mut self, label: impl Into<SharedString>) -> Self {
        self.accessibility_label = Some(label.into());
        self
    }

    pub fn track_focus(mut self, handle: &FocusHandle) -> Self {
        self.focus_handle = Some(handle.clone());
        self
    }

    pub fn tab_index(mut self, tab_index: isize) -> Self {
        self.tab_index = tab_index;
        self
    }

    pub fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.tab_stop = tab_stop;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }

    /// Build the underlying `gpui_component::button::Button` styled with Viva tokens.
    pub fn into_gpui_button(self, cx: &App) -> GpuiButton {
        let theme = cx.viva_theme().clone();
        let icon_size = self.icon_size.unwrap_or_else(|| self.size.icon_size());
        let text_size = match self.size {
            ButtonSize::Sm => theme.typography.label,
            ButtonSize::Md => theme.typography.body,
        };
        let border_color = match self.variant {
            ButtonVariant::Secondary => theme.colors.border.strong,
            ButtonVariant::Ghost if self.selected => theme.colors.border.focus.opacity(0.45),
            _ => gpui::transparent_black(),
        };

        let mut btn = GpuiButton::new(self.id);
        btn = match self.variant {
            ButtonVariant::Primary => btn.primary(),
            ButtonVariant::Secondary => btn.secondary(),
            ButtonVariant::Ghost => btn.ghost(),
            ButtonVariant::Danger => btn.danger(),
        };
        btn = btn
            .with_size(self.size.gpui_size())
            .rounded(theme.radii.md)
            .text_size(text_size)
            .gap(theme.spacing.xs)
            .disabled(self.disabled)
            .loading(self.loading)
            .selected(self.selected)
            .focus_ring(true)
            .tab_index(self.tab_index)
            .tab_stop(self.tab_stop)
            .when(
                matches!(self.variant, ButtonVariant::Secondary)
                    || (matches!(self.variant, ButtonVariant::Ghost) && self.selected),
                |this| this.border_1().border_color(border_color),
            )
            .when(
                self.selected && matches!(self.variant, ButtonVariant::Primary),
                |this| {
                    this.bg(theme.colors.accent_fill_hover)
                        .text_color(theme.colors.text.on_fill)
                        .border_1()
                        .border_color(theme.colors.border.strong)
                },
            )
            .when(
                self.selected && matches!(self.variant, ButtonVariant::Danger),
                |this| {
                    this.bg(theme.colors.danger_fill_hover)
                        .text_color(theme.colors.text.on_fill)
                        .border_1()
                        .border_color(theme.colors.border.strong)
                },
            )
            .when(
                self.selected && matches!(self.variant, ButtonVariant::Ghost),
                |this| {
                    this.bg(theme.colors.accent_muted)
                        .text_color(theme.colors.accent_text)
                },
            )
            .when(
                self.selected && matches!(self.variant, ButtonVariant::Secondary),
                |this| {
                    this.bg(theme.colors.bg.selected)
                        .text_color(theme.colors.text.primary)
                },
            )
            .when_some(self.label, |this, label| this.label(label))
            .when_some(self.icon, |this, icon_name| {
                this.icon(Icon::new(icon_name).size(icon_size).into_gpui_icon(&theme))
            })
            .when_some(self.tooltip, |this, tip| this.tooltip(tip))
            .when_some(self.accessibility_label, |this, label| {
                this.accessibility_label(label)
            })
            .when_some(self.focus_handle, |this, handle| this.track_focus(&handle))
            .when_some(self.on_click, |this, handler| {
                this.on_click(move |ev, window, cx| handler(ev, window, cx))
            });

        if self.selected {
            btn = btn.toggled(true);
        }

        btn
    }
}

impl RenderOnce for Button {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.into_gpui_button(cx)
    }
}

/// Square icon-only button with required accessible tooltip, optional selected state,
/// and keyboard focus ring.
#[derive(IntoElement)]
pub struct IconButton {
    id: ElementId,
    icon: IconName,
    icon_size: IconSize,
    variant: ButtonVariant,
    size: ButtonSize,
    tooltip: Option<SharedString>,
    accessibility_label: Option<SharedString>,
    selected: bool,
    disabled: bool,
    loading: bool,
    focus_handle: Option<FocusHandle>,
    tab_index: isize,
    tab_stop: bool,
    on_click: Option<ClickHandler>,
}

impl IconButton {
    pub fn new(id: impl Into<ElementId>, icon: impl Into<IconName>) -> Self {
        Self {
            id: id.into(),
            icon: icon.into(),
            icon_size: IconSize::Md,
            variant: ButtonVariant::Ghost,
            size: ButtonSize::Md,
            tooltip: None,
            accessibility_label: None,
            selected: false,
            disabled: false,
            loading: false,
            focus_handle: None,
            tab_index: 0,
            tab_stop: true,
            on_click: None,
        }
    }

    pub fn icon_size(mut self, size: IconSize) -> Self {
        self.icon_size = size;
        self
    }

    pub fn variant(mut self, variant: ButtonVariant) -> Self {
        self.variant = variant;
        self
    }

    pub fn size(mut self, size: ButtonSize) -> Self {
        self.size = size;
        self
    }

    pub fn sm(mut self) -> Self {
        self.size = ButtonSize::Sm;
        self.icon_size = IconSize::Sm;
        self
    }

    pub fn md(mut self) -> Self {
        self.size = ButtonSize::Md;
        self.icon_size = IconSize::Md;
        self
    }

    /// Large 20px icon button for the left icon rail.
    pub fn rail(mut self) -> Self {
        self.size = ButtonSize::Md;
        self.icon_size = IconSize::Lg;
        self
    }

    pub fn tooltip(mut self, tooltip: impl Into<SharedString>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }

    pub fn accessibility_label(mut self, label: impl Into<SharedString>) -> Self {
        self.accessibility_label = Some(label.into());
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

    pub fn loading(mut self, loading: bool) -> Self {
        self.loading = loading;
        self
    }

    pub fn track_focus(mut self, handle: &FocusHandle) -> Self {
        self.focus_handle = Some(handle.clone());
        self
    }

    pub fn tab_index(mut self, tab_index: isize) -> Self {
        self.tab_index = tab_index;
        self
    }

    pub fn tab_stop(mut self, tab_stop: bool) -> Self {
        self.tab_stop = tab_stop;
        self
    }

    pub fn on_click(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_click = Some(Rc::new(handler));
        self
    }

    /// Resolve the effective accessible name, falling back to `tooltip` when
    /// `accessibility_label` was not explicitly provided.
    pub fn resolved_accessibility_label(&self) -> Option<SharedString> {
        self.accessibility_label
            .clone()
            .or_else(|| self.tooltip.clone())
    }
}

impl RenderOnce for IconButton {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let ax_label = self.resolved_accessibility_label();
        let mut btn = Button::new(self.id)
            .icon(self.icon)
            .icon_size(self.icon_size)
            .variant(self.variant)
            .size(self.size)
            .selected(self.selected)
            .disabled(self.disabled)
            .loading(self.loading)
            .tab_index(self.tab_index)
            .tab_stop(self.tab_stop);

        if let Some(tip) = self.tooltip {
            btn = btn.tooltip(tip);
        }
        if let Some(label) = ax_label {
            btn = btn.accessibility_label(label);
        }
        if let Some(handle) = self.focus_handle {
            btn = btn.track_focus(&handle);
        }
        if let Some(handler) = self.on_click {
            btn = btn.on_click(move |ev, window, cx| handler(ev, window, cx));
        }

        btn.render(_window, cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme::{VivaTheme, contrast_ratio, fallback_accent};

    #[test]
    fn icon_button_falls_back_accessibility_label_to_tooltip() {
        let with_tip_only = IconButton::new("ib-1", IconName::Play).tooltip("Play timeline");
        assert_eq!(
            with_tip_only.resolved_accessibility_label(),
            Some(SharedString::from("Play timeline"))
        );

        let with_explicit = IconButton::new("ib-2", IconName::Play)
            .tooltip("Play")
            .accessibility_label("Play active sequence");
        assert_eq!(
            with_explicit.resolved_accessibility_label(),
            Some(SharedString::from("Play active sequence"))
        );

        let with_none = IconButton::new("ib-3", IconName::Play);
        assert_eq!(with_none.resolved_accessibility_label(), None);
    }

    #[test]
    fn filled_button_white_label_meets_wcag_aa_in_both_modes() {
        for theme in [
            VivaTheme::light(fallback_accent(), false),
            VivaTheme::dark(fallback_accent(), false),
        ] {
            let fg = theme.colors.text.on_fill;
            for (name, bg) in [
                ("accent_fill", theme.colors.accent_fill),
                ("accent_fill_hover", theme.colors.accent_fill_hover),
                ("danger_fill", theme.colors.danger_fill),
                ("danger_fill_hover", theme.colors.danger_fill_hover),
            ] {
                let ratio = contrast_ratio(fg, bg);
                assert!(
                    ratio >= 4.5,
                    "{name} contrast {ratio:.2} < 4.5 with on_fill in {:?}",
                    theme.mode
                );
            }
        }
    }
}
