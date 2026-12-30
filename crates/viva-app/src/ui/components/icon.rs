//! Lucide icon wrapper enforcing Viva's strict 14 / 16 / 20 px size tokens.

use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use gpui::{App, Hsla, IntoElement, Pixels, RenderOnce, Styled, Window};
use gpui_component::{Icon as GpuiIcon, Sizable, Size};

pub use gpui_kit_assets::{IconName, IconNamed};

/// Allowed icon sizes in Viva (Lucide only, strictly 14 / 16 / 20 px).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IconSize {
    /// 14px — inline labels, badges, compact toolbar buttons.
    Sm,
    /// 16px — standard buttons, list rows, panel actions.
    #[default]
    Md,
    /// 20px — icon rail items, empty-state and modal icons.
    Lg,
}

impl IconSize {
    /// Resolve this semantic size to its theme pixel token.
    pub fn pixels(self, theme: &VivaTheme) -> Pixels {
        match self {
            Self::Sm => theme.icons.sm,
            Self::Md => theme.icons.md,
            Self::Lg => theme.icons.lg,
        }
    }
}

/// Shared Lucide icon component backed by `gpui-component`.
#[derive(IntoElement)]
pub struct Icon {
    name: IconName,
    size: IconSize,
    color: Option<Hsla>,
    rotation_rad: Option<f32>,
}

impl Icon {
    pub fn new(name: impl Into<IconName>) -> Self {
        Self {
            name: name.into(),
            size: IconSize::Md,
            color: None,
            rotation_rad: None,
        }
    }

    pub fn size(mut self, size: IconSize) -> Self {
        self.size = size;
        self
    }

    pub fn sm(self) -> Self {
        self.size(IconSize::Sm)
    }

    pub fn md(self) -> Self {
        self.size(IconSize::Md)
    }

    pub fn lg(self) -> Self {
        self.size(IconSize::Lg)
    }

    pub fn color(mut self, color: Hsla) -> Self {
        self.color = Some(color);
        self
    }

    /// Rotate the icon by `radians` (e.g. disclosure chevron rotation).
    pub fn rotate(mut self, radians: f32) -> Self {
        self.rotation_rad = Some(radians);
        self
    }

    /// Convert to a `gpui_component::Icon` sized by `theme` for wrapping into
    /// `gpui-component` controls such as `Button::icon`.
    pub fn into_gpui_icon(self, theme: &VivaTheme) -> GpuiIcon {
        let mut icon = GpuiIcon::new(self.name).with_size(Size::Size(self.size.pixels(theme)));
        if let Some(color) = self.color {
            icon = icon.text_color(color);
        }
        if let Some(rad) = self.rotation_rad {
            icon = icon.rotate(gpui::radians(rad));
        }
        icon
    }
}

impl RenderOnce for Icon {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let theme = cx.viva_theme();
        self.into_gpui_icon(theme)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme::fallback_accent;

    #[test]
    fn icon_sizes_match_strict_14_16_20_scale() {
        let theme = VivaTheme::dark(fallback_accent(), false);
        assert_eq!(f32::from(IconSize::Sm.pixels(&theme)), 14.0);
        assert_eq!(f32::from(IconSize::Md.pixels(&theme)), 16.0);
        assert_eq!(f32::from(IconSize::Lg.pixels(&theme)), 20.0);
    }
}
