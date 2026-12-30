//! Design tokens for `viva-app` — neutral gray light/dark palettes, typography,
//! spacing, radii, motion, and icon sizes.

use gpui::{Hsla, Pixels, Rgba, px};
use std::time::Duration;

/// Active appearance mode for Viva's theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    Light,
    #[default]
    Dark,
}

impl ThemeMode {
    pub fn is_dark(self) -> bool {
        matches!(self, Self::Dark)
    }

    pub fn toggle(self) -> Self {
        match self {
            Self::Light => Self::Dark,
            Self::Dark => Self::Light,
        }
    }
}

/// Semantic surface/background colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BgColors {
    pub window: Hsla,
    pub sidebar: Hsla,
    pub canvas: Hsla,
    pub panel: Hsla,
    pub elevated: Hsla,
    pub hover: Hsla,
    pub selected: Hsla,
}

/// Semantic border colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorderColors {
    pub subtle: Hsla,
    pub strong: Hsla,
    pub focus: Hsla,
}

/// Semantic text colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextColors {
    pub primary: Hsla,
    pub secondary: Hsla,
    pub tertiary: Hsla,
    pub on_accent: Hsla,
}

/// Timeline track category colors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackColors {
    pub video: Hsla,
    pub audio: Hsla,
    pub text: Hsla,
}

/// Agent-edit diff highlight colors (foreground/border + subtle background).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffColors {
    pub added: Hsla,
    pub removed: Hsla,
    pub changed: Hsla,
    pub added_muted: Hsla,
    pub removed_muted: Hsla,
    pub changed_muted: Hsla,
}

/// Complete semantic color palette for one theme mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorTokens {
    pub bg: BgColors,
    pub border: BorderColors,
    pub text: TextColors,
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_muted: Hsla,
    pub danger: Hsla,
    pub danger_muted: Hsla,
    pub warning: Hsla,
    pub warning_muted: Hsla,
    pub success: Hsla,
    pub success_muted: Hsla,
    pub info: Hsla,
    pub info_muted: Hsla,
    pub track: TrackColors,
    pub diff: DiffColors,
}

/// Typography scale (pixels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypographyTokens {
    pub caption: Pixels,
    pub label: Pixels,
    pub body: Pixels,
    pub title: Pixels,
    pub headline: Pixels,
}

impl Default for TypographyTokens {
    fn default() -> Self {
        Self {
            caption: px(11.0),
            label: px(12.0),
            body: px(13.0),
            title: px(15.0),
            headline: px(20.0),
        }
    }
}

/// Spacing scale (pixels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpacingTokens {
    pub xs: Pixels,
    pub sm: Pixels,
    pub md: Pixels,
    pub lg: Pixels,
    pub xl: Pixels,
    pub xxl: Pixels,
}

impl Default for SpacingTokens {
    fn default() -> Self {
        Self {
            xs: px(4.0),
            sm: px(8.0),
            md: px(12.0),
            lg: px(16.0),
            xl: px(24.0),
            xxl: px(32.0),
        }
    }
}

/// Corner radius scale (pixels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiiTokens {
    pub sm: Pixels,
    pub md: Pixels,
    pub lg: Pixels,
    pub full: Pixels,
}

impl Default for RadiiTokens {
    fn default() -> Self {
        Self {
            sm: px(4.0),
            md: px(6.0),
            lg: px(10.0),
            full: px(9999.0),
        }
    }
}

/// Motion timing tokens. Honors macOS Reduce Motion preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionTokens {
    pub fast: Duration,
    pub normal: Duration,
    pub reduce_motion: bool,
}

impl MotionTokens {
    pub const FAST_BASE: Duration = Duration::from_millis(120);
    pub const NORMAL_BASE: Duration = Duration::from_millis(240);

    pub fn new(reduce_motion: bool) -> Self {
        if reduce_motion {
            Self {
                fast: Duration::ZERO,
                normal: Duration::ZERO,
                reduce_motion: true,
            }
        } else {
            Self {
                fast: Self::FAST_BASE,
                normal: Self::NORMAL_BASE,
                reduce_motion: false,
            }
        }
    }

    pub fn fast_ms(&self) -> u64 {
        self.fast.as_millis() as u64
    }

    pub fn normal_ms(&self) -> u64 {
        self.normal.as_millis() as u64
    }
}

impl Default for MotionTokens {
    fn default() -> Self {
        Self::new(false)
    }
}

/// Allowed Lucide icon sizes (pixels): 14, 16, 20 only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IconSizeTokens {
    pub sm: Pixels,
    pub md: Pixels,
    pub lg: Pixels,
}

impl Default for IconSizeTokens {
    fn default() -> Self {
        Self {
            sm: px(14.0),
            md: px(16.0),
            lg: px(20.0),
        }
    }
}

/// Default fallback accent color (neutral macOS-style blue) when system accent is unavailable.
pub fn fallback_accent() -> Hsla {
    rgba_hex(0x0A66D6, 1.0)
}

/// Convert 24-bit sRGB hex + alpha into `Hsla`.
pub fn rgba_hex(hex: u32, alpha: f32) -> Hsla {
    let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
    let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
    let b = (hex & 0xFF) as f32 / 255.0;
    Hsla::from(Rgba { r, g, b, a: alpha })
}

/// Pure neutral gray (`s = 0.0`, zero blue/warm tint).
pub fn neutral(lightness: f32, alpha: f32) -> Hsla {
    Hsla {
        h: 0.0,
        s: 0.0,
        l: lightness.clamp(0.0, 1.0),
        a: alpha.clamp(0.0, 1.0),
    }
}

/// Compute sRGB relative luminance per WCAG 2.1.
pub fn relative_luminance(color: Hsla) -> f32 {
    let rgba: Rgba = color.into();
    let linear = |c: f32| -> f32 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(rgba.r) + 0.7152 * linear(rgba.g) + 0.0722 * linear(rgba.b)
}

/// Compute WCAG 2.1 contrast ratio between two opaque colors (always >= 1.0).
pub fn contrast_ratio(a: Hsla, b: Hsla) -> f32 {
    let l1 = relative_luminance(a);
    let l2 = relative_luminance(b);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

/// Pick white or near-black foreground text for maximum contrast on `bg`.
pub fn readable_on(bg: Hsla) -> Hsla {
    let white = neutral(1.0, 1.0);
    let dark = neutral(0.08, 1.0);
    if contrast_ratio(white, bg) >= contrast_ratio(dark, bg) {
        white
    } else {
        dark
    }
}

fn shift_lightness(color: Hsla, delta: f32) -> Hsla {
    Hsla {
        l: (color.l + delta).clamp(0.0, 1.0),
        ..color
    }
}

fn with_alpha(color: Hsla, alpha: f32) -> Hsla {
    Hsla {
        a: alpha.clamp(0.0, 1.0),
        ..color
    }
}

impl ColorTokens {
    /// Light mode neutral-gray semantic palette.
    pub fn light(accent: Hsla) -> Self {
        let accent_opaque = with_alpha(accent, 1.0);
        let accent_hover = shift_lightness(accent_opaque, -0.07);
        let accent_muted = with_alpha(accent_opaque, 0.14);
        let danger = rgba_hex(0xC62828, 1.0);
        let warning = rgba_hex(0x9A5B00, 1.0);
        let success = rgba_hex(0x1B7F37, 1.0);
        let info = rgba_hex(0x0B5CAD, 1.0);

        Self {
            bg: BgColors {
                window: rgba_hex(0xF5F5F5, 1.0),
                sidebar: rgba_hex(0xECECEC, 1.0),
                canvas: rgba_hex(0xE5E5E5, 1.0),
                panel: rgba_hex(0xFFFFFF, 1.0),
                elevated: rgba_hex(0xFFFFFF, 1.0),
                hover: rgba_hex(0xEAEAEA, 1.0),
                selected: rgba_hex(0xDEDEDE, 1.0),
            },
            border: BorderColors {
                subtle: rgba_hex(0xD9D9D9, 1.0),
                strong: rgba_hex(0xBDBDBD, 1.0),
                focus: accent_opaque,
            },
            text: TextColors {
                primary: rgba_hex(0x1A1A1A, 1.0),
                secondary: rgba_hex(0x525252, 1.0),
                tertiary: rgba_hex(0x636363, 1.0),
                on_accent: readable_on(accent_opaque),
            },
            accent: accent_opaque,
            accent_hover,
            accent_muted,
            danger,
            danger_muted: with_alpha(danger, 0.12),
            warning,
            warning_muted: with_alpha(warning, 0.12),
            success,
            success_muted: with_alpha(success, 0.12),
            info,
            info_muted: with_alpha(info, 0.12),
            track: TrackColors {
                video: rgba_hex(0x3B6EA5, 1.0),
                audio: rgba_hex(0x2E7D5B, 1.0),
                text: rgba_hex(0x8C5A2B, 1.0),
            },
            diff: DiffColors {
                added: success,
                removed: danger,
                changed: warning,
                added_muted: with_alpha(success, 0.16),
                removed_muted: with_alpha(danger, 0.16),
                changed_muted: with_alpha(warning, 0.18),
            },
        }
    }

    /// Dark mode neutral-gray semantic palette.
    pub fn dark(accent: Hsla) -> Self {
        let accent_opaque = with_alpha(accent, 1.0);
        let accent_hover = shift_lightness(accent_opaque, 0.08);
        let accent_muted = with_alpha(accent_opaque, 0.22);
        let danger = rgba_hex(0xF87171, 1.0);
        let warning = rgba_hex(0xFBBF24, 1.0);
        let success = rgba_hex(0x4ADE80, 1.0);
        let info = rgba_hex(0x60A5FA, 1.0);

        Self {
            bg: BgColors {
                window: rgba_hex(0x171717, 1.0),
                sidebar: rgba_hex(0x1E1E1E, 1.0),
                canvas: rgba_hex(0x121212, 1.0),
                panel: rgba_hex(0x202020, 1.0),
                elevated: rgba_hex(0x2A2A2A, 1.0),
                hover: rgba_hex(0x2E2E2E, 1.0),
                selected: rgba_hex(0x363636, 1.0),
            },
            border: BorderColors {
                subtle: rgba_hex(0x333333, 1.0),
                strong: rgba_hex(0x4D4D4D, 1.0),
                focus: accent_opaque,
            },
            text: TextColors {
                primary: rgba_hex(0xF0F0F0, 1.0),
                secondary: rgba_hex(0xB8B8B8, 1.0),
                tertiary: rgba_hex(0xA3A3A3, 1.0),
                on_accent: readable_on(accent_opaque),
            },
            accent: accent_opaque,
            accent_hover,
            accent_muted,
            danger,
            danger_muted: with_alpha(danger, 0.20),
            warning,
            warning_muted: with_alpha(warning, 0.20),
            success,
            success_muted: with_alpha(success, 0.20),
            info,
            info_muted: with_alpha(info, 0.20),
            track: TrackColors {
                video: rgba_hex(0x5B92CC, 1.0),
                audio: rgba_hex(0x4BA880, 1.0),
                text: rgba_hex(0xC98D52, 1.0),
            },
            diff: DiffColors {
                added: success,
                removed: danger,
                changed: warning,
                added_muted: with_alpha(success, 0.20),
                removed_muted: with_alpha(danger, 0.20),
                changed_muted: with_alpha(warning, 0.22),
            },
        }
    }
}
