//! Viva theme system — semantic design tokens, appearance tracking, and `gpui-component` bridge.

pub mod tokens;

pub use tokens::{
    BgColors, BorderColors, ColorTokens, DiffColors, IconSizeTokens, MotionTokens, RadiiTokens,
    SpacingTokens, TextColors, ThemeMode, TrackColors, TypographyTokens, contrast_ratio,
    fallback_accent, neutral, readable_on, relative_luminance, rgba_hex,
};

use gpui::{App, Global, Hsla, Window, WindowAppearance};

/// Global active Viva theme state stored on `App`.
#[derive(Debug, Clone)]
pub struct VivaTheme {
    pub mode: ThemeMode,
    pub appearance_override: Option<ThemeMode>,
    pub accent: Hsla,
    pub colors: ColorTokens,
    pub typography: TypographyTokens,
    pub spacing: SpacingTokens,
    pub radii: RadiiTokens,
    pub motion: MotionTokens,
    pub icons: IconSizeTokens,
}

impl Global for VivaTheme {}

impl Default for VivaTheme {
    fn default() -> Self {
        Self::dark(fallback_accent(), false)
    }
}

impl VivaTheme {
    pub fn light(accent: Hsla, reduce_motion: bool) -> Self {
        Self {
            mode: ThemeMode::Light,
            appearance_override: None,
            accent,
            colors: ColorTokens::light(accent),
            typography: TypographyTokens::default(),
            spacing: SpacingTokens::default(),
            radii: RadiiTokens::default(),
            motion: MotionTokens::new(reduce_motion),
            icons: IconSizeTokens::default(),
        }
    }

    pub fn dark(accent: Hsla, reduce_motion: bool) -> Self {
        Self {
            mode: ThemeMode::Dark,
            appearance_override: None,
            accent,
            colors: ColorTokens::dark(accent),
            typography: TypographyTokens::default(),
            spacing: SpacingTokens::default(),
            radii: RadiiTokens::default(),
            motion: MotionTokens::new(reduce_motion),
            icons: IconSizeTokens::default(),
        }
    }

    pub fn for_mode(mode: ThemeMode, accent: Hsla, reduce_motion: bool) -> Self {
        match mode {
            ThemeMode::Light => Self::light(accent, reduce_motion),
            ThemeMode::Dark => Self::dark(accent, reduce_motion),
        }
    }

    /// Initialize global theme state during app startup (after `gpui_component::init(cx)`).
    pub fn init(cx: &mut App) {
        let mode = ThemeMode::from(cx.window_appearance());
        let theme = Self::for_mode(mode, fallback_accent(), false);
        cx.set_global(theme);
    }

    /// Set an explicit mode override (`None` resumes following system appearance).
    pub fn set_mode(mode: Option<ThemeMode>, window: Option<&Window>, cx: &mut App) {
        let system_mode = window
            .map(|w| ThemeMode::from(w.appearance()))
            .unwrap_or_else(|| ThemeMode::from(cx.window_appearance()));
        let resolved = mode.unwrap_or(system_mode);
        let (accent, reduce_motion) = cx
            .try_global::<Self>()
            .map(|t| (t.accent, t.motion.reduce_motion))
            .unwrap_or_else(|| (fallback_accent(), false));
        let mut next = Self::for_mode(resolved, accent, reduce_motion);
        next.appearance_override = mode;
        cx.set_global(next);
    }

    /// Update the Reduce Motion flag globally.
    pub fn set_reduce_motion(reduce_motion: bool, cx: &mut App) {
        let current = cx.try_global::<Self>().cloned().unwrap_or_default();
        let mut next = Self::for_mode(current.mode, current.accent, reduce_motion);
        next.appearance_override = current.appearance_override;
        cx.set_global(next);
    }

    /// Synchronize theme mode from the given window's system appearance (unless overridden).
    pub fn sync_from_window(window: &Window, cx: &mut App) {
        let current = cx.try_global::<Self>().cloned().unwrap_or_default();
        if current.appearance_override.is_some() {
            return;
        }
        let system_mode = ThemeMode::from(window.appearance());
        if system_mode != current.mode {
            let next = Self::for_mode(system_mode, current.accent, current.motion.reduce_motion);
            cx.set_global(next);
        }
    }
}

impl From<WindowAppearance> for ThemeMode {
    fn from(appearance: WindowAppearance) -> Self {
        match appearance {
            WindowAppearance::Light | WindowAppearance::VibrantLight => Self::Light,
            WindowAppearance::Dark | WindowAppearance::VibrantDark => Self::Dark,
        }
    }
}

/// Extension trait for reading the active Viva theme from `App` (and `Context<T>` via `Deref`).
pub trait ActiveVivaTheme {
    fn viva_theme(&self) -> &VivaTheme;
}

impl ActiveVivaTheme for App {
    #[inline]
    fn viva_theme(&self) -> &VivaTheme {
        self.global::<VivaTheme>()
    }
}

/// Convenience free-function accessor for the active Viva theme.
#[inline]
pub fn theme(cx: &App) -> &VivaTheme {
    cx.global::<VivaTheme>()
}
