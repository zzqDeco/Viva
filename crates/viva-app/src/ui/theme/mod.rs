//! Viva theme system — semantic design tokens, appearance tracking, and `gpui-component` bridge.

pub mod bridge;
pub mod tokens;

pub use bridge::{
    TITLEBAR_HEIGHT_PX, TITLEBAR_LEFT_INSET_PX, sidebar_vibrancy_bg, sync_gpui_component_theme,
    sync_native_window_appearance, titlebar_options, window_background_appearance,
};
pub use tokens::{
    BgColors, BorderColors, ColorTokens, DiffColors, IconSizeTokens, MotionTokens, RadiiTokens,
    SpacingTokens, TextColors, ThemeMode, TrackColors, TypographyTokens, contrast_ratio,
    ensure_contrast, fallback_accent, neutral, readable_on, relative_luminance, rgba_hex,
};

use gpui::{App, Global, Hsla, Rgba, Subscription, Window, WindowAppearance};

/// Read the active macOS system accent color via `viva-apple-sys`, falling back
/// to Viva's neutral blue if unavailable.
pub fn system_accent_or_fallback() -> Hsla {
    match viva_apple_sys::system_accent_color_rgba() {
        Some([r, g, b, a]) => Hsla::from(Rgba { r, g, b, a }),
        None => fallback_accent(),
    }
}

/// Read the active macOS Reduce Motion accessibility preference.
pub fn system_reduce_motion() -> bool {
    viva_apple_sys::reduce_motion_enabled()
}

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
    /// Reads system appearance, macOS accent color, and Reduce Motion flag, and syncs
    /// `gpui-component`'s theme so all widgets match Viva's tokens from the first frame.
    pub fn init(cx: &mut App) {
        let mode = ThemeMode::from(cx.window_appearance());
        let accent = system_accent_or_fallback();
        let reduce_motion = system_reduce_motion();
        let theme = Self::for_mode(mode, accent, reduce_motion);
        sync_gpui_component_theme(&theme, None, cx);
        cx.set_global(theme);
    }

    /// Set an explicit mode override (`None` resumes following system appearance).
    pub fn set_mode(mode: Option<ThemeMode>, window: Option<&mut Window>, cx: &mut App) {
        let system_mode = window
            .as_deref()
            .map(|w| ThemeMode::from(w.appearance()))
            .unwrap_or_else(|| ThemeMode::from(cx.window_appearance()));
        let resolved = mode.unwrap_or(system_mode);
        let (accent, reduce_motion) = cx
            .try_global::<Self>()
            .map(|t| (t.accent, t.motion.reduce_motion))
            .unwrap_or_else(|| (fallback_accent(), false));
        let mut next = Self::for_mode(resolved, accent, reduce_motion);
        next.appearance_override = mode;
        sync_native_window_appearance(mode);
        sync_gpui_component_theme(&next, window, cx);
        cx.set_global(next);
        cx.refresh_windows();
    }

    /// Update the Reduce Motion flag globally and sync `gpui-component`.
    pub fn set_reduce_motion(reduce_motion: bool, cx: &mut App) {
        let current = cx.try_global::<Self>().cloned().unwrap_or_default();
        let mut next = Self::for_mode(current.mode, current.accent, reduce_motion);
        next.appearance_override = current.appearance_override;
        sync_gpui_component_theme(&next, None, cx);
        cx.set_global(next);
        cx.refresh_windows();
    }

    /// Re-read macOS system accent color and Reduce Motion preference and update if changed.
    pub fn refresh_system_preferences(window: Option<&mut Window>, cx: &mut App) {
        let current = cx.try_global::<Self>().cloned().unwrap_or_default();
        let accent = system_accent_or_fallback();
        let reduce_motion = system_reduce_motion();
        if accent != current.accent || reduce_motion != current.motion.reduce_motion {
            let mut next = Self::for_mode(current.mode, accent, reduce_motion);
            next.appearance_override = current.appearance_override;
            sync_gpui_component_theme(&next, window, cx);
            cx.set_global(next);
            cx.refresh_windows();
        }
    }

    /// Synchronize theme mode (plus system accent and Reduce Motion) from `window`.
    pub fn sync_from_window(window: &mut Window, cx: &mut App) {
        let current = cx.try_global::<Self>().cloned().unwrap_or_default();
        let system_mode = ThemeMode::from(window.appearance());
        let resolved_mode = current.appearance_override.unwrap_or(system_mode);
        let accent = system_accent_or_fallback();
        let reduce_motion = system_reduce_motion();
        if resolved_mode != current.mode
            || accent != current.accent
            || reduce_motion != current.motion.reduce_motion
        {
            let mut next = Self::for_mode(resolved_mode, accent, reduce_motion);
            next.appearance_override = current.appearance_override;
            sync_gpui_component_theme(&next, Some(window), cx);
            cx.set_global(next);
            cx.refresh_windows();
        }
    }

    /// Attach a live system-appearance observer to `window`.
    pub fn observe_window_appearance(window: &Window, _cx: &App) -> Subscription {
        window.observe_window_appearance(|window, cx| {
            Self::sync_from_window(window, cx);
        })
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
