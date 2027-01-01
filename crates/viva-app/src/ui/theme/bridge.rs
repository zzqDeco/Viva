//! Bridge mapping Viva's semantic design tokens onto `gpui-component`'s `Theme`
//! so every `gpui-component` widget matches Viva's native neutral-gray aesthetic.

use super::{ThemeMode, VivaTheme};
use gpui::{App, Hsla, TitlebarOptions, Window, WindowBackgroundAppearance, point, px};
use gpui_component::theme::{Theme as ComponentTheme, ThemeMode as ComponentThemeMode};
use std::time::Duration;

fn to_component_mode(mode: ThemeMode) -> ComponentThemeMode {
    match mode {
        ThemeMode::Light => ComponentThemeMode::Light,
        ThemeMode::Dark => ComponentThemeMode::Dark,
    }
}

fn with_alpha(color: Hsla, alpha: f32) -> Hsla {
    Hsla {
        a: alpha.clamp(0.0, 1.0),
        ..color
    }
}

/// Synchronize `gpui-component`'s global `Theme` (and Base projection) with `viva`.
///
/// Switches mode first via `Theme::change`, then overrides shadcn defaults inside
/// `Theme::update` so `colors`, `tokens`, and `SemanticThemeTokens` stay aligned.
pub fn sync_gpui_component_theme(viva: &VivaTheme, window: Option<&mut Window>, cx: &mut App) {
    cx.set_reduce_motion(viva.motion.reduce_motion);
    let target_mode = to_component_mode(viva.mode);
    if ComponentTheme::global(cx).mode != target_mode {
        ComponentTheme::change(target_mode, window, cx);
    }

    let c = viva.colors;
    let r = viva.radii;
    let ty = viva.typography;
    let m = viva.motion;
    let overlay_bg = match viva.mode {
        ThemeMode::Light => Hsla {
            h: 0.0,
            s: 0.0,
            l: 0.0,
            a: 0.28,
        },
        ThemeMode::Dark => Hsla {
            h: 0.0,
            s: 0.0,
            l: 0.0,
            a: 0.56,
        },
    };
    let danger_hover = Hsla {
        l: (c.danger.l + if viva.mode.is_dark() { 0.06 } else { -0.06 }).clamp(0.0, 1.0),
        ..c.danger
    };
    let warning_hover = Hsla {
        l: (c.warning.l + if viva.mode.is_dark() { 0.06 } else { -0.06 }).clamp(0.0, 1.0),
        ..c.warning
    };
    let success_hover = Hsla {
        l: (c.success.l + if viva.mode.is_dark() { 0.06 } else { -0.06 }).clamp(0.0, 1.0),
        ..c.success
    };
    let info_hover = Hsla {
        l: (c.info.l + if viva.mode.is_dark() { 0.06 } else { -0.06 }).clamp(0.0, 1.0),
        ..c.info
    };

    let on_danger = super::readable_on(c.danger);
    let on_warning = super::readable_on(c.warning);
    let on_success = super::readable_on(c.success);
    let on_info = super::readable_on(c.info);

    ComponentTheme::update(cx, |theme| {
        theme.font_family = ".SystemUIFont".into();
        theme.font_size = ty.body;
        theme.mono_font_family = "Menlo".into();
        theme.mono_font_size = ty.label;
        theme.radius = r.md;
        theme.radius_lg = r.lg;
        theme.focus_ring = true;

        theme.motion.duration_instant = Duration::ZERO;
        theme.motion.duration_fast = m.fast;
        theme.motion.duration_normal = m.normal;
        theme.motion.duration_slow = if m.reduce_motion {
            Duration::ZERO
        } else {
            m.normal
        };

        let tc = &mut theme.colors;
        tc.background = c.bg.window;
        tc.foreground = c.text.primary;
        tc.border = c.border.subtle;
        tc.input = c.border.strong;
        tc.ring = c.border.focus;
        tc.caret = c.accent;
        tc.selection = c.accent_muted;
        tc.overlay = overlay_bg;
        tc.window_border = c.border.strong;

        tc.primary = c.accent_fill;
        tc.primary_hover = c.accent_fill_hover;
        tc.primary_active = c.accent_fill_hover;
        tc.primary_foreground = c.text.on_fill;

        tc.secondary = c.bg.elevated;
        tc.secondary_hover = c.bg.hover;
        tc.secondary_active = c.bg.selected;
        tc.secondary_foreground = c.text.primary;

        tc.accent = c.bg.hover;
        tc.accent_foreground = c.text.primary;

        tc.muted = c.bg.canvas;
        tc.muted_foreground = c.text.secondary;

        tc.accordion = c.bg.panel;
        tc.group_box = c.bg.panel;
        tc.group_box_foreground = c.text.primary;
        tc.description_list_label = c.bg.sidebar;
        tc.description_list_label_foreground = c.text.secondary;

        tc.popover = c.bg.elevated;
        tc.popover_foreground = c.text.primary;

        tc.button = c.bg.elevated;
        tc.button_hover = c.bg.hover;
        tc.button_active = c.bg.selected;
        tc.button_foreground = c.text.primary;

        tc.button_primary = c.accent_fill;
        tc.button_primary_hover = c.accent_fill_hover;
        tc.button_primary_active = c.accent_fill_hover;
        tc.button_primary_foreground = c.text.on_fill;

        tc.button_secondary = c.bg.elevated;
        tc.button_secondary_hover = c.bg.hover;
        tc.button_secondary_active = c.bg.selected;
        tc.button_secondary_foreground = c.text.primary;

        tc.button_danger = c.danger_fill;
        tc.button_danger_hover = c.danger_fill_hover;
        tc.button_danger_active = c.danger_fill_hover;
        tc.button_danger_foreground = c.text.on_fill;

        tc.button_warning = c.warning;
        tc.button_warning_hover = warning_hover;
        tc.button_warning_active = c.warning_muted;
        tc.button_warning_foreground = on_warning;

        tc.button_success = c.success;
        tc.button_success_hover = success_hover;
        tc.button_success_active = c.success_muted;
        tc.button_success_foreground = on_success;

        tc.button_info = c.info;
        tc.button_info_hover = info_hover;
        tc.button_info_active = c.info_muted;
        tc.button_info_foreground = on_info;

        tc.danger = c.danger;
        tc.danger_hover = danger_hover;
        tc.danger_active = c.danger_muted;
        tc.danger_foreground = on_danger;

        tc.warning = c.warning;
        tc.warning_hover = warning_hover;
        tc.warning_active = c.warning_muted;
        tc.warning_foreground = on_warning;

        tc.success = c.success;
        tc.success_hover = success_hover;
        tc.success_active = c.success_muted;
        tc.success_foreground = on_success;

        tc.info = c.info;
        tc.info_hover = info_hover;
        tc.info_active = c.info_muted;
        tc.info_foreground = on_info;

        tc.link = c.accent_text;
        tc.link_hover = c.border.focus;
        tc.link_active = c.border.focus;

        tc.list = c.bg.panel;
        tc.list_head = c.bg.sidebar;
        tc.list_even = c.bg.window;
        tc.list_hover = c.bg.hover;
        tc.list_active = c.bg.selected;
        tc.list_active_border = c.border.focus;
        tc.list_highlight_foreground = c.accent_text;

        tc.sidebar = c.bg.sidebar;
        tc.sidebar_foreground = c.text.primary;
        tc.sidebar_border = c.border.subtle;
        tc.sidebar_accent = c.bg.selected;
        tc.sidebar_accent_foreground = c.text.primary;
        tc.sidebar_primary = c.accent_fill;
        tc.sidebar_primary_foreground = c.text.on_fill;

        tc.title_bar = c.bg.window;
        tc.title_bar_border = c.border.subtle;
        tc.status_bar = c.bg.window;
        tc.status_bar_border = c.border.subtle;

        tc.tab_bar = c.bg.sidebar;
        tc.tab_bar_segmented = c.bg.canvas;
        tc.tab = c.bg.sidebar;
        tc.tab_foreground = c.text.secondary;
        tc.tab_active = c.bg.elevated;
        tc.tab_active_foreground = c.text.primary;

        tc.table = c.bg.panel;
        tc.table_head = c.bg.sidebar;
        tc.table_head_foreground = c.text.secondary;
        tc.table_foot = c.bg.sidebar;
        tc.table_foot_foreground = c.text.secondary;
        tc.table_even = c.bg.window;
        tc.table_hover = c.bg.hover;
        tc.table_active = c.bg.selected;
        tc.table_active_border = c.border.focus;
        tc.table_row_border = c.border.subtle;

        tc.progress_bar = c.border.focus;
        tc.slider_bar = c.border.focus;
        tc.slider_thumb = c.text.on_accent;
        tc.switch = c.border.strong;
        tc.switch_thumb = c.bg.elevated;
        tc.skeleton = c.bg.hover;

        tc.drag_border = c.border.focus;
        tc.drop_target = c.accent_muted;

        tc.scrollbar = c.bg.window;
        tc.scrollbar_thumb = c.border.strong;
        tc.scrollbar_thumb_hover = c.text.tertiary;

        tc.red = c.danger;
        tc.red_light = c.danger_muted;
        tc.green = c.success;
        tc.green_light = c.success_muted;
        tc.blue = c.info;
        tc.blue_light = c.info_muted;
        tc.yellow = c.warning;
        tc.yellow_light = c.warning_muted;
    });
}

/// Height of the unified macOS title bar / header strip (px).
pub const TITLEBAR_HEIGHT_PX: f32 = 36.0;
/// Unified single-row height for panel headers, center stage bars, and right tab bars (px).
pub const SUBHEADER_HEIGHT_PX: f32 = 36.0;
/// Left inset inside the unified title bar to clear macOS traffic light buttons (px).
pub const TITLEBAR_LEFT_INSET_PX: f32 = 80.0;

/// Transparent macOS title bar options placing traffic lights centered inside
/// the unified `TITLEBAR_HEIGHT_PX` header strip.
pub fn titlebar_options() -> TitlebarOptions {
    TitlebarOptions {
        title: None,
        appears_transparent: true,
        traffic_light_position: Some(point(px(14.0), px(11.0))),
    }
}

/// Push the active appearance override to macOS `NSApp.appearance` so native
/// window chrome, vibrancy, menus, and sheets match Light/Dark mode live.
/// Pass `None` to follow the system appearance.
pub fn sync_native_window_appearance(override_mode: Option<ThemeMode>) {
    viva_apple_sys::set_app_appearance(override_mode.map(ThemeMode::is_dark));
}

/// Preferred macOS window background material allowing sidebar vibrancy.
pub fn window_background_appearance() -> WindowBackgroundAppearance {
    WindowBackgroundAppearance::Blurred
}

/// Slightly translucent sidebar background for use over `WindowBackgroundAppearance::Blurred`.
/// For solid contrast checks (e.g. text-on-bg WCAG tests), use `colors.bg.sidebar`.
pub fn sidebar_vibrancy_bg(viva: &VivaTheme) -> Hsla {
    let alpha = match viva.mode {
        ThemeMode::Light => 0.80,
        ThemeMode::Dark => 0.78,
    };
    with_alpha(viva.colors.bg.sidebar, alpha)
}
