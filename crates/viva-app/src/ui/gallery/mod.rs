//! Viva component gallery (`cargo run -p viva-app -- gallery`).
//!
//! Displays all semantic design tokens (Light and Dark side by side), typography,
//! spacing, radii, Lucide icon sizes, motion timing, and `ui::components` primitives
//! with runtime toggles for Light/Dark, EN/中文, and Reduce Motion.

mod components_section;
pub mod snapshot_diff;
mod tokens_section;

use crate::ui::components::{Icon, IconName, IconSize};
use crate::ui::i18n::{current_locale, set_locale, AppLocale};
use crate::ui::theme::{ActiveVivaTheme, ThemeMode, VivaTheme};
use gpui::{
    div, prelude::*, size, App, Bounds, Context, FontWeight, IntoElement, ParentElement, Render,
    SharedString, Styled, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use rust_i18n::t;
use std::process::ExitCode;

/// Gallery window width multiplier against `spacing.xxl` (32 * 40 = 1280).
pub const GALLERY_WIDTH_UNITS: f32 = 40.0;
/// Gallery window height multiplier against `spacing.xxl` (32 * 26.875 = 860).
pub const GALLERY_HEIGHT_UNITS: f32 = 26.875;

/// Section filter shown in the gallery toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GallerySection {
    #[default]
    All,
    Colors,
    Typography,
    Layout,
    IconsMotion,
    Components,
}

/// Interactive gallery view state.
pub struct GalleryView {
    pub active_section: GallerySection,
    pub locale: AppLocale,
    pub demo: components_section::ComponentDemoState,
}

impl GalleryView {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let _ = cx;
        Self {
            active_section: GallerySection::All,
            locale: current_locale(),
            demo: components_section::ComponentDemoState::default(),
        }
    }

    /// Configure mode and locale deterministically (used by snapshot regression tests).
    pub fn new_configured(mode: ThemeMode, locale: &'static str, cx: &mut Context<Self>) -> Self {
        let parsed = AppLocale::from_code(locale);
        set_locale(parsed);
        VivaTheme::set_mode(Some(mode), None, cx);
        Self {
            active_section: GallerySection::All,
            locale: parsed,
            demo: components_section::ComponentDemoState::default(),
        }
    }

    pub fn set_mode(&mut self, mode: ThemeMode, window: &mut Window, cx: &mut Context<Self>) {
        VivaTheme::set_mode(Some(mode), Some(window), cx);
        cx.notify();
    }

    pub fn set_locale(&mut self, locale: AppLocale, cx: &mut Context<Self>) {
        self.locale = locale;
        set_locale(locale);
        cx.notify();
    }

    pub fn toggle_reduce_motion(&mut self, cx: &mut Context<Self>) {
        let next = !cx.viva_theme().motion.reduce_motion;
        VivaTheme::set_reduce_motion(next, cx);
        cx.notify();
    }

    fn toggle_pill(
        &self,
        id: &'static str,
        label: String,
        icon: Option<IconName>,
        active: bool,
        theme: &VivaTheme,
        on_click: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let bg = if active {
            theme.colors.accent
        } else {
            theme.colors.bg.elevated
        };
        let fg = if active {
            theme.colors.text.on_accent
        } else {
            theme.colors.text.primary
        };
        let border = if active {
            theme.colors.accent
        } else {
            theme.colors.border.subtle
        };

        div()
            .id(id)
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(bg)
            .border_1()
            .border_color(border)
            .text_size(theme.typography.label)
            .font_weight(FontWeight::MEDIUM)
            .text_color(fg)
            .cursor_pointer()
            .hover(|style| {
                if active {
                    style.bg(theme.colors.accent_hover)
                } else {
                    style.bg(theme.colors.bg.hover)
                }
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                on_click(this, window, cx);
            }))
            .children(icon.map(|name| Icon::new(name).size(IconSize::Sm).color(fg)))
            .child(SharedString::from(label))
    }

    fn nav_button(
        &self,
        id: &'static str,
        section: GallerySection,
        label: String,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.active_section == section;
        let bg = if active {
            theme.colors.bg.selected
        } else {
            theme.colors.bg.window
        };
        let fg = if active {
            theme.colors.text.primary
        } else {
            theme.colors.text.secondary
        };

        div()
            .id(id)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(bg)
            .border_1()
            .border_color(if active {
                theme.colors.border.strong
            } else {
                theme.colors.border.subtle
            })
            .text_size(theme.typography.label)
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::NORMAL
            })
            .text_color(fg)
            .cursor_pointer()
            .hover(|style| style.bg(theme.colors.bg.hover))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.active_section = section;
                cx.notify();
            }))
            .child(SharedString::from(label))
    }
}

impl Render for GalleryView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        VivaTheme::sync_from_window(window, cx);
        let theme = cx.viva_theme().clone();
        let is_dark = theme.mode.is_dark();
        let is_zh = self.locale == AppLocale::ZhCn;
        let reduce_motion = theme.motion.reduce_motion;

        let toolbar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.lg)
            .px(theme.spacing.lg)
            .py(theme.spacing.md)
            .bg(theme.colors.bg.sidebar)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(
                        Icon::new(IconName::Palette)
                            .size(IconSize::Lg)
                            .color(theme.colors.accent),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_size(theme.typography.title)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(t!("gallery.title").into_owned())),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.secondary)
                                    .child(SharedString::from(t!("gallery.subtitle").into_owned())),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(self.toggle_pill(
                                "gallery-mode-light",
                                t!("gallery.toolbar.light").into_owned(),
                                Some(IconName::Sun),
                                !is_dark,
                                &theme,
                                |this, window, cx| this.set_mode(ThemeMode::Light, window, cx),
                                cx,
                            ))
                            .child(self.toggle_pill(
                                "gallery-mode-dark",
                                t!("gallery.toolbar.dark").into_owned(),
                                Some(IconName::Moon),
                                is_dark,
                                &theme,
                                |this, window, cx| this.set_mode(ThemeMode::Dark, window, cx),
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(self.toggle_pill(
                                "gallery-locale-en",
                                t!("gallery.toolbar.english").into_owned(),
                                Some(IconName::Globe),
                                !is_zh,
                                &theme,
                                |this, _, cx| this.set_locale(AppLocale::En, cx),
                                cx,
                            ))
                            .child(self.toggle_pill(
                                "gallery-locale-zh",
                                t!("gallery.toolbar.chinese").into_owned(),
                                None,
                                is_zh,
                                &theme,
                                |this, _, cx| this.set_locale(AppLocale::ZhCn, cx),
                                cx,
                            )),
                    )
                    .child(self.toggle_pill(
                        "gallery-reduce-motion",
                        if reduce_motion {
                            t!("gallery.toolbar.motion_off").into_owned()
                        } else {
                            t!("gallery.toolbar.motion_on").into_owned()
                        },
                        Some(IconName::Settings),
                        reduce_motion,
                        &theme,
                        |this, _, cx| this.toggle_reduce_motion(cx),
                        cx,
                    )),
            );

        let nav = div()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .px(theme.spacing.lg)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.window)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(self.nav_button(
                "gallery-nav-all",
                GallerySection::All,
                t!("gallery.nav.all").into_owned(),
                &theme,
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-colors",
                GallerySection::Colors,
                t!("gallery.nav.colors").into_owned(),
                &theme,
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-typography",
                GallerySection::Typography,
                t!("gallery.nav.typography").into_owned(),
                &theme,
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-layout",
                GallerySection::Layout,
                t!("gallery.nav.layout").into_owned(),
                &theme,
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-icons-motion",
                GallerySection::IconsMotion,
                t!("gallery.nav.icons_motion").into_owned(),
                &theme,
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-components",
                GallerySection::Components,
                t!("gallery.nav.components").into_owned(),
                &theme,
                cx,
            ));

        let mut body = div().flex().flex_col().gap(theme.spacing.lg);

        let show_all = self.active_section == GallerySection::All;
        if show_all || self.active_section == GallerySection::Components {
            body = body.child(components_section::render_components_section(
                &theme, &self.demo, cx,
            ));
        }
        if show_all || self.active_section == GallerySection::Colors {
            body = body.child(tokens_section::render_colors_section(&theme));
        }
        if show_all || self.active_section == GallerySection::Typography {
            body = body.child(tokens_section::render_typography_section(&theme));
        }
        if show_all || self.active_section == GallerySection::Layout {
            body = body.child(tokens_section::render_layout_section(&theme));
        }
        if show_all || self.active_section == GallerySection::IconsMotion {
            body = body.child(tokens_section::render_icons_and_motion_section(&theme));
        }

        div()
            .id("viva-gallery-root")
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.canvas)
            .text_color(theme.colors.text.primary)
            .text_size(theme.typography.body)
            .child(toolbar)
            .child(nav)
            .child(
                div()
                    .id("viva-gallery-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(theme.spacing.lg)
                    .child(body),
            )
    }
}

/// Launch the interactive component gallery window (`viva-app gallery`).
pub fn run() -> ExitCode {
    application()
        .with_assets(gpui_kit_assets::AllAssets)
        .run(|cx: &mut App| {
            gpui_component::init(cx);
            VivaTheme::init(cx);

            let theme = cx.viva_theme().clone();
            let window_size = size(
                theme.spacing.xxl * GALLERY_WIDTH_UNITS,
                theme.spacing.xxl * GALLERY_HEIGHT_UNITS,
            );
            let bounds = Bounds::centered(None, window_size, cx);

            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    focus: true,
                    ..Default::default()
                },
                |window, cx| {
                    let view = cx.new(GalleryView::new);
                    cx.new(|cx| gpui_component::Root::new(view, window, cx))
                },
            )
            .detach_and_log_err(cx);
            cx.activate(true);
        });
    ExitCode::SUCCESS
}
