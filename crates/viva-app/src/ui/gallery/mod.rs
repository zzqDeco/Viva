//! Viva component gallery (`cargo run -p viva-app -- gallery`).
//!
//! Displays all semantic design tokens (Light and Dark side by side), typography,
//! spacing, radii, Lucide icon sizes, motion timing, and `ui::components` primitives
//! with runtime toggles for Light/Dark, EN/中文, and Reduce Motion.

mod components_section;
pub mod snapshot_diff;
mod tokens_section;

use crate::ui::components::{Button, ButtonVariant, Icon, IconName, IconSize};
use crate::ui::i18n::{AppLocale, current_locale, set_locale};
use crate::ui::theme::{
    ActiveVivaTheme, TITLEBAR_HEIGHT_PX, TITLEBAR_LEFT_INSET_PX, ThemeMode, VivaTheme,
    fallback_accent, titlebar_options, window_background_appearance,
};
use gpui::{
    App, Bounds, Context, FontWeight, IntoElement, ParentElement, Render, SharedString, Styled,
    Window, WindowBounds, WindowControlArea, WindowOptions, div, prelude::*, px, size,
};
use gpui_platform::application;
use rust_i18n::t;
use std::process::ExitCode;

/// Gallery window width multiplier against `spacing.xxl` (`24 * 53 + spacing.md = 1280`).
pub const GALLERY_WIDTH_UNITS: f32 = 53.0;
/// Gallery window height multiplier against `spacing.xxl` (`24 * 36 = 864`).
pub const GALLERY_HEIGHT_UNITS: f32 = 36.0;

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

/// Band selector for unclipped multi-band full-gallery snapshot capture.
///
/// macOS constrains offscreen `NSWindow` height to the host display's visible frame,
/// so snapshot tests render fixed-size bands that fit every Mac display and stitch
/// them vertically into a single full-coverage baseline PNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GallerySnapshotBand {
    /// Toolbar + nav + top shared primitives (Button, IconButton, SegmentedControl, Kbd, Icon, Badge, Chip, ContextChip, PanelHeader, Section).
    PrimitivesTop,
    /// Bottom shared primitives (TaskProgress, EmptyState, ErrorState, Toast, ChangeCardView, Modal).
    PrimitivesBottom,
    /// Side-by-side Light & Dark semantic color swatches with WCAG contrast badges.
    Colors,
    /// Typography scale, Spacing & Corner Radii, Lucide Icon sizes & Motion timing.
    Tokens,
}

impl GallerySnapshotBand {
    /// Ordered list of bands stitched into each full-gallery snapshot baseline.
    pub const ALL: &'static [Self] = &[
        Self::PrimitivesTop,
        Self::PrimitivesBottom,
        Self::Colors,
        Self::Tokens,
    ];
}

/// Interactive gallery view state.
pub struct GalleryView {
    pub active_section: GallerySection,
    pub locale: AppLocale,
    pub demo: components_section::ComponentDemoState,
    pub snapshot_band: Option<GallerySnapshotBand>,
}

impl GalleryView {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let _ = cx;
        Self {
            active_section: GallerySection::All,
            locale: current_locale(),
            demo: components_section::ComponentDemoState::default(),
            snapshot_band: None,
        }
    }

    /// Configure mode and locale deterministically (used by snapshot regression tests).
    /// Pins fallback accent and Reduce Motion off so snapshots are identical across Macs.
    pub fn new_configured(mode: ThemeMode, locale: &'static str, cx: &mut Context<Self>) -> Self {
        let parsed = AppLocale::from_code(locale);
        set_locale(parsed);
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(false), cx);
        VivaTheme::set_mode(Some(mode), None, cx);
        Self {
            active_section: GallerySection::All,
            locale: parsed,
            demo: components_section::ComponentDemoState::default(),
            snapshot_band: Some(GallerySnapshotBand::PrimitivesTop),
        }
    }

    /// Select a specific unclipped band for multi-band snapshot capture (`None` restores normal scrolling).
    pub fn set_snapshot_band(&mut self, band: Option<GallerySnapshotBand>, cx: &mut Context<Self>) {
        self.snapshot_band = band;
        cx.notify();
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
        id: &'static str,
        label: String,
        icon: Option<IconName>,
        active: bool,
        on_click: impl Fn(&mut Self, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let entity = cx.entity().clone();
        let mut btn = Button::new(id)
            .sm()
            .variant(if active {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            })
            .selected(active)
            .label(label)
            .on_click(move |_, window, app| {
                entity.update(app, |this, cx| {
                    on_click(this, window, cx);
                });
            });
        if let Some(name) = icon {
            btn = btn.icon(name);
        }
        btn
    }

    fn nav_button(
        &self,
        id: &'static str,
        section: GallerySection,
        label: String,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.active_section == section;
        let entity = cx.entity().clone();
        Button::new(id)
            .sm()
            .variant(ButtonVariant::Secondary)
            .selected(active)
            .label(label)
            .on_click(move |_, _, app| {
                entity.update(app, |this, cx| {
                    this.active_section = section;
                    cx.notify();
                });
            })
    }
}

impl Render for GalleryView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        let is_dark = theme.mode.is_dark();
        let is_zh = self.locale == AppLocale::ZhCn;
        let reduce_motion = theme.motion.reduce_motion;

        let toolbar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.lg)
            .min_h(px(TITLEBAR_HEIGHT_PX))
            .pl(px(TITLEBAR_LEFT_INSET_PX))
            .pr(theme.spacing.lg)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.sidebar)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .window_control_area(WindowControlArea::Drag)
                    .child(
                        Icon::new(IconName::Palette)
                            .size(IconSize::Lg)
                            .color(theme.colors.accent_text),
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
                            .child(Self::toggle_pill(
                                "gallery-mode-light",
                                t!("gallery.toolbar.light").into_owned(),
                                Some(IconName::Sun),
                                !is_dark,
                                |this, window, cx| this.set_mode(ThemeMode::Light, window, cx),
                                cx,
                            ))
                            .child(Self::toggle_pill(
                                "gallery-mode-dark",
                                t!("gallery.toolbar.dark").into_owned(),
                                Some(IconName::Moon),
                                is_dark,
                                |this, window, cx| this.set_mode(ThemeMode::Dark, window, cx),
                                cx,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(Self::toggle_pill(
                                "gallery-locale-en",
                                t!("gallery.toolbar.english").into_owned(),
                                Some(IconName::Globe),
                                !is_zh,
                                |this, _, cx| this.set_locale(AppLocale::En, cx),
                                cx,
                            ))
                            .child(Self::toggle_pill(
                                "gallery-locale-zh",
                                t!("gallery.toolbar.chinese").into_owned(),
                                None,
                                is_zh,
                                |this, _, cx| this.set_locale(AppLocale::ZhCn, cx),
                                cx,
                            )),
                    )
                    .child(Self::toggle_pill(
                        "gallery-reduce-motion",
                        if reduce_motion {
                            t!("gallery.toolbar.motion_off").into_owned()
                        } else {
                            t!("gallery.toolbar.motion_on").into_owned()
                        },
                        Some(IconName::Settings),
                        reduce_motion,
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
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-colors",
                GallerySection::Colors,
                t!("gallery.nav.colors").into_owned(),
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-typography",
                GallerySection::Typography,
                t!("gallery.nav.typography").into_owned(),
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-layout",
                GallerySection::Layout,
                t!("gallery.nav.layout").into_owned(),
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-icons-motion",
                GallerySection::IconsMotion,
                t!("gallery.nav.icons_motion").into_owned(),
                cx,
            ))
            .child(self.nav_button(
                "gallery-nav-components",
                GallerySection::Components,
                t!("gallery.nav.components").into_owned(),
                cx,
            ));

        let mut body = div().flex().flex_col().gap(theme.spacing.lg);

        if let Some(band) = self.snapshot_band {
            match band {
                GallerySnapshotBand::PrimitivesTop => {
                    body = body.child(components_section::render_components_top_section(
                        &theme, &self.demo, cx,
                    ));
                }
                GallerySnapshotBand::PrimitivesBottom => {
                    body = body.child(components_section::render_components_bottom_section(
                        &theme, &self.demo, cx,
                    ));
                }
                GallerySnapshotBand::Colors => {
                    body = body.child(tokens_section::render_colors_section(&theme));
                }
                GallerySnapshotBand::Tokens => {
                    body = body
                        .child(tokens_section::render_typography_section(&theme))
                        .child(tokens_section::render_layout_section(&theme))
                        .child(tokens_section::render_icons_and_motion_section(&theme));
                }
            }
        } else {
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
        }

        let show_chrome = !matches!(
            self.snapshot_band,
            Some(
                GallerySnapshotBand::PrimitivesBottom
                    | GallerySnapshotBand::Colors
                    | GallerySnapshotBand::Tokens
            )
        );
        let scroll_area = if self.snapshot_band.is_some() {
            div()
                .id("viva-gallery-scroll")
                .flex_1()
                .p(theme.spacing.lg)
                .child(body)
        } else {
            div()
                .id("viva-gallery-scroll")
                .flex_1()
                .overflow_y_scroll()
                .p(theme.spacing.lg)
                .child(body)
        };

        div()
            .id("viva-gallery-root")
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.canvas)
            .text_color(theme.colors.text.primary)
            .text_size(theme.typography.body)
            .when(show_chrome, |el| el.child(toolbar).child(nav))
            .child(scroll_area)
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
                theme.spacing.xxl * GALLERY_WIDTH_UNITS + theme.spacing.md,
                theme.spacing.xxl * GALLERY_HEIGHT_UNITS,
            );
            let bounds = Bounds::centered(None, window_size, cx);

            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    titlebar: Some(titlebar_options()),
                    window_background: window_background_appearance(),
                    focus: true,
                    ..Default::default()
                },
                |window, cx| {
                    VivaTheme::observe_window_appearance(window, cx).detach();
                    let view = cx.new(GalleryView::new);
                    cx.new(|cx| gpui_component::Root::new(view, window, cx))
                },
            )
            .detach_and_log_err(cx);
            cx.activate(true);
        });
    ExitCode::SUCCESS
}
