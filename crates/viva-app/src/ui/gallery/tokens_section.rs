//! Token showcase sections for the component gallery (colors side by side, typography,
//! spacing, radii, Lucide icon sizes, and motion timing).

use crate::ui::components::{Icon, IconName, IconSize};
use crate::ui::theme::{VivaTheme, contrast_ratio};
use gpui::{
    AnyElement, Div, FontWeight, Hsla, IntoElement, ParentElement, Rgba, SharedString, Styled, div,
};
use rust_i18n::t;

/// Render a section container with a title, short description, and body element.
pub(crate) fn gallery_card(
    theme: &VivaTheme,
    title: String,
    description: String,
    body: impl IntoElement,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.md)
        .p(theme.spacing.lg)
        .bg(theme.colors.bg.panel)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .rounded(theme.radii.lg)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .text_size(theme.typography.title)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(title)),
                )
                .child(
                    div()
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(description)),
                ),
        )
        .child(body)
}

fn format_hex_label(color: Hsla) -> String {
    let rgba: Rgba = color.into();
    let r = (rgba.r.clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgba.g.clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgba.b.clamp(0.0, 1.0) * 255.0).round() as u8;
    if rgba.a < 0.995 {
        let a = (rgba.a.clamp(0.0, 1.0) * 100.0).round() as u8;
        format!("#{r:02X}{g:02X}{b:02X} · {a}%")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}")
    }
}

struct SwatchEntry {
    name: &'static str,
    light: Hsla,
    dark: Hsla,
    /// Optional `(light_bg, dark_bg, min_ratio)` to display WCAG 2.1 contrast ratio.
    contrast_pair: Option<(Hsla, Hsla, f32)>,
}

fn swatch_cell(
    cell_theme: &VivaTheme,
    swatch: Hsla,
    contrast_spec: Option<(Hsla, f32)>,
) -> AnyElement {
    let hex_label = format_hex_label(swatch);
    let contrast_badge = contrast_spec.map(|(bg, min_ratio)| {
        let ratio = contrast_ratio(swatch, bg);
        let pass = ratio >= min_ratio;
        let badge_color = if pass {
            cell_theme.colors.success
        } else {
            cell_theme.colors.warning
        };
        let badge_bg = if pass {
            cell_theme.colors.success_muted
        } else {
            cell_theme.colors.warning_muted
        };
        let text = format!("{ratio:.1}:1");
        div()
            .flex_shrink_0()
            .px(cell_theme.spacing.xs)
            .py(cell_theme.spacing.xs / 2.0)
            .rounded(cell_theme.radii.sm)
            .bg(badge_bg)
            .text_size(cell_theme.typography.caption)
            .font_weight(FontWeight::MEDIUM)
            .text_color(badge_color)
            .child(SharedString::from(text))
    });

    div()
        .flex_1()
        .min_w_0()
        .flex()
        .items_center()
        .gap(cell_theme.spacing.xs)
        .px(cell_theme.spacing.xs)
        .py(cell_theme.spacing.xs / 2.0)
        .rounded(cell_theme.radii.sm)
        .bg(cell_theme.colors.bg.panel)
        .border_1()
        .border_color(cell_theme.colors.border.subtle)
        .child(
            div()
                .flex_shrink_0()
                .w(cell_theme.spacing.xl)
                .h(cell_theme.spacing.lg)
                .rounded(cell_theme.radii.sm)
                .bg(swatch)
                .border_1()
                .border_color(cell_theme.colors.border.strong),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .justify_between()
                .gap(cell_theme.spacing.xs)
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(cell_theme.typography.caption)
                        .text_color(cell_theme.colors.text.secondary)
                        .child(SharedString::from(hex_label)),
                )
                .children(contrast_badge),
        )
        .into_any_element()
}

fn color_group_block(
    theme: &VivaTheme,
    light_theme: &VivaTheme,
    dark_theme: &VivaTheme,
    group_title: String,
    entries: Vec<SwatchEntry>,
) -> AnyElement {
    let mut rows = div().flex().flex_col().gap(theme.spacing.xs / 2.0);
    for entry in entries {
        let (light_spec, dark_spec) = entry
            .contrast_pair
            .map(|(l, d, min)| (Some((l, min)), Some((d, min))))
            .unwrap_or((None, None));
        rows = rows.child(
            div()
                .flex()
                .items_center()
                .gap(theme.spacing.sm)
                .child(
                    div()
                        .w(theme.spacing.xxl * 5.5)
                        .flex_shrink_0()
                        .truncate()
                        .text_size(theme.typography.caption)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(entry.name)),
                )
                .child(swatch_cell(light_theme, entry.light, light_spec))
                .child(swatch_cell(dark_theme, entry.dark, dark_spec)),
        );
    }

    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(
            div()
                .text_size(theme.typography.caption)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(group_title)),
        )
        .child(rows)
        .into_any_element()
}

fn color_column_header(theme: &VivaTheme) -> AnyElement {
    div()
        .flex()
        .items_center()
        .gap(theme.spacing.sm)
        .pb(theme.spacing.xs)
        .border_b_1()
        .border_color(theme.colors.border.subtle)
        .child(
            div()
                .w(theme.spacing.xxl * 5.5)
                .flex_shrink_0()
                .text_size(theme.typography.caption)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(
                    t!("gallery.section.col_token").into_owned(),
                )),
        )
        .child(
            div()
                .flex_1()
                .text_size(theme.typography.caption)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(
                    t!("gallery.section.col_light").into_owned(),
                )),
        )
        .child(
            div()
                .flex_1()
                .text_size(theme.typography.caption)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(
                    t!("gallery.section.col_dark").into_owned(),
                )),
        )
        .into_any_element()
}

/// Side-by-side Light & Dark semantic color token matrix (2 balanced columns).
pub(crate) fn render_colors_section(theme: &VivaTheme) -> AnyElement {
    let light = VivaTheme::light(theme.accent, theme.motion.reduce_motion);
    let dark = VivaTheme::dark(theme.accent, theme.motion.reduce_motion);
    let lc = &light.colors;
    let dc = &dark.colors;

    let surfaces = vec![
        SwatchEntry {
            name: "bg.stage",
            light: lc.bg.stage,
            dark: dc.bg.stage,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.window",
            light: lc.bg.window,
            dark: dc.bg.window,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.sidebar",
            light: lc.bg.sidebar,
            dark: dc.bg.sidebar,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.canvas",
            light: lc.bg.canvas,
            dark: dc.bg.canvas,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.panel",
            light: lc.bg.panel,
            dark: dc.bg.panel,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.elevated",
            light: lc.bg.elevated,
            dark: dc.bg.elevated,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.hover",
            light: lc.bg.hover,
            dark: dc.bg.hover,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "bg.selected",
            light: lc.bg.selected,
            dark: dc.bg.selected,
            contrast_pair: None,
        },
    ];

    let borders = vec![
        SwatchEntry {
            name: "border.subtle",
            light: lc.border.subtle,
            dark: dc.border.subtle,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "border.strong",
            light: lc.border.strong,
            dark: dc.border.strong,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "border.focus",
            light: lc.border.focus,
            dark: dc.border.focus,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 3.0)),
        },
    ];

    let text = vec![
        SwatchEntry {
            name: "text.primary",
            light: lc.text.primary,
            dark: dc.text.primary,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "text.secondary",
            light: lc.text.secondary,
            dark: dc.text.secondary,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "text.tertiary",
            light: lc.text.tertiary,
            dark: dc.text.tertiary,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "text.on_accent",
            light: lc.text.on_accent,
            dark: dc.text.on_accent,
            contrast_pair: Some((lc.accent, dc.accent, 4.5)),
        },
        SwatchEntry {
            name: "text.on_fill",
            light: lc.text.on_fill,
            dark: dc.text.on_fill,
            contrast_pair: Some((lc.accent_fill, dc.accent_fill, 4.5)),
        },
    ];

    let accent_status = vec![
        SwatchEntry {
            name: "accent",
            light: lc.accent,
            dark: dc.accent,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 3.0)),
        },
        SwatchEntry {
            name: "accent_hover",
            light: lc.accent_hover,
            dark: dc.accent_hover,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "accent_muted",
            light: lc.accent_muted,
            dark: dc.accent_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "accent_text",
            light: lc.accent_text,
            dark: dc.accent_text,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "accent_fill",
            light: lc.accent_fill,
            dark: dc.accent_fill,
            contrast_pair: Some((lc.text.on_fill, dc.text.on_fill, 4.5)),
        },
        SwatchEntry {
            name: "accent_fill_hover",
            light: lc.accent_fill_hover,
            dark: dc.accent_fill_hover,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "danger",
            light: lc.danger,
            dark: dc.danger,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "danger_fill",
            light: lc.danger_fill,
            dark: dc.danger_fill,
            contrast_pair: Some((lc.text.on_fill, dc.text.on_fill, 4.5)),
        },
        SwatchEntry {
            name: "danger_fill_hover",
            light: lc.danger_fill_hover,
            dark: dc.danger_fill_hover,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "danger_muted",
            light: lc.danger_muted,
            dark: dc.danger_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "warning",
            light: lc.warning,
            dark: dc.warning,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "warning_muted",
            light: lc.warning_muted,
            dark: dc.warning_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "success",
            light: lc.success,
            dark: dc.success,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "success_muted",
            light: lc.success_muted,
            dark: dc.success_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "info",
            light: lc.info,
            dark: dc.info,
            contrast_pair: Some((lc.bg.panel, dc.bg.panel, 4.5)),
        },
        SwatchEntry {
            name: "info_muted",
            light: lc.info_muted,
            dark: dc.info_muted,
            contrast_pair: None,
        },
    ];

    let tracks = vec![
        SwatchEntry {
            name: "track.video",
            light: lc.track.video,
            dark: dc.track.video,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "track.audio",
            light: lc.track.audio,
            dark: dc.track.audio,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "track.text",
            light: lc.track.text,
            dark: dc.track.text,
            contrast_pair: None,
        },
    ];

    let diff = vec![
        SwatchEntry {
            name: "diff.added",
            light: lc.diff.added,
            dark: dc.diff.added,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "diff.removed",
            light: lc.diff.removed,
            dark: dc.diff.removed,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "diff.changed",
            light: lc.diff.changed,
            dark: dc.diff.changed,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "diff.added_muted",
            light: lc.diff.added_muted,
            dark: dc.diff.added_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "diff.removed_muted",
            light: lc.diff.removed_muted,
            dark: dc.diff.removed_muted,
            contrast_pair: None,
        },
        SwatchEntry {
            name: "diff.changed_muted",
            light: lc.diff.changed_muted,
            dark: dc.diff.changed_muted,
            contrast_pair: None,
        },
    ];

    let left_col = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(color_column_header(theme))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_surfaces").into_owned(),
            surfaces,
        ))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_text").into_owned(),
            text,
        ))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_tracks").into_owned(),
            tracks,
        ))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_diff").into_owned(),
            diff,
        ));

    let right_col = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(color_column_header(theme))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_borders").into_owned(),
            borders,
        ))
        .child(color_group_block(
            theme,
            &light,
            &dark,
            t!("gallery.section.group_accent_status").into_owned(),
            accent_status,
        ));

    let content = div()
        .flex()
        .items_start()
        .gap(theme.spacing.lg)
        .child(left_col)
        .child(right_col);

    gallery_card(
        theme,
        t!("gallery.section.colors").into_owned(),
        t!("gallery.section.colors_desc").into_owned(),
        content,
    )
    .into_any_element()
}

/// Typography scale specimens.
pub(crate) fn render_typography_section(theme: &VivaTheme) -> AnyElement {
    let items = [
        (
            "headline · 20px",
            theme.typography.headline,
            FontWeight::SEMIBOLD,
            t!("gallery.section.sample_headline").into_owned(),
        ),
        (
            "title · 15px",
            theme.typography.title,
            FontWeight::SEMIBOLD,
            t!("gallery.section.sample_title").into_owned(),
        ),
        (
            "body · 13px",
            theme.typography.body,
            FontWeight::NORMAL,
            t!("gallery.section.sample_body").into_owned(),
        ),
        (
            "label · 12px",
            theme.typography.label,
            FontWeight::MEDIUM,
            t!("gallery.section.sample_label").into_owned(),
        ),
        (
            "caption · 11px",
            theme.typography.caption,
            FontWeight::NORMAL,
            t!("gallery.section.sample_caption").into_owned(),
        ),
    ];

    let mut rows = div().flex().flex_col().gap(theme.spacing.sm);
    for (meta, size, weight, sample) in items {
        rows = rows.child(
            div()
                .flex()
                .items_baseline()
                .gap(theme.spacing.lg)
                .py(theme.spacing.xs)
                .border_b_1()
                .border_color(theme.colors.border.subtle)
                .child(
                    div()
                        .w(theme.spacing.xxl * 5.5)
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(meta)),
                )
                .child(
                    div()
                        .flex_1()
                        .text_size(size)
                        .font_weight(weight)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(sample)),
                ),
        );
    }

    gallery_card(
        theme,
        t!("gallery.section.typography").into_owned(),
        t!("gallery.section.typography_desc").into_owned(),
        rows,
    )
    .into_any_element()
}

/// Spacing scale and corner radii cards rendered side by side.
pub(crate) fn render_layout_section(theme: &VivaTheme) -> AnyElement {
    let spacing_items = [
        ("spacing.xs · 2px", theme.spacing.xs),
        ("spacing.sm · 4px", theme.spacing.sm),
        ("spacing.md · 8px", theme.spacing.md),
        ("spacing.lg · 12px", theme.spacing.lg),
        ("spacing.xl · 16px", theme.spacing.xl),
        ("spacing.xxl · 24px", theme.spacing.xxl),
    ];

    let mut spacing_rows = div().flex().flex_col().gap(theme.spacing.sm);
    for (label, value) in spacing_items {
        spacing_rows = spacing_rows.child(
            div()
                .flex()
                .items_center()
                .gap(theme.spacing.md)
                .child(
                    div()
                        .w(theme.spacing.xxl * 6.0)
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(label)),
                )
                .child(
                    div()
                        .w(value * 4.0)
                        .h(theme.spacing.md)
                        .bg(theme.colors.accent)
                        .rounded(theme.radii.sm),
                ),
        );
    }

    let radii_items = [
        ("radii.sm · 4px", theme.radii.sm),
        ("radii.md · 6px", theme.radii.md),
        ("radii.lg · 10px", theme.radii.lg),
        ("radii.full · pill", theme.radii.full),
    ];

    let mut radii_row = div().flex().flex_wrap().gap(theme.spacing.lg);
    for (label, radius) in radii_items {
        radii_row = radii_row.child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .w(theme.spacing.xxl * 3.5)
                        .h(theme.spacing.xxl * 2.0)
                        .bg(theme.colors.bg.elevated)
                        .border_1()
                        .border_color(theme.colors.border.strong)
                        .rounded(radius),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(label)),
                ),
        );
    }

    div()
        .flex()
        .gap(theme.spacing.lg)
        .child(div().flex_1().child(gallery_card(
            theme,
            t!("gallery.section.spacing").into_owned(),
            t!("gallery.section.spacing_desc").into_owned(),
            spacing_rows,
        )))
        .child(div().flex_1().child(gallery_card(
            theme,
            t!("gallery.section.radii").into_owned(),
            t!("gallery.section.radii_desc").into_owned(),
            radii_row,
        )))
        .into_any_element()
}

/// Lucide icon size showcase and motion timing tokens rendered side by side.
pub(crate) fn render_icons_and_motion_section(theme: &VivaTheme) -> AnyElement {
    let icon_sizes = [
        (
            "icons.sm · 14px",
            IconSize::Sm,
            t!("gallery.section.icon_sm_desc").into_owned(),
        ),
        (
            "icons.md · 16px",
            IconSize::Md,
            t!("gallery.section.icon_md_desc").into_owned(),
        ),
        (
            "icons.lg · 20px",
            IconSize::Lg,
            t!("gallery.section.icon_lg_desc").into_owned(),
        ),
    ];

    let sample_icons = [
        IconName::Palette,
        IconName::Search,
        IconName::Folder,
        IconName::Check,
        IconName::Info,
        IconName::TriangleAlert,
    ];

    let mut icon_rows = div().flex().flex_col().gap(theme.spacing.sm);
    for (label, icon_size, desc) in icon_sizes {
        let mut strip = div().flex().items_center().gap(theme.spacing.sm);
        for name in sample_icons.iter().copied() {
            strip = strip.child(
                Icon::new(name)
                    .size(icon_size)
                    .color(theme.colors.text.primary),
            );
        }

        icon_rows = icon_rows.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.md)
                .p(theme.spacing.sm)
                .bg(theme.colors.bg.window)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .rounded(theme.radii.md)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs / 2.0)
                        .child(
                            div()
                                .text_size(theme.typography.label)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(label)),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.secondary)
                                .child(SharedString::from(desc)),
                        ),
                )
                .child(strip),
        );
    }

    let motion_tiers = [
        (
            "motion.fast",
            theme.motion.fast_ms(),
            120u64,
            t!("gallery.section.motion_fast_use").into_owned(),
            theme.spacing.xxl * 3.0,
        ),
        (
            "motion.normal",
            theme.motion.normal_ms(),
            240u64,
            t!("gallery.section.motion_normal_use").into_owned(),
            theme.spacing.xxl * 6.0,
        ),
    ];

    let mut motion_rows = div().flex().flex_col().gap(theme.spacing.sm);
    for (token_name, active_ms, base_ms, usage, bar_width) in motion_tiers {
        let badge_text = if theme.motion.reduce_motion {
            t!("gallery.section.motion_reduced_badge").into_owned()
        } else {
            t!(
                "gallery.section.motion_active_with_base",
                active = active_ms,
                base = base_ms
            )
            .into_owned()
        };
        let bar_color = if theme.motion.reduce_motion {
            theme.colors.warning
        } else {
            theme.colors.border.focus
        };

        motion_rows = motion_rows.child(
            div()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .p(theme.spacing.sm)
                .bg(theme.colors.bg.window)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .rounded(theme.radii.md)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(theme.typography.label)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(token_name)),
                        )
                        .child(
                            div()
                                .px(theme.spacing.xs)
                                .py(theme.spacing.xs / 2.0)
                                .rounded(theme.radii.sm)
                                .bg(theme.colors.bg.elevated)
                                .border_1()
                                .border_color(theme.colors.border.subtle)
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.secondary)
                                .child(SharedString::from(badge_text)),
                        ),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(usage)),
                )
                .child(
                    div()
                        .h(theme.spacing.sm)
                        .w(if theme.motion.reduce_motion {
                            theme.spacing.xs
                        } else {
                            bar_width
                        })
                        .bg(bar_color)
                        .rounded(theme.radii.full),
                ),
        );
    }

    div()
        .flex()
        .gap(theme.spacing.lg)
        .child(div().flex_1().child(gallery_card(
            theme,
            t!("gallery.section.icons").into_owned(),
            t!("gallery.section.icons_desc").into_owned(),
            icon_rows,
        )))
        .child(div().flex_1().child(gallery_card(
            theme,
            t!("gallery.section.motion").into_owned(),
            t!("gallery.section.motion_desc").into_owned(),
            motion_rows,
        )))
        .into_any_element()
}
