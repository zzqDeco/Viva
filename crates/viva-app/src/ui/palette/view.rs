//! GPUI overlay view for the global ⌘K Command Palette.
//!
//! Built exclusively from `crate::ui::theme` tokens, `crate::ui::components` primitives,
//! bundled Lucide icons, and `rust_i18n::t!`.

use super::catalog::{CatalogKind, PaletteFilter, ScoredCatalogEntry};
use super::icon::to_lucide_icon;
use super::state::PaletteState;
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Chip, EmptyState, Icon, IconButton,
    IconName, IconSize, Kbd,
};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    AnyElement, App, FontWeight, IntoElement, KeyDownEvent, MouseButton, Pixels, SharedString, div,
    prelude::*, px,
};
use gpui_component::input::Input;
use rust_i18n::t;
use std::collections::HashSet;
use std::rc::Rc;

/// Structural overlay geometry constants (non-token layout metrics).
const PALETTE_PANEL_WIDTH: f32 = 640.0;
const PALETTE_MAX_VISIBLE_ROWS: usize = 8;
const PALETTE_LIST_MAX_HEIGHT: f32 = 448.0;
const PALETTE_TOP_OFFSET: f32 = 88.0;
const PALETTE_ROW_MIN_HEIGHT: f32 = 46.0;
const PALETTE_SCRIM_ALPHA: f32 = 0.36;
const PALETTE_CARET_WIDTH: f32 = 1.5;
const PALETTE_TEXT_MICRO_GAP: f32 = 1.0;
const PALETTE_ROW_GAP: f32 = 2.0;

/// `'static` callback type aliases for the ⌘K overlay.
pub type PaletteCloseFn = Rc<dyn Fn(&mut App) + 'static>;
pub type PaletteFilterFn = Rc<dyn Fn(PaletteFilter, &mut App) + 'static>;
pub type PaletteIndexFn = Rc<dyn Fn(usize, &mut App) + 'static>;

/// `'static` callbacks wired by the workbench host when rendering the ⌘K overlay.
pub struct PaletteCallbacks {
    pub on_close: PaletteCloseFn,
    pub on_select_filter: PaletteFilterFn,
    pub on_activate: PaletteIndexFn,
    pub on_send_to_agent: PaletteIndexFn,
}

/// Returns the localized label for a [`PaletteFilter`] pill.
pub fn filter_label(filter: PaletteFilter) -> String {
    match filter {
        PaletteFilter::All => t!("palette.filter.all").into_owned(),
        PaletteFilter::Actions => t!("palette.filter.actions").into_owned(),
        PaletteFilter::Effects => t!("palette.filter.effects").into_owned(),
        PaletteFilter::Ai => t!("palette.filter.ai").into_owned(),
        PaletteFilter::Project => t!("palette.filter.project").into_owned(),
        PaletteFilter::Commands => t!("palette.filter.commands").into_owned(),
    }
}

/// Returns the localized badge label for a [`CatalogKind`].
pub fn kind_badge_label(kind: CatalogKind) -> String {
    match kind {
        CatalogKind::Action => t!("palette.kind.action").into_owned(),
        CatalogKind::Effect => t!("palette.kind.effect").into_owned(),
        CatalogKind::Transition => t!("palette.kind.transition").into_owned(),
        CatalogKind::LutPreset => t!("palette.kind.lut").into_owned(),
        CatalogKind::AiCapability => t!("palette.kind.ai").into_owned(),
        CatalogKind::SlashCommand => t!("palette.kind.command").into_owned(),
        CatalogKind::Clip => t!("palette.kind.clip").into_owned(),
        CatalogKind::Asset => t!("palette.kind.asset").into_owned(),
        CatalogKind::Marker => t!("palette.kind.marker").into_owned(),
        CatalogKind::Transcript => t!("palette.kind.transcript").into_owned(),
        CatalogKind::Time => t!("palette.kind.time").into_owned(),
    }
}

fn kind_badge_variant(kind: CatalogKind) -> BadgeVariant {
    match kind {
        CatalogKind::AiCapability | CatalogKind::SlashCommand => BadgeVariant::Accent,
        CatalogKind::Effect | CatalogKind::Transition | CatalogKind::LutPreset => {
            BadgeVariant::Info
        }
        CatalogKind::Clip
        | CatalogKind::Asset
        | CatalogKind::Marker
        | CatalogKind::Transcript
        | CatalogKind::Time => BadgeVariant::Neutral,
        CatalogKind::Action => BadgeVariant::Outline,
    }
}

/// Formats the localized match count label for the palette footer.
pub fn result_count_label(count: usize) -> String {
    if count == 1 {
        t!("palette.result_count.one", count = count).into_owned()
    } else {
        t!("palette.result_count.other", count = count).into_owned()
    }
}

/// Computes the vertical scroll window so the active row always stays visible.
fn visible_window(total: usize, selected: usize, max_visible: usize) -> (usize, usize) {
    if total <= max_visible {
        return (0, total);
    }
    let half = max_visible / 2;
    let start = selected
        .saturating_sub(half)
        .min(total.saturating_sub(max_visible));
    (start, start + max_visible)
}

/// Renders a title string with matched fuzzy-search character indices highlighted in accent color.
fn highlighted_title(title: &str, matched_indices: &[usize], cx: &App) -> AnyElement {
    let theme = cx.viva_theme();
    let base_color = theme.colors.text.primary;
    if matched_indices.is_empty() {
        return div()
            .text_size(theme.typography.body)
            .font_weight(FontWeight::MEDIUM)
            .text_color(base_color)
            .truncate()
            .child(title.to_string())
            .into_any_element();
    }

    let hit_set: HashSet<usize> = matched_indices.iter().copied().collect();
    let mut row = div()
        .flex()
        .flex_row()
        .items_center()
        .text_size(theme.typography.body)
        .font_weight(FontWeight::MEDIUM)
        .overflow_hidden();

    let mut run = String::new();
    let mut run_hit = false;
    for (idx, ch) in title.chars().enumerate() {
        let is_hit = hit_set.contains(&idx);
        if run.is_empty() {
            run_hit = is_hit;
            run.push(ch);
        } else if is_hit == run_hit {
            run.push(ch);
        } else {
            let color = if run_hit {
                theme.colors.accent_text
            } else {
                base_color
            };
            let weight = if run_hit {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            };
            row = row.child(
                div()
                    .text_color(color)
                    .font_weight(weight)
                    .child(std::mem::take(&mut run)),
            );
            run_hit = is_hit;
            run.push(ch);
        }
    }
    if !run.is_empty() {
        let color = if run_hit {
            theme.colors.accent_text
        } else {
            base_color
        };
        let weight = if run_hit {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        };
        row = row.child(div().text_color(color).font_weight(weight).child(run));
    }
    row.into_any_element()
}

fn footer_hint(
    shortcut: impl Into<SharedString>,
    label: impl Into<SharedString>,
    cx: &App,
) -> AnyElement {
    let theme = cx.viva_theme();
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(theme.spacing.xs)
        .child(Kbd::new(shortcut.into()))
        .child(
            div()
                .text_size(theme.typography.caption)
                .text_color(theme.colors.text.tertiary)
                .child(label.into()),
        )
        .into_any_element()
}

/// Renders the standalone Command Palette card (scrim + centered dialog) using live theme tokens.
/// Suitable for mounting as a top-level overlay in `VivaWorkbench` as well as in screenshots/tests.
pub fn render_command_palette_overlay(
    state: &PaletteState,
    cx: &App,
    callbacks: PaletteCallbacks,
) -> AnyElement {
    let theme = cx.viva_theme();
    let scrim_bg = {
        let mut c = theme.colors.bg.canvas;
        c.a = PALETTE_SCRIM_ALPHA;
        c
    };

    let PaletteCallbacks {
        on_close,
        on_select_filter,
        on_activate,
        on_send_to_agent,
    } = callbacks;

    let search_header = {
        let on_close_btn = on_close.clone();
        let placeholder = t!("palette.placeholder").into_owned();
        let query_display: AnyElement = if let Some(input_entity) = &state.search_input {
            div()
                .flex_1()
                .min_w_0()
                .text_size(theme.typography.title)
                .text_color(theme.colors.text.primary)
                .child(
                    Input::new(input_entity)
                        .appearance(false)
                        .bordered(false)
                        .focus_bordered(false)
                        .cleanable(true),
                )
                .into_any_element()
        } else if state.query.is_empty() {
            div()
                .flex_1()
                .text_size(theme.typography.title)
                .text_color(theme.colors.text.tertiary)
                .truncate()
                .child(placeholder)
                .into_any_element()
        } else {
            div()
                .flex_1()
                .flex()
                .flex_row()
                .items_center()
                .text_size(theme.typography.title)
                .text_color(theme.colors.text.primary)
                .overflow_hidden()
                .child(state.query.clone())
                .child(
                    div()
                        .w(Pixels::from(PALETTE_CARET_WIDTH))
                        .h(theme.typography.title)
                        .ml(Pixels::from(PALETTE_TEXT_MICRO_GAP))
                        .bg(theme.colors.accent),
                )
                .into_any_element()
        };

        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(theme.spacing.sm)
            .px(theme.spacing.md)
            .py(theme.spacing.md)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                Icon::new(IconName::Search)
                    .size(IconSize::Md)
                    .color(theme.colors.text.secondary),
            )
            .child(query_display)
            .child(
                IconButton::new("palette-close-btn", IconName::X)
                    .sm()
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("palette.action.close").into_owned())
                    .on_click(move |_, _, cx| {
                        on_close_btn(cx);
                    }),
            )
    };

    let mut filter_bar = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(theme.spacing.xs)
        .px(theme.spacing.md)
        .py(theme.spacing.sm)
        .border_b_1()
        .border_color(theme.colors.border.subtle);

    for filter in PaletteFilter::ALL {
        let active = state.filter == filter;
        let cb = on_select_filter.clone();
        filter_bar = filter_bar.child(
            Chip::new(
                SharedString::from(format!("palette-filter-{filter:?}")),
                filter_label(filter),
            )
            .selected(active)
            .on_click(move |_, _, cx| {
                cb(filter, cx);
            }),
        );
    }

    let body: AnyElement = if state.results.is_empty() {
        EmptyState::new(t!("palette.empty.title").into_owned())
            .icon(IconName::Search)
            .description(t!("palette.empty.hint").into_owned())
            .compact(true)
            .into_any_element()
    } else {
        let (start, end) = visible_window(
            state.results.len(),
            state.selected_idx,
            PALETTE_MAX_VISIBLE_ROWS,
        );
        let mut list = div()
            .flex()
            .flex_col()
            .gap(Pixels::from(PALETTE_ROW_GAP))
            .p(theme.spacing.sm)
            .max_h(px(PALETTE_LIST_MAX_HEIGHT))
            .overflow_hidden();

        for (idx, item) in state.results.iter().enumerate().take(end).skip(start) {
            list = list.child(render_result_row(
                idx,
                item,
                idx == state.selected_idx,
                cx,
                on_activate.clone(),
                on_send_to_agent.clone(),
            ));
        }
        list.into_any_element()
    };

    let footer = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(theme.spacing.md)
        .px(theme.spacing.md)
        .py(theme.spacing.sm)
        .border_t_1()
        .border_color(theme.colors.border.subtle)
        .bg(theme.colors.bg.panel)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(theme.spacing.sm)
                .child(footer_hint(
                    t!("palette.shortcut.navigate").into_owned(),
                    t!("palette.action.navigate").into_owned(),
                    cx,
                ))
                .child(footer_hint(
                    t!("palette.shortcut.run").into_owned(),
                    t!("palette.action.run").into_owned(),
                    cx,
                ))
                .child(footer_hint(
                    t!("palette.shortcut.send_to_agent").into_owned(),
                    t!("palette.action.send_to_agent").into_owned(),
                    cx,
                ))
                .child(footer_hint(
                    t!("palette.shortcut.tab").into_owned(),
                    t!("palette.action.switch_filter").into_owned(),
                    cx,
                ))
                .child(footer_hint(
                    t!("palette.shortcut.esc").into_owned(),
                    t!("palette.action.close").into_owned(),
                    cx,
                )),
        )
        .child(
            div()
                .text_size(theme.typography.caption)
                .text_color(theme.colors.text.tertiary)
                .child(result_count_label(state.results.len())),
        );

    let dialog = div()
        .id("command-palette-dialog")
        .key_context("EffectSearch")
        .w(px(PALETTE_PANEL_WIDTH))
        .max_w_full()
        .flex()
        .flex_col()
        .rounded(theme.radii.lg)
        .bg(theme.colors.bg.elevated)
        .border_1()
        .border_color(theme.colors.border.strong)
        .shadow_lg()
        .overflow_hidden()
        .on_mouse_down(MouseButton::Left, |_, _, cx| {
            cx.stop_propagation();
        })
        .on_key_down(|event: &KeyDownEvent, _, cx| {
            // Stop non-printable editing keys and Cmd-modified shortcuts from bubbling to
            // timeline stage handlers. Printable characters stay propagating here so macOS
            // NSTextInputClient delivers them to the focused `Input` while `handle_palette_key_down`
            // still blocks `handle_stage_key_down` at the root.
            let ks = &event.keystroke;
            if ks.key_char.is_none()
                || ks.modifiers.platform
                || ks.modifiers.control
                || ks.modifiers.alt
            {
                cx.stop_propagation();
            }
        })
        .child(search_header)
        .child(filter_bar)
        .child(body)
        .child(footer);

    let on_scrim_close = on_close;
    div()
        .id("command-palette-scrim")
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .items_center()
        .pt(px(PALETTE_TOP_OFFSET))
        .px(theme.spacing.lg)
        .bg(scrim_bg)
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            on_scrim_close(cx);
        })
        .child(dialog)
        .into_any_element()
}

fn render_result_row(
    idx: usize,
    item: &ScoredCatalogEntry,
    selected: bool,
    cx: &App,
    on_activate: PaletteIndexFn,
    on_send_to_agent: PaletteIndexFn,
) -> AnyElement {
    let theme = cx.viva_theme();
    let entry = &item.entry;
    let row_bg = if selected {
        theme.colors.bg.selected
    } else {
        theme.colors.bg.elevated
    };
    let row_border = if selected {
        theme.colors.border.focus
    } else {
        theme.colors.bg.elevated
    };
    let icon_color = if selected {
        theme.colors.accent_text
    } else {
        theme.colors.text.secondary
    };

    let mut text_col = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(Pixels::from(PALETTE_TEXT_MICRO_GAP))
        .child(highlighted_title(&entry.title, &item.matched_indices, cx));
    if let Some(sub) = &entry.subtitle {
        text_col = text_col.child(
            div()
                .text_size(theme.typography.caption)
                .text_color(theme.colors.text.secondary)
                .truncate()
                .child(sub.clone()),
        );
    }

    let mut right_slot = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(theme.spacing.xs)
        .flex_shrink_0()
        .child(Badge::new(kind_badge_label(entry.kind)).variant(kind_badge_variant(entry.kind)));

    if let Some(shortcut) = &entry.shortcut {
        right_slot = right_slot.child(Kbd::new(shortcut.clone()));
    }

    if selected {
        let cb_send = on_send_to_agent;
        // Stop Left mouse-down propagation so clicking "Send to Assistant" does not bubble into
        // the parent row's `on_mouse_down` activation handler.
        right_slot = right_slot.child(
            div()
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .child(
                    Button::new(SharedString::from(format!("palette-send-{idx}")))
                        .label(t!("palette.action.send_to_agent").into_owned())
                        .icon(IconName::Send)
                        .size(ButtonSize::Sm)
                        .variant(ButtonVariant::Secondary)
                        .on_click(move |_, _, cx| {
                            cb_send(idx, cx);
                        }),
                ),
        );
    }

    div()
        .id(SharedString::from(format!("palette-row-{idx}")))
        .min_h(px(PALETTE_ROW_MIN_HEIGHT))
        .flex()
        .flex_row()
        .items_center()
        .gap(theme.spacing.sm)
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .rounded(theme.radii.md)
        .bg(row_bg)
        .border_1()
        .border_color(row_border)
        .cursor_pointer()
        .hover(|s| s.bg(theme.colors.bg.hover))
        .on_mouse_down(MouseButton::Left, move |_, _, cx| {
            cx.stop_propagation();
            on_activate(idx, cx);
        })
        .child(
            Icon::new(to_lucide_icon(entry.icon))
                .size(IconSize::Md)
                .color(icon_color),
        )
        .child(text_col)
        .child(right_slot)
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_i18n_keys_resolve_in_en_and_zh() {
        for locale in ["en", "zh-CN"] {
            assert_ne!(t!("palette.title", locale = locale), "palette.title");
            assert_ne!(
                t!("palette.placeholder", locale = locale),
                "palette.placeholder"
            );
            assert_ne!(
                t!("palette.empty.title", locale = locale),
                "palette.empty.title"
            );
            assert_ne!(
                t!("palette.action.send_to_agent", locale = locale),
                "palette.action.send_to_agent"
            );
            let one = t!("palette.result_count.one", locale = locale, count = 1);
            let many = t!("palette.result_count.other", locale = locale, count = 5);
            assert!(one.contains('1'), "one={one}");
            assert!(many.contains('5'), "many={many}");
            assert_ne!(t!("palette.kind.lut", locale = locale), "palette.kind.lut");
            assert_ne!(
                t!("palette.kind.transcript", locale = locale),
                "palette.kind.transcript"
            );
        }
    }

    #[test]
    fn visible_window_keeps_selection_in_range() {
        assert_eq!(visible_window(5, 3, 9), (0, 5));
        assert_eq!(visible_window(20, 0, 9), (0, 9));
        assert_eq!(visible_window(20, 19, 9), (11, 20));
        let (s, e) = visible_window(20, 10, 9);
        assert!(s <= 10 && 10 < e && e - s == 9);
    }
}
