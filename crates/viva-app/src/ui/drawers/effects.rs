//! Effects & Transitions drawer: virtualized catalog of all 328 `builtin.*@1` effects,
//! search bar (`gpui-component` Input with CJK IME), preset & category chips, hover preview hint,
//! click-to-apply, and drag-to-clip (`DraggedEffect`).

use std::rc::Rc;

use gpui::{
    AppContext as _, Context, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, ParentElement, Render, SharedString, Size, StatefulInteractiveElement, Styled,
    Window, div, size,
};
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_component::tooltip::Tooltip;
use gpui_component::v_virtual_list;
use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_effects::{EffectManifest, global_catalog};

use crate::ui::components::badge::{Badge, BadgeVariant, Chip};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::drawers::DraggedEffect;
use crate::ui::drawers::catalog::{
    EFFECT_FILTERS, EFFECT_QUICK_PRESETS, effect_category_i18n_key, effect_category_icon,
    effect_filter_i18n_key, effect_matches_query, localized_effect_title,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::{EffectFilter, VivaWorkbench};

struct EffectDragPreview {
    name: SharedString,
    icon: IconName,
}

impl Render for EffectDragPreview {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.viva_theme();
        div()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .px(t.spacing.sm)
            .py(t.spacing.xs)
            .rounded(t.radii.md)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(t.colors.accent)
            .shadow_md()
            .text_size(t.typography.label)
            .text_color(t.colors.text.primary)
            .child(Icon::new(self.icon).sm().color(t.colors.accent_text))
            .child(self.name.clone())
    }
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

fn render_effect_row(
    manifest: &EffectManifest,
    is_hovered: bool,
    theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    let fx_id = manifest.id.clone();
    let fx_id_apply = manifest.id.clone();
    let fx_id_btn = manifest.id.clone();
    let fx_id_hover = manifest.id.clone();
    let fx_id_tip = SharedString::from(manifest.id.clone());
    let cat_icon = effect_category_icon(manifest.category);
    let cat_label = t!(effect_category_i18n_key(manifest.category)).into_owned();
    let display_title = localized_effect_title(manifest);
    let drag_payload = DraggedEffect {
        effect_id: manifest.id.clone(),
        name: display_title.clone(),
    };
    let drag_icon = cat_icon;
    let icon_box = theme.spacing.xl + theme.spacing.xs;

    div()
        .id(SharedString::from(format!("drawer-fx-hover-{fx_id}")))
        .w_full()
        .px(theme.spacing.sm)
        .py(theme.spacing.xs * 0.5)
        .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
            if *hovered {
                if this.drawers_ui.effects_hovered_id.as_deref() != Some(fx_id_hover.as_str()) {
                    this.drawers_ui.effects_hovered_id = Some(fx_id_hover.clone());
                    cx.notify();
                }
            } else if this.drawers_ui.effects_hovered_id.as_deref() == Some(fx_id_hover.as_str()) {
                this.drawers_ui.effects_hovered_id = None;
                cx.notify();
            }
        }))
        .child(
            div()
                .id(SharedString::from(format!("drawer-fx-row-{fx_id}")))
                .w_full()
                .flex()
                .items_center()
                .gap(theme.spacing.sm)
                .px(theme.spacing.sm)
                .py(theme.spacing.xs)
                .rounded(theme.radii.md)
                .bg(if is_hovered {
                    theme.colors.bg.hover
                } else {
                    theme.colors.bg.elevated
                })
                .border_1()
                .border_color(if is_hovered {
                    theme.colors.border.strong
                } else {
                    theme.colors.border.subtle
                })
                .cursor(gpui::CursorStyle::OpenHand)
                .tooltip(move |window, cx| Tooltip::new(fx_id_tip.clone()).build(window, cx))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.apply_effect_to_selected(&fx_id_apply, cx);
                }))
                .on_drag(drag_payload, move |payload, _pos, _window, cx| {
                    cx.new(|_| EffectDragPreview {
                        name: SharedString::from(payload.name.clone()),
                        icon: drag_icon,
                    })
                })
                .child(
                    div()
                        .flex_shrink_0()
                        .w(icon_box)
                        .h(icon_box)
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.accent_muted)
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(lucide_icon(
                            cat_icon,
                            IconSize::Sm,
                            theme.colors.accent_text,
                        )),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.label)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(display_title)),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.tertiary)
                                .child(cat_label),
                        ),
                )
                .child(
                    IconButton::new(
                        SharedString::from(format!("drawer-fx-apply-{fx_id_btn}")),
                        CompIconName::Plus,
                    )
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("drawers.effects.apply").into_owned())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.apply_effect_to_selected(&fx_id_btn, cx);
                    })),
                ),
        )
        .into_any_element()
}

impl VivaWorkbench {
    fn ensure_effects_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.drawers_ui.effects_input.clone() {
            return existing;
        }
        let placeholder = t!("drawers.effects.search_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe(&input, |this, state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                let value = state.read(cx).value().to_string();
                this.drawers_ui.effects_search_query = value.clone();
                this.effect_search_query = value;
                cx.notify();
            }
        });
        self.drawers_ui.effects_input = Some(input.clone());
        self.drawers_ui.effects_input_sub = Some(sub);
        input
    }

    /// Renders the Effects & Transitions drawer.
    pub(crate) fn render_effects_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let input_entity = self.ensure_effects_search_input(window, cx);
        let theme = cx.viva_theme().clone();
        let catalog = global_catalog();
        let total = catalog.all().len();
        let active_filter = self.drawers_ui.effects_filter;
        let query = self.drawers_ui.effects_search_query.clone();
        let hovered_id = self.drawers_ui.effects_hovered_id.clone();
        let scroll_handle = self.drawers_ui.effects_scroll_handle.clone();

        let filtered_ids: Rc<Vec<String>> = Rc::new(
            catalog
                .all()
                .iter()
                .filter(|m| effect_matches_query(m, active_filter, &query))
                .map(|m| m.id.clone())
                .collect(),
        );
        let shown = filtered_ids.len();

        let header = PanelHeader::new(t!("drawers.effects.title").into_owned())
            .subtitle(t!("drawers.effects.match_count", shown = shown, total = total).into_owned())
            .icon(CompIconName::Sparkles);

        let search_bar = div()
            .key_context("EffectSearch")
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .pt(theme.spacing.sm)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .on_key_down(|ev: &KeyDownEvent, _, cx| {
                let mods = ev.keystroke.modifiers;
                if !(mods.platform && matches!(ev.keystroke.key.as_str(), "k" | "q" | "f")) {
                    cx.stop_propagation();
                }
            })
            .child(
                Input::new(&input_entity)
                    .prefix(lucide_icon(
                        IconName::Search,
                        IconSize::Sm,
                        theme.colors.text.tertiary,
                    ))
                    .cleanable(true),
            );

        let mut filter_row = div()
            .id("drawer-fx-filter-scroll")
            .flex_shrink_0()
            .w_full()
            .overflow_x_scroll()
            .flex()
            .flex_nowrap()
            .items_center()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.sm)
            .border_b_1()
            .border_color(theme.colors.border.subtle);
        for &f in EFFECT_FILTERS {
            let active = active_filter == f;
            filter_row = filter_row.child(
                Chip::new(
                    SharedString::from(format!("drawer-fx-filter-{f:?}")),
                    t!(effect_filter_i18n_key(f)).into_owned(),
                )
                .selected(active)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.drawers_ui.effects_filter = f;
                    this.effect_filter = f;
                    cx.notify();
                })),
            );
        }

        let list_body: gpui::AnyElement = if shown == 0 {
            let input_for_reset = input_entity.clone();
            let mut suggestions = div()
                .flex()
                .flex_wrap()
                .justify_center()
                .gap(theme.spacing.xs);
            for &(label_key, kw) in EFFECT_QUICK_PRESETS {
                let kw_owned = kw.to_string();
                let input_clone = input_entity.clone();
                suggestions = suggestions.child(
                    Chip::new(
                        SharedString::from(format!("drawer-fx-suggest-{kw}")),
                        t!(label_key).into_owned(),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.drawers_ui.effects_filter = EffectFilter::All;
                        this.effect_filter = EffectFilter::All;
                        this.drawers_ui.effects_search_query = kw_owned.clone();
                        this.effect_search_query = kw_owned.clone();
                        input_clone.update(cx, |s, cx| s.set_value(kw_owned.clone(), window, cx));
                        cx.notify();
                    })),
                );
            }
            EmptyState::new(t!("drawers.effects.empty_title").into_owned())
                .icon(CompIconName::Search)
                .description(t!("drawers.effects.empty_description").into_owned())
                .compact(true)
                .action(
                    Button::new("drawer-fx-reset-filters")
                        .label(t!("drawers.effects.reset_filters").into_owned())
                        .variant(ButtonVariant::Secondary)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.drawers_ui.effects_filter = EffectFilter::All;
                            this.effect_filter = EffectFilter::All;
                            this.drawers_ui.effects_search_query.clear();
                            this.effect_search_query.clear();
                            input_for_reset.update(cx, |s, cx| {
                                s.set_value(String::new(), window, cx);
                            });
                            cx.notify();
                        })),
                )
                .action(suggestions)
                .into_any_element()
        } else {
            let row_h = theme.spacing.xxl + theme.spacing.xl;
            let sizes: Rc<Vec<Size<gpui::Pixels>>> =
                Rc::new(vec![size(gpui::Pixels::ZERO, row_h); shown]);
            let ids_for_list = Rc::clone(&filtered_ids);
            let theme_for_list = theme.clone();
            v_virtual_list(
                cx.entity(),
                "drawer-effects-vlist",
                sizes,
                move |this, range, _window, cx| {
                    let catalog = global_catalog();
                    range
                        .filter_map(|idx| {
                            let id = ids_for_list.get(idx)?;
                            let manifest = catalog.get(id)?;
                            let is_hovered =
                                this.drawers_ui.effects_hovered_id.as_deref() == Some(id.as_str());
                            Some(render_effect_row(manifest, is_hovered, &theme_for_list, cx))
                        })
                        .collect()
                },
            )
            .track_scroll(&scroll_handle)
            .flex_1()
            .into_any_element()
        };

        let preview_hint = if let Some(ref id) = hovered_id
            && let Some(m) = catalog.get(id)
        {
            let cat_label = t!(effect_category_i18n_key(m.category)).into_owned();
            div()
                .flex_shrink_0()
                .p(theme.spacing.sm)
                .bg(theme.colors.bg.panel)
                .border_t_1()
                .border_color(theme.colors.border.subtle)
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(theme.spacing.xs)
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.label)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(localized_effect_title(m))),
                        )
                        .child(Badge::new(cat_label).variant(BadgeVariant::Accent)),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(m.summary.clone())),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.sm)
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(
                            t!(
                                "drawers.effects.preview_hint_params",
                                count = m.params.len()
                            )
                            .into_owned(),
                        )
                        .child(SharedString::from(m.apple_backend.clone())),
                )
        } else {
            div()
                .flex_shrink_0()
                .px(theme.spacing.sm)
                .py(theme.spacing.xs)
                .bg(theme.colors.bg.panel)
                .border_t_1()
                .border_color(theme.colors.border.subtle)
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .child(lucide_icon(
                    IconName::Info,
                    IconSize::Sm,
                    theme.colors.text.tertiary,
                ))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(t!("drawers.effects.preview_hint_idle").into_owned()),
                )
        };

        div()
            .id("drawer-effects-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .child(header)
            .child(search_bar)
            .child(filter_row)
            .child(list_body)
            .child(preview_hint)
    }
}
