//! AI Tools drawer: creator-friendly CoreAI capabilities grouped by task, hardware availability
//! status badges, virtualized rows, and inline `TaskProgress` with cancel.

use std::collections::HashSet;
use std::rc::Rc;

use gpui::{
    AppContext as _, Context, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, ParentElement, SharedString, Size, Styled, Window, div,
    prelude::FluentBuilder as _, size,
};
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_component::v_virtual_list;
use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_coreai::{CoreAiCapability, global_model_catalog};

use crate::browser_view::group_coreai_panel_operators;
use crate::ui::components::badge::{Badge, BadgeVariant, Chip};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::components::task_progress::TaskProgress;
use crate::ui::drawers::catalog::{
    AI_GROUP_FILTERS, AiToolAvailability, ai_capability_i18n_key, ai_capability_icon,
    ai_group_i18n_key, ai_operator_matches_query, check_operator_availability,
    localized_operator_copy,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

#[derive(Clone)]
enum AiRowItem {
    Header { cap: CoreAiCapability, count: usize },
    Operator { id: String, alias_count: usize },
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

fn render_ai_row(
    item: &AiRowItem,
    theme: &VivaTheme,
    this: &VivaWorkbench,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    match item {
        AiRowItem::Header { cap, count } => div()
            .w_full()
            .px(theme.spacing.sm)
            .pt(theme.spacing.sm)
            .pb(theme.spacing.xs)
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_size(theme.typography.caption)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme.colors.text.secondary)
                    .child(t!(ai_capability_i18n_key(*cap)).into_owned()),
            )
            .child(Badge::new(format!("{count}")).variant(BadgeVariant::Neutral))
            .into_any_element(),

        AiRowItem::Operator { id, alias_count } => {
            let catalog = global_model_catalog();
            let Some(spec) = catalog.get(id) else {
                return div().into_any_element();
            };
            let (title, description) = localized_operator_copy(spec);
            let availability = check_operator_availability(spec, this.hardware.as_ref());
            let is_running = this.active_coreai_model.as_deref() == Some(id.as_str());
            let is_busy = this.background_job_busy || this.active_coreai_model.is_some();
            let can_run = availability == AiToolAvailability::Ready && !is_busy;
            let mid_for_run = id.clone();
            let status_badge = if is_running {
                Badge::new(t!("drawers.ai.status_running").into_owned())
                    .variant(BadgeVariant::Accent)
                    .dot(true)
            } else {
                match availability {
                    AiToolAvailability::Ready => {
                        Badge::new(t!("drawers.ai.status_ready").into_owned())
                            .variant(BadgeVariant::Success)
                            .dot(true)
                    }
                    AiToolAvailability::Unavailable => {
                        Badge::new(t!("drawers.ai.status_unavailable").into_owned())
                            .variant(BadgeVariant::Warning)
                            .dot(true)
                    }
                }
            };
            let icon_box = theme.spacing.xl + theme.spacing.xs;

            div()
                .id(SharedString::from(format!("drawer-ai-op-{id}")))
                .w_full()
                .px(theme.spacing.sm)
                .py(theme.spacing.xs * 0.5)
                .child(
                    div()
                        .w_full()
                        .p(theme.spacing.sm)
                        .rounded(theme.radii.md)
                        .bg(if is_running {
                            theme.colors.accent_muted
                        } else {
                            theme.colors.bg.elevated
                        })
                        .border_1()
                        .border_color(if is_running {
                            theme.colors.accent
                        } else {
                            theme.colors.border.subtle
                        })
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs)
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(theme.spacing.sm)
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .items_center()
                                        .gap(theme.spacing.sm)
                                        .child(
                                            div()
                                                .flex_shrink_0()
                                                .w(icon_box)
                                                .h(icon_box)
                                                .rounded(theme.radii.sm)
                                                .bg(theme.colors.bg.panel)
                                                .border_1()
                                                .border_color(theme.colors.border.subtle)
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .child(lucide_icon(
                                                    ai_capability_icon(spec.capability),
                                                    IconSize::Sm,
                                                    theme.colors.accent_text,
                                                )),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_w_0()
                                                .truncate()
                                                .text_size(theme.typography.label)
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.colors.text.primary)
                                                .child(title),
                                        ),
                                )
                                .child(status_badge),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.secondary)
                                .child(description),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(theme.spacing.xs)
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .items_center()
                                        .gap(theme.spacing.xs)
                                        .when(spec.is_legacy_alias, |el| {
                                            el.child(
                                                Badge::new(
                                                    t!("drawers.ai.badge_compat").into_owned(),
                                                )
                                                .variant(BadgeVariant::Neutral),
                                            )
                                        })
                                        .when(!spec.is_legacy_alias && *alias_count > 0, |el| {
                                            el.child(
                                                Badge::new(
                                                    t!(
                                                        "drawers.ai.badge_more",
                                                        count = *alias_count
                                                    )
                                                    .into_owned(),
                                                )
                                                .variant(BadgeVariant::Outline),
                                            )
                                        })
                                        .child(
                                            div()
                                                .min_w_0()
                                                .truncate()
                                                .text_size(theme.typography.caption)
                                                .text_color(theme.colors.text.tertiary)
                                                .child(SharedString::from(
                                                    spec.apple_framework.clone(),
                                                )),
                                        ),
                                )
                                .child(
                                    Button::new(SharedString::from(format!(
                                        "drawer-ai-run-{mid_for_run}"
                                    )))
                                    .label(t!("drawers.ai.run").into_owned())
                                    .size(ButtonSize::Sm)
                                    .variant(if is_running {
                                        ButtonVariant::Primary
                                    } else {
                                        ButtonVariant::Secondary
                                    })
                                    .loading(is_running)
                                    .disabled(!can_run)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.drawers_ui.ai_started_at =
                                            Some(std::time::Instant::now());
                                        this.run_coreai_demo(mid_for_run.clone(), cx);
                                    })),
                                ),
                        ),
                )
                .into_any_element()
        }
    }
}

impl VivaWorkbench {
    fn ensure_ai_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.drawers_ui.ai_input.clone() {
            return existing;
        }
        let placeholder = t!("drawers.ai.search_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe(&input, |this, state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.drawers_ui.ai_search_query = state.read(cx).value().to_string();
                cx.notify();
            }
        });
        self.drawers_ui.ai_input = Some(input.clone());
        self.drawers_ui.ai_input_sub = Some(sub);
        input
    }

    /// Renders the AI Tools drawer (`CoreAI` operators in creator-friendly language).
    pub(crate) fn render_ai_models_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let input_entity = self.ensure_ai_search_input(window, cx);
        let theme = cx.viva_theme().clone();
        let catalog = global_model_catalog();
        let group_filter = self.drawers_ui.ai_group_filter;
        let show_legacy = self.drawers_ui.ai_show_legacy_aliases;
        let query = self.drawers_ui.ai_search_query.clone();
        let scroll_handle = self.drawers_ui.ai_scroll_handle.clone();

        let primary_ids: HashSet<&str> = catalog
            .primary_operators()
            .iter()
            .filter(|s| !s.is_legacy_alias)
            .map(|s| s.id.as_str())
            .collect();
        let extra_legacy_count = catalog
            .all()
            .iter()
            .filter(|s| !primary_ids.contains(s.id.as_str()))
            .count();

        let grouped = group_coreai_panel_operators(catalog, group_filter, show_legacy);
        let mut flat_rows: Vec<AiRowItem> = Vec::new();
        for group in grouped {
            let matching: Vec<_> = group
                .models
                .into_iter()
                .filter(|(spec, _)| ai_operator_matches_query(spec, &query))
                .collect();
            if let Some((first_spec, _)) = matching.first() {
                flat_rows.push(AiRowItem::Header {
                    cap: first_spec.capability,
                    count: matching.len(),
                });
            }
            for (spec, alias_count) in matching {
                flat_rows.push(AiRowItem::Operator {
                    id: spec.id.clone(),
                    alias_count,
                });
            }
        }

        let toggle_label = if show_legacy {
            t!("drawers.ai.show_primary").into_owned()
        } else {
            t!("drawers.ai.show_more", count = extra_legacy_count).into_owned()
        };

        let header = PanelHeader::new(t!("drawers.ai.title").into_owned())
            .subtitle(t!("drawers.ai.subtitle").into_owned())
            .icon(CompIconName::WandSparkles)
            .action(
                Button::new("drawer-ai-toggle-legacy")
                    .label(toggle_label)
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.ai_show_legacy_aliases =
                            !this.drawers_ui.ai_show_legacy_aliases;
                        this.show_legacy_coreai_aliases = this.drawers_ui.ai_show_legacy_aliases;
                        cx.notify();
                    })),
            );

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
            .flex_shrink_0()
            .flex()
            .flex_wrap()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.sm)
            .border_b_1()
            .border_color(theme.colors.border.subtle);
        for &gf in AI_GROUP_FILTERS {
            let active = group_filter == gf;
            filter_row = filter_row.child(
                Chip::new(
                    SharedString::from(format!("drawer-ai-group-{gf:?}")),
                    t!(ai_group_i18n_key(gf)).into_owned(),
                )
                .selected(active)
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.drawers_ui.ai_group_filter = gf;
                    this.coreai_group_filter = gf;
                    cx.notify();
                })),
            );
        }

        let progress_banner = self.active_coreai_model.clone().map(|active_id| {
            let active_name = catalog
                .get(&active_id)
                .map(|s| localized_operator_copy(s).0)
                .unwrap_or_else(|| active_id.clone());
            let name_for_cancel = active_name.clone();
            div()
                .flex_shrink_0()
                .p(theme.spacing.sm)
                .border_b_1()
                .border_color(theme.colors.border.subtle)
                .child(
                    TaskProgress::new(
                        "drawer-ai-task-progress",
                        t!("drawers.ai.running_stage", name = active_name).into_owned(),
                    )
                    .indeterminate()
                    .compact(true)
                    .on_cancel(cx.listener(move |this, _, _, cx| {
                        this.drawers_ui.ai_cancelled_model_id = Some(active_id.clone());
                        this.active_coreai_model = None;
                        this.background_job_busy = false;
                        this.status_banner =
                            t!("drawers.ai.cancelled", name = name_for_cancel).into_owned();
                        cx.notify();
                    })),
                )
        });

        let list_body: gpui::AnyElement = if flat_rows.is_empty() {
            if !query.trim().is_empty() {
                let input_for_clear = input_entity.clone();
                EmptyState::new(t!("drawers.ai.no_matches").into_owned())
                    .icon(CompIconName::Search)
                    .compact(true)
                    .action(
                        Button::new("drawer-ai-clear-search")
                            .label(t!("drawers.ai.clear_search").into_owned())
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.drawers_ui.ai_search_query.clear();
                                input_for_clear.update(cx, |s, cx| {
                                    s.set_value(String::new(), window, cx);
                                });
                                cx.notify();
                            })),
                    )
                    .into_any_element()
            } else {
                EmptyState::new(t!("drawers.ai.no_tools").into_owned())
                    .icon(CompIconName::Sparkles)
                    .compact(true)
                    .into_any_element()
            }
        } else {
            let header_h = theme.spacing.xl + theme.spacing.xs;
            let op_h = theme.spacing.xxl * 4.0;
            let item_sizes: Rc<Vec<Size<gpui::Pixels>>> = Rc::new(
                flat_rows
                    .iter()
                    .map(|row| match row {
                        AiRowItem::Header { .. } => size(gpui::Pixels::ZERO, header_h),
                        AiRowItem::Operator { .. } => size(gpui::Pixels::ZERO, op_h),
                    })
                    .collect(),
            );
            let rows_rc = Rc::new(flat_rows);
            let theme_for_list = theme.clone();
            v_virtual_list(
                cx.entity(),
                "drawer-ai-vlist",
                item_sizes,
                move |this, range, _window, cx| {
                    range
                        .filter_map(|idx| {
                            let row = rows_rc.get(idx)?;
                            Some(render_ai_row(row, &theme_for_list, this, cx))
                        })
                        .collect()
                },
            )
            .track_scroll(&scroll_handle)
            .flex_1()
            .into_any_element()
        };

        div()
            .id("drawer-ai-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .child(header)
            .child(search_bar)
            .child(filter_row)
            .when_some(progress_banner, |el, banner| el.child(banner))
            .child(list_body)
    }
}
