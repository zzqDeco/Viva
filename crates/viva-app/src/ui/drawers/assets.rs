//! Assets drawer (`Media library`): list/grid toggle, virtualized rows, native import,
//! external file drag-and-drop import, and drag-to-timeline payloads.

use std::path::PathBuf;
use std::rc::Rc;

use gpui::{
    AppContext as _, Context, ExternalPaths, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, ParentElement, Render, SharedString, Size,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, size,
};
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_component::v_virtual_list;
use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_coreai::MediaAssetEntry;

use crate::browser_view::import_local_media_file;
use crate::ui::components::badge::{Badge, BadgeVariant};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::drawers::DraggedAsset;
use crate::ui::drawers::catalog::{
    AssetKind, AssetViewMode, asset_matches_query, classify_asset_kind, format_duration_compact,
    is_supported_media_file,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

/// Minimal drag ghost shown while dragging an asset from the drawer toward the timeline.
struct AssetDragPreview {
    label: SharedString,
    icon: IconName,
}

impl Render for AssetDragPreview {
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
            .child(self.label.clone())
    }
}

fn asset_kind_color(kind: AssetKind, theme: &VivaTheme) -> gpui::Hsla {
    match kind {
        AssetKind::Video => theme.colors.track.video,
        AssetKind::Audio => theme.colors.track.audio,
        AssetKind::Image => theme.colors.track.text,
    }
}

fn asset_meta_text(asset: &MediaAssetEntry, kind: AssetKind) -> String {
    let dur = format_duration_compact(asset.duration_sec);
    match kind {
        AssetKind::Audio => t!("drawers.assets.meta_audio", duration = dur).into_owned(),
        AssetKind::Video | AssetKind::Image => t!(
            "drawers.assets.meta_detail",
            duration = dur,
            width = asset.width.unwrap_or(1920),
            height = asset.height.unwrap_or(1080)
        )
        .into_owned(),
    }
}

fn asset_count_label(count: usize) -> String {
    if count == 1 {
        t!("drawers.assets.count.one", count = count).into_owned()
    } else {
        t!("drawers.assets.count.other", count = count).into_owned()
    }
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

fn render_asset_list_row(
    asset: &MediaAssetEntry,
    theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
    let accent = asset_kind_color(kind, theme);
    let aid = asset.asset_id.clone();
    let aid_for_btn = asset.asset_id.clone();
    let display_name = SharedString::from(asset.display_name.clone());
    let drag_payload = DraggedAsset {
        asset_id: asset.asset_id.clone(),
        display_name: asset.display_name.clone(),
        media_path: asset.media_path.clone(),
        duration_sec: asset.duration_sec,
    };
    let drag_icon = kind.icon();
    let word_count = asset.words.len();
    let span_count = asset.analyzed_spans.len();
    let meta = asset_meta_text(asset, kind);
    let tile_size = theme.spacing.xxl;

    div()
        .w_full()
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .child(
            div()
                .id(SharedString::from(format!("drawer-asset-row-{aid}")))
                .w_full()
                .flex()
                .items_center()
                .gap(theme.spacing.sm)
                .p(theme.spacing.sm)
                .rounded(theme.radii.md)
                .bg(theme.colors.bg.elevated)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .hover(|s| {
                    s.bg(theme.colors.bg.hover)
                        .border_color(theme.colors.border.strong)
                })
                .cursor(gpui::CursorStyle::OpenHand)
                .on_drag(drag_payload, move |payload, _pos, _window, cx| {
                    cx.new(|_| AssetDragPreview {
                        label: SharedString::from(payload.display_name.clone()),
                        icon: drag_icon,
                    })
                })
                .child(
                    div()
                        .flex_shrink_0()
                        .w(tile_size)
                        .h(tile_size)
                        .rounded(theme.radii.sm)
                        .bg(accent.opacity(0.14))
                        .border_1()
                        .border_color(accent.opacity(0.35))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(lucide_icon(kind.icon(), IconSize::Md, accent)),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs * 0.5)
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.label)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.colors.text.primary)
                                .child(display_name),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(theme.spacing.xs * 0.5)
                                .child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(theme.typography.caption)
                                        .text_color(theme.colors.text.secondary)
                                        .child(meta),
                                )
                                .when(word_count > 0 || span_count > 0, |this| {
                                    this.child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .flex_wrap()
                                            .gap(theme.spacing.xs)
                                            .when(word_count > 0, |el| {
                                                el.child(
                                                    Badge::new(
                                                        t!(
                                                            "drawers.assets.meta_words",
                                                            count = word_count
                                                        )
                                                        .into_owned(),
                                                    )
                                                    .variant(BadgeVariant::Neutral),
                                                )
                                            })
                                            .when(span_count > 0, |el| {
                                                el.child(
                                                    Badge::new(
                                                        t!(
                                                            "drawers.assets.meta_layers",
                                                            count = span_count
                                                        )
                                                        .into_owned(),
                                                    )
                                                    .variant(BadgeVariant::Info),
                                                )
                                            }),
                                    )
                                }),
                        ),
                )
                .child(
                    IconButton::new(
                        SharedString::from(format!("drawer-asset-add-{aid_for_btn}")),
                        CompIconName::Plus,
                    )
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("drawers.assets.add_to_timeline").into_owned())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.append_existing_asset_to_timeline(&aid_for_btn, cx);
                    })),
                ),
        )
        .into_any_element()
}

fn render_asset_grid_card(
    asset: &MediaAssetEntry,
    theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
    let accent = asset_kind_color(kind, theme);
    let aid = asset.asset_id.clone();
    let aid_for_btn = asset.asset_id.clone();
    let display_name = SharedString::from(asset.display_name.clone());
    let dur = format_duration_compact(asset.duration_sec);
    let drag_payload = DraggedAsset {
        asset_id: asset.asset_id.clone(),
        display_name: asset.display_name.clone(),
        media_path: asset.media_path.clone(),
        duration_sec: asset.duration_sec,
    };
    let drag_icon = kind.icon();
    let thumb_h = theme.spacing.xxl * 2.0 + theme.spacing.sm;

    div()
        .id(SharedString::from(format!("drawer-asset-card-{aid}")))
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .p(theme.spacing.sm)
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.elevated)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .hover(|s| {
            s.bg(theme.colors.bg.hover)
                .border_color(theme.colors.border.strong)
        })
        .cursor(gpui::CursorStyle::OpenHand)
        .on_drag(drag_payload, move |payload, _pos, _window, cx| {
            cx.new(|_| AssetDragPreview {
                label: SharedString::from(payload.display_name.clone()),
                icon: drag_icon,
            })
        })
        .child(
            div()
                .relative()
                .w_full()
                .h(thumb_h)
                .rounded(theme.radii.sm)
                .bg(accent.opacity(0.14))
                .border_1()
                .border_color(accent.opacity(0.3))
                .flex()
                .items_center()
                .justify_center()
                .child(lucide_icon(kind.icon(), IconSize::Lg, accent))
                .child(
                    div()
                        .absolute()
                        .bottom(theme.spacing.xs)
                        .right(theme.spacing.xs)
                        .px(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.bg.window.opacity(0.85))
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.primary)
                        .child(dur),
                ),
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
                        .truncate()
                        .text_size(theme.typography.label)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text.primary)
                        .child(display_name),
                )
                .child(
                    IconButton::new(
                        SharedString::from(format!("drawer-asset-grid-add-{aid_for_btn}")),
                        CompIconName::Plus,
                    )
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("drawers.assets.add_to_timeline").into_owned())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.append_existing_asset_to_timeline(&aid_for_btn, cx);
                    })),
                ),
        )
        .into_any_element()
}

impl VivaWorkbench {
    /// Imports files dropped from Finder (`ExternalPaths`) into the project media library.
    pub(crate) fn import_external_media_paths(
        &mut self,
        paths: &[PathBuf],
        cx: &mut Context<Self>,
    ) {
        let supported: Vec<&PathBuf> = paths
            .iter()
            .filter(|p| p.is_file() && is_supported_media_file(p))
            .collect();
        if supported.is_empty() {
            self.status_banner = t!("drawers.assets.import_unsupported").into_owned();
            cx.notify();
            return;
        }

        let mut last_imported: Option<(String, String)> = None;
        for path in supported {
            match import_local_media_file(
                &self.workspace.root,
                &mut self.doc,
                &mut self.media_map,
                path,
            ) {
                Ok(info) => {
                    self.selected_clip_id = Some(info.clip_id.clone());
                    last_imported = Some((info.display_name, info.clip_id));
                }
                Err(err) => {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("media");
                    self.status_banner =
                        t!("drawers.assets.import_failed", name = name, error = err).into_owned();
                }
            }
        }

        if let Some((display_name, _clip_id)) = last_imported {
            self.status_banner =
                t!("drawers.assets.import_success", name = display_name).into_owned();
            self.commit_doc(&self.status_banner.clone());
            self.refresh_missing_waveforms(cx);
        }
        cx.notify();
    }

    fn ensure_assets_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.drawers_ui.assets_input.clone() {
            return existing;
        }
        let placeholder = t!("drawers.assets.search_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe(&input, |this, state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.drawers_ui.assets_search_query = state.read(cx).value().to_string();
                cx.notify();
            }
        });
        self.drawers_ui.assets_input = Some(input.clone());
        self.drawers_ui.assets_input_sub = Some(sub);
        input
    }

    /// Renders the Assets drawer (`Media library`).
    pub(crate) fn render_assets_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let input_entity = self.ensure_assets_search_input(window, cx);
        let theme = cx.viva_theme().clone();
        let asset_count = self.media_map.assets.len();
        let query = self.drawers_ui.assets_search_query.clone();
        let filtered_keys: Rc<Vec<String>> = Rc::new(
            self.media_map
                .assets
                .iter()
                .filter(|(_, asset)| asset_matches_query(asset, &query))
                .map(|(k, _)| k.clone())
                .collect(),
        );
        let shown_count = filtered_keys.len();
        let view_mode = self.drawers_ui.asset_view_mode;
        let is_drag_over = self.drawers_ui.asset_drag_over;
        let scroll_handle = self.drawers_ui.assets_scroll_handle.clone();

        let subtitle = if query.trim().is_empty() {
            asset_count_label(asset_count)
        } else {
            t!(
                "drawers.assets.match_count",
                shown = shown_count,
                total = asset_count
            )
            .into_owned()
        };

        let header = PanelHeader::new(t!("drawers.assets.title").into_owned())
            .subtitle(subtitle)
            .icon(CompIconName::Folder)
            .action(
                IconButton::new("drawer-assets-view-list", CompIconName::LayoutList)
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .selected(view_mode == AssetViewMode::List)
                    .tooltip(t!("drawers.assets.view_list").into_owned())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.asset_view_mode = AssetViewMode::List;
                        cx.notify();
                    })),
            )
            .action(
                IconButton::new("drawer-assets-view-grid", CompIconName::LayoutGrid)
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .selected(view_mode == AssetViewMode::Grid)
                    .tooltip(t!("drawers.assets.view_grid").into_owned())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.asset_view_mode = AssetViewMode::Grid;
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

        let toolbar = div()
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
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
                            .min_w_0()
                            .truncate()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(t!("drawers.assets.drag_hint").into_owned()),
                    ),
            )
            .child(
                Button::new("drawer-assets-import")
                    .label(t!("drawers.assets.import").into_owned())
                    .icon(CompIconName::Upload)
                    .variant(ButtonVariant::Primary)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.trigger_local_media_import(cx);
                    })),
            );

        let body: gpui::AnyElement = if asset_count == 0 {
            div()
                .flex_1()
                .w_full()
                .p(theme.spacing.md)
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex_1()
                        .w_full()
                        .rounded(theme.radii.lg)
                        .border_1()
                        .border_dashed()
                        .border_color(if is_drag_over {
                            theme.colors.accent
                        } else {
                            theme.colors.border.strong
                        })
                        .bg(if is_drag_over {
                            theme.colors.accent_muted
                        } else {
                            theme.colors.bg.canvas
                        })
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            EmptyState::new(if is_drag_over {
                                t!("drawers.assets.drop_active").into_owned()
                            } else {
                                t!("drawers.assets.empty_title").into_owned()
                            })
                            .icon(CompIconName::FolderOpen)
                            .description(t!("drawers.assets.empty_description").into_owned())
                            .compact(true)
                            .action(
                                Button::new("drawer-assets-empty-import")
                                    .label(t!("drawers.assets.import").into_owned())
                                    .icon(CompIconName::Upload)
                                    .variant(ButtonVariant::Primary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.trigger_local_media_import(cx);
                                    })),
                            ),
                        ),
                )
                .into_any_element()
        } else if shown_count == 0 {
            let input_for_clear = input_entity.clone();
            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(search_bar)
                .child(toolbar)
                .child(
                    EmptyState::new(t!("drawers.assets.no_matches_title").into_owned())
                        .icon(CompIconName::Search)
                        .description(t!("drawers.assets.no_matches_description").into_owned())
                        .compact(true)
                        .action(
                            Button::new("drawer-assets-clear-search")
                                .label(t!("drawers.assets.clear_search").into_owned())
                                .variant(ButtonVariant::Secondary)
                                .size(ButtonSize::Sm)
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.drawers_ui.assets_search_query.clear();
                                    input_for_clear.update(cx, |s, cx| {
                                        s.set_value(String::new(), window, cx);
                                    });
                                    cx.notify();
                                })),
                        ),
                )
                .into_any_element()
        } else {
            let list_el: gpui::AnyElement = match view_mode {
                AssetViewMode::List => {
                    let row_h = theme.spacing.xxl * 2.0 + theme.spacing.xl;
                    let sizes: Rc<Vec<Size<gpui::Pixels>>> =
                        Rc::new(vec![size(gpui::Pixels::ZERO, row_h); shown_count]);
                    let keys_for_list = Rc::clone(&filtered_keys);
                    let theme_for_row = theme.clone();
                    v_virtual_list(
                        cx.entity(),
                        "drawer-assets-vlist",
                        sizes,
                        move |this, range, _window, cx| {
                            range
                                .filter_map(|idx| {
                                    let key = keys_for_list.get(idx)?;
                                    let asset = this.media_map.assets.get(key)?.clone();
                                    Some(render_asset_list_row(&asset, &theme_for_row, cx))
                                })
                                .collect()
                        },
                    )
                    .track_scroll(&scroll_handle)
                    .flex_1()
                    .into_any_element()
                }
                AssetViewMode::Grid => {
                    let row_count = shown_count.div_ceil(2);
                    let row_h = theme.spacing.xxl * 4.0 + theme.spacing.md;
                    let sizes: Rc<Vec<Size<gpui::Pixels>>> =
                        Rc::new(vec![size(gpui::Pixels::ZERO, row_h); row_count]);
                    let keys_for_grid = Rc::clone(&filtered_keys);
                    let theme_for_grid = theme.clone();
                    v_virtual_list(
                        cx.entity(),
                        "drawer-assets-vgrid",
                        sizes,
                        move |this, range, _window, cx| {
                            range
                                .map(|row_idx| {
                                    let left_idx = row_idx * 2;
                                    let right_idx = left_idx + 1;
                                    let left = keys_for_grid
                                        .get(left_idx)
                                        .and_then(|k| this.media_map.assets.get(k))
                                        .cloned();
                                    let right = keys_for_grid
                                        .get(right_idx)
                                        .and_then(|k| this.media_map.assets.get(k))
                                        .cloned();
                                    div()
                                        .w_full()
                                        .px(theme_for_grid.spacing.sm)
                                        .py(theme_for_grid.spacing.xs)
                                        .flex()
                                        .gap(theme_for_grid.spacing.sm)
                                        .when_some(left, |el, a| {
                                            el.child(render_asset_grid_card(
                                                &a,
                                                &theme_for_grid,
                                                cx,
                                            ))
                                        })
                                        .child(match right {
                                            Some(a) => {
                                                render_asset_grid_card(&a, &theme_for_grid, cx)
                                            }
                                            None => div().flex_1().into_any_element(),
                                        })
                                        .into_any_element()
                                })
                                .collect()
                        },
                    )
                    .track_scroll(&scroll_handle)
                    .flex_1()
                    .into_any_element()
                }
            };

            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(search_bar)
                .child(toolbar)
                .child(list_el)
                .when(is_drag_over, |el| {
                    el.border_2().border_color(theme.colors.accent)
                })
                .into_any_element()
        };

        div()
            .id("drawer-assets-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .can_drop(|value, _, _| value.is::<ExternalPaths>())
            .on_drag_move::<ExternalPaths>(cx.listener(|this, _ev, _window, cx| {
                if !this.drawers_ui.asset_drag_over {
                    this.drawers_ui.asset_drag_over = true;
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|this, _ev, _window, cx| {
                if this.drawers_ui.asset_drag_over {
                    this.drawers_ui.asset_drag_over = false;
                    cx.notify();
                }
            }))
            .on_drop::<ExternalPaths>(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.drawers_ui.asset_drag_over = false;
                this.import_external_media_paths(&paths.0, cx);
            }))
            .child(header)
            .child(body)
    }
}
