//! Canvas bottom panel: collapsible `Timeline ⇄ Transcript` switcher with simplified strip.

pub mod state;
pub mod style;

pub use state::{
    BottomPanelTab, ResolvedWordSelection, TimelineUiState, TrackColorCategory,
    TranscriptWordSelection, change_kind_for_clip, find_clip_for_time_span, normalized_span,
    regions_for_track, total_change_region_count, total_clip_count,
};

use gpui::{ClickEvent, Context, ExternalPaths, Window, div, prelude::*, px};
use rust_i18n::t;

use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, IconButton, IconName, SegmentItem, SegmentedControl,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use style::PANEL_HEADER_HEIGHT_PX;

impl VivaWorkbench {
    /// Returns whether the canvas bottom area is currently expanded (`false` = slim strip).
    pub(crate) fn is_bottom_panel_expanded(&self) -> bool {
        self.shell.layout.bottom_expanded
    }

    /// Toggles the canvas bottom area between slim collapsed strip and full multi-track/transcript view.
    pub(crate) fn toggle_bottom_panel_expanded(&mut self, cx: &mut Context<Self>) {
        let next = !self.shell.layout.bottom_expanded;
        self.shell.layout.bottom_expanded = next;
        self.timeline_ui.expanded = next;
        self.shell.layout.save_default();
        cx.notify();
    }

    /// Unified canvas bottom slot mounted by `AppShell`.
    ///
    /// Renders a compact header bar with the `SegmentedControl` (`Timeline ⇄ Transcript`),
    /// optional assistant change-highlight toggle pill, and expand/collapse toggle. When
    /// collapsed (default for creators), displays a slim simplified overview strip; when
    /// expanded, renders the full interactive multi-track timeline or word-level transcript editor.
    pub(crate) fn render_bottom_panel(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let expanded = self.is_bottom_panel_expanded();
        let active_tab = self.timeline_ui.active_tab;
        let change_count = total_change_region_count(self.latest_change_highlight());

        let header = render_bottom_panel_header(
            &theme,
            active_tab,
            expanded,
            change_count,
            self.timeline_ui.show_change_highlights,
            cx,
        );

        let body = if expanded {
            match active_tab {
                BottomPanelTab::Timeline => div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_hidden()
                    .child(self.render_timeline_panel(cx))
                    .into_any_element(),
                BottomPanelTab::Transcript => div()
                    .id("transcript-expanded-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .child(self.render_transcript_tab(cx))
                    .into_any_element(),
            }
        } else {
            match active_tab {
                BottomPanelTab::Timeline => {
                    self.render_simplified_timeline_strip(cx).into_any_element()
                }
                BottomPanelTab::Transcript => self
                    .render_transcript_collapsed_strip(cx)
                    .into_any_element(),
            }
        };

        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;

        div()
            .id("canvas-bottom-panel")
            .w_full()
            .h_full()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.panel)
            .border_t_1()
            .border_color(theme.colors.border.subtle)
            .drag_over::<ExternalPaths>(move |s, _, _, _| s.bg(accent_muted).border_color(accent))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                let valid_paths: Vec<std::path::PathBuf> = paths
                    .paths()
                    .iter()
                    .filter(|p| crate::ui::drawers::is_supported_media_file(p))
                    .cloned()
                    .collect();
                if valid_paths.is_empty() {
                    this.status_banner = t!("timeline.status.import_unsupported").into_owned();
                    cx.notify();
                } else {
                    this.import_external_paths(&valid_paths, cx);
                }
            }))
            .child(header)
            .child(body)
    }
}

fn render_bottom_panel_header(
    theme: &VivaTheme,
    active_tab: BottomPanelTab,
    expanded: bool,
    change_count: usize,
    show_changes: bool,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::Div {
    let items = vec![
        SegmentItem::new(t!("timeline.tab.timeline").into_owned()).icon(IconName::PanelBottom),
        SegmentItem::new(t!("timeline.tab.transcript").into_owned()).icon(IconName::FileText),
    ];
    let weak_tab = cx.entity().downgrade();
    let tab_switch = SegmentedControl::new("bottom-panel-mode-switch", items)
        .selected(active_tab.as_index())
        .compact(true)
        .accessibility_label(t!("timeline.tab.timeline").into_owned())
        .on_change(move |idx: usize, _, cx| {
            let _ = weak_tab.update(cx, |this, cx| {
                this.timeline_ui.set_tab(BottomPanelTab::from_index(idx));
                if !this.shell.layout.bottom_expanded {
                    this.shell.layout.bottom_expanded = true;
                    this.timeline_ui.expanded = true;
                    this.shell.layout.save_default();
                }
                cx.notify();
            });
        });

    let mut right_controls = div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(theme.spacing.xs);

    if change_count > 0 {
        let key = if change_count == 1 {
            "timeline.strip.changes_badge_one"
        } else {
            "timeline.strip.changes_badge_other"
        };
        let label = t!(key, count = change_count).into_owned();
        right_controls = right_controls.child(
            Button::new("bottom-diff-toggle")
                .variant(if show_changes {
                    ButtonVariant::Secondary
                } else {
                    ButtonVariant::Ghost
                })
                .size(ButtonSize::Sm)
                .icon(IconName::GitCommitHorizontal)
                .selected(show_changes)
                .label(label)
                .tooltip(t!("timeline.toolbar.toggle_changes_tooltip").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.show_change_highlights =
                        !this.timeline_ui.show_change_highlights;
                    cx.notify();
                })),
        );
    }

    let expand_tip = if expanded {
        t!("timeline.strip.collapse").into_owned()
    } else {
        t!("timeline.strip.expand").into_owned()
    };
    right_controls = right_controls.child(
        IconButton::new(
            "bottom-panel-expand-toggle",
            if expanded {
                IconName::ChevronDown
            } else {
                IconName::ChevronUp
            },
        )
        .variant(ButtonVariant::Ghost)
        .size(ButtonSize::Sm)
        .tooltip(expand_tip)
        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
            this.toggle_bottom_panel_expanded(cx);
        })),
    );

    div()
        .h(px(PANEL_HEADER_HEIGHT_PX))
        .flex_shrink_0()
        .px(theme.spacing.sm)
        .bg(theme.colors.bg.sidebar)
        .border_b_1()
        .border_color(theme.colors.border.subtle)
        .flex()
        .items_center()
        .justify_between()
        .gap(theme.spacing.sm)
        .child(tab_switch)
        .child(right_controls)
}
