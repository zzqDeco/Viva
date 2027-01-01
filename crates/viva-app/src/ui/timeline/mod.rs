//! Canvas bottom panel: single unified `32px` NLE transport & timeline control bar
//! paired with collapsible `Timeline ⇄ Transcript` views.

pub mod state;
pub mod style;

pub use state::{
    BladeHoverPreview, BottomPanelTab, ResolvedWordSelection, TimelineClipContextMenu,
    TimelineToolMode, TimelineUiState, TrackColorCategory, TranscriptWordSelection,
    change_kind_for_clip, collect_snap_candidates, compute_anchored_zoom_scroll_x,
    compute_magnetic_snap, find_clip_for_time_span, normalized_span, regions_for_track,
    resolve_drag_target_track_idx, total_change_region_count, total_clip_count,
    tracks_compatible_for_clip,
};

use gpui::{ClickEvent, Context, ExternalPaths, Pixels, SharedString, Window, div, prelude::*, px};
use rust_i18n::t;

use crate::timeline_view::format_smpte;
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, IconButton, IconName, SegmentItem,
    SegmentedControl,
};
use crate::ui::shell::format_shuttle_rate_badge;
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::ui::timeline::style::{
    TIMELINE_MAX_PX_PER_SEC, TIMELINE_MIN_PX_PER_SEC, TOOLBAR_DIVIDER_W_PX,
};
use crate::workbench::VivaWorkbench;

/// Compact SMPTE timecode for the timeline control bar (`MM:SS:FF` when total `< 1h`,
/// full `HH:MM:SS:FF` otherwise) so narrow center stages never truncate the readout.
fn format_control_bar_tc(sec: f64, fps: u32, show_hours: bool) -> String {
    let full = format_smpte(sec, fps);
    if !show_hours && let Some(trimmed) = full.strip_prefix("00:") {
        trimmed.to_string()
    } else {
        full
    }
}

/// Height of the single unified NLE transport and timeline control bar.
pub const CONTROL_BAR_HEIGHT_PX: f32 = 32.0;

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
    /// Renders ONE unified `32px` NLE transport & timeline control bar (`Timeline ⇄ Transcript`
    /// switch + AI change highlight toggle on the left; playback transport + SMPTE timecode in the
    /// center; Split / Marker / Magnet / Zoom / Collapse controls on the right), followed by either
    /// the expanded multi-track timeline / transcript editor or the slim collapsed overview strip.
    pub(crate) fn render_bottom_panel(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let expanded = self.is_bottom_panel_expanded();
        let active_tab = self.timeline_ui.active_tab;
        let change_count = total_change_region_count(self.latest_change_highlight());
        let show_hours = self.doc.duration >= 3600.0 || self.playhead_sec >= 3600.0;
        let current_tc = format_control_bar_tc(self.playhead_sec, self.doc.fps, show_hours);
        let duration_tc = format_control_bar_tc(self.doc.duration, self.doc.fps, show_hours);
        let shuttle_badge =
            format_shuttle_rate_badge(self.shell.project.shuttle_rate, self.is_playing);

        let control_bar = render_unified_control_bar(
            &theme,
            active_tab,
            expanded,
            self.timeline_ui.tool_mode,
            self.timeline_ui.snap_enabled,
            change_count,
            self.timeline_ui.show_change_highlights,
            self.is_playing,
            shuttle_badge,
            current_tc,
            duration_tc,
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
            .child(control_bar)
            .child(body)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_unified_control_bar(
    theme: &VivaTheme,
    active_tab: BottomPanelTab,
    expanded: bool,
    tool_mode: TimelineToolMode,
    snap_enabled: bool,
    change_count: usize,
    show_changes: bool,
    is_playing: bool,
    shuttle_badge: Option<String>,
    current_tc: String,
    duration_tc: String,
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
                this.timeline_ui.context_menu = None;
                this.timeline_ui.set_tab(BottomPanelTab::from_index(idx));
                if !this.shell.layout.bottom_expanded {
                    this.shell.layout.bottom_expanded = true;
                    this.timeline_ui.expanded = true;
                    this.shell.layout.save_default();
                }
                cx.notify();
            });
        });

    let bar_divider = || {
        div()
            .w(px(TOOLBAR_DIVIDER_W_PX))
            .h(theme.icons.sm)
            .flex_shrink_0()
            .bg(theme.colors.border.subtle)
    };

    let mut left_group = div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(theme.spacing.xs)
        .child(tab_switch);

    if active_tab == BottomPanelTab::Timeline {
        let tool_items = vec![
            SegmentItem::new("")
                .icon(IconName::MousePointer)
                .tooltip(t!("timeline.toolbar.tool_select").into_owned()),
            SegmentItem::new("")
                .icon(IconName::Scissors)
                .tooltip(t!("timeline.toolbar.tool_blade").into_owned()),
        ];
        let weak_tool = cx.entity().downgrade();
        let tool_switch = SegmentedControl::new("timeline-tool-mode-switch", tool_items)
            .selected(tool_mode.as_index())
            .compact(true)
            .accessibility_label(t!("timeline.toolbar.tool_mode_label").into_owned())
            .on_change(move |idx: usize, _, cx| {
                let _ = weak_tool.update(cx, |this, cx| {
                    this.timeline_ui.context_menu = None;
                    this.set_timeline_tool_mode(TimelineToolMode::from_index(idx), cx);
                });
            });

        let snap_toggle = IconButton::new("btn-tl-snap", IconName::Magnet)
            .variant(if snap_enabled {
                ButtonVariant::Secondary
            } else {
                ButtonVariant::Ghost
            })
            .size(ButtonSize::Sm)
            .selected(snap_enabled)
            .tooltip(t!("timeline.toolbar.snap_tooltip").into_owned())
            .accessibility_label(t!("timeline.toolbar.snap").into_owned())
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                this.timeline_ui.context_menu = None;
                this.toggle_timeline_snap(cx);
            }));

        left_group = left_group
            .child(bar_divider())
            .child(tool_switch)
            .child(snap_toggle);
    }

    if change_count > 0 {
        let key = if change_count == 1 {
            "timeline.strip.changes_badge_one"
        } else {
            "timeline.strip.changes_badge_other"
        };
        let label = t!(key, count = change_count).into_owned();
        left_group = left_group.child(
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

    let play_tip = if is_playing {
        t!("shell.transport.pause_tooltip").into_owned()
    } else {
        t!("shell.transport.play_tooltip").into_owned()
    };
    let play_label = if is_playing {
        t!("shell.transport.pause").into_owned()
    } else {
        t!("shell.transport.play").into_owned()
    };

    let transport_capsule = div()
        .flex()
        .items_center()
        .gap(theme.spacing.xs)
        .px(theme.spacing.xs)
        .py(Pixels::ZERO)
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.elevated)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .child(
            IconButton::new("tr-zero", IconName::SkipBack)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("shell.transport.jump_start").into_owned())
                .accessibility_label(t!("shell.transport.jump_start").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.stop_playback();
                    this.playhead_sec = 0.0;
                    this.refresh_preview();
                    cx.notify();
                })),
        )
        .child(
            IconButton::new("tr-frame-b", IconName::ChevronLeft)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("shell.transport.frame_back").into_owned())
                .accessibility_label(t!("shell.transport.frame_back").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    let step = -1.0 / this.doc.fps.max(1) as f64;
                    this.step_playhead(step, cx);
                })),
        )
        .child(
            IconButton::new(
                "tr-play",
                if is_playing {
                    IconName::Pause
                } else {
                    IconName::Play
                },
            )
            .size(ButtonSize::Sm)
            .variant(if is_playing {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Ghost
            })
            .selected(is_playing)
            .tooltip(play_tip)
            .accessibility_label(play_label)
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                this.toggle_playback(cx);
            })),
        )
        .child(
            IconButton::new("tr-frame-f", IconName::ChevronRight)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("shell.transport.frame_forward").into_owned())
                .accessibility_label(t!("shell.transport.frame_forward").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    let step = 1.0 / this.doc.fps.max(1) as f64;
                    this.step_playhead(step, cx);
                })),
        );

    let center_transport = div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(theme.spacing.sm)
        .child(transport_capsule)
        .child(
            div()
                .flex_shrink_0()
                .whitespace_nowrap()
                .flex()
                .items_center()
                .font_family("Menlo")
                .text_size(theme.typography.caption)
                .child(
                    div()
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(current_tc)),
                )
                .child(
                    div()
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(format!(" / {duration_tc}"))),
                ),
        )
        .when_some(shuttle_badge, |row, rate_label| {
            row.child(Badge::new(rate_label).variant(BadgeVariant::Accent))
        });

    let expand_tip = if expanded {
        t!("timeline.strip.collapse").into_owned()
    } else {
        t!("timeline.strip.expand").into_owned()
    };

    let right_controls = div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(theme.spacing.xs)
        .child(
            IconButton::new("btn-tl-split", IconName::Scissors)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("timeline.toolbar.split_tooltip").into_owned())
                .accessibility_label(t!("timeline.toolbar.split").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.split_selected_at_playhead(cx);
                })),
        )
        .child(
            IconButton::new("btn-tl-marker", IconName::Bookmark)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("timeline.toolbar.marker_tooltip").into_owned())
                .accessibility_label(t!("timeline.toolbar.add_marker").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.add_marker_at_playhead(cx);
                })),
        )
        .child(
            IconButton::new("btn-tl-magnet", IconName::FoldHorizontal)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("timeline.toolbar.magnet_tooltip").into_owned())
                .accessibility_label(t!("shell.header.auto_close_gaps").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.doc.apply_main_track_magnet();
                    this.commit_doc(&t!("shell.status.magnet_done"));
                    cx.notify();
                })),
        )
        .child(bar_divider())
        .child(
            IconButton::new("zm-out", IconName::ZoomOut)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("timeline.toolbar.zoom_out_tooltip").into_owned())
                .accessibility_label(t!("timeline.toolbar.zoom_out").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.timeline_px_per_sec =
                        (this.timeline_px_per_sec - 12.0).max(TIMELINE_MIN_PX_PER_SEC);
                    cx.notify();
                })),
        )
        .child(
            IconButton::new("zm-in", IconName::ZoomIn)
                .size(ButtonSize::Sm)
                .variant(ButtonVariant::Ghost)
                .tooltip(t!("timeline.toolbar.zoom_in_tooltip").into_owned())
                .accessibility_label(t!("timeline.toolbar.zoom_in").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.timeline_ui.context_menu = None;
                    this.timeline_px_per_sec =
                        (this.timeline_px_per_sec + 12.0).min(TIMELINE_MAX_PX_PER_SEC);
                    cx.notify();
                })),
        )
        .child(bar_divider())
        .child(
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
            .tooltip(expand_tip.clone())
            .accessibility_label(expand_tip)
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                this.toggle_bottom_panel_expanded(cx);
            })),
        );

    div()
        .h(px(CONTROL_BAR_HEIGHT_PX))
        .flex_shrink_0()
        .px(theme.spacing.sm)
        .bg(theme.colors.bg.sidebar)
        .border_b_1()
        .border_color(theme.colors.border.subtle)
        .flex()
        .items_center()
        .justify_between()
        .gap(theme.spacing.xs)
        .child(left_group)
        .child(center_transport)
        .child(right_controls)
}
