//! Compositions drawer: lists project sequences from `ProjectWorkspace`, displays resolution,
//! fps, clip count, and duration badges, supports 1-click switching back to
//! `CenterSurface::Composition`, and quick 16:9 / 9:16 sequence creation.

use std::path::Path;

use gpui::{
    Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _,
};
use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_timeline::{SequenceEntry, TimelineDocument};

use crate::ui::components::badge::{Badge, BadgeVariant};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::drawers::CenterSurface;
use crate::ui::drawers::catalog::format_duration_compact;
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Lightweight summary metadata displayed on each composition card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceSummary {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub clip_count: usize,
    pub duration_sec: f64,
}

impl SequenceSummary {
    pub fn from_doc(doc: &TimelineDocument) -> Self {
        let clip_count = doc.tracks.iter().map(|tr| tr.clips.len()).sum();
        Self {
            width: doc.width,
            height: doc.height,
            fps: doc.fps,
            clip_count,
            duration_sec: doc.duration,
        }
    }
}

/// Loads `SequenceSummary` for a non-active `SequenceEntry` from `<workspace_root>/source/<href>`.
pub fn read_sequence_summary(
    workspace_root: &Path,
    entry: &SequenceEntry,
) -> Option<SequenceSummary> {
    let path = workspace_root.join("source").join(&entry.href);
    let html = std::fs::read_to_string(path).ok()?;
    let doc = TimelineDocument::from_html(&html).ok()?;
    Some(SequenceSummary::from_doc(&doc))
}

fn comp_count_label(count: usize) -> String {
    if count == 1 {
        t!("drawers.compositions.count.one", count = count).into_owned()
    } else {
        t!("drawers.compositions.count.other", count = count).into_owned()
    }
}

fn clips_count_label(count: usize) -> String {
    if count == 1 {
        t!("drawers.compositions.clips_badge.one", count = count).into_owned()
    } else {
        t!("drawers.compositions.clips_badge.other", count = count).into_owned()
    }
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

impl VivaWorkbench {
    /// Renders the left-rail Compositions drawer.
    pub(crate) fn render_compositions_drawer(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let sequences = self.sequences.clone();
        let seq_count = sequences.len();
        let scroll_handle = self.drawers_ui.comps_scroll_handle.clone();
        let active_summary = SequenceSummary::from_doc(&self.doc);
        let root = self.workspace.root.clone();

        let header = PanelHeader::new(t!("drawers.compositions.title").into_owned())
            .subtitle(comp_count_label(seq_count))
            .icon(CompIconName::Layers);

        let create_bar = div()
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .py(theme.spacing.sm)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.xs)
            .child(
                Button::new("drawer-comps-new-landscape")
                    .label(t!("drawers.compositions.new_landscape").into_owned())
                    .icon(CompIconName::Plus)
                    .variant(ButtonVariant::Secondary)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.create_quick_sequence(false, cx);
                        this.drawers_ui.active_center_surface = CenterSurface::Composition;
                        cx.notify();
                    })),
            )
            .child(
                Button::new("drawer-comps-new-portrait")
                    .label(t!("drawers.compositions.new_portrait").into_owned())
                    .icon(CompIconName::Plus)
                    .variant(ButtonVariant::Secondary)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.create_quick_sequence(true, cx);
                        this.drawers_ui.active_center_surface = CenterSurface::Composition;
                        cx.notify();
                    })),
            );

        let body: gpui::AnyElement = if sequences.is_empty() {
            EmptyState::new(t!("drawers.compositions.empty_title").into_owned())
                .icon(CompIconName::Layers)
                .description(t!("drawers.compositions.empty_description").into_owned())
                .compact(true)
                .action(
                    Button::new("drawer-comps-empty-landscape")
                        .label(t!("drawers.compositions.new_landscape").into_owned())
                        .icon(CompIconName::Plus)
                        .variant(ButtonVariant::Primary)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.create_quick_sequence(false, cx);
                            this.drawers_ui.active_center_surface = CenterSurface::Composition;
                            cx.notify();
                        })),
                )
                .into_any_element()
        } else {
            let mut scroll = div()
                .id("drawer-comps-scroll")
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_y_scroll()
                .track_scroll(&scroll_handle)
                .p(theme.spacing.sm)
                .flex()
                .flex_col()
                .gap(theme.spacing.xs);

            for entry in &sequences {
                let is_active = entry.is_default;
                let summary = if is_active {
                    Some(active_summary)
                } else {
                    read_sequence_summary(&root, entry)
                };
                let is_portrait = summary.is_some_and(|s| s.height > s.width);
                let aspect_icon = if is_portrait {
                    IconName::Smartphone
                } else {
                    IconName::Monitor
                };
                let seq_id = entry.id.clone();
                let icon_box = theme.spacing.xl + theme.spacing.xs;

                let mut card = div()
                    .id(SharedString::from(format!("drawer-comp-row-{}", entry.id)))
                    .w_full()
                    .flex_shrink_0()
                    .p(theme.spacing.sm)
                    .rounded(theme.radii.md)
                    .bg(if is_active {
                        theme.colors.bg.selected
                    } else {
                        theme.colors.bg.elevated
                    })
                    .border_1()
                    .border_color(if is_active {
                        theme.colors.border.focus
                    } else {
                        theme.colors.border.subtle
                    })
                    .hover(|s| {
                        s.bg(if is_active {
                            theme.colors.bg.selected
                        } else {
                            theme.colors.bg.hover
                        })
                        .border_color(theme.colors.border.strong)
                    })
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !is_active {
                            this.switch_sequence(&seq_id, cx);
                        }
                        this.drawers_ui.active_center_surface = CenterSurface::Composition;
                        cx.notify();
                    }))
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
                                    .gap(theme.spacing.sm)
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .w(icon_box)
                                            .h(icon_box)
                                            .rounded(theme.radii.sm)
                                            .bg(if is_active {
                                                theme.colors.accent_muted
                                            } else {
                                                theme.colors.bg.panel
                                            })
                                            .border_1()
                                            .border_color(if is_active {
                                                theme.colors.accent.opacity(0.45)
                                            } else {
                                                theme.colors.border.subtle
                                            })
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(lucide_icon(
                                                aspect_icon,
                                                IconSize::Sm,
                                                if is_active {
                                                    theme.colors.accent_text
                                                } else {
                                                    theme.colors.text.secondary
                                                },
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
                                            .child(SharedString::from(entry.name.clone())),
                                    ),
                            )
                            .when(is_active, |row| {
                                row.child(
                                    Badge::new(
                                        t!("drawers.compositions.active_badge").into_owned(),
                                    )
                                    .variant(BadgeVariant::Accent)
                                    .dot(true),
                                )
                            }),
                    );

                if let Some(sum) = summary {
                    let meta = t!(
                        "drawers.compositions.meta_line",
                        width = sum.width,
                        height = sum.height,
                        fps = sum.fps
                    )
                    .into_owned();
                    let dur = format_duration_compact(sum.duration_sec);
                    card = card.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(theme.spacing.xs)
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.secondary)
                                    .child(SharedString::from(meta)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Badge::new(clips_count_label(sum.clip_count))
                                            .variant(BadgeVariant::Neutral),
                                    )
                                    .child(Badge::new(dur).variant(BadgeVariant::Outline)),
                            ),
                    );
                }

                scroll = scroll.child(card);
            }

            scroll.into_any_element()
        };

        div()
            .id("drawer-compositions-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .child(header)
            .child(create_bar)
            .child(body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use viva_timeline::ProjectWorkspace;

    #[test]
    fn read_sequence_summary_parses_workspace_sequence_metadata() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root =
            std::env::temp_dir().join(format!("viva-comps-test-{}-{nanos}", std::process::id()));
        let ws = ProjectWorkspace::init_or_open(&root, "Comps Test").expect("init workspace");
        let manifest = ws.load_manifest().expect("load manifest");
        assert!(!manifest.sequences.is_empty());

        let summary = read_sequence_summary(&root, &manifest.sequences[0])
            .expect("read_sequence_summary should parse active sequence");
        assert_eq!(summary.width, 1920);
        assert_eq!(summary.height, 1080);
        assert_eq!(summary.fps, 30);
        assert!(summary.clip_count > 0);
        assert!(summary.duration_sec > 0.0);

        let _ = std::fs::remove_dir_all(&root);
    }
}
