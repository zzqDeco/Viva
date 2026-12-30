//! Empty / new-project canvas state: drop-media zone + slot for `chat`'s large composer.

use gpui::{
    Context, ExternalPaths, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    ParentElement, SharedString, Styled, Window, div, px,
};
use gpui_component::Icon;
use gpui_kit_assets::IconName;
use rust_i18n::t;

use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Maximum width of the centered empty-project hero card.
const EMPTY_CARD_MAX_WIDTH_PX: f32 = 640.0;
/// Minimum height of the media drop zone.
const DROP_ZONE_MIN_HEIGHT_PX: f32 = 160.0;

impl VivaWorkbench {
    /// Returns `true` when the active timeline has zero clips on every track.
    pub(crate) fn is_project_empty(&self) -> bool {
        self.doc.tracks.iter().all(|tr| tr.clips.is_empty())
    }

    /// Imports external files dropped onto the empty-project drop zone.
    pub(crate) fn import_external_paths(
        &mut self,
        paths: &[std::path::PathBuf],
        cx: &mut Context<Self>,
    ) {
        let mut imported = 0_usize;
        let mut last_clip_id: Option<String> = None;
        let mut last_error: Option<String> = None;

        for path in paths {
            match crate::browser_view::import_local_media_file(
                &self.workspace.root,
                &mut self.doc,
                &mut self.media_map,
                path,
            ) {
                Ok(info) => {
                    imported += 1;
                    last_clip_id = Some(info.clip_id);
                }
                Err(err) => {
                    last_error = Some(err.to_string());
                }
            }
        }

        if imported > 0 {
            if let Some(cid) = last_clip_id {
                self.selected_clip_id = Some(cid);
            }
            let summary = if imported == 1 {
                t!("shell.status.imported_count_one", count = imported).into_owned()
            } else {
                t!("shell.status.imported_count_other", count = imported).into_owned()
            };
            self.commit_doc(&summary);
            self.refresh_missing_waveforms(cx);
        } else if let Some(error) = last_error {
            self.status_banner = t!("shell.status.import_failed", error = error).into_owned();
        }
        cx.notify();
    }

    /// Renders the centered empty/new-project state with `chat`'s large composer + media drop zone.
    pub(crate) fn render_empty_project_canvas(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;
        let focus_color = theme.colors.border.focus;
        let composer_el = self.render_empty_composer(window, cx);

        div()
            .id("shell-empty-canvas")
            .size_full()
            .p(theme.spacing.xl)
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .bg(theme.colors.bg.canvas)
            .child(
                div()
                    .w_full()
                    .max_w(px(EMPTY_CARD_MAX_WIDTH_PX))
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.lg)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                div()
                                    .text_size(theme.typography.headline)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(
                                        t!("shell.empty.title").into_owned(),
                                    )),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.body)
                                    .text_color(theme.colors.text.secondary)
                                    .child(SharedString::from(
                                        t!("shell.empty.subtitle").into_owned(),
                                    )),
                            ),
                    )
                    // Large centered composer mounted from `chat`.
                    .child(composer_el)
                    // Drag-and-drop media zone (`ExternalPaths`).
                    .child(
                        div()
                            .id("shell-empty-drop-zone")
                            .min_h(px(DROP_ZONE_MIN_HEIGHT_PX))
                            .p(theme.spacing.xl)
                            .rounded(theme.radii.lg)
                            .bg(theme.colors.bg.panel)
                            .border_1()
                            .border_dashed()
                            .border_color(theme.colors.border.strong)
                            .drag_over::<ExternalPaths>(move |s, _, _, _| {
                                s.bg(accent_muted).border_color(accent)
                            })
                            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                                this.import_external_paths(paths.paths(), cx);
                            }))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .gap(theme.spacing.sm)
                            .child(
                                Icon::new(IconName::CloudUpload)
                                    .size(theme.icons.lg)
                                    .text_color(theme.colors.text.secondary),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.body)
                                    .text_color(theme.colors.text.secondary)
                                    .child(SharedString::from(
                                        t!("shell.empty.drop_hint").into_owned(),
                                    )),
                            )
                            .child(
                                div()
                                    .id("shell-empty-import-btn")
                                    .mt(theme.spacing.xs)
                                    .px(theme.spacing.md)
                                    .py(theme.spacing.sm)
                                    .rounded(theme.radii.md)
                                    .cursor_pointer()
                                    .bg(theme.colors.accent)
                                    .hover(|s| s.bg(theme.colors.accent_hover))
                                    .focus_visible(move |s| s.border_color(focus_color))
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .text_size(theme.typography.label)
                                    .text_color(theme.colors.text.on_accent)
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                            this.trigger_local_media_import(cx);
                                            cx.stop_propagation();
                                        }),
                                    )
                                    .child(
                                        Icon::new(IconName::FolderOpen)
                                            .size(theme.icons.sm)
                                            .text_color(theme.colors.text.on_accent),
                                    )
                                    .child(SharedString::from(
                                        t!("shell.empty.import_button").into_owned(),
                                    )),
                            ),
                    ),
            )
    }
}
