//! Empty / new-project canvas state: drop-media zone + slot for `chat`'s large composer.

use gpui::{
    ClickEvent, Context, ExternalPaths, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};
use rust_i18n::t;

use crate::ui::components::{Button, ButtonSize, ButtonVariant, Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Maximum width of the centered empty-project hero card.
const EMPTY_CARD_MAX_WIDTH_PX: f32 = 640.0;

impl VivaWorkbench {
    /// Returns `true` when the active timeline has zero clips on every track.
    pub(crate) fn is_project_empty(&self) -> bool {
        self.doc.tracks.iter().all(|tr| tr.clips.is_empty())
    }

    /// Returns `true` once the user has sent a prompt or received an assistant reply.
    pub(crate) fn has_chat_conversation(&self) -> bool {
        self.chat.messages.iter().any(|m| {
            matches!(
                m.role,
                crate::chat_composer::ChatMessageRole::User
                    | crate::chat_composer::ChatMessageRole::Assistant
            )
        })
    }

    /// Imports supported external media files dropped onto the empty-project canvas or preview stage.
    pub(crate) fn import_external_paths(
        &mut self,
        paths: &[std::path::PathBuf],
        cx: &mut Context<Self>,
    ) {
        let mut supported = Vec::new();
        let mut skipped = 0_usize;
        for path in paths {
            if crate::ui::drawers::is_supported_media_file(path) {
                supported.push(path);
            } else {
                skipped += 1;
            }
        }

        if supported.is_empty() {
            if skipped > 0 {
                let warn = if skipped == 1 {
                    t!("shell.status.unsupported_drop_one").into_owned()
                } else {
                    t!("shell.status.unsupported_drop_other", count = skipped).into_owned()
                };
                self.status_banner = warn.clone();
                self.push_toast(2, warn);
                cx.notify();
            }
            return;
        }

        let mut imported = 0_usize;
        let mut imported_asset_ids = Vec::new();
        let mut last_clip_id: Option<String> = None;
        let mut last_error: Option<String> = None;

        for path in supported {
            match crate::browser_view::import_local_media_file(
                &self.workspace.root,
                &mut self.doc,
                &mut self.media_map,
                path,
            ) {
                Ok(info) => {
                    imported += 1;
                    imported_asset_ids.push(info.asset_id);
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
            self.push_toast(1, summary);
            if skipped > 0 {
                let warn = if skipped == 1 {
                    t!("shell.status.unsupported_drop_one").into_owned()
                } else {
                    t!("shell.status.unsupported_drop_other", count = skipped).into_owned()
                };
                self.push_toast(2, warn);
            }
            self.refresh_missing_waveforms(cx);
            self.refresh_asset_thumbnails(cx);
            self.enqueue_auto_ingest_for_assets(&imported_asset_ids, cx);
        } else if let Some(error) = last_error {
            let msg = t!("shell.status.import_failed", error = error).into_owned();
            self.status_banner = msg.clone();
            self.push_toast(3, msg);
        }
        cx.notify();
    }

    /// Renders the centered empty/new-project state with optional centered composer + media drop zone.
    pub(crate) fn render_empty_project_canvas(
        &mut self,
        show_composer: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;
        let recent_projects: Vec<std::path::PathBuf> = self
            .shell
            .layout
            .recent_projects
            .iter()
            .filter(|p| p.is_dir())
            .cloned()
            .collect();
        let composer_el = show_composer.then(|| self.render_empty_composer(window, cx));

        let recent_section = (!recent_projects.is_empty()).then(|| {
            let mut rows = div().flex().flex_col().gap(theme.spacing.xs);
            for (idx, path) in recent_projects.into_iter().enumerate() {
                let folder_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| path.display().to_string());
                let name = crate::ui::shell::layout_store::read_project_title_from_dir(&path)
                    .unwrap_or(folder_name);
                let path_display = path.display().to_string();
                let open_path = path.clone();
                rows = rows.child(
                    div()
                        .id(SharedString::from(format!("shell-empty-recent-{idx}")))
                        .w_full()
                        .px(theme.spacing.lg)
                        .py(theme.spacing.sm)
                        .rounded(theme.radii.md)
                        .bg(theme.colors.bg.panel)
                        .border_1()
                        .border_color(theme.colors.border.subtle)
                        .cursor_pointer()
                        .hover(|s| {
                            s.bg(theme.colors.bg.hover)
                                .border_color(theme.colors.border.strong)
                        })
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.switch_project_workspace(open_path.clone(), false, cx);
                        }))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(theme.spacing.sm)
                        .child(
                            div()
                                .min_w_0()
                                .flex_1()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.sm)
                                .child(
                                    Icon::new(IconName::FolderOpen)
                                        .size(IconSize::Sm)
                                        .color(theme.colors.accent_text),
                                )
                                .child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(theme.typography.body)
                                        .text_color(theme.colors.text.primary)
                                        .child(SharedString::from(name)),
                                ),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.tertiary)
                                .child(SharedString::from(path_display)),
                        ),
                );
            }

            div()
                .w_full()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(
                            t!("shell.empty.recent_projects_title").into_owned(),
                        )),
                )
                .child(rows)
        });

        div()
            .id("shell-empty-canvas")
            .size_full()
            .p(theme.spacing.xl)
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .bg(theme.colors.bg.canvas)
            .drag_over::<ExternalPaths>(move |s, _, _, _| s.bg(accent_muted))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.import_external_paths(paths.paths(), cx);
            }))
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
                                    .font_weight(FontWeight::SEMIBOLD)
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
                    // Large centered composer mounted from `chat` (hidden once chat column opens).
                    .children(composer_el)
                    // Compact drag-and-drop strip + symmetrical project actions (`ExternalPaths`).
                    .child(
                        div()
                            .id("shell-empty-drop-zone")
                            .px(theme.spacing.xl)
                            .py(theme.spacing.lg)
                            .rounded(theme.radii.lg)
                            .bg(theme.colors.bg.window)
                            .border_1()
                            .border_dashed()
                            .border_color(theme.colors.border.subtle)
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
                            .gap(theme.spacing.md)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Icon::new(IconName::Upload)
                                            .size(IconSize::Sm)
                                            .color(theme.colors.text.tertiary),
                                    )
                                    .child(
                                        div()
                                            .text_size(theme.typography.label)
                                            .text_color(theme.colors.text.tertiary)
                                            .child(SharedString::from(
                                                t!("shell.empty.drop_hint").into_owned(),
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_center()
                                    .gap(theme.spacing.sm)
                                    .child(
                                        Button::new("shell-empty-import-btn")
                                            .size(ButtonSize::Sm)
                                            .variant(ButtonVariant::Primary)
                                            .icon(IconName::Upload)
                                            .label(t!("shell.empty.import_button").into_owned())
                                            .on_click(cx.listener(
                                                |this, _: &ClickEvent, _, cx| {
                                                    this.trigger_local_media_import(cx);
                                                },
                                            )),
                                    )
                                    .child(
                                        Button::new("shell-empty-open-project-btn")
                                            .size(ButtonSize::Sm)
                                            .variant(ButtonVariant::Secondary)
                                            .icon(IconName::FolderOpen)
                                            .label(
                                                t!("shell.empty.open_project_button").into_owned(),
                                            )
                                            .on_click(cx.listener(
                                                |this, _: &ClickEvent, _, cx| {
                                                    this.trigger_open_project_folder(cx);
                                                },
                                            )),
                                    )
                                    .child(
                                        Button::new("shell-empty-new-project-btn")
                                            .size(ButtonSize::Sm)
                                            .variant(ButtonVariant::Secondary)
                                            .icon(IconName::Plus)
                                            .label(
                                                t!("shell.empty.new_project_button").into_owned(),
                                            )
                                            .on_click(cx.listener(
                                                |this, _: &ClickEvent, _, cx| {
                                                    this.trigger_new_project_in_folder(cx);
                                                },
                                            )),
                                    ),
                            ),
                    )
                    .children(recent_section),
            )
    }
}
