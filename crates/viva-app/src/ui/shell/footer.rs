//! Slim status footer with hardware indicator and workspace diagnostics popover.

use gpui::{
    Anchor, ClickEvent, Context, IntoElement, ParentElement, SharedString, Styled, div,
    prelude::FluentBuilder as _, px,
};
use gpui_component::Sizable as _;
use gpui_component::button::{Button as GpuiButton, ButtonVariants as _};
use gpui_component::popover::Popover;
use rust_i18n::t;

use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize, TaskProgress,
};
use crate::ui::export::{open_exported_media, reveal_in_finder};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Fixed height of the status footer bar (structural layout constant).
const FOOTER_HEIGHT_PX: f32 = 26.0;
/// Length of the abbreviated bundle hash shown inside the details popover.
const BUNDLE_HASH_PREVIEW_LEN: usize = 16;
/// Width of the footer diagnostics popover.
const DIAGNOSTICS_POPOVER_WIDTH_PX: f32 = 360.0;

impl VivaWorkbench {
    pub(crate) fn render_shell_footer(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let hash = self.doc.seal_bundle_hash();
        let short_hash = hash[..hash.len().min(BUNDLE_HASH_PREVIEW_LEN)].to_string();
        let status_text = if self.status_banner.is_empty() {
            t!("shell.footer.ready_hint").into_owned()
        } else {
            self.status_banner.clone()
        };
        let gpu_label = self
            .hardware
            .as_ref()
            .map(|h| t!("shell.header.gpu_badge", device = h.metal_device.as_str()).into_owned())
            .unwrap_or_else(|| t!("shell.header.gpu_default").into_owned());
        let diagnostics = self.shell.diagnostics.clone();

        let pop_theme = theme.clone();
        let pop_gpu = gpu_label.clone();
        let logs_dir_str = viva_acp::viva_logs_dir().display().to_string();
        let recent_errors = viva_acp::recent_diagnostic_events(4);
        let weak_open = cx.entity().downgrade();
        let weak_copy = cx.entity().downgrade();
        let details_trigger = GpuiButton::new("footer-diagnostics-btn")
            .ghost()
            .xsmall()
            .rounded(theme.radii.sm)
            .text_size(theme.typography.caption)
            .text_color(theme.colors.text.tertiary)
            .gap(theme.spacing.xs)
            .icon(
                Icon::new(IconName::Cpu)
                    .size(IconSize::Sm)
                    .into_gpui_icon(&theme),
            )
            .label(gpu_label)
            .tooltip(t!("shell.footer.diagnostics_tooltip").into_owned());

        let diagnostics_popover = Popover::new("shell-diagnostics-popover")
            .anchor(Anchor::BottomRight)
            .trigger(details_trigger)
            .content(move |_, _, _| {
                let mut rows = div()
                    .w(px(DIAGNOSTICS_POPOVER_WIDTH_PX))
                    .p(pop_theme.spacing.sm)
                    .flex()
                    .flex_col()
                    .gap(pop_theme.spacing.sm)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(pop_theme.spacing.xs)
                            .text_size(pop_theme.typography.label)
                            .text_color(pop_theme.colors.text.primary)
                            .child(
                                Icon::new(IconName::Info)
                                    .size(IconSize::Sm)
                                    .color(pop_theme.colors.accent_text),
                            )
                            .child(SharedString::from(
                                t!("shell.footer.diagnostics_title").into_owned(),
                            )),
                    )
                    .child(diag_kv(
                        t!("shell.footer.diagnostics_hardware").into_owned(),
                        pop_gpu.clone(),
                        &pop_theme,
                    ))
                    .child(diag_kv(
                        t!("shell.footer.diagnostics_bundle").into_owned(),
                        short_hash.clone(),
                        &pop_theme,
                    ))
                    .child(diag_kv(
                        t!("shell.footer.diagnostics_logs").into_owned(),
                        logs_dir_str.clone(),
                        &pop_theme,
                    ));

                if !diagnostics.is_empty() {
                    let mut env_list = div()
                        .flex()
                        .flex_col()
                        .gap(pop_theme.spacing.xs)
                        .pt(pop_theme.spacing.xs)
                        .border_t_1()
                        .border_color(pop_theme.colors.border.subtle)
                        .child(
                            div()
                                .text_size(pop_theme.typography.caption)
                                .text_color(pop_theme.colors.text.secondary)
                                .child(SharedString::from(
                                    t!("shell.footer.diagnostics_paths").into_owned(),
                                )),
                        );
                    for line in &diagnostics {
                        env_list = env_list.child(
                            div()
                                .text_size(pop_theme.typography.caption)
                                .font_family("Menlo")
                                .text_color(pop_theme.colors.text.tertiary)
                                .child(SharedString::from(line.clone())),
                        );
                    }
                    rows = rows.child(env_list);
                }

                let mut recent_section = div()
                    .flex()
                    .flex_col()
                    .gap(pop_theme.spacing.xs)
                    .pt(pop_theme.spacing.xs)
                    .border_t_1()
                    .border_color(pop_theme.colors.border.subtle)
                    .child(
                        div()
                            .text_size(pop_theme.typography.caption)
                            .text_color(pop_theme.colors.text.secondary)
                            .child(SharedString::from(
                                t!("shell.footer.diagnostics_recent_errors").into_owned(),
                            )),
                    );

                if recent_errors.is_empty() {
                    recent_section = recent_section.child(
                        div()
                            .text_size(pop_theme.typography.caption)
                            .text_color(pop_theme.colors.text.tertiary)
                            .child(SharedString::from(
                                t!("shell.footer.diagnostics_no_errors").into_owned(),
                            )),
                    );
                } else {
                    for ev in &recent_errors {
                        let lvl_color = if ev.level == "ERROR" {
                            pop_theme.colors.danger
                        } else {
                            pop_theme.colors.warning
                        };
                        recent_section = recent_section.child(
                            div()
                                .w_full()
                                .min_w_0()
                                .text_size(pop_theme.typography.caption)
                                .font_family("Menlo")
                                .text_color(lvl_color)
                                .child(SharedString::from(format!(
                                    "[{}] {}",
                                    ev.level, ev.message
                                ))),
                        );
                    }
                }
                rows = rows.child(recent_section);

                let weak_open = weak_open.clone();
                let weak_copy = weak_copy.clone();
                rows.child(
                    div()
                        .w_full()
                        .pt(pop_theme.spacing.xs)
                        .border_t_1()
                        .border_color(pop_theme.colors.border.subtle)
                        .flex()
                        .items_center()
                        .justify_end()
                        .gap(pop_theme.spacing.xs)
                        .child(
                            Button::new("footer-open-logs")
                                .size(ButtonSize::Sm)
                                .variant(ButtonVariant::Secondary)
                                .icon(IconName::FolderOpen)
                                .label(t!("shell.footer.open_logs").into_owned())
                                .on_click(move |_, _, cx| {
                                    let _ = weak_open.update(cx, |this, cx| {
                                        this.open_logs_folder_in_finder(cx);
                                    });
                                }),
                        )
                        .child(
                            Button::new("footer-copy-diagnostics")
                                .size(ButtonSize::Sm)
                                .variant(ButtonVariant::Secondary)
                                .icon(IconName::Copy)
                                .label(t!("shell.footer.copy_diagnostics").into_owned())
                                .on_click(move |_, _, cx| {
                                    let _ = weak_copy.update(cx, |this, cx| {
                                        this.copy_diagnostics_summary(cx);
                                    });
                                }),
                        ),
                )
            });

        let bg_task_bar = if let Some(stage) = self.active_bg_task.clone() {
            let mut progress_widget = TaskProgress::new("footer-bg-task-progress", stage)
                .compact(true)
                .on_cancel(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.cancel_active_background_job(cx);
                }));
            if let Some(prog) = self.export_ui.progress {
                let pct = (prog.fraction() * 100.0).round() as u32;
                let detail = t!(
                    "export.progress.detail",
                    completed = prog.completed_frames,
                    total = prog.total_frames,
                    percent = pct
                )
                .into_owned();
                progress_widget = progress_widget.progress(prog.fraction()).detail(detail);
            } else {
                progress_widget = progress_widget.indeterminate();
            }
            Some(
                div()
                    .w_full()
                    .px(theme.spacing.lg)
                    .py(theme.spacing.xs)
                    .bg(theme.colors.bg.window)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .child(progress_widget),
            )
        } else if let Some(ref active_aid) = self.timeline_ui.auto_ingest_active_asset {
            let asset_name = self
                .media_map
                .assets
                .get(active_aid)
                .map(|a| a.display_name.clone())
                .unwrap_or_else(|| active_aid.clone());
            let total = self.timeline_ui.auto_ingest_total_count.max(1);
            let done = self.timeline_ui.auto_ingest_done_count.min(total);
            let stage = t!(
                "timeline.transcript.auto_ingest_running",
                name = asset_name.as_str()
            )
            .into_owned();
            let detail = t!(
                "timeline.transcript.auto_ingest_detail",
                done = done,
                total = total
            )
            .into_owned();
            let mut progress_widget = TaskProgress::new("footer-auto-ingest-progress", stage)
                .detail(detail)
                .compact(true);
            if total > 1 {
                progress_widget = progress_widget.progress(done as f32 / total as f32);
            } else {
                progress_widget = progress_widget.indeterminate();
            }
            Some(
                div()
                    .w_full()
                    .px(theme.spacing.lg)
                    .py(theme.spacing.xs)
                    .bg(theme.colors.bg.window)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .child(progress_widget),
            )
        } else if let Some(completed) = self.export_ui.last_completed.clone() {
            let fname = completed
                .output_path
                .file_name()
                .and_then(|n| n.to_str())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| completed.output_path.display().to_string());
            let banner_label = if completed.srt_path.is_some() {
                t!(
                    "export.completed.banner_with_srt",
                    filename = fname.as_str()
                )
                .into_owned()
            } else {
                t!("export.completed.banner", filename = fname.as_str()).into_owned()
            };
            let path_display = completed.output_path.display().to_string();
            let reveal_path = completed.output_path.clone();
            let open_path = completed.output_path;
            Some(
                div()
                    .w_full()
                    .px(theme.spacing.lg)
                    .py(theme.spacing.xs)
                    .bg(theme.colors.bg.panel)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.md)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.sm)
                            .child(
                                Icon::new(IconName::CircleCheck)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.success),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_size(theme.typography.label)
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(banner_label)),
                            )
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .font_family("Menlo")
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(path_display)),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Button::new("footer-export-reveal")
                                    .size(ButtonSize::Sm)
                                    .variant(ButtonVariant::Secondary)
                                    .icon(IconName::FolderOpen)
                                    .label(t!("export.action.reveal_in_finder").into_owned())
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        if let Err(err) = reveal_in_finder(&reveal_path) {
                                            this.push_toast(3, err.to_string());
                                            cx.notify();
                                        }
                                    })),
                            )
                            .child(
                                Button::new("footer-export-open")
                                    .size(ButtonSize::Sm)
                                    .variant(ButtonVariant::Primary)
                                    .icon(IconName::Play)
                                    .label(t!("export.action.open").into_owned())
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        if let Err(err) = open_exported_media(&open_path) {
                                            this.push_toast(3, err.to_string());
                                            cx.notify();
                                        }
                                    })),
                            )
                            .child(
                                IconButton::new("footer-export-dismiss", IconName::X)
                                    .sm()
                                    .variant(ButtonVariant::Ghost)
                                    .tooltip(t!("export.action.dismiss").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.export_ui.last_completed = None;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
        } else {
            None
        };

        div()
            .w_full()
            .flex()
            .flex_col()
            .flex_shrink_0()
            .when_some(bg_task_bar, |el, bar| el.child(bar))
            .child(
                div()
                    .h(px(FOOTER_HEIGHT_PX))
                    .px(theme.spacing.lg)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.md)
                    .bg(theme.colors.bg.window)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .child(SharedString::from(status_text)),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .pr(theme.spacing.xs)
                            .child(diagnostics_popover),
                    ),
            )
    }
}

fn diag_kv(label: String, value: String, theme: &crate::ui::theme::VivaTheme) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(theme.spacing.md)
        .text_size(theme.typography.caption)
        .child(
            div()
                .flex_shrink_0()
                .text_color(theme.colors.text.secondary)
                .child(SharedString::from(label)),
        )
        .child(
            div()
                .min_w_0()
                .truncate()
                .font_family("Menlo")
                .text_color(theme.colors.text.primary)
                .child(SharedString::from(value)),
        )
}
