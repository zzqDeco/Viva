//! Slim status footer with hardware indicator and workspace diagnostics popover.

use gpui::{
    Anchor, ClickEvent, Context, IntoElement, ParentElement, SharedString, Styled, div,
    prelude::FluentBuilder as _, px,
};
use gpui_component::Sizable as _;
use gpui_component::button::{Button as GpuiButton, ButtonVariants as _};
use gpui_component::popover::Popover;
use rust_i18n::t;

use crate::ui::components::{Icon, IconName, IconSize, TaskProgress};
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

                rows
            });

        let bg_task_bar = self.active_bg_task.clone().map(|stage| {
            div()
                .w_full()
                .px(theme.spacing.md)
                .py(theme.spacing.xs)
                .bg(theme.colors.bg.window)
                .border_t_1()
                .border_color(theme.colors.border.subtle)
                .child(
                    TaskProgress::new("footer-bg-task-progress", stage)
                        .indeterminate()
                        .compact(true)
                        .on_cancel(cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.cancel_active_background_job(cx);
                        })),
                )
        });

        div()
            .w_full()
            .flex()
            .flex_col()
            .flex_shrink_0()
            .when_some(bg_task_bar, |el, bar| el.child(bar))
            .child(
                div()
                    .h(px(FOOTER_HEIGHT_PX))
                    .px(theme.spacing.md)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.md)
                    .bg(theme.colors.bg.window)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.secondary)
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
