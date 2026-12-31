//! Adaptive aspect-filling dark cinema preview stage (`#0E0E10` backdrop in both modes).

use gpui::{
    ClickEvent, Context, ExternalPaths, IntoElement, MouseButton, MouseDownEvent, ObjectFit,
    ParentElement, SharedString, Styled, div, img, prelude::*,
};
use rust_i18n::t;
use std::sync::Arc;

use crate::ui::components::{ButtonVariant, IconButton, IconName};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

impl VivaWorkbench {
    pub(crate) fn render_preview_stage(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;
        let spec_label = format!(
            "{}×{} · {}fps",
            self.doc.width, self.doc.height, self.doc.fps
        );

        let overlay_pill = div()
            .id("preview-stage-spec-pill")
            .absolute()
            .top(theme.spacing.md)
            .right(theme.spacing.md)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel.opacity(0.84))
            .border_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                div()
                    .flex_shrink_0()
                    .font_family("Menlo")
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.secondary)
                    .child(SharedString::from(spec_label)),
            )
            .child(
                IconButton::new("stage-safe-zones", IconName::Frame)
                    .sm()
                    .variant(ButtonVariant::Ghost)
                    .selected(self.show_safe_zones)
                    .tooltip(t!("shell.transport.safe_zones_tooltip").into_owned())
                    .accessibility_label(t!("shell.transport.safe_zones").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.show_safe_zones = !this.show_safe_zones;
                        this.refresh_preview();
                        cx.notify();
                    })),
            );

        div()
            .id("preview-stage")
            .relative()
            .size_full()
            .min_h_0()
            .flex()
            .items_center()
            .justify_center()
            .p(theme.spacing.sm)
            .overflow_hidden()
            .bg(theme.colors.bg.stage)
            .border_1()
            .border_color(theme.colors.bg.stage)
            .drag_over::<ExternalPaths>(move |s, _, _, _| s.bg(accent_muted).border_color(accent))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.import_external_paths(paths.paths(), cx);
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    if !window.default_prevented() {
                        window.focus(&this.focus_handle, cx);
                    }
                }),
            )
            .child(
                img(Arc::clone(&self.preview_image))
                    .size_full()
                    .object_fit(ObjectFit::Contain),
            )
            .child(overlay_pill)
    }
}
