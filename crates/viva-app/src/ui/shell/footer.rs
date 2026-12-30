//! Slim status footer using `ui::theme` tokens and `t!()`.

use gpui::{Context, IntoElement, ParentElement, SharedString, Styled, div, px};
use rust_i18n::t;

use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;

/// Fixed height of the status footer bar (structural layout constant).
const FOOTER_HEIGHT_PX: f32 = 26.0;
/// Length of the abbreviated bundle hash shown in the footer.
const BUNDLE_HASH_PREVIEW_LEN: usize = 16;

impl VivaWorkbench {
    pub(crate) fn render_shell_footer(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let hash = self.doc.seal_bundle_hash();
        let short_hash = &hash[..hash.len().min(BUNDLE_HASH_PREVIEW_LEN)];
        let status_text = if self.status_banner.is_empty() {
            t!("shell.footer.ready_hint").into_owned()
        } else {
            self.status_banner.clone()
        };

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
                    .font_family("Menlo")
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(
                        t!("shell.footer.bundle_label", hash = short_hash).into_owned(),
                    )),
            )
    }
}
