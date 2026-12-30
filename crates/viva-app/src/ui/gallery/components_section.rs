//! Showcase section for `crate::ui::components` primitives in all interaction states.

use crate::ui::gallery::tokens_section::gallery_card;
use crate::ui::theme::VivaTheme;
use gpui::{div, AnyElement, FontWeight, IntoElement, ParentElement, SharedString, Styled};
use rust_i18n::t;

/// Render the reusable primitives state matrix.
/// As `components` publishes `gallery_section(..)` helpers in `crate::ui::components`,
/// wire each primitive row into this section.
pub(crate) fn render_components_section(theme: &VivaTheme) -> AnyElement {
    let states = [
        t!("gallery.section.state_default").into_owned(),
        t!("gallery.section.state_hover").into_owned(),
        t!("gallery.section.state_pressed").into_owned(),
        t!("gallery.section.state_focus").into_owned(),
        t!("gallery.section.state_disabled").into_owned(),
        t!("gallery.section.state_selected").into_owned(),
        t!("gallery.section.state_loading").into_owned(),
    ];

    let mut legend = div().flex().flex_wrap().gap(theme.spacing.xs);
    for state in states {
        legend = legend.child(
            div()
                .px(theme.spacing.sm)
                .py(theme.spacing.xs)
                .rounded(theme.radii.sm)
                .bg(theme.colors.bg.elevated)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .text_size(theme.typography.caption)
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.colors.text.secondary)
                .child(SharedString::from(state)),
        );
    }

    let pending_banner = div()
        .p(theme.spacing.md)
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.window)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .text_size(theme.typography.body)
        .text_color(theme.colors.text.secondary)
        .child(SharedString::from(
            t!("gallery.section.components_pending").into_owned(),
        ));

    let body = div()
        .flex()
        .flex_col()
        .gap(theme.spacing.md)
        .child(legend)
        .child(pending_banner);

    gallery_card(
        theme,
        t!("gallery.section.components").into_owned(),
        t!("gallery.section.components_desc").into_owned(),
        body,
    )
    .into_any_element()
}
