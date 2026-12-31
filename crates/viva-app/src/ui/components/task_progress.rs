//! Unified `TaskProgress` pattern (stage label + determinate/indeterminate bar + cancel)
//! for agent thinking, CoreAI inference, and export jobs.

use crate::ui::components::ClickHandler;
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant};
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    App, ClickEvent, ElementId, IntoElement, ParentElement, RenderOnce, SharedString, Styled,
    Window, div, prelude::FluentBuilder as _,
};
use gpui_component::progress::Progress;
use gpui_component::spinner::Spinner;
use gpui_component::{Sizable, Size};
use rust_i18n::t;
use std::rc::Rc;

/// Determinate (`0.0..=1.0`) vs indeterminate progress mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TaskProgressMode {
    /// Progress fraction in `0.0..=1.0` (clamped; `NaN` becomes `0.0`).
    Determinate(f32),
    /// Unknown total duration; shows animated indicator unless Reduce Motion is enabled.
    Indeterminate,
}

impl TaskProgressMode {
    /// Convert to a percentage `0.0..=100.0` for display and `gpui_component::progress::Progress`.
    pub fn percent(self) -> Option<f32> {
        match self {
            Self::Determinate(fraction) => {
                let clamped = if fraction.is_nan() {
                    0.0
                } else {
                    fraction.clamp(0.0, 1.0)
                };
                Some(clamped * 100.0)
            }
            Self::Indeterminate => None,
        }
    }
}

/// Shared progress surface for background operations.
#[derive(IntoElement)]
pub struct TaskProgress {
    id: ElementId,
    stage: SharedString,
    detail: Option<SharedString>,
    mode: TaskProgressMode,
    cancel_label: Option<SharedString>,
    on_cancel: Option<ClickHandler>,
    compact: bool,
}

impl TaskProgress {
    pub fn new(id: impl Into<ElementId>, stage: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            stage: stage.into(),
            detail: None,
            mode: TaskProgressMode::Indeterminate,
            cancel_label: None,
            on_cancel: None,
            compact: false,
        }
    }

    pub fn indeterminate(mut self) -> Self {
        self.mode = TaskProgressMode::Indeterminate;
        self
    }

    /// Set determinate progress fraction in `0.0..=1.0`.
    pub fn progress(mut self, fraction: f32) -> Self {
        self.mode = TaskProgressMode::Determinate(fraction);
        self
    }

    pub fn mode(mut self, mode: TaskProgressMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn detail(mut self, detail: impl Into<SharedString>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn cancel_label(mut self, label: impl Into<SharedString>) -> Self {
        self.cancel_label = Some(label.into());
        self
    }

    pub fn on_cancel(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_cancel = Some(Rc::new(handler));
        self
    }

    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }
}

impl RenderOnce for TaskProgress {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme();
        let bar_id: ElementId = (self.id.clone(), "bar").into();
        let cancel_id: ElementId = (self.id.clone(), "cancel").into();
        let percent = self.mode.percent();
        let is_indeterminate = percent.is_none();
        let cancel_label = self
            .cancel_label
            .unwrap_or_else(|| SharedString::from(t!("components.progress.cancel").into_owned()));
        let stage_for_ax = self.stage.clone();
        let pad = if self.compact {
            t.spacing.sm
        } else {
            t.spacing.md
        };

        let bar = Progress::new(bar_id)
            .with_size(Size::XSmall)
            .color(t.colors.border.focus)
            .loading(is_indeterminate)
            .accessibility_label(stage_for_ax)
            .when_some(percent, |p, pct| p.value(pct));

        div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(t.spacing.sm)
            .p(pad)
            .rounded(t.radii.md)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(t.colors.border.subtle)
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(t.spacing.sm)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .gap(t.spacing.sm)
                            .child(if t.motion.reduce_motion {
                                Icon::new(IconName::Loader)
                                    .size(IconSize::Sm)
                                    .color(t.colors.border.focus)
                                    .into_any_element()
                            } else {
                                Spinner::new()
                                    .with_size(Size::Size(IconSize::Sm.pixels(t)))
                                    .color(t.colors.border.focus)
                                    .into_any_element()
                            })
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(t.typography.label)
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(t.colors.text.primary)
                                    .child(self.stage),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap(t.spacing.sm)
                            .when_some(percent, |row, pct| {
                                let rounded = pct.round() as i32;
                                let label = t!("components.progress.percent", value = rounded);
                                row.child(
                                    div()
                                        .text_size(t.typography.caption)
                                        .text_color(t.colors.text.secondary)
                                        .child(label.into_owned()),
                                )
                            })
                            .when_some(self.on_cancel, |row, handler| {
                                row.child(
                                    Button::new(cancel_id)
                                        .label(cancel_label)
                                        .icon(IconName::Close)
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Sm)
                                        .on_click(move |ev, window, cx| handler(ev, window, cx)),
                                )
                            }),
                    ),
            )
            .child(bar)
            .when_some(self.detail, |this, detail| {
                this.child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(t.typography.caption)
                        .text_color(t.colors.text.tertiary)
                        .child(detail),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinate_progress_clamps_and_handles_nan() {
        assert_eq!(TaskProgressMode::Determinate(0.42).percent(), Some(42.0));
        assert_eq!(TaskProgressMode::Determinate(-0.5).percent(), Some(0.0));
        assert_eq!(TaskProgressMode::Determinate(1.75).percent(), Some(100.0));
        assert_eq!(TaskProgressMode::Determinate(f32::NAN).percent(), Some(0.0));
        assert_eq!(TaskProgressMode::Indeterminate.percent(), None);
    }
}
