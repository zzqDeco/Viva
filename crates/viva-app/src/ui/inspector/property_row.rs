//! Reusable `PropertyRow` and `ScrubSlider` primitives for the Inspector.

use crate::ui::components::{ButtonSize, ButtonVariant, IconButton, IconName};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    AnyElement, App, Bounds, CursorStyle, ElementId, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, MouseDownEvent, ParentElement, Pixels, RenderOnce, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use rust_i18n::t;
use std::rc::Rc;

/// Structural slider geometry constants (not theme color/spacing tokens).
const SLIDER_HIT_HEIGHT_PX: f32 = 18.0;
const SLIDER_TRACK_HEIGHT_PX: f32 = 4.0;
const SLIDER_THUMB_SIZE_PX: f32 = 12.0;
const SLIDER_MIN_FILL_PX: f32 = 2.0;
const SLIDER_FOCUS_RING_PX: f32 = 2.0;
const PROPERTY_LABEL_MIN_W_PX: f32 = 88.0;

/// Computes the next clamped slider value after a keyboard nudge step.
///
/// - Normal arrow key: 1 base step (`span / 100`, minimum `0.01` for floats or `1` for ints).
/// - `coarse` (`Shift`): 10× base step.
/// - `fine` (`Alt` / `Option`): 0.1× base step (floats only).
pub fn nudge_slider_value(
    current: f64,
    min: f64,
    max: f64,
    is_int: bool,
    direction: i32,
    coarse: bool,
    fine: bool,
) -> f64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let span = (hi - lo).abs();
    if span <= 1e-9 || direction == 0 {
        return current.clamp(lo, hi);
    }

    let base_step = if is_int {
        if span <= 20.0 {
            1.0
        } else if span <= 100.0 {
            2.0
        } else {
            (span / 50.0).round().max(1.0)
        }
    } else if span <= 2.0 {
        0.02
    } else if span <= 10.0 {
        0.1
    } else if span <= 100.0 {
        1.0
    } else if span <= 360.0 {
        5.0
    } else {
        (span / 100.0).max(0.01)
    };

    let multiplier = if coarse {
        10.0
    } else if fine && !is_int {
        0.1
    } else {
        1.0
    };

    let raw = current + base_step * multiplier * direction.signum() as f64;
    if is_int {
        raw.round().clamp(lo, hi)
    } else {
        ((raw * 1000.0).round() / 1000.0).clamp(lo, hi)
    }
}

/// Returns `true` when `current` differs noticeably from `default`.
pub fn value_differs_from_default(current: f64, default: f64) -> bool {
    (current - default).abs() > 1e-4
}

/// Callback invoked when the user clicks a reset button or presses a reset shortcut.
pub type ResetCallback = Rc<dyn Fn(&mut Window, &mut App)>;

/// Clean two-column Inspector row: label on left, formatted readout + optional reset on top-right,
/// and an optional full-width control (such as [`ScrubSlider`]) below.
#[derive(IntoElement)]
pub struct PropertyRow {
    id: ElementId,
    label: SharedString,
    value_text: Option<SharedString>,
    reset_tooltip: Option<SharedString>,
    can_reset: bool,
    disabled: bool,
    on_reset: Option<ResetCallback>,
    inline_control: Option<AnyElement>,
    below_control: Option<AnyElement>,
}

impl PropertyRow {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            value_text: None,
            reset_tooltip: None,
            can_reset: false,
            disabled: false,
            on_reset: None,
            inline_control: None,
            below_control: None,
        }
    }

    pub fn value_text(mut self, text: impl Into<SharedString>) -> Self {
        self.value_text = Some(text.into());
        self
    }

    pub fn can_reset(mut self, can_reset: bool) -> Self {
        self.can_reset = can_reset;
        self
    }

    pub fn reset_tooltip(mut self, tooltip: impl Into<SharedString>) -> Self {
        self.reset_tooltip = Some(tooltip.into());
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    pub fn on_reset(mut self, handler: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_reset = Some(Rc::new(handler));
        self
    }

    /// Places a compact control (toggle, badge, stepper, swatch readout) inline on the right.
    pub fn inline(mut self, element: impl IntoElement) -> Self {
        self.inline_control = Some(element.into_any_element());
        self
    }

    /// Places a full-width control (such as [`ScrubSlider`] or color swatches) below the label row.
    pub fn below(mut self, element: impl IntoElement) -> Self {
        self.below_control = Some(element.into_any_element());
        self
    }
}

impl RenderOnce for PropertyRow {
    fn render(self, _window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let reset_id: ElementId = (self.id.clone(), "reset").into();
        let reset_tip = self
            .reset_tooltip
            .unwrap_or_else(|| SharedString::from(t!("common.action.reset_default").into_owned()));

        let mut right_group = div()
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(t.spacing.xs);

        if let Some(vt) = self.value_text {
            right_group = right_group.child(
                div()
                    .text_size(t.typography.caption)
                    .font_family("Menlo")
                    .text_color(if self.disabled {
                        t.colors.text.tertiary
                    } else {
                        t.colors.text.primary
                    })
                    .child(vt),
            );
        }

        if let Some(inline) = self.inline_control {
            right_group = right_group.child(inline);
        }

        if let Some(on_reset) = self.on_reset
            && self.can_reset
            && !self.disabled
        {
            right_group = right_group.child(
                IconButton::new(reset_id, IconName::RotateCcw)
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Sm)
                    .tooltip(reset_tip)
                    .accessibility_label(SharedString::from(
                        t!("inspector.slider.reset", name = self.label.as_ref()).into_owned(),
                    ))
                    .on_click(move |_, window, cx| {
                        on_reset(window, cx);
                    }),
            );
        }

        div()
            .id(self.id)
            .w_full()
            .flex()
            .flex_col()
            .gap(t.spacing.xs)
            .when(self.disabled, |this| this.opacity(0.6))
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
                            .min_w(px(PROPERTY_LABEL_MIN_W_PX))
                            .truncate()
                            .text_size(t.typography.label)
                            .text_color(if self.disabled {
                                t.colors.text.tertiary
                            } else {
                                t.colors.text.secondary
                            })
                            .child(self.label),
                    )
                    .child(right_group),
            )
            .when_some(self.below_control, |this, below| this.child(below))
    }
}

/// Callback invoked when the user clicks down on a [`ScrubSlider`] track with measured bounds.
pub type SliderPointerDownFn = Rc<dyn Fn(f32, Bounds<Pixels>, &mut Window, &mut App)>;
/// Callback invoked when the user changes a [`ScrubSlider`] via keyboard (`Arrow`, `Home`, `End`, reset).
pub type SliderValueChangeFn = Rc<dyn Fn(f64, &mut Window, &mut App)>;

/// Token-styled precision scrub slider supporting mouse drag, keyboard nudging, and reset-to-default.
#[derive(IntoElement)]
pub struct ScrubSlider {
    id: ElementId,
    label: SharedString,
    value: f64,
    min: f64,
    max: f64,
    default: f64,
    is_int: bool,
    disabled: bool,
    bounds_sink: Option<Rc<dyn Fn(Bounds<Pixels>)>>,
    on_pointer_down: Option<SliderPointerDownFn>,
    on_change: Option<SliderValueChangeFn>,
    on_reset: Option<ResetCallback>,
}

impl ScrubSlider {
    pub fn new(
        id: impl Into<ElementId>,
        label: impl Into<SharedString>,
        value: f64,
        min: f64,
        max: f64,
        default: f64,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            value,
            min,
            max,
            default,
            is_int: false,
            disabled: false,
            bounds_sink: None,
            on_pointer_down: None,
            on_change: None,
            on_reset: None,
        }
    }

    pub fn is_int(mut self, is_int: bool) -> Self {
        self.is_int = is_int;
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Receives the prepainted track bounds so the host view can continue live mouse dragging.
    pub fn on_bounds(mut self, sink: impl Fn(Bounds<Pixels>) + 'static) -> Self {
        self.bounds_sink = Some(Rc::new(sink));
        self
    }

    /// Fires on left mouse-down with `(mouse_x, track_bounds)`.
    pub fn on_pointer_down(
        mut self,
        handler: impl Fn(f32, Bounds<Pixels>, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_pointer_down = Some(Rc::new(handler));
        self
    }

    /// Fires on keyboard nudges (`ArrowLeft`/`ArrowRight`/`ArrowDown`/`ArrowUp`/`Home`/`End`).
    pub fn on_change(mut self, handler: impl Fn(f64, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }

    /// Fires when the user presses `Backspace`, `Delete`, or `r` while focused.
    pub fn on_reset(mut self, handler: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_reset = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for ScrubSlider {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let (lo, hi) = if self.min <= self.max {
            (self.min, self.max)
        } else {
            (self.max, self.min)
        };
        let ratio = if (hi - lo).abs() > 1e-9 {
            ((self.value - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let default_ratio = if (hi - lo).abs() > 1e-9 {
            ((self.default - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let bounds_state = window.use_keyed_state((self.id.clone(), "bounds"), cx, |_, _| {
            Option::<Bounds<Pixels>>::None
        });
        let is_focused = focus_handle.is_focused(window);
        let disabled = self.disabled;
        let value = self.value;
        let default = self.default;
        let is_int = self.is_int;
        let bounds_sink = self.bounds_sink;
        let bounds_state_for_paint = bounds_state.clone();
        let on_pointer_down = self.on_pointer_down;
        let on_change = self.on_change;
        let on_reset = self.on_reset;
        let focus_for_down = focus_handle.clone();

        let track_color = if disabled {
            t.colors.bg.hover
        } else {
            t.colors.bg.elevated
        };
        let fill_color = if disabled {
            t.colors.text.tertiary
        } else {
            t.colors.accent
        };
        let thumb_bg = if is_focused {
            t.colors.accent
        } else {
            t.colors.text.primary
        };
        let thumb_border = if is_focused {
            t.colors.text.on_accent
        } else {
            t.colors.border.strong
        };

        let show_default_tick = default_ratio > 0.02 && default_ratio < 0.98;
        let fill_width_pct = gpui::relative(ratio);
        let thumb_left_pct = gpui::relative(ratio);
        let tick_left_pct = gpui::relative(default_ratio);

        div()
            .w_full()
            .px(px(SLIDER_THUMB_SIZE_PX / 2.0))
            .on_children_prepainted(move |bounds_list, _, cx| {
                if let Some(first) = bounds_list.first().copied() {
                    bounds_state_for_paint.update(cx, |slot, _| *slot = Some(first));
                    if let Some(ref sink) = bounds_sink {
                        sink(first);
                    }
                }
            })
            .child(
                div()
                    .id(self.id)
                    .relative()
                    .w_full()
                    .h(px(SLIDER_HIT_HEIGHT_PX))
                    .flex()
                    .items_center()
                    .rounded(t.radii.sm)
                    .when(!disabled, |this| {
                        this.cursor(CursorStyle::ResizeLeftRight)
                            .track_focus(&focus_handle)
                            .tab_index(0)
                    })
                    .when(is_focused && !disabled, |this| {
                        this.border(px(SLIDER_FOCUS_RING_PX))
                            .border_color(t.colors.border.focus)
                    })
                    .accessibility_id(self.label)
                    .when(!disabled, |this| {
                        this.on_mouse_down(
                            MouseButton::Left,
                            move |event: &MouseDownEvent, window, cx| {
                                window.focus(&focus_for_down, cx);
                                if let Some(bounds) = *bounds_state.read(cx)
                                    && let Some(ref handler) = on_pointer_down
                                {
                                    handler(f32::from(event.position.x), bounds, window, cx);
                                }
                                cx.stop_propagation();
                            },
                        )
                        .on_key_down(
                            move |event: &KeyDownEvent, window, cx| {
                                let key = event.keystroke.key.as_str();
                                let mods = event.keystroke.modifiers;
                                match key {
                                    "left" | "down" => {
                                        if let Some(ref handler) = on_change {
                                            let next = nudge_slider_value(
                                                value, lo, hi, is_int, -1, mods.shift, mods.alt,
                                            );
                                            handler(next, window, cx);
                                            cx.stop_propagation();
                                        }
                                    }
                                    "right" | "up" => {
                                        if let Some(ref handler) = on_change {
                                            let next = nudge_slider_value(
                                                value, lo, hi, is_int, 1, mods.shift, mods.alt,
                                            );
                                            handler(next, window, cx);
                                            cx.stop_propagation();
                                        }
                                    }
                                    "home" => {
                                        if let Some(ref handler) = on_change {
                                            handler(lo, window, cx);
                                            cx.stop_propagation();
                                        }
                                    }
                                    "end" => {
                                        if let Some(ref handler) = on_change {
                                            handler(hi, window, cx);
                                            cx.stop_propagation();
                                        }
                                    }
                                    "backspace" | "delete" | "r" => {
                                        if let Some(ref handler) = on_reset {
                                            handler(window, cx);
                                            cx.stop_propagation();
                                        } else if let Some(ref handler) = on_change {
                                            handler(default, window, cx);
                                            cx.stop_propagation();
                                        }
                                    }
                                    _ => {}
                                }
                            },
                        )
                    })
                    .child(
                        div()
                            .relative()
                            .w_full()
                            .h(px(SLIDER_TRACK_HEIGHT_PX))
                            .rounded(t.radii.full)
                            .bg(track_color)
                            .border_1()
                            .border_color(t.colors.border.subtle)
                            .child(
                                div()
                                    .h_full()
                                    .min_w(px(if ratio > 0.0 { SLIDER_MIN_FILL_PX } else { 0.0 }))
                                    .w(fill_width_pct)
                                    .rounded(t.radii.full)
                                    .bg(fill_color),
                            )
                            .when(show_default_tick, |track| {
                                track.child(
                                    div()
                                        .absolute()
                                        .left(tick_left_pct)
                                        .top(px(-SLIDER_MIN_FILL_PX))
                                        .w(px(SLIDER_MIN_FILL_PX))
                                        .h(px(SLIDER_TRACK_HEIGHT_PX + SLIDER_MIN_FILL_PX * 2.0))
                                        .rounded(t.radii.full)
                                        .bg(t.colors.border.strong),
                                )
                            }),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(thumb_left_pct)
                            .ml(px(-SLIDER_THUMB_SIZE_PX / 2.0))
                            .w(px(SLIDER_THUMB_SIZE_PX))
                            .h(px(SLIDER_THUMB_SIZE_PX))
                            .rounded(t.radii.full)
                            .bg(thumb_bg)
                            .border_1()
                            .border_color(thumb_border)
                            .when(disabled, |this| this.opacity(0.6)),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nudge_slider_respects_bounds_and_modifiers() {
        let base = nudge_slider_value(0.5, 0.0, 1.0, false, 1, false, false);
        assert!((base - 0.52).abs() < 1e-6);

        let fine = nudge_slider_value(0.5, 0.0, 1.0, false, 1, false, true);
        assert!((fine - 0.502).abs() < 1e-6);

        let coarse = nudge_slider_value(0.5, 0.0, 1.0, false, 1, true, false);
        assert!((coarse - 0.7).abs() < 1e-6);

        let clamped_hi = nudge_slider_value(0.95, 0.0, 1.0, false, 1, true, false);
        assert!((clamped_hi - 1.0).abs() < 1e-6);

        let clamped_lo = nudge_slider_value(0.05, 0.0, 1.0, false, -1, true, false);
        assert!((clamped_lo - 0.0).abs() < 1e-6);

        let int_step = nudge_slider_value(5.0, 0.0, 10.0, true, -1, false, false);
        assert_eq!(int_step, 4.0);
    }

    #[test]
    fn value_differs_handles_epsilon() {
        assert!(!value_differs_from_default(1.0, 1.00001));
        assert!(value_differs_from_default(1.0, 1.05));
    }
}
