//! `SegmentedControl` primitive (e.g. Timeline ⇄ Transcript switch).

use crate::ui::components::IndexHandler;
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    App, ClickEvent, ElementId, FocusHandle, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _,
};
use gpui_component::tooltip::Tooltip;
use rust_i18n::t;
use std::rc::Rc;

/// Compute the wrapped target segment index when moving by `delta` (`-1` or `+1`).
pub fn wrap_segment_index(current: usize, len: usize, delta: isize) -> usize {
    if len == 0 {
        return 0;
    }
    let len_i = len as isize;
    ((current as isize + delta).rem_euclid(len_i)) as usize
}

/// Find the next enabled segment index moving in direction `delta` (`-1` or `+1`),
/// wrapping around and skipping any disabled segments.
/// Returns `None` if `disabled` is empty or every segment is disabled.
pub fn next_enabled_segment_index(
    current: usize,
    disabled: &[bool],
    delta: isize,
) -> Option<usize> {
    let len = disabled.len();
    if len == 0 {
        return None;
    }
    let step = if delta < 0 { -1 } else { 1 };
    let mut idx = current.min(len - 1);
    for _ in 0..len {
        idx = wrap_segment_index(idx, len, step);
        if !disabled[idx] {
            return Some(idx);
        }
    }
    None
}

/// Single option inside a [`SegmentedControl`].
#[derive(Debug, Clone)]
pub struct SegmentItem {
    pub label: SharedString,
    pub icon: Option<IconName>,
    pub tooltip: Option<SharedString>,
    pub disabled: bool,
}

impl SegmentItem {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            icon: None,
            tooltip: None,
            disabled: false,
        }
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn tooltip(mut self, tooltip: impl Into<SharedString>) -> Self {
        self.tooltip = Some(tooltip.into());
        self
    }

    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

/// Accessible segmented control with keyboard focus ring and arrow-key navigation.
#[derive(IntoElement)]
pub struct SegmentedControl {
    id: ElementId,
    items: Vec<SegmentItem>,
    selected: usize,
    compact: bool,
    accessibility_label: Option<SharedString>,
    on_change: Option<IndexHandler>,
}

impl SegmentedControl {
    pub fn new(id: impl Into<ElementId>, items: Vec<SegmentItem>) -> Self {
        Self {
            id: id.into(),
            items,
            selected: 0,
            compact: false,
            accessibility_label: None,
            on_change: None,
        }
    }

    pub fn selected(mut self, index: usize) -> Self {
        self.selected = index;
        self
    }

    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }

    pub fn accessibility_label(mut self, label: impl Into<SharedString>) -> Self {
        self.accessibility_label = Some(label.into());
        self
    }

    pub fn on_change(mut self, handler: impl Fn(usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for SegmentedControl {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let len = self.items.len();
        let selected = if len == 0 {
            0
        } else {
            self.selected.min(len - 1)
        };
        let group_label = self.accessibility_label.unwrap_or_else(|| {
            SharedString::from(t!("components.segmented.group_label").into_owned())
        });
        let py = if self.compact {
            gpui::Pixels::ZERO
        } else {
            t.spacing.xs
        };
        let text_size = if self.compact {
            t.typography.caption
        } else {
            t.typography.label
        };

        let disabled_flags: Rc<Vec<bool>> =
            Rc::new(self.items.iter().map(|item| item.disabled).collect());
        let focus_handles: Rc<Vec<FocusHandle>> = Rc::new(
            (0..len)
                .map(|idx| {
                    window
                        .use_keyed_state(
                            (
                                self.id.clone(),
                                SharedString::from(format!("seg-focus-{idx}")),
                            ),
                            cx,
                            |_, cx| cx.focus_handle(),
                        )
                        .read(cx)
                        .clone()
                })
                .collect(),
        );

        let mut container = div()
            .id(self.id.clone())
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .p(t.spacing.xs)
            .rounded(t.radii.md)
            .bg(t.colors.bg.sidebar)
            .border_1()
            .border_color(t.colors.border.subtle)
            .aria_label(group_label);

        for (idx, item) in self.items.into_iter().enumerate() {
            let active = idx == selected;
            let seg_id: ElementId =
                (self.id.clone(), SharedString::from(format!("seg-{idx}"))).into();
            let focus_handle = focus_handles[idx].clone();
            let is_focused = focus_handle.is_focused(window);
            let on_change_click = self.on_change.clone();
            let on_change_key = self.on_change.clone();
            let disabled_for_key = disabled_flags.clone();
            let handles_for_key = focus_handles.clone();
            let disabled = item.disabled;
            let fg = if active {
                t.colors.text.primary
            } else {
                t.colors.text.secondary
            };

            container = container.child(
                div()
                    .id(seg_id)
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(t.spacing.xs)
                    .px(t.spacing.sm)
                    .py(py)
                    .rounded(t.radii.sm)
                    .text_size(text_size)
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(fg)
                    .bg(if active {
                        t.colors.bg.elevated
                    } else {
                        gpui::transparent_black()
                    })
                    .border_1()
                    .border_color(if is_focused {
                        t.colors.border.focus
                    } else if active {
                        t.colors.border.subtle
                    } else {
                        gpui::transparent_black()
                    })
                    .when(disabled, |el| el.opacity(0.5))
                    .when(!disabled, |el| {
                        el.cursor_pointer()
                            .track_focus(&focus_handle)
                            .tab_index(0)
                            .when(!active, |el| {
                                el.hover(|s| {
                                    s.bg(t.colors.bg.hover).text_color(t.colors.text.primary)
                                })
                            })
                            .when_some(on_change_click, |el, handler| {
                                el.on_click(move |_: &ClickEvent, window, cx| {
                                    handler(idx, window, cx);
                                })
                            })
                            .on_key_down(move |ev: &KeyDownEvent, window, cx| {
                                match ev.keystroke.key.as_str() {
                                    "enter" | "space" => {
                                        if let Some(handler) = &on_change_key {
                                            handler(idx, window, cx);
                                        }
                                        cx.stop_propagation();
                                    }
                                    "left" | "arrowleft" => {
                                        if let Some(target) =
                                            next_enabled_segment_index(idx, &disabled_for_key, -1)
                                        {
                                            if let Some(handle) = handles_for_key.get(target) {
                                                window.focus(handle, cx);
                                            }
                                            if let Some(handler) = &on_change_key {
                                                handler(target, window, cx);
                                            }
                                            cx.stop_propagation();
                                        }
                                    }
                                    "right" | "arrowright" => {
                                        if let Some(target) =
                                            next_enabled_segment_index(idx, &disabled_for_key, 1)
                                        {
                                            if let Some(handle) = handles_for_key.get(target) {
                                                window.focus(handle, cx);
                                            }
                                            if let Some(handler) = &on_change_key {
                                                handler(target, window, cx);
                                            }
                                            cx.stop_propagation();
                                        }
                                    }
                                    _ => {}
                                }
                            })
                    })
                    .when_some(item.tooltip, |el, tip| {
                        el.tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
                    })
                    .when_some(item.icon, |el, icon_name| {
                        el.child(Icon::new(icon_name).size(IconSize::Sm).color(fg))
                    })
                    .when(!item.label.is_empty(), |el| el.child(item.label)),
            );
        }

        container
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_segment_index_wraps_both_directions() {
        assert_eq!(wrap_segment_index(0, 2, -1), 1);
        assert_eq!(wrap_segment_index(1, 2, 1), 0);
        assert_eq!(wrap_segment_index(0, 3, 1), 1);
        assert_eq!(wrap_segment_index(0, 3, -1), 2);
        assert_eq!(wrap_segment_index(2, 0, 1), 0);
    }

    #[test]
    fn next_enabled_segment_index_skips_disabled_and_wraps() {
        // Middle segment disabled: [enabled, disabled, enabled]
        let flags = [false, true, false];
        assert_eq!(next_enabled_segment_index(0, &flags, 1), Some(2));
        assert_eq!(next_enabled_segment_index(2, &flags, -1), Some(0));
        assert_eq!(next_enabled_segment_index(2, &flags, 1), Some(0));
        assert_eq!(next_enabled_segment_index(0, &flags, -1), Some(2));

        // Only one enabled segment returns itself on wrap.
        let single = [true, false, true];
        assert_eq!(next_enabled_segment_index(1, &single, 1), Some(1));
        assert_eq!(next_enabled_segment_index(1, &single, -1), Some(1));

        // All disabled or empty returns None.
        assert_eq!(next_enabled_segment_index(0, &[true, true], 1), None);
        assert_eq!(next_enabled_segment_index(0, &[], 1), None);
    }
}
