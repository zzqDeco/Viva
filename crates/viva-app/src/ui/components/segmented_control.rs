//! `SegmentedControl` primitive (e.g. Timeline ⇄ Transcript switch).

use crate::ui::components::IndexHandler;
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    App, ClickEvent, ElementId, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _,
};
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

/// Single option inside a [`SegmentedControl`].
#[derive(Debug, Clone)]
pub struct SegmentItem {
    pub label: SharedString,
    pub icon: Option<IconName>,
    pub disabled: bool,
}

impl SegmentItem {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            icon: None,
            disabled: false,
        }
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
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
            let focus_handle = window
                .use_keyed_state(
                    (
                        self.id.clone(),
                        SharedString::from(format!("seg-focus-{idx}")),
                    ),
                    cx,
                    |_, cx| cx.focus_handle(),
                )
                .read(cx)
                .clone();
            let is_focused = focus_handle.is_focused(window);
            let on_change_click = self.on_change.clone();
            let on_change_key = self.on_change.clone();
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
                            .when_some(on_change_key, |el, handler| {
                                el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                                    match ev.keystroke.key.as_str() {
                                        "enter" | "space" => {
                                            handler(idx, window, cx);
                                            cx.stop_propagation();
                                        }
                                        "left" | "arrowleft" => {
                                            handler(
                                                wrap_segment_index(selected, len, -1),
                                                window,
                                                cx,
                                            );
                                            cx.stop_propagation();
                                        }
                                        "right" | "arrowright" => {
                                            handler(
                                                wrap_segment_index(selected, len, 1),
                                                window,
                                                cx,
                                            );
                                            cx.stop_propagation();
                                        }
                                        _ => {}
                                    }
                                })
                            })
                    })
                    .when_some(item.icon, |el, icon_name| {
                        el.child(Icon::new(icon_name).size(IconSize::Sm).color(fg))
                    })
                    .child(item.label),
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
}
