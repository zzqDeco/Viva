//! Collapsible `Section` container wrapping `gpui_component::collapsible::Collapsible`.

use crate::ui::components::ToggleHandler;
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    AnyElement, App, ClickEvent, ElementId, InteractiveElement, IntoElement, KeyDownEvent,
    ParentElement, RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _,
};
use gpui_component::collapsible::Collapsible;
use rust_i18n::t;
use std::rc::Rc;

/// Collapsible panel section with keyboard-focusable trigger, visible focus ring,
/// optional icon/count badge/trailing action, and Reduce Motion-aware reveal.
#[derive(IntoElement)]
pub struct Section {
    id: ElementId,
    title: SharedString,
    icon: Option<IconName>,
    meta: Option<SharedString>,
    open: bool,
    body_padded: bool,
    on_toggle: Option<ToggleHandler>,
    trailing: Option<AnyElement>,
    children: Vec<AnyElement>,
}

impl Section {
    pub fn new(id: impl Into<ElementId>, title: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            icon: None,
            meta: None,
            open: true,
            body_padded: true,
            on_toggle: None,
            trailing: None,
            children: Vec::new(),
        }
    }

    pub fn icon(mut self, icon: impl Into<IconName>) -> Self {
        self.icon = Some(icon.into());
        self
    }

    pub fn meta(mut self, meta: impl Into<SharedString>) -> Self {
        self.meta = Some(meta.into());
        self
    }

    pub fn open(mut self, open: bool) -> Self {
        self.open = open;
        self
    }

    /// Control whether `Section` applies default single-layer body padding (`true` by default).
    /// Set `false` when callers already supply their own inner padding container.
    pub fn padded(mut self, padded: bool) -> Self {
        self.body_padded = padded;
        self
    }

    pub fn trailing(mut self, element: impl IntoElement) -> Self {
        self.trailing = Some(element.into_any_element());
        self
    }

    pub fn on_toggle(mut self, handler: impl Fn(bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_toggle = Some(Rc::new(handler));
        self
    }
}

impl ParentElement for Section {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.children.extend(elements);
    }
}

impl RenderOnce for Section {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let trigger_id: ElementId = (self.id.clone(), "trigger").into();
        let motion_id: ElementId = (self.id.clone(), "motion").into();
        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let is_focused = focus_handle.is_focused(window);
        let open = self.open;
        let chevron = if open {
            IconName::ChevronDown
        } else {
            IconName::ChevronRight
        };
        let state_label = if open {
            t!("components.icon_button.collapse")
        } else {
            t!("components.icon_button.expand")
        };

        let on_toggle_click = self.on_toggle.clone();
        let on_toggle_key = self.on_toggle;

        let trigger = div()
            .id(trigger_id)
            .flex()
            .items_center()
            .justify_between()
            .w_full()
            .gap(t.spacing.sm)
            .px(t.spacing.md)
            .py(t.spacing.sm)
            .rounded(t.radii.sm)
            .cursor_pointer()
            .track_focus(&focus_handle)
            .tab_index(0)
            .border_1()
            .border_color(if is_focused {
                t.colors.border.focus
            } else {
                gpui::transparent_black()
            })
            .hover(|s| s.bg(t.colors.bg.hover))
            .active(|s| s.bg(t.colors.bg.selected))
            .aria_label(SharedString::from(format!(
                "{} — {}",
                self.title,
                state_label.into_owned()
            )))
            .when_some(on_toggle_click, |el, handler| {
                el.on_click(move |_: &ClickEvent, window, cx| {
                    handler(!open, window, cx);
                })
            })
            .when_some(on_toggle_key, |el, handler| {
                el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                    if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                        handler(!open, window, cx);
                        cx.stop_propagation();
                    }
                })
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(t.spacing.sm)
                    .child(
                        Icon::new(chevron)
                            .size(IconSize::Sm)
                            .color(t.colors.text.tertiary),
                    )
                    .when_some(self.icon, |row, icon_name| {
                        row.child(
                            Icon::new(icon_name)
                                .size(IconSize::Sm)
                                .color(t.colors.text.secondary),
                        )
                    })
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .text_size(t.typography.label)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.colors.text.primary)
                            .child(self.title),
                    )
                    .when_some(self.meta, |row, meta| {
                        row.child(
                            div()
                                .flex_shrink_0()
                                .text_size(t.typography.caption)
                                .text_color(t.colors.text.tertiary)
                                .child(meta),
                        )
                    }),
            )
            .when_some(self.trailing, |row, el| {
                row.child(div().flex_shrink_0().child(el))
            });

        let body = div()
            .w_full()
            .flex()
            .flex_col()
            .gap(t.spacing.sm)
            .when(self.body_padded, |el| el.px(t.spacing.md).pb(t.spacing.md))
            .children(self.children);

        let mut collapsible = Collapsible::new().open(open).child(trigger).content(body);
        if !t.motion.reduce_motion {
            collapsible = collapsible.motion_id(motion_id);
        }

        div()
            .w_full()
            .flex()
            .flex_col()
            .border_b_1()
            .border_color(t.colors.border.subtle)
            .child(collapsible)
    }
}
