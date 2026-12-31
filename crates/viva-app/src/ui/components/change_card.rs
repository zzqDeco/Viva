//! Reusable `ChangeCardView` primitive summarizing timeline edits with `+added`/`-removed`/`~changed`
//! badges, selection highlight, and one-click `Restore to before` / `Restored` actions.

use crate::ui::components::ClickHandler;
use crate::ui::components::badge::{Badge, BadgeVariant};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant};
use crate::ui::components::icon::{Icon, IconName, IconSize};
use crate::ui::theme::ActiveVivaTheme;
use gpui::{
    App, ClickEvent, ElementId, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    RenderOnce, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _,
};
use rust_i18n::t;
use std::rc::Rc;

/// Reusable change summary card for revision-bound assistant edits.
#[derive(IntoElement)]
pub struct ChangeCardView {
    id: ElementId,
    title: SharedString,
    subtitle: Option<SharedString>,
    added: usize,
    removed: usize,
    changed: usize,
    highlighted: bool,
    restored: bool,
    can_restore: bool,
    restore_disabled_reason: Option<SharedString>,
    on_select: Option<ClickHandler>,
    on_restore: Option<ClickHandler>,
}

impl ChangeCardView {
    pub fn new(id: impl Into<ElementId>, title: impl Into<SharedString>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            subtitle: None,
            added: 0,
            removed: 0,
            changed: 0,
            highlighted: false,
            restored: false,
            can_restore: true,
            restore_disabled_reason: None,
            on_select: None,
            on_restore: None,
        }
    }

    pub fn subtitle(mut self, subtitle: impl Into<SharedString>) -> Self {
        self.subtitle = Some(subtitle.into());
        self
    }

    pub fn added(mut self, count: usize) -> Self {
        self.added = count;
        self
    }

    pub fn removed(mut self, count: usize) -> Self {
        self.removed = count;
        self
    }

    pub fn changed(mut self, count: usize) -> Self {
        self.changed = count;
        self
    }

    pub fn counts(mut self, added: usize, removed: usize, changed: usize) -> Self {
        self.added = added;
        self.removed = removed;
        self.changed = changed;
        self
    }

    /// Highlight the card border (e.g. when its diff regions are active on the timeline).
    pub fn highlighted(mut self, highlighted: bool) -> Self {
        self.highlighted = highlighted;
        self
    }

    /// Alias for [`Self::highlighted`].
    pub fn selected(self, selected: bool) -> Self {
        self.highlighted(selected)
    }

    /// Mark the change as already restored to the earlier revision.
    pub fn restored(mut self, restored: bool) -> Self {
        self.restored = restored;
        self
    }

    /// Control whether the restore button is enabled when `!restored`.
    pub fn can_restore(mut self, can_restore: bool) -> Self {
        self.can_restore = can_restore;
        self
    }

    /// Tooltip explaining why restore is unavailable when disabled.
    pub fn restore_disabled_reason(mut self, reason: impl Into<SharedString>) -> Self {
        self.restore_disabled_reason = Some(reason.into());
        self
    }

    /// Click/keyboard handler invoked when selecting this card to inspect/highlight its changes.
    pub fn on_select(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_select = Some(Rc::new(handler));
        self
    }

    /// Click handler invoked when pressing **Restore to before**.
    pub fn on_restore(
        mut self,
        handler: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.on_restore = Some(Rc::new(handler));
        self
    }
}

impl RenderOnce for ChangeCardView {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let t = cx.viva_theme().clone();
        let restore_id: ElementId = (self.id.clone(), "restore").into();
        let focus_handle = window
            .use_keyed_state((self.id.clone(), "focus"), cx, |_, cx| cx.focus_handle())
            .read(cx)
            .clone();
        let is_focused = focus_handle.is_focused(window);

        let border_color = if is_focused || self.highlighted {
            t.colors.border.focus
        } else if self.restored {
            t.colors.border.subtle
        } else {
            t.colors.border.strong
        };

        let mut badges = div().flex().flex_wrap().items_center().gap(t.spacing.xs);
        if self.added > 0 {
            badges = badges.child(
                Badge::new(
                    t!("components.change_card.count_added", count = self.added).into_owned(),
                )
                .variant(BadgeVariant::Success),
            );
        }
        if self.removed > 0 {
            badges = badges.child(
                Badge::new(
                    t!("components.change_card.count_removed", count = self.removed).into_owned(),
                )
                .variant(BadgeVariant::Danger),
            );
        }
        if self.changed > 0 {
            badges = badges.child(
                Badge::new(
                    t!("components.change_card.count_changed", count = self.changed).into_owned(),
                )
                .variant(BadgeVariant::Warning),
            );
        }
        let has_badges = self.added > 0 || self.removed > 0 || self.changed > 0;

        let restore_label =
            SharedString::from(t!("components.change_card.restore_to_before").into_owned());
        let restored_label = SharedString::from(t!("components.change_card.restored").into_owned());
        let disabled_reason = self.restore_disabled_reason.unwrap_or_else(|| {
            SharedString::from(t!("components.change_card.no_earlier_revision").into_owned())
        });

        let action_el = if self.restored {
            Badge::new(restored_label)
                .variant(BadgeVariant::Neutral)
                .icon(IconName::Check)
                .into_any_element()
        } else if self.can_restore && self.on_restore.is_some() {
            let handler = self.on_restore.expect("checked is_some above");
            Button::new(restore_id)
                .variant(ButtonVariant::Secondary)
                .size(ButtonSize::Sm)
                .icon(IconName::Undo2)
                .label(restore_label)
                .on_click(move |ev, window, cx| {
                    cx.stop_propagation();
                    handler(ev, window, cx);
                })
                .into_any_element()
        } else {
            Button::new(restore_id)
                .variant(ButtonVariant::Secondary)
                .size(ButtonSize::Sm)
                .icon(IconName::Undo2)
                .label(restore_label)
                .disabled(true)
                .tooltip(disabled_reason)
                .into_any_element()
        };

        let on_select_mouse = self.on_select.clone();
        let on_select_key = self.on_select;

        div()
            .id(self.id)
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(t.spacing.sm)
            .p(t.spacing.md)
            .rounded(t.radii.md)
            .bg(if self.highlighted {
                t.colors.bg.selected
            } else {
                t.colors.bg.elevated
            })
            .border_1()
            .border_color(border_color)
            .when_some(on_select_mouse, |el, handler| {
                el.cursor_pointer()
                    .track_focus(&focus_handle)
                    .tab_index(0)
                    .hover(|s| s.bg(t.colors.bg.hover))
                    .on_click(move |ev, window, cx| handler(ev, window, cx))
            })
            .when_some(on_select_key, |el, handler| {
                el.on_key_down(move |ev: &KeyDownEvent, window, cx| {
                    if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                        handler(&ClickEvent::default(), window, cx);
                        cx.stop_propagation();
                    }
                })
            })
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(t.spacing.sm)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(t.spacing.xs / 2.0)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(t.spacing.xs)
                                    .child(Icon::new(IconName::Sparkles).size(IconSize::Sm).color(
                                        if self.restored {
                                            t.colors.text.tertiary
                                        } else {
                                            t.colors.accent_text
                                        },
                                    ))
                                    .child(
                                        div()
                                            .min_w_0()
                                            .truncate()
                                            .text_size(t.typography.label)
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.colors.text.primary)
                                            .child(self.title),
                                    ),
                            )
                            .when_some(self.subtitle, |col, sub| {
                                col.child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(t.typography.caption)
                                        .text_color(t.colors.text.secondary)
                                        .child(sub),
                                )
                            }),
                    )
                    .child(div().flex_shrink_0().child(action_el)),
            )
            .when(has_badges, |el| el.child(badges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn change_card_builder_tracks_counts_and_states() {
        let card = ChangeCardView::new("cc-1", "Removed 3 silences")
            .subtitle("Revision r-12")
            .counts(2, 1, 3)
            .highlighted(true)
            .restored(false)
            .can_restore(true);

        assert_eq!(card.added, 2);
        assert_eq!(card.removed, 1);
        assert_eq!(card.changed, 3);
        assert!(card.highlighted);
        assert!(!card.restored);
        assert!(card.can_restore);
    }
}
