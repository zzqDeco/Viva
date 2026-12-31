//! Multiline `gpui-component` composer with `@` mentions, `/` slash commands, auto-attached
//! selection `ContextChip`s, send/stop button, and compact vs centered empty-project variants.

use gpui::{
    Context, Focusable, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div, prelude::*, px,
};
use gpui_component::input::{InputEvent, Textarea, TextareaState};
use rust_i18n::t;
use viva_acp::PermissionMode;

use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, ContextChip, Icon, IconButton, IconName, IconSize,
};
use crate::ui::palette::{
    CatalogLocale, CatalogPayload, CatalogTrigger, ProjectContext, search_commands,
    search_mentions, to_lucide_icon,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::mentions::{
    ActiveTrigger, ComposerTriggerKind, ContextChipItem, ContextChipKind, apply_trigger_completion,
    compose_prompt_with_context, parse_composer_trigger,
};
use super::state::{ComposerPopupState, ComposerVariant};

/// Structural layout constants for the composer shell (not palette/spacing tokens).
const COMPACT_MIN_ROWS: usize = 2;
const COMPACT_MAX_ROWS: usize = 6;
const CENTERED_MIN_ROWS: usize = 3;
const CENTERED_MAX_ROWS: usize = 8;
const POPUP_MAX_ITEMS: usize = 8;
const POPUP_MAX_HEIGHT_PX: f32 = 240.0;
const CENTERED_MAX_WIDTH_PX: f32 = 640.0;

#[derive(Debug, Clone)]
struct PopupSuggestion {
    id: String,
    label: String,
    subtitle: String,
    icon: IconName,
    insert_text: String,
    chip: Option<ContextChipItem>,
}

fn build_slash_suggestions(wb: &VivaWorkbench, query: &str) -> Vec<PopupSuggestion> {
    let locale = CatalogLocale::from_tag(&rust_i18n::locale());
    let project = ProjectContext::from_doc_and_media(&wb.doc, &wb.media_map);
    search_commands(query, locale, &project, POPUP_MAX_ITEMS)
        .into_iter()
        .map(|scored| {
            let e = scored.entry;
            PopupSuggestion {
                id: e.id,
                label: e.title,
                subtitle: e.subtitle.unwrap_or_default(),
                icon: to_lucide_icon(e.icon),
                insert_text: e.insert_text,
                chip: None,
            }
        })
        .collect()
}

fn build_mention_suggestions(wb: &VivaWorkbench, query: &str) -> Vec<PopupSuggestion> {
    let locale = CatalogLocale::from_tag(&rust_i18n::locale());
    let project = ProjectContext::from_doc_and_media(&wb.doc, &wb.media_map);
    let q_lower = query.trim().to_ascii_lowercase();
    let (trigger, sub_query) = if let Some(rest) = q_lower.strip_prefix("clip:") {
        (CatalogTrigger::MentionClip, rest)
    } else if let Some(rest) = q_lower.strip_prefix("asset:") {
        (CatalogTrigger::MentionAsset, rest)
    } else if let Some(rest) = q_lower.strip_prefix("effect:") {
        (CatalogTrigger::MentionEffect, rest)
    } else if let Some(rest) = q_lower.strip_prefix("time:") {
        (CatalogTrigger::MentionTime, rest)
    } else {
        (CatalogTrigger::AnyMention, query)
    };

    search_mentions(trigger, sub_query, locale, &project, POPUP_MAX_ITEMS)
        .into_iter()
        .map(|scored| {
            let e = scored.entry;
            let chip = match &e.payload {
                CatalogPayload::Clip { clip_id, .. } => Some(ContextChipItem {
                    id: format!("clip:{clip_id}"),
                    kind: ContextChipKind::Clip,
                    label: e.title.clone(),
                    reference: e.insert_text.clone(),
                    auto_attached: false,
                }),
                CatalogPayload::Asset { asset_id, .. } => Some(ContextChipItem {
                    id: format!("asset:{asset_id}"),
                    kind: ContextChipKind::Asset,
                    label: e.title.clone(),
                    reference: e.insert_text.clone(),
                    auto_attached: false,
                }),
                CatalogPayload::Effect { effect_id } | CatalogPayload::Transition { effect_id } => {
                    Some(ContextChipItem {
                        id: format!("effect:{effect_id}"),
                        kind: ContextChipKind::Effect,
                        label: e.title.clone(),
                        reference: e.insert_text.clone(),
                        auto_attached: false,
                    })
                }
                CatalogPayload::Time { time_sec } => Some(ContextChipItem {
                    id: format!("time:{time_sec:.2}"),
                    kind: ContextChipKind::Time,
                    label: e.title.clone(),
                    reference: e.insert_text.clone(),
                    auto_attached: false,
                }),
                _ => None,
            };
            PopupSuggestion {
                id: e.id,
                label: e.title,
                subtitle: e.subtitle.unwrap_or_default(),
                icon: to_lucide_icon(e.icon),
                insert_text: e.insert_text,
                chip,
            }
        })
        .collect()
}

impl VivaWorkbench {
    /// Lazily creates and wires the shared multiline `TextareaState` entity used by both the
    /// compact right-column composer and the large centered empty-project composer.
    pub(crate) fn ensure_composer_state(
        &mut self,
        variant: ComposerVariant,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let placeholder_text = match variant {
            ComposerVariant::Compact => t!("chat.composer.placeholder").into_owned(),
            ComposerVariant::Centered => t!("chat.composer.placeholder_centered").into_owned(),
        };
        let (min_rows, max_rows) = match variant {
            ComposerVariant::Compact => (COMPACT_MIN_ROWS, COMPACT_MAX_ROWS),
            ComposerVariant::Centered => (CENTERED_MIN_ROWS, CENTERED_MAX_ROWS),
        };

        if self.chat_ui.composer_state.is_none() {
            let ph = placeholder_text.clone();
            let state = cx.new(|cx| {
                TextareaState::new(window, cx)
                    .soft_wrap(true)
                    .auto_grow(min_rows, max_rows)
                    .submit_on_enter(true)
                    .placeholder(ph)
            });

            let sub = cx.subscribe_in(
                &state,
                window,
                |this, entity, ev: &InputEvent, window, cx| match ev {
                    InputEvent::Change => {
                        let text = entity.read(cx).value().to_string();
                        let cursor = entity.read(cx).cursor();
                        this.sync_composer_popup(&text, cursor);
                        cx.notify();
                    }
                    InputEvent::PressEnter {
                        secondary: _,
                        shift,
                    } => {
                        // Shift+Enter inserts a newline naturally; plain Enter / Cmd+Enter submits
                        // or accepts the active autocomplete item without leaving a stray `\n`.
                        if *shift {
                            return;
                        }
                        if this.chat_ui.popup.is_some() {
                            this.accept_selected_popup_item(window, cx);
                            return;
                        }
                        this.submit_composer(window, cx);
                    }
                    InputEvent::Focus => {
                        this.chat_ui.composer_focused = true;
                        cx.notify();
                    }
                    InputEvent::Blur => {
                        this.chat_ui.composer_focused = false;
                        cx.notify();
                    }
                },
            );

            self.chat_ui.composer_state = Some(state);
            self.chat_ui.composer_subscriptions.push(sub);
            self.chat_ui.last_placeholder_key = Some((variant, placeholder_text));
            return;
        }

        // Update placeholder cleanly when locale or variant changes.
        if self
            .chat_ui
            .last_placeholder_key
            .as_ref()
            .is_none_or(|(v, p)| *v != variant || *p != placeholder_text)
        {
            if let Some(state) = self.chat_ui.composer_state.clone() {
                let ph = placeholder_text.clone();
                state.update(cx, |s, cx| {
                    s.set_placeholder(ph, window, cx);
                });
            }
            self.chat_ui.last_placeholder_key = Some((variant, placeholder_text));
        }
    }

    fn sync_composer_popup(&mut self, text: &str, cursor: usize) {
        if let Some(trigger) = parse_composer_trigger(text, cursor) {
            let token_key = format!(
                "{:?}:{}:{}",
                trigger.kind, trigger.start_byte, trigger.query
            );
            if self.chat_ui.popup_dismissed_at.as_deref() == Some(token_key.as_str()) {
                self.chat_ui.popup = None;
                return;
            }
            self.chat_ui.popup_dismissed_at = None;
            let same_trigger = self.chat_ui.popup.as_ref().is_some_and(|p| {
                p.trigger.kind == trigger.kind && p.trigger.start_byte == trigger.start_byte
            });
            let selected_idx = if same_trigger {
                self.chat_ui.popup.as_ref().map_or(0, |p| p.selected_idx)
            } else {
                0
            };
            self.chat_ui.popup = Some(ComposerPopupState {
                trigger,
                selected_idx,
            });
        } else {
            self.chat_ui.popup = None;
            self.chat_ui.popup_dismissed_at = None;
        }
    }

    fn current_popup_suggestions(&self) -> Vec<PopupSuggestion> {
        let Some(ref popup) = self.chat_ui.popup else {
            return Vec::new();
        };
        match popup.trigger.kind {
            ComposerTriggerKind::Slash => build_slash_suggestions(self, &popup.trigger.query),
            ComposerTriggerKind::Mention => build_mention_suggestions(self, &popup.trigger.query),
        }
    }

    fn accept_selected_popup_item(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let suggestions = self.current_popup_suggestions();
        let Some(popup) = self.chat_ui.popup.clone() else {
            return;
        };
        let Some(item) = suggestions
            .get(popup.selected_idx.min(suggestions.len().saturating_sub(1)))
            .cloned()
        else {
            self.chat_ui.popup = None;
            return;
        };
        self.apply_popup_suggestion(popup.trigger, item, window, cx);
    }

    fn apply_popup_suggestion(
        &mut self,
        trigger: ActiveTrigger,
        item: PopupSuggestion,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(state) = self.chat_ui.composer_state.clone() {
            let current = state.read(cx).value().to_string();
            let (next_text, next_cursor) =
                apply_trigger_completion(&current, &trigger, &item.insert_text);
            state.update(cx, |s, cx| {
                s.set_value(next_text, window, cx);
                s.set_selected_range(next_cursor..next_cursor, cx);
            });
            let fh = state.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        if let Some(chip) = item.chip {
            self.chat_ui.attach_chip(chip);
        }
        self.chat_ui.popup = None;
        self.chat_ui.popup_dismissed_at = None;
        cx.notify();
    }

    fn insert_trigger_char(&mut self, ch: char, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_composer_state(ComposerVariant::Compact, window, cx);
        if let Some(state) = self.chat_ui.composer_state.clone() {
            let current = state.read(cx).value().to_string();
            let needs_space = !current.is_empty() && !current.ends_with(char::is_whitespace);
            let inserted = if needs_space {
                format!(" {ch}")
            } else {
                ch.to_string()
            };
            let next_text = format!("{current}{inserted}");
            let cursor = next_text.len();
            state.update(cx, |s, cx| {
                s.set_value(next_text.clone(), window, cx);
                s.set_selected_range(cursor..cursor, cx);
            });
            self.sync_composer_popup(&next_text, cursor);
            let fh = state.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        cx.notify();
    }

    fn active_context_chips(&self) -> Vec<ContextChipItem> {
        let mut chips = Vec::new();
        if let Some(ref sel_id) = self.selected_clip_id
            && self.chat_ui.dismissed_auto_clip_id.as_deref() != Some(sel_id.as_str())
            && !self
                .chat_ui
                .attached_chips
                .iter()
                .any(|c| c.id == format!("clip:{sel_id}"))
        {
            let label = self
                .doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .find(|c| c.id == *sel_id)
                .and_then(|c| c.label.clone())
                .unwrap_or_else(|| sel_id.clone());
            chips.push(ContextChipItem {
                id: format!("clip:{sel_id}"),
                kind: ContextChipKind::Clip,
                label,
                reference: format!("@clip:{sel_id}"),
                auto_attached: true,
            });
        }
        chips.extend(self.chat_ui.attached_chips.iter().cloned());
        chips
    }

    pub(crate) fn submit_composer(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.acp_busy {
            return;
        }
        let raw = self
            .chat_ui
            .composer_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            return;
        }

        // Clear composer buffer immediately
        if let Some(state) = self.chat_ui.composer_state.clone() {
            state.update(cx, |s, cx| {
                s.set_value(String::new(), window, cx);
            });
        }
        self.chat_ui.popup = None;
        self.chat_ui.popup_dismissed_at = None;

        let chips = self.active_context_chips();
        let full_prompt = compose_prompt_with_context(&trimmed, &chips);
        self.chat_ui.attached_chips.clear();

        if self.acp_agents.is_empty() {
            self.chat.push_user("local", &trimmed);
            self.chat
                .push_system(t!("chat.status.no_agent_notice").into_owned());
            self.status_banner = t!("chat.header.no_agent_detected").into_owned();
            cx.notify();
            return;
        }

        self.dispatch_tracked_acp_prompt(full_prompt, trimmed, cx);
    }

    fn handle_composer_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.chat_ui.popup.is_none() {
            return;
        }
        let key = event.keystroke.key.as_str();
        let suggestions_len = self.current_popup_suggestions().len();
        match key {
            "escape" => {
                if let Some(ref popup) = self.chat_ui.popup {
                    let dismiss_key = format!(
                        "{:?}:{}:{}",
                        popup.trigger.kind, popup.trigger.start_byte, popup.trigger.query
                    );
                    self.chat_ui.popup_dismissed_at = Some(dismiss_key);
                }
                self.chat_ui.popup = None;
                cx.stop_propagation();
                cx.notify();
            }
            "up" if suggestions_len > 0 => {
                if let Some(ref mut popup) = self.chat_ui.popup {
                    popup.selected_idx =
                        (popup.selected_idx + suggestions_len - 1) % suggestions_len;
                }
                cx.stop_propagation();
                cx.notify();
            }
            "down" if suggestions_len > 0 => {
                if let Some(ref mut popup) = self.chat_ui.popup {
                    popup.selected_idx = (popup.selected_idx + 1) % suggestions_len;
                }
                cx.stop_propagation();
                cx.notify();
            }
            "tab" if suggestions_len > 0 => {
                self.accept_selected_popup_item(window, cx);
                cx.stop_propagation();
            }
            _ => {}
        }
    }

    pub(crate) fn render_composer_widget(
        &mut self,
        variant: ComposerVariant,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        self.chat_ui
            .sync_selection_dismissal(self.selected_clip_id.as_deref());
        self.ensure_composer_state(variant, window, cx);
        let theme = cx.viva_theme().clone();
        let chips = self.active_context_chips();
        let suggestions = self.current_popup_suggestions();
        let popup_state = self.chat_ui.popup.clone();

        let textarea_el = self
            .chat_ui
            .composer_state
            .as_ref()
            .map(|state| {
                Textarea::new(state)
                    .appearance(false)
                    .bordered(false)
                    .into_any_element()
            })
            .unwrap_or_else(|| div().into_any_element());

        let border_color = if self.chat_ui.composer_focused {
            theme.colors.border.focus
        } else {
            theme.colors.border.strong
        };

        let mut box_el = div()
            .id(match variant {
                ComposerVariant::Compact => "chat-composer-compact",
                ComposerVariant::Centered => "chat-composer-centered",
            })
            .key_context("ChatComposer")
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .p(match variant {
                ComposerVariant::Compact => theme.spacing.sm,
                ComposerVariant::Centered => theme.spacing.md,
            })
            .rounded(theme.radii.lg)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(border_color)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_composer_key_down(event, window, cx);
            }));

        if !chips.is_empty() {
            let mut chip_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme.spacing.xs);
            for chip in &chips {
                let chip_id = chip.id.clone();
                let icon = match chip.kind {
                    ContextChipKind::Clip => IconName::Film,
                    ContextChipKind::Asset => IconName::Image,
                    ContextChipKind::Effect => IconName::Sparkles,
                    ContextChipKind::Time => IconName::Clock,
                };
                chip_row = chip_row.child(render_context_chip(
                    chip_id,
                    chip.label.clone(),
                    icon,
                    &theme,
                    cx,
                ));
            }
            box_el = box_el.child(chip_row);
        }

        box_el = box_el.child(
            div()
                .w_full()
                .text_size(theme.typography.body)
                .text_color(theme.colors.text.primary)
                .child(textarea_el),
        );

        // Footer bar: @ / trigger buttons, permission toggle, send / stop
        let (perm_icon, perm_label) = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => (
                IconName::LockOpen,
                t!("chat.header.allow_editing").into_owned(),
            ),
            PermissionMode::ReadOnly => (
                IconName::Lock,
                t!("chat.header.read_only_review").into_owned(),
            ),
        };

        let left_tools = div()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .child(
                IconButton::new("chat-trigger-mention", IconName::AtSign)
                    .sm()
                    .tooltip(t!("chat.composer.add_mention").into_owned())
                    .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                        this.insert_trigger_char('@', window, cx);
                    })),
            )
            .child(
                IconButton::new("chat-trigger-slash", IconName::Slash)
                    .sm()
                    .tooltip(t!("chat.composer.add_command").into_owned())
                    .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                        this.insert_trigger_char('/', window, cx);
                    })),
            )
            .child(
                Button::new("chat-perm-toggle")
                    .label(perm_label)
                    .icon(perm_icon)
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                        this.toggle_acp_permission_mode(cx);
                    })),
            );

        let submit_btn = if self.acp_busy {
            Button::new("chat-composer-stop")
                .label(t!("chat.composer.stop").into_owned())
                .icon(IconName::Square)
                .variant(ButtonVariant::Danger)
                .size(ButtonSize::Sm)
                .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                    this.cancel_active_acp_turn(cx);
                }))
                .into_any_element()
        } else {
            Button::new("chat-composer-send")
                .label(t!("chat.composer.send").into_owned())
                .icon(IconName::ArrowUp)
                .variant(ButtonVariant::Primary)
                .size(ButtonSize::Sm)
                .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                    this.submit_composer(window, cx);
                }))
                .into_any_element()
        };

        box_el = box_el.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.sm)
                .pt(theme.spacing.xs)
                .border_t_1()
                .border_color(theme.colors.border.subtle)
                .child(left_tools)
                .child(submit_btn),
        );

        let mut container = div().flex().flex_col().gap(theme.spacing.xs);

        if let Some(popup) = popup_state {
            let popup_el = self.render_autocomplete_popup(popup, suggestions, &theme, cx);
            match variant {
                ComposerVariant::Compact => {
                    container = container.child(popup_el).child(box_el);
                }
                ComposerVariant::Centered => {
                    container = container.child(box_el).child(popup_el);
                }
            }
        } else {
            container = container.child(box_el);
        }

        if variant == ComposerVariant::Compact {
            container = container.child(
                div()
                    .px(theme.spacing.xs)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(t!("chat.composer.hint_multiline").into_owned()),
            );
        }

        if variant == ComposerVariant::Centered {
            container = container.w_full().max_w(px(CENTERED_MAX_WIDTH_PX));
        }

        container
    }

    fn render_autocomplete_popup(
        &self,
        popup: ComposerPopupState,
        suggestions: Vec<PopupSuggestion>,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let title = match popup.trigger.kind {
            ComposerTriggerKind::Slash => t!("chat.composer.popup_commands_title").into_owned(),
            ComposerTriggerKind::Mention => t!("chat.composer.popup_mentions_title").into_owned(),
        };

        let mut list = div()
            .id("chat-autocomplete-popup")
            .flex()
            .flex_col()
            .max_h(px(POPUP_MAX_HEIGHT_PX))
            .overflow_y_scroll()
            .p(theme.spacing.xs)
            .gap(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(theme.colors.border.strong)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                div()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(title)),
            );

        if suggestions.is_empty() {
            return list.child(
                div()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.sm)
                    .text_size(theme.typography.label)
                    .text_color(theme.colors.text.tertiary)
                    .child(t!("chat.composer.popup_empty").into_owned()),
            );
        }

        let selected = popup.selected_idx.min(suggestions.len() - 1);
        let trigger = popup.trigger;
        for (idx, item) in suggestions.into_iter().enumerate() {
            let is_selected = idx == selected;
            let trig_clone = trigger.clone();
            let item_clone = item.clone();
            list = list.child(
                div()
                    .id(SharedString::from(format!("chat-ac-item-{}", item.id)))
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .rounded(theme.radii.sm)
                    .cursor_pointer()
                    .bg(if is_selected {
                        theme.colors.bg.selected
                    } else {
                        theme.colors.bg.panel
                    })
                    .hover(|s| s.bg(theme.colors.bg.hover))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                            this.apply_popup_suggestion(
                                trig_clone.clone(),
                                item_clone.clone(),
                                window,
                                cx,
                            );
                            cx.stop_propagation();
                        }),
                    )
                    .child(
                        Icon::new(item.icon)
                            .size(IconSize::Sm)
                            .color(theme.colors.text.secondary),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .min_w_0()
                            .flex_1()
                            .child(
                                div()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(item.label)),
                            )
                            .child(
                                div()
                                    .truncate()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(item.subtitle)),
                            ),
                    ),
            );
        }

        list
    }
}

fn render_context_chip(
    chip_id: String,
    label: String,
    icon: IconName,
    _theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> impl IntoElement {
    let dismiss_id = chip_id.clone();
    let entity = cx.entity();
    ContextChip::new(
        SharedString::from(format!("chat-ctx-chip-{chip_id}")),
        icon,
        label,
    )
    .on_remove(move |_window, cx| {
        let dismiss_id = dismiss_id.clone();
        entity.update(cx, |this, cx| {
            this.chat_ui
                .dismiss_chip(&dismiss_id, this.selected_clip_id.as_deref());
            cx.notify();
        });
    })
}
