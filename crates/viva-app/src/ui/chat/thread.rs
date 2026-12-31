//! Chat thread rendering: user/assistant messages, streaming output, compact collapsible
//! tool-call step groups, inline `ChangeCard` with revision restore, and `TaskProgress` thinking UI.

use gpui::{
    Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _,
};
use rust_i18n::t;

use crate::chat_composer::{ChatMessage, ChatMessageRole};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconName, IconSize, Section,
    TaskProgress,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::changes::ChangeCardEntry;
use super::state::ThinkingStage;

/// A logical display item in the chat thread after collapsing consecutive tool-activity
/// and system/diagnostic entries.
enum ThreadItem<'a> {
    Message(&'a ChatMessage),
    ToolGroup {
        group_id: usize,
        tools: Vec<&'a ChatMessage>,
    },
    SystemGroup {
        group_id: usize,
        notes: Vec<&'a ChatMessage>,
    },
}

fn group_thread_messages<'a>(messages: &'a [ChatMessage]) -> Vec<ThreadItem<'a>> {
    let mut items = Vec::with_capacity(messages.len());
    let mut idx = 0_usize;
    while idx < messages.len() {
        let msg = &messages[idx];
        if msg.role == ChatMessageRole::Tool {
            let group_id = msg.id;
            let mut tools = Vec::new();
            while idx < messages.len() && messages[idx].role == ChatMessageRole::Tool {
                tools.push(&messages[idx]);
                idx += 1;
            }
            items.push(ThreadItem::ToolGroup { group_id, tools });
        } else if msg.role == ChatMessageRole::System {
            let group_id = msg.id;
            let mut notes = Vec::new();
            while idx < messages.len() && messages[idx].role == ChatMessageRole::System {
                notes.push(&messages[idx]);
                idx += 1;
            }
            items.push(ThreadItem::SystemGroup { group_id, notes });
        } else {
            items.push(ThreadItem::Message(msg));
            idx += 1;
        }
    }
    items
}

impl VivaWorkbench {
    pub(crate) fn render_chat_thread(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let messages: Vec<&ChatMessage> = self.chat.messages.iter().rev().take(200).rev().collect();
        let owned_slice: Vec<ChatMessage> = messages.into_iter().cloned().collect();
        let items = group_thread_messages(&owned_slice);
        let has_conversation = self
            .chat
            .messages
            .iter()
            .any(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant))
            || self.acp_busy;

        let mut list = div()
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .p(theme.spacing.md);

        if !has_conversation {
            list = list.child(self.render_welcome_state(&theme, cx));
        }

        for item in &items {
            match item {
                ThreadItem::ToolGroup { group_id, tools } => {
                    let expanded = self.chat_ui.expanded_tool_groups.contains(group_id);
                    list = list
                        .child(self.render_tool_step_group(*group_id, tools, expanded, &theme, cx));
                }
                ThreadItem::SystemGroup { group_id, notes } => {
                    let expanded = self.chat_ui.expanded_system_groups.contains(group_id);
                    list = list.child(
                        self.render_system_details_group(*group_id, notes, expanded, &theme, cx),
                    );
                }
                ThreadItem::Message(msg) => {
                    match msg.role {
                        ChatMessageRole::User => {
                            list = list.child(render_user_message(msg, &theme));
                        }
                        ChatMessageRole::Assistant => {
                            list = list.child(render_assistant_message(msg, &theme));
                            // Render any ChangeCard anchored to this assistant turn.
                            if let Some(card) = self
                                .chat_ui
                                .change_cards
                                .iter()
                                .find(|c| c.anchor_msg_id == msg.id)
                            {
                                list = list.child(self.render_change_card(card, &theme, cx));
                            }
                        }
                        ChatMessageRole::System | ChatMessageRole::Tool => {}
                    }
                }
            }
        }

        // Active agent thinking indicator (TaskProgress pattern with Cancel wired to ACP cancel handle)
        if self.acp_busy {
            list = list.child(self.render_thinking_progress(&theme, cx));
        }

        div()
            .id("chat-thread-scroll")
            .track_scroll(&self.chat_ui.thread_scroll)
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .child(list)
    }

    fn render_welcome_state(&self, theme: &VivaTheme, cx: &mut Context<Self>) -> impl IntoElement {
        let examples = [
            (
                "chat-welcome-ex-1",
                IconName::Scissors,
                t!("chat.welcome.example_1_title").into_owned(),
                t!("chat.welcome.example_1_prompt").into_owned(),
            ),
            (
                "chat-welcome-ex-2",
                IconName::FileText,
                t!("chat.welcome.example_2_title").into_owned(),
                t!("chat.welcome.example_2_prompt").into_owned(),
            ),
            (
                "chat-welcome-ex-3",
                IconName::Sparkles,
                t!("chat.welcome.example_3_title").into_owned(),
                t!("chat.welcome.example_3_prompt").into_owned(),
            ),
            (
                "chat-welcome-ex-4",
                IconName::Check,
                t!("chat.welcome.example_4_title").into_owned(),
                t!("chat.welcome.example_4_prompt").into_owned(),
            ),
        ];

        let mut cards = div().flex().flex_col().gap(theme.spacing.xs).w_full();
        for (id, icon, title, prompt) in examples {
            let entity = cx.entity();
            cards = cards.child(
                div().w_full().child(
                    Button::new(id)
                        .label(title)
                        .icon(icon)
                        .variant(ButtonVariant::Secondary)
                        .size(ButtonSize::Sm)
                        .tooltip(prompt.clone())
                        .on_click(move |_, window, cx| {
                            let prompt = prompt.clone();
                            entity.update(cx, |this, cx| {
                                this.set_composer_prompt_and_focus(&prompt, window, cx);
                            });
                        }),
                ),
            );
        }

        div()
            .id("chat-welcome-state")
            .flex()
            .flex_col()
            .items_start()
            .gap(theme.spacing.md)
            .p(theme.spacing.md)
            .rounded(theme.radii.lg)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Icon::new(IconName::Sparkles)
                                    .size(IconSize::Md)
                                    .color(theme.colors.accent_text),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.title)
                                    .text_color(theme.colors.text.primary)
                                    .child(t!("chat.welcome.title").into_owned()),
                            ),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .text_color(theme.colors.text.secondary)
                            .child(t!("chat.welcome.subtitle").into_owned()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .w_full()
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(t!("chat.welcome.try_label").into_owned()),
                    )
                    .child(cards),
            )
    }

    fn render_system_details_group(
        &self,
        group_id: usize,
        notes: &[&ChatMessage],
        expanded: bool,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let count = notes.len();
        let meta_key = if count == 1 {
            "chat.thread.details_one"
        } else {
            "chat.thread.details_other"
        };
        let meta = t!(meta_key, count = count).into_owned();
        let entity = cx.entity();

        let mut body = div().flex().flex_col().gap(theme.spacing.xs);

        for note in notes {
            body = body.child(render_system_notice(note, theme));
        }

        div()
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .overflow_hidden()
            .child(
                Section::new(
                    SharedString::from(format!("chat-details-group-{group_id}")),
                    t!("chat.thread.details_title").into_owned(),
                )
                .icon(IconName::Info)
                .meta(meta)
                .open(expanded)
                .on_toggle(move |_next, _window, cx| {
                    entity.update(cx, |this, cx| {
                        this.chat_ui.toggle_system_group(group_id);
                        cx.notify();
                    });
                })
                .child(body),
            )
    }

    fn render_tool_step_group(
        &self,
        group_id: usize,
        tools: &[&ChatMessage],
        expanded: bool,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let count = tools.len();
        let steps_key = if count == 1 {
            "chat.thread.steps_one"
        } else {
            "chat.thread.steps_other"
        };
        let count_label = t!(steps_key, count = count).into_owned();
        let toggle_label = if expanded {
            t!("chat.thread.hide_steps").into_owned()
        } else {
            t!("chat.thread.show_steps").into_owned()
        };
        let entity = cx.entity();

        let mut body = div().flex().flex_col().gap(theme.spacing.xs);

        for tool in tools {
            body = body.child(
                div()
                    .flex()
                    .items_start()
                    .gap(theme.spacing.xs)
                    .child(
                        Icon::new(IconName::Check)
                            .size(IconSize::Sm)
                            .color(theme.colors.success),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.secondary)
                            .child(SharedString::from(tool.body.clone())),
                    ),
            );
        }

        div()
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .overflow_hidden()
            .child(
                Section::new(
                    SharedString::from(format!("chat-tool-group-{group_id}")),
                    count_label,
                )
                .icon(IconName::Wrench)
                .meta(toggle_label)
                .open(expanded)
                .on_toggle(move |_next, _window, cx| {
                    entity.update(cx, |this, cx| {
                        this.chat_ui.toggle_tool_group(group_id);
                        cx.notify();
                    });
                })
                .child(body),
            )
    }

    fn render_change_card(
        &self,
        card: &ChangeCardEntry,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let card_id = card.id;
        let summary_text = card.summary.format_summary();
        let added_count = card.summary.added_clips + card.summary.effects_added;
        let removed_count = card.summary.removed_clips + card.summary.effects_removed;
        let changed_count = card.summary.modified_clips
            + card.summary.effects_modified
            + card.summary.transitions_changed
            + card.summary.markers_changed;

        let mut counts_row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.xs);

        if added_count > 0 {
            counts_row = counts_row.child(
                Badge::new(t!("chat.change.count_added", count = added_count).into_owned())
                    .variant(BadgeVariant::Success),
            );
        }
        if removed_count > 0 {
            counts_row = counts_row.child(
                Badge::new(t!("chat.change.count_removed", count = removed_count).into_owned())
                    .variant(BadgeVariant::Danger),
            );
        }
        if changed_count > 0 {
            counts_row = counts_row.child(
                Badge::new(t!("chat.change.count_changed", count = changed_count).into_owned())
                    .variant(BadgeVariant::Warning),
            );
        }

        let can_restore = !card.restored && card.pre_revision_id.is_some();
        let is_active_highlight =
            !card.restored && self.chat_ui.active_change_highlight_card_id() == Some(card_id);

        let action_el = if card.restored {
            div()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .px(theme.spacing.sm)
                .py(theme.spacing.xs)
                .rounded(theme.radii.sm)
                .bg(theme.colors.bg.hover)
                .child(
                    Icon::new(IconName::Check)
                        .size(IconSize::Sm)
                        .color(theme.colors.text.tertiary),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(t!("chat.change.restored").into_owned()),
                )
                .into_any_element()
        } else if can_restore {
            Button::new(SharedString::from(format!("change-card-restore-{card_id}")))
                .label(t!("chat.change.restore_to_before").into_owned())
                .icon(IconName::Undo2)
                .variant(ButtonVariant::Secondary)
                .size(ButtonSize::Sm)
                .on_click(cx.listener(move |this, _: &gpui::ClickEvent, _, cx| {
                    cx.stop_propagation();
                    this.restore_to_before_change_card(card_id, cx);
                }))
                .into_any_element()
        } else {
            Button::new(SharedString::from(format!("change-card-restore-{card_id}")))
                .label(t!("chat.change.restore_to_before").into_owned())
                .icon(IconName::Undo2)
                .variant(ButtonVariant::Secondary)
                .size(ButtonSize::Sm)
                .disabled(true)
                .tooltip(t!("chat.change.no_pre_revision").into_owned())
                .into_any_element()
        };

        div()
            .id(SharedString::from(format!("change-card-{card_id}")))
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .p(theme.spacing.md)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(if card.restored {
                theme.colors.border.subtle
            } else if is_active_highlight {
                theme.colors.border.focus
            } else {
                theme.colors.border.strong
            })
            .when(!card.restored, |el| {
                el.cursor_pointer()
                    .hover(|s| s.bg(theme.colors.bg.hover))
                    .on_click(cx.listener(move |this, _: &gpui::ClickEvent, _, cx| {
                        this.focus_change_card(card_id, cx);
                    }))
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .min_w_0()
                            .child(Icon::new(IconName::Sparkles).size(IconSize::Sm).color(
                                if card.restored {
                                    theme.colors.text.tertiary
                                } else {
                                    theme.colors.accent_text
                                },
                            ))
                            .child(
                                div()
                                    .text_size(theme.typography.label)
                                    .text_color(theme.colors.text.primary)
                                    .child(t!("chat.change.title").into_owned()),
                            ),
                    )
                    .child(action_el),
            )
            .child(
                div()
                    .text_size(theme.typography.body)
                    .text_color(if card.restored {
                        theme.colors.text.tertiary
                    } else {
                        theme.colors.text.primary
                    })
                    .child(SharedString::from(summary_text)),
            )
            .child(counts_row)
    }

    fn render_thinking_progress(
        &self,
        _theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let stage_label = match &self.chat_ui.thinking_stage {
            ThinkingStage::Connecting => t!("chat.thread.connecting_stage").into_owned(),
            ThinkingStage::Thinking => t!("chat.thread.thinking_stage").into_owned(),
            ThinkingStage::RunningTool(name) => {
                t!("chat.thread.tool_stage", name = name.as_str()).into_owned()
            }
            ThinkingStage::ApplyingChanges => t!("chat.thread.applying_stage").into_owned(),
        };

        TaskProgress::new("chat-thinking-progress", stage_label)
            .indeterminate()
            .compact(true)
            .cancel_label(t!("chat.composer.stop").into_owned())
            .on_cancel(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                this.cancel_active_acp_turn(cx);
            }))
    }
}

fn render_user_message(msg: &ChatMessage, theme: &VivaTheme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .items_end()
        .gap(theme.spacing.xs)
        .child(
            div()
                .px(theme.spacing.xs)
                .text_size(theme.typography.caption)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(msg.localized_header())),
        )
        .child(
            div()
                .max_w_5_6()
                .px(theme.spacing.md)
                .py(theme.spacing.sm)
                .rounded(theme.radii.lg)
                .bg(theme.colors.accent_muted)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .text_size(theme.typography.body)
                .text_color(theme.colors.text.primary)
                .child(SharedString::from(msg.body.clone())),
        )
}

fn render_assistant_message(msg: &ChatMessage, theme: &VivaTheme) -> impl IntoElement {
    let body = if msg.body.is_empty() && msg.streaming {
        t!("chat.thread.waiting_stream").into_owned()
    } else {
        msg.body.clone()
    };

    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .px(theme.spacing.xs)
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .child(
                    Icon::new(IconName::Bot)
                        .size(IconSize::Sm)
                        .color(theme.colors.accent_text),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(msg.localized_header())),
                ),
        )
        .child(
            div()
                .text_size(theme.typography.body)
                .text_color(if msg.body.is_empty() && msg.streaming {
                    theme.colors.text.tertiary
                } else {
                    theme.colors.text.primary
                })
                .child(SharedString::from(body)),
        )
}

fn render_system_notice(msg: &ChatMessage, theme: &VivaTheme) -> impl IntoElement {
    div()
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .rounded(theme.radii.sm)
        .bg(theme.colors.bg.hover)
        .text_size(theme.typography.caption)
        .text_color(theme.colors.text.secondary)
        .child(SharedString::from(msg.body.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(id: usize, role: ChatMessageRole, body: &str) -> ChatMessage {
        ChatMessage {
            id,
            role,
            header: String::new(),
            body: body.into(),
            streaming: false,
            meta: crate::chat_composer::ChatMessageMeta::None,
        }
    }

    #[test]
    fn groups_consecutive_system_and_tool_messages() {
        let messages = vec![
            msg(1, ChatMessageRole::System, "init 1"),
            msg(2, ChatMessageRole::System, "init 2"),
            msg(3, ChatMessageRole::User, "hello"),
            msg(4, ChatMessageRole::Tool, "step 1"),
            msg(5, ChatMessageRole::Tool, "step 2"),
            msg(6, ChatMessageRole::Assistant, "done"),
        ];
        let grouped = group_thread_messages(&messages);
        assert_eq!(grouped.len(), 4);
        assert!(matches!(
            &grouped[0],
            ThreadItem::SystemGroup { group_id: 1, notes } if notes.len() == 2
        ));
        assert!(matches!(
            &grouped[1],
            ThreadItem::Message(m) if m.role == ChatMessageRole::User
        ));
        assert!(matches!(
            &grouped[2],
            ThreadItem::ToolGroup { group_id: 4, tools } if tools.len() == 2
        ));
        assert!(matches!(
            &grouped[3],
            ThreadItem::Message(m) if m.role == ChatMessageRole::Assistant
        ));
    }
}
