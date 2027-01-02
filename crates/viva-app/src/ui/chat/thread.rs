//! Chat thread rendering: user/assistant messages, streaming output, compact collapsible
//! tool-call step groups, inline `ChangeCard` with revision restore, `TaskProgress` thinking UI,
//! and right-edge Turn-Tick navigation rail.

use gpui::{
    AnyElement, ClickEvent, Context, Focusable, FontStyle, FontWeight, HighlightStyle, Hsla,
    InteractiveElement, IntoElement, MouseButton, MouseDownEvent, ParentElement, Pixels,
    ScrollEvent, SharedString, StatefulInteractiveElement, Styled, StyledText, UnderlineStyle,
    Window, div, point, prelude::FluentBuilder as _, px,
};
use gpui_component::menu::{ContextMenuExt as _, PopupMenuItem};
use gpui_component::tooltip::Tooltip;
use rust_i18n::t;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use crate::chat_composer::{ChatMessage, ChatMessageMeta, ChatMessageRole};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
    Section, TaskProgress,
};
use crate::ui::shell::RightDockTab;
use crate::ui::theme::{ActiveVivaTheme, HAIRLINE_PX, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::changes::ChangeCardEntry;
use super::markdown::{MdBlock, MdInline, MdTableAlign, parse_assistant_markdown};
use super::mentions::build_quote_context_chip;
use super::selectable_text::SelectableRichText;
use super::sessions::{format_relative_time, now_epoch_sec};
use super::state::{
    ComposerVariant, DEFAULT_VISIBLE_CHAT_MESSAGES, ThinkingStage,
    compute_visible_window_start_turn_aware,
};

/// Maximum number of recent sessions shown in the compact empty-thread state.
const RECENT_SESSIONS_LIMIT: usize = 4;
/// Width of the sleek right-edge vertical Turn-Tick navigation rail.
const TURN_TICK_RAIL_WIDTH_PX: f32 = 15.0;
/// Visual height of a standard conversation turn tick mark.
const TURN_TICK_HEIGHT_PX: f32 = 3.0;
/// Visual height of an active or highlighted timeline-edit turn tick mark.
const TURN_TICK_ACTIVE_HEIGHT_PX: f32 = 5.0;
/// Visual width of a normal conversation turn tick bar.
const TURN_TICK_WIDTH_NORMAL_PX: f32 = 7.0;
/// Visual width of a timeline-edit or active turn tick bar.
const TURN_TICK_WIDTH_ACTIVE_PX: f32 = 11.0;
/// Clickable hit target height for each turn tick in the rail.
const TURN_TICK_HIT_HEIGHT_PX: f32 = 15.0;
/// Maximum Unicode characters shown in a turn tick tooltip summary.
const TURN_TICK_SUMMARY_MAX_CHARS: usize = 42;

/// Navigation tick representing a single user conversation turn on the right-edge rail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnTickItem {
    pub turn_index: usize,
    pub anchor_msg_id: usize,
    pub summary: String,
    pub has_timeline_edit: bool,
    pub change_card_id: Option<usize>,
    pub is_active_highlight: bool,
}

fn summarize_turn_prompt(body: &str) -> String {
    let collapsed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= TURN_TICK_SUMMARY_MAX_CHARS {
        return collapsed;
    }
    let prefix: String = collapsed
        .chars()
        .take(TURN_TICK_SUMMARY_MAX_CHARS.saturating_sub(1))
        .collect();
    format!("{}…", prefix.trim_end())
}

/// Extracts ordered [`TurnTickItem`] entries from `messages` and `change_cards`.
///
/// Turns linked to a non-restored `ChangeCardEntry` are flagged with `has_timeline_edit = true`
/// and carry their `change_card_id`. The tick whose `change_card_id` matches the effective active
/// highlight card receives `is_active_highlight = true`.
pub fn extract_turn_ticks(
    messages: &[ChatMessage],
    change_cards: &[ChangeCardEntry],
    active_highlight_card_id: Option<usize>,
) -> Vec<TurnTickItem> {
    let resolved_active_card_id = active_highlight_card_id
        .filter(|&id| {
            change_cards
                .iter()
                .any(|c| c.id == id && !c.restored && !c.highlight.regions.is_empty())
        })
        .or_else(|| {
            change_cards
                .iter()
                .rev()
                .find(|c| !c.restored && !c.highlight.regions.is_empty())
                .map(|c| c.id)
        });

    let user_positions: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| (m.role == ChatMessageRole::User).then_some(idx))
        .collect();

    let mut ticks = Vec::with_capacity(user_positions.len());
    for (turn_index, &u_pos) in user_positions.iter().enumerate() {
        let span_end = user_positions
            .get(turn_index + 1)
            .copied()
            .unwrap_or(messages.len());
        let user_msg = &messages[u_pos];

        let non_restored_card = messages[u_pos..span_end].iter().rev().find_map(|msg| {
            change_cards
                .iter()
                .find(|card| card.anchor_msg_id == msg.id && !card.restored)
        });

        let change_card_id = non_restored_card.map(|c| c.id);
        let has_timeline_edit = change_card_id.is_some();
        let is_active_highlight =
            change_card_id.is_some() && change_card_id == resolved_active_card_id;

        ticks.push(TurnTickItem {
            turn_index,
            anchor_msg_id: user_msg.id,
            summary: summarize_turn_prompt(&user_msg.body),
            has_timeline_edit,
            change_card_id,
            is_active_highlight,
        });
    }

    ticks
}

/// A logical display item in the chat thread after collapsing consecutive reasoning (`Thought`)
/// + tool-call (`Tool`) activity runs and system/diagnostic entries.
enum ThreadItem<'a> {
    Message(&'a ChatMessage),
    /// Unified collapsible group of contiguous `Thought` and `Tool` steps (collapsed by default
    /// both during live Agent execution and after completion).
    ActivityGroup {
        group_id: usize,
        entries: Vec<&'a ChatMessage>,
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
        if matches!(msg.role, ChatMessageRole::Tool | ChatMessageRole::Thought) {
            let group_id = msg.id;
            let mut entries = Vec::new();
            while idx < messages.len()
                && matches!(
                    messages[idx].role,
                    ChatMessageRole::Tool | ChatMessageRole::Thought
                )
            {
                entries.push(&messages[idx]);
                idx += 1;
            }
            items.push(ThreadItem::ActivityGroup { group_id, entries });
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

fn latest_activity_preview(entries: &[&ChatMessage], max_chars: usize) -> Option<String> {
    for entry in entries.iter().rev() {
        match entry.role {
            ChatMessageRole::Tool => {
                if !entry.body.trim().is_empty() {
                    return Some(summarize_compact_text(&entry.body, max_chars));
                }
            }
            ChatMessageRole::Thought => {
                if let Some(last_line) = entry
                    .body
                    .lines()
                    .rev()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                {
                    return Some(summarize_compact_text(last_line, max_chars));
                }
            }
            _ => {}
        }
    }
    None
}

fn summarize_compact_text(body: &str, max_chars: usize) -> String {
    let collapsed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let prefix: String = collapsed
        .chars()
        .take(max_chars.saturating_sub(1))
        .collect();
    format!("{}…", prefix.trim_end())
}

fn location_basename(loc: &str) -> Option<String> {
    let trimmed = loc.trim();
    if trimmed.is_empty() {
        return None;
    }
    let name = Path::new(trimmed)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed);
    Some(name.to_string())
}

impl VivaWorkbench {
    /// Copies arbitrary chat text to the system clipboard and flashes a confirmation toast.
    pub fn copy_chat_text_to_clipboard(&mut self, text: &str, cx: &mut Context<Self>) {
        if text.is_empty() {
            return;
        }
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(text.to_string()));
        self.push_toast(1, t!("chat.quote.copied_toast").into_owned());
        cx.notify();
    }

    /// Attaches `snippet` as a structured `ContextChipKind::Quote` chip in the chat composer,
    /// ensures the right-dock Assistant panel is visible, clears any active window text selection,
    /// and focuses the composer so the user can immediately write follow-up instructions.
    pub fn quote_text_into_composer(
        &mut self,
        snippet: &str,
        source_label: Option<&str>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let Some(chip) = build_quote_context_chip(snippet, source_label) else {
            return;
        };
        self.chat_ui.attach_chip(chip);
        self.shell.layout.right_dock_open = true;
        self.shell.layout.right_dock_tab = RightDockTab::Assistant;
        if let Some(window) = window {
            gpui_base::TextSelection::clear(window, cx);
            self.ensure_composer_state(ComposerVariant::Compact, window, cx);
            if let Some(ref state) = self.chat_ui.composer_state {
                let fh = state.read(cx).focus_handle(cx);
                window.focus(&fh, cx);
            }
        }
        self.push_toast(1, t!("chat.quote.quoted_toast").into_owned());
        cx.notify();
    }

    /// Reads the active window-wide text selection (if any) and quotes it into the composer (`⇧⌘'`).
    pub fn quote_active_window_selection_to_chat(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let selected = gpui_base::TextSelection::selected_text(window, cx);
        if selected.trim().is_empty() {
            return;
        }
        self.quote_text_into_composer(&selected, None, Some(window), cx);
    }

    /// Navigates to a specific turn tick: expands the visible message window if the target turn
    /// sits earlier than `window_start`, focuses its ChangeCard (highlighting regions and jumping
    /// playhead to the first edit region) when present, and scrolls the chat thread to that turn.
    pub(crate) fn navigate_to_turn_tick(
        &mut self,
        turn_index: usize,
        total_turns: usize,
        anchor_msg_id: usize,
        change_card_id: Option<usize>,
        cx: &mut Context<Self>,
    ) {
        let expanded = self
            .chat_ui
            .ensure_message_visible(&self.chat.messages, anchor_msg_id);
        if let Some(card_id) = change_card_id {
            self.focus_change_card(card_id, cx);
        }

        if expanded || total_turns <= 1 || turn_index == 0 {
            self.chat_ui.thread_stick_to_bottom = false;
            self.chat_ui
                .thread_scroll
                .set_offset(point(Pixels::ZERO, Pixels::ZERO));
        } else if turn_index + 1 >= total_turns {
            self.chat_ui.pin_thread_to_bottom();
        } else {
            self.chat_ui.thread_stick_to_bottom = false;
            let window_start = compute_visible_window_start_turn_aware(
                &self.chat.messages,
                self.chat_ui.visible_message_limit,
            );
            let ratio = if window_start > 0 {
                let visible = &self.chat.messages[window_start..];
                let pos = visible
                    .iter()
                    .position(|m| m.id == anchor_msg_id)
                    .unwrap_or(0);
                let denom = visible.len().saturating_sub(1).max(1);
                (pos as f32 / denom as f32).clamp(0.0, 1.0)
            } else {
                (turn_index as f32 / (total_turns - 1) as f32).clamp(0.0, 1.0)
            };
            let max_y = self.chat_ui.thread_scroll.max_offset().y;
            self.chat_ui
                .thread_scroll
                .set_offset(point(Pixels::ZERO, -max_y * ratio));
        }
        cx.notify();
    }

    pub(crate) fn render_chat_thread(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let active_selection = gpui_base::TextSelection::selected_text(window, cx);
        let has_active_selection = !active_selection.trim().is_empty();
        let turn_ticks = self.chat_ui.cached_turn_ticks(&self.chat.messages);
        let window_start = compute_visible_window_start_turn_aware(
            &self.chat.messages,
            self.chat_ui.visible_message_limit,
        );
        let visible_messages = &self.chat.messages[window_start..];
        let items = group_thread_messages(visible_messages);
        let has_conversation = !turn_ticks.is_empty()
            || self.acp_busy
            || self
                .chat
                .messages
                .iter()
                .any(|m| m.role == ChatMessageRole::Assistant);

        let mut list = div()
            .flex()
            .flex_col()
            .gap(theme.spacing.md)
            .px(theme.spacing.lg)
            .py(theme.spacing.md);

        if !has_conversation {
            list = list.child(self.render_welcome_state(&theme, cx));
        }

        if window_start > 0 {
            list = list.child(
                div().w_full().flex().justify_center().child(
                    Button::new("chat-thread-show-earlier")
                        .label(t!("chat.thread.show_earlier", count = window_start).into_owned())
                        .icon(IconName::ChevronUp)
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.chat_ui.thread_stick_to_bottom = false;
                            this.chat_ui.visible_message_limit = this
                                .chat_ui
                                .visible_message_limit
                                .saturating_add(DEFAULT_VISIBLE_CHAT_MESSAGES);
                            cx.notify();
                        })),
                ),
            );
        }

        let total_items = items.len();
        let mut seen_assistant_in_turn = false;
        for (item_idx, item) in items.iter().enumerate() {
            let is_trailing = item_idx + 1 == total_items;
            match item {
                ThreadItem::ActivityGroup { group_id, entries } => {
                    let expanded = self.chat_ui.expanded_tool_groups.contains(group_id);
                    list = list.child(self.render_activity_group(
                        *group_id,
                        entries,
                        expanded,
                        is_trailing,
                        &theme,
                        cx,
                    ));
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
                            seen_assistant_in_turn = false;
                            list = list.child(self.render_user_message(msg, &theme, cx));
                        }
                        ChatMessageRole::Assistant => {
                            if msg.body.is_empty() && msg.streaming && self.acp_busy {
                                continue;
                            }
                            let is_continuation = seen_assistant_in_turn;
                            seen_assistant_in_turn = true;
                            list = list.child(self.render_assistant_message(
                                msg,
                                is_continuation,
                                &theme,
                                cx,
                            ));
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
                        ChatMessageRole::System
                        | ChatMessageRole::Tool
                        | ChatMessageRole::Thought => {}
                    }
                }
            }
        }

        // Active agent thinking indicator (TaskProgress pattern with Cancel wired to ACP cancel handle)
        if self.acp_busy {
            list = list.child(self.render_thinking_progress(&theme, cx));
        }

        let scroll_el = div()
            .id("chat-thread-scroll")
            .track_scroll(&self.chat_ui.thread_scroll)
            .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                let delta_y = f32::from(event.delta.pixel_delta(window.line_height()).y);
                let offset_y = f32::from(this.chat_ui.thread_scroll.offset().y);
                let max_y = f32::from(this.chat_ui.thread_scroll.max_offset().y);
                let next = super::state::next_sticky_bottom_after_wheel(
                    this.chat_ui.thread_stick_to_bottom,
                    offset_y,
                    max_y,
                    delta_y,
                );
                if next != this.chat_ui.thread_stick_to_bottom {
                    this.chat_ui.thread_stick_to_bottom = next;
                    if next {
                        this.chat_ui.thread_scroll.scroll_to_bottom();
                    }
                    cx.notify();
                }
            }))
            .flex_1()
            .min_w_0()
            .min_h_0()
            .overflow_y_scroll()
            .child(list);

        let show_jump_pill = !self.chat_ui.thread_stick_to_bottom && has_conversation;
        let jump_label = if self.acp_busy {
            t!("chat.thread.jump_to_live").into_owned()
        } else {
            t!("chat.thread.jump_to_bottom").into_owned()
        };

        let scroll_viewport = div()
            .relative()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .child(scroll_el)
            .when(has_active_selection, |wrap| {
                // Capture selection text at render time and fire on `on_mouse_down` so
                // `TextSelectionLayer`'s capture-phase left-click clear never races the action.
                let sel_for_copy = active_selection.clone();
                let sel_for_quote = active_selection.clone();
                wrap.child(
                    div()
                        .id("chat-selection-bar")
                        .absolute()
                        .top(theme.spacing.sm)
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.xs)
                                .px(theme.spacing.sm)
                                .py(theme.spacing.xs)
                                .rounded(theme.radii.full)
                                .bg(theme.colors.bg.elevated)
                                .border_1()
                                .border_color(theme.colors.border.strong)
                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    div()
                                        .id("chat-selection-copy")
                                        .flex()
                                        .items_center()
                                        .gap(theme.spacing.xs)
                                        .px(theme.spacing.sm)
                                        .py(theme.spacing.xs * 0.5)
                                        .rounded(theme.radii.full)
                                        .cursor_pointer()
                                        .hover(|s| s.bg(theme.colors.bg.hover))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(
                                                move |this, _: &MouseDownEvent, window, cx| {
                                                    cx.stop_propagation();
                                                    this.copy_chat_text_to_clipboard(
                                                        &sel_for_copy,
                                                        cx,
                                                    );
                                                    gpui_base::TextSelection::clear(window, cx);
                                                },
                                            ),
                                        )
                                        .child(
                                            Icon::new(IconName::Copy)
                                                .size(IconSize::Sm)
                                                .color(theme.colors.text.secondary),
                                        )
                                        .child(
                                            div()
                                                .text_size(theme.typography.caption)
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.colors.text.primary)
                                                .child(
                                                    t!("chat.quote.copy_selection_short")
                                                        .into_owned(),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .w(HAIRLINE_PX)
                                        .h(theme.icons.sm)
                                        .bg(theme.colors.border.subtle),
                                )
                                .child(
                                    div()
                                        .id("chat-selection-quote")
                                        .flex()
                                        .items_center()
                                        .gap(theme.spacing.xs)
                                        .px(theme.spacing.sm)
                                        .py(theme.spacing.xs * 0.5)
                                        .rounded(theme.radii.full)
                                        .cursor_pointer()
                                        .bg(theme.colors.accent_muted)
                                        .hover(|s| s.bg(theme.colors.bg.selected))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(
                                                move |this, _: &MouseDownEvent, window, cx| {
                                                    cx.stop_propagation();
                                                    this.quote_text_into_composer(
                                                        &sel_for_quote,
                                                        None,
                                                        Some(window),
                                                        cx,
                                                    );
                                                },
                                            ),
                                        )
                                        .child(
                                            Icon::new(IconName::MessageSquareQuote)
                                                .size(IconSize::Sm)
                                                .color(theme.colors.accent_text),
                                        )
                                        .child(
                                            div()
                                                .text_size(theme.typography.caption)
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.colors.accent_text)
                                                .child(
                                                    t!("chat.quote.quote_to_chat_short")
                                                        .into_owned(),
                                                ),
                                        ),
                                ),
                        ),
                )
            })
            .when(show_jump_pill, |wrap| {
                wrap.child(
                    div()
                        .absolute()
                        .bottom(theme.spacing.sm)
                        .left_0()
                        .right_0()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .rounded(theme.radii.full)
                                .bg(theme.colors.bg.elevated)
                                .border_1()
                                .border_color(theme.colors.border.strong)
                                .child(
                                    Button::new("chat-jump-to-bottom")
                                        .label(jump_label)
                                        .icon(IconName::ChevronDown)
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Sm)
                                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                            this.chat_ui.pin_thread_to_bottom();
                                            cx.notify();
                                        })),
                                ),
                        ),
                )
            });

        if turn_ticks.is_empty() {
            return div()
                .flex_1()
                .min_w_0()
                .min_h_0()
                .flex()
                .flex_row()
                .child(scroll_viewport);
        }

        let rail = self.render_turn_tick_rail(&turn_ticks, &theme, cx);
        div()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_row()
            .child(scroll_viewport)
            .child(rail)
    }

    fn render_turn_tick_rail(
        &self,
        ticks: &[TurnTickItem],
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let total = ticks.len();
        let mut rail = div()
            .id("chat-turn-tick-rail")
            .flex_shrink_0()
            .w(px(TURN_TICK_RAIL_WIDTH_PX))
            .h_full()
            .min_h_0()
            .overflow_y_scroll()
            .py(theme.spacing.md)
            .border_l_1()
            .border_color(theme.colors.border.subtle)
            .bg(theme.colors.bg.panel)
            .flex()
            .flex_col()
            .items_center()
            .when(total <= 16, |el| el.justify_center())
            .gap(theme.spacing.xs);

        for tick in ticks {
            let turn_idx = tick.turn_index;
            let anchor_msg_id = tick.anchor_msg_id;
            let card_id = tick.change_card_id;
            let tick_height = if tick.is_active_highlight || tick.has_timeline_edit {
                TURN_TICK_ACTIVE_HEIGHT_PX
            } else {
                TURN_TICK_HEIGHT_PX
            };
            let tick_width = if tick.is_active_highlight || tick.has_timeline_edit {
                TURN_TICK_WIDTH_ACTIVE_PX
            } else {
                TURN_TICK_WIDTH_NORMAL_PX
            };
            let tick_color = if tick.is_active_highlight {
                theme.colors.accent
            } else if tick.has_timeline_edit {
                theme.colors.accent_text
            } else {
                theme.colors.border.strong
            };

            let tip_text = if tick.has_timeline_edit {
                t!(
                    "chat.ticks.turn_edit_tooltip",
                    turn = turn_idx + 1,
                    summary = tick.summary.as_str()
                )
                .into_owned()
            } else {
                t!(
                    "chat.ticks.turn_tooltip",
                    turn = turn_idx + 1,
                    summary = tick.summary.as_str()
                )
                .into_owned()
            };

            rail = rail.child(
                div()
                    .id(SharedString::from(format!(
                        "chat-turn-tick-{}",
                        tick.anchor_msg_id
                    )))
                    .w_full()
                    .h(px(TURN_TICK_HIT_HEIGHT_PX))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.colors.bg.hover))
                    .tooltip(move |window, cx| Tooltip::new(tip_text.clone()).build(window, cx))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.navigate_to_turn_tick(turn_idx, total, anchor_msg_id, card_id, cx);
                    }))
                    .child(
                        div()
                            .w(px(tick_width))
                            .h(px(tick_height))
                            .rounded(theme.radii.full)
                            .bg(tick_color),
                    ),
            );
        }

        rail
    }

    fn render_welcome_state(&self, theme: &VivaTheme, cx: &mut Context<Self>) -> impl IntoElement {
        let mut root = div()
            .id("chat-welcome-state")
            .w_full()
            .flex()
            .flex_col()
            .items_stretch()
            .gap(theme.spacing.md);

        // 1. Onboarding card when no ACP agent is configured or discovered yet
        if self.acp_agents.is_empty() {
            let entity = cx.entity();
            root = root.child(
                div()
                    .id("chat-no-agent-onboarding")
                    .flex()
                    .flex_col()
                    .items_start()
                    .gap(theme.spacing.sm)
                    .p(theme.spacing.md)
                    .rounded(theme.radii.lg)
                    .bg(theme.colors.bg.elevated)
                    .border_1()
                    .border_color(theme.colors.border.strong)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.sm)
                            .child(
                                div()
                                    .p(theme.spacing.xs)
                                    .rounded(theme.radii.md)
                                    .bg(theme.colors.accent_muted)
                                    .child(
                                        Icon::new(IconName::Bot)
                                            .size(IconSize::Md)
                                            .color(theme.colors.accent_text),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.body)
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(theme.colors.text.primary)
                                    .child(t!("chat.agents.no_agents_card_title").into_owned()),
                            ),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .text_color(theme.colors.text.secondary)
                            .child(t!("chat.agents.no_agents_card_body").into_owned()),
                    )
                    .child(
                        Button::new("chat-onboarding-add-agent")
                            .label(t!("chat.agents.add_agent_button").into_owned())
                            .icon(IconName::Plus)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .on_click(move |_, window, cx| {
                                entity.update(cx, |this, cx| {
                                    this.open_agent_manager_modal(window, cx);
                                });
                            }),
                    ),
            );
        }

        // 2. Compact Recent Sessions section (up to 4 most recent + "View all (N)")
        if !self.chat_ui.saved_sessions.is_empty() {
            let total = self.chat_ui.saved_sessions.len();
            let now_sec = now_epoch_sec();

            let mut rows = div().flex().flex_col().gap(theme.spacing.xs).w_full();
            for sess in self
                .chat_ui
                .saved_sessions
                .iter()
                .take(RECENT_SESSIONS_LIMIT)
            {
                let sess_id = sess.id.clone();
                let edit_count = sess.change_cards.len();
                let edit_label = if edit_count == 1 {
                    t!("chat.sessions.edit_count_one", count = edit_count).into_owned()
                } else {
                    t!("chat.sessions.edit_count_other", count = edit_count).into_owned()
                };
                let rel_time = format_relative_time(sess.updated_at_epoch_sec, now_sec);

                rows = rows.child(
                    div()
                        .id(SharedString::from(format!("chat-recent-sess-{}", sess.id)))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(theme.spacing.sm)
                        .px(theme.spacing.sm)
                        .py(theme.spacing.xs)
                        .rounded(theme.radii.md)
                        .bg(theme.colors.bg.elevated)
                        .border_1()
                        .border_color(theme.colors.border.subtle)
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .on_click(cx.listener(move |this, _: &gpui::ClickEvent, _, cx| {
                            this.switch_to_saved_session(&sess_id, cx);
                        }))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.xs)
                                .child(
                                    Icon::new(IconName::MessageSquare)
                                        .size(IconSize::Sm)
                                        .color(theme.colors.text.tertiary),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(theme.typography.label)
                                        .text_color(theme.colors.text.primary)
                                        .child(SharedString::from(sess.title.clone())),
                                ),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.xs)
                                .when(edit_count > 0, |row| {
                                    row.child(
                                        Badge::new(SharedString::from(edit_label.clone()))
                                            .variant(BadgeVariant::Accent),
                                    )
                                })
                                .child(
                                    div()
                                        .text_size(theme.typography.caption)
                                        .text_color(theme.colors.text.tertiary)
                                        .child(SharedString::from(rel_time)),
                                ),
                        ),
                );
            }

            root = root.child(
                div()
                    .id("chat-recent-sessions")
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(theme.spacing.xs)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Icon::new(IconName::Clock)
                                            .size(IconSize::Sm)
                                            .color(theme.colors.text.tertiary),
                                    )
                                    .child(
                                        div()
                                            .text_size(theme.typography.caption)
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(theme.colors.text.secondary)
                                            .child(
                                                t!("chat.sessions.recent_sessions").into_owned(),
                                            ),
                                    ),
                            )
                            .child(
                                Button::new("chat-recent-view-all")
                                    .label(t!("chat.sessions.view_all", count = total).into_owned())
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                                        this.chat_ui.show_session_list = true;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(rows),
            );
        }

        // 3. Compact starter prompt pills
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

        let mut pills = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.xs)
            .w_full();
        for (id, icon, title, prompt) in examples {
            let entity = cx.entity();
            pills = pills.child(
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
            );
        }

        root.child(
            div()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text.tertiary)
                        .child(t!("chat.welcome.try_label").into_owned()),
                )
                .child(pills),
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

    fn render_activity_group(
        &self,
        group_id: usize,
        entries: &[&ChatMessage],
        expanded: bool,
        is_trailing: bool,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_live = entries.iter().any(|m| m.streaming) || (self.acp_busy && is_trailing);
        let tool_count = entries
            .iter()
            .filter(|m| m.role == ChatMessageRole::Tool)
            .count();
        let has_thought = entries
            .iter()
            .any(|m| m.role == ChatMessageRole::Thought && !m.body.trim().is_empty());

        let leading_icon = if tool_count > 0 {
            IconName::Wrench
        } else {
            IconName::Brain
        };

        let title = if is_live {
            if tool_count > 0 {
                let key = if tool_count == 1 {
                    "chat.thread.activity_running_one"
                } else {
                    "chat.thread.activity_running_other"
                };
                t!(key, count = tool_count).into_owned()
            } else {
                t!("chat.thread.thought_streaming").into_owned()
            }
        } else if tool_count > 0 && has_thought {
            let key = if tool_count == 1 {
                "chat.thread.activity_done_thought_one"
            } else {
                "chat.thread.activity_done_thought_other"
            };
            t!(key, count = tool_count).into_owned()
        } else if tool_count > 0 {
            let key = if tool_count == 1 {
                "chat.thread.steps_one"
            } else {
                "chat.thread.steps_other"
            };
            t!(key, count = tool_count).into_owned()
        } else {
            t!("chat.thread.thought_title").into_owned()
        };

        let meta_label = if expanded {
            if tool_count > 0 {
                t!("chat.thread.hide_steps").into_owned()
            } else {
                t!("chat.thread.hide_thought").into_owned()
            }
        } else {
            latest_activity_preview(entries, 34).unwrap_or_else(|| {
                if tool_count > 0 {
                    t!("chat.thread.show_steps").into_owned()
                } else {
                    t!("chat.thread.show_thought").into_owned()
                }
            })
        };

        let entity = cx.entity();
        let mut body = div()
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs);

        let mut idx = 0_usize;
        while idx < entries.len() {
            let entry = entries[idx];
            if entry.role == ChatMessageRole::Thought {
                let mut chunks = Vec::new();
                while idx < entries.len() && entries[idx].role == ChatMessageRole::Thought {
                    let text = entries[idx].body.trim();
                    if !text.is_empty() {
                        chunks.push(text);
                    }
                    idx += 1;
                }
                if !chunks.is_empty() {
                    let thought_text = SharedString::from(chunks.join("\n\n"));
                    body = body.child(
                        div()
                            .w_full()
                            .min_w_0()
                            .pl(theme.spacing.sm)
                            .border_l_2()
                            .border_color(theme.colors.border.strong)
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.secondary)
                            .line_height(gpui::relative(1.48))
                            .child(SelectableRichText::plain(
                                SharedString::from(format!("chat-thought-{group_id}-{idx}")),
                                thought_text,
                            )),
                    );
                }
            } else {
                let (status, locations, repeat_count) = match &entry.meta {
                    ChatMessageMeta::Tool {
                        status,
                        locations,
                        repeat_count,
                        ..
                    } => (
                        status.as_str(),
                        locations.as_slice(),
                        (*repeat_count).max(1),
                    ),
                    _ => ("completed", &[][..], 1),
                };

                let status_lower = status.to_ascii_lowercase();
                let (status_icon, status_color) = if matches!(
                    status_lower.as_str(),
                    "completed" | "complete" | "done" | "ok" | "succeeded" | "success"
                ) {
                    (IconName::CircleCheck, theme.colors.success)
                } else if matches!(
                    status_lower.as_str(),
                    "error" | "failed" | "fail" | "cancelled" | "rejected"
                ) {
                    (IconName::CircleAlert, theme.colors.danger)
                } else {
                    (IconName::Wrench, theme.colors.accent_text)
                };

                let loc_badge = locations.iter().find_map(|loc| location_basename(loc));

                body = body.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.xs)
                        .child(
                            Icon::new(status_icon)
                                .size(IconSize::Sm)
                                .color(status_color),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.secondary)
                                .line_height(gpui::relative(1.45))
                                .child(SelectableRichText::plain(
                                    SharedString::from(format!(
                                        "chat-tool-step-{group_id}-{}",
                                        entry.id
                                    )),
                                    SharedString::from(entry.body.clone()),
                                )),
                        )
                        .when_some(loc_badge, |row, basename| {
                            row.child(
                                Badge::new(SharedString::from(basename))
                                    .variant(BadgeVariant::Neutral),
                            )
                        })
                        .when(repeat_count > 1, |row| {
                            row.child(
                                Badge::new(SharedString::from(format!("×{repeat_count}")))
                                    .variant(BadgeVariant::Outline),
                            )
                        }),
                );
                idx += 1;
            }
        }

        div()
            .rounded(theme.radii.md)
            .bg(if tool_count > 0 {
                theme.colors.bg.elevated
            } else {
                theme.colors.bg.panel
            })
            .border_1()
            .border_color(theme.colors.border.subtle)
            .overflow_hidden()
            .child(
                Section::new(
                    SharedString::from(format!("chat-activity-group-{group_id}")),
                    title,
                )
                .icon(leading_icon)
                .meta(meta_label)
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

    fn render_assistant_message(
        &self,
        msg: &ChatMessage,
        is_continuation: bool,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let group_name = SharedString::from(format!("chat-asst-group-{}", msg.id));
        let msg_body_full = msg.body.clone();
        let msg_header = msg.localized_header();
        let has_body = !msg.body.trim().is_empty();
        let hover_copy_body = msg_body_full.clone();
        let hover_quote_body = msg_body_full.clone();
        let hover_quote_src = msg_header.clone();

        let body_el: AnyElement = if msg.body.is_empty() && msg.streaming {
            div()
                .w_full()
                .min_w_0()
                .text_size(theme.typography.body)
                .text_color(theme.colors.text.tertiary)
                .line_height(gpui::relative(1.58))
                .child(t!("chat.thread.waiting_stream").into_owned())
                .into_any_element()
        } else {
            let blocks = parse_assistant_markdown(&msg.body, self.doc.fps);

            // Fast path: single plain-text paragraph avoids extra wrapper nesting during 120Hz streaming.
            if blocks.len() == 1
                && let MdBlock::Paragraph(inlines) = &blocks[0]
                && inlines.len() == 1
                && let MdInline::Text(text) = &inlines[0]
            {
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(theme.typography.body)
                    .text_color(theme.colors.text.primary)
                    .line_height(gpui::relative(1.58))
                    .child(SelectableRichText::plain(
                        SharedString::from(format!("chat-asst-plain-{}", msg.id)),
                        SharedString::from(text.clone()),
                    ))
                    .into_any_element()
            } else if blocks.is_empty() {
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(theme.typography.body)
                    .text_color(theme.colors.text.primary)
                    .line_height(gpui::relative(1.58))
                    .child(SelectableRichText::plain(
                        SharedString::from(format!("chat-asst-raw-{}", msg.id)),
                        SharedString::from(msg.body.clone()),
                    ))
                    .into_any_element()
            } else {
                let mut content = div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.sm);
                let mut interactive_idx = 0_usize;

                for block in blocks {
                    content = content.child(self.render_md_block(
                        msg.id,
                        block,
                        &mut interactive_idx,
                        theme,
                        cx,
                    ));
                }

                content.into_any_element()
            }
        };

        let root = div()
            .id(SharedString::from(format!("chat-asst-msg-{}", msg.id)))
            .group(group_name.clone())
            .w_full()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .px(theme.spacing.xs)
            .when(!is_continuation, |el| {
                el.child(
                    div()
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(theme.spacing.xs)
                        .child(
                            div()
                                .min_w_0()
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
                                        .truncate()
                                        .text_size(theme.typography.caption)
                                        .text_color(theme.colors.text.tertiary)
                                        .child(SharedString::from(msg_header.clone())),
                                ),
                        )
                        .when(has_body, |row| {
                            row.child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs * 0.5)
                                    .opacity(0.0)
                                    .group_hover(group_name.clone(), |s| s.opacity(1.0))
                                    .child(
                                        IconButton::new(
                                            SharedString::from(format!(
                                                "chat-asst-copy-{}",
                                                msg.id
                                            )),
                                            IconName::Copy,
                                        )
                                        .sm()
                                        .tooltip(t!("chat.quote.copy_message").into_owned())
                                        .on_click(
                                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                                this.copy_chat_text_to_clipboard(
                                                    &hover_copy_body,
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                    .child(
                                        IconButton::new(
                                            SharedString::from(format!(
                                                "chat-asst-quote-{}",
                                                msg.id
                                            )),
                                            IconName::MessageSquareQuote,
                                        )
                                        .sm()
                                        .tooltip(t!("chat.quote.quote_message").into_owned())
                                        .on_click(
                                            cx.listener(move |this, _: &ClickEvent, window, cx| {
                                                this.quote_text_into_composer(
                                                    &hover_quote_body,
                                                    Some(&hover_quote_src),
                                                    Some(window),
                                                    cx,
                                                );
                                            }),
                                        ),
                                    ),
                            )
                        }),
                )
            })
            .child(body_el);

        if !has_body {
            return root.into_any_element();
        }

        let wb_entity = cx.entity();
        let menu_theme = theme.clone();
        let ctx_body = msg_body_full;
        let ctx_src = msg_header;
        root.context_menu(move |mut menu, window, cx| {
            let sel = gpui_base::TextSelection::selected_text(window, cx);
            if !sel.trim().is_empty() {
                let wb_copy_sel = wb_entity.clone();
                let wb_quote_sel = wb_entity.clone();
                let sel_copy = sel.clone();
                let sel_quote = sel;
                let src_sel = ctx_src.clone();
                menu = menu
                    .item(
                        PopupMenuItem::new(t!("chat.quote.copy_selection").into_owned())
                            .icon(
                                Icon::new(IconName::Copy)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&menu_theme),
                            )
                            .on_click(move |_, window, cx| {
                                wb_copy_sel.update(cx, |this, cx| {
                                    this.copy_chat_text_to_clipboard(&sel_copy, cx);
                                });
                                gpui_base::TextSelection::clear(window, cx);
                            }),
                    )
                    .item(
                        PopupMenuItem::new(t!("chat.quote.quote_selection").into_owned())
                            .icon(
                                Icon::new(IconName::MessageSquareQuote)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&menu_theme),
                            )
                            .on_click(move |_, window, cx| {
                                wb_quote_sel.update(cx, |this, cx| {
                                    this.quote_text_into_composer(
                                        &sel_quote,
                                        Some(&src_sel),
                                        Some(window),
                                        cx,
                                    );
                                });
                            }),
                    )
                    .separator();
            }

            let wb_copy_msg = wb_entity.clone();
            let wb_quote_msg = wb_entity.clone();
            let full_copy = ctx_body.clone();
            let full_quote = ctx_body.clone();
            let src_full = ctx_src.clone();
            menu.item(
                PopupMenuItem::new(t!("chat.quote.copy_message").into_owned())
                    .icon(
                        Icon::new(IconName::Copy)
                            .size(IconSize::Sm)
                            .into_gpui_icon(&menu_theme),
                    )
                    .on_click(move |_, _, cx| {
                        wb_copy_msg.update(cx, |this, cx| {
                            this.copy_chat_text_to_clipboard(&full_copy, cx);
                        });
                    }),
            )
            .item(
                PopupMenuItem::new(t!("chat.quote.quote_message").into_owned())
                    .icon(
                        Icon::new(IconName::MessageSquareQuote)
                            .size(IconSize::Sm)
                            .into_gpui_icon(&menu_theme),
                    )
                    .on_click(move |_, window, cx| {
                        wb_quote_msg.update(cx, |this, cx| {
                            this.quote_text_into_composer(
                                &full_quote,
                                Some(&src_full),
                                Some(window),
                                cx,
                            );
                        });
                    }),
            )
        })
        .into_any_element()
    }

    fn render_md_block(
        &self,
        msg_id: usize,
        block: MdBlock,
        interactive_idx: &mut usize,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match block {
            MdBlock::Paragraph(inlines) => self.render_md_inlines(
                msg_id,
                inlines,
                MdInlineStyle {
                    text_size: theme.typography.body,
                    weight: FontWeight::NORMAL,
                    text_color: theme.colors.text.primary,
                },
                interactive_idx,
                theme,
                cx,
            ),
            MdBlock::Heading { level, inlines } => {
                let text_size = if level <= 2 {
                    theme.typography.title
                } else {
                    theme.typography.body
                };
                div()
                    .w_full()
                    .min_w_0()
                    .pt(theme.spacing.xs)
                    .child(self.render_md_inlines(
                        msg_id,
                        inlines,
                        MdInlineStyle {
                            text_size,
                            weight: FontWeight::SEMIBOLD,
                            text_color: theme.colors.text.primary,
                        },
                        interactive_idx,
                        theme,
                        cx,
                    ))
                    .into_any_element()
            }
            MdBlock::HorizontalRule => div()
                .w_full()
                .my(theme.spacing.sm)
                .h(HAIRLINE_PX)
                .bg(theme.colors.border.subtle)
                .into_any_element(),
            MdBlock::Table {
                headers,
                alignments,
                rows,
            } => {
                let mut table = div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .rounded(theme.radii.md)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .bg(theme.colors.bg.elevated)
                    .overflow_hidden();

                let mut header_row = div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .items_start()
                    .bg(theme.colors.bg.panel)
                    .border_b_1()
                    .border_color(theme.colors.border.subtle);

                for (col_idx, cell_inlines) in headers.into_iter().enumerate() {
                    let align = alignments
                        .get(col_idx)
                        .copied()
                        .unwrap_or(MdTableAlign::Left);
                    let cell = div()
                        .flex_1()
                        .min_w_0()
                        .px(theme.spacing.sm)
                        .py(theme.spacing.xs)
                        .when(col_idx > 0, |el| {
                            el.border_l_1().border_color(theme.colors.border.subtle)
                        })
                        .when(align == MdTableAlign::Center, |el| el.text_center())
                        .when(align == MdTableAlign::Right, |el| el.text_right())
                        .child(self.render_md_inlines(
                            msg_id,
                            cell_inlines,
                            MdInlineStyle {
                                text_size: theme.typography.label,
                                weight: FontWeight::SEMIBOLD,
                                text_color: theme.colors.text.primary,
                            },
                            interactive_idx,
                            theme,
                            cx,
                        ));
                    header_row = header_row.child(cell);
                }
                table = table.child(header_row);

                for (row_idx, row_cells) in rows.into_iter().enumerate() {
                    let mut data_row = div()
                        .w_full()
                        .min_w_0()
                        .flex()
                        .items_start()
                        .when(row_idx > 0, |el| {
                            el.border_t_1().border_color(theme.colors.border.subtle)
                        });
                    for (col_idx, cell_inlines) in row_cells.into_iter().enumerate() {
                        let align = alignments
                            .get(col_idx)
                            .copied()
                            .unwrap_or(MdTableAlign::Left);
                        let cell = div()
                            .flex_1()
                            .min_w_0()
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .when(col_idx > 0, |el| {
                                el.border_l_1().border_color(theme.colors.border.subtle)
                            })
                            .when(align == MdTableAlign::Center, |el| el.text_center())
                            .when(align == MdTableAlign::Right, |el| el.text_right())
                            .child(self.render_md_inlines(
                                msg_id,
                                cell_inlines,
                                MdInlineStyle {
                                    text_size: theme.typography.label,
                                    weight: FontWeight::NORMAL,
                                    text_color: theme.colors.text.primary,
                                },
                                interactive_idx,
                                theme,
                                cx,
                            ));
                        data_row = data_row.child(cell);
                    }
                    table = table.child(data_row);
                }

                table.into_any_element()
            }
            MdBlock::BulletList(items) => {
                let mut col = div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs);
                for item in items {
                    let indent_pl = match item.depth {
                        0 => Pixels::ZERO,
                        1 => theme.spacing.lg,
                        2 => theme.spacing.xxl,
                        _ => theme.spacing.xxl + theme.spacing.lg,
                    };
                    let marker: AnyElement = match item.checked {
                        Some(true) => div()
                            .flex_shrink_0()
                            .pt(theme.spacing.xs)
                            .child(
                                Icon::new(IconName::SquareCheck)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.success),
                            )
                            .into_any_element(),
                        Some(false) => div()
                            .flex_shrink_0()
                            .pt(theme.spacing.xs)
                            .child(
                                Icon::new(IconName::Square)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.text.tertiary),
                            )
                            .into_any_element(),
                        None => div()
                            .flex_shrink_0()
                            .text_size(theme.typography.body)
                            .line_height(gpui::relative(1.58))
                            .text_color(theme.colors.text.tertiary)
                            .child(if item.depth == 0 { "•" } else { "–" })
                            .into_any_element(),
                    };
                    col = col.child(
                        div()
                            .w_full()
                            .min_w_0()
                            .pl(indent_pl)
                            .flex()
                            .items_start()
                            .gap(theme.spacing.sm)
                            .child(marker)
                            .child(div().flex_1().min_w_0().child(self.render_md_inlines(
                                msg_id,
                                item.inlines,
                                MdInlineStyle {
                                    text_size: theme.typography.body,
                                    weight: FontWeight::NORMAL,
                                    text_color: theme.colors.text.primary,
                                },
                                interactive_idx,
                                theme,
                                cx,
                            ))),
                    );
                }
                col.into_any_element()
            }
            MdBlock::OrderedList(items) => {
                let mut col = div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs);
                for (num, item_inlines) in items {
                    col = col.child(
                        div()
                            .w_full()
                            .min_w_0()
                            .flex()
                            .items_start()
                            .gap(theme.spacing.sm)
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_size(theme.typography.body)
                                    .line_height(gpui::relative(1.58))
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(format!("{num}."))),
                            )
                            .child(div().flex_1().min_w_0().child(self.render_md_inlines(
                                msg_id,
                                item_inlines,
                                MdInlineStyle {
                                    text_size: theme.typography.body,
                                    weight: FontWeight::NORMAL,
                                    text_color: theme.colors.text.primary,
                                },
                                interactive_idx,
                                theme,
                                cx,
                            ))),
                    );
                }
                col.into_any_element()
            }
            MdBlock::CodeBlock { language, code } => {
                let copy_idx = *interactive_idx;
                *interactive_idx += 1;
                let lang_tag = language
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let lang_label = lang_tag
                    .clone()
                    .unwrap_or_else(|| t!("chat.thread.code_label").into_owned());
                let code_to_copy = code.clone();
                let fenced_quote = match lang_tag.as_deref() {
                    Some(lang) => format!("```{lang}\n{code}\n```"),
                    None => format!("```\n{code}\n```"),
                };
                let code_src_label = lang_label.clone();

                div()
                    .w_full()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .rounded(theme.radii.md)
                    .bg(theme.colors.bg.window)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .overflow_hidden()
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(theme.spacing.sm)
                            .px(theme.spacing.sm)
                            .py(theme.spacing.xs)
                            .bg(theme.colors.bg.elevated)
                            .border_b_1()
                            .border_color(theme.colors.border.subtle)
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(lang_label)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Button::new(SharedString::from(format!(
                                            "chat-code-quote-{msg_id}-{copy_idx}"
                                        )))
                                        .label(t!("chat.quote.quote_code").into_owned())
                                        .icon(IconName::MessageSquareQuote)
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Sm)
                                        .on_click(
                                            cx.listener(move |this, _: &ClickEvent, window, cx| {
                                                this.quote_text_into_composer(
                                                    &fenced_quote,
                                                    Some(&code_src_label),
                                                    Some(window),
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                    .child(
                                        Button::new(SharedString::from(format!(
                                            "chat-code-copy-{msg_id}-{copy_idx}"
                                        )))
                                        .label(t!("chat.thread.copy_code").into_owned())
                                        .icon(IconName::Copy)
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Sm)
                                        .on_click(
                                            cx.listener(move |this, _: &ClickEvent, _, cx| {
                                                cx.write_to_clipboard(
                                                    gpui::ClipboardItem::new_string(
                                                        code_to_copy.clone(),
                                                    ),
                                                );
                                                this.push_toast(
                                                    1,
                                                    t!("chat.thread.code_copied").into_owned(),
                                                );
                                                cx.notify();
                                            }),
                                        ),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .p(theme.spacing.sm)
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.primary)
                            .line_height(gpui::relative(1.45))
                            .child(SelectableRichText::plain(
                                SharedString::from(format!("chat-code-body-{msg_id}-{copy_idx}")),
                                SharedString::from(code),
                            )),
                    )
                    .into_any_element()
            }
            MdBlock::Blockquote(inlines) => div()
                .w_full()
                .min_w_0()
                .pl(theme.spacing.md)
                .border_l_2()
                .border_color(theme.colors.accent)
                .text_color(theme.colors.text.secondary)
                .child(self.render_md_inlines(
                    msg_id,
                    inlines,
                    MdInlineStyle {
                        text_size: theme.typography.body,
                        weight: FontWeight::NORMAL,
                        text_color: theme.colors.text.secondary,
                    },
                    interactive_idx,
                    theme,
                    cx,
                ))
                .into_any_element(),
        }
    }

    fn resolve_clip_display_label(&self, clip_id: &str) -> String {
        self.doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| c.label.clone())
            .filter(|l| !l.trim().is_empty())
            .unwrap_or_else(|| clip_id.to_string())
    }

    fn render_md_inlines(
        &self,
        msg_id: usize,
        inlines: Vec<MdInline>,
        style: MdInlineStyle,
        interactive_idx: &mut usize,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let built = build_styled_inline_runs(inlines, theme, |clip_id| {
            self.resolve_clip_display_label(clip_id)
        });

        let full_text_shared = SharedString::from(built.full_text);
        let mut styled = StyledText::new(full_text_shared.clone());
        if !built.highlights.is_empty() {
            styled = styled.with_highlights(built.highlights);
        }
        if !built.font_overrides.is_empty() {
            styled = styled.with_font_family_overrides(built.font_overrides);
        }

        let container = div()
            .w_full()
            .min_w_0()
            .text_size(style.text_size)
            .font_weight(style.weight)
            .text_color(style.text_color)
            .line_height(gpui::relative(1.58));

        let idx = *interactive_idx;
        *interactive_idx += 1;
        let elem_id = SharedString::from(format!("chat-msg-{msg_id}-rich-{idx}"));

        if built.click_targets.is_empty() {
            return container
                .child(SelectableRichText::styled(
                    elem_id,
                    full_text_shared,
                    styled,
                ))
                .into_any_element();
        }

        let ranges: Vec<Range<usize>> = built
            .click_targets
            .iter()
            .map(|(range, _)| range.clone())
            .collect();
        let click_targets = Rc::new(built.click_targets);
        let entity = cx.entity();

        let selectable = SelectableRichText::styled(elem_id, full_text_shared, styled)
            .on_click_ranges(ranges, move |range_ix, _window, cx| {
                let Some((_, action)) = click_targets.get(range_ix) else {
                    return;
                };
                match action {
                    InlineClickAction::SeekTimecode { display, seconds } => {
                        let seconds = *seconds;
                        let display = display.clone();
                        entity.update(cx, |this, cx| {
                            this.stop_playback();
                            this.playhead_sec = seconds.clamp(0.0, this.doc.duration.max(0.0));
                            this.drawers_ui.active_center_surface =
                                crate::ui::drawers::CenterSurface::Composition;
                            this.refresh_preview();
                            this.status_banner =
                                t!("chat.thread.jumped_to_timecode", time = display.as_str())
                                    .into_owned();
                            cx.notify();
                        });
                    }
                    InlineClickAction::SelectClip { clip_id, label } => {
                        let clip_id = clip_id.clone();
                        let label = label.clone();
                        entity.update(cx, |this, cx| {
                            this.selected_clip_id = Some(clip_id.clone());
                            if let Some(clip) = this
                                .doc
                                .tracks
                                .iter()
                                .flat_map(|t| t.clips.iter())
                                .find(|c| c.id == clip_id)
                            {
                                let start = clip.start;
                                this.stop_playback();
                                this.playhead_sec = start.clamp(0.0, this.doc.duration.max(0.0));
                            }
                            this.drawers_ui.active_center_surface =
                                crate::ui::drawers::CenterSurface::Composition;
                            this.refresh_preview();
                            this.status_banner =
                                t!("chat.thread.selected_clip_status", label = label.as_str())
                                    .into_owned();
                            cx.notify();
                        });
                    }
                    InlineClickAction::OpenUrl { url } => {
                        let _ = std::process::Command::new("open").arg(url).spawn();
                    }
                }
            });

        container.child(selectable).into_any_element()
    }

    fn render_user_message(
        &self,
        msg: &ChatMessage,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let group_name = SharedString::from(format!("chat-user-group-{}", msg.id));
        let msg_header = msg.localized_header();
        let msg_body = msg.body.clone();
        let hover_copy_body = msg_body.clone();
        let hover_quote_body = msg_body.clone();
        let hover_quote_src = msg_header.clone();
        let wb_entity = cx.entity();
        let menu_theme = theme.clone();
        let ctx_body = msg_body.clone();
        let ctx_src = msg_header.clone();

        div()
            .id(SharedString::from(format!("chat-user-msg-{}", msg.id)))
            .group(group_name.clone())
            .flex()
            .flex_col()
            .items_end()
            .gap(theme.spacing.xs)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs * 0.5)
                            .opacity(0.0)
                            .group_hover(group_name, |s| s.opacity(1.0))
                            .child(
                                IconButton::new(
                                    SharedString::from(format!("chat-user-copy-{}", msg.id)),
                                    IconName::Copy,
                                )
                                .sm()
                                .tooltip(t!("chat.quote.copy_message").into_owned())
                                .on_click(cx.listener(
                                    move |this, _: &ClickEvent, _, cx| {
                                        this.copy_chat_text_to_clipboard(&hover_copy_body, cx);
                                    },
                                )),
                            )
                            .child(
                                IconButton::new(
                                    SharedString::from(format!("chat-user-quote-{}", msg.id)),
                                    IconName::MessageSquareQuote,
                                )
                                .sm()
                                .tooltip(t!("chat.quote.quote_message").into_owned())
                                .on_click(cx.listener(
                                    move |this, _: &ClickEvent, window, cx| {
                                        this.quote_text_into_composer(
                                            &hover_quote_body,
                                            Some(&hover_quote_src),
                                            Some(window),
                                            cx,
                                        );
                                    },
                                )),
                            ),
                    )
                    .child(
                        div()
                            .px(theme.spacing.xs)
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(msg_header)),
                    ),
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
                    .child(SelectableRichText::plain(
                        SharedString::from(format!("chat-user-text-{}", msg.id)),
                        SharedString::from(msg_body),
                    )),
            )
            .context_menu(move |mut menu, window, cx| {
                let sel = gpui_base::TextSelection::selected_text(window, cx);
                if !sel.trim().is_empty() {
                    let wb_copy_sel = wb_entity.clone();
                    let wb_quote_sel = wb_entity.clone();
                    let sel_copy = sel.clone();
                    let sel_quote = sel;
                    let src_sel = ctx_src.clone();
                    menu = menu
                        .item(
                            PopupMenuItem::new(t!("chat.quote.copy_selection").into_owned())
                                .icon(
                                    Icon::new(IconName::Copy)
                                        .size(IconSize::Sm)
                                        .into_gpui_icon(&menu_theme),
                                )
                                .on_click(move |_, window, cx| {
                                    wb_copy_sel.update(cx, |this, cx| {
                                        this.copy_chat_text_to_clipboard(&sel_copy, cx);
                                    });
                                    gpui_base::TextSelection::clear(window, cx);
                                }),
                        )
                        .item(
                            PopupMenuItem::new(t!("chat.quote.quote_selection").into_owned())
                                .icon(
                                    Icon::new(IconName::MessageSquareQuote)
                                        .size(IconSize::Sm)
                                        .into_gpui_icon(&menu_theme),
                                )
                                .on_click(move |_, window, cx| {
                                    wb_quote_sel.update(cx, |this, cx| {
                                        this.quote_text_into_composer(
                                            &sel_quote,
                                            Some(&src_sel),
                                            Some(window),
                                            cx,
                                        );
                                    });
                                }),
                        )
                        .separator();
                }

                let wb_copy_msg = wb_entity.clone();
                let wb_quote_msg = wb_entity.clone();
                let full_copy = ctx_body.clone();
                let full_quote = ctx_body.clone();
                let src_full = ctx_src.clone();
                menu.item(
                    PopupMenuItem::new(t!("chat.quote.copy_message").into_owned())
                        .icon(
                            Icon::new(IconName::Copy)
                                .size(IconSize::Sm)
                                .into_gpui_icon(&menu_theme),
                        )
                        .on_click(move |_, _, cx| {
                            wb_copy_msg.update(cx, |this, cx| {
                                this.copy_chat_text_to_clipboard(&full_copy, cx);
                            });
                        }),
                )
                .item(
                    PopupMenuItem::new(t!("chat.quote.quote_message").into_owned())
                        .icon(
                            Icon::new(IconName::MessageSquareQuote)
                                .size(IconSize::Sm)
                                .into_gpui_icon(&menu_theme),
                        )
                        .on_click(move |_, window, cx| {
                            wb_quote_msg.update(cx, |this, cx| {
                                this.quote_text_into_composer(
                                    &full_quote,
                                    Some(&src_full),
                                    Some(window),
                                    cx,
                                );
                            });
                        }),
                )
            })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum InlineClickAction {
    SeekTimecode { display: String, seconds: f64 },
    SelectClip { clip_id: String, label: String },
    OpenUrl { url: String },
}

struct BuiltInlineText {
    full_text: String,
    highlights: Vec<(Range<usize>, HighlightStyle)>,
    font_overrides: Vec<(Range<usize>, SharedString)>,
    click_targets: Vec<(Range<usize>, InlineClickAction)>,
}

/// Converts parsed [`MdInline`] spans into a single flat string plus sorted, non-overlapping
/// `HighlightStyle` runs, matching monospace `font_overrides`, and interactive click ranges.
///
/// GPUI invariant guaranteed by construction: every range in `font_overrides` has an exact
/// matching `(range, HighlightStyle)` entry in `highlights`, all ranges are non-empty, sorted,
/// non-overlapping, and aligned on UTF-8 char boundaries.
fn build_styled_inline_runs<F>(
    inlines: Vec<MdInline>,
    theme: &VivaTheme,
    mut resolve_clip_label: F,
) -> BuiltInlineText
where
    F: FnMut(&str) -> String,
{
    let mut full_text = String::new();
    let mut highlights: Vec<(Range<usize>, HighlightStyle)> = Vec::new();
    let mut font_overrides: Vec<(Range<usize>, SharedString)> = Vec::new();
    let mut click_targets: Vec<(Range<usize>, InlineClickAction)> = Vec::new();
    let mono_font = SharedString::from("Menlo");

    for span in inlines {
        match span {
            MdInline::Text(s) => {
                full_text.push_str(&s);
            }
            MdInline::Bold(s) => {
                if !s.is_empty() {
                    let start = full_text.len();
                    full_text.push_str(&s);
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.text.primary),
                            font_weight: Some(FontWeight::SEMIBOLD),
                            ..Default::default()
                        },
                    ));
                }
            }
            MdInline::Italic(s) => {
                if !s.is_empty() {
                    let start = full_text.len();
                    full_text.push_str(&s);
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            font_style: Some(FontStyle::Italic),
                            ..Default::default()
                        },
                    ));
                }
            }
            MdInline::Code(s) => {
                if !s.is_empty() {
                    let start = full_text.len();
                    full_text.push('\u{00A0}');
                    full_text.push_str(&s);
                    full_text.push('\u{00A0}');
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.text.primary),
                            background_color: Some(theme.colors.bg.elevated),
                            ..Default::default()
                        },
                    ));
                    font_overrides.push((start..end, mono_font.clone()));
                }
            }
            MdInline::BoldCode(s) => {
                if !s.is_empty() {
                    let start = full_text.len();
                    full_text.push('\u{00A0}');
                    full_text.push_str(&s);
                    full_text.push('\u{00A0}');
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.text.primary),
                            font_weight: Some(FontWeight::SEMIBOLD),
                            background_color: Some(theme.colors.bg.elevated),
                            ..Default::default()
                        },
                    ));
                    font_overrides.push((start..end, mono_font.clone()));
                }
            }
            MdInline::Link { label, url, bold } => {
                if !label.is_empty() {
                    let start = full_text.len();
                    full_text.push_str(&label);
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.accent_text),
                            font_weight: bold.then_some(FontWeight::SEMIBOLD),
                            underline: Some(UnderlineStyle {
                                thickness: HAIRLINE_PX,
                                color: Some(theme.colors.accent_text),
                                wavy: false,
                            }),
                            ..Default::default()
                        },
                    ));
                    click_targets.push((start..end, InlineClickAction::OpenUrl { url }));
                }
            }
            MdInline::Timecode { display, seconds } => {
                if !display.is_empty() {
                    let start = full_text.len();
                    full_text.push('\u{00A0}');
                    full_text.push_str(&display);
                    full_text.push('\u{00A0}');
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.accent_text),
                            font_weight: Some(FontWeight::MEDIUM),
                            background_color: Some(theme.colors.accent_muted),
                            ..Default::default()
                        },
                    ));
                    font_overrides.push((start..end, mono_font.clone()));
                    click_targets.push((
                        start..end,
                        InlineClickAction::SeekTimecode { display, seconds },
                    ));
                }
            }
            MdInline::ClipMention { clip_id, .. } => {
                let label = resolve_clip_label(&clip_id);
                if !label.is_empty() {
                    let start = full_text.len();
                    full_text.push('\u{00A0}');
                    full_text.push_str(&label);
                    full_text.push('\u{00A0}');
                    let end = full_text.len();
                    highlights.push((
                        start..end,
                        HighlightStyle {
                            color: Some(theme.colors.info),
                            font_weight: Some(FontWeight::MEDIUM),
                            background_color: Some(theme.colors.info_muted),
                            ..Default::default()
                        },
                    ));
                    font_overrides.push((start..end, mono_font.clone()));
                    click_targets
                        .push((start..end, InlineClickAction::SelectClip { clip_id, label }));
                }
            }
        }
    }

    BuiltInlineText {
        full_text,
        highlights,
        font_overrides,
        click_targets,
    }
}

#[derive(Clone, Copy)]
struct MdInlineStyle {
    text_size: Pixels,
    weight: FontWeight,
    text_color: Hsla,
}

fn render_system_notice(msg: &ChatMessage, theme: &VivaTheme) -> impl IntoElement {
    div()
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .rounded(theme.radii.sm)
        .bg(theme.colors.bg.hover)
        .text_size(theme.typography.caption)
        .text_color(theme.colors.text.secondary)
        .child(SelectableRichText::plain(
            SharedString::from(format!("chat-sys-note-{}", msg.id)),
            SharedString::from(msg.body.clone()),
        ))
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
            ThreadItem::ActivityGroup { group_id: 4, entries } if entries.len() == 2
        ));
        assert!(matches!(
            &grouped[3],
            ThreadItem::Message(m) if m.role == ChatMessageRole::Assistant
        ));
    }

    #[test]
    fn extract_turn_ticks_tracks_edits_restored_cards_and_active_highlight() {
        use crate::ui::chat::changes::{ChangeKind, TimelineChangeRegion, TimelineChangeSummary};

        let make_card = |id: usize, anchor_msg_id: usize, restored: bool| {
            let summary = TimelineChangeSummary {
                modified_clips: 1,
                regions: vec![TimelineChangeRegion {
                    start_sec: id as f64,
                    end_sec: id as f64 + 1.0,
                    kind: ChangeKind::Changed,
                    track_id: Some("video-1".into()),
                    clip_id: Some(format!("shot-{id}")),
                }],
                ..Default::default()
            };
            let highlight = summary.to_highlight(Some(format!("rev-{id}")));
            ChangeCardEntry {
                id,
                anchor_msg_id,
                pre_revision_id: Some("rev-0".into()),
                post_revision_id: Some(format!("rev-{id}")),
                title: format!("turn-{id}"),
                summary,
                highlight,
                restored,
            }
        };

        let messages = vec![
            msg(1, ChatMessageRole::System, "Ready"),
            msg(2, ChatMessageRole::User, "Review pacing"),
            msg(3, ChatMessageRole::Assistant, "Pacing looks tight."),
            msg(4, ChatMessageRole::User, "Trim   long\npauses on track 1"),
            msg(5, ChatMessageRole::Tool, "trim_silences"),
            msg(6, ChatMessageRole::Assistant, "Trimmed 3 pauses."),
            msg(7, ChatMessageRole::User, "Add film grain"),
            msg(8, ChatMessageRole::Assistant, "Added film grain."),
        ];

        let cards = vec![make_card(10, 6, false), make_card(11, 8, true)];

        // Card 11 is restored so only turn #1 (card 10) counts as an active timeline edit.
        let ticks = extract_turn_ticks(&messages, &cards, None);
        assert_eq!(ticks.len(), 3);

        assert_eq!(ticks[0].turn_index, 0);
        assert_eq!(ticks[0].anchor_msg_id, 2);
        assert_eq!(ticks[0].summary, "Review pacing");
        assert!(!ticks[0].has_timeline_edit);
        assert_eq!(ticks[0].change_card_id, None);
        assert!(!ticks[0].is_active_highlight);

        assert_eq!(ticks[1].turn_index, 1);
        assert_eq!(ticks[1].anchor_msg_id, 4);
        assert_eq!(ticks[1].summary, "Trim long pauses on track 1");
        assert!(ticks[1].has_timeline_edit);
        assert_eq!(ticks[1].change_card_id, Some(10));
        assert!(ticks[1].is_active_highlight);

        assert_eq!(ticks[2].turn_index, 2);
        assert_eq!(ticks[2].anchor_msg_id, 7);
        assert!(!ticks[2].has_timeline_edit);
        assert_eq!(ticks[2].change_card_id, None);
        assert!(!ticks[2].is_active_highlight);

        // With two active edit cards, explicit active_highlight_card_id selects the matching tick.
        let two_active = vec![make_card(10, 6, false), make_card(11, 8, false)];
        let explicit = extract_turn_ticks(&messages, &two_active, Some(10));
        assert!(explicit[1].is_active_highlight);
        assert!(!explicit[2].is_active_highlight);

        let fallback = extract_turn_ticks(&messages, &two_active, None);
        assert!(!fallback[1].is_active_highlight);
        assert!(fallback[2].is_active_highlight);
    }

    #[test]
    fn interleaved_thoughts_and_tools_collapse_into_single_activity_group() {
        let messages = vec![
            msg(1, ChatMessageRole::User, "Trim pauses"),
            msg(
                2,
                ChatMessageRole::Thought,
                "Inspecting tracks\nChecking aroll-01",
            ),
            msg(3, ChatMessageRole::Tool, "get_project_info"),
            msg(4, ChatMessageRole::Thought, "Found 3 long pauses"),
            msg(5, ChatMessageRole::Tool, "cut_ranges"),
            msg(6, ChatMessageRole::Thought, "Validating timeline"),
            msg(7, ChatMessageRole::Tool, "lint_and_validate"),
            msg(8, ChatMessageRole::Assistant, "Trimmed 3 long pauses."),
        ];
        let grouped = group_thread_messages(&messages);
        assert_eq!(grouped.len(), 3);
        assert!(matches!(
            &grouped[0],
            ThreadItem::Message(m) if m.role == ChatMessageRole::User
        ));
        match &grouped[1] {
            ThreadItem::ActivityGroup { group_id, entries } => {
                assert_eq!(*group_id, 2);
                assert_eq!(entries.len(), 6);
                assert_eq!(
                    latest_activity_preview(entries, 34).as_deref(),
                    Some("lint_and_validate")
                );
                assert_eq!(
                    latest_activity_preview(&entries[..1], 34).as_deref(),
                    Some("Checking aroll-01")
                );
            }
            _ => panic!("expected unified ActivityGroup"),
        }
        assert!(matches!(
            &grouped[2],
            ThreadItem::Message(m) if m.role == ChatMessageRole::Assistant
        ));
    }

    #[test]
    fn styled_inline_runs_satisfy_gpui_highlight_and_font_override_invariants() {
        use super::super::markdown::parse_inline_spans;
        use crate::ui::theme::fallback_accent;

        let theme = VivaTheme::dark(fallback_accent(), false);
        let spans = parse_inline_spans(
            "仓库 **`zzqDeco/singee`（v0.8.0）** 参考 **[Singee](https://github.com/zzqDeco/singee)** 在 00:12 调整 @clip:shot-a 与 *斜体* `code`。",
            30,
        );
        let built = build_styled_inline_runs(spans, &theme, |id| format!("Clip({id})"));

        // 1. Every highlight range must be valid UTF-8 char boundaries, non-empty, sorted, non-overlapping.
        let mut prev_end = 0_usize;
        for (range, _) in &built.highlights {
            assert!(range.start < range.end, "empty highlight range: {range:?}");
            assert!(
                range.start >= prev_end,
                "highlights unsorted/overlapping: {range:?} after {prev_end}"
            );
            assert!(built.full_text.is_char_boundary(range.start));
            assert!(built.full_text.is_char_boundary(range.end));
            prev_end = range.end;
        }
        assert!(prev_end <= built.full_text.len());

        // 2. Every font_override range MUST have an exact matching range in highlights.
        assert!(!built.font_overrides.is_empty());
        for (ov_range, family) in &built.font_overrides {
            assert_eq!(family.as_ref(), "Menlo");
            assert!(
                built
                    .highlights
                    .iter()
                    .any(|(h_range, _)| h_range == ov_range),
                "font_override {ov_range:?} missing exact matching highlight range"
            );
        }

        // 3. Click targets match expected Link, Timecode, and ClipMention spans.
        assert_eq!(built.click_targets.len(), 3);
        assert!(matches!(
            &built.click_targets[0].1,
            InlineClickAction::OpenUrl { url } if url == "https://github.com/zzqDeco/singee"
        ));
        assert!(matches!(
            &built.click_targets[1].1,
            InlineClickAction::SeekTimecode { display, .. } if display == "00:12"
        ));
        assert!(matches!(
            &built.click_targets[2].1,
            InlineClickAction::SelectClip { clip_id, label } if clip_id == "shot-a" && label == "Clip(shot-a)"
        ));
    }
}
