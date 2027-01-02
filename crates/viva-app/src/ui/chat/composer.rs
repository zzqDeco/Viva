//! Multiline `gpui-component` composer with `@` mentions, `/` slash commands, auto-attached
//! selection `ContextChip`s, send/stop button, and compact vs centered empty-project variants.

use gpui::{
    Anchor, AnyElement, App, Context, Focusable, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, MouseDownEvent, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, prelude::*, px,
};
use gpui_component::Sizable as _;
use gpui_component::button::{Button as GpuiButton, ButtonVariants as _};
use gpui_component::input::{InputEvent, Textarea, TextareaState};
use gpui_component::popover::Popover;
use rust_i18n::t;
use std::path::Path;
use viva_acp::{AcpConfigOption, PermissionMode};

use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, ContextChip, Icon, IconButton,
    IconName, IconSize,
};
use crate::ui::palette::{
    CatalogLocale, CatalogPayload, CatalogTrigger, ProjectContext, search_commands,
    search_mentions, to_lucide_icon,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::mentions::{
    ActiveTrigger, ComposerTriggerKind, ContextChipItem, ContextChipKind, apply_trigger_completion,
    compose_prompt_with_context, format_doc_mention_token, parse_composer_trigger,
    scan_project_markdown_docs,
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
const AGENT_POPOVER_WIDTH_PX: f32 = 276.0;
const AGENT_PILL_MAX_WIDTH_PX: f32 = 112.0;
const HAIRLINE_PX: f32 = 1.0;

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

fn build_doc_mention_suggestions(
    workspace_root: &Path,
    sub_query: &str,
    limit: usize,
) -> Vec<PopupSuggestion> {
    let q = sub_query.trim().to_ascii_lowercase();
    let subtitle = t!("chat.catalog.mention_doc").into_owned();
    scan_project_markdown_docs(workspace_root)
        .into_iter()
        .filter(|rel| q.is_empty() || rel.to_ascii_lowercase().contains(&q))
        .take(limit)
        .map(|rel| {
            let token = format_doc_mention_token(&rel);
            let short_label = Path::new(&rel)
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
                .unwrap_or_else(|| rel.clone());
            PopupSuggestion {
                id: format!("doc:{rel}"),
                label: rel.clone(),
                subtitle: subtitle.clone(),
                icon: IconName::FileText,
                insert_text: token.clone(),
                chip: Some(ContextChipItem {
                    id: format!("doc:{rel}"),
                    kind: ContextChipKind::Document,
                    label: short_label,
                    reference: token,
                    auto_attached: false,
                }),
            }
        })
        .collect()
}

fn build_mention_suggestions(wb: &VivaWorkbench, query: &str) -> Vec<PopupSuggestion> {
    let q_lower = query.trim().to_ascii_lowercase();
    if let Some(rest) = q_lower.strip_prefix("doc:") {
        return build_doc_mention_suggestions(&wb.workspace.root, rest, POPUP_MAX_ITEMS);
    }

    let locale = CatalogLocale::from_tag(&rust_i18n::locale());
    let project = ProjectContext::from_doc_and_media(&wb.doc, &wb.media_map);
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

    let mut suggestions: Vec<PopupSuggestion> =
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
                    CatalogPayload::Effect { effect_id }
                    | CatalogPayload::Transition { effect_id } => Some(ContextChipItem {
                        id: format!("effect:{effect_id}"),
                        kind: ContextChipKind::Effect,
                        label: e.title.clone(),
                        reference: e.insert_text.clone(),
                        auto_attached: false,
                    }),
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
            .collect();

    if trigger == CatalogTrigger::AnyMention {
        let doc_query = if q_lower == "doc" || q_lower == "docs" {
            ""
        } else {
            query.trim()
        };
        let doc_matches =
            build_doc_mention_suggestions(&wb.workspace.root, doc_query, POPUP_MAX_ITEMS);
        if q_lower == "doc" || q_lower == "docs" || q_lower.contains(".md") {
            let mut merged = doc_matches;
            for item in suggestions {
                if merged.len() >= POPUP_MAX_ITEMS {
                    break;
                }
                merged.push(item);
            }
            suggestions = merged;
        } else {
            for doc in doc_matches {
                if suggestions.len() >= POPUP_MAX_ITEMS {
                    break;
                }
                if !suggestions.iter().any(|s| s.id == doc.id) {
                    suggestions.push(doc);
                }
            }
        }
    }

    suggestions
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

            self.chat_ui.composer_state = Some(state.clone());
            self.chat_ui.composer_subscriptions.push(sub);
            self.chat_ui.last_placeholder_key = Some((variant, placeholder_text));
            if let Some(draft) = self.chat_ui.pending_restored_composer_draft.take()
                && !draft.is_empty()
            {
                state.update(cx, |s, cx| {
                    s.set_value(draft, window, cx);
                });
            }
            return;
        }

        if let Some(draft) = self.chat_ui.pending_restored_composer_draft.take()
            && let Some(state) = self.chat_ui.composer_state.clone()
        {
            state.update(cx, |s, cx| {
                s.set_value(draft, window, cx);
            });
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

    /// Composes `raw_prompt` with all currently active context chips, clears manually attached
    /// chips, and dispatches (or steers/queues mid-turn when `acp_busy`) via the main tracked ACP path.
    pub(crate) fn submit_chat_prompt_text_with_mode(
        &mut self,
        raw_prompt: String,
        steer_now: bool,
        cx: &mut Context<Self>,
    ) {
        let trimmed = raw_prompt.trim().to_string();
        if trimmed.is_empty() {
            return;
        }

        let effective_prompt = if trimmed == "/design" {
            t!("palette.slash.design.prompt").into_owned()
        } else {
            trimmed.clone()
        };
        let chips = self.active_context_chips();
        let full_prompt = compose_prompt_with_context(&effective_prompt, &chips);
        self.chat_ui.attached_chips.clear();

        self.enqueue_or_dispatch_prompt(full_prompt, trimmed, steer_now, cx);
    }

    /// Composes `raw_prompt` with active context chips and dispatches (or steers mid-turn).
    pub(crate) fn submit_chat_prompt_text(&mut self, raw_prompt: String, cx: &mut Context<Self>) {
        self.submit_chat_prompt_text_with_mode(raw_prompt, true, cx);
    }

    /// Submits the current composer buffer immediately when idle, or mid-turn as either a live
    /// steering interruption (`steer_now = true`) or a non-interrupting queue item (`steer_now = false`).
    pub(crate) fn submit_composer_with_mode(
        &mut self,
        steer_now: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let raw = self
            .chat_ui
            .composer_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        if raw.trim().is_empty() {
            return;
        }

        // Clear composer buffer immediately so the user can keep typing without delay.
        if let Some(state) = self.chat_ui.composer_state.clone() {
            state.update(cx, |s, cx| {
                s.set_value(String::new(), window, cx);
            });
        }
        self.chat_ui.popup = None;
        self.chat_ui.popup_dismissed_at = None;

        self.submit_chat_prompt_text_with_mode(raw, steer_now, cx);
    }

    pub(crate) fn submit_composer(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.submit_composer_with_mode(true, window, cx);
    }

    fn handle_composer_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        if self.chat_ui.popup.is_none() {
            // Option+Enter queues a follow-up prompt without interrupting the active turn.
            if key == "enter"
                && event.keystroke.modifiers.alt
                && !event.keystroke.modifiers.shift
                && !event.keystroke.modifiers.platform
                && !event.keystroke.modifiers.control
            {
                self.submit_composer_with_mode(false, window, cx);
                cx.stop_propagation();
            }
            return;
        }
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

        let is_focused = self.chat_ui.composer_focused;
        let border_color = if is_focused {
            theme.colors.border.focus
        } else {
            theme.colors.border.subtle
        };
        let hover_border = if is_focused {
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
            .hover(move |s| s.border_color(hover_border))
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_composer_key_down(event, window, cx);
            }));

        if !chips.is_empty() {
            let mut chip_row = div()
                .px(theme.spacing.sm)
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme.spacing.xs);
            for chip in &chips {
                let chip_id = chip.id.clone();
                let (icon, badge_variant) = match chip.kind {
                    ContextChipKind::Clip => (IconName::Film, BadgeVariant::Accent),
                    ContextChipKind::Asset => (IconName::Image, BadgeVariant::Accent),
                    ContextChipKind::Effect => (IconName::Sparkles, BadgeVariant::Accent),
                    ContextChipKind::Time => (IconName::Clock, BadgeVariant::Accent),
                    ContextChipKind::FrameRegion => (IconName::Crosshair, BadgeVariant::Accent),
                    ContextChipKind::Document => (IconName::FileText, BadgeVariant::Info),
                    ContextChipKind::Quote => (IconName::MessageSquareQuote, BadgeVariant::Neutral),
                };
                chip_row = chip_row.child(render_context_chip(
                    chip_id,
                    chip.label.clone(),
                    icon,
                    badge_variant,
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

        // Footer bar: always-visible Agent selector pill, @ / trigger buttons, permission toggle, send / stop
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

        let agent_selector_el = self.render_composer_agent_selector(variant, &theme, cx);
        let model_selector_el = self.render_composer_model_selector(variant, &theme, cx);
        let has_model_selector = model_selector_el.is_some();
        let has_draft = self
            .chat_ui
            .composer_state
            .as_ref()
            .is_some_and(|s| !s.read(cx).value().trim().is_empty());

        let perm_control: AnyElement = match variant {
            ComposerVariant::Compact => IconButton::new("chat-perm-toggle", perm_icon)
                .sm()
                .variant(ButtonVariant::Ghost)
                .tooltip(perm_label.clone())
                .accessibility_label(perm_label)
                .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                    this.toggle_acp_permission_mode(cx);
                }))
                .into_any_element(),
            ComposerVariant::Centered => Button::new("chat-perm-toggle")
                .label(perm_label)
                .icon(perm_icon)
                .variant(ButtonVariant::Ghost)
                .size(ButtonSize::Sm)
                .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                    this.toggle_acp_permission_mode(cx);
                }))
                .into_any_element(),
        };

        let left_tools = div()
            .flex_1()
            .min_w_0()
            .flex()
            .when(has_model_selector || (self.acp_busy && has_draft), |row| {
                row.flex_wrap()
            })
            .items_center()
            .gap(theme.spacing.xs)
            .child(agent_selector_el)
            .children(model_selector_el)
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
            .child(perm_control);

        let can_steer_lossless = self.chat_ui.active_steer_protocol.is_supported();

        let submit_btn = if self.acp_busy && has_draft {
            if can_steer_lossless {
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("chat-composer-queue")
                            .label(t!("chat.composer.queue").into_owned())
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .tooltip(t!("chat.composer.queue_tooltip").into_owned())
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                                this.submit_composer_with_mode(false, window, cx);
                            })),
                    )
                    .child(
                        Button::new("chat-composer-steer")
                            .label(t!("chat.composer.insert").into_owned())
                            .icon(IconName::ArrowUp)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .tooltip(t!("chat.composer.insert_lossless_tooltip").into_owned())
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                                this.submit_composer_with_mode(true, window, cx);
                            })),
                    )
                    .child(
                        IconButton::new("chat-composer-stop", IconName::Square)
                            .sm()
                            .variant(ButtonVariant::Danger)
                            .tooltip(t!("chat.composer.stop").into_owned())
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                                this.cancel_active_acp_turn(cx);
                            })),
                    )
                    .into_any_element()
            } else {
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("chat-composer-queue")
                            .label(t!("chat.composer.queue").into_owned())
                            .icon(IconName::ArrowUp)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .tooltip(t!("chat.composer.queue_enter_tooltip").into_owned())
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, window, cx| {
                                this.submit_composer_with_mode(false, window, cx);
                            })),
                    )
                    .child(
                        IconButton::new("chat-composer-stop", IconName::Square)
                            .sm()
                            .variant(ButtonVariant::Danger)
                            .tooltip(t!("chat.composer.stop").into_owned())
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                                this.cancel_active_acp_turn(cx);
                            })),
                    )
                    .into_any_element()
            }
        } else if self.acp_busy {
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
                .px(theme.spacing.sm)
                .pt(theme.spacing.xs)
                .flex()
                .when(has_model_selector || (self.acp_busy && has_draft), |row| {
                    row.flex_wrap()
                })
                .items_center()
                .justify_between()
                .gap(theme.spacing.sm)
                .child(left_tools)
                .child(submit_btn),
        );

        let queued_strip_el = self.render_queued_prompts_strip(&theme, cx);
        let mut container = div().flex().flex_col().gap(theme.spacing.xs);

        if let Some(strip) = queued_strip_el {
            container = container.child(strip);
        }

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
            let hint_text = if self.acp_busy {
                if can_steer_lossless {
                    t!("chat.composer.hint_busy").into_owned()
                } else {
                    t!("chat.composer.hint_busy_queue").into_owned()
                }
            } else {
                t!("chat.composer.hint_multiline").into_owned()
            };
            container = container.child(
                div()
                    .px(theme.spacing.xs)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(hint_text),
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

    /// Renders the pending steering / queued prompts strip above the composer when prompts were
    /// submitted mid-turn while an ACP turn is actively streaming.
    fn render_queued_prompts_strip(
        &self,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if self.chat_ui.queued_prompts.is_empty() {
            return None;
        }
        let count = self.chat_ui.queued_prompts.len();
        let header_label = if count == 1 {
            t!("chat.queue.header_one", count = count).into_owned()
        } else {
            t!("chat.queue.header_other", count = count).into_owned()
        };

        let mut strip = div()
            .id("chat-queued-prompts")
            .w_full()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Icon::new(IconName::Clock)
                            .size(IconSize::Sm)
                            .color(theme.colors.accent_text),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.secondary)
                            .child(SharedString::from(header_label)),
                    ),
            );

        let can_steer_lossless = self.chat_ui.active_steer_protocol.is_supported();
        for item in &self.chat_ui.queued_prompts {
            let item_id = item.id;
            let preview: String = item
                .display_prompt
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let badge = if item.steer_now {
                Badge::new(t!("chat.queue.inserting_badge").into_owned())
                    .variant(BadgeVariant::Accent)
            } else {
                Badge::new(t!("chat.queue.queued_badge").into_owned())
                    .variant(BadgeVariant::Neutral)
            };
            let promote_label = if can_steer_lossless {
                t!("chat.queue.insert_now").into_owned()
            } else {
                t!("chat.queue.interrupt_now").into_owned()
            };

            strip = strip.child(
                div()
                    .id(SharedString::from(format!("chat-queued-item-{item_id}")))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.xs)
                    .px(theme.spacing.xs)
                    .py(theme.spacing.xs * 0.5)
                    .rounded(theme.radii.sm)
                    .bg(theme.colors.bg.panel)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(badge)
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(preview)),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs * 0.5)
                            .when(!item.steer_now, |row| {
                                row.child(
                                    Button::new(SharedString::from(format!(
                                        "chat-queue-steer-{item_id}"
                                    )))
                                    .label(promote_label)
                                    .icon(IconName::ArrowUp)
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(
                                        move |this, _: &gpui::ClickEvent, _, cx| {
                                            this.promote_queued_prompt_and_steer(item_id, cx);
                                        },
                                    )),
                                )
                            })
                            .child(
                                IconButton::new(
                                    SharedString::from(format!("chat-queue-remove-{item_id}")),
                                    IconName::X,
                                )
                                .sm()
                                .tooltip(t!("chat.queue.remove").into_owned())
                                .on_click(cx.listener(
                                    move |this, _: &gpui::ClickEvent, _, cx| {
                                        this.remove_queued_prompt_item(item_id, cx);
                                    },
                                )),
                            ),
                    ),
            );
        }

        Some(strip.into_any_element())
    }

    /// Renders the native ACP Model / Provider / Reasoning Effort selector popover pill next to
    /// the Agent selector whenever the active agent advertises `configOptions` (or legacy `models`).
    fn render_composer_model_selector(
        &self,
        variant: ComposerVariant,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let model_opt = self
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.is_model_selector())
            .cloned()?;
        let provider_opt = self
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.is_model_provider_selector())
            .cloned();
        let effort_opt = self
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.is_thought_level_selector())
            .cloned();

        let variant_tag = match variant {
            ComposerVariant::Compact => "compact",
            ComposerVariant::Centered => "centered",
        };
        let current_model_label = model_opt.current_display_name().to_string();
        let pill_max_w = match variant {
            ComposerVariant::Compact => theme.spacing.xxl * 4.5,
            ComposerVariant::Centered => theme.spacing.xxl * 7.0,
        };
        let anchor = match variant {
            ComposerVariant::Compact => Anchor::BottomLeft,
            ComposerVariant::Centered => Anchor::TopLeft,
        };
        let wb_entity = cx.entity();
        let pop_theme = theme.clone();
        let is_busy = self.acp_busy;

        let trigger = GpuiButton::new(SharedString::from(format!(
            "chat-composer-model-trigger-{variant_tag}"
        )))
        .secondary()
        .small()
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.panel)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .text_size(theme.typography.label)
        .gap(theme.spacing.xs)
        .tooltip(t!("chat.model.selector_tooltip").into_owned())
        .icon(
            Icon::new(IconName::Cpu)
                .size(IconSize::Sm)
                .color(theme.colors.text.secondary)
                .into_gpui_icon(theme),
        )
        .child(
            div()
                .max_w(pill_max_w)
                .truncate()
                .text_size(theme.typography.label)
                .text_color(theme.colors.text.primary)
                .child(SharedString::from(current_model_label)),
        )
        .child(
            Icon::new(IconName::ChevronDown)
                .size(IconSize::Sm)
                .color(theme.colors.text.tertiary),
        );

        Some(
            Popover::new(SharedString::from(format!(
                "chat-composer-model-popover-{variant_tag}"
            )))
            .anchor(anchor)
            .trigger(trigger)
            .content(move |_popover_state, _window, cx| {
                let pop_entity = cx.entity();
                let mut menu = div()
                    .id(SharedString::from(format!(
                        "composer-model-menu-{variant_tag}"
                    )))
                    .w(pop_theme.spacing.xxl * 12.0)
                    .max_h(pop_theme.spacing.xxl * 15.0)
                    .overflow_y_scroll()
                    .p(pop_theme.spacing.xs)
                    .flex()
                    .flex_col()
                    .gap(pop_theme.spacing.xs);

                if let Some(ref prov) = provider_opt {
                    menu = menu
                        .child(render_config_pill_section(
                            SharedString::from(format!("composer-provider-sec-{variant_tag}")),
                            t!("chat.model.provider_section").into_owned(),
                            prov,
                            &pop_theme,
                            wb_entity.clone(),
                            pop_entity.clone(),
                        ))
                        .child(
                            div()
                                .w_full()
                                .h(px(HAIRLINE_PX))
                                .my(pop_theme.spacing.xs * 0.5)
                                .bg(pop_theme.colors.border.subtle),
                        );
                }

                // Model section header
                menu = menu.child(
                    div()
                        .px(pop_theme.spacing.sm)
                        .pt(pop_theme.spacing.xs * 0.5)
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(pop_theme.spacing.xs)
                        .child(
                            div()
                                .text_size(pop_theme.typography.caption)
                                .text_color(pop_theme.colors.text.tertiary)
                                .child(t!("chat.model.model_section").into_owned()),
                        )
                        .when(is_busy, |row| {
                            row.child(
                                div()
                                    .text_size(pop_theme.typography.caption)
                                    .text_color(pop_theme.colors.accent_text)
                                    .child(t!("chat.model.applies_next_turn").into_owned()),
                            )
                        }),
                );

                // Flat or grouped model choices
                let mut last_group: Option<String> = None;
                for (idx, choice) in model_opt.options.iter().enumerate() {
                    if let Some(ref group_label) = choice.group
                        && last_group.as_deref() != Some(group_label.as_str())
                    {
                        last_group = Some(group_label.clone());
                        menu = menu.child(
                            div()
                                .px(pop_theme.spacing.sm)
                                .pt(pop_theme.spacing.xs)
                                .text_size(pop_theme.typography.caption)
                                .text_color(pop_theme.colors.text.tertiary)
                                .child(SharedString::from(group_label.clone())),
                        );
                    }

                    let is_active = choice.value == model_opt.current_value;
                    let wb = wb_entity.clone();
                    let st = pop_entity.clone();
                    let cfg_id = model_opt.id.clone();
                    let cfg_val = choice.value.clone();
                    let hover_bg = pop_theme.colors.bg.hover;
                    let base_bg = if is_active {
                        pop_theme.colors.bg.selected
                    } else {
                        gpui::transparent_black()
                    };

                    menu = menu.child(
                        div()
                            .id(SharedString::from(format!(
                                "composer-model-opt-{variant_tag}-{idx}"
                            )))
                            .flex()
                            .items_start()
                            .gap(pop_theme.spacing.xs)
                            .px(pop_theme.spacing.sm)
                            .py(pop_theme.spacing.xs)
                            .rounded(pop_theme.radii.sm)
                            .cursor_pointer()
                            .bg(base_bg)
                            .hover(move |s| s.bg(hover_bg))
                            .on_mouse_down(
                                MouseButton::Left,
                                move |_: &MouseDownEvent, window, cx: &mut App| {
                                    st.update(cx, |p, cx| p.dismiss(window, cx));
                                    wb.update(cx, |this, cx| {
                                        this.select_acp_config_option(
                                            cfg_id.clone(),
                                            cfg_val.clone(),
                                            cx,
                                        );
                                    });
                                    cx.stop_propagation();
                                },
                            )
                            .child(div().pt(pop_theme.spacing.xs * 0.5).child(if is_active {
                                Icon::new(IconName::Check)
                                    .size(IconSize::Sm)
                                    .color(pop_theme.colors.accent_text)
                                    .into_any_element()
                            } else {
                                div().w(pop_theme.icons.sm).into_any_element()
                            }))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .truncate()
                                            .text_size(pop_theme.typography.label)
                                            .text_color(pop_theme.colors.text.primary)
                                            .child(SharedString::from(choice.name.clone())),
                                    )
                                    .when_some(choice.description.clone(), |col, desc| {
                                        col.child(
                                            div()
                                                .truncate()
                                                .text_size(pop_theme.typography.caption)
                                                .text_color(pop_theme.colors.text.tertiary)
                                                .child(SharedString::from(desc)),
                                        )
                                    }),
                            ),
                    );
                }

                if let Some(ref eff) = effort_opt {
                    menu = menu
                        .child(
                            div()
                                .w_full()
                                .h(px(HAIRLINE_PX))
                                .my(pop_theme.spacing.xs * 0.5)
                                .bg(pop_theme.colors.border.subtle),
                        )
                        .child(render_config_pill_section(
                            SharedString::from(format!("composer-effort-sec-{variant_tag}")),
                            t!("chat.model.effort_section").into_owned(),
                            eff,
                            &pop_theme,
                            wb_entity.clone(),
                            pop_entity.clone(),
                        ));
                }

                menu
            })
            .into_any_element(),
        )
    }

    /// Always-visible composer agent selector: renders a Popover pill when agents are available
    /// and a prominent `+ Add ACP Agent…` button when none are configured or discovered.
    fn render_composer_agent_selector(
        &self,
        variant: ComposerVariant,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let variant_tag = match variant {
            ComposerVariant::Compact => "compact",
            ComposerVariant::Centered => "centered",
        };

        if self.acp_agents.is_empty() {
            let entity = cx.entity();
            return Button::new(SharedString::from(format!(
                "chat-composer-add-agent-{variant_tag}"
            )))
            .label(t!("chat.agents.add_agent_button").into_owned())
            .icon(IconName::Plus)
            .variant(ButtonVariant::Secondary)
            .size(ButtonSize::Sm)
            .on_click(move |_, window, cx| {
                entity.update(cx, |this, cx| {
                    this.open_agent_manager_modal(window, cx);
                });
            })
            .into_any_element();
        }

        let current_name = self
            .acp_agents
            .get(self.selected_acp_idx)
            .map(|a| a.display_name.clone())
            .unwrap_or_else(|| t!("chat.header.agent_picker").into_owned());
        let agents_snapshot = self.acp_agents.clone();
        let selected_idx = self.selected_acp_idx;
        let wb_entity = cx.entity();
        let pop_theme = theme.clone();
        let anchor = match variant {
            ComposerVariant::Compact => Anchor::BottomLeft,
            ComposerVariant::Centered => Anchor::TopLeft,
        };

        let trigger = GpuiButton::new(SharedString::from(format!(
            "chat-composer-agent-trigger-{variant_tag}"
        )))
        .secondary()
        .small()
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.panel)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .text_size(theme.typography.label)
        .gap(theme.spacing.xs)
        .icon(
            Icon::new(IconName::Bot)
                .size(IconSize::Sm)
                .color(theme.colors.accent_text)
                .into_gpui_icon(theme),
        )
        .child(
            div()
                .max_w(px(AGENT_PILL_MAX_WIDTH_PX))
                .truncate()
                .text_size(theme.typography.label)
                .text_color(theme.colors.text.primary)
                .child(SharedString::from(current_name)),
        )
        .child(
            Icon::new(IconName::ChevronDown)
                .size(IconSize::Sm)
                .color(theme.colors.text.tertiary),
        );

        Popover::new(SharedString::from(format!(
            "chat-composer-agent-popover-{variant_tag}"
        )))
        .anchor(anchor)
        .trigger(trigger)
        .content(move |_popover_state, _window, cx| {
            let pop_entity = cx.entity();
            let mut menu = div()
                .w(px(AGENT_POPOVER_WIDTH_PX))
                .p(pop_theme.spacing.xs)
                .flex()
                .flex_col()
                .gap(pop_theme.spacing.xs);

            for (idx, agent) in agents_snapshot.iter().enumerate() {
                let is_active = idx == selected_idx;
                let wb = wb_entity.clone();
                let st = pop_entity.clone();
                let badge = if agent.is_custom {
                    Badge::new(t!("chat.agents.source_custom").into_owned())
                        .variant(BadgeVariant::Accent)
                } else {
                    Badge::new(t!("chat.agents.source_discovered").into_owned())
                        .variant(BadgeVariant::Neutral)
                };
                let hover_bg = pop_theme.colors.bg.hover;
                let selected_bg = pop_theme.colors.bg.selected;
                let base_bg = if is_active {
                    selected_bg
                } else {
                    gpui::transparent_black()
                };

                menu = menu.child(
                    div()
                        .id(SharedString::from(format!(
                            "composer-agent-opt-{variant_tag}-{idx}"
                        )))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(pop_theme.spacing.sm)
                        .px(pop_theme.spacing.sm)
                        .py(pop_theme.spacing.xs)
                        .rounded(pop_theme.radii.sm)
                        .cursor_pointer()
                        .bg(base_bg)
                        .hover(move |s| s.bg(hover_bg))
                        .on_mouse_down(
                            MouseButton::Left,
                            move |_: &MouseDownEvent, window, cx: &mut App| {
                                st.update(cx, |p, cx| p.dismiss(window, cx));
                                wb.update(cx, |this, cx| {
                                    this.select_and_persist_default_agent(idx, cx);
                                });
                                cx.stop_propagation();
                            },
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap(pop_theme.spacing.xs)
                                .child(if is_active {
                                    Icon::new(IconName::Check)
                                        .size(IconSize::Sm)
                                        .color(pop_theme.colors.accent_text)
                                        .into_any_element()
                                } else {
                                    div().w(pop_theme.icons.sm).into_any_element()
                                })
                                .child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(pop_theme.typography.label)
                                        .text_color(pop_theme.colors.text.primary)
                                        .child(SharedString::from(agent.display_name.clone())),
                                ),
                        )
                        .child(badge),
                );
            }

            // Divider
            menu = menu.child(
                div()
                    .w_full()
                    .h(px(HAIRLINE_PX))
                    .my(pop_theme.spacing.xs)
                    .bg(pop_theme.colors.border.subtle),
            );

            // Popover footer actions: Add custom Agent, Manage ACP Agents, Rescan
            let hover_bg = pop_theme.colors.bg.hover;
            let wb_add = wb_entity.clone();
            let st_add = pop_entity.clone();
            let wb_mgr = wb_entity.clone();
            let st_mgr = pop_entity.clone();
            let wb_scan = wb_entity.clone();
            let st_scan = pop_entity.clone();

            menu = menu
                .child(render_agent_popover_action(
                    SharedString::from(format!("composer-agent-add-custom-{variant_tag}")),
                    IconName::Plus,
                    t!("chat.agents.add_custom_menu_item").into_owned(),
                    hover_bg,
                    &pop_theme,
                    move |window, cx| {
                        st_add.update(cx, |p, cx| p.dismiss(window, cx));
                        wb_add.update(cx, |this, cx| {
                            this.open_agent_manager_for_new(window, cx);
                        });
                    },
                ))
                .child(render_agent_popover_action(
                    SharedString::from(format!("composer-agent-manage-{variant_tag}")),
                    IconName::Settings2,
                    t!("chat.agents.manage_menu_item").into_owned(),
                    hover_bg,
                    &pop_theme,
                    move |window, cx| {
                        st_mgr.update(cx, |p, cx| p.dismiss(window, cx));
                        wb_mgr.update(cx, |this, cx| {
                            this.open_agent_manager_modal(window, cx);
                        });
                    },
                ))
                .child(render_agent_popover_action(
                    SharedString::from(format!("composer-agent-rescan-{variant_tag}")),
                    IconName::RefreshCw,
                    t!("chat.agents.rescan_menu_item").into_owned(),
                    hover_bg,
                    &pop_theme,
                    move |window, cx| {
                        st_scan.update(cx, |p, cx| p.dismiss(window, cx));
                        wb_scan.update(cx, |this, cx| {
                            this.reload_acp_agents_from_registry();
                            this.status_banner = t!(
                                "chat.agents.rescanned_banner",
                                count = this.acp_agents.len()
                            )
                            .into_owned();
                            cx.notify();
                        });
                    },
                ));

            menu
        })
        .into_any_element()
    }
}

fn render_config_pill_section(
    section_id: SharedString,
    title: String,
    option: &AcpConfigOption,
    theme: &VivaTheme,
    wb_entity: gpui::Entity<VivaWorkbench>,
    pop_entity: gpui::Entity<gpui_component::popover::PopoverState>,
) -> impl IntoElement {
    let mut pills = div()
        .px(theme.spacing.sm)
        .pb(theme.spacing.xs * 0.5)
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.xs);

    for (idx, choice) in option.options.iter().enumerate() {
        let is_active = choice.value == option.current_value;
        let wb = wb_entity.clone();
        let st = pop_entity.clone();
        let cfg_id = option.id.clone();
        let cfg_val = choice.value.clone();
        let hover_bg = theme.colors.bg.hover;

        pills = pills.child(
            div()
                .id(SharedString::from(format!("{section_id}-{idx}")))
                .px(theme.spacing.sm)
                .py(theme.spacing.xs * 0.5)
                .rounded(theme.radii.sm)
                .border_1()
                .border_color(if is_active {
                    theme.colors.border.focus
                } else {
                    theme.colors.border.subtle
                })
                .bg(if is_active {
                    theme.colors.bg.selected
                } else {
                    theme.colors.bg.panel
                })
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_mouse_down(
                    MouseButton::Left,
                    move |_: &MouseDownEvent, window, cx: &mut App| {
                        st.update(cx, |p, cx| p.dismiss(window, cx));
                        wb.update(cx, |this, cx| {
                            this.select_acp_config_option(cfg_id.clone(), cfg_val.clone(), cx);
                        });
                        cx.stop_propagation();
                    },
                )
                .text_size(theme.typography.caption)
                .text_color(if is_active {
                    theme.colors.accent_text
                } else {
                    theme.colors.text.secondary
                })
                .child(SharedString::from(choice.name.clone())),
        );
    }

    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(
            div()
                .px(theme.spacing.sm)
                .pt(theme.spacing.xs * 0.5)
                .text_size(theme.typography.caption)
                .text_color(theme.colors.text.tertiary)
                .child(SharedString::from(title)),
        )
        .child(pills)
}

fn render_agent_popover_action(
    id: SharedString,
    icon: IconName,
    label: String,
    hover_bg: gpui::Hsla,
    theme: &VivaTheme,
    on_activate: impl Fn(&mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap(theme.spacing.xs)
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .rounded(theme.radii.sm)
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .on_mouse_down(
            MouseButton::Left,
            move |_: &MouseDownEvent, window, cx: &mut App| {
                on_activate(window, cx);
                cx.stop_propagation();
            },
        )
        .child(
            Icon::new(icon)
                .size(IconSize::Sm)
                .color(theme.colors.text.secondary),
        )
        .child(
            div()
                .text_size(theme.typography.label)
                .text_color(theme.colors.text.primary)
                .child(SharedString::from(label)),
        )
}

fn render_context_chip(
    chip_id: String,
    label: String,
    icon: IconName,
    variant: BadgeVariant,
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
    .variant(variant)
    .on_remove(move |_window, cx| {
        let dismiss_id = dismiss_id.clone();
        entity.update(cx, |this, cx| {
            this.chat_ui
                .dismiss_chip(&dismiss_id, this.selected_clip_id.as_deref());
            cx.notify();
        });
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doc_mention_suggestions_filter_and_attach_document_chips() {
        let root = std::env::temp_dir().join(format!("viva-composer-doc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("AGENTS.md"), "# Agents\n").unwrap();
        std::fs::write(root.join("docs/editing.md"), "# Editing\n").unwrap();

        let all = build_doc_mention_suggestions(&root, "", 8);
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].insert_text, "@doc:AGENTS.md");
        assert_eq!(
            all[0].chip.as_ref().unwrap().kind,
            ContextChipKind::Document
        );

        let filtered = build_doc_mention_suggestions(&root, "edit", 8);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].insert_text, "@doc:docs/editing.md");
        assert_eq!(filtered[0].icon, IconName::FileText);

        let _ = std::fs::remove_dir_all(&root);
    }
}
