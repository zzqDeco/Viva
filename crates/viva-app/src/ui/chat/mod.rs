//! Right chat column (PRIMARY surface), ChangeCard revision binding, and centered empty composer.

pub mod agent_manager;
pub mod changes;
pub mod composer;
pub mod mentions;
pub mod sessions;
pub mod state;
pub mod thread;

pub use agent_manager::{
    format_env_lines, join_command_args, parse_env_lines, slugify_agent_id, split_command_args,
};
pub use changes::{
    ChangeCardEntry, ChangeKind, TimelineChangeHighlight, TimelineChangeRegion,
    TimelineChangeSummary, diff_timelines,
};
pub use mentions::{
    ActiveTrigger, ComposerTriggerKind, ContextChipItem, ContextChipKind, apply_trigger_completion,
    compose_prompt_with_context, parse_composer_trigger,
};
pub use sessions::{
    HISTORY_PREAMBLE_MAX_CHARS, PersistedChangeCard, PersistedChangeHighlight, PersistedChangeKind,
    PersistedChangeRegion, PersistedChangeSummary, SAVED_SESSION_VERSION, SavedChatSession,
    build_history_preamble, delete_project_session, derive_session_title_from_prompt,
    format_relative_time, load_project_sessions, new_local_session_id, now_epoch_sec,
    sanitize_session_id, save_project_session, session_file_path, sessions_dir,
};
pub use state::{
    AgentProbeStatus, ChatUiState, ComposerPopupState, ComposerVariant, PendingTurnSnapshot,
    ThinkingStage,
};

use anyhow::anyhow;
use gpui::{
    ClickEvent, Context, Focusable, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _,
};
use rust_i18n::t;
use viva_acp::{AcpStreamEvent, load_media_map};

use crate::chat_composer::{AcpTurnChannels, resolve_viva_cli_binary};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::{VivaWorkbench, restore_media_map_snapshot};

impl VivaWorkbench {
    /// Returns the timeline change highlight for the latest non-restored agent ChangeCard.
    pub(crate) fn latest_change_highlight(&self) -> Option<&TimelineChangeHighlight> {
        self.chat_ui.latest_change_highlight()
    }

    /// Replaces the composer draft with an example prompt and focuses it (used by Welcome cards).
    pub(crate) fn set_composer_prompt_and_focus(
        &mut self,
        prompt: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ensure_composer_state(ComposerVariant::Compact, window, cx);
        if let Some(ref state) = self.chat_ui.composer_state {
            let next = prompt.to_string();
            let cursor = next.len();
            state.update(cx, |s, cx| {
                s.set_value(next, window, cx);
                s.set_selected_range(cursor..cursor, cx);
            });
            let fh = state.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        cx.notify();
    }

    /// Inserts `text` into the chat composer and focuses it (used by `palette` "Send to Agent").
    pub(crate) fn insert_text_into_chat_and_focus(
        &mut self,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ensure_composer_state(ComposerVariant::Compact, window, cx);
        if let Some(ref state) = self.chat_ui.composer_state {
            let current = state.read(cx).value().to_string();
            let next = if current.trim().is_empty() {
                text.to_string()
            } else {
                format!("{current} {text}")
            };
            let cursor = next.len();
            state.update(cx, |s, cx| {
                s.set_value(next, window, cx);
                s.set_selected_range(cursor..cursor, cx);
            });
            let fh = state.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        cx.notify();
    }

    /// Dispatches a prompt directly to the active ACP assistant (or queues an error notice if busy/unavailable).
    pub(crate) fn send_prompt_to_chat(&mut self, prompt: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        if self.acp_busy {
            return;
        }
        let trimmed = prompt.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        if self.acp_agents.is_empty() {
            self.chat.push_user("local", &trimmed);
            self.chat
                .push_system(t!("chat.status.no_agent_notice").into_owned());
            self.status_banner = t!("chat.header.no_agent_detected").into_owned();
            self.persist_active_chat_session();
            cx.notify();
            return;
        }
        self.dispatch_tracked_acp_prompt(trimmed.clone(), trimmed, cx);
    }

    /// Dispatches an ACP turn while recording the pre-turn timeline & revision snapshot so
    /// completion produces a revision-bound `ChangeCard` and timeline highlight regions.
    pub(crate) fn dispatch_tracked_acp_prompt(
        &mut self,
        prompt: String,
        display_prompt: String,
        cx: &mut Context<Self>,
    ) {
        self.ensure_chat_registry_and_sessions_loaded();
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        let project_root = self.workspace.root.clone();
        let viva_cli = self
            .resolved_viva_cli
            .clone()
            .filter(|p| p.is_file())
            .or_else(resolve_viva_cli_binary);
        self.resolved_viva_cli = viva_cli.clone();

        let pre_revision_id = self.workspace.list_revisions().ok().and_then(|revs| {
            if revs.is_empty() {
                None
            } else {
                let idx = self
                    .revision_cursor
                    .unwrap_or(revs.len() - 1)
                    .min(revs.len() - 1);
                Some(revs[idx].revision_id.clone())
            }
        });
        let before_doc = self.doc.clone();

        let local_session_id = self.chat_ui.active_session_id.clone();
        let (resume_remote_session_id, history_preamble) = if self.chat_ui.needs_remote_resume {
            (
                self.active_acp_session_id.clone(),
                build_history_preamble(&self.chat.messages, HISTORY_PREAMBLE_MAX_CHARS),
            )
        } else {
            (None, None)
        };

        let dispatched = match self.acp_bridge.send_prompt_for_session(
            agent.clone(),
            project_root,
            viva_cli,
            prompt,
            self.acp_permission_mode,
            local_session_id,
            resume_remote_session_id,
            history_preamble,
        ) {
            Ok(channels) => channels,
            Err(err) => {
                self.chat.push_system(
                    t!("chat.status.dispatch_failed", error = err.to_string()).into_owned(),
                );
                self.status_banner =
                    t!("chat.status.dispatch_failed", error = err.to_string()).into_owned();
                cx.notify();
                return;
            }
        };

        let AcpTurnChannels {
            mut event_rx,
            cancel_handle_rx,
            result_rx,
        } = dispatched;

        self.acp_busy = true;
        self.active_cancel_handle = None;
        self.chat_ui.needs_remote_resume = false;
        self.chat_ui.confirming_clear_chat = false;
        self.chat_ui.thinking_stage = ThinkingStage::Connecting;
        if !self.chat_ui.active_session_title_is_custom
            && self.chat_ui.active_session_title.trim().is_empty()
        {
            let derived = derive_session_title_from_prompt(&display_prompt);
            if !derived.is_empty() {
                self.chat_ui.active_session_title = derived;
            }
        }
        self.chat.push_user(&agent.id, &display_prompt);
        self.chat.begin_assistant_stream(&agent.display_name);
        let anchor_msg_id = self.chat.active_stream_msg_id.unwrap_or(0);
        self.chat_ui.pending_turn = Some(PendingTurnSnapshot {
            anchor_msg_id,
            pre_revision_id,
            before_doc,
            prompt_summary: display_prompt,
        });
        self.persist_active_chat_session();
        self.status_banner = t!(
            "chat.status.turn_streaming",
            name = agent.display_name.as_str()
        )
        .into_owned();
        cx.notify();

        // Capture live cancellation handle as soon as session starts
        cx.spawn(async move |this, cx| {
            if let Ok(handle) = cancel_handle_rx.await {
                let sid = handle.session_id().to_string();
                let _ = this.update(cx, |view, cx| {
                    if view.acp_busy {
                        view.active_cancel_handle = Some(handle);
                        view.active_acp_session_id = Some(sid);
                        cx.notify();
                    }
                });
            }
        })
        .detach();

        // Stream live events & update thinking stage
        cx.spawn(async move |this, cx| {
            while let Some(ev) = event_rx.recv().await {
                let keep_going = this
                    .update(cx, |view, cx| {
                        match &ev {
                            AcpStreamEvent::AgentConnected { .. } => {
                                view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                            }
                            AcpStreamEvent::SessionStarted { session_id } => {
                                view.active_acp_session_id = Some(session_id.clone());
                                view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                            }
                            AcpStreamEvent::TextDelta(_) => {
                                view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                            }
                            AcpStreamEvent::ToolActivity(act) => {
                                view.chat_ui.thinking_stage =
                                    ThinkingStage::RunningTool(act.clone());
                                view.status_banner =
                                    t!("chat.thread.tool_stage", name = act.as_str()).into_owned();
                            }
                        }
                        view.chat.apply_stream_event(ev);
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        // Turn completion: reload timeline, diff against pre-turn doc, attach ChangeCard
        cx.spawn(async move |this, cx| {
            let outcome = match result_rx.await {
                Ok(res) => res,
                Err(_) => Err(anyhow!("{}", t!("chat.status.session_channel_closed"))),
            };

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                view.active_cancel_handle = None;
                view.chat_ui.thinking_stage = ThinkingStage::ApplyingChanges;
                let pending = view.chat_ui.pending_turn.take();

                match outcome {
                    Ok(rep) => {
                        view.active_acp_session_id = Some(rep.session_id.clone());
                        if let Ok(manifest) = view.workspace.load_manifest() {
                            view.sequences = manifest.sequences;
                        }
                        if let Ok(reloaded) = view.workspace.load_active_timeline() {
                            view.doc = reloaded;
                            view.playhead_sec = view.playhead_sec.clamp(0.0, view.doc.duration);
                            view.refresh_preview();
                        }
                        let revs = view.workspace.list_revisions().unwrap_or_default();
                        view.revision_cursor = revs.len().checked_sub(1);
                        let post_revision_id = revs.last().map(|r| r.revision_id.clone());

                        view.last_param_edit = None;
                        view.media_map = load_media_map(&view.workspace.root);
                        view.sync_current_revision_media_map_snapshot();
                        view.refresh_missing_waveforms(cx);
                        view.chat.finish_assistant_turn(&rep);

                        if let Some(snap) = pending {
                            let summary = diff_timelines(&snap.before_doc, &view.doc);
                            if summary.has_changes() {
                                let card_id = view.chat_ui.alloc_card_id();
                                let highlight = summary.to_highlight(post_revision_id.clone());
                                view.chat_ui.change_cards.push(ChangeCardEntry {
                                    id: card_id,
                                    anchor_msg_id: snap.anchor_msg_id,
                                    pre_revision_id: snap.pre_revision_id,
                                    post_revision_id,
                                    title: snap.prompt_summary,
                                    summary,
                                    highlight,
                                    restored: false,
                                });
                                view.chat_ui.active_highlight_card_id = Some(card_id);
                            }
                        }

                        view.status_banner = if rep.cancelled {
                            t!("chat.status.turn_stopped").into_owned()
                        } else {
                            t!("chat.status.turn_completed").into_owned()
                        };
                    }
                    Err(e) => {
                        view.chat.fail_assistant_stream(&e.to_string());
                        view.status_banner =
                            t!("chat.thread.error_prefix", error = e.to_string()).into_owned();
                    }
                }
                view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                view.persist_active_chat_session();
                cx.notify();
            });
        })
        .detach();
    }

    /// Focuses a non-restored ChangeCard: activates its timeline change highlight, expands the
    /// bottom timeline if collapsed, selects its first changed clip if present, and seeks the
    /// playhead to its first changed region.
    pub(crate) fn focus_change_card(&mut self, card_id: usize, cx: &mut Context<Self>) {
        let Some(card) = self
            .chat_ui
            .change_cards
            .iter()
            .find(|c| c.id == card_id && !c.restored)
        else {
            return;
        };

        let first_region = card.highlight.regions.first().cloned();
        let first_existing_clip_id = card.highlight.regions.iter().find_map(|r| {
            let cid = r.clip_id.as_ref()?;
            let exists = self
                .doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .any(|c| c.id == *cid);
            exists.then(|| cid.clone())
        });

        self.chat_ui.active_highlight_card_id = Some(card_id);
        self.timeline_ui.show_change_highlights = true;
        if !self.shell.layout.bottom_expanded {
            self.shell.layout.bottom_expanded = true;
        }
        if !self.timeline_ui.expanded {
            self.timeline_ui.expanded = true;
        }
        if let Some(clip_id) = first_existing_clip_id {
            self.selected_clip_id = Some(clip_id);
        }
        if let Some(region) = first_region {
            self.stop_playback();
            self.playhead_sec = region.start_sec.clamp(0.0, self.doc.duration);
            self.refresh_preview();
        }
        cx.notify();
    }

    /// Restores the timeline and MediaMap snapshot to the revision recorded immediately before
    /// the given `ChangeCard`.
    pub(crate) fn restore_to_before_change_card(&mut self, card_id: usize, cx: &mut Context<Self>) {
        let Some(pos) = self
            .chat_ui
            .change_cards
            .iter()
            .position(|c| c.id == card_id)
        else {
            return;
        };
        let Some(pre_rev_id) = self.chat_ui.change_cards[pos].pre_revision_id.clone() else {
            self.status_banner = t!("chat.change.no_pre_revision").into_owned();
            cx.notify();
            return;
        };

        self.stop_playback();
        match self.workspace.restore_revision(&pre_rev_id) {
            Ok(restored_doc) => {
                let _ = restore_media_map_snapshot(&self.workspace.root, &pre_rev_id);
                self.media_map = load_media_map(&self.workspace.root);
                self.doc = restored_doc;
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.revision_cursor = self
                    .workspace
                    .list_revisions()
                    .ok()
                    .and_then(|revs| revs.iter().position(|r| r.revision_id == pre_rev_id));
                self.last_param_edit = None;
                self.chat_ui.mark_restored_from(card_id);
                self.persist_active_chat_session();
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
                self.status_banner =
                    t!("chat.change.restored_banner", id = pre_rev_id.as_str()).into_owned();
            }
            Err(err) => {
                self.status_banner =
                    t!("chat.change.restore_failed", error = err.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    /// Primary right chat column mounted by `AppShell`.
    pub(crate) fn render_chat_column(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        self.ensure_chat_registry_and_sessions_loaded();
        let theme = cx.viva_theme().clone();
        let has_conversation = self.chat.messages.iter().any(|m| {
            matches!(
                m.role,
                crate::chat_composer::ChatMessageRole::User
                    | crate::chat_composer::ChatMessageRole::Assistant
            )
        }) || self.acp_busy;

        let header_el = self.render_chat_header(has_conversation, window, cx);
        let sessions_panel_el = self
            .chat_ui
            .show_session_list
            .then(|| self.render_sessions_list_panel(window, cx));
        let composer = self.render_composer_widget(ComposerVariant::Compact, window, cx);
        let thread_el = self.render_chat_thread(window, cx);
        let standalone_modal = if !self.chat_ui.mounted_agent_modal_at_root {
            self.render_agent_manager_modal(window, cx)
        } else {
            None
        };

        let mut column = div()
            .id("chat-column")
            .flex_1()
            .w_full()
            .h_full()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.panel)
            .child(header_el);

        if let Some(panel) = sessions_panel_el {
            column = column.child(panel);
        }

        if self.chat_ui.confirming_clear_chat {
            column = column.child(self.render_clear_chat_confirm_bar(&theme, cx));
        }

        if self.resolved_viva_cli.is_none() {
            column = column.child(render_cli_missing_notice(&theme));
        }

        if has_conversation {
            column = column.child(
                div()
                    .border_b_1()
                    .border_color(theme.colors.border.subtle)
                    .child(self.render_quick_actions_row(&theme, cx)),
            );
        }

        column
            .child(thread_el)
            .child(
                div()
                    .p(theme.spacing.sm)
                    .border_t_1()
                    .border_color(theme.colors.border.subtle)
                    .bg(theme.colors.bg.panel)
                    .child(composer),
            )
            .children(standalone_modal)
    }

    /// Centered composer + quick-actions variant mounted by `AppShell` inside its empty-project
    /// hero container (so `shell::empty_state` owns the single title/subtitle & canvas padding).
    pub(crate) fn render_empty_composer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        self.ensure_chat_registry_and_sessions_loaded();
        let theme = cx.viva_theme().clone();
        let composer = self.render_composer_widget(ComposerVariant::Centered, window, cx);
        let standalone_modal = if !self.chat_ui.mounted_agent_modal_at_root {
            self.render_agent_manager_modal(window, cx)
        } else {
            None
        };

        div()
            .id("chat-empty-composer")
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme.spacing.sm)
            .child(composer)
            .child(self.render_quick_actions_row(&theme, cx))
            .children(standalone_modal)
    }

    fn render_chat_header(
        &mut self,
        has_conversation: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let active_id = self.chat_ui.active_session_id.clone();
        let display_title = self.active_session_display_title();
        let saved_count = self.chat_ui.saved_sessions.len();
        let is_renaming_header = !self.chat_ui.show_session_list
            && self.chat_ui.renaming_session_id.as_deref() == Some(active_id.as_str());

        let left_el = if is_renaming_header {
            self.render_inline_rename_box(window, cx).into_any_element()
        } else {
            let rename_id = active_id;
            let rename_title = display_title.clone();
            let sessions_open = self.chat_ui.show_session_list;

            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .id("chat-header-session-switcher")
                        .min_w_0()
                        .max_w_full()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.xs)
                        .px(theme.spacing.sm)
                        .py(theme.spacing.xs)
                        .rounded(theme.radii.md)
                        .cursor_pointer()
                        .bg(if sessions_open {
                            theme.colors.bg.selected
                        } else {
                            theme.colors.bg.panel
                        })
                        .border_1()
                        .border_color(if sessions_open {
                            theme.colors.border.focus
                        } else {
                            theme.colors.border.subtle
                        })
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.chat_ui.show_session_list = !this.chat_ui.show_session_list;
                            this.chat_ui.renaming_session_id = None;
                            cx.notify();
                        }))
                        .child(
                            Icon::new(IconName::MessageSquare)
                                .size(IconSize::Sm)
                                .color(theme.colors.accent_text),
                        )
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.label)
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(display_title)),
                        )
                        .when(saved_count > 0, |row| {
                            row.child(
                                Badge::new(SharedString::from(saved_count.to_string()))
                                    .variant(BadgeVariant::Neutral),
                            )
                        })
                        .child(
                            Icon::new(IconName::ChevronDown)
                                .size(IconSize::Sm)
                                .color(theme.colors.text.tertiary),
                        ),
                )
                .child(
                    IconButton::new("chat-header-rename", IconName::Pencil)
                        .sm()
                        .tooltip(t!("chat.sessions.rename_tooltip").into_owned())
                        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                            this.begin_inline_rename_session(
                                rename_id.clone(),
                                rename_title.clone(),
                                window,
                                cx,
                            );
                        })),
                )
                .into_any_element()
        };

        div()
            .id("chat-header")
            .w_full()
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.panel)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(left_el)
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        IconButton::new("chat-header-new", IconName::Plus)
                            .sm()
                            .tooltip(t!("chat.sessions.new_session").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.chat_ui.confirming_clear_chat = false;
                                this.start_new_chat_session(Some(window), cx);
                            })),
                    )
                    .child(
                        IconButton::new("chat-header-manage-agents", IconName::Settings2)
                            .sm()
                            .selected(self.chat_ui.agent_manager_open)
                            .tooltip(t!("chat.agents.manage_title").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.open_agent_manager_modal(window, cx);
                            })),
                    )
                    .when(has_conversation, |row| {
                        row.child(
                            IconButton::new("chat-header-clear", IconName::Trash)
                                .sm()
                                .selected(self.chat_ui.confirming_clear_chat)
                                .tooltip(t!("chat.header.clear_chat").into_owned())
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.chat_ui.confirming_clear_chat =
                                        !this.chat_ui.confirming_clear_chat;
                                    cx.notify();
                                })),
                        )
                    }),
            )
    }

    fn render_clear_chat_confirm_bar(
        &self,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id("chat-clear-confirm-bar")
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .border_b_1()
            .border_color(theme.colors.danger)
            .bg(theme.colors.danger_muted)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .min_w_0()
                    .child(
                        Icon::new(IconName::TriangleAlert)
                            .size(IconSize::Sm)
                            .color(theme.colors.danger),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .text_color(theme.colors.text.primary)
                            .child(t!("chat.clear.confirm_prompt").into_owned()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("chat-clear-cancel")
                            .label(t!("common.action.cancel").into_owned())
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                                this.chat_ui.confirming_clear_chat = false;
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("chat-clear-confirm")
                            .label(t!("chat.clear.confirm_action").into_owned())
                            .icon(IconName::Trash)
                            .variant(ButtonVariant::Danger)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &gpui::ClickEvent, _, cx| {
                                let active_id = this.chat_ui.active_session_id.clone();
                                this.delete_saved_chat_session(&active_id, cx);
                                this.status_banner = t!("chat.status.chat_cleared").into_owned();
                                cx.notify();
                            })),
                    ),
            )
    }

    fn render_quick_actions_row(
        &self,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let actions = [
            (
                "chat-quick-review",
                IconName::Check,
                t!("chat.composer.quick_review_label").into_owned(),
                t!("chat.composer.quick_review_prompt").into_owned(),
            ),
            (
                "chat-quick-pauses",
                IconName::Scissors,
                t!("chat.composer.quick_pauses_label").into_owned(),
                t!("chat.composer.quick_pauses_prompt").into_owned(),
            ),
            (
                "chat-quick-captions",
                IconName::FileText,
                t!("chat.composer.quick_captions_label").into_owned(),
                t!("chat.composer.quick_captions_prompt").into_owned(),
            ),
            (
                "chat-quick-grain",
                IconName::Sparkles,
                t!("chat.composer.quick_grain_label").into_owned(),
                t!("chat.composer.quick_grain_prompt").into_owned(),
            ),
        ];

        let mut row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.xs)
            .px(theme.spacing.md)
            .py(theme.spacing.sm);

        for (id, icon, label, prompt) in actions {
            row = row.child(
                Button::new(id)
                    .label(label)
                    .icon(icon)
                    .variant(ButtonVariant::Secondary)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(move |this, _: &gpui::ClickEvent, _, cx| {
                        this.send_prompt_to_chat(&prompt, cx);
                    })),
            );
        }

        row
    }
}

fn render_cli_missing_notice(theme: &VivaTheme) -> impl IntoElement {
    div()
        .flex()
        .items_start()
        .gap(theme.spacing.sm)
        .mx(theme.spacing.md)
        .mt(theme.spacing.sm)
        .p(theme.spacing.sm)
        .rounded(theme.radii.md)
        .bg(theme.colors.warning_muted)
        .border_1()
        .border_color(theme.colors.warning)
        .child(
            Icon::new(IconName::TriangleAlert)
                .size(IconSize::Sm)
                .color(theme.colors.warning),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.primary)
                        .child(t!("chat.header.cli_missing_title").into_owned()),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(t!("chat.header.cli_missing_body").into_owned()),
                ),
        )
}
