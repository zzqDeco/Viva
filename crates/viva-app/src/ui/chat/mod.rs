//! Right chat column (PRIMARY surface), ChangeCard revision binding, and centered empty composer.

pub mod agent_manager;
pub mod changes;
pub mod composer;
pub mod markdown;
pub mod mentions;
pub mod quick_chat;
pub mod sessions;
pub mod state;
pub mod thread;

pub use crate::chat_composer::QuickChatMessage;
pub use agent_manager::{
    format_env_lines, join_command_args, parse_env_lines, slugify_agent_id, split_command_args,
};
pub use changes::{
    ChangeCardEntry, ChangeKind, TimelineChangeHighlight, TimelineChangeRegion,
    TimelineChangeSummary, diff_timelines,
};
pub use markdown::{
    MdBlock, MdBulletItem, MdInline, MdTableAlign, parse_assistant_markdown, parse_inline_spans,
};
pub use mentions::{
    ActiveTrigger, ComposerTriggerKind, ContextChipItem, ContextChipKind, apply_trigger_completion,
    compose_prompt_with_context, format_doc_mention_token, format_frame_region_reference,
    parse_composer_trigger, scan_project_markdown_docs,
};
pub use quick_chat::{compose_quick_chat_prompt, format_mm_ss_ff, quick_frame_capture_path};
pub use sessions::{
    HISTORY_PREAMBLE_MAX_CHARS, PersistedChangeCard, PersistedChangeHighlight, PersistedChangeKind,
    PersistedChangeRegion, PersistedChangeSummary, SAVED_SESSION_VERSION, SavedChatSession,
    build_history_preamble, delete_project_session, derive_session_title_from_prompt,
    format_relative_time, load_project_sessions, new_local_session_id, now_epoch_sec,
    sanitize_session_id, save_project_session, session_file_path, sessions_dir,
};
pub use state::{
    AgentProbeStatus, ChatUiState, ComposerPopupState, ComposerVariant,
    DEFAULT_VISIBLE_CHAT_MESSAGES, MAX_OPEN_SESSION_TABS, PendingTurnSnapshot, ThinkingStage,
    TurnTickCache, TurnTickCacheKey, compute_visible_window_start,
    compute_visible_window_start_turn_aware,
};
pub use thread::{TurnTickItem, extract_turn_ticks};

use anyhow::anyhow;
use gpui::{
    ClickEvent, Context, Focusable, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::tooltip::Tooltip;
use rust_i18n::t;
use std::path::PathBuf;
use viva_acp::{AcpStreamEvent, load_media_map};

use crate::chat_composer::{AcpTurnChannels, resolve_viva_cli_binary};
use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::shell::RightDockTab;
use crate::ui::theme::{ActiveVivaTheme, SUBHEADER_HEIGHT_PX, VivaTheme};
use crate::workbench::{VivaWorkbench, restore_media_map_snapshot};

/// Maximum title width inside an individual browser-style session tab.
const SESSION_TAB_MAX_WIDTH_PX: f32 = 124.0;
/// Minimum width reserved for inline tab title renaming in the tab strip.
const SESSION_TAB_RENAME_MIN_WIDTH_PX: f32 = 144.0;
/// Maximum number of queued ACP stream events drained into a single UI repaint.
pub(crate) const STREAM_EVENT_COALESCE_BATCH_MAX: usize = 64;

/// Drains up to `max_batch` immediately queued ACP stream events into `batch` (seeded with
/// `first_ev` from `recv().await`) so token bursts coalesce into one GPUI repaint.
pub(crate) fn drain_stream_event_burst(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<AcpStreamEvent>,
    first_ev: AcpStreamEvent,
    batch: &mut Vec<AcpStreamEvent>,
    max_batch: usize,
) {
    batch.clear();
    batch.push(first_ev);
    let cap = max_batch.max(1);
    while batch.len() < cap {
        match rx.try_recv() {
            Ok(ev) => batch.push(ev),
            Err(_) => break,
        }
    }
}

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

        // Stream live events & update thinking stage (coalescing queued bursts into 1 UI repaint)
        cx.spawn(async move |this, cx| {
            let mut batch = Vec::with_capacity(STREAM_EVENT_COALESCE_BATCH_MAX);
            while let Some(first_ev) = event_rx.recv().await {
                drain_stream_event_burst(
                    &mut event_rx,
                    first_ev,
                    &mut batch,
                    STREAM_EVENT_COALESCE_BATCH_MAX,
                );
                let keep_going = this
                    .update(cx, |view, cx| {
                        for ev in batch.drain(..) {
                            match &ev {
                                AcpStreamEvent::AgentConnected { .. } => {
                                    view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                }
                                AcpStreamEvent::SessionStarted { session_id } => {
                                    view.active_acp_session_id = Some(session_id.clone());
                                    view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                }
                                AcpStreamEvent::TextDelta(_) | AcpStreamEvent::ThoughtDelta(_) => {
                                    view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                }
                                AcpStreamEvent::ToolActivity(act) => {
                                    view.chat_ui.thinking_stage =
                                        ThinkingStage::RunningTool(act.clone());
                                    view.status_banner =
                                        t!("chat.thread.tool_stage", name = act.as_str())
                                            .into_owned();
                                }
                                AcpStreamEvent::ToolCallUpdated { title, .. } => {
                                    if !title.trim().is_empty() {
                                        view.chat_ui.thinking_stage =
                                            ThinkingStage::RunningTool(title.clone());
                                        view.status_banner =
                                            t!("chat.thread.tool_stage", name = title.as_str())
                                                .into_owned();
                                    }
                                }
                            }
                            view.chat.apply_stream_event(ev);
                        }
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
                                    anchor_msg_id: view
                                        .chat
                                        .last_turn_assistant_msg_id()
                                        .unwrap_or(snap.anchor_msg_id),
                                    pre_revision_id: snap.pre_revision_id,
                                    post_revision_id,
                                    title: snap.prompt_summary,
                                    summary,
                                    highlight,
                                    restored: false,
                                });
                                view.chat_ui.active_highlight_card_id = Some(card_id);
                                view.chat_ui.invalidate_turn_tick_cache();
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

    /// Attaches a Point-to-Fix annotated canvas frame region as a `FrameRegion` context chip,
    /// ensures the right dock Assistant tab is open, and notifies.
    #[allow(dead_code)]
    pub(crate) fn attach_point_to_fix_chip(
        &mut self,
        image_path: PathBuf,
        time_sec: f64,
        rect_norm: [f32; 4],
        hit_clip_id: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let tc = format_mm_ss_ff(time_sec, self.doc.fps);
        let pct = |v: f32| (v.clamp(0.0, 1.0) * 100.0).round() as i32;
        let label = t!(
            "chat.chips.frame_region",
            tc = tc.as_str(),
            x = pct(rect_norm[0]),
            y = pct(rect_norm[1]),
            w = pct(rect_norm[2]),
            h = pct(rect_norm[3])
        )
        .into_owned();
        let reference =
            format_frame_region_reference(&image_path, time_sec, rect_norm, hit_clip_id.as_deref());
        let chip_id = format!(
            "frame_region:{:.2}:{:.3}:{:.3}:{:.3}:{:.3}",
            time_sec.max(0.0),
            rect_norm[0],
            rect_norm[1],
            rect_norm[2],
            rect_norm[3]
        );
        self.chat_ui.attach_chip(ContextChipItem {
            id: chip_id,
            kind: ContextChipKind::FrameRegion,
            label,
            reference,
            auto_attached: false,
        });
        self.shell.layout.right_dock_open = true;
        self.shell.layout.right_dock_tab = RightDockTab::Assistant;
        cx.notify();
    }

    /// Attaches a Point-to-Fix `FrameRegion` chip, ensures Quick Chat is closed, and dispatches
    /// `instruction` immediately through the standard main ACP turn submission path.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn dispatch_point_to_fix_prompt(
        &mut self,
        image_path: PathBuf,
        time_sec: f64,
        rect_norm: [f32; 4],
        hit_clip_id: Option<String>,
        instruction: String,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.attach_point_to_fix_chip(image_path, time_sec, rect_norm, hit_clip_id, cx);
        self.chat_ui.quick_chat_open = false;
        self.submit_chat_prompt_text(instruction, cx);
    }

    /// Attaches a `clip:<clip_id>` context chip, ensures the right dock Assistant tab is visible,
    /// and focuses the main chat composer (used by timeline right-click "Ask AI about clip").
    #[allow(dead_code)]
    pub(crate) fn focus_chat_with_clip_prompt(
        &mut self,
        clip_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let label = self
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| c.label.clone())
            .filter(|l| !l.trim().is_empty())
            .unwrap_or_else(|| clip_id.to_string());
        if self.chat_ui.dismissed_auto_clip_id.as_deref() == Some(clip_id) {
            self.chat_ui.dismissed_auto_clip_id = None;
        }
        self.chat_ui.attach_chip(ContextChipItem {
            id: format!("clip:{clip_id}"),
            kind: ContextChipKind::Clip,
            label,
            reference: format!("@clip:{clip_id}"),
            auto_attached: false,
        });
        self.shell.layout.right_dock_open = true;
        self.shell.layout.right_dock_tab = RightDockTab::Assistant;
        self.ensure_composer_state(ComposerVariant::Compact, window, cx);
        if let Some(ref state) = self.chat_ui.composer_state {
            let fh = state.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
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
        self.chat_ui.ensure_active_tab_open();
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
        let quick_chat_el = self
            .chat_ui
            .quick_chat_open
            .then(|| self.render_quick_chat_panel(window, cx));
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

        if let Some(quick_panel) = quick_chat_el {
            column = column.child(quick_panel);
        }

        if self.chat_ui.confirming_clear_chat {
            column = column.child(self.render_clear_chat_confirm_bar(&theme, cx));
        }

        if self.resolved_viva_cli.is_none() {
            column = column.child(render_cli_missing_notice(&theme));
        }

        column
            .child(thread_el)
            .child(
                div()
                    .px(theme.spacing.lg)
                    .py(theme.spacing.md)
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
        let open_tabs = self.chat_ui.open_tab_ids.clone();
        let saved_count = self.chat_ui.saved_sessions.len();
        let sessions_open = self.chat_ui.show_session_list;
        let quick_open = self.chat_ui.quick_chat_open;
        let renaming_id = if self.chat_ui.show_session_list {
            None
        } else {
            self.chat_ui.renaming_session_id.clone()
        };

        let mut tab_strip = div()
            .id("chat-session-tabs")
            .track_scroll(&self.chat_ui.tab_strip_scroll)
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .items_center()
            .gap_0()
            .overflow_x_scroll();

        for tab_id in open_tabs {
            let is_active = tab_id == active_id;
            let title = self.session_tab_title(&tab_id);
            let is_renaming = is_active && renaming_id.as_deref() == Some(tab_id.as_str());

            if is_renaming {
                tab_strip = tab_strip.child(
                    div()
                        .min_w(px(SESSION_TAB_RENAME_MIN_WIDTH_PX))
                        .flex_shrink_0()
                        .px(theme.spacing.xs)
                        .child(self.render_inline_rename_box(window, cx)),
                );
                continue;
            }

            let click_tab_id = tab_id.clone();
            let rename_tab_id = tab_id.clone();
            let rename_title = title.clone();
            let close_tab_id = tab_id.clone();
            let tip_label = if is_active {
                format!("{title} · {}", t!("chat.tabs.double_click_rename"))
            } else {
                title.clone()
            };

            tab_strip = tab_strip.child(
                div()
                    .id(SharedString::from(format!("chat-tab-{tab_id}")))
                    .flex_shrink_0()
                    .h_full()
                    .flex()
                    .flex_col()
                    .justify_between()
                    .bg(if is_active {
                        theme.colors.bg.panel
                    } else {
                        gpui::transparent_black()
                    })
                    .border_r_1()
                    .border_color(if is_active {
                        theme.colors.border.subtle
                    } else {
                        gpui::transparent_black()
                    })
                    .cursor_pointer()
                    .hover(|s| {
                        s.bg(if is_active {
                            theme.colors.bg.panel
                        } else {
                            theme.colors.bg.hover
                        })
                    })
                    .tooltip(move |window, cx| Tooltip::new(tip_label.clone()).build(window, cx))
                    .on_click(cx.listener(move |this, ev: &ClickEvent, window, cx| {
                        if is_active {
                            if ev.click_count() >= 2 {
                                this.begin_inline_rename_session(
                                    rename_tab_id.clone(),
                                    rename_title.clone(),
                                    window,
                                    cx,
                                );
                            }
                        } else {
                            this.switch_to_chat_tab(&click_tab_id, cx);
                        }
                    }))
                    .child(div().w_full().h(theme.spacing.xs).bg(if is_active {
                        theme.colors.accent
                    } else {
                        gpui::transparent_black()
                    }))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .pl(theme.spacing.md)
                            .pr(theme.spacing.xs)
                            .child(
                                div()
                                    .max_w(px(SESSION_TAB_MAX_WIDTH_PX))
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .font_weight(if is_active {
                                        gpui::FontWeight::SEMIBOLD
                                    } else {
                                        gpui::FontWeight::NORMAL
                                    })
                                    .text_color(if is_active {
                                        theme.colors.text.primary
                                    } else {
                                        theme.colors.text.secondary
                                    })
                                    .child(SharedString::from(title)),
                            )
                            .child(
                                IconButton::new(
                                    SharedString::from(format!("chat-tab-close-{tab_id}")),
                                    IconName::X,
                                )
                                .sm()
                                .tooltip(t!("chat.tabs.close_tab").into_owned())
                                .on_click(cx.listener(
                                    move |this, _: &ClickEvent, window, cx| {
                                        cx.stop_propagation();
                                        this.close_chat_session_tab(
                                            &close_tab_id,
                                            Some(window),
                                            cx,
                                        );
                                    },
                                )),
                            ),
                    )
                    .child(div().w_full().h(theme.spacing.xs)),
            );
        }

        div()
            .id("chat-header")
            .w_full()
            .h(px(SUBHEADER_HEIGHT_PX))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .pr(theme.spacing.sm)
            .bg(theme.colors.bg.sidebar)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .id("chat-tab-bar-row")
                    .flex_1()
                    .min_w_0()
                    .h_full()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(tab_strip)
                    .child(
                        IconButton::new("chat-header-new", IconName::Plus)
                            .sm()
                            .tooltip(t!("chat.sessions.new_session").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.chat_ui.confirming_clear_chat = false;
                                this.start_new_chat_session(Some(window), cx);
                            })),
                    ),
            )
            .child(
                div()
                    .id("chat-action-bar")
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .id("chat-header-history")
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
                                gpui::transparent_black()
                            })
                            .border_1()
                            .border_color(if sessions_open {
                                theme.colors.border.focus
                            } else {
                                gpui::transparent_black()
                            })
                            .hover(|s| s.bg(theme.colors.bg.hover))
                            .tooltip({
                                let tip = t!("chat.tabs.history_tooltip").into_owned();
                                move |window, cx| Tooltip::new(tip.clone()).build(window, cx)
                            })
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.chat_ui.show_session_list = !this.chat_ui.show_session_list;
                                this.chat_ui.renaming_session_id = None;
                                cx.notify();
                            }))
                            .child(
                                Icon::new(IconName::RotateCcwClock)
                                    .size(IconSize::Sm)
                                    .color(if sessions_open {
                                        theme.colors.accent_text
                                    } else {
                                        theme.colors.text.secondary
                                    }),
                            )
                            .when(saved_count > 0, |row| {
                                row.child(
                                    div()
                                        .font_family("Menlo")
                                        .text_size(theme.typography.caption)
                                        .text_color(theme.colors.text.tertiary)
                                        .child(SharedString::from(saved_count.to_string())),
                                )
                            }),
                    )
                    .child(
                        Button::new("chat-header-quick-chat")
                            .label(t!("chat.quick.toggle_label").into_owned())
                            .icon(IconName::Zap)
                            .variant(ButtonVariant::Ghost)
                            .size(ButtonSize::Sm)
                            .selected(quick_open)
                            .tooltip(t!("chat.quick.toggle_tooltip").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.toggle_quick_chat(window, cx);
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
                    })
                    .child(
                        IconButton::new("chat-header-manage-agents", IconName::Settings)
                            .sm()
                            .selected(self.chat_ui.agent_manager_open)
                            .tooltip(t!("chat.agents.manage_title").into_owned())
                            .accessibility_label(t!("chat.tabs.agent_settings").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.open_agent_manager_modal(window, cx);
                            })),
                    ),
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

#[cfg(test)]
mod tests {
    use rust_i18n::t;

    #[test]
    fn bilingual_chat_locale_keys_resolve_in_en_and_zh_cn() {
        let keys = [
            "chat.catalog.mention_doc",
            "chat.tabs.history",
            "chat.tabs.history_tooltip",
            "chat.tabs.close_tab",
            "chat.tabs.double_click_rename",
            "chat.tabs.agent_settings",
            "chat.quick.toggle_label",
            "chat.quick.toggle_tooltip",
            "chat.quick.title",
            "chat.quick.readonly_badge",
            "chat.quick.placeholder",
            "chat.quick.empty_hint",
            "chat.quick.analyze_frame",
            "chat.quick.analyze_frame_tooltip",
            "chat.quick.default_frame_question",
            "chat.quick.clear_tooltip",
            "chat.quick.you",
            "chat.quick.assistant",
            "chat.quick.thinking",
            "chat.quick.stopped",
            "chat.ticks.rail_label",
            "chat.thread.thought_title",
            "chat.thread.thought_streaming",
            "chat.thread.show_thought",
            "chat.thread.hide_thought",
            "chat.thread.copy_code",
            "chat.thread.code_copied",
            "chat.thread.code_label",
        ];

        for key in keys {
            let en = t!(key, locale = "en").into_owned();
            let zh = t!(key, locale = "zh-CN").into_owned();
            assert_ne!(en, key, "missing en translation for {key}");
            assert_ne!(zh, key, "missing zh-CN translation for {key}");
            assert!(!en.trim().is_empty(), "empty en translation for {key}");
            assert!(!zh.trim().is_empty(), "empty zh-CN translation for {key}");
        }

        // Verify parameterized keys interpolate placeholders cleanly in both locales
        assert!(t!("chat.quick.frame_chip", locale = "en", tc = "00:01:15").contains("00:01:15"));
        assert!(
            t!("chat.quick.frame_chip", locale = "zh-CN", tc = "00:01:15").contains("00:01:15")
        );
        assert!(
            t!(
                "chat.ticks.turn_edit_tooltip",
                locale = "en",
                turn = 2,
                summary = "Trim pauses"
            )
            .contains("Trim pauses")
        );
        assert!(
            t!(
                "chat.ticks.turn_edit_tooltip",
                locale = "zh-CN",
                turn = 2,
                summary = "去除停顿"
            )
            .contains("去除停顿")
        );
        assert!(
            t!(
                "chat.chips.frame_region",
                locale = "en",
                tc = "00:01:12",
                x = 10,
                y = 20,
                w = 30,
                h = 40
            )
            .contains("00:01:12")
        );
        assert!(
            t!(
                "chat.chips.frame_region",
                locale = "zh-CN",
                tc = "00:01:12",
                x = 10,
                y = 20,
                w = 30,
                h = 40
            )
            .contains("00:01:12")
        );
        assert_eq!(
            t!("chat.thread.show_earlier", locale = "en", count = 24),
            "Show 24 earlier messages"
        );
        assert_eq!(
            t!("chat.thread.show_earlier", locale = "zh-CN", count = 24),
            "展开更早的 24 条消息"
        );
        assert!(
            t!(
                "chat.thread.jump_to_timecode",
                locale = "en",
                time = "00:12"
            )
            .contains("00:12")
        );
        assert!(
            t!(
                "chat.thread.jump_to_timecode",
                locale = "zh-CN",
                time = "00:12"
            )
            .contains("00:12")
        );
        assert!(
            t!(
                "chat.thread.jumped_to_timecode",
                locale = "en",
                time = "00:12"
            )
            .contains("00:12")
        );
        assert!(
            t!(
                "chat.thread.jumped_to_timecode",
                locale = "zh-CN",
                time = "00:12"
            )
            .contains("00:12")
        );
        assert!(
            t!(
                "chat.thread.select_clip_tooltip",
                locale = "en",
                label = "Intro"
            )
            .contains("Intro")
        );
        assert!(
            t!(
                "chat.thread.select_clip_tooltip",
                locale = "zh-CN",
                label = "片头"
            )
            .contains("片头")
        );
        assert!(
            t!(
                "chat.thread.selected_clip_status",
                locale = "en",
                label = "Intro"
            )
            .contains("Intro")
        );
        assert!(
            t!(
                "chat.thread.selected_clip_status",
                locale = "zh-CN",
                label = "片头"
            )
            .contains("片头")
        );
    }

    #[test]
    fn stream_event_burst_coalescer_caps_at_batch_limit_and_drains_cleanly() {
        use super::{STREAM_EVENT_COALESCE_BATCH_MAX, drain_stream_event_burst};
        use viva_acp::AcpStreamEvent;

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        for i in 0..100 {
            tx.send(AcpStreamEvent::TextDelta(format!("t{i} ")))
                .expect("send delta");
        }

        let mut batch = Vec::with_capacity(STREAM_EVENT_COALESCE_BATCH_MAX);
        let first = rx.try_recv().expect("first event");
        drain_stream_event_burst(&mut rx, first, &mut batch, STREAM_EVENT_COALESCE_BATCH_MAX);
        assert_eq!(batch.len(), STREAM_EVENT_COALESCE_BATCH_MAX);

        let next = rx.try_recv().expect("second batch first event");
        drain_stream_event_burst(&mut rx, next, &mut batch, STREAM_EVENT_COALESCE_BATCH_MAX);
        assert_eq!(batch.len(), 100 - STREAM_EVENT_COALESCE_BATCH_MAX);
        assert!(rx.try_recv().is_err());
    }
}
