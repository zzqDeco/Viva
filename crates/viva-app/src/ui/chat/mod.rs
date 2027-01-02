//! Right chat column (PRIMARY surface), ChangeCard revision binding, and centered empty composer.

pub mod agent_manager;
pub mod changes;
pub mod composer;
pub mod markdown;
pub mod mentions;
pub mod quick_chat;
pub mod selectable_text;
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
    build_quote_context_chip, compose_prompt_with_context, format_doc_mention_token,
    format_frame_region_reference, parse_composer_trigger, scan_project_markdown_docs,
};
pub use quick_chat::{compose_quick_chat_prompt, format_mm_ss_ff, quick_frame_capture_path};
pub use selectable_text::SelectableRichText;
pub use sessions::{
    HISTORY_PREAMBLE_MAX_CHARS, PersistedChangeCard, PersistedChangeHighlight, PersistedChangeKind,
    PersistedChangeRegion, PersistedChangeSummary, PersistedInFlightTurn, PersistedQueuedPrompt,
    SAVED_SESSION_VERSION, SavedChatSession, build_history_preamble, delete_project_session,
    derive_session_title_from_prompt, format_relative_time, load_project_sessions,
    new_local_session_id, now_epoch_sec, sanitize_session_id, save_project_session,
    session_file_path, sessions_dir,
};
pub use state::{
    AgentProbeStatus, ChatUiState, ComposerPopupState, ComposerVariant,
    DEFAULT_VISIBLE_CHAT_MESSAGES, MAX_OPEN_SESSION_TABS, PendingTurnSnapshot, QueuedChatPrompt,
    STICKY_BOTTOM_THRESHOLD_PX, ThinkingStage, TurnTickCache, TurnTickCacheKey,
    compute_visible_window_start, compute_visible_window_start_turn_aware, is_scroll_near_bottom,
    next_sticky_bottom_after_wheel, scroll_distance_from_bottom_px,
};
pub use thread::{TurnTickItem, extract_turn_ticks};

use anyhow::anyhow;
use gpui::{
    AppContext as _, ClickEvent, Context, Focusable, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, Render, SharedString, StatefulInteractiveElement, Styled,
    Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::menu::{ContextMenuExt as _, PopupMenuItem};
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
/// Minimum interval between periodic streaming session checkpoints written to disk.
const STREAM_PERSIST_INTERVAL: std::time::Duration = std::time::Duration::from_millis(1500);
/// Maximum automatic continuations attempted for a single interrupted turn before pausing.
const MAX_AUTO_RESUME_ATTEMPTS: u8 = 1;

/// Drag-and-drop ghost payload for reordering open chat session tabs inside `#chat-session-tabs`.
#[derive(Clone)]
struct ChatTabDrag {
    session_id: String,
    title: String,
}

impl Render for ChatTabDrag {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        div()
            .h(theme.icons.lg + theme.spacing.xs)
            .px(theme.spacing.sm)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.elevated)
            .border_1()
            .border_color(theme.colors.border.focus)
            .flex()
            .items_center()
            .max_w(px(SESSION_TAB_MAX_WIDTH_PX))
            .text_size(theme.typography.label)
            .font_weight(gpui::FontWeight::MEDIUM)
            .text_color(theme.colors.text.primary)
            .child(
                div()
                    .truncate()
                    .child(SharedString::from(self.title.clone())),
            )
    }
}

/// Builds the automatic continuation instruction dispatched when Viva reopens after closing
/// mid-turn, summarizing the original request and any mid-turn lossless steers so the assistant
/// inspects current disk state and finishes remaining work cleanly.
pub fn build_interrupted_turn_continuation_prompt(interrupted: &PersistedInFlightTurn) -> String {
    let mut out = String::from(
        "[Viva Auto-Resume] The previous Viva desktop session closed before this turn finished. \
         Inspect the current workspace files and timeline state, avoid redoing edits that are \
         already saved on disk, and continue completing the interrupted request below:\n\n\
         Original request:\n",
    );
    out.push_str(interrupted.full_prompt.trim());
    if !interrupted.injected_steers.is_empty() {
        out.push_str("\n\nMid-turn instructions already injected by the user:\n");
        for (idx, steer) in interrupted.injected_steers.iter().enumerate() {
            out.push_str(&format!("{}. {}\n", idx + 1, steer.trim()));
        }
    }
    out
}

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

    /// Returns persisted ACP session config overrides for `agent_id`, ordered so provider changes
    /// apply before model selections and reasoning-effort adjustments.
    pub(crate) fn saved_overrides_for_agent(&self, agent_id: &str) -> Vec<(String, String)> {
        let Some(map) = self.shell.layout.preferred_agent_configs.get(agent_id) else {
            return Vec::new();
        };
        let mut entries: Vec<(String, String)> =
            map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        entries.sort_by_key(|(k, _)| match k.as_str() {
            "provider" => 0_u8,
            "model" | viva_acp::LEGACY_ACP_MODEL_CONFIG_ID => 1_u8,
            _ => 2_u8,
        });
        entries
    }

    /// Pre-warms the active ACP agent session in the background to populate available models,
    /// providers, and reasoning effort options before the user sends their first turn.
    ///
    /// Strictly gated on `self.shell.persist_to_disk` so isolated tests and visual snapshots
    /// never spawn external agent CLIs.
    pub(crate) fn warm_active_agent_config(&mut self, cx: &mut Context<Self>) {
        if !self.shell.persist_to_disk || self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        let expected_agent_id = agent.id.clone();
        let expected_session_id = self.chat_ui.active_session_id.clone();
        let project_root = self.workspace.root.clone();
        let viva_cli = self
            .resolved_viva_cli
            .clone()
            .filter(|p| p.is_file())
            .or_else(resolve_viva_cli_binary);
        self.resolved_viva_cli = viva_cli.clone();

        let (resume_remote_session_id, history_preamble) = if self.chat_ui.needs_remote_resume {
            (
                self.active_acp_session_id.clone(),
                build_history_preamble(&self.chat.messages, HISTORY_PREAMBLE_MAX_CHARS),
            )
        } else {
            (None, None)
        };
        let saved_overrides = self.saved_overrides_for_agent(&agent.id);

        let Ok(result_rx) = self.acp_bridge.warm_session_config(
            agent,
            project_root,
            viva_cli,
            self.acp_permission_mode,
            expected_session_id.clone(),
            resume_remote_session_id,
            history_preamble,
            saved_overrides,
        ) else {
            return;
        };

        cx.spawn(async move |this, cx| {
            let Ok(res) = result_rx.await else {
                return;
            };
            let _ = this.update(cx, |view, cx| {
                let still_same_agent = view
                    .acp_agents
                    .get(view.selected_acp_idx)
                    .is_some_and(|a| a.id == expected_agent_id);
                if !still_same_agent || view.chat_ui.active_session_id != expected_session_id {
                    return;
                }
                match res {
                    Ok((remote_sid, opts, steer_proto)) => {
                        view.chat_ui.active_steer_protocol = steer_proto;
                        if !remote_sid.is_empty() && view.active_acp_session_id.is_none() {
                            view.active_acp_session_id = Some(remote_sid);
                        }
                        if !opts.is_empty() {
                            view.chat_ui.acp_config_options = opts;
                        }
                        cx.notify();
                    }
                    Err(err) => {
                        tracing::debug!(
                            agent_id = %expected_agent_id,
                            error = %err,
                            "Background ACP config warmup skipped"
                        );
                    }
                }
            });
        })
        .detach();
    }

    /// Applies an ACP session configuration change (model, provider, or reasoning effort),
    /// persists the user's preference per agent, and queues the RPC automatically if a turn is active.
    pub(crate) fn select_acp_config_option(
        &mut self,
        config_id: String,
        value: String,
        cx: &mut Context<Self>,
    ) {
        let Some(agent) = self.acp_agents.get(self.selected_acp_idx).cloned() else {
            return;
        };
        let display_label = self
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.id == config_id)
            .and_then(|o| o.options.iter().find(|c| c.value == value))
            .map(|c| c.name.clone())
            .unwrap_or_else(|| value.clone());
        let is_provider_change = self
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.id == config_id)
            .is_some_and(viva_acp::AcpConfigOption::is_model_provider_selector);

        self.shell
            .layout
            .preferred_agent_configs
            .entry(agent.id.clone())
            .or_default()
            .insert(config_id.clone(), value.clone());
        self.shell.save_layout();

        // When a turn is actively running, defer the RPC until turn completion so we never
        // overlap `session/set_config_option` with an in-flight `session/prompt`.
        if self.acp_busy {
            self.chat_ui
                .queue_pending_config_update(config_id.clone(), value.clone());
            if !is_provider_change
                && let Some(opt) = self
                    .chat_ui
                    .acp_config_options
                    .iter_mut()
                    .find(|o| o.id == config_id)
                && opt.options.iter().any(|c| c.value == value)
            {
                opt.current_value = value;
            }
            self.status_banner =
                t!("chat.model.queued_switch", name = display_label.as_str()).into_owned();
            cx.notify();
            return;
        }

        // In isolated test/snapshot mode (`persist_to_disk == false`), update in-memory state directly
        // without spawning external agent binaries.
        if !self.shell.persist_to_disk {
            if let Some(opt) = self
                .chat_ui
                .acp_config_options
                .iter_mut()
                .find(|o| o.id == config_id)
                && opt.options.iter().any(|c| c.value == value)
            {
                opt.current_value = value;
            }
            self.status_banner =
                t!("chat.model.switched", name = display_label.as_str()).into_owned();
            cx.notify();
            return;
        }

        self.dispatch_set_acp_config_option(
            agent,
            config_id,
            value,
            display_label,
            is_provider_change,
            cx,
        );
    }

    fn dispatch_set_acp_config_option(
        &mut self,
        agent: viva_acp::AcpAgentDescriptor,
        config_id: String,
        value: String,
        display_label: String,
        is_provider_change: bool,
        cx: &mut Context<Self>,
    ) {
        let expected_agent_id = agent.id.clone();
        let expected_session_id = self.chat_ui.active_session_id.clone();
        let project_root = self.workspace.root.clone();
        let viva_cli = self
            .resolved_viva_cli
            .clone()
            .filter(|p| p.is_file())
            .or_else(resolve_viva_cli_binary);
        self.resolved_viva_cli = viva_cli.clone();

        let (resume_remote_session_id, history_preamble) = if self.chat_ui.needs_remote_resume {
            (
                self.active_acp_session_id.clone(),
                build_history_preamble(&self.chat.messages, HISTORY_PREAMBLE_MAX_CHARS),
            )
        } else {
            (None, None)
        };
        let saved_overrides = self.saved_overrides_for_agent(&agent.id);

        let result_rx = match self.acp_bridge.set_session_config_option(
            agent,
            project_root,
            viva_cli,
            self.acp_permission_mode,
            expected_session_id.clone(),
            resume_remote_session_id,
            history_preamble,
            saved_overrides,
            config_id.clone(),
            value,
        ) {
            Ok(rx) => rx,
            Err(err) => {
                let msg = t!("chat.model.switch_failed", error = err.to_string()).into_owned();
                self.status_banner = msg.clone();
                self.push_toast(2, msg);
                cx.notify();
                return;
            }
        };

        self.status_banner = t!("chat.model.switching", name = display_label.as_str()).into_owned();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let outcome = match result_rx.await {
                Ok(res) => res,
                Err(_) => Err(anyhow!("{}", t!("chat.status.session_channel_closed"))),
            };
            let _ = this.update(cx, |view, cx| {
                let still_same_agent = view
                    .acp_agents
                    .get(view.selected_acp_idx)
                    .is_some_and(|a| a.id == expected_agent_id);
                if !still_same_agent || view.chat_ui.active_session_id != expected_session_id {
                    return;
                }
                match outcome {
                    Ok((remote_sid, opts, steer_proto)) => {
                        view.chat_ui.active_steer_protocol = steer_proto;
                        if !remote_sid.is_empty() && view.active_acp_session_id.is_none() {
                            view.active_acp_session_id = Some(remote_sid);
                        }
                        let mut resolved_name = display_label;
                        if !opts.is_empty() {
                            if let Some(updated) = opts.iter().find(|o| o.id == config_id) {
                                resolved_name = updated.current_display_name().to_string();
                            }
                            if is_provider_change
                                && let Some(model_opt) = opts.iter().find(|o| o.is_model_selector())
                                && let Some(saved_map) = view
                                    .shell
                                    .layout
                                    .preferred_agent_configs
                                    .get_mut(&expected_agent_id)
                                && let Some(saved_model) = saved_map.get(&model_opt.id)
                                && !model_opt.options.iter().any(|c| c.value == *saved_model)
                            {
                                saved_map.remove(&model_opt.id);
                                view.shell.save_layout();
                            }
                            view.chat_ui.acp_config_options = opts;
                        }
                        view.status_banner =
                            t!("chat.model.switched", name = resolved_name.as_str()).into_owned();
                    }
                    Err(err) => {
                        if let Some(saved_map) = view
                            .shell
                            .layout
                            .preferred_agent_configs
                            .get_mut(&expected_agent_id)
                        {
                            saved_map.remove(&config_id);
                            view.shell.save_layout();
                        }
                        let msg =
                            t!("chat.model.switch_failed", error = err.to_string()).into_owned();
                        view.status_banner = msg.clone();
                        view.push_toast(2, msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn apply_pending_config_updates(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.chat_ui.pending_config_updates.is_empty() {
            return;
        }
        let updates = std::mem::take(&mut self.chat_ui.pending_config_updates);
        let Some(agent) = self.acp_agents.get(self.selected_acp_idx).cloned() else {
            return;
        };
        if !self.shell.persist_to_disk {
            return;
        }
        for (config_id, value) in updates {
            let display_label = self
                .chat_ui
                .acp_config_options
                .iter()
                .find(|o| o.id == config_id)
                .and_then(|o| o.options.iter().find(|c| c.value == value))
                .map(|c| c.name.clone())
                .unwrap_or_else(|| value.clone());
            let is_provider_change = self
                .chat_ui
                .acp_config_options
                .iter()
                .find(|o| o.id == config_id)
                .is_some_and(viva_acp::AcpConfigOption::is_model_provider_selector);
            self.dispatch_set_acp_config_option(
                agent.clone(),
                config_id,
                value,
                display_label,
                is_provider_change,
                cx,
            );
        }
    }

    /// Attempts protocol-native lossless mid-turn steering (`_session/steering` or
    /// `_meta.fx.steering`) directly into the active ACP turn without calling `session/cancel`.
    ///
    /// Returns `Ok(())` if injected over the wire (or buffered during the initial connect window
    /// for a known steering-capable agent), or `Err((full_prompt, display_prompt))` if the active
    /// agent is pure ACP v1 (`AcpSteerProtocol::None`) or the turn just closed.
    fn try_inject_lossless_in_flight_steer(
        &mut self,
        full_prompt: String,
        display_prompt: String,
        cx: &mut Context<Self>,
    ) -> Result<(), (String, String)> {
        if let Some(handle) = self.active_cancel_handle.clone() {
            if handle.supports_in_flight_steer()
                && handle.steer_in_flight(full_prompt.clone()).is_ok()
            {
                let agent_id = self
                    .acp_agents
                    .get(self.selected_acp_idx)
                    .map(|a| a.id.clone())
                    .unwrap_or_else(|| "agent".to_string());
                self.chat
                    .push_in_flight_user_steer(&agent_id, &display_prompt);
                if let Some(ref mut turn) = self.chat_ui.active_in_flight_turn {
                    turn.injected_steers.push(display_prompt);
                }
                self.chat_ui.invalidate_turn_tick_cache();
                self.persist_active_chat_session();
                self.chat_ui.pin_thread_to_bottom();
                self.status_banner = t!("chat.queue.steered_lossless_status").into_owned();
                cx.notify();
                return Ok(());
            }
            return Err((full_prompt, display_prompt));
        }

        if self.acp_busy && self.chat_ui.active_steer_protocol.is_supported() {
            if let Some(ref mut turn) = self.chat_ui.active_in_flight_turn {
                turn.injected_steers.push(display_prompt.clone());
            }
            self.chat_ui
                .pending_early_steers
                .push((full_prompt, display_prompt));
            self.persist_active_chat_session();
            self.status_banner = t!("chat.queue.steered_lossless_status").into_owned();
            cx.notify();
            return Ok(());
        }

        Err((full_prompt, display_prompt))
    }

    /// Requests graceful ACP cancellation (`session/cancel`) so a steering prompt can run
    /// immediately on the exact same persistent `sessionId`.
    pub(crate) fn request_steer_interrupt_active_turn(&mut self, cx: &mut Context<Self>) {
        if !self.acp_busy {
            return;
        }
        self.chat_ui.pending_steer_cancel = true;
        if let Some(abort) = self.chat_ui.active_connect_abort.take() {
            abort.abort();
        }
        if let Some(handle) = self.active_cancel_handle.clone() {
            self.acp_bridge
                .cancel_with_reason(handle, "Interrupted by user steering input in Viva");
        }
        self.status_banner = t!("chat.queue.steering_status").into_owned();
        cx.notify();
    }

    /// Injects a queued prompt losslessly when the active agent supports protocol-native steering,
    /// or promotes it to an explicit hard-interrupt steer for pure ACP v1 agents.
    pub(crate) fn promote_queued_prompt_and_steer(&mut self, id: usize, cx: &mut Context<Self>) {
        if self.acp_busy {
            let can_steer_lossless = self
                .active_cancel_handle
                .as_ref()
                .map_or(self.chat_ui.active_steer_protocol.is_supported(), |h| {
                    h.supports_in_flight_steer()
                });
            if can_steer_lossless {
                let Some(item) = self.chat_ui.take_queued_prompt(id) else {
                    return;
                };
                if let Err((fp, dp)) = self.try_inject_lossless_in_flight_steer(
                    item.full_prompt,
                    item.display_prompt,
                    cx,
                ) {
                    self.chat_ui.enqueue_prompt(fp, dp, false);
                    cx.notify();
                }
                return;
            }
            if !self.chat_ui.promote_queued_prompt_to_steer(id) {
                return;
            }
            self.request_steer_interrupt_active_turn(cx);
            return;
        }

        if !self.chat_ui.promote_queued_prompt_to_steer(id) {
            return;
        }
        if let Some(next_q) = self.chat_ui.pop_next_queued_prompt() {
            self.dispatch_tracked_acp_prompt_inner(
                next_q.full_prompt,
                next_q.display_prompt,
                next_q.user_bubble_already_rendered,
                None,
                cx,
            );
        }
    }

    /// Removes a pending queued or steering prompt from the composer queue strip.
    pub(crate) fn remove_queued_prompt_item(&mut self, id: usize, cx: &mut Context<Self>) {
        if !self.chat_ui.remove_queued_prompt(id) {
            return;
        }
        if !self.chat_ui.has_pending_steer_prompt() {
            self.chat_ui.pending_steer_cancel = false;
        }
        if self.acp_busy {
            self.persist_active_chat_session();
        }
        cx.notify();
    }

    /// Dispatches a prompt immediately when idle, or performs lossless mid-turn steering / queueing
    /// when `acp_busy` without ever sending `session/cancel` on `Enter`.
    pub(crate) fn enqueue_or_dispatch_prompt(
        &mut self,
        full_prompt: String,
        display_prompt: String,
        prefer_steer_now: bool,
        cx: &mut Context<Self>,
    ) {
        self.ensure_chat_registry_and_sessions_loaded();
        if display_prompt.trim().is_empty() {
            return;
        }
        if self.acp_agents.is_empty() {
            if !self.acp_busy {
                self.chat.push_user("local", &display_prompt);
                self.chat
                    .push_system(t!("chat.status.no_agent_notice").into_owned());
                self.status_banner = t!("chat.header.no_agent_detected").into_owned();
                self.persist_active_chat_session();
                self.chat_ui.pin_thread_to_bottom();
                cx.notify();
            }
            return;
        }

        if self.acp_busy {
            if prefer_steer_now {
                match self.try_inject_lossless_in_flight_steer(full_prompt, display_prompt, cx) {
                    Ok(()) => return,
                    Err((fp, dp)) => {
                        // Pure ACP v1 agent (or turn-end race): queue losslessly without cancelling.
                        self.chat_ui.enqueue_prompt(fp, dp, false);
                        self.persist_active_chat_session();
                        self.status_banner = t!(
                            "chat.queue.queued_status",
                            count = self.chat_ui.queued_prompts.len()
                        )
                        .into_owned();
                        cx.notify();
                        return;
                    }
                }
            }
            self.chat_ui
                .enqueue_prompt(full_prompt, display_prompt, false);
            self.persist_active_chat_session();
            self.status_banner = t!(
                "chat.queue.queued_status",
                count = self.chat_ui.queued_prompts.len()
            )
            .into_owned();
            cx.notify();
            return;
        }

        self.dispatch_tracked_acp_prompt(full_prompt, display_prompt, cx);
    }

    /// Dispatches a prompt directly to the active ACP assistant (or steers mid-turn when busy).
    pub(crate) fn send_prompt_to_chat(&mut self, prompt: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        let trimmed = prompt.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.enqueue_or_dispatch_prompt(trimmed.clone(), trimmed, true, cx);
    }

    /// Checks whether the active restored session contains an interrupted `in_flight_turn`
    /// checkpoint from before Viva closed, and automatically dispatches a continuation turn
    /// (guarded to at most [`MAX_AUTO_RESUME_ATTEMPTS`] automatic restart per turn).
    pub(crate) fn maybe_auto_resume_interrupted_turn(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(interrupted) = self.chat_ui.active_in_flight_turn.take() else {
            return false;
        };
        if self.acp_busy {
            self.chat_ui.active_in_flight_turn = Some(interrupted);
            return false;
        }
        if interrupted.auto_resume_count >= MAX_AUTO_RESUME_ATTEMPTS {
            let notice = t!("chat.status.auto_resume_skipped_limit").into_owned();
            self.chat.push_system(notice.clone());
            self.status_banner = notice;
            self.persist_active_chat_session();
            self.chat_ui.pin_thread_to_bottom();
            cx.notify();
            return false;
        }
        if self.acp_agents.is_empty() {
            let notice = t!("chat.status.no_agent_notice").into_owned();
            self.chat.push_system(notice.clone());
            self.status_banner = notice;
            self.persist_active_chat_session();
            self.chat_ui.pin_thread_to_bottom();
            cx.notify();
            return false;
        }

        for q in &interrupted.queued_followups {
            self.chat_ui
                .enqueue_prompt(q.full_prompt.clone(), q.display_prompt.clone(), false);
        }
        self.chat_ui.needs_remote_resume = true;
        let resuming_notice = t!("chat.status.auto_resuming_interrupted").into_owned();
        self.chat.push_system(resuming_notice);
        let continuation = build_interrupted_turn_continuation_prompt(&interrupted);
        let next_count = interrupted.auto_resume_count.saturating_add(1);
        self.dispatch_tracked_acp_prompt_inner(
            continuation,
            interrupted.display_prompt,
            true,
            Some((next_count, interrupted.pre_revision_id)),
            cx,
        );
        self.acp_busy
    }

    /// Dispatches an ACP turn while recording the pre-turn timeline & revision snapshot so
    /// completion produces a revision-bound `ChangeCard` and timeline highlight regions.
    pub(crate) fn dispatch_tracked_acp_prompt(
        &mut self,
        prompt: String,
        display_prompt: String,
        cx: &mut Context<Self>,
    ) {
        self.dispatch_tracked_acp_prompt_inner(prompt, display_prompt, false, None, cx);
    }

    fn dispatch_tracked_acp_prompt_inner(
        &mut self,
        prompt: String,
        display_prompt: String,
        skip_push_user: bool,
        resume_meta: Option<(u8, Option<String>)>,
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

        let current_pre_revision_id = self.workspace.list_revisions().ok().and_then(|revs| {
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
        let (auto_resume_count, pre_revision_id) = match resume_meta {
            Some((count, prior_rev)) => (count, prior_rev.or(current_pre_revision_id)),
            None => (0, current_pre_revision_id),
        };
        let before_doc = self.doc.clone();
        let prompt_for_checkpoint = prompt.clone();

        let local_session_id = self.chat_ui.active_session_id.clone();
        let (resume_remote_session_id, history_preamble) = if self.chat_ui.needs_remote_resume {
            (
                self.active_acp_session_id.clone(),
                build_history_preamble(&self.chat.messages, HISTORY_PREAMBLE_MAX_CHARS),
            )
        } else {
            (None, None)
        };

        let saved_overrides = self.saved_overrides_for_agent(&agent.id);
        let pending_config_updates = std::mem::take(&mut self.chat_ui.pending_config_updates);

        let turn_session_id = local_session_id.clone();
        let dispatched = match self.acp_bridge.send_prompt_for_session(
            agent.clone(),
            project_root,
            viva_cli,
            prompt,
            self.acp_permission_mode,
            local_session_id,
            resume_remote_session_id,
            history_preamble,
            saved_overrides,
            pending_config_updates,
        ) {
            Ok(channels) => channels,
            Err(err) => {
                self.chat.push_system(
                    t!("chat.status.dispatch_failed", error = err.to_string()).into_owned(),
                );
                self.status_banner =
                    t!("chat.status.dispatch_failed", error = err.to_string()).into_owned();
                self.chat_ui.pin_thread_to_bottom();
                cx.notify();
                return;
            }
        };

        self.acp_busy = true;
        self.active_cancel_handle = None;
        self.chat_ui.active_connect_abort = Some(dispatched.connect_abort.clone());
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
        if !skip_push_user {
            self.chat.push_user(&agent.id, &display_prompt);
        }
        self.chat.begin_assistant_stream(&agent.display_name);
        let anchor_msg_id = self.chat.active_stream_msg_id.unwrap_or(0);
        self.chat_ui.active_in_flight_turn = Some(PersistedInFlightTurn {
            full_prompt: prompt_for_checkpoint,
            display_prompt: display_prompt.clone(),
            injected_steers: Vec::new(),
            queued_followups: self
                .chat_ui
                .queued_prompts
                .iter()
                .map(|q| PersistedQueuedPrompt {
                    full_prompt: q.full_prompt.clone(),
                    display_prompt: q.display_prompt.clone(),
                })
                .collect(),
            pre_revision_id: pre_revision_id.clone(),
            started_at_epoch_sec: now_epoch_sec(),
            auto_resume_count,
        });
        self.chat_ui.last_stream_persist_at = Some(std::time::Instant::now());
        self.chat_ui.pending_turn = Some(PendingTurnSnapshot {
            anchor_msg_id,
            pre_revision_id,
            before_doc,
            prompt_summary: display_prompt,
        });
        self.persist_active_chat_session();
        self.persist_project_workbench_state(cx);
        self.chat_ui.pin_thread_to_bottom();
        self.status_banner = t!(
            "chat.status.turn_streaming",
            name = agent.display_name.as_str()
        )
        .into_owned();
        cx.notify();

        self.spawn_tracked_acp_turn_tasks(turn_session_id, dispatched, cx);
    }

    fn dispatch_detached_queued_prompt(
        &mut self,
        turn_session_id: String,
        next_q: QueuedChatPrompt,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(slot_agent_idx) = self
            .chat_ui
            .detached_sessions
            .get(&turn_session_id)
            .map(|s| s.selected_acp_idx)
        else {
            return false;
        };
        let Some(agent) = self
            .acp_agents
            .get(slot_agent_idx)
            .or_else(|| self.acp_agents.first())
            .cloned()
        else {
            return false;
        };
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
        let saved_overrides = self.saved_overrides_for_agent(&agent.id);
        let perm_mode = self.acp_permission_mode;

        let dispatched = {
            let Some(slot) = self.chat_ui.detached_sessions.get_mut(&turn_session_id) else {
                return false;
            };
            let (resume_remote, preamble) = if slot.needs_remote_resume {
                (
                    slot.active_acp_session_id.clone(),
                    build_history_preamble(&slot.chat.messages, HISTORY_PREAMBLE_MAX_CHARS),
                )
            } else {
                (None, None)
            };
            let pending_cfgs = std::mem::take(&mut slot.pending_config_updates);
            match slot.acp_bridge.send_prompt_for_session(
                agent.clone(),
                project_root,
                viva_cli,
                next_q.full_prompt.clone(),
                perm_mode,
                turn_session_id.clone(),
                resume_remote,
                preamble,
                saved_overrides,
                pending_cfgs,
            ) {
                Ok(channels) => {
                    slot.acp_busy = true;
                    slot.active_cancel_handle = None;
                    slot.active_connect_abort = Some(channels.connect_abort.clone());
                    slot.needs_remote_resume = false;
                    slot.thinking_stage = ThinkingStage::Connecting;
                    if !next_q.user_bubble_already_rendered {
                        slot.chat.push_user(&agent.id, &next_q.display_prompt);
                    }
                    slot.chat.begin_assistant_stream(&agent.display_name);
                    let anchor_msg_id = slot.chat.active_stream_msg_id.unwrap_or(0);
                    slot.active_in_flight_turn = Some(PersistedInFlightTurn {
                        full_prompt: next_q.full_prompt,
                        display_prompt: next_q.display_prompt.clone(),
                        injected_steers: Vec::new(),
                        queued_followups: slot
                            .queued_prompts
                            .iter()
                            .map(|q| PersistedQueuedPrompt {
                                full_prompt: q.full_prompt.clone(),
                                display_prompt: q.display_prompt.clone(),
                            })
                            .collect(),
                        pre_revision_id: pre_revision_id.clone(),
                        started_at_epoch_sec: now_epoch_sec(),
                        auto_resume_count: 0,
                    });
                    slot.last_stream_persist_at = Some(std::time::Instant::now());
                    slot.pending_turn = Some(PendingTurnSnapshot {
                        anchor_msg_id,
                        pre_revision_id,
                        before_doc,
                        prompt_summary: next_q.display_prompt,
                    });
                    Some(channels)
                }
                Err(err) => {
                    slot.chat.push_system(
                        t!("chat.status.dispatch_failed", error = err.to_string()).into_owned(),
                    );
                    None
                }
            }
        };

        let Some(channels) = dispatched else {
            self.persist_detached_session_slot(&turn_session_id);
            return false;
        };

        self.persist_detached_session_slot(&turn_session_id);
        self.spawn_tracked_acp_turn_tasks(turn_session_id, channels, cx);
        true
    }

    fn spawn_tracked_acp_turn_tasks(
        &mut self,
        turn_session_id: String,
        dispatched: AcpTurnChannels,
        cx: &mut Context<Self>,
    ) {
        let AcpTurnChannels {
            mut event_rx,
            cancel_handle_rx,
            result_rx,
            connect_abort: _,
        } = dispatched;

        let cancel_sid = turn_session_id.clone();
        // Capture live cancellation/steering handle as soon as session starts
        cx.spawn(async move |this, cx| {
            if let Ok(handle) = cancel_handle_rx.await {
                let sid = handle.session_id().to_string();
                let steer_proto = handle.steer_protocol();
                let _ = this.update(cx, |view, cx| {
                    if view.chat_ui.active_session_id == cancel_sid {
                        view.chat_ui.active_steer_protocol = steer_proto;
                        if view.acp_busy {
                            view.active_cancel_handle = Some(handle.clone());
                            view.active_acp_session_id = Some(sid);
                            if view.chat_ui.pending_steer_cancel {
                                view.acp_bridge.cancel_with_reason(
                                    handle,
                                    "Interrupted by user steering input in Viva",
                                );
                            } else if !view.chat_ui.pending_early_steers.is_empty() {
                                let early = std::mem::take(&mut view.chat_ui.pending_early_steers);
                                for (fp, dp) in early {
                                    if let Err((fp, dp)) =
                                        view.try_inject_lossless_in_flight_steer(fp, dp, cx)
                                    {
                                        view.chat_ui.enqueue_prompt(fp, dp, false);
                                    }
                                }
                            }
                            cx.notify();
                        }
                    } else if let Some(slot) = view.chat_ui.detached_sessions.get_mut(&cancel_sid) {
                        slot.active_steer_protocol = steer_proto;
                        if slot.acp_busy {
                            slot.active_cancel_handle = Some(handle.clone());
                            slot.active_acp_session_id = Some(sid);
                            if slot.pending_steer_cancel {
                                slot.acp_bridge.cancel_with_reason(
                                    handle,
                                    "Interrupted by user steering input in Viva",
                                );
                            }
                            cx.notify();
                        }
                    }
                });
            }
        })
        .detach();

        let stream_sid = turn_session_id.clone();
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
                        if view.chat_ui.active_session_id == stream_sid {
                            let mut saw_completed_tool = false;
                            for ev in batch.drain(..) {
                                match &ev {
                                    AcpStreamEvent::AgentConnected { .. } => {
                                        view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                    }
                                    AcpStreamEvent::SessionStarted { session_id } => {
                                        view.active_acp_session_id = Some(session_id.clone());
                                        view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                    }
                                    AcpStreamEvent::ConfigOptionsUpdated(opts) => {
                                        if !opts.is_empty() {
                                            view.chat_ui.acp_config_options = opts.clone();
                                        }
                                    }
                                    AcpStreamEvent::TextDelta(_)
                                    | AcpStreamEvent::ThoughtDelta(_) => {
                                        view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                                    }
                                    AcpStreamEvent::ToolActivity(act) => {
                                        view.chat_ui.thinking_stage =
                                            ThinkingStage::RunningTool(act.clone());
                                        view.status_banner =
                                            t!("chat.thread.tool_stage", name = act.as_str())
                                                .into_owned();
                                        view.sync_project_documents_from_disk(cx);
                                        saw_completed_tool = true;
                                    }
                                    AcpStreamEvent::ToolCallUpdated { title, status, .. } => {
                                        if !title.trim().is_empty() {
                                            view.chat_ui.thinking_stage =
                                                ThinkingStage::RunningTool(title.clone());
                                            view.status_banner =
                                                t!("chat.thread.tool_stage", name = title.as_str())
                                                    .into_owned();
                                        }
                                        if status.eq_ignore_ascii_case("completed") {
                                            view.sync_project_documents_from_disk(cx);
                                            saw_completed_tool = true;
                                        }
                                    }
                                }
                                view.chat.apply_stream_event(ev);
                            }
                            if view.acp_busy
                                && (saw_completed_tool
                                    || view
                                        .chat_ui
                                        .last_stream_persist_at
                                        .is_none_or(|t| t.elapsed() >= STREAM_PERSIST_INTERVAL))
                            {
                                view.persist_active_chat_session();
                                view.chat_ui.last_stream_persist_at =
                                    Some(std::time::Instant::now());
                            }
                            view.chat_ui.follow_thread_bottom_if_pinned();
                            cx.notify();
                            return true;
                        }

                        if view.chat_ui.detached_sessions.contains_key(&stream_sid) {
                            let mut saw_completed_tool = false;
                            let mut should_persist = false;
                            if let Some(slot) = view.chat_ui.detached_sessions.get_mut(&stream_sid)
                            {
                                for ev in batch.drain(..) {
                                    match &ev {
                                        AcpStreamEvent::AgentConnected { .. } => {
                                            slot.thinking_stage = ThinkingStage::Thinking;
                                        }
                                        AcpStreamEvent::SessionStarted { session_id } => {
                                            slot.active_acp_session_id = Some(session_id.clone());
                                            slot.thinking_stage = ThinkingStage::Thinking;
                                        }
                                        AcpStreamEvent::ConfigOptionsUpdated(opts) => {
                                            if !opts.is_empty() {
                                                slot.acp_config_options = opts.clone();
                                            }
                                        }
                                        AcpStreamEvent::TextDelta(_)
                                        | AcpStreamEvent::ThoughtDelta(_) => {
                                            slot.thinking_stage = ThinkingStage::Thinking;
                                        }
                                        AcpStreamEvent::ToolActivity(act) => {
                                            slot.thinking_stage =
                                                ThinkingStage::RunningTool(act.clone());
                                            saw_completed_tool = true;
                                        }
                                        AcpStreamEvent::ToolCallUpdated {
                                            title, status, ..
                                        } => {
                                            if !title.trim().is_empty() {
                                                slot.thinking_stage =
                                                    ThinkingStage::RunningTool(title.clone());
                                            }
                                            if status.eq_ignore_ascii_case("completed") {
                                                saw_completed_tool = true;
                                            }
                                        }
                                    }
                                    slot.chat.apply_stream_event(ev);
                                }
                                if slot.acp_busy
                                    && (saw_completed_tool
                                        || slot
                                            .last_stream_persist_at
                                            .is_none_or(|t| t.elapsed() >= STREAM_PERSIST_INTERVAL))
                                {
                                    slot.last_stream_persist_at = Some(std::time::Instant::now());
                                    should_persist = true;
                                }
                            }
                            if saw_completed_tool {
                                view.sync_project_documents_from_disk(cx);
                            }
                            if should_persist {
                                view.persist_detached_session_slot(&stream_sid);
                            }
                            return true;
                        }

                        batch.clear();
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
                if view.chat_ui.active_session_id == turn_session_id {
                    view.acp_busy = false;
                    view.active_cancel_handle = None;
                    view.chat_ui.active_connect_abort = None;
                    let was_steer_interrupt =
                        std::mem::take(&mut view.chat_ui.pending_steer_cancel);
                    let outcome_failed = outcome.is_err();
                    view.chat_ui.thinking_stage = ThinkingStage::ApplyingChanges;
                    let pending = view.chat_ui.pending_turn.take();

                    match outcome {
                        Ok(rep) => {
                            if !rep.session_id.is_empty() {
                                view.active_acp_session_id = Some(rep.session_id.clone());
                            }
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

                            if !rep.unconsumed_steers.is_empty() {
                                for unconsumed in rep.unconsumed_steers.into_iter().rev() {
                                    view.chat_ui.prepend_unconsumed_steer_prompt(unconsumed);
                                }
                            }
                        }
                        Err(e) => {
                            view.chat.fail_assistant_stream(&e.to_string());
                            view.status_banner =
                                t!("chat.thread.error_prefix", error = e.to_string()).into_owned();
                            let has_prior_turns = view.chat.messages.iter().any(|m| {
                                matches!(
                                    m.role,
                                    crate::chat_composer::ChatMessageRole::User
                                        | crate::chat_composer::ChatMessageRole::Assistant
                                )
                            });
                            if view.active_acp_session_id.is_some() || has_prior_turns {
                                view.chat_ui.needs_remote_resume = true;
                            }
                        }
                    }
                    if !view.chat_ui.pending_early_steers.is_empty() {
                        let early = std::mem::take(&mut view.chat_ui.pending_early_steers);
                        for (fp, dp) in early {
                            view.chat_ui.enqueue_prompt(fp, dp, false);
                        }
                    }
                    view.sync_project_documents_from_disk(cx);
                    view.chat_ui.thinking_stage = ThinkingStage::Thinking;
                    view.chat_ui.active_in_flight_turn = None;
                    view.chat_ui.last_stream_persist_at = None;
                    view.persist_active_chat_session();
                    view.persist_project_workbench_state(cx);
                    view.chat_ui.follow_thread_bottom_if_pinned();
                    if let Some(next_q) = view.chat_ui.pop_next_queued_prompt() {
                        if (outcome_failed || was_steer_interrupt)
                            && view.active_acp_session_id.is_some()
                        {
                            view.chat_ui.needs_remote_resume = true;
                        }
                        view.dispatch_tracked_acp_prompt_inner(
                            next_q.full_prompt,
                            next_q.display_prompt,
                            next_q.user_bubble_already_rendered,
                            None,
                            cx,
                        );
                    } else {
                        if !view.chat_ui.pending_config_updates.is_empty() {
                            view.apply_pending_config_updates(cx);
                        }
                        cx.notify();
                    }
                    return;
                }

                // Background (detached) session completion path
                if !view
                    .chat_ui
                    .detached_sessions
                    .contains_key(&turn_session_id)
                {
                    return;
                }

                let outcome_failed = outcome.is_err();
                let mut post_revision_id: Option<String> = None;

                if outcome.is_ok() {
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
                    post_revision_id = revs.last().map(|r| r.revision_id.clone());
                    view.last_param_edit = None;
                    view.media_map = load_media_map(&view.workspace.root);
                    view.sync_current_revision_media_map_snapshot();
                    view.refresh_missing_waveforms(cx);
                }

                let next_queued =
                    if let Some(slot) = view.chat_ui.detached_sessions.get_mut(&turn_session_id) {
                        slot.acp_busy = false;
                        slot.active_cancel_handle = None;
                        slot.active_connect_abort = None;
                        let was_steer_interrupt = std::mem::take(&mut slot.pending_steer_cancel);
                        let pending_snap = slot.pending_turn.take();

                        match outcome {
                            Ok(rep) => {
                                if !rep.session_id.is_empty() {
                                    slot.active_acp_session_id = Some(rep.session_id.clone());
                                }
                                slot.chat.finish_assistant_turn(&rep);
                                if !rep.unconsumed_steers.is_empty() {
                                    for unconsumed in rep.unconsumed_steers.into_iter().rev() {
                                        slot.queued_prompts.insert(
                                            0,
                                            QueuedChatPrompt {
                                                id: 0,
                                                full_prompt: unconsumed.clone(),
                                                display_prompt: unconsumed,
                                                steer_now: false,
                                                user_bubble_already_rendered: true,
                                            },
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                slot.chat.fail_assistant_stream(&e.to_string());
                                let has_prior_turns = slot.chat.messages.iter().any(|m| {
                                    matches!(
                                        m.role,
                                        crate::chat_composer::ChatMessageRole::User
                                            | crate::chat_composer::ChatMessageRole::Assistant
                                    )
                                });
                                if slot.active_acp_session_id.is_some() || has_prior_turns {
                                    slot.needs_remote_resume = true;
                                }
                            }
                        }

                        if !slot.pending_early_steers.is_empty() {
                            let early = std::mem::take(&mut slot.pending_early_steers);
                            for (fp, dp) in early {
                                slot.queued_prompts.push(QueuedChatPrompt {
                                    id: 0,
                                    full_prompt: fp,
                                    display_prompt: dp,
                                    steer_now: false,
                                    user_bubble_already_rendered: false,
                                });
                            }
                        }
                        slot.thinking_stage = ThinkingStage::Thinking;
                        slot.active_in_flight_turn = None;
                        slot.last_stream_persist_at = None;

                        if let Some(snap) = pending_snap {
                            let summary = diff_timelines(&snap.before_doc, &view.doc);
                            if summary.has_changes() {
                                let next_card_id =
                                    slot.change_cards.iter().map(|c| c.id).max().unwrap_or(0) + 1;
                                let highlight = summary.to_highlight(post_revision_id.clone());
                                slot.change_cards.push(ChangeCardEntry {
                                    id: next_card_id,
                                    anchor_msg_id: slot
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
                                slot.active_highlight_card_id = Some(next_card_id);
                            }
                        }

                        if slot.queued_prompts.is_empty() {
                            None
                        } else {
                            if (outcome_failed || was_steer_interrupt)
                                && slot.active_acp_session_id.is_some()
                            {
                                slot.needs_remote_resume = true;
                            }
                            Some(slot.queued_prompts.remove(0))
                        }
                    } else {
                        None
                    };

                view.sync_project_documents_from_disk(cx);
                view.persist_detached_session_slot(&turn_session_id);

                if let Some(next_q) = next_queued
                    && view.dispatch_detached_queued_prompt(turn_session_id.clone(), next_q, cx)
                {
                    cx.notify();
                    return;
                }

                // Background session is now completely idle and persisted: evict its idle bridge,
                // mark unread dot on its tab, and notify the user subtly.
                let completed_title = view.session_tab_title(&turn_session_id);
                view.chat_ui.detached_sessions.remove(&turn_session_id);
                view.chat_ui
                    .unread_completed_sessions
                    .insert(turn_session_id);
                view.push_toast(
                    1,
                    t!(
                        "chat.tabs.background_completed",
                        title = completed_title.as_str()
                    )
                    .into_owned(),
                );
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

        let header_el = self.render_chat_header(window, cx);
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
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let active_id = self.chat_ui.active_session_id.clone();
        let open_tabs = self.chat_ui.open_tab_ids.clone();
        let open_tabs_len = open_tabs.len();
        let saved_count = self.chat_ui.saved_sessions.len();
        let sessions_open = self.chat_ui.show_session_list;
        let quick_open = self.chat_ui.quick_chat_open;
        let renaming_id = if self.chat_ui.show_session_list {
            None
        } else {
            self.chat_ui.renaming_session_id.clone()
        };
        let wb_entity = cx.entity();

        let mut tab_strip = div()
            .id("chat-session-tabs")
            .track_scroll(&self.chat_ui.tab_strip_scroll)
            .flex_1()
            .min_w_0()
            .h_full()
            .px(theme.spacing.xs)
            .flex()
            .items_center()
            .gap(theme.spacing.xs * 0.5)
            .overflow_x_scroll();

        for (tab_idx, tab_id) in open_tabs.into_iter().enumerate() {
            let is_active = tab_id == active_id;
            let is_tab_busy = self.chat_ui.is_session_busy(&tab_id, self.acp_busy);
            let is_tab_unread = self.chat_ui.is_session_unread(&tab_id);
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

            let tab_group = SharedString::from(format!("chat-tab-group-{tab_id}"));
            let click_tab_id = tab_id.clone();
            let mid_tab_id = tab_id.clone();
            let drop_tab_id = tab_id.clone();
            let rename_tab_id = tab_id.clone();
            let rename_title = title.clone();
            let close_tab_id = tab_id.clone();
            let drag_payload = ChatTabDrag {
                session_id: tab_id.clone(),
                title: title.clone(),
            };
            let tip_label = if is_active {
                format!("{title} · {}", t!("chat.tabs.double_click_rename"))
            } else {
                title.clone()
            };

            let status_dot_color = if is_tab_busy {
                Some(theme.colors.accent)
            } else if is_tab_unread {
                Some(theme.colors.success)
            } else {
                None
            };

            let tab_border = if is_active {
                theme.colors.border.subtle
            } else {
                gpui::transparent_black()
            };
            let focus_border = theme.colors.border.focus;
            let ctx_wb = wb_entity.clone();
            let ctx_theme = theme.clone();
            let ctx_tab_id = tab_id.clone();
            let ctx_title = title.clone();
            let has_tabs_to_right = tab_idx + 1 < open_tabs_len;

            let tab_el = div()
                .id(SharedString::from(format!("chat-tab-{tab_id}")))
                .group(tab_group.clone())
                .flex_shrink_0()
                .h(theme.icons.lg + theme.spacing.xs)
                .px(theme.spacing.sm)
                .rounded(theme.radii.md)
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .bg(if is_active {
                    theme.colors.bg.elevated
                } else {
                    gpui::transparent_black()
                })
                .border_1()
                .border_color(tab_border)
                .cursor_pointer()
                .hover(|s| {
                    s.bg(if is_active {
                        theme.colors.bg.elevated
                    } else {
                        theme.colors.bg.hover
                    })
                })
                .tooltip(move |window, cx| Tooltip::new(tip_label.clone()).build(window, cx))
                .on_mouse_down(
                    MouseButton::Middle,
                    cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                        cx.stop_propagation();
                        this.close_chat_session_tab(&mid_tab_id, Some(window), cx);
                    }),
                )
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
                .on_drag(drag_payload, |drag, _, _, cx| cx.new(|_| drag.clone()))
                .drag_over::<ChatTabDrag>(move |s, _, _, _| s.border_color(focus_border))
                .on_drop(cx.listener(move |this, drag: &ChatTabDrag, _, cx| {
                    this.reorder_chat_session_tab(&drag.session_id, &drop_tab_id, cx);
                }))
                .when_some(status_dot_color, |row, dot_color| {
                    row.child(
                        div()
                            .flex_shrink_0()
                            .w(theme.spacing.xs * 1.5)
                            .h(theme.spacing.xs * 1.5)
                            .rounded(theme.radii.full)
                            .bg(dot_color),
                    )
                })
                .child(
                    div()
                        .max_w(px(SESSION_TAB_MAX_WIDTH_PX))
                        .truncate()
                        .text_size(theme.typography.label)
                        .font_weight(if is_active {
                            gpui::FontWeight::MEDIUM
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
                    div()
                        .id(SharedString::from(format!("chat-tab-close-{tab_id}")))
                        .flex_shrink_0()
                        .w(theme.icons.md)
                        .h(theme.icons.md)
                        .rounded(theme.radii.sm)
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .when(!is_active, |el| {
                            el.opacity(0.0).group_hover(tab_group, |s| s.opacity(1.0))
                        })
                        .tooltip({
                            let tip = t!("chat.tabs.close_tab").into_owned();
                            move |window, cx| Tooltip::new(tip.clone()).build(window, cx)
                        })
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                            cx.stop_propagation();
                            this.close_chat_session_tab(&close_tab_id, Some(window), cx);
                        }))
                        .child(
                            Icon::new(IconName::X)
                                .size(IconSize::Sm)
                                .color(theme.colors.text.tertiary),
                        ),
                )
                .context_menu(move |menu, _window, _cx| {
                    let wb_rename = ctx_wb.clone();
                    let wb_new = ctx_wb.clone();
                    let wb_copy = ctx_wb.clone();
                    let wb_close = ctx_wb.clone();
                    let wb_others = ctx_wb.clone();
                    let wb_right = ctx_wb.clone();
                    let wb_delete = ctx_wb.clone();
                    let sid_rename = ctx_tab_id.clone();
                    let title_rename = ctx_title.clone();
                    let sid_copy = ctx_tab_id.clone();
                    let sid_close = ctx_tab_id.clone();
                    let sid_others = ctx_tab_id.clone();
                    let sid_right = ctx_tab_id.clone();
                    let sid_delete = ctx_tab_id.clone();

                    menu.item(
                        PopupMenuItem::new(t!("chat.tabs.menu_rename").into_owned())
                            .icon(
                                Icon::new(IconName::Pencil)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&ctx_theme),
                            )
                            .on_click(move |_, window, cx| {
                                wb_rename.update(cx, |this, cx| {
                                    if this.chat_ui.active_session_id != sid_rename {
                                        this.switch_to_chat_tab(&sid_rename, cx);
                                    }
                                    this.begin_inline_rename_session(
                                        sid_rename.clone(),
                                        title_rename.clone(),
                                        window,
                                        cx,
                                    );
                                });
                            }),
                    )
                    .item(
                        PopupMenuItem::new(t!("chat.sessions.new_session").into_owned())
                            .icon(
                                Icon::new(IconName::Plus)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&ctx_theme),
                            )
                            .on_click(move |_, window, cx| {
                                wb_new.update(cx, |this, cx| {
                                    this.start_new_chat_session(Some(window), cx);
                                });
                            }),
                    )
                    .item(
                        PopupMenuItem::new(t!("chat.tabs.menu_copy_transcript").into_owned())
                            .icon(
                                Icon::new(IconName::Copy)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&ctx_theme),
                            )
                            .on_click(move |_, _, cx| {
                                wb_copy.update(cx, |this, cx| {
                                    this.copy_session_transcript(&sid_copy, cx);
                                });
                            }),
                    )
                    .separator()
                    .item(
                        PopupMenuItem::new(t!("chat.tabs.close_tab").into_owned()).on_click(
                            move |_, window, cx| {
                                wb_close.update(cx, |this, cx| {
                                    this.close_chat_session_tab(&sid_close, Some(window), cx);
                                });
                            },
                        ),
                    )
                    .item(
                        PopupMenuItem::new(t!("chat.tabs.menu_close_others").into_owned())
                            .disabled(open_tabs_len <= 1)
                            .on_click(move |_, _, cx| {
                                wb_others.update(cx, |this, cx| {
                                    this.close_other_chat_tabs(&sid_others, cx);
                                });
                            }),
                    )
                    .item(
                        PopupMenuItem::new(t!("chat.tabs.menu_close_right").into_owned())
                            .disabled(!has_tabs_to_right)
                            .on_click(move |_, _, cx| {
                                wb_right.update(cx, |this, cx| {
                                    this.close_chat_tabs_to_right(&sid_right, cx);
                                });
                            }),
                    )
                    .separator()
                    .item(
                        PopupMenuItem::new(t!("chat.tabs.menu_delete_session").into_owned())
                            .icon(
                                Icon::new(IconName::Trash)
                                    .size(IconSize::Sm)
                                    .into_gpui_icon(&ctx_theme),
                            )
                            .danger()
                            .on_click(move |_, _, cx| {
                                wb_delete.update(cx, |this, cx| {
                                    this.delete_saved_chat_session(&sid_delete, cx);
                                });
                            }),
                    )
                });

            tab_strip = tab_strip.child(tab_el);
        }

        // `+` button hugs right after the last tab inside the horizontal strip (Arc / Cursor style).
        tab_strip = tab_strip.child(
            div().flex_shrink_0().child(
                IconButton::new("chat-header-new", IconName::Plus)
                    .sm()
                    .tooltip(t!("chat.sessions.new_session").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                        this.chat_ui.confirming_clear_chat = false;
                        this.start_new_chat_session(Some(window), cx);
                    })),
            ),
        );

        let history_tooltip = if saved_count > 0 {
            t!("chat.tabs.history_count_tooltip", count = saved_count).into_owned()
        } else {
            t!("chat.tabs.history_tooltip").into_owned()
        };

        div()
            .id("chat-header")
            .w_full()
            .h(px(SUBHEADER_HEIGHT_PX))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .pr(theme.spacing.xs)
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
                    .child(tab_strip),
            )
            .child(
                div()
                    .id("chat-action-bar")
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs * 0.5)
                    .child(
                        IconButton::new("chat-header-quick-chat", IconName::Zap)
                            .sm()
                            .selected(quick_open)
                            .tooltip(t!("chat.quick.toggle_tooltip").into_owned())
                            .accessibility_label(t!("chat.quick.toggle_label").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.toggle_quick_chat(window, cx);
                            })),
                    )
                    .child(
                        IconButton::new("chat-header-history", IconName::RotateCcwClock)
                            .sm()
                            .selected(sessions_open)
                            .tooltip(history_tooltip)
                            .accessibility_label(t!("chat.tabs.history").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.chat_ui.show_session_list = !this.chat_ui.show_session_list;
                                this.chat_ui.renaming_session_id = None;
                                cx.notify();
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
            "chat.tabs.running_badge",
            "chat.tabs.running_in_background",
            "chat.tabs.menu_rename",
            "chat.tabs.menu_copy_transcript",
            "chat.tabs.menu_close_others",
            "chat.tabs.menu_close_right",
            "chat.tabs.menu_delete_session",
            "chat.tabs.transcript_copied",
            "chat.quote.copy_selection",
            "chat.quote.copy_selection_short",
            "chat.quote.quote_selection",
            "chat.quote.quote_to_chat_short",
            "chat.quote.copy_message",
            "chat.quote.quote_message",
            "chat.quote.quote_code",
            "chat.quote.copied_toast",
            "chat.quote.quoted_toast",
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
            "chat.composer.insert_lossless_tooltip",
            "chat.composer.queue_enter_tooltip",
            "chat.composer.hint_busy",
            "chat.composer.hint_busy_queue",
            "chat.queue.insert_now",
            "chat.queue.interrupt_now",
            "chat.queue.steered_lossless_status",
            "chat.status.auto_resuming_interrupted",
            "chat.status.auto_resume_skipped_limit",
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

    #[test]
    fn interrupted_turn_continuation_prompt_includes_original_and_steers() {
        use super::{
            PersistedInFlightTurn, PersistedQueuedPrompt,
            build_interrupted_turn_continuation_prompt,
        };

        let turn = PersistedInFlightTurn {
            full_prompt: "Trim long pauses and add warm film grain.".into(),
            display_prompt: "Trim long pauses and add warm film grain.".into(),
            injected_steers: vec![
                "Keep intro under 3 seconds".into(),
                "Avoid cutting laughter".into(),
            ],
            queued_followups: vec![PersistedQueuedPrompt {
                full_prompt: "Then add captions".into(),
                display_prompt: "Then add captions".into(),
            }],
            pre_revision_id: Some("rev-4".into()),
            started_at_epoch_sec: 1_700_000_000,
            auto_resume_count: 0,
        };

        let prompt = build_interrupted_turn_continuation_prompt(&turn);
        assert!(prompt.contains("[Viva Auto-Resume]"));
        assert!(prompt.contains("Trim long pauses and add warm film grain."));
        assert!(prompt.contains("1. Keep intro under 3 seconds"));
        assert!(prompt.contains("2. Avoid cutting laughter"));
    }
}
