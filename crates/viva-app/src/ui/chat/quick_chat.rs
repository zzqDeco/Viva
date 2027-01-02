//! Independent strictly read-only Quick Chat collapsible panel (`PermissionMode::ReadOnly`).
//!
//! Dispatches prompts through an isolated [`PersistentAcpBridge`] (`chat_ui.quick_chat_bridge`)
//! and never reuses the main `acp_bridge` or mutates `self.doc`, `self.chat.messages`, or
//! `self.chat_ui.change_cards`.

use anyhow::anyhow;
use gpui::{
    AppContext, ClickEvent, Context, Entity, Focusable, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, ParentElement, ScrollEvent, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::input::{Input, InputEvent, InputState};
use rust_i18n::t;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use viva_acp::AcpStreamEvent;
use viva_render::{CompositorOptions, save_frame_png};

pub use crate::chat_composer::QuickChatMessage;

use crate::chat_composer::{AcpTurnChannels, PersistentAcpBridge, resolve_viva_cli_binary};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, ContextChip, Icon, IconButton,
    IconName, IconSize,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::{VivaWorkbench, preview_dimensions_for_doc};

/// Maximum scrollable height of the collapsible Quick Chat message list.
const QUICK_CHAT_LIST_MAX_HEIGHT_PX: f32 = 210.0;

/// Formats seconds into compact `MM:SS:FF` timecode for Quick Chat prompts and frame chips.
pub fn format_mm_ss_ff(sec: f64, fps: u32) -> String {
    let fps_u64 = fps.max(1) as u64;
    let clamped = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
    let total_frames = (clamped * fps_u64 as f64).floor() as u64;
    let frames = total_frames % fps_u64;
    let total_secs = total_frames / fps_u64;
    let secs = total_secs % 60;
    let mins = total_secs / 60;
    format!("{mins:02}:{secs:02}:{frames:02}")
}

/// Builds the read-only Quick Chat prompt prefix with playhead timecode and optional captured
/// frame PNG path.
pub fn compose_quick_chat_prompt(
    question: &str,
    playhead_sec: f64,
    fps: u32,
    attached_frame: Option<&(PathBuf, f64)>,
) -> String {
    let trimmed = question.trim();
    match attached_frame {
        Some((path, frame_sec)) => {
            let tc = format_mm_ss_ff(*frame_sec, fps);
            format!(
                "[Read-Only Quick Question | Playhead: {tc} | Attached Frame: {}]\n{trimmed}",
                path.display()
            )
        }
        None => {
            let tc = format_mm_ss_ff(playhead_sec, fps);
            format!("[Read-Only Quick Question | Playhead: {tc}]\n{trimmed}")
        }
    }
}

/// Resolves the PNG output path for a Quick Chat captured playhead frame under
/// `<workspace_root>/.viva/captures/quick_frame_<ts>.png`.
pub fn quick_frame_capture_path(workspace_root: &Path, timestamp_ms: u128) -> PathBuf {
    workspace_root
        .join(".viva")
        .join("captures")
        .join(format!("quick_frame_{timestamp_ms}.png"))
}

impl VivaWorkbench {
    /// Toggles the read-only Quick Chat sub-panel and focuses its input when opening.
    pub(crate) fn toggle_quick_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.chat_ui.quick_chat_open = !self.chat_ui.quick_chat_open;
        if self.chat_ui.quick_chat_open {
            let input = self.ensure_quick_chat_input(window, cx);
            let fh = input.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        cx.notify();
    }

    pub(crate) fn ensure_quick_chat_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(existing) = self.chat_ui.quick_chat_input.clone() {
            return existing;
        }
        let placeholder = t!("chat.quick.placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe_in(
            &input,
            window,
            |this, _state, ev: &InputEvent, window, cx| {
                if matches!(ev, InputEvent::PressEnter { .. }) {
                    this.submit_quick_chat(window, cx);
                }
            },
        );
        self.chat_ui.quick_chat_input = Some(input.clone());
        self.chat_ui.quick_chat_input_sub = Some(sub);
        input
    }

    /// Renders the current playhead frame, saves a PNG to
    /// `<workspace.root>/.viva/captures/quick_frame_<ts>.png`, and attaches it to Quick Chat.
    pub(crate) fn capture_quick_chat_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let output_path = quick_frame_capture_path(&self.workspace.root, timestamp_ms);
        if let Some(parent) = output_path.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            self.status_banner =
                t!("chat.quick.frame_capture_failed", error = err.to_string()).into_owned();
            cx.notify();
            return;
        }

        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let frame_sec = self.playhead_sec;
        let frame = self.compositor.render_frame(
            &self.doc,
            frame_sec,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: false,
                project_root: Some(self.workspace.root.clone()),
            },
        );

        match save_frame_png(&frame, &output_path) {
            Ok(()) => {
                let tc = format_mm_ss_ff(frame_sec, self.doc.fps);
                self.chat_ui.quick_chat_attached_frame = Some((output_path, frame_sec));
                self.status_banner = t!("chat.quick.frame_captured", tc = tc.as_str()).into_owned();
                let input = self.ensure_quick_chat_input(window, cx);
                let fh = input.read(cx).focus_handle(cx);
                window.focus(&fh, cx);
            }
            Err(err) => {
                self.status_banner =
                    t!("chat.quick.frame_capture_failed", error = err.to_string()).into_owned();
            }
        }
        cx.notify();
    }

    /// Cancels an active in-flight Quick Chat turn without affecting the main editing session.
    pub(crate) fn cancel_quick_chat_turn(&mut self, cx: &mut Context<Self>) {
        if !self.chat_ui.quick_chat_busy {
            return;
        }
        if let (Some(bridge), Some(handle)) = (
            self.chat_ui.quick_chat_bridge.as_ref(),
            self.chat_ui.quick_chat_cancel.clone(),
        ) {
            bridge.cancel_with_handle(handle);
        }
        cx.notify();
    }

    /// Clears Quick Chat messages and attached frame without touching the main chat thread.
    pub(crate) fn clear_quick_chat(&mut self, cx: &mut Context<Self>) {
        if let (Some(bridge), Some(handle)) = (
            self.chat_ui.quick_chat_bridge.as_ref(),
            self.chat_ui.quick_chat_cancel.take(),
        ) {
            bridge.cancel_with_handle(handle);
        }
        if let Some(bridge) = self.chat_ui.quick_chat_bridge.as_ref() {
            drop(bridge.reset_session());
        }
        self.chat_ui.quick_chat_busy = false;
        self.chat_ui.quick_chat_messages.clear();
        self.chat_ui.quick_chat_attached_frame = None;
        cx.notify();
    }

    /// Dispatches a strictly read-only Quick Chat prompt on the isolated `quick_chat_bridge`.
    /// Never reuses `self.acp_bridge` and never mutates `self.doc`, `self.chat.messages`, or
    /// `self.chat_ui.change_cards`.
    pub(crate) fn submit_quick_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        if self.chat_ui.quick_chat_busy {
            return;
        }

        let raw_text = self
            .chat_ui
            .quick_chat_input
            .as_ref()
            .map(|input| input.read(cx).value().to_string())
            .unwrap_or_default();
        let trimmed = raw_text.trim().to_string();
        let attached_frame = self.chat_ui.quick_chat_attached_frame.clone();

        let question = if !trimmed.is_empty() {
            trimmed
        } else if attached_frame.is_some() {
            t!("chat.quick.default_frame_question").into_owned()
        } else {
            return;
        };

        if let Some(input) = self.chat_ui.quick_chat_input.clone() {
            input.update(cx, |s, cx| {
                s.set_value(String::new(), window, cx);
            });
        }
        self.chat_ui.quick_chat_attached_frame = None;

        let frame_sec = attached_frame.as_ref().map(|(_, sec)| *sec);
        let user_id = self.chat_ui.alloc_quick_msg_id();
        self.chat_ui.quick_chat_messages.push(QuickChatMessage {
            id: user_id,
            is_user: true,
            text: question.clone(),
            frame_sec,
        });

        if self.acp_agents.is_empty() {
            let reply_id = self.chat_ui.alloc_quick_msg_id();
            self.chat_ui.quick_chat_messages.push(QuickChatMessage {
                id: reply_id,
                is_user: false,
                text: t!("chat.status.no_agent_notice").into_owned(),
                frame_sec: None,
            });
            self.chat_ui.pin_quick_chat_to_bottom();
            cx.notify();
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

        let full_prompt = compose_quick_chat_prompt(
            &question,
            self.playhead_sec,
            self.doc.fps,
            attached_frame.as_ref(),
        );

        let bridge = self
            .chat_ui
            .quick_chat_bridge
            .get_or_insert_with(PersistentAcpBridge::new);
        let dispatched =
            match bridge.send_read_only_quick_prompt(agent, project_root, viva_cli, full_prompt) {
                Ok(channels) => channels,
                Err(err) => {
                    let err_id = self.chat_ui.alloc_quick_msg_id();
                    self.chat_ui.quick_chat_messages.push(QuickChatMessage {
                        id: err_id,
                        is_user: false,
                        text: t!("chat.quick.error_prefix", error = err.to_string()).into_owned(),
                        frame_sec: None,
                    });
                    self.chat_ui.pin_quick_chat_to_bottom();
                    cx.notify();
                    return;
                }
            };

        let AcpTurnChannels {
            mut event_rx,
            cancel_handle_rx,
            result_rx,
            connect_abort: _,
        } = dispatched;

        let assistant_id = self.chat_ui.alloc_quick_msg_id();
        self.chat_ui.quick_chat_messages.push(QuickChatMessage {
            id: assistant_id,
            is_user: false,
            text: String::new(),
            frame_sec: None,
        });
        self.chat_ui.quick_chat_busy = true;
        self.chat_ui.quick_chat_cancel = None;
        self.chat_ui.pin_quick_chat_to_bottom();
        cx.notify();

        // Capture live cancel handle for the isolated quick-chat bridge.
        cx.spawn(async move |this, cx| {
            if let Ok(handle) = cancel_handle_rx.await {
                let _ = this.update(cx, |view, cx| {
                    if view.chat_ui.quick_chat_busy {
                        view.chat_ui.quick_chat_cancel = Some(handle);
                        cx.notify();
                    }
                });
            }
        })
        .detach();

        // Stream text tokens strictly into quick_chat_messages (coalescing queued bursts).
        cx.spawn(async move |this, cx| {
            let mut batch = Vec::with_capacity(super::STREAM_EVENT_COALESCE_BATCH_MAX);
            while let Some(first_ev) = event_rx.recv().await {
                super::drain_stream_event_burst(
                    &mut event_rx,
                    first_ev,
                    &mut batch,
                    super::STREAM_EVENT_COALESCE_BATCH_MAX,
                );
                let keep_going = this
                    .update(cx, |view, cx| {
                        let mut any_text = false;
                        if let Some(msg) = view
                            .chat_ui
                            .quick_chat_messages
                            .iter_mut()
                            .find(|m| m.id == assistant_id)
                        {
                            for ev in batch.drain(..) {
                                if let AcpStreamEvent::TextDelta(chunk) = ev {
                                    msg.text.push_str(&chunk);
                                    any_text = true;
                                }
                            }
                        } else {
                            batch.clear();
                        }
                        if any_text {
                            view.chat_ui.follow_quick_chat_bottom_if_pinned();
                            cx.notify();
                        }
                        true
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        // Finalize response without touching `self.doc`, `self.chat`, or `change_cards`.
        cx.spawn(async move |this, cx| {
            let outcome = match result_rx.await {
                Ok(res) => res,
                Err(_) => Err(anyhow!("{}", t!("chat.status.session_channel_closed"))),
            };
            let _ = this.update(cx, |view, cx| {
                view.chat_ui.quick_chat_busy = false;
                view.chat_ui.quick_chat_cancel = None;
                let stopped = t!("chat.quick.stopped").into_owned();
                if let Some(msg) = view
                    .chat_ui
                    .quick_chat_messages
                    .iter_mut()
                    .find(|m| m.id == assistant_id)
                {
                    match outcome {
                        Ok(rep) => {
                            if msg.text.trim().is_empty() {
                                if !rep.reply_text.trim().is_empty() {
                                    msg.text = rep.reply_text;
                                } else if rep.cancelled {
                                    msg.text = stopped;
                                }
                            } else if rep.cancelled {
                                msg.text.push('\n');
                                msg.text.push_str(&stopped);
                            }
                        }
                        Err(err) => {
                            let err_text =
                                t!("chat.quick.error_prefix", error = err.to_string()).into_owned();
                            if msg.text.trim().is_empty() {
                                msg.text = err_text;
                            } else {
                                msg.text.push('\n');
                                msg.text.push_str(&err_text);
                            }
                        }
                    }
                }
                view.chat_ui.follow_quick_chat_bottom_if_pinned();
                cx.notify();
            });
        })
        .detach();
    }

    /// Renders the collapsible read-only Quick Chat sub-panel below the chat header.
    pub(crate) fn render_quick_chat_panel(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let quick_input = self.ensure_quick_chat_input(window, cx);
        let has_messages = !self.chat_ui.quick_chat_messages.is_empty();
        let is_busy = self.chat_ui.quick_chat_busy;
        let fps = self.doc.fps;
        let messages_snapshot = self.chat_ui.quick_chat_messages.clone();
        let attached_frame = self.chat_ui.quick_chat_attached_frame.clone();

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Icon::new(IconName::Zap)
                            .size(IconSize::Sm)
                            .color(theme.colors.accent_text),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(theme.colors.text.primary)
                            .child(t!("chat.quick.title").into_owned()),
                    )
                    .child(
                        Badge::new(t!("chat.quick.readonly_badge").into_owned())
                            .variant(BadgeVariant::Info)
                            .icon(IconName::Lock),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .when(has_messages, |row| {
                        row.child(
                            IconButton::new("quick-chat-clear-btn", IconName::Trash)
                                .sm()
                                .tooltip(t!("chat.quick.clear_tooltip").into_owned())
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.clear_quick_chat(cx);
                                })),
                        )
                    })
                    .child(
                        IconButton::new("quick-chat-close-btn", IconName::X)
                            .sm()
                            .tooltip(t!("common.action.close").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.chat_ui.quick_chat_open = false;
                                cx.notify();
                            })),
                    ),
            );

        let mut msg_list = div()
            .id("quick-chat-scroll")
            .track_scroll(&self.chat_ui.quick_chat_scroll)
            .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                let delta_y = f32::from(event.delta.pixel_delta(window.line_height()).y);
                let offset_y = f32::from(this.chat_ui.quick_chat_scroll.offset().y);
                let max_y = f32::from(this.chat_ui.quick_chat_scroll.max_offset().y);
                let next = super::state::next_sticky_bottom_after_wheel(
                    this.chat_ui.quick_chat_stick_to_bottom,
                    offset_y,
                    max_y,
                    delta_y,
                );
                if next != this.chat_ui.quick_chat_stick_to_bottom {
                    this.chat_ui.quick_chat_stick_to_bottom = next;
                    if next {
                        this.chat_ui.quick_chat_scroll.scroll_to_bottom();
                    }
                    cx.notify();
                }
            }))
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .max_h(px(QUICK_CHAT_LIST_MAX_HEIGHT_PX))
            .overflow_y_scroll();

        if messages_snapshot.is_empty() {
            msg_list = msg_list.child(
                div()
                    .px(theme.spacing.xs)
                    .py(theme.spacing.sm)
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(t!("chat.quick.empty_hint").into_owned()),
            );
        } else {
            let last_id = messages_snapshot.last().map(|m| m.id);
            for msg in &messages_snapshot {
                let streaming_empty =
                    !msg.is_user && is_busy && Some(msg.id) == last_id && msg.text.is_empty();
                msg_list =
                    msg_list.child(render_quick_chat_message(msg, streaming_empty, fps, &theme));
            }
        }

        let attached_chip_row = attached_frame.map(|(_path, sec)| {
            let tc = format_mm_ss_ff(sec, fps);
            let label = t!("chat.quick.frame_chip", tc = tc.as_str()).into_owned();
            let entity = cx.entity();
            div().flex().items_center().gap(theme.spacing.xs).child(
                ContextChip::new("quick-chat-frame-chip", IconName::Camera, label)
                    .variant(BadgeVariant::Accent)
                    .on_remove(move |_window, cx| {
                        entity.update(cx, |this, cx| {
                            this.chat_ui.quick_chat_attached_frame = None;
                            cx.notify();
                        });
                    }),
            )
        });

        let action_btn = if is_busy {
            IconButton::new("quick-chat-stop-btn", IconName::Square)
                .sm()
                .variant(ButtonVariant::Danger)
                .tooltip(t!("chat.composer.stop").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.cancel_quick_chat_turn(cx);
                }))
                .into_any_element()
        } else {
            IconButton::new("quick-chat-send-btn", IconName::ArrowUp)
                .sm()
                .variant(ButtonVariant::Primary)
                .tooltip(t!("chat.composer.send").into_owned())
                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                    this.submit_quick_chat(window, cx);
                }))
                .into_any_element()
        };

        let controls = div()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .when_some(attached_chip_row, |col, chip| col.child(chip))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("quick-chat-analyze-frame")
                            .label(t!("chat.quick.analyze_frame").into_owned())
                            .icon(IconName::Camera)
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .tooltip(t!("chat.quick.analyze_frame_tooltip").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.capture_quick_chat_frame(window, cx);
                            })),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                cx.stop_propagation();
                            })
                            .on_key_down(|ev: &KeyDownEvent, _, cx| {
                                let ks = &ev.keystroke;
                                let mods = ks.modifiers;
                                if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                                    && (ks.key_char.is_none()
                                        || mods.platform
                                        || mods.control
                                        || mods.alt)
                                {
                                    // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                                    // delivers them to the focused `Input`; `handle_stage_key_down` is still
                                    // shielded by `is_any_text_input_focused`.
                                    cx.stop_propagation();
                                }
                            })
                            .child(Input::new(&quick_input)),
                    )
                    .child(action_btn),
            );

        div()
            .id("chat-quick-panel")
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.elevated)
            .border_b_1()
            .border_color(theme.colors.border.strong)
            .child(header)
            .child(msg_list)
            .child(controls)
    }
}

fn render_quick_chat_message(
    msg: &QuickChatMessage,
    streaming_empty: bool,
    fps: u32,
    theme: &VivaTheme,
) -> impl IntoElement {
    let body = if streaming_empty {
        t!("chat.quick.thinking").into_owned()
    } else {
        msg.text.clone()
    };

    if msg.is_user {
        div()
            .flex()
            .flex_col()
            .items_end()
            .gap(theme.spacing.xs)
            .child(
                div()
                    .max_w_5_6()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .rounded(theme.radii.md)
                    .bg(theme.colors.accent_muted)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .when_some(msg.frame_sec, |col, sec| {
                        let tc = format_mm_ss_ff(sec, fps);
                        col.child(
                            Badge::new(t!("chat.quick.frame_chip", tc = tc.as_str()).into_owned())
                                .variant(BadgeVariant::Accent)
                                .icon(IconName::Camera),
                        )
                    })
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .text_color(theme.colors.text.primary)
                            .child(super::selectable_text::SelectableRichText::plain(
                                SharedString::from(format!("quick-chat-msg-text-{}", msg.id)),
                                SharedString::from(body),
                            )),
                    ),
            )
    } else {
        div()
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Icon::new(IconName::Zap)
                            .size(IconSize::Sm)
                            .color(theme.colors.accent_text),
                    )
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(t!("chat.quick.assistant").into_owned()),
                    ),
            )
            .child(
                div()
                    .text_size(theme.typography.label)
                    .text_color(if streaming_empty {
                        theme.colors.text.tertiary
                    } else {
                        theme.colors.text.primary
                    })
                    .child(super::selectable_text::SelectableRichText::plain(
                        SharedString::from(format!("quick-chat-msg-text-{}", msg.id)),
                        SharedString::from(body),
                    )),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_mm_ss_ff_timecode_and_clamps_invalid_values() {
        assert_eq!(format_mm_ss_ff(0.0, 30), "00:00:00");
        assert_eq!(format_mm_ss_ff(-5.0, 30), "00:00:00");
        assert_eq!(format_mm_ss_ff(f64::NAN, 30), "00:00:00");
        assert_eq!(format_mm_ss_ff(72.5, 30), "01:12:15");
        assert_eq!(format_mm_ss_ff(1.25, 24), "00:01:06");
    }

    #[test]
    fn composes_read_only_quick_chat_prompt_with_and_without_frame() {
        let no_frame = compose_quick_chat_prompt("  How is the pacing? ", 15.0, 30, None);
        assert_eq!(
            no_frame,
            "[Read-Only Quick Question | Playhead: 00:15:00]\nHow is the pacing?"
        );

        let frame_path = PathBuf::from("/tmp/proj/.viva/captures/quick_frame_999.png");
        let with_frame =
            compose_quick_chat_prompt("Check white balance", 10.0, 30, Some(&(frame_path, 72.5)));
        assert_eq!(
            with_frame,
            "[Read-Only Quick Question | Playhead: 01:12:15 | Attached Frame: /tmp/proj/.viva/captures/quick_frame_999.png]\nCheck white balance"
        );
    }

    #[test]
    fn resolves_quick_frame_capture_path_inside_viva_captures_dir() {
        let root = Path::new("/tmp/my-viva-project");
        let path = quick_frame_capture_path(root, 1_700_000_000_123);
        assert_eq!(
            path,
            PathBuf::from("/tmp/my-viva-project/.viva/captures/quick_frame_1700000000123.png")
        );
    }
}
