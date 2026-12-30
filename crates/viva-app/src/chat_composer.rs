//! Focusable ACP Chat Composer with Native macOS CJK IME (`EntityInputHandler` +
//! `ElementInputHandler`), Persistent Multi-Turn `AcpPersistentSession` Worker Bridge,
//! Live Cancellation (`⏹ 停止`), and Real-Time Streaming Turn View.

use anyhow::{Result, anyhow};
use gpui::{
    App, Bounds, ClipboardItem, Context, CursorStyle, Element, ElementId, ElementInputHandler,
    Entity, EntityInputHandler, GlobalElementId, InspectorElementId, KeyDownEvent, LayoutId,
    MouseButton, MouseDownEvent, PaintQuad, Pixels, Point, ShapedLine, SharedString, Style,
    TextAlign, TextRun, UTF16Selection, UnderlineStyle, Window, div, fill, point, prelude::*, px,
    relative, rgb, rgba, size,
};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use viva_acp::{
    AcpAgentDescriptor, AcpCancelHandle, AcpPersistentSession, AcpPromptResult, AcpSessionConfig,
    AcpStreamEvent, AcpStudioClient, AcpTurnResult, PermissionMode, load_media_map,
};

use crate::workbench::{VivaWorkbench, action_btn};

/// Resolves the `viva` CLI binary used to inject Viva's embedded `viva mcp` tool server into
/// external ACP agents.
///
/// Probe order:
/// 1. Sibling `viva` binary next to the running `viva-app` executable
/// 2. Workspace `target/release/viva` or `target/debug/viva` (relative to cwd or exe ancestors)
/// 3. `PATH` lookup (equivalent to `which viva`)
/// 4. `~/.cargo/bin/viva` fallback for Finder-launched macOS GUI bundles
pub fn resolve_viva_cli_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let path_env = std::env::var_os("PATH");
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_viva_cli_binary_with_env(
        exe.as_deref(),
        cwd.as_deref(),
        path_env.as_deref(),
        home.as_deref(),
    )
}

pub(crate) fn resolve_viva_cli_binary_with_env(
    current_exe: Option<&Path>,
    cwd: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    // 1. Sibling next to `viva-app`
    if let Some(exe) = current_exe
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("viva");
        if sibling.is_file() {
            return Some(sibling);
        }
    }

    // 2. Cargo build directories relative to cwd or executable ancestors
    let mut base_roots: Vec<&Path> = Vec::new();
    if let Some(c) = cwd {
        base_roots.push(c);
    }
    if let Some(exe) = current_exe {
        for anc in exe.ancestors().take(4) {
            base_roots.push(anc);
        }
    }
    for root in base_roots {
        for rel in ["target/release/viva", "target/debug/viva"] {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    // 3. Standard `PATH` lookup (`which viva`)
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            let cand = dir.join("viva");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    // 4. `~/.cargo/bin/viva` fallback when launched from macOS Finder with minimal PATH
    if let Some(home) = home_dir {
        let cargo_bin = home.join(".cargo").join("bin").join("viva");
        if cargo_bin.is_file() {
            return Some(cargo_bin);
        }
    }

    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatMessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub id: usize,
    pub role: ChatMessageRole,
    pub header: String,
    pub body: String,
    pub streaming: bool,
}

/// Sanitizes single-line chat composer text by collapsing `\r\n`/`\r`/`\n`/`\t` to spaces
/// and stripping non-printable ASCII control characters while preserving all Unicode/CJK/emoji.
fn sanitize_single_line(raw: &str) -> String {
    raw.replace("\r\n", " ")
        .chars()
        .map(|c| match c {
            '\r' | '\n' | '\t' => ' ',
            other => other,
        })
        .filter(|c| !c.is_control())
        .collect()
}

#[derive(Debug, Clone)]
pub struct ChatComposerState {
    pub input_text: String,
    /// Selected byte range in UTF-8 coordinates (`0..=input_text.len()`).
    pub selected_range: Range<usize>,
    pub selection_reversed: bool,
    /// Active macOS/CJK IME preedit underline span in UTF-8 byte coordinates.
    pub marked_range: Option<Range<usize>>,
    /// Painted bounds of the text input element in window coordinates.
    pub last_input_bounds: Option<Bounds<Pixels>>,
    /// Last shaped text line for pixel-accurate cursor/IME candidate anchoring.
    pub last_layout: Option<ShapedLine>,
    /// Last horizontal scroll offset applied inside the single-line input box.
    pub last_scroll_x: Pixels,
    pub messages: Vec<ChatMessage>,
    pub active_stream_msg_id: Option<usize>,
    pub live_tool_activities: Vec<String>,
    next_msg_id: usize,
}

impl ChatComposerState {
    pub fn new(initial_notes: Vec<String>) -> Self {
        let mut state = Self {
            input_text: String::new(),
            selected_range: 0..0,
            selection_reversed: false,
            marked_range: None,
            last_input_bounds: None,
            last_layout: None,
            last_scroll_x: px(0.0),
            messages: Vec::new(),
            active_stream_msg_id: None,
            live_tool_activities: Vec::new(),
            next_msg_id: 1,
        };
        for note in initial_notes {
            state.push_system(note);
        }
        state
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_msg_id;
        self.next_msg_id += 1;
        id
    }

    /// Active caret byte offset in UTF-8 coordinates.
    pub fn cursor_offset(&self) -> usize {
        let raw = if self.selection_reversed {
            self.selected_range.start
        } else {
            self.selected_range.end
        };
        self.clamp_char_boundary(raw)
    }

    fn clamp_char_boundary(&self, byte_offset: usize) -> usize {
        let mut idx = byte_offset.min(self.input_text.len());
        while idx > 0 && !self.input_text.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    fn prev_char_boundary(&self, byte_offset: usize) -> usize {
        let clamped = self.clamp_char_boundary(byte_offset);
        self.input_text[..clamped]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn next_char_boundary(&self, byte_offset: usize) -> usize {
        let clamped = self.clamp_char_boundary(byte_offset);
        self.input_text[clamped..]
            .chars()
            .next()
            .map(|ch| clamped + ch.len_utf8())
            .unwrap_or(self.input_text.len())
    }

    /// Converts a UTF-8 byte offset in `input_text` to a UTF-16 code-unit offset.
    pub fn offset_to_utf16(&self, offset: usize) -> usize {
        let mut utf16_offset = 0;
        let mut utf8_count = 0;
        for ch in self.input_text.chars() {
            if utf8_count >= offset {
                break;
            }
            utf8_count += ch.len_utf8();
            utf16_offset += ch.len_utf16();
        }
        utf16_offset
    }

    /// Converts a UTF-16 code-unit offset in `input_text` to a valid UTF-8 byte offset.
    pub fn offset_from_utf16(&self, offset: usize) -> usize {
        let mut utf8_offset = 0;
        let mut utf16_count = 0;
        for ch in self.input_text.chars() {
            if utf16_count >= offset {
                break;
            }
            utf16_count += ch.len_utf16();
            utf8_offset += ch.len_utf8();
        }
        utf8_offset
    }

    /// Converts a UTF-8 byte range to a UTF-16 code-unit range.
    pub fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        self.offset_to_utf16(range.start)..self.offset_to_utf16(range.end)
    }

    /// Converts a UTF-16 code-unit range to a UTF-8 byte range.
    pub fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        self.offset_from_utf16(range_utf16.start)..self.offset_from_utf16(range_utf16.end)
    }

    pub fn text_length_utf16(&self) -> usize {
        self.input_text.encode_utf16().count()
    }

    pub fn text_for_utf16_range(&self, range_utf16: Range<usize>) -> (Range<usize>, String) {
        let range = self.range_from_utf16(&range_utf16);
        let adjusted = self.range_to_utf16(&range);
        (adjusted, self.input_text[range].to_string())
    }

    pub fn selected_utf16_range(&self) -> Range<usize> {
        self.range_to_utf16(&self.selected_range)
    }

    pub fn set_selected_utf16_range(&mut self, range_utf16: Range<usize>) {
        let range = self.range_from_utf16(&range_utf16);
        let (lo, hi) = if range.start <= range.end {
            (range.start, range.end)
        } else {
            (range.end, range.start)
        };
        self.selected_range = lo..hi;
        self.selection_reversed = false;
    }

    pub fn marked_utf16_range(&self) -> Option<Range<usize>> {
        self.marked_range
            .as_ref()
            .map(|range| self.range_to_utf16(range))
    }

    pub fn unmark_text(&mut self) {
        self.marked_range = None;
    }

    /// Commits text into `range_utf16` (or active `marked_range`, or `selected_range`),
    /// filtering `\r`/`\n` into spaces and clearing any active IME preedit span.
    pub fn replace_text_in_utf16_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
    ) {
        let clean = sanitize_single_line(new_text);
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());

        let start = self.clamp_char_boundary(range.start);
        let end = self.clamp_char_boundary(range.end).max(start);

        self.input_text.replace_range(start..end, &clean);
        let caret = start + clean.len();
        self.selected_range = caret..caret;
        self.selection_reversed = false;
        self.marked_range = None;
    }

    /// Replaces `range_utf16` (or active `marked_range`, or `selected_range`) with IME
    /// preedit text and marks the inserted UTF-8 span in `marked_range`.
    pub fn replace_and_mark_text_in_utf16_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
    ) {
        let clean = sanitize_single_line(new_text);
        let range = range_utf16
            .as_ref()
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());

        let start = self.clamp_char_boundary(range.start);
        let end = self.clamp_char_boundary(range.end).max(start);

        self.input_text.replace_range(start..end, &clean);
        if !clean.is_empty() {
            self.marked_range = Some(start..start + clean.len());
        } else {
            self.marked_range = None;
        }

        let insertion_start_utf16 = self.offset_to_utf16(start);
        let inserted_len_utf16 = clean.encode_utf16().count();
        self.selected_range = new_selected_range_utf16
            .map(|sel| {
                let s = insertion_start_utf16 + sel.start.min(inserted_len_utf16);
                let e = insertion_start_utf16 + sel.end.min(inserted_len_utf16);
                let (lo, hi) = if s <= e { (s, e) } else { (e, s) };
                self.range_from_utf16(&(lo..hi))
            })
            .unwrap_or_else(|| {
                let caret = start + clean.len();
                caret..caret
            });
        self.selection_reversed = false;
    }

    /// Returns `true` only when Enter should submit the chat prompt (never during active IME composition).
    pub fn should_submit_on_enter(&self) -> bool {
        self.marked_range.is_none()
    }

    pub fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
        if self.input_text.is_empty() {
            return 0;
        }
        let (Some(bounds), Some(line)) =
            (self.last_input_bounds.as_ref(), self.last_layout.as_ref())
        else {
            return self.input_text.len();
        };
        if line.text.as_ref() != self.input_text.as_str() {
            return self.input_text.len();
        }
        if position.x <= bounds.left() {
            return 0;
        }
        let rel_x = (position.x - bounds.left() + self.last_scroll_x).max(px(0.0));
        self.clamp_char_boundary(line.closest_index_for_x(rel_x))
    }

    pub fn move_to_byte(&mut self, byte_offset: usize) {
        let clamped = self.clamp_char_boundary(byte_offset);
        self.selected_range = clamped..clamped;
        self.selection_reversed = false;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn insert_str(&mut self, raw: &str) {
        let clean = sanitize_single_line(raw);
        if clean.is_empty() {
            return;
        }
        self.replace_text_in_utf16_range(None, &clean);
    }

    pub fn backspace(&mut self) {
        if !self.selected_range.is_empty() {
            self.replace_text_in_utf16_range(None, "");
            return;
        }
        let cursor = self.cursor_offset();
        if cursor == 0 {
            return;
        }
        let prev = self.prev_char_boundary(cursor);
        self.selected_range = prev..cursor;
        self.selection_reversed = false;
        self.replace_text_in_utf16_range(None, "");
    }

    pub fn delete_forward(&mut self) {
        if !self.selected_range.is_empty() {
            self.replace_text_in_utf16_range(None, "");
            return;
        }
        let cursor = self.cursor_offset();
        if cursor >= self.input_text.len() {
            return;
        }
        let next = self.next_char_boundary(cursor);
        self.selected_range = cursor..next;
        self.selection_reversed = false;
        self.replace_text_in_utf16_range(None, "");
    }

    pub fn move_left(&mut self) {
        if !self.selected_range.is_empty() {
            let start = self.clamp_char_boundary(self.selected_range.start);
            self.move_to_byte(start);
        } else {
            let prev = self.prev_char_boundary(self.cursor_offset());
            self.move_to_byte(prev);
        }
    }

    pub fn move_right(&mut self) {
        if !self.selected_range.is_empty() {
            let end = self.clamp_char_boundary(self.selected_range.end);
            self.move_to_byte(end);
        } else {
            let next = self.next_char_boundary(self.cursor_offset());
            self.move_to_byte(next);
        }
    }

    pub fn move_home(&mut self) {
        self.move_to_byte(0);
    }

    pub fn move_end(&mut self) {
        let len = self.input_text.len();
        self.move_to_byte(len);
    }

    pub fn select_all(&mut self) {
        self.selected_range = 0..self.input_text.len();
        self.selection_reversed = false;
    }

    pub fn selected_or_all_text(&self) -> String {
        if !self.selected_range.is_empty() {
            let s = self.clamp_char_boundary(self.selected_range.start);
            let e = self.clamp_char_boundary(self.selected_range.end).max(s);
            self.input_text[s..e].to_string()
        } else {
            self.input_text.clone()
        }
    }

    pub fn clear_input(&mut self) {
        self.input_text.clear();
        self.selected_range = 0..0;
        self.selection_reversed = false;
        self.marked_range = None;
        self.last_scroll_x = px(0.0);
    }

    pub fn take_prompt(&mut self) -> Option<String> {
        let trimmed = self.input_text.trim().to_string();
        if trimmed.is_empty() {
            return None;
        }
        self.clear_input();
        Some(trimmed)
    }

    #[allow(dead_code)]
    pub fn split_at_cursor(&self) -> (&str, &str) {
        let byte_idx = self.cursor_offset();
        (&self.input_text[..byte_idx], &self.input_text[byte_idx..])
    }

    pub fn clear_messages(&mut self) {
        if let Some(active_id) = self.active_stream_msg_id {
            self.messages.retain(|m| m.id == active_id);
        } else {
            self.messages.clear();
        }
        self.live_tool_activities.clear();
    }

    pub fn push_system(&mut self, body: impl Into<String>) {
        let id = self.alloc_id();
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::System,
            header: "系统".into(),
            body: body.into(),
            streaming: false,
        });
    }

    pub fn push_user(&mut self, agent_id: &str, prompt: &str) {
        let id = self.alloc_id();
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::User,
            header: format!("你 -> [{agent_id}]"),
            body: prompt.to_string(),
            streaming: false,
        });
    }

    pub fn begin_assistant_stream(&mut self, agent_display: &str) {
        let id = self.alloc_id();
        self.live_tool_activities.clear();
        self.active_stream_msg_id = Some(id);
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::Assistant,
            header: format!("{agent_display} (流式响应中...)"),
            body: String::new(),
            streaming: true,
        });
    }

    pub fn apply_stream_event(&mut self, ev: AcpStreamEvent) {
        match ev {
            AcpStreamEvent::AgentConnected { name, version } => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.header = format!("{name} v{version} (流式响应中...)");
                }
            }
            AcpStreamEvent::SessionStarted { session_id } => {
                self.live_tool_activities
                    .push(format!("ACP 持久会话已建立: {session_id}"));
            }
            AcpStreamEvent::TextDelta(chunk) => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.body.push_str(&chunk);
                } else {
                    let id = self.alloc_id();
                    self.active_stream_msg_id = Some(id);
                    self.messages.push(ChatMessage {
                        id,
                        role: ChatMessageRole::Assistant,
                        header: "ACP Agent".into(),
                        body: chunk,
                        streaming: true,
                    });
                }
            }
            AcpStreamEvent::ToolActivity(activity) => {
                let entry = format!("🔧 {activity}");
                if self.live_tool_activities.last() != Some(&entry) {
                    self.live_tool_activities.push(entry);
                }
                let id = self.alloc_id();
                self.messages.push(ChatMessage {
                    id,
                    role: ChatMessageRole::Tool,
                    header: "MCP / 工具活动".into(),
                    body: activity,
                    streaming: false,
                });
            }
        }
    }

    #[allow(dead_code)]
    pub fn finish_assistant_stream(&mut self, rep: &AcpPromptResult) {
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.header = format!(
                "{} v{} · {}",
                rep.agent_name, rep.agent_version, rep.stop_reason
            );
            if msg.body.trim().is_empty() && !rep.reply_text.trim().is_empty() {
                msg.body = rep.reply_text.clone();
            }
            msg.streaming = false;
        } else {
            let id = self.alloc_id();
            self.messages.push(ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: format!("{} v{}", rep.agent_name, rep.agent_version),
                body: rep.reply_text.clone(),
                streaming: false,
            });
        }
        self.active_stream_msg_id = None;
    }

    pub fn finish_assistant_turn(&mut self, rep: &AcpTurnResult) {
        let turn_no = rep.turn_index + 1;
        let status_tag = if rep.cancelled {
            "已停止"
        } else {
            rep.stop_reason.as_str()
        };
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.header = format!(
                "{} v{} · 回合 #{turn_no} · {status_tag}",
                rep.agent_name, rep.agent_version
            );
            if msg.body.trim().is_empty() {
                if !rep.reply_text.trim().is_empty() {
                    msg.body = rep.reply_text.clone();
                } else if rep.cancelled {
                    msg.body = "[已停止生成]".to_string();
                }
            } else if rep.cancelled {
                msg.body.push_str("\n[已停止生成]");
            }
            msg.streaming = false;
        } else {
            let id = self.alloc_id();
            self.messages.push(ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: format!(
                    "{} v{} · 回合 #{turn_no} · {status_tag}",
                    rep.agent_name, rep.agent_version
                ),
                body: if rep.reply_text.trim().is_empty() && rep.cancelled {
                    "[已停止生成]".to_string()
                } else {
                    rep.reply_text.clone()
                },
                streaming: false,
            });
        }
        self.active_stream_msg_id = None;
    }

    pub fn fail_assistant_stream(&mut self, err: &str) {
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.streaming = false;
            if msg.body.is_empty() {
                msg.body = format!("执行异常: {err}");
            } else {
                msg.body.push_str(&format!("\n[异常: {err}]"));
            }
        } else {
            self.push_system(format!("ACP 执行异常: {err}"));
        }
        self.active_stream_msg_id = None;
    }

    fn active_stream_msg_mut(&mut self) -> Option<&mut ChatMessage> {
        let active_id = self.active_stream_msg_id?;
        self.messages.iter_mut().find(|m| m.id == active_id)
    }
}

/// Channels returned for a dispatched turn on [`PersistentAcpBridge`].
pub struct AcpTurnChannels {
    pub event_rx: tokio::sync::mpsc::UnboundedReceiver<AcpStreamEvent>,
    pub cancel_handle_rx: tokio::sync::oneshot::Receiver<AcpCancelHandle>,
    pub result_rx: tokio::sync::oneshot::Receiver<Result<AcpTurnResult>>,
}

/// Request payload dispatched to the background persistent ACP session worker.
pub struct AcpTurnDispatch {
    pub agent: AcpAgentDescriptor,
    pub project_root: PathBuf,
    pub viva_cli: Option<PathBuf>,
    pub prompt: String,
    pub permission_mode: PermissionMode,
    pub event_tx: tokio::sync::mpsc::UnboundedSender<AcpStreamEvent>,
    pub cancel_handle_tx: tokio::sync::oneshot::Sender<AcpCancelHandle>,
    pub result_tx: tokio::sync::oneshot::Sender<Result<AcpTurnResult>>,
}

enum AcpWorkerCommand {
    Prompt(AcpTurnDispatch),
    Reset {
        done_tx: Option<tokio::sync::oneshot::Sender<()>>,
    },
    Shutdown,
}

struct LivePersistentSession {
    agent_id: String,
    project_root: PathBuf,
    session: AcpPersistentSession,
}

/// Background worker owning a dedicated `tokio` runtime thread that keeps one
/// [`AcpPersistentSession`] alive across multiple `prompt_turn` invocations for `(agent.id, project_root)`.
pub struct PersistentAcpBridge {
    cmd_tx: tokio::sync::mpsc::UnboundedSender<AcpWorkerCommand>,
    rt_handle: tokio::runtime::Handle,
    worker_thread: Option<JoinHandle<()>>,
}

impl PersistentAcpBridge {
    pub fn new() -> Self {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel::<AcpWorkerCommand>();
        let (handle_tx, handle_rx) = std::sync::mpsc::channel::<tokio::runtime::Handle>();

        let worker_thread = std::thread::Builder::new()
            .name("viva-acp-session-worker".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("Failed to build persistent ACP tokio runtime");
                let _ = handle_tx.send(rt.handle().clone());

                rt.block_on(async move {
                    let mut live: Option<LivePersistentSession> = None;

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            AcpWorkerCommand::Prompt(dispatch) => {
                                let needs_respawn = match live.as_mut() {
                                    Some(existing) => {
                                        existing.agent_id != dispatch.agent.id
                                            || existing.project_root != dispatch.project_root
                                            || !existing.session.is_alive()
                                    }
                                    None => true,
                                };

                                if needs_respawn {
                                    if let Some(mut old) = live.take() {
                                        let _ = old.session.shutdown().await;
                                    }
                                    let config = AcpSessionConfig::new(
                                        dispatch.agent.clone(),
                                        dispatch.project_root.clone(),
                                    )
                                    .with_viva_cli(dispatch.viva_cli.clone())
                                    .with_permission_mode(dispatch.permission_mode);

                                    let ev_tx_connect = dispatch.event_tx.clone();
                                    match AcpPersistentSession::connect_with_events(config, |ev| {
                                        let _ = ev_tx_connect.send(ev);
                                    })
                                    .await
                                    {
                                        Ok(session) => {
                                            live = Some(LivePersistentSession {
                                                agent_id: dispatch.agent.id.clone(),
                                                project_root: dispatch.project_root.clone(),
                                                session,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = dispatch.result_tx.send(Err(err));
                                            continue;
                                        }
                                    }
                                } else if let Some(existing) = live.as_ref() {
                                    let _ =
                                        dispatch.event_tx.send(AcpStreamEvent::AgentConnected {
                                            name: existing.session.agent_name().to_string(),
                                            version: existing.session.agent_version().to_string(),
                                        });
                                }

                                let Some(active) = live.as_mut() else {
                                    let _ = dispatch
                                        .result_tx
                                        .send(Err(anyhow!("ACP 持久会话未初始化")));
                                    continue;
                                };

                                active.session.set_permission_mode(dispatch.permission_mode);
                                let cancel_handle = active.session.cancel_handle();
                                let _ = dispatch.cancel_handle_tx.send(cancel_handle);

                                let ev_tx_turn = dispatch.event_tx.clone();
                                let turn_res = active
                                    .session
                                    .prompt_turn(&dispatch.prompt, |ev| {
                                        let _ = ev_tx_turn.send(ev);
                                    })
                                    .await;

                                if (turn_res.is_err() || !active.session.is_alive())
                                    && let Some(mut dead) = live.take()
                                {
                                    let _ = dead.session.shutdown().await;
                                }

                                let _ = dispatch.result_tx.send(turn_res);
                            }
                            AcpWorkerCommand::Reset { done_tx } => {
                                if let Some(mut old) = live.take() {
                                    let _ = old.session.shutdown().await;
                                }
                                if let Some(tx) = done_tx {
                                    let _ = tx.send(());
                                }
                            }
                            AcpWorkerCommand::Shutdown => {
                                if let Some(mut old) = live.take() {
                                    let _ = old.session.shutdown().await;
                                }
                                break;
                            }
                        }
                    }
                });
            })
            .expect("Failed to spawn persistent ACP worker thread");

        let rt_handle = handle_rx
            .recv()
            .expect("Persistent ACP worker failed to initialize tokio runtime");

        Self {
            cmd_tx,
            rt_handle,
            worker_thread: Some(worker_thread),
        }
    }

    /// Dispatches a conversational turn to the persistent session worker.
    /// Returns channels for streaming events, the live [`AcpCancelHandle`], and the final turn result.
    pub fn send_prompt(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
        permission_mode: PermissionMode,
    ) -> Result<AcpTurnChannels> {
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_handle_tx, cancel_handle_rx) = tokio::sync::oneshot::channel();
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();

        self.cmd_tx
            .send(AcpWorkerCommand::Prompt(AcpTurnDispatch {
                agent,
                project_root,
                viva_cli,
                prompt,
                permission_mode,
                event_tx,
                cancel_handle_tx,
                result_tx,
            }))
            .map_err(|_| anyhow!("ACP 持久会话后台线程已关闭"))?;

        Ok(AcpTurnChannels {
            event_rx,
            cancel_handle_rx,
            result_rx,
        })
    }

    /// Fires live ACP `session/cancel` + `notifications/cancelled` on the worker's tokio runtime
    /// concurrently while `prompt_turn` is running.
    pub fn cancel_with_handle(&self, handle: AcpCancelHandle) {
        self.rt_handle.spawn(async move {
            let _ = handle.cancel_active_turn().await;
        });
    }

    /// Resets (terminates) the current persistent session so the next turn establishes a fresh `sessionId`.
    pub fn reset_session(&self) -> tokio::sync::oneshot::Receiver<()> {
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let _ = self.cmd_tx.send(AcpWorkerCommand::Reset {
            done_tx: Some(done_tx),
        });
        done_rx
    }
}

impl Default for PersistentAcpBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PersistentAcpBridge {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(AcpWorkerCommand::Shutdown);
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

pub fn effect_search_clamp_char_boundary(text: &str, byte_offset: usize) -> usize {
    let mut idx = byte_offset.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn effect_search_prev_char_boundary(text: &str, byte_offset: usize) -> usize {
    let clamped = effect_search_clamp_char_boundary(text, byte_offset);
    text[..clamped]
        .char_indices()
        .next_back()
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn effect_search_next_char_boundary(text: &str, byte_offset: usize) -> usize {
    let clamped = effect_search_clamp_char_boundary(text, byte_offset);
    text[clamped..]
        .chars()
        .next()
        .map(|ch| clamped + ch.len_utf8())
        .unwrap_or(text.len())
}

pub fn effect_search_offset_to_utf16(text: &str, byte_offset: usize) -> usize {
    let mut utf16_offset = 0;
    let mut utf8_count = 0;
    for ch in text.chars() {
        if utf8_count >= byte_offset {
            break;
        }
        utf8_count += ch.len_utf8();
        utf16_offset += ch.len_utf16();
    }
    utf16_offset
}

pub fn effect_search_offset_from_utf16(text: &str, utf16_offset: usize) -> usize {
    let mut utf8_offset = 0;
    let mut utf16_count = 0;
    for ch in text.chars() {
        if utf16_count >= utf16_offset {
            break;
        }
        utf16_count += ch.len_utf16();
        utf8_offset += ch.len_utf8();
    }
    utf8_offset
}

pub fn effect_search_range_to_utf16(text: &str, range: &Range<usize>) -> Range<usize> {
    effect_search_offset_to_utf16(text, range.start)..effect_search_offset_to_utf16(text, range.end)
}

pub fn effect_search_range_from_utf16(text: &str, range_utf16: &Range<usize>) -> Range<usize> {
    effect_search_offset_from_utf16(text, range_utf16.start)
        ..effect_search_offset_from_utf16(text, range_utf16.end)
}

pub fn effect_search_text_for_utf16_range(
    query: &str,
    range_utf16: Range<usize>,
) -> (Range<usize>, String) {
    let range = effect_search_range_from_utf16(query, &range_utf16);
    let adjusted = effect_search_range_to_utf16(query, &range);
    (adjusted, query[range].to_string())
}

pub fn effect_search_replace_text_in_utf16_range(
    query: &mut String,
    cursor: &mut usize,
    marked_range: &mut Option<Range<usize>>,
    range_utf16: Option<Range<usize>>,
    new_text: &str,
) {
    let clean = sanitize_single_line(new_text);
    let caret_clamped = effect_search_clamp_char_boundary(query, *cursor);
    let range = range_utf16
        .as_ref()
        .map(|r| effect_search_range_from_utf16(query, r))
        .or_else(|| marked_range.clone())
        .unwrap_or(caret_clamped..caret_clamped);

    let start = effect_search_clamp_char_boundary(query, range.start);
    let end = effect_search_clamp_char_boundary(query, range.end).max(start);

    query.replace_range(start..end, &clean);
    *cursor = start + clean.len();
    *marked_range = None;
}

pub fn effect_search_replace_and_mark_text_in_utf16_range(
    query: &mut String,
    cursor: &mut usize,
    marked_range: &mut Option<Range<usize>>,
    range_utf16: Option<Range<usize>>,
    new_text: &str,
    new_selected_range_utf16: Option<Range<usize>>,
) {
    let clean = sanitize_single_line(new_text);
    let caret_clamped = effect_search_clamp_char_boundary(query, *cursor);
    let range = range_utf16
        .as_ref()
        .map(|r| effect_search_range_from_utf16(query, r))
        .or_else(|| marked_range.clone())
        .unwrap_or(caret_clamped..caret_clamped);

    let start = effect_search_clamp_char_boundary(query, range.start);
    let end = effect_search_clamp_char_boundary(query, range.end).max(start);

    query.replace_range(start..end, &clean);
    if !clean.is_empty() {
        *marked_range = Some(start..start + clean.len());
    } else {
        *marked_range = None;
    }

    let insertion_start_utf16 = effect_search_offset_to_utf16(query, start);
    let inserted_len_utf16 = clean.encode_utf16().count();
    *cursor = new_selected_range_utf16
        .map(|sel| {
            let e = insertion_start_utf16 + sel.end.min(inserted_len_utf16);
            effect_search_offset_from_utf16(query, e)
        })
        .unwrap_or(start + clean.len());
}

pub fn effect_search_unmark_text(marked_range: &mut Option<Range<usize>>) {
    *marked_range = None;
}

pub fn effect_search_backspace(
    query: &mut String,
    cursor: &mut usize,
    marked_range: &mut Option<Range<usize>>,
) {
    let c = effect_search_clamp_char_boundary(query, *cursor);
    if c == 0 {
        *cursor = 0;
        return;
    }
    let prev = effect_search_prev_char_boundary(query, c);
    query.replace_range(prev..c, "");
    *cursor = prev;
    *marked_range = None;
}

pub fn effect_search_delete_forward(
    query: &mut String,
    cursor: &mut usize,
    marked_range: &mut Option<Range<usize>>,
) {
    let c = effect_search_clamp_char_boundary(query, *cursor);
    if c >= query.len() {
        *cursor = query.len();
        return;
    }
    let next = effect_search_next_char_boundary(query, c);
    query.replace_range(c..next, "");
    *cursor = c;
    *marked_range = None;
}

pub fn effect_search_move_left(query: &str, cursor: &mut usize) {
    *cursor = effect_search_prev_char_boundary(query, *cursor);
}

pub fn effect_search_move_right(query: &str, cursor: &mut usize) {
    *cursor = effect_search_next_char_boundary(query, *cursor);
}

pub fn effect_search_clear(
    query: &mut String,
    cursor: &mut usize,
    marked_range: &mut Option<Range<usize>>,
) {
    query.clear();
    *cursor = 0;
    *marked_range = None;
}

pub fn effect_search_index_for_mouse_position(
    query: &str,
    last_bounds: Option<Bounds<Pixels>>,
    last_layout: Option<&ShapedLine>,
    last_scroll_x: Pixels,
    position: Point<Pixels>,
) -> usize {
    if query.is_empty() {
        return 0;
    }
    let (Some(bounds), Some(line)) = (last_bounds, last_layout) else {
        return query.len();
    };
    if line.text.as_ref() != query {
        return query.len();
    }
    if position.x <= bounds.left() {
        return 0;
    }
    let rel_x = (position.x - bounds.left() + last_scroll_x).max(px(0.0));
    effect_search_clamp_char_boundary(query, line.closest_index_for_x(rel_x))
}

impl EntityInputHandler for VivaWorkbench {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        adjusted_range: &mut Option<Range<usize>>,
        window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let (adjusted, text) = if self.effect_search_focus_handle.is_focused(window) {
            effect_search_text_for_utf16_range(&self.effect_search_query, range_utf16)
        } else {
            self.chat.text_for_utf16_range(range_utf16)
        };
        adjusted_range.replace(adjusted);
        Some(text)
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        if self.effect_search_focus_handle.is_focused(window) {
            let clamped = effect_search_clamp_char_boundary(
                &self.effect_search_query,
                self.effect_search_cursor,
            );
            let utf16_caret = effect_search_offset_to_utf16(&self.effect_search_query, clamped);
            return Some(UTF16Selection {
                range: utf16_caret..utf16_caret,
                reversed: false,
            });
        }
        Some(UTF16Selection {
            range: self.chat.selected_utf16_range(),
            reversed: self.chat.selection_reversed,
        })
    }

    fn set_selected_text_range(
        &mut self,
        range_utf16: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.effect_search_focus_handle.is_focused(window) {
            self.effect_search_cursor =
                effect_search_offset_from_utf16(&self.effect_search_query, range_utf16.end);
            window.notify_text_selection_changed(&self.effect_search_focus_handle);
            cx.notify();
            return;
        }
        self.chat.set_selected_utf16_range(range_utf16);
        window.notify_text_selection_changed(&self.chat_focus_handle);
        cx.notify();
    }

    fn text_length_utf16(&mut self, window: &mut Window, _cx: &mut Context<Self>) -> Option<usize> {
        if self.effect_search_focus_handle.is_focused(window) {
            return Some(self.effect_search_query.encode_utf16().count());
        }
        Some(self.chat.text_length_utf16())
    }

    fn marked_text_range(
        &self,
        window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        if self.effect_search_focus_handle.is_focused(window) {
            return self
                .effect_search_marked_range
                .as_ref()
                .map(|r| effect_search_range_to_utf16(&self.effect_search_query, r));
        }
        self.chat.marked_utf16_range()
    }

    fn unmark_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.effect_search_focus_handle.is_focused(window) {
            effect_search_unmark_text(&mut self.effect_search_marked_range);
            window.notify_text_input_changed(&self.effect_search_focus_handle);
            cx.notify();
            return;
        }
        self.chat.unmark_text();
        window.notify_text_input_changed(&self.chat_focus_handle);
        cx.notify();
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.effect_search_focus_handle.is_focused(window) {
            effect_search_replace_text_in_utf16_range(
                &mut self.effect_search_query,
                &mut self.effect_search_cursor,
                &mut self.effect_search_marked_range,
                range_utf16,
                text,
            );
            window.notify_text_input_changed(&self.effect_search_focus_handle);
            cx.notify();
            return;
        }
        self.chat.replace_text_in_utf16_range(range_utf16, text);
        window.notify_text_input_changed(&self.chat_focus_handle);
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.effect_search_focus_handle.is_focused(window) {
            effect_search_replace_and_mark_text_in_utf16_range(
                &mut self.effect_search_query,
                &mut self.effect_search_cursor,
                &mut self.effect_search_marked_range,
                range_utf16,
                new_text,
                new_selected_range,
            );
            window.notify_text_input_changed(&self.effect_search_focus_handle);
            cx.notify();
            return;
        }
        self.chat
            .replace_and_mark_text_in_utf16_range(range_utf16, new_text, new_selected_range);
        window.notify_text_input_changed(&self.chat_focus_handle);
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        element_bounds: Bounds<Pixels>,
        window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let max_w = element_bounds.size.width.max(px(1.0));
        if self.effect_search_focus_handle.is_focused(window) {
            let range = effect_search_range_from_utf16(&self.effect_search_query, &range_utf16);
            if let Some(last_layout) = self.effect_search_last_layout.as_ref()
                && last_layout.text.as_ref() == self.effect_search_query.as_str()
            {
                let x0 = (last_layout.x_for_index(range.start) - self.effect_search_last_scroll_x)
                    .clamp(px(0.0), max_w);
                let x1 = (last_layout.x_for_index(range.end) - self.effect_search_last_scroll_x)
                    .clamp(x0, max_w);
                return Some(Bounds::from_corners(
                    point(element_bounds.left() + x0, element_bounds.top()),
                    point(
                        (element_bounds.left() + x1.max(x0 + px(1.0))).min(element_bounds.right()),
                        element_bounds.bottom(),
                    ),
                ));
            }
            let prefix_end =
                effect_search_clamp_char_boundary(&self.effect_search_query, range.start);
            let approx_px: f32 = self.effect_search_query[..prefix_end]
                .chars()
                .map(|c| if c.is_ascii() { 7.0_f32 } else { 13.0_f32 })
                .sum();
            let x0 = px((approx_px - f32::from(self.effect_search_last_scroll_x))
                .clamp(0.0, f32::from(max_w)));
            return Some(Bounds::from_corners(
                point(element_bounds.left() + x0, element_bounds.top()),
                point(
                    (element_bounds.left() + x0 + px(1.0)).min(element_bounds.right()),
                    element_bounds.bottom(),
                ),
            ));
        }

        let range = self.chat.range_from_utf16(&range_utf16);

        if let Some(last_layout) = self.chat.last_layout.as_ref()
            && last_layout.text.as_ref() == self.chat.input_text.as_str()
        {
            let x0 = (last_layout.x_for_index(range.start) - self.chat.last_scroll_x)
                .clamp(px(0.0), max_w);
            let x1 =
                (last_layout.x_for_index(range.end) - self.chat.last_scroll_x).clamp(x0, max_w);
            return Some(Bounds::from_corners(
                point(element_bounds.left() + x0, element_bounds.top()),
                point(
                    (element_bounds.left() + x1.max(x0 + px(1.0))).min(element_bounds.right()),
                    element_bounds.bottom(),
                ),
            ));
        }

        // Immediate fallback right after IME preedit mutation (before next frame's prepaint)
        // so the macOS Chinese candidate popup always stays anchored directly below the cursor.
        let prefix_end = self.chat.clamp_char_boundary(range.start);
        let approx_px: f32 = self.chat.input_text[..prefix_end]
            .chars()
            .map(|c| if c.is_ascii() { 7.0_f32 } else { 13.0_f32 })
            .sum();
        let x0 = px((approx_px - f32::from(self.chat.last_scroll_x)).clamp(0.0, f32::from(max_w)));
        Some(Bounds::from_corners(
            point(element_bounds.left() + x0, element_bounds.top()),
            point(
                (element_bounds.left() + x0 + px(1.0)).min(element_bounds.right()),
                element_bounds.bottom(),
            ),
        ))
    }

    fn selection_bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        element_bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Bounds<Pixels>> {
        self.bounds_for_range(range_utf16, element_bounds, window, cx)
            .into_iter()
            .collect()
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        if self.effect_search_focus_handle.is_focused(window) {
            let line_point = self.effect_search_last_bounds?.localize(&point)?;
            let last_layout = self.effect_search_last_layout.as_ref()?;
            if last_layout.text.as_ref() != self.effect_search_query.as_str() {
                return None;
            }
            let utf8_index =
                last_layout.closest_index_for_x(line_point.x + self.effect_search_last_scroll_x);
            return Some(effect_search_offset_to_utf16(
                &self.effect_search_query,
                utf8_index,
            ));
        }
        let line_point = self.chat.last_input_bounds?.localize(&point)?;
        let last_layout = self.chat.last_layout.as_ref()?;
        if last_layout.text.as_ref() != self.chat.input_text.as_str() {
            return None;
        }
        let utf8_index = last_layout.closest_index_for_x(line_point.x + self.chat.last_scroll_x);
        Some(self.chat.offset_to_utf16(utf8_index))
    }
}

struct ChatInputElement {
    workbench: Entity<VivaWorkbench>,
}

struct ChatInputPrepaintState {
    line: Option<ShapedLine>,
    cursor: Option<PaintQuad>,
    selection: Option<PaintQuad>,
    scroll_x: Pixels,
    is_placeholder: bool,
}

impl Element for ChatInputElement {
    type RequestLayoutState = ();
    type PrepaintState = ChatInputPrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        style.size.height = window.line_height().max(px(20.0)).into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let view = self.workbench.read(cx);
        let chat_focused = view.chat_focus_handle.is_focused(window);
        let content = view.chat.input_text.clone();
        let selected_range = view.chat.selected_range.clone();
        let marked_range = view.chat.marked_range.clone();
        let cursor_idx = view.chat.cursor_offset();
        let prev_scroll_x = view.chat.last_scroll_x;
        let style = window.text_style();
        let font_size = style.font_size.to_pixels(window.rem_size());

        let is_placeholder = content.is_empty();
        let (display_text, text_color) = if is_placeholder {
            let ph = if chat_focused {
                "输入剪辑指令 (支持中文拼音 IME · Enter 发送 · Esc 返回)"
            } else {
                "点击此处输入剪辑指令 (支持中文 IME / ⌘V / Enter 发送)"
            };
            (SharedString::from(ph), rgb(0x64748B).into())
        } else {
            (SharedString::from(content), rgb(0xF8FAFC).into())
        };

        let base_run = TextRun {
            len: display_text.len(),
            font: style.font(),
            color: text_color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };

        let runs = if !is_placeholder
            && let Some(mr) = marked_range
            && mr.start < mr.end
            && mr.end <= display_text.len()
        {
            vec![
                TextRun {
                    len: mr.start,
                    ..base_run.clone()
                },
                TextRun {
                    len: mr.end - mr.start,
                    background_color: Some(rgba(0x38BDF824).into()),
                    underline: Some(UnderlineStyle {
                        color: Some(rgb(0x38BDF8).into()),
                        thickness: px(1.5),
                        wavy: false,
                    }),
                    ..base_run.clone()
                },
                TextRun {
                    len: display_text.len() - mr.end,
                    ..base_run
                },
            ]
            .into_iter()
            .filter(|r| r.len > 0)
            .collect()
        } else {
            vec![base_run]
        };

        let line = window
            .text_system()
            .shape_line(display_text, font_size, &runs, None);

        let cursor_raw_x = if is_placeholder {
            px(0.0)
        } else {
            line.x_for_index(cursor_idx)
        };

        let visible_w = (bounds.size.width - px(4.0)).max(px(1.0));
        let mut scroll_x = if is_placeholder {
            px(0.0)
        } else {
            prev_scroll_x.max(px(0.0))
        };
        if !is_placeholder {
            if cursor_raw_x - scroll_x > visible_w {
                scroll_x = cursor_raw_x - visible_w;
            } else if cursor_raw_x < scroll_x {
                scroll_x = cursor_raw_x;
            }
            let max_scroll = (line.width - visible_w).max(px(0.0));
            scroll_x = scroll_x.clamp(px(0.0), max_scroll);
        }

        let (selection, cursor) = if !is_placeholder && !selected_range.is_empty() {
            let sel_start_x = (line.x_for_index(selected_range.start) - scroll_x)
                .clamp(px(0.0), bounds.size.width);
            let sel_end_x = (line.x_for_index(selected_range.end) - scroll_x)
                .clamp(sel_start_x, bounds.size.width);
            (
                Some(fill(
                    Bounds::from_corners(
                        point(bounds.left() + sel_start_x, bounds.top()),
                        point(bounds.left() + sel_end_x, bounds.bottom()),
                    ),
                    rgba(0x38BDF844),
                )),
                None,
            )
        } else {
            let caret_x = (cursor_raw_x - scroll_x).clamp(px(0.0), bounds.size.width);
            (
                None,
                Some(fill(
                    Bounds::new(
                        point(bounds.left() + caret_x, bounds.top() + px(1.0)),
                        size(px(1.5), (bounds.size.height - px(2.0)).max(px(12.0))),
                    ),
                    rgb(0x38BDF8),
                )),
            )
        };

        ChatInputPrepaintState {
            line: Some(line),
            cursor,
            selection,
            scroll_x,
            is_placeholder,
        }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let chat_focus_handle = self.workbench.read(cx).chat_focus_handle.clone();
        window.handle_input(
            &chat_focus_handle,
            ElementInputHandler::new(bounds, self.workbench.clone()),
            cx,
        );

        if let Some(selection) = prepaint.selection.take() {
            window.paint_quad(selection);
        }

        if let Some(line) = prepaint.line.take() {
            let text_origin = point(bounds.origin.x - prepaint.scroll_x, bounds.origin.y);
            let line_height = bounds.size.height.max(window.line_height());
            let _ =
                line.paint_background(text_origin, line_height, TextAlign::Left, None, window, cx);
            let _ = line.paint(text_origin, line_height, TextAlign::Left, None, window, cx);

            if chat_focus_handle.is_focused(window)
                && let Some(cursor) = prepaint.cursor.take()
            {
                window.paint_quad(cursor);
            }

            let is_placeholder = prepaint.is_placeholder;
            let scroll_x = prepaint.scroll_x;
            self.workbench.update(cx, |view, _cx| {
                view.chat.last_input_bounds = Some(bounds);
                view.chat.last_scroll_x = scroll_x;
                view.chat.last_layout = if is_placeholder { None } else { Some(line) };
            });
        } else {
            self.workbench.update(cx, |view, _cx| {
                view.chat.last_input_bounds = Some(bounds);
            });
        }
    }
}

impl VivaWorkbench {
    pub(crate) fn handle_chat_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ks = &event.keystroke;
        let mods = ks.modifiers;
        let key = ks.key.as_str();
        let composing = self.chat.marked_range.is_some();

        // Escape blurs the chat input back to NLE shortcuts only when not composing CJK IME preedit
        if key == "escape" && !composing {
            window.focus(&self.focus_handle, cx);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+V paste from macOS clipboard via EntityInputHandler
        if mods.platform && key == "v" {
            if let Some(item) = cx.read_from_clipboard()
                && let Some(text) = item.text()
            {
                self.replace_text_in_range(None, &text, window, cx);
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+C copy selection (or full draft when selection is empty)
        if mods.platform && key == "c" {
            let copied = self.chat.selected_or_all_text();
            if !copied.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(copied));
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+X cut selection (or full draft when selection is empty)
        if mods.platform && key == "x" {
            let copied = self.chat.selected_or_all_text();
            if !copied.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(copied));
                if self.chat.selected_range.is_empty() {
                    self.chat.clear_input();
                    window.notify_text_input_changed(&self.chat_focus_handle);
                    cx.notify();
                } else {
                    self.replace_text_in_range(None, "", window, cx);
                }
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+A select all
        if mods.platform && key == "a" && !composing {
            self.chat.select_all();
            window.notify_text_selection_changed(&self.chat_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+Backspace clears the composer buffer
        if mods.platform && key == "backspace" {
            self.chat.clear_input();
            window.notify_text_input_changed(&self.chat_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+Left / Cmd+Right jump to start/end when not composing
        if mods.platform && key == "left" && !composing {
            self.chat.move_home();
            window.notify_text_selection_changed(&self.chat_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if mods.platform && key == "right" && !composing {
            self.chat.move_end();
            window.notify_text_selection_changed(&self.chat_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Enter submits ONLY when marked_range is None so IME preedit commits instead of submitting
        if key == "enter" && !mods.platform && !mods.control && self.chat.should_submit_on_enter() {
            self.submit_chat_input(window, cx);
            cx.stop_propagation();
            return;
        }

        // Navigation & deletion keys ONLY when no IME composition is active
        if !composing && !mods.platform && !mods.control && !mods.alt {
            match key {
                "backspace" => {
                    self.chat.backspace();
                    window.notify_text_input_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "delete" => {
                    self.chat.delete_forward();
                    window.notify_text_input_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "left" => {
                    self.chat.move_left();
                    window.notify_text_selection_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "right" => {
                    self.chat.move_right();
                    window.notify_text_selection_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "home" => {
                    self.chat.move_home();
                    window.notify_text_selection_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "end" => {
                    self.chat.move_end();
                    window.notify_text_selection_changed(&self.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                _ => {}
            }
        }

        // Deliberately do NOT call cx.stop_propagation() for regular printable or IME keys:
        // `handle_stage_key_down` ignores all keys while `chat_focus_handle` is focused, so GPUI
        // routes these keystrokes directly to macOS `NSTextInputClient` -> `EntityInputHandler`
        // (`replace_text_in_range` / `replace_and_mark_text_in_range`) with zero double-insertion.
    }

    pub(crate) fn submit_chat_input(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.chat.unmark_text();
        let Some(prompt) = self.chat.take_prompt() else {
            return;
        };
        window.notify_text_input_changed(&self.chat_focus_handle);
        if self.acp_agents.is_empty() {
            self.chat.push_user("local", &prompt);
            self.chat.push_system(
                "未在本机 PATH 检测到外部 ACP Agent（如 fx / opencode / cursor-agent），无法派发远程会话。",
            );
            self.status_banner = "未检测到可用 ACP Agent".into();
            cx.notify();
            return;
        }
        self.dispatch_acp_prompt(prompt, cx);
    }

    pub(crate) fn probe_selected_acp_agent(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        self.acp_busy = true;
        self.chat.push_system(format!(
            "正在通过 ACP v1 握手连接 {} ...",
            agent.display_name
        ));
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async {
                        let client = AcpStudioClient::new(agent, None);
                        client.probe_handshake().await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                match res {
                    Ok((name, ver)) => {
                        let msg = format!("ACP 握手成功: {name} v{ver} (protocolVersion=1)");
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        view.chat.push_system(format!("ACP 握手失败: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn cancel_active_acp_turn(&mut self, cx: &mut Context<Self>) {
        if !self.acp_busy {
            return;
        }
        if let Some(handle) = self.active_cancel_handle.clone() {
            self.acp_bridge.cancel_with_handle(handle);
            self.status_banner = "已发送 ACP session/cancel，正在停止当前回合...".into();
            self.chat
                .push_system("已请求停止当前 ACP 生成回合 (session/cancel)");
        } else {
            self.status_banner = "正在等待会话建立以便取消...".into();
        }
        cx.notify();
    }

    pub(crate) fn reset_acp_session(&mut self, cx: &mut Context<Self>) {
        if let Some(handle) = self.active_cancel_handle.take() {
            self.acp_bridge.cancel_with_handle(handle);
        }
        drop(self.acp_bridge.reset_session());
        self.active_acp_session_id = None;
        self.acp_busy = false;
        self.chat
            .push_system("已重置 ACP 持久会话，下次发送指令将开启全新 sessionId。");
        self.status_banner = "已重置 ACP 持久会话".into();
        cx.notify();
    }

    pub(crate) fn toggle_acp_permission_mode(&mut self, cx: &mut Context<Self>) {
        self.acp_permission_mode = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => PermissionMode::ReadOnly,
            PermissionMode::ReadOnly => PermissionMode::AutoApproveWorkspace,
        };
        let label = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => "🔓 工作区读写 (允许 ACP 编辑当前项目)",
            PermissionMode::ReadOnly => "🔒 只读审片 (禁止 ACP 写入项目文件)",
        };
        self.status_banner = format!("ACP 权限模式已切换为: {label}");
        self.chat
            .push_system(format!("已切换 ACP 权限模式：{label}"));
        cx.notify();
    }

    pub(crate) fn dispatch_acp_prompt(&mut self, prompt: String, cx: &mut Context<Self>) {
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

        let dispatched = match self.acp_bridge.send_prompt(
            agent.clone(),
            project_root,
            viva_cli,
            prompt.clone(),
            self.acp_permission_mode,
        ) {
            Ok(channels) => channels,
            Err(err) => {
                self.chat
                    .push_system(format!("派发持久 ACP 会话失败: {err}"));
                self.status_banner = format!("ACP 派发失败: {err}");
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
        self.chat.push_user(&agent.id, &prompt);
        self.chat.begin_assistant_stream(&agent.display_name);
        self.status_banner = format!("ACP [{}] 正在流式处理指令...", agent.display_name);
        cx.notify();

        // Capture the live AcpCancelHandle as soon as the session is ready for this turn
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

        // Real-time UI stream consumer: wakes immediately on each TextDelta / ToolActivity
        cx.spawn(async move |this, cx| {
            while let Some(ev) = event_rx.recv().await {
                let keep_going = this
                    .update(cx, |view, cx| {
                        match &ev {
                            AcpStreamEvent::ToolActivity(act) => {
                                view.status_banner = format!("ACP 工具调用: {act}");
                            }
                            AcpStreamEvent::SessionStarted { session_id } => {
                                view.active_acp_session_id = Some(session_id.clone());
                            }
                            _ => {}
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

        // Completion consumer: syncs both Timeline HTML and `.viva/media-map.json`
        cx.spawn(async move |this, cx| {
            let outcome = match result_rx.await {
                Ok(res) => res,
                Err(_) => Err(anyhow!("ACP 持久会话通道已断开")),
            };

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                view.active_cancel_handle = None;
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
                        view.revision_cursor = view
                            .workspace
                            .list_revisions()
                            .ok()
                            .and_then(|r| r.len().checked_sub(1));
                        view.last_param_edit = None;
                        view.media_map = load_media_map(&view.workspace.root);
                        view.sync_current_revision_media_map_snapshot();
                        view.refresh_missing_waveforms(cx);
                        view.chat.finish_assistant_turn(&rep);
                        view.status_banner = if rep.cancelled {
                            format!(
                                "ACP 回合 #{} 已停止 · 持久会话 {} 保持活跃",
                                rep.turn_index + 1,
                                rep.session_id
                            )
                        } else {
                            format!(
                                "ACP 回合 #{} 完成 ({}) · 时间线与 MediaMap 已同步",
                                rep.turn_index + 1,
                                rep.stop_reason
                            )
                        };
                    }
                    Err(e) => {
                        view.chat.fail_assistant_stream(&e.to_string());
                        view.status_banner = format!("ACP 执行异常: {e}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn render_acp_chat_panel(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let chat_focused = self.chat_focus_handle.is_focused(window);
        let composing = self.chat.marked_range.is_some();

        let mut agent_pills = div().flex().flex_wrap().gap_1();
        for (idx, a) in self.acp_agents.iter().enumerate() {
            let active = idx == self.selected_acp_idx;
            agent_pills = agent_pills.child(
                div()
                    .id(SharedString::from(format!("acp-agent-{idx}")))
                    .px_2()
                    .py_0p5()
                    .rounded_sm()
                    .cursor_pointer()
                    .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                    .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                    .text_xs()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            if this.acp_busy {
                                this.status_banner =
                                    "⏳ 当前 ACP 回合正在生成中，请先停止后再切换 Agent".into();
                                cx.stop_propagation();
                                cx.notify();
                                return;
                            }
                            if this.selected_acp_idx != idx {
                                this.selected_acp_idx = idx;
                                this.reset_acp_session(cx);
                            }
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .child(SharedString::from(a.display_name.clone())),
            );
        }

        let mut message_list = div().flex().flex_col().gap_1p5();
        for msg in self.chat.messages.iter().rev().take(200).rev() {
            let (bg_hex, border_hex, header_color) = match msg.role {
                ChatMessageRole::User => (0x0F2942, 0x0369A1, 0x7DD3FC),
                ChatMessageRole::Assistant => (
                    0x121928,
                    if msg.streaming { 0x38BDF8 } else { 0x1E293B },
                    0x34D399,
                ),
                ChatMessageRole::Tool => (0x1C1917, 0x78350F, 0xFBBF24),
                ChatMessageRole::System => (0x121723, 0x1E293B, 0x94A3B8),
            };
            let display_body = if msg.body.is_empty() && msg.streaming {
                "正在等待 ACP 流式输出...".to_string()
            } else {
                msg.body.clone()
            };
            message_list = message_list.child(
                div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(bg_hex))
                    .border_1()
                    .border_color(rgb(border_hex))
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(header_color))
                            .child(SharedString::from(msg.header.clone())),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xE2E8F0))
                            .child(SharedString::from(display_body)),
                    ),
            );
        }

        // Native macOS IME-enabled single-line composer backed by EntityInputHandler + ChatInputElement
        let composer_box = div()
            .id("acp-chat-input")
            .key_context("ChatComposer")
            .track_focus(&self.chat_focus_handle)
            .flex_1()
            .min_h(px(34.0))
            .px_2p5()
            .py_1p5()
            .overflow_hidden()
            .rounded_md()
            .cursor(CursorStyle::IBeam)
            .text_xs()
            .line_height(px(20.0))
            .bg(rgb(if chat_focused { 0x0B1526 } else { 0x111827 }))
            .border_1()
            .border_color(rgb(if composing {
                0xF59E0B
            } else if chat_focused {
                0x38BDF8
            } else {
                0x334155
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    window.focus(&this.chat_focus_handle, cx);
                    window.request_virtual_keyboard();
                    let clicked_offset = this.chat.index_for_mouse_position(event.position);
                    this.chat.move_to_byte(clicked_offset);
                    window.notify_text_selection_changed(&this.chat_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_chat_key_down(event, window, cx);
            }))
            .child(ChatInputElement {
                workbench: cx.entity(),
            });

        let send_btn = div()
            .id("btn-acp-send")
            .px_2p5()
            .py_1p5()
            .rounded_md()
            .cursor_pointer()
            .bg(rgb(if self.acp_busy { 0x334155 } else { 0x0284C7 }))
            .hover(|s| s.opacity(0.88))
            .text_xs()
            .text_color(rgb(0xFFFFFF))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    window.focus(&this.chat_focus_handle, cx);
                    this.submit_chat_input(window, cx);
                    cx.stop_propagation();
                }),
            )
            .child(if self.acp_busy { "…" } else { "发送 ↵" });

        let mut composer_row = div()
            .flex()
            .items_center()
            .gap_1p5()
            .child(composer_box)
            .child(send_btn);

        if self.acp_busy {
            composer_row = composer_row.child(
                div()
                    .id("btn-acp-stop")
                    .px_2p5()
                    .py_1p5()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(0xB91C1C))
                    .hover(|s| s.bg(rgb(0xDC2626)))
                    .text_xs()
                    .text_color(rgb(0xFFFFFF))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.cancel_active_acp_turn(cx);
                            cx.stop_propagation();
                        }),
                    )
                    .child("⏹ 停止"),
            );
        }

        let header_title = if composing {
            "ACP AI 剪辑师 · IME 组词中 (Enter 上屏)".to_string()
        } else if let Some(ref sid) = self.active_acp_session_id {
            let short: String = sid.chars().take(12).collect();
            format!("ACP 持久会话 · {short}")
        } else if chat_focused {
            "ACP AI 剪辑师 · 输入已聚焦 (Esc 返回)".to_string()
        } else {
            "ACP AI 剪辑师 (多轮持久会话)".to_string()
        };

        let (perm_label, perm_bg, perm_fg) = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => ("🔓 工作区读写", 0x065F46, 0xECFDF5),
            PermissionMode::ReadOnly => ("🔒 只读审片", 0x92400E, 0xFEF3C7),
        };

        let perm_badge = div()
            .id("btn-acp-perm-mode")
            .px_2()
            .py_0p5()
            .rounded_sm()
            .cursor_pointer()
            .bg(rgb(perm_bg))
            .hover(|s| s.opacity(0.88))
            .text_xs()
            .text_color(rgb(perm_fg))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                    this.toggle_acp_permission_mode(cx);
                    cx.stop_propagation();
                }),
            )
            .child(perm_label);

        let mut panel = div()
            .flex_1()
            .min_h(px(220.0))
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_1()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_xs()
                            .text_color(rgb(0x38BDF8))
                            .child(SharedString::from(header_title)),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(action_btn(
                                "btn-acp-clear",
                                "清空",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.chat.clear_messages();
                                    this.status_banner = "已清空 ACP 对话记录".into();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "btn-acp-reset",
                                "↻ 新会话",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.reset_acp_session(cx);
                                }),
                            ))
                            .child(action_btn(
                                "btn-acp-probe",
                                if self.acp_busy {
                                    "通信中..."
                                } else {
                                    "测试握手"
                                },
                                0x0369A1,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.probe_selected_acp_agent(cx);
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_1()
                    .child(agent_pills)
                    .child(perm_badge),
            );

        if self.resolved_viva_cli.is_none() {
            panel = panel.child(
                div()
                    .px_2()
                    .py_1p5()
                    .rounded_md()
                    .bg(rgb(0x422006))
                    .border_1()
                    .border_color(rgb(0xCA8A04))
                    .text_xs()
                    .text_color(rgb(0xFDE047))
                    .child(
                        "⚠ 未找到 viva CLI（已探测 viva-app 同级目录、target/{release,debug}/viva 与 PATH）：外部 ACP Agent 暂无法自动注入 viva mcp 工具服务，请先构建 viva-cli 或将其加入 PATH。",
                    ),
            );
        }

        panel
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(action_btn(
                        "btn-acp-task1",
                        "▶ 审查时间线",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.dispatch_acp_prompt(
                                "请阅读当前项目的 active HTML timeline，用中文简短总结轨道结构并给出 2 条节奏或视觉包装优化建议（先不改动文件）。".into(),
                                cx,
                            );
                        }),
                    ))
                    .child(action_btn(
                        "btn-acp-task2",
                        "▶ 胶片颗粒特效",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.dispatch_acp_prompt(
                                "请调用 Viva MCP 的 apply_clip_effect（或编辑时间线 HTML）为 shot-a 增加 builtin.add-grain@1 特效并验证无错误。".into(),
                                cx,
                            );
                        }),
                    )),
            )
            .child(
                div()
                    .id("acp-log-scroll")
                    .flex_1()
                    .overflow_scroll()
                    .child(message_list),
            )
            .child(composer_row)
    }
}
