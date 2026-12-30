//! ACP Persistent Multi-Turn Session Bridge, `ChatComposerState`, and `effect_search` IME
//! helpers (`EntityInputHandler` for `VivaWorkbench`).

use anyhow::{Result, anyhow};
use gpui::{
    Bounds, Context, EntityInputHandler, Pixels, Point, ShapedLine, UTF16Selection, Window, point,
    px,
};
use rust_i18n::t;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use viva_acp::{
    AcpAgentDescriptor, AcpCancelHandle, AcpPersistentSession, AcpPromptResult, AcpSessionConfig,
    AcpStreamEvent, AcpStudioClient, AcpTurnResult, PermissionMode,
};

use crate::workbench::VivaWorkbench;

/// Coordinate math constants for `EntityInputHandler` caret bounds.
const ZERO_PX: f32 = 0.0;
const MIN_CARET_PX: f32 = 1.0;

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
            last_scroll_x: px(ZERO_PX),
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

    #[cfg_attr(not(test), allow(dead_code))]
    fn prev_char_boundary(&self, byte_offset: usize) -> usize {
        let clamped = self.clamp_char_boundary(byte_offset);
        self.input_text[..clamped]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0)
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn should_submit_on_enter(&self) -> bool {
        self.marked_range.is_none()
    }

    #[cfg_attr(not(test), allow(dead_code))]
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

    #[cfg_attr(not(test), allow(dead_code))]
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn move_left(&mut self) {
        if !self.selected_range.is_empty() {
            let start = self.clamp_char_boundary(self.selected_range.start);
            self.move_to_byte(start);
        } else {
            let prev = self.prev_char_boundary(self.cursor_offset());
            self.move_to_byte(prev);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn move_end(&mut self) {
        let len = self.input_text.len();
        self.move_to_byte(len);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn clear_input(&mut self) {
        self.input_text.clear();
        self.selected_range = 0..0;
        self.selection_reversed = false;
        self.marked_range = None;
        self.last_scroll_x = px(ZERO_PX);
    }

    #[cfg_attr(not(test), allow(dead_code))]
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
                let entry = activity.clone();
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
        let max_w = element_bounds.size.width.max(px(MIN_CARET_PX));
        if self.effect_search_focus_handle.is_focused(window) {
            let range = effect_search_range_from_utf16(&self.effect_search_query, &range_utf16);
            if let Some(last_layout) = self.effect_search_last_layout.as_ref()
                && last_layout.text.as_ref() == self.effect_search_query.as_str()
            {
                let x0 = (last_layout.x_for_index(range.start) - self.effect_search_last_scroll_x)
                    .clamp(px(ZERO_PX), max_w);
                let x1 = (last_layout.x_for_index(range.end) - self.effect_search_last_scroll_x)
                    .clamp(x0, max_w);
                return Some(Bounds::from_corners(
                    point(element_bounds.left() + x0, element_bounds.top()),
                    point(
                        (element_bounds.left() + x1.max(x0 + px(MIN_CARET_PX)))
                            .min(element_bounds.right()),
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
                    (element_bounds.left() + x0 + px(MIN_CARET_PX)).min(element_bounds.right()),
                    element_bounds.bottom(),
                ),
            ));
        }

        let range = self.chat.range_from_utf16(&range_utf16);

        if let Some(last_layout) = self.chat.last_layout.as_ref()
            && last_layout.text.as_ref() == self.chat.input_text.as_str()
        {
            let x0 = (last_layout.x_for_index(range.start) - self.chat.last_scroll_x)
                .clamp(px(ZERO_PX), max_w);
            let x1 =
                (last_layout.x_for_index(range.end) - self.chat.last_scroll_x).clamp(x0, max_w);
            return Some(Bounds::from_corners(
                point(element_bounds.left() + x0, element_bounds.top()),
                point(
                    (element_bounds.left() + x1.max(x0 + px(MIN_CARET_PX)))
                        .min(element_bounds.right()),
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
                (element_bounds.left() + x0 + px(MIN_CARET_PX)).min(element_bounds.right()),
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

impl VivaWorkbench {
    pub(crate) fn probe_selected_acp_agent(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        self.acp_busy = true;
        self.chat.push_system(
            t!(
                "chat.status.handshake_started",
                name = agent.display_name.as_str()
            )
            .into_owned(),
        );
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
                        let msg = t!(
                            "chat.status.handshake_ok",
                            name = name.as_str(),
                            version = ver.as_str()
                        )
                        .into_owned();
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        view.chat.push_system(
                            t!("chat.status.handshake_failed", error = e.to_string()).into_owned(),
                        );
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
            let msg = t!("chat.status.cancel_requested").into_owned();
            self.status_banner = msg.clone();
            self.chat.push_system(msg);
        } else {
            self.status_banner = t!("chat.status.cancel_waiting").into_owned();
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
        let msg = t!("chat.status.session_reset").into_owned();
        self.chat.push_system(msg.clone());
        self.status_banner = msg;
        cx.notify();
    }

    pub(crate) fn toggle_acp_permission_mode(&mut self, cx: &mut Context<Self>) {
        self.acp_permission_mode = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => PermissionMode::ReadOnly,
            PermissionMode::ReadOnly => PermissionMode::AutoApproveWorkspace,
        };
        let label = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => t!("chat.header.allow_editing").into_owned(),
            PermissionMode::ReadOnly => t!("chat.header.read_only_review").into_owned(),
        };
        let msg = t!("chat.status.permission_changed", mode = label.as_str()).into_owned();
        self.status_banner = msg.clone();
        self.chat.push_system(msg);
        cx.notify();
    }
}
