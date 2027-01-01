//! Persistent multi-turn editing assistant session bridge and `ChatComposerState`.

use anyhow::{Result, anyhow};
use gpui::Context;
use rust_i18n::t;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use viva_acp::{
    AcpAgentDescriptor, AcpCancelHandle, AcpPersistentSession, AcpPromptResult, AcpSessionConfig,
    AcpStreamEvent, AcpStudioClient, AcpTurnResult, PermissionMode,
};

use crate::workbench::VivaWorkbench;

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatMessageRole {
    #[default]
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatMessageMeta {
    #[default]
    None,
    User {
        agent_id: String,
    },
    Assistant {
        agent_name: String,
        agent_version: Option<String>,
        turn_no: Option<usize>,
        stop_reason: Option<String>,
        cancelled: bool,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: usize,
    pub role: ChatMessageRole,
    #[serde(default)]
    pub header: String,
    pub body: String,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub meta: ChatMessageMeta,
}

/// Standalone message entry owned by the read-only Quick Chat panel (strictly isolated from
/// the main conversation thread and timeline revision state).
#[derive(Debug, Clone, PartialEq)]
pub struct QuickChatMessage {
    pub id: usize,
    pub is_user: bool,
    pub text: String,
    pub frame_sec: Option<f64>,
}

impl ChatMessage {
    /// Computes a creator-friendly localized role header dynamically using the active locale,
    /// avoiding stale cached strings when the user switches languages at runtime.
    pub fn localized_header(&self) -> String {
        let locale = rust_i18n::locale();
        self.localized_header_for_locale(&locale)
    }

    /// Computes the localized role header for an explicit BCP-47 locale tag (`"en"` / `"zh-CN"`).
    pub fn localized_header_for_locale(&self, locale: &str) -> String {
        match self.role {
            ChatMessageRole::System => t!("chat.thread.system", locale = locale).into_owned(),
            ChatMessageRole::User => t!("chat.thread.you", locale = locale).into_owned(),
            ChatMessageRole::Tool => t!("chat.thread.tool_activity", locale = locale).into_owned(),
            ChatMessageRole::Assistant => match &self.meta {
                ChatMessageMeta::Assistant {
                    agent_name,
                    agent_version,
                    turn_no,
                    stop_reason,
                    cancelled,
                } => {
                    let display = if agent_name.trim().is_empty() {
                        t!("chat.header.title", locale = locale).into_owned()
                    } else if let Some(ver) = agent_version.as_deref().filter(|v| !v.is_empty()) {
                        format!("{agent_name} v{ver}")
                    } else {
                        agent_name.clone()
                    };

                    if self.streaming {
                        t!(
                            "chat.thread.streaming_header",
                            locale = locale,
                            name = display.as_str()
                        )
                        .into_owned()
                    } else if let Some(turn) = turn_no {
                        if *cancelled {
                            let status = t!("chat.thread.stopped", locale = locale).into_owned();
                            t!(
                                "chat.thread.turn_header_status",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn,
                                status = status.as_str()
                            )
                            .into_owned()
                        } else if let Some(reason) = stop_reason
                            .as_deref()
                            .filter(|r| !r.is_empty() && *r != "end_turn")
                        {
                            t!(
                                "chat.thread.turn_header_status",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn,
                                status = reason
                            )
                            .into_owned()
                        } else {
                            t!(
                                "chat.thread.turn_header",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn
                            )
                            .into_owned()
                        }
                    } else if let Some(reason) = stop_reason
                        .as_deref()
                        .filter(|r| !r.is_empty() && *r != "end_turn")
                    {
                        format!("{display} · {reason}")
                    } else {
                        display
                    }
                }
                _ => {
                    let title = t!("chat.header.title", locale = locale).into_owned();
                    if self.streaming {
                        t!(
                            "chat.thread.streaming_header",
                            locale = locale,
                            name = title.as_str()
                        )
                        .into_owned()
                    } else {
                        title
                    }
                }
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatComposerState {
    pub messages: Vec<ChatMessage>,
    pub active_stream_msg_id: Option<usize>,
    pub live_tool_activities: Vec<String>,
    next_msg_id: usize,
}

impl ChatComposerState {
    pub fn new(initial_notes: Vec<String>) -> Self {
        let mut state = Self {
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

    #[allow(dead_code)]
    pub fn clear_messages(&mut self) {
        if let Some(active_id) = self.active_stream_msg_id {
            self.messages.retain(|m| m.id == active_id);
        } else {
            self.messages.clear();
        }
        self.live_tool_activities.clear();
    }

    pub fn replace_messages(&mut self, mut messages: Vec<ChatMessage>) {
        self.next_msg_id = messages.iter().map(|m| m.id).max().unwrap_or(0) + 1;
        self.active_stream_msg_id = None;
        self.live_tool_activities.clear();
        for msg in &mut messages {
            msg.header = msg.localized_header();
        }
        self.messages = messages;
    }

    pub fn push_system(&mut self, body: impl Into<String>) {
        let id = self.alloc_id();
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::System,
            header: String::new(),
            body: body.into(),
            streaming: false,
            meta: ChatMessageMeta::None,
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn push_user(&mut self, agent_id: &str, prompt: &str) {
        let id = self.alloc_id();
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::User,
            header: String::new(),
            body: prompt.to_string(),
            streaming: false,
            meta: ChatMessageMeta::User {
                agent_id: agent_id.to_string(),
            },
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn begin_assistant_stream(&mut self, agent_display: &str) {
        let id = self.alloc_id();
        self.live_tool_activities.clear();
        self.active_stream_msg_id = Some(id);
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::Assistant,
            header: String::new(),
            body: String::new(),
            streaming: true,
            meta: ChatMessageMeta::Assistant {
                agent_name: agent_display.to_string(),
                agent_version: None,
                turn_no: None,
                stop_reason: None,
                cancelled: false,
            },
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn apply_stream_event(&mut self, ev: AcpStreamEvent) {
        match ev {
            AcpStreamEvent::AgentConnected { name, version } => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.meta = ChatMessageMeta::Assistant {
                        agent_name: name,
                        agent_version: Some(version),
                        turn_no: None,
                        stop_reason: None,
                        cancelled: false,
                    };
                    msg.header = msg.localized_header();
                }
            }
            AcpStreamEvent::SessionStarted { session_id } => {
                self.live_tool_activities.push(
                    t!("chat.thread.session_connected", id = session_id.as_str()).into_owned(),
                );
            }
            AcpStreamEvent::TextDelta(chunk) => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.body.push_str(&chunk);
                } else {
                    let id = self.alloc_id();
                    self.active_stream_msg_id = Some(id);
                    let mut msg = ChatMessage {
                        id,
                        role: ChatMessageRole::Assistant,
                        header: String::new(),
                        body: chunk,
                        streaming: true,
                        meta: ChatMessageMeta::Assistant {
                            agent_name: String::new(),
                            agent_version: None,
                            turn_no: None,
                            stop_reason: None,
                            cancelled: false,
                        },
                    };
                    msg.header = msg.localized_header();
                    self.messages.push(msg);
                }
            }
            AcpStreamEvent::ToolActivity(activity) => {
                let entry = activity.clone();
                if self.live_tool_activities.last() != Some(&entry) {
                    self.live_tool_activities.push(entry);
                }
                let id = self.alloc_id();
                let mut msg = ChatMessage {
                    id,
                    role: ChatMessageRole::Tool,
                    header: String::new(),
                    body: activity,
                    streaming: false,
                    meta: ChatMessageMeta::None,
                };
                msg.header = msg.localized_header();
                self.messages.push(msg);
            }
        }
    }

    #[allow(dead_code)]
    pub fn finish_assistant_stream(&mut self, rep: &AcpPromptResult) {
        let meta = ChatMessageMeta::Assistant {
            agent_name: rep.agent_name.clone(),
            agent_version: Some(rep.agent_version.clone()),
            turn_no: None,
            stop_reason: Some(rep.stop_reason.clone()),
            cancelled: false,
        };
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.meta = meta;
            if msg.body.trim().is_empty() && !rep.reply_text.trim().is_empty() {
                msg.body = rep.reply_text.clone();
            }
            msg.streaming = false;
            msg.header = msg.localized_header();
        } else {
            let id = self.alloc_id();
            let mut msg = ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: rep.reply_text.clone(),
                streaming: false,
                meta,
            };
            msg.header = msg.localized_header();
            self.messages.push(msg);
        }
        self.active_stream_msg_id = None;
    }

    pub fn finish_assistant_turn(&mut self, rep: &AcpTurnResult) {
        let turn_no = rep.turn_index + 1;
        let stopped_marker = t!("chat.thread.stopped_marker").into_owned();
        let meta = ChatMessageMeta::Assistant {
            agent_name: rep.agent_name.clone(),
            agent_version: Some(rep.agent_version.clone()),
            turn_no: Some(turn_no),
            stop_reason: Some(rep.stop_reason.clone()),
            cancelled: rep.cancelled,
        };
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.meta = meta;
            if msg.body.trim().is_empty() {
                if !rep.reply_text.trim().is_empty() {
                    msg.body = rep.reply_text.clone();
                } else if rep.cancelled {
                    msg.body = stopped_marker;
                }
            } else if rep.cancelled {
                msg.body.push('\n');
                msg.body.push_str(&stopped_marker);
            }
            msg.streaming = false;
            msg.header = msg.localized_header();
        } else {
            let id = self.alloc_id();
            let mut msg = ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: if rep.reply_text.trim().is_empty() && rep.cancelled {
                    stopped_marker
                } else {
                    rep.reply_text.clone()
                },
                streaming: false,
                meta,
            };
            msg.header = msg.localized_header();
            self.messages.push(msg);
        }
        self.active_stream_msg_id = None;
    }

    pub fn fail_assistant_stream(&mut self, err: &str) {
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.streaming = false;
            msg.header = msg.localized_header();
            if msg.body.is_empty() {
                msg.body = t!("chat.thread.error_prefix", error = err).into_owned();
            } else {
                msg.body.push('\n');
                msg.body
                    .push_str(&t!("chat.thread.error_inline", error = err));
            }
        } else {
            self.push_system(t!("chat.thread.error_prefix", error = err).into_owned());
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
    pub local_session_id: String,
    pub resume_remote_session_id: Option<String>,
    pub history_preamble: Option<String>,
    pub event_tx: tokio::sync::mpsc::UnboundedSender<AcpStreamEvent>,
    pub cancel_handle_tx: tokio::sync::oneshot::Sender<AcpCancelHandle>,
    pub result_tx: tokio::sync::oneshot::Sender<Result<AcpTurnResult>>,
}

enum AcpWorkerCommand {
    Prompt(Box<AcpTurnDispatch>),
    Reset {
        done_tx: Option<tokio::sync::oneshot::Sender<()>>,
    },
    Shutdown,
}

struct LivePersistentSession {
    local_session_id: String,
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
                                        existing.local_session_id != dispatch.local_session_id
                                            || existing.agent_id != dispatch.agent.id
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
                                    .with_permission_mode(dispatch.permission_mode)
                                    .with_resume_session_id(
                                        dispatch.resume_remote_session_id.clone(),
                                    )
                                    .with_history_preamble(dispatch.history_preamble.clone());

                                    let ev_tx_connect = dispatch.event_tx.clone();
                                    match AcpPersistentSession::connect_with_events(config, |ev| {
                                        let _ = ev_tx_connect.send(ev);
                                    })
                                    .await
                                    {
                                        Ok(session) => {
                                            live = Some(LivePersistentSession {
                                                local_session_id: dispatch.local_session_id.clone(),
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
                                    let _ = dispatch.result_tx.send(Err(anyhow!(
                                        "{}",
                                        t!("chat.status.session_not_initialized")
                                    )));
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
    #[allow(dead_code)]
    pub fn send_prompt(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
        permission_mode: PermissionMode,
    ) -> Result<AcpTurnChannels> {
        self.send_prompt_for_session(
            agent,
            project_root,
            viva_cli,
            prompt,
            permission_mode,
            "default".to_string(),
            None,
            None,
        )
    }

    /// Dispatches a conversational turn bound to a specific local session ID, optionally resuming
    /// a remote ACP session via `session/load` or seeding a `<conversation_history>` preamble.
    #[allow(clippy::too_many_arguments)]
    pub fn send_prompt_for_session(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
        permission_mode: PermissionMode,
        local_session_id: String,
        resume_remote_session_id: Option<String>,
        history_preamble: Option<String>,
    ) -> Result<AcpTurnChannels> {
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_handle_tx, cancel_handle_rx) = tokio::sync::oneshot::channel();
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();

        self.cmd_tx
            .send(AcpWorkerCommand::Prompt(Box::new(AcpTurnDispatch {
                agent,
                project_root,
                viva_cli,
                prompt,
                permission_mode,
                local_session_id,
                resume_remote_session_id,
                history_preamble,
                event_tx,
                cancel_handle_tx,
                result_tx,
            })))
            .map_err(|_| anyhow!("{}", t!("chat.status.session_worker_closed")))?;

        Ok(AcpTurnChannels {
            event_rx,
            cancel_handle_rx,
            result_rx,
        })
    }

    /// Dispatches a strictly read-only prompt on an isolated quick-chat bridge.
    /// Always enforces [`PermissionMode::ReadOnly`] so timeline and project files cannot be mutated.
    pub fn send_read_only_quick_prompt(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
    ) -> Result<AcpTurnChannels> {
        self.send_prompt_for_session(
            agent,
            project_root,
            viva_cli,
            prompt,
            PermissionMode::ReadOnly,
            "quick-chat-readonly".to_string(),
            None,
            None,
        )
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

impl VivaWorkbench {
    #[allow(dead_code)]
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

    #[allow(dead_code)]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_cjk(text: &str) -> bool {
        text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
    }

    fn contains_forbidden_jargon(text: &str) -> bool {
        text.contains("ACP") || text.contains("MCP")
    }

    #[test]
    fn english_mode_chat_messages_contain_zero_chinese_or_protocol_jargon() {
        let prev_locale = rust_i18n::locale().to_string();
        rust_i18n::set_locale("en");

        let mut chat = ChatComposerState::new(vec!["Ready".into()]);
        chat.push_user("codex", "Trim pauses on the main track");
        chat.begin_assistant_stream("Codex");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "Codex".into(),
            version: "1.2.0".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::SessionStarted {
            session_id: "sess-12345678".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::ToolActivity("trim_silences".into()));
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Trimmed 2 pauses.".into()));
        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "Codex".into(),
            agent_version: "1.2.0".into(),
            session_id: "sess-12345678".into(),
            turn_index: 0,
            reply_text: "Trimmed 2 pauses.".into(),
            stop_reason: "end_turn".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: false,
        });

        // Cancelled turn with empty body
        chat.begin_assistant_stream("Codex");
        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "Codex".into(),
            agent_version: "1.2.0".into(),
            session_id: "sess-12345678".into(),
            turn_index: 1,
            reply_text: String::new(),
            stop_reason: "cancelled".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: true,
        });

        // Stream failure both with and without an active stream message
        chat.begin_assistant_stream("Codex");
        chat.fail_assistant_stream("network timeout");
        chat.fail_assistant_stream("disconnected");

        // TextDelta without prior begin_assistant_stream (fallback title)
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Hello".into()));

        for msg in &chat.messages {
            assert!(
                !contains_cjk(&msg.header),
                "unexpected CJK in English header: {:?}",
                msg.header
            );
            assert!(
                !contains_cjk(&msg.body),
                "unexpected CJK in English body: {:?}",
                msg.body
            );
            assert!(
                !contains_forbidden_jargon(&msg.header),
                "unexpected ACP/MCP jargon in header: {:?}",
                msg.header
            );
            assert!(
                !contains_forbidden_jargon(&msg.body),
                "unexpected ACP/MCP jargon in body: {:?}",
                msg.body
            );
        }

        for activity in &chat.live_tool_activities {
            assert!(
                !contains_cjk(activity),
                "unexpected CJK in English activity: {activity:?}"
            );
            assert!(
                !contains_forbidden_jargon(activity),
                "unexpected ACP/MCP jargon in activity: {activity:?}"
            );
        }

        // Dynamic locale rendering switches cleanly without stale cached headers
        let user_msg = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::User)
            .unwrap();
        assert_eq!(user_msg.localized_header_for_locale("en"), "You");
        assert_eq!(user_msg.localized_header_for_locale("zh-CN"), "你");

        let cancelled_msg = chat
            .messages
            .iter()
            .find(|m| {
                matches!(
                    m.meta,
                    ChatMessageMeta::Assistant {
                        cancelled: true,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(
            cancelled_msg
                .localized_header_for_locale("en")
                .contains("Stopped")
        );
        assert!(
            cancelled_msg
                .localized_header_for_locale("zh-CN")
                .contains("已停止")
        );

        let fallback_assistant = chat.messages.last().unwrap();
        assert!(
            fallback_assistant
                .localized_header_for_locale("en")
                .starts_with("AI Assistant")
        );
        assert!(
            fallback_assistant
                .localized_header_for_locale("zh-CN")
                .starts_with("AI 助手")
        );

        rust_i18n::set_locale(&prev_locale);
    }

    #[test]
    fn chat_message_serde_and_replace_messages_recompute_ids_and_headers() {
        let mut chat = ChatComposerState::new(vec!["Ready".into()]);
        chat.begin_assistant_stream("Codex");
        chat.apply_stream_event(AcpStreamEvent::ToolActivity("scan_audio".into()));
        assert!(chat.active_stream_msg_id.is_some());
        assert!(!chat.live_tool_activities.is_empty());

        let saved = vec![
            ChatMessage {
                id: 5,
                role: ChatMessageRole::User,
                header: "stale-user".into(),
                body: "Trim pauses".into(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "codex".into(),
                },
            },
            ChatMessage {
                id: 12,
                role: ChatMessageRole::Assistant,
                header: "stale-assistant".into(),
                body: "Done!".into(),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "Codex".into(),
                    agent_version: Some("1.0".into()),
                    turn_no: Some(1),
                    stop_reason: Some("end_turn".into()),
                    cancelled: false,
                },
            },
        ];

        let json = serde_json::to_string(&saved).expect("serialize messages");
        let deserialized: Vec<ChatMessage> =
            serde_json::from_str(&json).expect("deserialize messages");
        assert_eq!(deserialized, saved);

        chat.replace_messages(deserialized);
        assert!(chat.active_stream_msg_id.is_none());
        assert!(chat.live_tool_activities.is_empty());
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0].header, chat.messages[0].localized_header());
        assert_eq!(chat.messages[1].header, chat.messages[1].localized_header());

        // Next allocated message ID must be strictly greater than max restored ID (12 -> 13)
        chat.push_user("codex", "Follow up");
        assert_eq!(chat.messages.last().unwrap().id, 13);
    }
}
