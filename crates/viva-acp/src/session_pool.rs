//! Persistent Multi-Turn ACP v1 Session Pool (`AcpPersistentSession` & `AcpSessionPool`).
//!
//! Keeps spawned ACP v1 coding agent processes (`fx acp`, `kimi acp`, `opencode acp`, etc.)
//! alive across multiple conversational turns on the same `sessionId`, supporting:
//! - Multi-turn `prompt_turn(&mut self, text, on_event)` reusing `sessionId`,
//! - Live steering / cancellation (`cancel_active_turn` sending ACP `session/cancel` and
//!   JSON-RPC `notifications/cancelled`),
//! - Configurable permission policy (`PermissionMode::AutoApproveWorkspace` vs
//!   `PermissionMode::ReadOnly`),
//! - Sandboxed `fs/read_text_file` & `fs/write_text_file` enforcement,
//! - Structured `ToolCallTrace` capture for every `tool_call` / `tool_call_update`.

use crate::acp_host::{AcpAgentDescriptor, AcpStreamEvent};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, Notify};

/// Configurable permission policy for ACP host callbacks (`session/request_permission` & `fs/*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// Automatically approves workspace permissions and allows `fs/write_text_file` strictly
    /// inside `project_root` (writes outside `project_root` are always refused).
    #[default]
    AutoApproveWorkspace,
    /// Strictly read-only policy: denies `fs/write_text_file` and rejects mutating
    /// `session/request_permission` prompts while still permitting read-only operations.
    ReadOnly,
}

/// Structured trace of a single ACP `tool_call` and all subsequent `tool_call_update` events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallTrace {
    pub tool_call_id: String,
    pub title: String,
    pub kind: Option<String>,
    pub status: String,
    pub raw_input: Option<Value>,
    pub raw_output: Option<Value>,
    pub locations: Vec<String>,
    pub updates_count: usize,
}

/// Audit record for every permission or filesystem write decision made by the ACP host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionDecision {
    pub request_method: String,
    pub tool_title: Option<String>,
    pub approved: bool,
    pub reason: String,
}

/// Configuration used to spawn and initialize an [`AcpPersistentSession`].
#[derive(Debug, Clone)]
pub struct AcpSessionConfig {
    pub agent: AcpAgentDescriptor,
    pub project_root: PathBuf,
    pub viva_cli_binary: Option<PathBuf>,
    pub permission_mode: PermissionMode,
    /// Prepends Viva's Timeline-as-HTML context preamble on the first turn of the session.
    pub include_viva_context_preamble: bool,
    /// Maximum wait for an agent's final response after a cancel notification is sent.
    pub cancel_grace_timeout: Duration,
}

impl AcpSessionConfig {
    pub fn new(agent: AcpAgentDescriptor, project_root: impl Into<PathBuf>) -> Self {
        Self {
            agent,
            project_root: project_root.into(),
            viva_cli_binary: None,
            permission_mode: PermissionMode::AutoApproveWorkspace,
            include_viva_context_preamble: true,
            cancel_grace_timeout: Duration::from_secs(3),
        }
    }

    pub fn with_viva_cli(mut self, cli: Option<PathBuf>) -> Self {
        self.viva_cli_binary = cli;
        self
    }

    pub fn with_permission_mode(mut self, mode: PermissionMode) -> Self {
        self.permission_mode = mode;
        self
    }

    pub fn with_context_preamble(mut self, include: bool) -> Self {
        self.include_viva_context_preamble = include;
        self
    }
}

/// Result of a single conversational turn executed on an [`AcpPersistentSession`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpTurnResult {
    pub turn_index: usize,
    pub agent_name: String,
    pub agent_version: String,
    pub session_id: String,
    pub reply_text: String,
    pub stop_reason: String,
    pub tool_calls: Vec<ToolCallTrace>,
    pub permission_decisions: Vec<PermissionDecision>,
    pub cancelled: bool,
}

/// Cloneable handle that can cancel an in-flight turn from another task (e.g., UI Stop button).
#[derive(Clone)]
pub struct AcpCancelHandle {
    session_id: String,
    stdin: Arc<Mutex<ChildStdin>>,
    active_request_id: Arc<AtomicI64>,
    cancel_requested: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
}

impl AcpCancelHandle {
    /// Sends ACP `session/cancel` and JSON-RPC `notifications/cancelled` for the active turn.
    pub async fn cancel_active_turn(&self) -> Result<()> {
        self.cancel_with_reason("Cancelled by Viva host").await
    }

    /// Sends cancellation notifications with a custom steering/cancellation reason.
    pub async fn cancel_with_reason(&self, reason: &str) -> Result<()> {
        self.cancel_requested.store(true, Ordering::SeqCst);
        let active_id = self.active_request_id.load(Ordering::SeqCst);

        // Send standard ACP v1 `session/cancel` notification
        send_json_locked(
            &self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {
                    "sessionId": self.session_id
                }
            }),
        )
        .await?;

        // Also send JSON-RPC `notifications/cancelled` referencing the active request ID
        let mut cancel_params = json!({ "reason": reason, "sessionId": self.session_id });
        if active_id > 0
            && let Some(obj) = cancel_params.as_object_mut()
        {
            obj.insert("requestId".to_string(), json!(active_id));
        }
        send_json_locked(
            &self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": cancel_params
            }),
        )
        .await?;

        self.cancel_notify.notify_waiters();
        Ok(())
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn is_turn_active(&self) -> bool {
        self.active_request_id.load(Ordering::SeqCst) > 0
    }
}

/// Persistent ACP v1 agent session keeping one child process & `sessionId` alive across turns.
pub struct AcpPersistentSession {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    lines: Lines<BufReader<ChildStdout>>,
    project_root: PathBuf,
    agent_id: String,
    agent_name: String,
    agent_version: String,
    session_id: String,
    permission_mode: PermissionMode,
    include_viva_context_preamble: bool,
    cancel_grace_timeout: Duration,
    next_request_id: i64,
    turn_count: usize,
    active_request_id: Arc<AtomicI64>,
    cancel_requested: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    trace_history: Vec<ToolCallTrace>,
}

impl AcpPersistentSession {
    /// Spawns the configured ACP agent, performs `initialize` + `session/new`, and returns a
    /// persistent session ready for multi-turn `prompt_turn` calls.
    pub async fn connect(config: AcpSessionConfig) -> Result<Self> {
        Self::connect_with_events(config, |_| {}).await
    }

    /// Same as [`Self::connect`], streaming connection/session lifecycle events to `on_event`.
    pub async fn connect_with_events<F>(config: AcpSessionConfig, mut on_event: F) -> Result<Self>
    where
        F: FnMut(AcpStreamEvent),
    {
        let mut child = Command::new(&config.agent.binary_path)
            .args(&config.agent.acp_args)
            .current_dir(&config.project_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to spawn persistent ACP agent {} ({})",
                    config.agent.display_name,
                    config.agent.binary_path.display()
                )
            })?;

        let stdin = Arc::new(Mutex::new(
            child.stdin.take().context("missing ACP child stdin")?,
        ));
        let stdout = child.stdout.take().context("missing ACP child stdout")?;
        let mut lines = BufReader::new(stdout).lines();

        // 1. ACP v1 `initialize`
        let write_cap = config.permission_mode == PermissionMode::AutoApproveWorkspace;
        send_json_locked(
            &stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {
                            "readTextFile": true,
                            "writeTextFile": write_cap
                        }
                    },
                    "clientInfo": { "name": "Viva", "version": "0.1.0" }
                }
            }),
        )
        .await?;

        let mut init_traces = Vec::new();
        let mut init_decisions = Vec::new();
        let init_res = wait_for_rpc_response(
            &mut lines,
            &stdin,
            1,
            &config.project_root,
            config.permission_mode,
            None,
            &mut init_traces,
            &mut init_decisions,
            &mut on_event,
        )
        .await?;

        let agent_name = init_res
            .pointer("/agentInfo/name")
            .and_then(Value::as_str)
            .unwrap_or(&config.agent.id)
            .to_string();
        let agent_version = init_res
            .pointer("/agentInfo/version")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        on_event(AcpStreamEvent::AgentConnected {
            name: agent_name.clone(),
            version: agent_version.clone(),
        });

        // 2. ACP v1 `session/new` injecting Viva's MCP server when available
        let mcp_servers = if let Some(ref cli) = config.viva_cli_binary
            && cli.exists()
        {
            json!([{
                "name": "viva",
                "command": cli.to_string_lossy(),
                "args": ["mcp", "--project", config.project_root.to_string_lossy()],
                "env": []
            }])
        } else {
            json!([])
        };

        send_json_locked(
            &stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": config.project_root.to_string_lossy(),
                    "mcpServers": mcp_servers
                }
            }),
        )
        .await?;

        let sess_res = wait_for_rpc_response(
            &mut lines,
            &stdin,
            2,
            &config.project_root,
            config.permission_mode,
            None,
            &mut init_traces,
            &mut init_decisions,
            &mut on_event,
        )
        .await?;

        let session_id = sess_res
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("ACP session/new missing sessionId: {sess_res}"))?
            .to_string();

        on_event(AcpStreamEvent::SessionStarted {
            session_id: session_id.clone(),
        });

        Ok(Self {
            child,
            stdin,
            lines,
            project_root: config.project_root,
            agent_id: config.agent.id,
            agent_name,
            agent_version,
            session_id,
            permission_mode: config.permission_mode,
            include_viva_context_preamble: config.include_viva_context_preamble,
            cancel_grace_timeout: config.cancel_grace_timeout,
            next_request_id: 3,
            turn_count: 0,
            active_request_id: Arc::new(AtomicI64::new(0)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
            cancel_notify: Arc::new(Notify::new()),
            trace_history: init_traces,
        })
    }

    /// Executes one conversational turn reusing this session's `sessionId` and live process.
    pub async fn prompt_turn<F>(&mut self, text: &str, mut on_event: F) -> Result<AcpTurnResult>
    where
        F: FnMut(AcpStreamEvent),
    {
        let req_id = self.next_request_id;
        self.next_request_id += 1;

        let turn_index = self.turn_count;
        let prompt_payload = if turn_index == 0 && self.include_viva_context_preamble {
            format!(
                "[Viva macOS Video Workbench Context]\nProject Root: {}\nActive HTML Timeline: {}/source/timelines/landscape-main.html\nRules: Edit timeline HTML with full closing tags (</video>, </audio>, </div>), keep clip IDs stable, and use Viva MCP tools (or file tools) when needed.\n\nUser Request: {}",
                self.project_root.display(),
                self.project_root.display(),
                text
            )
        } else {
            text.to_string()
        };

        self.cancel_requested.store(false, Ordering::SeqCst);
        self.active_request_id.store(req_id, Ordering::SeqCst);

        send_json_locked(
            &self.stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": self.session_id,
                    "prompt": [{ "type": "text", "text": prompt_payload }]
                }
            }),
        )
        .await?;

        let mut collected_text = String::new();
        let mut turn_traces = Vec::new();
        let mut permission_decisions = Vec::new();

        let cancel_ctx = CancelWaitContext {
            cancel_requested: &self.cancel_requested,
            cancel_notify: &self.cancel_notify,
            grace_timeout: self.cancel_grace_timeout,
        };

        let rpc_res = wait_for_rpc_response(
            &mut self.lines,
            &self.stdin,
            req_id,
            &self.project_root,
            self.permission_mode,
            Some(cancel_ctx),
            &mut turn_traces,
            &mut permission_decisions,
            &mut |ev| {
                if let AcpStreamEvent::TextDelta(ref chunk) = ev {
                    collected_text.push_str(chunk);
                }
                on_event(ev);
            },
        )
        .await;

        self.active_request_id.store(0, Ordering::SeqCst);
        let was_cancelled = self.cancel_requested.swap(false, Ordering::SeqCst);
        let prompt_res = rpc_res?;

        let stop_reason = prompt_res
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or(if was_cancelled {
                "cancelled"
            } else {
                "end_turn"
            })
            .to_string();
        let cancelled = was_cancelled || stop_reason == "cancelled";

        self.turn_count += 1;
        self.trace_history.extend(turn_traces.iter().cloned());

        Ok(AcpTurnResult {
            turn_index,
            agent_name: self.agent_name.clone(),
            agent_version: self.agent_version.clone(),
            session_id: self.session_id.clone(),
            reply_text: collected_text,
            stop_reason,
            tool_calls: turn_traces,
            permission_decisions,
            cancelled,
        })
    }

    /// Cancels an active turn by sending ACP `session/cancel` and `notifications/cancelled`.
    pub async fn cancel_active_turn(&self) -> Result<()> {
        self.cancel_handle().cancel_active_turn().await
    }

    /// Returns a cloneable [`AcpCancelHandle`] usable from concurrent tasks during `prompt_turn`.
    pub fn cancel_handle(&self) -> AcpCancelHandle {
        AcpCancelHandle {
            session_id: self.session_id.clone(),
            stdin: Arc::clone(&self.stdin),
            active_request_id: Arc::clone(&self.active_request_id),
            cancel_requested: Arc::clone(&self.cancel_requested),
            cancel_notify: Arc::clone(&self.cancel_notify),
        }
    }

    /// Live steering: sends a cancellation signal if needed and immediately issues a follow-up
    /// steering prompt on the same persistent `sessionId`.
    pub async fn steer_turn<F>(
        &mut self,
        steering_prompt: &str,
        on_event: F,
    ) -> Result<AcpTurnResult>
    where
        F: FnMut(AcpStreamEvent),
    {
        if self.active_request_id.load(Ordering::SeqCst) > 0 {
            self.cancel_active_turn().await?;
        }
        self.prompt_turn(steering_prompt, on_event).await
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    pub fn agent_name(&self) -> &str {
        &self.agent_name
    }

    pub fn agent_version(&self) -> &str {
        &self.agent_version
    }

    pub fn turn_count(&self) -> usize {
        self.turn_count
    }

    pub fn permission_mode(&self) -> PermissionMode {
        self.permission_mode
    }

    pub fn set_permission_mode(&mut self, mode: PermissionMode) {
        self.permission_mode = mode;
    }

    pub fn trace_history(&self) -> &[ToolCallTrace] {
        &self.trace_history
    }

    pub fn process_id(&self) -> Option<u32> {
        self.child.id()
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Gracefully terminates the underlying ACP agent process.
    pub async fn shutdown(&mut self) -> Result<()> {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
        Ok(())
    }
}

/// Multi-session pool caching persistent [`AcpPersistentSession`] instances by key.
#[derive(Default)]
pub struct AcpSessionPool {
    sessions: HashMap<String, AcpPersistentSession>,
}

impl AcpSessionPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn session_key(project_root: &Path, agent_id: &str) -> String {
        format!("{}::{}", project_root.display(), agent_id)
    }

    /// Returns a live session for `config`, spawning and connecting one if missing or exited.
    pub async fn get_or_connect(
        &mut self,
        config: AcpSessionConfig,
    ) -> Result<&mut AcpPersistentSession> {
        let key = Self::session_key(&config.project_root, &config.agent.id);
        let needs_spawn = match self.sessions.get_mut(&key) {
            Some(existing) => !existing.is_alive(),
            None => true,
        };
        if needs_spawn {
            if let Some(mut old) = self.sessions.remove(&key) {
                let _ = old.shutdown().await;
            }
            let session = AcpPersistentSession::connect(config).await?;
            self.sessions.insert(key.clone(), session);
        }
        self.sessions
            .get_mut(&key)
            .ok_or_else(|| anyhow::anyhow!("Failed to retrieve session '{key}'"))
    }

    pub fn get(&self, project_root: &Path, agent_id: &str) -> Option<&AcpPersistentSession> {
        self.sessions
            .get(&Self::session_key(project_root, agent_id))
    }

    pub fn get_mut(
        &mut self,
        project_root: &Path,
        agent_id: &str,
    ) -> Option<&mut AcpPersistentSession> {
        self.sessions
            .get_mut(&Self::session_key(project_root, agent_id))
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    pub async fn close_session(&mut self, project_root: &Path, agent_id: &str) -> Result<bool> {
        let key = Self::session_key(project_root, agent_id);
        if let Some(mut s) = self.sessions.remove(&key) {
            s.shutdown().await?;
            return Ok(true);
        }
        Ok(false)
    }

    pub async fn shutdown_all(&mut self) -> Result<()> {
        for (_, mut s) in self.sessions.drain() {
            let _ = s.shutdown().await;
        }
        Ok(())
    }
}

struct CancelWaitContext<'a> {
    cancel_requested: &'a AtomicBool,
    cancel_notify: &'a Notify,
    grace_timeout: Duration,
}

async fn send_json_locked(stdin: &Arc<Mutex<ChildStdin>>, val: &Value) -> Result<()> {
    let mut payload = serde_json::to_string(val)?;
    payload.push('\n');
    let mut guard = stdin.lock().await;
    guard.write_all(payload.as_bytes()).await?;
    guard.flush().await?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_rpc_response<F>(
    lines: &mut Lines<BufReader<ChildStdout>>,
    stdin: &Arc<Mutex<ChildStdin>>,
    target_id: i64,
    project_root: &Path,
    permission_mode: PermissionMode,
    cancel_ctx: Option<CancelWaitContext<'_>>,
    tool_traces: &mut Vec<ToolCallTrace>,
    permission_decisions: &mut Vec<PermissionDecision>,
    on_event: &mut F,
) -> Result<Value>
where
    F: FnMut(AcpStreamEvent),
{
    let mut cancel_deadline: Option<tokio::time::Instant> = None;

    loop {
        if let Some(ref ctx) = cancel_ctx
            && ctx.cancel_requested.load(Ordering::SeqCst)
            && cancel_deadline.is_none()
        {
            cancel_deadline = Some(tokio::time::Instant::now() + ctx.grace_timeout);
        }

        let maybe_line = match (&cancel_ctx, cancel_deadline) {
            (Some(_), Some(deadline)) => {
                tokio::select! {
                    line_res = lines.next_line() => line_res?,
                    _ = tokio::time::sleep_until(deadline) => {
                        return Ok(json!({ "stopReason": "cancelled" }));
                    }
                }
            }
            (Some(ctx), None) => {
                tokio::select! {
                    line_res = lines.next_line() => line_res?,
                    _ = ctx.cancel_notify.notified() => {
                        cancel_deadline = Some(tokio::time::Instant::now() + ctx.grace_timeout);
                        continue;
                    }
                }
            }
            (None, _) => lines.next_line().await?,
        };

        let Some(line) = maybe_line else {
            bail!("ACP agent terminated unexpectedly while awaiting response id={target_id}");
        };

        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };

        // Match final response to our outgoing request
        if msg.get("id") == Some(&json!(target_id)) && msg.get("method").is_none() {
            if let Some(err) = msg.get("error") {
                if cancel_ctx
                    .as_ref()
                    .map(|c| c.cancel_requested.load(Ordering::SeqCst))
                    .unwrap_or(false)
                {
                    return Ok(json!({ "stopReason": "cancelled" }));
                }
                bail!("ACP JSON-RPC error: {err}");
            }
            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }

        // Dispatch incoming agent -> host notifications and requests
        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            match method {
                "session/update" => {
                    handle_session_update(&params, tool_traces, on_event);
                }
                "session/request_permission" => {
                    if let Some(req_id) = msg.get("id") {
                        let (reply, decision) = evaluate_permission_request(
                            req_id,
                            &params,
                            project_root,
                            permission_mode,
                        );
                        permission_decisions.push(decision);
                        send_json_locked(stdin, &reply).await?;
                    }
                }
                "fs/read_text_file" => {
                    if let Some(req_id) = msg.get("id") {
                        let reply = handle_fs_read_text_file(req_id, &params, project_root);
                        send_json_locked(stdin, &reply).await?;
                    }
                }
                "fs/write_text_file" => {
                    if let Some(req_id) = msg.get("id") {
                        let (reply, decision) = handle_fs_write_text_file(
                            req_id,
                            &params,
                            project_root,
                            permission_mode,
                        );
                        permission_decisions.push(decision);
                        send_json_locked(stdin, &reply).await?;
                    }
                }
                _ => {}
            }
        }
    }
}

fn handle_session_update<F>(params: &Value, tool_traces: &mut Vec<ToolCallTrace>, on_event: &mut F)
where
    F: FnMut(AcpStreamEvent),
{
    let Some(upd) = params.get("update") else {
        return;
    };
    let kind = upd
        .get("sessionUpdate")
        .and_then(Value::as_str)
        .unwrap_or("");
    match kind {
        "agent_message_chunk" => {
            if let Some(txt) = upd.pointer("/content/text").and_then(Value::as_str) {
                on_event(AcpStreamEvent::TextDelta(txt.to_string()));
            }
        }
        "tool_call" | "tool_call_update" => {
            let trace_title = record_tool_call_update(upd, kind, tool_traces);
            on_event(AcpStreamEvent::ToolActivity(trace_title));
        }
        _ => {}
    }
}

fn record_tool_call_update(
    upd: &Value,
    update_kind: &str,
    tool_traces: &mut Vec<ToolCallTrace>,
) -> String {
    let tool_call_id = upd
        .get("toolCallId")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| format!("tc-{}", tool_traces.len() + 1));

    let incoming_title = upd.get("title").and_then(Value::as_str).map(String::from);
    let incoming_kind = upd.get("kind").and_then(Value::as_str).map(String::from);
    let incoming_status = upd.get("status").and_then(Value::as_str).map(String::from);
    let incoming_input = upd.get("rawInput").filter(|v| !v.is_null()).cloned();
    let incoming_output = upd.get("rawOutput").filter(|v| !v.is_null()).cloned();
    let incoming_locations = extract_locations(upd);

    if let Some(existing) = tool_traces
        .iter_mut()
        .find(|t| t.tool_call_id == tool_call_id)
    {
        if let Some(title) = incoming_title {
            existing.title = title;
        }
        if let Some(k) = incoming_kind {
            existing.kind = Some(k);
        }
        if let Some(status) = incoming_status {
            existing.status = status;
        }
        if let Some(inp) = incoming_input {
            existing.raw_input = Some(inp);
        }
        if let Some(out) = incoming_output {
            existing.raw_output = Some(out);
        }
        for loc in incoming_locations {
            if !existing.locations.contains(&loc) {
                existing.locations.push(loc);
            }
        }
        existing.updates_count += 1;
        return existing.title.clone();
    }

    let title = incoming_title
        .or_else(|| incoming_kind.clone())
        .unwrap_or_else(|| "tool_call".to_string());
    let status = incoming_status.unwrap_or_else(|| {
        if update_kind == "tool_call" {
            "in_progress".to_string()
        } else {
            "updated".to_string()
        }
    });

    let trace = ToolCallTrace {
        tool_call_id,
        title: title.clone(),
        kind: incoming_kind,
        status,
        raw_input: incoming_input,
        raw_output: incoming_output,
        locations: incoming_locations,
        updates_count: 1,
    };
    tool_traces.push(trace);
    title
}

fn extract_locations(obj: &Value) -> Vec<String> {
    obj.get("locations")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    item.as_str()
                        .map(String::from)
                        .or_else(|| item.get("path").and_then(Value::as_str).map(String::from))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn evaluate_permission_request(
    req_id: &Value,
    params: &Value,
    project_root: &Path,
    mode: PermissionMode,
) -> (Value, PermissionDecision) {
    let tool_kind = params
        .pointer("/toolCall/kind")
        .or_else(|| params.get("kind"))
        .and_then(Value::as_str)
        .unwrap_or("other");
    let tool_title = params
        .pointer("/toolCall/title")
        .or_else(|| params.get("title"))
        .and_then(Value::as_str)
        .map(String::from);

    let is_read_only_kind = matches!(
        tool_kind.to_ascii_lowercase().as_str(),
        "read" | "search" | "think"
    );

    let (approved, reason) = match mode {
        PermissionMode::ReadOnly => {
            if is_read_only_kind {
                (true, format!("Read-only permission '{tool_kind}' allowed"))
            } else {
                (
                    false,
                    format!("Mutating permission '{tool_kind}' denied in ReadOnly mode"),
                )
            }
        }
        PermissionMode::AutoApproveWorkspace => {
            // Check if a mutating tool explicitly targets an absolute path outside project_root
            let mut outside_target: Option<String> = None;
            if !is_read_only_kind {
                let candidate_paths = extract_permission_paths(params);
                for raw in candidate_paths {
                    if Path::new(&raw).is_absolute()
                        && resolve_sandboxed_write_path(project_root, &raw).is_err()
                    {
                        outside_target = Some(raw);
                        break;
                    }
                }
            }
            if let Some(escaped) = outside_target {
                (
                    false,
                    format!("Permission targeting outside project root denied: {escaped}"),
                )
            } else {
                (true, "Approved by AutoApproveWorkspace policy".to_string())
            }
        }
    };

    let options = params.get("options").and_then(Value::as_array);
    let outcome = if approved {
        let opt_id = options
            .and_then(|arr| {
                arr.iter().find(|o| {
                    o.get("kind")
                        .and_then(Value::as_str)
                        .map(|k| k.starts_with("allow"))
                        .unwrap_or(false)
                })
            })
            .and_then(|o| o.get("optionId"))
            .and_then(Value::as_str)
            .unwrap_or("allow_once");
        json!({ "outcome": "selected", "optionId": opt_id })
    } else if let Some(reject_id) = options
        .and_then(|arr| {
            arr.iter().find(|o| {
                o.get("kind")
                    .and_then(Value::as_str)
                    .map(|k| k.starts_with("reject") || k.starts_with("deny"))
                    .unwrap_or(false)
            })
        })
        .and_then(|o| o.get("optionId"))
        .and_then(Value::as_str)
    {
        json!({ "outcome": "selected", "optionId": reject_id })
    } else {
        json!({ "outcome": "cancelled" })
    };

    let reply = json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": { "outcome": outcome }
    });
    let decision = PermissionDecision {
        request_method: "session/request_permission".to_string(),
        tool_title,
        approved,
        reason,
    };
    (reply, decision)
}

fn extract_permission_paths(params: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(tc) = params.get("toolCall") {
        out.extend(extract_locations(tc));
        if let Some(p) = tc.pointer("/rawInput/path").and_then(Value::as_str) {
            out.push(p.to_string());
        }
    }
    if let Some(p) = params.get("path").and_then(Value::as_str) {
        out.push(p.to_string());
    }
    out
}

fn handle_fs_read_text_file(req_id: &Value, params: &Value, project_root: &Path) -> Value {
    let raw = params.get("path").and_then(Value::as_str).unwrap_or("");
    if raw.is_empty() {
        return json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": -32602, "message": "Missing path for fs/read_text_file" }
        });
    }
    let resolved = resolve_read_path(project_root, raw);
    match std::fs::read_to_string(&resolved) {
        Ok(content) => {
            let sliced = slice_text_lines(
                &content,
                params.get("line").and_then(Value::as_u64),
                params.get("limit").and_then(Value::as_u64),
            );
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": { "content": sliced }
            })
        }
        Err(e) => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": -32001, "message": e.to_string() }
        }),
    }
}

fn slice_text_lines(content: &str, line: Option<u64>, limit: Option<u64>) -> String {
    if line.is_none() && limit.is_none() {
        return content.to_string();
    }
    let start_idx = line.unwrap_or(1).saturating_sub(1) as usize;
    let lines: Vec<&str> = content.lines().collect();
    if start_idx >= lines.len() {
        return String::new();
    }
    let take_n = limit.map(|l| l as usize).unwrap_or(lines.len() - start_idx);
    lines[start_idx..(start_idx + take_n).min(lines.len())].join("\n")
}

fn handle_fs_write_text_file(
    req_id: &Value,
    params: &Value,
    project_root: &Path,
    permission_mode: PermissionMode,
) -> (Value, PermissionDecision) {
    let raw = params.get("path").and_then(Value::as_str).unwrap_or("");
    let content = params.get("content").and_then(Value::as_str).unwrap_or("");

    if permission_mode == PermissionMode::ReadOnly {
        let msg = "fs/write_text_file refused in ReadOnly permission mode";
        return (
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32004, "message": msg }
            }),
            PermissionDecision {
                request_method: "fs/write_text_file".to_string(),
                tool_title: Some(raw.to_string()),
                approved: false,
                reason: msg.to_string(),
            },
        );
    }

    match resolve_sandboxed_write_path(project_root, raw) {
        Ok(target) => {
            if let Some(parent) = target.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                let msg = format!("Failed to create parent directory: {e}");
                return (
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32002, "message": msg }
                    }),
                    PermissionDecision {
                        request_method: "fs/write_text_file".to_string(),
                        tool_title: Some(raw.to_string()),
                        approved: false,
                        reason: msg,
                    },
                );
            }
            match std::fs::write(&target, content) {
                Ok(()) => (
                    json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
                    PermissionDecision {
                        request_method: "fs/write_text_file".to_string(),
                        tool_title: Some(raw.to_string()),
                        approved: true,
                        reason: format!("Wrote sandboxed file {}", target.display()),
                    },
                ),
                Err(e) => (
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32002, "message": e.to_string() }
                    }),
                    PermissionDecision {
                        request_method: "fs/write_text_file".to_string(),
                        tool_title: Some(raw.to_string()),
                        approved: false,
                        reason: e.to_string(),
                    },
                ),
            }
        }
        Err(err) => {
            let msg = err.to_string();
            (
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32003, "message": msg }
                }),
                PermissionDecision {
                    request_method: "fs/write_text_file".to_string(),
                    tool_title: Some(raw.to_string()),
                    approved: false,
                    reason: msg,
                },
            )
        }
    }
}

/// Resolves a path for `fs/read_text_file`, interpreting relative paths against `project_root`.
pub(crate) fn resolve_read_path(project_root: &Path, raw_path: &str) -> PathBuf {
    let p = Path::new(raw_path);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        project_root.join(p)
    }
}

/// Resolves a write target and guarantees it stays strictly inside `project_root`,
/// rejecting path traversal (`..`), external absolute paths, and symlink escapes.
pub(crate) fn resolve_sandboxed_write_path(project_root: &Path, raw_path: &str) -> Result<PathBuf> {
    if raw_path.trim().is_empty() {
        bail!("Write outside Viva project root refused: empty path");
    }
    let canonical_root = canonicalize_or_normalize(project_root);
    let candidate = {
        let p = Path::new(raw_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            canonical_root.join(p)
        }
    };
    let resolved = canonicalize_with_nonexistent_tail(&candidate);
    if !resolved.starts_with(&canonical_root) {
        bail!("Write outside Viva project root refused: {raw_path}");
    }
    Ok(resolved)
}

fn canonicalize_or_normalize(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| lexically_normalize(path))
}

fn canonicalize_with_nonexistent_tail(path: &Path) -> PathBuf {
    let normalized = lexically_normalize(path);
    if let Ok(exact) = std::fs::canonicalize(&normalized) {
        return exact;
    }
    let mut existing = normalized.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                existing = parent;
            }
            _ => return normalized,
        }
    }
    let mut base = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for seg in tail.into_iter().rev() {
        base.push(seg);
    }
    base
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-acp-session-test-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn write_mock_acp_server_script(dir: &Path) -> PathBuf {
        let script_path = dir.join("mock_acp_server.py");
        let script = r#"
import json
import os
import sys
import threading

session_id = "sess-mock-persistent-01"
turn_counter = 0
cancel_events = []
read_lock = threading.Lock()
cancel_flag = threading.Event()
pending_lines = []
line_cv = threading.Condition()

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def reader_loop():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            continue
        method = msg.get("method")
        if method in ("session/cancel", "notifications/cancelled"):
            cancel_events.append(method)
            cancel_flag.set()
            continue
        with line_cv:
            pending_lines.append(msg)
            line_cv.notify_all()
    with line_cv:
        pending_lines.append(None)
        line_cv.notify_all()

def next_msg():
    with line_cv:
        while not pending_lines:
            line_cv.wait()
        return pending_lines.pop(0)

def wait_for_reply(req_id):
    while True:
        m = next_msg()
        if m is None:
            return {}
        if m.get("id") == req_id and "method" not in m:
            return m

t = threading.Thread(target=reader_loop, daemon=True)
t.start()

rpc_id = 100

while True:
    msg = next_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "mock-acp-agent", "version": "1.2.3"},
                "agentCapabilities": {"loadSession": True}
            }
        })
    elif method == "session/new":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": session_id}
        })
    elif method == "session/prompt":
        turn_counter += 1
        cancel_flag.clear()
        incoming_sid = params.get("sessionId")
        prompt_items = params.get("prompt") or []
        prompt_text = prompt_items[0].get("text", "") if prompt_items else ""

        if "SLOW_CANCEL_TEST" in prompt_text:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": incoming_sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "WORKING"}
                    }
                }
            })
            got_cancel = cancel_flag.wait(timeout=5.0)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "cancelled" if got_cancel else "end_turn",
                    "cancelEvents": list(cancel_events)
                }
            })
            continue

        if "READONLY_TEST" in prompt_text:
            # 1. Request mutating permission (should be rejected in ReadOnly mode)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "session/request_permission",
                "params": {
                    "sessionId": incoming_sid,
                    "toolCall": {"toolCallId": "tc-ro-1", "title": "Edit timeline", "kind": "edit"},
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once", "name": "Allow"},
                        {"optionId": "reject_once", "kind": "reject_once", "name": "Reject"}
                    ]
                }
            })
            edit_perm = wait_for_reply(rpc_id)

            # 2. Request read permission (should be allowed in ReadOnly mode)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "session/request_permission",
                "params": {
                    "sessionId": incoming_sid,
                    "toolCall": {"toolCallId": "tc-ro-2", "title": "Read timeline", "kind": "read"},
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once", "name": "Allow"},
                        {"optionId": "reject_once", "kind": "reject_once", "name": "Reject"}
                    ]
                }
            })
            read_perm = wait_for_reply(rpc_id)

            # 3. Attempt fs/write_text_file inside workspace (should return error -32004)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "fs/write_text_file",
                "params": {"path": "readonly-blocked.txt", "content": "should not write"}
            })
            write_res = wait_for_reply(rpc_id)

            summary = json.dumps({
                "edit_perm": edit_perm.get("result", {}).get("outcome"),
                "read_perm": read_perm.get("result", {}).get("outcome"),
                "write_error_code": (write_res.get("error") or {}).get("code")
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": incoming_sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": summary}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue

        # Standard multi-turn flow
        tc_id = f"tc-turn-{turn_counter}"
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": incoming_sid,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": tc_id,
                    "title": f"Inspect workspace turn {turn_counter}",
                    "kind": "edit",
                    "status": "in_progress",
                    "rawInput": {"turn": turn_counter},
                    "locations": [{"path": "notes.txt"}]
                }
            }
        })

        extra_info = {}
        if turn_counter == 1:
            # Request permission
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "session/request_permission",
                "params": {
                    "sessionId": incoming_sid,
                    "toolCall": {"toolCallId": tc_id, "title": "Write notes.txt", "kind": "edit"},
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once", "name": "Allow once"},
                        {"optionId": "reject_once", "kind": "reject_once", "name": "Reject"}
                    ]
                }
            })
            perm_reply = wait_for_reply(rpc_id)
            extra_info["perm"] = perm_reply.get("result", {}).get("outcome")

            # Read existing workspace file
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "fs/read_text_file",
                "params": {"path": "seed.txt"}
            })
            read_reply = wait_for_reply(rpc_id)
            extra_info["seed"] = read_reply.get("result", {}).get("content")

            # Write inside workspace (allowed)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "fs/write_text_file",
                "params": {"path": "written_by_agent.txt", "content": "hello from turn 1"}
            })
            ok_write = wait_for_reply(rpc_id)
            extra_info["inside_write_ok"] = "error" not in ok_write

            # Attempt write OUTSIDE project root via absolute path (must be refused!)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "fs/write_text_file",
                "params": {"path": "/tmp/viva-acp-forbidden-escape.txt", "content": "escaped"}
            })
            esc_abs = wait_for_reply(rpc_id)
            extra_info["abs_escape_code"] = (esc_abs.get("error") or {}).get("code")

            # Attempt write OUTSIDE project root via .. traversal (must be refused!)
            rpc_id += 1
            send({
                "jsonrpc": "2.0",
                "id": rpc_id,
                "method": "fs/write_text_file",
                "params": {"path": "../viva-acp-traversal-escape.txt", "content": "escaped"}
            })
            esc_rel = wait_for_reply(rpc_id)
            extra_info["rel_escape_code"] = (esc_rel.get("error") or {}).get("code")

        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": incoming_sid,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": tc_id,
                    "status": "completed",
                    "rawOutput": {"ok": True, "turn": turn_counter}
                }
            }
        })

        payload = {
            "pid": os.getpid(),
            "session_id": incoming_sid,
            "turn": turn_counter,
            "extra": extra_info
        }
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": incoming_sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": json.dumps(payload)}
                }
            }
        })
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"stopReason": "end_turn"}
        })
"#;
        std::fs::write(&script_path, script).expect("write mock acp server");
        script_path
    }

    fn mock_agent_descriptor(script_path: &Path) -> AcpAgentDescriptor {
        AcpAgentDescriptor {
            id: "mock-acp".to_string(),
            display_name: "Mock ACP v1 Agent".to_string(),
            binary_path: PathBuf::from("/usr/bin/env"),
            acp_args: vec![
                "python3".to_string(),
                "-u".to_string(),
                script_path.to_string_lossy().to_string(),
            ],
        }
    }

    #[tokio::test]
    async fn test_persistent_session_multi_turn_permissions_and_sandbox() {
        let root = unique_temp_dir("multiturn");
        let script_dir = unique_temp_dir("multiturn-script");
        let script = write_mock_acp_server_script(&script_dir);
        std::fs::write(root.join("seed.txt"), "viva-seed-content").unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script), &root)
            .with_permission_mode(PermissionMode::AutoApproveWorkspace);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect persistent mock ACP session");

        assert_eq!(session.agent_name(), "mock-acp-agent");
        assert_eq!(session.agent_version(), "1.2.3");
        assert_eq!(session.session_id(), "sess-mock-persistent-01");
        assert!(session.is_alive());

        let mut events_t1 = Vec::new();
        let t1 = session
            .prompt_turn("First editorial instruction", |ev| events_t1.push(ev))
            .await
            .expect("turn 1 failed");
        assert_eq!(t1.turn_index, 0);
        assert_eq!(t1.session_id, "sess-mock-persistent-01");
        assert_eq!(t1.stop_reason, "end_turn");
        assert!(!t1.cancelled);
        assert_eq!(t1.tool_calls.len(), 1);
        assert_eq!(t1.tool_calls[0].tool_call_id, "tc-turn-1");
        assert_eq!(t1.tool_calls[0].status, "completed");
        assert_eq!(t1.tool_calls[0].updates_count, 2);
        assert_eq!(t1.tool_calls[0].locations, vec!["notes.txt".to_string()]);
        assert_eq!(
            t1.tool_calls[0].raw_output,
            Some(json!({"ok": true, "turn": 1}))
        );

        let r1: Value = serde_json::from_str(&t1.reply_text).expect("turn 1 json reply");
        assert_eq!(r1["turn"], 1);
        assert_eq!(r1["session_id"], "sess-mock-persistent-01");
        assert_eq!(r1["extra"]["perm"]["optionId"], "allow_once");
        assert_eq!(r1["extra"]["seed"], "viva-seed-content");
        assert_eq!(r1["extra"]["inside_write_ok"], true);
        assert_eq!(r1["extra"]["abs_escape_code"], -32003);
        assert_eq!(r1["extra"]["rel_escape_code"], -32003);
        assert_eq!(
            std::fs::read_to_string(root.join("written_by_agent.txt")).unwrap(),
            "hello from turn 1"
        );
        assert!(!Path::new("/tmp/viva-acp-forbidden-escape.txt").exists());

        // Turn 2 MUST reuse the exact same OS process and sessionId!
        let t2 = session
            .prompt_turn("Second follow-up instruction", |_| {})
            .await
            .expect("turn 2 failed");
        assert_eq!(t2.turn_index, 1);
        assert_eq!(t2.session_id, t1.session_id);
        assert_eq!(t2.tool_calls.len(), 1);
        assert_eq!(t2.tool_calls[0].tool_call_id, "tc-turn-2");
        assert_eq!(session.turn_count(), 2);
        assert_eq!(session.trace_history().len(), 2);

        let r2: Value = serde_json::from_str(&t2.reply_text).expect("turn 2 json reply");
        assert_eq!(
            r2["pid"], r1["pid"],
            "Persistent session must keep same PID"
        );
        assert_eq!(r2["turn"], 2);

        session.shutdown().await.expect("shutdown session");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_readonly_permission_mode_denies_mutations_and_writes() {
        let root = unique_temp_dir("readonly");
        let script_dir = unique_temp_dir("readonly-script");
        let script = write_mock_acp_server_script(&script_dir);

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script), &root)
            .with_permission_mode(PermissionMode::ReadOnly)
            .with_context_preamble(false);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect readonly session");

        let res = session
            .prompt_turn("READONLY_TEST", |_| {})
            .await
            .expect("readonly turn failed");
        let reply: Value = serde_json::from_str(&res.reply_text).expect("parse readonly json");
        assert_eq!(reply["edit_perm"]["optionId"], "reject_once");
        assert_eq!(reply["read_perm"]["optionId"], "allow_once");
        assert_eq!(reply["write_error_code"], -32004);
        assert!(
            !root.join("readonly-blocked.txt").exists(),
            "ReadOnly mode must not allow fs/write_text_file"
        );
        assert_eq!(res.permission_decisions.len(), 3);
        assert!(!res.permission_decisions[0].approved);
        assert!(res.permission_decisions[1].approved);
        assert!(!res.permission_decisions[2].approved);

        session.shutdown().await.expect("shutdown");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_live_cancel_active_turn_and_pool_reuse() {
        let root = unique_temp_dir("cancel");
        let script_dir = unique_temp_dir("cancel-script");
        let script = write_mock_acp_server_script(&script_dir);

        let mut pool = AcpSessionPool::new();
        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script), &root)
            .with_context_preamble(false);
        let session = pool
            .get_or_connect(cfg.clone())
            .await
            .expect("pool connect");
        let original_sid = session.session_id().to_string();

        let cancel_handle = session.cancel_handle();
        let started = Arc::new(Notify::new());
        let started_waiter = Arc::clone(&started);

        let canceller = tokio::spawn(async move {
            started_waiter.notified().await;
            cancel_handle
                .cancel_active_turn()
                .await
                .expect("send cancel notification");
        });

        let turn = session
            .prompt_turn("SLOW_CANCEL_TEST", |ev| {
                if matches!(ev, AcpStreamEvent::TextDelta(_)) {
                    started.notify_one();
                }
            })
            .await
            .expect("cancelled turn should finish cleanly");
        canceller.await.expect("canceller task");

        assert!(turn.cancelled);
        assert_eq!(turn.stop_reason, "cancelled");
        assert_eq!(turn.reply_text, "WORKING");

        // Follow-up steer_turn reuses the same live session in the pool
        let steered = session
            .steer_turn("Continue with normal edit", |_| {})
            .await
            .expect("steer turn");
        assert_eq!(steered.session_id, original_sid);
        assert_eq!(steered.stop_reason, "end_turn");

        let reused = pool.get_or_connect(cfg).await.expect("pool reuse");
        assert_eq!(reused.session_id(), original_sid);
        assert_eq!(pool.len(), 1);

        pool.shutdown_all().await.expect("shutdown pool");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }
}
