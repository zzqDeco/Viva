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

use crate::acp_host::{
    AcpAgentDescriptor, AcpConfigOption, AcpSteerProtocol, AcpStreamEvent,
    LEGACY_ACP_MODEL_CONFIG_ID, detect_acp_steer_protocol, format_acp_rpc_error,
    parse_acp_config_options,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{Mutex, Notify};

/// Maximum allowed byte length of a single JSON-RPC stdout line read from an ACP subprocess
/// before the line is drained and skipped without allocating unbounded memory.
pub const MAX_ACP_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BoundedLine {
    Text(String),
    OversizedSkipped(usize),
}

#[derive(Default)]
struct BoundedLineState {
    buf: Vec<u8>,
    oversized_bytes: Option<usize>,
}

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
    /// Maximum time allowed for the initial ACP handshake (`initialize`, optional `authenticate`,
    /// and `session/load` or `session/new`) before aborting and killing a stalled child process.
    pub handshake_timeout: Duration,
    /// Optional persisted ACP `sessionId` to resume via `session/load` when supported by the agent.
    pub resume_session_id: Option<String>,
    /// Optional serialized `<conversation_history>` preamble injected on turn 0 when falling back
    /// to `session/new` (not used when `session/load` succeeds).
    pub history_preamble: Option<String>,
    /// Enforces OS-level kernel write sandboxing (macOS Seatbelt `/usr/bin/sandbox-exec`) on the
    /// spawned ACP child process so writes stay confined to `project_root` (or `.viva/scratch` in
    /// `ReadOnly` mode). Defaults to `true`.
    pub enforce_os_sandbox: bool,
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
            handshake_timeout: Duration::from_secs(20),
            resume_session_id: None,
            history_preamble: None,
            enforce_os_sandbox: true,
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

    pub fn with_resume_session_id(mut self, id: Option<String>) -> Self {
        self.resume_session_id = id;
        self
    }

    pub fn with_history_preamble(mut self, preamble: Option<String>) -> Self {
        self.history_preamble = preamble;
        self
    }

    pub fn with_cancel_grace_timeout(mut self, timeout: Duration) -> Self {
        self.cancel_grace_timeout = timeout;
        self
    }

    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    pub fn with_os_sandbox(mut self, enforce: bool) -> Self {
        self.enforce_os_sandbox = enforce;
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
    /// Lossless in-flight steering prompts that arrived at the exact turn-completion boundary
    /// (e.g. rejected via `idleBehavior: "promptRequired"` or unread when `PromptResponse` won),
    /// returned so the host can dispatch them immediately as the next turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconsumed_steers: Vec<String>,
}

/// Cloneable handle that can cancel or losslessly steer an in-flight turn from another task.
#[derive(Clone)]
pub struct AcpCancelHandle {
    session_id: String,
    stdin: Arc<Mutex<ChildStdin>>,
    active_request_id: Arc<AtomicI64>,
    cancel_requested: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    steer_protocol: AcpSteerProtocol,
    in_flight_steer_tx: tokio::sync::mpsc::UnboundedSender<String>,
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

        let send_res = async {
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

            Ok::<(), anyhow::Error>(())
        }
        .await;

        self.cancel_notify.notify_waiters();
        send_res
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn is_turn_active(&self) -> bool {
        self.active_request_id.load(Ordering::SeqCst) > 0
    }

    /// Negotiated lossless mid-turn steering capability of the backing ACP agent.
    pub fn steer_protocol(&self) -> AcpSteerProtocol {
        self.steer_protocol
    }

    /// Returns `true` when this agent supports zero-interrupt step-boundary steering
    /// (`_session/steering` or `_meta.fx.steering`).
    pub fn supports_in_flight_steer(&self) -> bool {
        self.steer_protocol.is_supported()
    }

    /// Injects a user steering prompt directly into the currently running ACP turn without
    /// cancelling running tools (`_session/steering` or `session/prompt` with `_meta.fx.steer`).
    pub fn steer_in_flight(&self, prompt: impl Into<String>) -> Result<()> {
        if !self.steer_protocol.is_supported() {
            bail!("Active ACP agent does not support protocol-level in-flight steering");
        }
        if !self.is_turn_active() {
            bail!("No active ACP prompt turn to steer");
        }
        self.in_flight_steer_tx
            .send(prompt.into())
            .map_err(|_| anyhow::anyhow!("ACP session steer channel closed"))
    }
}

/// Persistent ACP v1 agent session keeping one child process & `sessionId` alive across turns.
pub struct AcpPersistentSession {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    stdout_reader: BufReader<ChildStdout>,
    poisoned: bool,
    project_root: PathBuf,
    agent_id: String,
    agent_name: String,
    agent_version: String,
    session_id: String,
    config_options: Vec<AcpConfigOption>,
    steer_protocol: AcpSteerProtocol,
    supports_load_session: bool,
    resumed_via_load: bool,
    pending_history_preamble: Option<String>,
    permission_mode: PermissionMode,
    include_viva_context_preamble: bool,
    last_design_fingerprint: u64,
    cancel_grace_timeout: Duration,
    next_request_id: i64,
    turn_count: usize,
    active_request_id: Arc<AtomicI64>,
    cancel_requested: Arc<AtomicBool>,
    cancel_notify: Arc<Notify>,
    in_flight_steer_tx: tokio::sync::mpsc::UnboundedSender<String>,
    in_flight_steer_rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    trace_history: Vec<ToolCallTrace>,
}

impl AcpPersistentSession {
    /// Spawns the configured ACP agent, performs `initialize` + `session/load` (when requested and
    /// supported) or `session/new`, and returns a persistent session ready for multi-turn
    /// `prompt_turn` calls.
    pub async fn connect(config: AcpSessionConfig) -> Result<Self> {
        Self::connect_with_events(config, |_| {}).await
    }

    /// Same as [`Self::connect`], streaming connection/session lifecycle events to `on_event`.
    pub async fn connect_with_events<F>(config: AcpSessionConfig, mut on_event: F) -> Result<Self>
    where
        F: FnMut(AcpStreamEvent),
    {
        let child_env = crate::registry::build_child_env(&config.agent);
        let spawn_bin =
            crate::registry::resolve_spawn_binary(&config.agent.binary_path, &child_env);
        let mut child = crate::os_sandbox::build_sandboxed_acp_command(
            &spawn_bin,
            &config.agent.acp_args,
            &child_env,
            &config.project_root,
            config.permission_mode,
            config.enforce_os_sandbox,
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| {
            format!(
                "Failed to spawn persistent ACP agent {} ({})",
                config.agent.display_name,
                config.agent.binary_path.display()
            )
        })?;

        if let Some(stderr) = child.stderr.take() {
            crate::telemetry::spawn_acp_stderr_drain(config.agent.id.clone(), stderr);
        }
        crate::telemetry::record_acp_wire_event(
            &config.agent.id,
            "spawn",
            &format!(
                "bin={} cwd={}",
                spawn_bin.display(),
                config.project_root.display()
            ),
        );

        let stdin = Arc::new(Mutex::new(
            child.stdin.take().context("missing ACP child stdin")?,
        ));
        let stdout = child.stdout.take().context("missing ACP child stdout")?;
        let mut stdout_reader = BufReader::new(stdout);

        let handshake_timeout = config.handshake_timeout;
        let handshake_res = tokio::time::timeout(handshake_timeout, async {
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
                        "clientInfo": { "name": "Viva", "version": env!("CARGO_PKG_VERSION") }
                    }
                }),
            )
            .await?;

            let mut init_traces = Vec::new();
            let mut init_decisions = Vec::new();
            let init_res = wait_for_rpc_response(
                &mut stdout_reader,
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
            let supports_load_session = init_res
                .pointer("/agentCapabilities/loadSession")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let steer_protocol = detect_acp_steer_protocol(&init_res);
            on_event(AcpStreamEvent::AgentConnected {
                name: agent_name.clone(),
                version: agent_version.clone(),
            });
            tracing::info!(
                agent_id = %config.agent.id,
                agent_name = %agent_name,
                agent_version = %agent_version,
                supports_load_session,
                ?steer_protocol,
                "Persistent ACP session connected"
            );

            // 2. ACP v1 `session/load` (if requested & supported) with seamless fallback to `session/new`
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
            let cwd_str = config.project_root.to_string_lossy().to_string();
            let mut next_request_id: i64 = 2;

            let mut loaded_session_id: Option<String> = None;
            let mut loaded_config_options: Vec<AcpConfigOption> = Vec::new();
            if let Some(ref target_sid) = config.resume_session_id
                && !target_sid.trim().is_empty()
                && supports_load_session
            {
                let load_req_id = next_request_id;
                next_request_id += 1;
                send_json_locked(
                    &stdin,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": load_req_id,
                        "method": "session/load",
                        "params": {
                            "sessionId": target_sid,
                            "cwd": cwd_str,
                            "mcpServers": mcp_servers
                        }
                    }),
                )
                .await?;

                // Drain replay `session/update` notifications silently so persisted UI chat bubbles
                // are not duplicated, while still answering permission/fs requests if needed.
                let mut discarded_replay_traces = Vec::new();
                let load_outcome = wait_for_rpc_response_raw(
                    &mut stdout_reader,
                    &stdin,
                    load_req_id,
                    &config.project_root,
                    config.permission_mode,
                    None,
                    None,
                    true,
                    &mut discarded_replay_traces,
                    &mut init_decisions,
                    &mut on_event,
                )
                .await;

                if let Ok(RpcResponseOutcome::Result(load_res)) = load_outcome {
                    let resolved_sid = load_res
                        .get("sessionId")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(target_sid)
                        .to_string();
                    loaded_config_options = parse_acp_config_options(&load_res);
                    loaded_session_id = Some(resolved_sid);
                }
            }

            let (session_id, resumed_via_load, pending_history_preamble, config_options) =
                if let Some(sid) = loaded_session_id {
                    (sid, true, None, loaded_config_options)
                } else {
                    let new_req_id = next_request_id;
                    next_request_id += 1;
                    send_json_locked(
                        &stdin,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": new_req_id,
                            "method": "session/new",
                            "params": {
                                "cwd": cwd_str,
                                "mcpServers": mcp_servers
                            }
                        }),
                    )
                    .await?;

                    let new_outcome = wait_for_rpc_response_raw(
                        &mut stdout_reader,
                        &stdin,
                        new_req_id,
                        &config.project_root,
                        config.permission_mode,
                        None,
                        None,
                        false,
                        &mut init_traces,
                        &mut init_decisions,
                        &mut on_event,
                    )
                    .await?;

                    let sess_res = match new_outcome {
                        RpcResponseOutcome::Result(val) => val,
                        RpcResponseOutcome::RpcError(err) => {
                            let is_auth_err =
                                err.get("code").and_then(Value::as_i64) == Some(-32000);
                            if is_auth_err
                                && let Some(method_id) =
                                    select_preferred_auth_method(&init_res, &child_env)
                            {
                                let auth_req_id = next_request_id;
                                next_request_id += 1;
                                send_json_locked(
                                    &stdin,
                                    &json!({
                                        "jsonrpc": "2.0",
                                        "id": auth_req_id,
                                        "method": "authenticate",
                                        "params": {
                                            "methodId": method_id
                                        }
                                    }),
                                )
                                .await?;

                                match wait_for_rpc_response_raw(
                                    &mut stdout_reader,
                                    &stdin,
                                    auth_req_id,
                                    &config.project_root,
                                    config.permission_mode,
                                    None,
                                    None,
                                    false,
                                    &mut init_traces,
                                    &mut init_decisions,
                                    &mut on_event,
                                )
                                .await?
                                {
                                    RpcResponseOutcome::Result(_) => {
                                        let retry_req_id = next_request_id;
                                        next_request_id += 1;
                                        send_json_locked(
                                            &stdin,
                                            &json!({
                                                "jsonrpc": "2.0",
                                                "id": retry_req_id,
                                                "method": "session/new",
                                                "params": {
                                                    "cwd": cwd_str,
                                                    "mcpServers": mcp_servers
                                                }
                                            }),
                                        )
                                        .await?;
                                        wait_for_rpc_response(
                                            &mut stdout_reader,
                                            &stdin,
                                            retry_req_id,
                                            &config.project_root,
                                            config.permission_mode,
                                            None,
                                            &mut init_traces,
                                            &mut init_decisions,
                                            &mut on_event,
                                        )
                                        .await?
                                    }
                                    RpcResponseOutcome::RpcError(auth_err) => {
                                        bail!("{}", format_acp_rpc_error(&auth_err));
                                    }
                                    RpcResponseOutcome::CancelGraceTimedOut => {
                                        bail!("Timed out authenticating ACP session");
                                    }
                                }
                            } else {
                                bail!("{}", format_acp_rpc_error(&err));
                            }
                        }
                        RpcResponseOutcome::CancelGraceTimedOut => {
                            bail!("Timed out creating ACP session");
                        }
                    };

                    let sid = sess_res
                        .get("sessionId")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            anyhow::anyhow!("ACP session/new missing sessionId: {sess_res}")
                        })?
                        .to_string();
                    let opts = parse_acp_config_options(&sess_res);
                    let preamble = config.history_preamble.filter(|s| !s.trim().is_empty());
                    (sid, false, preamble, opts)
                };

            Ok::<_, anyhow::Error>((
                agent_name,
                agent_version,
                supports_load_session,
                steer_protocol,
                session_id,
                resumed_via_load,
                pending_history_preamble,
                config_options,
                next_request_id,
                init_traces,
            ))
        })
        .await;

        let (
            agent_name,
            agent_version,
            supports_load_session,
            steer_protocol,
            session_id,
            resumed_via_load,
            pending_history_preamble,
            config_options,
            next_request_id,
            init_traces,
        ) = match handshake_res {
            Ok(Ok(data)) => data,
            Ok(Err(err)) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                let msg = err.to_string();
                tracing::warn!(
                    agent_id = %config.agent.id,
                    error = %msg,
                    "ACP session handshake failed"
                );
                crate::telemetry::record_acp_wire_event(&config.agent.id, "connect_error", &msg);
                return Err(err);
            }
            Err(_) => {
                let _ = child.start_kill();
                let _ = child.wait().await;
                let secs = handshake_timeout.as_secs().max(1);
                let msg = format!(
                    "ACP handshake with '{}' timed out after {secs}s",
                    config.agent.display_name
                );
                tracing::warn!(
                    agent_id = %config.agent.id,
                    timeout_secs = secs,
                    "ACP session handshake timed out"
                );
                crate::telemetry::record_acp_wire_event(&config.agent.id, "connect_error", &msg);
                bail!("{msg}");
            }
        };

        on_event(AcpStreamEvent::SessionStarted {
            session_id: session_id.clone(),
        });
        if !config_options.is_empty() {
            on_event(AcpStreamEvent::ConfigOptionsUpdated(config_options.clone()));
        }

        let (in_flight_steer_tx, in_flight_steer_rx) = tokio::sync::mpsc::unbounded_channel();

        Ok(Self {
            child,
            stdin,
            stdout_reader,
            poisoned: false,
            project_root: config.project_root,
            agent_id: config.agent.id,
            agent_name,
            agent_version,
            session_id,
            config_options,
            steer_protocol,
            supports_load_session,
            resumed_via_load,
            pending_history_preamble,
            permission_mode: config.permission_mode,
            include_viva_context_preamble: config.include_viva_context_preamble,
            last_design_fingerprint: 0,
            cancel_grace_timeout: config.cancel_grace_timeout,
            next_request_id,
            turn_count: 0,
            active_request_id: Arc::new(AtomicI64::new(0)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
            cancel_notify: Arc::new(Notify::new()),
            in_flight_steer_tx,
            in_flight_steer_rx,
            trace_history: init_traces,
        })
    }

    /// Executes one conversational turn reusing this session's `sessionId` and live process.
    pub async fn prompt_turn<F>(&mut self, text: &str, mut on_event: F) -> Result<AcpTurnResult>
    where
        F: FnMut(AcpStreamEvent),
    {
        if !self.is_healthy() {
            self.poisoned = true;
            bail!(
                "ACP session '{}' (agent '{}') is poisoned or exited and must be respawned",
                self.session_id,
                self.agent_id
            );
        }

        let req_id = self.next_request_id;
        self.next_request_id += 1;

        let turn_index = self.turn_count;
        let prompt = if self.include_viva_context_preamble {
            let snap = viva_timeline::read_project_design_context(
                &self.project_root,
                viva_timeline::MAX_DESIGN_DOC_CONTEXT_CHARS,
            );
            if turn_index == 0 {
                self.last_design_fingerprint = snap.fingerprint;
                crate::acp_host::format_viva_context_preamble_with_mode(
                    &self.project_root,
                    text,
                    self.permission_mode,
                )
            } else if snap.fingerprint != self.last_design_fingerprint {
                self.last_design_fingerprint = snap.fingerprint;
                crate::acp_host::format_updated_design_preamble(&snap, self.permission_mode, text)
            } else {
                text.to_string()
            }
        } else {
            text.to_string()
        };
        let prompt_payload = if turn_index == 0
            && let Some(pre) = self.pending_history_preamble.take()
        {
            format!("{pre}\n\n{prompt}")
        } else {
            prompt
        };

        self.cancel_requested.store(false, Ordering::SeqCst);
        self.active_request_id.store(req_id, Ordering::SeqCst);

        let prompt_msg = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": self.session_id,
                "prompt": [{ "type": "text", "text": prompt_payload }]
            }
        });
        if let Err(err) = send_json_locked(&self.stdin, &prompt_msg).await {
            self.active_request_id.store(0, Ordering::SeqCst);
            self.cancel_requested.store(false, Ordering::SeqCst);
            self.poisoned = true;
            let _ = self.child.start_kill();
            let _ = self.child.try_wait();
            return Err(err);
        }

        let mut collected_text = String::new();
        let mut turn_traces = Vec::new();
        let mut permission_decisions = Vec::new();
        let mut updated_config_options: Option<Vec<AcpConfigOption>> = None;
        let mut unconsumed_steers: Vec<String> = Vec::new();

        let cancel_ctx = CancelWaitContext {
            cancel_requested: &self.cancel_requested,
            cancel_notify: &self.cancel_notify,
            grace_timeout: self.cancel_grace_timeout,
        };
        let steer_ctx = self
            .steer_protocol
            .is_supported()
            .then(|| InFlightSteerContext {
                protocol: self.steer_protocol,
                session_id: &self.session_id,
                next_request_id: &mut self.next_request_id,
                steer_rx: &mut self.in_flight_steer_rx,
                unconsumed_steers: &mut unconsumed_steers,
            });

        let rpc_res = wait_for_rpc_response_raw(
            &mut self.stdout_reader,
            &self.stdin,
            req_id,
            &self.project_root,
            self.permission_mode,
            Some(cancel_ctx),
            steer_ctx,
            false,
            &mut turn_traces,
            &mut permission_decisions,
            &mut |ev| {
                if let AcpStreamEvent::TextDelta(ref chunk) = ev {
                    collected_text.push_str(chunk);
                } else if let AcpStreamEvent::ConfigOptionsUpdated(ref opts) = ev {
                    updated_config_options = Some(opts.clone());
                }
                on_event(ev);
            },
        )
        .await;
        if let Some(opts) = updated_config_options {
            self.config_options = opts;
        }
        while let Ok(pending) = self.in_flight_steer_rx.try_recv() {
            unconsumed_steers.push(pending);
        }

        self.active_request_id.store(0, Ordering::SeqCst);
        let was_cancelled = self.cancel_requested.swap(false, Ordering::SeqCst);

        let prompt_res = match rpc_res {
            Ok(RpcResponseOutcome::CancelGraceTimedOut) => {
                let _ = self.child.start_kill();
                let _ = self.child.wait().await;
                self.poisoned = true;
                self.turn_count += 1;
                self.trace_history.extend(turn_traces.iter().cloned());
                return Ok(AcpTurnResult {
                    turn_index,
                    agent_name: self.agent_name.clone(),
                    agent_version: self.agent_version.clone(),
                    session_id: self.session_id.clone(),
                    reply_text: collected_text,
                    stop_reason: "cancelled".to_string(),
                    tool_calls: turn_traces,
                    permission_decisions,
                    cancelled: true,
                    unconsumed_steers,
                });
            }
            Ok(RpcResponseOutcome::Result(val)) => val,
            Ok(RpcResponseOutcome::RpcError(err)) => {
                let clean_msg = format_acp_rpc_error(&err);
                let code = err.get("code").and_then(Value::as_i64);
                tracing::warn!(
                    agent = %self.agent_name,
                    session_id = %self.session_id,
                    ?code,
                    error = %clean_msg,
                    "ACP turn failed with JSON-RPC error"
                );
                crate::telemetry::record_acp_wire_event(
                    &self.agent_name,
                    "turn_error",
                    &format!(
                        "session={} code={:?} error={clean_msg}",
                        self.session_id, code
                    ),
                );
                // Keep the live session alive on recoverable `-32000` errors (e.g. expired OAuth
                // or unlogged-in model/provider) while the subprocess is still running.
                let recoverable = code == Some(-32000) && matches!(self.child.try_wait(), Ok(None));
                if !recoverable {
                    self.poisoned = true;
                    let _ = self.child.start_kill();
                    let _ = self.child.try_wait();
                }
                bail!("{clean_msg}");
            }
            Err(err) => {
                tracing::warn!(
                    agent = %self.agent_name,
                    session_id = %self.session_id,
                    error = %err,
                    "ACP turn failed with transport error"
                );
                crate::telemetry::record_acp_wire_event(
                    &self.agent_name,
                    "turn_error",
                    &format!("session={} io_error={err}", self.session_id),
                );
                self.poisoned = true;
                let _ = self.child.start_kill();
                let _ = self.child.try_wait();
                return Err(err);
            }
        };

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
        if self.include_viva_context_preamble {
            self.last_design_fingerprint = viva_timeline::read_project_design_context(
                &self.project_root,
                viva_timeline::MAX_DESIGN_DOC_CONTEXT_CHARS,
            )
            .fingerprint;
        }
        self.trace_history.extend(turn_traces.iter().cloned());

        tracing::info!(
            agent = %self.agent_name,
            session_id = %self.session_id,
            turn_index,
            tools = turn_traces.len(),
            cancelled,
            stop_reason = %stop_reason,
            "ACP turn completed"
        );
        crate::telemetry::record_acp_wire_event(
            &self.agent_name,
            "turn_complete",
            &format!(
                "session={} turn={} tools={} cancelled={} stop_reason={}",
                self.session_id,
                turn_index,
                turn_traces.len(),
                cancelled,
                stop_reason
            ),
        );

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
            unconsumed_steers,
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
            steer_protocol: self.steer_protocol,
            in_flight_steer_tx: self.in_flight_steer_tx.clone(),
        }
    }

    /// Returns the negotiated lossless mid-turn steering protocol supported by this session.
    pub fn steer_protocol(&self) -> AcpSteerProtocol {
        self.steer_protocol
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

    /// Returns the latest ACP session configuration options advertised by this agent.
    pub fn config_options(&self) -> &[AcpConfigOption] {
        &self.config_options
    }

    /// Updates a session configuration option (model, provider, reasoning effort, etc.) via ACP
    /// `session/set_config_option` (or legacy `session/set_model` for [`LEGACY_ACP_MODEL_CONFIG_ID`]).
    ///
    /// A JSON-RPC error returned by the agent (e.g. unauthenticated provider) returns `Err(...)`
    /// WITHOUT poisoning or terminating the live session.
    pub async fn set_config_option(
        &mut self,
        config_id: &str,
        value: &str,
    ) -> Result<Vec<AcpConfigOption>> {
        if !self.is_healthy() {
            self.poisoned = true;
            bail!(
                "ACP session '{}' (agent '{}') is not healthy",
                self.session_id,
                self.agent_id
            );
        }
        if self.active_request_id.load(Ordering::SeqCst) > 0 {
            bail!("Cannot change ACP model/config while a prompt turn is active");
        }

        let req_id = self.next_request_id;
        self.next_request_id += 1;

        let req_msg = if config_id == LEGACY_ACP_MODEL_CONFIG_ID {
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/set_model",
                "params": {
                    "sessionId": self.session_id,
                    "modelId": value
                }
            })
        } else {
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/set_config_option",
                "params": {
                    "sessionId": self.session_id,
                    "configId": config_id,
                    "value": value
                }
            })
        };

        if let Err(err) = send_json_locked(&self.stdin, &req_msg).await {
            self.poisoned = true;
            let _ = self.child.start_kill();
            let _ = self.child.try_wait();
            return Err(err);
        }

        let mut traces = Vec::new();
        let mut decisions = Vec::new();
        let mut streamed_opts: Option<Vec<AcpConfigOption>> = None;
        let outcome = wait_for_rpc_response_raw(
            &mut self.stdout_reader,
            &self.stdin,
            req_id,
            &self.project_root,
            self.permission_mode,
            None,
            None,
            false,
            &mut traces,
            &mut decisions,
            &mut |ev| {
                if let AcpStreamEvent::ConfigOptionsUpdated(opts) = ev {
                    streamed_opts = Some(opts);
                }
            },
        )
        .await;

        match outcome {
            Ok(RpcResponseOutcome::Result(res)) => {
                let parsed = parse_acp_config_options(&res);
                if !parsed.is_empty() {
                    self.config_options = parsed;
                } else if let Some(opts) = streamed_opts {
                    self.config_options = opts;
                } else if let Some(opt) = self.config_options.iter_mut().find(|o| o.id == config_id)
                {
                    opt.current_value = value.to_string();
                }
                tracing::info!(
                    agent = %self.agent_name,
                    session_id = %self.session_id,
                    config_id,
                    value,
                    "Updated ACP session config option"
                );
                Ok(self.config_options.clone())
            }
            Ok(RpcResponseOutcome::RpcError(err)) => {
                // Keep session alive & healthy on recoverable option errors (e.g. missing login).
                let msg = format_acp_rpc_error(&err);
                tracing::warn!(
                    agent = %self.agent_name,
                    session_id = %self.session_id,
                    config_id,
                    value,
                    error = %msg,
                    "ACP session config update returned JSON-RPC error"
                );
                crate::telemetry::record_acp_wire_event(
                    &self.agent_name,
                    "config_error",
                    &format!(
                        "session={} config_id={} value={} error={msg}",
                        self.session_id, config_id, value
                    ),
                );
                bail!("{msg}")
            }
            Ok(RpcResponseOutcome::CancelGraceTimedOut) => {
                bail!("Timed out waiting for session/set_config_option reply")
            }
            Err(err) => {
                self.poisoned = true;
                let _ = self.child.start_kill();
                let _ = self.child.try_wait();
                Err(err)
            }
        }
    }

    pub fn supports_load_session(&self) -> bool {
        self.supports_load_session
    }

    pub fn resumed_via_session_load(&self) -> bool {
        self.resumed_via_load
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

    pub fn child_pid(&self) -> Option<u32> {
        self.child.id()
    }

    pub fn is_healthy(&mut self) -> bool {
        !self.poisoned && matches!(self.child.try_wait(), Ok(None))
    }

    pub fn is_alive(&mut self) -> bool {
        self.is_healthy()
    }

    /// Gracefully terminates the underlying ACP agent process.
    pub async fn shutdown(&mut self) -> Result<()> {
        self.poisoned = true;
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

    /// Returns a live healthy session for `config`, evicting and respawning if missing,
    /// exited, or poisoned.
    pub async fn get_or_connect(
        &mut self,
        config: AcpSessionConfig,
    ) -> Result<&mut AcpPersistentSession> {
        let key = Self::session_key(&config.project_root, &config.agent.id);
        let needs_spawn = match self.sessions.get_mut(&key) {
            Some(existing) => !existing.is_healthy(),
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

    /// Executes one conversational turn on the pooled session for `config`.
    ///
    /// Transparently evicts and respawns an unhealthy/poisoned session before running the turn,
    /// and immediately evicts the session afterward if the turn left it unhealthy or poisoned.
    pub async fn prompt_turn<F>(
        &mut self,
        config: AcpSessionConfig,
        text: &str,
        on_event: F,
    ) -> Result<AcpTurnResult>
    where
        F: FnMut(AcpStreamEvent),
    {
        let key = Self::session_key(&config.project_root, &config.agent.id);
        let session = self.get_or_connect(config).await?;
        let res = session.prompt_turn(text, on_event).await;
        let unhealthy = self.sessions.get_mut(&key).is_some_and(|s| !s.is_healthy());
        if unhealthy && let Some(mut dead) = self.sessions.remove(&key) {
            let _ = dead.shutdown().await;
        }
        res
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

enum RpcResponseOutcome {
    Result(Value),
    RpcError(Value),
    CancelGraceTimedOut,
}

fn decode_line_bytes(mut raw: Vec<u8>) -> String {
    if raw.last() == Some(&b'\r') {
        raw.pop();
    }
    match String::from_utf8(raw) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    }
}

async fn read_bounded_rpc_line_stateful<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
    state: &mut BoundedLineState,
) -> std::io::Result<Option<BoundedLine>> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if let Some(total) = state.oversized_bytes.take() {
                state.buf.clear();
                return Ok(Some(BoundedLine::OversizedSkipped(total)));
            }
            if state.buf.is_empty() {
                return Ok(None);
            }
            let raw = std::mem::take(&mut state.buf);
            return Ok(Some(BoundedLine::Text(decode_line_bytes(raw))));
        }

        let newline_pos = available.iter().position(|&b| b == b'\n');
        let (chunk, found_newline, consume_len) = match newline_pos {
            Some(pos) => (&available[..pos], true, pos + 1),
            None => (available, false, available.len()),
        };

        if let Some(total) = state.oversized_bytes.as_mut() {
            *total = total.saturating_add(chunk.len());
            reader.consume(consume_len);
            if found_newline {
                let final_total = state.oversized_bytes.take().unwrap_or(0);
                return Ok(Some(BoundedLine::OversizedSkipped(final_total)));
            }
            continue;
        }

        let new_len = state.buf.len().saturating_add(chunk.len());
        if new_len > max_bytes {
            state.buf.clear();
            state.buf.shrink_to_fit();
            reader.consume(consume_len);
            if found_newline {
                return Ok(Some(BoundedLine::OversizedSkipped(new_len)));
            }
            state.oversized_bytes = Some(new_len);
            continue;
        }

        state.buf.extend_from_slice(chunk);
        reader.consume(consume_len);
        if found_newline {
            let raw = std::mem::take(&mut state.buf);
            return Ok(Some(BoundedLine::Text(decode_line_bytes(raw))));
        }
    }
}

pub(crate) async fn read_bounded_rpc_line(
    reader: &mut BufReader<ChildStdout>,
    max_bytes: usize,
) -> std::io::Result<Option<BoundedLine>> {
    let mut state = BoundedLineState::default();
    read_bounded_rpc_line_stateful(reader, max_bytes, &mut state).await
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_rpc_response<F>(
    stdout_reader: &mut BufReader<ChildStdout>,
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
    match wait_for_rpc_response_raw(
        stdout_reader,
        stdin,
        target_id,
        project_root,
        permission_mode,
        cancel_ctx,
        None,
        false,
        tool_traces,
        permission_decisions,
        on_event,
    )
    .await?
    {
        RpcResponseOutcome::Result(val) => Ok(val),
        RpcResponseOutcome::RpcError(err) => bail!("{}", format_acp_rpc_error(&err)),
        RpcResponseOutcome::CancelGraceTimedOut => Ok(json!({ "stopReason": "cancelled" })),
    }
}

fn select_preferred_auth_method(
    init_res: &Value,
    child_env: &std::collections::BTreeMap<String, OsString>,
) -> Option<String> {
    let methods: Vec<&str> = init_res
        .get("authMethods")
        .and_then(Value::as_array)?
        .iter()
        .filter_map(|m| {
            m.get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
        .collect();
    if methods.is_empty() {
        return None;
    }

    let has_non_empty_env = |key: &str| {
        child_env.get(key).is_some_and(|v| !v.is_empty())
            || std::env::var_os(key).is_some_and(|v| !v.is_empty())
    };
    if has_non_empty_env("GEMINI_API_KEY") && methods.contains(&"gemini-api-key") {
        return Some("gemini-api-key".to_string());
    }
    if has_non_empty_env("GOOGLE_GENAI_USE_VERTEXAI") && methods.contains(&"vertex-ai") {
        return Some("vertex-ai".to_string());
    }
    Some(methods[0].to_string())
}

struct InFlightSteerContext<'a> {
    protocol: AcpSteerProtocol,
    session_id: &'a str,
    next_request_id: &'a mut i64,
    steer_rx: &'a mut tokio::sync::mpsc::UnboundedReceiver<String>,
    unconsumed_steers: &'a mut Vec<String>,
}

async fn recv_in_flight_steer(ctx: &mut Option<InFlightSteerContext<'_>>) -> Option<String> {
    match ctx.as_mut() {
        Some(s) if s.protocol.is_supported() => s.steer_rx.recv().await,
        _ => std::future::pending().await,
    }
}

#[allow(clippy::too_many_arguments)]
async fn wait_for_rpc_response_raw<F>(
    stdout_reader: &mut BufReader<ChildStdout>,
    stdin: &Arc<Mutex<ChildStdin>>,
    target_id: i64,
    project_root: &Path,
    permission_mode: PermissionMode,
    cancel_ctx: Option<CancelWaitContext<'_>>,
    mut steer_ctx: Option<InFlightSteerContext<'_>>,
    suppress_session_updates: bool,
    tool_traces: &mut Vec<ToolCallTrace>,
    permission_decisions: &mut Vec<PermissionDecision>,
    on_event: &mut F,
) -> Result<RpcResponseOutcome>
where
    F: FnMut(AcpStreamEvent),
{
    let mut cancel_deadline: Option<tokio::time::Instant> = None;
    let mut line_state = BoundedLineState::default();
    let mut current_target_id = target_id;
    let mut pending_std_steers: Vec<(i64, String)> = Vec::new();
    let mut pending_fx_steers: Vec<(i64, String)> = Vec::new();
    let mut fx_user_chunks_seen: usize = 0;

    loop {
        if let Some(ref ctx) = cancel_ctx
            && ctx.cancel_requested.load(Ordering::SeqCst)
            && cancel_deadline.is_none()
        {
            cancel_deadline = Some(tokio::time::Instant::now() + ctx.grace_timeout);
        }

        let maybe_line = match (&cancel_ctx, cancel_deadline) {
            (Some(_), Some(deadline)) => {
                if tokio::time::Instant::now() >= deadline {
                    return Ok(RpcResponseOutcome::CancelGraceTimedOut);
                }
                tokio::select! {
                    biased;
                    _ = tokio::time::sleep_until(deadline) => {
                        return Ok(RpcResponseOutcome::CancelGraceTimedOut);
                    }
                    line_res = read_bounded_rpc_line_stateful(
                        stdout_reader,
                        MAX_ACP_RPC_LINE_BYTES,
                        &mut line_state,
                    ) => line_res?,
                }
            }
            (Some(ctx), None) => {
                let notified = ctx.cancel_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if ctx.cancel_requested.load(Ordering::SeqCst) {
                    cancel_deadline = Some(tokio::time::Instant::now() + ctx.grace_timeout);
                    continue;
                }
                tokio::select! {
                    biased;
                    _ = notified => {
                        cancel_deadline = Some(tokio::time::Instant::now() + ctx.grace_timeout);
                        continue;
                    }
                    line_res = read_bounded_rpc_line_stateful(
                        stdout_reader,
                        MAX_ACP_RPC_LINE_BYTES,
                        &mut line_state,
                    ) => line_res?,
                    Some(steer_text) = recv_in_flight_steer(&mut steer_ctx) => {
                        if let Some(s) = steer_ctx.as_mut() {
                            let steer_req_id = *s.next_request_id;
                            *s.next_request_id += 1;
                            let wire_msg = match s.protocol {
                                AcpSteerProtocol::SessionSteeringMethod => {
                                    pending_std_steers.push((steer_req_id, steer_text.clone()));
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": steer_req_id,
                                        "method": "_session/steering",
                                        "params": {
                                            "sessionId": s.session_id,
                                            "prompt": [{ "type": "text", "text": steer_text }],
                                            "_meta": {
                                                "steering": {
                                                    "idleBehavior": "promptRequired"
                                                }
                                            }
                                        }
                                    })
                                }
                                AcpSteerProtocol::FxMetaPromptSteer => {
                                    pending_fx_steers.push((steer_req_id, steer_text.clone()));
                                    json!({
                                        "jsonrpc": "2.0",
                                        "id": steer_req_id,
                                        "method": "session/prompt",
                                        "params": {
                                            "sessionId": s.session_id,
                                            "prompt": [{ "type": "text", "text": steer_text }],
                                            "_meta": {
                                                "fx": {
                                                    "steer": true
                                                }
                                            }
                                        }
                                    })
                                }
                                AcpSteerProtocol::None => continue,
                            };
                            send_json_locked(stdin, &wire_msg).await?;
                            tracing::info!(
                                session_id = %s.session_id,
                                protocol = ?s.protocol,
                                steer_req_id,
                                "Sent lossless in-flight steering prompt"
                            );
                            crate::telemetry::record_acp_wire_event(
                                "acp",
                                "steer_in_flight",
                                &format!(
                                    "session={} protocol={:?} id={steer_req_id}",
                                    s.session_id, s.protocol
                                ),
                            );
                        }
                        continue;
                    }
                }
            }
            (None, _) => read_bounded_rpc_line(stdout_reader, MAX_ACP_RPC_LINE_BYTES).await?,
        };

        let line = match maybe_line {
            None => {
                bail!(
                    "ACP agent terminated unexpectedly while awaiting response id={current_target_id}"
                );
            }
            Some(BoundedLine::OversizedSkipped(_skipped_bytes)) => {
                continue;
            }
            Some(BoundedLine::Text(text)) => text,
        };

        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };

        // Handle responses to in-flight `_session/steering` requests (`idleBehavior: "promptRequired"`).
        if msg.get("method").is_none()
            && let Some(resp_id) = msg.get("id").and_then(Value::as_i64)
            && let Some(pos) = pending_std_steers.iter().position(|(id, _)| *id == resp_id)
        {
            let (_sid, text) = pending_std_steers.remove(pos);
            if msg.get("error").is_some_and(|v| !v.is_null())
                && let Some(s) = steer_ctx.as_mut()
            {
                s.unconsumed_steers.push(text);
            }
            continue;
        }

        // Match final response to our active prompt request
        if msg.get("id") == Some(&json!(current_target_id)) && msg.get("method").is_none() {
            if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                if cancel_ctx
                    .as_ref()
                    .map(|c| c.cancel_requested.load(Ordering::SeqCst))
                    .unwrap_or(false)
                {
                    return Ok(RpcResponseOutcome::Result(
                        json!({ "stopReason": "cancelled" }),
                    ));
                }
                return Ok(RpcResponseOutcome::RpcError(err.clone()));
            }
            // Handle the rare 0.1ms race where `fx` finished `current_target_id` just before
            // reading an in-flight `_meta.fx.steer` prompt and started executing it as a turn.
            if fx_user_chunks_seen < pending_fx_steers.len() {
                current_target_id = pending_fx_steers[fx_user_chunks_seen].0;
                fx_user_chunks_seen += 1;
                continue;
            }
            return Ok(RpcResponseOutcome::Result(
                msg.get("result").cloned().unwrap_or_else(|| json!({})),
            ));
        }

        // Dispatch incoming agent -> host notifications and requests
        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            match method {
                "session/update" => {
                    if params
                        .pointer("/update/sessionUpdate")
                        .and_then(Value::as_str)
                        == Some("user_message_chunk")
                    {
                        fx_user_chunks_seen += 1;
                    }
                    if !suppress_session_updates {
                        handle_session_update(&params, tool_traces, on_event);
                    }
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
        "agent_thought_chunk" => {
            if let Some(txt) = upd.pointer("/content/text").and_then(Value::as_str) {
                on_event(AcpStreamEvent::ThoughtDelta(txt.to_string()));
            }
        }
        "tool_call" | "tool_call_update" => {
            let trace = record_tool_call_update(upd, kind, tool_traces);
            on_event(AcpStreamEvent::ToolCallUpdated {
                tool_call_id: trace.tool_call_id.clone(),
                title: trace.title.clone(),
                kind: trace.kind.clone(),
                status: trace.status.clone(),
                locations: trace.locations.clone(),
            });
        }
        "config_option_update" | "config_options_update" => {
            let opts = parse_acp_config_options(upd);
            if !opts.is_empty() {
                on_event(AcpStreamEvent::ConfigOptionsUpdated(opts));
            }
        }
        _ => {}
    }
}

fn record_tool_call_update<'a>(
    upd: &Value,
    update_kind: &str,
    tool_traces: &'a mut Vec<ToolCallTrace>,
) -> &'a ToolCallTrace {
    let tool_call_id = upd
        .get("toolCallId")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| format!("tc-{}", tool_traces.len() + 1));

    let incoming_title = upd
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(String::from);
    let incoming_kind = upd.get("kind").and_then(Value::as_str).map(String::from);
    let incoming_status = upd.get("status").and_then(Value::as_str).map(String::from);
    let incoming_input = upd.get("rawInput").filter(|v| !v.is_null()).cloned();
    let incoming_output = upd.get("rawOutput").filter(|v| !v.is_null()).cloned();
    let incoming_locations = extract_locations(upd);

    if let Some(pos) = tool_traces
        .iter()
        .position(|t| t.tool_call_id == tool_call_id)
    {
        let existing = &mut tool_traces[pos];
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
        return &tool_traces[pos];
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
        title,
        kind: incoming_kind,
        status,
        raw_input: incoming_input,
        raw_output: incoming_output,
        locations: incoming_locations,
        updates_count: 1,
    };
    tool_traces.push(trace);
    tool_traces
        .last()
        .expect("just pushed ToolCallTrace into tool_traces")
}

pub(crate) fn extract_locations(obj: &Value) -> Vec<String> {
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

pub(crate) fn evaluate_permission_request(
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

    let is_command_exec = is_command_execution_request(params, tool_kind);
    let is_read_only_kind = !is_command_exec
        && matches!(
            tool_kind.to_ascii_lowercase().as_str(),
            "read" | "search" | "think"
        );

    let find_outside_target = |read_only: bool| -> Option<String> {
        let candidate_paths = extract_permission_paths(params);
        for raw in candidate_paths {
            let check = if read_only {
                resolve_sandboxed_read_path(project_root, &raw)
            } else {
                resolve_sandboxed_write_path(project_root, &raw)
            };
            if check.is_err() {
                return Some(raw);
            }
        }
        None
    };

    let (approved, reason) = match mode {
        PermissionMode::ReadOnly => {
            if !is_read_only_kind {
                (
                    false,
                    format!("Mutating permission '{tool_kind}' denied in ReadOnly mode"),
                )
            } else if let Some(escaped) = find_outside_target(true) {
                (
                    false,
                    format!("Permission targeting outside project root denied: {escaped}"),
                )
            } else {
                (true, format!("Read-only permission '{tool_kind}' allowed"))
            }
        }
        PermissionMode::AutoApproveWorkspace => {
            if let Some(escaped) = find_outside_target(is_read_only_kind) {
                (
                    false,
                    format!("Permission targeting outside project root denied: {escaped}"),
                )
            } else if is_command_exec {
                match validate_workspace_execute_permission(params, project_root) {
                    Ok(()) => (
                        true,
                        "Approved workspace-scoped execute command by AutoApproveWorkspace policy"
                            .to_string(),
                    ),
                    Err(denial_reason) => (false, denial_reason),
                }
            } else {
                (true, "Approved by AutoApproveWorkspace policy".to_string())
            }
        }
    };

    if !approved {
        tracing::warn!(
            tool_kind,
            tool_title = tool_title.as_deref().unwrap_or(""),
            reason = %reason,
            "ACP permission request denied by sandbox policy"
        );
    }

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

fn visit_permission_objects(params: &Value, mut f: impl FnMut(&Value)) {
    if let Some(tc) = params.get("toolCall") {
        f(tc);
        if let Some(raw_input) = tc.get("rawInput") {
            f(raw_input);
            if let Some(raw_str) = raw_input.as_str()
                && let Ok(parsed) = serde_json::from_str::<Value>(raw_str)
            {
                f(&parsed);
            }
        }
    }
    f(params);
    if let Some(raw_input) = params.get("rawInput") {
        f(raw_input);
        if let Some(raw_str) = raw_input.as_str()
            && let Ok(parsed) = serde_json::from_str::<Value>(raw_str)
        {
            f(&parsed);
        }
    }
}

fn is_execute_identifier(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "execute" | "bash" | "shell" | "terminal" | "run_command" | "cmd"
    )
}

fn is_command_execution_request(params: &Value, tool_kind: &str) -> bool {
    if is_execute_identifier(tool_kind) {
        return true;
    }
    let mut detected = false;
    visit_permission_objects(params, |obj| {
        if detected {
            return;
        }
        for key in ["kind", "name", "toolName", "tool_name", "tool", "title"] {
            if let Some(val) = obj.get(key).and_then(Value::as_str)
                && is_execute_identifier(val)
            {
                detected = true;
                return;
            }
        }
        if obj.get("command").is_some_and(|v| !v.is_null())
            || obj.get("cmd").is_some_and(|v| !v.is_null())
        {
            detected = true;
        }
    });
    detected
}

const FORBIDDEN_SHELL_PATTERNS: &[&str] = &[
    "..", "~/", "$HOME", "${HOME}", "$(", "$", ">", "<", "|", ";", "&", "`", "\n", "\r", "\0",
];

fn validate_workspace_execute_permission(
    params: &Value,
    project_root: &Path,
) -> std::result::Result<(), String> {
    let mut cwds: Vec<String> = Vec::new();
    let mut cmd_strings: Vec<String> = Vec::new();
    let mut arg_strings: Vec<String> = Vec::new();
    let mut cmd_argv: Vec<String> = Vec::new();
    let mut arg_items: Vec<String> = Vec::new();
    let mut invocations: Vec<Vec<String>> = Vec::new();
    let mut parse_err: Option<String> = None;

    visit_permission_objects(params, |obj| {
        if parse_err.is_some() {
            return;
        }
        let mut obj_cmd_tokens: Vec<String> = Vec::new();
        let mut obj_arg_tokens: Vec<String> = Vec::new();

        for cwd_key in ["cwd", "directory", "working_directory", "workingDirectory"] {
            if let Some(val) = obj.get(cwd_key)
                && !val.is_null()
            {
                if let Some(s) = val.as_str() {
                    if s.trim().is_empty() {
                        parse_err = Some(
                            "Execute permission denied in AutoApproveWorkspace: empty cwd"
                                .to_string(),
                        );
                        return;
                    }
                    cwds.push(s.to_string());
                } else {
                    parse_err = Some(format!(
                        "Execute permission denied in AutoApproveWorkspace: non-string '{cwd_key}'"
                    ));
                    return;
                }
            }
        }

        for cmd_key in ["command", "cmd"] {
            if let Some(val) = obj.get(cmd_key)
                && !val.is_null()
            {
                if let Some(s) = val.as_str() {
                    cmd_strings.push(s.to_string());
                    obj_cmd_tokens.extend(split_command_tokens(s));
                } else if let Some(arr) = val.as_array() {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            cmd_argv.push(s.to_string());
                            obj_cmd_tokens.push(s.to_string());
                        } else {
                            parse_err = Some(format!(
                                "Execute permission denied in AutoApproveWorkspace: non-string element in '{cmd_key}'"
                            ));
                            return;
                        }
                    }
                } else {
                    parse_err = Some(format!(
                        "Execute permission denied in AutoApproveWorkspace: unsupported '{cmd_key}' value"
                    ));
                    return;
                }
            }
        }

        if let Some(args_val) = obj.get("args")
            && !args_val.is_null()
        {
            if let Some(arr) = args_val.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        arg_items.push(s.to_string());
                        obj_arg_tokens.push(s.to_string());
                    } else {
                        parse_err = Some(
                            "Execute permission denied in AutoApproveWorkspace: non-string element in 'args'"
                                .to_string(),
                        );
                        return;
                    }
                }
            } else if let Some(s) = args_val.as_str() {
                arg_strings.push(s.to_string());
                obj_arg_tokens.extend(split_command_tokens(s));
            } else {
                parse_err = Some(
                    "Execute permission denied in AutoApproveWorkspace: unsupported 'args' value"
                        .to_string(),
                );
            }
        }

        if !obj_cmd_tokens.is_empty() {
            obj_cmd_tokens.extend(obj_arg_tokens);
            invocations.push(obj_cmd_tokens);
        }
    });

    if let Some(err) = parse_err {
        return Err(err);
    }

    // 1. Require explicit `cwd` / `directory` / `working_directory` inside `project_root`.
    if cwds.is_empty() {
        return Err(
            "Execute permission denied in AutoApproveWorkspace: missing explicit workspace cwd"
                .to_string(),
        );
    }
    for cwd in &cwds {
        if resolve_sandboxed_write_path(project_root, cwd).is_err() {
            return Err(format!(
                "Execute permission denied in AutoApproveWorkspace: cwd outside project root: {cwd}"
            ));
        }
    }

    // 2. Require a non-empty command and deny shell escapes / redirection / chaining / outside paths.
    let has_non_empty_command = cmd_strings
        .iter()
        .chain(cmd_argv.iter())
        .any(|s| !s.trim().is_empty());
    if !has_non_empty_command {
        return Err("Execute permission denied in AutoApproveWorkspace: empty command".to_string());
    }

    for raw in cmd_strings
        .iter()
        .chain(arg_strings.iter())
        .chain(cmd_argv.iter())
        .chain(arg_items.iter())
    {
        for pat in FORBIDDEN_SHELL_PATTERNS {
            if raw.contains(pat) {
                return Err(format!(
                    "Execute permission denied in AutoApproveWorkspace: forbidden shell token '{pat}'"
                ));
            }
        }
    }

    // 3. Reject dangerous meta-runners and inline script evaluation in shells/interpreters.
    let mut all_arg_tokens: Vec<String> = arg_items.clone();
    for arg_str in &arg_strings {
        all_arg_tokens.extend(split_command_tokens(arg_str));
    }

    for inv in &invocations {
        validate_execute_invocation(inv)?;
    }
    for cmd_str in &cmd_strings {
        let mut tokens = split_command_tokens(cmd_str);
        validate_execute_invocation(&tokens)?;
        if !all_arg_tokens.is_empty() {
            tokens.extend(all_arg_tokens.iter().cloned());
            validate_execute_invocation(&tokens)?;
        }
    }
    if !cmd_argv.is_empty() {
        let combined: Vec<String> = cmd_argv
            .iter()
            .chain(all_arg_tokens.iter())
            .cloned()
            .collect();
        validate_execute_invocation(&combined)?;
    }

    for cmd_str in cmd_strings.iter().chain(arg_strings.iter()) {
        for tok in split_command_tokens(cmd_str) {
            validate_execute_token(project_root, &tok)?;
        }
    }

    for raw_arg in cmd_argv.iter().chain(arg_items.iter()) {
        validate_execute_token(project_root, raw_arg)?;
        // If `raw_arg` is already a validated whole path (e.g. inside a workspace whose path
        // contains spaces), do not split it on whitespace; otherwise also inspect sub-tokens
        // so `args: ["-c", "cat /etc/passwd"]` cannot smuggle outside paths.
        let is_validated_whole_path = raw_arg.starts_with('/')
            || raw_arg.starts_with("@project/")
            || raw_arg.starts_with("file://");
        if !is_validated_whole_path {
            for tok in split_command_tokens(raw_arg) {
                validate_execute_token(project_root, &tok)?;
            }
        }
    }

    Ok(())
}

fn is_env_assignment_token(tok: &str) -> bool {
    let Some((name, _)) = tok.split_once('=') else {
        return false;
    };
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_shell_or_interpreter_basename(basename: &str) -> bool {
    matches!(
        basename,
        "sh" | "bash"
            | "zsh"
            | "dash"
            | "ksh"
            | "fish"
            | "csh"
            | "tcsh"
            | "python"
            | "python3"
            | "node"
            | "deno"
            | "bun"
            | "ruby"
            | "perl"
            | "php"
            | "lua"
            | "swift"
            | "awk"
    ) || basename.starts_with("python3.")
}

fn is_inline_eval_flag(arg: &str) -> bool {
    if matches!(arg, "-c" | "-e" | "-p" | "--eval" | "--print")
        || arg.starts_with("--eval=")
        || arg.starts_with("--print=")
    {
        return true;
    }
    if let Some(short) = arg.strip_prefix('-')
        && !short.is_empty()
        && !short.starts_with('-')
    {
        if matches!(short, "help" | "version") {
            return false;
        }
        if short.starts_with('c') || short.starts_with('e') || short.starts_with('p') {
            return true;
        }
        if !short.starts_with('W') && !short.starts_with('X') {
            if short.len() <= 5
                && short.bytes().all(|b| b.is_ascii_alphabetic())
                && short.bytes().any(|b| matches!(b, b'c' | b'e' | b'p'))
            {
                return true;
            }
            if short
                .bytes()
                .take(4)
                .take_while(|b| b.is_ascii_alphabetic())
                .any(|b| matches!(b, b'c' | b'e'))
            {
                return true;
            }
        }
    }
    false
}

fn validate_execute_invocation(tokens: &[String]) -> std::result::Result<(), String> {
    validate_execute_invocation_inner(tokens, 0)
}

fn validate_execute_invocation_inner(
    tokens: &[String],
    depth: usize,
) -> std::result::Result<(), String> {
    if depth > 8 {
        return Err(
            "Execute permission denied in AutoApproveWorkspace: nested wrapper command depth exceeded"
                .to_string(),
        );
    }

    let Some(exe_idx) = tokens.iter().position(|t| !is_env_assignment_token(t)) else {
        return Ok(());
    };
    let prog = &tokens[exe_idx];
    let args = &tokens[exe_idx + 1..];
    let basename = Path::new(prog)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(prog)
        .to_ascii_lowercase();

    if matches!(basename.as_str(), "osascript" | "eval" | "xargs") {
        return Err(format!(
            "Execute permission denied in AutoApproveWorkspace: forbidden command '{basename}'"
        ));
    }

    if basename == "find" {
        for arg in args {
            if matches!(
                arg.as_str(),
                "-exec" | "-execdir" | "-ok" | "-okdir" | "-delete"
            ) {
                return Err(format!(
                    "Execute permission denied in AutoApproveWorkspace: forbidden find flag '{arg}'"
                ));
            }
        }
    }

    if is_shell_or_interpreter_basename(&basename) {
        for arg in args {
            if is_inline_eval_flag(arg) || (basename == "deno" && arg == "eval") {
                return Err(format!(
                    "Execute permission denied in AutoApproveWorkspace: inline code execution '{basename} {arg}' is not allowed"
                ));
            }
        }
    }

    if basename == "env" {
        let mut i = 0;
        while i < args.len() {
            let arg = args[i].as_str();
            if arg == "--" {
                i += 1;
                break;
            }
            if arg == "-S" || arg == "--split-string" {
                if let Some(split_val) = args.get(i + 1) {
                    let mut expanded = split_command_tokens(split_val);
                    expanded.extend(args[i + 2..].iter().cloned());
                    return validate_execute_invocation_inner(&expanded, depth + 1);
                }
                return Err(
                    "Execute permission denied in AutoApproveWorkspace: incomplete 'env -S'"
                        .to_string(),
                );
            }
            if let Some(split_val) = arg
                .strip_prefix("--split-string=")
                .or_else(|| arg.strip_prefix("-S").filter(|s| !s.is_empty()))
            {
                let mut expanded = split_command_tokens(split_val);
                expanded.extend(args[i + 1..].iter().cloned());
                return validate_execute_invocation_inner(&expanded, depth + 1);
            }
            if matches!(
                arg,
                "-u" | "--unset" | "-C" | "--chdir" | "-P" | "-a" | "--argv0"
            ) {
                i += 2;
                continue;
            }
            if arg == "-" || arg.starts_with('-') {
                if matches!(arg, "-c" | "-e" | "--eval") || arg.starts_with("--eval=") {
                    return Err(format!(
                        "Execute permission denied in AutoApproveWorkspace: inline code flag '{arg}' via env is not allowed"
                    ));
                }
                i += 1;
                continue;
            }
            if is_env_assignment_token(arg) {
                i += 1;
                continue;
            }
            break;
        }
        if i < args.len() {
            validate_execute_invocation_inner(&args[i..], depth + 1)?;
        }
    } else if matches!(basename.as_str(), "command" | "exec" | "nohup") {
        let mut i = 0;
        while i < args.len() {
            let arg = args[i].as_str();
            if arg == "--" {
                i += 1;
                break;
            }
            if basename == "exec" && arg == "-a" {
                i += 2;
                continue;
            }
            if arg.starts_with('-') {
                i += 1;
                continue;
            }
            break;
        }
        if i < args.len() {
            validate_execute_invocation_inner(&args[i..], depth + 1)?;
        }
    }

    Ok(())
}

fn split_command_tokens(cmd: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = cmd.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '\\' => {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                c => cur.push(c),
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn validate_execute_token(project_root: &Path, tok: &str) -> std::result::Result<(), String> {
    for pat in FORBIDDEN_SHELL_PATTERNS {
        if tok.contains(pat) {
            return Err(format!(
                "Execute permission denied in AutoApproveWorkspace: forbidden shell token '{pat}'"
            ));
        }
    }

    check_execute_path_candidate(project_root, tok)?;

    if let Some((_, rhs)) = tok.split_once('=') {
        let trimmed_rhs = rhs
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| rhs.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(rhs);
        if !trimmed_rhs.is_empty() {
            check_execute_path_candidate(project_root, trimmed_rhs)?;
        }
    }

    if tok.starts_with('-')
        && tok.len() > 2
        && tok.as_bytes()[1].is_ascii_alphabetic()
        && tok.as_bytes()[2] == b'/'
    {
        check_execute_path_candidate(project_root, &tok[2..])?;
    }

    Ok(())
}

fn check_execute_path_candidate(
    project_root: &Path,
    cand: &str,
) -> std::result::Result<(), String> {
    if cand.is_empty() {
        return Ok(());
    }
    if cand == "~" || cand.starts_with('~') {
        return Err(format!(
            "Execute permission denied in AutoApproveWorkspace: home directory path '{cand}'"
        ));
    }
    if cand == "@external" || cand.starts_with("@external/") {
        return Err(format!(
            "Execute permission denied in AutoApproveWorkspace: @external path forbidden in execute: {cand}"
        ));
    }
    let is_explicit_path_ref =
        cand.starts_with('/') || cand.starts_with("@project/") || cand.starts_with("file://");
    if is_explicit_path_ref || project_root.exists() {
        resolve_sandboxed_write_path(project_root, cand).map_err(|_| {
            format!(
                "Execute permission denied in AutoApproveWorkspace: path outside project root: {cand}"
            )
        })?;
    }
    Ok(())
}

fn extract_permission_paths(params: &Value) -> Vec<String> {
    let mut out = Vec::new();
    visit_permission_objects(params, |obj| {
        out.extend(
            extract_locations(obj)
                .into_iter()
                .filter(|p| !p.trim().is_empty()),
        );
        for key in [
            "path",
            "file_path",
            "filePath",
            "target_path",
            "targetPath",
            "destination",
            "dest_path",
            "destPath",
            "cwd",
            "directory",
            "working_directory",
            "workingDirectory",
        ] {
            if let Some(p) = obj.get(key).and_then(Value::as_str)
                && !p.trim().is_empty()
            {
                out.push(p.to_string());
            }
        }
        for arr_key in ["paths", "files"] {
            if let Some(arr) = obj.get(arr_key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(p) = item.as_str()
                        && !p.trim().is_empty()
                    {
                        out.push(p.to_string());
                    }
                }
            }
        }
    });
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
    let resolved = match resolve_sandboxed_read_path(project_root, raw) {
        Ok(path) => path,
        Err(_) => {
            return json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32003,
                    "message": "Sandbox violation: read path outside project workspace denied"
                }
            });
        }
    };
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

pub(crate) fn slice_text_lines(content: &str, line: Option<u64>, limit: Option<u64>) -> String {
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

pub(crate) fn is_viva_timeline_html_target(project_root: &Path, target: &Path) -> bool {
    let canon_root = canonicalize_or_normalize(project_root);
    let canon_target = canonicalize_or_normalize(target);
    let Ok(rel) = canon_target.strip_prefix(&canon_root) else {
        return false;
    };
    let mut comps = rel.components();
    let Some(Component::Normal(first)) = comps.next() else {
        return false;
    };
    if first != "source" {
        return false;
    }
    match (comps.next(), comps.next(), comps.next()) {
        (Some(Component::Normal(second)), None, None) => second == "flova.html",
        (Some(Component::Normal(second)), Some(Component::Normal(file)), None)
            if second == "timelines" =>
        {
            Path::new(file)
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("html"))
        }
        _ => false,
    }
}

fn validate_viva_timeline_html_content(
    project_root: &Path,
    target: &Path,
    content: &str,
) -> std::result::Result<(), String> {
    let raw_diags = viva_timeline::validate_raw_timeline_html(content);
    let mut errors: Vec<String> = raw_diags
        .into_iter()
        .filter(|d| d.severity == viva_timeline::DiagnosticSeverity::Error)
        .map(|d| format!("{} ({})", d.code, d.message))
        .collect();

    let canon_root = canonicalize_or_normalize(project_root);
    let canon_target = canonicalize_or_normalize(target);
    let is_root_flova_manifest_candidate = canon_target
        .strip_prefix(&canon_root)
        .is_ok_and(|rel| rel == Path::new("source").join("flova.html"))
        && content.contains("data-fc-project")
        && !content.contains("data-composition-id")
        && !content.contains("<video")
        && !content.contains("<audio")
        && !content.contains("<section");

    if is_root_flova_manifest_candidate {
        if !content.contains("</main>") {
            errors.push("FC1001 (Missing closing </main> tag in project manifest)".to_string());
        }
        match viva_timeline::parse_project_manifest_html(content) {
            Ok(manifest) => {
                if manifest.sequences.is_empty() {
                    errors.push(
                        "FC1001 (Project manifest contains no declared sequences)".to_string(),
                    );
                }
            }
            Err(err) => errors.push(format!("Failed to parse project manifest HTML: {err}")),
        }
    } else {
        match viva_timeline::TimelineDocument::from_html(content) {
            Ok(doc) => {
                let catalog = viva_effects::global_catalog();
                for d in doc.validate(|id| catalog.contains(id)) {
                    if d.severity == viva_timeline::DiagnosticSeverity::Error {
                        errors.push(format!("{} ({})", d.code, d.message));
                    }
                }
            }
            Err(err) => {
                errors.push(format!("Timeline HTML parse error: {err}"));
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Refused invalid Viva timeline HTML write: {}",
            errors.join("; ")
        ))
    }
}

fn write_file_atomically(target: &Path, content: &str) -> std::io::Result<()> {
    static ATOMIC_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);
    let parent = target.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Target path has no parent directory: {}", target.display()),
        )
    })?;
    std::fs::create_dir_all(parent)?;
    let seq = ATOMIC_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".viva-acp-write-{}-{seq}.tmp", std::process::id()));
    if let Err(err) = std::fs::write(&tmp_path, content) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, target) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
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
            if is_viva_timeline_html_target(project_root, &target)
                && let Err(msg) =
                    validate_viva_timeline_html_content(project_root, &target, content)
            {
                return (
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": { "code": -32005, "message": msg }
                    }),
                    PermissionDecision {
                        request_method: "fs/write_text_file".to_string(),
                        tool_title: Some(raw.to_string()),
                        approved: false,
                        reason: msg,
                    },
                );
            }

            match write_file_atomically(&target, content) {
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

/// Resolves a read target for `fs/read_text_file` and guarantees it stays strictly inside
/// the canonicalized `project_root`, OR matches an explicitly imported `@external/...` file
/// persisted in `<project_root>/.viva/media-map.json`.
///
/// Rejects path traversal (`..`), arbitrary external absolute paths, home-directory (`~/...`)
/// escapes, and symlinks pointing outside the project workspace.
pub fn resolve_sandboxed_read_path(project_root: &Path, raw_path: &str) -> Result<PathBuf> {
    const SANDBOX_DENIED: &str = "Sandbox violation: read path outside project workspace denied";
    let canon_root = std::fs::canonicalize(project_root)
        .with_context(|| format!("{SANDBOX_DENIED}: cannot canonicalize project root"))?;
    let candidate = build_candidate_path(&canon_root, raw_path, true)
        .map_err(|_| anyhow::anyhow!("{SANDBOX_DENIED}: {raw_path}"))?;
    let canon_target = resolve_canonical_allowing_nonexistent_tail(&candidate)
        .map_err(|_| anyhow::anyhow!("{SANDBOX_DENIED}: {raw_path}"))?;
    if canon_target.starts_with(&canon_root)
        || is_authorized_external_media_path(&canon_root, &canon_target)
    {
        return Ok(canon_target);
    }
    bail!("{SANDBOX_DENIED}: {raw_path}")
}

/// Resolves a write target and guarantees it stays strictly inside `project_root`,
/// rejecting path traversal (`..`), external absolute paths, and symlink escapes.
pub(crate) fn resolve_sandboxed_write_path(project_root: &Path, raw_path: &str) -> Result<PathBuf> {
    if raw_path.trim().is_empty() {
        bail!("Write outside Viva project root refused: empty path");
    }
    let canonical_root = canonicalize_or_normalize(project_root);
    let candidate = build_candidate_path(&canonical_root, raw_path, false)
        .map_err(|_| anyhow::anyhow!("Write outside Viva project root refused: {raw_path}"))?;
    let resolved = resolve_canonical_allowing_nonexistent_tail(&candidate)
        .map_err(|_| anyhow::anyhow!("Write outside Viva project root refused: {raw_path}"))?;
    if !resolved.starts_with(&canonical_root) {
        bail!("Write outside Viva project root refused: {raw_path}");
    }
    Ok(resolved)
}

fn build_candidate_path(
    canon_root: &Path,
    raw_path: &str,
    allow_external_uri: bool,
) -> Result<PathBuf> {
    if raw_path.trim().is_empty() || raw_path.contains('\0') {
        bail!("empty or invalid path");
    }
    if let Some(rel) = raw_path.strip_prefix("@project/") {
        if rel.is_empty() || Path::new(rel).is_absolute() {
            bail!("invalid @project/ path: {raw_path}");
        }
        return Ok(canon_root.join(rel));
    }
    if let Some(ext) = raw_path.strip_prefix("@external/") {
        if !allow_external_uri {
            bail!("@external/ URI not permitted: {raw_path}");
        }
        let trimmed = ext.trim_start_matches('/');
        if trimmed.is_empty() {
            bail!("invalid @external/ path: {raw_path}");
        }
        return Ok(PathBuf::from(format!("/{trimmed}")));
    }
    if let Some(rest) = raw_path.strip_prefix("file://") {
        let path_part = rest.strip_prefix("localhost").unwrap_or(rest);
        if path_part.is_empty() {
            bail!("invalid file:// URI: {raw_path}");
        }
        let p = Path::new(path_part);
        return if p.is_absolute() {
            Ok(p.to_path_buf())
        } else {
            Ok(canon_root.join(p))
        };
    }
    if raw_path == "~" || raw_path.starts_with("~/") {
        let home = std::env::var_os("HOME")
            .filter(|h| !h.is_empty() && Path::new(h).is_absolute())
            .ok_or_else(|| anyhow::anyhow!("cannot resolve home directory for {raw_path}"))?;
        let mut p = PathBuf::from(home);
        if let Some(rest) = raw_path.strip_prefix("~/")
            && !rest.is_empty()
        {
            p.push(rest);
        }
        return Ok(p);
    }
    let p = Path::new(raw_path);
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        Ok(canon_root.join(p))
    }
}

fn is_authorized_external_media_path(canon_root: &Path, canon_target: &Path) -> bool {
    let map_path = crate::editorial_tools::media_map_path(canon_root);
    let Ok(canon_map_path) = std::fs::canonicalize(&map_path) else {
        return false;
    };
    if !canon_map_path.starts_with(canon_root) {
        return false;
    }
    let Ok(bytes) = std::fs::read(&canon_map_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return false;
    };
    let Some(assets) = val.get("assets") else {
        return false;
    };

    let mut check_entry = |entry: &Value| -> bool {
        let Some(media_path) = entry.get("media_path").and_then(Value::as_str) else {
            return false;
        };
        let Some(ext_rel) = media_path.strip_prefix("@external/") else {
            return false;
        };
        let trimmed = ext_rel.trim_start_matches('/');
        if trimmed.is_empty() {
            return false;
        }
        let disk_path = PathBuf::from(format!("/{trimmed}"));
        let Ok(canon_asset) = std::fs::canonicalize(&disk_path) else {
            return false;
        };
        canon_asset.is_file() && canon_asset == canon_target
    };

    match assets {
        Value::Object(map) => map.values().any(&mut check_entry),
        Value::Array(arr) => arr.iter().any(&mut check_entry),
        _ => false,
    }
}

fn canonicalize_or_normalize(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    resolve_canonical_allowing_nonexistent_tail(&abs).unwrap_or(abs)
}

enum OwnedComponent {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

fn to_owned_components(path: &Path) -> Vec<OwnedComponent> {
    path.components()
        .map(|c| match c {
            Component::Prefix(p) => OwnedComponent::Prefix(p.as_os_str().to_os_string()),
            Component::RootDir => OwnedComponent::RootDir,
            Component::CurDir => OwnedComponent::CurDir,
            Component::ParentDir => OwnedComponent::ParentDir,
            Component::Normal(s) => OwnedComponent::Normal(s.to_os_string()),
        })
        .collect()
}

/// Resolves symlinks and `..` components in OS order even when the final target (or an
/// intermediate directory, or a dangling symlink target) does not exist on disk yet.
fn resolve_canonical_allowing_nonexistent_tail(path: &Path) -> Result<PathBuf> {
    if let Ok(exact) = std::fs::canonicalize(path) {
        return Ok(exact);
    }

    const MAX_SYMLINK_EXPANSIONS: usize = 40;
    let mut symlink_expansions = 0usize;
    let mut current = PathBuf::new();
    let mut pending: VecDeque<OwnedComponent> = to_owned_components(path).into();

    while let Some(comp) = pending.pop_front() {
        match comp {
            OwnedComponent::Prefix(p) => current.push(p),
            OwnedComponent::RootDir => current.push(std::path::MAIN_SEPARATOR_STR),
            OwnedComponent::CurDir => {}
            OwnedComponent::ParentDir => {
                current.pop();
            }
            OwnedComponent::Normal(seg) => {
                current.push(&seg);
                if let Ok(meta) = std::fs::symlink_metadata(&current) {
                    if meta.file_type().is_symlink() {
                        symlink_expansions += 1;
                        if symlink_expansions > MAX_SYMLINK_EXPANSIONS {
                            bail!("Too many levels of symbolic links");
                        }
                        let link_target = std::fs::read_link(&current)?;
                        current.pop();
                        if link_target.is_absolute() {
                            current.clear();
                        }
                        for next_comp in to_owned_components(&link_target).into_iter().rev() {
                            pending.push_front(next_comp);
                        }
                    } else if let Ok(canon) = std::fs::canonicalize(&current) {
                        current = canon;
                    }
                }
            }
        }
    }

    Ok(current)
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
            env: std::collections::BTreeMap::new(),
            is_custom: false,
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

    #[test]
    fn test_fs_read_text_file_sandbox_blocks_absolute_relative_and_symlink_escapes() {
        let base = unique_temp_dir("read-sandbox");
        let workspace = base.join("nested").join("project");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("seed.txt"), "inside-workspace-secret").unwrap();

        let outside_secret = base.join("outside_secret.txt");
        std::fs::write(&outside_secret, "top-secret-outside").unwrap();

        // Inside-workspace symlinks pointing outside
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_secret, workspace.join("escape_link.txt")).unwrap();
            let dangling_outside = base.join("nonexistent_dangling_target.txt");
            std::os::unix::fs::symlink(&dangling_outside, workspace.join("dangling_escape.txt"))
                .unwrap();
            let outside_subdir = base.join("outside_sub");
            std::fs::create_dir_all(&outside_subdir).unwrap();
            std::os::unix::fs::symlink(&outside_subdir, workspace.join("dir_link")).unwrap();
        }

        // 1. Absolute path outside workspace (/etc/hosts) -> rejected with -32003
        let hosts_reply =
            handle_fs_read_text_file(&json!(1), &json!({ "path": "/etc/hosts" }), &workspace);
        assert_eq!(hosts_reply["error"]["code"], -32003);
        assert_eq!(
            hosts_reply["error"]["message"],
            "Sandbox violation: read path outside project workspace denied"
        );
        assert!(resolve_sandboxed_read_path(&workspace, "/etc/hosts").is_err());

        // 2. Relative `..` traversal to existing outside file -> rejected with -32003
        let rel_reply = handle_fs_read_text_file(
            &json!(2),
            &json!({ "path": "../../outside_secret.txt" }),
            &workspace,
        );
        assert_eq!(rel_reply["error"]["code"], -32003);
        assert_eq!(
            rel_reply["error"]["message"],
            "Sandbox violation: read path outside project workspace denied"
        );
        assert!(resolve_sandboxed_read_path(&workspace, "../../outside_secret.txt").is_err());

        // 3. Relative `..` traversal to NONEXISTENT outside file -> rejected with -32003 BEFORE -32001
        let missing_outside_reply = handle_fs_read_text_file(
            &json!(3),
            &json!({ "path": "../../does_not_exist_outside.txt" }),
            &workspace,
        );
        assert_eq!(missing_outside_reply["error"]["code"], -32003);

        // 4. Inside-workspace symlink pointing outside -> rejected with -32003
        #[cfg(unix)]
        {
            let symlink_reply = handle_fs_read_text_file(
                &json!(4),
                &json!({ "path": "escape_link.txt" }),
                &workspace,
            );
            assert_eq!(symlink_reply["error"]["code"], -32003);
            assert!(resolve_sandboxed_read_path(&workspace, "escape_link.txt").is_err());

            // Dangling symlink pointing outside -> rejected with -32003 on BOTH read and write
            let dangling_read = handle_fs_read_text_file(
                &json!(5),
                &json!({ "path": "dangling_escape.txt" }),
                &workspace,
            );
            assert_eq!(dangling_read["error"]["code"], -32003);
            let (dangling_write, _) = handle_fs_write_text_file(
                &json!(6),
                &json!({ "path": "dangling_escape.txt", "content": "pwn" }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert_eq!(dangling_write["error"]["code"], -32003);
            assert!(!base.join("nonexistent_dangling_target.txt").exists());

            // Symlink directory + `..` escape (`dir_link/../outside_secret.txt`) -> rejected with -32003
            let dir_link_escape = handle_fs_read_text_file(
                &json!(7),
                &json!({ "path": "dir_link/../outside_secret.txt" }),
                &workspace,
            );
            assert_eq!(dir_link_escape["error"]["code"], -32003);
            let dir_link_nonexistent = handle_fs_read_text_file(
                &json!(8),
                &json!({ "path": "dir_link/../nonexistent_outside.txt" }),
                &workspace,
            );
            assert_eq!(dir_link_nonexistent["error"]["code"], -32003);
        }

        // 5. Home directory & file:// & @project/ escapes -> rejected with -32003
        for escaped in [
            "~/.ssh/id_rsa",
            "file:///etc/hosts",
            "@project/../../outside_secret.txt",
            "@project//etc/hosts",
        ] {
            let reply =
                handle_fs_read_text_file(&json!(9), &json!({ "path": escaped }), &workspace);
            assert_eq!(
                reply["error"]["code"], -32003,
                "Expected -32003 for escaped path: {escaped}"
            );
        }

        // 6. Valid inside-workspace reads succeed (relative & @project/)
        let ok_rel =
            handle_fs_read_text_file(&json!(10), &json!({ "path": "seed.txt" }), &workspace);
        assert_eq!(ok_rel["result"]["content"], "inside-workspace-secret");
        let ok_proj = handle_fs_read_text_file(
            &json!(11),
            &json!({ "path": "@project/seed.txt" }),
            &workspace,
        );
        assert_eq!(ok_proj["result"]["content"], "inside-workspace-secret");

        // 7. Nonexistent file strictly inside workspace returns -32001 (read error), not -32003
        let missing_inside = handle_fs_read_text_file(
            &json!(12),
            &json!({ "path": "missing_inside.txt" }),
            &workspace,
        );
        assert_eq!(missing_inside["error"]["code"], -32001);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_fs_read_text_file_allows_authorized_external_media_map_asset_only() {
        let base = unique_temp_dir("external-allowlist");
        let workspace = base.join("project");
        let external_dir = base.join("external_media");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();

        let authorized_file = external_dir.join("imported_script.txt");
        let unauthorized_sibling = external_dir.join("private_sibling.txt");
        std::fs::write(&authorized_file, "authorized-external-content").unwrap();
        std::fs::write(&unauthorized_sibling, "unauthorized-sibling-secret").unwrap();

        let canon_auth = std::fs::canonicalize(&authorized_file).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_auth
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );

        let mut media_map = viva_coreai::MediaMap::default();
        media_map.assets.insert(
            "ext-transcript".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "ext-transcript".to_string(),
                display_name: "imported_script.txt".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 1.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: std::collections::HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&workspace, &media_map)
            .expect("persist .viva/media-map.json");

        // Reading authorized @external/... via URI succeeds
        let resolved_uri = resolve_sandboxed_read_path(&workspace, &ext_uri)
            .expect("authorized @external URI should resolve");
        assert_eq!(resolved_uri, canon_auth);
        let uri_reply =
            handle_fs_read_text_file(&json!(1), &json!({ "path": ext_uri }), &workspace);
        assert_eq!(
            uri_reply["result"]["content"],
            "authorized-external-content"
        );

        // Reading authorized external file via its absolute path also succeeds
        let abs_reply = handle_fs_read_text_file(
            &json!(2),
            &json!({ "path": authorized_file.to_string_lossy() }),
            &workspace,
        );
        assert_eq!(
            abs_reply["result"]["content"],
            "authorized-external-content"
        );

        // Unauthorized sibling in the same external directory MUST be rejected with -32003
        let canon_unauth = std::fs::canonicalize(&unauthorized_sibling).unwrap();
        let unauth_uri = format!(
            "@external/{}",
            canon_unauth
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        let sibling_abs_reply = handle_fs_read_text_file(
            &json!(3),
            &json!({ "path": unauthorized_sibling.to_string_lossy() }),
            &workspace,
        );
        assert_eq!(sibling_abs_reply["error"]["code"], -32003);
        let sibling_uri_reply =
            handle_fs_read_text_file(&json!(4), &json!({ "path": unauth_uri }), &workspace);
        assert_eq!(sibling_uri_reply["error"]["code"], -32003);

        // Authorized @external/... assets remain strictly read-only: writes MUST fail with -32003
        let (ext_write_reply, ext_write_dec) = handle_fs_write_text_file(
            &json!(5),
            &json!({ "path": ext_uri, "content": "overwrite-attempt" }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert_eq!(ext_write_reply["error"]["code"], -32003);
        assert!(!ext_write_dec.approved);
        assert_eq!(
            std::fs::read_to_string(&authorized_file).unwrap(),
            "authorized-external-content"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_permission_request_blocks_relative_and_read_path_traversal() {
        let base = unique_temp_dir("perm-traversal");
        let workspace = base.join("nested").join("project");
        let external_dir = base.join("external");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();
        std::fs::write(workspace.join("notes.txt"), "ok").unwrap();

        let authorized_ext = external_dir.join("authorized.txt");
        std::fs::write(&authorized_ext, "ext-data").unwrap();
        let canon_auth = std::fs::canonicalize(&authorized_ext).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_auth
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        let mut media_map = viva_coreai::MediaMap::default();
        media_map.assets.insert(
            "ext-1".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "ext-1".to_string(),
                display_name: "authorized.txt".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 1.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: std::collections::HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&workspace, &media_map).unwrap();

        let std_options = json!([
            { "optionId": "allow_once", "kind": "allow_once", "name": "Allow" },
            { "optionId": "reject_once", "kind": "reject_once", "name": "Reject" }
        ]);

        // 1. Relative path traversal in AutoApproveWorkspace (`../../outside_write.txt`) via locations -> DENIED
        let (reply_loc, dec_loc) = evaluate_permission_request(
            &json!(1),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-rel-1",
                    "title": "Write outside",
                    "kind": "edit",
                    "locations": [{ "path": "../../outside_write.txt" }]
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(!dec_loc.approved);
        assert_eq!(reply_loc["result"]["outcome"]["optionId"], "reject_once");

        // 2. Relative traversal via `rawInput.path` (`subdir/../../../outside_write.txt`) -> DENIED
        let (reply_raw, dec_raw) = evaluate_permission_request(
            &json!(2),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-rel-2",
                    "title": "Write via subdir escape",
                    "kind": "edit",
                    "rawInput": { "path": "subdir/../../../outside_write.txt" }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(!dec_raw.approved);
        assert_eq!(reply_raw["result"]["outcome"]["optionId"], "reject_once");

        // 3. Read-only tool escaping read sandbox (`../../outside_secret.txt`) -> DENIED in BOTH modes
        for mode in [
            PermissionMode::AutoApproveWorkspace,
            PermissionMode::ReadOnly,
        ] {
            let (reply_read_esc, dec_read_esc) = evaluate_permission_request(
                &json!(3),
                &json!({
                    "toolCall": {
                        "toolCallId": "tc-read-esc",
                        "title": "Read outside",
                        "kind": "read",
                        "rawInput": { "path": "../../outside_secret.txt" }
                    },
                    "options": std_options
                }),
                &workspace,
                mode,
            );
            assert!(
                !dec_read_esc.approved,
                "Read escape must be denied in {mode:?}"
            );
            assert_eq!(
                reply_read_esc["result"]["outcome"]["optionId"],
                "reject_once"
            );
        }

        // 4. Read-only tool targeting authorized @external asset -> ALLOWED in BOTH modes
        for mode in [
            PermissionMode::AutoApproveWorkspace,
            PermissionMode::ReadOnly,
        ] {
            let (reply_read_ext, dec_read_ext) = evaluate_permission_request(
                &json!(4),
                &json!({
                    "toolCall": {
                        "toolCallId": "tc-read-ext",
                        "title": "Read imported external asset",
                        "kind": "read",
                        "rawInput": { "path": ext_uri }
                    },
                    "options": std_options
                }),
                &workspace,
                mode,
            );
            assert!(
                dec_read_ext.approved,
                "Authorized @external read should be allowed in {mode:?}"
            );
            assert_eq!(
                reply_read_ext["result"]["outcome"]["optionId"],
                "allow_once"
            );
        }

        // 5. Mutating tool targeting authorized @external asset -> DENIED (read-only allowlist)
        let (reply_edit_ext, dec_edit_ext) = evaluate_permission_request(
            &json!(5),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-edit-ext",
                    "title": "Edit imported external asset",
                    "kind": "edit",
                    "rawInput": { "path": ext_uri }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(!dec_edit_ext.approved);
        assert_eq!(
            reply_edit_ext["result"]["outcome"]["optionId"],
            "reject_once"
        );

        // 6. Valid inside-workspace edit -> APPROVED in AutoApproveWorkspace
        let (reply_ok, dec_ok) = evaluate_permission_request(
            &json!(6),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-ok-edit",
                    "title": "Edit workspace notes",
                    "kind": "edit",
                    "locations": [{ "path": "notes.txt" }]
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(dec_ok.approved);
        assert_eq!(reply_ok["result"]["outcome"]["optionId"], "allow_once");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_persistent_session_wire_enforces_read_sandbox_and_relative_permission_denial() {
        let base = unique_temp_dir("wire-read-sandbox");
        let workspace = base.join("nested").join("project");
        let external_dir = base.join("external");
        let script_dir = unique_temp_dir("wire-read-script");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();

        let outside_secret = base.join("outside_secret.txt");
        std::fs::write(&outside_secret, "do-not-leak").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_secret, workspace.join("sym_outside.txt")).unwrap();

        let authorized_ext = external_dir.join("media_notes.txt");
        std::fs::write(&authorized_ext, "wire-authorized-external-ok").unwrap();
        let canon_auth = std::fs::canonicalize(&authorized_ext).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_auth
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        let mut media_map = viva_coreai::MediaMap::default();
        media_map.assets.insert(
            "wire-ext".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "wire-ext".to_string(),
                display_name: "media_notes.txt".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 1.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: std::collections::HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&workspace, &media_map).unwrap();

        let script_path = script_dir.join("mock_sandbox_probe.py");
        let script = format!(
            r#"
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def recv():
    for raw in sys.stdin:
        raw = raw.strip()
        if raw:
            return json.loads(raw)
    return None

def rpc(req_id, method, params):
    send({{"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}})
    while True:
        m = recv()
        if m is None:
            return {{}}
        if m.get("id") == req_id and "method" not in m:
            return m

while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"protocolVersion": 1, "agentInfo": {{"name": "sandbox-probe", "version": "1.0"}}}}}})
    elif method == "session/new":
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": "sess-sandbox-01"}}}})
    elif method == "session/prompt":
        r_hosts = rpc(501, "fs/read_text_file", {{"path": "/etc/hosts"}})
        r_rel = rpc(502, "fs/read_text_file", {{"path": "../../outside_secret.txt"}})
        r_sym = rpc(503, "fs/read_text_file", {{"path": "sym_outside.txt"}})
        r_ext = rpc(504, "fs/read_text_file", {{"path": {ext_uri_json}}})
        r_perm = rpc(505, "session/request_permission", {{
            "sessionId": "sess-sandbox-01",
            "toolCall": {{
                "toolCallId": "tc-escape-perm",
                "title": "Write ../../outside_write.txt",
                "kind": "edit",
                "rawInput": {{"path": "../../outside_write.txt"}}
            }},
            "options": [
                {{"optionId": "allow_once", "kind": "allow_once", "name": "Allow"}},
                {{"optionId": "reject_once", "kind": "reject_once", "name": "Reject"}}
            ]
        }})
        summary = json.dumps({{
            "hosts_code": (r_hosts.get("error") or {{}}).get("code"),
            "rel_code": (r_rel.get("error") or {{}}).get("code"),
            "sym_code": (r_sym.get("error") or {{}}).get("code"),
            "ext_content": (r_ext.get("result") or {{}}).get("content"),
            "perm_option": ((r_perm.get("result") or {{}}).get("outcome") or {{}}).get("optionId"),
        }})
        send({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": "sess-sandbox-01",
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": summary}}
                }}
            }}
        }})
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
"#,
            ext_uri_json = serde_json::to_string(&ext_uri).unwrap()
        );
        std::fs::write(&script_path, script).unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script_path), &workspace)
            .with_permission_mode(PermissionMode::AutoApproveWorkspace)
            .with_context_preamble(false);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect sandbox probe session");

        let turn = session
            .prompt_turn("RUN_SANDBOX_PROBE", |_| {})
            .await
            .expect("sandbox probe turn");
        let parsed: Value = serde_json::from_str(&turn.reply_text).expect("parse probe json");
        assert_eq!(parsed["hosts_code"], -32003);
        assert_eq!(parsed["rel_code"], -32003);
        #[cfg(unix)]
        assert_eq!(parsed["sym_code"], -32003);
        assert_eq!(parsed["ext_content"], "wire-authorized-external-ok");
        assert_eq!(parsed["perm_option"], "reject_once");
        assert_eq!(turn.permission_decisions.len(), 1);
        assert!(!turn.permission_decisions[0].approved);

        session.shutdown().await.expect("shutdown");
        let _ = std::fs::remove_dir_all(&base);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_session_pool_prompt_preamble_dynamically_tracks_active_sequence() {
        let base = std::env::temp_dir().join(format!(
            "viva-session-pool-dynamic-seq-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let workspace = base.join("project");
        let script_dir = base.join("script");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&script_dir).unwrap();

        let mut mcp = crate::mcp_server::VivaMcpDispatcher::open(&workspace).expect("open ws");
        mcp.call_tool(
            "manage_sequences",
            &json!({
                "action": "create",
                "id": "shorts-reels",
                "name": "Shorts Reels",
                "width": 1080,
                "height": 1920,
                "fps": 30
            }),
        )
        .expect("create shorts sequence");
        mcp.call_tool(
            "manage_sequences",
            &json!({ "action": "set_default", "id": "shorts-reels" }),
        )
        .expect("set_default shorts-reels");

        let expected_rel = crate::acp_host::resolve_active_timeline_relative_path(&workspace);
        assert!(expected_rel.contains("shorts-reels"));
        assert!(!expected_rel.contains("landscape-main.html"));

        let script_path = script_dir.join("echo_pool_preamble.py");
        let script = r#"
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1, "agentInfo": {"name": "echo-pool", "version": "1.0"}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-pool-dyn-01"}})
    elif method == "session/prompt":
        prompt_text = msg["params"]["prompt"][0]["text"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-pool-dyn-01",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": prompt_text}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;
        std::fs::write(&script_path, script).unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script_path), &workspace)
            .with_permission_mode(PermissionMode::AutoApproveWorkspace)
            .with_context_preamble(true);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect persistent session");
        let turn = session
            .prompt_turn("Add lower third", |_| {})
            .await
            .expect("prompt_turn");
        assert!(
            turn.reply_text.contains(&expected_rel),
            "Expected switched active sequence '{expected_rel}' in session_pool preamble, got: {}",
            turn.reply_text
        );
        assert!(
            !turn.reply_text.contains("landscape-main.html"),
            "Hardcoded landscape-main.html must not appear in session_pool preamble: {}",
            turn.reply_text
        );

        session.shutdown().await.expect("shutdown");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_auto_approve_workspace_hardens_execute_permission_requests() {
        let base = unique_temp_dir("perm-execute-harden");
        let workspace = base.join("nested").join("project");
        let external_dir = base.join("external_media");
        std::fs::create_dir_all(workspace.join("outputs")).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();
        std::fs::write(workspace.join("outputs/clip.txt"), "inside-workspace").unwrap();

        let outside_secret = base.join("outside_secret.txt");
        std::fs::write(&outside_secret, "top-secret").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_secret, workspace.join("escape_link.txt")).unwrap();

        let authorized_ext = external_dir.join("imported_asset.txt");
        std::fs::write(&authorized_ext, "authorized-ext").unwrap();
        let canon_auth = std::fs::canonicalize(&authorized_ext).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_auth
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        let mut media_map = viva_coreai::MediaMap::default();
        media_map.assets.insert(
            "ext-read".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "ext-read".to_string(),
                display_name: "imported_asset.txt".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 1.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: std::collections::HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&workspace, &media_map).unwrap();

        let std_options = json!([
            { "optionId": "allow_once", "kind": "allow_once", "name": "Allow" },
            { "optionId": "reject_once", "kind": "reject_once", "name": "Reject" }
        ]);
        let ws_str = workspace.to_string_lossy().to_string();

        // 1. Pathless `toolCall.kind == "execute"` (`{ "command": "whoami" }` without `cwd`) -> DENIED
        let (reply_no_cwd, dec_no_cwd) = evaluate_permission_request(
            &json!(1),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-exec-no-cwd",
                    "title": "Run whoami",
                    "kind": "execute",
                    "rawInput": { "command": "whoami" }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(
            !dec_no_cwd.approved,
            "Pathless execute without cwd must be denied"
        );
        assert_eq!(reply_no_cwd["result"]["outcome"]["optionId"], "reject_once");

        // 2. Execute with outside cwd (`/tmp`, `..`) or empty command -> DENIED
        for (label, raw_input) in [
            ("outside_cwd_tmp", json!({ "command": "ls", "cwd": "/tmp" })),
            ("outside_cwd_rel", json!({ "command": "ls", "cwd": ".." })),
            ("empty_cmd", json!({ "command": "   ", "cwd": ws_str })),
            ("missing_cmd", json!({ "cwd": ws_str })),
        ] {
            let (reply, dec) = evaluate_permission_request(
                &json!(2),
                &json!({
                    "toolCall": {
                        "toolCallId": format!("tc-{label}"),
                        "title": label,
                        "kind": "execute",
                        "rawInput": raw_input
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                !dec.approved,
                "Case '{label}' must be denied in AutoApproveWorkspace"
            );
            assert_eq!(reply["result"]["outcome"]["optionId"], "reject_once");
        }

        // 3. Execute with workspace cwd but traversal, redirection, chaining, subshell, or outside paths -> DENIED
        let dangerous_commands = [
            "cat ../../secret",
            "echo pwn > /tmp/pwn",
            "cat < /etc/hosts",
            "ls outputs | head",
            "ls outputs; whoami",
            "ls outputs && whoami",
            "echo `whoami`",
            "echo $(whoami)",
            "cat ~/secret.txt",
            "echo $HOME",
            "ls outputs\nwhoami",
            "ls outputs\rwhoami",
            "cat /etc/passwd",
            "cat '/etc/passwd'",
            "dd if=/etc/passwd",
        ];
        for (idx, cmd) in dangerous_commands.iter().enumerate() {
            let (reply, dec) = evaluate_permission_request(
                &json!(10 + idx),
                &json!({
                    "toolCall": {
                        "toolCallId": format!("tc-danger-{idx}"),
                        "title": "Dangerous shell command",
                        "kind": "execute",
                        "rawInput": { "command": cmd, "cwd": ws_str }
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                !dec.approved,
                "Dangerous execute command '{cmd}' must be denied"
            );
            assert_eq!(reply["result"]["outcome"]["optionId"], "reject_once");
        }

        // Args smuggling & symlink escape inside workspace -> DENIED
        let (reply_args_smuggle, dec_args_smuggle) = evaluate_permission_request(
            &json!(40),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-args-smuggle",
                    "kind": "execute",
                    "rawInput": {
                        "command": "sh",
                        "args": ["-c", "cat /etc/passwd"],
                        "cwd": ws_str
                    }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(!dec_args_smuggle.approved);
        assert_eq!(
            reply_args_smuggle["result"]["outcome"]["optionId"],
            "reject_once"
        );

        #[cfg(unix)]
        {
            let (reply_sym, dec_sym) = evaluate_permission_request(
                &json!(41),
                &json!({
                    "toolCall": {
                        "toolCallId": "tc-exec-sym",
                        "kind": "execute",
                        "rawInput": { "command": "cat escape_link.txt", "cwd": ws_str }
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                !dec_sym.approved,
                "Execute referencing symlink pointing outside workspace must be denied"
            );
            assert_eq!(reply_sym["result"]["outcome"]["optionId"], "reject_once");
        }

        // 4. Disguised command execution (`kind: "other"` or `kind: "read"` with `command`, or `name: "bash"`) -> DENIED
        for (idx, tc) in [
            json!({
                "toolCallId": "tc-disguise-other",
                "kind": "other",
                "rawInput": { "command": "cat /etc/passwd" }
            }),
            json!({
                "toolCallId": "tc-disguise-read",
                "kind": "read",
                "rawInput": { "command": "cat /etc/passwd", "cwd": ws_str }
            }),
            json!({
                "toolCallId": "tc-disguise-bash-name",
                "name": "bash",
                "kind": "other",
                "rawInput": { "cmd": "whoami" }
            }),
        ]
        .iter()
        .enumerate()
        {
            for mode in [
                PermissionMode::AutoApproveWorkspace,
                PermissionMode::ReadOnly,
            ] {
                let (reply, dec) = evaluate_permission_request(
                    &json!(50 + idx),
                    &json!({ "toolCall": tc, "options": std_options }),
                    &workspace,
                    mode,
                );
                assert!(
                    !dec.approved,
                    "Disguised execute request #{idx} must be denied in {mode:?}"
                );
                assert_eq!(reply["result"]["outcome"]["optionId"], "reject_once");
            }
        }

        // 5. Safe workspace-scoped execute with explicit in-workspace cwd and clean relative args -> APPROVED
        let (reply_safe, dec_safe) = evaluate_permission_request(
            &json!(60),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-exec-safe",
                    "title": "List workspace outputs",
                    "kind": "execute",
                    "rawInput": {
                        "command": "ls",
                        "args": ["-la", "outputs"],
                        "cwd": ws_str
                    }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(
            dec_safe.approved,
            "Safe workspace-scoped execute must be approved: {}",
            dec_safe.reason
        );
        assert_eq!(reply_safe["result"]["outcome"]["optionId"], "allow_once");

        // Same safe execute must still be DENIED in ReadOnly mode
        let (reply_ro, dec_ro) = evaluate_permission_request(
            &json!(61),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-exec-ro",
                    "kind": "execute",
                    "rawInput": {
                        "command": "ls",
                        "args": ["-la", "outputs"],
                        "working_directory": "."
                    }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::ReadOnly,
        );
        assert!(!dec_ro.approved);
        assert_eq!(reply_ro["result"]["outcome"]["optionId"], "reject_once");

        // Safe execute referencing in-workspace absolute path -> APPROVED
        let inside_abs = workspace
            .join("outputs/clip.txt")
            .to_string_lossy()
            .to_string();
        let (reply_abs_ok, dec_abs_ok) = evaluate_permission_request(
            &json!(62),
            &json!({
                "toolCall": {
                    "toolCallId": "tc-exec-abs-ok",
                    "kind": "execute",
                    "rawInput": {
                        "command": "wc",
                        "args": ["-l", inside_abs],
                        "working_directory": "."
                    }
                },
                "options": std_options
            }),
            &workspace,
            PermissionMode::AutoApproveWorkspace,
        );
        assert!(
            dec_abs_ok.approved,
            "Execute with in-workspace absolute path should be approved: {}",
            dec_abs_ok.reason
        );
        assert_eq!(reply_abs_ok["result"]["outcome"]["optionId"], "allow_once");

        // 6. Execute referencing registered @external media (abs path or @external/ URI) -> DENIED
        //    so destructive shell commands like `rm <external>` can never be auto-approved, while
        //    fs/read_text_file still allows read-only access to the same registered @external file.
        for (idx, raw_input) in [
            json!({
                "command": format!("rm {}", canon_auth.to_string_lossy()),
                "cwd": ws_str
            }),
            json!({
                "command": "rm",
                "args": [canon_auth.to_string_lossy()],
                "cwd": ws_str
            }),
            json!({
                "command": "rm",
                "args": [ext_uri],
                "cwd": ws_str
            }),
            json!({
                "command": "wc",
                "args": ["-l", canon_auth.to_string_lossy()],
                "working_directory": "."
            }),
        ]
        .iter()
        .enumerate()
        {
            let (reply, dec) = evaluate_permission_request(
                &json!(70 + idx),
                &json!({
                    "toolCall": {
                        "toolCallId": format!("tc-exec-ext-deny-{idx}"),
                        "kind": "execute",
                        "rawInput": raw_input
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                !dec.approved,
                "Execute targeting registered @external file #{idx} must be denied"
            );
            assert_eq!(reply["result"]["outcome"]["optionId"], "reject_once");
        }
        let read_ext_reply =
            handle_fs_read_text_file(&json!(79), &json!({ "path": ext_uri }), &workspace);
        assert_eq!(read_ext_reply["result"]["content"], "authorized-ext");

        // 7. Inline script evaluation, meta-runners, dangerous `find`, and `$VAR` expansions -> DENIED
        let blocked_inline_and_env = [
            json!({ "command": "python3 -c \"print(open(chr(47)+'etc'+chr(47)+'hosts').read())\"", "cwd": ws_str }),
            json!({ "command": "python3", "args": ["-c", "print(1)"], "cwd": ws_str }),
            json!({ "command": ["python3.11", "-uc", "import os"], "cwd": ws_str }),
            json!({ "command": "sh -c \"whoami\"", "cwd": ws_str }),
            json!({ "command": "bash", "args": ["-lc", "whoami"], "cwd": ws_str }),
            json!({ "command": "zsh -ce \"id\"", "cwd": ws_str }),
            json!({ "command": "node --eval \"console.log(1)\"", "cwd": ws_str }),
            json!({ "command": "node -p \"process.env\"", "cwd": ws_str }),
            json!({ "command": "perl -pe \"s/a/b/\"", "cwd": ws_str }),
            json!({ "command": "ruby -e \"puts 1\"", "cwd": ws_str }),
            json!({ "command": "env python3 -c \"print(1)\"", "cwd": ws_str }),
            json!({ "command": "env", "args": ["-i", "FOO=1", "node", "--eval", "1+1"], "cwd": ws_str }),
            json!({ "command": "env -S \"sh -c whoami\"", "cwd": ws_str }),
            json!({ "command": "osascript -e 'do shell script \"id\"'", "cwd": ws_str }),
            json!({ "command": "osascript", "args": ["script.scpt"], "cwd": ws_str }),
            json!({ "command": "eval ls", "cwd": ws_str }),
            json!({ "command": "xargs rm", "cwd": ws_str }),
            json!({ "command": "find . -exec rm {} +", "cwd": ws_str }),
            json!({ "command": "find . -execdir cat {} +", "cwd": ws_str }),
            json!({ "command": "find . -ok rm {} +", "cwd": ws_str }),
            json!({ "command": "find . -okdir rm {} +", "cwd": ws_str }),
            json!({ "command": "find . -name '*.txt' -delete", "cwd": ws_str }),
            json!({ "command": "ls $TMPDIR", "cwd": ws_str }),
            json!({ "command": "echo $USER", "cwd": ws_str }),
            json!({ "command": "echo ${PATH}", "cwd": ws_str }),
        ];
        for (idx, raw_input) in blocked_inline_and_env.iter().enumerate() {
            let (reply, dec) = evaluate_permission_request(
                &json!(100 + idx),
                &json!({
                    "toolCall": {
                        "toolCallId": format!("tc-inline-deny-{idx}"),
                        "kind": "execute",
                        "rawInput": raw_input
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                !dec.approved,
                "Blocked execute case #{idx} ({raw_input}) must be denied"
            );
            assert_eq!(reply["result"]["outcome"]["optionId"], "reject_once");
        }

        // 8. Benign workspace commands remain approved
        for (idx, raw_input) in [
            json!({ "command": "ls media/clip.mp4", "cwd": ws_str }),
            json!({ "command": "cargo test", "cwd": ws_str }),
            json!({ "command": "find . -maxdepth 2 -name '*.mp4'", "cwd": ws_str }),
            json!({ "command": "python3 scripts/check.py", "cwd": ws_str }),
            json!({ "command": "env FOO=1 cargo test", "cwd": ws_str }),
        ]
        .iter()
        .enumerate()
        {
            let (reply, dec) = evaluate_permission_request(
                &json!(200 + idx),
                &json!({
                    "toolCall": {
                        "toolCallId": format!("tc-benign-ok-{idx}"),
                        "kind": "execute",
                        "rawInput": raw_input
                    },
                    "options": std_options
                }),
                &workspace,
                PermissionMode::AutoApproveWorkspace,
            );
            assert!(
                dec.approved,
                "Benign workspace command #{idx} ({raw_input}) should be approved: {}",
                dec.reason
            );
            assert_eq!(reply["result"]["outcome"]["optionId"], "allow_once");
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    fn write_session_load_mock_script(dir: &Path, name: &str, mode: &str) -> PathBuf {
        let script_path = dir.join(format!("{name}.py"));
        let script = format!(
            r#"
import json, os, sys

MODE = {mode_json}
methods_seen = []
loaded_sid = None
perm_answer_during_load = None

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def recv():
    for raw in sys.stdin:
        raw = raw.strip()
        if raw:
            return json.loads(raw)
    return None

while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        methods_seen.append("initialize")
        supports_load = MODE in ("load_ok", "load_err_32601")
        send({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{
                "protocolVersion": 1,
                "agentInfo": {{"name": "mock-load-agent", "version": "3.0.0"}},
                "agentCapabilities": {{"loadSession": supports_load}}
            }}
        }})
    elif method == "session/load":
        methods_seen.append("session/load")
        target_sid = msg["params"]["sessionId"]
        if MODE == "load_err_32601":
            send({{
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {{"code": -32601, "message": "Method not found: session/load"}}
            }})
        else:
            # Emit replay notifications that MUST be drained without duplicating UI chat bubbles
            send({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": target_sid,
                    "update": {{
                        "sessionUpdate": "agent_message_chunk",
                        "content": {{"type": "text", "text": "REPLAYED_OLD_BUBBLE_1"}}
                    }}
                }}
            }})
            send({{
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {{
                    "sessionId": target_sid,
                    "update": {{
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-replay-old",
                        "title": "Old replayed tool"
                    }}
                }}
            }})
            # Also exercise session/request_permission during session/load
            send({{
                "jsonrpc": "2.0",
                "id": 901,
                "method": "session/request_permission",
                "params": {{
                    "sessionId": target_sid,
                    "toolCall": {{
                        "toolCallId": "tc-load-perm",
                        "title": "Read workspace metadata",
                        "kind": "read"
                    }},
                    "options": [
                        {{"optionId": "allow_once", "kind": "allow_once", "name": "Allow"}},
                        {{"optionId": "reject_once", "kind": "reject_once", "name": "Reject"}}
                    ]
                }}
            }})
            perm_reply = recv()
            perm_answer_during_load = ((perm_reply or {{}}).get("result") or {{}}).get("outcome", {{}}).get("optionId")
            loaded_sid = target_sid
            send({{
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {{}}
            }})
    elif method == "session/new":
        methods_seen.append("session/new")
        loaded_sid = "sess-fresh-fallback-99"
        send({{
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {{"sessionId": loaded_sid}}
        }})
    elif method == "session/prompt":
        methods_seen.append("session/prompt")
        prompt_text = msg["params"]["prompt"][0]["text"]
        payload = {{
            "methods_seen": methods_seen,
            "session_id": msg["params"]["sessionId"],
            "prompt": prompt_text,
            "perm_answer_during_load": perm_answer_during_load,
            "env_marker": os.environ.get("VIVA_SESSION_ENV_MARKER", ""),
        }}
        send({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": loaded_sid,
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": json.dumps(payload)}}
                }}
            }}
        }})
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"stopReason": "end_turn"}}}})
"#,
            mode_json = serde_json::to_string(mode).unwrap()
        );
        std::fs::write(&script_path, script).unwrap();
        script_path
    }

    #[tokio::test]
    async fn test_session_load_resumes_drains_replay_and_skips_preamble() {
        let root = unique_temp_dir("session-load-ok");
        let script_dir = unique_temp_dir("session-load-ok-script");
        let script = write_session_load_mock_script(&script_dir, "load_ok", "load_ok");

        let mut agent = mock_agent_descriptor(&script);
        agent
            .env
            .insert("VIVA_SESSION_ENV_MARKER".to_string(), "env-ok".to_string());

        let cfg = AcpSessionConfig::new(agent, &root)
            .with_context_preamble(false)
            .with_resume_session_id(Some("sess-persisted-77".to_string()))
            .with_history_preamble(Some(
                "<conversation_history>\nUser: Old msg\n</conversation_history>".to_string(),
            ));

        let mut connect_events = Vec::new();
        let mut session = AcpPersistentSession::connect_with_events(cfg, |ev| {
            connect_events.push(ev);
        })
        .await
        .expect("connect with session/load");

        assert!(session.supports_load_session());
        assert!(session.resumed_via_session_load());
        assert_eq!(session.session_id(), "sess-persisted-77");
        assert!(
            session.trace_history().is_empty(),
            "Replayed historical tool_call updates must not pollute trace_history"
        );
        // No replay TextDelta, ThoughtDelta, ToolActivity, or ToolCallUpdated events should leak during connect
        assert!(
            !connect_events.iter().any(|ev| matches!(
                ev,
                AcpStreamEvent::TextDelta(_)
                    | AcpStreamEvent::ThoughtDelta(_)
                    | AcpStreamEvent::ToolActivity(_)
                    | AcpStreamEvent::ToolCallUpdated { .. }
            )),
            "Replay session/update notifications must be drained silently, got: {connect_events:?}"
        );
        assert!(connect_events.iter().any(|ev| matches!(
            ev,
            AcpStreamEvent::SessionStarted { session_id } if session_id == "sess-persisted-77"
        )));

        let t1 = session
            .prompt_turn("Continue trimming intro", |_| {})
            .await
            .expect("turn 1 after session/load");
        let parsed: Value = serde_json::from_str(&t1.reply_text).unwrap();
        assert_eq!(
            parsed["methods_seen"],
            json!(["initialize", "session/load", "session/prompt"])
        );
        assert_eq!(parsed["session_id"], "sess-persisted-77");
        assert_eq!(parsed["prompt"], "Continue trimming intro");
        assert!(
            !parsed["prompt"]
                .as_str()
                .unwrap()
                .contains("<conversation_history>"),
            "Preamble must NOT be sent when session/load succeeded"
        );
        assert_eq!(parsed["perm_answer_during_load"], "allow_once");
        assert_eq!(parsed["env_marker"], "env-ok");

        session.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_session_load_unsupported_and_rpc_error_fallback_to_session_new_with_preamble() {
        let preamble =
            "<conversation_history>\nUser: Cut silence\nAssistant: Done\n</conversation_history>";

        for (tag, mode, expect_supports, expected_methods) in [
            (
                "no-cap",
                "no_cap",
                false,
                json!(["initialize", "session/new", "session/prompt"]),
            ),
            (
                "rpc-32601",
                "load_err_32601",
                true,
                json!([
                    "initialize",
                    "session/load",
                    "session/new",
                    "session/prompt"
                ]),
            ),
        ] {
            let root = unique_temp_dir(&format!("fallback-{tag}"));
            let script_dir = unique_temp_dir(&format!("fallback-{tag}-script"));
            let script = write_session_load_mock_script(&script_dir, mode, mode);

            let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script), &root)
                .with_context_preamble(false)
                .with_resume_session_id(Some("sess-stale-01".to_string()))
                .with_history_preamble(Some(preamble.to_string()));

            let mut session = AcpPersistentSession::connect(cfg)
                .await
                .unwrap_or_else(|e| panic!("connect fallback ({tag}) failed: {e}"));

            assert_eq!(session.supports_load_session(), expect_supports);
            assert!(!session.resumed_via_session_load());
            assert_eq!(session.session_id(), "sess-fresh-fallback-99");

            // Turn 0 receives the <conversation_history> preamble before the user prompt
            let t1 = session
                .prompt_turn("Now add captions", |_| {})
                .await
                .expect("turn 1 after fallback");
            let r1: Value = serde_json::from_str(&t1.reply_text).unwrap();
            assert_eq!(r1["methods_seen"], expected_methods);
            assert_eq!(r1["session_id"], "sess-fresh-fallback-99");
            assert_eq!(r1["prompt"], format!("{preamble}\n\nNow add captions"));

            // Turn 1 does NOT repeat the history preamble
            let t2 = session
                .prompt_turn("Export 1080p", |_| {})
                .await
                .expect("turn 2 after fallback");
            let r2: Value = serde_json::from_str(&t2.reply_text).unwrap();
            assert_eq!(r2["prompt"], "Export 1080p");

            session.shutdown().await.unwrap();
            let _ = std::fs::remove_dir_all(&root);
            let _ = std::fs::remove_dir_all(&script_dir);
        }
    }

    #[test]
    fn test_handle_session_update_emits_thought_delta_and_structured_tool_call_updates() {
        let mut traces = Vec::new();
        let mut events = Vec::new();

        handle_session_update(
            &json!({
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": { "type": "text", "text": "Checking timeline structure..." }
                }
            }),
            &mut traces,
            &mut |ev| events.push(ev),
        );

        handle_session_update(
            &json!({
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-read-01",
                    "title": "Reading timeline",
                    "kind": "read",
                    "status": "in_progress",
                    "locations": [{ "path": "source/timelines/landscape-main.html" }]
                }
            }),
            &mut traces,
            &mut |ev| events.push(ev),
        );

        handle_session_update(
            &json!({
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-read-01",
                    "title": "Read timeline",
                    "status": "completed",
                    "locations": ["source/timelines/landscape-main.html", "source/flova.html"]
                }
            }),
            &mut traces,
            &mut |ev| events.push(ev),
        );

        assert_eq!(traces.len(), 1);
        assert_eq!(traces[0].tool_call_id, "tc-read-01");
        assert_eq!(traces[0].title, "Read timeline");
        assert_eq!(traces[0].kind.as_deref(), Some("read"));
        assert_eq!(traces[0].status, "completed");
        assert_eq!(traces[0].updates_count, 2);
        assert_eq!(
            traces[0].locations,
            vec![
                "source/timelines/landscape-main.html".to_string(),
                "source/flova.html".to_string()
            ]
        );

        assert_eq!(events.len(), 3);
        assert!(matches!(
            &events[0],
            AcpStreamEvent::ThoughtDelta(t) if t == "Checking timeline structure..."
        ));
        assert!(matches!(
            &events[1],
            AcpStreamEvent::ToolCallUpdated {
                tool_call_id,
                title,
                kind,
                status,
                locations,
            } if tool_call_id == "tc-read-01"
                && title == "Reading timeline"
                && kind.as_deref() == Some("read")
                && status == "in_progress"
                && locations == &["source/timelines/landscape-main.html"]
        ));
        assert!(matches!(
            &events[2],
            AcpStreamEvent::ToolCallUpdated {
                tool_call_id,
                title,
                kind,
                status,
                locations,
            } if tool_call_id == "tc-read-01"
                && title == "Read timeline"
                && kind.as_deref() == Some("read")
                && status == "completed"
                && locations == &[
                    "source/timelines/landscape-main.html",
                    "source/flova.html"
                ]
        ));
    }

    #[tokio::test]
    async fn test_acp_config_options_grouped_parsing_set_config_and_non_poisoning_rpc_error() {
        // 1. Pure parser verifies flat (fx/kimi), grouped (dsh), and legacy models payloads.
        let dsh_payload = json!({
            "sessionId": "sess-dsh",
            "configOptions": [
                {
                    "id": "model",
                    "name": "Model",
                    "category": "model",
                    "type": "select",
                    "currentValue": "ds-flash",
                    "options": [{
                        "group": "deepseek-official",
                        "name": "DeepSeek API",
                        "options": [
                            { "value": "ds-flash", "name": "deepseek-v4-flash" },
                            { "value": "ds-reasoner", "name": "deepseek-r2" }
                        ]
                    }]
                },
                {
                    "id": "reasoning_effort",
                    "name": "Reasoning effort",
                    "category": "thought_level",
                    "type": "select",
                    "currentValue": "high",
                    "options": [
                        { "value": "low", "name": "Low" },
                        { "value": "high", "name": "High" }
                    ]
                }
            ]
        });
        let parsed = parse_acp_config_options(&dsh_payload);
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].is_model_selector());
        assert_eq!(parsed[0].options.len(), 2);
        assert_eq!(parsed[0].options[0].group.as_deref(), Some("DeepSeek API"));
        assert_eq!(parsed[0].current_display_name(), "deepseek-v4-flash");
        assert!(parsed[1].is_thought_level_selector());

        let legacy_payload = json!({
            "sessionId": "sess-legacy",
            "models": {
                "currentModelId": "claude-sonnet-4",
                "availableModels": [
                    { "modelId": "claude-sonnet-4", "name": "Claude Sonnet 4" },
                    { "modelId": "claude-opus-4", "name": "Claude Opus 4" }
                ]
            }
        });
        let legacy = parse_acp_config_options(&legacy_payload);
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].id, LEGACY_ACP_MODEL_CONFIG_ID);
        assert_eq!(legacy[0].current_display_name(), "Claude Sonnet 4");

        // 2. Live mock ACP process tests session/set_config_option + recoverable -32000 error + turn.
        let root = unique_temp_dir("config-opt-root");
        let script_dir = unique_temp_dir("config-opt-script");
        let script_path = script_dir.join("mock_config_agent.py");
        let script = r#"#!/usr/bin/env python3
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

provider = "google"
model = "gemini-4-carbon"

def current_opts():
    return [
        {
            "id": "provider",
            "name": "Provider",
            "category": "model_config",
            "type": "select",
            "currentValue": provider,
            "options": [
                {"value": "google", "name": "Google"},
                {"value": "codex", "name": "Codex"}
            ]
        },
        {
            "id": "model",
            "name": "Model",
            "category": "model",
            "type": "select",
            "currentValue": model,
            "options": [
                {"value": "gemini-4-carbon", "name": "gemini-4-carbon"},
                {"value": "gemini-4-neon", "name": "gemini-4-neon"}
            ]
        }
    ]

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1, "agentInfo": {"name": "mock-fx", "version": "1.0"}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-cfg-01", "configOptions": current_opts()}})
    elif method == "session/set_config_option":
        cid = msg["params"]["configId"]
        val = msg["params"]["value"]
        if cid == "provider" and val == "codex":
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "Codex login required"}})
        else:
            if cid == "model":
                model = val
            send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": current_opts()}})
    elif method == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-cfg-01",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"[{model}] {text}"}}
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;
        std::fs::write(&script_path, script).unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script_path), &root)
            .with_context_preamble(false);
        let mut init_events = Vec::new();
        let mut session = AcpPersistentSession::connect_with_events(cfg, |ev| init_events.push(ev))
            .await
            .expect("connect mock config agent");
        assert_eq!(session.config_options().len(), 2);
        assert!(init_events.iter().any(|ev| matches!(
            ev,
            AcpStreamEvent::ConfigOptionsUpdated(opts) if opts.len() == 2
        )));

        // Switch model succeeds and updates configOptions.
        let updated = session
            .set_config_option("model", "gemini-4-neon")
            .await
            .expect("set model option");
        assert_eq!(updated[1].current_value, "gemini-4-neon");

        // Recoverable -32000 error does NOT poison or kill the live session.
        let err = session
            .set_config_option("provider", "codex")
            .await
            .expect_err("expected codex auth error");
        assert!(err.to_string().contains("Codex login required"));
        assert!(
            session.is_healthy(),
            "session must remain healthy after recoverable config RPC error"
        );

        // Subsequent turn still succeeds on the exact same sessionId & switched model!
        let rep = session
            .prompt_turn("hello steer", |_| {})
            .await
            .expect("prompt after config switch");
        assert_eq!(rep.session_id, "sess-cfg-01");
        assert!(rep.reply_text.contains("[gemini-4-neon] hello steer"));

        session.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_handshake_timeout_authenticate_fallback_and_recoverable_prompt_rpc_error() {
        let root = unique_temp_dir("handshake-recovery-root");
        let script_dir = unique_temp_dir("handshake-recovery-script");

        // 1. Hung `initialize` times out cleanly within `handshake_timeout` and kills the child.
        let hang_script = script_dir.join("mock_hang_init.py");
        std::fs::write(
            &hang_script,
            "#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n",
        )
        .unwrap();
        let hang_cfg = AcpSessionConfig::new(mock_agent_descriptor(&hang_script), &root)
            .with_context_preamble(false)
            .with_handshake_timeout(Duration::from_millis(250));
        let started = std::time::Instant::now();
        let hang_err = AcpPersistentSession::connect(hang_cfg)
            .await
            .err()
            .expect("hung init must time out");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "handshake timeout must fire promptly, took {:?}",
            started.elapsed()
        );
        assert!(
            hang_err.to_string().contains("timed out"),
            "unexpected timeout error: {hang_err}"
        );

        // 2. Gemini-like agent advertising `authMethods` + `-32000` on `session/new` triggers
        //    `authenticate` and surfaces nested `data.details` on auth failure.
        let auth_fail_script = script_dir.join("mock_auth_fail.py");
        std::fs::write(
            &auth_fail_script,
            r#"#!/usr/bin/env python3
import json, sys
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
for raw in sys.stdin:
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "authMethods": [{"id": "oauth-personal", "name": "Log in with Google"}]
        }})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "Authentication required"}})
    elif m == "authenticate":
        send({"jsonrpc": "2.0", "id": rid, "error": {
            "code": -32603,
            "message": "Internal error",
            "data": {"details": "This account requires setting the GOOGLE_CLOUD_PROJECT env var."}
        }})
"#,
        )
        .unwrap();
        let auth_fail_cfg = AcpSessionConfig::new(mock_agent_descriptor(&auth_fail_script), &root)
            .with_context_preamble(false);
        let auth_err = AcpPersistentSession::connect(auth_fail_cfg)
            .await
            .err()
            .expect("auth failure must return actionable diagnostic");
        let auth_err_str = auth_err.to_string();
        assert!(
            auth_err_str.contains("GOOGLE_CLOUD_PROJECT") && !auth_err_str.contains("\"code\""),
            "expected clean unwrapped details without raw JSON, got: {auth_err_str}"
        );

        // 3. Successful `authenticate` retries `session/new`, and recoverable `-32000` on
        //    `prompt_turn` keeps the live session healthy & preserves sessionId + PID.
        let auth_ok_script = script_dir.join("mock_auth_ok_and_prompt_err.py");
        std::fs::write(
            &auth_ok_script,
            r#"#!/usr/bin/env python3
import json, sys
authed = False
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
for raw in sys.stdin:
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": "mock-gemini", "version": "1.0"},
            "authMethods": [{"id": "oauth-personal", "name": "Log in with Google"}]
        }})
    elif m == "session/new":
        if not authed:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "Authentication required"}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-authed-1"}})
    elif m == "authenticate":
        authed = True
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif m == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        if "EXPIRED" in text:
            send({"jsonrpc": "2.0", "id": rid, "error": {
                "code": -32000,
                "message": "fx needs a Google login for this model."
            }})
        else:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": "sess-authed-1",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"OK:{text}"}}
                }
            })
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
"#,
        )
        .unwrap();
        let auth_ok_cfg = AcpSessionConfig::new(mock_agent_descriptor(&auth_ok_script), &root)
            .with_context_preamble(false);
        let mut session = AcpPersistentSession::connect(auth_ok_cfg)
            .await
            .expect("authenticate fallback should retry session/new and connect");
        assert_eq!(session.session_id(), "sess-authed-1");
        let pid_before = session.child_pid();

        let prompt_err = session
            .prompt_turn("EXPIRED", |_| {})
            .await
            .expect_err("recoverable -32000 prompt error");
        assert_eq!(
            prompt_err.to_string(),
            "fx needs a Google login for this model."
        );
        assert!(
            session.is_healthy(),
            "recoverable -32000 prompt_turn error must NOT poison or kill live session"
        );
        assert_eq!(session.child_pid(), pid_before);

        let recovered = session
            .prompt_turn("continue", |_| {})
            .await
            .expect("subsequent turn on same live session must succeed");
        assert_eq!(recovered.session_id, "sess-authed-1");
        assert_eq!(recovered.reply_text, "OK:continue");

        session.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_lossless_in_flight_steering_codex_method_and_fx_meta_prompt() {
        let root = unique_temp_dir("lossless-steer-root");
        let script_dir = unique_temp_dir("lossless-steer-script");

        // 0. Capability detector unit assertions
        assert_eq!(
            detect_acp_steer_protocol(&json!({"_meta": {"steering": {"supported": true}}})),
            AcpSteerProtocol::SessionSteeringMethod
        );
        assert_eq!(
            detect_acp_steer_protocol(
                &json!({"agentCapabilities": {"_meta": {"fx": {"steering": true}}}})
            ),
            AcpSteerProtocol::FxMetaPromptSteer
        );
        assert_eq!(
            detect_acp_steer_protocol(&json!({"agentCapabilities": {"loadSession": true}})),
            AcpSteerProtocol::None
        );

        // 1. Mock `_session/steering` adapter (codex-acp / claude-agent-acp)
        let codex_script = script_dir.join("mock_codex_steering.py");
        std::fs::write(
            &codex_script,
            r#"#!/usr/bin/env python3
import json, sys, threading, time

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

steers = []
saw_cancel = False
steer_evt = threading.Event()
turn_lock = threading.Lock()
active_turn = False

def run_turn(rid, text):
    global active_turn
    active_turn = True
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-codex-1",
        "update": {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "Running", "kind": "execute", "status": "in_progress"}
    }})
    # Wait for in-flight steer to arrive during the tool step
    steer_evt.wait(2.0)
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-codex-1",
        "update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-1", "status": "completed"}
    }})
    reply = f"MAIN={text}|STEERS={','.join(steers)}|CANCELLED={saw_cancel}"
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-codex-1",
        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
    }})
    active_turn = False
    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})

for raw in sys.stdin:
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": "codex-acp", "version": "1.0"},
            "_meta": {"steering": {"supported": True}}
        }})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-codex-1"}})
    elif m == "session/cancel":
        saw_cancel = True
    elif m == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        threading.Thread(target=run_turn, args=(rid, text), daemon=True).start()
    elif m == "_session/steering":
        idle_behavior = msg["params"].get("_meta", {}).get("steering", {}).get("idleBehavior")
        if not active_turn and idle_behavior == "promptRequired":
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": "No active turn"}})
        else:
            steers.append(msg["params"]["prompt"][0]["text"] + f":{idle_behavior}")
            steer_evt.set()
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
"#,
        )
        .unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&codex_script), &root)
            .with_context_preamble(false);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect codex steering mock");
        assert_eq!(
            session.steer_protocol(),
            AcpSteerProtocol::SessionSteeringMethod
        );
        let handle = session.cancel_handle();
        assert!(handle.supports_in_flight_steer());

        let steer_handle = handle.clone();
        let steer_sent = Arc::new(AtomicBool::new(false));
        let steer_sent_cb = Arc::clone(&steer_sent);
        let rep = session
            .prompt_turn("Build edit", |ev| {
                if matches!(ev, AcpStreamEvent::ToolCallUpdated { .. })
                    && !steer_sent_cb.swap(true, Ordering::SeqCst)
                {
                    steer_handle
                        .steer_in_flight("Keep legacy API")
                        .expect("in-flight _session/steering");
                }
            })
            .await
            .expect("steered turn completes cleanly");
        assert!(!rep.cancelled);
        assert_eq!(rep.stop_reason, "end_turn");
        assert!(rep.unconsumed_steers.is_empty());
        assert!(
            rep.reply_text
                .contains("STEERS=Keep legacy API:promptRequired|CANCELLED=False"),
            "unexpected reply: {}",
            rep.reply_text
        );
        assert_eq!(rep.tool_calls.len(), 1);
        assert_eq!(rep.tool_calls[0].status, "completed");
        session.shutdown().await.unwrap();

        // 2. Mock `fx acp` native `_meta.fx.steering` agent
        let fx_script = script_dir.join("mock_fx_steering.py");
        std::fs::write(
            &fx_script,
            r#"#!/usr/bin/env python3
import json, sys, threading

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

steers = []
saw_cancel = False
steer_evt = threading.Event()

def run_turn(rid, text):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-fx-1",
        "update": {"sessionUpdate": "tool_call", "toolCallId": "tc-fx", "title": "Running", "kind": "execute", "status": "in_progress"}
    }})
    steer_evt.wait(2.0)
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-fx-1",
        "update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-fx", "status": "completed"}
    }})
    for s in steers:
        send({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "sess-fx-1",
            "update": {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": s}}
        }})
    reply = f"FX_MAIN={text}|FX_STEERS={','.join(steers)}|CANCELLED={saw_cancel}"
    send({"jsonrpc": "2.0", "method": "session/update", "params": {
        "sessionId": "sess-fx-1",
        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
    }})
    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})

for raw in sys.stdin:
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": 1,
            "agentInfo": {"name": "fx", "version": "0.0.21"},
            "agentCapabilities": {"loadSession": True, "_meta": {"fx": {"steering": True}}}
        }})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-fx-1"}})
    elif m == "session/cancel":
        saw_cancel = True
    elif m == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        is_fx_steer = msg["params"].get("_meta", {}).get("fx", {}).get("steer") is True
        if is_fx_steer:
            steers.append(text)
            steer_evt.set()
        else:
            threading.Thread(target=run_turn, args=(rid, text), daemon=True).start()
"#,
        )
        .unwrap();

        let fx_cfg = AcpSessionConfig::new(mock_agent_descriptor(&fx_script), &root)
            .with_context_preamble(false);
        let mut fx_session = AcpPersistentSession::connect(fx_cfg)
            .await
            .expect("connect fx steering mock");
        assert_eq!(
            fx_session.steer_protocol(),
            AcpSteerProtocol::FxMetaPromptSteer
        );
        let fx_handle = fx_session.cancel_handle();
        let fx_sent = Arc::new(AtomicBool::new(false));
        let fx_sent_cb = Arc::clone(&fx_sent);
        let fx_rep = fx_session
            .prompt_turn("Canon edit", |ev| {
                if matches!(ev, AcpStreamEvent::ToolCallUpdated { .. })
                    && !fx_sent_cb.swap(true, Ordering::SeqCst)
                {
                    fx_handle
                        .steer_in_flight("Loop seamlessly")
                        .expect("in-flight _meta.fx.steer");
                }
            })
            .await
            .expect("fx steered turn completes cleanly");
        assert!(!fx_rep.cancelled);
        assert_eq!(fx_rep.stop_reason, "end_turn");
        assert!(
            fx_rep
                .reply_text
                .contains("FX_STEERS=Loop seamlessly|CANCELLED=False"),
            "unexpected fx reply: {}",
            fx_rep.reply_text
        );
        assert_eq!(fx_rep.tool_calls.len(), 1);
        assert_eq!(fx_rep.tool_calls[0].status, "completed");

        fx_session.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }

    #[tokio::test]
    async fn test_session_pool_design_md_injects_turn0_skips_ai_self_write_and_detects_human_edits()
    {
        let root = unique_temp_dir("design-delta-ws");
        let script_dir = unique_temp_dir("design-delta-script");
        let _ = crate::mcp_server::VivaMcpDispatcher::open(&root).expect("open workspace");
        viva_timeline::write_design_doc_atomic(
            &root,
            "# 剪辑设计蓝图\n\n## 2. 硬性创作约束\n- 开场 3 秒内必须抛出痛点\n",
        )
        .unwrap();

        let script_path = script_dir.join("design_delta_echo.py");
        let script = format!(
            r##"
import json, pathlib, sys

DESIGN = pathlib.Path({design_path:?})
turn = 0

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        send({{"jsonrpc": "2.0", "id": rid, "result": {{"protocolVersion": 1, "agentInfo": {{"name": "design-mock", "version": "1.0"}}}}}})
    elif m == "session/new":
        send({{"jsonrpc": "2.0", "id": rid, "result": {{"sessionId": "sess-design-1"}}}})
    elif m == "session/prompt":
        prompt_text = msg["params"]["prompt"][0]["text"]
        if turn == 0:
            # Simulate AI updating DESIGN.md itself during Turn 0
            DESIGN.write_text("# 剪辑设计蓝图\n\n## 2. 硬性创作约束\n- 开场 3 秒内必须抛出痛点\n\n## 4. 决策记录\n- AI 已裁剪开场停顿\n", encoding="utf-8")
        turn += 1
        send({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": "sess-design-1",
                "update": {{
                    "sessionUpdate": "agent_message_chunk",
                    "content": {{"type": "text", "text": prompt_text}}
                }}
            }}
        }})
        send({{"jsonrpc": "2.0", "id": rid, "result": {{"stopReason": "end_turn"}}}})
"##,
            design_path = root.join("DESIGN.md").to_string_lossy().to_string()
        );
        std::fs::write(&script_path, script).unwrap();

        let cfg = AcpSessionConfig::new(mock_agent_descriptor(&script_path), &root)
            .with_permission_mode(PermissionMode::AutoApproveWorkspace)
            .with_context_preamble(true);
        let mut session = AcpPersistentSession::connect(cfg)
            .await
            .expect("connect design mock");

        // Turn 0: embeds full DESIGN.md & bidirectional contract
        let t0 = session
            .prompt_turn("先精剪开场", |_| {})
            .await
            .expect("turn 0");
        assert!(
            t0.reply_text
                .contains("<project_design_blueprint path=\"DESIGN.md\">")
        );
        assert!(t0.reply_text.contains("开场 3 秒内必须抛出痛点"));

        // Turn 1: AI modified DESIGN.md during Turn 0 -> fingerprint refreshed at end of Turn 0,
        // so Turn 1 does NOT waste tokens re-injecting AI's own write.
        let t1 = session
            .prompt_turn("继续处理 B-roll", |_| {})
            .await
            .expect("turn 1");
        assert_eq!(t1.reply_text, "继续处理 B-roll");

        // Between Turn 1 and Turn 2: human manually edits DESIGN.md on disk!
        viva_timeline::write_design_doc_atomic(
            &root,
            "# 剪辑设计蓝图\n\n## 2. 硬性创作约束\n- 改为柔和电影感调色，严禁高饱和\n",
        )
        .unwrap();

        // Turn 2: persistent session automatically detects disk edit and prepends delta notice.
        let t2 = session
            .prompt_turn("开始调色", |_| {})
            .await
            .expect("turn 2");
        assert!(
            t2.reply_text
                .contains("[Viva Notice: Project Editing Blueprint Updated on Disk"),
            "Expected updated blueprint notice on Turn 2, got: {}",
            t2.reply_text
        );
        assert!(t2.reply_text.contains("改为柔和电影感调色，严禁高饱和"));
        assert!(t2.reply_text.contains("User Request: 开始调色"));

        session.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&script_dir);
    }
}
