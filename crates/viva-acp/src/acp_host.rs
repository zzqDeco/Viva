//! Pure ACP (Agent Client Protocol) v1 Host over stdio (`tokio::process::Command`).
//!
//! Discovers any ACP-capable coding agent on macOS (`fx`, `opencode`, `cursor-agent`, `kimi`,
//! `qwen`, `copilot`, `dsh`, `agy`, etc.) and speaks standard ACP v1 JSON-RPC 2.0 (`initialize`,
//! `session/new`, `session/prompt`, `session/update`, `session/request_permission`, `fs/*`).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpAgentDescriptor {
    pub id: String,
    pub display_name: String,
    pub binary_path: PathBuf,
    #[serde(default)]
    pub acp_args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub is_custom: bool,
}

/// Protocol-level lossless mid-turn steering capability negotiated during ACP `initialize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpSteerProtocol {
    /// Pure ACP v1 agent without in-flight steering (`kimi`, `dsh`, `gemini`, etc.).
    #[default]
    None,
    /// Pre-standard ACP `_session/steering` extension (`@agentclientprotocol/codex-acp`,
    /// `@agentclientprotocol/claude-agent-acp`, ACP PR #1261).
    SessionSteeringMethod,
    /// `fx acp` native steering (`session/prompt` with `"_meta": { "fx": { "steer": true } }`).
    FxMetaPromptSteer,
}

impl AcpSteerProtocol {
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Detects protocol-level lossless mid-turn steering support from an ACP `initialize` result.
pub fn detect_acp_steer_protocol(init_res: &Value) -> AcpSteerProtocol {
    let std_steering = init_res
        .pointer("/_meta/steering/supported")
        .and_then(Value::as_bool)
        == Some(true)
        || init_res
            .pointer("/agentCapabilities/_meta/steering/supported")
            .and_then(Value::as_bool)
            == Some(true)
        || init_res
            .pointer("/agentCapabilities/steering/supported")
            .and_then(Value::as_bool)
            == Some(true)
        || init_res.pointer("/_meta/steering").and_then(Value::as_bool) == Some(true)
        || init_res
            .pointer("/agentCapabilities/_meta/steering")
            .and_then(Value::as_bool)
            == Some(true);
    if std_steering {
        return AcpSteerProtocol::SessionSteeringMethod;
    }

    let fx_steering = init_res
        .pointer("/agentCapabilities/_meta/fx/steering")
        .and_then(Value::as_bool)
        == Some(true)
        || init_res
            .pointer("/_meta/fx/steering")
            .and_then(Value::as_bool)
            == Some(true);
    if fx_steering {
        return AcpSteerProtocol::FxMetaPromptSteer;
    }

    AcpSteerProtocol::None
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpHandshakeReport {
    pub agent_name: String,
    pub agent_version: String,
    pub supports_load_session: bool,
    pub latency_ms: u64,
    #[serde(default)]
    pub steer_protocol: AcpSteerProtocol,
}

/// A single selectable choice inside an [`AcpConfigOption`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpConfigChoice {
    pub value: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional group label when an ACP agent returns grouped options (e.g. `dsh --profile acp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

/// Standard ACP v1 session configuration option (`configOptions` entry from `session/new`,
/// `session/load`, `session/set_config_option`, or `config_option_update`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpConfigOption {
    /// Option identifier passed as `configId` in `session/set_config_option`
    /// (or `"__legacy_model__"` for legacy `result.models` -> `session/set_model` agents).
    pub id: String,
    pub name: String,
    /// Semantic category (`"model"`, `"model_config"`, `"thought_level"`, `"mode"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub current_value: String,
    pub options: Vec<AcpConfigChoice>,
}

/// Synthetic `config_id` used internally when adapting legacy `result.models` to `session/set_model`.
pub const LEGACY_ACP_MODEL_CONFIG_ID: &str = "__legacy_model__";

impl AcpConfigOption {
    pub fn is_model_selector(&self) -> bool {
        self.category.as_deref() == Some("model")
            || matches!(self.id.as_str(), "model" | LEGACY_ACP_MODEL_CONFIG_ID)
    }

    pub fn is_model_provider_selector(&self) -> bool {
        self.category.as_deref() == Some("model_config") || self.id == "provider"
    }

    pub fn is_thought_level_selector(&self) -> bool {
        self.category.as_deref() == Some("thought_level")
            || matches!(self.id.as_str(), "effort" | "reasoning_effort" | "thinking")
    }

    pub fn current_display_name(&self) -> &str {
        self.options
            .iter()
            .find(|o| o.value == self.current_value)
            .map(|o| o.name.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(self.current_value.as_str())
    }
}

/// Extracts a clean, human-readable error message from a JSON-RPC 2.0 `error` object,
/// unwrapping nested `data.details` (e.g. Gemini CLI auth diagnostics) instead of dumping raw JSON.
pub fn format_acp_rpc_error(err: &Value) -> String {
    let msg = err
        .get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let details = err
        .pointer("/data/details")
        .and_then(Value::as_str)
        .or_else(|| err.get("data").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match (msg, details) {
        (Some(m), Some(d)) if m.eq_ignore_ascii_case("Internal error") || d.contains(m) => {
            d.to_string()
        }
        (Some(m), Some(d)) if !m.contains(d) => format!("{m}: {d}"),
        (Some(m), _) => m.to_string(),
        (None, Some(d)) => d.to_string(),
        (None, None) => format!("ACP JSON-RPC error: {err}"),
    }
}

/// Parses ACP session `configOptions` (supporting both flat options and grouped options such as
/// `dsh`) plus legacy `models.availableModels` fallback into normalized [`AcpConfigOption`] entries.
pub fn parse_acp_config_options(payload: &Value) -> Vec<AcpConfigOption> {
    let mut out = Vec::new();

    if let Some(arr) = payload.get("configOptions").and_then(Value::as_array) {
        for item in arr {
            if let Some(parsed) = parse_single_config_option(item) {
                out.push(parsed);
            }
        }
    } else if let Some(single) = parse_single_config_option(payload) {
        out.push(single);
    }

    // Fallback for legacy ACP agents returning `models: { currentModelId, availableModels }`.
    if !out.iter().any(AcpConfigOption::is_model_selector)
        && let Some(models_obj) = payload.get("models").and_then(Value::as_object)
        && let Some(avail) = models_obj.get("availableModels").and_then(Value::as_array)
    {
        let mut choices = Vec::new();
        for m in avail {
            let Some(val) = m
                .get("modelId")
                .or_else(|| m.get("id"))
                .or_else(|| m.get("value"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let name = m
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(val)
                .to_string();
            let description = m
                .get("description")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned);
            choices.push(AcpConfigChoice {
                value: val.to_string(),
                name,
                description,
                group: None,
            });
        }
        if !choices.is_empty() {
            let current_value = models_obj
                .get("currentModelId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| choices[0].value.clone());
            out.push(AcpConfigOption {
                id: LEGACY_ACP_MODEL_CONFIG_ID.to_string(),
                name: "Model".to_string(),
                category: Some("model".to_string()),
                description: None,
                current_value,
                options: choices,
            });
        }
    }

    out
}

fn parse_single_config_option(item: &Value) -> Option<AcpConfigOption> {
    let obj = item.as_object()?;
    let id = obj
        .get("id")
        .or_else(|| obj.get("configId"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?
        .to_string();
    let opts_arr = obj.get("options").and_then(Value::as_array)?;
    let mut choices = Vec::new();
    for entry in opts_arr {
        if let Some(sub_opts) = entry.get("options").and_then(Value::as_array) {
            let group_name = entry
                .get("name")
                .or_else(|| entry.get("group"))
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned);
            for sub in sub_opts {
                if let Some(choice) = parse_config_choice(sub, group_name.clone()) {
                    choices.push(choice);
                }
            }
        } else if let Some(choice) = parse_config_choice(entry, None) {
            choices.push(choice);
        }
    }
    if choices.is_empty() {
        return None;
    }
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&id)
        .to_string();
    let category = obj
        .get("category")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned);
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned);
    let current_value = obj
        .get("currentValue")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| choices[0].value.clone());
    Some(AcpConfigOption {
        id,
        name,
        category,
        description,
        current_value,
        options: choices,
    })
}

fn parse_config_choice(entry: &Value, group: Option<String>) -> Option<AcpConfigChoice> {
    let value = entry
        .get("value")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?
        .to_string();
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&value)
        .to_string();
    let description = entry
        .get("description")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned);
    Some(AcpConfigChoice {
        value,
        name,
        description,
        group,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AcpStreamEvent {
    AgentConnected {
        name: String,
        version: String,
    },
    SessionStarted {
        session_id: String,
    },
    ConfigOptionsUpdated(Vec<AcpConfigOption>),
    TextDelta(String),
    ThoughtDelta(String),
    ToolActivity(String),
    ToolCallUpdated {
        tool_call_id: String,
        title: String,
        kind: Option<String>,
        status: String,
        locations: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpPromptResult {
    pub agent_name: String,
    pub agent_version: String,
    pub session_id: String,
    pub reply_text: String,
    pub stop_reason: String,
}

const KNOWN_ACP_AGENTS: &[(&str, &str, &str, &[&str])] = &[
    ("fx", "fx CLI (ACP Native)", "fx", &["acp", "--full-access"]),
    (
        "claude-code-acp",
        "Claude Code (ACP)",
        "claude-code-acp",
        &[],
    ),
    ("codex-acp", "Codex CLI (ACP)", "codex-acp", &[]),
    ("codex", "OpenAI Codex CLI", "codex", &["--acp"]),
    ("gemini", "Gemini CLI", "gemini", &["--experimental-acp"]),
    ("opencode", "OpenCode", "opencode", &["acp"]),
    ("goose", "Block Goose", "goose", &["acp"]),
    ("cursor", "Cursor Agent CLI", "cursor-agent", &["acp"]),
    ("kimi", "Kimi Code ACP", "kimi", &["acp"]),
    ("qwen", "Qwen Code", "qwen", &["--acp"]),
    ("kiro", "Kiro CLI", "kiro-cli", &["acp"]),
    ("auggie", "Augment Auggie", "auggie", &["--acp"]),
    ("copilot", "GitHub Copilot ACP", "copilot", &["--acp"]),
    (
        "deepseek",
        "DeepSeek Harness ACP",
        "dsh",
        &["--profile", "acp"],
    ),
    (
        "antigravity",
        "Antigravity ACP",
        "agy",
        &["acp", "--process-per-session"],
    ),
];

/// Discovers every ACP-speaking coding agent currently installed on this Mac's `PATH` or common bin dirs.
pub fn discover_acp_agents() -> Vec<AcpAgentDescriptor> {
    let existing_path = std::env::var_os("PATH");
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let search_dirs =
        crate::registry::enriched_macos_search_paths(existing_path.as_deref(), home_dir.as_deref());
    discover_acp_agents_in_paths(&search_dirs)
}

pub(crate) fn discover_acp_agents_in_paths(search_dirs: &[PathBuf]) -> Vec<AcpAgentDescriptor> {
    let mut found = Vec::new();
    for &(id, display_name, bin_name, args) in KNOWN_ACP_AGENTS {
        if let Some(bin_path) = search_dirs
            .iter()
            .map(|d| d.join(bin_name))
            .find(|p| crate::registry::is_executable_file(p))
        {
            found.push(AcpAgentDescriptor {
                id: id.to_string(),
                display_name: display_name.to_string(),
                binary_path: bin_path,
                acp_args: args.iter().map(|s| (*s).to_string()).collect(),
                env: BTreeMap::new(),
                is_custom: false,
            });
        }
    }
    found
}

pub struct AcpStudioClient {
    pub agent: AcpAgentDescriptor,
    pub viva_cli_binary: Option<PathBuf>,
}

impl AcpStudioClient {
    pub fn new(agent: AcpAgentDescriptor, viva_cli_binary: Option<PathBuf>) -> Self {
        Self {
            agent,
            viva_cli_binary,
        }
    }

    /// Performs an ACP v1 `initialize` handshake probe returning agent identity, capabilities,
    /// and measured round-trip latency.
    pub async fn probe_handshake_detailed(&self) -> Result<AcpHandshakeReport> {
        let started = Instant::now();
        let child_env = crate::registry::build_child_env(&self.agent);
        let spawn_bin = crate::registry::resolve_spawn_binary(&self.agent.binary_path, &child_env);
        let mut child = Command::new(&spawn_bin)
            .args(&self.agent.acp_args)
            .envs(&child_env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to launch ACP agent {}",
                    self.agent.binary_path.display()
                )
            })?;

        if let Some(stderr) = child.stderr.take() {
            crate::telemetry::spawn_acp_stderr_drain(self.agent.id.clone(), stderr);
        }

        let mut stdin = child.stdin.take().context("missing ACP stdin")?;
        let stdout = child.stdout.take().context("missing ACP stdout")?;
        let mut lines = BufReader::new(stdout).lines();

        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": true }
                },
                "clientInfo": { "name": "Viva", "version": env!("CARGO_PKG_VERSION") }
            }
        });
        stdin
            .write_all(format!("{}\n", serde_json::to_string(&init_req)?).as_bytes())
            .await?;
        stdin.flush().await?;

        let read_res = tokio::time::timeout(std::time::Duration::from_secs(15), async {
            while let Some(line) = lines.next_line().await? {
                if let Ok(val) = serde_json::from_str::<Value>(&line)
                    && val.get("id") == Some(&json!(1))
                    && val.get("method").is_none()
                {
                    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
                        bail!("{}", format_acp_rpc_error(err));
                    }
                    let init_res = val.get("result").cloned().unwrap_or_else(|| json!({}));
                    let info = init_res.get("agentInfo");
                    let agent_name = info
                        .and_then(|i| i.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or(&self.agent.display_name)
                        .to_string();
                    let agent_version = info
                        .and_then(|i| i.get("version"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    let supports_load_session = init_res
                        .pointer("/agentCapabilities/loadSession")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let steer_protocol = detect_acp_steer_protocol(&init_res);
                    let latency_ms =
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    tracing::info!(
                        agent = %self.agent.id,
                        name = %agent_name,
                        version = %agent_version,
                        supports_load_session,
                        ?steer_protocol,
                        latency_ms,
                        "ACP handshake probe succeeded"
                    );
                    return Ok(AcpHandshakeReport {
                        agent_name,
                        agent_version,
                        supports_load_session,
                        latency_ms,
                        steer_protocol,
                    });
                }
            }
            bail!("ACP agent closed stdout before replying to initialize")
        })
        .await;

        let _ = child.kill().await;
        match read_res {
            Ok(res) => res,
            Err(_) => bail!("ACP initialize handshake timed out after 15s"),
        }
    }

    /// Performs an ACP v1 `initialize` handshake probe to verify agent liveness & capabilities.
    pub async fn probe_handshake(&self) -> Result<(String, String)> {
        let report = self.probe_handshake_detailed().await?;
        Ok((report.agent_name, report.agent_version))
    }

    /// Runs a complete editing turn over ACP (`initialize` -> `session/new` with Viva MCP -> `session/prompt`).
    pub async fn run_editing_prompt<F>(
        &self,
        project_root: &Path,
        user_prompt: &str,
        mut on_event: F,
    ) -> Result<AcpPromptResult>
    where
        F: FnMut(AcpStreamEvent),
    {
        let child_env = crate::registry::build_child_env(&self.agent);
        let spawn_bin = crate::registry::resolve_spawn_binary(&self.agent.binary_path, &child_env);
        let mut child = crate::os_sandbox::build_sandboxed_acp_command(
            &spawn_bin,
            &self.agent.acp_args,
            &child_env,
            project_root,
            crate::session_pool::PermissionMode::AutoApproveWorkspace,
            true,
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn ACP agent {}", self.agent.display_name))?;

        if let Some(stderr) = child.stderr.take() {
            crate::telemetry::spawn_acp_stderr_drain(self.agent.id.clone(), stderr);
        }

        let mut stdin = child.stdin.take().context("missing ACP stdin")?;
        let stdout = child.stdout.take().context("missing ACP stdout")?;
        let mut lines = BufReader::new(stdout).lines();

        // 1. initialize
        send_json(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": { "readTextFile": true, "writeTextFile": true }
                    },
                    "clientInfo": { "name": "Viva", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
        )
        .await?;

        let init_res =
            wait_for_response(&mut lines, &mut stdin, 1, project_root, &mut on_event).await?;
        let agent_name = init_res
            .pointer("/agentInfo/name")
            .and_then(Value::as_str)
            .unwrap_or(&self.agent.id)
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

        // 2. session/new (injecting Viva's embedded MCP tool server when viva binary is available)
        let mcp_servers = if let Some(ref cli) = self.viva_cli_binary
            && cli.exists()
        {
            json!([{
                "name": "viva",
                "command": cli.to_string_lossy(),
                "args": ["mcp", "--project", project_root.to_string_lossy()],
                "env": []
            }])
        } else {
            json!([])
        };

        send_json(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/new",
                "params": {
                    "cwd": project_root.to_string_lossy(),
                    "mcpServers": mcp_servers
                }
            }),
        )
        .await?;

        let sess_res =
            wait_for_response(&mut lines, &mut stdin, 2, project_root, &mut on_event).await?;
        let session_id = sess_res
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("ACP session/new missing sessionId: {sess_res}"))?
            .to_string();
        on_event(AcpStreamEvent::SessionStarted {
            session_id: session_id.clone(),
        });

        // 3. session/prompt with dynamic Viva Timeline-as-HTML context preamble
        let contextual_prompt = format_viva_context_preamble(project_root, user_prompt);

        let mut collected_text = String::new();
        send_json(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": contextual_prompt }]
                }
            }),
        )
        .await?;

        let prompt_res = wait_for_response(&mut lines, &mut stdin, 3, project_root, &mut |ev| {
            if let AcpStreamEvent::TextDelta(ref chunk) = ev {
                collected_text.push_str(chunk);
            }
            on_event(ev);
        })
        .await?;

        let stop_reason = prompt_res
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or("end_turn")
            .to_string();
        let _ = child.kill().await;

        Ok(AcpPromptResult {
            agent_name,
            agent_version,
            session_id,
            reply_text: collected_text,
            stop_reason,
        })
    }
}

/// Resolves the active timeline's relative path (e.g. `source/timelines/<active>.html`)
/// dynamically from `source/flova.html` without mutating the project directory.
pub(crate) fn resolve_active_timeline_relative_path(project_root: &Path) -> String {
    let ws = viva_timeline::ProjectWorkspace {
        root: project_root.to_path_buf(),
    };
    let active_abs = ws.active_timeline_path();
    active_abs
        .strip_prefix(project_root)
        .unwrap_or(&active_abs)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Builds the ACP prompt context preamble pointing at the workspace's live active sequence HTML
/// and embedding the bidirectional `DESIGN.md` editing blueprint & optional `AGENTS.md` rules.
pub(crate) fn format_viva_context_preamble(project_root: &Path, user_prompt: &str) -> String {
    format_viva_context_preamble_with_mode(
        project_root,
        user_prompt,
        crate::session_pool::PermissionMode::AutoApproveWorkspace,
    )
}

/// Builds the ACP prompt context preamble with permission-mode-aware `DESIGN.md` maintenance rules.
pub(crate) fn format_viva_context_preamble_with_mode(
    project_root: &Path,
    user_prompt: &str,
    permission_mode: crate::session_pool::PermissionMode,
) -> String {
    let rel_active = resolve_active_timeline_relative_path(project_root);
    let abs_active = project_root.join(&rel_active);
    let abs_design = project_root.join(viva_timeline::DESIGN_DOC_FILENAME);
    let snap = viva_timeline::read_project_design_context(
        project_root,
        viva_timeline::MAX_DESIGN_DOC_CONTEXT_CHARS,
    );

    let mut out = format!(
        "[Viva macOS Video Workbench Context]\nProject Root: {}\nActive HTML Timeline: {} ({})\nEditing Blueprint File: {} ({})\nRules: Edit timeline HTML with full closing tags (</video>, </audio>, </div>), keep clip IDs stable, and use Viva MCP tools (or file tools) when needed.\nWorkspace Hygiene: Process writes are OS-sandboxed strictly to Project Root. Keep timelines in source/timelines/*.html (registered in source/flova.html), components in source/components/<id>/, rendered deliverables in outputs/, docs in DESIGN.md or docs/*.md, and put any temporary/intermediate scratch files strictly in .viva/scratch/ (never litter loose temp files in the project root).",
        project_root.display(),
        abs_active.display(),
        rel_active,
        abs_design.display(),
        viva_timeline::DESIGN_DOC_FILENAME,
    );

    match permission_mode {
        crate::session_pool::PermissionMode::AutoApproveWorkspace => {
            out.push_str(
                "\nBlueprint Contract (DESIGN.md):\n\
                 - Obey DESIGN.md (especially Section 2 Hard Creative Constraints) and AGENTS.md if present. Never delete or override user-authored hard constraints unless the user explicitly asks to change them.\n\
                 - Whenever your edits establish or alter narrative/act structure, pacing logic, visual/caption/color styling, audio mix conventions, or key editorial decisions (or if DESIGN.md does not yet exist when making structural edits), create or update DESIGN.md (via Viva MCP `write_project_information` with `kind: \"design_doc\"` or direct workspace file write) so it remains the living source of truth for the project's editing logic. Skip updating DESIGN.md for read-only Q&A or trivial single-frame tweaks.",
            );
        }
        crate::session_pool::PermissionMode::ReadOnly => {
            out.push_str(
                "\nRead-Only Mode: Treat DESIGN.md and AGENTS.md below as reference context only; do NOT modify timeline HTML, DESIGN.md, or any workspace files.",
            );
        }
    }

    if let Some(ref design_md) = snap.design_md {
        out.push_str("\n\n<project_design_blueprint path=\"DESIGN.md\">\n");
        out.push_str(design_md);
        out.push_str("\n</project_design_blueprint>");
    } else {
        out.push_str(
            "\nDESIGN.md Status: Not yet created on disk (initialize DESIGN.md when establishing project editing structure or style).",
        );
    }

    if let Some(ref agents_md) = snap.agents_md {
        out.push_str("\n\n<project_agents_rules path=\"AGENTS.md\">\n");
        out.push_str(agents_md);
        out.push_str("\n</project_agents_rules>");
    }

    out.push_str("\n\nUser Request: ");
    out.push_str(user_prompt);
    out
}

/// Formats a compact delta notice prepended on subsequent persistent ACP turns whenever the user
/// edits `DESIGN.md` or `AGENTS.md` on disk between turns.
pub(crate) fn format_updated_design_preamble(
    snap: &viva_timeline::ProjectDesignSnapshot,
    permission_mode: crate::session_pool::PermissionMode,
    user_prompt: &str,
) -> String {
    let mut out = String::from(
        "[Viva Notice: Project Editing Blueprint Updated on Disk — Follow Latest Constraints]",
    );
    if permission_mode == crate::session_pool::PermissionMode::ReadOnly {
        out.push_str(" (Read-Only Mode: reference only, do NOT edit files)");
    }
    if let Some(ref design_md) = snap.design_md {
        out.push_str("\n<project_design_blueprint path=\"DESIGN.md\">\n");
        out.push_str(design_md);
        out.push_str("\n</project_design_blueprint>");
    } else {
        out.push_str("\nDESIGN.md Status: Removed or cleared on disk.");
    }
    if let Some(ref agents_md) = snap.agents_md {
        out.push_str("\n<project_agents_rules path=\"AGENTS.md\">\n");
        out.push_str(agents_md);
        out.push_str("\n</project_agents_rules>");
    }
    out.push_str("\n\nUser Request: ");
    out.push_str(user_prompt);
    out
}

async fn send_json(stdin: &mut tokio::process::ChildStdin, val: &Value) -> Result<()> {
    let mut s = serde_json::to_string(val)?;
    s.push('\n');
    stdin.write_all(s.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn wait_for_response<F>(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    stdin: &mut tokio::process::ChildStdin,
    target_id: i64,
    project_root: &Path,
    on_event: &mut F,
) -> Result<Value>
where
    F: FnMut(AcpStreamEvent),
{
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };

        // Match response to our request
        if msg.get("id") == Some(&json!(target_id)) && msg.get("method").is_none() {
            if let Some(err) = msg.get("error") {
                bail!("{}", format_acp_rpc_error(err));
            }
            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }

        // Handle agent -> client notifications & requests
        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            match method {
                "session/update" => {
                    if let Some(upd) = params.get("update") {
                        let kind = upd
                            .get("sessionUpdate")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        match kind {
                            "agent_message_chunk" => {
                                if let Some(txt) =
                                    upd.pointer("/content/text").and_then(Value::as_str)
                                {
                                    on_event(AcpStreamEvent::TextDelta(txt.to_string()));
                                }
                            }
                            "agent_thought_chunk" => {
                                if let Some(txt) =
                                    upd.pointer("/content/text").and_then(Value::as_str)
                                {
                                    on_event(AcpStreamEvent::ThoughtDelta(txt.to_string()));
                                }
                            }
                            "tool_call" | "tool_call_update" => {
                                let tool_call_id = upd
                                    .get("toolCallId")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                let tool_kind =
                                    upd.get("kind").and_then(Value::as_str).map(String::from);
                                let title = upd
                                    .get("title")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.trim().is_empty())
                                    .map(String::from)
                                    .or_else(|| tool_kind.clone())
                                    .unwrap_or_else(|| "tool_call".to_string());
                                let status = upd
                                    .get("status")
                                    .and_then(Value::as_str)
                                    .map(String::from)
                                    .unwrap_or_else(|| {
                                        if kind == "tool_call" {
                                            "in_progress".to_string()
                                        } else {
                                            "updated".to_string()
                                        }
                                    });
                                let locations = crate::session_pool::extract_locations(upd);
                                on_event(AcpStreamEvent::ToolCallUpdated {
                                    tool_call_id,
                                    title,
                                    kind: tool_kind,
                                    status,
                                    locations,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                "session/request_permission" => {
                    if let Some(req_id) = msg.get("id") {
                        let (reply, _) = crate::session_pool::evaluate_permission_request(
                            req_id,
                            &params,
                            project_root,
                            crate::session_pool::PermissionMode::AutoApproveWorkspace,
                        );
                        send_json(stdin, &reply).await?;
                    }
                }
                "fs/read_text_file" => {
                    if let Some(req_id) = msg.get("id") {
                        let raw = params.get("path").and_then(Value::as_str).unwrap_or("");
                        let reply = if raw.is_empty() {
                            json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": { "code": -32602, "message": "Missing path for fs/read_text_file" }
                            })
                        } else {
                            match crate::session_pool::resolve_sandboxed_read_path(
                                project_root,
                                raw,
                            ) {
                                Ok(p) => match std::fs::read_to_string(&p) {
                                    Ok(content) => {
                                        let sliced = crate::session_pool::slice_text_lines(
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
                                },
                                Err(_) => json!({
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": {
                                        "code": -32003,
                                        "message": "Sandbox violation: read path outside project workspace denied"
                                    }
                                }),
                            }
                        };
                        send_json(stdin, &reply).await?;
                    }
                }
                "fs/write_text_file" => {
                    if let Some(req_id) = msg.get("id") {
                        let raw = params.get("path").and_then(Value::as_str).unwrap_or("");
                        let content = params.get("content").and_then(Value::as_str).unwrap_or("");
                        let reply = match crate::session_pool::resolve_sandboxed_write_path(
                            project_root,
                            raw,
                        ) {
                            Ok(p) => match std::fs::write(&p, content) {
                                Ok(()) => json!({ "jsonrpc": "2.0", "id": req_id, "result": {} }),
                                Err(e) => {
                                    json!({ "jsonrpc": "2.0", "id": req_id, "error": { "code": -32002, "message": e.to_string() } })
                                }
                            },
                            Err(_) => {
                                json!({ "jsonrpc": "2.0", "id": req_id, "error": { "code": -32003, "message": "Write outside Viva project root refused" } })
                            }
                        };
                        send_json(stdin, &reply).await?;
                    }
                }
                _ => {}
            }
        }
    }
    bail!("ACP agent terminated unexpectedly while awaiting response id={target_id}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_server::VivaMcpDispatcher;

    #[tokio::test]
    async fn test_acp_discovery_and_live_fx_handshake_plus_mcp_tools() {
        let agents = discover_acp_agents();
        assert!(
            !agents.is_empty(),
            "Expected at least fx ACP agent on this Mac"
        );
        if let Some(fx) = agents.iter().find(|a| a.id == "fx") {
            let client = AcpStudioClient::new(fx.clone(), None);
            let (name, ver) = client
                .probe_handshake()
                .await
                .expect("fx ACP handshake failed");
            assert_eq!(name, "fx");
            assert!(!ver.is_empty());
        }

        let tmp = std::env::temp_dir().join("viva-mcp-test-proj");
        let _ = std::fs::remove_dir_all(&tmp);
        let mut mcp = VivaMcpDispatcher::open(&tmp).expect("open Viva MCP dispatcher");
        assert_eq!(VivaMcpDispatcher::list_tools().len(), 35);

        let ctx = mcp.call_tool("get_project_context", &json!({})).unwrap();
        assert_eq!(ctx["catalog_counts"]["builtin_effects"], 328);
        assert_eq!(ctx["catalog_counts"]["coreai_models"], 46);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_acp_host_enforces_read_sandbox_and_permission_traversal_over_stdio() {
        let base =
            std::env::temp_dir().join(format!("viva-acp-host-sandbox-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let workspace = base.join("nested").join("project");
        let external_dir = base.join("external");
        let script_dir = base.join("script");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();
        std::fs::create_dir_all(&script_dir).unwrap();

        let outside_secret = base.join("outside_secret.txt");
        std::fs::write(&outside_secret, "host-secret").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_secret, workspace.join("sym_outside.txt")).unwrap();

        let authorized_ext = external_dir.join("authorized.txt");
        std::fs::write(&authorized_ext, "acp-host-external-ok").unwrap();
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
            "host-ext".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "host-ext".to_string(),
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

        let script_path = script_dir.join("mock_host_probe.py");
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
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"protocolVersion": 1, "agentInfo": {{"name": "host-probe", "version": "1.0"}}}}}})
    elif method == "session/new":
        send({{"jsonrpc": "2.0", "id": req_id, "result": {{"sessionId": "sess-host-01"}}}})
    elif method == "session/prompt":
        r_hosts = rpc(601, "fs/read_text_file", {{"path": "/etc/hosts"}})
        r_rel = rpc(602, "fs/read_text_file", {{"path": "../../outside_secret.txt"}})
        r_sym = rpc(603, "fs/read_text_file", {{"path": "sym_outside.txt"}})
        r_ext = rpc(604, "fs/read_text_file", {{"path": {ext_uri_json}}})
        r_perm = rpc(605, "session/request_permission", {{
            "sessionId": "sess-host-01",
            "toolCall": {{
                "toolCallId": "tc-host-escape",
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
            "hosts_msg": (r_hosts.get("error") or {{}}).get("message"),
            "rel_code": (r_rel.get("error") or {{}}).get("code"),
            "sym_code": (r_sym.get("error") or {{}}).get("code"),
            "ext_content": (r_ext.get("result") or {{}}).get("content"),
            "perm_option": ((r_perm.get("result") or {{}}).get("outcome") or {{}}).get("optionId"),
        }})
        send({{
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {{
                "sessionId": "sess-host-01",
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

        let agent = AcpAgentDescriptor {
            id: "mock-host-probe".to_string(),
            display_name: "Mock Host Probe".to_string(),
            binary_path: PathBuf::from("/usr/bin/env"),
            acp_args: vec![
                "python3".to_string(),
                "-u".to_string(),
                script_path.to_string_lossy().to_string(),
            ],
            env: BTreeMap::new(),
            is_custom: false,
        };
        let client = AcpStudioClient::new(agent, None);
        let res = client
            .run_editing_prompt(&workspace, "RUN_HOST_SANDBOX_PROBE", |_| {})
            .await
            .expect("host sandbox probe turn");
        let parsed: Value = serde_json::from_str(&res.reply_text).expect("parse host probe json");
        assert_eq!(parsed["hosts_code"], -32003);
        assert_eq!(
            parsed["hosts_msg"],
            "Sandbox violation: read path outside project workspace denied"
        );
        assert_eq!(parsed["rel_code"], -32003);
        #[cfg(unix)]
        assert_eq!(parsed["sym_code"], -32003);
        assert_eq!(parsed["ext_content"], "acp-host-external-ok");
        assert_eq!(parsed["perm_option"], "reject_once");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_acp_host_prompt_preamble_dynamically_tracks_active_sequence() {
        let base =
            std::env::temp_dir().join(format!("viva-acp-host-dynamic-seq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let workspace = base.join("project");
        let script_dir = base.join("script");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&script_dir).unwrap();

        let mut mcp = VivaMcpDispatcher::open(&workspace).expect("open workspace");
        assert!(
            format_viva_context_preamble(&workspace, "Hello")
                .contains("source/timelines/landscape-main.html")
        );

        mcp.call_tool(
            "manage_sequences",
            &json!({
                "action": "create",
                "id": "vertical-cut",
                "name": "Vertical Cut 9x16",
                "width": 1080,
                "height": 1920,
                "fps": 30,
                "set_default": false
            }),
        )
        .expect("create vertical sequence");
        mcp.call_tool(
            "manage_sequences",
            &json!({ "action": "set_default", "id": "vertical-cut" }),
        )
        .expect("switch default sequence");

        let rel = resolve_active_timeline_relative_path(&workspace);
        assert!(
            rel.contains("vertical-cut") && rel.starts_with("source/timelines/"),
            "Expected active relative timeline path under source/timelines/ for vertical-cut, got: {rel}"
        );
        assert!(
            !rel.contains("landscape-main.html"),
            "Default sequence should no longer be landscape-main.html: {rel}"
        );

        // Verify live ACP stdio `session/prompt` payload carries the switched sequence path
        let script_path = script_dir.join("echo_prompt_agent.py");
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
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1, "agentInfo": {"name": "echo-host", "version": "1.0"}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-dyn-01"}})
    elif method == "session/prompt":
        prompt_text = msg["params"]["prompt"][0]["text"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "sess-dyn-01",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": prompt_text}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;
        std::fs::write(&script_path, script).unwrap();

        let agent = AcpAgentDescriptor {
            id: "mock-echo-host".to_string(),
            display_name: "Mock Echo Host".to_string(),
            binary_path: PathBuf::from("/usr/bin/env"),
            acp_args: vec![
                "python3".to_string(),
                "-u".to_string(),
                script_path.to_string_lossy().to_string(),
            ],
            env: BTreeMap::new(),
            is_custom: false,
        };
        let client = AcpStudioClient::new(agent, None);
        let res = client
            .run_editing_prompt(&workspace, "Trim intro by 0.5s", |_| {})
            .await
            .expect("run_editing_prompt");
        assert!(
            res.reply_text.contains(&rel),
            "Expected dynamic active timeline '{rel}' in ACP host preamble, got: {}",
            res.reply_text
        );
        assert!(
            !res.reply_text.contains("landscape-main.html"),
            "Stale hardcoded landscape-main.html must not appear after set_default: {}",
            res.reply_text
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn test_probe_handshake_detailed_reports_capabilities_and_latency() {
        let base = std::env::temp_dir().join(format!(
            "viva-acp-handshake-detailed-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let make_script = |name: &str, supports_load: bool| {
            let path = base.join(format!("{name}.py"));
            let load_lit = if supports_load { "True" } else { "False" };
            let body = format!(
                r#"
import json, sys, time

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if msg.get("method") == "initialize":
        time.sleep(0.01)
        sys.stdout.write(json.dumps({{
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {{
                "protocolVersion": 1,
                "agentInfo": {{"name": "{name}", "version": "2.3.4"}},
                "agentCapabilities": {{"loadSession": {load_lit}}}
            }}
        }}) + "\n")
        sys.stdout.flush()
        break
"#
            );
            std::fs::write(&path, body).unwrap();
            path
        };

        let script_true = make_script("cap-true-agent", true);
        let client_true = AcpStudioClient::new(
            AcpAgentDescriptor {
                id: "cap-true".to_string(),
                display_name: "Cap True".to_string(),
                binary_path: PathBuf::from("/usr/bin/env"),
                acp_args: vec![
                    "python3".to_string(),
                    "-u".to_string(),
                    script_true.to_string_lossy().to_string(),
                ],
                env: BTreeMap::new(),
                is_custom: true,
            },
            None,
        );
        let report_true = client_true
            .probe_handshake_detailed()
            .await
            .expect("detailed handshake (loadSession=true)");
        assert_eq!(report_true.agent_name, "cap-true-agent");
        assert_eq!(report_true.agent_version, "2.3.4");
        assert!(report_true.supports_load_session);
        assert!(report_true.latency_ms >= 5);

        let (name, ver) = client_true
            .probe_handshake()
            .await
            .expect("probe_handshake delegates to detailed");
        assert_eq!(name, "cap-true-agent");
        assert_eq!(ver, "2.3.4");

        let script_false = make_script("cap-false-agent", false);
        let client_false = AcpStudioClient::new(
            AcpAgentDescriptor {
                id: "cap-false".to_string(),
                display_name: "Cap False".to_string(),
                binary_path: PathBuf::from("/usr/bin/env"),
                acp_args: vec![
                    "python3".to_string(),
                    "-u".to_string(),
                    script_false.to_string_lossy().to_string(),
                ],
                env: BTreeMap::new(),
                is_custom: true,
            },
            None,
        );
        let report_false = client_false
            .probe_handshake_detailed()
            .await
            .expect("detailed handshake (loadSession=false)");
        assert_eq!(report_false.agent_name, "cap-false-agent");
        assert_eq!(report_false.agent_version, "2.3.4");
        assert!(!report_false.supports_load_session);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn test_discover_known_acp_agents_expanded_catalog() {
        let dir =
            std::env::temp_dir().join(format!("viva-acp-discover-catalog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bins = [
            "claude-code-acp",
            "codex-acp",
            "codex",
            "gemini",
            "opencode",
            "goose",
            "qwen",
            "kiro-cli",
            "auggie",
        ];
        for bin in bins {
            let p = dir.join(bin);
            std::fs::write(&p, "#!/bin/sh\nexit 0\n").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = std::fs::metadata(&p).unwrap().permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&p, perms).unwrap();
            }
        }

        let found = discover_acp_agents_in_paths(std::slice::from_ref(&dir));
        let ids: Vec<&str> = found.iter().map(|a| a.id.as_str()).collect();
        for expected_id in [
            "claude-code-acp",
            "codex-acp",
            "codex",
            "gemini",
            "opencode",
            "goose",
            "qwen",
            "kiro",
            "auggie",
        ] {
            assert!(
                ids.contains(&expected_id),
                "Expected discovered agent '{expected_id}' in {ids:?}"
            );
        }
        let gemini = found.iter().find(|a| a.id == "gemini").unwrap();
        assert_eq!(gemini.display_name, "Gemini CLI");
        assert_eq!(gemini.acp_args, vec!["--experimental-acp"]);
        assert!(!gemini.is_custom);
        assert!(gemini.env.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_viva_context_preamble_embeds_design_md_and_respects_permission_mode() {
        let base =
            std::env::temp_dir().join(format!("viva-acp-design-preamble-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let _ = VivaMcpDispatcher::open(&base).expect("open workspace");
        viva_timeline::write_design_doc_atomic(
            &base,
            "# 剪辑设计蓝图\n\n## 2. 硬性创作约束\n- 严禁使用闪白转场\n",
        )
        .unwrap();

        let editable = format_viva_context_preamble_with_mode(
            &base,
            "帮我精剪片头",
            crate::session_pool::PermissionMode::AutoApproveWorkspace,
        );
        assert!(editable.contains("Editing Blueprint File:"));
        assert!(editable.contains("<project_design_blueprint path=\"DESIGN.md\">"));
        assert!(editable.contains("严禁使用闪白转场"));
        assert!(editable.contains("write_project_information"));

        let readonly = format_viva_context_preamble_with_mode(
            &base,
            "点评当前节奏",
            crate::session_pool::PermissionMode::ReadOnly,
        );
        assert!(readonly.contains("Read-Only Mode:"));
        assert!(readonly.contains("严禁使用闪白转场"));
        assert!(!readonly.contains("write_project_information"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
