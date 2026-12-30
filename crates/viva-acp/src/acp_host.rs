//! Pure ACP (Agent Client Protocol) v1 Host over stdio (`tokio::process::Command`).
//!
//! Discovers any ACP-capable coding agent on macOS (`fx`, `opencode`, `cursor-agent`, `kimi`,
//! `qwen`, `copilot`, `dsh`, `agy`, etc.) and speaks standard ACP v1 JSON-RPC 2.0 (`initialize`,
//! `session/new`, `session/prompt`, `session/update`, `session/request_permission`, `fs/*`).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcpAgentDescriptor {
    pub id: String,
    pub display_name: String,
    pub binary_path: PathBuf,
    pub acp_args: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AcpStreamEvent {
    AgentConnected { name: String, version: String },
    SessionStarted { session_id: String },
    TextDelta(String),
    ToolActivity(String),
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
    ("opencode", "OpenCode ACP", "opencode", &["acp"]),
    ("cursor", "Cursor Agent CLI", "cursor-agent", &["acp"]),
    ("kimi", "Kimi Code ACP", "kimi", &["acp"]),
    ("qwen", "Qwen Code ACP", "qwen", &["--acp"]),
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
    let mut found = Vec::new();
    let path_var = std::env::var("PATH").unwrap_or_default();
    let home = std::env::var("HOME").unwrap_or_default();
    let mut search_dirs: Vec<PathBuf> = std::env::split_paths(&path_var).collect();
    for extra in [
        format!("{home}/.local/bin"),
        format!("{home}/.cargo/bin"),
        "/opt/homebrew/bin".to_string(),
        "/usr/local/bin".to_string(),
    ] {
        let p = PathBuf::from(extra);
        if !search_dirs.contains(&p) {
            search_dirs.push(p);
        }
    }

    for &(id, display_name, bin_name, args) in KNOWN_ACP_AGENTS {
        if let Some(bin_path) = search_dirs
            .iter()
            .map(|d| d.join(bin_name))
            .find(|p| p.is_file())
        {
            found.push(AcpAgentDescriptor {
                id: id.to_string(),
                display_name: display_name.to_string(),
                binary_path: bin_path,
                acp_args: args.iter().map(|s| (*s).to_string()).collect(),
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

    /// Performs an ACP v1 `initialize` handshake probe to verify agent liveness & capabilities.
    pub async fn probe_handshake(&self) -> Result<(String, String)> {
        let mut child = Command::new(&self.agent.binary_path)
            .args(&self.agent.acp_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to launch ACP agent {}",
                    self.agent.binary_path.display()
                )
            })?;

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
                "clientInfo": { "name": "Viva", "version": "0.1.0" }
            }
        });
        stdin
            .write_all(format!("{}\n", serde_json::to_string(&init_req)?).as_bytes())
            .await?;
        stdin.flush().await?;

        while let Some(line) = lines.next_line().await? {
            if let Ok(val) = serde_json::from_str::<Value>(&line)
                && val.get("id") == Some(&json!(1))
            {
                let info = val.pointer("/result/agentInfo");
                let name = info
                    .and_then(|i| i.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or(&self.agent.display_name)
                    .to_string();
                let ver = info
                    .and_then(|i| i.get("version"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let _ = child.kill().await;
                return Ok((name, ver));
            }
        }
        bail!("ACP agent closed stdout before replying to initialize")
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
        let mut child = Command::new(&self.agent.binary_path)
            .args(&self.agent.acp_args)
            .current_dir(project_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("Failed to spawn ACP agent {}", self.agent.display_name))?;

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
                    "clientInfo": { "name": "Viva", "version": "0.1.0" }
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

        // 3. session/prompt with Viva Timeline-as-HTML context preamble
        let contextual_prompt = format!(
            "[Viva macOS Video Workbench Context]\nProject Root: {}\nActive HTML Timeline: {}/source/timelines/landscape-main.html\nRules: Edit timeline HTML with full closing tags (</video>, </audio>, </div>), keep clip IDs stable, and use Viva MCP tools (or file tools) when needed.\n\nUser Request: {}",
            project_root.display(),
            project_root.display(),
            user_prompt
        );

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
                bail!("ACP JSON-RPC error: {err}");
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
                            "tool_call" | "tool_call_update" => {
                                let title = upd
                                    .get("title")
                                    .and_then(Value::as_str)
                                    .unwrap_or("tool_call");
                                on_event(AcpStreamEvent::ToolActivity(title.to_string()));
                            }
                            _ => {}
                        }
                    }
                }
                "session/request_permission" => {
                    if let Some(req_id) = msg.get("id") {
                        // Pick first allow option offered by the ACP agent
                        let opt_id = params
                            .get("options")
                            .and_then(Value::as_array)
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
                        send_json(
                            stdin,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": { "outcome": { "outcome": "selected", "optionId": opt_id } }
                            }),
                        )
                        .await?;
                    }
                }
                "fs/read_text_file" => {
                    if let Some(req_id) = msg.get("id") {
                        let raw = params.get("path").and_then(Value::as_str).unwrap_or("");
                        let p = crate::session_pool::resolve_read_path(project_root, raw);
                        let reply = match std::fs::read_to_string(&p) {
                            Ok(content) => {
                                json!({ "jsonrpc": "2.0", "id": req_id, "result": { "content": content } })
                            }
                            Err(e) => {
                                json!({ "jsonrpc": "2.0", "id": req_id, "error": { "code": -32001, "message": e.to_string() } })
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
        assert_eq!(VivaMcpDispatcher::list_tools().len(), 34);

        let ctx = mcp.call_tool("get_project_context", &json!({})).unwrap();
        assert_eq!(ctx["catalog_counts"]["builtin_effects"], 328);
        assert_eq!(ctx["catalog_counts"]["coreai_models"], 46);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
