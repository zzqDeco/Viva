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
                "clientInfo": { "name": "Viva", "version": env!("CARGO_PKG_VERSION") }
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

/// Builds the ACP prompt context preamble pointing at the workspace's live active sequence HTML.
pub(crate) fn format_viva_context_preamble(project_root: &Path, user_prompt: &str) -> String {
    let rel_active = resolve_active_timeline_relative_path(project_root);
    let abs_active = project_root.join(&rel_active);
    format!(
        "[Viva macOS Video Workbench Context]\nProject Root: {}\nActive HTML Timeline: {} ({})\nRules: Edit timeline HTML with full closing tags (</video>, </audio>, </div>), keep clip IDs stable, and use Viva MCP tools (or file tools) when needed.\n\nUser Request: {}",
        project_root.display(),
        abs_active.display(),
        rel_active,
        user_prompt
    )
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
}
