//! Chaos & Fault-Injection Integration Tests for `viva-acp` Persistent Session Pool.
//!
//! Spawns deterministic offline mock ACP v1 subprocesses via `/usr/bin/python3 -u -c ...`
//! (zero network calls, zero external API keys) to verify:
//! 1. Mid-stream subprocess crash fails fast and `AcpSessionPool` auto-evicts & respawns cleanly.
//! 2. Unresponsive zombie agent ignoring `session/cancel` is force-killed & reaped after
//!    `cancel_grace_timeout` with zero orphan PIDs and transparent pool recovery.
//! 3. Malformed stdout noise, invalid UTF-8 bytes, and an 18 MiB oversized line exceeding
//!    `MAX_ACP_RPC_LINE_BYTES` never panic or abort valid subsequent JSON-RPC frames.
//! 4. Corrupt HTML and invalid `FC2xxx` timeline HTML writes via `fs/write_text_file` are
//!    rejected atomically with `-32005`, leaving on-disk `source/flova.html` byte-identical.
//! 5. Concurrent Read/Write (`AutoApproveWorkspace`) + ReadOnly Quick Chat sessions stay
//!    strictly isolated with zero truncated/corrupt reads and 100% ReadOnly write denial.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Barrier;
use viva_acp::session_pool::MAX_ACP_RPC_LINE_BYTES;
use viva_acp::{
    AcpAgentDescriptor, AcpPersistentSession, AcpSessionConfig, AcpSessionPool, AcpStreamEvent,
    PermissionMode,
};
use viva_timeline::{EffectInstance, ProjectWorkspace, TimelineDocument};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "viva-acp-chaos-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create chaos test temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn python3_agent_descriptor(id: &str, inline_script: &str) -> AcpAgentDescriptor {
    let (binary_path, acp_args) = if Path::new("/usr/bin/python3").is_file() {
        (
            PathBuf::from("/usr/bin/python3"),
            vec![
                "-u".to_string(),
                "-c".to_string(),
                inline_script.to_string(),
            ],
        )
    } else {
        (
            PathBuf::from("/usr/bin/env"),
            vec![
                "python3".to_string(),
                "-u".to_string(),
                "-c".to_string(),
                inline_script.to_string(),
            ],
        )
    };
    AcpAgentDescriptor {
        id: id.to_string(),
        display_name: format!("Chaos Mock ACP ({id})"),
        binary_path,
        acp_args,
        env: BTreeMap::new(),
        is_custom: false,
    }
}

fn is_pid_alive(pid: u32) -> bool {
    let kill_bin = if Path::new("/bin/kill").is_file() {
        "/bin/kill"
    } else {
        "kill"
    };
    Command::new(kill_bin)
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn assert_no_stray_atomic_tmp_files(dir: &Path) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".viva-acp-write-"),
                "Found stray atomic write temp file in {}: {name}",
                dir.display()
            );
        }
    }
}

#[tokio::test]
async fn test_mid_stream_crash_returns_err_and_pool_auto_recovers_next_turn() {
    let dir = TempDirGuard::new("mid-stream-crash");
    let root = dir.path().join("workspace");
    std::fs::create_dir_all(&root).expect("create workspace");
    let crash_marker = dir.path().join("crashed_once.flag");

    let script = r#"
import json, os, sys

marker = os.environ["CHAOS_CRASH_ONCE_MARKER"]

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
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-crash-agent", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": f"sess-crash-{os.getpid()}"}
        })
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        if not os.path.exists(marker):
            with open(marker, "w") as f:
                f.write("crashed")
            for idx in (1, 2):
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": f"partial-chunk-{idx};"}
                        }
                    }
                })
            sys.stdout.flush()
            os._exit(137)
        else:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"recovered-pid-{os.getpid()}"}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let mut agent = python3_agent_descriptor("chaos-crash", script);
    agent.env.insert(
        "CHAOS_CRASH_ONCE_MARKER".to_string(),
        crash_marker.to_string_lossy().to_string(),
    );

    let cfg = AcpSessionConfig::new(agent, &root).with_context_preamble(false);
    let mut pool = AcpSessionPool::new();

    // Pre-connect so we can capture the original subprocess PID before Turn 1 crashes it.
    let pid_before = {
        let session = pool
            .get_or_connect(cfg.clone())
            .await
            .expect("connect turn 1 session");
        assert!(session.is_healthy());
        session.child_pid().expect("turn 1 child_pid")
    };

    // Turn 1: emits 2 chunks, then abruptly exits with os._exit(137) without RPC response.
    let mut streamed_chunks = Vec::new();
    let started = Instant::now();
    let turn1_res = pool
        .prompt_turn(cfg.clone(), "Trigger mid-stream crash", |ev| {
            if let AcpStreamEvent::TextDelta(chunk) = ev {
                streamed_chunks.push(chunk);
            }
        })
        .await;
    let elapsed = started.elapsed();

    assert!(
        turn1_res.is_err(),
        "Mid-stream crash must return Err, got: {turn1_res:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "Mid-stream crash must return promptly (< 2s), took {elapsed:?}"
    );
    assert_eq!(
        streamed_chunks,
        vec![
            "partial-chunk-1;".to_string(),
            "partial-chunk-2;".to_string()
        ],
        "Host must have streamed both pre-crash chunks before detecting EOF"
    );
    assert!(
        pool.is_empty(),
        "Unhealthy crashed session must be evicted immediately after failed prompt_turn"
    );

    // Turn 2 on the SAME AcpSessionPool key transparently respawns and succeeds!
    let turn2 = pool
        .prompt_turn(cfg.clone(), "Second turn after crash", |_| {})
        .await
        .expect("Turn 2 must auto-recover on the same AcpSessionPool key");

    let pid_after = pool
        .get(&root, "chaos-crash")
        .and_then(AcpPersistentSession::child_pid)
        .expect("respawned child_pid");

    assert_ne!(
        pid_before, pid_after,
        "Pool must have respawned a new subprocess PID after crash eviction"
    );
    assert_eq!(turn2.stop_reason, "end_turn");
    assert!(!turn2.cancelled);
    assert_eq!(turn2.reply_text, format!("recovered-pid-{pid_after}"));
    assert!(
        pool.get_mut(&root, "chaos-crash")
            .expect("pooled session")
            .is_healthy()
    );

    pool.shutdown_all().await.expect("shutdown pool");
}

#[tokio::test]
async fn test_unresponsive_zombie_on_cancel_is_force_killed_after_grace_timeout() {
    let dir = TempDirGuard::new("zombie-cancel");
    let root = dir.path().join("workspace");
    std::fs::create_dir_all(&root).expect("create workspace");

    let script = r#"
import json, os, sys, time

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
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-zombie-agent", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": f"sess-zombie-{os.getpid()}"}
        })
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        text = msg["params"]["prompt"][0]["text"]
        if "ZOMBIE_SLEEP_60S" in text:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "ignoring-cancel"}
                    }
                }
            })
            # Ignore all cancellation signals and hang for 60 seconds.
            time.sleep(60)
        else:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"healthy-after-zombie-{os.getpid()}"}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let agent = python3_agent_descriptor("chaos-zombie", script);
    let cfg = AcpSessionConfig::new(agent, &root)
        .with_context_preamble(false)
        .with_cancel_grace_timeout(Duration::from_millis(250));

    let mut pool = AcpSessionPool::new();
    let old_pid = {
        let session = pool
            .get_or_connect(cfg.clone())
            .await
            .expect("connect zombie agent");
        let pid = session.child_pid().expect("zombie child_pid");
        assert!(is_pid_alive(pid), "Spawned zombie PID should be live");

        let cancel_handle = session.cancel_handle();
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ = cancel_handle.cancel_active_turn().await;
        });

        let started = Instant::now();
        let res = session
            .prompt_turn("ZOMBIE_SLEEP_60S", |_| {})
            .await
            .expect("Grace-timeout force-kill must return Ok(cancelled)");
        let elapsed = started.elapsed();
        canceller.await.expect("canceller task");

        assert!(
            elapsed < Duration::from_secs(2),
            "Force-kill after 250ms grace timeout must finish in < 2.0s, took {elapsed:?}"
        );
        assert!(res.cancelled, "Result must be marked cancelled=true");
        assert_eq!(res.stop_reason, "cancelled");
        assert!(
            !session.is_healthy(),
            "Force-killed session must report is_healthy() == false"
        );
        assert!(
            !is_pid_alive(pid),
            "Old zombie PID {pid} must be completely dead & reaped (kill -0 must fail)"
        );

        // Calling prompt_turn directly on an already-poisoned session must fail fast.
        let poisoned_err = session.prompt_turn("Should fail fast", |_| {}).await;
        assert!(
            poisoned_err.is_err(),
            "Poisoned session must fail fast on subsequent prompt_turn"
        );
        pid
    };

    // Subsequent turn via AcpSessionPool evicts the poisoned zombie and spawns a fresh healthy PID!
    let recovered = pool
        .prompt_turn(cfg.clone(), "HEALTHY_RECOVERY", |_| {})
        .await
        .expect("Pool must evict poisoned zombie and respawn cleanly");
    let new_pid = pool
        .get(&root, "chaos-zombie")
        .and_then(AcpPersistentSession::child_pid)
        .expect("new healthy child_pid");

    assert_ne!(
        old_pid, new_pid,
        "Respawned healthy session must have a new PID"
    );
    assert!(!recovered.cancelled);
    assert_eq!(recovered.stop_reason, "end_turn");
    assert_eq!(
        recovered.reply_text,
        format!("healthy-after-zombie-{new_pid}")
    );
    assert!(
        pool.get_mut(&root, "chaos-zombie")
            .expect("recovered session")
            .is_healthy()
    );

    pool.shutdown_all().await.expect("shutdown pool");
}

#[tokio::test]
async fn test_malformed_stdout_noise_invalid_utf8_and_oversized_line_do_not_panic() {
    assert_eq!(MAX_ACP_RPC_LINE_BYTES, 16 * 1024 * 1024);

    let dir = TempDirGuard::new("stdout-noise");
    let root = dir.path().join("workspace");
    std::fs::create_dir_all(&root).expect("create workspace");

    let script = r#"
import json, sys

out = sys.stdout.buffer

def send_json(obj):
    out.write((json.dumps(obj) + "\n").encode("utf-8"))
    out.flush()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        out.write(b"[stderr-style-noise] starting up agent...\n")
        out.flush()
        send_json({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-noise-agent", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send_json({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": "sess-noise-01"}
        })
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        text = msg["params"]["prompt"][0]["text"]
        if text == "CHAOS_NOISE_TURN":
            # 1. Raw non-JSON debug lines
            out.write(b"WARN: stray unformatted log line\n")
            out.write(b"{truncated json without closing brace\n")
            # 2. Invalid UTF-8 byte sequence
            out.write(b"\xff\xfe\xfd broken utf8 \xe4\xb8\xad\n")
            # 3. 18 MiB single garbage line exceeding MAX_ACP_RPC_LINE_BYTES (16 MiB)
            chunk = b"X" * (1024 * 1024)
            for _ in range(18):
                out.write(chunk)
            out.write(b"\n")
            # 4. Another invalid UTF-8 line right after oversized drain to verify clean resync
            out.write(b"\x80\x81\xfe post-oversized invalid utf8\n")
            out.flush()
            # 5. Valid session/update chunk and valid JSON-RPC response
            send_json({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "survived-chaos"}
                    }
                }
            })
            send_json({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        else:
            send_json({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "turn-2-clean"}
                    }
                }
            })
            send_json({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let agent = python3_agent_descriptor("chaos-noise", script);
    let cfg = AcpSessionConfig::new(agent, &root).with_context_preamble(false);
    let mut session = AcpPersistentSession::connect(cfg)
        .await
        .expect("connect noise agent");

    let turn1 = session
        .prompt_turn("CHAOS_NOISE_TURN", |_| {})
        .await
        .expect("Bounded reader must survive invalid UTF-8 and 18 MiB oversized line");
    assert_eq!(turn1.reply_text, "survived-chaos");
    assert_eq!(turn1.stop_reason, "end_turn");
    assert!(!turn1.cancelled);
    assert!(session.is_healthy());

    // Verify stream remains completely synchronized on a follow-up turn.
    let turn2 = session
        .prompt_turn("FOLLOWUP_TURN", |_| {})
        .await
        .expect("Follow-up turn after stdout chaos must succeed");
    assert_eq!(turn2.reply_text, "turn-2-clean");

    session.shutdown().await.expect("shutdown noise session");
}

#[tokio::test]
async fn test_corrupt_or_invalid_fc_timeline_html_write_is_rejected_atomically() {
    let dir = TempDirGuard::new("atomic-fc-guard");
    let root = dir.path().join("project");
    let _ws = ProjectWorkspace::init_or_open(&root, "Atomic Guard Baseline")
        .expect("init ProjectWorkspace");

    let flova_path = root.join("source/flova.html");
    let baseline_bytes = std::fs::read(&flova_path).expect("read baseline source/flova.html");
    let landscape_path = root.join("source/timelines/landscape-main.html");
    let landscape_baseline =
        std::fs::read(&landscape_path).expect("read baseline source/timelines/landscape-main.html");

    // Build timeline HTML with an unregistered effect triggering FC2301 (FC2xxx) Error.
    let mut bad_fx_doc = TimelineDocument::default_demo("Invalid Effect Timeline");
    bad_fx_doc.tracks[0].clips[0].effects.push(EffectInstance {
        id: "fx-invalid-99".to_string(),
        effect_type: "builtin.does-not-exist@99".to_string(),
        enabled: true,
        params: BTreeMap::new(),
    });
    let bad_fx_html = bad_fx_doc.to_html();

    let valid_html = TimelineDocument::default_demo("Atomically Updated Timeline").to_html();

    let script = r#"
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
    send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
    while True:
        m = recv()
        if m is None:
            return {}
        if m.get("id") == req_id and "method" not in m:
            return m

next_rpc = 500
while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-html-writer", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-html-01"}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        payload = json.loads(msg["params"]["prompt"][0]["text"])
        results = []
        for item in payload["writes"]:
            next_rpc += 1
            reply = rpc(next_rpc, "fs/write_text_file", {
                "path": item["path"],
                "content": item["content"]
            })
            results.append({
                "label": item["label"],
                "ok": "error" not in reply,
                "error_code": (reply.get("error") or {}).get("code"),
                "error_message": (reply.get("error") or {}).get("message"),
            })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": json.dumps(results)}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let agent = python3_agent_descriptor("chaos-html-guard", script);
    let cfg = AcpSessionConfig::new(agent, &root)
        .with_permission_mode(PermissionMode::AutoApproveWorkspace)
        .with_context_preamble(false);
    let mut session = AcpPersistentSession::connect(cfg)
        .await
        .expect("connect html guard session");

    // Turn 1: Attempt corrupt HTML & unknown FC2xxx effect writes to source/flova.html
    // (plus corrupt HTML write to source/timelines/landscape-main.html).
    let invalid_req = json!({
        "writes": [
            {
                "label": "corrupt_html",
                "path": "source/flova.html",
                "content": "<html><body><track><video src=\"missing.mp4\">"
            },
            {
                "label": "unknown_fc2_effect",
                "path": "source/flova.html",
                "content": bad_fx_html
            },
            {
                "label": "corrupt_sequence_timeline",
                "path": "source/timelines/landscape-main.html",
                "content": "<html><body><video src=\"broken.mp4\"/></body></html>"
            }
        ]
    });
    let turn1 = session
        .prompt_turn(&invalid_req.to_string(), |_| {})
        .await
        .expect("turn 1 invalid writes");
    let t1_results: Vec<Value> =
        serde_json::from_str(&turn1.reply_text).expect("parse turn 1 write results");
    assert_eq!(t1_results.len(), 3);
    for res in &t1_results {
        assert_eq!(
            res["ok"], false,
            "Invalid timeline write '{}' must be refused",
            res["label"]
        );
        assert_eq!(
            res["error_code"], -32005,
            "Invalid timeline write '{}' must return JSON-RPC -32005, got: {res}",
            res["label"]
        );
    }

    assert_eq!(turn1.permission_decisions.len(), 3);
    for dec in &turn1.permission_decisions {
        assert_eq!(dec.request_method, "fs/write_text_file");
        assert!(
            !dec.approved,
            "Invalid write decision must have approved == false: {dec:?}"
        );
    }

    // Both on-disk files MUST remain 100% byte-identical to baseline!
    assert_eq!(
        std::fs::read(&flova_path).expect("read flova.html after rejected writes"),
        baseline_bytes,
        "source/flova.html must remain 100% untouched after rejected writes"
    );
    assert_eq!(
        std::fs::read(&landscape_path).expect("read landscape-main.html after rejected write"),
        landscape_baseline,
        "source/timelines/landscape-main.html must remain 100% untouched after rejected write"
    );

    // Turn 2: Subsequent valid timeline HTML write (and component template HTML write) succeed atomically!
    let valid_req = json!({
        "writes": [
            {
                "label": "valid_timeline",
                "path": "source/flova.html",
                "content": valid_html
            },
            {
                "label": "component_template_not_timeline",
                "path": "source/components/custom-banner/index.html",
                "content": "<!DOCTYPE html><html><body><div class=\"banner\">Hello</div></body></html>"
            }
        ]
    });
    let turn2 = session
        .prompt_turn(&valid_req.to_string(), |_| {})
        .await
        .expect("turn 2 valid writes");
    let t2_results: Vec<Value> =
        serde_json::from_str(&turn2.reply_text).expect("parse turn 2 write results");
    assert_eq!(t2_results.len(), 2);
    assert_eq!(t2_results[0]["ok"], true, "Valid timeline HTML must write");
    assert_eq!(
        t2_results[1]["ok"], true,
        "Component template under source/components/ must not be blocked by timeline guard"
    );
    assert!(turn2.permission_decisions.iter().all(|d| d.approved));

    let updated_html = std::fs::read_to_string(&flova_path).expect("read updated flova.html");
    let parsed_doc =
        TimelineDocument::from_html(&updated_html).expect("updated flova.html must parse cleanly");
    assert_eq!(parsed_doc.title, "Atomically Updated Timeline");
    assert_no_stray_atomic_tmp_files(&root.join("source"));
    assert_no_stray_atomic_tmp_files(&root.join("source/timelines"));

    session.shutdown().await.expect("shutdown html session");
}

#[tokio::test]
async fn test_concurrent_rw_main_session_and_readonly_quick_chat_isolation() {
    let dir = TempDirGuard::new("concurrent-rw-ro");
    let root = dir.path().join("project");
    let _ws = ProjectWorkspace::init_or_open(&root, "Concurrent Isolation")
        .expect("init ProjectWorkspace");

    // Seed `source/flova.html` with a valid TimelineDocument so ReadOnly readers parsing with
    // `TimelineDocument::from_html` see a valid timeline from the very first millisecond.
    let flova_path = root.join("source/flova.html");
    std::fs::write(
        &flova_path,
        TimelineDocument::default_demo("Revision #init").to_html(),
    )
    .expect("seed initial timeline document at source/flova.html");

    let writer_script = r#"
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
    send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
    while True:
        m = recv()
        if m is None:
            return {}
        if m.get("id") == req_id and "method" not in m:
            return m

next_rpc = 1000
while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-rw-writer", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-rw-01"}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        html_content = msg["params"]["prompt"][0]["text"]
        next_rpc += 1
        write_reply = rpc(next_rpc, "fs/write_text_file", {
            "path": "source/flova.html",
            "content": html_content
        })
        summary = json.dumps({
            "ok": "error" not in write_reply,
            "error": write_reply.get("error")
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": summary}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let readonly_script = r#"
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
    send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
    while True:
        m = recv()
        if m is None:
            return {}
        if m.get("id") == req_id and "method" not in m:
            return m

next_rpc = 2000
while True:
    msg = recv()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "chaos-ro-reader", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "sess-ro-01"}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        next_rpc += 1
        read_reply = rpc(next_rpc, "fs/read_text_file", {"path": "source/flova.html"})
        next_rpc += 1
        write_reply = rpc(next_rpc, "fs/write_text_file", {
            "path": "source/flova.html",
            "content": "FORBIDDEN_READONLY_OVERWRITE"
        })
        summary = json.dumps({
            "read_ok": "error" not in read_reply,
            "content": (read_reply.get("result") or {}).get("content", ""),
            "write_error_code": (write_reply.get("error") or {}).get("code"),
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": summary}
                }
            }
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#;

    let rw_cfg = AcpSessionConfig::new(python3_agent_descriptor("chaos-rw", writer_script), &root)
        .with_permission_mode(PermissionMode::AutoApproveWorkspace)
        .with_context_preamble(false);

    let ro_cfg =
        AcpSessionConfig::new(python3_agent_descriptor("chaos-ro", readonly_script), &root)
            .with_permission_mode(PermissionMode::ReadOnly)
            .with_context_preamble(false);

    let mut rw_session = AcpPersistentSession::connect(rw_cfg)
        .await
        .expect("connect RW main session");
    let mut ro_session = AcpPersistentSession::connect(ro_cfg)
        .await
        .expect("connect ReadOnly quick-chat session");

    let start_barrier = Arc::new(Barrier::new(2));
    let rw_barrier = Arc::clone(&start_barrier);
    let ro_barrier = Arc::clone(&start_barrier);

    let writer_task = async move {
        rw_barrier.wait().await;
        let mut completed = 0usize;
        for i in 0..20usize {
            let html = TimelineDocument::default_demo(&format!("Revision #{i}")).to_html();
            let turn = rw_session
                .prompt_turn(&html, |_| {})
                .await
                .unwrap_or_else(|e| panic!("RW writer turn {i} failed: {e}"));
            let parsed: Value =
                serde_json::from_str(&turn.reply_text).expect("parse RW writer JSON reply");
            assert_eq!(
                parsed["ok"], true,
                "RW writer turn {i} write failed: {parsed}"
            );
            assert_eq!(turn.permission_decisions.len(), 1);
            assert!(turn.permission_decisions[0].approved);
            completed += 1;
        }
        rw_session.shutdown().await.expect("shutdown RW session");
        completed
    };

    let reader_task = async move {
        ro_barrier.wait().await;
        let mut completed = 0usize;
        let mut corrupt_reads = 0usize;
        let mut denied_writes = 0usize;
        for i in 0..20usize {
            let turn = ro_session
                .prompt_turn(&format!("RO inspect #{i}"), |_| {})
                .await
                .unwrap_or_else(|e| panic!("RO reader turn {i} failed: {e}"));
            let parsed: Value =
                serde_json::from_str(&turn.reply_text).expect("parse RO reader JSON reply");
            assert_eq!(
                parsed["read_ok"], true,
                "RO turn {i} fs/read_text_file failed"
            );
            let content = parsed["content"].as_str().expect("RO turn content string");
            if content.is_empty() {
                corrupt_reads += 1;
            } else {
                match TimelineDocument::from_html(content) {
                    Ok(doc) if doc.title.starts_with("Revision #") => {}
                    _ => corrupt_reads += 1,
                }
            }
            assert_eq!(
                parsed["write_error_code"], -32004,
                "RO turn {i} write must be denied with -32004"
            );
            assert_eq!(turn.permission_decisions.len(), 1);
            assert!(!turn.permission_decisions[0].approved);
            denied_writes += 1;
            completed += 1;
        }
        ro_session.shutdown().await.expect("shutdown RO session");
        (completed, corrupt_reads, denied_writes)
    };

    let (rw_turns, (ro_turns, corrupt_reads, denied_writes)) =
        tokio::join!(writer_task, reader_task);

    assert_eq!(rw_turns, 20, "All 20 RW main session turns must succeed");
    assert_eq!(
        ro_turns, 20,
        "All 20 ReadOnly quick-chat turns must succeed"
    );
    assert_eq!(
        corrupt_reads, 0,
        "Atomic writes must guarantee zero empty/truncated/corrupt concurrent reads"
    );
    assert_eq!(
        denied_writes, 20,
        "100% (20/20) ReadOnly write attempts must be denied with -32004"
    );

    let final_html =
        std::fs::read_to_string(&flova_path).expect("read final source/flova.html from disk");
    let final_doc =
        TimelineDocument::from_html(&final_html).expect("final source/flova.html must parse");
    assert_eq!(final_doc.title, "Revision #19");
    assert_no_stray_atomic_tmp_files(&root.join("source"));
}
