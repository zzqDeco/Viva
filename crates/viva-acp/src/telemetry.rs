//! Structured runtime telemetry, size-rotating file logging (`~/Library/Logs/Viva/`),
//! ACP subprocess wire/`stderr` capture, recent-error ring buffer, and global panic crash hook.
//!
//! Design invariants:
//! - Strictly pure Rust with zero GPUI/WebKit dependency so both `viva-app` and `viva-cli` share
//!   one unified logging implementation without violating the 8-crate unidirectional DAG.
//! - NEVER writes a single byte to `stdout` in any mode (`GuiApp`, `Cli`, `McpServer`) so CLI
//!   `--json` outputs and `viva mcp` JSON-RPC 2.0 stdio framing stay 100% uncorrupted.
//! - Captures both `tracing::*` events across all Viva crates AND `log::*` events (including
//!   GPUI's internal `.detach_and_log_err(cx)` logs) into one rolling file sink.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::VecDeque;
use std::fmt::{self, Write as _};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Maximum single log file size before rotation (`10 MiB`).
pub const DEFAULT_MAX_LOG_BYTES: u64 = 10 * 1024 * 1024;
/// Maximum number of rotated backups retained per log channel (`.1` .. `.5`).
pub const DEFAULT_MAX_LOG_BACKUPS: usize = 5;
/// Retention window for rotated `.log.*` and stale crash log files (`7 days`).
pub const DEFAULT_LOG_RETENTION_SECS: u64 = 7 * 86_400;
/// Capacity of the in-memory recent warnings/errors ring buffer surfaced in the UI diagnostics popover.
const DIAGNOSTIC_RING_CAPACITY: usize = 64;

/// Runtime process mode determining log filename and `stderr` mirror policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VivaLogMode {
    /// macOS GUI workbench (`viva-app` / `Viva.app`): writes `viva.log`, mirrors `WARN+` to `stderr`.
    GuiApp,
    /// Command-line subcommands (`viva doctor/export/...`): writes `viva-cli.log`, mirrors `WARN+` to `stderr`.
    Cli,
    /// Embedded MCP JSON-RPC stdio server (`viva mcp`): writes `viva-mcp.log`, never mirrors to `stderr`
    /// unless `VIVA_LOG` is explicitly set (and strictly never writes to `stdout`).
    McpServer,
}

/// Snapshot of a recent `WARN` or `ERROR` event kept in memory for the UI diagnostics popover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticEvent {
    pub timestamp_sec: u64,
    pub level: String,
    pub target: String,
    pub message: String,
}

/// Size-rotating append-only log file writer protected by an internal mutex.
pub struct RollingLogWriter {
    path: PathBuf,
    max_bytes: u64,
    max_backups: usize,
    guard: Mutex<()>,
}

impl RollingLogWriter {
    pub fn new(path: PathBuf, max_bytes: u64, max_backups: usize) -> Self {
        Self {
            path,
            max_bytes: max_bytes.max(1024),
            max_backups: max_backups.max(1),
            guard: Mutex::new(()),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends `line` (ensuring a trailing newline) and rotates when the file reaches `max_bytes`.
    pub fn append_line(&self, line: &str) -> std::io::Result<()> {
        let _lock = self.guard.lock();
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        if let Ok(meta) = fs::metadata(&self.path)
            && meta.len() >= self.max_bytes
        {
            self.rotate_locked();
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        if !line.ends_with('\n') {
            file.write_all(b"\n")?;
        }
        Ok(())
    }

    fn rotate_locked(&self) {
        let base = self.path.as_os_str().to_string_lossy().into_owned();
        let oldest = PathBuf::from(format!("{base}.{}", self.max_backups));
        let _ = fs::remove_file(&oldest);

        for idx in (1..self.max_backups).rev() {
            let src = PathBuf::from(format!("{base}.{idx}"));
            let dst = PathBuf::from(format!("{base}.{}", idx + 1));
            if src.exists() {
                let _ = fs::rename(&src, &dst);
            }
        }

        let first_backup = PathBuf::from(format!("{base}.1"));
        if self.path.exists() {
            let _ = fs::rename(&self.path, &first_backup);
        }
    }
}

struct TelemetryRuntime {
    primary: RollingLogWriter,
    acp_wire: RollingLogWriter,
    file_max_level: Level,
    stderr_max_level: Option<Level>,
    recent: Mutex<VecDeque<DiagnosticEvent>>,
    next_span_id: AtomicU64,
}

impl TelemetryRuntime {
    fn new(mode: VivaLogMode, dir: &Path) -> Self {
        let env_spec = std::env::var("VIVA_LOG")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("RUST_LOG")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
        let parsed_env = env_spec.as_deref().and_then(parse_level_filter);

        let file_max_level = parsed_env.unwrap_or(Level::INFO);
        let stderr_max_level = match mode {
            VivaLogMode::McpServer => {
                if std::env::var_os("VIVA_LOG").is_some() {
                    parsed_env
                } else {
                    None
                }
            }
            VivaLogMode::GuiApp | VivaLogMode::Cli => Some(parsed_env.unwrap_or(Level::WARN)),
        };

        let primary_name = match mode {
            VivaLogMode::GuiApp => "viva.log",
            VivaLogMode::Cli => "viva-cli.log",
            VivaLogMode::McpServer => "viva-mcp.log",
        };

        Self {
            primary: RollingLogWriter::new(
                dir.join(primary_name),
                DEFAULT_MAX_LOG_BYTES,
                DEFAULT_MAX_LOG_BACKUPS,
            ),
            acp_wire: RollingLogWriter::new(
                dir.join("acp-wire.jsonl"),
                DEFAULT_MAX_LOG_BYTES,
                DEFAULT_MAX_LOG_BACKUPS,
            ),
            file_max_level,
            stderr_max_level,
            recent: Mutex::new(VecDeque::with_capacity(DIAGNOSTIC_RING_CAPACITY)),
            next_span_id: AtomicU64::new(1),
        }
    }

    fn record_event(&self, level: Level, target: &str, message: &str, fields: &str) {
        if level > self.file_max_level && !self.stderr_max_level.is_some_and(|m| level <= m) {
            return;
        }

        let (ts_sec, ts_ms) = now_unix_sec_and_millis();
        let ts_str = format_utc_timestamp(ts_sec, ts_ms);
        let level_tag = match level {
            Level::ERROR => "ERROR",
            Level::WARN => "WARN ",
            Level::INFO => "INFO ",
            Level::DEBUG => "DEBUG",
            Level::TRACE => "TRACE",
        };

        let formatted = if fields.is_empty() {
            format!("{ts_str} {level_tag} [{target}] {message}")
        } else if message.is_empty() {
            format!("{ts_str} {level_tag} [{target}] {fields}")
        } else {
            format!("{ts_str} {level_tag} [{target}] {message} | {fields}")
        };

        if level <= self.file_max_level {
            let _ = self.primary.append_line(&formatted);
        }

        if let Some(stderr_max) = self.stderr_max_level
            && level <= stderr_max
        {
            let mut err = std::io::stderr().lock();
            let _ = writeln!(err, "{formatted}");
        }

        if matches!(level, Level::ERROR | Level::WARN) {
            let summary = if fields.is_empty() {
                message.to_string()
            } else if message.is_empty() {
                fields.to_string()
            } else {
                format!("{message} ({fields})")
            };
            self.push_ring(DiagnosticEvent {
                timestamp_sec: ts_sec,
                level: level_tag.trim().to_string(),
                target: target.to_string(),
                message: truncate_for_ring(&summary, 280),
            });
        }
    }

    fn push_ring(&self, event: DiagnosticEvent) {
        let mut ring = self.recent.lock();
        if ring.len() >= DIAGNOSTIC_RING_CAPACITY {
            ring.pop_front();
        }
        ring.push_back(event);
    }

    fn recent_events(&self, limit: usize) -> Vec<DiagnosticEvent> {
        let ring = self.recent.lock();
        ring.iter().rev().take(limit).cloned().collect()
    }
}

static TELEMETRY_RUNTIME: OnceLock<Arc<TelemetryRuntime>> = OnceLock::new();
static PANIC_HOOK_INSTALLED: OnceLock<()> = OnceLock::new();

/// Resolves the macOS standard log directory (`~/Library/Logs/Viva`), honoring `VIVA_LOG_DIR`
/// when set (useful for CI and isolated tests).
pub fn viva_logs_dir() -> PathBuf {
    if let Some(override_dir) = std::env::var_os("VIVA_LOG_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(override_dir);
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join("Library")
            .join("Logs")
            .join("Viva");
    }
    std::env::temp_dir().join("viva-logs")
}

/// Returns the primary log file path for `mode` inside [`viva_logs_dir`].
pub fn primary_log_file_path(mode: VivaLogMode) -> PathBuf {
    let dir = viva_logs_dir();
    match mode {
        VivaLogMode::GuiApp => dir.join("viva.log"),
        VivaLogMode::Cli => dir.join("viva-cli.log"),
        VivaLogMode::McpServer => dir.join("viva-mcp.log"),
    }
}

/// Returns the path of the dedicated ACP subprocess wire & `stderr` JSONL log.
pub fn acp_wire_log_path() -> PathBuf {
    viva_logs_dir().join("acp-wire.jsonl")
}

/// Returns the path of the crash panic log written by [`install_panic_crash_hook`].
pub fn crash_log_path() -> PathBuf {
    viva_logs_dir().join("crash.log")
}

/// Initializes Viva's global `tracing::Subscriber` and `log::Log` bridge idempotently.
///
/// Safe to call multiple times across tests or startup paths; subsequent calls return the
/// configured log directory without panicking.
pub fn init_viva_telemetry(mode: VivaLogMode) -> PathBuf {
    let dir = viva_logs_dir();
    let _ = fs::create_dir_all(&dir);
    let _ = prune_old_log_files(&dir, Duration::from_secs(DEFAULT_LOG_RETENTION_SECS));

    let mut newly_installed = false;
    let runtime = TELEMETRY_RUNTIME.get_or_init(|| {
        newly_installed = true;
        Arc::new(TelemetryRuntime::new(mode, &dir))
    });

    if newly_installed {
        let subscriber = VivaTracingSubscriber {
            runtime: Arc::clone(runtime),
        };
        let _ = tracing::subscriber::set_global_default(subscriber);

        let log_bridge = VivaLogBridge {
            runtime: Arc::clone(runtime),
        };
        let max_log_level = tracing_to_log_level_filter(runtime.file_max_level);
        if log::set_boxed_logger(Box::new(log_bridge)).is_ok() {
            log::set_max_level(max_log_level);
        }

        tracing::info!(
            version = env!("CARGO_PKG_VERSION"),
            mode = ?mode,
            log_dir = %dir.display(),
            "Viva telemetry initialized"
        );
    }

    dir
}

/// Installs a global panic hook that appends timestamp, panic payload, source location, and a
/// full captured backtrace to `~/Library/Logs/Viva/crash.log` before forwarding to the previous hook.
pub fn install_panic_crash_hook(component: &'static str) {
    PANIC_HOOK_INSTALLED.get_or_init(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let (ts_sec, ts_ms) = now_unix_sec_and_millis();
            let ts = format_utc_timestamp(ts_sec, ts_ms);
            let thread_name = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            let location = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
                .unwrap_or_else(|| "<unknown>".to_string());
            let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.clone()
            } else {
                "<non-string panic payload>".to_string()
            };
            let backtrace = std::backtrace::Backtrace::force_capture();

            let report = format!(
                "=== Viva Panic Crash Report ===\n\
                 timestamp: {ts}\n\
                 component: {component}\n\
                 version:   {}\n\
                 thread:    {thread_name}\n\
                 location:  {location}\n\
                 message:   {payload}\n\
                 backtrace:\n{backtrace}\n\n",
                env!("CARGO_PKG_VERSION")
            );

            let crash_path = crash_log_path();
            if let Some(parent) = crash_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut file) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&crash_path)
            {
                let _ = file.write_all(report.as_bytes());
            }

            if let Some(rt) = TELEMETRY_RUNTIME.get() {
                rt.record_event(
                    Level::ERROR,
                    "viva::panic",
                    &format!("PANIC in {component} ({thread_name}) at {location}: {payload}"),
                    &format!("crash_log={}", crash_path.display()),
                );
            }

            previous(info);
        }));
    });
}

/// Returns up to `limit` most recent `WARN`/`ERROR` runtime events (newest first).
pub fn recent_diagnostic_events(limit: usize) -> Vec<DiagnosticEvent> {
    if limit == 0 {
        return Vec::new();
    }
    TELEMETRY_RUNTIME
        .get()
        .map(|rt| rt.recent_events(limit))
        .unwrap_or_default()
}

/// Records a structured ACP subprocess / wire diagnostic entry into `acp-wire.jsonl`.
pub fn record_acp_wire_event(agent_id: &str, category: &str, detail: &str) {
    let (ts_sec, ts_ms) = now_unix_sec_and_millis();
    let line = json!({
        "ts": format_utc_timestamp(ts_sec, ts_ms),
        "ts_sec": ts_sec,
        "agent": agent_id,
        "category": category,
        "detail": detail,
    })
    .to_string();

    if let Some(rt) = TELEMETRY_RUNTIME.get() {
        let _ = rt.acp_wire.append_line(&line);
    } else if std::env::var_os("VIVA_LOG_DIR").is_some() {
        let writer = RollingLogWriter::new(
            acp_wire_log_path(),
            DEFAULT_MAX_LOG_BYTES,
            DEFAULT_MAX_LOG_BACKUPS,
        );
        let _ = writer.append_line(&line);
    }
}

/// Spawns a background Tokio task draining an ACP child process's `stderr` pipe into
/// `acp-wire.jsonl` and forwarding error/panic/failure lines to `tracing::warn!`.
pub fn spawn_acp_stderr_drain(agent_id: String, stderr: tokio::process::ChildStderr) {
    tokio::spawn(async move {
        use tokio::io::{AsyncBufReadExt, BufReader};
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            record_acp_wire_event(&agent_id, "stderr", trimmed);
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("error")
                || lower.contains("fatal")
                || lower.contains("panic")
                || lower.contains("denied")
                || lower.contains("failed")
            {
                tracing::warn!(agent = %agent_id, stderr = %trimmed, "ACP agent stderr");
            } else {
                tracing::debug!(agent = %agent_id, stderr = %trimmed, "ACP agent stderr");
            }
        }
    });
}

/// Records a diagnostic event directly into the in-memory ring buffer and primary log if initialized.
pub fn record_diagnostic_event(level: &str, target: &str, message: impl Into<String>) {
    let msg = message.into();
    let parsed = match level.trim().to_ascii_lowercase().as_str() {
        "error" => Level::ERROR,
        "warn" | "warning" => Level::WARN,
        "debug" => Level::DEBUG,
        "trace" => Level::TRACE,
        _ => Level::INFO,
    };
    if let Some(rt) = TELEMETRY_RUNTIME.get() {
        rt.record_event(parsed, target, &msg, "");
    }
}

/// Removes rotated backup log files (`.log.1`, `.jsonl.1`, etc.) and stale crash logs older than
/// `max_age` inside `dir`, keeping active primary logs untouched.
pub fn prune_old_log_files(dir: &Path, max_age: Duration) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_rotated = name.contains(".log.") || name.contains(".jsonl.");
        let is_archived_crash = name.starts_with("crash-") && name.ends_with(".log");
        if !is_rotated && !is_archived_crash {
            continue;
        }
        if let Ok(meta) = entry.metadata()
            && let Ok(modified) = meta.modified()
            && let Ok(age) = now.duration_since(modified)
            && age > max_age
            && fs::remove_file(&path).is_ok()
        {
            removed += 1;
        }
    }
    removed
}

/// Formats a UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`) with zero external date crates.
pub fn format_utc_timestamp(epoch_secs: u64, subsec_millis: u32) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{:03}Z",
        subsec_millis % 1000
    )
}

/// Howard Hinnant's civil-from-days algorithm converting days since 1970-01-01 to `(Y, M, D)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn now_unix_sec_and_millis() -> (u64, u32) {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs(), d.subsec_millis()),
        Err(_) => (0, 0),
    }
}

fn parse_level_filter(spec: &str) -> Option<Level> {
    let mut most_verbose: Option<Level> = None;
    for part in spec.split(',') {
        let token = part
            .rsplit_once('=')
            .map(|(_, rhs)| rhs)
            .unwrap_or(part)
            .trim()
            .to_ascii_lowercase();
        let lvl = match token.as_str() {
            "trace" => Some(Level::TRACE),
            "debug" => Some(Level::DEBUG),
            "info" => Some(Level::INFO),
            "warn" | "warning" => Some(Level::WARN),
            "error" => Some(Level::ERROR),
            _ => None,
        };
        if let Some(l) = lvl {
            most_verbose = Some(match most_verbose {
                Some(prev) if prev > l => prev,
                _ => l,
            });
        }
    }
    most_verbose
}

fn tracing_to_log_level_filter(level: Level) -> log::LevelFilter {
    match level {
        Level::ERROR => log::LevelFilter::Error,
        Level::WARN => log::LevelFilter::Warn,
        Level::INFO => log::LevelFilter::Info,
        Level::DEBUG => log::LevelFilter::Debug,
        Level::TRACE => log::LevelFilter::Trace,
    }
}

fn truncate_for_ring(s: &str, max_chars: usize) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let prefix: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        format!("{prefix}…")
    }
}

#[derive(Default)]
struct FieldVisitor {
    message: String,
    fields: String,
}

impl FieldVisitor {
    fn push_kv(&mut self, name: &str, value: &str) {
        if name == "message" {
            if !self.message.is_empty() {
                self.message.push(' ');
            }
            self.message.push_str(value);
            return;
        }
        if !self.fields.is_empty() {
            self.fields.push(' ');
        }
        let _ = write!(&mut self.fields, "{name}={value}");
    }
}

impl Visit for FieldVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let formatted = format!("{value:?}");
        self.push_kv(field.name(), &formatted);
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.push_kv(field.name(), value);
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push_kv(field.name(), &value.to_string());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push_kv(field.name(), &value.to_string());
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.push_kv(field.name(), &format!("{value:.3}"));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push_kv(field.name(), if value { "true" } else { "false" });
    }
}

struct VivaTracingSubscriber {
    runtime: Arc<TelemetryRuntime>,
}

impl Subscriber for VivaTracingSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        let level = *metadata.level();
        level <= self.runtime.file_max_level
            || self.runtime.stderr_max_level.is_some_and(|m| level <= m)
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        let raw = self
            .runtime
            .next_span_id
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        Id::from_u64(raw)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let meta = event.metadata();
        if !self.enabled(meta) {
            return;
        }
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        self.runtime.record_event(
            *meta.level(),
            meta.target(),
            &visitor.message,
            &visitor.fields,
        );
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

struct VivaLogBridge {
    runtime: Arc<TelemetryRuntime>,
}

impl log::Log for VivaLogBridge {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        let level = log_to_tracing_level(metadata.level());
        level <= self.runtime.file_max_level
            || self.runtime.stderr_max_level.is_some_and(|m| level <= m)
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let level = log_to_tracing_level(record.level());
        let msg = format!("{}", record.args());
        self.runtime.record_event(level, record.target(), &msg, "");
    }

    fn flush(&self) {}
}

fn log_to_tracing_level(level: log::Level) -> Level {
    match level {
        log::Level::Error => Level::ERROR,
        log::Level::Warn => Level::WARN,
        log::Level::Info => Level::INFO,
        log::Level::Debug => Level::DEBUG,
        log::Level::Trace => Level::TRACE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_log_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("viva-telemetry-{tag}-{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rolling_log_writer_rotates_cleanly_at_size_threshold() {
        let dir = unique_log_dir("rotate");
        let path = dir.join("viva.log");
        let writer = RollingLogWriter::new(path.clone(), 1024, 3);

        let line = "x".repeat(400);
        for _ in 0..8 {
            writer.append_line(&line).unwrap();
        }

        assert!(path.is_file(), "active log file must exist");
        assert!(
            dir.join("viva.log.1").is_file(),
            "rotated .1 backup must exist"
        );
        assert!(
            dir.join("viva.log.2").is_file(),
            "rotated .2 backup must exist"
        );
        assert!(
            !dir.join("viva.log.4").exists(),
            "backups beyond max_backups must not accumulate"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_old_log_files_removes_only_stale_rotated_files() {
        let dir = unique_log_dir("prune");
        let active = dir.join("viva.log");
        let rotated = dir.join("viva.log.1");
        let crash_old = dir.join("crash-2025.log");
        fs::write(&active, "active\n").unwrap();
        fs::write(&rotated, "rotated\n").unwrap();
        fs::write(&crash_old, "crash\n").unwrap();

        // Wait 15ms so max_age=1ms treats files as stale while active primary log is preserved.
        std::thread::sleep(Duration::from_millis(15));
        let removed = prune_old_log_files(&dir, Duration::from_millis(1));
        assert_eq!(removed, 2);
        assert!(active.is_file(), "active primary log must never be pruned");
        assert!(!rotated.exists(), "stale rotated log must be pruned");
        assert!(
            !crash_old.exists(),
            "stale archived crash log must be pruned"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_ring_buffer_bounds_capacity_and_returns_newest_first() {
        let dir = unique_log_dir("ring");
        let rt = TelemetryRuntime::new(VivaLogMode::McpServer, &dir);

        for i in 0..80 {
            rt.record_event(Level::WARN, "viva::test", &format!("warn #{i}"), "k=1");
        }
        // INFO events must not enter the WARN/ERROR diagnostic ring
        rt.record_event(Level::INFO, "viva::test", "info noise", "");

        let top3 = rt.recent_events(3);
        assert_eq!(top3.len(), 3);
        assert!(top3[0].message.contains("warn #79"));
        assert!(top3[1].message.contains("warn #78"));
        assert!(top3[2].message.contains("warn #77"));
        assert_eq!(rt.recent_events(200).len(), DIAGNOSTIC_RING_CAPACITY);

        let log_contents = fs::read_to_string(dir.join("viva-mcp.log")).unwrap();
        assert!(log_contents.contains("warn #79"));
        assert!(log_contents.contains("info noise"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn utc_timestamp_and_level_filter_parsing_are_accurate() {
        assert_eq!(format_utc_timestamp(0, 42), "1970-01-01T00:00:00.042Z");
        assert_eq!(
            format_utc_timestamp(1_735_689_600, 999),
            "2025-01-01T00:00:00.999Z"
        );
        assert_eq!(parse_level_filter("debug"), Some(Level::DEBUG));
        assert_eq!(
            parse_level_filter("viva_acp=trace,viva_render=info"),
            Some(Level::TRACE)
        );
        assert_eq!(parse_level_filter("WARN"), Some(Level::WARN));
        assert_eq!(parse_level_filter("invalid"), None);
    }
}
