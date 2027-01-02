//! macOS XNU kernel Seatbelt (`/usr/bin/sandbox-exec`) write-confinement and per-project
//! `.viva/scratch` `TMPDIR` isolation for spawned ACP coding agent subprocesses.
//!
//! Defense-in-depth layer beneath Viva's ACP `fs/*`, `session/request_permission`, and
//! `viva mcp` sandboxes: even CLI agents launched with internal bash/edit tools (such as
//! `fx acp --full-access`, `codex`, `claude-code-acp`, `gemini`, or `opencode`) are
//! physically blocked by the macOS kernel (`EPERM`) from writing outside `<project_root>`
//! (and in [`PermissionMode::ReadOnly`], even `<project_root>` itself is kernel write-locked
//! except `<project_root>/.viva/scratch` for ephemeral `$TMPDIR` files).

use crate::session_pool::PermissionMode;
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};
use tokio::process::Command;

/// Maximum age before top-level files inside `<project_root>/.viva/scratch` are pruned on spawn.
const SCRATCH_PRUNE_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Agent CLI state/cache subdirectories under `$HOME` that remain writable so external ACP
/// adapters can refresh auth tokens, maintain internal session indices, and log telemetry
/// without ever gaining write access to `~/Desktop`, `~/Documents`, `~/Downloads`, `~/Movies`,
/// sibling workspaces, or Viva's own `~/Library/Application Support/Viva/{agents.json,shell_layout.json}`.
const ALLOWED_HOME_WRITE_SUBPATHS: &[&str] = &[
    ".fx",
    ".codex",
    ".claude",
    ".gemini",
    ".opencode",
    ".kimi",
    ".qwen",
    ".goose",
    ".kiro",
    ".augment",
    ".copilot",
    ".dsh",
    ".antigravity",
    ".viva/coreai-assets",
    ".config",
    ".cache",
    ".local/share",
    ".local/state",
    ".npm",
    ".bun/install/cache",
    "Library/Caches",
    "Library/Logs/Viva",
];

const ALLOWED_HOME_WRITE_LITERALS: &[&str] = &[".claude.json"];

fn canonical_or_raw(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn escape_seatbelt_string(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

fn escape_seatbelt_regex(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(raw.len() + 8);
    for ch in raw.chars() {
        match ch {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|' => {
                out.push('\\');
                out.push(ch);
            }
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    out
}

/// Ensures `<project_root>/.viva/scratch` exists, best-effort prunes stale top-level scratch
/// artifacts older than 24 hours, and returns the canonicalized scratch directory path.
pub fn prepare_project_scratch_dir(project_root: &Path) -> Result<PathBuf> {
    let scratch = project_root.join(".viva").join("scratch");
    std::fs::create_dir_all(&scratch).with_context(|| {
        format!(
            "Failed to create project scratch directory {}",
            scratch.display()
        )
    })?;

    let now = SystemTime::now();
    if let Ok(entries) = std::fs::read_dir(&scratch) {
        for entry in entries.flatten() {
            let path = entry.path();
            let stale = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|mtime| now.duration_since(mtime).ok())
                .is_some_and(|age| age > SCRATCH_PRUNE_AGE);
            if stale {
                if path.is_dir() {
                    let _ = std::fs::remove_dir_all(&path);
                } else {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }

    Ok(canonical_or_raw(&scratch))
}

/// Probes once per process whether `/usr/bin/sandbox-exec` is available and permitted by the
/// host environment (e.g. returns `false` on non-macOS or nested sandboxes that block re-apply).
pub fn is_macos_seatbelt_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            let bin = Path::new("/usr/bin/sandbox-exec");
            if !bin.is_file() {
                return false;
            }
            std::process::Command::new(bin)
                .args(["-p", "(version 1)(allow default)", "/usr/bin/true"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Builds a macOS Seatbelt S-expression profile confining filesystem writes strictly to
/// `<project_root>` (in [`PermissionMode::AutoApproveWorkspace`]), `<scratch_dir>` (for
/// `$TMPDIR`), `/dev`, and essential agent CLI state/cache dot-directories under `home_dir`.
pub fn build_macos_seatbelt_profile(
    project_root: &Path,
    scratch_dir: &Path,
    permission_mode: PermissionMode,
    home_dir: Option<&Path>,
) -> String {
    let canon_project = canonical_or_raw(project_root);
    let canon_scratch = canonical_or_raw(scratch_dir);

    let mut rules = String::new();
    rules.push_str("(version 1)\n");
    rules.push_str("(allow default)\n");
    rules.push_str("(deny file-write* (subpath \"/\"))\n");
    rules.push_str("(allow file-write*\n");
    rules.push_str("    (subpath \"/dev\")\n");
    rules.push_str("    (regex #\"^/private/tmp/(fx-mcp-[0-9A-Fa-f]+(/.*)?|\\.fx-command-replay-[0-9A-Fa-f]+\\.tmp)$\")\n");
    rules.push_str(&format!(
        "    (subpath \"{}\")\n",
        escape_seatbelt_string(&canon_scratch)
    ));
    if permission_mode == PermissionMode::AutoApproveWorkspace {
        rules.push_str(&format!(
            "    (subpath \"{}\")\n",
            escape_seatbelt_string(&canon_project)
        ));
    }

    if let Some(home) = home_dir.filter(|h| !h.as_os_str().is_empty()) {
        let canon_home = canonical_or_raw(home);
        let regex_home = escape_seatbelt_regex(&canon_home);
        // Allow macOS Security.framework / osascript atomic updates to login & metadata keychains
        // (and `.fl*` lock files) so CLI agents can persist refreshed OAuth tokens without ever
        // opening arbitrary files inside `~/Library/Keychains` or user folders.
        rules.push_str(&format!(
            "    (regex #\"^{regex_home}/Library/Keychains/((login|metadata)\\.keychain-db(\\..+)?|\\.fl[0-9A-Fa-f]+)$\")\n"
        ));
        for rel in ALLOWED_HOME_WRITE_SUBPATHS {
            let full = canon_home.join(rel);
            rules.push_str(&format!(
                "    (subpath \"{}\")\n",
                escape_seatbelt_string(&full)
            ));
        }
        for rel in ALLOWED_HOME_WRITE_LITERALS {
            let full = canon_home.join(rel);
            rules.push_str(&format!(
                "    (literal \"{}\")\n",
                escape_seatbelt_string(&full)
            ));
        }
    }

    rules.push_str(")\n");
    rules
}

/// Constructs a `tokio::process::Command` for spawning an ACP agent subprocess with:
/// - `current_dir` pinned to `project_root`,
/// - `TMPDIR`/`TMP`/`TEMP` redirected into `<project_root>/.viva/scratch` (auto-pruned),
/// - `PYTHONDONTWRITEBYTECODE=1`,
/// - and on macOS (when `enable_os_sandbox && is_macos_seatbelt_available()`), wrapped in
///   `/usr/bin/sandbox-exec -p <profile>` so kernel-level write confinement applies to the
///   agent and every child process it spawns.
pub fn build_sandboxed_acp_command(
    spawn_bin: &Path,
    acp_args: &[String],
    child_env: &BTreeMap<String, OsString>,
    project_root: &Path,
    permission_mode: PermissionMode,
    enable_os_sandbox: bool,
) -> Command {
    let scratch_dir = prepare_project_scratch_dir(project_root)
        .unwrap_or_else(|_| project_root.join(".viva").join("scratch"));
    let mut env = child_env.clone();
    let scratch_os = scratch_dir.as_os_str().to_os_string();
    env.insert("TMPDIR".to_string(), scratch_os.clone());
    env.insert("TMP".to_string(), scratch_os.clone());
    env.insert("TEMP".to_string(), scratch_os);
    env.insert("PYTHONDONTWRITEBYTECODE".to_string(), OsString::from("1"));

    if enable_os_sandbox && is_macos_seatbelt_available() {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let profile = build_macos_seatbelt_profile(
            project_root,
            &scratch_dir,
            permission_mode,
            home.as_deref(),
        );
        let mut cmd = Command::new("/usr/bin/sandbox-exec");
        cmd.arg("-p")
            .arg(profile)
            .arg(spawn_bin)
            .args(acp_args)
            .envs(&env)
            .current_dir(project_root);
        cmd
    } else {
        let mut cmd = Command::new(spawn_bin);
        cmd.args(acp_args).envs(&env).current_dir(project_root);
        cmd
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::UNIX_EPOCH;

    fn unique_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "viva-os-sandbox-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&p).expect("create temp dir");
        p
    }

    #[test]
    fn seatbelt_profile_gates_project_root_on_permission_mode_and_excludes_user_folders() {
        let root = unique_dir("profile");
        let scratch = prepare_project_scratch_dir(&root).unwrap();
        let home = Path::new("/Users/example");

        let rw_profile = build_macos_seatbelt_profile(
            &root,
            &scratch,
            PermissionMode::AutoApproveWorkspace,
            Some(home),
        );
        let canon_root = canonical_or_raw(&root).to_string_lossy().into_owned();
        let canon_scratch = canonical_or_raw(&scratch).to_string_lossy().into_owned();
        assert!(rw_profile.contains("(deny file-write* (subpath \"/\"))"));
        assert!(rw_profile.contains(&format!("(subpath \"{canon_root}\")")));
        assert!(rw_profile.contains(&format!("(subpath \"{canon_scratch}\")")));
        assert!(rw_profile.contains("Library/Keychains/((login|metadata)\\.keychain-db"));
        assert!(rw_profile.contains("/private/tmp/(fx-mcp-"));
        assert!(!rw_profile.contains("Desktop"));
        assert!(!rw_profile.contains("Documents"));
        assert!(!rw_profile.contains("Application Support/Viva"));

        let ro_profile =
            build_macos_seatbelt_profile(&root, &scratch, PermissionMode::ReadOnly, Some(home));
        assert!(!ro_profile.contains(&format!("(subpath \"{canon_root}\")")));
        assert!(ro_profile.contains(&format!("(subpath \"{canon_scratch}\")")));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn macos_seatbelt_blocks_writes_outside_workspace_and_locks_workspace_in_readonly() {
        if !is_macos_seatbelt_available() {
            return;
        }
        let outer = unique_dir("live");
        let proj = outer.join("project");
        let sibling = outer.join("outside_sibling");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();

        let empty_env = BTreeMap::new();

        // 1. AutoApproveWorkspace: write inside project_root succeeds
        let inside_file = proj.join("allowed.txt");
        let ok_status = build_sandboxed_acp_command(
            Path::new("/usr/bin/touch"),
            &[inside_file.to_string_lossy().into_owned()],
            &empty_env,
            &proj,
            PermissionMode::AutoApproveWorkspace,
            true,
        )
        .status()
        .await
        .expect("run touch inside");
        assert!(ok_status.success(), "write inside workspace must succeed");
        assert!(inside_file.is_file());

        // 2. AutoApproveWorkspace: write to sibling folder outside project_root is kernel-denied
        let escaped_file = sibling.join("escaped.txt");
        let blocked_status = build_sandboxed_acp_command(
            Path::new("/usr/bin/touch"),
            &[escaped_file.to_string_lossy().into_owned()],
            &empty_env,
            &proj,
            PermissionMode::AutoApproveWorkspace,
            true,
        )
        .stderr(std::process::Stdio::null())
        .status()
        .await
        .expect("run touch outside");
        assert!(
            !blocked_status.success(),
            "kernel Seatbelt must block writes outside project_root"
        );
        assert!(!escaped_file.exists());

        // 3. ReadOnly: even writes inside project_root are kernel-denied, while $TMPDIR scratch works
        let ro_target = proj.join("DESIGN.md");
        let ro_blocked = build_sandboxed_acp_command(
            Path::new("/usr/bin/touch"),
            &[ro_target.to_string_lossy().into_owned()],
            &empty_env,
            &proj,
            PermissionMode::ReadOnly,
            true,
        )
        .stderr(std::process::Stdio::null())
        .status()
        .await
        .expect("run touch in readonly");
        assert!(
            !ro_blocked.success(),
            "ReadOnly Seatbelt must block writes to project_root"
        );
        assert!(!ro_target.exists());

        let scratch_probe = proj.join(".viva/scratch/probe.tmp");
        let ro_scratch_ok = build_sandboxed_acp_command(
            Path::new("/usr/bin/touch"),
            &[scratch_probe.to_string_lossy().into_owned()],
            &empty_env,
            &proj,
            PermissionMode::ReadOnly,
            true,
        )
        .status()
        .await
        .expect("run touch in scratch");
        assert!(
            ro_scratch_ok.success(),
            "ReadOnly Seatbelt must allow ephemeral $TMPDIR scratch writes"
        );

        let _ = std::fs::remove_dir_all(&outer);
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn macos_seatbelt_allows_atomic_login_keychain_refresh_but_blocks_arbitrary_files() {
        if !is_macos_seatbelt_available() {
            return;
        }
        let outer = unique_dir("keychain");
        let proj = outer.join("project");
        let fake_home = outer.join("fake_home");
        let keychains_dir = fake_home.join("Library").join("Keychains");
        let desktop_dir = fake_home.join("Desktop");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::create_dir_all(&keychains_dir).unwrap();
        std::fs::create_dir_all(&desktop_dir).unwrap();

        let scratch = prepare_project_scratch_dir(&proj).unwrap();
        let profile = build_macos_seatbelt_profile(
            &proj,
            &scratch,
            PermissionMode::AutoApproveWorkspace,
            Some(&fake_home),
        );
        let canon_kc = canonical_or_raw(&keychains_dir);
        let canon_desktop = canonical_or_raw(&desktop_dir);

        // 1. Atomic staging file + rename onto login.keychain-db + .fl lock file must succeed
        let py_script = format!(
            "import os; \
             tmp = {tmp:?}; dst = {dst:?}; fl = {fl:?}; \
             open(tmp, 'w').write('refreshed'); \
             os.replace(tmp, dst); \
             open(fl, 'w').write('')",
            tmp = canon_kc
                .join("login.keychain-db.sb-f208ba5f-test")
                .to_string_lossy(),
            dst = canon_kc.join("login.keychain-db").to_string_lossy(),
            fl = canon_kc.join(".fl34AC2A0A").to_string_lossy(),
        );
        let kc_ok = Command::new("/usr/bin/sandbox-exec")
            .args(["-p", &profile, "/usr/bin/python3", "-c", &py_script])
            .status()
            .await
            .expect("run sandboxed keychain atomic update");
        assert!(
            kc_ok.success(),
            "Seatbelt must allow atomic login.keychain-db refresh + .fl lockfile"
        );
        assert!(canon_kc.join("login.keychain-db").is_file());
        assert!(canon_kc.join(".fl34AC2A0A").is_file());

        // 2. Arbitrary file inside Library/Keychains must still be kernel-denied
        let evil_kc = canon_kc.join("arbitrary.txt");
        let kc_blocked = Command::new("/usr/bin/sandbox-exec")
            .args(["-p", &profile, "/usr/bin/touch", &evil_kc.to_string_lossy()])
            .stderr(std::process::Stdio::null())
            .status()
            .await
            .expect("run touch arbitrary in Keychains");
        assert!(
            !kc_blocked.success() && !evil_kc.exists(),
            "Seatbelt must block arbitrary non-keychain files in Library/Keychains"
        );

        // 3. Writes to fake_home/Desktop must remain kernel-denied
        let evil_desktop = canon_desktop.join("escaped.txt");
        let desktop_blocked = Command::new("/usr/bin/sandbox-exec")
            .args([
                "-p",
                &profile,
                "/usr/bin/touch",
                &evil_desktop.to_string_lossy(),
            ])
            .stderr(std::process::Stdio::null())
            .status()
            .await
            .expect("run touch on Desktop");
        assert!(
            !desktop_blocked.success() && !evil_desktop.exists(),
            "Seatbelt must continue blocking writes to Desktop"
        );

        let _ = std::fs::remove_dir_all(&outer);
    }
}
