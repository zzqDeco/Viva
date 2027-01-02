//! Persistent ACP agent registry (`agents.json`), macOS Finder `.app` PATH enrichment,
//! and child-process environment construction for `viva-acp`.

use crate::acp_host::AcpAgentDescriptor;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

/// Schema version for Viva's persistent `agents.json` registry file.
pub const AGENTS_REGISTRY_VERSION: u32 = 1;

fn default_agents_registry_version() -> u32 {
    AGENTS_REGISTRY_VERSION
}

/// Persistent user-configured ACP agents registry stored in `agents.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpAgentRegistryFile {
    #[serde(default = "default_agents_registry_version")]
    pub version: u32,
    #[serde(default)]
    pub default_agent_id: Option<String>,
    #[serde(default)]
    pub agents: Vec<AcpAgentDescriptor>,
}

impl Default for AcpAgentRegistryFile {
    fn default() -> Self {
        Self {
            version: AGENTS_REGISTRY_VERSION,
            default_agent_id: None,
            agents: Vec::new(),
        }
    }
}

/// Resolves Viva's default `agents.json` configuration path.
///
/// Precedence:
/// 1. `VIVA_AGENTS_CONFIG_PATH` environment variable override (when non-empty).
/// 2. macOS: `~/Library/Application Support/Viva/agents.json`.
/// 3. Other platforms: `$XDG_CONFIG_HOME/viva/agents.json` or `~/.config/viva/agents.json`.
pub fn default_agents_config_path() -> Option<PathBuf> {
    if let Some(override_path) = std::env::var_os("VIVA_AGENTS_CONFIG_PATH")
        && !override_path.is_empty()
    {
        return Some(PathBuf::from(override_path));
    }

    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").filter(|h| !h.is_empty())?;
        Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Viva")
                .join("agents.json"),
        )
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("viva").join("agents.json"));
        }
        let home = std::env::var_os("HOME").filter(|h| !h.is_empty())?;
        Some(
            PathBuf::from(home)
                .join(".config")
                .join("viva")
                .join("agents.json"),
        )
    }
}

/// Loads `agents.json` from `path`, creating parent directories and writing a valid default
/// JSON file atomically if it does not yet exist.
pub fn load_or_create_agents_registry_at(path: &Path) -> Result<AcpAgentRegistryFile> {
    if !path.exists() {
        let default_reg = AcpAgentRegistryFile::default();
        save_agents_registry_at(path, &default_reg)?;
        return Ok(default_reg);
    }

    let raw = std::fs::read_to_string(path).with_context(|| {
        format!(
            "Failed to read Viva ACP agents registry at {}",
            path.display()
        )
    })?;
    let reg: AcpAgentRegistryFile = serde_json::from_str(&raw).with_context(|| {
        format!(
            "Failed to parse Viva ACP agents registry JSON at {}",
            path.display()
        )
    })?;
    Ok(reg)
}

/// Loads or creates Viva's default `agents.json` registry file.
pub fn load_or_create_agents_registry() -> Result<AcpAgentRegistryFile> {
    let path = default_agents_config_path()
        .context("Unable to determine Viva agents.json config path (HOME is unset)")?;
    load_or_create_agents_registry_at(&path)
}

/// Atomically writes `reg` as pretty-formatted JSON to `path` via a sibling `.tmp` file + rename.
pub fn save_agents_registry_at(path: &Path, reg: &AcpAgentRegistryFile) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "Failed to create parent directory for Viva ACP agents registry {}",
                parent.display()
            )
        })?;
    }

    let mut json = serde_json::to_string_pretty(reg)
        .context("Failed to serialize Viva ACP agents registry")?;
    json.push('\n');

    let tmp_path = {
        let mut os = path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    std::fs::write(&tmp_path, json.as_bytes()).with_context(|| {
        format!(
            "Failed to write temporary Viva ACP agents registry at {}",
            tmp_path.display()
        )
    })?;
    std::fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "Failed to atomically move {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Atomically saves `reg` to Viva's default `agents.json` path.
pub fn save_agents_registry(reg: &AcpAgentRegistryFile) -> Result<()> {
    let path = default_agents_config_path()
        .context("Unable to determine Viva agents.json config path (HOME is unset)")?;
    save_agents_registry_at(&path, reg)
}

/// Builds deduplicated search directories suited for macOS `.app` Finder launches where the
/// inherited `PATH` may omit Homebrew, Cargo, Bun, npm/pnpm, `~/.local/bin`, and NVM node bins.
pub fn enriched_macos_search_paths(
    existing_path: Option<&OsStr>,
    home_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    let mut push_unique = |p: PathBuf| {
        if !p.as_os_str().is_empty() && seen.insert(p.clone()) {
            dirs.push(p);
        }
    };

    if let Some(existing) = existing_path {
        for p in std::env::split_paths(existing) {
            push_unique(p);
        }
    }

    for sys_dir in [
        "/opt/homebrew/bin",
        "/opt/homebrew/sbin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    ] {
        push_unique(PathBuf::from(sys_dir));
    }

    if let Some(home) = home_dir
        && !home.as_os_str().is_empty()
    {
        for rel in [
            ".local/bin",
            ".cargo/bin",
            ".bun/bin",
            ".npm-global/bin",
            "Library/pnpm",
        ] {
            push_unique(home.join(rel));
        }

        let nvm_root = home.join(".nvm").join("versions").join("node");
        if let Ok(entries) = std::fs::read_dir(&nvm_root) {
            let mut nvm_bins: Vec<NvmNodeBin> = Vec::new();
            for entry in entries.flatten() {
                let version_name = entry.file_name().to_string_lossy().into_owned();
                let bin_dir = entry.path().join("bin");
                if bin_dir.is_dir() {
                    let parsed = parse_nvm_version_key(&version_name);
                    nvm_bins.push(NvmNodeBin {
                        semver: parsed,
                        name: version_name,
                        bin_dir,
                    });
                }
            }
            nvm_bins.sort_by(|a, b| b.semver.cmp(&a.semver).then_with(|| b.name.cmp(&a.name)));
            for entry in nvm_bins {
                push_unique(entry.bin_dir);
            }
        }
    }

    dirs
}

struct NvmNodeBin {
    semver: Option<(u64, u64, u64)>,
    name: String,
    bin_dir: PathBuf,
}

fn parse_nvm_version_key(name: &str) -> Option<(u64, u64, u64)> {
    let trimmed = name
        .strip_prefix('v')
        .or_else(|| name.strip_prefix('V'))
        .unwrap_or(name);
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let patch_raw = parts.next().unwrap_or("0");
    let patch_digits: String = patch_raw
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let patch = patch_digits.parse::<u64>().unwrap_or(0);
    Some((major, minor, patch))
}

/// Checks whether `path` resolves (following symlinks) to an executable regular file.
pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// If `cmd` is a single bare component (no path separators) and matches an executable file in
/// `search_paths`, returns the full resolved path; otherwise returns `cmd.to_path_buf()`.
pub fn resolve_command_in_search_paths(cmd: &Path, search_paths: &[PathBuf]) -> PathBuf {
    let mut comps = cmd.components();
    let is_single_component = matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(_)), None)
    );
    if !is_single_component {
        return cmd.to_path_buf();
    }

    for dir in search_paths {
        let candidate = dir.join(cmd);
        if is_executable_file(&candidate) {
            return candidate;
        }
    }
    cmd.to_path_buf()
}

/// Constructs child-process environment overrides for spawning an ACP agent: builds an enriched
/// `PATH` joined with [`std::env::join_paths`], then overlays `agent.env` entries (honoring any
/// custom `PATH` configured on the agent).
pub fn build_child_env(agent: &AcpAgentDescriptor) -> BTreeMap<String, OsString> {
    build_child_env_with_host_env(
        agent,
        std::env::var_os("PATH").as_deref(),
        std::env::var_os("HOME").map(PathBuf::from).as_deref(),
    )
}

pub(crate) fn build_child_env_with_host_env(
    agent: &AcpAgentDescriptor,
    existing_path: Option<&OsStr>,
    home_dir: Option<&Path>,
) -> BTreeMap<String, OsString> {
    let mut env_map = BTreeMap::new();
    let search_paths = enriched_macos_search_paths(existing_path, home_dir);
    if let Ok(joined) = std::env::join_paths(&search_paths) {
        env_map.insert("PATH".to_string(), joined);
    }
    // Keep headless stdio ACP agents (e.g. `gemini --experimental-acp`) from hanging on
    // interactive browser OAuth popups or double-process relaunch wrappers before JSON-RPC starts.
    // Users can still override these explicitly via `agent.env`.
    env_map.insert("NO_BROWSER".to_string(), OsString::from("true"));
    env_map.insert("GEMINI_CLI_NO_RELAUNCH".to_string(), OsString::from("true"));
    for (k, v) in &agent.env {
        env_map.insert(k.clone(), OsString::from(v));
    }
    env_map
}

/// Resolves an executable path for spawning using the child's effective `PATH` from `child_env`.
pub(crate) fn resolve_spawn_binary(
    binary_path: &Path,
    child_env: &BTreeMap<String, OsString>,
) -> PathBuf {
    let search_paths: Vec<PathBuf> = child_env
        .get("PATH")
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    resolve_command_in_search_paths(binary_path, &search_paths)
}

/// Merges custom entries from `reg.agents` with `discovered` agents.
///
/// Custom entries are marked `is_custom = true`, resolve bare command names against enriched
/// search paths, and take precedence over discovered entries sharing the same `id`. Remaining
/// discovered entries follow with `is_custom = false`. Returns `(merged, selected_idx)` where
/// `selected_idx` points to `reg.default_agent_id` (or `0` when unset/missing).
pub fn resolve_acp_agents_with_registry(
    reg: &AcpAgentRegistryFile,
    discovered: Vec<AcpAgentDescriptor>,
) -> (Vec<AcpAgentDescriptor>, usize) {
    let existing_path = std::env::var_os("PATH");
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let search_paths = enriched_macos_search_paths(existing_path.as_deref(), home_dir.as_deref());
    resolve_acp_agents_with_registry_in_paths(reg, discovered, &search_paths)
}

pub(crate) fn resolve_acp_agents_with_registry_in_paths(
    reg: &AcpAgentRegistryFile,
    discovered: Vec<AcpAgentDescriptor>,
    search_paths: &[PathBuf],
) -> (Vec<AcpAgentDescriptor>, usize) {
    let mut merged = Vec::new();
    let mut seen_ids = HashSet::new();

    for custom in &reg.agents {
        if !seen_ids.insert(custom.id.clone()) {
            continue;
        }
        let mut entry = custom.clone();
        entry.is_custom = true;
        let effective_paths: Vec<PathBuf> = if let Some(custom_path) = entry.env.get("PATH") {
            let mut paths: Vec<PathBuf> = std::env::split_paths(custom_path).collect();
            for p in search_paths {
                if !paths.contains(p) {
                    paths.push(p.clone());
                }
            }
            paths
        } else {
            search_paths.to_vec()
        };
        entry.binary_path = resolve_command_in_search_paths(&entry.binary_path, &effective_paths);
        merged.push(entry);
    }

    for mut disc in discovered {
        if !seen_ids.insert(disc.id.clone()) {
            continue;
        }
        disc.is_custom = false;
        merged.push(disc);
    }

    let selected_idx = reg
        .default_agent_id
        .as_deref()
        .and_then(|default_id| merged.iter().position(|a| a.id == default_id))
        .unwrap_or(0);

    (merged, selected_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEST_DIR_ID: AtomicU64 = AtomicU64::new(1);

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let seq = NEXT_TEST_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-acp-registry-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn make_executable_file(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        std::fs::write(path, body).expect("write executable file");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(path, perms).unwrap();
        }
    }

    #[test]
    fn test_agents_registry_load_create_and_save_roundtrip() {
        let dir = unique_temp_dir("roundtrip");
        let cfg_path = dir.join("nested").join("Viva").join("agents.json");
        assert!(!cfg_path.exists());

        // Creating on first load produces a valid pretty-formatted default JSON file
        let created = load_or_create_agents_registry_at(&cfg_path).expect("create default");
        assert_eq!(created.version, AGENTS_REGISTRY_VERSION);
        assert_eq!(created.default_agent_id, None);
        assert!(created.agents.is_empty());
        assert!(cfg_path.is_file());
        assert!(!cfg_path.with_extension("json.tmp").exists());

        let mut env = BTreeMap::new();
        env.insert("ANTHROPIC_API_KEY".to_string(), "sk-test-123".to_string());
        let custom_agent = AcpAgentDescriptor {
            id: "claude-code-acp".to_string(),
            display_name: "My Claude Code".to_string(),
            binary_path: PathBuf::from("/opt/homebrew/bin/claude-code-acp"),
            acp_args: vec!["--stdio".to_string()],
            env,
            is_custom: true,
        };
        let to_save = AcpAgentRegistryFile {
            version: AGENTS_REGISTRY_VERSION,
            default_agent_id: Some("claude-code-acp".to_string()),
            agents: vec![custom_agent],
        };
        save_agents_registry_at(&cfg_path, &to_save).expect("save registry");

        let reloaded = load_or_create_agents_registry_at(&cfg_path).expect("reload registry");
        assert_eq!(reloaded, to_save);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_enriched_macos_search_paths_preserves_order_dedups_and_sorts_nvm_descending() {
        let home = unique_temp_dir("nvm-home");
        for ver in ["v18.19.0", "v22.9.0", "v22.10.0", "v20.11.1", "v8.17.0"] {
            std::fs::create_dir_all(home.join(".nvm/versions/node").join(ver).join("bin")).unwrap();
        }
        // Directory without a `bin` child should be ignored
        std::fs::create_dir_all(home.join(".nvm/versions/node/v99.0.0")).unwrap();

        let existing = std::env::join_paths([
            PathBuf::from("/custom/first/bin"),
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/custom/first/bin"),
        ])
        .unwrap();

        let paths = enriched_macos_search_paths(Some(existing.as_os_str()), Some(&home));

        // Existing paths come first and are deduplicated
        assert_eq!(paths[0], PathBuf::from("/custom/first/bin"));
        assert_eq!(paths[1], PathBuf::from("/opt/homebrew/bin"));
        assert_eq!(
            paths
                .iter()
                .filter(|p| *p == Path::new("/opt/homebrew/bin"))
                .count(),
            1
        );

        // Standard system & home tool directories are included
        for expected in [
            PathBuf::from("/opt/homebrew/sbin"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/usr/bin"),
            PathBuf::from("/bin"),
            home.join(".local/bin"),
            home.join(".cargo/bin"),
            home.join(".bun/bin"),
            home.join(".npm-global/bin"),
            home.join("Library/pnpm"),
        ] {
            assert!(
                paths.contains(&expected),
                "Missing expected search path {}",
                expected.display()
            );
        }

        // NVM node bin directories must be ordered newest semver first
        let nvm_order: Vec<String> = paths
            .iter()
            .filter(|p| p.starts_with(home.join(".nvm/versions/node")))
            .map(|p| {
                p.parent()
                    .and_then(|d| d.file_name())
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(
            nvm_order,
            vec!["v22.10.0", "v22.9.0", "v20.11.1", "v18.19.0", "v8.17.0"]
        );

        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn test_resolve_command_and_registry_merge_precedence_and_default_selection() {
        let dir = unique_temp_dir("merge");
        let bin_dir = dir.join("bin");
        let custom_bin = bin_dir.join("my-custom-acp");
        make_executable_file(&custom_bin, "#!/bin/sh\necho ok\n");

        // Non-executable file with matching name should NOT resolve
        let non_exec_dir = dir.join("non-exec");
        std::fs::create_dir_all(&non_exec_dir).unwrap();
        std::fs::write(non_exec_dir.join("my-custom-acp"), "plain text").unwrap();

        let search_paths = vec![non_exec_dir, bin_dir.clone()];
        assert_eq!(
            resolve_command_in_search_paths(Path::new("my-custom-acp"), &search_paths),
            custom_bin
        );
        // Multi-component paths are returned untouched
        assert_eq!(
            resolve_command_in_search_paths(Path::new("./my-custom-acp"), &search_paths),
            PathBuf::from("./my-custom-acp")
        );
        assert_eq!(
            resolve_command_in_search_paths(Path::new("/abs/custom/bin"), &search_paths),
            PathBuf::from("/abs/custom/bin")
        );
        // Unresolved bare names are returned untouched
        assert_eq!(
            resolve_command_in_search_paths(Path::new("definitely-missing-bin"), &search_paths),
            PathBuf::from("definitely-missing-bin")
        );

        let reg = AcpAgentRegistryFile {
            version: AGENTS_REGISTRY_VERSION,
            default_agent_id: Some("gemini".to_string()),
            agents: vec![
                AcpAgentDescriptor {
                    id: "codex".to_string(),
                    display_name: "Custom Codex Override".to_string(),
                    binary_path: PathBuf::from("my-custom-acp"),
                    acp_args: vec!["--acp".to_string(), "--fast".to_string()],
                    env: BTreeMap::from([(
                        "OPENAI_API_KEY".to_string(),
                        "sk-override".to_string(),
                    )]),
                    is_custom: false, // resolve must normalize custom entries to true
                },
                AcpAgentDescriptor {
                    id: "local-dev".to_string(),
                    display_name: "Local Dev Agent".to_string(),
                    binary_path: PathBuf::from("/tmp/dev-agent"),
                    acp_args: vec![],
                    env: BTreeMap::new(),
                    is_custom: true,
                },
            ],
        };

        let discovered = vec![
            AcpAgentDescriptor {
                id: "codex".to_string(),
                display_name: "OpenAI Codex CLI".to_string(),
                binary_path: PathBuf::from("/opt/homebrew/bin/codex"),
                acp_args: vec!["--acp".to_string()],
                env: BTreeMap::new(),
                is_custom: false,
            },
            AcpAgentDescriptor {
                id: "gemini".to_string(),
                display_name: "Gemini CLI".to_string(),
                binary_path: PathBuf::from("/opt/homebrew/bin/gemini"),
                acp_args: vec!["--experimental-acp".to_string()],
                env: BTreeMap::new(),
                is_custom: true, // resolve must normalize discovered entries to false
            },
        ];

        let (merged, selected_idx) =
            resolve_acp_agents_with_registry_in_paths(&reg, discovered, &search_paths);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].id, "codex");
        assert_eq!(merged[0].display_name, "Custom Codex Override");
        assert_eq!(merged[0].binary_path, custom_bin);
        assert!(merged[0].is_custom);
        assert_eq!(merged[1].id, "local-dev");
        assert!(merged[1].is_custom);
        assert_eq!(merged[2].id, "gemini");
        assert!(!merged[2].is_custom);
        assert_eq!(selected_idx, 2);

        // Unknown default_agent_id falls back to index 0
        let mut reg_missing_default = reg;
        reg_missing_default.default_agent_id = Some("nonexistent".to_string());
        let (_, fallback_idx) =
            resolve_acp_agents_with_registry_in_paths(&reg_missing_default, vec![], &search_paths);
        assert_eq!(fallback_idx, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_build_child_env_enriches_path_and_overlays_custom_vars() {
        let home = PathBuf::from("/Users/viva-test-user");
        let agent = AcpAgentDescriptor {
            id: "custom".to_string(),
            display_name: "Custom".to_string(),
            binary_path: PathBuf::from("echo"),
            acp_args: vec![],
            env: BTreeMap::from([("VIVA_CUSTOM_TOKEN".to_string(), "tok-999".to_string())]),
            is_custom: true,
        };
        let env_map =
            build_child_env_with_host_env(&agent, Some(OsStr::new("/usr/bin:/bin")), Some(&home));
        assert_eq!(
            env_map.get("VIVA_CUSTOM_TOKEN").map(OsString::as_os_str),
            Some(OsStr::new("tok-999"))
        );
        assert_eq!(
            env_map.get("NO_BROWSER").map(OsString::as_os_str),
            Some(OsStr::new("true"))
        );
        assert_eq!(
            env_map
                .get("GEMINI_CLI_NO_RELAUNCH")
                .map(OsString::as_os_str),
            Some(OsStr::new("true"))
        );
        let path_entries: Vec<PathBuf> =
            std::env::split_paths(env_map.get("PATH").unwrap()).collect();
        assert!(path_entries.contains(&PathBuf::from("/opt/homebrew/bin")));
        assert!(path_entries.contains(&home.join(".cargo/bin")));

        // Explicit PATH and headless defaults in agent.env override generated defaults
        let mut agent_override = agent;
        agent_override
            .env
            .insert("PATH".to_string(), "/custom/only/bin".to_string());
        agent_override
            .env
            .insert("NO_BROWSER".to_string(), "false".to_string());
        let env_override = build_child_env_with_host_env(
            &agent_override,
            Some(OsStr::new("/usr/bin:/bin")),
            Some(&home),
        );
        assert_eq!(
            env_override.get("PATH").map(OsString::as_os_str),
            Some(OsStr::new("/custom/only/bin"))
        );
        assert_eq!(
            env_override.get("NO_BROWSER").map(OsString::as_os_str),
            Some(OsStr::new("false"))
        );
    }

    #[tokio::test]
    async fn test_build_child_env_injects_custom_env_into_spawned_subprocess() {
        let dir = unique_temp_dir("child-env-spawn");
        let script_path = dir.join("print_env_agent.py");
        std::fs::write(
            &script_path,
            r#"
import json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if msg.get("method") == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {
                "protocolVersion": 1,
                "agentInfo": {
                    "name": os.environ.get("VIVA_TEST_AGENT_NAME", "missing"),
                    "version": os.environ.get("VIVA_TEST_AGENT_VER", "missing")
                },
                "agentCapabilities": {"loadSession": True}
            }
        })
        break
"#,
        )
        .unwrap();

        let agent = AcpAgentDescriptor {
            id: "env-probe".to_string(),
            display_name: "Env Probe".to_string(),
            binary_path: PathBuf::from("/usr/bin/env"),
            acp_args: vec![
                "python3".to_string(),
                "-u".to_string(),
                script_path.to_string_lossy().to_string(),
            ],
            env: BTreeMap::from([
                (
                    "VIVA_TEST_AGENT_NAME".to_string(),
                    "injected-agent".to_string(),
                ),
                ("VIVA_TEST_AGENT_VER".to_string(), "4.2.0".to_string()),
            ]),
            is_custom: true,
        };
        let client = crate::acp_host::AcpStudioClient::new(agent, None);
        let report = client
            .probe_handshake_detailed()
            .await
            .expect("probe handshake with injected env");
        assert_eq!(report.agent_name, "injected-agent");
        assert_eq!(report.agent_version, "4.2.0");
        assert!(report.supports_load_session);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
