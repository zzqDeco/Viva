//! `viva-acp` — Pure ACP (Agent Client Protocol) v1 Host, Persistent Multi-Turn Session Pool,
//! & Embedded 35-Tool Viva MCP Stdio Server (`2025-11-25`).
//!
//! Architecture:
//! - `acp_host`: Pure ACP v1 JSON-RPC 2.0 stdio host. Discovers and launches any ACP-compliant
//!   coding agent installed on macOS (`fx acp`, `opencode acp`, `cursor-agent acp`, `kimi acp`,
//!   `qwen --acp`, `copilot --acp`, `dsh --profile acp`, `agy acp`), injects Viva's MCP tool server
//!   into `session/new`, streams `session/update` events, and enforces workspace sandboxing.
//! - `session_pool`: Persistent multi-turn `AcpPersistentSession` & `AcpSessionPool` reusing a
//!   live agent process and `sessionId` across turns with live cancellation/steering, configurable
//!   `PermissionMode` (`AutoApproveWorkspace` vs `ReadOnly`), and structured `ToolCallTrace`.
//! - `mcp_server` + `editorial_tools` + `workflow_tools`: Embedded Model Context Protocol
//!   (`2025-11-25`) 35-tool stdio server exposing Viva's Timeline-as-HTML v2 engine, 328 AE-grade
//!   effects, 46 Apple CoreAI models, persistent 3-Valued Media Map (`.viva/media-map.json`),
//!   contact-sheet & frame-capture viewing receipts, speech cut planning & canonical speech editing,
//!   retake detection, local media processing, multi-sequence lifecycle, canvas overrides, voice
//!   ducking, speed curves, freeze frames, determinism QA, Git PACK snapshots, and NLE exports.

pub mod acp_host;
pub mod editorial_tools;
pub mod mcp_server;
pub mod os_sandbox;
pub mod registry;
pub mod session_pool;
pub mod telemetry;
pub mod workflow_tools;

pub use acp_host::{
    AcpAgentDescriptor, AcpConfigChoice, AcpConfigOption, AcpHandshakeReport, AcpPromptResult,
    AcpSteerProtocol, AcpStreamEvent, AcpStudioClient, LEGACY_ACP_MODEL_CONFIG_ID,
    detect_acp_steer_protocol, discover_acp_agents, format_acp_rpc_error, parse_acp_config_options,
};
pub use editorial_tools::{
    ProjectArtifactEntry, artifacts_registry_path, load_media_map, media_map_path, save_media_map,
};
pub use mcp_server::{
    McpToolSpec, VivaMcpDispatcher, handle_mcp_jsonrpc_message, run_mcp_stdio_server,
};
pub use os_sandbox::{
    build_macos_seatbelt_profile, build_sandboxed_acp_command, is_macos_seatbelt_available,
    prepare_project_scratch_dir,
};
pub use registry::{
    AGENTS_REGISTRY_VERSION, AcpAgentRegistryFile, build_child_env, default_agents_config_path,
    enriched_macos_search_paths, load_or_create_agents_registry, load_or_create_agents_registry_at,
    resolve_acp_agents_with_registry, resolve_command_in_search_paths, save_agents_registry,
    save_agents_registry_at,
};
pub use session_pool::{
    AcpCancelHandle, AcpPersistentSession, AcpSessionConfig, AcpSessionPool, AcpTurnResult,
    PermissionDecision, PermissionMode, ToolCallTrace,
};
pub use telemetry::{
    DiagnosticEvent, VivaLogMode, acp_wire_log_path, crash_log_path, init_viva_telemetry,
    install_panic_crash_hook, primary_log_file_path, recent_diagnostic_events,
    record_acp_wire_event, record_diagnostic_event, viva_logs_dir,
};
pub use workflow_tools::{
    ProjectInfoEntry, ProjectInfoStore, RemovedWordPreview, SpeechCutPlan, load_project_info,
    load_speech_plan, project_info_path, save_project_info, save_speech_plan, speech_plan_path,
};
