//! `viva-acp` — Pure ACP (Agent Client Protocol) v1 Host & Embedded Viva MCP Stdio Server.
//!
//! Architecture:
//! - `acp_host`: Pure ACP v1 JSON-RPC 2.0 stdio host. Discovers and launches any ACP-compliant
//!   coding agent installed on macOS (`fx acp`, `opencode acp`, `cursor-agent acp`, `kimi acp`,
//!   `qwen --acp`, `copilot --acp`, `dsh --profile acp`, `agy acp`), injects Viva's MCP tool server
//!   into `session/new`, streams `session/update` events, and auto-handles workspace permissions.
//! - `mcp_server`: Embedded Model Context Protocol (`2025-11-25`) stdio server exposing Viva's
//!   Timeline-as-HTML v2 engine, 328 AE-grade effects, 46 Apple CoreAI models, 3-Valued Media Map,
//!   Route-C preview compositor, `review_output` QA, and VideoToolbox / NLE exports.

pub mod acp_host;
pub mod mcp_server;

pub use acp_host::{
    AcpAgentDescriptor, AcpPromptResult, AcpStreamEvent, AcpStudioClient, discover_acp_agents,
};
pub use mcp_server::{VivaMcpDispatcher, run_mcp_stdio_server};
