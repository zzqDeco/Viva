//! Visual ACP Agent Manager modal, template presets, live `probe_handshake_detailed` testing,
//! and pure argument/environment parsing helpers backed by `viva_acp`'s `agents.json` registry.

use gpui::{
    AnyElement, App, AppContext, ClickEvent, Context, Focusable, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use rust_i18n::t;
use std::collections::BTreeMap;
use std::path::PathBuf;
use viva_acp::{
    AcpAgentDescriptor, AcpStudioClient, default_agents_config_path, discover_acp_agents,
    load_or_create_agents_registry, resolve_acp_agents_with_registry, save_agents_registry,
};

use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Chip, Icon, IconName, IconSize, Modal,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::state::AgentProbeStatus;

/// Maximum height of the scrollable body inside the Agent Manager modal.
const AGENT_MODAL_BODY_MAX_HEIGHT_PX: f32 = 460.0;
/// Number of visible rows for the multiline environment variables textarea.
const ENV_TEXTAREA_MIN_ROWS: usize = 2;
const ENV_TEXTAREA_MAX_ROWS: usize = 5;

/// Quick-fill preset template for common ACP agents.
#[derive(Debug, Clone, Copy)]
struct AgentPreset {
    id: &'static str,
    label_key: &'static str,
    default_name: &'static str,
    command: &'static str,
    args: &'static str,
}

const AGENT_PRESETS: &[AgentPreset] = &[
    AgentPreset {
        id: "claude-code-acp",
        label_key: "chat.agents.preset_claude_code",
        default_name: "Claude Code ACP",
        command: "npx",
        args: "-y @zed-industries/claude-code-acp",
    },
    AgentPreset {
        id: "codex-cli",
        label_key: "chat.agents.preset_codex",
        default_name: "Codex CLI",
        command: "codex",
        args: "--acp",
    },
    AgentPreset {
        id: "gemini-cli",
        label_key: "chat.agents.preset_gemini",
        default_name: "Gemini CLI",
        command: "gemini",
        args: "--experimental-acp",
    },
    AgentPreset {
        id: "opencode",
        label_key: "chat.agents.preset_opencode",
        default_name: "OpenCode",
        command: "opencode",
        args: "acp",
    },
    AgentPreset {
        id: "custom-npx",
        label_key: "chat.agents.preset_custom_npx",
        default_name: "Custom npx Agent",
        command: "npx",
        args: "-y <package>",
    },
];

/// Splits a shell-style argument string into tokens, supporting `'single'`, `"double"` quotes,
/// and backslash escapes (`\"`, `\\`, `\ `).
pub fn split_command_args(input: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some(&next) = chars.peek() {
                        if matches!(next, '"' | '\\' | '$' | '`') {
                            current.push(chars.next().unwrap());
                        } else {
                            current.push('\\');
                        }
                    } else {
                        current.push('\\');
                    }
                } else {
                    current.push(ch);
                }
            }
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    has_token = true;
                }
                '\\' => {
                    has_token = true;
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if has_token {
                        args.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                }
                other => {
                    current.push(other);
                    has_token = true;
                }
            },
            Some(_) => {}
        }
    }

    if has_token {
        args.push(current);
    }

    args
}

/// Joins argument tokens back into a single shell-editable string, quoting tokens that contain
/// whitespace or quote characters.
pub fn join_command_args(args: &[String]) -> String {
    args.iter()
        .map(|arg| {
            if arg.is_empty() {
                "\"\"".to_string()
            } else if arg
                .chars()
                .any(|c| c.is_whitespace() || c == '"' || c == '\'')
            {
                let escaped = arg.replace('\\', "\\\\").replace('"', "\\\"");
                format!("\"{escaped}\"")
            } else {
                arg.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parses multiline `KEY=VALUE` environment variable text, ignoring empty lines and `#` comments
/// and preserving `=` characters inside values.
pub fn parse_env_lines(input: &str) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    for raw_line in input.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if key.is_empty() {
            continue;
        }
        let val = raw_val.trim();
        env.insert(key.to_string(), val.to_string());
    }
    env
}

/// Formats environment variables back into sorted `KEY=VALUE` lines.
pub fn format_env_lines(env: &BTreeMap<String, String>) -> String {
    env.iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Derives a URL/JSON-safe lowercase identifier slug for a newly added custom agent.
pub fn slugify_agent_id(display_name: &str, command: &str) -> String {
    let source = if !display_name.trim().is_empty() {
        display_name.trim()
    } else {
        command.trim()
    };
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in source.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "custom-agent".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn format_agent_command_preview(agent: &AcpAgentDescriptor) -> String {
    let bin = agent.binary_path.to_string_lossy();
    if agent.acp_args.is_empty() {
        bin.into_owned()
    } else {
        format!("{bin} {}", join_command_args(&agent.acp_args))
    }
}

struct AgentFormValues {
    editing_id: Option<String>,
    name: String,
    command: String,
    args: String,
    env_text: String,
}

impl VivaWorkbench {
    /// Reloads the merged ACP agents list from `agents.json` + local PATH discovery and updates
    /// `self.acp_agents` & `self.selected_acp_idx`.
    pub(crate) fn reload_acp_agents_from_registry(&mut self) {
        let reg = load_or_create_agents_registry().unwrap_or_default();
        self.chat_ui.agent_manager_config_path = default_agents_config_path();
        let discovered = discover_acp_agents();
        let (merged, selected_idx) = resolve_acp_agents_with_registry(&reg, discovered);
        self.acp_agents = merged;
        self.selected_acp_idx = if self.acp_agents.is_empty() {
            0
        } else {
            selected_idx.min(self.acp_agents.len() - 1)
        };
    }

    /// Persists `agent_id` as `default_agent_id` in `agents.json` and updates active selection.
    pub(crate) fn select_and_persist_default_agent(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.acp_busy {
            self.status_banner = t!("chat.header.switch_agent_busy").into_owned();
            cx.notify();
            return;
        }
        let Some(agent) = self.acp_agents.get(idx).cloned() else {
            return;
        };

        let changed = self.selected_acp_idx != idx;
        self.selected_acp_idx = idx;

        if let Ok(mut reg) = load_or_create_agents_registry() {
            reg.default_agent_id = Some(agent.id.clone());
            let _ = save_agents_registry(&reg);
        }

        if changed {
            drop(self.acp_bridge.reset_session());
            self.active_acp_session_id = None;
            self.chat_ui.acp_config_options.clear();
            self.chat_ui.active_steer_protocol = viva_acp::AcpSteerProtocol::None;
            self.chat_ui.pending_early_steers.clear();
            self.chat_ui.pending_config_updates.clear();
            let has_conv = self.chat.messages.iter().any(|m| {
                matches!(
                    m.role,
                    crate::chat_composer::ChatMessageRole::User
                        | crate::chat_composer::ChatMessageRole::Assistant
                )
            });
            if has_conv {
                self.chat_ui.needs_remote_resume = true;
            }
        }

        self.status_banner = t!(
            "chat.agents.default_updated",
            name = agent.display_name.as_str()
        )
        .into_owned();
        self.warm_active_agent_config(cx);
        cx.notify();
    }

    /// Opens the visual "Manage ACP Agents" modal and refreshes agent discovery + registry.
    pub(crate) fn open_agent_manager_modal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        self.reload_acp_agents_from_registry();
        self.ensure_agent_form_inputs(window, cx);
        self.chat_ui.agent_form_error = None;
        self.chat_ui.agent_form_probe = None;
        self.chat_ui.agent_manager_open = true;
        cx.notify();
    }

    /// Opens the modal directly primed for creating a new custom agent.
    pub(crate) fn open_agent_manager_for_new(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.open_agent_manager_modal(window, cx);
        self.reset_agent_form(window, cx);
        if let Some(ref input) = self.chat_ui.agent_form_name_input {
            let fh = input.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
    }

    /// Closes the visual "Manage ACP Agents" modal.
    pub(crate) fn close_agent_manager_modal(&mut self, cx: &mut Context<Self>) {
        self.chat_ui.agent_manager_open = false;
        self.chat_ui.agent_form_error = None;
        cx.notify();
    }

    /// Returns `true` when the Agent Manager modal is open OR any chat-owned modal/session/rename
    /// text input currently owns keyboard focus (used by global shortcut guards).
    #[allow(dead_code)]
    pub(crate) fn is_chat_modal_or_input_focused(&self, window: &Window, cx: &App) -> bool {
        self.chat_ui.agent_manager_open
            || self
                .chat_ui
                .agent_form_name_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .agent_form_cmd_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .agent_form_args_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .agent_form_env_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .session_search_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .rename_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
            || self
                .chat_ui
                .quick_chat_input
                .as_ref()
                .is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    fn ensure_agent_form_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.chat_ui.agent_form_name_input.is_none() {
            let ph = t!("chat.agents.field_name_placeholder").into_owned();
            let input = cx.new(|cx| InputState::new(window, cx).placeholder(ph));
            let sub = cx.subscribe(&input, |this, _, ev: &InputEvent, cx| {
                if matches!(ev, InputEvent::Change) {
                    this.chat_ui.agent_form_error = None;
                    cx.notify();
                }
            });
            self.chat_ui.agent_form_name_input = Some(input);
            self.chat_ui.agent_form_subs.push(sub);
        }
        if self.chat_ui.agent_form_cmd_input.is_none() {
            let ph = t!("chat.agents.field_command_placeholder").into_owned();
            let input = cx.new(|cx| InputState::new(window, cx).placeholder(ph));
            let sub = cx.subscribe(&input, |this, _, ev: &InputEvent, cx| {
                if matches!(ev, InputEvent::Change) {
                    this.chat_ui.agent_form_error = None;
                    cx.notify();
                }
            });
            self.chat_ui.agent_form_cmd_input = Some(input);
            self.chat_ui.agent_form_subs.push(sub);
        }
        if self.chat_ui.agent_form_args_input.is_none() {
            let ph = t!("chat.agents.field_args_placeholder").into_owned();
            let input = cx.new(|cx| InputState::new(window, cx).placeholder(ph));
            let sub = cx.subscribe(&input, |this, _, ev: &InputEvent, cx| {
                if matches!(ev, InputEvent::Change) {
                    this.chat_ui.agent_form_error = None;
                    cx.notify();
                }
            });
            self.chat_ui.agent_form_args_input = Some(input);
            self.chat_ui.agent_form_subs.push(sub);
        }
        if self.chat_ui.agent_form_env_input.is_none() {
            let ph = t!("chat.agents.field_env_placeholder").into_owned();
            let textarea = cx.new(|cx| {
                TextareaState::new(window, cx)
                    .soft_wrap(true)
                    .auto_grow(ENV_TEXTAREA_MIN_ROWS, ENV_TEXTAREA_MAX_ROWS)
                    .placeholder(ph)
            });
            let sub = cx.subscribe(&textarea, |this, _, ev: &InputEvent, cx| {
                if matches!(ev, InputEvent::Change) {
                    this.chat_ui.agent_form_error = None;
                    cx.notify();
                }
            });
            self.chat_ui.agent_form_env_input = Some(textarea);
            self.chat_ui.agent_form_subs.push(sub);
        }
    }

    fn set_agent_form_values(
        &mut self,
        values: AgentFormValues,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ensure_agent_form_inputs(window, cx);
        self.chat_ui.agent_editing_id = values.editing_id;
        self.chat_ui.agent_form_error = None;
        self.chat_ui.agent_form_probe = None;

        if let Some(ref input) = self.chat_ui.agent_form_name_input {
            input.update(cx, |s, cx| s.set_value(values.name, window, cx));
        }
        if let Some(ref input) = self.chat_ui.agent_form_cmd_input {
            input.update(cx, |s, cx| s.set_value(values.command, window, cx));
        }
        if let Some(ref input) = self.chat_ui.agent_form_args_input {
            input.update(cx, |s, cx| s.set_value(values.args, window, cx));
        }
        if let Some(ref input) = self.chat_ui.agent_form_env_input {
            input.update(cx, |s, cx| s.set_value(values.env_text, window, cx));
        }
        cx.notify();
    }

    fn reset_agent_form(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_agent_form_values(
            AgentFormValues {
                editing_id: None,
                name: String::new(),
                command: String::new(),
                args: String::new(),
                env_text: String::new(),
            },
            window,
            cx,
        );
    }

    fn load_agent_into_form(
        &mut self,
        agent: &AcpAgentDescriptor,
        as_copy: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let editing_id = if as_copy {
            None
        } else {
            Some(agent.id.clone())
        };
        self.set_agent_form_values(
            AgentFormValues {
                editing_id,
                name: agent.display_name.clone(),
                command: agent.binary_path.to_string_lossy().into_owned(),
                args: join_command_args(&agent.acp_args),
                env_text: format_env_lines(&agent.env),
            },
            window,
            cx,
        );
    }

    fn build_descriptor_from_form(&self, cx: &App) -> Result<AcpAgentDescriptor, String> {
        let name = self
            .chat_ui
            .agent_form_name_input
            .as_ref()
            .map(|s| s.read(cx).value().trim().to_string())
            .unwrap_or_default();
        let command = self
            .chat_ui
            .agent_form_cmd_input
            .as_ref()
            .map(|s| s.read(cx).value().trim().to_string())
            .unwrap_or_default();
        let args_raw = self
            .chat_ui
            .agent_form_args_input
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        let env_raw = self
            .chat_ui
            .agent_form_env_input
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();

        if name.is_empty() {
            return Err(t!("chat.agents.validation_name_required").into_owned());
        }
        if command.is_empty() {
            return Err(t!("chat.agents.validation_command_required").into_owned());
        }

        let id = self
            .chat_ui
            .agent_editing_id
            .clone()
            .unwrap_or_else(|| slugify_agent_id(&name, &command));

        Ok(AcpAgentDescriptor {
            id,
            display_name: name,
            binary_path: PathBuf::from(command),
            acp_args: split_command_args(&args_raw),
            env: parse_env_lines(&env_raw),
            is_custom: true,
        })
    }

    fn save_agent_from_form(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let descriptor = match self.build_descriptor_from_form(cx) {
            Ok(d) => d,
            Err(err) => {
                self.chat_ui.agent_form_error = Some(err);
                cx.notify();
                return;
            }
        };

        let mut reg = match load_or_create_agents_registry() {
            Ok(r) => r,
            Err(err) => {
                self.chat_ui.agent_form_error =
                    Some(t!("chat.agents.save_failed", error = err.to_string()).into_owned());
                cx.notify();
                return;
            }
        };

        if let Some(existing) = reg.agents.iter_mut().find(|a| a.id == descriptor.id) {
            *existing = descriptor.clone();
        } else {
            reg.agents.push(descriptor.clone());
        }
        reg.default_agent_id = Some(descriptor.id.clone());

        if let Err(err) = save_agents_registry(&reg) {
            self.chat_ui.agent_form_error =
                Some(t!("chat.agents.save_failed", error = err.to_string()).into_owned());
            cx.notify();
            return;
        }

        self.reload_acp_agents_from_registry();
        if let Some(idx) = self.acp_agents.iter().position(|a| a.id == descriptor.id) {
            self.selected_acp_idx = idx;
        }
        self.reset_agent_form(window, cx);
        self.status_banner = t!(
            "chat.agents.saved_banner",
            name = descriptor.display_name.as_str()
        )
        .into_owned();
        cx.notify();
    }

    fn delete_custom_agent(&mut self, agent_id: &str, cx: &mut Context<Self>) {
        let mut reg = match load_or_create_agents_registry() {
            Ok(r) => r,
            Err(err) => {
                self.chat_ui.agent_form_error =
                    Some(t!("chat.agents.save_failed", error = err.to_string()).into_owned());
                cx.notify();
                return;
            }
        };
        let removed_name = reg
            .agents
            .iter()
            .find(|a| a.id == agent_id)
            .map(|a| a.display_name.clone())
            .unwrap_or_else(|| agent_id.to_string());
        reg.agents.retain(|a| a.id != agent_id);
        if reg.default_agent_id.as_deref() == Some(agent_id) {
            reg.default_agent_id = None;
        }

        if let Err(err) = save_agents_registry(&reg) {
            self.chat_ui.agent_form_error =
                Some(t!("chat.agents.save_failed", error = err.to_string()).into_owned());
            cx.notify();
            return;
        }

        if self.chat_ui.agent_editing_id.as_deref() == Some(agent_id) {
            self.chat_ui.agent_editing_id = None;
        }
        self.chat_ui.agent_probe_statuses.remove(agent_id);
        self.reload_acp_agents_from_registry();
        self.status_banner =
            t!("chat.agents.deleted_banner", name = removed_name.as_str()).into_owned();
        cx.notify();
    }

    fn open_agents_json_in_editor(&mut self, cx: &mut Context<Self>) {
        if let Err(err) = load_or_create_agents_registry() {
            let msg = t!("chat.agents.open_config_failed", error = err.to_string()).into_owned();
            self.chat_ui.agent_form_error = Some(msg.clone());
            self.status_banner = msg;
            cx.notify();
            return;
        }

        let Some(path) = default_agents_config_path() else {
            let msg = t!("chat.agents.open_config_failed", error = "HOME unset").into_owned();
            self.chat_ui.agent_form_error = Some(msg.clone());
            self.status_banner = msg;
            cx.notify();
            return;
        };

        self.chat_ui.agent_manager_config_path = Some(path.clone());
        #[cfg(target_os = "macos")]
        let spawn_res = std::process::Command::new("open").arg(&path).spawn();
        #[cfg(not(target_os = "macos"))]
        let spawn_res = std::process::Command::new("xdg-open").arg(&path).spawn();

        match spawn_res {
            Ok(_) => {
                let p = path.to_string_lossy().into_owned();
                self.status_banner =
                    t!("chat.agents.opened_config_banner", path = p.as_str()).into_owned();
            }
            Err(err) => {
                let msg =
                    t!("chat.agents.open_config_failed", error = err.to_string()).into_owned();
                self.chat_ui.agent_form_error = Some(msg.clone());
                self.status_banner = msg;
            }
        }
        cx.notify();
    }

    fn probe_agent_card(&mut self, agent: AcpAgentDescriptor, cx: &mut Context<Self>) {
        let agent_id = agent.id.clone();
        self.chat_ui
            .agent_probe_statuses
            .insert(agent_id.clone(), AgentProbeStatus::Probing);
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async {
                        let client = AcpStudioClient::new(agent, None);
                        client.probe_handshake_detailed().await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                let status = match res {
                    Ok(report) => AgentProbeStatus::Connected {
                        agent_name: report.agent_name,
                        agent_version: report.agent_version,
                        latency_ms: report.latency_ms,
                        supports_load_session: report.supports_load_session,
                    },
                    Err(err) => AgentProbeStatus::Failed(err.to_string()),
                };
                view.chat_ui.agent_probe_statuses.insert(agent_id, status);
                cx.notify();
            });
        })
        .detach();
    }

    fn probe_agent_from_form(&mut self, cx: &mut Context<Self>) {
        let descriptor = match self.build_descriptor_from_form(cx) {
            Ok(d) => d,
            Err(err) => {
                self.chat_ui.agent_form_error = Some(err);
                cx.notify();
                return;
            }
        };

        self.chat_ui.agent_form_error = None;
        self.chat_ui.agent_form_probe = Some(AgentProbeStatus::Probing);
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async {
                        let client = AcpStudioClient::new(descriptor, None);
                        client.probe_handshake_detailed().await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.chat_ui.agent_form_probe = Some(match res {
                    Ok(report) => AgentProbeStatus::Connected {
                        agent_name: report.agent_name,
                        agent_version: report.agent_version,
                        latency_ms: report.latency_ms,
                        supports_load_session: report.supports_load_session,
                    },
                    Err(err) => AgentProbeStatus::Failed(err.to_string()),
                });
                cx.notify();
            });
        })
        .detach();
    }

    /// Renders the visual "Manage ACP Agents" modal overlay when `agent_manager_open == true`.
    pub(crate) fn render_agent_manager_modal(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.chat_ui.agent_manager_open {
            return None;
        }
        self.ensure_agent_form_inputs(window, cx);
        let theme = cx.viva_theme().clone();
        let entity_close = cx.entity();
        let entity_done = cx.entity();

        let agents_snapshot = self.acp_agents.clone();
        let selected_idx = self.selected_acp_idx;
        let config_path_label = self
            .chat_ui
            .agent_manager_config_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        // Top utility bar: Open agents.json + Rescan / Reload
        let toolbar = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .when_some(config_path_label, |el, path| {
                        el.truncate()
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(path))
                    }),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Button::new("agent-mgr-open-json")
                            .label(t!("chat.agents.open_config_file").into_owned())
                            .icon(IconName::ExternalLink)
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.open_agents_json_in_editor(cx);
                            })),
                    )
                    .child(
                        Button::new("agent-mgr-rescan")
                            .label(t!("chat.agents.rescan_reload").into_owned())
                            .icon(IconName::RefreshCw)
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.reload_acp_agents_from_registry();
                                this.status_banner = t!(
                                    "chat.agents.rescanned_banner",
                                    count = this.acp_agents.len()
                                )
                                .into_owned();
                                cx.notify();
                            })),
                    ),
            );

        // Agent cards list
        let mut agent_list = div().flex().flex_col().gap(theme.spacing.xs).child(
            div()
                .text_size(theme.typography.label)
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(theme.colors.text.secondary)
                .child(
                    t!(
                        "chat.agents.section_configured",
                        count = agents_snapshot.len()
                    )
                    .into_owned(),
                ),
        );

        if agents_snapshot.is_empty() {
            agent_list = agent_list.child(
                div()
                    .p(theme.spacing.md)
                    .rounded(theme.radii.md)
                    .bg(theme.colors.bg.panel)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .text_size(theme.typography.label)
                    .text_color(theme.colors.text.secondary)
                    .child(t!("chat.agents.no_agents_in_modal").into_owned()),
            );
        } else {
            for (idx, agent) in agents_snapshot.iter().enumerate() {
                let is_default = idx == selected_idx;
                let probe_status = self.chat_ui.agent_probe_statuses.get(&agent.id).cloned();
                agent_list = agent_list.child(self.render_agent_card(
                    idx,
                    agent,
                    is_default,
                    probe_status,
                    &theme,
                    cx,
                ));
            }
        }

        // Add / Edit Form
        let form_section = self.render_agent_form(&theme, cx);

        let body = div()
            .id("agent-manager-scroll-body")
            .track_scroll(&self.chat_ui.agent_manager_scroll)
            .w_full()
            .max_h(px(AGENT_MODAL_BODY_MAX_HEIGHT_PX))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(theme.spacing.md)
            .child(toolbar)
            .child(agent_list)
            .child(form_section);

        let modal = Modal::new(
            "chat-agent-manager-modal",
            t!("chat.agents.manage_title").into_owned(),
        )
        .icon(IconName::Bot)
        .description(t!("chat.agents.manage_description").into_owned())
        .max_w(theme.spacing.xxl * 26.0)
        .cancel_label(t!("common.action.close").into_owned())
        .confirm_label(t!("common.action.done").into_owned())
        .on_cancel(move |_, cx| {
            entity_close.update(cx, |this, cx| {
                this.close_agent_manager_modal(cx);
            });
        })
        .on_confirm(move |_, _, cx| {
            entity_done.update(cx, |this, cx| {
                this.close_agent_manager_modal(cx);
            });
        })
        .child(body);

        Some(modal.into_any_element())
    }

    fn render_agent_card(
        &self,
        idx: usize,
        agent: &AcpAgentDescriptor,
        is_default: bool,
        probe_status: Option<AgentProbeStatus>,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let cmd_preview = format_agent_command_preview(agent);
        let source_badge = if agent.is_custom {
            Badge::new(t!("chat.agents.source_custom").into_owned()).variant(BadgeVariant::Accent)
        } else {
            Badge::new(t!("chat.agents.source_discovered").into_owned())
                .variant(BadgeVariant::Neutral)
        };

        let agent_for_probe = agent.clone();
        let agent_for_edit = agent.clone();
        let agent_id_delete = agent.id.clone();
        let is_probing = matches!(probe_status, Some(AgentProbeStatus::Probing));

        div()
            .id(SharedString::from(format!("agent-card-{}", agent.id)))
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .p(theme.spacing.sm)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(if is_default {
                theme.colors.border.focus
            } else {
                theme.colors.border.subtle
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(Icon::new(IconName::Bot).size(IconSize::Sm).color(
                                if is_default {
                                    theme.colors.accent_text
                                } else {
                                    theme.colors.text.secondary
                                },
                            ))
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(agent.display_name.clone())),
                            )
                            .child(source_badge)
                            .when(is_default, |row| {
                                row.child(
                                    Badge::new(t!("chat.agents.badge_default").into_owned())
                                        .variant(BadgeVariant::Success),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .when(!is_default, |row| {
                                row.child(
                                    Button::new(SharedString::from(format!(
                                        "agent-set-default-{}",
                                        agent.id
                                    )))
                                    .label(t!("chat.agents.set_default").into_owned())
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.select_and_persist_default_agent(idx, cx);
                                    })),
                                )
                            })
                            .child(
                                Button::new(SharedString::from(format!(
                                    "agent-probe-{}",
                                    agent.id
                                )))
                                .label(if is_probing {
                                    t!("chat.agents.probing").into_owned()
                                } else {
                                    t!("chat.agents.test_connection").into_owned()
                                })
                                .icon(IconName::Plug)
                                .loading(is_probing)
                                .disabled(is_probing)
                                .variant(ButtonVariant::Secondary)
                                .size(ButtonSize::Sm)
                                .on_click(cx.listener(
                                    move |this, _: &ClickEvent, _, cx| {
                                        this.probe_agent_card(agent_for_probe.clone(), cx);
                                    },
                                )),
                            )
                            .child(
                                Button::new(SharedString::from(format!("agent-edit-{}", agent.id)))
                                    .label(if agent.is_custom {
                                        t!("chat.agents.edit_action").into_owned()
                                    } else {
                                        t!("chat.agents.copy_custom_action").into_owned()
                                    })
                                    .icon(if agent.is_custom {
                                        IconName::Pencil
                                    } else {
                                        IconName::Copy
                                    })
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(
                                        move |this, _: &ClickEvent, window, cx| {
                                            this.load_agent_into_form(
                                                &agent_for_edit,
                                                !agent_for_edit.is_custom,
                                                window,
                                                cx,
                                            );
                                        },
                                    )),
                            )
                            .when(agent.is_custom, |row| {
                                row.child(
                                    Button::new(SharedString::from(format!(
                                        "agent-delete-{}",
                                        agent.id
                                    )))
                                    .label(t!("chat.agents.delete_action").into_owned())
                                    .icon(IconName::Trash)
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.delete_custom_agent(&agent_id_delete, cx);
                                    })),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .truncate()
                    .font_family("Menlo")
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(cmd_preview)),
            )
            .when_some(probe_status, |card, status| {
                card.child(render_probe_status_line(&status, theme))
            })
    }

    fn render_agent_form(&self, theme: &VivaTheme, cx: &mut Context<Self>) -> impl IntoElement {
        let editing_name = self
            .chat_ui
            .agent_editing_id
            .as_deref()
            .and_then(|id| self.acp_agents.iter().find(|a| a.id == id))
            .map(|a| a.display_name.clone());

        let form_heading = if let Some(ref name) = editing_name {
            t!("chat.agents.form_title_edit", name = name.as_str()).into_owned()
        } else {
            t!("chat.agents.form_title_add").into_owned()
        };

        let mut preset_row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.xs);

        for preset in AGENT_PRESETS {
            let p = *preset;
            preset_row = preset_row.child(
                Chip::new(
                    SharedString::from(format!("agent-preset-{}", p.id)),
                    t!(p.label_key).into_owned(),
                )
                .icon(IconName::Sparkles)
                .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    this.set_agent_form_values(
                        AgentFormValues {
                            editing_id: None,
                            name: p.default_name.to_string(),
                            command: p.command.to_string(),
                            args: p.args.to_string(),
                            env_text: String::new(),
                        },
                        window,
                        cx,
                    );
                })),
            );
        }

        let name_input = self
            .chat_ui
            .agent_form_name_input
            .as_ref()
            .map(|s| wrap_modal_input(Input::new(s).into_any_element()))
            .unwrap_or_else(|| div().into_any_element());
        let cmd_input = self
            .chat_ui
            .agent_form_cmd_input
            .as_ref()
            .map(|s| wrap_modal_input(Input::new(s).into_any_element()))
            .unwrap_or_else(|| div().into_any_element());
        let args_input = self
            .chat_ui
            .agent_form_args_input
            .as_ref()
            .map(|s| wrap_modal_input(Input::new(s).into_any_element()))
            .unwrap_or_else(|| div().into_any_element());
        let env_input = self
            .chat_ui
            .agent_form_env_input
            .as_ref()
            .map(|s| wrap_modal_input(Textarea::new(s).into_any_element()))
            .unwrap_or_else(|| div().into_any_element());

        let form_probing = matches!(
            self.chat_ui.agent_form_probe,
            Some(AgentProbeStatus::Probing)
        );

        div()
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .p(theme.spacing.md)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(theme.colors.border.strong)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(form_heading)),
                    )
                    .when(self.chat_ui.agent_editing_id.is_some(), |row| {
                        row.child(
                            Button::new("agent-form-cancel-edit")
                                .label(t!("chat.agents.form_cancel_edit").into_owned())
                                .variant(ButtonVariant::Ghost)
                                .size(ButtonSize::Sm)
                                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.reset_agent_form(window, cx);
                                })),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(t!("chat.agents.presets_label").into_owned()),
                    )
                    .child(preset_row),
            )
            .child(render_form_field(
                t!("chat.agents.field_name").into_owned(),
                name_input,
                theme,
            ))
            .child(render_form_field(
                t!("chat.agents.field_command").into_owned(),
                cmd_input,
                theme,
            ))
            .child(render_form_field(
                t!("chat.agents.field_args").into_owned(),
                args_input,
                theme,
            ))
            .child(render_form_field(
                t!("chat.agents.field_env").into_owned(),
                env_input,
                theme,
            ))
            .when_some(self.chat_ui.agent_form_error.clone(), |col, err| {
                col.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.xs)
                        .p(theme.spacing.sm)
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.danger_muted)
                        .child(
                            Icon::new(IconName::TriangleAlert)
                                .size(IconSize::Sm)
                                .color(theme.colors.danger),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.danger)
                                .child(SharedString::from(err)),
                        ),
                )
            })
            .when_some(self.chat_ui.agent_form_probe.clone(), |col, status| {
                col.child(render_probe_status_line(&status, theme))
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_end()
                    .gap(theme.spacing.sm)
                    .child(
                        Button::new("agent-form-test")
                            .label(if form_probing {
                                t!("chat.agents.probing").into_owned()
                            } else {
                                t!("chat.agents.test_form_connection").into_owned()
                            })
                            .icon(IconName::Plug)
                            .loading(form_probing)
                            .disabled(form_probing)
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.probe_agent_from_form(cx);
                            })),
                    )
                    .child(
                        Button::new("agent-form-save")
                            .label(t!("chat.agents.save_agent").into_owned())
                            .icon(IconName::Check)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                this.save_agent_from_form(window, cx);
                            })),
                    ),
            )
    }
}

fn wrap_modal_input(inner: AnyElement) -> AnyElement {
    div()
        .w_full()
        .on_mouse_down(MouseButton::Left, |_, _, cx| {
            cx.stop_propagation();
        })
        .on_key_down(|ev: &KeyDownEvent, _, cx| {
            let ks = &ev.keystroke;
            let mods = ks.modifiers;
            if ks.key.as_str() != "escape"
                && (ks.key_char.is_none() || mods.platform || mods.control)
            {
                // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                // delivers them to the focused modal input; root `on_key_down` shields stage
                // shortcuts while `agent_manager_open` is true.
                cx.stop_propagation();
            }
        })
        .child(inner)
        .into_any_element()
}

fn render_form_field(label: String, input_el: AnyElement, theme: &VivaTheme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(
            div()
                .text_size(theme.typography.caption)
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(theme.colors.text.secondary)
                .child(SharedString::from(label)),
        )
        .child(input_el)
}

fn render_probe_status_line(status: &AgentProbeStatus, theme: &VivaTheme) -> impl IntoElement {
    match status {
        AgentProbeStatus::Probing => div()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .text_size(theme.typography.caption)
            .text_color(theme.colors.text.secondary)
            .child(
                Icon::new(IconName::RefreshCw)
                    .size(IconSize::Sm)
                    .color(theme.colors.text.secondary),
            )
            .child(t!("chat.agents.probing").into_owned()),
        AgentProbeStatus::Connected {
            agent_name,
            agent_version,
            latency_ms,
            supports_load_session,
        } => {
            let text = if *supports_load_session {
                t!(
                    "chat.agents.probe_ok_load_session",
                    name = agent_name.as_str(),
                    version = agent_version.as_str(),
                    ms = *latency_ms
                )
                .into_owned()
            } else {
                t!(
                    "chat.agents.probe_ok",
                    name = agent_name.as_str(),
                    version = agent_version.as_str(),
                    ms = *latency_ms
                )
                .into_owned()
            };
            div()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .text_size(theme.typography.caption)
                .text_color(theme.colors.success)
                .child(
                    Icon::new(IconName::Check)
                        .size(IconSize::Sm)
                        .color(theme.colors.success),
                )
                .child(SharedString::from(text))
        }
        AgentProbeStatus::Failed(err) => div()
            .flex()
            .items_start()
            .gap(theme.spacing.xs)
            .text_size(theme.typography.caption)
            .text_color(theme.colors.danger)
            .child(
                Icon::new(IconName::TriangleAlert)
                    .size(IconSize::Sm)
                    .color(theme.colors.danger),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(t!("chat.agents.probe_failed", error = err.as_str()).into_owned()),
            ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_command_args_handles_spaces_quotes_and_escapes() {
        assert_eq!(
            split_command_args("-y @zed-industries/claude-code-acp"),
            vec!["-y", "@zed-industries/claude-code-acp"]
        );
        assert_eq!(
            split_command_args(r#"--profile "acp mode" --path '/Users/my user/bin' --flag"#),
            vec![
                "--profile",
                "acp mode",
                "--path",
                "/Users/my user/bin",
                "--flag"
            ]
        );
        assert_eq!(
            split_command_args(r#"--msg "hello \"world\"" --raw a\ b"#),
            vec!["--msg", r#"hello "world""#, "--raw", "a b"]
        );
        assert!(split_command_args("   \t  ").is_empty());

        let roundtrip =
            join_command_args(&["--profile".into(), "acp mode".into(), "--verbose".into()]);
        assert_eq!(
            split_command_args(&roundtrip),
            vec!["--profile", "acp mode", "--verbose"]
        );
    }

    #[test]
    fn parse_env_lines_preserves_equals_and_ignores_comments_and_blanks() {
        let raw = r#"
            # Comment line
            ANTHROPIC_API_KEY = sk-ant-abc=123==
            export OPENAI_BASE_URL=https://api.example.com/v1?a=1&b=2

            MALFORMED_LINE_WITHOUT_EQUALS
            =missing_key
            SIMPLE=value
        "#;
        let parsed = parse_env_lines(raw);
        assert_eq!(parsed.len(), 3);
        assert_eq!(
            parsed.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("sk-ant-abc=123==")
        );
        assert_eq!(
            parsed.get("OPENAI_BASE_URL").map(String::as_str),
            Some("https://api.example.com/v1?a=1&b=2")
        );
        assert_eq!(parsed.get("SIMPLE").map(String::as_str), Some("value"));

        let formatted = format_env_lines(&parsed);
        assert_eq!(parse_env_lines(&formatted), parsed);
    }

    #[test]
    fn slugify_agent_id_normalizes_display_name_and_fallbacks() {
        assert_eq!(
            slugify_agent_id("Claude Code ACP", "npx"),
            "claude-code-acp"
        );
        assert_eq!(slugify_agent_id("  ", "/opt/bin/codex"), "opt-bin-codex");
        assert_eq!(slugify_agent_id("中文助手", ""), "custom-agent");
    }
}
