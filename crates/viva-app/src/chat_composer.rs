//! Persistent multi-turn editing assistant session bridge and `ChatComposerState`.

use anyhow::{Result, anyhow};
use gpui::Context;
use rust_i18n::t;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use viva_acp::{
    AcpAgentDescriptor, AcpCancelHandle, AcpConfigOption, AcpPersistentSession, AcpPromptResult,
    AcpSessionConfig, AcpSteerProtocol, AcpStreamEvent, AcpStudioClient, AcpTurnResult,
    PermissionMode,
};

use crate::workbench::VivaWorkbench;

/// Resolves the `viva` CLI binary used to inject Viva's embedded `viva mcp` tool server into
/// external ACP agents.
///
/// Probe order:
/// 1. Sibling `viva` binary next to the running `viva-app` executable
/// 2. Workspace `target/release/viva` or `target/debug/viva` (relative to cwd or exe ancestors)
/// 3. `PATH` lookup (equivalent to `which viva`)
/// 4. `~/.cargo/bin/viva` fallback for Finder-launched macOS GUI bundles
pub fn resolve_viva_cli_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let path_env = std::env::var_os("PATH");
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_viva_cli_binary_with_env(
        exe.as_deref(),
        cwd.as_deref(),
        path_env.as_deref(),
        home.as_deref(),
    )
}

pub(crate) fn resolve_viva_cli_binary_with_env(
    current_exe: Option<&Path>,
    cwd: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    // 1. Sibling next to `viva-app`
    if let Some(exe) = current_exe
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("viva");
        if sibling.is_file() {
            return Some(sibling);
        }
    }

    // 2. Cargo build directories relative to cwd or executable ancestors
    let mut base_roots: Vec<&Path> = Vec::new();
    if let Some(c) = cwd {
        base_roots.push(c);
    }
    if let Some(exe) = current_exe {
        for anc in exe.ancestors().take(4) {
            base_roots.push(anc);
        }
    }
    for root in base_roots {
        for rel in ["target/release/viva", "target/debug/viva"] {
            let cand = root.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    // 3. Standard `PATH` lookup (`which viva`)
    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            let cand = dir.join("viva");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    // 4. `~/.cargo/bin/viva` fallback when launched from macOS Finder with minimal PATH
    if let Some(home) = home_dir {
        let cargo_bin = home.join(".cargo").join("bin").join("viva");
        if cargo_bin.is_file() {
            return Some(cargo_bin);
        }
    }

    None
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatMessageRole {
    #[default]
    System,
    User,
    Assistant,
    Tool,
    Thought,
}

fn default_repeat_one() -> usize {
    1
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatMessageMeta {
    #[default]
    None,
    User {
        agent_id: String,
    },
    Assistant {
        agent_name: String,
        agent_version: Option<String>,
        turn_no: Option<usize>,
        stop_reason: Option<String>,
        cancelled: bool,
    },
    Tool {
        tool_call_id: String,
        #[serde(default)]
        kind: Option<String>,
        #[serde(default)]
        status: String,
        #[serde(default)]
        locations: Vec<String>,
        #[serde(default = "default_repeat_one")]
        repeat_count: usize,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: usize,
    pub role: ChatMessageRole,
    #[serde(default)]
    pub header: String,
    pub body: String,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub meta: ChatMessageMeta,
}

/// Standalone message entry owned by the read-only Quick Chat panel (strictly isolated from
/// the main conversation thread and timeline revision state).
#[derive(Debug, Clone, PartialEq)]
pub struct QuickChatMessage {
    pub id: usize,
    pub is_user: bool,
    pub text: String,
    pub frame_sec: Option<f64>,
}

impl ChatMessage {
    /// Computes a creator-friendly localized role header dynamically using the active locale,
    /// avoiding stale cached strings when the user switches languages at runtime.
    pub fn localized_header(&self) -> String {
        let locale = rust_i18n::locale();
        self.localized_header_for_locale(&locale)
    }

    /// Computes the localized role header for an explicit BCP-47 locale tag (`"en"` / `"zh-CN"`).
    pub fn localized_header_for_locale(&self, locale: &str) -> String {
        match self.role {
            ChatMessageRole::System => t!("chat.thread.system", locale = locale).into_owned(),
            ChatMessageRole::User => t!("chat.thread.you", locale = locale).into_owned(),
            ChatMessageRole::Tool => t!("chat.thread.tool_activity", locale = locale).into_owned(),
            ChatMessageRole::Thought => {
                t!("chat.thread.thought_title", locale = locale).into_owned()
            }
            ChatMessageRole::Assistant => match &self.meta {
                ChatMessageMeta::Assistant {
                    agent_name,
                    agent_version,
                    turn_no,
                    stop_reason,
                    cancelled,
                } => {
                    let display = if agent_name.trim().is_empty() {
                        t!("chat.header.title", locale = locale).into_owned()
                    } else if let Some(ver) = agent_version.as_deref().filter(|v| !v.is_empty()) {
                        format!("{agent_name} v{ver}")
                    } else {
                        agent_name.clone()
                    };

                    if self.streaming {
                        t!(
                            "chat.thread.streaming_header",
                            locale = locale,
                            name = display.as_str()
                        )
                        .into_owned()
                    } else if let Some(turn) = turn_no {
                        if *cancelled {
                            let status = t!("chat.thread.stopped", locale = locale).into_owned();
                            t!(
                                "chat.thread.turn_header_status",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn,
                                status = status.as_str()
                            )
                            .into_owned()
                        } else if let Some(reason) = stop_reason
                            .as_deref()
                            .filter(|r| !r.is_empty() && *r != "end_turn")
                        {
                            t!(
                                "chat.thread.turn_header_status",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn,
                                status = reason
                            )
                            .into_owned()
                        } else {
                            t!(
                                "chat.thread.turn_header",
                                locale = locale,
                                name = display.as_str(),
                                turn = *turn
                            )
                            .into_owned()
                        }
                    } else if let Some(reason) = stop_reason
                        .as_deref()
                        .filter(|r| !r.is_empty() && *r != "end_turn")
                    {
                        format!("{display} · {reason}")
                    } else {
                        display
                    }
                }
                _ => {
                    let title = t!("chat.header.title", locale = locale).into_owned();
                    if self.streaming {
                        t!(
                            "chat.thread.streaming_header",
                            locale = locale,
                            name = title.as_str()
                        )
                        .into_owned()
                    } else {
                        title
                    }
                }
            },
        }
    }
}

fn is_progress_to_completion_pair(prev: &str, next: &str) -> bool {
    let prev_t = prev.trim();
    let next_t = next.trim();
    const PAIRS: &[(&str, &str)] = &[
        ("Getting ", "Got "),
        ("Reading ", "Read "),
        ("Listing ", "Listed "),
        ("Searching ", "Searched "),
        ("Running ", "Ran "),
        ("Checking ", "Checked "),
    ];
    for &(prog, done) in PAIRS {
        if let Some(prev_rest) = prev_t.strip_prefix(prog)
            && let Some(next_rest) = next_t.strip_prefix(done)
            && prev_rest.trim().trim_end_matches(['.', '…'])
                == next_rest.trim().trim_end_matches(['.', '…'])
        {
            return true;
        }
    }
    const BARE_PAIRS: &[(&str, &str)] = &[
        ("Getting", "Got"),
        ("Reading", "Read"),
        ("Listing", "Listed"),
        ("Searching", "Searched"),
        ("Running", "Ran"),
        ("Checking", "Checked"),
    ];
    BARE_PAIRS
        .iter()
        .any(|&(prog, done)| prev_t == prog && next_t == done)
}

fn locations_compatible(existing: &[String], incoming: &[String]) -> bool {
    existing.is_empty() || incoming.is_empty() || existing == incoming
}

fn merge_unique_locations(existing: &mut Vec<String>, incoming: Vec<String>) {
    for loc in incoming {
        if !loc.trim().is_empty() && !existing.contains(&loc) {
            existing.push(loc);
        }
    }
}

fn is_meaningful_tool_title(title: &str) -> bool {
    let trimmed = title.trim();
    !trimmed.is_empty() && trimmed != "tool_call"
}

fn normalized_loaded_tool_status(status: &str) -> String {
    let trimmed = status.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "in_progress" | "updated" | "pending" | "running"
        )
    {
        "completed".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalizes persisted chat messages on load by coalescing consecutive duplicate or
/// progress-to-completion `ChatMessageRole::Tool` rows (e.g. legacy 39× `"Running"`,
/// 12× `"Matching"`, or `"Getting X"` -> `"Got X"`) into single deduplicated `Tool` entries
/// carrying [`ChatMessageMeta::Tool`].
pub fn normalize_loaded_messages(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());

    for mut msg in messages {
        // Drop orphaned empty streaming placeholders left behind when the app closed before any
        // token or error arrived for a newly dispatched turn.
        if msg.role == ChatMessageRole::Assistant
            && msg.body.trim().is_empty()
            && matches!(
                &msg.meta,
                ChatMessageMeta::Assistant {
                    turn_no: None,
                    stop_reason: None,
                    cancelled: false,
                    ..
                } | ChatMessageMeta::None
            )
        {
            continue;
        }
        if msg.role != ChatMessageRole::Tool {
            out.push(msg);
            continue;
        }

        let (tc_id, kind, status, locations, count) = match std::mem::take(&mut msg.meta) {
            ChatMessageMeta::Tool {
                tool_call_id,
                kind,
                status,
                locations,
                repeat_count,
            } => (
                tool_call_id,
                kind,
                normalized_loaded_tool_status(&status),
                locations,
                repeat_count.max(1),
            ),
            _ => (
                String::new(),
                None,
                "completed".to_string(),
                Vec::new(),
                1_usize,
            ),
        };

        // 1. Deduplicate by matching `tool_call_id` within the same turn.
        if !tc_id.is_empty() {
            let turn_start = out
                .iter()
                .rposition(|m| m.role == ChatMessageRole::User)
                .map_or(0, |i| i + 1);
            if let Some(existing) = out[turn_start..].iter_mut().rev().find(|m| {
                m.role == ChatMessageRole::Tool
                    && matches!(
                        &m.meta,
                        ChatMessageMeta::Tool { tool_call_id, .. } if tool_call_id == &tc_id
                    )
            }) {
                if is_meaningful_tool_title(&msg.body) {
                    existing.body = msg.body;
                }
                if let ChatMessageMeta::Tool {
                    kind: ex_kind,
                    status: ex_status,
                    locations: ex_locs,
                    repeat_count,
                    ..
                } = &mut existing.meta
                {
                    if kind.is_some() {
                        *ex_kind = kind;
                    }
                    *ex_status = status;
                    merge_unique_locations(ex_locs, locations);
                    *repeat_count = repeat_count.saturating_add(count);
                }
                continue;
            }
        }

        // 2. Coalesce consecutive duplicate titles or progress -> completion pairs.
        if let Some(prev) = out.last_mut()
            && prev.role == ChatMessageRole::Tool
        {
            let prev_locs = match &prev.meta {
                ChatMessageMeta::Tool { locations, .. } => locations.as_slice(),
                _ => &[],
            };
            let same_title = !msg.body.trim().is_empty()
                && prev.body.trim() == msg.body.trim()
                && locations_compatible(prev_locs, &locations);
            let is_pair = is_progress_to_completion_pair(&prev.body, &msg.body);
            if same_title || is_pair {
                if is_meaningful_tool_title(&msg.body) {
                    prev.body = msg.body;
                }
                match &mut prev.meta {
                    ChatMessageMeta::Tool {
                        tool_call_id: ex_id,
                        kind: ex_kind,
                        status: ex_status,
                        locations: ex_locs,
                        repeat_count,
                    } => {
                        if !tc_id.is_empty() {
                            *ex_id = tc_id;
                        }
                        if kind.is_some() {
                            *ex_kind = kind;
                        }
                        *ex_status = status;
                        merge_unique_locations(ex_locs, locations);
                        *repeat_count = repeat_count.saturating_add(count);
                    }
                    _ => {
                        prev.meta = ChatMessageMeta::Tool {
                            tool_call_id: tc_id,
                            kind,
                            status,
                            locations,
                            repeat_count: count.saturating_add(1),
                        };
                    }
                }
                continue;
            }
        }

        msg.meta = ChatMessageMeta::Tool {
            tool_call_id: tc_id,
            kind,
            status,
            locations,
            repeat_count: count,
        };
        out.push(msg);
    }

    out
}

#[derive(Debug, Clone)]
pub struct ChatComposerState {
    pub messages: Vec<ChatMessage>,
    pub active_stream_msg_id: Option<usize>,
    pub live_tool_activities: Vec<String>,
    current_turn_agent: Option<(String, Option<String>)>,
    current_turn_assistant_ids: Vec<usize>,
    current_turn_start_idx: Option<usize>,
    next_msg_id: usize,
}

impl ChatComposerState {
    pub fn new(initial_notes: Vec<String>) -> Self {
        let mut state = Self {
            messages: Vec::new(),
            active_stream_msg_id: None,
            live_tool_activities: Vec::new(),
            current_turn_agent: None,
            current_turn_assistant_ids: Vec::new(),
            current_turn_start_idx: None,
            next_msg_id: 1,
        };
        for note in initial_notes {
            state.push_system(note);
        }
        state
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_msg_id;
        self.next_msg_id += 1;
        id
    }

    #[allow(dead_code)]
    pub fn clear_messages(&mut self) {
        if let Some(active_id) = self.active_stream_msg_id {
            self.messages.retain(|m| m.id == active_id);
            self.current_turn_assistant_ids
                .retain(|&id| id == active_id);
            self.current_turn_start_idx = Some(0);
        } else {
            self.messages.clear();
            self.current_turn_agent = None;
            self.current_turn_assistant_ids.clear();
            self.current_turn_start_idx = None;
        }
        self.live_tool_activities.clear();
    }

    pub fn replace_messages(&mut self, messages: Vec<ChatMessage>) {
        let raw_max_id = messages.iter().map(|m| m.id).max().unwrap_or(0);
        let mut messages = normalize_loaded_messages(messages);
        let norm_max_id = messages.iter().map(|m| m.id).max().unwrap_or(0);
        self.next_msg_id = raw_max_id.max(norm_max_id) + 1;
        self.active_stream_msg_id = None;
        self.live_tool_activities.clear();
        self.current_turn_agent = None;
        self.current_turn_assistant_ids.clear();
        self.current_turn_start_idx = None;
        for msg in &mut messages {
            msg.header = msg.localized_header();
        }
        self.messages = messages;
    }

    fn active_turn_start_idx(&self) -> usize {
        self.current_turn_start_idx
            .map(|idx| idx.min(self.messages.len()))
            .unwrap_or_else(|| {
                self.messages
                    .iter()
                    .rposition(|m| m.role == ChatMessageRole::User)
                    .map_or(0, |idx| idx + 1)
            })
    }

    /// Returns the message ID of the last `Assistant` message in the current/most-recent turn,
    /// used to anchor `ChangeCard` entries to the final turn response.
    pub fn last_turn_assistant_msg_id(&self) -> Option<usize> {
        let turn_start = self.active_turn_start_idx();
        self.messages[turn_start..]
            .iter()
            .rev()
            .find(|m| m.role == ChatMessageRole::Assistant)
            .map(|m| m.id)
    }

    pub fn push_system(&mut self, body: impl Into<String>) {
        let id = self.alloc_id();
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::System,
            header: String::new(),
            body: body.into(),
            streaming: false,
            meta: ChatMessageMeta::None,
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn push_user(&mut self, agent_id: &str, prompt: &str) {
        let id = self.alloc_id();
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::User,
            header: String::new(),
            body: prompt.to_string(),
            streaming: false,
            meta: ChatMessageMeta::User {
                agent_id: agent_id.to_string(),
            },
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn begin_assistant_stream(&mut self, agent_display: &str) {
        let id = self.alloc_id();
        self.live_tool_activities.clear();
        self.current_turn_agent = Some((agent_display.to_string(), None));
        self.current_turn_assistant_ids.clear();
        self.current_turn_assistant_ids.push(id);
        self.current_turn_start_idx = Some(self.messages.len());
        self.active_stream_msg_id = Some(id);
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::Assistant,
            header: String::new(),
            body: String::new(),
            streaming: true,
            meta: ChatMessageMeta::Assistant {
                agent_name: agent_display.to_string(),
                agent_version: None,
                turn_no: None,
                stop_reason: None,
                cancelled: false,
            },
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    /// Records a user message injected mid-turn via protocol-native lossless steering
    /// (`_session/steering` or `_meta.fx.steering`), chronologically sealing any preceding
    /// streaming thought or assistant text segment without terminating the active turn.
    pub fn push_in_flight_user_steer(&mut self, agent_id: &str, prompt: &str) {
        self.close_trailing_thought();
        self.seal_or_drop_active_assistant_segment();
        self.push_user(agent_id, prompt);
    }

    fn close_trailing_thought(&mut self) {
        if let Some(last) = self.messages.last_mut()
            && last.role == ChatMessageRole::Thought
            && last.streaming
        {
            last.streaming = false;
            last.header = last.localized_header();
        }
    }

    fn close_all_turn_thoughts(&mut self) {
        let turn_start = self.active_turn_start_idx();
        for msg in &mut self.messages[turn_start..] {
            if msg.role == ChatMessageRole::Thought && msg.streaming {
                msg.streaming = false;
                msg.header = msg.localized_header();
            }
        }
    }

    /// Before inserting a tool call or thought block:
    /// - If `active_stream_msg_id` points to an empty `Assistant` placeholder, remove it so
    ///   tools/thoughts running before any text appear chronologically first.
    /// - If `active_stream_msg_id` points to a non-empty `Assistant` segment, finalize it so
    ///   subsequent `TextDelta` chunks start a new chronological segment below the tool group.
    fn seal_or_drop_active_assistant_segment(&mut self) {
        let Some(active_id) = self.active_stream_msg_id else {
            return;
        };
        let Some(pos) = self.messages.iter().position(|m| m.id == active_id) else {
            self.active_stream_msg_id = None;
            return;
        };
        if self.messages[pos].role != ChatMessageRole::Assistant {
            self.active_stream_msg_id = None;
            return;
        }
        if self.messages[pos].body.is_empty() {
            self.messages.remove(pos);
            self.current_turn_assistant_ids
                .retain(|&id| id != active_id);
            self.active_stream_msg_id = None;
        } else {
            self.messages[pos].streaming = false;
            self.messages[pos].header = self.messages[pos].localized_header();
            self.active_stream_msg_id = None;
        }
    }

    fn record_tool_event(
        &mut self,
        tool_call_id: String,
        title: String,
        kind: Option<String>,
        status: String,
        locations: Vec<String>,
    ) {
        self.close_trailing_thought();
        self.seal_or_drop_active_assistant_segment();

        if !title.trim().is_empty()
            && self.live_tool_activities.last().map(String::as_str) != Some(title.as_str())
        {
            self.live_tool_activities.push(title.clone());
        }

        // 1. In-place deduplication by `tool_call_id` within the current turn (including across
        //    mid-turn lossless steered `User` bubbles so pre-steer running tools still complete in-place).
        if !tool_call_id.is_empty() {
            let turn_start = self.active_turn_start_idx();
            if let Some(existing) = self.messages[turn_start..].iter_mut().rev().find(|m| {
                m.role == ChatMessageRole::Tool
                    && matches!(
                        &m.meta,
                        ChatMessageMeta::Tool {
                            tool_call_id: existing_id,
                            ..
                        } if existing_id == &tool_call_id
                    )
            }) {
                if is_meaningful_tool_title(&title) {
                    existing.body = title;
                }
                if let ChatMessageMeta::Tool {
                    kind: ex_kind,
                    status: ex_status,
                    locations: ex_locs,
                    repeat_count,
                    ..
                } = &mut existing.meta
                {
                    if kind.is_some() {
                        *ex_kind = kind;
                    }
                    if !status.is_empty() {
                        *ex_status = status;
                    }
                    merge_unique_locations(ex_locs, locations);
                    *repeat_count = repeat_count.saturating_add(1);
                }
                existing.header = existing.localized_header();
                return;
            }
        }

        // 2. Coalesce consecutive identical titles (compatible locations) or progress->completion pair.
        if let Some(prev) = self.messages.last_mut()
            && prev.role == ChatMessageRole::Tool
        {
            let prev_locs = match &prev.meta {
                ChatMessageMeta::Tool { locations, .. } => locations.as_slice(),
                _ => &[],
            };
            let same_title = !title.trim().is_empty()
                && prev.body.trim() == title.trim()
                && locations_compatible(prev_locs, &locations);
            let is_pair = is_progress_to_completion_pair(&prev.body, &title);
            if same_title || is_pair {
                if is_meaningful_tool_title(&title) {
                    prev.body = title;
                }
                match &mut prev.meta {
                    ChatMessageMeta::Tool {
                        tool_call_id: ex_id,
                        kind: ex_kind,
                        status: ex_status,
                        locations: ex_locs,
                        repeat_count,
                    } => {
                        if !tool_call_id.is_empty() {
                            *ex_id = tool_call_id;
                        }
                        if kind.is_some() {
                            *ex_kind = kind;
                        }
                        if !status.is_empty() {
                            *ex_status = status;
                        }
                        merge_unique_locations(ex_locs, locations);
                        *repeat_count = repeat_count.saturating_add(1);
                    }
                    _ => {
                        prev.meta = ChatMessageMeta::Tool {
                            tool_call_id,
                            kind,
                            status,
                            locations,
                            repeat_count: 2,
                        };
                    }
                }
                prev.header = prev.localized_header();
                return;
            }
        }

        // 3. Otherwise push a new Tool message.
        let id = self.alloc_id();
        let body = if title.trim().is_empty() {
            "tool_call".to_string()
        } else {
            title
        };
        let mut msg = ChatMessage {
            id,
            role: ChatMessageRole::Tool,
            header: String::new(),
            body,
            streaming: false,
            meta: ChatMessageMeta::Tool {
                tool_call_id,
                kind,
                status,
                locations,
                repeat_count: 1,
            },
        };
        msg.header = msg.localized_header();
        self.messages.push(msg);
    }

    pub fn apply_stream_event(&mut self, ev: AcpStreamEvent) {
        match ev {
            AcpStreamEvent::AgentConnected { name, version } => {
                self.current_turn_agent = Some((name.clone(), Some(version.clone())));
                let active_id = self.active_stream_msg_id;
                for msg in &mut self.messages {
                    let in_turn = self.current_turn_assistant_ids.contains(&msg.id)
                        || active_id == Some(msg.id);
                    if in_turn && msg.role == ChatMessageRole::Assistant {
                        let (turn_no, stop_reason, cancelled) = match &msg.meta {
                            ChatMessageMeta::Assistant {
                                turn_no,
                                stop_reason,
                                cancelled,
                                ..
                            } => (*turn_no, stop_reason.clone(), *cancelled),
                            _ => (None, None, false),
                        };
                        msg.meta = ChatMessageMeta::Assistant {
                            agent_name: name.clone(),
                            agent_version: Some(version.clone()),
                            turn_no,
                            stop_reason,
                            cancelled,
                        };
                        msg.header = msg.localized_header();
                    }
                }
            }
            AcpStreamEvent::SessionStarted { session_id } => {
                self.live_tool_activities.push(
                    t!("chat.thread.session_connected", id = session_id.as_str()).into_owned(),
                );
            }
            AcpStreamEvent::ConfigOptionsUpdated(_) => {}
            AcpStreamEvent::ThoughtDelta(chunk) => {
                if chunk.is_empty() {
                    return;
                }
                self.seal_or_drop_active_assistant_segment();
                if let Some(last) = self.messages.last_mut()
                    && last.role == ChatMessageRole::Thought
                    && last.streaming
                {
                    last.body.push_str(&chunk);
                } else {
                    let id = self.alloc_id();
                    let mut msg = ChatMessage {
                        id,
                        role: ChatMessageRole::Thought,
                        header: String::new(),
                        body: chunk,
                        streaming: true,
                        meta: ChatMessageMeta::None,
                    };
                    msg.header = msg.localized_header();
                    self.messages.push(msg);
                }
            }
            AcpStreamEvent::TextDelta(chunk) => {
                self.close_trailing_thought();
                if let Some(active_id) = self.active_stream_msg_id
                    && self.messages.last().map(|m| m.id) == Some(active_id)
                {
                    if let Some(last) = self.messages.last_mut() {
                        last.body.push_str(&chunk);
                    }
                } else {
                    let id = self.alloc_id();
                    let (agent_name, agent_version) = self
                        .current_turn_agent
                        .clone()
                        .unwrap_or_else(|| (String::new(), None));
                    let mut msg = ChatMessage {
                        id,
                        role: ChatMessageRole::Assistant,
                        header: String::new(),
                        body: chunk,
                        streaming: true,
                        meta: ChatMessageMeta::Assistant {
                            agent_name,
                            agent_version,
                            turn_no: None,
                            stop_reason: None,
                            cancelled: false,
                        },
                    };
                    msg.header = msg.localized_header();
                    self.messages.push(msg);
                    self.current_turn_assistant_ids.push(id);
                    self.active_stream_msg_id = Some(id);
                }
            }
            AcpStreamEvent::ToolActivity(activity) => {
                self.record_tool_event(
                    String::new(),
                    activity,
                    None,
                    "completed".to_string(),
                    Vec::new(),
                );
            }
            AcpStreamEvent::ToolCallUpdated {
                tool_call_id,
                title,
                kind,
                status,
                locations,
            } => {
                self.record_tool_event(tool_call_id, title, kind, status, locations);
            }
        }
    }

    fn finalize_turn_assistant_segments(
        &mut self,
        agent_name: &str,
        agent_version: &str,
        turn_no: Option<usize>,
        stop_reason: &str,
        reply_text: &str,
        cancelled: bool,
    ) {
        self.close_all_turn_thoughts();

        let mut turn_ids = self.current_turn_assistant_ids.clone();
        if let Some(active_id) = self.active_stream_msg_id
            && !turn_ids.contains(&active_id)
        {
            turn_ids.push(active_id);
        }
        turn_ids.retain(|id| {
            self.messages
                .iter()
                .any(|m| m.id == *id && m.role == ChatMessageRole::Assistant)
        });

        let stopped_marker = t!("chat.thread.stopped_marker").into_owned();
        let any_non_empty = turn_ids.iter().any(|id| {
            self.messages
                .iter()
                .find(|m| m.id == *id)
                .is_some_and(|m| !m.body.trim().is_empty())
        });

        if let Some(&last_id) = turn_ids.last() {
            for &seg_id in &turn_ids {
                if let Some(msg) = self.messages.iter_mut().find(|m| m.id == seg_id) {
                    let is_last = seg_id == last_id;
                    msg.meta = ChatMessageMeta::Assistant {
                        agent_name: agent_name.to_string(),
                        agent_version: Some(agent_version.to_string()),
                        turn_no: if is_last { turn_no } else { None },
                        stop_reason: if is_last {
                            Some(stop_reason.to_string())
                        } else {
                            None
                        },
                        cancelled: is_last && cancelled,
                    };
                    if is_last {
                        if !any_non_empty {
                            if !reply_text.trim().is_empty() {
                                msg.body = reply_text.to_string();
                            } else if cancelled {
                                msg.body = stopped_marker.clone();
                            }
                        } else if cancelled {
                            msg.body.push('\n');
                            msg.body.push_str(&stopped_marker);
                        }
                    }
                    msg.streaming = false;
                    msg.header = msg.localized_header();
                }
            }
        } else if !reply_text.trim().is_empty() || cancelled {
            let id = self.alloc_id();
            let mut msg = ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: if reply_text.trim().is_empty() && cancelled {
                    stopped_marker
                } else {
                    reply_text.to_string()
                },
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: agent_name.to_string(),
                    agent_version: Some(agent_version.to_string()),
                    turn_no,
                    stop_reason: Some(stop_reason.to_string()),
                    cancelled,
                },
            };
            msg.header = msg.localized_header();
            self.messages.push(msg);
        }

        self.active_stream_msg_id = None;
        self.current_turn_agent = None;
        self.current_turn_assistant_ids.clear();
        self.current_turn_start_idx = None;
    }

    #[allow(dead_code)]
    pub fn finish_assistant_stream(&mut self, rep: &AcpPromptResult) {
        self.finalize_turn_assistant_segments(
            &rep.agent_name,
            &rep.agent_version,
            None,
            &rep.stop_reason,
            &rep.reply_text,
            false,
        );
    }

    pub fn finish_assistant_turn(&mut self, rep: &AcpTurnResult) {
        self.finalize_turn_assistant_segments(
            &rep.agent_name,
            &rep.agent_version,
            Some(rep.turn_index + 1),
            &rep.stop_reason,
            &rep.reply_text,
            rep.cancelled,
        );
    }

    pub fn fail_assistant_stream(&mut self, err: &str) {
        self.close_all_turn_thoughts();
        for &seg_id in &self.current_turn_assistant_ids {
            if Some(seg_id) != self.active_stream_msg_id
                && let Some(msg) = self.messages.iter_mut().find(|m| m.id == seg_id)
            {
                msg.streaming = false;
                msg.header = msg.localized_header();
            }
        }
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.streaming = false;
            msg.header = msg.localized_header();
            if msg.body.is_empty() {
                msg.body = t!("chat.thread.error_prefix", error = err).into_owned();
            } else {
                msg.body.push('\n');
                msg.body
                    .push_str(&t!("chat.thread.error_inline", error = err));
            }
        } else {
            self.push_system(t!("chat.thread.error_prefix", error = err).into_owned());
        }
        self.active_stream_msg_id = None;
        self.current_turn_agent = None;
        self.current_turn_assistant_ids.clear();
        self.current_turn_start_idx = None;
    }

    fn active_stream_msg_mut(&mut self) -> Option<&mut ChatMessage> {
        let active_id = self.active_stream_msg_id?;
        self.messages.iter_mut().find(|m| m.id == active_id)
    }
}

/// Cloneable pre-session abort handle enabling immediate `[Stop]` / steering cancellation
/// while `AcpPersistentSession::connect_with_events` is still performing its initial handshake.
#[derive(Clone, Default)]
pub struct AcpConnectAbortHandle {
    aborted: std::sync::Arc<std::sync::atomic::AtomicBool>,
    notify: std::sync::Arc<tokio::sync::Notify>,
}

impl AcpConnectAbortHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn abort(&self) {
        self.aborted
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub async fn waited(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_aborted() {
            return;
        }
        notified.await;
    }
}

/// Channels returned for a dispatched turn on [`PersistentAcpBridge`].
pub struct AcpTurnChannels {
    pub event_rx: tokio::sync::mpsc::UnboundedReceiver<AcpStreamEvent>,
    pub cancel_handle_rx: tokio::sync::oneshot::Receiver<AcpCancelHandle>,
    pub result_rx: tokio::sync::oneshot::Receiver<Result<AcpTurnResult>>,
    pub connect_abort: AcpConnectAbortHandle,
}

/// Request payload dispatched to the background persistent ACP session worker.
pub struct AcpTurnDispatch {
    pub agent: AcpAgentDescriptor,
    pub project_root: PathBuf,
    pub viva_cli: Option<PathBuf>,
    pub prompt: String,
    pub permission_mode: PermissionMode,
    pub local_session_id: String,
    pub resume_remote_session_id: Option<String>,
    pub history_preamble: Option<String>,
    pub saved_overrides: Vec<(String, String)>,
    pub pending_config_updates: Vec<(String, String)>,
    pub event_tx: tokio::sync::mpsc::UnboundedSender<AcpStreamEvent>,
    pub cancel_handle_tx: tokio::sync::oneshot::Sender<AcpCancelHandle>,
    pub result_tx: tokio::sync::oneshot::Sender<Result<AcpTurnResult>>,
    pub connect_abort: AcpConnectAbortHandle,
}

/// Oneshot sender/receiver pair carrying `(session_id, config_options, steer_protocol)` from the ACP worker.
pub type AcpConfigResultTx =
    tokio::sync::oneshot::Sender<Result<(String, Vec<AcpConfigOption>, AcpSteerProtocol)>>;
pub type AcpConfigResultRx =
    tokio::sync::oneshot::Receiver<Result<(String, Vec<AcpConfigOption>, AcpSteerProtocol)>>;

/// Request payload for pre-warming an ACP session's available model/config options.
pub struct AcpWarmConfigRequest {
    pub agent: AcpAgentDescriptor,
    pub project_root: PathBuf,
    pub viva_cli: Option<PathBuf>,
    pub permission_mode: PermissionMode,
    pub local_session_id: String,
    pub resume_remote_session_id: Option<String>,
    pub history_preamble: Option<String>,
    pub saved_overrides: Vec<(String, String)>,
    pub result_tx: AcpConfigResultTx,
}

/// Request payload for updating a single ACP session config option (model, provider, effort).
pub struct AcpSetConfigRequest {
    pub agent: AcpAgentDescriptor,
    pub project_root: PathBuf,
    pub viva_cli: Option<PathBuf>,
    pub permission_mode: PermissionMode,
    pub local_session_id: String,
    pub resume_remote_session_id: Option<String>,
    pub history_preamble: Option<String>,
    pub saved_overrides: Vec<(String, String)>,
    pub config_id: String,
    pub value: String,
    pub result_tx: AcpConfigResultTx,
}

enum AcpWorkerCommand {
    Prompt(Box<AcpTurnDispatch>),
    WarmConfig(Box<AcpWarmConfigRequest>),
    SetConfigOption(Box<AcpSetConfigRequest>),
    Reset {
        done_tx: Option<tokio::sync::oneshot::Sender<()>>,
    },
    Shutdown,
}

struct LivePersistentSession {
    local_session_id: String,
    agent_id: String,
    project_root: PathBuf,
    session: AcpPersistentSession,
}

async fn apply_saved_overrides_best_effort(
    session: &mut AcpPersistentSession,
    saved_overrides: &[(String, String)],
    skip_config_id: Option<&str>,
) {
    for (cfg_id, val) in saved_overrides {
        if skip_config_id == Some(cfg_id.as_str()) {
            continue;
        }
        let should_apply = session.config_options().iter().any(|opt| {
            opt.id == *cfg_id
                && opt.current_value != *val
                && opt.options.iter().any(|choice| choice.value == *val)
        });
        if should_apply && let Err(err) = session.set_config_option(cfg_id, val).await {
            tracing::debug!(
                config_id = %cfg_id,
                value = %val,
                error = %err,
                "Skipped applying saved ACP config override"
            );
        }
    }
}

/// Background worker owning a dedicated `tokio` runtime thread that keeps one
/// [`AcpPersistentSession`] alive across multiple `prompt_turn` invocations for `(agent.id, project_root)`.
pub struct PersistentAcpBridge {
    cmd_tx: tokio::sync::mpsc::UnboundedSender<AcpWorkerCommand>,
    rt_handle: tokio::runtime::Handle,
    worker_thread: Option<JoinHandle<()>>,
}

impl PersistentAcpBridge {
    pub fn new() -> Self {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel::<AcpWorkerCommand>();
        let (handle_tx, handle_rx) = std::sync::mpsc::channel::<tokio::runtime::Handle>();

        let worker_thread = std::thread::Builder::new()
            .name("viva-acp-session-worker".to_string())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("Failed to build persistent ACP tokio runtime");
                let _ = handle_tx.send(rt.handle().clone());

                rt.block_on(async move {
                    let mut live: Option<LivePersistentSession> = None;

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            AcpWorkerCommand::Prompt(dispatch) => {
                                let needs_respawn = match live.as_mut() {
                                    Some(existing) => {
                                        existing.local_session_id != dispatch.local_session_id
                                            || existing.agent_id != dispatch.agent.id
                                            || existing.project_root != dispatch.project_root
                                            || existing.session.permission_mode()
                                                != dispatch.permission_mode
                                            || !existing.session.is_alive()
                                    }
                                    None => true,
                                };

                                if needs_respawn {
                                    let inherited_remote_sid = if let Some(mut old) = live.take() {
                                        let same_context = old.local_session_id
                                            == dispatch.local_session_id
                                            && old.agent_id == dispatch.agent.id
                                            && old.project_root == dispatch.project_root
                                            && !old.session.session_id().is_empty();
                                        let sid = same_context
                                            .then(|| old.session.session_id().to_string());
                                        let _ = old.session.shutdown().await;
                                        sid
                                    } else {
                                        None
                                    };
                                    let resume_sid = dispatch
                                        .resume_remote_session_id
                                        .clone()
                                        .or(inherited_remote_sid);
                                    let config = AcpSessionConfig::new(
                                        dispatch.agent.clone(),
                                        dispatch.project_root.clone(),
                                    )
                                    .with_viva_cli(dispatch.viva_cli.clone())
                                    .with_permission_mode(dispatch.permission_mode)
                                    .with_resume_session_id(resume_sid)
                                    .with_history_preamble(dispatch.history_preamble.clone());

                                    let ev_tx_connect = dispatch.event_tx.clone();
                                    let connect_fut =
                                        AcpPersistentSession::connect_with_events(config, |ev| {
                                            let _ = ev_tx_connect.send(ev);
                                        });
                                    let connect_outcome = tokio::select! {
                                        biased;
                                        _ = dispatch.connect_abort.waited() => None,
                                        res = connect_fut => Some(res),
                                    };
                                    match connect_outcome {
                                        None => {
                                            let _ = dispatch.result_tx.send(Ok(AcpTurnResult {
                                                turn_index: 0,
                                                agent_name: dispatch.agent.display_name.clone(),
                                                agent_version: String::new(),
                                                session_id: String::new(),
                                                reply_text: String::new(),
                                                stop_reason: "cancelled".to_string(),
                                                tool_calls: Vec::new(),
                                                permission_decisions: Vec::new(),
                                                cancelled: true,
                                                unconsumed_steers: Vec::new(),
                                            }));
                                            continue;
                                        }
                                        Some(Ok(mut session)) => {
                                            apply_saved_overrides_best_effort(
                                                &mut session,
                                                &dispatch.saved_overrides,
                                                None,
                                            )
                                            .await;
                                            let opts = session.config_options().to_vec();
                                            if !opts.is_empty() {
                                                let _ = dispatch.event_tx.send(
                                                    AcpStreamEvent::ConfigOptionsUpdated(opts),
                                                );
                                            }
                                            live = Some(LivePersistentSession {
                                                local_session_id: dispatch.local_session_id.clone(),
                                                agent_id: dispatch.agent.id.clone(),
                                                project_root: dispatch.project_root.clone(),
                                                session,
                                            });
                                        }
                                        Some(Err(err)) => {
                                            let _ = dispatch.result_tx.send(Err(err));
                                            continue;
                                        }
                                    }
                                } else if let Some(existing) = live.as_ref() {
                                    let _ =
                                        dispatch.event_tx.send(AcpStreamEvent::AgentConnected {
                                            name: existing.session.agent_name().to_string(),
                                            version: existing.session.agent_version().to_string(),
                                        });
                                    let opts = existing.session.config_options().to_vec();
                                    if !opts.is_empty() {
                                        let _ = dispatch
                                            .event_tx
                                            .send(AcpStreamEvent::ConfigOptionsUpdated(opts));
                                    }
                                }

                                let Some(active) = live.as_mut() else {
                                    let _ = dispatch.result_tx.send(Err(anyhow!(
                                        "{}",
                                        t!("chat.status.session_not_initialized")
                                    )));
                                    continue;
                                };

                                if dispatch.connect_abort.is_aborted() {
                                    let _ = dispatch.result_tx.send(Ok(AcpTurnResult {
                                        turn_index: 0,
                                        agent_name: active.session.agent_name().to_string(),
                                        agent_version: active.session.agent_version().to_string(),
                                        session_id: active.session.session_id().to_string(),
                                        reply_text: String::new(),
                                        stop_reason: "cancelled".to_string(),
                                        tool_calls: Vec::new(),
                                        permission_decisions: Vec::new(),
                                        cancelled: true,
                                        unconsumed_steers: Vec::new(),
                                    }));
                                    continue;
                                }

                                if !dispatch.pending_config_updates.is_empty() {
                                    apply_saved_overrides_best_effort(
                                        &mut active.session,
                                        &dispatch.pending_config_updates,
                                        None,
                                    )
                                    .await;
                                    let opts = active.session.config_options().to_vec();
                                    if !opts.is_empty() {
                                        let _ = dispatch
                                            .event_tx
                                            .send(AcpStreamEvent::ConfigOptionsUpdated(opts));
                                    }
                                }

                                active.session.set_permission_mode(dispatch.permission_mode);
                                let cancel_handle = active.session.cancel_handle();
                                let _ = dispatch.cancel_handle_tx.send(cancel_handle);

                                let ev_tx_turn = dispatch.event_tx.clone();
                                let turn_res = active
                                    .session
                                    .prompt_turn(&dispatch.prompt, |ev| {
                                        let _ = ev_tx_turn.send(ev);
                                    })
                                    .await;

                                // Preserve live healthy sessions across recoverable `-32000` errors
                                // (e.g. expired OAuth/provider auth), only evicting dead/poisoned ones.
                                if !active.session.is_alive()
                                    && let Some(mut dead) = live.take()
                                {
                                    let _ = dead.session.shutdown().await;
                                }

                                let _ = dispatch.result_tx.send(turn_res);
                            }
                            AcpWorkerCommand::WarmConfig(req) => {
                                let needs_respawn = match live.as_mut() {
                                    Some(existing) => {
                                        existing.local_session_id != req.local_session_id
                                            || existing.agent_id != req.agent.id
                                            || existing.project_root != req.project_root
                                            || existing.session.permission_mode()
                                                != req.permission_mode
                                            || !existing.session.is_alive()
                                    }
                                    None => true,
                                };

                                if needs_respawn {
                                    let inherited_remote_sid = if let Some(mut old) = live.take() {
                                        let same_context = old.local_session_id
                                            == req.local_session_id
                                            && old.agent_id == req.agent.id
                                            && old.project_root == req.project_root
                                            && !old.session.session_id().is_empty();
                                        let sid = same_context
                                            .then(|| old.session.session_id().to_string());
                                        let _ = old.session.shutdown().await;
                                        sid
                                    } else {
                                        None
                                    };
                                    let resume_sid = req
                                        .resume_remote_session_id
                                        .clone()
                                        .or(inherited_remote_sid);
                                    let config = AcpSessionConfig::new(
                                        req.agent.clone(),
                                        req.project_root.clone(),
                                    )
                                    .with_viva_cli(req.viva_cli.clone())
                                    .with_permission_mode(req.permission_mode)
                                    .with_resume_session_id(resume_sid)
                                    .with_history_preamble(req.history_preamble.clone());

                                    match AcpPersistentSession::connect_with_events(config, |_| {})
                                        .await
                                    {
                                        Ok(mut session) => {
                                            apply_saved_overrides_best_effort(
                                                &mut session,
                                                &req.saved_overrides,
                                                None,
                                            )
                                            .await;
                                            let sid = session.session_id().to_string();
                                            let opts = session.config_options().to_vec();
                                            let steer_proto = session.steer_protocol();
                                            live = Some(LivePersistentSession {
                                                local_session_id: req.local_session_id,
                                                agent_id: req.agent.id,
                                                project_root: req.project_root,
                                                session,
                                            });
                                            let _ =
                                                req.result_tx.send(Ok((sid, opts, steer_proto)));
                                        }
                                        Err(err) => {
                                            let _ = req.result_tx.send(Err(err));
                                        }
                                    }
                                } else if let Some(existing) = live.as_mut() {
                                    existing.session.set_permission_mode(req.permission_mode);
                                    let sid = existing.session.session_id().to_string();
                                    let opts = existing.session.config_options().to_vec();
                                    let steer_proto = existing.session.steer_protocol();
                                    let _ = req.result_tx.send(Ok((sid, opts, steer_proto)));
                                }
                            }
                            AcpWorkerCommand::SetConfigOption(req) => {
                                let needs_respawn = match live.as_mut() {
                                    Some(existing) => {
                                        existing.local_session_id != req.local_session_id
                                            || existing.agent_id != req.agent.id
                                            || existing.project_root != req.project_root
                                            || existing.session.permission_mode()
                                                != req.permission_mode
                                            || !existing.session.is_alive()
                                    }
                                    None => true,
                                };

                                if needs_respawn {
                                    let inherited_remote_sid = if let Some(mut old) = live.take() {
                                        let same_context = old.local_session_id
                                            == req.local_session_id
                                            && old.agent_id == req.agent.id
                                            && old.project_root == req.project_root
                                            && !old.session.session_id().is_empty();
                                        let sid = same_context
                                            .then(|| old.session.session_id().to_string());
                                        let _ = old.session.shutdown().await;
                                        sid
                                    } else {
                                        None
                                    };
                                    let resume_sid = req
                                        .resume_remote_session_id
                                        .clone()
                                        .or(inherited_remote_sid);
                                    let config = AcpSessionConfig::new(
                                        req.agent.clone(),
                                        req.project_root.clone(),
                                    )
                                    .with_viva_cli(req.viva_cli.clone())
                                    .with_permission_mode(req.permission_mode)
                                    .with_resume_session_id(resume_sid)
                                    .with_history_preamble(req.history_preamble.clone());

                                    match AcpPersistentSession::connect_with_events(config, |_| {})
                                        .await
                                    {
                                        Ok(mut session) => {
                                            apply_saved_overrides_best_effort(
                                                &mut session,
                                                &req.saved_overrides,
                                                Some(req.config_id.as_str()),
                                            )
                                            .await;
                                            live = Some(LivePersistentSession {
                                                local_session_id: req.local_session_id,
                                                agent_id: req.agent.id,
                                                project_root: req.project_root,
                                                session,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = req.result_tx.send(Err(err));
                                            continue;
                                        }
                                    }
                                }

                                let Some(active) = live.as_mut() else {
                                    let _ = req.result_tx.send(Err(anyhow!(
                                        "{}",
                                        t!("chat.status.session_not_initialized")
                                    )));
                                    continue;
                                };

                                active.session.set_permission_mode(req.permission_mode);
                                let set_res = active
                                    .session
                                    .set_config_option(&req.config_id, &req.value)
                                    .await;
                                let sid = active.session.session_id().to_string();
                                let steer_proto = active.session.steer_protocol();
                                if !active.session.is_alive()
                                    && let Some(mut dead) = live.take()
                                {
                                    let _ = dead.session.shutdown().await;
                                }
                                let _ = req
                                    .result_tx
                                    .send(set_res.map(|opts| (sid, opts, steer_proto)));
                            }
                            AcpWorkerCommand::Reset { done_tx } => {
                                if let Some(mut old) = live.take() {
                                    let _ = old.session.shutdown().await;
                                }
                                if let Some(tx) = done_tx {
                                    let _ = tx.send(());
                                }
                            }
                            AcpWorkerCommand::Shutdown => {
                                if let Some(mut old) = live.take() {
                                    let _ = old.session.shutdown().await;
                                }
                                break;
                            }
                        }
                    }
                });
            })
            .expect("Failed to spawn persistent ACP worker thread");

        let rt_handle = handle_rx
            .recv()
            .expect("Persistent ACP worker failed to initialize tokio runtime");

        Self {
            cmd_tx,
            rt_handle,
            worker_thread: Some(worker_thread),
        }
    }

    /// Dispatches a conversational turn to the persistent session worker.
    /// Returns channels for streaming events, the live [`AcpCancelHandle`], and the final turn result.
    #[allow(dead_code)]
    pub fn send_prompt(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
        permission_mode: PermissionMode,
    ) -> Result<AcpTurnChannels> {
        self.send_prompt_for_session(
            agent,
            project_root,
            viva_cli,
            prompt,
            permission_mode,
            "default".to_string(),
            None,
            None,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Dispatches a conversational turn bound to a specific local session ID, optionally resuming
    /// a remote ACP session via `session/load` or seeding a `<conversation_history>` preamble.
    #[allow(clippy::too_many_arguments)]
    pub fn send_prompt_for_session(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
        permission_mode: PermissionMode,
        local_session_id: String,
        resume_remote_session_id: Option<String>,
        history_preamble: Option<String>,
        saved_overrides: Vec<(String, String)>,
        pending_config_updates: Vec<(String, String)>,
    ) -> Result<AcpTurnChannels> {
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancel_handle_tx, cancel_handle_rx) = tokio::sync::oneshot::channel();
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        let connect_abort = AcpConnectAbortHandle::new();

        self.cmd_tx
            .send(AcpWorkerCommand::Prompt(Box::new(AcpTurnDispatch {
                agent,
                project_root,
                viva_cli,
                prompt,
                permission_mode,
                local_session_id,
                resume_remote_session_id,
                history_preamble,
                saved_overrides,
                pending_config_updates,
                event_tx,
                cancel_handle_tx,
                result_tx,
                connect_abort: connect_abort.clone(),
            })))
            .map_err(|_| anyhow!("{}", t!("chat.status.session_worker_closed")))?;

        Ok(AcpTurnChannels {
            event_rx,
            cancel_handle_rx,
            result_rx,
            connect_abort,
        })
    }

    /// Pre-warms the persistent ACP session and queries its advertised model/config options.
    #[allow(clippy::too_many_arguments)]
    pub fn warm_session_config(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        permission_mode: PermissionMode,
        local_session_id: String,
        resume_remote_session_id: Option<String>,
        history_preamble: Option<String>,
        saved_overrides: Vec<(String, String)>,
    ) -> Result<AcpConfigResultRx> {
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        self.cmd_tx
            .send(AcpWorkerCommand::WarmConfig(Box::new(
                AcpWarmConfigRequest {
                    agent,
                    project_root,
                    viva_cli,
                    permission_mode,
                    local_session_id,
                    resume_remote_session_id,
                    history_preamble,
                    saved_overrides,
                    result_tx,
                },
            )))
            .map_err(|_| anyhow!("{}", t!("chat.status.session_worker_closed")))?;
        Ok(result_rx)
    }

    /// Applies a single ACP `session/set_config_option` (or legacy `session/set_model`) change on
    /// the persistent session, returning the updated list of session config options.
    #[allow(clippy::too_many_arguments)]
    pub fn set_session_config_option(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        permission_mode: PermissionMode,
        local_session_id: String,
        resume_remote_session_id: Option<String>,
        history_preamble: Option<String>,
        saved_overrides: Vec<(String, String)>,
        config_id: String,
        value: String,
    ) -> Result<AcpConfigResultRx> {
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();
        self.cmd_tx
            .send(AcpWorkerCommand::SetConfigOption(Box::new(
                AcpSetConfigRequest {
                    agent,
                    project_root,
                    viva_cli,
                    permission_mode,
                    local_session_id,
                    resume_remote_session_id,
                    history_preamble,
                    saved_overrides,
                    config_id,
                    value,
                    result_tx,
                },
            )))
            .map_err(|_| anyhow!("{}", t!("chat.status.session_worker_closed")))?;
        Ok(result_rx)
    }

    /// Dispatches a strictly read-only prompt on an isolated quick-chat bridge.
    /// Always enforces [`PermissionMode::ReadOnly`] so timeline and project files cannot be mutated.
    pub fn send_read_only_quick_prompt(
        &self,
        agent: AcpAgentDescriptor,
        project_root: PathBuf,
        viva_cli: Option<PathBuf>,
        prompt: String,
    ) -> Result<AcpTurnChannels> {
        self.send_prompt_for_session(
            agent,
            project_root,
            viva_cli,
            prompt,
            PermissionMode::ReadOnly,
            "quick-chat-readonly".to_string(),
            None,
            None,
            Vec::new(),
            Vec::new(),
        )
    }

    /// Fires live ACP `session/cancel` + `notifications/cancelled` on the worker's tokio runtime
    /// concurrently while `prompt_turn` is running.
    pub fn cancel_with_handle(&self, handle: AcpCancelHandle) {
        self.rt_handle.spawn(async move {
            let _ = handle.cancel_active_turn().await;
        });
    }

    /// Fires live ACP cancellation with an explicit steering/interruption reason.
    pub fn cancel_with_reason(&self, handle: AcpCancelHandle, reason: impl Into<String>) {
        let reason = reason.into();
        self.rt_handle.spawn(async move {
            let _ = handle.cancel_with_reason(&reason).await;
        });
    }

    /// Resets (terminates) the current persistent session so the next turn establishes a fresh `sessionId`.
    pub fn reset_session(&self) -> tokio::sync::oneshot::Receiver<()> {
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let _ = self.cmd_tx.send(AcpWorkerCommand::Reset {
            done_tx: Some(done_tx),
        });
        done_rx
    }
}

impl Default for PersistentAcpBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PersistentAcpBridge {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(AcpWorkerCommand::Shutdown);
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

impl VivaWorkbench {
    #[allow(dead_code)]
    pub(crate) fn probe_selected_acp_agent(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        self.acp_busy = true;
        self.chat.push_system(
            t!(
                "chat.status.handshake_started",
                name = agent.display_name.as_str()
            )
            .into_owned(),
        );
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
                        client.probe_handshake().await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                match res {
                    Ok((name, ver)) => {
                        let msg = t!(
                            "chat.status.handshake_ok",
                            name = name.as_str(),
                            version = ver.as_str()
                        )
                        .into_owned();
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        view.chat.push_system(
                            t!("chat.status.handshake_failed", error = e.to_string()).into_owned(),
                        );
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn cancel_active_acp_turn(&mut self, cx: &mut Context<Self>) {
        if !self.acp_busy {
            return;
        }
        self.chat_ui.pending_steer_cancel = false;
        self.chat_ui.queued_prompts.clear();
        self.chat_ui.pending_early_steers.clear();
        self.chat_ui.active_in_flight_turn = None;
        self.chat_ui.last_stream_persist_at = None;
        let aborted_connect = if let Some(abort) = self.chat_ui.active_connect_abort.take() {
            abort.abort();
            true
        } else {
            false
        };
        if let Some(handle) = self.active_cancel_handle.clone() {
            self.acp_bridge.cancel_with_handle(handle);
            let msg = t!("chat.status.cancel_requested").into_owned();
            self.status_banner = msg.clone();
            self.chat.push_system(msg);
        } else if aborted_connect {
            let msg = t!("chat.status.cancel_requested").into_owned();
            self.status_banner = msg.clone();
            self.chat.push_system(msg);
        } else {
            self.status_banner = t!("chat.status.cancel_waiting").into_owned();
        }
        self.persist_active_chat_session();
        cx.notify();
    }

    #[allow(dead_code)]
    pub(crate) fn reset_acp_session(&mut self, cx: &mut Context<Self>) {
        if let Some(abort) = self.chat_ui.active_connect_abort.take() {
            abort.abort();
        }
        if let Some(handle) = self.active_cancel_handle.take() {
            self.acp_bridge.cancel_with_handle(handle);
        }
        drop(self.acp_bridge.reset_session());
        self.active_acp_session_id = None;
        self.acp_busy = false;
        self.chat_ui.active_in_flight_turn = None;
        self.chat_ui.last_stream_persist_at = None;
        let msg = t!("chat.status.session_reset").into_owned();
        self.chat.push_system(msg.clone());
        self.status_banner = msg;
        self.persist_active_chat_session();
        cx.notify();
    }

    pub(crate) fn toggle_acp_permission_mode(&mut self, cx: &mut Context<Self>) {
        self.acp_permission_mode = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => PermissionMode::ReadOnly,
            PermissionMode::ReadOnly => PermissionMode::AutoApproveWorkspace,
        };
        let label = match self.acp_permission_mode {
            PermissionMode::AutoApproveWorkspace => t!("chat.header.allow_editing").into_owned(),
            PermissionMode::ReadOnly => t!("chat.header.read_only_review").into_owned(),
        };
        let msg = t!("chat.status.permission_changed", mode = label.as_str()).into_owned();
        self.status_banner = msg.clone();
        self.chat.push_system(msg);
        self.persist_project_workbench_state(cx);
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_cjk(text: &str) -> bool {
        text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
    }

    fn contains_forbidden_jargon(text: &str) -> bool {
        text.contains("ACP") || text.contains("MCP")
    }

    #[test]
    fn english_mode_chat_messages_contain_zero_chinese_or_protocol_jargon() {
        let prev_locale = rust_i18n::locale().to_string();
        rust_i18n::set_locale("en");

        let mut chat = ChatComposerState::new(vec!["Ready".into()]);
        chat.push_user("codex", "Trim pauses on the main track");
        chat.begin_assistant_stream("Codex");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "Codex".into(),
            version: "1.2.0".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::SessionStarted {
            session_id: "sess-12345678".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::ToolActivity("trim_silences".into()));
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Trimmed 2 pauses.".into()));
        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "Codex".into(),
            agent_version: "1.2.0".into(),
            session_id: "sess-12345678".into(),
            turn_index: 0,
            reply_text: "Trimmed 2 pauses.".into(),
            stop_reason: "end_turn".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: false,
            unconsumed_steers: vec![],
        });

        // Cancelled turn with empty body
        chat.begin_assistant_stream("Codex");
        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "Codex".into(),
            agent_version: "1.2.0".into(),
            session_id: "sess-12345678".into(),
            turn_index: 1,
            reply_text: String::new(),
            stop_reason: "cancelled".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: true,
            unconsumed_steers: vec![],
        });

        // Stream failure both with and without an active stream message
        chat.begin_assistant_stream("Codex");
        chat.fail_assistant_stream("network timeout");
        chat.fail_assistant_stream("disconnected");

        // TextDelta without prior begin_assistant_stream (fallback title)
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Hello".into()));

        for msg in &chat.messages {
            assert!(
                !contains_cjk(&msg.header),
                "unexpected CJK in English header: {:?}",
                msg.header
            );
            assert!(
                !contains_cjk(&msg.body),
                "unexpected CJK in English body: {:?}",
                msg.body
            );
            assert!(
                !contains_forbidden_jargon(&msg.header),
                "unexpected ACP/MCP jargon in header: {:?}",
                msg.header
            );
            assert!(
                !contains_forbidden_jargon(&msg.body),
                "unexpected ACP/MCP jargon in body: {:?}",
                msg.body
            );
        }

        for activity in &chat.live_tool_activities {
            assert!(
                !contains_cjk(activity),
                "unexpected CJK in English activity: {activity:?}"
            );
            assert!(
                !contains_forbidden_jargon(activity),
                "unexpected ACP/MCP jargon in activity: {activity:?}"
            );
        }

        // Dynamic locale rendering switches cleanly without stale cached headers
        let user_msg = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::User)
            .unwrap();
        assert_eq!(user_msg.localized_header_for_locale("en"), "You");
        assert_eq!(user_msg.localized_header_for_locale("zh-CN"), "你");

        let cancelled_msg = chat
            .messages
            .iter()
            .find(|m| {
                matches!(
                    m.meta,
                    ChatMessageMeta::Assistant {
                        cancelled: true,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(
            cancelled_msg
                .localized_header_for_locale("en")
                .contains("Stopped")
        );
        assert!(
            cancelled_msg
                .localized_header_for_locale("zh-CN")
                .contains("已停止")
        );

        let fallback_assistant = chat.messages.last().unwrap();
        assert!(
            fallback_assistant
                .localized_header_for_locale("en")
                .starts_with("AI Assistant")
        );
        assert!(
            fallback_assistant
                .localized_header_for_locale("zh-CN")
                .starts_with("AI 助手")
        );

        rust_i18n::set_locale(&prev_locale);
    }

    #[test]
    fn chat_message_serde_and_replace_messages_recompute_ids_and_headers() {
        let mut chat = ChatComposerState::new(vec!["Ready".into()]);
        chat.begin_assistant_stream("Codex");
        chat.apply_stream_event(AcpStreamEvent::ToolActivity("scan_audio".into()));
        assert!(chat.active_stream_msg_id.is_none());
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Scanning...".into()));
        assert!(chat.active_stream_msg_id.is_some());
        assert!(!chat.live_tool_activities.is_empty());

        let saved = vec![
            ChatMessage {
                id: 5,
                role: ChatMessageRole::User,
                header: "stale-user".into(),
                body: "Trim pauses".into(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "codex".into(),
                },
            },
            ChatMessage {
                id: 12,
                role: ChatMessageRole::Assistant,
                header: "stale-assistant".into(),
                body: "Done!".into(),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "Codex".into(),
                    agent_version: Some("1.0".into()),
                    turn_no: Some(1),
                    stop_reason: Some("end_turn".into()),
                    cancelled: false,
                },
            },
        ];

        let json = serde_json::to_string(&saved).expect("serialize messages");
        let deserialized: Vec<ChatMessage> =
            serde_json::from_str(&json).expect("deserialize messages");
        assert_eq!(deserialized, saved);

        chat.replace_messages(deserialized);
        assert!(chat.active_stream_msg_id.is_none());
        assert!(chat.live_tool_activities.is_empty());
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[0].header, chat.messages[0].localized_header());
        assert_eq!(chat.messages[1].header, chat.messages[1].localized_header());

        // Next allocated message ID must be strictly greater than max restored ID (12 -> 13)
        chat.push_user("codex", "Follow up");
        assert_eq!(chat.messages.last().unwrap().id, 13);
    }

    #[test]
    fn chronological_turn_interleaving_and_in_place_tool_deduplication() {
        let mut chat = ChatComposerState::new(Vec::new());
        chat.push_user("fx", "Inspect repo and summarize");
        chat.begin_assistant_stream("fx CLI");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "fx".into(),
            version: "0.9.0".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::ThoughtDelta("Planning ".into()));
        chat.apply_stream_event(AcpStreamEvent::ThoughtDelta("inspection.".into()));
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-1".into(),
            title: "Reading README.md".into(),
            kind: Some("read".into()),
            status: "in_progress".into(),
            locations: vec!["README.md".into()],
        });
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-1".into(),
            title: "Read README.md".into(),
            kind: None,
            status: "completed".into(),
            locations: vec!["README.md".into(), "Cargo.toml".into()],
        });
        chat.apply_stream_event(AcpStreamEvent::TextDelta("First observation.".into()));
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-2".into(),
            title: "Getting commits".into(),
            kind: Some("execute".into()),
            status: "in_progress".into(),
            locations: vec![],
        });
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-3".into(),
            title: "Got commits".into(),
            kind: Some("execute".into()),
            status: "completed".into(),
            locations: vec![],
        });
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Final summary.".into()));

        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "fx".into(),
            agent_version: "0.9.0".into(),
            session_id: "sess-1".into(),
            turn_index: 0,
            reply_text: "First observation.Final summary.".into(),
            stop_reason: "end_turn".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: false,
            unconsumed_steers: vec![],
        });

        let roles: Vec<ChatMessageRole> = chat.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![
                ChatMessageRole::User,
                ChatMessageRole::Thought,
                ChatMessageRole::Tool,
                ChatMessageRole::Assistant,
                ChatMessageRole::Tool,
                ChatMessageRole::Assistant,
            ]
        );
        assert_eq!(chat.messages[1].body, "Planning inspection.");
        assert!(!chat.messages[1].streaming);

        assert_eq!(chat.messages[2].body, "Read README.md");
        assert!(matches!(
            &chat.messages[2].meta,
            ChatMessageMeta::Tool {
                tool_call_id,
                kind,
                status,
                locations,
                repeat_count: 2,
            } if tool_call_id == "tc-1"
                && kind.as_deref() == Some("read")
                && status == "completed"
                && locations == &["README.md", "Cargo.toml"]
        ));

        assert_eq!(chat.messages[3].body, "First observation.");
        assert!(!chat.messages[3].streaming);
        assert!(matches!(
            &chat.messages[3].meta,
            ChatMessageMeta::Assistant { turn_no: None, .. }
        ));

        assert_eq!(chat.messages[4].body, "Got commits");
        assert!(matches!(
            &chat.messages[4].meta,
            ChatMessageMeta::Tool {
                status,
                repeat_count: 2,
                ..
            } if status == "completed"
        ));

        assert_eq!(chat.messages[5].body, "Final summary.");
        assert!(!chat.messages[5].streaming);
        assert!(matches!(
            &chat.messages[5].meta,
            ChatMessageMeta::Assistant {
                turn_no: Some(1),
                ..
            }
        ));
        assert_eq!(chat.last_turn_assistant_msg_id(), Some(chat.messages[5].id));
    }

    #[test]
    fn normalize_loaded_messages_collapses_legacy_repetitive_tool_rows() {
        let mut legacy = Vec::new();
        let mut next_id = 1_usize;
        let mut push_msg = |role: ChatMessageRole, body: &str| {
            let id = next_id;
            next_id += 1;
            legacy.push(ChatMessage {
                id,
                role,
                header: String::new(),
                body: body.to_string(),
                streaming: false,
                meta: ChatMessageMeta::None,
            });
        };

        push_msg(ChatMessageRole::User, "Summarize singee");
        for _ in 0..39 {
            push_msg(ChatMessageRole::Tool, "Running");
        }
        for _ in 0..12 {
            push_msg(ChatMessageRole::Tool, "Matching");
        }
        push_msg(ChatMessageRole::Tool, "Getting repo info");
        push_msg(ChatMessageRole::Tool, "Got repo info");
        push_msg(ChatMessageRole::Assistant, "Summary done.");

        let normalized = normalize_loaded_messages(legacy);
        assert_eq!(normalized.len(), 5);
        assert_eq!(normalized[0].role, ChatMessageRole::User);
        assert_eq!(normalized[1].body, "Running");
        assert!(matches!(
            &normalized[1].meta,
            ChatMessageMeta::Tool {
                repeat_count: 39,
                status,
                ..
            } if status == "completed"
        ));
        assert_eq!(normalized[2].body, "Matching");
        assert!(matches!(
            &normalized[2].meta,
            ChatMessageMeta::Tool {
                repeat_count: 12,
                status,
                ..
            } if status == "completed"
        ));
        assert_eq!(normalized[3].body, "Got repo info");
        assert!(matches!(
            &normalized[3].meta,
            ChatMessageMeta::Tool {
                repeat_count: 2,
                status,
                ..
            } if status == "completed"
        ));
        assert_eq!(normalized[4].role, ChatMessageRole::Assistant);
    }

    #[test]
    fn normalize_loaded_messages_drops_orphaned_empty_interrupted_assistant_placeholders() {
        let loaded = vec![
            ChatMessage {
                id: 1,
                role: ChatMessageRole::User,
                header: String::new(),
                body: "Continue".into(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "gemini".into(),
                },
            },
            // Orphaned empty placeholder left when app closed before handshake completed
            ChatMessage {
                id: 2,
                role: ChatMessageRole::Assistant,
                header: "Gemini CLI · 回复中…".into(),
                body: String::new(),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "Gemini CLI".into(),
                    agent_version: None,
                    turn_no: None,
                    stop_reason: None,
                    cancelled: false,
                },
            },
            // Valid completed assistant bubble must stay
            ChatMessage {
                id: 3,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: "Done!".into(),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "fx".into(),
                    agent_version: Some("0.0.21".into()),
                    turn_no: Some(1),
                    stop_reason: Some("end_turn".into()),
                    cancelled: false,
                },
            },
            // Explicitly cancelled bubble must stay
            ChatMessage {
                id: 4,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: String::new(),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "fx".into(),
                    agent_version: Some("0.0.21".into()),
                    turn_no: Some(2),
                    stop_reason: Some("cancelled".into()),
                    cancelled: true,
                },
            },
        ];

        let normalized = normalize_loaded_messages(loaded);
        let ids: Vec<usize> = normalized.iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![1, 3, 4]);
    }

    #[test]
    fn in_flight_user_steer_interleaves_chronologically_and_updates_prior_tool_in_place() {
        let mut chat = ChatComposerState::new(Vec::new());
        chat.push_user("fx", "Analyze timeline");
        chat.begin_assistant_stream("fx");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "fx".into(),
            version: "0.0.21".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::ThoughtDelta("Inspecting clips...".into()));
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-pre-steer".into(),
            title: "Running probe".into(),
            kind: Some("execute".into()),
            status: "in_progress".into(),
            locations: vec![],
        });

        // User injects a lossless mid-turn steer while `tc-pre-steer` is still running
        chat.push_in_flight_user_steer("fx", "Also keep intro under 3s");

        // Pre-steer tool finishes AFTER the mid-turn user bubble was appended
        chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "tc-pre-steer".into(),
            title: "Ran probe".into(),
            kind: Some("execute".into()),
            status: "completed".into(),
            locations: vec!["timeline.html".into()],
        });

        // Agent absorbs steered prompt at the next step boundary
        chat.apply_stream_event(AcpStreamEvent::ThoughtDelta(
            "Adjusting intro to 3s.".into(),
        ));
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Done with 3s intro.".into()));
        chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "fx".into(),
            agent_version: "0.0.21".into(),
            session_id: "sess-steer".into(),
            turn_index: 0,
            reply_text: "Done with 3s intro.".into(),
            stop_reason: "end_turn".into(),
            tool_calls: vec![],
            permission_decisions: vec![],
            cancelled: false,
            unconsumed_steers: vec![],
        });

        let roles: Vec<ChatMessageRole> = chat.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            vec![
                ChatMessageRole::User,
                ChatMessageRole::Thought,
                ChatMessageRole::Tool,
                ChatMessageRole::User,
                ChatMessageRole::Thought,
                ChatMessageRole::Assistant,
            ]
        );
        // Pre-steer tool must have been updated in-place at index 2 (NOT duplicated after User #2)
        assert_eq!(chat.messages[2].body, "Ran probe");
        assert!(matches!(
            &chat.messages[2].meta,
            ChatMessageMeta::Tool {
                tool_call_id,
                status,
                repeat_count: 2,
                locations,
                ..
            } if tool_call_id == "tc-pre-steer"
                && status == "completed"
                && locations == &["timeline.html"]
        ));
        assert_eq!(chat.messages[3].body, "Also keep intro under 3s");
        assert!(!chat.messages[1].streaming);
        assert!(!chat.messages[4].streaming);
        assert_eq!(chat.messages[5].body, "Done with 3s intro.");
        assert_eq!(chat.last_turn_assistant_msg_id(), Some(chat.messages[5].id));
    }
}
